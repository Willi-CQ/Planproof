"""Build a standalone answer-first review from actual system outputs."""
import argparse
import base64
import hashlib
import io
import json
import math
import re
from pathlib import Path

from evidence_explanation import ROLE_NAMES, describe_issue, explain_answer
from visual_evidence import validate_response
from calculation_trace import area_check

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
ROOT = PILOT.parents[1]
OUTPUT = ROOT / ".artifacts/direct-review-20261124"


def load_system(path, questions, sheets, packet_id):
    record = json.loads(path.read_text(encoding="utf-8-sig"))
    system_id = record["system_id"]
    if not isinstance(system_id, str) or not system_id.strip():
        raise ValueError(f"Missing source identifier in {path}")
    if record.get("packet_sha256") != packet_id:
        raise ValueError(f"Answers come from a different drawing packet: {path}")
    rows = {row["id"]: row for row in record["rows"]}
    originals = {q["id"]:q for q in questions}
    by_sheet = {s["id"]:s for s in sheets}
    if rows.keys() != originals.keys() or len(record["rows"]) != len(originals):
        raise ValueError(f"Expected one output or recorded error per original question in {path}")
    for qid, row in rows.items():
        if not isinstance(row["response"], dict) or not row["response"]:
            raise ValueError(f"Missing response for {qid}")
        for field in ("sheet_id", "question", "context"):
            if field not in row or row[field] != originals[qid][field]:
                raise ValueError(f"Question/source mismatch for {qid} in {path}")
        sheet = by_sheet[row["sheet_id"]]
        transport = row.get("transport", {})
        hashes = [o[k] for o,k in ((row,"sheet_sha256"),(transport,"original_sha256")) if k in o]
        if not hashes or any(digest != sheet["sha256"] for digest in hashes):
            raise ValueError(f"Drawing identity mismatch for {qid} in {path}")
        size = [sheet["width"], sheet["height"]]
        if row.get("original_size", size) != size or (transport and [transport.get("original_width"), transport.get("original_height")] != size):
            raise ValueError(f"Original image size mismatch for {qid} in {path}")
    inventories = record.get("room_inventories",{})
    if not inventories.keys() <= by_sheet.keys():
        raise ValueError("Room map refers to an unknown drawing")
    return {"system_id": system_id, "label":record.get("label"), "rows": rows,
            "raw_report_sha256":record.get("raw_report_sha256"), "room_inventories":inventories}


def independent_rows(path, questions, sheets, packet_id, *, model=None, contours=False, editorial=False):
    if not path:
        return {}
    record = json.loads(path.read_text(encoding="utf-8-sig"))
    if record.get("packet_sha256") != packet_id or not isinstance(record.get("rows"), list):
        raise ValueError("Independent annotation packet mismatch")
    hashes = [record[name] for name in ("raw_report_sha256", "applies_to_raw_sha256") if name in record]
    if editorial and (not model or record.get("provenance",{}).get("origin") != "assistant_editorial_review"):
        raise ValueError("Missing model run or editorial comparison provenance")
    if model is not None and (hashes or contours or editorial):
        if not hashes or not model.get("raw_report_sha256") or any(h != model["raw_report_sha256"] for h in hashes):
            raise ValueError("Comparison refers to a different model run")
    qmap = {q["id"]: q["sheet_id"] for q in questions}
    smap = {s["id"]: s for s in sheets}
    rows = {}
    for row in record["rows"]:
        qid = row["id"]
        sheet = smap[row["sheet_id"]]
        if editorial and (not isinstance(row.get("observation"),str) or not row["observation"].strip()):
            raise ValueError(f"Missing editorial observation for {qid}")
        if (qid in rows or row["sheet_id"] != qmap[qid] or row["sheet_sha256"] != sheet["sha256"]
                or row["width"] != sheet["width"] or row["height"] != sheet["height"]
                or row["coordinates"] != "image_pixels" or not isinstance(row["method"], str) or not row["method"].strip()):
            raise ValueError(f"Independent source frame mismatch for {qid}")
        seen = set()
        original_marks = {m["id"]:m for m in model["rows"][qid]["response"].get("evidence",[])} if model else {}
        for ev in row["evidence"]:
            if not isinstance(ev["id"], str) or not ev["id"] or ev["id"] in seen or not isinstance(ev["text"],str):
                raise ValueError(f"Independent evidence identifier mismatch for {qid}")
            seen.add(ev["id"])
            box = ev["bbox"]
            if (not isinstance(box,list) or len(box)!=4 or not all(type(n) in (int,float) and math.isfinite(n) for n in box)
                    or not (0 <= box[0] < box[2] <= sheet["width"] and 0 <= box[1] < box[3] <= sheet["height"])):
                raise ValueError(f"Independent evidence outside drawing {qid}")
            if model and any(eid not in original_marks for eid in ev.get("model_source_ids",[])):
                raise ValueError(f"Unknown model source for comparison {qid}")
            if contours:
                poly = ev.get("polygon")
                if not isinstance(poly,list) or len(poly)<3 or not all(isinstance(p,list) and len(p)==2 and
                    all(type(v) in (int,float) and math.isfinite(v) for v in p) for p in poly):
                    raise ValueError(f"Invalid contour in {qid}")
                xs,ys = zip(*poly)
                area = sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(poly, poly[1:]+poly[:1]))
                if box != [min(xs),min(ys),max(xs),max(ys)] or abs(area)<1:
                    raise ValueError(f"Invalid contour extent in {qid}")
        if contours and model:
            attempts = {a["capture"]:a for a in row["attempts"]}
            if len(attempts) != len(row["attempts"]):
                raise ValueError(f"Duplicate contour check in {qid}")
            for a in attempts.values():
                if not a["model_source_ids"] or not all(eid in original_marks for eid in a["model_source_ids"]):
                    raise ValueError(f"Unknown source for contour seed in {qid}")
                for eid in a["model_source_ids"]:
                    x,y,X,Y = original_marks[eid]["bbox"]
                    if math.dist(a["seed_px"],[(x+X)/2,(y+Y)/2])>.001:
                        raise ValueError(f"Contour seed differs from original source in {qid}")
            for ev in row["evidence"]:
                a = attempts.get(ev["capture"])
                if not a or a["status"]!="candidate" or ev["seed_px"]!=a["seed_px"] or ev["model_source_ids"]!=a["model_source_ids"]:
                    raise ValueError(f"Contour provenance mismatch in {qid}")
        provenance = record.get("provenance", {})
        details = {key:provenance[key] for key in ("endpoint","revision","query") if isinstance(provenance.get(key), str)}
        rows[qid] = {**row, "comparison_run":details} if details else row
    return rows


def review_digest(system, packet_id):
    content = {key:system[key] for key in ("system_id","rows")}
    raw = json.dumps(content, sort_keys=True, ensure_ascii=False, separators=(",",":")).encode()
    return hashlib.sha256(packet_id.encode() + raw).hexdigest()


def same_model_outputs(first, current):
    digest = first.get("raw_report_sha256")
    if (not isinstance(digest,str) or not re.fullmatch("[0-9a-f]{64}",digest) or digest != current.get("raw_report_sha256")
            or first["system_id"] != current["system_id"] or first["rows"].keys() != current["rows"].keys()):
        return False

    def without_checks(row):
        source = row["response"]
        response = {k:v for k,v in source.items() if k not in ("evidence_state","evidence_issues","claims")}
        response["claims"] = [{k:v for k,v in c.items() if k not in ("complete","issues")} for c in source["claims"]]
        return json.dumps({**row,"response":response}, ensure_ascii=False, sort_keys=True, separators=(",",":"))

    return all(without_checks(row) == without_checks(current["rows"][key]) for key,row in first["rows"].items())


def check_source_frame(response, sheet):
    if ((response.get("evidence") or "coordinates" in response or "source_sha256" in response)
            and (response.get("coordinates"), response.get("source_sha256"), response.get("width"), response.get("height"))
            != ("image_pixels", sheet["sha256"], sheet["width"], sheet["height"])):
        raise ValueError("Model coordinates do not match the source drawing")


def model_question(question, row, sheet, *, checked=None):
    """Project only the answer and drawable geometry accepted by the recorded model response."""
    response = checked if checked is not None else row["response"]
    if not isinstance(response.get("answer"), str):
        raise ValueError(f"Missing displayed model answer for {question['id']}")
    evidence = response.get("evidence", [])
    width, height = sheet["width"], sheet["height"]
    check_source_frame(response, sheet)
    if checked is None and "raw_model_text" in response:
        response = validate_response(response, sheet_sha256=sheet["sha256"], original_size=(width,height),
                                     question=question["question"])
        evidence = response["evidence"]

    def point_ok(point):
        return (isinstance(point, list) and len(point) == 2
                and all(type(value) in (int, float) and math.isfinite(value) for value in point)
                and 0 <= point[0] <= width and 0 <= point[1] <= height)

    marks = []
    seen = set()
    for source in evidence:
        identifier = source["id"]
        if not isinstance(identifier, str) or not identifier.strip() or identifier in seen:
            raise ValueError(f"Ambiguous model mark for {question['id']}")
        seen.add(identifier)
        mark = {"id": identifier}
        if "bbox" in source:
            box = source["bbox"]
            if not (isinstance(box, list) and len(box) == 4 and point_ok(box[:2])
                    and point_ok(box[2:]) and box[0] < box[2] and box[1] < box[3]):
                raise ValueError(f"Invalid model box for {question['id']}")
            mark["bbox"] = box
        for shape, minimum in (("polygon", 3), ("line", 2)):
            if shape in source:
                points = source[shape]
                if not (isinstance(points, list) and len(points) >= minimum and all(map(point_ok, points))):
                    raise ValueError(f"Invalid model {shape} for {question['id']}")
                mark[shape] = points
        if len(mark) == 1:
            raise ValueError(f"Model mark has no geometry for {question['id']}")
        mark["text"] = source.get("text") or "Ohne Beschriftung"
        mark["role"] = ROLE_NAMES.get(source.get("role"), "Fundstelle")
        marks.append(mark)
    presentation = {}
    if response.get("answer_origin") == "claim_text_fallback":
        presentation["answer_label"] = "Ausgegebene Einzelaussagen"
    if response.get("answer_origin") == "raw_fallback":
        presentation["answer_label"] = "Antwortstatus"
        presentation["raw_output"] = response["raw_model_text"]
    answer = "Es ließ sich kein Antworttext auslesen." if "raw_output" in presentation else response["answer"]
    return {**{key: question[key] for key in ("id", "sheet_id", "lang", "question", "context")}, **presentation,
            "answer": answer, "marks": marks, "explanation": explain_answer(question["question"], response)}


def project_answers(system, questions, sheets, packet_id, independent=None):
    from drawing_grounding import archived_searches, assess_run

    captures = archived_searches(packet_id, system.get("raw_report_sha256"), independent)
    by_sheet = {s["id"]: s for s in sheets}
    models = {}
    for q in questions:
        row = system["rows"][q["id"]]
        r = row["response"]
        sheet = by_sheet[q["sheet_id"]]
        check_source_frame(r, sheet)
        if "raw_model_text" in r:
            r = validate_response(r, sheet_sha256=sheet["sha256"], original_size=(sheet["width"],sheet["height"]),
                                  question=q["question"])
        models[q["id"]] = {**row, "response":r}
    checked = assess_run(questions, models, sheets, ROOT, captures, reuse=independent is None)
    return [present_answer(q, models[q["id"]], by_sheet[q["sheet_id"]], models[q["id"]]["response"],
                           checked[q["id"]]["result"], checked[q["id"]]["room_trace"]) for q in questions]


def present_answer(question, row, sheet, response, evidence, room_trace=()):
    from drawing_grounding import validate_assessment, validate_room_trace
    validate_assessment(evidence, response, sheet)
    validate_room_trace(room_trace, sheet)
    display = model_question(question, row, sheet, checked=response)
    if evidence:
        labels = {"derived":"Aus den Planmaßen ermittelt", "verified":"Am Original geprüft",
                  "partial":"Teilantwort", "estimate":"Näherung", "clarify":"Rückfrage",
                  "unresolved":"Am Plan offen", "text":"Schriftfund im Original"}
        display.update(model_answer=display["answer"], answer=evidence["answer"], assessment=evidence,
                       answer_label=labels.get(evidence["status"], "Modellantwort"))
    if room_trace:
        display["room_trace"] = room_trace
    return display


def add_reviewed_room_overlays(pages, questions):
    """Use selected, already checked candidates for a quieter whole-sheet comparison."""
    if not any("recognition" in t for q in questions for t in q.get("room_trace",[])):
        return
    from shapely.geometry import Polygon

    for sheet in pages:
        shapes = []
        marks = []
        for question in questions:
            if question["sheet_id"]!=sheet["id"]:
                continue
            for trace in question.get("room_trace",[]):
                rec = trace.get("recognition")
                if not rec or not rec["selected_id"]:
                    continue
                source = next(p["mark"] for p in rec["candidates"] if p["mark"]["id"]==rec["selected_id"])
                shape = Polygon(source["polygon"],source.get("holes",[]))
                if any(p.intersection(shape).area / p.union(shape).area >= .88 for p in shapes):
                    continue
                shapes.append(shape)
                with_name = trace["origin"]=="drawing_text" and trace["label"]
                marks.append({**source,"id":f"P{len(marks)+1}","kind":"room_review_map",
                              "text":trace["label"] if with_name else f"Raumvorschlag {len(marks)+1}"})
        if marks:
            sheet["room_review_map"] = marks


def build(reader, vision, destination, previous=None, independent=None, prior_validation=None, contours=None, editorial=None, *, model_only=False):
    sheets_bytes = (PILOT / "sheets.json").read_bytes()
    questions_bytes = (PILOT / "questions.json").read_bytes()
    sheets = json.loads(sheets_bytes)
    questions = json.loads(questions_bytes)["questions"]
    ids = {q["id"] for q in questions}
    if len(ids) != 40 or len(questions) != 40 or len(sheets) != 8:
        raise ValueError("Unexpected broad-pilot roster")
    packet_id = hashlib.sha256(sheets_bytes + questions_bytes).hexdigest()
    primary = "vision" if vision else "reader"
    inputs = (("vision", vision),) if model_only else (("vision",vision),("reader",reader),("previous",previous))
    systems = {name: load_system(path, questions, sheets, packet_id) for name, path in inputs if path}
    if primary not in systems:
        raise ValueError("At least one actual system output is required")
    reviews = {key:review_digest(system, packet_id) for key,system in systems.items()}
    validations = dict(reviews)
    if prior_validation:
        first = load_system(prior_validation, questions, sheets, packet_id)
        if not same_model_outputs(first, systems[primary]):
            raise ValueError("Prior validation refers to different model outputs or sources")
        reviews[primary] = review_digest(first, packet_id)
    review_id = reviews[primary]
    pages = []
    from drawing_grounding import validate_room_inventory
    inventories = systems[primary]["room_inventories"]
    for sheet in sheets:
        image = (ROOT / sheet["path"]).read_bytes()
        if hashlib.sha256(image).hexdigest() != sheet["sha256"]:
            raise ValueError(f"Source drawing checksum differs: {sheet['id']}")
        pages.append({**{key:sheet[key] for key in ("id","title","location","url","width","height","sha256")},
                      "image":"data:image/jpeg;base64," + base64.b64encode(image).decode("ascii")})
        if sheet["id"] in inventories:
            validate_room_inventory(inventories[sheet["id"]],sheet)
            pages[-1]["room_inventory"] = inventories[sheet["id"]]["marks"]
    if model_only:
        rows = project_answers(systems[primary], questions, sheets, packet_id, independent)
        add_reviewed_room_overlays(pages,rows)
        comparisons = independent_rows(editorial, questions, sheets, packet_id, model=systems[primary], editorial=True)
        for row in rows:
            if row["id"] in comparisons:
                row["review_note"] = comparisons[row["id"]]
        view_id = hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        write_view("model_view.html", {"review": view_id, "sheets": pages, "questions": rows}, destination)
        print(f"{len(rows)} questions, {sum(len(q['marks']) for q in rows)} model marks, {view_id}")
        return
    payload = {"packet":packet_id,"review":review_id,"reviews":reviews,"validations":validations,"primary":primary,"systems":systems,"sheets":pages,
               "independent":independent_rows(independent, questions, sheets, packet_id, model=systems.get("vision")),
               "contours":independent_rows(contours, questions, sheets, packet_id, model=systems.get("vision"), contours=True),
               "editorial":independent_rows(editorial, questions, sheets, packet_id, model=systems.get("vision"), editorial=True),
               "questions":[{key:q[key] for key in ("id","sheet_id","lang","question","context")} for q in questions]}
    codes = {issue.rsplit(":",1)[-1] for system in systems.values() for row in system["rows"].values()
             for issue in row["response"].get("evidence_issues",[])}
    payload["issue_labels"] = {code:describe_issue(code) for code in sorted(codes)}
    payload["arithmetic"] = {qid:check for qid,row in systems.get("vision",{}).get("rows",{}).items()
                             if (check:=area_check(row["question"],row["response"]))}
    write_view("view.html", payload, destination)
    print(f"{len(questions)} questions, {len(pages)} original drawings, {primary}, {review_id}")


def write_view(template_name, payload, destination):
    template = (HERE / template_name).read_text(encoding="utf-8")
    assert template.count("__DIRECT_DATA__") == 1
    packed = json.dumps(payload, ensure_ascii=False, separators=(",",":")).replace("<","\\u003c")
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(".html.tmp")
    tmp.write_text(template.replace("__DIRECT_DATA__", packed), encoding="utf-8")
    tmp.replace(destination)


def drawing_payload(image_path):
    from PIL import Image

    data = image_path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    with Image.open(io.BytesIO(data)) as image:
        size, mime = list(image.size), Image.MIME.get(image.format)
    if mime not in {"image/jpeg","image/png","image/webp"}:
        raise ValueError("Supply the full original drawing in PNG, JPEG or WebP")
    return {"title":image_path.name, "width":size[0], "height":size[1], "sha256":sha,
            "image":f"data:{mime};base64,"+base64.b64encode(data).decode("ascii")}


def write_single(display, sheet, destination):
    add_reviewed_room_overlays([sheet],[display])
    identifier = hashlib.sha256(json.dumps(display, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    write_view("model_view.html", {"review":identifier,"sheets":[sheet],"questions":[display]}, destination)


def single_drawing(image_path, record_path, destination, *, junction_model=None, room_pixels=False):
    """Render a fresh full-sheet inference using the same verification as a collected run."""
    from drawing_grounding import DrawingGrounding

    row = json.loads(record_path.read_bytes())
    sheet = drawing_payload(image_path)
    size = [sheet["width"],sheet["height"]]
    if row["sheet_sha256"] != sheet["sha256"] or row["original_size"] != size:
        raise ValueError("The recorded response belongs to a different drawing or frame")
    q = {"id":row.get("id","Q01"), "sheet_id":row.get("sheet_id","S01"), "lang":row["lang"],
         "question":row["question"], "context":row.get("context")}
    sheet["id"] = q["sheet_id"]
    check_source_frame(row["response"], sheet)
    checked = validate_response(row["response"], sheet_sha256=sheet["sha256"], original_size=size, question=q["question"])
    with DrawingGrounding(sheet, image_path,junction_model=junction_model,room_pixels=room_pixels) as drawing:
        evidence = drawing.assess(q, checked)
        room_trace = drawing.trace(q, checked, evidence)
        if junction_model and drawing.room_recognition:
            sheet["room_inventory"] = drawing.inventory()["marks"]
    display = present_answer(q, row, sheet, checked, evidence, room_trace)
    write_single(display, sheet, destination)


def selected_room(image_path, selection_path, destination, *, junction_model=None, room_pixels=False):
    """Inspect an original-pixel point without requesting a Vision response or OCR."""
    from drawing_grounding import DrawingGrounding, validate_room_trace

    selection = json.loads(selection_path.read_bytes())
    sheet = drawing_payload(image_path)
    sheet["id"] = selection.get("sheet_id","S01")
    context = selection["context"]
    if (not isinstance(context.get("selection_point_px"),list)
            or len(context["selection_point_px"])!=2
            or not all(type(v) is int and 0<=v<sheet[d] for v,d in zip(context["selection_point_px"],("width","height")))):
        raise ValueError("The room selection must contain a point within the original drawing")
    question = {"id":selection.get("id","Q01"), "sheet_id":sheet["id"], "lang":selection.get("lang","de"),
                "question":selection.get("question","Wo verläuft die Raumgrenze?"), "context":context}
    with DrawingGrounding(sheet,image_path,use_ocr=False,junction_model=junction_model,room_pixels=room_pixels) as drawing:
        traces = drawing.trace(question,{},None)
        if junction_model and drawing.room_recognition:
            sheet["room_inventory"] = drawing.inventory()["marks"]
    validate_room_trace(traces,sheet)
    if not traces:
        raise RuntimeError("Room geometry needs OpenCV, NumPy and Shapely")
    de = question["lang"].lower().startswith("de")
    answer = {"closed":("Eine geschlossene Kontur ist im Plan markiert.","A closed outline is marked on the drawing."),
              "candidate":("Ein möglicher Umriss ist im Plan markiert.","A possible outline is marked on the drawing.")}
    answer = answer.get(traces[0]["status"],("Die Raumgrenze bleibt offen.","The room boundary remains unresolved."))
    if rec:=traces[0].get("recognition"):
        answer = (("Ein möglicher Umriss ist im Plan markiert.","A possible outline is marked on the drawing.")
                  if rec["selected_id"] else ("Die Raumgrenze bleibt offen.","The room boundary remains unresolved."))
    display = {**question, "answer":answer[0] if de else answer[1],
               "answer_label":"Geometrie am gewählten Planpunkt" if de else "Geometry at the selected point",
               "room_trace":traces, "geometry_only":True, "marks":[], "explanation":{"claims":[],"issues":[]}}
    write_single(display,sheet,destination)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reader",type=Path)
    cli.add_argument("--vision",type=Path)
    cli.add_argument("--drawing",type=Path,help="Full original raster for a single response or room selection")
    cli.add_argument("--room-selection",type=Path,help="JSON with an original drawing point, without text recognition or a Vision answer")
    cli.add_argument("--junction-model",metavar="auto|CHECKPOINT",help="Run the local Junction model for a single drawing")
    cli.add_argument("--native-rooms",action="store_true",help="Trace walls directly at the original resolution")
    cli.add_argument("--previous",type=Path,help="Previous primary output; preserves its separate review session")
    cli.add_argument("--prior-validation",type=Path,help="Retain judgments for the same raw run and identical displayed answers and regions")
    cli.add_argument("--independent",type=Path,help="Independent comparison marks in the original sheet frame")
    cli.add_argument("--contours",type=Path,help="Reader outline probes linked to genuine model points")
    cli.add_argument("--editorial",type=Path,help="Separately attributed visual inspection of the original drawings")
    cli.add_argument("--diagnostics",action="store_true",help="Build the separate research and grading interface")
    cli.add_argument("--out",type=Path)
    opts=cli.parse_args()
    model_only = bool(opts.vision) and not opts.diagnostics
    default_name = "PlanProof-Antworten.html" if model_only else (
        "PlanProof-Diagnose.html" if opts.diagnostics else "PlanProof-Reader-Antworten.html")
    if opts.drawing:
        if bool(opts.vision) == bool(opts.room_selection) or not opts.out:
            cli.error("--drawing requires --out and either one --vision record or --room-selection")
        render = single_drawing if opts.vision else selected_room
        model = None
        if opts.junction_model:
            from junction_room_ml import JunctionRoomML
            model = JunctionRoomML.from_workspace(ROOT,None if opts.junction_model=="auto" else Path(opts.junction_model))
        render(opts.drawing, opts.vision or opts.room_selection, opts.out,junction_model=model,room_pixels=opts.native_rooms)
    elif opts.room_selection:
        cli.error("--room-selection requires --drawing")
    elif opts.junction_model or opts.native_rooms:
        cli.error("Building a room trace here needs --drawing. For multiple originals, use vision_collect.py.")
    else:
        build(opts.reader, opts.vision, opts.out or OUTPUT / default_name, opts.previous, opts.independent,
              opts.prior_validation, opts.contours, opts.editorial, model_only=model_only)
