"""Connect a validated vision response to evidence read from the original sheet."""
import hashlib
import io
import json
import math
from pathlib import Path

from PIL import Image

from grounded_answer import decide_answer, dimension_crop_reader
from opening_grounding import ground_opening
from room_trace import ROOM_TERMS, ROOM_WORDS, VERSION as GROUNDING_VERSION, SheetWalls, room_query
from source_grounding import LocalTextReader, ground_sources, prepare_ocr


ARCHIVE = Path(__file__).resolve().parents[3] / ".artifacts/floorplan-review/text-anchors.json"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def signature(question, response):
    inputs = [question["question"], question.get("lang"), question.get("context"),
              {k:response.get(k) for k in ("source_sha256", "width", "height", "answer", "claims",
                                          "evidence", "evidence_issues", "status", "model_disposition")}]
    return digest(inputs)


def assess_run(questions, rows, sheets, root, captures, *, reuse=True, replay=True,
               junction_model=None, room_pixels=False, inventories=None):
    """Bind the replay to each current question, raw result and sheet in source order."""
    checks = {}
    for sheet in sheets:
        drawing = None
        try:
            for q in (q for q in questions if q["sheet_id"] == sheet["id"]):
                row = rows[q["id"]]
                response = row["response"]
                key = signature(q, response)
                saved = row.get("grounding", {})
                reusable = (reuse and saved.get("version") == GROUNDING_VERSION and saved.get("input_sha256") == key
                            and "result" in saved and saved.get("result_sha256") == digest(saved["result"])
                            and "room_trace" in saved and saved.get("room_trace_sha256") == digest(saved["room_trace"]))
                if reusable and replay and junction_model is None and not room_pixels:
                    validate_assessment(saved["result"], response, sheet)
                    validate_room_trace(saved["room_trace"], sheet)
                    checks[q["id"]] = saved
                    continue
                if drawing is None:
                    drawing = DrawingGrounding(sheet, root / sheet["path"], junction_model=junction_model,room_pixels=room_pixels)
                result = saved["result"] if reusable else drawing.assess(q, response, captures.get(q["id"]))
                validate_assessment(result, response, sheet)
                prior = saved["room_trace"] if reusable else None
                geometry = drawing.trace(q, response, result, prior=prior)
                validate_room_trace(geometry, sheet)
                checks[q["id"]] = {"version":GROUNDING_VERSION, "input_sha256":key,
                                   "result_sha256":digest(result), "result":result,
                                   "room_trace_sha256":digest(geometry), "room_trace":geometry}
            if inventories is not None and drawing and drawing.room_recognition:
                inventory = drawing.inventory()
                validate_room_inventory(inventory,sheet)
                inventories[sheet["id"]] = inventory
        finally:
            if drawing is not None:
                drawing.close()
    return checks


def archived_searches(packet_id, model_digest, path=None):
    """Replay existing OCR only when it belongs to this exact model run and packet."""
    source = Path(path) if path else ARCHIVE
    if not path and not source.is_file():
        return {}
    record = json.loads(source.read_bytes())
    if not path and (record.get("packet_sha256") != packet_id or
                     record.get("applies_to_raw_sha256") != model_digest):
        return {}
    return prepare_ocr(record, packet_sha256=packet_id, raw_report_sha256=model_digest)


def validate_assessment(result, response, sheet):
    if result is None:
        return
    if not all(isinstance(result.get(k),str) and result[k].strip() for k in ("answer","reason","status")):
        raise ValueError("Incomplete evidence assessment")
    ids = [m["id"] for m in result["marks"]]
    model_ids = {m["id"] for m in response.get("evidence",[])}
    if (len(set(ids)) != len(ids) or set(ids) & model_ids or not set(result["primary_ids"]) <= set(ids)
            or not set(result["context_ids"]) <= model_ids):
        raise ValueError("Unbound evidence identifier")
    for mark in result["marks"]:
        if not mark.get("origin") or not mark.get("text"):
            raise ValueError("Missing evidence origin or label")
        box = mark["bbox"]
        if (len(box) != 4 or not all(type(v) in (int,float) and math.isfinite(v) for v in box)
                or not (0 <= box[0] < box[2] <= sheet["width"] and 0 <= box[1] < box[3] <= sheet["height"])):
            raise ValueError("Evidence outside original sheet")
        for point in mark.get("line",[]) + mark.get("polygon",[]):
            if len(point)!=2 or not (box[0]<=point[0]<=box[2] and box[1]<=point[1]<=box[3]):
                raise ValueError("Evidence shape outside its original bounds")


def validate_room_trace(result, sheet):
    shape = {"area":("polygon", 3), "outline":("polygon", 3), "point":("point", 1),
             **dict.fromkeys(("wall", "gap", "bridge", "threshold", "door"),("line",2))}
    ids = set()
    for region in result:
        if (region["status"] not in {"closed", "candidate", "open", "unstable", "unresolved"}
                or region["origin"] not in {"selection", "drawing_text", "model"} or not region["observation"]):
            raise ValueError("Invalid room trace observation")
        kinds = [m["kind"] for m in region["marks"]]
        if (kinds.count("point") != 1 or kinds.count("area") != int(region["status"] == "closed")
                or kinds.count("outline") != int(region["status"] == "candidate")
                or ("bridge" in kinds) != (region["status"] == "candidate")):
            raise ValueError("Unbound interior geometry")
        for mark in region["marks"]:
            key, minimum = shape[mark["kind"]]
            rings = [[mark[key]]] if key == "point" else [mark[key], *mark.get("holes", [])]
            x,y,X,Y = mark["bbox"]
            if (mark["id"] in ids or not mark["text"] or any(len(ring) < minimum for ring in rings)
                    or not (0 <= x < X <= sheet["width"] and 0 <= y < Y <= sheet["height"])
                    or not all(len(p)==2 and x<=p[0]<=X and y<=p[1]<=Y for ring in rings for p in ring)):
                raise ValueError("Room trace geometry outside its original frame")
            ids.add(mark["id"])
        recognition = region.get("recognition")
        if recognition:
            validate_recognition(recognition, sheet, ids)


def validate_recognition(result, sheet, ids):
    candidates = result["candidates"]
    entity = result.get("selected_id")
    if (result["status"] not in {"proposal", "unresolved"} or not result["reason"]
            or (entity is not None) != (result["status"]=="proposal")
            or (entity and sum(p["mark"]["id"]==entity and not p["shares_anchors"] for p in candidates)!=1)):
        raise ValueError("Unbound room proposal")
    validate_room_marks([p["mark"] for p in candidates]+result["marks"],sheet,ids)
    if entity:
        from shapely.geometry import Point, Polygon

        mark = next(p["mark"] for p in candidates if p["mark"]["id"]==entity)
        if (result["polygon"]!=mark["polygon"] or result.get("holes",[])!=mark.get("holes",[])
                or not Polygon(mark["polygon"],mark.get("holes",[])).covers(Point(result["used_point"]))):
            raise ValueError("Selected room and displayed contour differ")
    anchor, = [m["point"] for m in result["marks"] if m["kind"]=="room_anchor"]
    if anchor!=result["used_point"]:
        raise ValueError("Displayed point differs from the room analysis anchor")
    if not (set(result.get("superseded_doors",[])) <= ids):
        raise ValueError("Unbound opening reference")
    marks = {mark["id"]:mark for mark in result["marks"]}
    seen = set()
    for check in result.get("opening_checks",[]):
        jambs = check["jambs"]
        confirmed = check["status"] == "confirmed"
        expected = (["opening_band"] + ["opening_jamb" if found else "opening_jamb_missing" for found in jambs]
                    + ["native_threshold" if confirmed else "opening_unresolved"])
        references = check["mark_ids"]
        if (check["id"] in seen or check["status"] not in {"confirmed","unresolved"} or not check["label"]
                or len(jambs)!=2 or any(type(found) is not bool for found in jambs) or len(check["jamb_names"])!=2
                or check["source"] not in {"junction","checked_opening"}
                or check["door_evidence"] not in {None,"earlier_swing","local_swing"}
                or (confirmed and (not all(jambs) or not check["door_evidence"]))
                or not all(key.startswith(check["id"]+".") for key in references)
                or [marks.get(key,{}).get("kind") for key in references] != expected):
            raise ValueError("Unbound opening inspection evidence")
        seen.add(check["id"])


def validate_room_marks(marks,sheet,ids):
    keys = {"room_proposal":"polygon", "room_inventory":"polygon", "scan_wall":"line", "scan_gap":"line",
            "native_threshold":"line", "native_wall":"line", "native_gap":"line", "native_weak":"line",
            "room_anchor":"point", "room_origin":"point", "room_label":None,
            "opening_band":"polygon", "opening_jamb":"point", "opening_jamb_missing":"point", "opening_unresolved":"line"}
    for mark in marks:
        if mark["id"] in ids or mark["kind"] not in keys or not mark["text"]:
            raise ValueError("Unbound room proposal mark")
        ids.add(mark["id"])
        bbox = mark["bbox"]
        x,y,X,Y = bbox
        if not (0<=x<X<=sheet["width"] and 0<=y<Y<=sheet["height"]):
            raise ValueError("Room proposal outside the original sheet")
        key = keys[mark["kind"]]
        rings = ([mark[key],*mark.get("holes",[])] if key in {"polygon","line"}
                 else [[mark[key]]] if key else [])
        minimum = {"polygon":3,"line":2,"point":1,None:0}[key]
        if any(len(r)<minimum or not all(len(p)==2 and x<=p[0]<=X and y<=p[1]<=Y for p in r) for r in rings):
            raise ValueError("Room proposal shape outside the original frame")


def validate_room_inventory(inventory,sheet):
    if (inventory.get("sheet_sha256")!=sheet["sha256"] or inventory.get("original_size")!=[sheet["width"],sheet["height"]]
            or inventory.get("marks_sha256")!=digest(inventory["marks"])):
        raise ValueError("Room map belongs to another drawing")
    validate_room_marks(inventory["marks"],sheet,set())


def same_opening(first, second):
    """The room-facing sill and the checked doorway can be two readings of one opening."""
    a,b = first
    c,d = second
    length, width = math.dist(a,b),math.dist(c,d)
    if not length or not width:
        return False
    u,v = [(q-p)/length for p,q in zip(a,b)],[(q-p)/width for p,q in zip(c,d)]
    if abs(sum(x*y for x,y in zip(u,v))) < .97:
        return False
    center,other = [(x+y)/2 for x,y in zip(a,b)],[(x+y)/2 for x,y in zip(c,d)]
    return math.dist(center,other) <= .43*max(length,width)


class DrawingGrounding:
    """Reuse readers across questions on one immutable, full-resolution drawing."""

    def __init__(self, sheet, path, *, use_ocr=True, junction_model=None, room_pixels=False):
        self.sheet = sheet
        self.path = Path(path)
        data = self.path.read_bytes()
        if hashlib.sha256(data).hexdigest() != sheet["sha256"]:
            raise ValueError("Grounding image differs from the source drawing")
        self.image = Image.open(io.BytesIO(data))
        if self.image.size != (sheet["width"], sheet["height"]):
            self.image.close()
            raise ValueError("Grounding image size differs from the source frame")
        self.reader = LocalTextReader(data, sheet_sha256=sheet["sha256"]) if use_ocr and LocalTextReader.available() else None
        self.dimensions = dimension_crop_reader(self.reader) if self.reader else None
        self.walls = None
        self.junction_model = junction_model
        self.room_pixels = room_pixels or junction_model is not None
        self.room_recognition = None
        self.known_room_labels = []
        self.room_text_scan = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.image.close()
        if self.reader:
            self.reader.image.close()

    def inventory(self):
        labels = [*self.known_room_labels,*(self.room_text_scan or [])]
        marks = self.room_recognition.inventory(labels)
        return {"sheet_sha256":self.sheet["sha256"],"original_size":list(self.image.size),
                "marks":marks,"marks_sha256":digest(marks)}

    def trace(self, question, response, assessment, *, prior=None):
        context = question.get("context") or {}
        if "selection_point_px" in context and (context.get("sheet_sha256") != self.sheet["sha256"]
                or context.get("original_size") != list(self.image.size)):
            raise ValueError("The geometry selection belongs to a different drawing or frame")
        added = [m for m in (assessment or {}).get("marks",[]) if m["origin"]=="local_tesseract_crop"
                 and m["role"]=="context"]
        self.known_room_labels.extend(added)
        if self.room_pixels and self.reader and self.room_text_scan is None and ROOM_WORDS.search(question["question"]):
            self.room_text_scan = [hit for _,name in ROOM_TERMS for hit in self.reader.locate(name)]
        labels = [*self.known_room_labels,*(self.room_text_scan or [])]
        anchors = room_query(question, assessment, response, self.reader.locate if self.reader else None,
                             boxes=True, known=labels if self.room_pixels else ())
        if not anchors:
            return []
        doors = []
        if assessment and assessment["status"] == "verified":
            doors = [m["line"] for m in assessment["marks"] if m["role"] == "door" and m.get("line")]
        lang = question.get("lang","de")
        matches = [{k:v for k,v in r.items() if k!="recognition"} for r in (prior or [])]
        if (len(matches)==len(anchors) and all(
                next(m["point"] for m in r["marks"] if m["kind"]=="point")==list(anchor[0])
                for r,anchor in zip(matches,anchors,strict=True))):
            tracks = matches
        else:
            if self.walls is None:
                try:
                    self.walls = SheetWalls(self.image)
                except ImportError:
                    return []
            tracks = self.walls.inspect([a[:3] for a in anchors],doors,lang)
        if not self.room_pixels:
            return tracks
        if self.room_recognition is None:
            from room_recognition import RoomRecognition
            self.room_recognition = RoomRecognition(self.image,self.junction_model)
        by_point = {tuple(anchor[0]):anchor[3] for anchor in anchors}
        result = []
        possible_neighbors = [[(a+C)/2,(b+D)/2] for hit in labels for a,b,C,D in [hit["bbox"]]]
        for i, region in enumerate(tracks,1):
            point = next(m["point"] for m in region["marks"] if m["kind"]=="point")
            baseline = next((m for m in region["marks"] if m["kind"] in {"area","outline"}),None)
            recognition = self.room_recognition.inspect(point, label_bbox=by_point.get(tuple(point)),
                                                        neighbors=[*[a[0] for a in anchors if list(a[0])!=point], *possible_neighbors],
                                                        opening_lines=doors,baseline=baseline,lang=lang,prefix=f"R{i}",
                                                        inspect_openings=True)
            native_sills = [m["line"] for m in recognition["marks"] if m["kind"]=="native_threshold"]
            recognition["superseded_doors"] = [m["id"] for m in region["marks"]
                                               if m["kind"] in {"door","threshold"}
                                               and any(same_opening(m["line"],sill) for sill in native_sills)]
            result.append({**region,"recognition":recognition})
        return result

    def assess(self, question, response, archived=None):
        if (response.get("status") == "error" or response.get("answer_origin") == "raw_fallback"
                or ("coordinates" not in response and not response.get("evidence"))):
            return None
        if (response.get("source_sha256") != self.sheet["sha256"] or response.get("coordinates") != "image_pixels"
                or [response.get("width"), response.get("height")] != list(self.image.size)):
            raise ValueError("Model evidence does not belong to this drawing")
        lang = question.get("lang", "de")
        decision = decide_answer(question, response, crop_reader=self.dimensions)
        if decision:
            readings = decision.get("readings", [])
            return {"status":decision["status"], "answer":decision["answer"], "reason":decision["reason"],
                    "marks":readings, "primary_ids":[m["id"] for m in readings], "context_ids":decision["source_ids"]}
        opening = ground_opening(question["question"], response, self.sheet, image_path=self.path,
                                 reader=self.reader, lang=lang)
        if opening:
            primary = [m["id"] for m in opening["marks"] if m["role"] == "door" and opening["status"] == "verified"]
            return {"status":opening["status"], "answer":opening["answer"], "reason":opening["observation"],
                    "marks":opening["marks"], "primary_ids":primary, "context_ids":opening["context_ids"],
                    "method":opening["method"]}
        found = self.reader.for_response(response, archived=archived) if self.reader else archived
        text = ground_sources(response, found, lang=lang, question=question) if found else {}
        if not text.get("marks"):
            return None
        status = text.get("status") or ("text" if text["primary_ids"] else "model")
        return {"status":status, "answer":text.get("answer") or response["answer"], "reason":text["summary"],
                "marks":text["marks"], "primary_ids":[] if status=="clarify" else text["primary_ids"], "context_ids":[]}
