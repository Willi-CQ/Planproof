"""Export the visual review to PDF, with vector citations on the full original JPEGs."""
import argparse
import hashlib
import json
from dataclasses import dataclass
from html import escape
from pathlib import Path

import pymupdf as pdf

from view import PILOT, ROOT, independent_rows, load_system, project_answers
from evidence_explanation import describe_issue
from calculation_trace import area_check


STATES = {
    "model_cited": "Modell nennt Bildquellen · fachlich offen",
    "unsubstantiated": "Antwort visuell unbelegt oder lückenhaft",
    "clarification": "Modell stellt eine Rückfrage",
    "unavailable": "Modell meldet fehlende Angaben",
}
ANSWER_LABELS = {
    "model_answer": "Antwort des Modells",
    "claim_text_fallback": "Einzelaussagen des Modells · Antwortfeld fehlt",
    "raw_fallback": "Unverarbeitete Modellausgabe",
}
ROLES = {"target": "Ziel", "item": "Gezähltes Objekt", "dimension": "Maß", "scale": "Maßstab",
         "value": "Wert", "candidate": "Mögliche Zuordnung"}
WIDTH, HEIGHT = 1000, 710
INK, ORANGE, BLUE, GREEN = (.10, .19, .16), (.67, .25, .04), (.20, .30, .64), (.05,.41,.31)
EDITORIAL = (.52,.16,.45)
ROOM_COLORS = {"point":INK,"area":GREEN,"outline":(.35,.48,.45),"wall":GREEN,
               "gap":(.55,.31,.05),"bridge":(.65,.33,.05),"door":BLUE,"threshold":BLUE,
               "room_anchor":INK,"room_origin":(.40,.47,.52),"room_label":(.40,.47,.52),"room_proposal":GREEN,
               "scan_wall":GREEN,"scan_gap":(.55,.31,.05),"native_threshold":BLUE,
               "native_wall":GREEN,"native_gap":(.55,.31,.05),"native_weak":(.43,.41,.36),"opening_jamb":GREEN}


def room_review_marks(trace):
    recognition = trace.get("recognition")
    if not recognition:
        return trace["marks"]
    shape = [p["mark"] for p in recognition["candidates"] if p["mark"]["id"]==recognition["selected_id"]]
    doors = [m for m in trace["marks"] if m["kind"] in {"door","threshold"}
             and m["id"] not in recognition.get("superseded_doors",[])]
    kinds = {"scan_wall","scan_gap"} if shape else {"native_wall","native_gap","native_weak"}
    checked = {key for c in recognition.get("opening_checks",[]) if c["status"]=="confirmed" for key in c["mark_ids"]}
    visible = [m for m in recognition["marks"] if m["kind"] in kinds | {"room_anchor","room_origin","room_label","native_threshold"}
               or (m["id"] in checked and m["kind"]=="opening_jamb")]
    return [*shape,*visible,*doors]
CSS = """*{font-family:sans-serif;color:#1b332b}body{margin:0}p{margin:0;font-size:11pt}
         h1{font-size:22pt;margin:0}h2{font-size:13pt;margin:0}small{font-size:9pt}"""


def add_original(originals, sheet):
    """The source PDF has exactly one point per original image pixel."""
    data = (ROOT / sheet["path"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != sheet["sha256"]:
        raise ValueError(f"Drawing hash mismatch for {sheet['id']}")
    page = originals.new_page(width=sheet["width"], height=sheet["height"])
    page.insert_image(page.rect, stream=data)
    if page.get_images()[0][2:4] != (sheet["width"], sheet["height"]):
        raise ValueError(f"Drawing size mismatch for {sheet['id']}")
    return page.number


def fit(source, frame):
    scale = min(frame.width / source.width, frame.height / source.height)
    left = frame.x0 + (frame.width - source.width * scale) / 2
    top = frame.y0 + (frame.height - source.height * scale) / 2
    return pdf.Matrix(scale, 0, 0, scale, left - source.x0*scale, top - source.y0*scale)


def draw_geometry(page, mark, project, color, weight, bounds):
    if mark.get("kind") in {"point","room_anchor","room_origin","opening_jamb"}:
        original = mark["kind"] == "room_origin"
        page.draw_circle(pdf.Point(*mark["point"]) * project,3,color=color if original else (1,1,1),
                         fill=None if original else color,width=.8)
        return
    if "polygon" in mark or "line" in mark:
        polygon = "polygon" in mark
        points = [pdf.Point(*p) for p in mark["polygon" if polygon else "line"]]
        rect = pdf.Rect(mark["bbox"]) if "bbox" in mark else bounds
        minimum = 3 if polygon else 2
        if (len(set((p.x,p.y) for p in points)) < minimum or
                any(not (0 <= p.x <= bounds.width and 0 <= p.y <= bounds.height and
                         rect.x0 <= p.x <= rect.x1 and rect.y0 <= p.y <= rect.y1) for p in points)):
            raise ValueError("Invalid drawing geometry")
        path = [p * project for p in (points + [points[0]] if polygon else points)]
        if mark.get("kind") in {"area", "outline", "room_proposal"}:
            shape = page.new_shape()
            shape.draw_polyline(path)
            for ring in mark.get("holes", []):
                shape.draw_polyline([pdf.Point(*p) * project for p in (*ring,ring[0])])
            filled = mark["kind"] != "outline"
            shape.finish(color=color, fill=color if filled else None, fill_opacity=.13, width=weight,
                         even_odd=True, closePath=False, dashes="[5 3] 0" if filled else "[3 4] 0")
            shape.commit()
            return
        for ink, width in (((1,1,1), weight+1.3), (color, weight)):
            page.draw_polyline(path, color=ink, width=width,
                               dashes="[5 4] 0" if mark.get("kind") in {"gap", "bridge", "scan_gap", "native_gap", "native_weak"}
                               or mark.get("provisional") else None)
        if "seed_px" in mark:
            seed = pdf.Point(*mark["seed_px"]) * project
            page.draw_circle(seed, 2.5, color=(1,1,1), fill=color, width=.8)
    else:
        rect = pdf.Rect(mark["bbox"]) * project
        page.draw_rect(rect, color=(1, 1, 1), width=weight+1.3)
        page.draw_rect(rect, color=color, width=weight)


def draw_sheet(page, sheet, original, marks, color, number_prefix, model_context, top=54):
    frame = pdf.Rect(22, top, 597, HEIGHT - 30)
    project = fit(original.rect, frame)
    page.show_pdf_page(frame, original.parent, original.number)
    annotations = [(f"M{n}", mark, ORANGE) for n,mark in model_context]
    annotations.extend((number_prefix + str(n), mark, color) for n,mark in enumerate(marks,1))
    draw_marks(page, original, frame, project, annotations)


def mark_bounds(mark):
    if "bbox" in mark:
        return pdf.Rect(mark["bbox"])
    xs, ys = zip(*(mark.get("polygon") or mark["line"]))
    return pdf.Rect(min(xs), min(ys), max(xs), max(ys))


def draw_marks(page, original, frame, project, annotations):
    anchors = []
    for label, mark, ink in annotations:
        bounds = mark_bounds(mark)
        rect = bounds * project
        draw_geometry(page, mark, project, ink, 1.4, original.rect)
        if mark.get("kind") in ROOM_COLORS:
            continue
        anchor = pdf.Point(*mark["line"][0]) * project if mark.get("line") else rect.top_left
        anchors.append((label,anchor,ink))
    occupied = []
    for label, anchor, ink in anchors:
        preferred = pdf.Point(max(frame.x0+7, min(anchor.x, frame.x1-7)), max(frame.y0+7, anchor.y-7))
        badge = preferred
        if any(abs(badge-p) < 15 for p in occupied):
            offsets = ((dx, dy) for dx in range(-8, 9) for dy in range(-8, 9))
            for dx, dy in sorted(offsets, key=lambda v: v[0]**2 + v[1]**2):
                candidate = preferred + pdf.Point(dx*16, dy*16)
                if not (frame.x0+7 <= candidate.x <= frame.x1-7 and frame.y0+7 <= candidate.y <= frame.y1-7):
                    continue
                if all(abs(candidate-p) >= 15 for p in occupied):
                    badge = candidate
                    page.draw_line(badge, anchor, color=(1, 1, 1), width=1.9)
                    page.draw_line(badge, anchor, color=ink, width=.8)
                    break
        occupied.append(badge)
        page.draw_circle(badge, 7, color=(1, 1, 1), fill=ink, width=.6)
        dx = pdf.get_text_length(label, fontname="hebo", fontsize=8) / 2
        page.insert_text((badge.x-dx, badge.y+2.8), label, fontsize=8, fontname="hebo", color=(1, 1, 1))


@dataclass(frozen=True)
class Detail:
    number: int
    mark: dict


@dataclass
class OpeningComparison:
    question: str
    model: list
    ocr: list
    contours: list
    editorial: dict | None

    @classmethod
    def for_question(cls, question, response, ocr, contours, editorial=None):
        claims = response.get("claims", [])
        first_ids = set(claims[0]["evidence_ids"]) if claims else set()
        model = [m for m in response["evidence"] if m["id"] in first_ids]
        def linked(record):
            return [m for m in (record or {}).get("evidence", [])
                    if first_ids.intersection(m.get("model_source_ids", []))]
        return cls(question, model, linked(ocr), linked(contours), editorial)

    def render(self, page, original):
        area = pdf.Rect(22, 51, WIDTH-22, 180)
        spare, _ = page.insert_htmlbox(area, f"<h1>{escape(self.question)}</h1>", css=CSS)
        y = area.y1-spare+4
        review_marks = (self.editorial or {}).get("evidence", [])
        if not self.model and not review_marks:
            page.insert_text((23,y+11), "Bildvergleich fehlt: Der ersten Aussage ist keine zeichnbare Modellfundstelle zugeordnet.",
                             fontname="hebo", fontsize=11, color=INK)
            return y+29

        controls = [(m,BLUE) for m in self.ocr] + [(m,GREEN) for m in self.contours]
        panels = [("Originalausschnitt", [])]
        if self.model:
            panels.append(("Modellmarkierung", [(m,ORANGE) for m in self.model]))
        if controls:
            panels.append(("Werkzeugvergleich", controls))
        if review_marks and not self.model:
            panels.append(("Redaktionelle Sichtprüfung", [(m,EDITORIAL) for m in review_marks]))
        bounds = pdf.Rect()
        for _,marks in panels:
            for mark,_ in marks:
                bounds |= pdf.Rect(mark["bbox"])
        dx, dy = max(20,bounds.width*.13), max(20,bounds.height*.13)
        context = pdf.Rect(bounds.x0-dx,bounds.y0-dy,bounds.x1+dx,bounds.y1+dy) & original.rect
        width = (WIDTH-44-(len(panels)-1)*12) / len(panels)
        for i,(caption, marks) in enumerate(panels):
            left = 22+i*(width+12)
            page.insert_text((left,y+11), caption, fontsize=11, fontname="hebo", color=INK)
            frame = pdf.Rect(left,y+17,left+width,y+175)
            page.draw_rect(frame, width=.6, color=(.8,.84,.82), fill=(.97,.98,.97))
            inside = frame + (2,2,-2,-2)
            page.show_pdf_page(inside, original.parent, original.number, clip=context)
            project = fit(context,inside)
            for mark, color in marks:
                draw_geometry(page, mark, project, color, 1.2, original.rect)
        legend = "Orange: vom Modell angegebene Fundstelle" if self.model else "Modellfundstelle fehlt.    Violett: nachträglich am Original eingezeichnete Sichtprüfung."
        if self.ocr:
            legend += "     Blau: Treffer der separaten Schriftzugsuche"
        if self.contours:
            legend += "     Grün: geometrischer Konturvorschlag"
        if not controls and self.model:
            legend += "     Für diese Modellfundstelle liegt kein Werkzeugtreffer vor."
        page.insert_text((22,y+189), legend, fontsize=9, color=INK)
        if review_marks and not self.model:
            rect = pdf.Rect(22,y+193,WIDTH-22,y+300)
            spare,_ = page.insert_htmlbox(rect, f"<p>{escape(self.editorial['observation'])}</p>", css=CSS)
            return rect.y1-spare+9
        return y+202


def detail_title(detail, prefix):
    mark = detail.mark
    role = {"V":"OCR-Schriftzug","K":"Konturkandidat"}.get(prefix, ROLES.get(mark.get("role"), "Modellfundstelle"))
    return f"<p><b>{prefix}{detail.number} · {escape(mark['text']) or 'Ohne Beschriftung'}</b> · {role}</p>"


def draw_detail(page, original, detail, y, color, prefix):
    mark = detail.mark
    h = detail_title(detail, prefix)
    # Reserve the measured title and two aligned views as one unbroken card.
    top = pdf.Rect(623, y, WIDTH-23, HEIGHT-36)
    spare, _ = page.insert_htmlbox(top, h, css=CSS, scale_low=1)
    if spare < 0:
        raise ValueError(f"Source label does not fit the page: {mark['id']}")
    y = top.y1 - spare + 3
    box = pdf.Rect(mark["bbox"])
    dx, dy = max(24, box.width * .4), max(24, box.height * .4)
    context = pdf.Rect(box.x0-dx, box.y0-dy, box.x1+dx, box.y1+dy) & original.rect
    frames = (pdf.Rect(623,y,794,y+101), pdf.Rect(806,y,WIDTH-23,y+101))
    shape_label = {"V": "OCR-Rahmen", "K": "Vergleichskontur"}.get(prefix, "Modellrahmen")
    for caption, frame in zip(("Original", shape_label), frames):
        page.draw_rect(frame, width=.5, color=(.82,.85,.82), fill=(.97,.98,.97))
        view = pdf.Rect(frame.x0+2, frame.y0+2, frame.x1-2, frame.y1-2)
        page.show_pdf_page(view, original.parent, original.number, clip=context)
        if frame == frames[1]:
            draw_geometry(page, mark, fit(context, view), color, 1.15, original.rect)
        page.insert_text((frame.x0,frame.y1+11),caption,fontsize=8.5,color=INK)
    return frames[0].y1 + 22


def add_question(doc, original, sheet, header, sections, marks, color, number_prefix="", model_context=(), opening=None,
                 focus_label=None, focus_context=()):
    def new_page(first=False):
        page = doc.new_page(width=WIDTH, height=HEIGHT)
        page.draw_rect((0, 0, WIDTH, 37), color=None, fill=INK)
        page.insert_text((22, 24), header, fontname="hebo", fontsize=13, color=(1, 1, 1))
        top = opening.render(page, original) if first and opening else 54
        page.draw_line((606, top), (606, HEIGHT-30), color=(.80, .84, .82))
        if focus_label and marks:
            draw_focused_sheet(page, original, marks, color, focus_label, top, focus_context)
        else:
            draw_sheet(page, sheet, original, marks, color, number_prefix, model_context, top)
        page.insert_text((22, HEIGHT-13), "Originalzeichnung: Library of Congress", color=INK, fontsize=9)
        page.insert_link({"kind": pdf.LINK_URI, "from": pdf.Rect(21, HEIGHT-24, 220, HEIGHT-7), "uri": sheet["url"]})
        page.insert_text((WIDTH-65, HEIGHT-13), f"Seite {page.number + 1}", color=INK, fontsize=9)
        return page, top

    first = len(doc) + 1
    page, y = new_page(first=True)
    for html in sections:
        if isinstance(html, Detail):
            # The complete pair must remain on one page, including wrapped titles.
            title = pdf.Story(detail_title(html, number_prefix), user_css=CSS)
            _, occupied = title.place(pdf.Rect(623, 0, WIDTH-23, HEIGHT))
            if y + occupied[3] + 132 > HEIGHT - 36:
                page, y = new_page()
            y = draw_detail(page, original, html, y, color, number_prefix)
            continue
        if y > HEIGHT-80:
            page, y = new_page()
        bottom = HEIGHT - 36
        column = pdf.Rect(623, y, WIDTH-23, bottom)
        space, _ = page.insert_htmlbox(column, html, css=CSS, scale_low=1)
        if space < 0:
            if y > 54:
                page, y = new_page()
            column.y0 = y
            space, _ = page.insert_htmlbox(column, html, css=CSS, scale_low=.66)
            if space < 0:
                raise ValueError(f"Text too long for a review page: {header}")
        y = bottom - space + 9
    return first


SEARCH_STATUS = {"one_hit": "ein Schriftzug gefunden", "multiple_hits": "mehrere mögliche Schriftzüge",
                 "no_hit": "kein Treffer", "incomplete": "Suche unvollständig", "reader_error": "Readerfehler"}


def draw_focused_sheet(page, original, marks, color, caption, top, context=()):
    bounds = [mark_bounds(m) for m in (*marks,*context)]
    x, y = min(b.x0 for b in bounds), min(b.y0 for b in bounds)
    X, Y = max(b.x1 for b in bounds), max(b.y1 for b in bounds)
    dx, dy = max(40,(X-x)*.2), max(40,(Y-y)*.2)
    clip = pdf.Rect(x-dx,y-dy,X+dx,Y+dy) & original.rect
    page.insert_text((22,top+10),caption,fontsize=12,fontname="hebo",color=color)
    focus = pdf.Rect(22,top+24,596,440)
    page.show_pdf_page(focus, original.parent, original.number, clip=clip)
    draw_marks(page, original, focus, fit(clip,focus), [(m["id"],m,ROOM_COLORS.get(m.get("kind"),color)) for m in marks])
    page.insert_text((22,475),"Lage des Ausschnitts auf dem Blatt",fontsize=10,color=INK)
    overview = pdf.Rect(22,487,596,HEIGHT-32)
    page.show_pdf_page(overview, original.parent, original.number)
    page.draw_rect(clip * fit(original.rect,overview),color=color,width=.9)


def model_sections(q):
    info = q["explanation"]
    def paragraph(text):
        return "<p>" + escape(text).replace("\n","<br>") + "</p>"
    parts = ["<h1>"+escape(q["question"])+"</h1>"]
    if q.get("context"):
        parts.append(paragraph(q["context"]["selection_text"]))
    parts.extend(["<h2>"+escape(q.get("answer_label","Modellantwort"))+"</h2>",
                  paragraph(q["answer"]),"<h2>Begründung am Plan</h2>"])
    if info["status"]:
        parts.append(paragraph(info["status"]))
    for claim in info["claims"]:
        lines = []
        if claim["statement"] != q["answer"]:
            lines.append(claim["statement"])
        if claim["observation"] or claim["basis"]:
            lines.append(claim["observation"] or claim["basis"])
        if not claim["observation"] and claim["cue"]:
            lines.append(claim["cue"])
        lines.append(" · ".join(claim["refs"]) or "Dieser Aussage ist keine Bildstelle zugeordnet.")
        parts.append(paragraph("\n".join(lines)))
    if q["marks"]:
        parts.append(paragraph("\n".join(f"{m['id']}   {m['text']}   ·   {m['role']}" for m in q["marks"])))
    calc = info["calculation"]
    if calc:
        parts.extend(["<h2>Rechnung aus den markierten Maßen</h2>", paragraph(calc["assumption"]),
                      paragraph("\n".join(calc["steps"]))])
    if info["issues"]:
        parts.extend(["<h2>Grenzen des Belegs</h2>",paragraph("\n".join(info["issues"]))])
    return parts


def export_model(vision, out, editorial=None, independent=None):
    sheet_bytes = (PILOT / "sheets.json").read_bytes()
    question_bytes = (PILOT / "questions.json").read_bytes()
    sheets = json.loads(sheet_bytes)
    questions = json.loads(question_bytes)["questions"]
    packet = hashlib.sha256(sheet_bytes + question_bytes).hexdigest()
    system = load_system(vision, questions, sheets, packet)
    notes = independent_rows(editorial, questions, sheets, packet, model=system, editorial=True)
    displayed_rows = project_answers(system, questions, sheets, packet, independent)
    by_sheet = {s["id"]: s for s in sheets}
    with pdf.open() as doc, pdf.open() as originals:
        source_pages = {s["id"]: add_original(originals, s) for s in sheets}
        toc = []
        for q, displayed in zip(questions, displayed_rows, strict=True):
            original = originals[source_pages[q["sheet_id"]]]
            sheet = by_sheet[q["sheet_id"]]
            header = f"{q['id']}  |  {sheet['id']}  |  {sheet['title']}"
            note = notes.get(q["id"])
            assessment = displayed.get("assessment")
            secondary_ocr = assessment and assessment["status"] == "model"
            if assessment and not secondary_ocr:
                sections = ["<h1>"+escape(q["question"])+"</h1>"]
                if q.get("context"):
                    sections.append("<p>"+escape(q["context"]["selection_text"])+"</p>")
                sections.extend(["<h2>"+escape(displayed["answer_label"])+"</h2>",
                    "<p>"+escape(displayed["answer"])+"</p>", "<h2>Begründung am Plan</h2>",
                    "<p>"+escape(assessment["reason"])+"</p>"])
                evidence = [m for m in assessment["marks"] if m["id"] in assessment["primary_ids"]]
                context = [m for m in assessment["marks"] if m["id"] not in assessment["primary_ids"]]
                context.extend(m for m in displayed["marks"] if m["id"] in assessment["context_ids"])
                marks = evidence or context
                caption = "Automatische Fundstellen" if evidence else "Kontext im Plan"
                sections.extend("<p>"+escape(m["id"]+" · "+m["text"])+"</p>" for m in marks)
                page = add_question(doc,original,sheet,header,sections,marks,GREEN if evidence else BLUE,
                                    focus_label=caption,focus_context=[m for m in assessment["marks"]
                                    if assessment["status"]=="verified" and m["role"]=="context"])
            else:
                page = add_question(doc,original,sheet,header,model_sections(displayed),displayed["marks"],ORANGE,
                                    focus_label="Fundstellen des Modells")
            toc.append([1, f"{q['id']}   {q['question']}", page])
            for trace in displayed.get("room_trace", []):
                title = trace["label"] or "Gewählter Planpunkt"
                status = {"closed":"Geschlossener Konturvorschlag", "candidate":"Konturvorschlag mit offenen Stellen", "open":"Grenze noch offen",
                          "unstable":"Grenze mehrdeutig", "unresolved":"Grenze ungeklärt"}[trace["status"]]
                source = {"selection":"Planauswahl", "drawing_text":"Schriftstelle im Original",
                          "model":"Räumlicher Modellvorschlag"}[trace["origin"]]
                recognition = trace.get("recognition")
                observation = trace["observation"]
                if recognition:
                    status = "Konturvorschlag" if recognition["selected_id"] else "Raumgrenze offen"
                    observation = recognition["reason"]
                sections = ["<h1>Raumgrenze am Original</h1>","<h2>"+escape(title)+"</h2>",
                            "<p>"+escape(status+" · "+observation)+"</p>",
                            "<p>Bezugspunkt · "+escape(source)+"</p>",
                            "<p>Grün · erkannte Begrenzung<br>Blau durchgezogen · Türbeleg<br>Gestrichelt · unsicherer Verlauf</p>"]
                if recognition:
                    selected = next((p["label"] for p in recognition["candidates"]
                                     if p["mark"]["id"]==recognition["selected_id"]),None)
                    if selected:
                        sections.append("<p>Kontur · "+escape(selected)+"</p>")
                    confirmed = [c["label"] for c in recognition.get("opening_checks",[]) if c["status"]=="confirmed"]
                    if confirmed:
                        sections.append("<p>Beide Pfosten geprüft · "+escape(", ".join(confirmed))+"</p>")
                elif trace["agreement"] is not None:
                    comparison = "Lückenlängen" if trace["status"] == "candidate" else "Lesestärken"
                    sections.append(f"<p>Flächenüberlappung bei zwei {comparison} · {trace['agreement']:.0%}</p>")
                page = add_question(doc,original,sheet,header,sections,room_review_marks(trace),GREEN,
                                    focus_label="Prüfung der Raumkontur")
                toc.append([2,"Raumgrenze · "+title,page])
            if secondary_ocr:
                parts = ["<h1>Zusätzliche Schriftfunde</h1>","<p>"+escape(assessment["reason"])+"</p>"]
                parts.extend("<p>"+escape(m["id"]+" · "+m["text"])+"</p>" for m in assessment["marks"])
                page = add_question(doc,original,sheet,header,parts,assessment["marks"],BLUE,
                                    focus_label="Kontext im Plan")
                toc.append([2,"Zusätzliche Schriftfunde",page])
            elif assessment:
                model = {**displayed, "answer":displayed["model_answer"], "answer_label":"Ursprünglicher Modellvorschlag"}
                page = add_question(doc,original,sheet,header,model_sections(model),model["marks"],ORANGE,
                                    focus_label="Fundstellen des Modells")
                toc.append([2,"Ursprünglicher Modellvorschlag",page])
            if note:
                parts = ["<h1>Sichtprüfung am Original</h1>", "<h2>"+escape(q["question"])+"</h2>",
                         "<p>"+escape(note["observation"])+"</p>"]
                if note.get("model_comparison"):
                    parts.append("<p>"+escape(note["model_comparison"])+"</p>")
                parts += ["<p>"+escape(m["id"]+"   "+m["text"])+"</p>" for m in note["evidence"]]
                page = add_question(doc,original,sheet,header,parts,note["evidence"],EDITORIAL,
                                    focus_label="Nachträgliche Sichtprüfung")
                toc.append([2,"Sichtprüfung am Original",page])
        doc.set_toc(toc)
        doc.set_metadata({"title": "PlanProof · Modellantworten", "author": "PlanProof"})
        out.parent.mkdir(parents=True, exist_ok=True)
        pending = out.with_suffix(".pending.pdf")
        doc.save(pending, garbage=4, deflate=True)
    pending.replace(out)


def export_diagnostics(vision, independent, out, contours=None, editorial=None):
    sheet_bytes = (PILOT / "sheets.json").read_bytes()
    question_bytes = (PILOT / "questions.json").read_bytes()
    sheets = json.loads(sheet_bytes)
    questions = json.loads(question_bytes)["questions"]
    packet = hashlib.sha256(sheet_bytes + question_bytes).hexdigest()
    model = load_system(vision, questions, sheets, packet)
    rows = model["rows"]
    comparisons = independent_rows(independent, questions, sheets, packet, model=model)
    outlines = independent_rows(contours, questions, sheets, packet, model=model, contours=True)
    editorial_reviews = independent_rows(editorial, questions, sheets, packet, model=model, editorial=True)
    by_sheet = {s["id"]: s for s in sheets}
    doc = pdf.open()
    originals = pdf.open()
    source_pages = {s["id"]: add_original(originals, s) for s in sheets}
    toc = []
    for q in questions:
        sheet = by_sheet[q["sheet_id"]]
        original = originals[source_pages[sheet["id"]]]
        r = rows[q["id"]]["response"]
        marks = r["evidence"]
        if r["source_sha256"] != sheet["sha256"] or r["coordinates"] != "image_pixels":
            raise ValueError(f"Model citations refer to a different image: {q['id']}")
        legend = {ev["id"]: n for n, ev in enumerate(marks, 1)}
        paragraphs = []
        if q["context"]:
            paragraphs.append(f"<p>Auswahl: {escape(q['context']['selection_text'])}</p>")
        paragraphs.append(f"<h2>{STATES[r['evidence_state']]}</h2>")
        issues = {issue.rsplit(":", 1)[-1] for issue in r["evidence_issues"]}
        if "intervention_requires_engineering_review" in issues:
            paragraphs.append("<p><b>Tragwerksnachweis fehlt.</b> Die markierten Bestandsdetails belegen weder die Freigabe für einen Umbau noch die Eignung eines Ersatzträgers.</p>")
        paragraphs.extend([f"<p><b>{ANSWER_LABELS[r['answer_origin']]}</b></p>",
                           f"<p>{escape(r['answer']) or 'Keine Antwort erzeugt.'}</p>"])
        calculation = area_check(q["question"], r)
        if calculation:
            labels = ", ".join(str(legend[eid]) for eid in calculation["model_source_ids"])
            steps = "<br>".join(escape(step) for step in calculation["steps"])
            paragraphs.extend(["<h2>Rechenkontrolle aus Modellangaben</h2>",
                               f"<p>{escape(calculation['assumption'])}<br><small>Modellfundstellen {labels}</small></p>",
                               f"<p>{steps}</p>"])
        if r["evidence_issues"]:
            paragraphs.append("<h2>Befund der formalen Quellenprüfung</h2>")
            for issue in dict.fromkeys(r["evidence_issues"]):
                scope, sep, _ = issue.partition(":")
                prefix = escape(scope) + " · " if sep else ""
                paragraphs.append(f"<p>{prefix}{escape(describe_issue(issue))}</p>")
        if marks:
            paragraphs.append("<h2>Aussagen und Modellfundstellen</h2>")
            for claim in r["claims"]:
                labels = [str(legend[i]) for i in claim["evidence_ids"]]
                refs = "Fundstellen " + ", ".join(labels) if labels else "Ohne Markierung"
                paragraphs.append(f"<p><b>{escape(claim['id'])}</b> · {escape(claim['text'])}<br><small>{refs}</small></p>")
        else:
            paragraphs.append("<p><b>Keine zeichnbare Modellmarkierung.</b></p>")
        ocr = comparisons.get(q["id"])
        contour = outlines.get(q["id"])
        if ocr:
            searches = ocr.get("searches", [])
            if searches:
                descriptions = [f"{escape(s['query'])} · {escape(SEARCH_STATUS.get(s['status'],s['status']))}" for s in searches]
                paragraphs.append("<p><b>Unabhängige Schriftzugsuche</b><br>" + "<br>".join(descriptions) + "</p>")
            elif "searches" in ocr:
                paragraphs.append("<p>Keine Schriftzugsuche ausgelöst. Die Modellquellen enthielten keinen geeigneten Suchbegriff.</p>")
            if ocr["evidence"]:
                paragraphs.append("<p>Einzelansichten und Suchdetails stehen im Abschnitt „Schriftzugsuche“ dieser Frage.</p>")
        if contour:
            methods = {}
            for attempt in contour.get("attempts", []):
                name = attempt.get("method",contour["method"])
                methods.setdefault(name, []).append(attempt["status"])
            if methods:
                counts = [f"{escape(name)} · {statuses.count('candidate')} von {len(statuses)} Prüfungen mit Kontur"
                          for name, statuses in methods.items()]
                paragraphs.append("<p><b>Geometrische Gegenprüfung</b><br>" + "<br>".join(counts) + "</p>")
            if contour["evidence"]:
                paragraphs.append("<p>Einzelansichten und Startpunkte stehen im Abschnitt „Konturvergleich“ dieser Frage.</p>")
                regions = {}
                for n,ev in enumerate(contour["evidence"],1):
                    if ev.get("region_id") is not None:
                        regions.setdefault((ev.get("method"),ev["region_id"]), []).append(f"K{n}")
                for (_,region), numbers in regions.items():
                    if len(numbers) > 1:
                        paragraphs.append(f"<p><b>{', '.join(numbers)}</b> führen zur selben Blattregion {escape(str(region))}.</p>")
        elif contours:
            paragraphs.append("<p>Keine Geometrieprüfung für diese Frage erfasst.</p>")
        paragraphs.extend(Detail(n, mark) for n, mark in enumerate(marks, 1))
        header = f"PlanProof   /   {q['sheet_id']}   /   {q['id']}   /   Modellantwort"
        opening = OpeningComparison.for_question(q["question"],r,ocr,contour,editorial_reviews.get(q["id"]))
        start = add_question(doc, original, sheet, header, paragraphs, marks, ORANGE, opening=opening)
        toc.append([1, f"{q['id']}   {q['question']}", start])
        for row, title, prefix, color in ((ocr, "Schriftzugsuche", "V", BLUE), (contour, "Konturvergleich", "K", GREEN)):
            if not row or not row["evidence"]:
                continue
            explanation = ("Blau markiert sind unabhängig gefundene Schriftzüge. Mehrere Treffer lassen die Zuordnung offen."
                           if prefix == "V" else "Grün markiert sind geometrisch ermittelte Konturvorschläge. Der grüne Punkt zeigt den Mittelpunkt des ursprünglichen Modellrahmens, mit dem die Kontur abgeglichen wurde. Welche Fläche zum gesuchten Objekt gehört, bleibt fachlich zu prüfen.")
            sections = [f"<h1>{title}</h1>", f"<p>{escape(q['question'])}</p>",
                        f"<p>{escape(row['method'])}</p>", f"<p>{explanation}</p>"]
            model_ids = {eid for ev in row["evidence"] for eid in ev.get("model_source_ids", [])}
            model_context = [(legend[ev["id"]], ev) for ev in marks if ev["id"] in model_ids]
            if model_context:
                sections.append("<p>Orange M-Nummern im Gesamtblatt zeigen die zugehörigen Originalrahmen des Modells.</p>")
            for n, ev in enumerate(row["evidence"], 1):
                if prefix == "K" and not ev.get("polygon"):
                    raise ValueError("Konturkandidat ohne Polygon")
                ids = ev.get("model_source_ids", [])
                if prefix == "K":
                    region = f" · Blattregion {escape(str(ev['region_id']))}" if ev.get("region_id") is not None else ""
                    sections.append(f"<p><b>K{n}</b> · {escape(ev.get('method',row['method']))}{region}</p>")
                if ids:
                    labels = ", ".join(f"M{legend[i]}" for i in ids)
                    sections.append(f"<p><b>{prefix}{n}</b> · Zugeordnete Modellrahmen {labels}</p>")
                for eid, alignment in ev.get("alignment_by_model_source", {}).items():
                    where = "innerhalb" if alignment["ocr_center_inside_model_box"] else f"{alignment['ocr_center_distance_to_model_box_px']:g} Originalpixel außerhalb"
                    sections.append(f"<p><small>Schriftzugmittelpunkt {where} von M{legend[eid]}.</small></p>")
                sections.append(Detail(n,ev))
            start = add_question(doc, original, sheet, f"PlanProof   /   {sheet['id']}   /   {q['id']}   /   {title}",
                                 sections, row["evidence"], color, prefix, model_context)
            toc.append([2, f"{q['id']} · {title}", start])
    doc.set_toc(toc)
    doc.set_metadata({"title": "PlanProof · Modellantworten mit Bildquellen", "author": "PlanProof"})
    out.parent.mkdir(parents=True, exist_ok=True)
    pending = out.with_suffix(".pending.pdf")
    doc.save(pending, garbage=4, deflate=True)
    doc.close()
    originals.close()
    pending.replace(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vision", type=Path, required=True)
    parser.add_argument("--independent", type=Path)
    parser.add_argument("--contours", type=Path)
    parser.add_argument("--editorial", type=Path)
    parser.add_argument("--diagnostics", action="store_true", help="Build the separate annotated comparison packet")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.diagnostics:
        export_diagnostics(args.vision, args.independent, args.out, args.contours, args.editorial)
    elif args.contours:
        parser.error("Contour comparisons require --diagnostics")
    else:
        export_model(args.vision, args.out, args.editorial, args.independent)
