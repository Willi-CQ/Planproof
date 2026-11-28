"""Check vector marks and source identity in the actual PDF coordinate frame."""
import hashlib
import json
import re
from pathlib import Path
import sys
import tempfile
import unittest

import pymupdf as pdf

from review_pdf import BLUE, EDITORIAL, GREEN, ORANGE, PILOT, ROOM_COLORS, ROOT, Detail, OpeningComparison, add_original, add_question, draw_detail, room_review_marks
from view import model_question


class PDFSources(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        original = Path(folder.name) / "sheet.jpg"
        with pdf.open() as blank:
            page = blank.new_page(width=100, height=200)
            page.draw_rect((0,0,53,49),color=None,fill=(.02,.2,.75))
            page.get_pixmap().save(original)
        self.sheet = dict(id="test", path=str(original), width=100, height=200,
                          sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
                          url="https://www.loc.gov/")
        self.originals = pdf.open()
        self.addCleanup(self.originals.close)
        self.original = self.originals[add_original(self.originals, self.sheet)]

    def test_wrong_model_source_keeps_original_position_and_comparison_is_separate(self):
        with pdf.open() as doc:
            model_box, ocr_box = [4, 12, 24, 36], [51, 93, 85, 162]
            for header, box, color, prefix in (("model", model_box, ORANGE, ""),
                                               ("comparison", ocr_box, BLUE, "V")):
                add_question(doc, self.original, self.sheet, header, ["<p>Question</p>"], [dict(bbox=box)], color, prefix)
            add_question(doc, self.original, self.sheet, "no source", ["<p>Missing</p>"], [], ORANGE)
            self.assertEqual(len(set(p.get_images()[0][0] for p in doc)),1)
            for index, (box, label) in enumerate(((model_box, "1"), (ocr_box, "V1"))):
                page = doc[index]
                transform = page.get_image_info()[0]["transform"]
                expected = pdf.Rect(box[0]/100, box[1]/200, box[2]/100, box[3]/200) * pdf.Matrix(transform)
                outlines = [p["rect"] for p in page.get_drawings() if p["width"] and abs(p["width"]-1.4) < .001]
                self.assertEqual(len(outlines), 1)
                self.assertLess(max(abs(a-b) for a,b in zip(outlines[0], expected)), .02)
                self.assertIn(label, page.get_text().splitlines())
            self.assertFalse(any(p["width"] and abs(p["width"]-1.4) < .001 for p in doc[2].get_drawings()))

    def test_focused_page_draws_original_polygon_on_crop_and_locates_crop_on_sheet(self):
        with pdf.open() as doc:
            question, answer = "Is it < 10 m?", "6 m & 4 cm."
            mark = dict(id="E1",bbox=[10,20,40,60], polygon=[[10,20],[40,55],[10,60]])
            add_question(doc,self.original,self.sheet,"Model",["<p>Is it &lt; 10 m?</p>","<p>6 m &amp; 4 cm.</p>"],
                         [mark],ORANGE,focus_label="Model sources")
            page=doc[0]
            self.assertIn(question,page.get_text())
            self.assertIn(answer,page.get_text())
            self.assertEqual(len(page.get_image_info()),2)
            image=page.get_image_info()[0]
            project=pdf.Matrix(image["transform"])
            outline, = [d for d in page.get_drawings() if abs((d["width"] or 0)-1.4)<.001]
            mark_path=outline["items"]
            self.assertEqual(len(mark_path),3)
            for line, point in zip(mark_path, mark["polygon"]):
                self.assertLess(abs(line[1]-pdf.Point(point[0]/100,point[1]/200)*project),.02)
            add_question(doc,self.original,self.sheet,"Empty",[],[],ORANGE,focus_label="Model sources")
            self.assertEqual(len(doc[1].get_image_info()),1)

    def test_overlapping_citations_keep_both_boxes_and_readable_numbers(self):
        with pdf.open() as doc:
            mark = {"bbox": [15, 20, 25, 30]}
            add_question(doc, self.original, self.sheet, "overlap", ["<p>Question</p>"], [mark, mark], ORANGE)
            page = doc[0]
            outlines = [p["rect"] for p in page.get_drawings() if p["width"] and abs(p["width"]-1.4) < .001]
            self.assertEqual(len(outlines), 2)
            self.assertEqual(outlines[0], outlines[1])
            labels = {word[4]: pdf.Rect(word[:4]) for word in page.get_text("words") if word[4] in {"1", "2"} and word[1] < 680}
            self.assertEqual(set(labels), {"1", "2"})
            self.assertFalse(labels["1"].intersects(labels["2"]))

    def test_detail_shows_same_edge_crop_twice_with_only_second_outlined(self):
        mark = dict(id="test",text="Edge",role="target",bbox=[0, 10, 40, 52])
        with pdf.open() as doc:
            page = doc.new_page(width=1000,height=710)
            draw_detail(page,self.original,Detail(1,mark),55,ORANGE,"")
            images = page.get_image_info(xrefs=True)
            self.assertEqual(len(images),2)
            self.assertEqual(images[0]["xref"],images[1]["xref"])
            matrices = [pdf.Matrix(img["transform"]) for img in images]
            rect = pdf.Rect(0,.05,.4,.26)
            boxes = [p["rect"] for p in page.get_drawings() if p["width"] and abs(p["width"]-1.15)<.001]
            self.assertEqual(len(boxes),1)
            self.assertLess(max(abs(a-b) for a,b in zip(boxes[0],rect*matrices[1])),.02)
            pix = page.get_pixmap()
            for matrix in matrices:
                inside = pdf.Point(.23,.18)*matrix
                outside = pdf.Point(.53,.33)*matrix
                sample = pix.pixel(round(inside.x),round(inside.y))
                self.assertGreater(sample[2]-sample[0],100)
                self.assertGreater(min(pix.pixel(round(outside.x),round(outside.y))),235)
            self.assertIn("Modellrahmen",page.get_text())

    def test_polygon_outline_keeps_its_vertices_inside_the_same_crop(self):
        mark=dict(id="k",text="Kandidat",bbox=[10,20,40,60],polygon=[[10,20],[40,55],[10,60]])
        with pdf.open() as doc:
            page = doc.new_page(width=1000,height=710)
            draw_detail(page,self.original,Detail(1,mark),55,GREEN,"K")
            matrix=pdf.Matrix(page.get_image_info()[1]["transform"])
            outlines=[p for p in page.get_drawings() if p["width"] and abs(p["width"]-1.15)<.001]
            self.assertEqual(len(outlines),1)
            line = outlines[0]["items"][0]
            self.assertEqual(line[0],"l")
            self.assertLess(abs(line[1]-pdf.Point(.1,.1)*matrix),.02)
            self.assertLess(abs(line[2]-pdf.Point(.4,.275)*matrix),.02)

    def test_first_claim_controls_comparison_even_when_later_claim_has_better_sources(self):
        r = {"claims":[{"evidence_ids":["E1"]},{"evidence_ids":["E2"]}],
             "evidence":[{"id":"E1","bbox":[1,2,10,11]},{"id":"E2","bbox":[18,20,90,100]}]}
        ocr = {"evidence":[{"id":"foo","model_source_ids":["E2"],"bbox":[20,21,50,51]}]}
        c = OpeningComparison.for_question("Where?", r, ocr, None)
        self.assertEqual(c.model,[r["evidence"][0]])
        self.assertFalse(c.ocr)
        r["claims"][0]["evidence_ids"] = []
        editorial={"observation":"Manual comparison","evidence":[{"bbox":[30,30,45,45]}]}
        c = OpeningComparison.for_question("Where?",r,ocr,None,editorial)
        with pdf.open() as doc:
            page = doc.new_page(width=1000,height=710)
            c.render(page,self.original)
            self.assertEqual(len(page.get_image_info()),2)
            shapes=[p for p in page.get_drawings() if p["width"] and abs(p["width"]-1.2)<.001]
            self.assertEqual(len(shapes),1)
            self.assertTrue(all(abs(a-b)<.001 for a,b in zip(shapes[0]["color"],EDITORIAL)))
            self.assertIn("Modellfundstelle fehlt",page.get_text())


def check_diagnostic_packet(path):
    """Verify every saved crop against the model and independent pixel coordinates."""
    folder = ROOT / ".brain/free-agent/20261124"
    model = json.loads((folder/"vision-evidence.json").read_bytes())["rows"]
    records = {}
    by_q = {r["id"]:r["response"] for r in model}
    editorial_path = ROOT / ".brain/free-agent/20261125/visual-review.json"
    reviews = {r["id"]:r for r in json.loads(editorial_path.read_bytes())["rows"]} if editorial_path.exists() else {}
    for row in model:
        records[(row["id"],"model")] = row["response"]["evidence"]
    for kind, filename in (("ocr","text-anchors.json"),("contour","outline-checks.json")):
        for row in json.loads((folder/filename).read_bytes())["rows"]:
            if row["evidence"]:
                records[(row["id"],kind)] = row["evidence"]
    sides = {"model":"Modellrahmen","ocr":"OCR-Rahmen","contour":"Vergleichskontur"}
    with pdf.open(path) as doc:
        toc = doc.get_toc()
        assert [item[1].split()[0] for item in toc if item[0] == 1] == [r["id"] for r in model]
        sections = set()
        for i,(level,title,start) in enumerate(toc):
            kind = "model" if level==1 else "ocr" if "Schriftzugsuche" in title else "contour"
            key = (title.split()[0], kind)
            assert key not in sections
            sections.add(key)
            marks = records[key]
            count, stop = 0, toc[i+1][2]-1 if i+1<len(toc) else len(doc)
            for page_nr in range(start-1,stop):
                page=doc[page_nr]
                shapes=[drawing for drawing in page.get_drawings()
                        if drawing["width"] and abs(drawing["width"]-1.15)<.001]
                images=page.get_image_info()
                if level==1 and page_nr==start-1:
                    qid = key[0]
                    response=by_q[qid]
                    first = set(response["claims"][0]["evidence_ids"]) if response["claims"] else set()
                    model_marks = [m for m in marks if m["id"] in first]
                    checks = [(m,color) for layer,color in (("ocr",BLUE),("contour",GREEN))
                              for m in records.get((qid,layer),[]) if first.intersection(m["model_source_ids"])]
                    panels = [[]]
                    if model_marks:
                        panels.append([(m,ORANGE) for m in model_marks])
                        if checks:
                            panels.append(checks)
                    elif qid in reviews:
                        panels.append([(m,EDITORIAL) for m in reviews[qid]["evidence"]])
                        assert "Modellfundstelle fehlt" in page.get_text()
                    else:
                        panels = []
                        assert "Bildvergleich fehlt" in page.get_text()
                    top_marks = [p for p in page.get_drawings() if p["width"] and abs(p["width"]-1.2)<.001]
                    assert len(top_marks)==sum(map(len,panels)),(title,len(top_marks))
                    n=0
                    for panel, overlays in enumerate(panels):
                        img=images[panel]
                        assert img["width"]==images[0]["width"] and img["height"]==images[0]["height"]
                        # Every side uses exactly the same full-resolution source and zoom.
                        assert all(abs(a-b)<.02 for a,b in zip(img["transform"][:4],images[0]["transform"][:4]))
                        for mark,color in overlays:
                            outline=top_marks[n]
                            n+=1
                            assert all(abs(a-b)<.001 for a,b in zip(outline["color"],color))
                            x,y,X,Y=mark["bbox"]
                            expected=pdf.Rect(x/img["width"],y/img["height"],X/img["width"],Y/img["height"]) * pdf.Matrix(img["transform"])
                            assert max(abs(a-b) for a,b in zip(outline["rect"],expected))<.05,(title,mark)
                            assert expected.y1 < 330, (title, expected)
                    images=images[len(panels):]
                assert len(images)==1+2*len(shapes), (title,page_nr,len(images))
                assert page.get_text().splitlines().count(sides[kind])==len(shapes), (title,page_nr)
                for j,shape in enumerate(shapes):
                    image=images[2*j+2]
                    mark=marks[count]
                    box=pdf.Rect(mark["bbox"])
                    unit=pdf.Rect(box.x0/image["width"],box.y0/image["height"],
                                  box.x1/image["width"],box.y1/image["height"])
                    expected=unit * pdf.Matrix(image["transform"])
                    assert max(abs(a-b) for a,b in zip(shape["rect"],expected))<.05, (title,mark["id"],shape["rect"],expected)
                    assert expected.y1 < doc[page_nr].rect.y1-24, (title,page_nr)
                    count+=1
            assert count==len(marks), (key,count,len(marks))
        assert sections==set(records)
        print(f"{len(doc)} Seiten, {len(model)} geprüfte Einstiege. Alle {sum(map(len,records.values()))} zusätzlichen Belegpaare in Originalkoordinaten geprüft.")


def check_model_packet(path):
    html = path.with_name("PlanProof-Antworten.html").read_bytes()
    data = json.loads(re.search(rb'<script id="dataset" type="application/json">(.*?)</script>',html,re.S)[1])
    visible = {q["id"]:q for q in data["questions"]}
    rows = json.loads((ROOT/".brain/free-agent/20261124/vision-evidence.json").read_bytes())["rows"]
    sheets={sheet["id"]:sheet for sheet in json.loads((PILOT/"sheets.json").read_bytes())}
    notes={r["id"]:r for r in json.loads((ROOT/".brain/free-agent/20261125/visual-review.json").read_bytes())["rows"]}
    totals=0
    verified={}
    with pdf.open(path) as doc:
        toc=doc.get_toc()
        sections=[s for s in toc if s[0]==1]
        assert [s[1] for s in sections]==[f"{r['id']}   {r['question']}" for r in rows]
        assert sum(s[0]==2 for s in toc)==len(notes)+sum(bool(q.get("assessment")) + len(q.get("room_trace", []))
                                                       for q in visible.values())
        for i,(level,title,start) in enumerate(toc):
            if level==1:
                row=next(r for r in rows if r["id"]==title.split()[0])
                room_index=0
            sheet=sheets[row["sheet_id"]]
            q=model_question(row,row,sheet)
            display = visible[row["id"]]
            assessment = display.get("assessment")
            geometry = level==2 and title.startswith("Raumgrenze · ")
            model_section = title == "Ursprünglicher Modellvorschlag" or (
                level==1 and (not assessment or assessment["status"]=="model"))
            if model_section:
                marks, color = q["marks"], ORANGE
                expected = [q["question"],q["answer"],"Begründung am Plan"]
            elif level==1:
                primary = [m for m in assessment["marks"] if m["id"] in assessment["primary_ids"]]
                marks = primary or assessment["marks"]+[m for m in q["marks"] if m["id"] in assessment["context_ids"]]
                color = GREEN if primary else BLUE
                expected = [q["question"],display["answer"],"Begründung am Plan",assessment["reason"]]
            elif title == "Zusätzliche Schriftfunde":
                marks, color = assessment["marks"], BLUE
                expected = [assessment["reason"]]
            elif geometry:
                trace = display["room_trace"][room_index]
                room_index += 1
                marks, color = room_review_marks(trace), GREEN
                observation = trace.get("recognition",{}).get("reason",trace["observation"])
                expected = ["Raumgrenze am Original",observation]
                if any(m["kind"]=="opening_jamb" for m in marks):
                    expected.append("Beide Pfosten geprüft")
            else:
                assert title == "Sichtprüfung am Original"
                marks, color = notes[row["id"]]["evidence"], EDITORIAL
                expected = [notes[row["id"]]["observation"]]
            last=toc[i+1][2]-1 if i+1<len(toc) else len(doc)
            pages=[doc[n] for n in range(start-1,last)]
            text=" ".join(" ".join(p.get_text(flags=pdf.TEXTFLAGS_TEXT & ~pdf.TEXT_PRESERVE_LIGATURES) for p in pages).split())
            for value in expected:
                assert " ".join(value.split()) in text,(row["id"],value,text)
            if not geometry:
                for mark in marks:
                    assert mark["id"] in text and mark["text"] in text,(row["id"],mark)
            page=pages[0]
            images=page.get_image_info(xrefs=True)
            assert len(images)==(2 if marks else 1) and len({img["xref"] for img in images})==1
            image=images[0]
            xref=image["xref"]
            if xref not in verified:
                verified[xref]=hashlib.sha256(doc.extract_image(xref)["image"]).hexdigest()
            assert verified[xref]==sheet["sha256"]
            assert [image["width"],image["height"]]==[sheet["width"],sheet["height"]]
            assert page.rect.contains(pdf.Rect(images[-1]["bbox"]))
            project=pdf.Matrix(image["transform"])
            drawing_paths = page.get_drawings()
            drawn=[d for d in drawing_paths if abs((d["width"] or 0)-1.4)<.001]
            paths=[m for m in marks if not geometry or "point" not in m]
            assert len(drawn)==len(paths),row["id"]
            if geometry:
                circles=[d["rect"] for d in drawing_paths if d["items"] and d["items"][0][0]=="c"]
                for mark in marks:
                    if "point" not in mark:
                        continue
                    x,y=mark["point"]
                    measure=pdf.Point(x/image["width"],y/image["height"]) * project
                    assert any(abs(rect.tl + (rect.br-rect.tl)*.5-measure)<.1 for rect in circles),(row["id"],mark)
            for mark,outline in zip(paths,drawn):
                assert all(abs(a-b)<.001 for a,b in zip(outline["color"],ROOM_COLORS.get(mark.get("kind"),color)))
                if geometry and (mark["kind"] in {"outline","bridge","gap","scan_gap","native_gap","native_weak"} or mark.get("provisional")):
                    assert outline["dashes"] != "[] 0" and outline["fill"] is None
                if geometry and mark["kind"] in {"area","room_proposal"}:
                    fill = outline if outline["fill"] is not None else next(
                        d for d in drawing_paths if d["type"]=="f" and d["seqno"]==outline["seqno"]-1
                        and d["rect"]==outline["rect"])
                    assert fill["fill_opacity"] < .5 and all(abs(a-b)<.001 for a,b in zip(fill["fill"],GREEN))
                points=mark.get("line") or mark.get("polygon")
                if points:
                    xs,ys=zip(*points)
                    box=pdf.Rect(min(xs),min(ys),max(xs),max(ys))
                else:
                    box=pdf.Rect(mark["bbox"])
                expected=pdf.Rect(box.x0/image["width"],box.y0/image["height"],
                                  box.x1/image["width"],box.y1/image["height"]) * project
                assert max(abs(a-b) for a,b in zip(outline["rect"],expected))<.05,(row["id"],mark)
                if model_section:
                    totals+=1
        assert totals==77 and len(verified)==8
        print(f"{len(doc)} Seiten, {len(verified)} Originalbilder und {totals} Modellmarkierungen geprüft.")


if __name__ == "__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--packet":
        check_model_packet(Path(sys.argv[2]))
    elif len(sys.argv)==3 and sys.argv[1]=="--diagnostic-packet":
        check_diagnostic_packet(Path(sys.argv[2]))
    else:
        unittest.main()
