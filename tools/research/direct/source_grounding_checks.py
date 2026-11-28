"""Source binding, physical count ambiguity and a real OCR run on a new raster."""
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageFont

from source_grounding import LocalTextReader, _dimension_span, ground_sources, prepare_ocr


ARCHIVE = Path(__file__).resolve().parents[3] / ".brain/free-agent/20261124"


def response(reader, answer, kind, evidence):
    return dict(answer=answer, width=reader.width, height=reader.height, source_sha256=reader.sheet_sha256,
                coordinates="image_pixels", model_disposition="answered", evidence=evidence,
                claims=[dict(id="C1", kind=kind, text=answer, evidence_ids=[s["id"] for s in evidence])])


def mark(i, text, role, box):
    return dict(id=f"E{i}", text=text, role=role, bbox=box)


@unittest.skipUnless((ARCHIVE / "text-anchors.json").is_file(),
                     "Historical OCR archive is not distributed")
class OriginalSources(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = json.loads((ARCHIVE/"text-anchors.json").read_bytes())

    def unpack(self, data):
        return prepare_ocr(data, packet_sha256=self.archive["packet_sha256"],
                           raw_report_sha256=self.archive["applies_to_raw_sha256"])

    def test_archive_is_bound_to_revision_query_pixels_and_run(self):
        self.assertEqual(len(self.unpack(self.archive)), 40)
        for field in ("packet_sha256", "applies_to_raw_sha256"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.unpack({**self.archive, field:"f"*64})
        bad = deepcopy(self.archive)
        bad["provenance"]["revision"] = "later"
        with self.assertRaises(ValueError):
            self.unpack(bad)
        bad = deepcopy(self.archive)
        bad["rows"][0]["evidence"][0]["bbox"][0] += 1
        with self.assertRaises(ValueError):
            self.unpack(bad)

    def test_archive_query_echo_does_not_verify_dimension_punctuation(self):
        row = self.unpack(self.archive)["Q04"]
        m = mark(1, '49\'-10"', "dimension", [1660,5024,2805,5102])
        resp = dict(source_sha256=row["sheet_sha256"], width=row["width"], height=row["height"],
                    coordinates="image_pixels", answer=m["text"], evidence=[m],
                    claims=[dict(id="C1", kind="measure", text=m["text"], evidence_ids=["E1"])])
        result = ground_sources(resp, row)
        self.assertEqual(result["primary_ids"], [])
        self.assertEqual(len(result["marks"]), 1)
        other = {**resp, "source_sha256":"0"*64}
        with self.assertRaises(ValueError):
            ground_sources(other, row)
        row["evidence"][0].update(read_text="49.10", read_source="local_tesseract_crop")
        self.assertEqual(ground_sources(resp, row)["primary_ids"], [])

    def test_counted_objects_remain_distinct_from_label_inventory(self):
        row = self.unpack(self.archive)["Q02"]
        duplicate = [2300,4440,2780,4750]
        items = [mark(i, "OFFICE (near stairs)", "item", duplicate) for i in (1,2)]
        resp = dict(source_sha256=row["sheet_sha256"], width=row["width"], height=row["height"],
                    coordinates="image_pixels", answer="Two offices.", evidence=items,
                    claims=[dict(id="C1", kind="count", text="Two offices.", evidence_ids=["E1","E2"])])
        result = ground_sources(resp, row, lang="en")
        self.assertEqual(result["primary_ids"], ["O1","O2"])
        self.assertIn("labels", result["answer"])
        for change in ("duplicate", "incomplete", "conflicting_count", "already_located"):
            r, item = deepcopy(row), deepcopy(resp)
            if change == "duplicate":
                r["evidence"][1]["bbox"] = r["evidence"][0]["bbox"]
            if change == "incomplete":
                r["searches"][0]["status"] = "incomplete"
            if change == "conflicting_count":
                item["answer"] = "3"
            if change == "already_located":
                for i, hit in enumerate(r["evidence"]):
                    item["evidence"][i]["bbox"] = hit["bbox"]
            with self.subTest(change=change):
                self.assertEqual(ground_sources(item, r)["primary_ids"], [])

    def test_single_location_asks_which_literal_unless_selected_or_qualified(self):
        row = self.unpack(self.archive)["Q01"]
        items = [mark(1, "OFFICE (text label)", "target", [2500,4450,2800,4750]),
                 mark(2, "Office room boundary", "target", [2400,4400,2900,4800])]
        resp = dict(source_sha256=row["sheet_sha256"], width=row["width"], height=row["height"],
                    coordinates="image_pixels", answer="It is in the lower right.", evidence=items,
                    claims=[dict(id="C1", kind="location", text="It is in the lower right.", evidence_ids=["E1","E2"])])
        choice = ground_sources(resp, row, question={"question":"Zeig mir das Büro.", "context":None})
        self.assertEqual(choice["status"], "clarify")
        self.assertEqual([m["use"] for m in choice["marks"]], ["candidate","candidate"])
        self.assertEqual(len(choice["primary_ids"]), 2)
        for question, context in (("Show me the office.", {"selection_text":"upper one"}),
                                  ("Zeig mir die Büros.", None), ("Show me the offices.", None),
                                  ("Show me the east office.", None), ("List all offices.", None)):
            with self.subTest(question=question):
                result = ground_sources(resp, row, question=question, context=context)
                self.assertNotIn("status", result)
                self.assertEqual(result["primary_ids"], [])

    def test_dimension_span_requires_one_adjoining_line_and_two_matching_end_marks(self):
        box = (190,100,270,127)
        for style in ("dot", "tick", "plain", "one_end", "parallel", "broken", "interior_mark"):
            image = Image.new("L", (480,260), 255)
            d = ImageDraw.Draw(image)
            d.line((62,134,405,134),fill=0,width=2)
            for i,cx in enumerate((80,390)):
                d.line((cx,104,cx,154),fill=0,width=2)
                if style=="tick":
                    d.line((cx-9,143,cx+9,125),fill=0,width=3)
                elif style!="plain" and not (style=="one_end" and i):
                    d.ellipse((cx-7,127,cx+7,141),fill=0)
            if style=="parallel":
                d.line((80,153,390,153),fill=0,width=2)
            if style=="broken":
                d.rectangle((305,130,326,142),fill=255)
            if style=="interior_mark":
                d.line((148,102,148,157),fill=0,width=2)
                d.ellipse((141,127,155,141),fill=0)
            for vertical in (False,True):
                test_image = image.transpose(Image.Transpose.TRANSPOSE) if vertical else image
                test_box = (box[1],box[0],box[3],box[2]) if vertical else box
                with self.subTest(style=style, vertical=vertical):
                    got = _dimension_span(test_image, test_box)
                    if style not in ("dot","tick"):
                        self.assertIsNone(got)
                        continue
                    self.assertIsNotNone(got)
                    (left,y),(right,Y) = [p[::-1] if vertical else p for p in got["line"]]
                    self.assertLessEqual(abs(left-80)+abs(right-390),2)
                    self.assertEqual((y,Y),(134,134))

    @unittest.skipUnless(LocalTextReader.available(), "Requires local Tesseract")
    def test_fresh_image_native_read_and_cache(self):
        image = Image.new("RGB",(860,450),"white")
        label = "STUDIO"
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=43)
        for pos in ((80,65),(470,245)):
            draw.text(pos, label, fill="black", font=font)
        draw.text((140,355), "75 cm", fill="black",font=font)
        data = BytesIO()
        image.save(data, "PNG")
        reader = LocalTextReader(data.getvalue(), sheet_sha256=sha256(data.getvalue()).hexdigest())
        items = [mark(i, label, "item", [445,225,690,310]) for i in (1,2)]
        resp = response(reader, "2", "count", items)
        first = ground_sources(resp, reader.for_response(resp))
        self.assertEqual([m["use"] for m in first["marks"]], ["count_labels"]*2)
        self.assertLess(first["marks"][0]["bbox"][2], first["marks"][1]["bbox"][0])
        dim = response(reader, "75 cm", "measure", [mark(1, "75 cm", "dimension", [120,410,340,440])])
        second = ground_sources(dim, reader.for_response(dim))
        self.assertEqual([m["use"] for m in second["marks"]], ["printed_value"])
        self.assertIn("75", second["marks"][0]["text"])
        self.assertLess(second["marks"][0]["bbox"][3], 410)
        with patch.object(reader, "_ocr", side_effect=AssertionError("Repeated whole-sheet OCR")):
            self.assertEqual(len(reader.locate(label)),2)
        with self.assertRaises(ValueError):
            LocalTextReader(data.getvalue(), sheet_sha256="0"*64)


if __name__ == "__main__":
    unittest.main()
