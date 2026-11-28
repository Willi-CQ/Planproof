"""Regression checks through the single-drawing and follow-up entry points."""
import hashlib
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from drawing_grounding import validate_assessment
from view import single_drawing
from vision_worker import selected_crop


class GroundingFlow(unittest.TestCase):
    def test_original_point_survives_followup_crop_and_sheet_change_is_rejected(self):
        image = Image.new("RGB",(1200,900),"white")
        image.putpixel((1000,800),(25,65,170))
        context = {"selection_point_px":[1000,800], "sheet_sha256":"a"*64, "original_size":[1200,900]}
        crop, note = selected_crop(image, context, "a"*64)
        self.assertEqual(crop.getpixel((384,384)),(25,65,170))
        self.assertIn("(833, 889)",note)
        self.assertIsNone(selected_crop(image,{"selection_text":"a named room"},"a"*64))
        for wrong in ({"selection_point_px":[1200,900]}, {"sheet_sha256":"b"*64},{"original_size":[900,1200]}):
            with self.assertRaises(ValueError):
                selected_crop(image,{**context,**wrong},"a"*64)

    def test_single_raw_vision_row_suppresses_unfounded_recommendation_without_ocr(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            image, record, html = folder/"drawing.png", folder/"row.json", folder/"answer.html"
            Image.new("RGB",(250,200),"white").save(image)
            sha = hashlib.sha256(image.read_bytes()).hexdigest()
            raw = {"status":"answered","answer":"Remove the wall.","claims":[{"kind":"attribute",
                   "claim":"Remove the wall.","sources":[{"role":"target","label":"wall","box":[20,20,100,100]}]}]}
            row = {"question":"Can I remove this wall?", "lang":"en", "sheet_sha256":sha, "original_size":[250,200],
                   "response":{"status":"generated","answer":json.dumps(raw),"stop_reason":"eos"}}
            record.write_text(json.dumps(row))
            with patch("drawing_grounding.LocalTextReader.available",return_value=False):
                single_drawing(image, record, html)
            result = json.loads(re.search(rb'<script id="dataset" type="application/json">(.*?)</script>',
                                          html.read_bytes(),re.S)[1])["questions"][0]
            self.assertEqual(result["assessment"]["status"],"partial")
            self.assertIn("structural assessment",result["answer"])
            self.assertEqual(result["model_answer"],"Remove the wall.")
            self.assertEqual(result["marks"][0]["id"],"E1")
            self.assertEqual(result["assessment"]["primary_ids"],[])
            row["sheet_sha256"] = "b"*64
            record.write_text(json.dumps(row))
            with self.assertRaises(ValueError):
                single_drawing(image, record, html)

    def test_off_sheet_and_unbound_drawables_are_rejected(self):
        sheet = {"width":150, "height":150}
        r = {"marks":[{"id":"O1","origin":"ocr","text":"Hall","bbox":[10,20,65,40]}],
             "primary_ids":["O1"],"context_ids":[],"status":"text","answer":"Hall","reason":"Printed label"}
        validate_assessment(r,{},sheet)
        for wrong in ({"primary_ids":["manual"]},{"context_ids":["E2"]},
                      {"marks":[dict(r["marks"][0],line=[[11,25],[70,33]])]}):
            with self.assertRaises(ValueError):
                validate_assessment({**r,**wrong},{},sheet)


if __name__ == "__main__":
    unittest.main()
