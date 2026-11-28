"""Check room topology and the OCR-free entry point over the original raster."""

import hashlib
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw
from shapely.geometry import Polygon, box

from drawing_grounding import validate_room_trace
from room_trace import SheetWalls
from view import selected_room


def plan(*, caption=False, opening=False, missing=False):
    image = Image.new("RGB", (980,760), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((262,252,682,512),outline="black",width=11)
    draw.line((469,252,469,512),fill="black",width=12)
    if caption:
        draw.text((345,373),"OFFICE",fill="black")
        draw.text((544,373),"OFFICE",fill="black")
    if opening:
        draw.rectangle((460,339,478,384),fill="white")
    if missing:
        draw.rectangle((305,245,446,273),fill="white")
    return image


def inspect(image, *points, doors=()):
    return SheetWalls(image).inspect([(p,"","selection") for p in points],doors,"en")


def outline(result):
    mark = next(m for m in result["marks"] if m["kind"] in {"area","outline"})
    return Polygon(mark["polygon"], mark.get("holes", []))


class RoomTrace(unittest.TestCase):
    def test_wall_faces_locate_separate_untitled_rooms(self):
        left, right = inspect(plan(),(347,381),(548,381))
        self.assertEqual([t["status"] for t in (left,right)],["closed","closed"])
        self.assertFalse(outline(left).intersects(outline(right)))
        expected = box(273,263,463,501)
        actual = outline(left)
        self.assertGreater(actual.intersection(expected).area/actual.union(expected).area,.93)
        tagged = inspect(plan(caption=True), (347,381))[0]
        self.assertGreater(outline(tagged).intersection(actual).area / actual.union(outline(tagged)).area,.97)

    def test_gap_is_a_hypothesis_and_missing_wall_cannot_assert_an_area(self):
        result, = inspect(plan(opening=True), (347,381))
        self.assertNotIn("area", [m["kind"] for m in result["marks"]])
        if result["status"]=="candidate":
            self.assertTrue(any(m["kind"]=="bridge" for m in result["marks"]))
        result, = inspect(plan(missing=True), (347,381))
        self.assertEqual(result["status"],"open")

    def test_verified_threshold_stays_across_the_opening_and_attaches_at_both_ends(self):
        one, two = inspect(plan(opening=True), (347,381),(548,381), doors=[((469,340),(469,383))])
        self.assertEqual([t["status"] for t in (one,two)],["closed","closed"])
        self.assertFalse(outline(one).intersects(outline(two)))
        for result in (one,two):
            threshold, = [m for m in result["marks"] if m["kind"]=="threshold"]
            self.assertLess(abs(threshold["line"][0][0]-469),12)
            self.assertTrue(threshold["line"][0][1] <= 344 < 379 <= threshold["line"][1][1])

    def test_point_export_uses_original_drawing_with_ocr_entirely_off(self):
        with tempfile.TemporaryDirectory() as folder:
            image,json_file,html = [Path(folder)/name for name in ("plan.png","point.json","review.html")]
            plan().save(image)
            context = {"selection_point_px":[347,381], "original_size":[980,760],
                       "sheet_sha256":hashlib.sha256(image.read_bytes()).hexdigest()}
            json_file.write_text(json.dumps({"context":context}), encoding="utf-8")
            with patch("drawing_grounding.LocalTextReader.available", side_effect=AssertionError("OCR called")):
                selected_room(image,json_file,html)
            packet = json.loads(re.search(rb'<script id="dataset" type="application/json">(.*?)</script>',
                                          html.read_bytes(),re.S)[1])
            question, = packet["questions"]
            self.assertEqual(question["marks"],[])
            trace, = question["room_trace"]
            self.assertEqual(trace["status"],"closed")
            self.assertEqual(next(m["point"] for m in trace["marks"] if m["kind"]=="point"),[347,381])
            validate_room_trace([trace],packet["sheets"][0])
            with self.assertRaises(ValueError):
                validate_room_trace([{**trace,"status":"open"}],packet["sheets"][0])
            context["sheet_sha256"] = "a"*64
            json_file.write_text(json.dumps({"context":context}), encoding="utf-8")
            with self.assertRaises(ValueError):
                selected_room(image,json_file,html)


if __name__ == "__main__":
    unittest.main()
