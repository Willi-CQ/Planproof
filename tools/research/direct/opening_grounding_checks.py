"""Regression cases for source-bound door evidence, including blocked paths."""

import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from PIL import Image, ImageDraw

from opening_grounding import _find_openings, ground_opening
from source_grounding import LocalTextReader
from visual_evidence import validate_response

ROOT = Path(__file__).resolve().parents[3]


def floorplan(
    *, blocked=False, furniture=False, arc=True, leaf=True, intervening=False, twin=False, rotation=False
):
    image = Image.new("L", (800, 520), 255)
    pen = ImageDraw.Draw(image)
    rooms = [[120, 240, 175, 266], [617, 234, 678, 259]]
    pen.rectangle((55, 55, 745, 465), outline=0, width=4)
    positions = [146, 290] if twin else [210]
    if not furniture:
        pen.rectangle((394, 55, 402, 465), fill=20)
    for y in positions:
        radius = 74
        if not furniture:
            pen.rectangle((394, y, 402, y + radius), fill=255)
        if arc:
            pen.arc((402 - radius, y - radius, 402 + radius, y + radius), 0, 90, fill=35, width=2)
        if leaf:
            pen.line((402, y, 402 + radius, y), fill=20, width=3)
    if blocked:
        pen.rectangle((394, 55, 402, 465), fill=20)
    if intervening:
        pen.line((270, 55, 270, 465), fill=0, width=2)
    if rotation:
        image = image.transpose(Image.Transpose.TRANSPOSE)
        rooms = [[y, x, Y, X] for x, y, X, Y in rooms]
    return SimpleNamespace(image=image, width=image.width, height=image.height), rooms


class DoorTests(unittest.TestCase):
    def frames(self, **options):
        reader, boxes = floorplan(**options)
        found, _ = _find_openings(reader, boxes)
        return [m for supported, m in found if supported]

    def test_original_and_transposed_door(self):
        for rotate in (False, True):
            with self.subTest(rotation=rotate):
                frames = self.frames(rotation=rotate)
                self.assertEqual(len(frames), 1, frames)
                x, y, X, Y = frames[0]["bbox"]
                if rotate:
                    x, y, X, Y = y, x, Y, X
                self.assertTrue(x < 412 and X > 460 and y < 222 and Y > 267, frames)

    def test_opening_needs_swing_leaf_and_wall_interruption(self):
        for options in ({"blocked": True}, {"furniture": True}, {"leaf": False}, {"arc": False}):
            with self.subTest(**options):
                self.assertEqual(self.frames(**options), [])

    def test_intervening_wall_and_ambiguity(self):
        self.assertEqual(self.frames(intervening=True), [])
        self.assertGreaterEqual(len(self.frames(twin=True)), 2)

    def test_attribute_question_and_missing_evidence(self):
        self.assertIsNone(ground_opening("How wide is the door from the lab to storage?", {}, {}))
        result = ground_opening("Is there a door from the lab to storage?", {"answer": "No."}, {}, lang="en")
        self.assertEqual(result["status"], "unresolved")
        self.assertFalse(result["marks"])

    def test_different_source_rejected(self):
        stream = io.BytesIO()
        floorplan()[0].image.save(stream, "PNG")
        reader = LocalTextReader(stream.getvalue())
        response = {
            "answer": "lab",
            "source_sha256": "b" * 64,
            "coordinates": "image_pixels",
            "evidence": [
                {"id": "e1", "role": "target", "bbox": [12, 12, 30, 30], "text": "lab"},
                {"id": "e2", "role": "target", "bbox": [55, 55, 89, 89], "text": "foyer"},
            ],
        }
        with self.assertRaises(ValueError):
            ground_opening(
                "Is there a door between lab and foyer?",
                response,
                {"sha256": reader.sheet_sha256, "width": reader.width, "height": reader.height},
                reader=reader,
            )

    @unittest.skipUnless(LocalTextReader.available(), "local OCR unavailable")
    @unittest.skipUnless((ROOT / "research_notes/broad_pilot/sheets.json").is_file()
                         and (ROOT / ".brain/free-agent/20261124/vision-evidence.json").is_file(),
                         "Historical drawing/response archive is not distributed")
    def test_archived_questions_against_original_pixels(self):
        sheets = {
            s["id"]: s for s in json.loads((ROOT / "research_notes/broad_pilot/sheets.json").read_bytes())
        }
        rows = json.loads((ROOT / ".brain/free-agent/20261124/vision-evidence.json").read_bytes())["rows"]
        # Review-only targets for the two previously examined drawings.
        references = {"Q07": ([2220, 2530, 2335, 2635], 2), "Q11": ([4535, 2703, 4829, 2971], 1)}
        for row in rows:
            qid = row["id"]
            if qid not in references:
                continue
            with self.subTest(qid=qid):
                sheet = sheets[row["sheet_id"]]
                path = ROOT / sheet["path"]
                if not path.is_file():
                    self.skipTest("Local original drawing unavailable")
                response = validate_response(
                    row["response"],
                    sheet_sha256=sheet["sha256"],
                    original_size=(sheet["width"], sheet["height"]),
                    question=row["question"],
                )
                result = ground_opening(row["question"], response, sheet, image_path=path, lang=row["lang"])
                self.assertEqual(result["status"], "verified")
                self.assertEqual([m["role"] for m in result["marks"]], ["door", "context", "context"])
                opening = result["marks"][0]
                self.assertTrue(all(type(v) is float for v in opening["bbox"]))
                self.assertTrue(all(type(v) is float for point in opening["line"] for v in point))
                box, leaves = references[qid]
                self.assertEqual(opening["leaves"], leaves)
                x, y, X, Y = opening["bbox"]
                a, b, c, d = box
                intersection = max(0, min(c, X) - max(a, x)) * max(0, min(d, Y) - max(b, y))
                self.assertGreater(intersection / ((c - a) * (d - b) + (X - x) * (Y - y) - intersection), 0.53)
                # Counterfactual: the same room labels and location proposals
                # survive, but a continuous wall now closes the original opening.
                closures = {"Q07": (2225, 2529, 2281, 2635), "Q11": (4752, 2712, 4798, 2960)}
                with Image.open(path) as original:
                    closed = original.convert("L")
                ImageDraw.Draw(closed).rectangle(closures[qid], fill=20)
                reader = SimpleNamespace(image=closed, width=closed.width, height=closed.height)
                rooms = [mark["bbox"] for mark in result["marks"] if mark["role"] == "context"]
                found, _ = _find_openings(reader, rooms)
                self.assertFalse(any(ok for ok, _ in found))


if __name__ == "__main__":
    unittest.main()
