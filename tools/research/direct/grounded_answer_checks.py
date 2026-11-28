"""Behavioral and original-raster checks for evidence-sensitive answer selection."""
import json
from pathlib import Path
import unittest

from PIL import Image, ImageDraw, ImageFont

from calculation_trace import FT
from grounded_answer import _exact_sides, _long_side, decide_answer, dimension_crop_reader
from source_grounding import tesseract_executable
from visual_evidence import validate_response


ROOT = Path(__file__).resolve().parents[3]


def response(kind, answer, *sources):
    marks = [dict(id=f"E{i}", role=role, text=text) for i, (role, text) in enumerate(sources, 1)]
    return dict(answer=answer, evidence=marks, claims=[dict(kind=kind, evidence_ids=[m["id"] for m in marks])])


class AnswerTests(unittest.TestCase):
    def test_comparison_uses_nonoverlapping_printed_intervals(self):
        q = {"lang":"en", "question":"Which room is shorter?"}
        r = response("compare", "B", ("dimension","Room A dimensions"), ("dimension","Room B dimensions"))
        readings = {
            "E1":{"name":"Room A","interval":(5, 6),"display":"5–6 m","bbox":[10,10,80,50],"ocr_lines":[]},
            "E2":{"name":"Room B","interval":(9,10),"display":"9–10 m","bbox":[80,20,150,65],"ocr_lines":[]},
        }
        def decide():
            return decide_answer(q, r, crop_reader=lambda mark: readings[mark["id"]])
        self.assertEqual(decide()["answer"], "Room A is shorter.")
        self.assertEqual([d["model_source_ids"] for d in decide()["readings"]], [["E1"],["E2"]])
        readings["E2"]["interval"] = (6,7)
        self.assertEqual(decide()["status"], "partial")
        readings["E2"].update(interval=(9,10), bbox=[30,20,85,55])
        self.assertEqual(decide()["status"], "partial")
        self.assertEqual(decide_answer(q,r)["status"], "partial")

    def test_uncertain_or_conflicting_numeric_ocr(self):
        a = """18'-9 1/2"x 9-2" """
        b = """8'-9 1/2"x 9-2" """
        self.assertEqual(_long_side([a,a])[-1], "18–19 ft")
        self.assertIsNone(_long_side([a,a,b]))
        self.assertIsNone(_long_side([a]))
        self.assertIsNone(_long_side(['6"-3"x2"', '6"-3"x2"']))
        self.assertEqual(_long_side(["300 cm x 4 m", "300 cm x 4 m"]), (4,4,"4 m"))
        self.assertIsNone(_exact_sides([a,a]))
        self.assertIsNone(_exact_sides(["4 m x 5 m","4 m x 6 m"]))

    def test_verified_rectangle_and_unsupported_footprint(self):
        q = {"lang":"en", "question":"What would the Studio rectangle cost at $3 per square foot?"}
        r = response("calculate", "$19", ("target","Studio"), ("dimension","4 ft"), ("dimension","5 ft"))
        fact = dict(name="Studio", bbox=[2,3,80,25], sides_m=(4*FT,5*FT), ocr_lines=["4 ft x 5 ft"])
        d = decide_answer(q,r,crop_reader=lambda mark: fact)
        self.assertEqual((d["answer"],d["status"]), ("$60","derived"))
        self.assertEqual(d["readings"][0]["bbox"], fact["bbox"])
        self.assertEqual(decide_answer(q,r)["status"], "partial")
        q["question"] = "What would the parking rectangle cost at $3 per square foot?"
        self.assertEqual(decide_answer(q,r,crop_reader=lambda mark: fact)["status"], "partial")

    @unittest.skipUnless(tesseract_executable(), "local Tesseract required")
    def test_new_metric_raster_comparison_and_cost(self):
        image = Image.new("L", (1000,240), 255)
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=35)
        for x, name, pair in [(40,"Bay A","2 m x 3 m"), (530,"Bay B","4 m x 7 m")]:
            draw.text((x,28), name, font=font, fill=0)
            draw.text((x,70), pair, font=font, fill=0)
        reader = dimension_crop_reader(image)
        r = response("compare","Bay A", ("dimension","Bay A dimensions"),("dimension","Bay B dimensions"))
        r["evidence"][0]["bbox"] = [18,14,320,135]
        r["evidence"][1]["bbox"] = [495,14,820,135]
        d = decide_answer({"lang":"en","question":"Which bay is longer?"},r,crop_reader=reader)
        self.assertEqual(d["answer"], "Bay B is longer.")
        for question in ("Which is longer, Bay A or Bay B?", "Is Bay B longer than Bay A?",
                         "Between Bay A and Bay B, which is longer?"):
            with self.subTest(question=question):
                self.assertEqual(decide_answer({"lang":"en","question":question},r,crop_reader=reader)["status"], "derived")
        for question in ("Which store is longer?", "Which bay is longer, Bay A or Bay C?",
                         "Which bay has the longer route to the exit?", "Is Bay B 12 feet longer than Bay A?",
                         "Which is longer, the pipe in Bay A or the pipe in Bay B?"):
            with self.subTest(question=question):
                self.assertEqual(decide_answer({"lang":"en","question":question},r,crop_reader=reader)["status"], "partial")
        r = response("calculate","6 €", ("target","Bay B"), ("dimension","1 m"), ("dimension","2 m"))
        r["evidence"][0]["bbox"] = [495,14,820,135]
        q = {"lang":"en","question":"What does the Bay B rectangle cost at €3 per square metre?"}
        d = decide_answer(q,r,crop_reader=reader)
        self.assertEqual((d["status"],d["answer"]), ("derived","€84"))
        # Computation works from the printed pair even if the model supplied no operands.
        r = response("calculate", "unbekannt", ("target","Bay B"))
        r["evidence"][0]["bbox"] = [495,14,820,135]
        q = {"lang":"de","question":"Was kostet das Rechteck Bay B bei 2,50 Euro pro Quadratmeter?"}
        self.assertEqual(decide_answer(q,r,crop_reader=reader)["answer"], "70 €")
        q["question"] = "Was kostet das Rechteck Bay B bei 2 € oder 3 €?"
        self.assertEqual(decide_answer(q,r,crop_reader=reader)["status"], "partial")

    def test_clarify_only_without_selection(self):
        q = {"lang":"de", "question":"Was ist das für ein Raum?"}
        r = response("attribute","Blatt 1", ("target","Floor Plan"))
        self.assertEqual(decide_answer(q,r)["status"], "clarify")
        self.assertIsNone(decide_answer({**q, "context":{"selection_text":"am Treppenhaus"}},r))

    def test_engineering_intervention_vs_reading_a_label(self):
        q = {"lang":"en", "question":"Could we remove this wall?"}
        r = response("measure","Use the existing beam.",("dimension","10 in"))
        d = decide_answer(q,r)
        self.assertEqual(d["status"], "partial")
        self.assertNotIn("10",d["answer"])
        q["question"] = "What is the size of the beam shown?"
        r["answer"] = "10 in"
        self.assertIsNone(decide_answer(q,r))

    def test_reader_from_another_sheet_is_rejected(self):
        def reader(mark):
            self.fail("wrong sheet was read")
        reader.sheet_sha256 = "other"
        with self.assertRaisesRegex(ValueError, "different drawing"):
            decide_answer({"lang":"de","question":"Was?"},{"source_sha256":"sheet"},crop_reader=reader)


@unittest.skipUnless((ROOT / ".brain/free-agent/20261124/vision-evidence.json").is_file()
                     and (ROOT / "research_notes/broad_pilot/sheets.json").is_file(),
                     "Historical drawing/response archive is not distributed")
class ArchivedInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = json.loads((ROOT/".brain/free-agent/20261124/vision-evidence.json").read_bytes())
        cls.rows = {r["id"]:r for r in raw["rows"]}
        cls.sheets = {s["id"]:s for s in json.loads((ROOT/"research_notes/broad_pilot/sheets.json").read_bytes())}

    def decide(self, qid, reader=None):
        r = self.rows[qid]
        v = validate_response(r["response"], sheet_sha256=r["sheet_sha256"],
                              original_size=r["original_size"], question=r["question"])
        return decide_answer(r,v,crop_reader=reader)

    def test_recorded_decisions_and_previous_successes(self):
        for q in ("Q13","Q15","Q17","Q27","Q28","Q36"):
            with self.subTest(q=q):
                self.assertEqual(self.decide(q)["status"],"partial")
        for q in ("Q18","Q25","Q39"):
            with self.subTest(q=q):
                self.assertEqual(self.decide(q)["status"],"clarify")
        self.assertEqual(self.decide("Q09")["status"],"estimate")
        self.assertIn("300",self.decide("Q09")["answer"])
        self.assertIn("313.3",self.decide("Q09")["reason"])
        for q in ("Q22","Q30","Q34","Q37"):
            with self.subTest(q=q):
                self.assertIsNone(self.decide(q))

    def test_live_ocr_of_dimension_labels(self):
        s = self.sheets[self.rows["Q15"]["sheet_id"]]
        path = ROOT/s["path"]
        if not path.is_file() or not tesseract_executable():
            self.skipTest("original raster and local Tesseract required")
        reader = dimension_crop_reader(path, sheet_sha256=s["sha256"])
        result = self.decide("Q15", reader)
        self.assertEqual(result["status"], "derived")
        self.assertIn("No.2", result["answer"])
        self.assertEqual(len(result["readings"]),2)
        for mark in result["readings"]:
            self.assertEqual(mark["origin"],"local_dimension_ocr")
            self.assertGreaterEqual(len(mark["ocr_lines"]),2)
        r = self.rows["Q15"]
        changed = dict(r, question="Welcher Heizraum ist länger?")
        same_marks = validate_response(r["response"], sheet_sha256=r["sheet_sha256"], original_size=r["original_size"],
                                       question=changed["question"])
        self.assertEqual(decide_answer(changed,same_marks,crop_reader=reader)["status"], "partial")


if __name__ == "__main__":
    unittest.main()
