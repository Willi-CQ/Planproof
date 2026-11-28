"""Regression checks for independently displayed sources and conditional arithmetic."""
import copy
from fractions import Fraction
import json
from pathlib import Path
import tempfile
import unittest

from calculation_trace import area_check, length
from evidence_explanation import describe_issue
from match_enclosures import contains
from outline_checks import verified_outline
from view import independent_rows


class ArithmeticTests(unittest.TestCase):
    def test_separate_dimensions_and_rate_from_question(self):
        response = {"claims":[{"kind":"calculate","evidence_ids":["one","two"]}],
                    "evidence":[{"id":"one","role":"dimension","text":"48 ft"},{"id":"two","role":"dimension","text":"30 ft"}]}
        check = area_check("A cover costs $2 per square foot. What will it cost?",response)
        self.assertIn("2880 $", check["steps"][-1])
        self.assertEqual(check["model_source_ids"],["one","two"])
        response["evidence"][1]["role"] = "scale"
        self.assertIsNone(area_check("How many square feet?",response))

    def test_mixed_inches_and_no_unlinked_source(self):
        self.assertEqual(length("11′-6 1/2″") / Fraction(3048,10000), 11 + Fraction(13,24))
        self.assertIsNone(length("8'-2/0\""))
        response = {"claims":[{"kind":"area","evidence_ids":["a"]}],"evidence":[
            {"id":"a","role":"dimension","text":"3 m × 250 cm"},{"id":"b","role":"dimension","text":"12 m"}]}
        self.assertIn("7,5 m²",area_check("Wie groß in m²?",response)["steps"][-1])
        self.assertIsNone(area_check("Wie viel m³?",response))


class GeometryTests(unittest.TestCase):
    def test_transformed_contour_contains_verified_seed(self):
        t = {"payload_sha256":"x","payload_width":100,"payload_height":200,"original_width":200,"original_height":600}
        poly = [[20,20],[70,20],[70,60],[20,60],[20,20]]
        response = {"width":100,"height":200,"page":1,"coordinates":"image_pixels","source_sha256":"x",
                    "program":{"op":"locate_room"},"status":"answered","evidence":[{"kind":"room_polygon","polygon":poly}]}
        shape = verified_outline(response,t,(.4,.2))
        self.assertEqual(shape[2],[140,180])
        self.assertTrue(contains(shape,80,120))
        self.assertIsNone(verified_outline(response,t,(.1,.1)))
        with self.assertRaises(ValueError):
            verified_outline({**response,"height":199},t,(.4,.2))

    def test_comparison_is_bound_to_original_source(self):
        model = {"raw_report_sha256":"run","rows":{"q":{"response":{"evidence":[{"id":"E1","bbox":[10,20,30,40]}]}}}}
        question = {"id":"q","sheet_id":"s"}
        sheet = {"id":"s","width":100,"height":100,"sha256":"h"}
        seed = {"model_source_ids":["E1"],"capture":"seed","seed_px":[20,30]}
        row = dict(id="q",sheet_id="s",sheet_sha256="h",width=100,height=100,coordinates="image_pixels",method="candidate",
                   attempts=[dict(**seed,status="candidate")],
                   evidence=[dict(**seed,id="K1",text="candidate",bbox=[10,20,30,40],polygon=[[10,20],[30,20],[20,40]])])
        def validate(r):
            with tempfile.TemporaryDirectory() as d:
                path = Path(d)/"report.json"
                path.write_text(json.dumps(dict(packet_sha256="packet",raw_report_sha256="run",rows=[r])),encoding="utf8")
                return independent_rows(path,[question],[sheet],"packet",model=model,contours=True)
        self.assertIn("q",validate(row))
        for field,value in (("seed_px",[25,30]),("model_source_ids",["wrong"]),("capture","other")):
            changed = copy.deepcopy(row)
            changed["attempts"][0][field] = value
            with self.assertRaises(ValueError):
                validate(changed)

    def test_numbered_error_retains_the_source(self):
        self.assertIn("Quelle 7",describe_issue("C2:source_7_invalid_box"))
        self.assertIn("Maßangabe",describe_issue("C1:target_and_measurement_source_required"))


if __name__ == "__main__":
    unittest.main()
