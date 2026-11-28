"""Source identity checks for the standalone review builder."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from view import independent_rows, load_system, review_digest, same_model_outputs


class SourceIdentityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "rows.json"
        self.packet = "a" * 64
        self.sheet = {"id":"S01", "sha256":"b" * 64, "width":200, "height":300}
        self.question = {"id":"Q01", "sheet_id":"S01", "question":"Where?", "context":None}
        row = {**self.question, "sheet_sha256":self.sheet["sha256"], "original_size":[200,300],
               "response":{"answer":"Example"}}
        self.record = {"packet_sha256":self.packet, "rows":[row], "system_id":"test-system"}

    def load(self, record, loader=load_system):
        self.path.write_text(json.dumps(record), encoding="utf8")
        return loader(self.path, [self.question], [self.sheet], self.packet)

    def test_missing_and_conflicting_identity(self):
        self.load(self.record)
        for field in ("packet_sha256", "sheet_sha256", "question", "context", "sheet_id"):
            with self.subTest(field=field):
                record = copy.deepcopy(self.record)
                del (record if field=="packet_sha256" else record["rows"][0])[field]
                with self.assertRaises(ValueError):
                    self.load(record)
        for bad in ({"sheet_sha256":"c"*64}, {"original_size":[200,299]},
                    {"transport":{"original_sha256":"d"*64, "original_width":200, "original_height":300}}):
            with self.subTest(bad=bad):
                record = copy.deepcopy(self.record)
                record["rows"][0].update(bad)
                with self.assertRaises(ValueError):
                    self.load(record)

    def test_evidence_changes_answer_set_identity(self):
        first = review_digest(self.load(self.record), self.packet)
        self.record["rows"][0]["response"]["evidence"] = [{"id":"E1", "bbox":[2,4,20,40]}]
        second = review_digest(self.load(self.record), self.packet)
        self.assertNotEqual(first, second)

    def test_revalidation_preserves_only_the_same_answer_and_sources(self):
        self.record["raw_report_sha256"] = "f"*64
        response = self.record["rows"][0]["response"]
        response.update(claims=[{"id":"C1","text":"Example","evidence_ids":["E1"],"issues":[],"complete":True}],
                        evidence=[{"id":"E1","bbox":[10,11,20,21]}],evidence_state="model_cited",evidence_issues=[])
        old = self.load(self.record)
        response["evidence_state"] = "unsubstantiated"
        response["evidence_issues"] = ["C1:missing_second_target"]
        response["claims"][0].update(complete=False, issues=["missing_second_target"])
        self.assertTrue(same_model_outputs(old, self.load(self.record)))
        for field,value in (("answer","New answer"), ("evidence",[]), ("claims",[])):
            changed = copy.deepcopy(self.record)
            changed["rows"][0]["response"][field] = value
            self.assertFalse(same_model_outputs(old,self.load(changed)))
        self.record["raw_report_sha256"] = "1"*64
        self.assertFalse(same_model_outputs(old,self.load(self.record)))

    def test_independent_comparison_requires_original_frame_and_boxes(self):
        row = {"id":"Q01", "sheet_id":"S01", "sheet_sha256":self.sheet["sha256"], "method":"test",
               "coordinates":"image_pixels", "width":200, "height":300,
               "evidence":[{"id":"sample", "bbox":[2,4,20,40], "text":"fixture"}]}
        record = {"packet_sha256":self.packet, "rows":[row]}
        self.assertEqual(self.load(record, independent_rows)["Q01"], row)
        for bad in ({"width":500}, {"coordinates":"normalized"},
                    {"evidence":[{"id":"sample","bbox":[2,4,201,5],"text":"fixture"}]}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self.load({**record,"rows":[{**row,**bad}]}, independent_rows)


if __name__ == "__main__":
    unittest.main()
