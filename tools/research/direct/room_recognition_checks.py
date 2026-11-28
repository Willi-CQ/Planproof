"""Cross-source, OCR-anchor and source-frame regressions for RoomRecognition."""

import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from drawing_grounding import assess_run, digest, same_opening, signature, validate_recognition
from opening_profile import inspect_profile
from room_recognition import RoomRecognition
from room_trace import VERSION, room_query
from room_trace_checks import plan


def model_room(polygon):
    return SimpleNamespace(infer_layout=lambda _: (SimpleNamespace(
        rooms=[{"polygon":polygon,"holes":[],"score":.99}],instances=[],provenance={"release":"fixture"}),))


class RoomRecognitionChecks(unittest.TestCase):
    def test_matching_model_and_old_outlines_cannot_fill_a_blank_sheet(self):
        image = Image.new("RGB",(400,400),"white")
        polygon = [[60,60],[330,60],[330,320],[60,320]]
        with patch("room_local_pixels.NativeRoomReader.inspect", return_value={"status":"unresolved","polygon":None}):
            rec = RoomRecognition(image,model_room(polygon)).inspect([145,140],baseline={"polygon":polygon})
        self.assertEqual(len(rec["candidates"]),2)
        self.assertEqual(rec["status"],"unresolved")
        self.assertEqual([c["wall_support"] for c in rec["candidates"]],[0.,0.])

    def test_valid_selection_checks_the_same_shape_and_point_as_the_display(self):
        image = plan()
        original = [[273,263],[463,263],[463,501],[273,501]]
        with patch("room_local_pixels.NativeRoomReader.inspect", return_value={
            "status":"outline", "polygon":original,"point":[350,380],"seed":[354,380],"metrics":{},"segments":[]}):
            rec = RoomRecognition(image,model_room(original)).inspect([350,380],label_bbox=[340,365,360,390])
        self.assertEqual(rec["status"],"proposal")
        self.assertTrue(any(m["kind"]=="room_origin" and m["point"]==[350,380] for m in rec["marks"]))
        validate_recognition(rec,{"width":980,"height":760},set())
        with self.assertRaises(ValueError):
            validate_recognition({**rec,"polygon":[[333,333],[410,325],[405,425]]},{"width":980,"height":760},set())

    def test_explicit_room_name_wins_over_unrelated_printed_text(self):
        ocr = {"id":"O1","origin":"ocr","role":"label","text":"PORCH","bbox":[15,20,130,31]}
        answer = {"status":"text","marks":[ocr]}
        q = {"question":"Where is the kitchen?","context":None}
        self.assertFalse(room_query(q,answer,{}))
        received = room_query(q,answer,{},lambda _: [{"text":"KITCHEN","bbox":[21,30,85,50]}],boxes=True)
        self.assertEqual(received,[([53.0,40.0],"KITCHEN","drawing_text",[21,30,85,50])])

    def test_collection_without_junction_drops_enrichment_but_viewer_can_replay(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            img = directory/"sheet.png"
            plan().save(img)
            sha = hashlib.sha256(img.read_bytes()).hexdigest()
            sheet = {"id":"S1","path":"sheet.png","sha256":sha,"width":980,"height":760}
            q = {"id":"Q1","question":"Where is the kitchen?","sheet_id":"S1","lang":"en",
                 "context":{"selection_point_px":[350,380],"sheet_sha256":sha,"original_size":[980,760]}}
            res = {"status":"generated","source_sha256":sha}
            from drawing_grounding import DrawingGrounding
            with DrawingGrounding(sheet,img,use_ocr=False,room_pixels=True) as draw:
                trace = draw.trace(q,res,None)
            row = {"response":res,"grounding":{"version":VERSION,"input_sha256":signature(q,res),"result":None,
                    "result_sha256":digest(None),"room_trace":trace,"room_trace_sha256":digest(trace)}}
            self.assertIn("recognition",assess_run([q],{"Q1":row},[sheet],directory,{})["Q1"]["room_trace"][0])
            fresh = assess_run([q],{"Q1":row},[sheet],directory,{},replay=False)["Q1"]["room_trace"]
            self.assertNotIn("recognition",fresh[0])

    def test_same_opening_requires_nearby_parallel_lines(self):
        door = [[4818,2727],[4818,2950]]
        self.assertTrue(same_opening(door,[[4753,2700],[4753,2976]]))
        self.assertFalse(same_opening(door,[[4800,3200],[4800,3410]]))
        self.assertFalse(same_opening(door,[[4740,2880],[4890,2880]]))

    def test_opening_profile_requires_a_wall_on_both_ends(self):
        image = Image.new("L",(320,320),255)
        draw = ImageDraw.Draw(image)
        draw.rectangle((80,20,95,119),fill=0)
        line = [[80,121],[80,199]]
        bbox = [79,117,97,202]
        one = inspect_profile(image,bbox,1,80,verified_line=line)
        self.assertIsNotNone(one["jambs"][0])
        self.assertIsNone(one["jambs"][1])
        self.assertIsNone(one["line"])
        draw.rectangle((80,200,95,293),fill=0)
        both = inspect_profile(image,bbox,1,80,verified_line=line)
        self.assertTrue(all(both["jambs"]))
        self.assertLessEqual(max(abs(p[1]-t) for p,t in zip(both["line"],(120,199))),2)
        horizontal = inspect_profile(image.transpose(Image.Transpose.TRANSPOSE),[117,79,202,97],0,80,
                                     verified_line=[[121,80],[199,80]])
        self.assertEqual(horizontal["line"], [p[::-1] for p in both["line"]])

    def test_clear_wall_gap_without_a_door_symbol_is_left_open(self):
        image = Image.new("L",(320,320),255)
        draw = ImageDraw.Draw(image)
        draw.rectangle((80,20,95,119),fill=0)
        draw.rectangle((80,200,95,293),fill=0)
        candidate = inspect_profile(image,[79,117,97,202],1,80)
        self.assertTrue(all(candidate["jambs"]))
        self.assertIsNone(candidate["door_evidence"])
        self.assertIsNone(candidate["line"])
        reader = RoomRecognition(image)
        result = reader.inspect([180,150])
        reader.add_opening_marks(result,[{**candidate,"side":"west","axis":1,"source":"junction"}],True,"R")
        validate_recognition(result,{"width":320,"height":320},set())
        result["opening_checks"][0]["status"] = "confirmed"
        with self.assertRaises(ValueError):
            validate_recognition(result,{"width":320,"height":320},set())


if __name__ == "__main__":
    unittest.main()
