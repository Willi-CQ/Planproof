"""Check that comparison marks stay attributable to real OCR on the correct raster."""
from copy import deepcopy
import unittest

from text_anchors import alignment, checked_hits, literal_candidates, old_capture, URL


class Comparisons(unittest.TestCase):
    def setUp(self):
        self.frame = dict(width=1000,height=800,payload_width=250,payload_height=200,payload_sha256="a"*64)
        self.raw = dict(coordinates="image_pixels",source_sha256="a"*64,width=250,height=200,
                        status="answered",program={"op":"locate_text","args":{"text":"Studio"}},
                        evidence=[dict(id="a",kind="printed_label",text="Studio",bbox=[10,20,40,30]),
                                  dict(id="b",kind="printed_label",text="Studio",bbox=[70,80,120,90])])

    def test_multiple_instances_keep_individual_original_coordinates(self):
        hits,status = checked_hits(200,self.raw,self.frame,"studio")
        self.assertEqual(status,"multiple_hits")
        self.assertEqual([h["bbox"] for h in hits], [[40,80,160,120],[280,320,480,360]])
        self.assertFalse(alignment(hits[0]["bbox"],[200,90,300,130])["ocr_center_inside_model_box"])
        self.assertEqual(alignment(hits[0]["bbox"],[200,90,300,130])["ocr_center_distance_to_model_box_px"],100)

    def test_verified_query_transport_and_source(self):
        for field,val in (("source_sha256","b"*64),("width",1000),("coordinates","crop_pixels")):
            with self.assertRaises(ValueError):
                checked_hits(200,{**self.raw,field:val},self.frame,"Studio")
        self.assertEqual(checked_hits(200,self.raw,self.frame,"Aula"),([],"reader_error"))
        bad = deepcopy(self.raw)
        bad["evidence"][0]["bbox"] = [10,-1,40,30]
        with self.assertRaises(ValueError):
            checked_hits(200,bad,self.frame,"Studio")

    def test_fractions_and_parenthetical_descriptions(self):
        self.assertIn("19'-5/8\"",literal_candidates("Room dimensions: 19'-5/8\" x 3'-11\""))
        self.assertIn('11x11"',literal_candidates('11x11" POST'))
        self.assertEqual(literal_candidates("ARCHIVE (near entry)"),["ARCHIVE"])
        self.assertEqual(literal_candidates("LOUNGE (VISITORS)"),["LOUNGE","VISITORS"])
        self.assertEqual(literal_candidates("Library width (approx 11'-6\")"),["11'-6\"","Library"])

    def test_incomplete_scan_and_genuine_empty_search(self):
        hits,status = checked_hits(200,{**self.raw,"raster_coverage":{"tiles_read":1,"tiles_total":2}},self.frame,"Studio")
        self.assertEqual((len(hits),status),(2,"incomplete"))
        missing = dict(self.raw,evidence=[],status="insufficient_evidence",reason_code="text_not_found")
        self.assertEqual(checked_hits(200,missing,self.frame,"Studio"),([],"no_hit"))
        self.assertEqual(checked_hits(503,{},self.frame,"Studio"),([],"reader_error"))

    def test_cache_does_not_reassign_ocr_between_frames_or_terms(self):
        archived = {"provenance":{"endpoint":URL,"revision":"r1","query":'Find the label "Studio".',
                                  "original_response":self.raw}}
        self.assertIsNotNone(old_capture("Studio","r1",self.frame,archived))
        self.assertIsNone(old_capture("Studio","r2",self.frame,archived))
        self.assertIsNone(old_capture("Aula","r1",self.frame,archived))
        self.assertIsNone(old_capture("Studio","r1",dict(self.frame,payload_sha256="c"*64),archived))


if __name__ == "__main__":
    unittest.main()
