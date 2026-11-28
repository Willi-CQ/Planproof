"""Regression tests for model citations using synthetic geometry only."""
import json
import unittest
from unittest.mock import patch

from visual_evidence import validate_response
from vision_worker import format_issue, generate_with_sources
from view import model_question
from calculation_trace import length


SHEET = "a" * 64
FIRST = [100, 200, 300, 400]
SECOND = [500, 100, 650, 250]
THIRD = [720, 100, 880, 250]


def source(role="target", box=FIRST, label="Outline"):
    return {"label": label, "role": role, "box": box}


def claim(text="Left room", kind="location", *sources, **fields):
    return {"claim": text, "kind": kind, "sources": list(sources), **fields}


def document(*claims, answer=None, status="answered"):
    return {"status": status, "answer": answer if answer is not None else " ".join(c["claim"] for c in claims),
            "claims": list(claims)}


def validate(doc, *, question="", transport=None):
    raw = doc if isinstance(doc, str) else json.dumps(doc, ensure_ascii=False)
    record = {"answer": raw, "raw_decoded": raw + "<eos>", "token_ids": [5, 8],
              "stop_reason": "eos", "status": "generated", **(transport or {})}
    return validate_response(record, sheet_sha256=SHEET, original_size=[1600, 4000], question=question)


class SourceTests(unittest.TestCase):
    def test_exact_projection_and_claim_links(self):
        a = claim("Links ist ein Flur.", "location", source())
        b = claim("Seine Fläche beträgt 12,8 m².", "area", source(), source("value", SECOND))
        checked = validate(document(a, b))
        self.assertEqual(checked["evidence_state"], "model_cited")
        self.assertEqual(checked["answer_origin"], "model_answer")
        self.assertEqual(checked["evidence"][0]["bbox"], [160, 800, 480, 1600])
        self.assertEqual([c["evidence_ids"] for c in checked["claims"]], [["E1"], ["E2", "E3"]])
        self.assertEqual([e["claim_id"] for e in checked["evidence"]], ["C1", "C2", "C2"])
        self.assertEqual(checked, validate_response(checked, sheet_sha256=SHEET, original_size=[1600, 4000]))

    def test_cannot_reconstruct_answer_or_ignore_uncited_sentence(self):
        doc = document(claim("Left room", "location", source()))
        del doc["answer"]
        checked = validate(doc)
        self.assertEqual(checked["answer_origin"], "claim_text_fallback")
        self.assertIn("missing_answer", checked["evidence_issues"])
        self.assertEqual(checked["evidence_state"], "unsubstantiated")
        doc["answer"] = "Left room. Width 12 m."
        checked = validate(doc)
        self.assertIn("answer_contains_uncited_text", checked["evidence_issues"])
        self.assertEqual(checked["raw_model_text"], json.dumps(doc, ensure_ascii=False))
        self.assertEqual(checked["token_ids"], [5, 8])

    def test_invalid_boxes_and_drawable_diagnostics(self):
        for box, marks in (([-1,0,20,30], 0), ([True,2,4,9], 0), ([2,3,2,6], 0),
                           ([2,20,4,6], 0), ([0,0,1001,20], 0), ([1,2,3], 0),
                           ([1.0,2,3,4], 1), ([1,2,3.5,4], 1), ([1,2,1.01,2.01], 1),
                           ([0,0,1000,1000], 1)):
            with self.subTest(box=box):
                checked = validate(document(claim("Here", "location", source(box=box))))
                self.assertEqual(checked["evidence_state"], "unsubstantiated")
                self.assertEqual(len(checked["evidence"]), marks)
        for invalid in (source(role="madeup"), source(label=" ")):
            checked = validate(document(claim("Here", "location", invalid)))
            self.assertEqual(checked["evidence_state"], "unsubstantiated")
            self.assertEqual(len(checked["evidence"]), 1)

    def test_count_needs_distinct_boxes_agreeing_with_count(self):
        items = [source("item"), source("item", SECOND)]
        def counted(text, value, boxes):
            return validate(document(claim(text, "count", *boxes, count=value)))["evidence_state"]
        self.assertEqual(counted("Two rooms", 2, items), "model_cited")
        self.assertEqual(counted("Drei Räume", 2, items), "unsubstantiated")
        self.assertEqual(counted("Two rooms", 2, items[:1]), "unsubstantiated")
        self.assertEqual(counted("Two rooms", 2, [items[0],source("item",[101,200,301,400])]), "unsubstantiated")
        self.assertEqual(counted("Zero rooms", 0, []), "unsubstantiated")
        self.assertEqual(counted("Zero rooms", 0, [source()]), "model_cited")
        self.assertEqual(counted("One room", True, items[:1]), "unsubstantiated")

    def test_roles_for_locations_attributes_measurements_and_relations(self):
        cases = [
            ("location", [source("scale")], False), ("attribute", [source("scale")], False),
            ("attribute", [source("value")], False), ("attribute", [source()], True),
            ("measure", [source()], False), ("measure", [source(), source("scale", SECOND)], True),
            ("area", [source(),source("dimension", SECOND)], False),
            ("area", [source(),source("dimension", SECOND),source("dimension", THIRD)], True),
            ("calculate", [source(),source("value", SECOND)], True),
            ("calculate", [source("value")], False),
            ("relation", [source(),source()], False), ("compare", [source(),source("target", SECOND)], True),
        ]
        for kind, boxes, complete in cases:
            with self.subTest(kind=kind, boxes=boxes):
                result = validate(document(claim("Visual claim", kind, *boxes)))
                self.assertEqual(result["evidence_state"] == "model_cited", complete)
        result = validate(document(claim("4 ft longer", "compare", source(), source("target", SECOND))))
        self.assertEqual(result["evidence_state"], "unsubstantiated")

    def test_explicit_question_cannot_be_weakened_by_wrong_kind(self):
        doc = document(claim("Three doors", "location", source()))
        for q in ("How many doors are there?", "Wie viele Türen?", "How wide is the opening?",
                  "Is this hallway larger than the kitchen?"):
            with self.subTest(q=q):
                self.assertEqual(validate(doc, question=q)["evidence_state"], "unsubstantiated")
        doc = document(claim("Zwölf Quadratmeter.", "area", source(), source("value", SECOND)))
        self.assertEqual(validate(doc, question="Wie viele Quadratmeter?")["evidence_state"], "model_cited")

    def test_abstentions_and_ambiguity(self):
        clear = document(answer="Which floor do you mean?", status="clarify")
        self.assertEqual(validate(clear)["evidence_state"], "clarification")
        missing = document(answer="The scale is not visible.", status="unavailable")
        self.assertEqual(validate(missing)["evidence"], [])
        self.assertEqual(validate(missing)["evidence_state"], "unavailable")
        missing["answer"] = "The floor is concrete. The scale is not visible."
        self.assertEqual(validate(missing)["evidence_state"], "unsubstantiated")
        options = "There are two offices."
        for boxes, expected in (([], "unsubstantiated"),([source("candidate")], "unsubstantiated"),
                                ([source("candidate"),source("candidate", SECOND)], "clarification")):
            doc = document(claim(options, "location", *boxes), answer=options+" Which do you mean?", status="clarify")
            self.assertEqual(validate(doc)["evidence_state"], expected)

    def test_relative_location_requires_two_marks_for_the_actual_claim(self):
        for question, sentence in (
                ("Is the basin next to the lift?", "The basin is next to the lift."),
                ("Liegt das Lager rechts vom Hof?", "Das Lager liegt rechts vom Hof."),
                ("Is the lift between the shop and the stair?", "Between the shop and the stair."),
                ("Where is the gate?", "It is between the two storage rooms."),
                ("Wo befindet sich das Tor?", "Zwischen den beiden Hallen."),
                ("Was liegt zwischen diesen beiden Hallen?", "Das Tor."),
                ("Wo steht der Mast?", "Zwischen beiden Werkstätten."),
                ("Liegt das Lager neben der Aula?", "Ja.")):
            with self.subTest(question=question):
                for boxes, ok in (([source()], False), ([source(), source("item")], False),
                                  ([source(), source("target", SECOND)], True)):
                    doc = document(claim(sentence, "location", *boxes))
                    res = validate(doc, question=question)
                    self.assertEqual(res["evidence_state"] == "model_cited", ok)
        doc = document(claim("Lift next to stair", "location", source()),
                       claim("Second pair", "location", source(), source("target", SECOND)))
        self.assertEqual(validate(doc)["evidence_state"], "unsubstantiated")
        for sentence in ("Lift in the left corner of the sheet.", "Tür oben rechts.",
                         "Width between two and three feet.", "Zwischen zwei und vier Metern.",
                         "Zwischen 2 und 4 m.", "Elevation above 20 m."):
            doc = document(claim(sentence, "location", source()))
            self.assertEqual(validate(doc)["evidence_state"], "model_cited")

    def test_only_redundant_polarity_may_be_outside_the_cited_claim(self):
        for question, answer, text, ok in (
                ("Liegt die Aula neben dem Hof?", "Ja, die Aula liegt neben dem Hof.", "Die Aula liegt neben dem Hof.", True),
                ("Is the window open?", "No, the window is not open.", "The window is not open.", True),
                ("Is the window open?", "Yes, the window is not open.", "The window is not open.", False),
                ("Ist die Tür offen?", "Nein, die Tür ist offen.", "Die Tür ist offen.", False),
                ("Is A left of B?", "Yes, B is left of A.", "B is left of A.", False),
                ("Is the panel open?", "Yes, the panel is closed.", "The panel is closed.", False),
                ("Where is the door?", "Yes, the door is left.", "The door is left.", False)):
            with self.subTest(answer=answer):
                doc = document(claim(text, "location", source(), source("target", SECOND)), answer=answer)
                self.assertEqual(validate(doc, question=question)["evidence_state"] == "model_cited", ok)

    def test_structural_modification_is_not_established_by_existing_geometry(self):
        for question, answer in (
                ("Could we take out this beam and remove the wall?", "Yes."),
                ("Dürfen wir die Wand entfernen?", "Ja."),
                ("Which header do I need for the opening?", "A steel header."),
                ("Welchen Träger brauchen wir?", "Ein Stahlträger."),
                ("Where is the hallway?", "Remove the partition wall."),
                ("Where is the hallway?", "Use a steel beam.")):
            with self.subTest(question=question, answer=answer):
                res = validate(document(claim(answer, "location", source())), question=question)
                self.assertIn("intervention_requires_engineering_review", res["evidence_issues"])
                self.assertEqual(res["evidence_state"], "unsubstantiated")
                self.assertEqual(len(res["evidence"]), 1)
        for question, answer in (
                ("What size is the beam?", "The beam is 30 cm deep."),
                ("What beam size is shown?", "The printed beam size is 30 cm."),
                ("Can you mark the wall scheduled for removal?", "The marked wall is here."),
                ("Wo ist die für den Abbruch markierte Wand?", "Die markierte Wand ist hier.")):
            self.assertEqual(validate(document(claim(answer, "measure", source(), source("value", SECOND))),
                                      question=question)["evidence_state"], "model_cited")
        for question, answer, status in (
                ("Can we remove the wall?", "I cannot determine this from the sheet.", "unavailable"),
                ("Darf man die Wand entfernen?", "Können Sie die Statikunterlagen bereitstellen?", "clarify")):
            res = validate(document(answer=answer, status=status), question=question)
            self.assertEqual(res["evidence_state"], "clarification" if status=="clarify" else "unavailable")
            self.assertEqual(res["evidence"], [])

    def test_bad_schema_and_nonfinite_input_keep_only_unambiguous_diagnostics(self):
        for obj in ([], {}, {"status": [], "answer": "Hi", "claims": [1]},
                    {"status":"answered", "claims":[{"kind": {}, "claim":3, "sources":{}}]}):
            self.assertEqual(validate(obj)["evidence_state"], "unsubstantiated")
        doc = document(claim("Here", "location", source(), source("target",[1, 2, float("nan"), 4])))
        result = validate(doc)
        self.assertEqual(len(result["evidence"]), 1)
        self.assertIn("malformed_json", result["evidence_issues"])
        raw = json.dumps(document(claim("Here", "location", source(), source("item", SECOND))))
        duplicate = raw.replace('"box": [500', '"box": [2, 4, 6, 8], "box": [500')
        result = validate(duplicate)
        self.assertEqual(len(result["evidence"]), 1)
        self.assertIn("malformed_json", result["evidence_issues"])

    def test_terminated_and_truncated_generations_never_pass(self):
        raw = json.dumps(document(claim("Here", "location", source(),source("item",SECOND))))
        incomplete = validate(raw, transport={"stop_reason":"length"})
        self.assertIn("generation_incomplete", incomplete["evidence_issues"])
        self.assertEqual(len(incomplete["evidence"]), 2)
        truncated = raw[:raw.index("[500")+3]
        checked = validate(truncated)
        self.assertEqual(checked["evidence_state"], "unsubstantiated")
        self.assertEqual(len(checked["evidence"]), 1)
        self.assertEqual(checked["raw_model_text"], truncated)
        self.assertEqual(validate("look at this box [1,2,3,4]")["evidence"], [])

    def test_recover_only_equivalent_duplicate_claim_lists_in_either_order(self):
        structured = json.dumps([claim("Hall", "location", source())])
        for a,b in ((structured,'["Hall"]'),('["Hall"]',structured)):
            raw = '{"answer":"Hall","status":"answered","claims":'+a+',"claims":'+b+'}'
            result = validate(raw)
            self.assertEqual(result["claims"][0]["text"],"Hall")
            self.assertEqual(result["claims"][0]["evidence_ids"],["E1"])
            self.assertEqual(result["raw_model_text"],raw)
            self.assertIn("malformed_json",result["evidence_issues"])
            self.assertFalse(validate(raw.replace('["Hall"]','["Store"]'))["evidence"])
            self.assertFalse(validate(raw[:-1]+',"claims":[]}')["evidence"])

    def test_recover_unescaped_imperial_inches_verbatim(self):
        sentence = """Measured 8'6 1/2" by 5'-4" (inside)."""
        raw = json.dumps(document(claim(sentence,"measure",source("dimension",label="""5'-4" """.strip()))))
        broken = raw.replace('\\"','"')
        checked = validate(broken)
        self.assertEqual(checked["answer"],sentence)
        self.assertEqual(checked["claims"][0]["text"],sentence)
        self.assertEqual(checked["evidence"][0]["text"],"""5'-4" """.strip())
        self.assertEqual(checked["raw_model_text"],broken)
        self.assertIn("malformed_json",checked["evidence_issues"])
        self.assertNotIn("malformed_json",validate(raw)["evidence_issues"])

    def test_top_level_sources_are_drawable_but_never_attached_to_a_claim(self):
        record = document(claim("Here","location",source()))
        record["sources"] = [source("item",SECOND),source(box=[-1,1,2,3])]
        checked = validate(record)
        self.assertEqual([m["claim_id"] for m in checked["evidence"]],["C1",None])
        self.assertEqual(checked["claims"][0]["evidence_ids"],["E1"])
        self.assertIn("unassigned_model_sources",checked["evidence_issues"])
        self.assertEqual(checked["evidence_state"],"unsubstantiated")

    def test_new_contract_preserves_observation_and_flags_its_absence(self):
        note = "The swing arc meets the opening in the shared wall."
        for fields in ({},{"observation":note}):
            raw = document(claim("Hall","location",source(),**fields))
            result = validate_response(validate(raw),sheet_sha256=SHEET,original_size=[1600,4000],
                                       require_observation=True)
            self.assertEqual(result["claims"][0].get("observation"),fields.get("observation"))
            self.assertEqual(result["evidence_state"],"model_cited" if fields else "unsubstantiated")

    def test_format_retry_adds_observation_without_changing_a_readable_answer(self):
        first = {"stop_reason":"eos","status":"generated","answer":json.dumps(document(claim("Hall","location",source())))}
        def retry(answer):
            c = claim(answer,"location",source(),observation="The label is inside the room outline.")
            return {**first,"answer":json.dumps(document(c))}
        for attempt in (retry("Hall"),retry("Garage"),RuntimeError("unavailable")):
            with patch("vision_worker.predict",side_effect=[first,attempt]):
                outcome = generate_with_sources(None,None,None,None)
            self.assertEqual(json.loads(outcome["answer"])["answer"],"Hall")
            self.assertIn("retry_instruction",outcome)
            if attempt == retry("Hall"):
                self.assertIsNone(format_issue(outcome))
                checked = validate_response(outcome,sheet_sha256=SHEET,original_size=[1600,4000],
                                            require_observation=True)
                row = {"id":"test","sheet_id":"A","lang":"en","question":"Where?","context":None,"response":checked}
                q = model_question(row,row,{"width":1600,"height":4000,"sha256":SHEET})
                explanation = q["explanation"]["claims"][0]
                self.assertEqual(explanation["observation"],"The label is inside the room outline.")
                self.assertEqual(explanation["refs"],[q["marks"][0]["id"]])
            else:
                self.assertEqual(outcome["answer"],first["answer"])
        self.assertTrue(format_issue({**first,"answer":'{"claims":[],"claims":[]}'}))

    def test_dimensions_in_instructed_json_units_keep_the_calculation(self):
        self.assertEqual(length("15 ft 8 in"),length("""15'-8" """.strip()))
        self.assertEqual(length("10 feet and 2 3/4 inches"),length("""10'2 3/4" """.strip()))

    def test_cannot_bind_conflicting_or_invalid_sheet(self):
        with self.assertRaisesRegex(ValueError, "conflicting"):
            validate(document(), transport={"source_sha256":"b"*64})
        for dims, sha in (([0,4000],SHEET),([True,4000],SHEET),([20,30],"bad")):
            with self.subTest(dims=dims, sha=sha), self.assertRaises(ValueError):
                validate_response({}, sheet_sha256=sha, original_size=dims)


if __name__ == "__main__":
    unittest.main()
