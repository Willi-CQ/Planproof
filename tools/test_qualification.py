"""Engineering fixtures only. Generated reviewer/source records never qualify data."""
from copy import deepcopy
import hashlib
import json

import pytest

from tools.qualification.cli import main, merge_reviews, require_remote
from tools.qualification.evaluator import evaluate, numeric, score_answer, timing_checks, validate_attempts
from tools.qualification.records import (
    ANNOTATION_SCHEMA, canonical_hash, decoded_image_hash, file_hash, label_binding, load_spec,
)
from tools.qualification.review import build_review, report
from tools.qualification.workflow import (
    check_seal, exclusions_from, public_manifest, seal,
    validate_label, validate_manifest,
)


def actor(name="fixture-annotator"):
    return {"actor_id": name, "actor_type": "human", "languages": ["en", "de", "fi", "fr"],
            "attested_independent": True, "attested_source_checked": True, "attested_without_predictions": True}


def fixture_case(tmp_path, index=0, family="count"):
    path = tmp_path / f"engineering-fixture-{index}.png"
    path.write_bytes(f"Not a real drawing, test fixture {index}".encode())
    return {"id": f"fixture-{index}", "group_id": f"building-{index}", "drawing_id": path.name,
            "source_sha256": file_hash(path), "source_path": path.name, "page_index": 0,
            "family": family, "language": "en", "style": "vector_pdf", "real_world": True,
            "question": "Fixture only: how many windows?", "unit": "count",
            "freshness": {"known_training_excluded": True, "prior_use_excluded": True,
                          "evidence": "Engineering fixture only, never submitted as reviewed source data"},
            "rights": {"license": "test fixture", "allowed_use": ["private_noncommercial_research"],
                       "source_url": "fixture-only:unit-test", "reviewed": True}}


def manifest(cases, split="development"):
    return {"schema": "planproof-qualification-manifest-v1", "split": split,
            "input_track": "single_file", "cases": cases}


def label(case, expected=1, answerable=True):
    result = {"case_id": case["id"], "answerable": answerable,
              "expected": expected if answerable else None, "unit": "text" if case["family"] == "text" else "count",
              "tolerance": {"absolute": 0, "relative": 0}, "missing_fact": "Missing verified scale" if not answerable else "",
              "source_anchors": [{"bbox": [10, 20, 50, 70], "source_sha256": case["source_sha256"], "page_index": 0}],
              "annotation": actor(), "review": actor("fixture-reviewer")}
    result["reviewed_label_sha256"] = canonical_hash(label_binding(result))
    return result


def annotations(data, labels):
    return {"schema": ANNOTATION_SCHEMA, "manifest_sha256": canonical_hash(public_manifest(data)), "cases": labels}


def prediction(case, data, value=1, status="answered"):
    return {"case_id": case["id"], "manifest_sha256": canonical_hash(public_manifest(data)),
            "source_sha256": case["source_sha256"], "status": status, "value": value, "unit": "count"}


def full_fixture(tmp_path):
    """Exactly160 synthetic engineering rows; review attestations are test doubles."""
    spec = load_spec()
    cases, labels = [], []
    languages = [name for name, count in spec["language_quotas"].items() for _ in range(count)]
    zero_count = 0
    for family, total in spec["family_quotas"].items():
        for local_index in range(total):
            index = len(cases)
            case = fixture_case(tmp_path, index, family)
            # Two related questions/source pages per group, preserving >=60groups.
            case["group_id"] = f"fixture-building-{index // 2}"
            case["language"] = languages[index]
            cases.append(case)
            answerable = local_index >= spec["unanswerable_quotas"][family]
            expected = "Printed fixture" if family == "text" else 1
            if family == "count" and answerable and zero_count < 16:
                expected = 0
                zero_count += 1
            labels.append(label(case, expected, answerable))
    data = manifest(cases, "final")
    return data, annotations(data, labels), spec


def test_spec_matches_approved_denominators():
    spec = load_spec()
    assert spec["final_cases"] == 160
    assert spec["family_quotas"] == {"count": 80, "measurement": 40, "scope": 24, "text": 16}
    assert sum(spec["unanswerable_quotas"].values()) == 16
    assert spec["maximum_new_paid_eur"] == 0
    assert spec["v6_comparative"]["minimum_gain_pp"] == 8


def test_candidate_projection_never_copies_gold_or_draft_status(tmp_path):
    case = fixture_case(tmp_path)
    case["expected"] = 42
    data = {**manifest([case]), "review_status": "pending_review", "qualified": False}
    candidate = public_manifest(data)
    assert "expected" not in candidate["cases"][0]
    assert "review_status" not in candidate and "qualified" not in candidate
    checks = validate_manifest(data, load_spec())
    assert not checks["valid"] and "Unknown field" in " ".join(checks["problems"])


def test_draft_packet_metadata_is_allowed_but_cannot_claim_qualified(tmp_path):
    data = {**manifest([fixture_case(tmp_path)]), "review_status": "pending_review", "qualified": False}
    assert validate_manifest(data, load_spec())["valid"]
    data["qualified"] = True
    assert not validate_manifest(data, load_spec())["valid"]


@pytest.mark.parametrize("field", ["group_ids", "drawing_ids", "source_sha256"])
def test_exclusions_reject_prior_use_across_any_identity(tmp_path, field):
    case = fixture_case(tmp_path)
    identity = case[{"group_ids": "group_id", "drawing_ids": "drawing_id", "source_sha256": "source_sha256"}[field]]
    assert not validate_manifest(manifest([case]), load_spec(), exclusions={field: [identity]})["valid"]


def test_legacy_consumed_manifest_is_normalized():
    result = exclusions_from({"prior_v2": {"group_ids": ["old"]}, "native_pdf_sha256": ["hash"],
                              "native_dxf_sha256": ["twin"], "raster_drawing_ids": ["drawing"]})
    assert result == {"group_ids": {"old"}, "drawing_ids": {"drawing"}, "source_sha256": {"hash", "twin"}, "decoded_sha256": set()}


def test_reencoded_raster_is_excluded_by_historical_decoded_identity(tmp_path):
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo
    original = tmp_path / "original-consumed.png"
    picture = Image.new("RGB", (7, 5), "white")
    picture.putpixel((2, 3), (1, 2, 3))
    picture.save(original, compress_level=0)
    historical = hashlib.sha256(str(picture.size).encode() + picture.convert("RGB").tobytes()).hexdigest()
    assert decoded_image_hash(original) == historical
    case = fixture_case(tmp_path)
    metadata = PngInfo()
    metadata.add_text("Comment", "Re-encoded alias with new filename and unrelated group metadata")
    alias = tmp_path / case["source_path"]
    picture.save(alias, pnginfo=metadata, compress_level=9)
    case["source_sha256"] = file_hash(alias)
    assert file_hash(original) != case["source_sha256"]
    assert decoded_image_hash(alias) == historical
    result = validate_manifest(manifest([case]), load_spec(), source_root=tmp_path,
                               exclusions={"prior_v2": {"decoded_sha256": [historical]}})
    assert not result["valid"]
    assert "decoded raster pixels" in " ".join(result["problems"])
    assert result["stats"]["decoded_rasters_checked"] == 1


def test_required_pixel_audit_fails_closed_on_undecodable_raster(tmp_path):
    case = fixture_case(tmp_path)  # Deliberately invalid PNG bytes.
    result = validate_manifest(manifest([case]), load_spec(), source_root=tmp_path,
                               exclusions={"decoded_sha256": ["a" * 64]})
    assert not result["valid"]
    assert "Cannot establish raster decoded identity" in " ".join(result["problems"])


def test_pixel_aliases_cannot_inflate_distinct_drawings_across_groups(tmp_path):
    from PIL import Image
    cases = [fixture_case(tmp_path, index) for index in range(2)]
    for case in cases:
        Image.new("RGB", (4, 3), "white").save(tmp_path / case["source_path"])
        case["source_sha256"] = file_hash(tmp_path / case["source_path"])
    result = validate_manifest(manifest(cases), load_spec(), source_root=tmp_path,
                               exclusions={"decoded_sha256": ["a" * 64]})
    assert not result["valid"]
    assert "aliases cross" in " ".join(result["problems"])
    assert result["stats"]["distinct_source_pages"] == 1


def test_decoded_identity_keeps_original_dimensions(tmp_path):
    from PIL import Image
    first, second = tmp_path / "shape-a.png", tmp_path / "shape-b.png"
    Image.new("RGB", (3, 4), "white").save(first)
    Image.new("RGB", (2, 6), "white").save(second)
    assert decoded_image_hash(first) != decoded_image_hash(second)


def test_source_file_changes_and_path_traversal_are_rejected(tmp_path):
    case = fixture_case(tmp_path)
    (tmp_path / case["source_path"]).write_bytes(b"changed")
    assert not validate_manifest(manifest([case]), load_spec(), source_root=tmp_path)["valid"]
    case["source_path"] = "../outside.png"
    assert not validate_manifest(manifest([case]), load_spec(), source_root=tmp_path)["valid"]


def test_richer_inputs_are_not_silently_supplied_to_single_file_track(tmp_path):
    case = fixture_case(tmp_path)
    case["companions"] = [{"role": "dxf", "source_path": "twin.dxf", "source_sha256": "a" * 64}]
    assert not validate_manifest(manifest([case]), load_spec())["valid"]


def test_human_review_requires_distinct_identity_language_and_bound_label(tmp_path):
    case = fixture_case(tmp_path)
    key = label(case)
    assert not validate_label(key, case, reviewed=True)
    key["review"] = actor()
    assert "distinct" in " ".join(validate_label(key, case, reviewed=True))
    key["review"] = actor("fixture-reviewer")
    key["review"]["actor_type"] = "model"
    assert validate_label(key, case, reviewed=True)
    key["review"] = actor("fixture-reviewer")
    key["expected"] = 3
    assert "bound" in " ".join(validate_label(key, case, reviewed=True))


def test_source_anchor_change_invalidates_final_review_binding(tmp_path):
    case = fixture_case(tmp_path)
    key = label(case)
    key["source_anchors"][0]["bbox"] = [100, 100, 200, 200]
    assert "bound" in " ".join(validate_label(key, case, reviewed=True))


def test_counts_cannot_use_tolerance_to_hide_off_by_one(tmp_path):
    case = fixture_case(tmp_path)
    key = label(case)
    key["tolerance"] = {"absolute": 1}
    assert "exact" in " ".join(validate_label(key, case, reviewed=False))


def test_full_seal_separates_candidate_keys_and_preserves_immutable_binding(tmp_path):
    data, keys, spec = full_fixture(tmp_path)
    out = tmp_path / "sealed"
    binding = seal(data, keys, spec, out, source_root=tmp_path, exclusions={})
    assert check_seal(binding, data, keys, spec)
    candidate = json.loads((out / "candidate/manifest.json").read_text())
    assert all("expected" not in row and "annotation" not in row for row in candidate["cases"])
    assert not (out / "candidate/annotations.json").exists()
    changed = deepcopy(keys)
    changed["cases"][10]["expected"] = 999
    assert not check_seal(binding, data, changed, spec)
    with pytest.raises(ValueError, match="already exists"):
        seal(data, keys, spec, out, source_root=tmp_path, exclusions={})


def test_seal_does_not_accept_unreviewed_labels_or_unsubstantiated_freshness(tmp_path):
    data, keys, spec = full_fixture(tmp_path)
    keys["cases"][0]["review"] = {"actor_type": "model"}
    with pytest.raises(ValueError, match="Cannot seal"):
        seal(data, keys, spec, tmp_path / "bad-seal", source_root=tmp_path, exclusions={})
    data["cases"][0]["freshness"]["known_training_excluded"] = False
    assert not validate_manifest(data, spec, final=True)["valid"]


def test_merge_reviews_does_not_auto_resolve_human_disagreement(tmp_path):
    case = fixture_case(tmp_path)
    data = manifest([case])
    base = {"schema": "planproof-qualification-human-export-v1", "manifest_sha256": canonical_hash(public_manifest(data))}
    first = {**base, "role": "annotation", "cases": [label(case, 1)]}
    second = {**base, "role": "review", "cases": [label(case, 2)]}
    merged = merge_reviews(data, first, second)
    assert merged["review_status"] == "pending_review" and not merged["cases"]
    assert "adjudication" in merged["pending"][0]


def test_merge_review_binding_includes_final_evidence(tmp_path):
    case = fixture_case(tmp_path)
    data = manifest([case])
    base = {"schema": "planproof-qualification-human-export-v1", "manifest_sha256": canonical_hash(public_manifest(data))}
    key = label(case)
    merged = merge_reviews(data, {**base, "role": "annotation", "cases": [key]},
                           {**base, "role": "review", "cases": [key]})
    assert merged["cases"][0]["reviewed_label_sha256"] == canonical_hash(label_binding(merged["cases"][0]))


def test_development_perfect_reference_match_is_never_qualification(tmp_path):
    case = fixture_case(tmp_path)
    data = manifest([case])
    result = evaluate(data, annotations(data, [label(case)]), [prediction(case, data)], load_spec(), development=True)
    assert result["metrics"]["overall_correctness"] == 1
    assert not result["qualified"] and not result["replaces_v6"]
    assert result["checks"]["visual_grounding"]["status"] == "unknown"


def test_duplicate_and_missing_attempts_are_retained_as_failures(tmp_path):
    cases = [fixture_case(tmp_path, i) for i in range(2)]
    data = manifest(cases)
    keys = annotations(data, [label(c) for c in cases])
    one = prediction(cases[0], data)
    result = evaluate(data, keys, [one, one], load_spec(), development=True)
    assert not result["qualified"] and len(result["attempts"]) == 2
    missing = evaluate(data, keys, [one], load_spec(), development=True)
    assert missing["metrics"]["questions"] == 2 and missing["metrics"]["correct"] == 1
    assert missing["checks"]["attempt_integrity"]["status"] == "fail"


def test_numeric_strings_require_plain_number_and_correct_unit():
    key = {"answerable": True, "expected": 2, "unit": "count"}
    assert score_answer({"status": "answered", "value": "2", "unit": "count"}, key)["correct"]
    assert not score_answer({"status": "answered", "value": "2 doors", "unit": "count"}, key)["correct"]
    assert not score_answer({"status": "answered", "value": 2, "unit": "m2"}, key)["correct"]
    assert numeric(True) is None and numeric(float("inf")) is None


def test_generic_or_unrelated_abstention_does_not_count_as_correct_refusal():
    key = {"answerable": False, "missing_fact": "Missing verified scale"}
    attempt = {"status": "abstain", "value": None, "refusal_reason": "source_insufficient", "missing_fact": "I cannot answer"}
    assert not score_answer(attempt, key)["correct"]
    attempt["missing_fact"] = "Missing verified scale"
    assert score_answer(attempt, key)["correct"]
    attempt["value"] = 7
    assert not score_answer(attempt, key)["correct"]


def test_timing_and_cost_cannot_be_inferred_from_numeric_success(tmp_path):
    case = fixture_case(tmp_path)
    data = manifest([case])
    result = evaluate(data, annotations(data, [label(case)]), [prediction(case, data)], load_spec(), development=True)
    assert result["checks"]["warm_speed"]["status"] == "unknown"
    assert result["checks"]["zero_new_paid_spend"]["status"] == "unknown"
    timing = {"prediction_set_sha256": "match", "hardware": {"processor": "GPU", "profile": "T4"}, "samples": []}
    assert timing_checks(timing, [case], load_spec(), "match")["warm_speed"]["status"] == "fail"


def test_decorative_evidence_flags_without_prediction_binding_do_not_pass(tmp_path):
    case = fixture_case(tmp_path)
    data = manifest([case])
    output = prediction(case, data)
    checks = {"case_id": case["id"], "source_anchors_valid": True, "ids_valid": True,
              "calculation_replayed": True, "scope_preserved": True, "units_valid": True,
              "scale_supported": True, "visual_grounding": True, "visual_review": actor("fixture-viewer")}
    result = evaluate(data, annotations(data, [label(case)]), [output], load_spec(), evidence={"checks": [checks]}, development=True)
    assert result["checks"]["source_evidence_execution"]["status"] == "fail"
    assert result["checks"]["visual_grounding"]["status"] == "unknown"


def test_review_packet_is_self_contained_escapes_source_question_and_stays_pending(tmp_path):
    from PIL import Image
    case = fixture_case(tmp_path)
    Image.new("RGB", (40, 30), "white").save(tmp_path / case["source_path"])
    case["source_sha256"] = file_hash(tmp_path / case["source_path"])
    case["question"] = "</script><script>untrusted question</script>"
    data = manifest([case])
    out = tmp_path / "review.html"
    receipt = build_review(data, tmp_path, out)
    document = out.read_text()
    assert receipt["status"] == "pending_human_review"
    assert "data:image/png;base64," in document
    assert "</script><script>untrusted question</script>" not in document
    assert "connect-src 'none'" in document
    assert 'type="checkbox" checked' not in document


def test_report_escapes_untrusted_values(tmp_path):
    destination = tmp_path / "report.html"
    report({"mode": "development", "qualified": False, "checks": {},
            "cases": [{"value": "<script>unsafe</script>"}]}, destination)
    assert "<script>unsafe</script>" not in destination.read_text()


def test_ordinary_laptop_cli_cannot_run_qualification(monkeypatch):
    monkeypatch.setattr("tools.qualification.cli.Path.is_dir", lambda self: False)
    with pytest.raises(ValueError, match="remote"):
        require_remote()


def test_final_cli_rejects_incomplete_predictions_before_reading_missing_keys(tmp_path, monkeypatch):
    data = manifest([fixture_case(tmp_path)], "final")
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(data))
    predictions = tmp_path / "attempts.jsonl"
    predictions.write_text("")
    result_path = tmp_path / "result.json"
    monkeypatch.setattr("tools.qualification.cli.require_remote", lambda: None)
    code = main(["score", "--manifest", str(path), "--annotations", str(tmp_path / "keys-deliberately-absent.json"),
                 "--predictions", str(predictions), "--out", str(result_path)])
    assert code == 2
    result = json.loads(result_path.read_text())
    assert not result["qualified"] and result["checks"]["attempt_integrity"]["status"] == "fail"
    assert "No such file" not in str(result)


def test_attempt_admission_requires_exact_final_binding(tmp_path):
    case = fixture_case(tmp_path)
    data = manifest([case])
    row = prediction(case, data)
    assert not validate_attempts(data, [row])
    row["manifest_sha256"] = "changed"
    assert validate_attempts(data, [row])
    row.pop("manifest_sha256")
    assert validate_attempts(data, [row])
    assert not validate_attempts(data, [row], development=True)


def test_duplicate_fast_samples_do_not_satisfy_latency_coverage(tmp_path):
    case = fixture_case(tmp_path)
    timing = {"prediction_set_sha256": "match", "hardware": {"processor": "CPU", "profile": "fixture-only"},
              "samples": [{"case_id": case["id"], "kind": "warm", "seconds": .01, "success": True}] * 20}
    result = timing_checks(timing, [case], load_spec(), "match")
    assert result["warm_speed"]["status"] == "unknown"
    timing["samples"][0] = {"case_id": "not-admitted", "kind": "warm", "seconds": .01, "success": True}
    assert timing_checks(timing, [case], load_spec(), "match")["warm_speed"]["status"] == "fail"


def test_timing_style_cannot_be_relabelled_to_an_easier_bucket(tmp_path):
    case = fixture_case(tmp_path)
    timing = {"prediction_set_sha256": "match", "hardware": {"processor": "CPU", "profile": "fixture-only"},
              "samples": [{"case_id": case["id"], "kind": "cold", "style": "large_sheet", "seconds": 20, "success": True}]}
    assert timing_checks(timing, [case], load_spec(), "match")["warm_speed"]["status"] == "fail"


def test_postrun_visual_reviewer_can_inspect_candidate_without_weakening_gold_review(tmp_path):
    case = fixture_case(tmp_path)
    data = manifest([case])
    output = prediction(case, data)
    reviewer = actor("fixture-postrun-reviewer")
    reviewer["attested_without_predictions"] = False
    checks = {"case_id": case["id"], "prediction_sha256": canonical_hash(output),
              "source_anchors_valid": True, "ids_valid": True, "calculation_replayed": True,
              "scope_preserved": True, "units_valid": True, "scale_supported": True,
              "visual_grounding": True, "visual_review": reviewer}
    result = evaluate(data, annotations(data, [label(case)]), [output], load_spec(), evidence={"checks": [checks]}, development=True)
    assert result["checks"]["visual_grounding"]["status"] == "pass"
    key = label(case)
    key["review"] = reviewer
    assert validate_label(key, case, reviewed=True)
