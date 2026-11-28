"""Remote-only native-area protocol fixtures; no models, keys or source network."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from tools import qualification_native_development as native


def area_case(tmp_path, index):
    path = tmp_path / f"source-{index}.pdf"
    path.write_bytes(f"Engineering fixture only {index}; not a real PDF".encode())
    return {"id": f"area-{index}", "group_id": f"swiss:fixture-building-{index}",
            "drawing_id": f"data/swiss_dwellings/fixture-{index}.pdf", "source_path": path.name,
            "source_sha256": native.common.digest(path), "page_index": 0, "family": "measurement",
            "question_type": "area", "question": f"What is the printed area of room {index}.01?", "unit": "m2"}


def pack(cases, split="development"):
    return {"schema": "planproof-qualification-manifest-v1", "split": split, "input_track": "single_file", "cases": cases}


def test_area_selection_is_exact_twenty_and_stable_before_inference(tmp_path):
    cases = [area_case(tmp_path, index) for index in range(25)]
    selected, receipt = native.select_native_cases(pack(cases), tmp_path, {"cases": []})
    reordered, _ = native.select_native_cases(pack(list(reversed(cases))), tmp_path, {"cases": []})
    assert len(selected) == 20 and selected == reordered
    assert receipt["protocol"] == "native-area-only-20-v1"
    assert receipt["canonical_groups"] == 20
    assert all(row["question_type"] == "area" for row in selected)


def test_counts_lengths_scope_and_images_do_not_enter_area_ablation(tmp_path):
    cases = [area_case(tmp_path, index) for index in range(25)]
    for row, field, value in zip(cases[:4], ("question_type", "question_type", "family", "source_path"),
                                  ("count", "length", "scope", "not-an-area.png")):
        row[field] = value
    selected, _ = native.select_native_cases(pack(cases), tmp_path, {"cases": []})
    assert not {row["id"] for row in selected} & {row["id"] for row in cases[:4]}
    with pytest.raises(ValueError, match="exactly20"):
        native.select_native_cases(pack(cases[:20]), tmp_path, {"cases": []})


@pytest.mark.parametrize("field", ["group_id", "source_sha256", "id"])
def test_every_old_admission_excludes_group_source_or_id(tmp_path, field):
    cases = [area_case(tmp_path, index) for index in range(25)]
    old = {"id": "old-id", "group_id": "old-group", "source_sha256": "a" * 64,
           "drawing_id": "data/other/old.pdf", "source_path": "old.pdf"}
    old[field] = cases[0][field]
    selected, _ = native.select_native_cases(pack(cases), tmp_path, {"cases": [old]})
    assert cases[0]["id"] not in {row["id"] for row in selected}


def test_other_ifc_floor_of_old_group_is_excluded(tmp_path):
    cases = [area_case(tmp_path, index) for index in range(25)]
    cases[0].update(group_id="new-raw-floor", drawing_id="data/ifc_models/house_plan-02-upper.pdf")
    old = {"id": "old-floor", "group_id": "old-raw-floor", "source_sha256": "a" * 64,
           "drawing_id": "data/ifc_models/house_plan-01-ground.pdf", "source_path": "old.pdf"}
    selected, _ = native.select_native_cases(pack(cases), tmp_path, {"cases": [old]})
    assert cases[0]["id"] not in {row["id"] for row in selected}


@pytest.mark.parametrize("split", ["final", "validation"])
def test_final_and_validation_never_enter_native_development(tmp_path, split):
    with pytest.raises(ValueError, match="development"):
        native.select_native_cases(pack([], split), tmp_path, {"cases": []})


def test_keys_siblings_and_swapped_source_bytes_are_rejected(tmp_path):
    cases = [area_case(tmp_path, index) for index in range(20)]
    for field, value in (("expected", 99), ("answer", 99), ("companions", [{"role": "dxf"}])):
        changed = deepcopy(cases)
        changed[0][field] = value
        with pytest.raises(ValueError, match="Keys or sibling"):
            native.select_native_cases(pack(changed), tmp_path, {"cases": []})
    (tmp_path / cases[0]["source_path"]).write_bytes(b"changed source")
    with pytest.raises(ValueError, match="hash mismatch"):
        native.select_native_cases(pack(cases), tmp_path, {"cases": []})


def test_old_selection_identity_is_pinned_not_a_prediction_file(tmp_path):
    path = tmp_path / "old-selected.json"
    path.write_text(json.dumps({"cases": []}))
    with pytest.raises(ValueError, match="identity changed"):
        native.read_old_selection(path)


def test_native_configuration_has_no_model_or_provider_resources():
    config = native.configuration()
    assert config["detector_specs"] == [] and not config["structural_models"]
    assert config["compiler_capsule"] is None and config["ocr_capsule"] is None
    assert not config["gemini_allowed"] and not config["nemotron_allowed"]
    assert not config["sibling_discovery"]


def test_unfinished_workers_retain_every_admission_before_closure(tmp_path):
    cases = [area_case(tmp_path, index) for index in range(2)]
    selected = {**pack(cases), "schema": "planproof-development-selection-v1", "protocol": native.PROTOCOL,
                "keys_in_candidate_context": False}
    native.common.dump(tmp_path / "selected-manifest.json", selected)
    closure = native.finish_and_close(tmp_path, cases)
    assert closure["case_count"] == 2 and closure["publisher_keys_opened"] is False
    for variant in ("baseline", "candidate"):
        path = tmp_path / (variant + "-predictions.jsonl")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(rows) == 2 and all(row["status"] == "failed" for row in rows)
        assert all(row["error_type"] == "ChildInterruptedBeforeTerminalAttempt" for row in rows)
        assert closure["prediction_sha256"][variant] == native.common.digest(path)


def test_nonterminal_prediction_cannot_receive_closed_receipt(tmp_path):
    cases = [area_case(tmp_path, 0)]
    native.common.dump(tmp_path / "selected-manifest.json", pack(cases))
    row = {"case_id": cases[0]["id"], "variant": "baseline", "source_sha256": cases[0]["source_sha256"], "status": "running"}
    (tmp_path / "baseline-predictions.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="nonterminal"):
        native.finish_and_close(tmp_path, cases)
    assert not (tmp_path / "predictions-closed.json").exists()


def test_consumed_registry_is_admission_based_and_contains_no_questions_or_keys(tmp_path):
    old = area_case(tmp_path, 0)
    new = area_case(tmp_path, 1)
    receipt = native.consumed_exclusions({"cases": [old]}, {"cases": [new]}, tmp_path, "old-hash", "new-hash")
    assert receipt["admitted_cases"] == 2 and receipt["questions_or_keys_retained"] is False
    assert set(receipt["source_sha256"]) == {old["source_sha256"], new["source_sha256"]}
    assert "question" not in receipt and "expected" not in receipt
    assert receipt["old40_selected_manifest_sha256"] == "old-hash"


def test_ordinary_laptop_guard_rejects_native_runner(monkeypatch):
    monkeypatch.setattr(Path, "is_dir", lambda self: False)
    with pytest.raises(RuntimeError, match="Kaggle worker"):
        native.common.guard()
