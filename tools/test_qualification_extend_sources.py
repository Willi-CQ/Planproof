"""Remote-only engineering fixtures; no network or real source questions."""
import io
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest

from tools.qualification.records import PUBLIC_CASE_FIELDS
from tools.qualification_extend_sources import (
    Assets, FILE_LIMIT, QUESTION_FIELDS, RANGE_BUDGET, REFERENCE_SHA256,
    audit_base_collisions, bounded_member, copy_base, describe_pack, digest, guard, inventory, new_case,
    project_question, read_projection, read_reference, reference_member_choice,
    relative_name, reserved_group_aliases, source_groups,
)


def projected_input(tmp_path):
    row = {"path": "data/swiss_dwellings/site9999_bldg9999_floor1.pdf", "question": "How many rooms?", "type": "count", "unit": "count"}
    path = tmp_path / "reference-source-000.jsonl"
    path.write_text(json.dumps(row) + "\n")
    receipt = {"partition": "reference_only", "original_reference_sha256": REFERENCE_SHA256,
               "fields": sorted(QUESTION_FIELDS), "rows": 1,
               "shards": [{"file": path.name, "sha256": digest(path.read_bytes())}]}
    (tmp_path / "reference-projection-receipt.json").write_text(json.dumps(receipt))
    return row, path, receipt


def test_bounds_are_selective_not_a_full_download():
    assert RANGE_BUDGET == 512 * 1024 * 1024
    assert FILE_LIMIT == 10 * 1024 * 1024


def test_projection_discards_answers_and_rejects_keys_in_source_shards():
    row = project_question({"path": "data/a.png", "question": "How many windows?", "type": "count", "unit": "count", "answer": 99})
    assert set(row) == QUESTION_FIELDS
    with pytest.raises(ValueError, match="non-public fields"):
        project_question({**row, "answer": 99}, already_projected=True)


@pytest.mark.parametrize("name", ["../secret.pdf", "/absolute.png", "data/final/questions.jsonl", "C:/secret.pdf", "data\\file.png"])
def test_unsafe_and_final_paths_are_sealed(name):
    with pytest.raises(ValueError):
        relative_name(name)


def test_inventory_does_not_open_combined_questions():
    class MetadataOnly:
        def infolist(self):
            info = zipfile.ZipInfo("junction-dataset/questions.jsonl")
            info.file_size, info.compress_size = 123, 12
            return [info]

        def read(self, info):
            raise AssertionError("Combined question contents must remain unopened")
    archive = MetadataOnly()
    members, receipt = inventory(archive, SimpleNamespace(size=9768952082, downloaded=12345))
    assert receipt["actual_archive_bytes"] == 9768952082
    assert receipt["candidate_question_members"][0]["partition_contents_opened"] is False
    with pytest.raises(ValueError, match="combined questions table remains unopened"):
        read_reference(archive, members, None)


def test_ambiguous_reference_partition_is_not_guessed():
    with pytest.raises(ValueError, match="Ambiguous"):
        reference_member_choice({"reference/questions.jsonl": object(), "questions-reference.jsonl": object()})
    assert reference_member_choice({"questions.jsonl": object(), "final/questions.jsonl": object()}) is None


def test_exact_reference_projection_pin_and_payload_hash(tmp_path):
    row, path, receipt = projected_input(tmp_path)
    rows, selection = read_projection(tmp_path)
    assert rows == [row] and selection["answer_keys_retained"] is False
    assert selection["use_policy"] == "evaluation_reference_only_no_training_or_tuning"
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="hash changed"):
        read_projection(tmp_path)
    receipt["original_reference_sha256"] = "a" * 64
    (tmp_path / "reference-projection-receipt.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="exact approved reference"):
        read_projection(tmp_path)


def test_projection_receipt_counts_raw_rows_before_conservative_filter(tmp_path):
    row, path, receipt = projected_input(tmp_path)
    filtered = {**row, "path": "data/a-final-plan.pdf"}
    path.write_text(json.dumps(row) + "\n" + json.dumps(filtered) + "\n")
    receipt["rows"] = 2
    receipt["shards"][0]["sha256"] = digest(path.read_bytes())
    (tmp_path / "reference-projection-receipt.json").write_text(json.dumps(receipt))
    rows, selection = read_projection(tmp_path)
    assert rows == [row]
    assert selection["reference_projection_rows_seen"] == 2
    assert selection["filtered_source_metadata_rows"] == 1


def test_oversized_member_rejected_before_payload_read():
    info = zipfile.ZipInfo("junction-dataset/data/a.png")
    info.file_size, info.compress_size = FILE_LIMIT + 1, 1
    class NoRead:
        def read(self, value):
            raise AssertionError("Oversized source must not be downloaded")
    with pytest.raises(ValueError, match="per-file bound"):
        bounded_member(NoRead(), info)


def test_budget_exhaustion_is_explicit_and_keeps_source_unaccepted(tmp_path):
    info = zipfile.ZipInfo("junction-dataset/data/a.png")
    info.file_size = info.compress_size = 8
    class BudgetReached:
        def read(self, value):
            raise ValueError("Archive range-download budget exceeded")
    assets = Assets(BudgetReached(), {"data/a.png": info}, SimpleNamespace(),
                    {"source_sha256": set(), "decoded_sha256": set()}, tmp_path, tmp_path, lambda p: "unused")
    assert assets.load("data/a.png") is None and assets.exhausted
    assert assets.skipped["range_budget_exhausted"] == 1


def test_raw_and_decoded_exclusions_apply_before_retention(tmp_path):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("junction-dataset/data/a.png", b"fixture-not-real-image")
    stream.seek(0)
    with zipfile.ZipFile(stream) as archive:
        info = archive.infolist()[0]
        raw = digest(b"fixture-not-real-image")
        first = Assets(archive, {"data/a.png": info}, SimpleNamespace(),
                       {"source_sha256": {raw}, "decoded_sha256": set()}, tmp_path, tmp_path, lambda p: "unused")
        assert first.load("data/a.png") is None and first.skipped["known_source_bytes"] == 1
        second = Assets(archive, {"data/a.png": info}, SimpleNamespace(),
                        {"source_sha256": set(), "decoded_sha256": {"known-pixels"}}, tmp_path, tmp_path, lambda p: "known-pixels")
        assert second.load("data/a.png") is None and second.skipped["known_training_or_prior_pixels"] == 1


def test_case_type_provenance_and_unknown_review_stay_explicit(tmp_path):
    helper = SimpleNamespace(family=lambda r: "measurement", language=lambda q: "en")
    row = {"path": "data/a.pdf", "question": "What is the printed area?", "type": "area", "unit": "m2"}
    case = new_case(row, (tmp_path / "a.pdf", "a" * 64, "sources/a.pdf"), helper, "new-group")
    assert case["question_type"] == "area" and "question_type" in PUBLIC_CASE_FIELDS
    assert case["style"] == "pdf_unknown"
    assert not case["freshness"]["known_training_excluded"] and not case["rights"]["reviewed"]
    assert "expected" not in case and "answer" not in case and "annotation" not in case


def test_ifc_floor_views_share_building_identity():
    helper = SimpleNamespace(group=lambda path: "drawing:" + path)
    a, _ = source_groups("data/ifc_models/house_level_0.pdf", helper)
    b, _ = source_groups("data/ifc_models/house_level_1.pdf", helper)
    assert a == b == "ifc:house"


def test_actual_plan_names_and_nested_project_sheets_reserve_base_aliases():
    helper = SimpleNamespace(group=lambda path: "drawing:" + path)
    original = "data/ifc_models/kit-fzk-haus_ac20-fzk-haus_plan-02-dachgeschoss.pdf"
    sibling = "data/ifc_models/kit-fzk-haus_ac20-fzk-haus_plan-01-erdgeschoss.pdf"
    packs = {"final": {"cases": [{"drawing_id": original, "group_id": "drawing:" + original},
                                   {"drawing_id": "data/opening_design/CTR/Prints/sheet-A.pdf", "group_id": "old-sheet"}]}}
    exclusions = {"group_ids": set(), "drawing_ids": set()}
    blocked = reserved_group_aliases(packs, exclusions, helper)
    assert source_groups(sibling, helper)[0] in blocked
    assert source_groups("data/opening_design/CTR/Prints/sheet-B.pdf", helper)[0] in blocked


def test_inherited_floor_collision_removes_only_nonfinal_case(tmp_path):
    helper = SimpleNamespace(group=lambda path: "drawing:" + path)
    common = {"source_path": "sources/a.pdf"}
    original = {**common, "id": "preserve-final", "drawing_id": "data/ifc_models/house_plan-01-ground.pdf",
                "source_sha256": "a" * 64, "group_id": "old-raw-final-group"}
    sibling = {**common, "id": "leaked-validation", "drawing_id": "data/ifc_models/house_plan-02-upper.pdf",
               "source_sha256": "b" * 64, "group_id": "old-other-floor-group"}
    packs = {"final": {"cases": [original]}, "validation": {"cases": [sibling]}, "development": {"cases": []}}
    audit = audit_base_collisions(packs, helper, tmp_path, lambda path: "unused")
    assert packs["final"]["cases"] == [original]
    assert packs["validation"]["cases"] == []
    assert audit["removed_nonfinal_cases"][0]["case_id"] == "leaked-validation"
    assert audit["canonical_group_stats"]["final"]["canonical_groups"] == 1


def test_new_alias_claims_are_checked_even_for_cached_preloads(tmp_path):
    asset = tmp_path / "alias.png"
    asset.write_bytes(b"fixture-only pixels are stubbed")
    cache = Assets(None, {}, SimpleNamespace(), {"source_sha256": set(), "decoded_sha256": set()},
                   tmp_path, tmp_path, lambda path: "same-decoded-pixels")
    first = (asset, "a" * 64, "sources/a.png")
    reencoded = (asset, "b" * 64, "sources/b.png")
    assert cache.claim(first, "validation", "one-group")
    assert cache.claim(first, "validation", "one-group")
    assert not cache.claim(reencoded, "development", "another-group")
    assert cache.skipped["new_source_alias_already_claimed"] == 1


def test_copying_base_preserves_original_final_case_ids_and_sources(tmp_path):
    base, output = tmp_path / "base", tmp_path / "output"
    (base / "sources").mkdir(parents=True)
    output.mkdir()
    payload = b"original-source-fixture"
    (base / "sources/original.pdf").write_bytes(payload)
    case = {"id": "original-final-id", "source_path": "sources/original.pdf", "source_sha256": digest(payload)}
    for split in ("final", "validation", "development"):
        (base / (split + "-draft.json")).write_text(json.dumps({"split": split, "cases": [case] if split == "final" else []}))
    packs = copy_base(base, output)
    assert packs["final"]["cases"] == [case]
    assert (output / "sources/original.pdf").read_bytes() == payload


def test_quota_language_and_source_deficits_remain_visible():
    pack = {"split": "final", "cases": [{"family": "count", "language": "fr", "group_id": "one", "drawing_id": "drawing"}]}
    result = describe_pack(pack, {"language_quotas": {"en": 96, "de": 24, "fi": 24, "fr": 16}})
    assert result["quota_deficits"]["text"] == 16 and result["minimum_group_deficit"] == 59
    assert result["language_deficits"]["en"] == 96 and result["minimum_drawing_deficit"] == 79
    assert not result["qualified"] and result["reviewed_labels"] == 0


def test_laptop_guard(monkeypatch):
    monkeypatch.setattr(Path, "is_dir", lambda self: False)
    with pytest.raises(RuntimeError, match="remote Kaggle worker"):
        guard()
