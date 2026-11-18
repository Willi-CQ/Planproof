"""CPU admission/compute/resume regressions; run only on the remote worker."""
from copy import deepcopy
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import pytest
from jsonschema.exceptions import ValidationError

from tools import free_agent_train as train


@pytest.fixture(autouse=True)
def isolated_default_profile(monkeypatch):
    monkeypatch.delenv("PLANPROOF_TRAIN_EXECUTION_PROFILE", raising=False)


def dataset_fixture(tmp_path, task="router"):
    files = {}
    target = {"operation": "read_text", "scope": {}, "exclusions": [], "quantity_basis": None,
              "steps": [{"tool": "read_text", "arguments": {"query": "104"}}],
              "escalation": "none", "abstain_reason": None}
    parameters = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"], "additionalProperties": False}
    contract = {"tools": {"read_text": {"description": "Synthetic fixture tool", "parameters": parameters}},
                "router_target_schema": {"type": "object"}, "vision_target_schema": {"type": "object"}}
    def put(relative, content):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        files[relative] = train.environment.digest(path)
        return path
    put("tool-contract.json", json.dumps(contract))
    rows = {}
    for index, split in enumerate(train.SPLITS):
        source = f"sources/{index}.png"
        spec = f"sources/{index}.json"
        put(source, f"NOT PNG DATA: source-binding engineering fixture {index}")
        put(spec, json.dumps({"fixture": index}))
        row = {"id": f"fixture-{index}", "group_id": f"owned-fixture-{index}", "scene_family": f"topology-style-{index}",
               "split": split, "language": "en", "target": deepcopy(target), "label_status": "executable_gold",
               "provenance": {"origin": train.ORIGIN, "license": "CC0-1.0", "rights_declaration": "Owned synthetic engineering fixture",
                              "label_method": "executable_synthetic_gold", "review_status": "synthetic_oracle", "not_stoa": True,
                              "source_path": source, "source_sha256": files[source], "scene_spec_path": spec,
                              "scene_spec_sha256": files[spec], "tool_contract_sha256": files["tool-contract.json"]}}
        if task == "router":
            row.update(available_tools=["read_text"], prompt=[{"role": "user", "content": "Read room label 104."}],
                       completion=[{"role": "assistant", "content": json.dumps(target)}])
        else:
            row.update(images=[source], messages=[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Read this label"}]},
                                                {"role": "assistant", "content": json.dumps(target)}])
        rows[split] = row
        put(f"{task}/{split}.jsonl", json.dumps(row) + "\n")
    manifest = {"schema": "planproof-owned-data-v1", "protocol": "planproof-owned-data-v1", "generator": train.ORIGIN,
                "generator_sha256": train.environment.digest(Path(train.__file__).with_name("free_agent_data.py")),
                "files": files, "tool_contract_path": "tool-contract.json", "contract_sha256": files["tool-contract.json"]}
    path = tmp_path / "manifest.json"
    train.environment.dump(path, manifest)
    return rows, manifest, path


def rewrite(tmp_path, rows, manifest, path, task="router"):
    for split, row in rows.items():
        relative = f"{task}/{split}.jsonl"
        (tmp_path / relative).write_text(json.dumps(row) + "\n", encoding="utf-8")
        manifest["files"][relative] = train.environment.digest(tmp_path / relative)
    train.environment.dump(path, manifest)


@pytest.mark.parametrize("task", ["router", "vision"])
def test_only_train_projection_is_admitted_after_all_group_checks(tmp_path, task):
    rows, _, path = dataset_fixture(tmp_path, task)
    admitted, receipt = train.admit_data(task, tmp_path, path)
    assert admitted == [rows["train"]]
    assert receipt["split_counts"] == {split: 1 for split in train.SPLITS}
    assert receipt["independent_human_review"] is False
    assert receipt["evaluation_source_used"] is False


@pytest.mark.parametrize("field", ["group_id", "scene_family", "source_sha256", "scene_spec_sha256"])
def test_group_family_and_source_aliases_cannot_cross_splits(tmp_path, field):
    rows, manifest, path = dataset_fixture(tmp_path)
    first, second = rows["train"], rows["training_source_validation"]
    if field in ("group_id", "scene_family"):
        second[field] = first[field]
    else:
        source_key = "source_path" if field == "source_sha256" else "scene_spec_path"
        second["provenance"][source_key] = first["provenance"][source_key]
        second["provenance"][field] = first["provenance"][field]
    rewrite(tmp_path, rows, manifest, path)
    with pytest.raises(ValueError, match="Cross-split"):
        train.admit_data("router", tmp_path, path)


@pytest.mark.parametrize("change", ["stoa", "teacher", "human", "rights", "unexpected_key", "gold_mismatch", "unknown_tool", "bad_arguments"])
def test_reference_drafts_fake_review_keys_and_invalid_tools_are_rejected(tmp_path, change):
    rows, manifest, path = dataset_fixture(tmp_path)
    row = rows["train"]
    if change == "stoa":
        row["provenance"]["origin"] = "stoa-evaluation"
    elif change == "teacher":
        row["provenance"]["label_method"] = "model_draft"
    elif change == "human":
        row["provenance"]["review_status"] = "independently_reviewed"
    elif change == "rights":
        row["provenance"]["rights_declaration"] = ""
    elif change == "unexpected_key":
        row["expected_answer"] = 99
    elif change == "gold_mismatch":
        row["completion"][0]["content"] = "{}"
    else:
        row["target"]["steps"][0]["tool" if change == "unknown_tool" else "arguments"] = "invented_tool" if change == "unknown_tool" else {"query": "104", "invented": True}
        row["completion"][0]["content"] = json.dumps(row["target"])
    rewrite(tmp_path, rows, manifest, path)
    with pytest.raises((ValueError, ValidationError)):
        train.admit_data("router", tmp_path, path)


def test_registry_and_generator_cannot_be_changed_after_freeze(tmp_path):
    _, manifest, path = dataset_fixture(tmp_path)
    (tmp_path / "sources/0.png").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="file/hash"):
        train.admit_data("router", tmp_path, path)
    manifest["generator_sha256"] = "f" * 64
    train.environment.dump(path, manifest)
    with pytest.raises(ValueError, match="generator identity"):
        train.admit_data("router", tmp_path, path)


def ledger_fixture(tmp_path):
    path = tmp_path / "ledger.json"
    train.environment.dump(path, {"schema": "planproof-training-ledger-v1", "paid_spend_eur": 0,
                                 "free_quota_verified": True, "quota_observed_at": "2026-11-17T00:00:00Z",
                                 "training_device_seconds_max": 7200, "development_device_seconds_max": 21600,
                                 "reserved_final_device_seconds": 7200, "other_development_device_seconds": 0, "attempts": []})
    return path


def test_both_training_admissions_reserve_full_device_time_even_on_failure(tmp_path):
    path = ledger_fixture(tmp_path)
    first = train.reserve_attempt(path, "router", "a" * 64, 2)
    train.finish_attempt(path, first["id"], "failed", 1, {"reason": "engineering fixture failure"})
    train.reserve_attempt(path, "vision", "b" * 64, 2)
    assert sum(a["reserved_device_seconds"] for a in train.read_json(path)["attempts"]) == 7200
    with pytest.raises(ValueError, match="two overall"):
        train.reserve_attempt(path, "router", "c" * 64, 2)


def test_smoke_resume_is_the_same_attempt_and_cannot_change_binding(tmp_path):
    path = ledger_fixture(tmp_path)
    first = train.reserve_attempt(path, "vision", "a" * 64, 2)
    train.finish_attempt(path, first["id"], "smoke_complete", 50, {})
    with pytest.raises(ValueError, match="same admitted"):
        train.reserve_attempt(path, "vision", "different", 2, first["id"])
    resumed = train.reserve_attempt(path, "vision", "a" * 64, 2, first["id"])
    assert resumed["elapsed_wall_seconds"] == 50
    assert len(train.read_json(path)["attempts"]) == 1


def test_exhausted_attempt_cannot_use_final_reserve(tmp_path):
    path = ledger_fixture(tmp_path)
    first = train.reserve_attempt(path, "router", "a" * 64, 2)
    train.finish_attempt(path, first["id"], "interrupted", 1800, {})
    with pytest.raises(ValueError, match="wall limit exhausted"):
        train.reserve_attempt(path, "router", "a" * 64, 2, first["id"])
    ledger = train.read_json(path)
    ledger["other_development_device_seconds"] = 19000
    train.environment.dump(path, ledger)
    with pytest.raises(ValueError, match="final reserve"):
        train.reserve_attempt(path, "vision", "b" * 64, 2)


def test_missing_quota_or_single_gpu_accounting_fails_closed(tmp_path):
    path = ledger_fixture(tmp_path)
    with pytest.raises(ValueError, match="two allocated"):
        train.reserve_attempt(path, "router", "a" * 64, 1)
    ledger = train.read_json(path)
    ledger["free_quota_verified"] = False
    train.environment.dump(path, ledger)
    with pytest.raises(ValueError, match="quota"):
        train.reserve_attempt(path, "router", "a" * 64, 2)


def test_resume_requires_full_state_and_hash_binding(tmp_path):
    for name in ("adapter_config.json", "adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "scaler.pt", "rng_state.pth"):
        (tmp_path / name).write_text("NOT A CHECKPOINT: metadata engineering fixture")
    train.environment.dump(tmp_path / "trainer_state.json", {"global_step": 1})
    receipt = train.checkpoint_binding(tmp_path, "a" * 64)
    assert receipt["scaler_saved"]
    train.verify_checkpoint(tmp_path, "a" * 64)
    with pytest.raises(ValueError, match="another model"):
        train.verify_checkpoint(tmp_path, "b" * 64)
    (tmp_path / "optimizer.pt").write_text("modified")
    with pytest.raises(ValueError, match="identity changed"):
        train.verify_checkpoint(tmp_path, "a" * 64)


def test_adapter_only_export_is_not_resumable(tmp_path):
    (tmp_path / "adapter_model.safetensors").write_bytes(b"engineering fixture")
    with pytest.raises(ValueError, match="resume state"):
        train.checkpoint_binding(tmp_path, "a" * 64)


def test_model_recipes_do_not_quantize_qwen35_or_train_vision_encoder():
    router, vision = train.config("router"), train.config("vision")
    assert router["quantization"] == "nf4_double"
    assert vision["quantization"] is None
    assert vision["freeze_visual"] and vision["freeze_projector"]
    assert vision["assistant_only_loss"] and not vision["bf16"]
    assert vision["job_wall_seconds"] == 1560
    assert vision["allocation_wall_seconds"] == 1800
    assert re.fullmatch(vision["target_modules"], "model.language_model.layers.0.linear_attn.in_proj_qkv")
    assert not re.fullmatch(vision["target_modules"], "model.visual.blocks.0.attn.q_proj")


def test_cli_guard_runs_before_any_heavy_model_import(monkeypatch, tmp_path):
    args = train.cli(["--task", "router", "--data-root", str(tmp_path), "--manifest", str(tmp_path / "manifest.json"),
                      "--model-root", str(tmp_path), "--environment-lock", str(tmp_path / "lock.json"),
                      "--quota-ledger", str(tmp_path / "ledger.json"), "--admission-receipt", str(tmp_path / "admitted.json"),
                      "--out", str(tmp_path / "output")])
    def denied():
        raise RuntimeError("remote-only engineering fixture")
    monkeypatch.setattr(train.environment, "remote_guard", denied)
    with pytest.raises(RuntimeError, match="remote-only"):
        train.run(args)
    assert not args.out.exists()


def test_cpu_mode_needs_no_quota_and_cannot_execute_a_smoke(tmp_path):
    argv = ["--task", "router", "--data-root", str(tmp_path), "--manifest", str(tmp_path / "manifest.json"),
            "--model-root", str(tmp_path), "--environment-lock", str(tmp_path / "lock.json"),
            "--out", str(tmp_path / "cpu-output"), "--admit-only"]
    args = train.cli(argv)
    assert args.quota_ledger is None and args.admit_only
    with pytest.raises(SystemExit):
        train.cli(argv + ["--smoke-only"])
    with pytest.raises(SystemExit):
        train.cli([value for value in argv if value != "--admit-only"])


def test_cpu_admission_branch_precedes_gpu_allocation_and_model_loader(tmp_path, monkeypatch):
    args = train.cli(["--task", "vision", "--data-root", str(tmp_path), "--manifest", str(tmp_path / "manifest.json"),
                      "--model-root", str(tmp_path), "--environment-lock", str(tmp_path / "lock.json"),
                      "--out", str(tmp_path / "cpu-output"), "--admit-only"])
    monkeypatch.setattr(train.environment, "remote_guard", lambda: None)
    def forbidden(*args, **kwargs):
        raise AssertionError("CPU preparation reached a GPU/model/ledger operation")
    monkeypatch.setattr(train, "allocated_devices", forbidden)
    monkeypatch.setattr(train, "load_training_model", forbidden)
    monkeypatch.setattr(train, "reserve_attempt", forbidden)
    monkeypatch.setattr(train, "admit_only", lambda args: {"status": "admitted_cpu_only"})
    assert train.run(args)["status"] == "admitted_cpu_only"


def test_training_requires_complete_cpu_proof_with_identical_source_bindings(tmp_path):
    path = tmp_path / "cpu-admission.json"
    binding = {"configuration_sha256": "a" * 64, "base_revision": "pinned-engineering-fixture"}
    receipt = {"schema": "planproof-training-cpu-admission-v1", "status": "admitted_cpu_only", "binding": binding,
               "task": "router", "execution_profile": "default", "profile_limits": train.config("router")["profile_limits"],
               "examples_scanned": 3000, "models_loaded": False, "gpu_attempt_reserved": False,
               "cuda_initialized": False, "failures": [], "all_prompt_padding_image_masks_verified": True}
    receipt["training_constructor_compatibility"] = {
        "status": "passed", "models_loaded": False, "trainer_instantiated": False, "cuda_initialized": False,
        "execution_profile": "default", "profile_limits": train.config("router")["profile_limits"],
        "tasks": {task: {"actual_config_constructed": True, "trainer_signature_bound": True, "device": "cpu",
                         "fp16": True, "bf16": False, "max_steps": train.config(task)["max_steps"],
                         "warmup_steps": train.config(task)["warmup_steps"]} for task in ("router", "vision")},
    }
    train.environment.dump(path, receipt)
    assert train.verify_cpu_admission(path, binding, 3000) == receipt
    with pytest.raises(ValueError, match="different source"):
        train.verify_cpu_admission(path, binding, 2999)
    with pytest.raises(ValueError, match="different source"):
        train.verify_cpu_admission(path, {**binding, "configuration_sha256": "b" * 64}, 3000)
    for key, value in (("status", "rejected_cpu_only"), ("failures", [{"id": "over-cap"}]), ("models_loaded", True),
                       ("cuda_initialized", True), ("gpu_attempt_reserved", True)):
        changed = deepcopy(receipt)
        changed[key] = value
        train.environment.dump(path, changed)
        with pytest.raises(ValueError):
            train.verify_cpu_admission(path, binding, 3000)


def test_default_cpu_proof_cannot_admit_repair_profile_even_with_identical_data_binding(tmp_path, monkeypatch):
    path = tmp_path / "default-proof.json"
    train.environment.dump(path, {"schema": "planproof-training-cpu-admission-v1", "status": "admitted_cpu_only", "task": "router",
                                 "execution_profile": "default", "profile_limits": train.config("router")["profile_limits"],
                                 "binding": {}, "examples_scanned": 3000})
    monkeypatch.setenv("PLANPROOF_TRAIN_EXECUTION_PROFILE", "repair40")
    with pytest.raises(ValueError, match="different execution profile"):
        train.verify_cpu_admission(path, {}, 3000)


@pytest.mark.parametrize("task,expected_steps", [("router", 6), ("vision", 3)])
def test_training_constructor_contract_preserves_five_percent_warmup_without_removed_kwargs(task, expected_steps, tmp_path):
    cfg = train.config(task)
    kwargs = train.training_arguments_kwargs(cfg, tmp_path / task)
    assert kwargs["warmup_steps"] == expected_steps == cfg["warmup_steps"]
    assert not {"warmup_ratio", "save_safetensors"} & kwargs.keys()
    assert kwargs["fp16"] and not kwargs["bf16"] and not kwargs["tf32"]
    assert kwargs["save_only_model"] is False
    assert kwargs["assistant_only_loss"] == (task == "vision")


def test_actual_pinned_sftconfig_constructors_and_sfttrainer_signature_are_checked_on_cpu():
    pytest.importorskip("torch", reason="Actual constructor regression requires remote training environment")
    pytest.importorskip("trl", reason="Actual pinned TRL configuration required")
    proof = train.training_constructor_fixture()
    assert proof["status"] == "passed" and set(proof["tasks"]) == {"router", "vision"}
    assert proof["runtime_override"] == {"use_cpu": True} and proof["precision_override"] is False
    assert proof["models_loaded"] is False and proof["trainer_instantiated"] is False and proof["cuda_initialized"] is False
    assert proof["tasks"]["router"]["warmup_steps"] == 6 and proof["tasks"]["vision"]["warmup_steps"] == 3
    assert all(row["actual_config_constructed"] and row["trainer_signature_bound"] for row in proof["tasks"].values())


def test_token_mask_proof_without_actual_training_constructors_cannot_admit_gpu(tmp_path):
    path = tmp_path / "legacy-admission.json"
    train.environment.dump(path, {"schema": "planproof-training-cpu-admission-v1", "status": "admitted_cpu_only", "binding": {},
                                 "task": "router", "execution_profile": "default", "profile_limits": train.config("router")["profile_limits"],
                                 "examples_scanned": 1, "models_loaded": False, "gpu_attempt_reserved": False,
                                 "cuda_initialized": False, "failures": [], "all_prompt_padding_image_masks_verified": True})
    with pytest.raises(ValueError, match="SFTConfig construction"):
        train.verify_cpu_admission(path, {}, 1)


def repair_ledger_fixture(tmp_path, monkeypatch):
    old_path = ledger_fixture(tmp_path / "old")
    prior = train.read_json(old_path)
    prior["other_development_device_seconds"] = 12570
    train.environment.dump(old_path, prior)
    for task in ("router", "vision"):
        attempt = train.reserve_attempt(old_path, task, identity_fixture(task), 2)
        train.finish_attempt(old_path, attempt["id"], "failed", 5, {"global_step": None})
    prior_bytes = old_path.read_bytes()
    prior = train.read_json(old_path)
    destination = tmp_path / "repair"
    destination.mkdir()
    source = destination / "prior-training-ledger.json"
    source.write_bytes(prior_bytes)
    pin = train.environment.digest(source)
    monkeypatch.setattr(train, "REPAIR40_PRIOR_LEDGER_SHA256", pin)
    monkeypatch.setenv("PLANPROOF_TRAIN_EXECUTION_PROFILE", "repair40")
    ledger = {"schema": "planproof-training-ledger-v1", "execution_profile": "repair40", "paid_spend_eur": 0,
              "free_quota_verified": True, "quota_observed_at": "2026-11-17T00:00:00Z",
              "training_device_seconds_max": 4800, "development_device_seconds_max": 21600,
              "reserved_final_device_seconds": 7200, "max_lifetime_attempts": 4, "max_attempts_per_task": 2,
              "other_development_device_seconds": 7300, "attempts": [],
              "history": {"schema": "planproof-training-ledger-history-v1", "source_ledger_path": source.name,
                          "source_ledger_sha256": pin, "attempts": deepcopy(prior["attempts"]), "reserved_device_seconds": 7200}}
    path = destination / "quota-ledger.json"
    train.environment.dump(path, ledger)
    return path, source, prior_bytes


def identity_fixture(task):
    return ("a" if task == "router" else "b") * 64


def test_repair40_profile_is_explicit_and_default_limits_unchanged(monkeypatch):
    default = train.config("router")
    assert default["execution_profile"] == "default"
    assert (default["job_wall_seconds"], default["soft_training_seconds"], default["allocation_wall_seconds"]) == (1560, 1200, 1800)
    assert default["training_device_seconds_max"] == 7200
    monkeypatch.setenv("PLANPROOF_TRAIN_EXECUTION_PROFILE", "default")
    assert train.config("router") == default
    monkeypatch.setenv("PLANPROOF_TRAIN_EXECUTION_PROFILE", "repair40")
    repair = train.config("router")
    assert (repair["job_wall_seconds"], repair["soft_training_seconds"], repair["allocation_wall_seconds"]) == (960, 600, 1200)
    assert repair["profile_limits"]["reservation_device_seconds_per_attempt"] == 2400
    assert repair["training_device_seconds_max"] == 4800
    assert repair["max_steps"] == default["max_steps"] and repair["warmup_steps"] == default["warmup_steps"]
    assert train.identity(repair) != train.identity(default)


@pytest.mark.parametrize("value", ["", "DEFAULT", "repair40 ", "repair", "repair400"])
def test_execution_profile_rejects_unknown_or_ambiguous_values(monkeypatch, value):
    monkeypatch.setenv("PLANPROOF_TRAIN_EXECUTION_PROFILE", value)
    with pytest.raises(ValueError, match="Execution profile"):
        train.config("router")


def test_repair40_retains_two_prior_failures_and_allows_only_two_replacements(tmp_path, monkeypatch):
    path, source, prior_bytes = repair_ledger_fixture(tmp_path, monkeypatch)
    for task in ("router", "vision"):
        attempt = train.reserve_attempt(path, task, "c" * 64 if task == "router" else "d" * 64, 2)
        assert attempt["reserved_device_seconds"] == 2400 and attempt["execution_profile"] == "repair40"
        train.finish_attempt(path, attempt["id"], "failed", 3, {"global_step": None})
    ledger = train.read_json(path)
    assert len(ledger["attempts"]) == 2 and len(ledger["history"]["attempts"]) == 2
    assert source.read_bytes() == prior_bytes
    assert ledger["history"]["attempts"] == json.loads(prior_bytes)["attempts"]
    assert ledger["other_development_device_seconds"] + ledger["history"]["reserved_device_seconds"] + sum(a["reserved_device_seconds"] for a in ledger["attempts"]) == 19300
    with pytest.raises(ValueError, match="two overall"):
        train.reserve_attempt(path, "router", "e" * 64, 2)


@pytest.mark.parametrize("change", ["history_rows", "source_bytes", "source_path", "lifetime_limit", "old_row_in_phase"])
def test_repair40_rejects_history_rewrite_missing_bytes_and_hidden_resets(tmp_path, monkeypatch, change):
    path, source, _ = repair_ledger_fixture(tmp_path, monkeypatch)
    ledger = train.read_json(path)
    if change == "history_rows":
        ledger["history"]["attempts"] = []
    elif change == "source_bytes":
        source.write_bytes(b"tampered original ledger")
    elif change == "source_path":
        ledger["history"]["source_ledger_path"] = "../original.json"
    elif change == "lifetime_limit":
        ledger["max_lifetime_attempts"] = 5
    else:
        ledger["attempts"] = [deepcopy(ledger["history"]["attempts"][0])]
    train.environment.dump(path, ledger)
    with pytest.raises(ValueError):
        train.reserve_attempt(path, "router", "c" * 64, 2)


def test_repair40_development_gate_counts_history_once_and_keeps_final_reserve(tmp_path, monkeypatch):
    path, _, _ = repair_ledger_fixture(tmp_path, monkeypatch)
    ledger = train.read_json(path)
    ledger["other_development_device_seconds"] = 10000
    train.environment.dump(path, ledger)
    train.reserve_attempt(path, "router", "c" * 64, 2)
    with pytest.raises(ValueError, match="final reserve"):
        train.reserve_attempt(path, "vision", "d" * 64, 2)
    assert train.read_json(path)["reserved_final_device_seconds"] == 7200


def test_default_profile_cannot_consume_repair_ledger(tmp_path, monkeypatch):
    path, _, _ = repair_ledger_fixture(tmp_path, monkeypatch)
    monkeypatch.delenv("PLANPROOF_TRAIN_EXECUTION_PROFILE")
    with pytest.raises(ValueError):
        train.reserve_attempt(path, "router", "c" * 64, 2)


def test_repair40_resume_keeps_same_reservation_and_cumulative_shorter_deadline(tmp_path, monkeypatch):
    path, source, prior_bytes = repair_ledger_fixture(tmp_path, monkeypatch)
    first = train.reserve_attempt(path, "router", "c" * 64, 2)
    train.finish_attempt(path, first["id"], "smoke_complete", 100, {"global_step": 1})
    resumed = train.reserve_attempt(path, "router", "c" * 64, 2, first["id"])
    assert resumed["reserved_device_seconds"] == 2400 and resumed["elapsed_wall_seconds"] == 100
    assert len(train.read_json(path)["attempts"]) == 1 and source.read_bytes() == prior_bytes
    train.finish_attempt(path, first["id"], "interrupted", 860, {})
    with pytest.raises(ValueError, match="wall limit exhausted"):
        train.reserve_attempt(path, "router", "c" * 64, 2, first["id"])


def retry_ledger_fixture(tmp_path, monkeypatch):
    path, source, original_bytes = repair_ledger_fixture(tmp_path, monkeypatch)
    for task in ("router", "vision"):
        attempt = train.reserve_attempt(path, task, ("c" if task == "router" else "d") * 64, 2)
        train.finish_attempt(path, attempt["id"], "failed", 5, {"global_step": None})
    repair_bytes = path.read_bytes()
    repair = train.read_json(path)
    destination = tmp_path / "retry"
    destination.mkdir()
    (destination / "prior-training-ledger.json").write_bytes(original_bytes)
    prior = destination / "prior-repair-ledger.json"
    prior.write_bytes(repair_bytes)
    monkeypatch.setattr(train, "RETRY30_PRIOR_LEDGER_SHA256", train.environment.digest(prior))
    monkeypatch.setenv("PLANPROOF_TRAIN_EXECUTION_PROFILE", "retry30")
    ledger = {**repair, "execution_profile": "retry30", "training_device_seconds_max": 3600,
              "max_lifetime_attempts": 6, "max_attempts_per_task": 3, "other_development_device_seconds": 10656,
              "attempts": [], "history": {"schema": "planproof-training-ledger-history-v2",
                  "source_ledger_path": prior.name, "source_ledger_sha256": train.environment.digest(prior),
                  "original_ledger_path": source.name, "original_ledger_sha256": train.environment.digest(source),
                  "reserved_device_seconds": 12000, "attempts": repair["history"]["attempts"] + repair["attempts"]},
              "accounting": {"basis": "closed_actual_allocation", "closed_actual_device_seconds": 10656,
                  "historical_reserved_device_seconds": 12000, "released_unused_reservation": True,
                  "historical_cost_already_in_global_actual": True,
                  "owner_instruction": "okay, then go on and please try again",
                  "authorization": "explicit_owner_retry30_after_four_failed_attempts",
                  "attestation_source": "Synthetic root-attestation engineering fixture, not a real quota observation"}}
    result = destination / "quota-ledger.json"
    train.environment.dump(result, ledger)
    return result, prior, repair_bytes, original_bytes


def test_retry30_retains_four_failures_and_charges_closed_actual_once(tmp_path, monkeypatch):
    path, prior, repair_bytes, original_bytes = retry_ledger_fixture(tmp_path, monkeypatch)
    cfg = train.config("router")
    assert (cfg["job_wall_seconds"], cfg["soft_training_seconds"], cfg["allocation_wall_seconds"]) == (660, 360, 900)
    assert cfg["amp_initial_scale"] == 128 and cfg["warmup_steps"] == 6 and cfg["max_steps"] == 120
    for task in ("router", "vision"):
        attempt = train.reserve_attempt(path, task, ("e" if task == "router" else "f") * 64, 2)
        assert attempt["reserved_device_seconds"] == 1800 and attempt["execution_profile"] == "retry30"
        train.finish_attempt(path, attempt["id"], "failed", 5, {"global_step": None})
    ledger = train.read_json(path)
    assert len(ledger["history"]["attempts"]) == 4 and len(ledger["attempts"]) == 2
    assert ledger["history"]["reserved_device_seconds"] == 12000
    assert ledger["other_development_device_seconds"] + sum(row["reserved_device_seconds"] for row in ledger["attempts"]) == 14256
    assert prior.read_bytes() == repair_bytes and (path.parent / "prior-training-ledger.json").read_bytes() == original_bytes
    with pytest.raises(ValueError, match="two overall"):
        train.reserve_attempt(path, "router", "9" * 64, 2)


@pytest.mark.parametrize("change", ["raw", "rows", "low_actual", "double_accounting", "unauthorized", "over_budget"])
def test_retry30_rejects_history_reset_or_unattested_accounting(tmp_path, monkeypatch, change):
    path, prior, _, _ = retry_ledger_fixture(tmp_path, monkeypatch)
    ledger = train.read_json(path)
    if change == "raw":
        prior.write_bytes(b"rewritten")
    elif change == "rows":
        ledger["history"]["attempts"].pop()
    elif change == "low_actual":
        ledger["accounting"]["closed_actual_device_seconds"] = ledger["other_development_device_seconds"] = 10655
    elif change == "double_accounting":
        ledger["other_development_device_seconds"] += 12000
    elif change == "unauthorized":
        ledger["accounting"]["released_unused_reservation"] = False
    else:
        ledger["accounting"]["closed_actual_device_seconds"] = ledger["other_development_device_seconds"] = 19000
    train.environment.dump(path, ledger)
    with pytest.raises(ValueError):
        train.reserve_attempt(path, "router", "e" * 64, 2)


def test_retry30_real_cpu_amp_state_api_preserves_nondefault_resume(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("PLANPROOF_TRAIN_EXECUTION_PROFILE", "retry30")
    result = train.cpu_amp_scale_fixture()
    before = result["configuration"]["before"]
    after = result["configuration"]["after"]
    assert after == {**before, "scale": 128.0}
    assert result["resumed_state"]["scale"] == 32 and result["resumed_state"]["_growth_tracker"] == 7
    assert result["optimizer_steps"] == 0 and not result["cuda_initialized"]
    disabled = torch.amp.GradScaler("cpu", enabled=False)
    with pytest.raises(RuntimeError, match="fresh enabled scaler"):
        train.configure_amp_initial_scale(disabled, train.config("router"))


def test_schemafull_conditions_only_global_source_turns_without_gold_or_double_injection(tmp_path, monkeypatch):
    _, _, manifest = dataset_fixture(tmp_path)
    rows, original_admission = train.admit_data("router", tmp_path, manifest)
    original = deepcopy(rows)
    unchanged, metadata = train.condition_source_rows("router", rows, tmp_path, manifest, train.config("router"))
    assert unchanged is rows and metadata is None
    monkeypatch.setenv("PLANPROOF_TRAIN_EXECUTION_PROFILE", "schemafull")
    cfg = train.config("router")
    conditioned, admission = train.admit_training_data("router", tmp_path, manifest, cfg)
    assert rows == original and conditioned[0]["completion"] == original[0]["completion"]
    assert conditioned[0]["target"] == original[0]["target"]
    assert "PLANPROOF_PUBLIC_OUTPUT_CONTRACT_V2" in conditioned[0]["prompt"][0]["content"]
    assert all(turn["role"] != "assistant" for turn in conditioned[0]["prompt"])
    twice, repeat = train.condition_source_rows("router", conditioned, tmp_path, manifest, cfg)
    assert twice == conditioned and repeat == admission["public_schema_conditioning"]
    assert admission["manifest_sha256"] == original_admission["manifest_sha256"]
    assert admission["public_schema_conditioning"]["conditioned_examples"] == len(rows)
    changed_gold = deepcopy(conditioned)
    changed_gold[0]["completion"][0]["content"] = "GOLD_ONLY_SENTINEL"
    changed_gold[0]["target"] = {"GOLD_ONLY_SENTINEL": True}
    _, after = train.condition_source_rows("router", changed_gold, tmp_path, manifest, cfg)
    assert after["conditioned_public_inputs_sha256"] == repeat["conditioned_public_inputs_sha256"]


def test_schemafull_vision_preserves_assistant_target_bytes_and_conditions_heldout_without_assistant(tmp_path, monkeypatch):
    _, _, manifest = dataset_fixture(tmp_path, "vision")
    rows, _ = train.admit_data("vision", tmp_path, manifest)
    original = deepcopy(rows)
    monkeypatch.setenv("PLANPROOF_TRAIN_EXECUTION_PROFILE", "schemafull")
    conditioned, admission = train.admit_training_data("vision", tmp_path, manifest, train.config("vision"))
    assert rows == original
    assert conditioned[0]["messages"][-1] == original[0]["messages"][-1]
    assert conditioned[0]["messages"][0]["role"] == "system"
    public = deepcopy(original)
    for row in public:
        row["messages"] = [turn for turn in row["messages"] if turn["role"] != "assistant"]
        row.pop("target", None)
    heldout, binding = train.condition_source_rows("vision", public, tmp_path, manifest, train.config("vision"))
    assert all(turn["role"] != "assistant" for turn in heldout[0]["messages"])
    assert heldout[0]["messages"] == conditioned[0]["messages"][:-1]
    assert binding["conditioning_sha256"] == admission["public_schema_conditioning"]["conditioning_sha256"]


def schemafull_ledger_fixture(tmp_path, monkeypatch):
    path, repair_source, repair_bytes, original_bytes = retry_ledger_fixture(tmp_path, monkeypatch)
    for task in ("router", "vision"):
        attempt = train.reserve_attempt(path, task, ("e" if task == "router" else "f") * 64, 2)
        train.finish_attempt(path, attempt["id"], "completed", 300, {"global_step": 7 if task == "router" else 9})
    prior_bytes = path.read_bytes()
    prior = train.read_json(path)
    destination = tmp_path / "schemafull"
    destination.mkdir()
    (destination / "prior-training-ledger.json").write_bytes(original_bytes)
    (destination / "prior-repair-ledger.json").write_bytes(repair_bytes)
    retry = destination / "prior-retry-ledger.json"
    retry.write_bytes(prior_bytes)
    monkeypatch.setattr(train, "SCHEMAFULL_PRIOR_LEDGER_SHA256", train.environment.digest(retry))
    monkeypatch.setenv("PLANPROOF_TRAIN_EXECUTION_PROFILE", "schemafull")
    ledger = {**prior, "execution_profile": "schemafull", "task": "router", "training_device_seconds_max": 6600,
              "development_device_seconds_max": 43200, "max_lifetime_attempts": 8, "max_attempts_per_task": 4,
              "global_phase_max_attempts": 2, "other_development_device_seconds": 14000, "attempts": [],
              "history": {"schema": "planproof-training-ledger-history-v3", "source_ledger_path": retry.name,
                  "source_ledger_sha256": train.environment.digest(retry), "repair_ledger_path": repair_source.name,
                  "repair_ledger_sha256": train.environment.digest(repair_source),
                  "original_ledger_path": "prior-training-ledger.json", "original_ledger_sha256": train.REPAIR40_PRIOR_LEDGER_SHA256,
                  "attempts": prior["history"]["attempts"] + prior["attempts"], "reserved_device_seconds": 15600},
              "accounting": {"basis": "closed_actual_allocation", "closed_actual_device_seconds": 14000,
                  "other_open_reserved_device_seconds": 10200, "historical_reserved_device_seconds": 15600,
                  "released_unused_reservation": True, "historical_cost_already_in_global_actual": True,
                  "authorization": "explicit_owner_overnight_schemafull", "owner_instruction": "Owned fixture overnight authorization",
                  "attestation_source": "Synthetic fresh quota fixture; not a real observation"}}
    result = destination / "quota-ledger.json"
    train.environment.dump(result, ledger)
    return result, retry, prior_bytes


def test_schemafull_single_job_retains_six_rows_and_peer_reservations_once(tmp_path, monkeypatch):
    path, retry, prior_bytes = schemafull_ledger_fixture(tmp_path, monkeypatch)
    cfg = train.config("router")
    assert cfg["development_device_seconds_max"] == 43200 and cfg["soft_training_seconds"] == 2700
    assert cfg["job_wall_seconds"] == 2940 and cfg["allocation_wall_seconds"] == 3300
    assert cfg["max_steps"] == 120 and train.config("vision")["max_steps"] == 60
    assert cfg["max_tokens"] == 1152 and train.config("vision")["max_tokens"] == 1408
    assert cfg["context_cap_evidence"]["maximum_observed_tokens"] == 1121
    assert cfg["profile_limits"]["global_phase_max_attempts"] == 2
    attempt = train.reserve_attempt(path, "router", "8" * 64, 2)
    assert attempt["reserved_device_seconds"] == 6600
    ledger = train.read_json(path)
    assert len(ledger["history"]["attempts"]) == 6 and ledger["history"]["reserved_device_seconds"] == 15600
    assert len(ledger["attempts"]) == 1 and retry.read_bytes() == prior_bytes
    with pytest.raises(ValueError, match="single declared task"):
        train.reserve_attempt(path, "vision", "9" * 64, 2)
    with pytest.raises(ValueError, match="one admitted task"):
        train.reserve_attempt(path, "router", "a9" * 32, 2)
    ledger["accounting"]["other_open_reserved_device_seconds"] = 30000
    train.environment.dump(path, ledger)
    with pytest.raises(ValueError, match="twelve device-hours"):
        train.reserve_attempt(path, "router", "a9" * 32, 2)


def test_token_report_counts_entire_untruncated_distribution():
    assert train.token_distribution([]) == {"count": 0}
    report = train.token_distribution(list(range(1, 101)))
    assert report == {"count": 100, "min": 1, "p50": 50, "p90": 90, "p95": 95, "p99": 99, "max": 100}
    assert train.token_distribution([3000, 800, 1025])["max"] == 3000


def test_router_training_projection_explicitly_disables_thinking_without_gold_leak(monkeypatch):
    class Dataset:
        @staticmethod
        def from_list(rows):
            return rows
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(Dataset=Dataset, Image=None, Sequence=None))
    row = {"prompt": [{"role": "user", "content": "Question source"}],
           "completion": [{"role": "assistant", "content": "{}"}], "target": {"never": "copied outside completion"}}
    tokenizer = object()
    def prepare(actual, record):
        assert actual is tokenizer and record is row
        return {"input_ids": [10, 11, 2], "attention_mask": [1, 1, 1], "labels": [-100, 11, 2]}
    monkeypatch.setattr(train, "prepare_router_example", prepare)
    projected = train.project_dataset("router", [row], Path("unused"), tokenizer)
    assert projected[0]["labels"] == [-100, 11, 2]
    assert set(projected[0]) == {"input_ids", "attention_mask", "labels"}
    assert "chat_template_kwargs" not in row
    assert train.config("router")["router_chat_template_kwargs"] == {"enable_thinking": False}


def test_soft_training_deadline_is_a_save_stop_not_an_exception():
    cfg = train.config("vision")
    assert train.training_stop_reason(cfg, 1, 10, True) == "smoke_verified"
    assert train.training_stop_reason(cfg, 2, 1201, False) == "time_budget"
    assert train.training_stop_reason(cfg, cfg["max_steps"], 500, False) == "max_steps"
    assert train.training_stop_reason(cfg, 2, 100, False) is None


def test_probe_uses_four_fixed_source_only_rows_with_conservative_group_caps(tmp_path):
    rows, manifest, path = dataset_fixture(tmp_path)
    for split in ("training_source_validation", "training_source_test"):
        expanded = [{**deepcopy(rows[split]), "id": f"{split}-{suffix}"} for suffix in ("d", "b", "c", "a")]
        relative = f"router/{split}.jsonl"
        (tmp_path / relative).write_text("".join(json.dumps(row) + "\n" for row in expanded), encoding="utf-8")
        manifest["files"][relative] = train.environment.digest(tmp_path / relative)
    train.environment.dump(path, manifest)
    public, selection = train.select_probe_inputs("router", tmp_path, path)
    assert len(public) == 4 and selection["groups"] == 2
    assert selection["split_counts"] == {"training_source_validation": 2, "training_source_test": 2}
    assert all(row["id"].endswith(("-a", "-b")) for row in public)
    assert all(not {"target", "completion", "expected", "source_facts"} & row.keys() for row in public)
    assert all(turn["role"] in ("system", "user") for row in public for turn in row["prompt"])


def test_visual_probe_strips_assistant_and_reserves_ocr_and_inventory_by_public_ids(tmp_path):
    rows, manifest, path = dataset_fixture(tmp_path, "vision")
    for split in ("training_source_validation", "training_source_test"):
        expanded = [{**deepcopy(rows[split]), "id": f"{split}-{suffix}"} for suffix in ("inventory-00", "inventory-01", "visual-00", "visual-01")]
        relative = f"vision/{split}.jsonl"
        (tmp_path / relative).write_text("".join(json.dumps(row) + "\n" for row in expanded), encoding="utf-8")
        manifest["files"][relative] = train.environment.digest(tmp_path / relative)
    train.environment.dump(path, manifest)
    public, selection = train.select_probe_inputs("vision", tmp_path, path)
    assert len(public) == 4 and selection["groups"] == 2
    assert sum("-visual-" in row["id"] for row in public) == 2
    assert sum("-inventory-" in row["id"] for row in public) == 2
    assert all(turn["role"] != "assistant" for row in public for turn in row["messages"])
    assert all("target" not in row and "completion" not in row for row in public)


def test_probe_rejoins_gold_only_after_immutable_prediction_closure(tmp_path):
    rows, _, path = dataset_fixture(tmp_path)
    public, selection = train.select_probe_inputs("router", tmp_path, path)
    out = tmp_path / "probe"
    out.mkdir()
    train.environment.dump(out / "selected-inputs.json", selection)
    with pytest.raises(FileNotFoundError):
        train.grade_closed_probe("router", tmp_path, path, out)
    predictions = []
    gold = {row["id"]: row["target"] for row in rows.values()}
    for index, case in enumerate(public):
        for mode in ("base", "adapter"):
            predictions.append({"id": case["id"], "mode": mode, "split": case["split"], "status": "answered",
                                "output": "malformed" if mode == "adapter" and index == 0 else json.dumps(gold[case["id"]])})
    train.close_probe_predictions(out / "predictions.jsonl", out / "selected-inputs.json", predictions)
    score = train.grade_closed_probe("router", tmp_path, path, out)
    assert score["aggregate"]["base"]["exact_targets"] == 2
    assert score["aggregate"]["adapter"]["attempts"] == 2
    assert score["aggregate"]["adapter"]["exact_targets"] == 1
    assert score["qualified"] is False and score["end_to_end_accuracy"] is None
    with pytest.raises(ValueError, match="immutable"):
        train.close_probe_predictions(out / "predictions.jsonl", out / "selected-inputs.json", predictions)
    (out / "predictions.jsonl").write_text("tampered")
    with pytest.raises(ValueError, match="changed after closure"):
        train.grade_closed_probe("router", tmp_path, path, out)


def test_approximate_visual_boxes_receive_iou_credit_separate_from_exact_json():
    from jsonschema import Draft202012Validator
    expected = {"kind": "source_observation", "category": "text", "text": "104", "visibility": "fully_visible",
                "bbox": [10, 10, 110, 110], "source_bbox": [20, 20, 120, 120]}
    predicted = {**expected, "bbox": [11, 11, 110, 110]}
    metrics = train.probe_case_metrics({"status": "answered", "output": json.dumps(predicted)}, expected, "vision", Draft202012Validator({"type": "object"}))
    assert not metrics["exact_target"]
    assert metrics["strict_json"] and metrics["schema_valid"] and metrics["text_exact"]
    assert metrics["box_iou"] > 0.9 and metrics["box_match_iou50"]
    assert metrics["status_correct"] and metrics["category"]
    assert train.bbox_iou([0, 0, float("nan"), 10], [0, 0, 10, 10]) == 0


def test_inventory_box_matching_is_one_to_one_and_count_consistency_is_reported():
    from jsonschema import Draft202012Validator
    expected = {"kind": "local_inventory", "category": "door", "count": 2, "coverage": "complete_procedural_source",
                "objects": [{"category": "door", "bbox": [0, 0, 100, 100]}, {"category": "door", "bbox": [200, 200, 300, 300]}]}
    predicted = {**expected, "objects": [expected["objects"][0]]}
    metrics = train.probe_case_metrics({"status": "answered", "output": json.dumps(predicted)}, expected, "vision", Draft202012Validator({"type": "object"}))
    assert metrics["count_exact"] and not metrics["count_consistent_with_objects"]
    assert metrics["matched_objects"] == 1 and metrics["expected_objects"] == 2 and metrics["proposed_objects"] == 1


def test_posttrain_probe_defers_without_model_access_when_stage_budget_is_short(tmp_path):
    _, _, manifest = dataset_fixture(tmp_path)
    out = tmp_path / "run"
    out.mkdir()
    args = SimpleNamespace(out=out, data_root=tmp_path, manifest=manifest)
    result = train.paired_generation_probe(None, None, train.config("router"), args, remaining_wall_seconds=100)
    assert result["status"] == "not_run_budget"
    assert (out / "paired-probe/selected-inputs.json").is_file()
    assert not (out / "paired-probe/predictions.jsonl").exists()


def test_vision_normalization_uses_one_arrow_content_type_and_keeps_target_bytes():
    target = '{"text":"Büro104","bbox":[1,2,3,4]}'
    source = [{"role": "system", "content": "Source instructions"},
              {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Read this source"}]},
              {"role": "assistant", "content": target}]
    converted = train.normalize_vision_messages(source)
    assert all(isinstance(message["content"], list) for message in converted)
    assert converted[-1]["content"] == [{"type": "text", "text": target}]
    assert source[-1]["content"] == target
    converted[1]["content"][1]["text"] = "changed fixture"
    assert source[1]["content"][1]["text"] == "Read this source"


def test_real_arrow_accepts_normalized_image_user_and_text_assistant_content():
    datasets = pytest.importorskip("datasets", reason="Real Arrow fixture runs in installed remote training environment")
    target = '{"text":"104"}'
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Source"}]},
                {"role": "assistant", "content": target}]
    actual = datasets.Dataset.from_list([{"messages": train.normalize_vision_messages(messages), "images": []}])
    assert actual[0]["messages"][1]["content"][0]["text"] == target
    assert actual[0]["messages"][0]["content"][0]["type"] == "image"


def test_shipped_text_collator_consumes_prebuilt_masked_labels_and_padding():
    pytest.importorskip("torch", reason="Real collator fixture runs on remote CPU")
    pytest.importorskip("trl", reason="Pinned TRL required for actual constructor regression")
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling
    actual = DataCollatorForLanguageModeling(pad_token_id=0)([
        {"input_ids": [10, 11, 2], "labels": [-100, 11, 2]},
        {"input_ids": [10, 2], "labels": [-100, 2]},
    ])
    assert actual["labels"].tolist() == [[-100, 11, 2], [-100, 2, -100]]


def test_real_package_compatibility_fixture_reports_actual_interfaces():
    pytest.importorskip("torch")
    pytest.importorskip("datasets")
    pytest.importorskip("trl")
    proof = train.cpu_compatibility_fixture()
    assert proof["real_arrow_typed_content_passed"] and proof["real_text_collator_masked_labels_passed"]
    assert proof["vision_constructor_kwargs_bound"] and proof["models_loaded"] is False
    assert "chat_template" in proof["runtime_interfaces"]["vision_collator_signature"]


class BoundaryTokenizerFixture:
    """Synthetic BPE boundary example; not a substitute for pinned Qwen checks."""
    eos_token = "<|im_end|>"
    prefix_text = "HEADER<think>\n\n</think>\n\n"
    target = '{"scope":"all"}'
    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs):
        assert kwargs["enable_thinking"] is False
        if add_generation_prompt:
            return [10, 11] if tokenize else self.prefix_text
        return [10, 99, 2, 30] if tokenize else self.prefix_text + self.target + self.eos_token + "\n"
    def encode(self, text, add_special_tokens):
        assert add_special_tokens is False and text == self.target + self.eos_token + "\n"
        return [20, 2, 30]
    def decode(self, ids, **kwargs):
        return "".join({10: "HEADER", 11: self.prefix_text[6:], 99: self.prefix_text[6:] + self.target,
                        20: self.target, 2: self.eos_token, 30: "\n"}[token] for token in ids)


def test_conditional_router_stream_preserves_native_bytes_and_prefix_despite_bpe_boundary():
    tokenizer = BoundaryTokenizerFixture()
    row = {"id": "synthetic-token-boundary-fixture", "prompt": [{"role": "user", "content": "Scope?"}],
           "completion": [{"role": "assistant", "content": tokenizer.target}]}
    diagnostic = train.router_boundary_diagnostic(tokenizer, row)
    assert diagnostic["native_text_prefix_matches"] and not diagnostic["native_token_prefix_matches"]
    assert diagnostic["first_divergent_token_index"] == 1
    prepared = train.prepare_router_example(tokenizer, row)
    assert prepared["input_ids"][:2] == [10, 11]
    assert prepared["labels"] == [-100, -100, 20, 2, 30]
    assert tokenizer.decode(prepared["input_ids"]) == tokenizer.prefix_text + tokenizer.target + tokenizer.eos_token + "\n"


def test_router_preparation_rejects_changed_native_control_format_instead_of_masking_offsets():
    tokenizer = BoundaryTokenizerFixture()
    original = tokenizer.apply_chat_template
    def changed(messages, tokenize, add_generation_prompt, **kwargs):
        value = original(messages, tokenize, add_generation_prompt, **kwargs)
        return value.replace("<think>", "<changed>") if not tokenize and not add_generation_prompt else value
    tokenizer.apply_chat_template = changed
    row = {"prompt": [{"role": "user", "content": "Source"}], "completion": [{"role": "assistant", "content": tokenizer.target}]}
    with pytest.raises(ValueError, match="Native nonthinking rendered conversation differs"):
        train.prepare_router_example(tokenizer, row)


@pytest.mark.parametrize("value", [[10, 11], {"input_ids": [10, 11]}, {"input_ids": [[10, 11]]},
                                   SimpleNamespace(ids=[10, 11]), [SimpleNamespace(ids=[10, 11])]])
def test_token_ids_extracts_exactly_one_integer_sequence_from_actual_api_shapes(value):
    assert train.token_ids(value) == [10, 11]


@pytest.mark.parametrize("value", [{"attention_mask": [1, 1]}, {"input_ids": [[10], [11]]},
                                   {"input_ids": ["10", "11"]}, [True, 11], [-1, 11]])
def test_token_ids_rejects_missing_ids_multiple_sources_and_noninteger_sequences(value):
    with pytest.raises(ValueError):
        train.token_ids(value)


def test_router_diagnostic_and_conditional_preparation_handle_batchencoding_and_encoding():
    class BatchTokenizer(BoundaryTokenizerFixture):
        def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs):
            value = super().apply_chat_template(messages, tokenize, add_generation_prompt, **kwargs)
            return {"input_ids": [value]} if tokenize else value
        def encode(self, text, add_special_tokens):
            return SimpleNamespace(ids=super().encode(text, add_special_tokens))
    tokenizer = BatchTokenizer()
    row = {"id": "encoding-container-regression", "prompt": [{"role": "user", "content": "Source"}],
           "completion": [{"role": "assistant", "content": tokenizer.target}]}
    diagnostic = train.router_boundary_diagnostic(tokenizer, row)
    assert diagnostic["first_divergent_token_index"] == 1
    assert diagnostic["prefix_boundary_ids"] == [10, 11]
    assert train.prepare_router_example(tokenizer, row)["labels"] == [-100, -100, 20, 2, 30]


def test_real_fast_encoding_and_transformers_batchencoding_are_never_sliced_as_token_ids():
    tokenizers = pytest.importorskip("tokenizers", reason="Installed remote tokenizer package required")
    transformers = pytest.importorskip("transformers", reason="Installed remote Transformers required")
    fast = tokenizers.Tokenizer(tokenizers.models.WordLevel({"[UNK]": 0, "router": 10, "fixture": 11}, unk_token="[UNK]"))
    fast.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    encoding = fast.encode("router fixture")
    batch = transformers.BatchEncoding({"input_ids": [[10, 11]]}, encoding=[encoding])
    assert train.token_ids(encoding) == [10, 11]
    assert train.token_ids(batch) == [10, 11]


def test_actual_tensor_mask_excludes_prompt_image_padding_and_requires_end_turn():
    torch = pytest.importorskip("torch", reason="Tensor-mask checks require a remote CPU torch installation")
    class Tokenizer:
        eos_token_id = 2
        unk_token_id = None
        @staticmethod
        def convert_tokens_to_ids(token):
            return {"<|image_pad|>": 77, "<|vision_end|>": 80}.get(token)
    batch = {"input_ids": torch.tensor([[10, 77, 80, 11, 2, 0]]),
             "labels": torch.tensor([[-100, -100, -100, 11, 2, -100]]),
             "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 0]]),
             "pixel_values": torch.zeros((1, 3, 2, 2)), "image_grid_thw": torch.tensor([[1, 16, 16]])}
    allowed = torch.tensor([[0, 0, 0, 1, 1, 0]])
    report = train.validate_loss_batch(batch, allowed, Tokenizer(), train.config("vision"))
    assert report["supervised_tokens"] == 2
    changed = {key: value.clone() for key, value in batch.items()}
    changed["labels"][0, 0] = 10
    with pytest.raises(ValueError, match="mask differs"):
        train.validate_loss_batch(changed, allowed, Tokenizer(), train.config("vision"))
    changed = {key: value.clone() for key, value in batch.items()}
    changed["labels"][0, 1] = 77
    with pytest.raises(ValueError, match="Image boundary"):
        train.validate_loss_batch(changed, torch.tensor([[0, 1, 0, 1, 1, 0]]), Tokenizer(), train.config("vision"))
    changed = {key: value.clone() for key, value in batch.items()}
    changed["labels"][0, 4] = -100
    with pytest.raises(ValueError, match="end-of-turn"):
        train.validate_loss_batch(changed, torch.tensor([[0, 0, 0, 1, 0, 0]]), Tokenizer(), train.config("vision"))


def test_adapter_master_restoration_preserves_original_values_and_frozen_base():
    torch = pytest.importorskip("torch")
    model = torch.nn.Module()
    model.lora_A = torch.nn.Parameter(torch.tensor([0.123456789, 0.987654321]))
    model.base = torch.nn.Parameter(torch.tensor([0.25], dtype=torch.float16), requires_grad=False)
    original = model.lora_A.detach().clone()
    frozen_id = id(model.base)
    parameter_id = id(model.lora_A)
    saved = train.snapshot_adapter_masters(model)
    model.lora_A.data = model.lora_A.data.bfloat16()
    assert not torch.equal(model.lora_A.float(), original)
    with pytest.raises(RuntimeError, match="FP32 LoRA master"):
        train.assert_fp32_adapter_masters(model)
    report = train.restore_adapter_masters(model, saved)
    assert report["changed_trainable_tensors"] == 1 and report["original_master_values_preserved"]
    assert id(model.lora_A) == parameter_id and torch.equal(model.lora_A, original)
    assert id(model.base) == frozen_id and model.base.dtype == torch.float16
    model.lora_B = torch.nn.Parameter(torch.ones(1))
    with pytest.raises(RuntimeError, match="changed the admitted trainable adapter set"):
        train.restore_adapter_masters(model, saved)


@pytest.mark.parametrize("kind,message", [("missing", "Absent adapter"), ("zero", "All adapter gradients are zero"),
                                         ("nan", "Nonfinite adapter"), ("inf", "Nonfinite adapter"),
                                         ("bf16", "Non-FP32 adapter")])
def test_gradient_diagnostics_distinguish_missing_zero_nonfinite_and_bf16(kind, message):
    torch = pytest.importorskip("torch")
    dtype = torch.bfloat16 if kind == "bf16" else torch.float32
    model = torch.nn.Module()
    model.lora_A = torch.nn.Parameter(torch.ones(2, dtype=dtype))
    values = {"zero": 0.0, "nan": float("nan"), "inf": float("inf"), "bf16": 1.0}
    if kind != "missing":
        model.lora_A.grad = torch.full_like(model.lora_A, values[kind])
    report = train.gradient_inventory(model, scale=65536.0, stage="synthetic_pre_unscale")
    assert report["grad_scaler_scale"] == 65536.0 and not report["overflow_cause_proven"]
    assert report["missing_tensors"] == int(kind == "missing")
    assert report["bf16_tensors"] == int(kind == "bf16")
    assert report["nan_elements"] == (2 if kind == "nan" else 0)
    assert report["infinite_elements"] == (2 if kind == "inf" else 0)
    with pytest.raises(RuntimeError, match=message):
        train.validate_gradient_inventory(report)


def test_finite_gradient_diagnostic_retains_partially_missing_tensor_count():
    torch = pytest.importorskip("torch")
    model = torch.nn.Module()
    model.lora_A = torch.nn.Parameter(torch.ones(2))
    model.lora_B = torch.nn.Parameter(torch.ones(2))
    model.lora_A.grad = torch.tensor([1.0, 0.0])
    report = train.gradient_inventory(model, stage="owned_cpu_tensor_fixture")
    assert report["missing_tensors"] == 1 and report["present_tensors"] == 1
    assert report["finite_tensors"] == 1 and report["nonzero_tensors"] == 1
    train.validate_gradient_inventory(report)


def test_actual_cpu_output_probe_matches_prepared_and_unprepared_precision_contexts():
    pytest.importorskip("torch")
    pytest.importorskip("accelerate")
    result = train.cpu_output_probe_autocast_fixture()
    assert result["status"] == "passed"
    assert result["missing_autocast_mixed_dtype_rejected"]
    assert result["actual_output_probe_invocations"] == 2 and result["explicit_autocast_entries"] == 2
    assert result["maximum_absolute_difference"] <= 1e-4
    assert result["forward_only"] and result["optimizer_steps"] == 0
    assert not result["pretrained_weights_loaded"] and not result["cuda_initialized"]


def test_adapter_value_hash_detects_finite_change_and_preserves_earliest_resume_identity():
    torch = pytest.importorskip("torch")
    result = train.cpu_adapter_hash_fixture()
    assert result["status"] == "passed" and result["registration_order_independent"]
    assert result["initial_sha256"] != result["changed_sha256"]
    assert result["earliest_resume_hash_retained"] and result["optimizer_steps"] == 0
    model = torch.nn.Module()
    model.lora_A = torch.nn.Parameter(torch.tensor([0.5]))
    first = train.adapter_values_sha256(model)
    assert train.adapter_values_sha256(model) == first
    with pytest.raises(ValueError, match="earliest initial adapter"):
        train.initial_adapter_hash(model, {})
    renamed = torch.nn.Module()
    renamed.lora_B = torch.nn.Parameter(model.lora_A.detach().clone())
    assert train.adapter_values_sha256(renamed) != first
    with torch.no_grad():
        model.lora_A[0] = float("nan")
    with pytest.raises(RuntimeError, match="nonfinite master"):
        train.adapter_values_sha256(model)


@pytest.mark.parametrize("profile", ["default", "retry30", "schemafull"])
def test_actual_random_peft_sft_constructor_restores_fp32_without_optimizer_steps(monkeypatch, profile):
    pytest.importorskip("torch")
    pytest.importorskip("trl", minversion="1.15.0", reason="Actual pinned remote training environment required")
    pytest.importorskip("peft")
    monkeypatch.setenv("PLANPROOF_TRAIN_EXECUTION_PROFILE", profile)
    report = train.cpu_peft_dtype_fixture()
    assert report["status"] == "passed" and report["optimizer_steps"] == 0
    assert not report["pretrained_base_loaded"] and not report["actual_quantization"]
    assert not report["cuda_initialized"] and not report["gpu_hardware_coverage"]
    quantized = report["cases"]["quantized_policy_marker_only"]["dtype_audit"]
    assert quantized["after_upstream_init"]["trainable_parameter_dtypes"].get("torch.bfloat16")
    assert quantized["restoration"]["original_master_values_preserved"]
    for case in report["cases"].values():
        assert case["global_step"] == 0 and case["optimizer_state_entries"] == 0
        assert case["dtype_audit"]["optimizer_parameter_admission"]["all_fp32"]
    if profile in ("retry30", "schemafull"):
        assert quantized["amp_initial_scale_configuration"]["after"]["scale"] == 128
        resumed = report["cases"]["nonquantized_fp16_base"]["dtype_audit"]
        assert resumed["amp_initial_scale_configuration"]["stage"] == "resume_constructor"
        assert not resumed["amp_initial_scale_configuration"]["configured"]
        assert resumed["resumed_amp_state"]["persisted_state_preserved"]
        state = resumed["resumed_amp_state"]["state"]
        assert state["scale"] == 32 and state["_growth_tracker"] == 7
        assert state["growth_factor"] == 4 and state["backoff_factor"] == 0.25 and state["growth_interval"] == 123
