"""Bounded private-Kaggle adaptation of the decision router or floorplan VLM.

Real HF/PEFT/TRL training, never laptop execution. Both tasks require admitted
owned data, pinned upstream model files and an actual resolved wheel receipt.
All failed/interrupted attempts remain in the admission-based compute ledger.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import time
import traceback

try:
    from . import free_agent_environment as environment
except ImportError:
    import free_agent_environment as environment


SPLITS = ("train", "training_source_validation", "training_source_test")
ORIGIN = "owned-synthetic-scene-v1"
REPAIR40_PRIOR_LEDGER_SHA256 = "59a6eda4d93ddc0e2f02c8a013b85fb576fe05a5560ca59f13eb43aaefd110a0"
RETRY30_PRIOR_LEDGER_SHA256 = "0d13a77346af3d856c1f5362de7ffcbebf6b35e6666a2558aa4035f475edc34e"
SCHEMAFULL_PRIOR_LEDGER_SHA256 = "dc72c4cb4d4f1eb48f78ee074e24bfc97bea0038047814b1cf47da8a94a97bb4"
VISION_TARGETS = (
    r"^model\.language_model\.layers\.[0-9]+\."
    r"(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|"
    r"linear_attn\.(?:in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)|"
    r"mlp\.(?:gate_proj|up_proj|down_proj))$"
)
ROUTER_FIELDS = {"id", "group_id", "scene_family", "split", "language", "provenance", "prompt", "completion",
                 "available_tools", "target", "label_status"}
VISION_FIELDS = {"id", "group_id", "scene_family", "split", "language", "provenance", "messages", "images", "target", "label_status"}


class BudgetExpired(RuntimeError):
    pass


def utc():
    return datetime.now(timezone.utc).isoformat()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def execution_profile():
    profile = os.environ.get("PLANPROOF_TRAIN_EXECUTION_PROFILE", "default")
    if profile not in ("default", "repair40", "retry30", "schemafull"):
        raise ValueError("Execution profile must be unset/default, repair40, retry30 or schemafull")
    return profile


def config(task):
    if task not in environment.MODELS:
        raise ValueError("Unknown adaptation task")
    steps = 120 if task == "router" else 60
    profile = execution_profile()
    repair = profile == "repair40"
    retry = profile == "retry30"
    full = profile == "schemafull"
    limits = {"phase_max_attempts": 1 if full else 2,
              "lifetime_max_attempts": 8 if full else 6 if retry else 4 if repair else 2,
              "lifetime_max_attempts_per_task": 4 if full else 3 if retry else 2 if repair else 1,
              "phase_training_device_seconds_max": 6600 if full else 3600 if retry else 4800 if repair else 7200,
              "reservation_device_seconds_per_attempt": 6600 if full else 1800 if retry else 2400 if repair else 3600,
              "historical_reserved_device_seconds": 15600 if full else 12000 if retry else 7200 if repair else 0}
    result = {"protocol": "planproof-owned-adaptation-v1", "task": task, **environment.MODELS[task],
            "dtype": "float16", "bf16": False, "tf32": False, "attention": "sdpa", "device": 0,
            "quantization": "nf4_double" if task == "router" else None,
            "lora_rank": 8, "lora_alpha": 16, "lora_dropout": 0.05,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"] if task == "router" else VISION_TARGETS,
            "learning_rate": 1e-4 if task == "router" else 5e-5, "micro_batch": 1, "accumulation": 16,
            "max_steps": steps, "warmup_fraction": 0.05, "warmup_steps": math.ceil(steps * 0.05),
            "serialization": "safetensors-only",
            "max_tokens": (1152 if task == "router" else 1408) if full else 1024 if task == "router" else 1536,
            "max_image_pixels": 262144, "max_images": 1, "seed": 49,
            "assistant_only_loss": task == "vision", "completion_only_loss": task == "router",
            "packing": False, "freeze_visual": True, "freeze_projector": True,
            "execution_profile": profile, "profile_limits": limits,
            "max_attempts": limits["phase_max_attempts"], "training_device_seconds_max": limits["phase_training_device_seconds_max"],
            "job_wall_seconds": 2940 if full else 660 if retry else 960 if repair else 1560,
            "allocation_wall_seconds": 3300 if full else 900 if retry else 1200 if repair else 1800,
            "soft_training_seconds": 2700 if full else 360 if retry else 600 if repair else 1200,
            "amp_initial_scale": 128.0 if full or retry else None,
            "router_chat_template_kwargs": {"enable_thinking": False},
            "router_token_contract": "native-nonthinking-prefix+separate-gold-native-endturn-v1",
            "heldout_generation_seconds": 120, "heldout_generation_max_rows": 4,
            "generation_enable_thinking": False,
            "checkpoint_steps": 25, "checkpoint_seconds": 300, "checkpoint_limit": 2,
            "reserved_vram_bytes_max": 13 * 1024**3, "free_vram_bytes_min": 2 * 1024**3,
            "qualified": False, "real_plan_accuracy_claim": False}
    if full:
        from tools import free_agent_prompt_contract as conditioning
        result["profile_limits"]["global_phase_max_attempts"] = 2
        result["development_device_seconds_max"] = 43200
        result["context_cap_evidence"] = {"schema": "planproof-conditioned-token-recon-v1",
                                          "receipt_sha256": "de5f683cf7ed5a574827d07d0955603cca4f390f5e8d24ec0b12942c1110cd92",
                                          "all_training_examples_scanned": 3000 if task == "router" else 800,
                                          "maximum_observed_tokens": 1121 if task == "router" else 1330,
                                          "rounding_multiple": 128, "truncation_enabled": False}
        result["public_schema_conditioning"] = {"protocol": conditioning.PROTOCOL,
                                                "module_sha256": environment.digest(conditioning.__file__),
                                                "global_contract_only": True, "assistant_target_unchanged": True}
    return result


def assert_no_stoa(provenance):
    if provenance.get("not_stoa") is not True or provenance.get("origin") != ORIGIN:
        raise ValueError("Only admitted owned non-Stoa synthetic sources may train")
    for field in ("origin", "source_path", "scene_spec_path", "license", "rights_declaration"):
        text = str(provenance.get(field, "")).casefold()
        if any(name in text for name in ("stoa", "junction", "reference.json", "evaluation/")):
            raise ValueError("Evaluation/reference sources cannot enter adaptation")
    if provenance.get("label_method") != "executable_synthetic_gold" or provenance.get("review_status") != "synthetic_oracle":
        raise ValueError("Only executable synthetic gold is currently admitted; human review must not be invented")
    if provenance.get("license") != "CC0-1.0" or not provenance.get("rights_declaration"):
        raise ValueError("Owned training source rights declaration missing")


def assistant_json(row, task):
    turns = row["completion"] if task == "router" else row["messages"]
    assistants = [m for m in turns if m.get("role") == "assistant"]
    if len(assistants) != 1 or not isinstance(assistants[0].get("content"), str):
        raise ValueError("Each source-bounded example needs exactly one structured assistant target")
    value = json.loads(assistants[0]["content"])
    if value != row["target"]:
        raise ValueError("Assistant target differs from executable gold")
    return value


def admit_data(task, root, manifest_path):
    """Validate all split metadata; return only the train projection to the trainer."""
    root = Path(root).resolve()
    manifest = read_json(manifest_path)
    if manifest.get("schema") != "planproof-owned-data-v1" or manifest.get("protocol") != "planproof-owned-data-v1":
        raise ValueError("Expected the owned source data protocol")
    generator = Path(__file__).with_name("free_agent_data.py")
    if manifest.get("generator") != ORIGIN or not generator.is_file() or manifest.get("generator_sha256") != environment.digest(generator):
        raise ValueError("Owned source generator identity differs from the admitted source snapshot")
    files = manifest.get("files", {})
    if not isinstance(files, dict) or not files:
        raise ValueError("Owned source file registry missing")
    for name, sha in files.items():
        if not isinstance(sha, str) or not re.fullmatch(r"[a-f0-9]{64}", sha) or environment.digest(environment.safe_file(root, name)) != sha:
            raise ValueError("Owned source registry file/hash mismatch")
    contract = manifest.get("contract_sha256")
    if not isinstance(contract, str) or not re.fullmatch(r"[a-f0-9]{64}", contract) or contract not in files.values():
        raise ValueError("Tool contract is not bound into the source registry")
    contract_path = manifest.get("tool_contract_path")
    if contract_path not in files or files[contract_path] != contract:
        raise ValueError("Tool contract path is not bound into manifest")
    from jsonschema import Draft202012Validator
    tool_contract = read_json(environment.safe_file(root, contract_path))
    target_validator = Draft202012Validator(tool_contract[f"{task}_target_schema"])
    tools_contract = tool_contract["tools"]
    owners = {"group_id": {}, "scene_family": {}, "source_sha256": {}, "scene_spec_sha256": {}, "crop_sha256": {}}
    ids = set()
    rows_by_split = {}
    for split in SPLITS:
        relative = f"{task}/{split}.jsonl"
        if relative not in files:
            raise ValueError("All three disjoint source splits must be supplied")
        rows = []
        with environment.safe_file(root, relative).open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                permitted = ROUTER_FIELDS if task == "router" else VISION_FIELDS
                if set(row) - permitted or row.get("split") != split or row.get("label_status") != "executable_gold":
                    raise ValueError("Projection contains unexpected fields, split, or draft labels")
                if not all(isinstance(row.get(k), str) and row[k] for k in ("id", "group_id", "scene_family", "language")):
                    raise ValueError("Owned example identity missing")
                if row["id"] in ids:
                    raise ValueError("Duplicate projected example ID")
                ids.add(row["id"])
                provenance = row.get("provenance", {})
                assert_no_stoa(provenance)
                if provenance.get("tool_contract_sha256") != contract:
                    raise ValueError("Per-record tool contract differs from manifest")
                for key, hash_key in (("source_path", "source_sha256"), ("scene_spec_path", "scene_spec_sha256")):
                    if provenance.get(key) not in files or files[provenance[key]] != provenance.get(hash_key):
                        raise ValueError("Per-record source/spec binding missing")
                for field in ("group_id", "scene_family", "source_sha256", "scene_spec_sha256"):
                    value = row.get(field) if field in ("group_id", "scene_family") else provenance.get(field)
                    if not value or owners[field].get(value, split) != split:
                        raise ValueError(f"Cross-split source alias or family overlap: {field}")
                    owners[field][value] = split
                target = assistant_json(row, task)
                target_validator.validate(target)
                if task == "router":
                    tools = row.get("available_tools", [])
                    if not tools or not isinstance(target, dict) or any(s.get("tool") not in tools for s in target.get("steps", [])):
                        raise ValueError("Router target uses an unavailable tool")
                    for step in target.get("steps", []):
                        if step["tool"] not in tools_contract:
                            raise ValueError("Router target tool lacks an actual contract")
                        Draft202012Validator(tools_contract[step["tool"]]["parameters"]).validate(step["arguments"])
                    if not row.get("prompt") or any(m.get("role") not in ("system", "user") for m in row["prompt"]):
                        raise ValueError("Router prompt must contain only source-bounded system/user turns")
                else:
                    images = row.get("images", [])
                    if len(images) != 1 or images[0] not in files or Path(images[0]).suffix.lower() != ".png":
                        raise ValueError("Vision example needs exactly one registry-bound PNG")
                    image_sha = files[images[0]]
                    if owners["crop_sha256"].get(image_sha, split) != split:
                        raise ValueError("Cross-split crop image overlap")
                    owners["crop_sha256"][image_sha] = split
                    content = [part for m in row["messages"] if m.get("role") == "user" for part in m.get("content", [])]
                    if sum(part.get("type") == "image" for part in content) != 1:
                        raise ValueError("Vision image placeholder missing or duplicated")
                    if any(part.get("url") or part.get("image") for part in content):
                        raise ValueError("External or inline unregistered vision images are forbidden")
                rows.append(row)
        if not rows:
            raise ValueError("Empty owned source split")
        rows_by_split[split] = rows
    maximum = 6000 if task == "router" else 1500
    if not 1 <= len(rows_by_split["train"]) <= maximum:
        raise ValueError("Training source projection exceeds recipe size")
    admitted = rows_by_split["train"]
    return admitted, {"schema": "planproof-training-data-admission-v1", "task": task,
                      "manifest_sha256": environment.digest(manifest_path), "contract_sha256": contract,
                      "train_examples": len(admitted), "train_projection_sha256": files[f"{task}/train.jsonl"],
                      "split_counts": {k: len(v) for k, v in rows_by_split.items()},
                      "gold_kind": "executable_synthetic_gold", "independent_human_review": False,
                      "evaluation_source_used": False, "qualified": False}


def condition_source_rows(task, rows, root, manifest_path, cfg):
    """Condition copied public inputs only; never pass assistant targets to the API."""
    if "public_schema_conditioning" not in cfg:
        return rows, None
    from tools import free_agent_prompt_contract as conditioning
    manifest = read_json(manifest_path)
    contract_path = environment.safe_file(root, manifest["tool_contract_path"])
    if environment.digest(contract_path) != manifest["contract_sha256"]:
        raise ValueError("Public output contract differs from the frozen manifest")
    public = conditioning.public_conditioning_contract(task, read_json(contract_path))
    conditioned, inputs = [], []
    for original in rows:
        row = deepcopy(original)
        key = "prompt" if task == "router" else "messages"
        turns = row[key]
        assistants = [turn for turn in turns if turn["role"] == "assistant"]
        if task == "router" and assistants:
            raise ValueError("Router public prompt contains assistant material")
        source = [turn for turn in turns if turn["role"] != "assistant"]
        source = conditioning.condition_public_turns(task, source, public)
        row[key] = source + assistants
        if task == "vision" and [turn for turn in row[key] if turn["role"] == "assistant"] != assistants:
            raise ValueError("Conditioning changed assistant target bytes")
        inputs.append({"id": row["id"], key: source, **({"images": row["images"]} if task == "vision" else {})})
        conditioned.append(row)
    return conditioned, {**cfg["public_schema_conditioning"], "global_contract_sha256": manifest["contract_sha256"],
                         "conditioning_sha256": public["conditioning_sha256"],
                         "canonical_global_contract_sha256": public["source_contract_sha256"],
                         "conditioned_public_inputs_sha256": identity(inputs), "conditioned_examples": len(inputs)}


def admit_training_data(task, root, manifest_path, cfg):
    rows, admission = admit_data(task, root, manifest_path)
    rows, conditioning = condition_source_rows(task, rows, root, manifest_path, cfg)
    if conditioning is not None:
        admission = {**admission, "public_schema_conditioning": conditioning}
    return rows, admission


@contextmanager
def locked_ledger(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        yield path
    finally:
        os.close(descriptor)
        lock_path.unlink()


def ledger_history(ledger, ledger_path, cfg):
    """Repair authorization links immutable prior failures instead of resetting them."""
    profile = cfg["execution_profile"]
    if profile == "default":
        if ledger.get("execution_profile", "default") != "default" or ledger.get("history"):
            raise ValueError("Default training cannot consume a repair-phase ledger")
        return [], 0
    if profile == "schemafull":
        history = ledger.get("history", {})
        if (ledger.get("execution_profile") != profile or ledger.get("max_lifetime_attempts") != 8
                or ledger.get("max_attempts_per_task") != 4 or ledger.get("global_phase_max_attempts") != 2
                or history.get("schema") != "planproof-training-ledger-history-v3"
                or history.get("source_ledger_path") != "prior-retry-ledger.json"
                or history.get("source_ledger_sha256") != SCHEMAFULL_PRIOR_LEDGER_SHA256
                or history.get("repair_ledger_path") != "prior-repair-ledger.json"
                or history.get("repair_ledger_sha256") != RETRY30_PRIOR_LEDGER_SHA256
                or history.get("original_ledger_path") != "prior-training-ledger.json"
                or history.get("original_ledger_sha256") != REPAIR40_PRIOR_LEDGER_SHA256
                or history.get("reserved_device_seconds") != 15600):
            raise ValueError("Schemafull requires its immutable six-attempt lineage and explicit lifetime scope")
        parent = Path(ledger_path).parent
        source = environment.safe_file(parent, history["source_ledger_path"])
        if environment.digest(source) != SCHEMAFULL_PRIOR_LEDGER_SHA256:
            raise ValueError("Prior retry ledger raw bytes changed")
        prior = read_json(source)
        previous, _ = ledger_history(prior, source, {"execution_profile": "retry30", "training_device_seconds_max": 3600})
        rows = prior.get("attempts", [])
        if (prior.get("schema") != "planproof-training-ledger-v1" or prior.get("paid_spend_eur") != 0
                or prior.get("training_device_seconds_max") != 3600 or prior.get("development_device_seconds_max") != 21600
                or prior.get("reserved_final_device_seconds") != 7200 or len(rows) != 2
                or {row.get("task") for row in rows} != {"router", "vision"}
                or any(row.get("status") != "completed" or row.get("execution_profile") != "retry30"
                       or row.get("reserved_device_seconds") != 1800 or row.get("allocated_gpus") != 2
                       or type(row.get("receipt", {}).get("global_step")) is not int
                       or row["receipt"]["global_step"] < 2 for row in rows)):
            raise ValueError("Both immutable completed pilot admissions must be retained")
        all_rows = previous + rows
        if history.get("attempts") != all_rows or len({row.get("id") for row in all_rows}) != 6:
            raise ValueError("The full six-attempt history cannot be reset or edited")
        accounting = ledger.get("accounting", {})
        actual = accounting.get("closed_actual_device_seconds")
        other_open = accounting.get("other_open_reserved_device_seconds")
        if (accounting.get("basis") != "closed_actual_allocation" or type(actual) is not int or actual < 10656
                or type(other_open) is not int or other_open < 0
                or accounting.get("historical_reserved_device_seconds") != 15600
                or ledger.get("other_development_device_seconds") != actual
                or accounting.get("historical_cost_already_in_global_actual") is not True
                or accounting.get("released_unused_reservation") is not True
                or accounting.get("authorization") != "explicit_owner_overnight_schemafull"
                or not isinstance(accounting.get("owner_instruction"), str) or not accounting["owner_instruction"].strip()
                or not isinstance(accounting.get("attestation_source"), str) or not accounting["attestation_source"].strip()
                or actual + other_open + cfg["training_device_seconds_max"] > 43200):
            raise ValueError("Schemafull needs fresh global actual/open-reservation accounting within twelve device-hours")
        return all_rows, 0
    if profile == "retry30":
        history = ledger.get("history", {})
        if (ledger.get("execution_profile") != "retry30" or ledger.get("max_lifetime_attempts") != 6
                or ledger.get("max_attempts_per_task") != 3
                or history.get("schema") != "planproof-training-ledger-history-v2"
                or history.get("source_ledger_path") != "prior-repair-ledger.json"
                or history.get("source_ledger_sha256") != RETRY30_PRIOR_LEDGER_SHA256
                or history.get("original_ledger_path") != "prior-training-ledger.json"
                or history.get("original_ledger_sha256") != REPAIR40_PRIOR_LEDGER_SHA256
                or history.get("reserved_device_seconds") != 12000):
            raise ValueError("Explicit retry30 lifetime authorization and immutable lineage are required")
        parent = Path(ledger_path).parent
        repair_source = environment.safe_file(parent, history["source_ledger_path"])
        original_source = environment.safe_file(parent, history["original_ledger_path"])
        if (environment.digest(repair_source) != RETRY30_PRIOR_LEDGER_SHA256
                or environment.digest(original_source) != REPAIR40_PRIOR_LEDGER_SHA256):
            raise ValueError("Retry history raw ledger bytes changed")
        repair = read_json(repair_source)
        original, _ = ledger_history(repair, repair_source, {"execution_profile": "repair40"})
        attempts = repair.get("attempts", [])
        if (repair.get("schema") != "planproof-training-ledger-v1" or repair.get("paid_spend_eur") != 0
                or repair.get("training_device_seconds_max") != 4800 or repair.get("development_device_seconds_max") != 21600
                or repair.get("reserved_final_device_seconds") != 7200 or len(attempts) != 2
                or {row.get("task") for row in attempts} != {"router", "vision"}
                or any(row.get("status") != "failed" or row.get("reserved_device_seconds") != 2400
                       or row.get("execution_profile") != "repair40" or row.get("allocated_gpus") != 2
                       or row.get("elapsed_wall_seconds", -1) < 0
                       or row.get("receipt", {}).get("global_step") not in (None, 0) for row in attempts)):
            raise ValueError("Retry requires both complete failed repair40 attempts")
        retained = original + attempts
        if history.get("attempts") != retained or len({row.get("id") for row in retained}) != 4:
            raise ValueError("All four failed admissions must remain unchanged")
        accounting = ledger.get("accounting", {})
        actual = accounting.get("closed_actual_device_seconds")
        if (accounting.get("basis") != "closed_actual_allocation" or type(actual) not in (int, float)
                or not math.isfinite(actual) or actual < 10656
                or ledger.get("other_development_device_seconds") != actual
                or accounting.get("historical_reserved_device_seconds") != 12000
                or accounting.get("released_unused_reservation") is not True
                or accounting.get("historical_cost_already_in_global_actual") is not True
                or accounting.get("owner_instruction") != "okay, then go on and please try again"
                or accounting.get("authorization") != "explicit_owner_retry30_after_four_failed_attempts"
                or not isinstance(accounting.get("attestation_source"), str) or not accounting["attestation_source"].strip()):
            raise ValueError("Explicit closed-allocation accounting attestation is required")
        if actual + cfg["training_device_seconds_max"] > 21600:
            raise ValueError("Closed actual allocation plus the new phase exceeds development budget")
        # All prior actual GPU allocation is included once in `actual`. Retain
        # 12000 original reservations for audit; release their unused remainder
        # only under this new owner-authorized closed-job accounting basis.
        return retained, 0
    if (ledger.get("execution_profile") != "repair40" or ledger.get("max_lifetime_attempts") != 4
            or ledger.get("max_attempts_per_task") != 2):
        raise ValueError("Explicit repair40 lifetime authorization is missing")
    history = ledger.get("history", {})
    if (history.get("schema") != "planproof-training-ledger-history-v1"
            or history.get("source_ledger_path") != "prior-training-ledger.json"
            or history.get("source_ledger_sha256") != REPAIR40_PRIOR_LEDGER_SHA256
            or history.get("reserved_device_seconds") != 7200):
        raise ValueError("Repair history is not the approved immutable failed ledger")
    source = environment.safe_file(Path(ledger_path).parent, history["source_ledger_path"])
    if environment.digest(source) != REPAIR40_PRIOR_LEDGER_SHA256:
        raise ValueError("Original training ledger bytes changed")
    prior = read_json(source)
    if (prior.get("schema") != "planproof-training-ledger-v1" or prior.get("paid_spend_eur") != 0
            or prior.get("training_device_seconds_max") != 7200 or prior.get("development_device_seconds_max") != 21600
            or prior.get("reserved_final_device_seconds") != 7200 or prior.get("execution_profile", "default") != "default"):
        raise ValueError("Historical training ledger has different approved limits")
    attempts = prior.get("attempts", [])
    if (history.get("attempts") != attempts or len(attempts) != 2
            or {row.get("task") for row in attempts} != {"router", "vision"}
            or len({row.get("id") for row in attempts}) != 2
            or any(row.get("status") != "failed" or row.get("reserved_device_seconds") != 3600
                   or row.get("allocated_gpus") != 2 or row.get("elapsed_wall_seconds", -1) < 0
                   or row.get("receipt", {}).get("global_step") not in (None, 0) for row in attempts)):
        raise ValueError("The complete two failed pre-optimizer attempts must remain unchanged")
    # Prior 'other' was a conservative pre-run upper bound. Root now attests a
    # post-closure non-training estimate; preserve the old bytes, never double-add
    # that old bound to the newly attested non-training charge.
    return attempts, 7200


def reserve_attempt(ledger_path, task, binding, allocated_gpus, resume_id=None):
    """Reserve active allocations; immutable closed phases follow their explicit accounting basis."""
    cfg = config(task)
    if allocated_gpus != 2:
        raise ValueError("This protocol conservatively reserves the two allocated T4s")
    with locked_ledger(ledger_path) as path:
        ledger = read_json(path)
        if ledger.get("schema") != "planproof-training-ledger-v1" or ledger.get("paid_spend_eur") != 0:
            raise ValueError("Root-provided zero-spend training ledger required")
        development_max = cfg.get("development_device_seconds_max", 21600)
        if ledger.get("training_device_seconds_max") != cfg["training_device_seconds_max"] or ledger.get("development_device_seconds_max") != development_max or ledger.get("reserved_final_device_seconds") != 7200:
            raise ValueError("Approved development/training/final allocation limits differ")
        if cfg["execution_profile"] == "schemafull" and ledger.get("task") != task:
            raise ValueError("A schemafull job can admit only its single declared task")
        historical, historical_reserved = ledger_history(ledger, path, cfg)
        attempts = ledger.get("attempts", [])
        if ledger.get("free_quota_verified") is not True or not isinstance(ledger.get("quota_observed_at"), str):
            raise ValueError("Current free account quota attestation is missing")
        if not isinstance(ledger.get("other_development_device_seconds", 0), (int, float)) or ledger.get("other_development_device_seconds", 0) < 0:
            raise ValueError("Invalid prior development accounting")
        if not isinstance(attempts, list) or len(attempts) > cfg["max_attempts"] or any(
            a.get("reserved_device_seconds") != cfg["profile_limits"]["reservation_device_seconds_per_attempt"]
            or a.get("allocated_gpus") != 2 or a.get("elapsed_wall_seconds", -1) < 0
            or a.get("task") not in environment.MODELS
            or (cfg["execution_profile"] != "default" and a.get("execution_profile") != cfg["execution_profile"])
            for a in attempts
        ):
            raise ValueError("Prior training admissions are invalid")
        lifetime = historical + attempts
        if (len(lifetime) > cfg["profile_limits"]["lifetime_max_attempts"]
                or len({a.get("id") for a in lifetime}) != len(lifetime)
                or any(value > cfg["profile_limits"]["lifetime_max_attempts_per_task"] for value in Counter(a.get("task") for a in lifetime).values())):
            raise ValueError("Training lifetime attempts or per-task count exceed authorization")
        if resume_id:
            attempt = next((a for a in attempts if a["id"] == resume_id), None)
            if attempt is None or attempt.get("binding_sha256") != binding or attempt.get("status") not in ("interrupted", "smoke_complete"):
                raise ValueError("Resume requires the same admitted interrupted attempt and data/config")
            if attempt.get("elapsed_wall_seconds", 0) >= cfg["job_wall_seconds"]:
                raise ValueError("Cumulative attempt wall limit exhausted")
            attempt["status"] = "running"
            attempt["resumed_at"] = utc()
        else:
            charge = allocated_gpus * cfg["allocation_wall_seconds"]
            if len(attempts) >= cfg["max_attempts"] or any(a.get("task") == task for a in attempts):
                if cfg["execution_profile"] == "schemafull":
                    raise ValueError("At most one admitted task per schemafull job")
                raise ValueError("At most one admitted training attempt per task, two overall")
            if sum(a["reserved_device_seconds"] for a in attempts) + charge > cfg["training_device_seconds_max"]:
                raise ValueError("Combined training allocation exhausted")
            other_open = ledger.get("accounting", {}).get("other_open_reserved_device_seconds", 0) if cfg["execution_profile"] == "schemafull" else 0
            if ledger.get("other_development_device_seconds", 0) + historical_reserved + other_open + sum(a["reserved_device_seconds"] for a in attempts) + charge > development_max:
                raise ValueError("Development allocation exhausted; final reserve is unavailable")
            attempt = {"id": f"{task}-{binding[:16]}", "task": task, "binding_sha256": binding,
                       "status": "running", "admitted_at": utc(), "allocated_gpus": allocated_gpus,
                       "reserved_device_seconds": charge, "elapsed_wall_seconds": 0,
                       "attempts_retained_regardless_success": True}
            if cfg["execution_profile"] != "default":
                attempt["execution_profile"] = cfg["execution_profile"]
            attempts.append(attempt)
            ledger["attempts"] = attempts
        environment.dump(path, ledger)
        return dict(attempt)


def finish_attempt(path, attempt_id, status, elapsed, details):
    with locked_ledger(path) as ledger_path:
        ledger = read_json(ledger_path)
        attempt = next(a for a in ledger["attempts"] if a["id"] == attempt_id)
        attempt["elapsed_wall_seconds"] = attempt.get("elapsed_wall_seconds", 0) + elapsed
        attempt.update(status=status, updated_at=utc(), receipt=details,
                       observed_device_seconds=attempt["elapsed_wall_seconds"] * attempt["allocated_gpus"])
        environment.dump(ledger_path, ledger)


def checkpoint_binding(path, binding):
    path = Path(path)
    required = ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json", "optimizer.pt", "scheduler.pt", "scaler.pt")
    if any(not (path / name).is_file() for name in required) or not list(path.glob("rng_state*.pth")):
        raise ValueError("Checkpoint lacks adapter/optimizer/scheduler/trainer/RNG resume state")
    state = read_json(path / "trainer_state.json")
    if not isinstance(state.get("global_step"), int) or state["global_step"] < 1:
        raise ValueError("Checkpoint has no completed optimizer step")
    files = {p.name: environment.digest(p) for p in path.iterdir() if p.is_file() and p.name != "resume-binding.json"}
    receipt = {"schema": "planproof-training-checkpoint-v1", "binding_sha256": binding,
               "global_step": state["global_step"], "files": files,
               "contains_optimizer_scheduler_rng": True, "scaler_saved": "scaler.pt" in files}
    environment.dump(path / "resume-binding.json", receipt)
    return receipt


def verify_checkpoint(path, binding):
    receipt = read_json(Path(path) / "resume-binding.json")
    if receipt.get("schema") != "planproof-training-checkpoint-v1" or receipt.get("binding_sha256") != binding:
        raise ValueError("Checkpoint belongs to another model/config/data/environment")
    for name, sha in receipt["files"].items():
        if environment.digest(environment.safe_file(path, name)) != sha:
            raise ValueError("Checkpoint file identity changed")
    if not receipt.get("contains_optimizer_scheduler_rng"):
        raise ValueError("Adapter-only export cannot resume training")
    return receipt


def offline_boundary():
    for key, value in {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
                       "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1", "WANDB_DISABLED": "true",
                       "CUDA_VISIBLE_DEVICES": "0", "TOKENIZERS_PARALLELISM": "false"}.items():
        os.environ[key] = value
    def deny(*args, **kwargs):
        raise RuntimeError("Outbound networking forbidden inside admitted training")
    socket.create_connection = deny
    socket.socket.connect = deny
    socket.socket.connect_ex = deny


def allocated_devices():
    result = subprocess.run(["nvidia-smi", "--query-gpu=name,uuid,memory.total", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, check=True, timeout=20)
    rows = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if len(rows) != 2 or any("T4" not in line for line in rows):
        raise RuntimeError("This frozen training protocol requires the observed pair of T4 allocations")
    return rows


def normalize_vision_messages(messages):
    """Arrow requires one content type across turns; preserve exact text bytes."""
    result = []
    for message in messages:
        message = deepcopy(message)
        content = message.get("content")
        if isinstance(content, str):
            message["content"] = [{"type": "text", "text": content}]
        elif isinstance(content, list):
            if any(not isinstance(part, dict) or part.get("type") not in ("text", "image")
                   or (part["type"] == "text" and not isinstance(part.get("text"), str)) for part in content):
                raise ValueError("Vision content must consist of typed text or registered image placeholders")
        else:
            raise ValueError("Unsupported vision message content type")
        result.append(message)
    return result


def runtime_interfaces():
    import inspect
    import importlib.metadata
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling, DataCollatorForVisionLanguageModeling
    from trl import SFTConfig, SFTTrainer
    return {"versions": {name: importlib.metadata.version(name) for name in ("trl", "transformers", "datasets", "torch")},
            "language_collator_signature": str(inspect.signature(DataCollatorForLanguageModeling)),
            "vision_collator_signature": str(inspect.signature(DataCollatorForVisionLanguageModeling)),
            "sft_config_signature": str(inspect.signature(SFTConfig)), "sft_trainer_signature": str(inspect.signature(SFTTrainer)),
            "collator_source_sha256": environment.digest(inspect.getfile(DataCollatorForLanguageModeling))}


def training_arguments_kwargs(cfg, out):
    """One exact constructor contract shared by actual training and CPU proof."""
    return {"output_dir": str(out), "per_device_train_batch_size": cfg["micro_batch"],
            "gradient_accumulation_steps": cfg["accumulation"], "max_steps": cfg["max_steps"],
            "learning_rate": cfg["learning_rate"], "warmup_steps": cfg["warmup_steps"],
            "lr_scheduler_type": "cosine", "weight_decay": 0.01, "optim": "adamw_torch", "max_grad_norm": 0.3,
            "fp16": True, "bf16": False, "tf32": False, "gradient_checkpointing": True,
            "gradient_checkpointing_kwargs": {"use_reentrant": False}, "packing": False,
            "max_length": cfg["max_tokens"] if cfg["task"] == "router" else None,
            "assistant_only_loss": cfg["assistant_only_loss"], "completion_only_loss": cfg["completion_only_loss"],
            "eval_strategy": "no", "save_strategy": "steps", "save_steps": cfg["checkpoint_steps"],
            "save_total_limit": cfg["checkpoint_limit"], "save_only_model": False,
            "logging_steps": 1, "seed": 49, "data_seed": 49, "report_to": [], "push_to_hub": False,
            "dataloader_num_workers": 0, "remove_unused_columns": False}


def training_constructor_fixture():
    """Materialize both real SFTConfig instances on CPU; never instantiate a model."""
    import inspect
    import tempfile
    import torch
    from trl import SFTConfig, SFTTrainer
    if torch.cuda.is_initialized():
        raise RuntimeError("Model-free constructor fixture requires uninitialized CUDA")
    result = {"status": "passed", "tasks": {}, "models_loaded": False, "trainer_instantiated": False,
              "runtime_override": {"use_cpu": True}, "precision_override": False,
              "execution_profile": execution_profile(), "profile_limits": config("router")["profile_limits"]}
    with tempfile.TemporaryDirectory(prefix="planproof-sft-constructors-") as scratch:
        for task in ("router", "vision"):
            cfg = config(task)
            kwargs = training_arguments_kwargs(cfg, Path(scratch) / task)
            inspect.signature(SFTConfig).bind(**kwargs, use_cpu=True)
            actual = SFTConfig(**kwargs, use_cpu=True)
            inspect.signature(SFTTrainer).bind(model=None, args=actual, processing_class=None, train_dataset=None, callbacks=[])
            if actual.device.type != "cpu" or actual.fp16 is not True or actual.bf16 is not False or actual.tf32 is not False:
                raise ValueError("Materialized CPU configuration changed the intended FP16-only policy")
            if actual.get_warmup_steps(cfg["max_steps"]) != cfg["warmup_steps"] or actual.max_steps != cfg["max_steps"]:
                raise ValueError("Materialized warmup/step schedule differs from the frozen recipe")
            if (actual.assistant_only_loss != cfg["assistant_only_loss"] or actual.completion_only_loss != cfg["completion_only_loss"]
                    or actual.max_length != kwargs["max_length"] or actual.save_only_model is not False):
                raise ValueError("Materialized SFT masks/length/resume-state policy changed")
            result["tasks"][task] = {"actual_config_constructed": True, "trainer_signature_bound": True,
                                     "supplied_argument_names": sorted(kwargs), "device": actual.device.type,
                                     "fp16": actual.fp16, "bf16": actual.bf16, "tf32": actual.tf32,
                                     "max_steps": actual.max_steps, "warmup_steps": actual.get_warmup_steps(cfg["max_steps"]),
                                     "max_length": actual.max_length, "assistant_only_loss": actual.assistant_only_loss,
                                     "completion_only_loss": actual.completion_only_loss, "save_only_model": actual.save_only_model}
    result["cuda_initialized"] = torch.cuda.is_initialized()
    if result["cuda_initialized"]:
        raise RuntimeError("CPU configuration constructor unexpectedly initialized CUDA")
    result["amp_scale_configuration"] = cpu_amp_scale_fixture()
    return result


def configure_amp_initial_scale(scaler, cfg):
    """Configure a new scaler once via public state APIs, never after resume load."""
    requested = cfg.get("amp_initial_scale")
    if requested is None:
        return {"configured": False, "existing_profile_behavior_preserved": True}
    if cfg["execution_profile"] not in ("retry30", "schemafull") or requested != 128.0 or scaler is None:
        raise RuntimeError("This profile requires its explicit enabled AMP GradScaler initial scale128")
    if not scaler.is_enabled():
        raise RuntimeError("Initial AMP scale may only be configured on a fresh enabled scaler")
    before = dict(scaler.state_dict())
    if not before or before.get("_growth_tracker") != 0:
        raise RuntimeError("Initial AMP scale may only be configured on a fresh enabled scaler")
    desired = {**before, "scale": requested}
    scaler.load_state_dict(desired)
    after = dict(scaler.state_dict())
    if after != desired or any(after[key] != value for key, value in before.items() if key != "scale"):
        raise RuntimeError("AMP initial-scale configuration changed growth/backoff policy")
    return {"configured": True, "public_state_api_only": True, "before": before, "after": after,
            "checkpoint_resume_must_override_initial_scale": True}


def cpu_amp_scale_fixture():
    """Real CPU GradScaler state API fixture; no forward/backward/optimizer steps."""
    import torch
    cfg = config("router")
    scaler = torch.amp.GradScaler("cpu")
    initial = dict(scaler.state_dict())
    configured = configure_amp_initial_scale(scaler, cfg)
    expected = dict(scaler.state_dict())
    persisted = {**expected, "scale": 32.0, "_growth_tracker": 7}
    scaler.load_state_dict(persisted)
    if scaler.state_dict() != persisted:
        raise RuntimeError("Public GradScaler API did not preserve resumed scale/growth state")
    if cfg["execution_profile"] not in ("retry30", "schemafull") and expected != initial:
        raise RuntimeError("Existing execution profile changed AMP initialization")
    return {"actual_cpu_grad_scaler": True, "execution_profile": cfg["execution_profile"],
            "configuration": configured, "resumed_state": scaler.state_dict(),
            "resume_state_preserved": True, "optimizer_steps": 0, "cuda_initialized": torch.cuda.is_initialized()}


def cpu_compatibility_fixture():
    """Real shipped collator and Arrow regression; no model or processor weights."""
    import inspect
    from datasets import Dataset
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling, DataCollatorForVisionLanguageModeling
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import BatchEncoding
    fast = Tokenizer(WordLevel({"[UNK]": 0, "router": 10, "fixture": 11}, unk_token="[UNK]"))
    fast.pre_tokenizer = Whitespace()
    encoding = fast.encode("router fixture")
    batch_encoding = BatchEncoding({"input_ids": [[10, 11]]}, encoding=[encoding])
    if token_ids(encoding) != [10, 11] or token_ids(batch_encoding) != [10, 11]:
        raise ValueError("Actual fast-tokenizer Encoding/BatchEncoding ID extraction failed")
    target = '{"text":"Büro104","bbox":[1,2,3,4]}'
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Read the source"}]},
                {"role": "assistant", "content": target}]
    converted = normalize_vision_messages(messages)
    real_arrow = Dataset.from_list([{"messages": converted, "images": []}])
    if real_arrow[0]["messages"][1]["content"][0]["text"] != target or messages[1]["content"] != target:
        raise ValueError("Real Arrow projection changed assistant target bytes")
    batch = DataCollatorForLanguageModeling(pad_token_id=0)([
        {"input_ids": [10, 11, 2], "labels": [-100, 11, 2]},
        {"input_ids": [10, 2], "labels": [-100, 2]},
    ])
    if batch["labels"].tolist() != [[-100, 11, 2], [-100, 2, -100]]:
        raise ValueError("Actual text collator changed masked labels or padding")
    inspect.signature(DataCollatorForVisionLanguageModeling).bind(
        processor=None, assistant_only_loss=True, completion_only_loss=False, max_length=None, chat_template="fixture")
    return {"real_arrow_typed_content_passed": True, "assistant_target_bytes_preserved": True,
            "real_encoding_and_batchencoding_ids_passed": True,
            "real_text_collator_masked_labels_passed": True, "vision_constructor_kwargs_bound": True,
            "training_constructor_compatibility": training_constructor_fixture(),
            "runtime_interfaces": runtime_interfaces(), "models_loaded": False}


def token_ids(value):
    """Extract exactly one integer sequence, never iterate/slice BatchEncoding."""
    if isinstance(value, Mapping):
        if "input_ids" not in value:
            raise ValueError("Tokenizer result has no input_ids")
        value = value["input_ids"]
    if hasattr(value, "ids"):
        value = value.ids
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (tuple, list)) and len(value) == 1:
        inner = value[0]
        if hasattr(inner, "ids"):
            value = inner.ids
        elif isinstance(inner, (tuple, list)):
            value = inner
    if not isinstance(value, (tuple, list)) or any(type(item) is not int or item < 0 for item in value):
        raise ValueError("Tokenizer must return one flat nonnegative integer token sequence")
    return list(value)


def router_chat_ids(tokenizer, messages, add_generation_prompt):
    result = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True, return_tensors=None,
                                           add_generation_prompt=add_generation_prompt, truncation=False,
                                           **config("router")["router_chat_template_kwargs"])
    return token_ids(result)


def router_boundary_diagnostic(tokenizer, row):
    kwargs = config("router")["router_chat_template_kwargs"]
    prefix = router_chat_ids(tokenizer, row["prompt"], True)
    complete = router_chat_ids(tokenizer, row["prompt"] + row["completion"], False)
    prefix_text = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True, **kwargs)
    complete_text = tokenizer.apply_chat_template(row["prompt"] + row["completion"], tokenize=False, add_generation_prompt=False, **kwargs)
    first = next((index for index, pair in enumerate(zip(prefix, complete)) if pair[0] != pair[1]), min(len(prefix), len(complete)))
    start, end = max(0, first - 8), first + 12
    return {"id": row["id"], "enable_thinking": False, "prompt_tokens": len(prefix), "native_complete_tokens": len(complete),
            "native_token_prefix_matches": complete[:len(prefix)] == prefix,
            "native_text_prefix_matches": complete_text.startswith(prefix_text), "first_divergent_token_index": first,
            "prefix_boundary_ids": prefix[start:end], "complete_boundary_ids": complete[start:end],
            "prefix_boundary_decoded": tokenizer.decode(prefix[start:end], skip_special_tokens=False, clean_up_tokenization_spaces=False),
            "complete_boundary_decoded": tokenizer.decode(complete[start:end], skip_special_tokens=False, clean_up_tokenization_spaces=False),
            "prefix_rendered_tail": prefix_text[-160:], "complete_rendered_boundary": complete_text[max(0, len(prefix_text) - 80):len(prefix_text) + 160]}


def prepare_router_example(tokenizer, row):
    """Conditional token stream, never character-offset labels or truncated JSON.

    BPE may merge the rendered prefix's last whitespace with a following JSON
    token when encoding the whole conversation. Generation cannot undo an input
    prefix token. Train its exact official generation prefix plus separately
    tokenized continuation; require the identical native rendered UTF-8 bytes.
    """
    kwargs = config("router")["router_chat_template_kwargs"]
    prefix = router_chat_ids(tokenizer, row["prompt"], True)
    prefix_text = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True, **kwargs)
    native = tokenizer.apply_chat_template(row["prompt"] + row["completion"], tokenize=False, add_generation_prompt=False, **kwargs)
    if len(row["completion"]) != 1 or row["completion"][0].get("role") != "assistant" or not tokenizer.eos_token:
        raise ValueError("Router continuation needs one assistant target and its native end-turn token")
    target = row["completion"][0]["content"]
    continuation_text = target + tokenizer.eos_token + "\n"
    if native != prefix_text + continuation_text:
        raise ValueError("Native nonthinking rendered conversation differs from prefix plus exact gold/native end-turn")
    continuation = token_ids(tokenizer.encode(continuation_text, add_special_tokens=False))
    ids = prefix + continuation
    if not prefix or not continuation or ids[:len(prefix)] != prefix:
        raise ValueError("Official nonthinking generation token prefix is not preserved")
    decoded = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if decoded.encode("utf-8") != native.encode("utf-8"):
        raise ValueError("Conditional router token stream changed the native rendered conversation bytes")
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": [-100] * len(prefix) + continuation}


def project_dataset(task, rows, root, processor=None):
    from datasets import Dataset, Image, Sequence
    if task == "router":
        if processor is None:
            raise ValueError("Router training projection requires the exact pinned tokenizer")
        return Dataset.from_list([prepare_router_example(processor, row) for row in rows])
    projected = [{"messages": normalize_vision_messages(row["messages"]), "images": [str(environment.safe_file(root, p)) for p in row["images"]]} for row in rows]
    return Dataset.from_list(projected).cast_column("images", Sequence(Image()))


def parameter_inventory(model):
    parameters = list(model.named_parameters())
    return {"parameter_dtypes": dict(Counter(str(p.dtype) for _, p in parameters)),
            "trainable_parameter_dtypes": dict(Counter(str(p.dtype) for _, p in parameters if p.requires_grad)),
            "frozen_parameter_dtypes": dict(Counter(str(p.dtype) for _, p in parameters if not p.requires_grad)),
            "trainable_tensors": sum(p.requires_grad for _, p in parameters),
            "trainable_parameters": sum(p.numel() for _, p in parameters if p.requires_grad)}


def allowed_adapter_parameters(model):
    values = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if not values or any("lora_" not in name or "visual" in name or "merger" in name for name in values):
        raise RuntimeError("Only previously admitted decoder LoRA adapters may be trainable")
    return values


def snapshot_adapter_masters(model):
    """Keep original FP32 values across the upstream unconditional BF16 cast."""
    import torch
    return {name: parameter.detach().to(dtype=torch.float32, device="cpu").clone()
            for name, parameter in assert_fp32_adapter_masters(model).items()}


def restore_adapter_masters(model, snapshot):
    import torch
    parameters = allowed_adapter_parameters(model)
    if parameters.keys() != snapshot.keys():
        raise RuntimeError("Trainer changed the admitted trainable adapter set")
    changed = []
    for name, parameter in parameters.items():
        original = snapshot[name]
        if parameter.dtype != torch.float32 or not torch.equal(parameter.detach().cpu(), original):
            parameter.data = original.to(device=parameter.device, dtype=torch.float32).clone()
            changed.append(name)
        if not torch.equal(parameter.detach().cpu(), original):
            raise RuntimeError("FP32 adapter master values were not restored exactly")
    assert_fp32_adapter_masters(model)
    return {"changed_trainable_tensors": len(changed), "changed_examples": changed[:12],
            "master_dtype": "torch.float32", "original_master_values_preserved": True,
            "frozen_base_parameters_cast": False}


def assert_fp32_adapter_masters(model):
    import torch
    parameters = allowed_adapter_parameters(model)
    wrong = [name for name, p in parameters.items() if p.dtype != torch.float32]
    if wrong:
        raise RuntimeError("FP16 AMP requires FP32 LoRA master parameters; invalid tensors: " + ", ".join(wrong[:8]))
    return parameters


def adapter_values_sha256(model):
    """Bind sorted adapter names/shapes and exact FP32 values, excluding the base."""
    import torch
    digest = hashlib.sha256()
    for name, parameter in sorted(assert_fp32_adapter_masters(model).items()):
        values = parameter.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if not bool(torch.isfinite(values).all()):
            raise RuntimeError("Cannot claim adapter-value change with nonfinite master parameters")
        header = json.dumps({"name": name, "shape": list(values.shape), "dtype": "float32"},
                            sort_keys=True, separators=(",", ":")).encode()
        raw = values.view(torch.uint8).numpy().tobytes()
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()


def initial_adapter_hash(model, prior_report=None):
    if prior_report is None:
        return adapter_values_sha256(model)
    earliest = prior_report.get("initial_adapter_values_sha256")
    if not isinstance(earliest, str) or not re.fullmatch(r"[0-9a-f]{64}", earliest):
        raise ValueError("External resume requires the earliest initial adapter-value hash")
    return earliest


def cpu_adapter_hash_fixture():
    """Named-value change proof on owned tiny tensors; no optimizer or forward."""
    import torch
    first, reordered = torch.nn.Module(), torch.nn.Module()
    first.lora_A = torch.nn.Parameter(torch.tensor([0.123456789, 0.75], dtype=torch.float32))
    first.lora_B = torch.nn.Parameter(torch.tensor([[0.25]], dtype=torch.float32))
    reordered.lora_B = torch.nn.Parameter(first.lora_B.detach().clone())
    reordered.lora_A = torch.nn.Parameter(first.lora_A.detach().clone())
    initial = adapter_values_sha256(first)
    if adapter_values_sha256(reordered) != initial:
        raise RuntimeError("Adapter-value hash depends on registration order")
    with torch.no_grad():
        reordered.lora_A[0] += 0.01
    changed = adapter_values_sha256(reordered)
    if changed == initial or initial_adapter_hash(reordered, {"initial_adapter_values_sha256": initial}) != initial:
        raise RuntimeError("Adapter-value hash failed to detect change or retain earliest resume identity")
    return {"schema": "planproof-cpu-adapter-value-hash-v1", "status": "passed", "initial_sha256": initial,
            "changed_sha256": changed, "registration_order_independent": True, "finite_value_change_detected": True,
            "earliest_resume_hash_retained": True, "optimizer_steps": 0, "forward_executed": False,
            "pretrained_weights_loaded": False, "cuda_initialized": torch.cuda.is_initialized(), "qualified": False}


def gradient_inventory(model, *, scale=None, stage="unspecified"):
    """Separate missing, zero and nonfinite gradients without masking the fault."""
    import torch
    parameters = allowed_adapter_parameters(model)
    counts = Counter()
    examples = {"missing": [], "nonfinite": [], "non_fp32": []}
    types = Counter()
    nonzero = 0
    for name, parameter in parameters.items():
        grad = parameter.grad
        if grad is None:
            counts["missing_tensors"] += 1
            if len(examples["missing"]) < 8:
                examples["missing"].append(name)
            continue
        value = grad.detach()
        counts["present_tensors"] += 1
        types[str(value.dtype)] += 1
        if value.dtype != torch.float32:
            counts["non_fp32_tensors"] += 1
            if len(examples["non_fp32"]) < 8:
                examples["non_fp32"].append(name)
        if value.dtype == torch.bfloat16:
            counts["bf16_tensors"] += 1
        finite = bool(torch.isfinite(value).all())
        counts["finite_tensors" if finite else "nonfinite_tensors"] += 1
        if not finite:
            counts["nan_elements"] += int(torch.isnan(value).sum().item())
            counts["infinite_elements"] += int(torch.isinf(value).sum().item())
            if len(examples["nonfinite"]) < 8:
                examples["nonfinite"].append(name)
        if bool((value != 0).any()):
            nonzero += 1
        else:
            counts["zero_tensors"] += 1
    return {"stage": stage, "parameter_inventory": parameter_inventory(model), "gradient_dtypes": dict(types),
            **{name: counts[name] for name in ("present_tensors", "missing_tensors", "finite_tensors", "nonfinite_tensors",
                                               "non_fp32_tensors", "bf16_tensors", "nan_elements", "infinite_elements", "zero_tensors")},
            "nonzero_tensors": nonzero, "examples": examples, "grad_scaler_scale": scale,
            "overflow_cause_proven": False}


def validate_gradient_inventory(inventory):
    if inventory["non_fp32_tensors"]:
        raise RuntimeError("Non-FP32 adapter gradients before optimizer: " + json.dumps(inventory, allow_nan=False))
    if not inventory["present_tensors"]:
        raise RuntimeError("Absent adapter gradients: " + json.dumps(inventory, allow_nan=False))
    if inventory["nonfinite_tensors"]:
        raise RuntimeError("Nonfinite adapter gradients: " + json.dumps(inventory, allow_nan=False))
    if not inventory["nonzero_tensors"]:
        raise RuntimeError("All adapter gradients are zero: " + json.dumps(inventory, allow_nan=False))


def load_training_model(cfg, model_root, checkpoint=None):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    kwargs = {"local_files_only": True, "trust_remote_code": False, "use_safetensors": True,
              "dtype": torch.float16, "attn_implementation": cfg["attention"], "device_map": {"": 0}}
    if cfg["task"] == "router":
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForCausalLM.from_pretrained(str(model_root), **kwargs)
        processor = AutoTokenizer.from_pretrained(str(model_root), local_files_only=True, trust_remote_code=False)
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                               gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model = Qwen3_5ForConditionalGeneration.from_pretrained(str(model_root), **kwargs)
        processor = AutoProcessor.from_pretrained(str(model_root), local_files_only=True, trust_remote_code=False,
                                                 min_pixels=65536, max_pixels=cfg["max_image_pixels"])
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    if checkpoint is None:
        matches = [name for name, _ in model.named_modules()
                   if (name.rsplit(".", 1)[-1] in cfg["target_modules"] if cfg["task"] == "router" else re.fullmatch(cfg["target_modules"], name))]
        if not matches or (cfg["task"] == "vision" and (not any("linear_attn" in n for n in matches) or any("visual" in n for n in matches))):
            raise RuntimeError("Actual decoder adapter targets do not match the frozen recipe")
        model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"],
                                               lora_dropout=cfg["lora_dropout"], bias="none", target_modules=cfg["target_modules"]))
    else:
        model = PeftModel.from_pretrained(model, str(checkpoint), is_trainable=True, local_files_only=True)
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    trainable = [(name, p.numel()) for name, p in model.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in name or (cfg["task"] == "vision" and ("visual" in name or "merger" in name)) for name, _ in trainable):
        raise RuntimeError("Only explicitly allowed decoder adapters may be trainable")
    return model, processor, {"trainable_parameters": sum(size for _, size in trainable), "modules": [name for name, _ in trainable],
                              "parameter_dtypes": dict(Counter(str(p.dtype) for p in model.parameters())),
                              "vision_encoder_and_projector_frozen": cfg["task"] == "vision"}


def validate_loss_batch(batch, allowed, tokenizer, cfg):
    """Check actual processor/collator tensor masks; no mock proof in real runs."""
    import torch
    inputs, labels, attention = batch["input_ids"], batch["labels"], batch["attention_mask"]
    if inputs.ndim != 2 or inputs.shape[0] != 1 or inputs.shape != labels.shape or inputs.shape != allowed.shape:
        raise ValueError("Unexpected processed loss mask shape")
    if inputs.shape[-1] > cfg["max_tokens"]:
        raise ValueError("Processed source example exceeds the frozen token cap")
    supervised = labels != -100
    allowed = torch.as_tensor(allowed, dtype=torch.bool, device=labels.device)
    if not bool(supervised.any()) or not torch.equal(supervised, allowed & attention.bool()):
        raise ValueError("Actual assistant/completion loss mask differs from source target span")
    if not torch.equal(labels[supervised], inputs[supervised]) or bool(supervised[attention == 0].any()):
        raise ValueError("Prompt/padding or shifted labels are incorrectly supervised")
    image_ids = set()
    for text in ("<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>"):
        value = tokenizer.convert_tokens_to_ids(text)
        if value is not None and value != tokenizer.unk_token_id:
            image_ids.add(value)
    if any(bool(supervised[inputs == value].any()) for value in image_ids):
        raise ValueError("Image boundary/payload tokens must not enter assistant loss")
    eos = tokenizer.eos_token_id
    if eos is None or not bool(((inputs == eos) & supervised).any()):
        raise ValueError("Assistant end-of-turn token is missing from loss")
    if cfg["task"] == "vision":
        if "pixel_values" not in batch or "image_grid_thw" not in batch:
            raise ValueError("Actual source image features were dropped")
        visual_tokens = sum(int(row.prod().item()) for row in batch["image_grid_thw"]) // 4
        if not 1 <= visual_tokens <= 256:
            raise ValueError("Processed vision tokens exceed the frozen image budget")
    return {"tokens": int(inputs.shape[-1]), "supervised_tokens": int(supervised.sum().item()),
            "prompt_padding_and_image_masked": True, "assistant_end_turn_supervised": True}


def check_dataset_masks(trainer, rows, cfg):
    import torch
    processor = trainer.processing_class
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    reports = []
    for index in range(len(rows)):
        item = trainer.train_dataset[index]
        batch = trainer.data_collator([item])
        if cfg["task"] == "router":
            mask = item.get("completion_mask")
            if mask is None:
                # TRL may retain already-masked labels instead of completion_mask.
                # Reconstruct the independent prefix boundary using its template.
                prompt_ids = router_chat_ids(tokenizer, rows[index]["prompt"], True)
                full_ids = batch["input_ids"][0].tolist()
                if full_ids[:len(prompt_ids)] != prompt_ids:
                    raise ValueError("Router chat-template prompt prefix is inconsistent")
                mask = [0] * len(prompt_ids) + [1] * (len(full_ids) - len(prompt_ids))
            allowed = torch.tensor([mask])
        else:
            from trl.data_utils import prepare_multimodal_messages
            messages = prepare_multimodal_messages(item["messages"], images=item["images"])
            separate = processor.apply_chat_template([messages], chat_template=trainer.chat_template, tokenize=True,
                                                       return_dict=True, return_tensors="pt", return_assistant_tokens_mask=True,
                                                       processor_kwargs={"padding": True, "padding_side": "right", "truncation": False,
                                                                         "max_length": None, "add_special_tokens": False})
            if not torch.equal(separate["input_ids"], batch["input_ids"]):
                raise ValueError("Built-in VLM template differs from independently inspected processor output")
            allowed = separate["assistant_masks"]
        result = validate_loss_batch(batch, allowed, tokenizer, cfg)
        target = rows[index]["completion"][0]["content"] if cfg["task"] == "router" else next(m["content"] for m in rows[index]["messages"] if m["role"] == "assistant")
        decoded = tokenizer.decode(batch["labels"][batch["labels"] != -100], skip_special_tokens=False)
        if target not in decoded:
            raise ValueError("Assistant target was truncated or changed by the chat template")
        reports.append(result)
    return {"examples_verified": len(reports), "maximum_processed_tokens": max(r["tokens"] for r in reports),
            "maximum_supervised_tokens": max(r["supervised_tokens"] for r in reports),
            "all_prompt_padding_image_masks_verified": True, "built_in_collator": True}


def probe_forward_values(model, batch, accelerator):
    """Use one explicit precision context before and after Accelerate wrapping."""
    import torch
    with torch.inference_mode(), accelerator.autocast():
        result = model(**batch)
    values = result.logits[0, -1].float().cpu()
    if not bool(torch.isfinite(values).all()):
        raise RuntimeError("Nonfinite deterministic adapter probe")
    return values


def output_probe(model, processor, trainer):
    """Small deterministic output slice for exact same-runtime reload parity."""
    model.eval()
    batch = trainer.data_collator([trainer.train_dataset[0]])
    batch = {key: value.to("cuda:0") for key, value in batch.items() if key != "labels"}
    values = probe_forward_values(model, batch, trainer.accelerator)
    model.train()
    return values.tolist()


def cpu_output_probe_autocast_fixture():
    """CPU forward-only FP16/FP32 toy; no pretrained model, gradients or steps.

    CPU autocast exercises the shared probe code with real tensors. Accelerate's
    actual output-conversion wrapper models its prepared-forward boundary; this
    does not claim CUDA/T4 or actual Qwen architecture coverage.
    """
    from types import SimpleNamespace
    import torch
    from accelerate.utils import convert_outputs_to_fp32

    class HalfBaseAdapter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base = torch.nn.Linear(4, 4, bias=False, dtype=torch.float16)
            self.lora_A = torch.nn.Linear(4, 2, bias=False, dtype=torch.float32)
            self.lora_B = torch.nn.Linear(2, 4, bias=False, dtype=torch.float32)
            with torch.no_grad():
                self.base.weight.fill_(0.25)
                self.lora_A.weight.fill_(0.123456789)
                self.lora_B.weight.fill_(0.23456789)
            self.base.requires_grad_(False)

        def forward(self, inputs):
            return {"logits": self.base(inputs) + self.lora_B(self.lora_A(inputs))}

    model = HalfBaseAdapter().eval()
    batch = {"inputs": torch.tensor([[[0.1, 0.3, 0.7, 0.9]]], dtype=torch.float16)}
    # FP16 source activations + FP32 adapter masters require autocast even for
    # inference on an unprepared model. Assert the fixture detects its absence.
    try:
        with torch.inference_mode():
            model(**batch)
    except RuntimeError:
        rejected_without_autocast = True
    else:
        raise RuntimeError("CPU mixed-dtype probe fixture did not exercise the missing-autocast fault")

    class CpuContext:
        entered = 0
        @staticmethod
        def autocast():
            CpuContext.entered += 1
            return torch.autocast("cpu", dtype=torch.float16)

    class CpuFixtureInput:
        def to(self, device):
            if device != "cuda:0":
                raise RuntimeError("Probe input routing changed")
            # Only the fixture routes the production CUDA transfer to a real
            # CPU tensor; no claim of CUDA execution is made.
            return batch["inputs"]

    trainer = SimpleNamespace(accelerator=CpuContext(), train_dataset=[{}],
                              data_collator=lambda rows: {"inputs": CpuFixtureInput()})
    original = model.forward
    def unpacked(**kwargs):
        return SimpleNamespace(**original(**kwargs))
    model.forward = unpacked
    fresh = torch.tensor(output_probe(model, None, trainer))
    # Actual Accelerate converts dict outputs to FP32 after an autocast-wrapped
    # prepared forward. Keep that conversion before restoring attribute access.
    wrapped = convert_outputs_to_fp32(torch.autocast("cpu", dtype=torch.float16)(original))
    def prepared(**kwargs):
        return SimpleNamespace(**wrapped(**kwargs))
    model.forward = prepared
    trained = torch.tensor(output_probe(model, None, trainer))
    if CpuContext.entered != 2:
        raise RuntimeError("Both actual output_probe paths must enter explicit autocast")
    if not torch.allclose(fresh, trained, rtol=1e-4, atol=1e-4):
        raise RuntimeError("Explicit autocast did not preserve wrapped/unwrapped CPU probe parity")
    return {"schema": "planproof-cpu-output-probe-autocast-v1", "status": "passed",
            "missing_autocast_mixed_dtype_rejected": rejected_without_autocast,
            "actual_accelerate_output_wrapper": True, "explicit_cpu_autocast": True,
            "actual_output_probe_invocations": 2, "explicit_autocast_entries": CpuContext.entered,
            "maximum_absolute_difference": float((fresh - trained).abs().max()), "rtol": 1e-4, "atol": 1e-4,
            "forward_only": True, "optimizer_steps": 0, "pretrained_weights_loaded": False,
            "cuda_initialized": torch.cuda.is_initialized(), "gpu_hardware_coverage": False, "qualified": False}


def token_distribution(values):
    if not values:
        return {"count": 0}
    values = sorted(values)
    def percentile(fraction):
        return values[min(len(values) - 1, max(0, math.ceil(len(values) * fraction) - 1))]
    return {"count": len(values), "min": values[0], "p50": percentile(0.5), "p90": percentile(0.9),
            "p95": percentile(0.95), "p99": percentile(0.99), "max": values[-1]}


def cpu_admission_binding(args, cfg, admission, base, lock):
    return {"configuration_sha256": identity(cfg), "data_admission_sha256": identity(admission),
            "model_receipt_sha256": environment.digest(args.model_root / "model-receipt.json"),
            "base_revision": base["revision"], "environment_lock_sha256": environment.digest(args.environment_lock),
            "environment_packages_sha256": identity(lock["packages"]), "driver_sha256": environment.digest(__file__),
            "environment_helper_sha256": environment.digest(environment.__file__)}


def verify_cpu_admission(path, binding, train_count):
    receipt = read_json(path)
    if receipt.get("schema") != "planproof-training-cpu-admission-v1" or receipt.get("status") != "admitted_cpu_only":
        raise ValueError("All-example CPU token/mask admission has not passed")
    if receipt.get("binding") != binding or receipt.get("examples_scanned") != train_count:
        raise ValueError("CPU admission belongs to a different source/model/config/environment")
    task = receipt.get("task")
    if task not in environment.MODELS:
        raise ValueError("CPU admission has no supported model task")
    profile_cfg = config(task)
    if receipt.get("execution_profile") != profile_cfg["execution_profile"] or receipt.get("profile_limits") != profile_cfg["profile_limits"]:
        raise ValueError("CPU admission belongs to a different execution profile or approved limits")
    if receipt.get("models_loaded") is not False or receipt.get("gpu_attempt_reserved") is not False or receipt.get("cuda_initialized") is not False:
        raise ValueError("CPU preparation receipt does not preserve the no-model/no-GPU boundary")
    if receipt.get("failures") or receipt.get("all_prompt_padding_image_masks_verified") is not True:
        raise ValueError("CPU preparation has unresolved examples or loss masks")
    constructors = receipt.get("training_constructor_compatibility", {})
    if constructors.get("status") != "passed" or set(constructors.get("tasks", {})) != {"router", "vision"}:
        raise ValueError("Actual CPU SFTConfig construction and SFTTrainer signature gate are missing")
    if constructors.get("models_loaded") is not False or constructors.get("trainer_instantiated") is not False or constructors.get("cuda_initialized") is not False:
        raise ValueError("Configuration constructor proof crossed its model-free CPU boundary")
    if constructors.get("execution_profile") != profile_cfg["execution_profile"] or constructors.get("profile_limits") != profile_cfg["profile_limits"]:
        raise ValueError("Training constructors were not checked for this execution profile")
    for task, proof in constructors["tasks"].items():
        cfg = config(task)
        if (proof.get("actual_config_constructed") is not True or proof.get("trainer_signature_bound") is not True
                or proof.get("device") != "cpu" or proof.get("fp16") is not True or proof.get("bf16") is not False
                or proof.get("max_steps") != cfg["max_steps"] or proof.get("warmup_steps") != cfg["warmup_steps"]):
            raise ValueError("Actual CPU training constructor proof is incomplete or has different hyperparameters")
    return receipt


def select_probe_inputs(task, root, manifest_path):
    """Two fixed rows per conservative source group from each owned held-out split."""
    manifest = read_json(manifest_path)
    inputs = []
    groups = Counter()
    streams = {}
    for split in ("training_source_validation", "training_source_test"):
        relative = f"{task}/{split}.jsonl"
        path = environment.safe_file(root, relative)
        if environment.digest(path) != manifest["files"][relative]:
            raise ValueError("Held-out source stream changed before prediction selection")
        streams[split] = manifest["files"][relative]
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        count = 0
        ordered = sorted(rows, key=lambda r: r["id"])
        if task == "vision":
            # Public record IDs encode the declared task category; use no label
            # values or predictions to reserve one OCR/box and one inventory row.
            preferred = [next((r for r in ordered if marker in r["id"]), None) for marker in ("-visual-", "-inventory-")]
            priority = [row for row in preferred if row is not None]
            ordered = priority + [row for row in ordered if row not in priority]
        for row in ordered:
            if row["split"] != split or groups[row["group_id"]] >= 2:
                continue
            public = {key: row[key] for key in ("id", "group_id", "scene_family", "split", "language")}
            public["source_sha256"] = row["provenance"]["source_sha256"]
            if task == "router":
                if any(turn.get("role") not in ("system", "user") for turn in row["prompt"]):
                    raise ValueError("Held-out router input contains an assistant or gold turn")
                public["prompt"] = row["prompt"]
            else:
                public["messages"] = [turn for turn in row["messages"] if turn.get("role") in ("system", "user")]
                public["images"] = row["images"]
                if not public["messages"] or len(public["images"]) != 1:
                    raise ValueError("Held-out vision input lacks a source-only image question")
            inputs.append(public)
            groups[row["group_id"]] += 1
            count += 1
            if count == 2:
                break
    selection = {"schema": "planproof-adapter-probe-selection-v1", "task": task, "inputs": inputs,
                 "stream_sha256": streams, "requested_rows": 4, "selected_rows": len(inputs), "max_rows_per_group": 2,
                 "groups": len(groups), "split_counts": dict(Counter(row["split"] for row in inputs)),
                 "scope": "four-case/two-family owned development probe; not independent qualification", "qualified": False}
    return inputs, selection


def close_probe_predictions(path, selection_path, rows):
    path = Path(path)
    if path.exists() or path.with_name("predictions-closed.json").exists():
        raise ValueError("Paired prediction closure is immutable")
    path.write_text("".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows), encoding="utf-8")
    receipt = {"schema": "planproof-adapter-probe-closure-v1", "closed_at": utc(), "attempts": len(rows),
               "predictions_sha256": environment.digest(path), "selection_sha256": environment.digest(selection_path),
               "gold_read_for_scoring": False}
    environment.dump(path.with_name("predictions-closed.json"), receipt)
    return receipt


def finite_json(text):
    def reject(value):
        raise ValueError(f"Nonfinite JSON constant: {value}")
    value = json.loads(text, parse_constant=reject)
    json.dumps(value, allow_nan=False)
    return value


def bbox_iou(left, right):
    if not all(isinstance(box, list) and len(box) == 4 and all(type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1000 for x in box)
               and box[2] > box[0] and box[3] > box[1] for box in (left, right)):
        return 0.0
    intersect = max(0, min(left[2], right[2]) - max(left[0], right[0])) * max(0, min(left[3], right[3]) - max(left[1], right[1]))
    union = (left[2] - left[0]) * (left[3] - left[1]) + (right[2] - right[0]) * (right[3] - right[1]) - intersect
    return intersect / union if union else 0.0


def probe_case_metrics(prediction, expected, task, validator, tools=None):
    from jsonschema import Draft202012Validator, ValidationError
    result = {"strict_json": False, "schema_valid": False, "typed_json": False, "exact_target": False}
    if prediction["status"] != "answered":
        return result
    try:
        parsed = finite_json(prediction["output"])
        result["strict_json"] = True
        validator.validate(parsed)
    except (ValueError, TypeError, ValidationError):
        return result
    result.update(typed_json=True, schema_valid=True, exact_target=parsed == expected)
    if task == "router":
        valid_tools = True
        for step in parsed.get("steps", []):
            try:
                if tools is None or step["tool"] not in tools:
                    valid_tools = False
                    break
                Draft202012Validator(tools[step["tool"]]["parameters"]).validate(step["arguments"])
            except (KeyError, TypeError, ValidationError):
                valid_tools = False
        result.update(operation=parsed.get("operation") == expected["operation"], scope=parsed.get("scope") == expected["scope"],
                      tool_sequence=parsed.get("steps") == expected["steps"], escalation=parsed.get("escalation") == expected["escalation"],
                      quantity_basis=parsed.get("quantity_basis") == expected["quantity_basis"], valid_tools=valid_tools)
    elif expected["kind"] == "source_observation":
        same_kind = parsed.get("kind") == expected["kind"]
        result.update(kind=same_kind, category=parsed.get("category") == expected["category"],
                      text_exact=same_kind and parsed.get("category") == expected["category"] and parsed.get("text") == expected["text"],
                      status_correct=same_kind and parsed.get("visibility") == expected["visibility"],
                      box_iou=bbox_iou(parsed.get("bbox"), expected["bbox"]) if same_kind else 0.0,
                      box_match_iou50=same_kind and parsed.get("category") == expected["category"] and bbox_iou(parsed.get("bbox"), expected["bbox"]) >= 0.5,
                      source_box_iou=bbox_iou(parsed.get("source_bbox"), expected["source_bbox"]) if same_kind else 0.0)
    else:
        same_kind = parsed.get("kind") == expected["kind"]
        remaining = list(parsed.get("objects", [])) if same_kind else []
        matches = 0
        for obj in expected["objects"]:
            candidates = [(bbox_iou(obj["bbox"], other.get("bbox")), index) for index, other in enumerate(remaining)
                          if other.get("category") == obj["category"]]
            if candidates and max(candidates)[0] >= 0.5:
                remaining.pop(max(candidates)[1])
                matches += 1
        result.update(kind=same_kind, category=parsed.get("category") == expected["category"],
                      status_correct=same_kind and parsed.get("coverage") == expected["coverage"],
                      count_exact=same_kind and parsed.get("category") == expected["category"] and parsed.get("count") == expected["count"],
                      count_consistent_with_objects=same_kind and parsed.get("count") == len(parsed.get("objects", [])),
                      matched_objects=matches, expected_objects=len(expected["objects"]),
                      proposed_objects=len(parsed.get("objects", [])) if same_kind else 0)
    return result


def grade_closed_probe(task, root, manifest_path, out):
    """Only called after every prediction is durably closed and hashed."""
    out = Path(out)
    closure = read_json(out / "predictions-closed.json")
    if closure["predictions_sha256"] != environment.digest(out / "predictions.jsonl") or closure["selection_sha256"] != environment.digest(out / "selected-inputs.json"):
        raise ValueError("Paired probe predictions/selection changed after closure")
    selection = read_json(out / "selected-inputs.json")
    wanted = {row["id"] for row in selection["inputs"]}
    gold = {}
    manifest = read_json(manifest_path)
    for split, sha in selection["stream_sha256"].items():
        path = environment.safe_file(root, f"{task}/{split}.jsonl")
        if environment.digest(path) != sha:
            raise ValueError("Held-out gold stream changed after prediction closure")
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["id"] in wanted:
                gold[row["id"]] = row["target"]
    if set(gold) != wanted:
        raise ValueError("A selected owned probe target is missing")
    from jsonschema import Draft202012Validator, ValidationError
    contract = read_json(environment.safe_file(root, manifest["tool_contract_path"]))
    validator = Draft202012Validator(contract[f"{task}_target_schema"])
    rows = [json.loads(line) for line in (out / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    expected_pairs = {(mode, case_id) for case_id in wanted for mode in ("base", "adapter")}
    if len(rows) != len(expected_pairs) or {(row["mode"], row["id"]) for row in rows} != expected_pairs:
        raise ValueError("All admitted base/adapter attempts must remain in the closed probe")
    scores = []
    for row in rows:
        try:
            metrics = probe_case_metrics(row, gold[row["id"]], task, validator, contract["tools"])
        except ValidationError:
            metrics = {"typed_json": False, "exact_target": False}
        scores.append({"id": row["id"], "mode": row["mode"], "split": row["split"], "status": row["status"], "metrics": metrics})
    aggregate = {}
    for mode in ("base", "adapter"):
        attempts = [row for row in scores if row["mode"] == mode]
        aggregate[mode] = {"attempts": len(attempts), "answered": sum(row["status"] == "answered" for row in attempts),
                           "typed_json": sum(row["metrics"]["typed_json"] for row in attempts),
                           "exact_targets": sum(row["metrics"]["exact_target"] for row in attempts),
                           "exact_target_rate": sum(row["metrics"]["exact_target"] for row in attempts) / len(attempts) if attempts else None}
        relevant = {}
        for row in attempts:
            expected = gold[row["id"]]
            fields = ("operation", "scope", "tool_sequence", "escalation", "quantity_basis", "valid_tools") if task == "router" else (
                ("kind", "category", "text_exact", "status_correct", "box_match_iou50") if expected["kind"] == "source_observation"
                else ("kind", "category", "count_exact", "status_correct", "count_consistent_with_objects"))
            for field in fields:
                value = relevant.setdefault(field, {"correct": 0, "attempts": 0})
                value["attempts"] += 1
                value["correct"] += bool(row["metrics"].get(field, False))
        aggregate[mode]["component_metrics"] = relevant
    result = {"schema": "planproof-adapter-owned-probe-score-v1", "prediction_closure": closure, "scores": scores,
              "aggregate": aggregate, "selection": {k: v for k, v in selection.items() if k != "inputs"},
              "claim": "Synthetic planner known-facts or OCR/grounding/local-inventory component diagnostic only",
              "end_to_end_accuracy": None, "qualified": False, "tiny_two_family_probe": True}
    environment.dump(out / "scores.json", result)
    return result


class ProbeExpired(RuntimeError):
    pass


def paired_generation_probe(model, processor, cfg, args, remaining_wall_seconds):
    out = args.out / "paired-probe"
    out.mkdir()
    inputs, selection = select_probe_inputs(cfg["task"], args.data_root, args.manifest)
    inputs, conditioning = condition_source_rows(cfg["task"], inputs, args.data_root, args.manifest, cfg)
    selection["inputs"] = inputs
    if conditioning is not None:
        selection["public_schema_conditioning"] = conditioning
    environment.dump(out / "selected-inputs.json", selection)
    if remaining_wall_seconds < cfg["heldout_generation_seconds"] + 45:
        result = {"status": "not_run_budget", "selected_rows": len(inputs), "required_probe_seconds": 120,
                  "remaining_wall_seconds": remaining_wall_seconds, "qualified": False,
                  "followup": "Separately budgeted development evaluation; no automatic additional training run"}
        environment.dump(out / "receipt.json", result)
        return result
    import torch
    from transformers import LogitsProcessor
    from trl.data_utils import prepare_multimodal_messages
    started = time.monotonic()
    previous_signal = signal.getsignal(signal.SIGALRM)
    previous_alarm = signal.alarm(0)
    def expired(*unused):
        raise ProbeExpired("Paired owned development generation reached its120second allocation")
    signal.signal(signal.SIGALRM, expired)
    generation_budget = cfg["heldout_generation_seconds"] - 5
    signal.alarm(generation_budget)
    predictions = []
    stopped = False
    fatal_error = None
    class FiniteScores(LogitsProcessor):
        def __call__(self, input_ids, scores):
            if bool(torch.isnan(scores).any()) or bool(torch.isposinf(scores).any()) or not bool(torch.isfinite(scores).any()):
                raise RuntimeError("Nonfinite generation logits")
            return scores
    model.eval()
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    try:
        for row in inputs:
            for mode in ("base", "adapter"):
                record = {key: row[key] for key in ("id", "group_id", "scene_family", "split", "language")}
                record.update(mode=mode, status="not_run_budget", output="", enable_thinking=False,
                              do_sample=False, max_new_tokens=256 if cfg["task"] == "router" else 512)
                prediction_started = time.monotonic()
                try:
                    remaining = generation_budget - (time.monotonic() - started)
                    if stopped or remaining < 2:
                        continue
                    if cfg["task"] == "router":
                        batch = processor.apply_chat_template(row["prompt"], tokenize=True, add_generation_prompt=True,
                                                              enable_thinking=False, return_dict=True, return_tensors="pt")
                    else:
                        from PIL import Image
                        with Image.open(environment.safe_file(args.data_root, row["images"][0])) as image:
                            messages = prepare_multimodal_messages(row["messages"], images=[image.convert("RGB")])
                            batch = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                                  enable_thinking=False, return_dict=True, return_tensors="pt")
                    input_tokens = int(batch["input_ids"].shape[-1])
                    if input_tokens > cfg["max_tokens"]:
                        raise ValueError("Held-out source-only prompt exceeds frozen context cap")
                    batch = {key: value.to("cuda:0") for key, value in batch.items()}
                    context = model.disable_adapter() if mode == "base" else nullcontext()
                    with context, torch.inference_mode():
                        generated = model.generate(**batch, max_new_tokens=record["max_new_tokens"],
                                                   do_sample=False, temperature=None, top_p=None, top_k=None,
                                                   max_time=min(remaining - 1, 14), use_cache=True,
                                                   logits_processor=[FiniteScores()],
                                                   pad_token_id=tokenizer.pad_token_id)
                    tokens = generated[0, input_tokens:]
                    text = tokenizer.decode(tokens, skip_special_tokens=True)
                    ended = bool(tokens.numel()) and int(tokens[-1]) == tokenizer.eos_token_id
                    record.update(status="answered" if ended else "truncated", output=text,
                                  input_tokens=input_tokens, generated_tokens=int(tokens.numel()))
                except ProbeExpired as exc:
                    stopped = True
                    record.update(status="timed_out", error=str(exc))
                except Exception as exc:
                    record.update(status="failed", error_type=type(exc).__name__, error=str(exc))
                    if isinstance(exc, torch.OutOfMemoryError):
                        stopped = True
                        fatal_error = "Out of memory during paired owned generation"
                    elif "Nonfinite generation logits" in str(exc):
                        stopped = True
                        fatal_error = "Nonfinite logits during paired owned generation"
                finally:
                    record["elapsed_seconds"] = time.monotonic() - prediction_started
                    predictions.append(record)
    except ProbeExpired:
        stopped = True
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_signal)
        if previous_alarm:
            signal.alarm(max(1, previous_alarm - math.ceil(time.monotonic() - started)))
    seen = {(row["mode"], row["id"]) for row in predictions}
    for row in inputs:
        for mode in ("base", "adapter"):
            if (mode, row["id"]) not in seen:
                predictions.append({**{key: row[key] for key in ("id", "group_id", "scene_family", "split", "language")},
                                    "mode": mode, "status": "not_run_budget", "output": "", "elapsed_seconds": 0,
                                    "enable_thinking": False, "do_sample": False,
                                    "max_new_tokens": 256 if cfg["task"] == "router" else 512})
    close_probe_predictions(out / "predictions.jsonl", out / "selected-inputs.json", predictions)
    scored = grade_closed_probe(cfg["task"], args.data_root, args.manifest, out)
    result = {"status": "completed" if not stopped else "closed_with_budget_or_runtime_failures", "attempts": len(predictions),
              "elapsed_seconds": time.monotonic() - started, "aggregate": scored["aggregate"],
              "prediction_closure_sha256": environment.digest(out / "predictions-closed.json"), "qualified": False}
    if fatal_error:
        result.update(status="failed_fatal_runtime", fatal_error=fatal_error)
    environment.dump(out / "receipt.json", result)
    if fatal_error:
        raise RuntimeError(fatal_error + "; adapter and closed diagnostic attempts preserved")
    return result


def admit_only(args):
    """Exact-tokenizer/processor CPU preflight, without constructing any model."""
    environment.remote_guard()
    if Path("/kaggle/working").resolve() not in args.out.resolve().parents or args.out.exists():
        raise ValueError("CPU admission needs fresh private Kaggle output storage")
    args.out.mkdir(parents=True)
    cfg = config(args.task)
    result = {"schema": "planproof-training-cpu-admission-v1", "task": args.task,
              "execution_profile": cfg["execution_profile"], "profile_limits": cfg["profile_limits"],
              "status": "preparing_cpu_only", "started_at": utc(), "models_loaded": False,
              "gpu_attempt_reserved": False, "cuda_initialized": False, "examples_scanned": 0,
              "qualified": False, "real_plan_accuracy_claim": False, "failures": [], "paid_spend_eur": 0,
              "truncation_enabled": False, "token_cap": cfg["max_tokens"]}
    try:
        lock = environment.verify_environment(args.environment_lock)
        result["training_constructor_compatibility"] = training_constructor_fixture()
        rows, admission = admit_training_data(args.task, args.data_root, args.manifest, cfg)
        base = environment.verify_model(args.task, args.model_root)
        result["binding"] = cpu_admission_binding(args, cfg, admission, base, lock)
        result["data_admission"] = admission
        offline_boundary()
        import torch
        from transformers import AutoProcessor, AutoTokenizer
        from trl.chat_template_utils import get_training_chat_template, has_generation_markers
        from trl.data_utils import prepare_multimodal_messages
        from trl.trainer.sft_trainer import DataCollatorForLanguageModeling, DataCollatorForVisionLanguageModeling

        result["runtime_interfaces"] = runtime_interfaces()

        if args.task == "router":
            processor = AutoTokenizer.from_pretrained(str(args.model_root), local_files_only=True, trust_remote_code=False)
        else:
            processor = AutoProcessor.from_pretrained(str(args.model_root), local_files_only=True, trust_remote_code=False,
                                                     min_pixels=65536, max_pixels=cfg["max_image_pixels"])
        tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        native = processor.chat_template
        training = native
        if args.task == "vision" and not has_generation_markers(native):
            training = get_training_chat_template(processor)
        if not isinstance(native, str) or not isinstance(training, str) or not training:
            raise ValueError("Expected exact recognized native/training chat templates")
        result.update(native_template_sha256=hashlib.sha256(native.encode()).hexdigest(),
                      training_template_sha256=hashlib.sha256(training.encode()).hexdigest(),
                      built_in_collator=True)
        if args.task == "router":
            collator = DataCollatorForLanguageModeling(pad_token_id=tokenizer.pad_token_id)
            dataset = rows
            result["router_boundary_diagnostic"] = router_boundary_diagnostic(tokenizer, rows[0])
            print(json.dumps({"router_boundary_diagnostic": result["router_boundary_diagnostic"]}), flush=True)
        else:
            collator = DataCollatorForVisionLanguageModeling(processor=processor, assistant_only_loss=True,
                                                            completion_only_loss=False, max_length=None, chat_template=training)
            dataset = project_dataset(args.task, rows, args.data_root)
        lengths = []
        targets = []
        families = {}
        for index, row in enumerate(rows):
            entry = {"id": row["id"], "scene_family": row["scene_family"], "language": row["language"]}
            try:
                if args.task == "router":
                    prefix = router_chat_ids(tokenizer, row["prompt"], True)
                    prepared = prepare_router_example(tokenizer, row)
                    if prepared["input_ids"][:len(prefix)] != prefix:
                        raise ValueError("CPU prepared stream lost the exact native generation prefix")
                    mask = [0] * len(prefix) + [1] * (len(prepared["input_ids"]) - len(prefix))
                    batch = collator([prepared])
                    allowed = torch.tensor([mask])
                    target = row["completion"][0]["content"]
                else:
                    item = dataset[index]
                    batch = collator([item])
                    messages = prepare_multimodal_messages(item["messages"], images=item["images"])
                    inspected = processor.apply_chat_template([messages], chat_template=training, tokenize=True,
                                                               return_dict=True, return_tensors="pt", return_assistant_tokens_mask=True,
                                                               processor_kwargs={"padding": True, "padding_side": "right", "truncation": False,
                                                                                 "max_length": None, "add_special_tokens": False})
                    if not torch.equal(inspected["input_ids"], batch["input_ids"]):
                        raise ValueError("Built-in visual collator changed the inspected source token stream")
                    allowed = inspected["assistant_masks"]
                    target = next(m["content"] for m in row["messages"] if m["role"] == "assistant")
                count = int(batch["input_ids"].shape[-1])
                entry["tokens"] = count
                lengths.append(count)
                families.setdefault(row["scene_family"], []).append(count)
                check = validate_loss_batch(batch, allowed, tokenizer, cfg)
                decoded = tokenizer.decode(batch["labels"][batch["labels"] != -100], skip_special_tokens=False)
                if target not in decoded:
                    raise ValueError("Source assistant target was altered or truncated")
                targets.append(check["supervised_tokens"])
            except Exception as exc:
                entry.update(error_type=type(exc).__name__, reason=str(exc))
                result["failures"].append(entry)
            result["examples_scanned"] += 1
            if (index + 1) % 100 == 0:
                print(json.dumps({"stage": "cpu_token_mask_admission", "task": args.task,
                                  "scanned": index + 1, "failures": len(result["failures"])}), flush=True)
        result.update(token_distribution=token_distribution(lengths), supervised_token_distribution=token_distribution(targets),
                      tokens_by_family={key: token_distribution(value) for key, value in families.items()},
                      all_prompt_padding_image_masks_verified=not result["failures"], cuda_initialized=torch.cuda.is_initialized())
        if result["cuda_initialized"]:
            raise RuntimeError("CPU admission unexpectedly initialized CUDA")
        result["status"] = "rejected_cpu_only" if result["failures"] else "admitted_cpu_only"
        return result
    except BaseException as exc:
        result.update(status="failed_cpu_only", error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        result["completed_at"] = utc()
        environment.dump(args.out / "cpu-admission.json", result)


def make_trainer(cfg, model, processor, dataset, out, callback, *, cpu_fixture=False, resume_checkpoint=None):
    import torch
    from trl import SFTConfig, SFTTrainer

    out = Path(out)
    masters = snapshot_adapter_masters(model)
    audit = {"before_trainer": parameter_inventory(model), "upstream_policy": "trl-1.15-unconditional-quantized-trainable-bf16",
             "restoration_scope": "previously admitted decoder LoRA parameters only"}

    class FiniteTrainer(SFTTrainer):
        def _load_scaler(self, checkpoint):
            result = super()._load_scaler(checkpoint)
            if checkpoint is not None and cfg["execution_profile"] in ("retry30", "schemafull"):
                saved = torch.load(Path(checkpoint) / "scaler.pt", map_location="cpu", weights_only=True)
                actual = self.accelerator.scaler.state_dict()
                if actual != saved:
                    raise RuntimeError("Checkpoint AMP scale/growth state was not restored exactly")
                audit["resumed_amp_state"] = {"state": actual, "persisted_state_preserved": True,
                                               "initial_scale_reapplied": False}
                environment.dump(out / "adapter-dtype-audit.json", audit)
            return result

        def create_optimizer(self):
            allowed = assert_fp32_adapter_masters(self.model)
            result = super().create_optimizer()
            actual = [p for group in self.optimizer.param_groups for p in group["params"]]
            if len(actual) != len(allowed) or {id(p) for p in actual} != {id(p) for p in allowed.values()}:
                raise RuntimeError("Optimizer parameters differ from the admitted LoRA master set")
            if any(p.dtype != torch.float32 for p in actual):
                raise RuntimeError("Optimizer received non-FP32 LoRA master parameters")
            audit["optimizer_parameter_admission"] = {"tensors": len(actual), "all_fp32": True,
                                                       "exact_admitted_parameter_objects": True}
            environment.dump(out / "adapter-dtype-audit.json", audit)
            return result

        def _clip_grad_norm(self, model):
            assert_fp32_adapter_masters(model)
            scaler = getattr(self.accelerator, "scaler", None)
            detail = gradient_inventory(model, scale=float(scaler.get_scale()) if scaler is not None else None,
                                        stage="before_clip_and_amp_unscale")
            environment.dump(out / "gradient-audit-pre-unscale.json", detail)
            # Keep the finite-gradient boundary fatal; an AMP overflow is not a
            # successful step and is never silently counted or auto-retried.
            validate_gradient_inventory(detail)
            return super()._clip_grad_norm(model)

        def compute_loss(self, *args, **kwargs):
            result = super().compute_loss(*args, **kwargs)
            loss = result[0] if isinstance(result, tuple) else result
            if not bool(torch.isfinite(loss.detach()).all()):
                raise RuntimeError("Nonfinite training loss; attempt stopped")
            callback.memory()
            return result

    kwargs = training_arguments_kwargs(cfg, out)
    if cpu_fixture:
        kwargs["use_cpu"] = True
    args = SFTConfig(**kwargs)
    trainer = FiniteTrainer(model=model, args=args, processing_class=processor, train_dataset=dataset, callbacks=[callback])
    if trainer.optimizer is not None:
        raise RuntimeError("Cannot normalize LoRA master values after optimizer creation")
    audit["after_upstream_init"] = parameter_inventory(trainer.model)
    audit["restoration"] = restore_adapter_masters(trainer.model, masters)
    audit["after_restoration"] = parameter_inventory(trainer.model)
    if cpu_fixture and cfg["execution_profile"] in ("retry30", "schemafull") and trainer.accelerator.scaler is None:
        # CPU fixture exercises the same public state APIs, not CUDA AMP kernels.
        trainer.accelerator.scaler = torch.amp.GradScaler("cpu")
    audit["amp_initial_scale_configuration"] = (
        {"configured": False, "stage": "resume_constructor", "checkpoint_state_pending_restore": True,
         "initial_scale_reapplied": False} if resume_checkpoint is not None
        else {**configure_amp_initial_scale(trainer.accelerator.scaler, cfg), "stage": "fresh_constructor"})
    if cfg["execution_profile"] in ("retry30", "schemafull") and (trainer.accelerator.scaler is None
            or not trainer.accelerator.scaler.is_enabled() or not trainer.accelerator.scaler.state_dict()):
        raise RuntimeError("Selected profile requires an enabled AMP scaler before optimizer creation")
    trainer.planproof_dtype_audit = audit
    environment.dump(out / "adapter-dtype-audit.json", audit)
    return trainer


def cpu_peft_dtype_fixture():
    """Actual tiny RANDOM PEFT/TRL CPU policy regression; no training or base weights.

    The four-bit marker exercises TRL's dtype branch, not bitsandbytes kernels.
    This is deliberately separate from the model-free CPU mask admission proof.
    """
    import tempfile
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM, TrainerCallback

    if torch.cuda.is_initialized():
        raise RuntimeError("Random CPU dtype fixture requires uninitialized CUDA")
    result = {"schema": "planproof-random-peft-cpu-dtype-fixture-v1", "status": "passed",
              "random_model_constructed": True, "pretrained_base_loaded": False,
              "actual_quantization": False, "gpu_hardware_coverage": False,
              "vlm_architecture_coverage": False, "optimizer_steps": 0, "forward_backward_executed": False,
              "qualified": False, "cases": {}}
    fast = Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1, "[EOS]": 2, "question": 3, "answer": 4}, unk_token="[UNK]"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=fast, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]")
    dataset = Dataset.from_list([{"input_ids": [3, 4, 2], "labels": [-100, 4, 2]}])
    with tempfile.TemporaryDirectory(prefix="planproof-random-peft-dtype-") as scratch:
        for case, quantized_policy in (("quantized_policy_marker_only", True), ("nonquantized_fp16_base", False)):
            architecture = Qwen3Config(vocab_size=8, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                       num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                                       bos_token_id=2, eos_token_id=2, pad_token_id=1)
            base = Qwen3ForCausalLM(architecture)
            if not quantized_policy:
                base.to(dtype=torch.float16)
            model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=2, lora_alpha=4,
                                                   target_modules=["q_proj", "v_proj"], bias="none"))
            # Make a BF16 round trip observably lossy, rather than testing only
            # PEFT's initially zero B matrices. No forward/backward is run.
            with torch.no_grad():
                for parameter in allowed_adapter_parameters(model).values():
                    parameter.data = parameter.data.float()
                    parameter.fill_(0.123456789)
            model.is_loaded_in_4bit = quantized_policy
            model.config.use_cache = False
            resume_checkpoint = None
            if execution_profile() in ("retry30", "schemafull") and not quantized_policy:
                resume_checkpoint = Path(scratch) / case / "resume-scale-fixture"
                resume_checkpoint.mkdir(parents=True)
                state = {**torch.amp.GradScaler("cpu").state_dict(), "scale": 32.0, "_growth_tracker": 7,
                         "growth_factor": 4.0, "backoff_factor": 0.25, "growth_interval": 123}
                torch.save(state, resume_checkpoint / "scaler.pt")
            trainer = make_trainer(config("router"), model, tokenizer, dataset,
                                   Path(scratch) / case, TrainerCallback(), cpu_fixture=True, resume_checkpoint=resume_checkpoint)
            audit = trainer.planproof_dtype_audit
            upstream = audit["after_upstream_init"]["trainable_parameter_dtypes"]
            if quantized_policy and not upstream.get("torch.bfloat16"):
                raise RuntimeError("Real TRL quantized-policy regression did not exercise its BF16 cast")
            if audit["after_restoration"]["trainable_parameter_dtypes"] != {"torch.float32": len(allowed_adapter_parameters(model))}:
                raise RuntimeError("Actual trainer did not preserve FP32 LoRA masters")
            trainer.create_optimizer()
            if trainer.optimizer.state or trainer.state.global_step != 0:
                raise RuntimeError("CPU dtype fixture unexpectedly advanced optimizer state")
            if execution_profile() in ("retry30", "schemafull"):
                if resume_checkpoint is None:
                    persisted = {**trainer.accelerator.scaler.state_dict(), "scale": 32.0, "_growth_tracker": 7}
                    checkpoint = Path(scratch) / case / "resume-scale-fixture"
                    checkpoint.mkdir()
                    torch.save(persisted, checkpoint / "scaler.pt")
                else:
                    checkpoint = resume_checkpoint
                    persisted = torch.load(checkpoint / "scaler.pt", map_location="cpu", weights_only=True)
                    if audit["amp_initial_scale_configuration"]["configured"]:
                        raise RuntimeError("Resume constructor reapplied the fresh AMP initial scale")
                trainer._load_scaler(str(checkpoint))
                if trainer.accelerator.scaler.state_dict() != persisted:
                    raise RuntimeError("Actual Trainer resume reset the persisted AMP scale")
            result["cases"][case] = {"actual_sft_trainer_constructed": True,
                                    "quantized_policy_marker_only": quantized_policy,
                                    "dtype_audit": audit, "optimizer_state_entries": len(trainer.optimizer.state),
                                    "global_step": trainer.state.global_step}
            del trainer, model, base
    result["cuda_initialized"] = torch.cuda.is_initialized()
    if result["cuda_initialized"]:
        raise RuntimeError("Random CPU dtype fixture unexpectedly initialized CUDA")
    return result


def training_stop_reason(cfg, global_step, elapsed, smoke):
    if smoke:
        return "smoke_verified"
    if global_step >= cfg["max_steps"]:
        return "max_steps"
    if elapsed >= cfg["soft_training_seconds"]:
        return "time_budget"
    return None


def safety_callback(cfg, started, elapsed_before, binding, smoke, expected_resume_step=0):
    import torch
    from transformers import TrainerCallback

    class Safety(TrainerCallback):
        def __init__(self):
            self.last_save = time.monotonic()
            self.gradient_checks = 0
            self.maximum_reserved = 0
            self.resume_step_verified = False
            self.stop_reason = None

        def memory(self):
            free, total = torch.cuda.mem_get_info(0)
            reserved = torch.cuda.max_memory_reserved(0)
            self.maximum_reserved = max(self.maximum_reserved, reserved)
            if free < cfg["free_vram_bytes_min"] or reserved > min(cfg["reserved_vram_bytes_max"], total - cfg["free_vram_bytes_min"]):
                raise RuntimeError("Actual per-device memory leaves insufficient safe headroom")

        def on_train_begin(self, args, state, control, model=None, **kwargs):
            if state.global_step != expected_resume_step:
                raise RuntimeError("Trainer did not restore the checkpoint optimizer-step position")
            self.resume_step_verified = True
            assert_fp32_adapter_masters(model)
            self.memory()

        def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
            assert_fp32_adapter_masters(model)
            detail = gradient_inventory(model, stage="after_clip_before_optimizer_step")
            environment.dump(Path(args.output_dir) / "gradient-audit-post-clip.json", detail)
            validate_gradient_inventory(detail)
            if any(p.grad is not None for n, p in model.named_parameters() if not p.requires_grad and ("visual" in n or "merger" in n)):
                raise RuntimeError("Frozen visual encoder/projector unexpectedly received gradients")
            self.gradient_checks += 1
            self.memory()

        def on_step_end(self, args, state, control, **kwargs):
            elapsed = elapsed_before + time.monotonic() - started
            due = time.monotonic() - self.last_save >= cfg["checkpoint_seconds"]
            if state.global_step == 1 or state.global_step >= cfg["max_steps"] or due:
                control.should_save = True
            self.stop_reason = training_stop_reason(cfg, state.global_step, elapsed, smoke)
            if self.stop_reason:
                control.should_training_stop = True
                control.should_save = True
            self.memory()
            return control

        def on_save(self, args, state, control, **kwargs):
            checkpoint_binding(Path(args.output_dir) / f"checkpoint-{state.global_step}", binding)
            self.last_save = time.monotonic()

    return Safety()


def run(args):
    environment.remote_guard()
    if args.admit_only:
        return admit_only(args)
    started = time.monotonic()
    cfg = config(args.task)
    previous_signal = signal.getsignal(signal.SIGALRM)
    def expired(*unused):
        raise BudgetExpired("Whole-job cumulative wall allocation expired")
    signal.signal(signal.SIGALRM, expired)
    signal.alarm(cfg["job_wall_seconds"])
    attempt = None
    owns_output = False
    report = {"schema": "planproof-training-receipt-v1", "task": args.task, "started_at": utc(),
              "execution_profile": cfg["execution_profile"], "profile_limits": cfg["profile_limits"],
              "status": "preparing", "training_started": False, "qualified": False,
              "real_plan_accuracy_claim": False, "paid_spend_eur": 0}
    try:
        working = Path("/kaggle/working").resolve()
        resolved_out = args.out.resolve()
        if working not in resolved_out.parents:
            raise ValueError("Training output must remain inside private Kaggle working storage")
        if args.out.exists() and args.resume is None:
            raise ValueError("Use an immutable fresh output directory")
        if args.resume and (not args.out.is_dir() or args.out.resolve() not in args.resume.resolve().parents):
            raise ValueError("Resume checkpoint must belong to this private output directory")
        args.out.mkdir(parents=True, exist_ok=True)
        owns_output = True
        prior_training_report = read_json(args.out / "training-receipt.json") if args.resume else None
        if prior_training_report is not None:
            report["initial_adapter_values_sha256"] = initial_adapter_hash(None, prior_training_report)
        lock = environment.verify_environment(args.environment_lock)
        rows, admission = admit_training_data(args.task, args.data_root, args.manifest, cfg)
        base = environment.verify_model(args.task, args.model_root)
        cpu_proof = verify_cpu_admission(args.admission_receipt, cpu_admission_binding(args, cfg, admission, base, lock), len(rows))
        devices = allocated_devices()
        binding = identity({"config": cfg, "data": admission, "base": base,
                            "environment": lock, "cpu_admission_sha256": environment.digest(args.admission_receipt),
                            "driver_sha256": environment.digest(__file__),
                            "environment_helper_sha256": environment.digest(environment.__file__)})
        resume_id = prior_training_report.get("attempt_id") if prior_training_report else None
        checkpoint = args.resume
        prior_checkpoint = verify_checkpoint(checkpoint, binding) if checkpoint else None
        attempt = reserve_attempt(args.quota_ledger, args.task, binding, len(devices), resume_id)
        elapsed_before = attempt["elapsed_wall_seconds"]
        remaining = int(cfg["job_wall_seconds"] - elapsed_before - (time.monotonic() - started))
        if remaining <= 0:
            raise BudgetExpired("No cumulative wall allocation remains")
        signal.alarm(remaining)
        report.update(attempt_id=attempt["id"], binding_sha256=binding, configuration=cfg,
                      data_admission=admission, model_receipt_sha256=environment.digest(args.model_root / "model-receipt.json"),
                      environment_lock_sha256=environment.digest(args.environment_lock), allocated_devices=devices,
                      source_sha256=environment.digest(__file__), prior_elapsed_wall_seconds=elapsed_before)
        report["cpu_admission_sha256"] = environment.digest(args.admission_receipt)
        report["cpu_admission_token_distribution"] = cpu_proof["token_distribution"]
        environment.dump(args.out / "training-receipt.json", report)
        offline_boundary()
        import torch
        from transformers import set_seed
        from transformers.trainer_utils import get_last_checkpoint
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (7, 5):
            raise RuntimeError("Actual CUDA SM75 T4 training device unavailable")
        torch.cuda.reset_peak_memory_stats(0)
        set_seed(cfg["seed"])
        model, processor, parameters = load_training_model(cfg, args.model_root, checkpoint)
        report["initial_adapter_values_sha256"] = initial_adapter_hash(model, prior_training_report)
        report["initial_adapter_hash_scope"] = "earliest named FP32 trainable adapter values before first optimizer step"
        report["initial_adapter_hash_carried_from_external_resume"] = prior_training_report is not None
        dataset = project_dataset(args.task, rows, args.data_root, processor)
        expected_step = prior_checkpoint["global_step"] if prior_checkpoint else 0
        callback = safety_callback(cfg, started, elapsed_before, binding, smoke=checkpoint is None, expected_resume_step=expected_step)
        trainer = make_trainer(cfg, model, processor, dataset, args.out / "checkpoints", callback, resume_checkpoint=checkpoint)
        report["parameter_admission"] = parameters
        report["post_trainer_dtype_admission"] = trainer.planproof_dtype_audit
        report["loss_mask_admission"] = check_dataset_masks(trainer, rows, cfg)
        callback.memory()
        environment.dump(args.out / "training-receipt.json", report)
        if checkpoint is None:
            report["training_started"] = True
            trainer.train()
            completed = get_last_checkpoint(str(args.out / "checkpoints"))
            if completed is None or callback.gradient_checks < 1:
                raise RuntimeError("No completed finite-gradient optimizer step/checkpoint")
        else:
            completed = str(checkpoint)
        checkpoint_info = checkpoint_binding(completed, binding)
        before = output_probe(model, processor, trainer)
        report["smoke"] = {"checkpoint": str(completed), "global_step": checkpoint_info["global_step"],
                           "finite_gradient_checks": callback.gradient_checks, "resume_position_verified": callback.resume_step_verified}
        # Recreate from the immutable base plus adapter; then resume full training
        # from its saved optimizer/scheduler/scaler/RNG state within the SAME attempt.
        del trainer, model, processor
        gc.collect()
        torch.cuda.empty_cache()
        model, processor, _ = load_training_model(cfg, args.model_root, completed)
        callback = safety_callback(cfg, started, elapsed_before, binding, smoke=args.smoke_only,
                                   expected_resume_step=checkpoint_info["global_step"])
        trainer = make_trainer(cfg, model, processor, dataset, args.out / "checkpoints", callback, resume_checkpoint=completed)
        report["resumed_post_trainer_dtype_admission"] = trainer.planproof_dtype_audit
        after = output_probe(model, processor, trainer)
        if not torch.allclose(torch.tensor(before), torch.tensor(after), rtol=1e-4, atol=1e-4):
            raise RuntimeError("Same-runtime adapter save/reload output parity failed")
        report["adapter_save_reload_parity"] = True
        resumed_optimizer = False
        stop_reason = "smoke_verified"
        if not args.smoke_only:
            remaining = cfg["job_wall_seconds"] - elapsed_before - (time.monotonic() - started)
            if remaining < 120:
                # Preserve a finite smoke adapter even when setup consumed the
                # stage: it is partial evidence, never a successful resumed run.
                stop_reason = "time_budget_before_resume"
            else:
                report["training_started"] = True
                trainer.train(resume_from_checkpoint=str(completed))
                if trainer.state.global_step <= checkpoint_info["global_step"]:
                    raise RuntimeError("No optimizer step completed after full-state checkpoint resume")
                completed = get_last_checkpoint(str(args.out / "checkpoints"))
                checkpoint_info = checkpoint_binding(completed, binding)
                if not callback.resume_step_verified or callback.gradient_checks < 1:
                    raise RuntimeError("Full optimizer-state resume and finite-gradient step were not exercised")
                resumed_optimizer = True
                stop_reason = callback.stop_reason or "max_steps"
        report["final_adapter_values_sha256"] = adapter_values_sha256(model)
        report["adapter_weights_changed"] = report["final_adapter_values_sha256"] != report["initial_adapter_values_sha256"]
        if not args.smoke_only and not report["adapter_weights_changed"]:
            raise RuntimeError("Adapter weights are unchanged from their earliest initial values; no trained-adapter export claim")
        export = args.out / ("smoke-adapter" if args.smoke_only else "adapter")
        if export.exists():
            raise ValueError("Adapter export already exists; immutable run required")
        trainer.save_model(str(export))
        processor.save_pretrained(str(export))
        files = {p.relative_to(export).as_posix(): environment.digest(p) for p in export.rglob("*") if p.is_file()}
        environment.dump(export / "adapter-capsule.json", {"schema": "planproof-peft-adapter-v1", "task": args.task,
                         "base_model_id": cfg["model_id"], "base_revision": cfg["revision"],
                         "base_model_receipt_sha256": report["model_receipt_sha256"], "binding_sha256": binding,
                         "data_admission": admission, "files": files, "qualified": False,
                         "optimizer_steps": checkpoint_info["global_step"], "stop_reason": stop_reason,
                         "initial_adapter_values_sha256": report["initial_adapter_values_sha256"],
                         "final_adapter_values_sha256": report["final_adapter_values_sha256"],
                         "adapter_weights_changed": report["adapter_weights_changed"],
                         "optimizer_state_resume_exercised": resumed_optimizer,
                         "claim": "One-step engineering smoke; adapter values may be unchanged during warmup" if args.smoke_only
                         else "Executable synthetic floorplan adaptation; real-plan accuracy unmeasured"})
        if sum(p.stat().st_size for p in args.out.rglob("*") if p.is_file()) > 5 * 1024**3:
            raise RuntimeError("Training artifacts exceed the five-GiB output cap")
        report.update(status="smoke_complete" if args.smoke_only else "completed" if resumed_optimizer else "partial_time_budget",
                      stop_reason=stop_reason, full_epoch_or_convergence_claim=False, global_step=checkpoint_info["global_step"],
                      last_checkpoint=str(completed), final_checkpoint=checkpoint_info,
                      optimizer_state_resume_exercised=resumed_optimizer,
                      finite_gradient_checks_after_resume=callback.gradient_checks,
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(0),
                      adapter_export_sha256=identity(files))
        environment.dump(args.out / "training-receipt.json", report)
        if not args.smoke_only and resumed_optimizer:
            remaining = cfg["job_wall_seconds"] - elapsed_before - (time.monotonic() - started)
            report["paired_owned_generation"] = paired_generation_probe(model, processor, cfg, args, remaining)
        else:
            report["paired_owned_generation"] = {"status": "not_run_without_resumed_training_proof", "qualified": False}
        return report
    except BaseException as exc:
        report.update(status="interrupted" if isinstance(exc, (KeyboardInterrupt, BudgetExpired)) else "failed",
                      error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_signal)
        elapsed = time.monotonic() - started
        report.update(completed_at=utc(), elapsed_this_invocation_wall_seconds=elapsed,
                      observed_this_invocation_device_seconds=elapsed * 2)
        if attempt:
            finish_attempt(args.quota_ledger, attempt["id"], report["status"], elapsed,
                           {"output": str(args.out), "binding_sha256": report["binding_sha256"], "global_step": report.get("global_step")})
        if owns_output:
            invocation = args.out / "invocations" / f"{time.time_ns()}.json"
            environment.dump(invocation, report)
            environment.dump(args.out / "training-receipt.json", report)


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=environment.MODELS, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--environment-lock", type=Path, required=True)
    parser.add_argument("--quota-ledger", type=Path)
    parser.add_argument("--admission-receipt", type=Path)
    parser.add_argument("--admit-only", action="store_true", help="CPU tokenizer/processor masks and lengths only; never load weights or reserve an attempt")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--smoke-only", action="store_true", help="One real optimizer step plus saved/reloaded checkpoint; retained as same attempt")
    args = parser.parse_args(argv)
    if not args.admit_only and (args.quota_ledger is None or args.admission_receipt is None):
        parser.error("Training requires --quota-ledger and a passed --admission-receipt from CPU preparation")
    if args.admit_only and (args.resume or args.smoke_only):
        parser.error("CPU admission cannot resume or execute a training smoke")
    return args


def main(argv=None):
    args = cli(argv)
    result = run(args)
    print(json.dumps({"status": result["status"], "task": args.task, "qualified": False}), flush=True)
    if args.admit_only and result["status"] != "admitted_cpu_only":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
