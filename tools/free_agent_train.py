"""Bounded private-Kaggle adaptation of the decision router or floorplan VLM.

Real HF/PEFT/TRL training, never laptop execution. Both tasks require admitted
owned data, pinned upstream model files and an actual resolved wheel receipt.
All failed/interrupted attempts remain in the admission-based compute ledger.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from collections import Counter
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


def config(task):
    if task not in environment.MODELS:
        raise ValueError("Unknown adaptation task")
    return {"protocol": "planproof-owned-adaptation-v1", "task": task, **environment.MODELS[task],
            "dtype": "float16", "bf16": False, "tf32": False, "attention": "sdpa", "device": 0,
            "quantization": "nf4_double" if task == "router" else None,
            "lora_rank": 8, "lora_alpha": 16, "lora_dropout": 0.05,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"] if task == "router" else VISION_TARGETS,
            "learning_rate": 1e-4 if task == "router" else 5e-5, "micro_batch": 1, "accumulation": 16,
            "max_steps": 120 if task == "router" else 60, "max_tokens": 1024 if task == "router" else 1536,
            "max_image_pixels": 262144, "max_images": 1, "seed": 49,
            "assistant_only_loss": task == "vision", "completion_only_loss": task == "router",
            "packing": False, "freeze_visual": True, "freeze_projector": True,
            "max_attempts": 2, "training_device_seconds_max": 7200,
            "job_wall_seconds": 1800, "soft_training_seconds": 1200,
            "checkpoint_steps": 25, "checkpoint_seconds": 300, "checkpoint_limit": 2,
            "reserved_vram_bytes_max": 13 * 1024**3, "free_vram_bytes_min": 2 * 1024**3,
            "qualified": False, "real_plan_accuracy_claim": False}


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


def reserve_attempt(ledger_path, task, binding, allocated_gpus, resume_id=None):
    """Reserve whole allocation on admission; failures never refund training time."""
    cfg = config(task)
    if allocated_gpus != 2:
        raise ValueError("This protocol conservatively reserves the two allocated T4s")
    with locked_ledger(ledger_path) as path:
        ledger = read_json(path)
        if ledger.get("schema") != "planproof-training-ledger-v1" or ledger.get("paid_spend_eur") != 0:
            raise ValueError("Root-provided zero-spend training ledger required")
        if ledger.get("training_device_seconds_max") != 7200 or ledger.get("development_device_seconds_max") != 21600 or ledger.get("reserved_final_device_seconds") != 7200:
            raise ValueError("Approved development/training/final allocation limits differ")
        attempts = ledger.get("attempts", [])
        if ledger.get("free_quota_verified") is not True or not isinstance(ledger.get("quota_observed_at"), str):
            raise ValueError("Current free account quota attestation is missing")
        if not isinstance(ledger.get("other_development_device_seconds", 0), (int, float)) or ledger.get("other_development_device_seconds", 0) < 0:
            raise ValueError("Invalid prior development accounting")
        if not isinstance(attempts, list) or len(attempts) > 2 or any(
            a.get("reserved_device_seconds") != 3600 or a.get("allocated_gpus") != 2 or a.get("elapsed_wall_seconds", -1) < 0
            for a in attempts
        ):
            raise ValueError("Prior training admissions are invalid")
        if resume_id:
            attempt = next((a for a in attempts if a["id"] == resume_id), None)
            if attempt is None or attempt.get("binding_sha256") != binding or attempt.get("status") not in ("interrupted", "smoke_complete"):
                raise ValueError("Resume requires the same admitted interrupted attempt and data/config")
            if attempt.get("elapsed_wall_seconds", 0) >= cfg["job_wall_seconds"]:
                raise ValueError("Cumulative attempt wall limit exhausted")
            attempt["status"] = "running"
            attempt["resumed_at"] = utc()
        else:
            charge = allocated_gpus * cfg["job_wall_seconds"]
            if len(attempts) >= 2 or any(a.get("task") == task for a in attempts):
                raise ValueError("At most one admitted training attempt per task, two overall")
            if sum(a["reserved_device_seconds"] for a in attempts) + charge > 7200:
                raise ValueError("Combined training allocation exhausted")
            if ledger.get("other_development_device_seconds", 0) + sum(a["reserved_device_seconds"] for a in attempts) + charge > 21600:
                raise ValueError("Development allocation exhausted; final reserve is unavailable")
            attempt = {"id": f"{task}-{binding[:16]}", "task": task, "binding_sha256": binding,
                       "status": "running", "admitted_at": utc(), "allocated_gpus": allocated_gpus,
                       "reserved_device_seconds": charge, "elapsed_wall_seconds": 0,
                       "attempts_retained_regardless_success": True}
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


def project_dataset(task, rows, root):
    from datasets import Dataset, Image, Sequence
    if task == "router":
        return Dataset.from_list([{k: row[k] for k in ("prompt", "completion")} for row in rows])
    projected = [{"messages": row["messages"], "images": [str(environment.safe_file(root, p)) for p in row["images"]]} for row in rows]
    return Dataset.from_list(projected).cast_column("images", Sequence(Image()))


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
                prompt_ids = tokenizer.apply_chat_template(rows[index]["prompt"], tokenize=True, add_generation_prompt=True)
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


def output_probe(model, processor, trainer):
    """Small deterministic output slice for exact same-runtime reload parity."""
    import torch
    model.eval()
    batch = trainer.data_collator([trainer.train_dataset[0]])
    batch = {key: value.to("cuda:0") for key, value in batch.items() if key != "labels"}
    with torch.inference_mode():
        result = model(**batch)
    values = result.logits[0, -1].float().cpu()
    if not bool(torch.isfinite(values).all()):
        raise RuntimeError("Nonfinite deterministic adapter probe")
    model.train()
    return values.tolist()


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
    if receipt.get("models_loaded") is not False or receipt.get("gpu_attempt_reserved") is not False or receipt.get("cuda_initialized") is not False:
        raise ValueError("CPU preparation receipt does not preserve the no-model/no-GPU boundary")
    if receipt.get("failures") or receipt.get("all_prompt_padding_image_masks_verified") is not True:
        raise ValueError("CPU preparation has unresolved examples or loss masks")
    return receipt


def admit_only(args):
    """Exact-tokenizer/processor CPU preflight, without constructing any model."""
    environment.remote_guard()
    if Path("/kaggle/working").resolve() not in args.out.resolve().parents or args.out.exists():
        raise ValueError("CPU admission needs fresh private Kaggle output storage")
    args.out.mkdir(parents=True)
    cfg = config(args.task)
    result = {"schema": "planproof-training-cpu-admission-v1", "task": args.task,
              "status": "preparing_cpu_only", "started_at": utc(), "models_loaded": False,
              "gpu_attempt_reserved": False, "cuda_initialized": False, "examples_scanned": 0,
              "qualified": False, "real_plan_accuracy_claim": False, "failures": [], "paid_spend_eur": 0,
              "truncation_enabled": False, "token_cap": cfg["max_tokens"]}
    try:
        lock = environment.verify_environment(args.environment_lock)
        rows, admission = admit_data(args.task, args.data_root, args.manifest)
        base = environment.verify_model(args.task, args.model_root)
        result["binding"] = cpu_admission_binding(args, cfg, admission, base, lock)
        result["data_admission"] = admission
        offline_boundary()
        import torch
        from transformers import AutoProcessor, AutoTokenizer
        from trl.chat_template_utils import get_training_chat_template, has_generation_markers
        from trl.data_utils import prepare_multimodal_messages
        from trl.trainer.sft_trainer import DataCollatorForLanguageModeling, DataCollatorForVisionLanguageModeling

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
            collator = DataCollatorForLanguageModeling(pad_token_id=tokenizer.pad_token_id, completion_only_loss=True)
            dataset = rows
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
                    prefix = tokenizer.apply_chat_template(row["prompt"], tokenize=True, add_generation_prompt=True, truncation=False)
                    complete = tokenizer.apply_chat_template(row["prompt"] + row["completion"], tokenize=True,
                                                             add_generation_prompt=False, truncation=False)
                    if complete[:len(prefix)] != prefix or len(prefix) >= len(complete):
                        raise ValueError("Router native chat template does not preserve a nonempty completion prefix")
                    mask = [0] * len(prefix) + [1] * (len(complete) - len(prefix))
                    batch = collator([{"input_ids": complete, "completion_mask": mask}])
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


def make_trainer(cfg, model, processor, dataset, out, callback):
    import torch
    from trl import SFTConfig, SFTTrainer

    class FiniteTrainer(SFTTrainer):
        def compute_loss(self, *args, **kwargs):
            result = super().compute_loss(*args, **kwargs)
            loss = result[0] if isinstance(result, tuple) else result
            if not bool(torch.isfinite(loss.detach()).all()):
                raise RuntimeError("Nonfinite training loss; attempt stopped")
            callback.memory()
            return result

    args = SFTConfig(output_dir=str(out), per_device_train_batch_size=1, gradient_accumulation_steps=16,
                     max_steps=cfg["max_steps"], learning_rate=cfg["learning_rate"], warmup_ratio=0.05,
                     lr_scheduler_type="cosine", weight_decay=0.01, optim="adamw_torch", max_grad_norm=0.3,
                     fp16=True, bf16=False, tf32=False, gradient_checkpointing=True,
                     gradient_checkpointing_kwargs={"use_reentrant": False}, packing=False,
                     max_length=cfg["max_tokens"] if cfg["task"] == "router" else None,
                     assistant_only_loss=cfg["assistant_only_loss"], completion_only_loss=cfg["completion_only_loss"],
                     eval_strategy="no", save_strategy="steps", save_steps=cfg["checkpoint_steps"],
                     save_total_limit=cfg["checkpoint_limit"], save_safetensors=True,
                     save_only_model=False, logging_steps=1, seed=49, data_seed=49,
                     report_to=[], push_to_hub=False, dataloader_num_workers=0, remove_unused_columns=False)
    trainer = FiniteTrainer(model=model, args=args, processing_class=processor, train_dataset=dataset, callbacks=[callback])
    return trainer


def safety_callback(cfg, started, elapsed_before, binding, smoke, expected_resume_step=0):
    import torch
    from transformers import TrainerCallback

    class Safety(TrainerCallback):
        def __init__(self):
            self.last_save = time.monotonic()
            self.gradient_checks = 0
            self.maximum_reserved = 0
            self.resume_step_verified = False

        def memory(self):
            free, total = torch.cuda.mem_get_info(0)
            reserved = torch.cuda.max_memory_reserved(0)
            self.maximum_reserved = max(self.maximum_reserved, reserved)
            if free < cfg["free_vram_bytes_min"] or reserved > min(cfg["reserved_vram_bytes_max"], total - cfg["free_vram_bytes_min"]):
                raise RuntimeError("Actual per-device memory leaves insufficient safe headroom")

        def on_train_begin(self, args, state, control, **kwargs):
            if state.global_step != expected_resume_step:
                raise RuntimeError("Trainer did not restore the checkpoint optimizer-step position")
            self.resume_step_verified = True
            self.memory()

        def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
            gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            if not gradients or any(not bool(torch.isfinite(g.detach()).all()) for g in gradients):
                raise RuntimeError("Nonfinite or absent adapter gradients; attempt stopped")
            if not any(bool((g.detach() != 0).any()) for g in gradients):
                raise RuntimeError("All adapter gradients are zero")
            if any(p.grad is not None for n, p in model.named_parameters() if not p.requires_grad and ("visual" in n or "merger" in n)):
                raise RuntimeError("Frozen visual encoder/projector unexpectedly received gradients")
            self.gradient_checks += 1
            self.memory()

        def on_step_end(self, args, state, control, **kwargs):
            elapsed = elapsed_before + time.monotonic() - started
            due = time.monotonic() - self.last_save >= cfg["checkpoint_seconds"]
            if state.global_step == 1 or state.global_step >= cfg["max_steps"] or due:
                control.should_save = True
            if smoke or elapsed >= cfg["soft_training_seconds"]:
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
        lock = environment.verify_environment(args.environment_lock)
        rows, admission = admit_data(args.task, args.data_root, args.manifest)
        base = environment.verify_model(args.task, args.model_root)
        cpu_proof = verify_cpu_admission(args.admission_receipt, cpu_admission_binding(args, cfg, admission, base, lock), len(rows))
        devices = allocated_devices()
        binding = identity({"config": cfg, "data": admission, "base": base,
                            "environment": lock, "cpu_admission_sha256": environment.digest(args.admission_receipt),
                            "driver_sha256": environment.digest(__file__),
                            "environment_helper_sha256": environment.digest(environment.__file__)})
        resume_id = read_json(args.out / "training-receipt.json").get("attempt_id") if args.resume else None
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
        dataset = project_dataset(args.task, rows, args.data_root)
        model, processor, parameters = load_training_model(cfg, args.model_root, checkpoint)
        expected_step = prior_checkpoint["global_step"] if prior_checkpoint else 0
        callback = safety_callback(cfg, started, elapsed_before, binding, smoke=checkpoint is None, expected_resume_step=expected_step)
        trainer = make_trainer(cfg, model, processor, dataset, args.out / "checkpoints", callback)
        report["parameter_admission"] = parameters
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
        trainer = make_trainer(cfg, model, processor, dataset, args.out / "checkpoints", callback)
        after = output_probe(model, processor, trainer)
        if not torch.allclose(torch.tensor(before), torch.tensor(after), rtol=1e-4, atol=1e-4):
            raise RuntimeError("Same-runtime adapter save/reload output parity failed")
        report["adapter_save_reload_parity"] = True
        if not args.smoke_only:
            if elapsed_before + time.monotonic() - started >= cfg["soft_training_seconds"]:
                raise BudgetExpired("Training deadline reached during setup/smoke; checkpoint retained")
            report["training_started"] = True
            trainer.train(resume_from_checkpoint=str(completed))
            if trainer.state.global_step <= checkpoint_info["global_step"]:
                raise RuntimeError("No optimizer step completed after full-state checkpoint resume")
            completed = get_last_checkpoint(str(args.out / "checkpoints"))
            checkpoint_info = checkpoint_binding(completed, binding)
            if not callback.resume_step_verified:
                raise RuntimeError("Full optimizer-state resume was not exercised")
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
                         "claim": "Executable synthetic floorplan adaptation; real-plan accuracy unmeasured"})
        if sum(p.stat().st_size for p in args.out.rglob("*") if p.is_file()) > 5 * 1024**3:
            raise RuntimeError("Training artifacts exceed the five-GiB output cap")
        report.update(status="smoke_complete" if args.smoke_only else "completed", global_step=checkpoint_info["global_step"],
                      last_checkpoint=str(completed), final_checkpoint=checkpoint_info,
                      optimizer_state_resume_exercised=not args.smoke_only,
                      finite_gradient_checks_after_resume=callback.gradient_checks,
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(0),
                      adapter_export_sha256=identity(files))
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
