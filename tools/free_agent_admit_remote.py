"""Standalone private CPU orchestration of both tokenizer/processor admissions.

Mount the prepared data/wheel kernel and pinned HF model kernel. Never discover
GCS caches, load model weights, reserve accelerator time, or execute training.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

from tools import free_agent_environment as environment
from tools.free_agent_gpu import mounted
from tools.free_agent_remote import ROOT, command, digest, dump, python311, remote_guard as guard


def verify_wheelhouse(root):
    root = Path(root)
    resolution = environment.read_resolution(root / "environment-lock.json")
    receipt = json.loads((root / "wheelcache-receipt.json").read_text(encoding="utf-8"))
    if receipt.get("schema") != "planproof-training-wheelcache-v1" or receipt.get("status") != "complete_verified_not_installed":
        raise ValueError("Complete verified wheel cache is required")
    if receipt.get("environment_lock_sha256") != digest(root / "environment-lock.json") or receipt.get("requirements_sha256") != resolution["requirements_sha256"]:
        raise ValueError("Wheel cache belongs to another dependency resolution")
    if set(receipt.get("wheels", {})) != set(resolution["packages"]):
        raise ValueError("Wheel cache does not cover every resolved dependency")
    total = 0
    for name, package in resolution["packages"].items():
        wheel = receipt["wheels"][name]
        if any(wheel.get(key) != package[key] for key in ("version", "sha256", "url")):
            raise ValueError("Wheel package identity differs from frozen resolution")
        if wheel.get("path") != "wheelhouse/" + environment.wheel_origin(package["url"]):
            raise ValueError("Unexpected wheel cache filename")
        path = environment.safe_file(root, wheel["path"])
        if digest(path) != package["sha256"] or path.stat().st_size != wheel["bytes"]:
            raise ValueError("Mounted wheel bytes differ from verified cache")
        total += wheel["bytes"]
    if total != receipt.get("total_bytes") or not 0 < total <= min(receipt.get("max_bytes", 0), 8 * 1024**3):
        raise ValueError("Wheel cache byte accounting exceeds its limit")
    return {"wheel_count": len(receipt["wheels"]), "total_bytes": total,
            "receipt_sha256": digest(root / "wheelcache-receipt.json"),
            "environment_lock_sha256": digest(root / "environment-lock.json")}


def tensor_fixture(out):
    """Actual CPU tensors exercise the production mask function, without models."""
    guard()
    if Path("/kaggle/working").resolve() not in Path(out).resolve().parents:
        raise ValueError("Tensor fixture output must remain in private Kaggle working storage")
    import torch
    from tools.free_agent_train import config, cpu_compatibility_fixture, validate_loss_batch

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
    mask = torch.tensor([[0, 0, 0, 1, 1, 0]])
    valid = validate_loss_batch(batch, mask, Tokenizer(), config("vision"))
    rejected = []
    for name, position, replacement, expected_mask in (
        ("prompt", 0, 10, mask), ("image", 1, 77, torch.tensor([[0, 1, 0, 1, 1, 0]])),
        ("end_turn", 4, -100, torch.tensor([[0, 0, 0, 1, 0, 0]])),
    ):
        broken = {key: value.clone() for key, value in batch.items()}
        broken["labels"][0, position] = replacement
        try:
            validate_loss_batch(broken, expected_mask, Tokenizer(), config("vision"))
        except ValueError:
            rejected.append(name)
        else:
            raise RuntimeError(f"Production loss mask accepted invalid {name} fixture")
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU fixture unexpectedly initialized CUDA")
    receipt = {"schema": "planproof-training-tensor-fixture-v1", "status": "passed", "valid": valid,
               "rejected": rejected, "models_loaded": False, "cuda_initialized": False, "synthetic_fixture": True,
               "real_package_compatibility": cpu_compatibility_fixture()}
    dump(out, receipt)
    return receipt


def admission_arguments(python, task, data, model, wheels, out):
    return [python, ROOT / "tools/free_agent_train.py", "--task", task, "--data-root", data,
            "--manifest", data / "manifest.json", "--model-root", model,
            "--environment-lock", wheels / "environment-lock.json", "--out", out, "--admit-only"]


def private_output(out):
    out = Path(out)
    if Path("/kaggle/working").resolve() not in out.resolve().parents:
        raise ValueError("Admission output must remain in private Kaggle working storage")
    out.mkdir(parents=True, exist_ok=False)
    return out


def admit_both(out):
    guard()
    out = private_output(out)
    started = time.monotonic()
    receipt = {"schema": "planproof-training-admission-job-v1", "stage": "cpu-admit-both", "status": "preparing",
               "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "steps": {}, "tasks": {},
               "paid_spend_eur": 0, "gpu_requested": False, "gpu_attempt_reserved": False,
               "models_loaded": False, "training_performed": False, "qualified": False,
               "source_sha256": digest(__file__)}
    def timeout(limit):
        remaining = int(1740 - (time.monotonic() - started))
        if remaining < 1:
            raise TimeoutError("Private CPU admission job reached its thirty-minute envelope")
        return min(limit, remaining)
    try:
        data = mounted("free-agent-results/owned-data")
        wheels = mounted("free-agent-results/training-wheels")
        models = {task: mounted(f"free-agent-models/{task}") for task in ("router", "vision")}
        receipt["inputs"] = {"data_manifest_sha256": digest(data / "manifest.json"),
                             "models": {task: digest(root / "model-receipt.json") for task, root in models.items()},
                             "wheels": verify_wheelhouse(wheels)}
        python = python311(out)
        env = os.environ.copy()
        env.update(PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES="", PIP_NO_INDEX="1", PIP_DISABLE_PIP_VERSION_CHECK="1",
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
        receipt["steps"]["ensurepip"] = command([python, "-m", "ensurepip"], out / "ensurepip.log", env=env, timeout=timeout(90))
        receipt["steps"]["offline_install"] = command(
            [python, "-m", "pip", "install", "--no-index", "--find-links", wheels / "wheelhouse", "--require-hashes",
             "-r", wheels / "requirements.lock"], out / "offline-install.log", env=env, timeout=timeout(600))
        receipt["steps"]["environment_verify"] = command(
            [python, ROOT / "tools/free_agent_environment.py", "verify", "--environment-lock", wheels / "environment-lock.json"],
            out / "environment-verify.log", env=env, timeout=timeout(120))
        receipt["steps"]["tensor_fixture"] = command(
            [python, ROOT / "tools/free_agent_admit_remote.py", "--tensor-fixture", "--out", out / "tensor-fixture.json"],
            out / "tensor-fixture.log", env=env, timeout=timeout(90))
        for task, model in models.items():
            row = {"status": "not_started"}
            destination = out / "admits" / task
            try:
                row["command"] = command(admission_arguments(python, task, data, model, wheels, destination),
                                         out / f"admit-{task}.log", env=env, timeout=timeout(600))
            except Exception as exc:
                row.update(command_error_type=type(exc).__name__, command_error=str(exc))
            proof = destination / "cpu-admission.json"
            if proof.is_file():
                result = json.loads(proof.read_text(encoding="utf-8"))
                row.update(status=result["status"], examples_scanned=result["examples_scanned"],
                           token_distribution=result.get("token_distribution"), failure_count=len(result.get("failures", [])),
                           proof_sha256=digest(proof), proof_path=f"admits/{task}/cpu-admission.json")
                if "command_error_type" in row and row["status"] == "admitted_cpu_only":
                    row.update(status="failed_command_after_admission", proof_status=result["status"])
            else:
                row["status"] = "failed_no_admission_receipt"
            receipt["tasks"][task] = row
            dump(out / "receipt.json", receipt)
        statuses = [row["status"] for row in receipt["tasks"].values()]
        if statuses == ["admitted_cpu_only", "admitted_cpu_only"]:
            receipt["status"] = "admitted_both_cpu_only"
        elif all(status in ("admitted_cpu_only", "rejected_cpu_only") for status in statuses):
            receipt["status"] = "rejected_cpu_only"
        else:
            receipt["status"] = "failed_cpu_only"
        return receipt
    except BaseException as exc:
        receipt.update(status="failed_cpu_only", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        receipt.update(finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), elapsed_wall_seconds=time.monotonic() - started)
        dump(out / "receipt.json", receipt)
        print(json.dumps({"stage": receipt["stage"], "status": receipt["status"], "models_loaded": False}), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tensor-fixture", action="store_true")
    args = parser.parse_args(argv)
    if args.tensor_fixture:
        tensor_fixture(args.out)
    else:
        receipt = admit_both(args.out)
        if receipt["status"] != "admitted_both_cpu_only":
            raise SystemExit(2 if receipt["status"] == "rejected_cpu_only" else 1)


if __name__ == "__main__":
    main()
