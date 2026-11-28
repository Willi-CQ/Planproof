"""Remote-only CPU orchestration fixtures: no downloads, package install or models."""
import hashlib
import json
from pathlib import Path

import pytest

from tools import free_agent_admit_remote as admit


def wheel_fixture(tmp_path):
    root = tmp_path / "wheels"
    (root / "wheelhouse").mkdir(parents=True)
    report = {"install": []}
    wheel_rows = {}
    total = 0
    for name, version in admit.environment.PINS.items():
        content = f"NOT AN INSTALLABLE WHEEL: engineering fixture {name}".encode()
        filename = f"{name}-{version}.whl"
        (root / "wheelhouse" / filename).write_bytes(content)
        sha = hashlib.sha256(content).hexdigest()
        url = "https://files.pythonhosted.org/packages/" + filename
        report["install"].append({"metadata": {"name": name, "version": version},
                                  "download_info": {"url": url, "archive_info": {"hashes": {"sha256": sha}}}})
        wheel_rows[admit.environment.canonical_name(name)] = {"path": "wheelhouse/" + filename,
                                                            "version": version, "url": url, "sha256": sha, "bytes": len(content)}
        total += len(content)
    admit.dump(root / "pip-resolution.json", report)
    packages = admit.environment.resolved_packages(report)
    (root / "requirements.lock").write_text("\n".join(f"{name}=={row['version']} --hash=sha256:{row['sha256']}" for name, row in sorted(packages.items())) + "\n", encoding="utf-8")
    resolution = {"schema": "planproof-training-environment-v1", "packages": packages, "paid_spend_eur": 0,
                  "requirements_sha256": admit.digest(root / "requirements.lock"), "report_sha256": admit.digest(root / "pip-resolution.json")}
    admit.dump(root / "environment-lock.json", resolution)
    receipt = {"schema": "planproof-training-wheelcache-v1", "status": "complete_verified_not_installed", "wheels": wheel_rows,
               "environment_lock_sha256": admit.digest(root / "environment-lock.json"), "requirements_sha256": resolution["requirements_sha256"],
               "total_bytes": total, "max_bytes": 8 * 1024**3}
    admit.dump(root / "wheelcache-receipt.json", receipt)
    return root, receipt


def test_mounted_wheels_must_cover_and_match_entire_resolution(tmp_path):
    root, receipt = wheel_fixture(tmp_path)
    assert admit.verify_wheelhouse(root)["wheel_count"] == len(admit.environment.PINS)
    wheel = next(iter(receipt["wheels"].values()))
    (root / wheel["path"]).write_bytes(b"tampered engineering fixture")
    with pytest.raises(ValueError, match="Mounted wheel bytes"):
        admit.verify_wheelhouse(root)


def test_incomplete_or_missing_wheel_cache_is_not_installable(tmp_path):
    root, receipt = wheel_fixture(tmp_path)
    receipt["status"] = "failed"
    admit.dump(root / "wheelcache-receipt.json", receipt)
    with pytest.raises(ValueError, match="Complete verified"):
        admit.verify_wheelhouse(root)
    receipt["status"] = "complete_verified_not_installed"
    receipt["wheels"].pop(next(iter(receipt["wheels"])))
    admit.dump(root / "wheelcache-receipt.json", receipt)
    with pytest.raises(ValueError, match="every resolved"):
        admit.verify_wheelhouse(root)


def test_cpu_commands_have_no_training_or_quota_flags(tmp_path):
    args = list(map(str, admit.admission_arguments(Path("python"), "vision", tmp_path / "data", tmp_path / "model", tmp_path / "wheels", tmp_path / "out")))
    assert "--admit-only" in args and "--task" in args
    assert not {"--quota-ledger", "--smoke-only", "--resume"} & set(args)


def test_router_rejection_preserves_result_and_still_runs_vision(tmp_path, monkeypatch):
    out = tmp_path / "result"
    out.mkdir()
    inputs = {}
    for name in ("free-agent-results/owned-data", "free-agent-results/training-wheels", "free-agent-models/router", "free-agent-models/vision"):
        directory = tmp_path / name
        directory.mkdir(parents=True)
        admit.dump(directory / ("manifest.json" if name.endswith("owned-data") else "model-receipt.json"), {"synthetic_orchestration_fixture": True})
        inputs[name] = directory
    monkeypatch.setattr(admit, "guard", lambda: None)
    monkeypatch.setattr(admit, "private_output", lambda path: Path(path))
    monkeypatch.setattr(admit, "mounted", lambda relative: inputs[relative])
    monkeypatch.setattr(admit, "verify_wheelhouse", lambda path: {"synthetic_fixture": True})
    monkeypatch.setattr(admit, "python311", lambda path: tmp_path / "python")
    calls = []
    def command(args, log, **kwargs):
        args = list(map(str, args))
        calls.append(args)
        if "--admit-only" in args:
            task = args[args.index("--task") + 1]
            path = Path(args[args.index("--out") + 1])
            status = "rejected_cpu_only" if task == "router" else "admitted_cpu_only"
            admit.dump(path / "cpu-admission.json", {"status": status, "examples_scanned": 3000 if task == "router" else 800,
                                                    "token_distribution": {"max": 1800 if task == "router" else 800},
                                                    "failures": [{"id": "synthetic-over-cap-fixture"}] if task == "router" else []})
            if task == "router":
                raise RuntimeError("fixture process exit2")
        return {"seconds": 0, "returncode": 0}
    monkeypatch.setattr(admit, "command", command)
    receipt = admit.admit_both(out)
    assert receipt["status"] == "rejected_cpu_only"
    assert receipt["tasks"]["router"]["token_distribution"]["max"] == 1800
    assert receipt["tasks"]["vision"]["status"] == "admitted_cpu_only"
    assert receipt["models_loaded"] is False and receipt["gpu_attempt_reserved"] is False
    install = next(call for call in calls if "--require-hashes" in call)
    assert "--no-index" in install and "--find-links" in install
    assert len([call for call in calls if "--admit-only" in call]) == 2
    assert json.loads((out / "receipt.json").read_text())["status"] == "rejected_cpu_only"


def test_admission_output_cannot_escape_private_worker(tmp_path):
    with pytest.raises(ValueError, match="private Kaggle"):
        admit.private_output(tmp_path / "outside-working")


def test_rejected_job_exits_two_after_both_results_written(tmp_path, monkeypatch):
    monkeypatch.setattr(admit, "admit_both", lambda out: {"status": "rejected_cpu_only"})
    with pytest.raises(SystemExit) as error:
        admit.main(["--out", str(tmp_path)])
    assert error.value.code == 2
