"""Remote CPU engineering fixtures; never actual model weights or training."""
from copy import deepcopy
import json

import pytest

from tools import free_agent_environment as env


def package_report():
    return {"install": [{"metadata": {"name": name, "version": version},
                         "download_info": {"url": f"https://files.pythonhosted.org/packages/{name}.whl",
                                           "archive_info": {"hashes": {"sha256": "a" * 64}}}}
                        for name, version in env.PINS.items()]}


def test_resolution_requires_exact_cuda_and_library_pins():
    report = package_report()
    packages = env.resolved_packages(report)
    assert packages["torch"]["version"] == "2.8.0+cu126"
    assert packages["transformers"]["version"] == "5.18.0"
    report["install"][0]["metadata"]["version"] = "2.8.0"
    with pytest.raises(ValueError, match="pin"):
        env.resolved_packages(report)


@pytest.mark.parametrize("url", ["https://untrusted.invalid/evil.whl", "https://user:secret@files.pythonhosted.org/x.whl",
                                "http://files.pythonhosted.org/x.whl", "https://files.pythonhosted.org/source.tar.gz"])
def test_resolver_rejects_nonwheel_and_unknown_origins(url):
    report = package_report()
    report["install"][0]["download_info"]["url"] = url
    with pytest.raises(ValueError):
        env.resolved_packages(report)


def test_resolver_requires_every_wheel_hash_and_no_duplicates():
    report = package_report()
    del report["install"][0]["download_info"]["archive_info"]["hashes"]
    with pytest.raises(ValueError, match="SHA256"):
        env.resolved_packages(report)
    report = package_report()
    report["install"].append(deepcopy(report["install"][0]))
    with pytest.raises(ValueError, match="Duplicate"):
        env.resolved_packages(report)


def model_fixture(tmp_path):
    content = {"config.json": json.dumps({"model_type": "qwen3"}), "LICENSE": "Synthetic fixture license marker",
               "model.safetensors.index.json": json.dumps({"weight_map": {"fixture": "model-1.safetensors"}}),
               "model-1.safetensors": "NOT MODEL WEIGHTS: remote engineering fixture"}
    for name, text in content.items():
        (tmp_path / name).write_text(text)
    receipt = {"schema": "planproof-hf-model-v1", **env.MODELS["router"], "license": "Apache-2.0",
               "upstream_file_identities_verified": True, "files": {name: env.digest(tmp_path / name) for name in content}}
    env.dump(tmp_path / "model-receipt.json", receipt)
    return receipt


def test_model_verification_binds_architecture_files_and_revision(tmp_path):
    model_fixture(tmp_path)
    assert env.verify_model("router", tmp_path)["revision"] == env.MODELS["router"]["revision"]
    with pytest.raises(ValueError, match="identity"):
        env.verify_model("vision", tmp_path)
    (tmp_path / "model-1.safetensors").write_text("modified")
    with pytest.raises(ValueError, match="hash"):
        env.verify_model("router", tmp_path)


def test_model_verifier_rejects_unbound_shards_and_remote_code(tmp_path):
    receipt = model_fixture(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3", "auto_map": {"AutoModel": "remote.Code"}}))
    receipt["files"]["config.json"] = env.digest(tmp_path / "config.json")
    env.dump(tmp_path / "model-receipt.json", receipt)
    with pytest.raises(ValueError, match="remote model code"):
        env.verify_model("router", tmp_path)


@pytest.mark.parametrize("name", ["../outside", "/absolute", "C:/outside", "nested\\unsafe"])
def test_private_paths_cannot_escape(tmp_path, name):
    with pytest.raises(ValueError):
        env.safe_file(tmp_path, name)


def test_guard_never_allows_a_laptop(monkeypatch):
    monkeypatch.setattr(env.platform, "system", lambda: "Windows")
    monkeypatch.setenv("PLANPROOF_FREE_TRAINING_PRIVATE", "1")
    with pytest.raises(RuntimeError, match="no laptop"):
        env.remote_guard()


def test_installed_environment_must_match_all_resolved_packages(tmp_path, monkeypatch):
    packages = env.resolved_packages(package_report())
    path = tmp_path / "environment-lock.json"
    env.dump(path, {"schema": "planproof-training-environment-v1", "packages": packages})
    monkeypatch.setattr(env.importlib.metadata, "version", lambda name: packages[name]["version"])
    env.verify_environment(path)
    monkeypatch.setattr(env.importlib.metadata, "version", lambda name: "wrong")
    with pytest.raises(ValueError, match="Installed wheel"):
        env.verify_environment(path)
