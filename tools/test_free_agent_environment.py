"""Remote CPU engineering fixtures; never actual model weights or training."""
from copy import deepcopy
import hashlib
import io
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


def resolution_fixture(tmp_path):
    report = package_report()
    env.dump(tmp_path / "pip-resolution.json", report)
    packages = env.resolved_packages(report)
    lock = tmp_path / "requirements.lock"
    lock.write_text("\n".join(f"{name}=={row['version']} --hash=sha256:{row['sha256']}" for name, row in sorted(packages.items())) + "\n", encoding="utf-8")
    receipt = {"schema": "planproof-training-environment-v1", "packages": packages, "paid_spend_eur": 0,
               "report_sha256": env.digest(tmp_path / "pip-resolution.json"), "requirements_sha256": env.digest(lock)}
    path = tmp_path / "environment-lock.json"
    env.dump(path, receipt)
    return path, receipt


def test_cache_requires_original_resolution_and_exact_hash_lock(tmp_path):
    path, receipt = resolution_fixture(tmp_path)
    assert env.read_resolution(path) == receipt
    (tmp_path / "requirements.lock").write_text("torch\n")
    with pytest.raises(ValueError, match="identity changed"):
        env.read_resolution(path)


def test_cache_rejects_self_consistently_rewritten_lock_not_matching_packages(tmp_path):
    path, receipt = resolution_fixture(tmp_path)
    lock = tmp_path / "requirements.lock"
    lock.write_text("torch\n")
    receipt["requirements_sha256"] = env.digest(lock)
    env.dump(path, receipt)
    with pytest.raises(ValueError, match="exactly describe"):
        env.read_resolution(path)


class WheelResponse(io.BytesIO):
    def __init__(self, content, url="https://files.pythonhosted.org/packages/fixture.whl", declared=None):
        super().__init__(content)
        self.url = url
        self.headers = {} if declared is None else {"Content-Length": str(declared)}

    def geturl(self):
        return self.url


class FixtureOpener:
    def __init__(self, content, **kwargs):
        self.content = content
        self.kwargs = kwargs

    def open(self, url, timeout):
        assert timeout == 90
        return WheelResponse(self.content, **self.kwargs)


def test_wheel_cache_verifies_exact_stream_before_exposing_pip_filename(tmp_path):
    content = b"Synthetic wheel transport fixture; not an installable wheel"
    path = tmp_path / "fixture.whl"
    result = env.download_wheel("https://files.pythonhosted.org/packages/fixture.whl", path,
                                hashlib.sha256(content).hexdigest(), len(content), FixtureOpener(content))
    assert result == len(content) and path.read_bytes() == content
    assert not path.with_name(path.name + ".partial").exists()
    with pytest.raises(ValueError, match="overwrite"):
        env.download_wheel("https://files.pythonhosted.org/packages/fixture.whl", path,
                           hashlib.sha256(content).hexdigest(), len(content), FixtureOpener(content))


@pytest.mark.parametrize("kind", ["hash", "stream_budget", "declared_budget", "redirect_origin"])
def test_unverified_or_oversize_wheel_never_becomes_installable(tmp_path, kind):
    content = b"engineering fixture bytes"
    sha = hashlib.sha256(content).hexdigest()
    limit = len(content)
    options = {}
    if kind == "hash":
        sha = "f" * 64
    elif kind == "stream_budget":
        limit -= 1
    elif kind == "declared_budget":
        options["declared"] = len(content) + 1
    else:
        options["url"] = "https://unapproved.invalid/fixture.whl"
    path = tmp_path / "fixture.whl"
    with pytest.raises(ValueError):
        env.download_wheel("https://files.pythonhosted.org/packages/fixture.whl", path, sha, limit, FixtureOpener(content, **options))
    assert not path.exists() and not path.with_name(path.name + ".partial").exists()


def test_cuda_wheel_encoded_plus_is_preserved_and_encoded_path_escape_rejected():
    assert env.wheel_origin("https://download.pytorch.org/whl/cu126/torch-2.8.0%2Bcu126-cp311-cp311-linux_x86_64.whl") == "torch-2.8.0+cu126-cp311-cp311-linux_x86_64.whl"
    with pytest.raises(ValueError, match="safe resolved wheel"):
        env.wheel_origin("https://files.pythonhosted.org/packages/%2e%2e%2fevil.whl")
    with pytest.raises(ValueError, match="unapproved"):
        env.WheelRedirects().redirect_request(None, None, 302, "redirect", {}, "https://unknown.invalid/fixture.whl")


def test_official_nvidia_cuda_dependency_origin_requires_matching_package_metadata():
    report = package_report()
    row = {"metadata": {"name": "nvidia-cublas-cu12", "version": "12.6.4.1"},
           "download_info": {"url": "https://pypi.nvidia.com/nvidia-cublas-cu12/nvidia_cublas_cu12-12.6.4.1-py3-none-manylinux2014_x86_64.whl",
                             "archive_info": {"hashes": {"sha256": "a" * 64}}}}
    report["install"].append(row)
    assert env.resolved_packages(report)["nvidia-cublas-cu12"]["version"] == "12.6.4.1"
    row["metadata"]["name"] = "unrelated-evil"
    with pytest.raises(ValueError, match="package metadata"):
        env.resolved_packages(report)


@pytest.mark.parametrize("filename", ["evil-1.0-py3-none-any.whl", "nvidia_evil_cu12-1.0-py3-none-any.whl",
                                      "nvidia_cublas_cu13-1.0-py3-none-any.whl"])
def test_official_nvidia_host_does_not_allow_unrelated_wheel_names(filename):
    with pytest.raises(ValueError, match="CUDA12 dependency"):
        env.wheel_origin("https://pypi.nvidia.com/" + filename)


def hashless_mirror_fixture():
    report = package_report()
    filename = "jinja2-3.1.6-py3-none-any.whl"
    mirror = {"metadata": {"name": "Jinja2", "version": "3.1.6"},
              "download_info": {"url": "https://download.pytorch.org/whl/" + filename, "archive_info": {}}}
    report["install"].append(mirror)
    release = {"info": {"name": "Jinja2", "version": "3.1.6"}, "urls": [
        {"filename": filename, "packagetype": "bdist_wheel", "yanked": False,
         "url": "https://files.pythonhosted.org/packages/publisher/" + filename, "digests": {"sha256": "b" * 64}}]}
    return report, release


def test_hashless_trusted_mirror_is_replaced_by_exact_official_pypi_wheel():
    report, release = hashless_mirror_fixture()
    calls = []
    def metadata(name, version):
        calls.append((name, version))
        return release
    with pytest.raises(ValueError, match="no SHA256"):
        env.resolved_packages(report)
    enriched = env.enrich_resolution(report, metadata)
    packages = env.resolved_packages(enriched)
    assert calls == [("jinja2", "3.1.6")]
    assert packages["jinja2"]["sha256"] == "b" * 64
    assert packages["jinja2"]["url"].startswith("https://files.pythonhosted.org/")
    change = enriched["planproof_hash_enrichment"]["changes"][0]
    assert change["original_mirror_url"].startswith("https://download.pytorch.org/")
    assert change["publisher_metadata_url"] == "https://pypi.org/pypi/jinja2/3.1.6/json"
    assert report["install"][-1]["download_info"]["archive_info"] == {}


@pytest.mark.parametrize("kind", ["filename", "digest", "version", "name", "publisher_url", "duplicate", "yanked"])
def test_hash_enrichment_rejects_mismatched_or_unverifiable_publisher_files(kind):
    report, release = hashless_mirror_fixture()
    if kind == "filename":
        release["urls"][0]["filename"] = "different-3.1.6-py3-none-any.whl"
    elif kind == "digest":
        release["urls"][0]["digests"] = {}
    elif kind in ("version", "name"):
        release["info"][kind] = "mismatch"
    elif kind == "publisher_url":
        release["urls"][0]["url"] = "https://untrusted.invalid/jinja2-3.1.6-py3-none-any.whl"
    elif kind == "duplicate":
        release["urls"].append(deepcopy(release["urls"][0]))
    else:
        release["urls"][0]["yanked"] = True
    with pytest.raises(ValueError):
        env.enrich_resolution(report, lambda name, version: release)


def test_enrichment_never_queries_metadata_for_untrusted_mirrors_or_complete_rows():
    def forbidden(*args):
        raise AssertionError("No metadata request authorized")
    complete = package_report()
    assert env.enrich_resolution(complete, forbidden) == complete
    report, _ = hashless_mirror_fixture()
    report["install"][-1]["download_info"]["url"] = "https://untrusted.invalid/jinja2-3.1.6-py3-none-any.whl"
    with pytest.raises(ValueError, match="unapproved"):
        env.enrich_resolution(report, forbidden)
