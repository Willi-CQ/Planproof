"""Private remote preparation for the HF training environment and pinned bases.

No imports install or load models. CLI actions require a private Kaggle worker;
the resolver runs on CPU and produces a real hash-locked pip resolution report.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import subprocess
import sys
import time
from urllib.parse import quote, unquote, urlparse
from urllib.request import HTTPRedirectHandler, build_opener


PINS = {
    "torch": "2.8.0+cu126", "torchvision": "0.23.0+cu126",
    "transformers": "5.18.0", "trl": "1.15.0", "peft": "0.21.3",
    "accelerate": "1.16.0", "bitsandbytes": "0.50.2", "datasets": "4.8.0",
    "safetensors": "0.8.0", "huggingface-hub": "1.31.0", "Pillow": "12.0.0", "jsonschema": "4.25.1",
}
MODELS = {
    "router": {"model_id": "Qwen/Qwen3-1.7B", "revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
               "model_type": "qwen3", "max_weight_bytes": 5_000_000_000},
    "vision": {"model_id": "Qwen/Qwen3.5-4B", "revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
               "model_type": "qwen3_5", "max_weight_bytes": 10_000_000_000},
}
CU_INDEX = "https://download.pytorch.org/whl/cu126"
WHEEL_HOSTS = {"files.pythonhosted.org", "download.pytorch.org", "download-r2.pytorch.org", "pypi.nvidia.com"}
# Official NVIDIA Python package repository; restrict admission to the CUDA12
# components actually required by the pinned PyTorch2.8 resolution.
NVIDIA_CUDA_PACKAGES = {f"nvidia-{name}-cu12" for name in (
    "cublas", "cuda-runtime", "cuda-cupti", "cuda-nvrtc", "cudnn", "cufft", "cufile", "curand",
    "cusolver", "cusparse", "cusparselt", "nccl", "nvjitlink", "nvtx",
)}


def remote_guard():
    if platform.system() != "Linux" or not all(Path(p).is_dir() for p in ("/kaggle/input", "/kaggle/working")):
        raise RuntimeError("Private Kaggle worker required; no laptop execution")
    if os.environ.get("PLANPROOF_FREE_TRAINING_PRIVATE") != "1":
        raise RuntimeError("Private zero-spend worker attestation required")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def safe_file(root, relative):
    name = PurePosixPath(str(relative))
    if name.is_absolute() or not name.parts or any(p in ("..", ".") for p in name.parts) or "\\" in str(relative) or ":" in str(relative):
        raise ValueError("Only safe relative file paths are allowed")
    root = Path(root).resolve()
    path = (root / str(name)).resolve()
    if root not in path.parents or not path.is_file():
        raise ValueError("Source file missing or escaping its private root")
    return path


def canonical_name(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def wheel_origin(url):
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in WHEEL_HOSTS or parsed.username or parsed.password:
        raise ValueError("Resolver selected an unapproved wheel origin")
    name = unquote(parsed.path.rsplit("/", 1)[-1])
    if not name.endswith(".whl") or any(char in name for char in ("/", "\\", ":")) or name.startswith("."):
        raise ValueError("Only safe resolved wheel filenames are allowed; no source build")
    if parsed.hostname == "pypi.nvidia.com" and canonical_name(name.split("-", 1)[0]) not in NVIDIA_CUDA_PACKAGES:
        raise ValueError("NVIDIA repository only admits the pinned PyTorch CUDA12 dependency wheel names")
    return name


def resolved_packages(report):
    packages = {}
    for row in report.get("install", []):
        info = row["download_info"]
        filename = wheel_origin(info["url"])
        sha = info.get("archive_info", {}).get("hashes", {}).get("sha256", "")
        if not re.fullmatch(r"[a-f0-9]{64}", sha):
            raise ValueError("Wheel resolution has no SHA256")
        name = canonical_name(row["metadata"]["name"])
        if urlparse(info["url"]).hostname == "pypi.nvidia.com" and name != canonical_name(filename.split("-", 1)[0]):
            raise ValueError("NVIDIA wheel filename differs from its package metadata")
        if name in packages:
            raise ValueError("Duplicate resolved package")
        packages[name] = {"version": row["metadata"]["version"], "sha256": sha, "url": info["url"]}
    for name, version in PINS.items():
        if packages.get(canonical_name(name), {}).get("version") != version:
            raise ValueError(f"Resolved package does not match required pin: {name}")
    return packages


def enrich_resolution(report, metadata_loader):
    """Pure, injected-metadata canonicalization; the strict parser stays offline.

    A trusted mirror without a digest can only become the exact publisher wheel
    from the official PyPI release. Never synthesize a digest or trust filenames
    from arbitrary hosts. At most eight release metadata requests are allowed.
    """
    report = json.loads(json.dumps(report, allow_nan=False))
    changes = []
    releases = {}
    for row in report.get("install", []):
        download = row["download_info"]
        filename = wheel_origin(download["url"])
        sha = download.get("archive_info", {}).get("hashes", {}).get("sha256")
        if sha:
            if not isinstance(sha, str) or not re.fullmatch(r"[a-f0-9]{64}", sha):
                raise ValueError("Existing resolver wheel SHA256 is malformed")
            continue
        name, version = canonical_name(row["metadata"]["name"]), row["metadata"]["version"]
        if canonical_name(filename.split("-", 1)[0]) != name:
            raise ValueError("Hashless mirror wheel distribution differs from package metadata")
        key = (name, version)
        if key not in releases:
            if len(releases) >= 8:
                raise ValueError("Hash enrichment metadata request budget exceeded")
            releases[key] = metadata_loader(name, version)
        release = releases[key]
        if canonical_name(release.get("info", {}).get("name", "")) != name or release.get("info", {}).get("version") != version:
            raise ValueError("Official PyPI release package/version differs from resolver metadata")
        matches = [item for item in release.get("urls", []) if item.get("filename") == filename
                   and item.get("packagetype") == "bdist_wheel" and item.get("yanked") is not True]
        if len(matches) != 1:
            raise ValueError("No exact unique official PyPI wheel filename matches the hashless mirror")
        publisher = matches[0]
        official_sha = publisher.get("digests", {}).get("sha256", "")
        if not isinstance(official_sha, str) or not re.fullmatch(r"[a-f0-9]{64}", official_sha):
            raise ValueError("Official PyPI wheel has no valid SHA256")
        if urlparse(publisher["url"]).hostname != "files.pythonhosted.org" or wheel_origin(publisher["url"]) != filename:
            raise ValueError("Official PyPI wheel URL/filename has an unexpected origin")
        changes.append({"package": name, "version": version, "filename": filename,
                        "original_mirror_url": download["url"], "original_archive_info": download.get("archive_info", {}),
                        "publisher_metadata_url": f"https://pypi.org/pypi/{quote(name, safe='')}/{quote(version, safe='')}/json",
                        "publisher_url": publisher["url"], "publisher_sha256": official_sha,
                        "metadata_sha256": hashlib.sha256(json.dumps(release, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()})
        row["download_info"] = {**download, "url": publisher["url"], "archive_info": {"hashes": {"sha256": official_sha}}}
    if changes:
        report["planproof_hash_enrichment"] = {"observed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                              "changes": changes, "metadata_requests": len(releases)}
    return report


class PyPIMetadataRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urlparse(newurl)
        if parsed.scheme != "https" or parsed.hostname != "pypi.org" or parsed.username or parsed.password:
            raise ValueError("Official PyPI metadata redirected outside its publisher origin")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def publisher_release(name, version):
    remote_guard()
    url = f"https://pypi.org/pypi/{quote(name, safe='')}/{quote(version, safe='')}/json"
    opener = build_opener(PyPIMetadataRedirects())
    with opener.open(url, timeout=30) as response:
        if urlparse(response.geturl()).hostname != "pypi.org":
            raise ValueError("Unexpected official PyPI metadata response origin")
        body = response.read(4 * 1024**2 + 1)
    if len(body) > 4 * 1024**2:
        raise ValueError("Official PyPI release metadata exceeds the bounded request size")
    return json.loads(body)


def resolve(out):
    remote_guard()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    requirements = out / "requirements.in"
    requirements.write_text("\n".join(f"{name}=={version}" for name, version in PINS.items()) + "\n", encoding="utf-8")
    report = out / "pip-resolution.json"
    with (out / "resolver.log").open("w", encoding="utf-8") as log:
        result = subprocess.run([sys.executable, "-m", "pip", "install", "--dry-run", "--ignore-installed",
                                 "--only-binary=:all:", "--report", str(report), "--extra-index-url", CU_INDEX,
                                 "-r", str(requirements)], stdout=log, stderr=subprocess.STDOUT, timeout=1800, check=False)
    if result.returncode:
        raise RuntimeError("Remote CPU dependency resolution failed; inspect resolver.log")
    original = out / "pip-resolution-original.json"
    shutil.copyfile(report, original)
    enriched = enrich_resolution(json.loads(report.read_text(encoding="utf-8")), publisher_release)
    dump(report, enriched)
    packages = resolved_packages(enriched)
    lock = out / "requirements.lock"
    lock.write_text("\n".join(f"{name}=={row['version']} --hash=sha256:{row['sha256']}" for name, row in sorted(packages.items())) + "\n", encoding="utf-8")
    receipt = {"schema": "planproof-training-environment-v1", "status": "resolved_not_runtime_verified",
               "python": platform.python_version(), "platform": platform.platform(), "packages": packages,
               "requirements_sha256": digest(lock), "report_sha256": digest(report), "paid_spend_eur": 0,
               "gpu_seconds": 0, "models_loaded": False, "pytorch_channel": CU_INDEX}
    receipt["original_report_sha256"] = digest(original)
    receipt["hash_enrichment"] = enriched.get("planproof_hash_enrichment", {"changes": [], "metadata_requests": 0})
    dump(out / "environment-lock.json", receipt)
    return receipt


def read_resolution(receipt_path):
    receipt_path = Path(receipt_path)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("schema") != "planproof-training-environment-v1" or receipt.get("paid_spend_eur") != 0:
        raise ValueError("Expected a zero-spend resolved environment receipt")
    report_path = receipt_path.with_name("pip-resolution.json")
    lock_path = receipt_path.with_name("requirements.lock")
    if digest(report_path) != receipt.get("report_sha256") or digest(lock_path) != receipt.get("requirements_sha256"):
        raise ValueError("Resolved report/lock identity changed")
    packages = resolved_packages(json.loads(report_path.read_text(encoding="utf-8")))
    if packages != receipt.get("packages"):
        raise ValueError("Resolved package identities differ from the receipt")
    expected = "\n".join(f"{name}=={row['version']} --hash=sha256:{row['sha256']}" for name, row in sorted(packages.items())) + "\n"
    if lock_path.read_text(encoding="utf-8") != expected:
        raise ValueError("Requirements lock does not exactly describe the resolved wheels")
    return receipt


class WheelRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        wheel_origin(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download_wheel(url, destination, expected_sha256, remaining_bytes, opener=None):
    """Bounded streaming download; unverified bytes never become a pip wheel."""
    wheel_origin(url)
    if not re.fullmatch(r"[a-f0-9]{64}", expected_sha256) or remaining_bytes <= 0:
        raise ValueError("Expected wheel SHA256 or remaining download allocation missing")
    destination = Path(destination)
    if destination.exists():
        raise ValueError("Refusing to overwrite a cached wheel")
    partial = destination.with_name(destination.name + ".partial")
    if partial.exists():
        raise ValueError("Refusing to overwrite an unfinished wheel")
    value = hashlib.sha256()
    size = 0
    opener = opener or build_opener(WheelRedirects())
    try:
        with opener.open(url, timeout=90) as response:
            wheel_origin(response.geturl())
            declared = response.headers.get("Content-Length")
            if declared is not None and int(declared) > remaining_bytes:
                raise ValueError("Wheel Content-Length exceeds remaining cache byte budget")
            with partial.open("xb") as stream:
                while block := response.read(min(1024 * 1024, remaining_bytes - size + 1)):
                    size += len(block)
                    if size > remaining_bytes:
                        raise ValueError("Wheel stream exceeded cache byte budget")
                    stream.write(block)
                    value.update(block)
        if not size or value.hexdigest() != expected_sha256:
            raise ValueError("Downloaded wheel SHA256 differs from the frozen resolution")
        partial.replace(destination)
        return size
    except BaseException:
        # Only this exact newly created sibling is removed; prior verified wheels
        # and all other directories survive a failed/interrupted cache job.
        partial.unlink(missing_ok=True)
        raise


def cache_wheels(receipt_path, out, max_bytes=8 * 1024**3):
    remote_guard()
    if not 1 <= max_bytes <= 8 * 1024**3:
        raise ValueError("Wheel cache cap must stay within eight GiB")
    receipt = read_resolution(receipt_path)
    out = Path(out)
    working = Path("/kaggle/working").resolve()
    if working not in out.resolve().parents:
        raise ValueError("Wheel cache output must stay in private Kaggle working storage")
    out.mkdir(parents=True, exist_ok=False)
    wheelhouse = out / "wheelhouse"
    wheelhouse.mkdir()
    if shutil.disk_usage(out).free < max_bytes + 1024**3:
        raise ValueError("Insufficient disk for bounded wheel cache plus scratch margin")
    result = {"schema": "planproof-training-wheelcache-v1", "status": "downloading",
              "environment_lock_sha256": digest(receipt_path), "requirements_sha256": receipt["requirements_sha256"],
              "max_bytes": max_bytes, "total_bytes": 0, "wheels": {}, "paid_spend_eur": 0,
              "gpu_seconds": 0, "models_loaded": False, "environment_installed": False,
              "install": "pip install --no-index --find-links <wheelhouse> --require-hashes -r <requirements.lock>"}
    dump(out / "wheelcache-receipt.json", result)
    try:
        filenames = set()
        for name, row in sorted(receipt["packages"].items()):
            filename = wheel_origin(row["url"])
            if filename in filenames:
                raise ValueError("Duplicate wheel filename in resolved packages")
            filenames.add(filename)
            print(json.dumps({"stage": "cache_wheel", "package": name, "version": row["version"],
                              "verified_bytes_before": result["total_bytes"]}), flush=True)
            size = download_wheel(row["url"], wheelhouse / filename, row["sha256"], max_bytes - result["total_bytes"])
            result["total_bytes"] += size
            result["wheels"][name] = {"path": f"wheelhouse/{filename}", "version": row["version"],
                                      "url": row["url"], "sha256": row["sha256"], "bytes": size}
            dump(out / "wheelcache-receipt.json", result)
        for filename in ("environment-lock.json", "requirements.lock", "pip-resolution.json"):
            shutil.copyfile(Path(receipt_path).with_name(filename), out / filename)
        result["status"] = "complete_verified_not_installed"
        return result
    except BaseException as exc:
        result.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        dump(out / "wheelcache-receipt.json", result)


def verify_environment(receipt_path):
    receipt = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
    if receipt.get("schema") != "planproof-training-environment-v1":
        raise ValueError("Expected resolved training environment receipt")
    packages = receipt.get("packages", {})
    for name, version in PINS.items():
        key = canonical_name(name)
        if packages.get(key, {}).get("version") != version:
            raise ValueError(f"Training environment pin mismatch: {name}")
    for name, row in packages.items():
        if importlib.metadata.version(name) != row["version"]:
            raise ValueError(f"Installed wheel differs from resolved lock: {name}")
    return receipt


def stage_model(task, out):
    """Root-invoked CPU packaging, with upstream LFS/blob identities verified."""
    remote_guard()
    from huggingface_hub import HfApi, snapshot_download

    pin = MODELS[task]
    out = Path(out)
    if out.exists():
        raise ValueError("Use a fresh immutable model staging directory")
    info = HfApi().model_info(pin["model_id"], revision=pin["revision"], files_metadata=True)
    if info.sha != pin["revision"] or str(info.card_data.license).lower() != "apache-2.0":
        raise ValueError("Publisher model revision/license changed")
    allowed = {"LICENSE", "NOTICE", "README.md", "config.json", "generation_config.json", "tokenizer.json",
               "tokenizer_config.json", "special_tokens_map.json", "merges.txt", "vocab.json", "chat_template.jinja",
               "preprocessor_config.json", "video_preprocessor_config.json", "processor_config.json", "model.safetensors.index.json"}
    siblings = [s for s in info.siblings if s.rfilename in allowed or s.rfilename.endswith(".safetensors")]
    weights = [s for s in siblings if s.rfilename.endswith(".safetensors")]
    if not weights or sum(s.size or 0 for s in weights) > pin["max_weight_bytes"] or any(not s.size for s in weights):
        raise ValueError("Pinned weight metadata exceeds the package size limit")
    snapshot_download(pin["model_id"], revision=pin["revision"], local_dir=str(out), allow_patterns=[s.rfilename for s in siblings])
    files = {}
    for sibling in siblings:
        path = safe_file(out, sibling.rfilename)
        sha = digest(path)
        lfs = sibling.lfs
        if lfs:
            upstream = lfs.sha256 if hasattr(lfs, "sha256") else lfs["sha256"]
            if sha != upstream:
                raise ValueError("Downloaded model LFS SHA256 differs from publisher metadata")
        else:
            content = path.read_bytes()
            blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content, usedforsecurity=False).hexdigest()
            if blob != sibling.blob_id:
                raise ValueError("Downloaded model Git blob differs from publisher metadata")
        files[sibling.rfilename] = sha
    receipt = {"schema": "planproof-hf-model-v1", "task": task, **pin, "license": "Apache-2.0", "files": files,
               "upstream_file_identities_verified": True, "training_started": False}
    dump(out / "model-receipt.json", receipt)
    return receipt


def verify_model(task, root):
    receipt = json.loads((Path(root) / "model-receipt.json").read_text(encoding="utf-8"))
    pin = MODELS[task]
    if receipt.get("schema") != "planproof-hf-model-v1" or any(receipt.get(k) != pin[k] for k in ("model_id", "revision")):
        raise ValueError("Pinned model identity mismatch")
    if receipt.get("upstream_file_identities_verified") is not True or receipt.get("license") != "Apache-2.0":
        raise ValueError("Model publisher identities/license were not verified")
    files = receipt.get("files", {})
    if not {"config.json", "LICENSE", "model.safetensors.index.json"} <= files.keys():
        raise ValueError("Model package is incomplete")
    for name, sha in files.items():
        if name.endswith((".bin", ".py", ".pt", ".pkl")) or digest(safe_file(root, name)) != sha:
            raise ValueError("Model package file hash/type mismatch")
    config = json.loads(safe_file(root, "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != pin["model_type"] or config.get("auto_map"):
        raise ValueError("Unexpected model architecture or remote model code")
    index = json.loads(safe_file(root, "model.safetensors.index.json").read_text(encoding="utf-8"))
    shards = set(index.get("weight_map", {}).values())
    if not shards or not shards <= files.keys() or any(not name.endswith(".safetensors") for name in shards):
        raise ValueError("Missing safetensors weight shard")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    resolver = sub.add_parser("resolve")
    resolver.add_argument("--out", type=Path, required=True)
    cache = sub.add_parser("cache-wheels")
    cache.add_argument("--environment-lock", type=Path, required=True)
    cache.add_argument("--out", type=Path, required=True)
    cache.add_argument("--max-bytes", type=int, default=8 * 1024**3)
    stage = sub.add_parser("stage-model")
    stage.add_argument("--task", choices=MODELS, required=True)
    stage.add_argument("--out", type=Path, required=True)
    verify = sub.add_parser("verify")
    verify.add_argument("--environment-lock", type=Path, required=True)
    args = parser.parse_args(argv)
    remote_guard()
    if args.command == "resolve":
        result = resolve(args.out)
    elif args.command == "cache-wheels":
        result = cache_wheels(args.environment_lock, args.out, args.max_bytes)
    elif args.command == "stage-model":
        result = stage_model(args.task, args.out)
    else:
        result = verify_environment(args.environment_lock)
        subprocess.run([sys.executable, "-m", "pip", "check"], check=True, timeout=300)
    print(json.dumps({"status": result.get("status", "verified"), "models_loaded": False}))


if __name__ == "__main__":
    main()
