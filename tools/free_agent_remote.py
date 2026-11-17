"""Private free remote execution harness; never run models/tests on the laptop."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "tools/free_agent_policy"


def remote_guard():
    if not all(Path(p).is_dir() for p in ("/kaggle/input", "/kaggle/working")):
        raise RuntimeError("Private remote Kaggle execution required; no laptop fallback")
    if os.environ.get("PLANPROOF_FREE_TRAINING_PRIVATE") != "1":
        raise RuntimeError("Private zero-spend execution attestation required")


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def command(args, log, *, timeout=900, cwd=ROOT, env=None):
    started = time.monotonic()
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"step": log.name, "event": "started"}), flush=True)
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(list(map(str, args)), cwd=cwd, env=env, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            returncode = process.wait(timeout=timeout)
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=8)
            raise
    if returncode:
        print(log.read_text(errors="replace")[-4000:], flush=True)
        raise RuntimeError(f"{log.name}: exit{returncode}")
    result = {"seconds": time.monotonic() - started, "returncode": returncode}
    print(json.dumps({"step": log.name, "event": "completed", **result}), flush=True)
    return result


def python311(out):
    """An isolated remote interpreter; the current Kaggle base is Python3.13."""
    boot = Path("/tmp/planproof-free-uv")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(boot)
    if not (boot / "uv").exists():
        command([sys.executable, "-m", "pip", "install", "--target", boot, "uv==0.9.11"], out / "uv.log")
    target = Path("/tmp/planproof-free-python")
    if not (target / "bin/python").exists():
        command([sys.executable, "-m", "uv", "venv", "--python", "3.11", target], out / "python311.log", env=env)
    return target / "bin/python"


def prepare_font(out):
    policy = json.loads((POLICY / "font-resources.json").read_text())
    resource = Path(out) / "render-font"
    resource.mkdir(exist_ok=True)
    hashes = {}
    for item in policy["files"]:
        # A pinned source asset avoids worker font/network assumptions entirely.
        source_asset = ROOT / "tools/free_agent_assets/render-font" / item["name"]
        raw = source_asset.read_bytes()
        blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False).hexdigest()
        if len(raw) != item["bytes"] or blob != item["git_blob_sha1"]:
            raise RuntimeError("Pinned public font/license identity mismatch")
        destination = resource / item["name"]
        destination.write_bytes(raw)
        hashes[item["name"]] = digest(destination)
    os.environ["PLANPROOF_FREE_FONT_PATH"] = str(resource / "DejaVuSans.ttf")
    dump(resource / "receipt.json", {"publisher": policy["publisher"], "files": hashes})
    return hashes


def cpu_prepare(out, receipt):
    python = python311(out)
    (ROOT / ".artifacts").mkdir(exist_ok=True)
    receipt["render_font"] = prepare_font(out)
    receipt["steps"]["app_dependencies"] = command(
        [python, "-m", "ensurepip"], out / "ensurepip.log")
    receipt["steps"]["dependencies"] = command(
        [python, "-m", "pip", "install", "-r", "backend/requirements-scene.txt",
         "-e", "feedback[test]", "jsonschema==4.23.0", "ruff==0.11.13"], out / "dependencies.log")
    tests = ["backend", "feedback/tests", *[str(p.relative_to(ROOT)) for p in sorted((ROOT / "tools").rglob("test_free_agent*.py"))]]
    receipt["steps"]["tests"] = command(
        [python, "-m", "pytest", *tests, "-q", "--disable-warnings", "--tb=short", "--basetemp=/tmp/planproof-free-pytest"],
        out / "tests.log", timeout=900)
    receipt["steps"]["owned_data"] = command(
        [python, "tools/free_agent_data.py", "--output", out / "owned-data", "--variants", "24",
         "--router-train", "3000", "--vision-train", "800"], out / "data.log", timeout=600)
    receipt["steps"]["dependency_lock"] = command(
        [python, "tools/free_agent_environment.py", "resolve", "--out", out / "training-environment"],
        out / "training-resolution.log", timeout=900)
    receipt["steps"]["training_wheels"] = command(
        [python, "tools/free_agent_environment.py", "cache-wheels", "--environment-lock",
         out / "training-environment/environment-lock.json", "--out", out / "training-wheels"],
        out / "training-wheels.log", timeout=900)
    receipt["training_ready"] = False
    receipt["training_gate"] = "Owned data + resolved environment only; GPU finite-gradient/memory/masking still pending"


def cpu_wheels(out, receipt):
    """Reproduce frozen owned data; failed Kaggle outputs cannot be mounted."""
    python = python311(out)
    (ROOT / ".artifacts").mkdir(exist_ok=True)
    receipt["render_font"] = prepare_font(out)
    receipt["steps"]["ensurepip"] = command([python, "-m", "ensurepip"], out / "ensurepip.log")
    receipt["steps"]["dependencies"] = command(
        [python, "-m", "pip", "install", "-r", "backend/requirements-scene.txt", "-e", "feedback[test]"],
        out / "dependencies.log")
    tests = [str(p.relative_to(ROOT)) for p in sorted((ROOT / "tools").rglob("test_free_agent*.py"))]
    receipt["steps"]["new_tool_checks"] = command(
        [python, "-m", "pytest", *tests, "-q", "--tb=short", "--basetemp=/tmp/planproof-free-pytest"],
        out / "tool-tests.log", timeout=600)
    receipt["steps"]["owned_data"] = command(
        [python, "tools/free_agent_data.py", "--output", out / "owned-data", "--variants", "24",
         "--router-train", "3000", "--vision-train", "800"], out / "data.log", timeout=600)
    receipt["owned_manifest_sha256"] = digest(out / "owned-data/manifest.json")
    receipt["prior_owned_manifest_sha256"] = "dec0a911f1a220f58943c503716d15e55ac9654ae55b6100875a114e5658d914"
    if receipt["owned_manifest_sha256"] != receipt["prior_owned_manifest_sha256"]:
        raise RuntimeError("Reproduced owned data changed; inspect before model admission")
    receipt["steps"]["dependency_lock"] = command(
        [python, "tools/free_agent_environment.py", "resolve", "--out", out / "training-environment"],
        out / "training-resolution.log", timeout=900)
    receipt["steps"]["training_wheels"] = command(
        [python, "tools/free_agent_environment.py", "cache-wheels", "--environment-lock",
         out / "training-environment/environment-lock.json", "--out", out / "training-wheels"],
        out / "training-wheels.log", timeout=900)
    receipt["training_ready"] = False


def stream_download(url, path, expected_bytes, expected_sha):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    if path.is_file() and path.stat().st_size == expected_bytes and digest(path) == expected_sha:
        return
    h = hashlib.sha256()
    total = 0
    with urllib.request.urlopen(url, timeout=120) as response, temporary.open("wb") as stream:
        while block := response.read(4 * 1024 * 1024):
            total += len(block)
            if total > expected_bytes:
                raise ValueError("Downloaded file exceeds pinned metadata size")
            h.update(block)
            stream.write(block)
    if total != expected_bytes or h.hexdigest() != expected_sha:
        raise ValueError("Downloaded weight/projector does not match publisher identity")
    temporary.replace(path)


def inference_prepare(out, receipt):
    pins = json.loads((POLICY / "runtime-pins.json").read_text())
    required = sum(f["bytes"] for m in pins["models"] for f in m["files"])
    if shutil.disk_usage(out).free < required + 4 * 1024**3:
        raise RuntimeError("Insufficient disk for pinned inference files and build scratch")
    receipt["models"] = []
    for model in pins["models"]:
        row = {"family": model["family"], "revision": model["quantized_revision"], "files": []}
        for item in model["files"]:
            destination = out / "gguf" / model["family"] / item["filename"]
            url = f"https://huggingface.co/{model['quantized_repository']}/resolve/{model['quantized_revision']}/{item['filename']}"
            stream_download(url, destination, item["bytes"], item["sha256_from_lfs_metadata"])
            row["files"].append({"name": item["filename"], "bytes": destination.stat().st_size, "sha256": digest(destination)})
        receipt["models"].append(row)
        dump(out / "receipt.json", receipt)
    source = Path("/tmp/planproof-llama-source")
    source.mkdir(exist_ok=True)
    for arguments in (["git", "init"], ["git", "remote", "add", "origin", "https://github.com/ggml-org/llama.cpp.git"],
                      ["git", "fetch", "--depth", "1", "origin", pins["runtime"]["commit"]], ["git", "checkout", "--detach", "FETCH_HEAD"]):
        command(arguments, out / ("git-" + arguments[1] + ".log"), cwd=source)
    # Preserve source for a bounded GPU build if the CPU image has no CUDA toolkit.
    archive = out / "llama-source.tar"
    command(["git", "archive", "--format=tar", "--output", archive, "HEAD"], out / "source-archive.log", cwd=source)
    receipt["runtime_source_sha256"] = digest(archive)
    nvcc = shutil.which("nvcc")
    if not nvcc:
        receipt["runtime_build"] = {"status": "deferred_to_gpu_preflight", "reason": "CPU image has no nvcc"}
        return
    receipt["runtime_build"] = build_runtime(source, out)


def build_runtime(source, out):
    build = Path("/tmp/planproof-llama-build")
    configure_args = ["cmake", "-S", source, "-B", build, "-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=75",
                      "-DGGML_CUDA_NO_VMM=ON", "-DGGML_CUDA_NCCL=OFF",
                      "-DBUILD_SHARED_LIBS=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF",
                      "-DLLAMA_BUILD_SERVER=ON", "-DCMAKE_BUILD_TYPE=Release"]
    # Runtime-only GPU images can omit the unversioned driver development link.
    driver = next((Path(p) for p in ("/usr/lib/x86_64-linux-gnu/libcuda.so.1", "/usr/local/nvidia/lib64/libcuda.so.1",
                                    "/usr/lib64/libcuda.so.1", "/usr/local/cuda/lib64/stubs/libcuda.so") if Path(p).is_file()), None)
    if driver:
        configure_args.append(f"-DCUDA_cuda_driver_LIBRARY={driver}")
    configure = command(configure_args, out / "cmake.log", timeout=120)
    compile_receipt = command(["cmake", "--build", build, "--target", "llama-server", "-j", "4"], out / "build.log", timeout=600)
    runtime = out / "llama-runtime"
    runtime.mkdir(exist_ok=True)
    shutil.copy2(build / "bin/llama-server", runtime / "llama-server")
    return {"status": "built_not_gpu_smoked", "configure": configure, "compile": compile_receipt,
            "cuda_driver_library": str(driver) if driver else None, "cuda_virtual_memory": False,
            "nccl": False, "server_sha256": digest(runtime / "llama-server")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("cpu-prepare", "cpu-wheels", "inference-prepare"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    remote_guard()
    args.out.mkdir(parents=True, exist_ok=False)
    receipt = {"stage": args.mode, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "paid_spend_eur": 0, "gpu_requested": False, "inference_performed": False,
               "training_performed": False, "steps": {}, "qualified": False}
    try:
        {"cpu-prepare": cpu_prepare, "cpu-wheels": cpu_wheels, "inference-prepare": inference_prepare}[args.mode](args.out, receipt)
        receipt["status"] = "complete"
    except Exception as exc:
        receipt["status"] = "failed"
        receipt["error_type"] = type(exc).__name__
        receipt["error"] = str(exc)[:500]
        raise
    finally:
        receipt["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        dump(args.out / "receipt.json", receipt)
        print(json.dumps({"stage": args.mode, "status": receipt["status"], "paid_spend_eur": 0}), flush=True)


if __name__ == "__main__":
    main()
