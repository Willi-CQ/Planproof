"""Predict-only native PDF area DEVELOPMENT ablation on a free private worker.

Exactly twenty area requests are frozen before either variant runs. The old40
manifest is opened only for source/group exclusion. No old predictions, answer
keys, final/validation data, detector weights, OCR or language model are opened.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import shutil
import socket
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace
import zipfile

try:
    from . import qualification_development as common
    from .qualification_extend_sources import source_groups
except ImportError:
    if not Path(__file__).with_name("qualification_development.py").is_file():
        root = Path("/kaggle/input")
        tools = [*root.glob("datasets/*/*/qualification-source/source/tools"), *root.glob("*/qualification-source/source/tools")]
        tools = [path for path in tools if (path / "qualification_development.py").is_file()]
        if tools:
            sys.path.insert(0, str(tools[0]))
        else:
            archives = [*root.glob("datasets/*/*/qualification-source.zip"), *root.glob("*/qualification-source.zip")]
            if not archives:
                raise ImportError("Committed source input with development helpers is missing")
            bootstrap = Path(tempfile.mkdtemp(prefix="native-development-bootstrap-"))
            with zipfile.ZipFile(archives[0]) as archive:
                for name in ("qualification_development.py", "qualification_extend_sources.py"):
                    (bootstrap / name).write_bytes(archive.read("source/tools/" + name))
            sys.path.insert(0, str(bootstrap))
    import qualification_development as common
    from qualification_extend_sources import source_groups


PROTOCOL = "native-area-only-20-v1"
OLD_SELECTION_SHA256 = "7eb889d1814a48c8d5e390cc33228a4ff069bc0081d7ee463cbda7edf634063c"


def canonical_group(case):
    helper = SimpleNamespace(group=lambda path: case["group_id"])
    return source_groups(case.get("drawing_id", case["source_path"]), helper)[0]


def read_old_selection(path):
    path = Path(path)
    if common.digest(path) != OLD_SELECTION_SHA256:
        raise ValueError("Old40 selection identity changed; predictions/keys are not admissible substitutes")
    body = json.loads(path.read_text(encoding="utf-8"))
    if (body.get("split") != "development" or body.get("input_track") != "single_file"
            or len(body.get("cases", [])) != 40 or body.get("keys_in_candidate_context") is not False):
        raise ValueError("Expected exact frozen key-free old40 development selection")
    if any("expected" in row or "answer" in row for row in body["cases"]):
        raise ValueError("Excluded selection contains key fields")
    return body


def select_native_cases(manifest, root, old_selection):
    if manifest.get("split") != "development" or manifest.get("input_track") != "single_file":
        raise ValueError("Only single-file development drafts are eligible")
    rows = manifest.get("cases", [])
    if any("answer" in row or "expected" in row or row.get("companions") for row in rows):
        raise ValueError("Keys or sibling inputs cannot enter this native-only selection")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate development case identities")
    excluded_groups = {row["group_id"] for row in old_selection["cases"]}
    excluded_canonical = {canonical_group(row) for row in old_selection["cases"]}
    excluded_sources = {row["source_sha256"] for row in old_selection["cases"]}
    excluded_ids = {row["id"] for row in old_selection["cases"]}
    pool = [row for row in rows if row["family"] == "measurement" and row.get("question_type") == "area"
            and Path(row["source_path"]).suffix.lower() == ".pdf"
            and row["group_id"] not in excluded_groups and canonical_group(row) not in excluded_canonical
            and row["source_sha256"] not in excluded_sources and row["id"] not in excluded_ids]
    ordered = sorted(pool, key=lambda row: (hashlib.sha256((PROTOCOL + "\n" + row["source_sha256"] + "\n" + row["question"]).encode()).hexdigest(), row["id"]))
    selected, groups, sources, identifiers = [], set(), set(), set()
    for unique in (True, False):
        for row in ordered:
            if len(selected) == 20:
                break
            if row["id"] in identifiers or (unique and (canonical_group(row) in groups or row["source_sha256"] in sources)):
                continue
            common.source_path(row, root)
            selected.append(row)
            identifiers.add(row["id"])
            groups.add(canonical_group(row))
            sources.add(row["source_sha256"])
    if len(selected) != 20:
        raise ValueError(f"Need exactly20 eligible new PDF area requests after old40 exclusions; only{len(selected)} available")
    return selected, {"protocol": PROTOCOL, "pdf_area_available_after_exclusions": len(pool),
                      "questions": 20, "canonical_groups": len(groups), "source_hashes": len(sources),
                      "excluded_old_cases": len(old_selection["cases"]), "excluded_old_groups": len(excluded_groups),
                      "excluded_old_canonical_groups": len(excluded_canonical), "excluded_old_source_hashes": len(excluded_sources),
                      "selection": "Protocol/source/question hash order before inference; distinct canonical groups/sources preferred; no key/output-based filtering"}


def configuration():
    return {"protocol": PROTOCOL, "detector_specs": [], "structural_models": False,
            "compiler_capsule": None, "ocr_capsule": None, "gemini_allowed": False,
            "nemotron_allowed": False, "original_single_pdf_only": True, "sibling_discovery": False,
            "per_case_timeout_seconds": 120, "worker_timeout_seconds": 1400}


def consumed_exclusions(old_selection, selected, source_root, old_hash, new_hash):
    rows = [*old_selection["cases"], *selected["cases"]]
    groups = {row["group_id"] for row in rows} | {canonical_group(row) for row in rows}
    decoded, failures = set(), {}
    for row in old_selection["cases"]:
        if Path(row["source_path"]).suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        try:
            from PIL import Image
            path = common.source_path(row, source_root)
            with Image.open(path) as image:
                decoded.add(hashlib.sha256(str(image.size).encode() + image.convert("RGB").tobytes()).hexdigest())
        except Exception as exc:
            failures[row["source_sha256"]] = type(exc).__name__
    return {"schema": "planproof-consumed-development-exclusions-v1", "protocol": PROTOCOL,
            "old40_selected_manifest_sha256": old_hash, "new20_selected_manifest_sha256": new_hash,
            "admitted_case_ids": sorted({row["id"] for row in rows}), "admitted_cases": len(rows),
            "group_ids": sorted(groups), "drawing_ids": sorted({row["drawing_id"] for row in rows}),
            "source_sha256": sorted({row["source_sha256"] for row in rows}), "decoded_sha256": sorted(decoded),
            "old_raster_decoded_status": "complete" if not failures else "partial_or_unavailable",
            "old_raster_decode_failures": failures, "questions_or_keys_retained": False,
            "reason": "All admissions are consumed regardless of prediction success; no final/validation data opened"}


def source_fingerprints(source):
    paths = set((Path(source) / "backend").glob("scene*.py"))
    paths.update(Path(source) / "backend" / name for name in ("app.py", "agent_pipeline.py", "question_agent.py", "requirements.txt"))
    return {str(path.relative_to(source)): common.digest(path) for path in sorted(paths) if path.is_file()}


def prove_network_denial():
    connection = socket.socket()
    try:
        connection.connect(("192.0.2.1", 80))
    except OSError as exc:
        if exc.errno != 13:
            raise RuntimeError("Inherited libc network-denial boundary did not return EACCES") from exc
    else:
        raise RuntimeError("Native-only worker network was not blocked")
    finally:
        connection.close()


def child(args):
    common.guard()
    source, state = Path(args.source).resolve(), Path(args.state).resolve()
    state.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(source / "backend"), str(source / "feedback/src")]
    from scene_offline_runtime import configure_local
    configure_local(state, [])
    os.environ.pop("PLANPROOF_SCENE_COMPILER_CAPSULE", None)
    os.environ.pop("PLANPROOF_SCENE_OCR_CAPSULE", None)
    if json.loads(os.environ["PLANPROOF_SCENE_MODEL_SPECS"]) or os.environ["PLANPROOF_SCENE_STRUCTURAL"] != "false":
        raise RuntimeError("Native-only configuration unexpectedly enables recognition models")
    prove_network_denial()
    from app import register_page, get_page
    from agent_pipeline import ask
    from question_agent import AgentRequest
    from scene_agent import stored_scene
    selected = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if selected.get("protocol") != PROTOCOL:
        raise ValueError("Native-only child requires its frozen protocol")
    cases = selected["cases"]
    config = configuration()
    def expired(*unused):
        raise TimeoutError("Native area development case exceeded120seconds")
    signal.signal(signal.SIGALRM, expired)
    with Path(args.predictions).open("x", encoding="utf-8") as stream:
        for case in cases:
            started = time.monotonic()
            row = {"case_id": case["id"], "variant": args.variant, "source_sha256": case["source_sha256"],
                   "family": case["family"], "question": case["question"], "question_type": "area",
                   "protocol": PROTOCOL, "hosted_calls": 0, "model_inference": False}
            signal.setitimer(signal.ITIMER_REAL, config["per_case_timeout_seconds"])
            try:
                path = common.source_path(case, args.source_root)
                if path.suffix.lower() != ".pdf":
                    raise ValueError("Non-PDF source entered native-only child")
                uploaded = register_page(path.read_bytes(), case.get("page_index", 0) + 1)
                _, page = get_page(uploaded.document_id)
                result = ask(uploaded.document_id, page, AgentRequest(question=case["question"], unit=case.get("unit"),
                                                                    allow_gemini=False, allow_nemotron=False))
                if any(result.get(key, 0) for key in ("gemini_calls", "nemotron_calls", "local_compiler_calls")):
                    row["hosted_calls"] = result.get("gemini_calls", 0) + result.get("nemotron_calls", 0)
                    row["model_inference"] = bool(result.get("local_compiler_calls", 0))
                    raise RuntimeError("Native-only attempt invoked a model/provider")
                _, scene = stored_scene(page)
                if scene is not None and (scene.source_sha256 != case["source_sha256"] or scene.recipe.get("models")
                                          or scene.recipe.get("structural") or scene.recipe.get("ocr", {}).get("enabled")):
                    raise ValueError("Scene source/configuration violates the native-only protocol")
                computation = result.get("computation")
                identifiers = set((computation or {}).get("object_ids", []))
                row.update(status="completed", answer=result.get("answer"), computation=computation,
                           compiler_origin=result.get("compiler_origin", "baseline_rule_or_unresolved"),
                           local_compiler_calls=result.get("local_compiler_calls", 0),
                           compiler_diagnostics=result.get("compiler_diagnostics"),
                           execution_diagnostics=result.get("execution_diagnostics"),
                           stop_reason=result.get("stop_reason"), scene=result.get("scene"),
                           scene_proof={"source_sha256": scene.source_sha256, "revision": scene.revision,
                                        "objects": [obj.model_dump() for obj in scene.objects if obj.id in identifiers],
                                        "coverage": [cover.model_dump() for cover in scene.coverage],
                                        "warnings": scene.warnings, "recipe": scene.recipe} if scene else None)
            except Exception as exc:
                row.update(status="failed", error_type=type(exc).__name__)
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
            row["seconds"] = time.monotonic() - started
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
    common.dump(Path(args.predictions).with_suffix(".network.json"), {
        "protocol": PROTOCOL, "boundary": "LD_PRELOAD libc connect/getaddrinfo/sendto denial",
        "python_denial_verified": True, "hosted_calls": 0, "configuration": config,
        "model_inference": False, "caveat": "Reviewed dynamic process boundary, not arbitrary hostile native-code isolation"})


def finish_and_close(out, cases):
    out = Path(out)
    for variant in ("baseline", "candidate"):
        path = out / (variant + "-predictions.jsonl")
        rows = common.finish_attempts(path, cases, variant)
        by_case = {case["id"]: case for case in cases}
        for row in rows:
            case = by_case[row["case_id"]]
            if (row.get("status") not in {"completed", "failed"} or row.get("source_sha256") != case["source_sha256"]
                    or row.get("hosted_calls") != 0 or row.get("model_inference", False) is not False):
                raise ValueError("Cannot close nonterminal or source-swapped native area attempts")
            row.setdefault("question", case["question"])
            row.setdefault("question_type", "area")
            row.setdefault("protocol", PROTOCOL)
            row.setdefault("model_inference", False)
        path.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows), encoding="utf-8")
    return common.close_predictions(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--development-manifest", type=Path)
    parser.add_argument("--old-selection", type=Path)
    for name in ("variant", "source", "state", "manifest", "source-root", "predictions"):
        parser.add_argument("--" + name)
    args = parser.parse_args(argv)
    common.guard()
    if args.child:
        child(args)
        return 0
    out = Path("/kaggle/working/development-results")
    out.mkdir(exist_ok=False)
    receipt = {"schema": "planproof-qualification-development-v1", "protocol": PROTOCOL,
               "started_at": datetime.now(timezone.utc).isoformat(), "qualified": False,
               "training": False, "hosted_calls": 0, "new_paid_eur": 0, "model_inference": False,
               "final_inference_performed": False, "final_manifest_opened": False,
               "publisher_keys_opened": False, "predict_only": True, "stages": {}, "predictions_closed": False}
    try:
        helper = common.helpers()
        helper.clean_credentials()
        old_paths = [args.old_selection] if args.old_selection else common.mounted("development-results/selected-manifest.json", "notebooks")
        matches = [path for path in old_paths if path.is_file() and common.digest(path) == OLD_SELECTION_SHA256]
        if len(matches) != 1:
            raise ValueError("Exactly one attached old40 selected manifest must match the pinned identity")
        old_selection = read_old_selection(matches[0])
        drafts = [args.development_manifest] if args.development_manifest else common.mounted("qualification-results/development-draft.json", "notebooks")
        if len(drafts) != 1:
            raise ValueError("Attach one source-only development data output or explicitly select its manifest")
        packet = drafts[0]
        manifest = json.loads(packet.read_text(encoding="utf-8"))
        cases, selection = select_native_cases(manifest, packet.parent, old_selection)
        selected = {"schema": "planproof-development-selection-v1", "protocol": PROTOCOL,
                    "split": "development", "input_track": "single_file", "cases": cases,
                    "selection": selection, "qualified": False, "keys_in_candidate_context": False}
        common.dump(out / "selected-manifest.json", selected)
        common.dump(out / "native-configuration.json", configuration())
        common.dump(out / "consumed-development-exclusions.json", consumed_exclusions(
            old_selection, selected, packet.parent, common.digest(matches[0]), common.digest(out / "selected-manifest.json")))
        receipt.update(development_manifest_sha256=common.digest(packet),
                       selected_manifest_sha256=common.digest(out / "selected-manifest.json"),
                       old40_selected_manifest_sha256=common.digest(matches[0]),
                       configuration_sha256=common.digest(out / "native-configuration.json"), selection=selection)
        with tempfile.TemporaryDirectory(prefix="native-area-development-") as temporary:
            scratch = Path(temporary)
            candidate = Path(shutil.move(str(helper.source_tree()), str(scratch / "candidate")))
            baseline = common.baseline_source(scratch / "baseline")
            receipt["source_fingerprints"] = {"baseline_2555676": source_fingerprints(baseline), "candidate": source_fingerprints(candidate)}
            receipt["stages"]["dependencies"] = helper.command([sys.executable, "-m", "pip", "install", "-r", str(candidate / "backend/requirements.txt")],
                                                                  scratch, out / "dependencies.log", 300)
            library = common.block_library(scratch, helper, out)
            receipt["network_boundary_sha256"] = common.digest(library)
            receipt["runtime_versions"] = {name: importlib.metadata.version(name) for name in ("PyMuPDF", "Pillow", "shapely", "fastapi")}
            for variant, source in (("baseline", baseline), ("candidate", candidate)):
                predictions = out / (variant + "-predictions.jsonl")
                env = {**os.environ, "LD_PRELOAD": str(library), "CUDA_VISIBLE_DEVICES": "", "PYTHONHASHSEED": "0",
                       "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "NUMEXPR_NUM_THREADS": "2"}
                command = [sys.executable, str(candidate / "tools/qualification_native_development.py"), "--child", "--variant", variant,
                           "--source", str(source), "--state", str(scratch / (variant + "-state")),
                           "--manifest", str(out / "selected-manifest.json"), "--source-root", str(packet.parent),
                           "--predictions", str(predictions)]
                started = time.monotonic()
                code = common.run_child(command, env, out / (variant + "-worker.log"), configuration()["worker_timeout_seconds"])
                receipt["stages"][variant] = {"returncode": code, "seconds": time.monotonic() - started,
                                              "worker_timeout_seconds": configuration()["worker_timeout_seconds"]}
            closure = finish_and_close(out, cases)
            receipt.update(predictions_closed=True, prediction_sha256=closure["prediction_sha256"],
                           prediction_closure_sha256=common.digest(out / "predictions-closed.json"),
                           grading="pending_separate_reference_only_evaluator")
        receipt["status"] = "completed_predictions_only"
        receipt["timing_limit"] = "Separate native-only processes/states; baseline-first OS cache/order confounded. No speedup claim."
    except Exception as exc:
        receipt.update(status="failed", error_type=type(exc).__name__, error=str(exc)[:400])
        (out / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
    receipt["finished_at"] = datetime.now(timezone.utc).isoformat()
    common.dump(out / "development-receipt.json", receipt)
    print(json.dumps(receipt), flush=True)
    return 0 if receipt["status"] == "completed_predictions_only" else 2


if __name__ == "__main__":
    raise SystemExit(main())
