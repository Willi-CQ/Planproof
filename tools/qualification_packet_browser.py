"""Verify offline qualification packets on a private Kaggle CPU worker only.

Actual source packets are read-only. Interactive export tests use a one-case
synthetic engineering fixture; raw simulated human exports are never retained as
annotation files. Nothing here seals labels, scores a model or qualifies a run.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import traceback


def guard():
    if not Path("/kaggle/working").is_dir() or not Path("/kaggle/input").is_dir():
        raise RuntimeError("Packet/browser checks require the authorized remote Kaggle worker; no laptop execution fallback")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def find_source_tools(explicit=None):
    candidates = [Path(explicit) / "tools"] if explicit else []
    candidates += [Path(__file__).resolve().parent, Path("/kaggle/working/source/tools")]
    root = Path("/kaggle/input")
    for pattern in ("datasets/*/*/qualification-source/source/tools", "*/qualification-source/source/tools",
                    "notebooks/*/*/source/tools", "*/source/tools"):
        candidates.extend(root.glob(pattern))
    for candidate in candidates:
        if (candidate / "qualification/review.py").is_file():
            return candidate
    raise FileNotFoundError("Committed qualification package not found; supply --source-root or attach code-only source input")


def install_browser(out):
    with (out / "browser-install.log").open("w") as log:
        # These versions were actually installed by the previous remote report
        # worker; pin this engineering replay rather than following latest.
        subprocess.run([sys.executable, "-m", "pip", "install", "playwright==1.65.2", "Pillow==12.3.0"],
                       stdout=log, stderr=subprocess.STDOUT, timeout=180, check=True)
        subprocess.run([sys.executable, "-m", "playwright", "install", "--with-deps", "chromium"],
                       stdout=log, stderr=subprocess.STDOUT, timeout=300, check=True)


def packet_files(root):
    """Bounded discovery; never traverse inherited node_modules/work directories."""
    root = Path(root)
    if root.is_file():
        return [root] if root.name.endswith(("-annotation.html", "-review.html")) else []
    found = []
    for pattern in ("*-annotation.html", "*-review.html", "qualification-results/*-annotation.html",
                    "qualification-results/*-review.html", "*/*-annotation.html", "*/*-review.html"):
        found.extend(root.glob(pattern))
    return sorted({path.resolve() for path in found if path.is_file()})


def page_with_network_denial(browser, width=1440, height=1000):
    context = browser.new_context(viewport={"width": width, "height": height}, accept_downloads=True)
    events = {"external_requests": [], "page_errors": []}
    def route(request):
        url = request.request.url
        if url.startswith(("file:", "data:", "blob:")):
            request.continue_()
        else:
            events["external_requests"].append(url)
            request.abort()
    context.route("**/*", route)
    page = context.new_page()
    page.on("pageerror", lambda error: events["page_errors"].append(str(error)))
    return context, page, events


def assert_packet(page, expected_role):
    page.wait_for_function("document.querySelector('#picture').complete && document.querySelector('#picture').naturalWidth > 0")
    payload = page.locator("#payload").evaluate("element => JSON.parse(element.textContent)")
    assert payload["role"] == expected_role
    assert re.fullmatch(r"[a-f0-9]{64}", payload["manifest_sha256"])
    assert payload["cases"]
    assert page.locator("h1").inner_text() == "Independent source " + expected_role
    for identifier in ("actor", "languages", "human", "independent", "notmodel", "resume", "answerable",
                       "expected", "unit", "checked", "drawing", "anchors", "export"):
        assert page.locator("#" + identifier).count() == 1
    for identifier in ("human", "independent", "notmodel", "checked"):
        assert not page.locator("#" + identifier).is_checked()
    assert "Pending human review" in page.locator("#notice").inner_text()
    assert page.locator("#actor").input_value() == ""
    assert page.locator("#expected").input_value() == ""
    assert page.locator("#picture").get_attribute("src").startswith("data:image/")
    assert page.locator("script").count() == 2
    first = payload["cases"][0]
    assert page.locator("#question").inner_text() == first["question"]
    assert first["source_sha256"] in page.locator("#identity").inner_text()
    assert not any(key in first for key in ("expected", "annotation", "review", "source_anchors"))
    return payload


def screenshots(page, output, stem):
    page.locator("main").scroll_into_view_if_needed()
    page.screenshot(path=str(output / (stem + "-desktop.png")), full_page=False)
    page.set_viewport_size({"width": 390, "height": 844})
    page.evaluate("window.scrollTo(0, 0)")
    assert not page.evaluate("document.documentElement.scrollWidth > window.innerWidth")
    page.screenshot(path=str(output / (stem + "-mobile.png")), full_page=False)


def readonly_packet(browser, path, out, ordinal, canonical_hash, public_manifest):
    role = "annotation" if path.stem.endswith("-annotation") else "review"
    context, page, events = page_with_network_denial(browser)
    try:
        page.goto(path.as_uri(), wait_until="load", timeout=60000)
        payload = assert_packet(page, role)
        split = path.stem[:-(len(role) + 1)]
        manifest_path = path.parent / (split + "-draft.json")
        binding = "sidecar_unavailable"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
            assert payload["manifest_sha256"] == canonical_hash(public_manifest(manifest))
            assert payload["manifest_sha256"] == canonical_hash(public_manifest({**manifest, "cases": payload["cases"]}))
            binding = "matches_source_only_draft_manifest"
        stem = f"actual-{ordinal:02d}-{re.sub(r'[^a-zA-Z0-9_-]', '-', path.stem)}"
        screenshots(page, out, stem)
        assert not events["external_requests"] and not events["page_errors"]
        return {"file": path.name, "html_sha256": digest(path), "role": role,
                "cases": len(payload["cases"]), "manifest_sha256": payload["manifest_sha256"],
                "manifest_binding": binding, "source_preview_loaded": True, "mobile_overflow": False,
                "read_only": True, "human_work_created": False, **events}
    finally:
        context.close()


def draw_anchor(page, out, role):
    diagnostics = {"fixture_only": True, "role": role}
    page.evaluate("""() => {
      window.__qualificationPointerTrace=[];
      const drawing=document.querySelector('#drawing');
      for(const name of ['pointerdown','pointerup','pointercancel','dragstart','dragend']) {
        drawing.addEventListener(name,event=>window.__qualificationPointerTrace.push({
          type:event.type,target:event.target.id||event.target.tagName,
          pointerId:event.pointerId,x:event.clientX,y:event.clientY
        }),true);
      }
      drawing.scrollIntoView({block:'start',inline:'nearest',behavior:'instant'});
    }""")
    try:
        bounds = page.locator("#drawing").bounding_box()
        diagnostics["bounds"] = bounds
        assert bounds and bounds["width"] > 0 and bounds["height"] > 0
        x0, y0 = bounds["x"] + bounds["width"] * .1, bounds["y"] + bounds["height"] * .15
        x1, y1 = bounds["x"] + bounds["width"] * .45, bounds["y"] + bounds["height"] * .5
        diagnostics["points"] = [[x0, y0], [x1, y1]]
        diagnostics["hit_targets"] = [page.evaluate("""p=>{
          const e=document.elementFromPoint(p[0],p[1]);
          return {tag:e?.tagName,id:e?.id,insideDrawing:!!e?.closest('#drawing')};
        }""", point) for point in diagnostics["points"]]
        assert all(target["insideDrawing"] for target in diagnostics["hit_targets"])
        page.mouse.move(x0, y0)
        page.mouse.down()
        page.mouse.move(x1, y1, steps=4)
        page.mouse.up()
        page.wait_for_function("document.querySelectorAll('#anchors rect').length===1", timeout=3000)
        diagnostics["events"] = page.evaluate("window.__qualificationPointerTrace")
        assert any(event["type"] == "pointerup" for event in diagnostics["events"])
        assert not any(event["type"] in {"dragstart", "pointercancel"} for event in diagnostics["events"])
        return diagnostics
    except Exception:
        diagnostics["events"] = page.evaluate("window.__qualificationPointerTrace")
        diagnostics["rectangles"] = page.locator("#anchors rect").count()
        write_json(out / ("synthetic-" + role + "-pointer-failure.json"), diagnostics)
        page.screenshot(path=str(out / ("synthetic-" + role + "-pointer-failure.png")), full_page=False)
        raise


def download_in_memory(page):
    with page.expect_download(timeout=10000) as pending:
        page.locator("#export").click()
    download = pending.value
    # Browser-owned temporary downloads are discarded on context close. Never
    # write a standard human export into a retained actual annotation directory.
    payload = Path(download.path()).read_bytes()
    result = json.loads(payload.decode("utf-8"))
    return result, hashlib.sha256(payload).hexdigest()


def synthetic_export_checks(browser, path, role, out, manifest, canonical_hash, public_manifest, human):
    context, page, events = page_with_network_denial(browser)
    try:
        page.goto(path.as_uri(), wait_until="load", timeout=30000)
        packet = assert_packet(page, role)
        assert packet["manifest_sha256"] == canonical_hash(public_manifest(manifest))
        assert packet["cases"][0]["question"] == manifest["cases"][0]["question"]
        assert "__ROLE__" in page.locator("#question").inner_text()
        assert page.evaluate("window.__qualificationXss !== true")
        assert page.locator("#question img").count() == 0
        page.locator("#actor").fill("SYNTHETIC_BROWSER_FIXTURE_NOT_A_HUMAN_REVIEW")
        page.locator("#languages").fill("en")
        page.locator("#answerable").select_option("yes")
        page.locator("#expected").fill("2")
        page.locator("#unit").fill("count")
        page.locator("#notes").fill("Synthetic browser engineering check only; not a real source annotation")
        page.locator("#acceptedText").fill("two\n2")
        page.locator("#checked").check()
        pointer_diagnostics = draw_anchor(page, out, role)
        draft, draft_hash = download_in_memory(page)
        assert draft["role"] == role and draft["manifest_sha256"] == packet["manifest_sha256"]
        assert not human(draft["actor"], "en")
        assert draft["actor"]["actor_type"] == "unverified"
        assert draft["actor"]["attested_independent"] is False
        assert len(draft["cases"]) == 1  # A resumable draft, not a reviewed key.
        for identifier in ("human", "independent", "notmodel"):
            page.locator("#" + identifier).check()
        simulated, simulated_hash = download_in_memory(page)
        assert simulated["schema"] == "planproof-qualification-human-export-v1"
        assert simulated["role"] == role
        assert simulated["manifest_sha256"] == packet["manifest_sha256"]
        assert len(simulated["cases"]) == 1
        record = simulated["cases"][0]
        assert record["case_id"] == manifest["cases"][0]["id"]
        assert record["expected"] == 2 and record["unit"] == "count"
        assert record["accepted_text"] == ["two", "2"]
        assert record[role]["actor_id"].startswith("SYNTHETIC_BROWSER_FIXTURE")
        anchor = record["source_anchors"][0]
        assert anchor["source_sha256"] == manifest["cases"][0]["source_sha256"]
        assert anchor["page_index"] == 0
        assert all(abs(actual - expected) <= 5 for actual, expected in zip(anchor["bbox"], [100, 150, 450, 500]))
        page.locator("#resume").set_input_files({"name": "SYNTHETIC-ENGINEERING-RESUME-ONLY.json",
                                               "mimeType": "application/json", "buffer": json.dumps(simulated).encode()})
        page.wait_for_function("document.querySelector('#notice').textContent.includes('Re-check attestations')")
        for identifier in ("human", "independent", "notmodel"):
            assert not page.locator("#" + identifier).is_checked()
        assert page.locator("#expected").input_value() == "2"
        assert page.locator("#anchors rect").count() == 1
        resumed, resumed_hash = download_in_memory(page)
        assert not human(resumed["actor"], "en")
        screenshots(page, out, "synthetic-engineering-" + role)
        assert not events["external_requests"] and not events["page_errors"]
        return {"role": role, "fixture_only": True, "actual_human_review": False,
                "raw_human_exports_retained": False, "pointer_anchor_source_bound": True,
                "pointer_diagnostics": pointer_diagnostics,
                "manifest_export_bound": True, "source_question_xss_safe": True,
                "unattested_export_rejected_as_human_review": True,
                "resume_requires_renewed_attestation": True, "mobile_overflow": False,
                "transient_export_hashes": [draft_hash, simulated_hash, resumed_hash], **events}
    finally:
        context.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument("--require-packets", action="store_true")
    args = parser.parse_args(argv)
    guard()
    if Path("/kaggle/working").resolve() not in args.out.resolve().parents:
        raise ValueError("Browser artifacts must stay under /kaggle/working")
    if args.out.exists():
        raise ValueError("Browser output already exists; preserve previous engineering receipts")
    args.out.mkdir(parents=True)
    receipt = {"schema": "planproof-qualification-packet-browser-v1", "status": "running",
               "qualified": False, "review_status": "pending_human_review", "human_reviews_created": 0,
               "final_inference_performed": False, "model_inference_performed": False,
               "new_paid_eur": 0, "hosted_calls": 0, "started_at": datetime.now(timezone.utc).isoformat()}
    try:
        tools = find_source_tools(args.source_root)
        sys.path.insert(0, str(tools))
        from qualification.records import canonical_hash, human
        from qualification.review import build_review
        from qualification.workflow import public_manifest
        if not args.skip_install:
            install_browser(args.out)
        from PIL import Image, ImageDraw
        from playwright.sync_api import sync_playwright
        receipt["runtime"] = {"playwright": importlib.metadata.version("playwright"),
                              "Pillow": importlib.metadata.version("Pillow")}
        paths = packet_files(args.packet_root)
        if args.require_packets and not paths:
            raise FileNotFoundError("Expected source review packets were not found")
        with tempfile.TemporaryDirectory(prefix="qualification-browser-fixture-") as temporary:
            scratch = Path(temporary)
            source = scratch / "SYNTHETIC-ENGINEERING-ONLY.png"
            image = Image.new("RGB", (600, 400), "white")
            drawer = ImageDraw.Draw(image)
            drawer.rectangle([60, 60, 270, 200], outline="black", width=3)
            drawer.text((40, 20), "SYNTHETIC BROWSER ENGINEERING FIXTURE ONLY", fill="black")
            image.save(source)
            manifest = {"schema": "planproof-qualification-manifest-v1", "split": "development", "input_track": "single_file",
                        "cases": [{"id": "SYNTHETIC-ENGINEERING-NOT-QUALIFICATION", "group_id": "synthetic-engineering",
                                   "drawing_id": source.name, "source_sha256": digest(source), "source_path": source.name,
                                   "page_index": 0, "family": "count", "language": "en", "style": "raster_plan",
                                   "real_world": False, "unit": "count",
                                   "question": 'Engineering fixture: __ROLE__ </script><img src="https://invalid.example.test/x" onerror="window.__qualificationXss=true">'}]}
            synthetic = {}
            for role in ("annotation", "review"):
                path = scratch / ("synthetic-" + role + ".html")
                build_review(manifest, scratch, path, role=role)
                synthetic[role] = path
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(headless=True, args=["--no-sandbox"])
                receipt["runtime"]["chromium"] = browser.version
                try:
                    receipt["synthetic_engineering_checks"] = [synthetic_export_checks(browser, path, role, args.out, manifest,
                                                                                      canonical_hash, public_manifest, human)
                                                               for role, path in synthetic.items()]
                    receipt["actual_packets"] = [readonly_packet(browser, path, args.out, index, canonical_hash, public_manifest)
                                                 for index, path in enumerate(paths)]
                finally:
                    browser.close()
        receipt["actual_packets_status"] = "verified_read_only" if paths else "not_available"
        receipt["status"] = "completed" if paths else "partial_synthetic_checks_only"
    except Exception as exc:
        receipt.update(status="failed", error_type=type(exc).__name__, error=str(exc)[:500])
        (args.out / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
    receipt["finished_at"] = datetime.now(timezone.utc).isoformat()
    receipt["artifact_hashes"] = {path.name: digest(path) for path in args.out.iterdir() if path.is_file()}
    write_json(args.out / "packet-browser-receipt.json", receipt)
    print(json.dumps(receipt), flush=True)
    return 2 if receipt["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
