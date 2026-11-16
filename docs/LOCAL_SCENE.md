# PlanProof local CPU candidate

This is the no-credit alternative to the interrupted GPU experiments. It runs the
existing UI and selected-page PDF/PNG/JPEG API on the laptop, with native PDF facts,
two cached ONNX detectors and deterministic query programs. Hosted inference is
disabled at the provider boundaries, even when the UI sends its existing permission
flags. No API key, cloud server, GPU or ongoing API credit is needed.

The two detectors are the pinned **imported Blueline research models**, not our
unfinished YOLO training. The capsule records original model/specification hashes,
source, license declarations and class ownership. General handles doors/fixtures
and room families; specialist handles windows, sinks, showers, baths and doorways.
Published ONNX-path thresholds and whole-page preprocessing are preserved. The
host does not suppress additional same-view boxes after the graph's own NMS.
Repeated-symbol groups are inspection hints, not extra predicted objects.

## Run from this worktree

The current environment and models are already prepared. In PowerShell:

```powershell
cd C:\Users\deepn\OneDrive\Desktop\Planproof\_planproof_scene
& .venv\Scripts\python.exe tools\run_scene_local.py --port 8008
```

Open `http://127.0.0.1:8008`. The process listens on loopback only. Its separate
private state is `.artifacts/local-scene/`; saved production answers/configuration
are not replaced. Stop the foreground process with Ctrl+C. `--api-only` serves the
backend without the built frontend. `--model-dir` and `--state` select explicit
local directories; the launcher verifies all imported weight/specification pins.

For a fresh environment, install Python3.12 and dependencies once:

```powershell
py -3.12 -m venv .venv
& .venv\Scripts\python.exe -m pip install -r backend\requirements-scene.txt -e feedback
& .venv\Scripts\python.exe tools\run_scene_local.py --model-dir models --port 8008
```

Initial dependency installation uses the internet; inference uses local files.
The private local package includes the cached models and built unchanged frontend.
It excludes API credentials, partner drawings/answer keys, histories and Python
environments. Original model notices travel with the research capsule.

## Useful questions

- “How many doors are shown on this floor plan?”
- “How many showers and bathtubs are shown on this plan?”
- “How many more doors than windows are shown on this plan?”
- “What is the printed area of Kitchen in m2?”
- “Wie gross ist die Nettofläche von Raum 3.20 («Balkon») in m²?”
- “Kuinka monta wc-istuinta pohjapiirustukseen on piirretty?”
- “Combien de fenêtres sont dessinées sur ce plan?”
- “How many 60 x 60 cm tiles do I need for room 1.01 allowing 10% waste?”

Counts use localized detections. Room quantities require visible native text or
matching explicit dimensions in the PDF. Tile estimates use only the stated size
and waste, with no allowance invented for cuts/layout. Apartment-scoped counts
require a recorded unambiguous boundary/membership. Missing classes, unassigned
objects, unknown door roles, building-wide storeys and unsupported phrasing remain
unresolved. The local parser is bounded; it is not a general conversational model.
Scanned room text does not gain OCR just because the fixture detector found objects.

Click source citations to inspect the same boxes used in the answer. Existing
task history, refresh and PDF export remain. The scene GET/PATCH endpoints in
[the implementation guide](SCENE_V1.md) allow explicit corrections; edited anchors
invalidate dependent measurements before subsequent answers are recalculated.

## Evidence and limits

The local-only diagnostic is separate from paired V6 qualification. Its protocol
freezes source/model hashes before any output. An optional evaluator opens the
draft key only after all160attempts are complete, reporting **reference agreement**,
not an unbiased accuracy or improvement claim. Original draft keys and records are
unchanged. Imported model training overlap is unverified, reference labels remain
unreviewed, and no matched live V6 baseline is available. Failed original release
gates still prohibit automatic promotion.

Five/20-question measurements include fresh-process model ingestion, then cached
queries. They report CPU timing and zero hosted calls; no API-saving percentage is
claimed against an unmeasured baseline. CPU energy/hardware are not “free compute.”
The earlier experiment's EUR6 failed-call reservation remains unreconciled and is
not reset by the offline route. Our interrupted s/m checkpoints remain unavailable
on the former server; the l fit and compiler adaptation were not completed.

All new local experiments, UI captures, diagnostic outputs and reports stay in
ignored `.artifacts/`. There is no deployment, new server or paid inference.
