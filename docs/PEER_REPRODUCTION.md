# Remote peer reproduction

The owner authorized CLI-driven, zero-additional-spend remote evaluation on
16November2026 and excluded the laptop as a training/testing engine. These tools
run in private Kaggle workers. Local work is limited to files, orchestration,
downloads and report viewing. There is no hosted inference, training, deployment,
main merge or paid fallback in this reproduction.

## Programs and boundaries

| Program | Role |
| --- | --- |
| `tools/peer_remote_checks.py` | Install committed PlanProof source, apply the explicit test-only concurrency portability correction, run lint/full tests and repeated scheduling regressions remotely |
| `tools/peer_remote_reproduce.py` | Audit pinned peer source/artifacts/aggregate arithmetic; run the original Blueline ONNX + keyword/GGUF routes and frozen PlanProof local candidate on the same development inputs |
| `tools/peer_remote_native.py` | Compare original configured native routes, separating PDF-only from DXF-twin access; block network during child inference |
| `tools/peer_remote_report.py` | Analyze saved predictions, replay saved detections with fixed stock intents, build and browser-check a private offline evidence report; no new model inference |

Programs reject ordinary laptop execution. Do not run their test suites, lint,
benchmarks, model inference or training locally. Use authorized remote CLI jobs.
The stock repositories and model hashes are pinned in the reproduction source.
Applications are not silently patched or replaced by our adapters. A failed
committed npm lock installation required resolution within Blueline's unchanged
manifest ranges; both lock hashes and runtime are recorded explicitly.

Kaggle CLI supports private notebook submission/status/output retrieval. For
an isolated CLI without changing an existing installation:

```powershell
uv tool run --with six --from kaggle==2.2.5 kaggle kernels push -p <private-job-folder> --timeout 1800
uv tool run --with six --from kaggle==2.2.5 kaggle kernels status <owner/job>
uv tool run --with six --from kaggle==2.2.5 kaggle kernels output <owner/job> -p <local-receipt-folder> --file-pattern '^report/.*' --page-size 200
```

Metadata must explicitly set private visibility and CPU/GPU/internet choices.
Keep credentials in the CLI's private store. Free quota/account access is a gate;
never purchase resources or fall back to laptop compute. Uploaded ZIPs are expanded
by Kaggle, so the readers support both ZIP inputs and expanded directory layouts.
Use code-only archives with LFS binary expansion disabled; do not upload ignored
credentials, private drawings, evaluator keys or the brain.

Large inherited working outputs can contain many thousands of package files.
Broad paginated downloads can trigger API rate limits even with a narrow client
regex. Retrieve only needed first-page result files where possible, respect rate
limits, and keep future worker scratch data outside its retained output directory.

## What is measured

The first raster pilot has20English count questions on10publisher sample drawings.
It measures publisher-reference agreement on development material, not unseen
accuracy. The source's templates and small compiler are separate variants. Their
run order shares a detector cache: wall times cannot establish a fair speedup.
The candidate's ingestion is separately incurred. Original preprocessing and
thresholds differ and are retained instead of tuned on pilot outputs.

Native comparison has20numeric questions on5building groups, excluding the
consumed V2groups/hashes. Blueprint's native PDF cached-form route and PlanProof's
native-only PDF path are one input track. Blueline and Pointer native DXF routes
use richer twin files and form another track. These are configured components,
not full reproductions of unavailable hosted/vision applications. Blueprint's
original PyMuPDF pin is isolated rather than overriding the candidate's runtime.

Saved detections with fixed stock target intents provide an extraction diagnostic.
They do not improve the original end-to-end score and invoke no new models.
Calculation/evidence replay proves reproducibility, not object recognition truth.
Unreviewed labels, unknown pretraining/template exposure and related questions
prevent calling these pilots qualification. Original failed runs remain preserved.

Source/aggregate audit covers seven confirmed supplied-source associations plus
separate Bob/Trace candidates whose demo association is unconfirmed. Missing
weights or paid-provider dependencies remain explicit. Public candidate release
assets do not establish deployment identity. Recomputed aggregate arithmetic
does not independently verify the underlying answers.

The peer source/model citations and actual run receipts accompany the private
report. No new winner ranking, matched full-V6 comparison or production promotion
is claimed. Fresh qualification needs independently reviewed labels and exclusion
audits before a frozen heldout run. Original release gates remain unchanged.
