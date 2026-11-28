# Free PlanProof qualification workflow

This candidate integrates conservative language interpretation, source-bound PDF
rooms/quantities, optional pinned OCR and a small compiler, deterministic scene
queries, calculation replay and explicit user corrections. It remains experimental
until the independent data and release gates pass. Historical V6 and consumed
peer pilot scores are separate evidence, not new qualification.

## Serving and review

Use the scene profile and the existing upload/question API. The free runtime
requires no hosted credentials. `tools/run_scene_local.py` packages the runtime;
the owner's execution policy for this work requires remote serving/tests/inference,
so the launcher name does not authorize running it on the laptop.

Known-form questions use typed rules. A configured compiler capsule can handle
additional supported intents. Both routes retain requested units, quoted labels,
scope and exclusions. Unsupported operations remain unresolved. Imported detector
settings and weights keep their original identities and provenance.

Optional resources are explicit capsules:

- Compiler: `tools/prepare_scene_compiler.py`, pinned GGUF and an installed
  `node-llama-cpp@3.22.3` runtime module, prepared on executable remote scratch.
  No npm/model downloads occur in the serving path.
- OCR: `PLANPROOF_SCENE_OCR_CAPSULE`, task `drawing-ocr-v1`, a local Tesseract
  executable and matching traineddata with SHA256 entries. OCR failure is partial
  processing, not an empty or zero-valued drawing.

The scene answer includes the source/revision, compiler origin, typed query,
calculation and selected evidence. In the existing chat UI, open **Review the
calculation and its objects** to replay it, inspect source crops, preview exclusions
and explicitly record a correction with a reason. The original automatic answer
stays visible. Ask again after correction to calculate against the new revision.

Replay confirms arithmetic/references. It does not certify that a detector saw
every object or that source annotations are correct. Human visual assessment is
tracked separately. A stale revision or different source cannot be verified or
corrected into the current drawing.

| API | Behavior |
| --- | --- |
| `POST /api/v1/documents/{id}/scene/verify` | `{expected_revision,source_sha256,computation}`; replay without models or mutation |
| `POST /api/v1/documents/{id}/scene/compare` | `{expected_revision,source_sha256,original,proposed}` typed plans; value and evidence differences, without mutation |
| `PATCH /api/v1/documents/{id}/scene` | Existing atomic correction; reason and current revision required |

## Data and scoring

The machine-readable specification is `data/qualification-spec.json`. The
`tools/qualification` package builds offline source review packets, merges human
exports, validates exclusions and hashes, seals independent final keys separately
from candidate inputs and scores complete predictions. See
[the review/evaluator guide](qualification/README.md).

Final qualification requires 160 cases with the approved family quotas, 16 genuine
unanswerable requests, reviewed zero cases, independent competent humans and
source/training exclusions. Reviewers are not ready as of the owner's latest
response. Prepare source packets; do not mark labels reviewed or run final inference.
Preview-source drafts are not automatically fresh or licensed for every use.

Candidate workers get only source files/questions. Keys, source annotation regions
and reviewer exports belong to the evaluator side. Previously consumed source
groups stay excluded. Development scores always retain an unqualified label.

`tools/qualification_extend_sources.py` expands source-only drafts when the public
preview is exhausted. It inventories the full archive first, refuses generic
combined/final question tables and accepts a hash-bound, answer-free projection
of the exact reference partition. Selective ranges are capped at512MiB, individual
files at10MiB; reserved groups and raw/decoded source identities stay excluded.
Stoa reference materials remain evaluation-only, never training or tuning.
Inherited/source/language deficits remain visible until human adjudication.

`tools/qualification_development.py --predict-only` runs the frozen free baseline
and candidate on up to40 development count/area questions, then closes and hashes
both prediction streams without opening keys. Only afterward may the separate
stdlib-only `tools/qualification_development_score.py` receive an isolated,
selected reference-key export. It verifies the manifest, stream, source and
question identities and exact externally supplied key-export hash. Keys are
never added to the code dataset or candidate mounts. A private key upload is a
separate payload from source-code approval. Publisher keys are unreviewed
development evidence; this comparison cannot qualify the candidate.

The mixed numeric selector may fill its PDF bucket with counts; inspect the
recorded family/type distribution before making measurement claims. The separate
`tools/qualification_native_development.py` protocol freezes exactly20 new PDF
area requests, excludes every previously admitted40-case source/group, and runs
baseline/candidate with empty detector specs and no compiler/OCR capsule. It is
an explicitly native-only development ablation, not a full-profile score. Both
streams close before isolated reference grading; every admission enters the
consumed-source ledger even when it fails or abstains.

Compiler diagnostics distinguish unavailable runtime, invalid completion/call,
unsupported routing, semantic rejection and deadline exhaustion. They retain
bounded enum-only call metadata and a hash/length for free-text items, never the
prompt or a generated answer. Execution distinguishes missing search coverage
from other missing evidence. Native geometry refusals record their fixed resource
budget and observed count; they do not become empty-room or zero-count facts.
Quoted source labels preserve apostrophes and balanced bookends across supported
literal counts, scopes and printed-quantity questions.

Area programs explicitly retain their requested basis (generic, printed, net,
gross or derived, including supported combinations) and single-source versus
aggregate semantics. An unknown basis is not silently substituted. Aggregates
require complete search and per-object quantities; apartment requests read an
explicit apartment quantity rather than summing whichever rooms were found.

The bounded PDF scale reader accepts one visible labelled ratio and one explicit
A0–A5 paper declaration, including a labelled ratio followed by `(A3)`. MediaBox
dimensions must match within1mm and UserUnit must be1. Multiple scales/papers,
NTS disclaimers, hidden/OCR-only declarations, viewports and unsupported clipped,
curved or holed boundaries remain unavailable. There is no default1:100 scale.
Source-declared geometry does not establish net/gross semantics or independent
physical calibration. Printed quantities retain priority over derived quantities.

Geometry replay independently checks the polygon, immutable page transform,
scale/paper text anchors and PDF-point conversion against the recorded m2.
It only replays quantities consumed by the query. The proof UI shows the measured
boundary, source scale and optional factors while retaining the original answer.
Explicit user corrections remain attributed to the user, not automatically
reclassified as verified geometry.

`tools/qualification_packet_job.py` regenerates both independent review roles,
checks actual packets read-only in a remote browser, and exports a portable ZIP
with instructions, manifests and verification receipts. Synthetic export tests
exercise packet software only; no actual human review is created by the worker.

Absolute free-candidate thresholds do not prove replacement of the full V6 agent.
The original paired V6 quality, wrong-answer and workload-cost gates remain open
until the actual baseline is available on matched inputs.

## Remote orchestration

`tools/qualification_remote.py` rejects ordinary laptop execution. Use private
Kaggle CLI jobs with explicit CPU/GPU flags and time limits. `checks` installs
source dependencies, runs backend/evaluator tests, repeated concurrency checks,
TypeScript/build and browser checks. `data` prepares answer-blind public-source
drafts with known prior/training exclusions and reports unmet quotas/review gates.
Neither mode runs a final qualification test.

Prepare a code-only `qualification-source.zip` containing `source/` from the exact
committed revision. Disable LFS expansion and exclude model/pitch binaries. Upload
only verified code and public hash/group metadata to the existing private account.
Never include credentials, ignored artifacts, private drawings or final keys.

Attach `qualification-exclusions.json` with group/source/decoded hashes, and the
previous private source input for its reviewed range-download helper. Remote
workers fetch approved public sources directly. Large dependencies live in `/tmp`,
not retained output; attached inputs are read-only/no-exec. Keep file searches
bounded and retrieve compact receipts/results to respect rate limits.

The experimental allowance is at most six development GPU-hours plus two reserved
hours, bounded by actual free quota. Paid APIs, rented compute and local fallback
are disabled. Training is conditional on measured residual deficits and valid
data; implementing the workflow does not trigger training automatically.

## Reuse and release

New adapters were written against PlanProof's contracts with peer architecture
and measured behavior as references. Keep per-component notices/terms for reused
weights and runtime dependencies. Blueline's app-specific model is not a generic
PlanProof compiler. Hour49's MIT, Blueprint's AGPL and separate model/data terms
must not be flattened into one license claim. No commercial clearance, production
promotion, public push or deployment is implied by this branch.

All new implementation claims must cite the actual remote check and development
receipts. A passing test suite cannot substitute for independently reviewed
accuracy, source-grounding, performance and cost evidence.
