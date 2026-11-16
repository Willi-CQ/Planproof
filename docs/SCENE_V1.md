# Drawing-scene candidate

`perf/scene-v1-20261115` starts at qualified source `430b9c9`. This is an opt-in
research candidate. The default remains `qualified-v6`; frontend, saved answers,
qualified tool schemas and production configuration are unchanged. Nothing here
automatically pushes, deploys or promotes a model.

```mermaid
flowchart LR
  P[Selected PDF or image page] --> N[Visible native text, tables, closed boundaries]
  P --> D[Versioned detectors and structural proposals]
  N --> S[(Persistent source-bound DrawingScene)]
  D --> S
  Q[Question] --> K[Local grammar]
  K --> C[Optional adapted compiler / Gemini JSON planner]
  K --> E[Typed query and dimension-checked calculation]
  C --> E
  S --> E
  E --> A[Value plus source IDs from the same execution]
  E --> M[Missing evidence]
  M --> V[Bounded localized visual inventory]
  V --> R[Atomic new scene revision]
  U[Explicit user correction] --> R
  R --> S
```

## Implemented behavior

- `scene_contracts.py`: canonical pixel boxes, stable source objects, containment,
  relationships, quantities, methods, confidence, anchors, coverage and conflicts.
  Invalid references, nonfinite numbers, cycles and out-of-frame geometry fail.
- `scene_store.py`: SQLite immutable revisions, atomic optimistic updates, WAL,
  restart reuse and bounded shared ingestion jobs. No partial scene is published.
  Single-flight is per backend process; separate processes may repeat extraction
  before the first atomic save. Run one ingestion worker for this candidate.
- Native PDF reading separates rendered text from invisible render-mode3 text,
  rejects overlapping later paint and flat invisible text regions,
  preserves individual baselines, handles page rotation, reads table cells and
  unit-bearing areas, splits enclosing fills on explicit wall strokes, and links
  two printed dimensions to matching rectangular side segments. It never derives
  metric area from a scale ratio alone. Unnumbered rooms do not disappear into a
  false all-room completeness claim.
- ONNX adapters use the sidecar's RGB/PIL letterbox and graph-NMS contract,
  ONNX-specific thresholds where supplied, explicit class ownership, bounded
  overlapping tiles and canonical duplicate suppression. Reader implementation,
  source/page identity, specifications and weight hashes address the cache.
  A failed detector does not mean zero objects. Imported models remain diagnostic.
- Existing wall/room/stair outputs are optionally imported as **proposals**, never
  promoted to complete quantities. Repeated detected crop patterns are grouped for
  inspection; no unseen symbol receives a copied semantic label.
- The query language supports selection, counts, quantity sums, grouping,
  comparison and bounded arithmetic. Units propagate through operations; invented
  numerical constants and unsupported Python constructs are rejected. Explicit
  tile sizes/waste are extracted from the user's question and checked separately
  from the model program. Area-based tile estimates expose their limitations.
- Common counts, printed room areas, conversions, rectangular areas and a bounded
  tile-estimation grammar run locally. Other questions may use an adapted local
  compiler capsule, then Gemini. Compiler output must pass the same strict contract.
  It cannot return a numerical answer directly.
- One missing physical-symbol class may trigger a bounded visual inventory.
  Gemini or the existing localized Nemotron door contract returns objects, not an
  accepted scalar. Every tile must complete, edge cuts/duplicates remain explicit,
  and a new scene revision is saved before the original query is executed again.
  Nemotron is optional in this profile and still requires its own request consent.
- Corrections use source bounds and expected revisions. Deleting a depended-on
  anchor requires repairing its dependents explicitly. Existing answer traces keep
  their original revision and values; subsequent questions use the corrected scene.

Search coverage means the configured reader searched that class. It is **not**
proof that every object was recognized, nor a detector correctness guarantee.

## Running a candidate

Install `backend/requirements-scene.txt` in an isolated environment alongside the
existing editable `feedback` package. Configure an isolated backend process:

```text
PLANPROOF_AGENT_PROFILE=scene-v1
PLANPROOF_SCENE_ROOT=<private scene cache directory>
PLANPROOF_SCENE_MODEL_SPECS=["<absolute general sidecar>","<absolute specialist sidecar>"]
PLANPROOF_SCENE_STRUCTURAL=false
```

`PLANPROOF_SCENE_STRUCTURAL=true` additionally requires the existing structural
pipeline's checked model/geometry configuration. It is off by default. Native-only
questions need no provider permission. `direct` and `visual_only` modes retain the
existing comparison paths; this profile replaces `auto` only.

Paid work additionally requires the existing Gemini credentials/model and:

```text
PLANPROOF_SCENE_PRICING_FILE=<private reviewed pricing receipt>
PLANPROOF_SCENE_SPEND_LEDGER=<one shared SQLite file for ALL experiments>
PLANPROOF_SCENE_SPEND_PHASE=development
```

The pricing JSON names the exact configured Gemini `model`, `source_url`,
`observed_at`, conservative `max_call_eur`, `input_eur_per_million` and
`output_eur_per_million`. Optional `nemotron` names its actual configured model,
source/time and maximum call charge. Missing/unknown tariffs disable paid work.
Verify the provider's current rates, currency conversion, image accounting and
thinking tokens when preparing this receipt. No example tariff is treated as real.

Reservations are atomic across processes, failed calls remain charged at their
upper bound, and an exceeded price bound durably stops admissions. Development
stops before EUR40, leaving EUR10 for qualification; all phases together stop at
EUR50. Do not change the ledger path to reset the experiment. The normal already
running server is outside this incremental-spend cap, as approved by the owner.

Optional compiler: `PLANPROOF_SCENE_COMPILER_CAPSULE=<local directory>` loads only
hash-checked local safetensors/tokenizer files matching the query-contract hash.
It does not download weights or execute remote Python. `scene_compiler_train.py`
accepts an already licensed local 270M base and synthetic contract records only.
The downloaded peer GGUF is not a PyTorch adaptation checkpoint.

## Reviewing and correcting facts

After an explicit question has ingested a page:

- `GET /api/v1/documents/{id}/scene` reads the existing scene; it never ingests or
  calls a provider. Both endpoints return404 outside the opt-in profile.
- `PATCH /api/v1/documents/{id}/scene` accepts `expected_revision`, `remove_ids`,
  `upsert` facts, `confirm_complete_categories` and a required `note`. Changes
  receive method `user` and source-page evidence. Stale revisions return409;
  invalid geometry/references return422. No frontend change is required.

Correcting a source anchor invalidates dependent quantities and completeness.
Explicitly repair dependent facts before recalculating from the corrected values;
the previous measurement cannot silently survive an edited source label. Counts
with a semantic label also require that attribute to be established for every
candidate; unlabelled doors cannot establish zero main entrances.

The new metadata in answers is additive: scene identity/revision, query program,
intermediate calculations, object IDs and measured timings. Existing canonical
citations, question history, activity observation and PDF export contracts remain.

## Training and release protocol

`scene_training.py prepare` preserves original SVGs/splits, uses **F1_scaled raster
pixels rather than SVG viewport dimensions**, excludes decoded-image twins and
records source hashes, raw classes, unsupported classes and label limitations.
General13 and symbol7 heads are requested; absent classes are explicitly disabled
in serving. The coarse `Outdoor` annotation cannot be served as verified balconies.

`scene_training.py bounded-train` imposes a hard wall-clock process limit (maximum
75minutes). This experiment uses15minutes per corrected s/m/l fit on the existing
A100. A first misregistered fit was quarantined and consumes the fourth-fit
allowance; no additional seed repeat is authorized in this run. Earlier dependency
setup failures fitted no model. `scene_export.py` fits thresholds on publisher
validation only, exports graph-NMS ONNX, checks identical-tensor PyTorch/ONNX
counts and one-to-one box correspondence, and disables serving if parity fails.
Validation reports also show majority-count and zero-count controls. Its count agreement is a
**validation annotation-agreement diagnostic**, not unbiased end-to-end accuracy.

`resume_scene_training.py` restores an interrupted owned checkpoint with a verified
prior wall-time upper bound. It preserves the original total cap and records an
immutable segment admission; completed-epoch CSV time alone is insufficient to
account for startup and interrupted batches. The helper is ready but has not yet
been exercised against the paused checkpoint. Shell launchers retain LF endings.

`prepare_scene_pack.py` selects fresh source groups without answer values, excludes
known training/prior evaluation groups, and produces a frozen160-case draft:
80counts,40measurements,24scope,16printed transcriptions. Original numeric keys
are publisher-reported; text keys use an independent native-word pass. Draft labels
remain unreviewed and cannot satisfy the gold-review promotion gate. The original
final Stoa partition and old benchmark labels remain unchanged.
The corrected V2 source pack passes known-training and prior-group overlap audits;
it still needs reviewed unanswerable cases before it can be a qualifying protocol.

`scene_protocol.py freeze` separates evaluator keys from public questions and binds
all inputs/keys. `run_scene_cohort.py` writes one terminal attempt per case, never
opens keys and never overwrites a trial. It supports scene extraction, separate
gold-fact reasoning isolation, and qualified V6 with budgeted provider boundaries.
The scorer opens keys only after both complete output sets match the frozen pack.
Numeric provenance must replay against the exact scene snapshot, query, quantities,
units and cited source objects; a decorative calculation field cannot pass.

Promotion requires every agreed gate: >=8pp paired gain, no additional wrong
numeric answers, no primary group losing more than one, replayable numerical
evidence, >=50% total incremental hosted-cost reduction on matched five/20-question
workloads including ingestion, cached p95<=5s, reviewed gold, source-overlap audit
and <=EUR50 additional spend. Cold targets remain15s vector/30s raster/120s large;
record hardware, cold ingestion, warm work and GPU time separately. Cost or overlap
unknowns fail qualification; an offline HTML report presents failures explicitly.
The scorer also requires zero/unanswerable coverage, never credits a provider
outage as a correct abstention, and treats bare numerical strings consistently in
both conditions. Successful metered calls release unused retry reservations only
when token usage is complete; unknown usage and failed attempts remain reserved.

## Boundaries still needing qualification

Containment requires an explicit closed boundary; apartment-role and adjacency
coverage are not guessed. The graph contract can hold adjacency/opening edges,
but readers do not fabricate them from overlapping bounding boxes. Tables expose
cells/anchors and unit-bearing quantities, not an assumed complete schedule schema.
Text embedded inside a raster requires a visual provider. The native visibility
audit is conservative: later overlapping paint can exclude readable text too;
it does not reconstruct every PDF clipping/optional-content interaction.
Native curves, holes and unsupported annotations remain partial instead of being
silently approximated. Mixed building/floor/layout counts must remain distinct.

The sealed end-to-end comparison and matched monetary savings are not established
by passing unit tests, synthetic smoke runs or fitted detector validation metrics.
Unmet gates keep the candidate unqualified. Roll back by retaining/defaulting
`PLANPROOF_AGENT_PROFILE=qualified-v6`; no production migration is needed.

Primary references checked15November2026: [CubiCasa publisher and CC BY-NC4.0
license](https://github.com/CubiCasa/CubiCasa5k), [Ultralytics training](https://docs.ultralytics.com/modes/train/),
[ONNX export](https://docs.ultralytics.com/modes/export/), [FunctionGemma access
and adaptation model card](https://huggingface.co/google/functiongemma-270m-it).

## No-credit local route

See [LOCAL_SCENE.md](LOCAL_SCENE.md) for the CPU launcher, pinned imported research
models, provider guards and diagnostic limits. It preserves the frozen UI and
does not promote this candidate to qualified production.
