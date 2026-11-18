# External floorplan questions, protocol v1

Entry point: `python -m tools.free_agent_real_data`. Build and validation run on
the authorized private remote CPU worker. No hosted model calls or fine-tuning
are involved in dataset preparation.

This protocol is `planproof-external-floorplan-qa-v1`. It is separate from
`planproof-owned-data-v1`: public publisher data must never be relabeled as owned
CC0 data, and the previous synthetic-only training admission intentionally rejects
this dataset. A later model run must admit the external protocol, tokenizer/image
limits, licenses and its own free compute allocation explicitly.

## Files

- `qa/{train,validation,test}.jsonl`: canonical questions, strict typed targets,
  source image links, annotation provenance, language, scope and group identity.
- `vision/{split}.jsonl`: multimodal `messages` and a one-element relative PNG
  `images` list. System text supplies the global output schema; the user receives
  source image, question and source frame only. Assistant content is exact JSON.
- `router/{split}.jsonl`: conversational `prompt`/`completion` with actual
  DrawingAgent tool names and validated argument schemas. The router predicts a
  next program, not an answer or an invented successful tool execution.
  For unknown-object identification, the text-only router's scope is generic
  `object`; the visual class is supervised only in the VLM target. It must not
  learn an unavailable visual class from hidden gold.
- `source_annotations/{split}/`: transformed instances, source-file hashes and
  render/frame metadata for answer recomputation. Audit data is not a model input.
- `images/{split}/`: source-bound PNGs. FloorPlanCAD annotation-overlay images
  are excluded; ResPlan views are our explicitly labeled renders of publisher
  geometry with a visible semantic-color legend, not original photographs or scans.
- `contracts.json`, `manifest.json`, `statistics.json`, `quarantine.json`,
  `validation-receipt.json`, `licenses/`: version, hashes, counts, actual exclusions,
  source terms and complete automated admission. Human review remains false.
- `preview.html` and `preview.json`: actual selected training examples. These are
  dataset targets, never model predictions or independent quality scores.

QA rows are the distinct question count. Vision/router files are projections;
their counts must not be added as additional independent questions. The router
is deduplicated by complete public prompt within and across splits. This removes
repeated templates while retaining source-specific region-scoped decisions.

## Supervision and limits

Counts concern admitted publisher annotation instances within the shown source
crop or the explicitly defined center-in-region selection. Primitive SVG paths
are grouped by semantic and instance ID; walls, railings and other stuff classes
are not treated as countable objects. Zero cases come only from an admitted
category taxonomy, not an unsupported class that happens to lack labels.

Locations use `[left,top,right,bottom]` in image-normalized0..1000 coordinates.
The current archive's v2 semantic IDs are remapped using the authors' pinned
`RemapDict` before applying the v1 class vocabulary; raw1/2 are wall/curtain-wall,
not doors. SVG inherited transforms and viewport clipping apply before raster normalization;
analytic primitive bounds and stroke widths determine instance boxes. Dense
localization outputs are limited to12instances to avoid enormous completions;
whole-image counts can still include more instances without a box for each.

ResPlan semantic classes have distinct fills and a visible source legend, including
front doors versus other doors. Room categories remain observable even where an
individual text label cannot fit; these renders teach reading our annotations,
not recognition from unlabelled real-estate scans.
ResPlan OCR supervision is our visibly added room label text. Labels that would
obscure another label, door or window are not painted or used. Relative area uses
the same uniformly rendered polygon geometry. Actual normalized coordinates are
not assumed to be metres: metric-area requests without calibration abstain.

All labels are computed publisher-derived supervision, not human-reviewed truth.
No independent accuracy or model generalization claim follows from a passed data
validator. Controlled EN/DE templates are recorded; no LLM-generated paraphrases
or paid teacher outputs enter the corpus.

## Splits and exclusions

ResPlan joins canonical splits by original `plan['id']`, never list position.
Augmented/unassigned IDs are excluded. D4 semantic-raster exact/approximate
duplicate clusters retain a representative with test>validation>train precedence;
this scan does not prove that every near duplicate was found.

FloorPlanCAD train00 is official training material. All tiles from one original
filename project prefix stay in the same internal80/10/10train/validation/test
split. The official test archive and the convenient test-only HF mirror are never
fitted. Internal test is a development holdout, not the sealed final benchmark.

Existing public Stoa source-group/file/decoded-image exclusions are checked.
Decoded exclusions use the benchmark's exact size-tuple-plus-RGB convention,
plus recorded historical conventions; CAD originals are checked before resizing.
The first published corpus's additional independent admission also checks every
delivered image and bound native CAD PNG, without regenerating any question gold.
CubiCasa is entirely held back until its source overlap admission is complete.
Unobserved underlying-building overlap across unrelated public sources remains
unknown; source names and new render hashes alone cannot establish independence.

## Reproduce and admit remotely

Use the exact pinned source archives and public exclusion manifest documented in
the brain. The official FloorPlanCAD taxonomy is separately checked against the
dataset authors' pinned code before any conversion.

```sh
python -m tools.free_agent_real_data build \
  --resplan-archive /kaggle/input/<resplan-output>/ResPlan.zip \
  --cad-archive /kaggle/input/<official-train-output>/train-00.tar.xz \
  --exclusions /kaggle/input/<private-source>/qualification-exclusions.json \
  --out /kaggle/working/<fresh-data-output> \
  --min-questions 180000 --min-plans 12000 --package

python -m tools.free_agent_real_data validate --root /kaggle/working/<data-output>
```

Full validation hashes every file, checks source/group/decoded-image separation,
regenerates every question and answer from its bound annotation, checks projection
agreement and rejects repeated router prompts. Its receipt binds the exact root
manifest SHA256. It loads no models and performs no inference or training.

Packaging writes `planproof-external-{train,validation,test}.tar.gz` separately.
Each archive contains only its own split's images, annotations, questions and
projections, plus contracts/licenses and a split-specific manifest. The `validate`
command also supports one unpacked archive. Train only from the training archive;
validation/test answers must not be added to training prompts or tool context.

## Implemented external pilot admission

`tools.free_agent_external` and `tools.free_agent_external_remote` implement the
separate `planproof-external-pilot-v1` path. The existing owned-only trainer and
its admissions/attempt histories stay unchanged. External source/package/final
independent-audit hashes, public prompts, image bindings, actual complete native
token masks and fresh global free-quota accounting are mandatory.

The first completed pilot used source/task/language balanced cohorts:512router
rows/447plans and256vision rows/256plans,50/50original CAD and ResPlan renders.
It trained32router/20vision optimizer steps, then compared both with their
unmodified bases on the same32validation cases each. These are partial epochs,
not training on the full corpus. Existing synthetic adapters were not overwritten.

Entry points below run ONLY inside approved private Kaggle workers with the
pinned model/wheel/corpus mounts and immutable source/controller bindings recorded
in the project brain. They are not laptop commands or authorization to rerun a
historical quota ledger:

```sh
python -m tools.free_agent_external_remote prepare --out /kaggle/working/external-pilot-admission
python -m tools.free_agent_external_remote train --task router \
  --out /kaggle/working/external-router-results \
  --allocation-registry /kaggle/working/fresh-reviewed-allocation.json \
  --admission-sha256 <exact-passing-router-CPU-receipt-sha256>
python -m tools.free_agent_external_remote score --task router \
  --prediction-root /kaggle/input/<closed-router-output>/external-router-results \
  --out /kaggle/working/router-score
```

CPU preparation delivers only public validation questions/images to GPU jobs.
Targets open in the later CPU scorer after both prediction files close. Internal
test is not consumed. All fixed cases, including failures/truncations, remain in
the denominator; scalar/tool field diagnostics never replace full target scores.

The recorded pilot learned output structure and many tool calls but remains
unqualified: router full canonical program0/32, vision full target9/32 and object
recall1/19atIoU0.5. Known public scope/taxonomy metadata needs a stronger contract;
visual grounding and independent human correctness/registration review remain open.
No production promotion or further training follows automatically from export.
