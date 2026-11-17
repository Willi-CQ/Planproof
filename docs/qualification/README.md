# Reviewed qualification workflow

The canonical acceptance specification is `data/qualification-spec.json`.
`tools/qualification` separates a draft review packet, a sealed candidate input,
evaluator-only keys, observed attempts and the release decision. It supplements
the legacy `tools/scene_protocol.py`; it does not lower that protocol's V6
comparative promotion requirements.

Run generation, validation, scoring and browser/test commands only on the private
authorized Kaggle worker. The CLI refuses ordinary laptop execution. The offline
HTML packet is for humans to view and annotate; it makes no model calls, has no
network dependencies and does not itself certify qualification.

## Files and commands

Use the repository root as working directory and `PYTHONPATH=tools`:

```sh
python -m qualification build-review --manifest draft.json --source-root sources --role annotation --out Annotation.html
python -m qualification build-review --manifest draft.json --source-root sources --role review --out Review.html
python -m qualification merge-reviews --manifest draft.json --annotation-export annotation.json --review-export review.json --out labels.json
python -m qualification validate --manifest draft.json --source-root sources --annotations labels.json --exclusions exclusions.json --final --out validation.json
python -m qualification seal --manifest draft.json --source-root sources --annotations labels.json --exclusions exclusions.json --out sealed
python -m qualification score --manifest sealed/candidate/manifest.json --annotations sealed/evaluator/annotations.json --seal sealed/seal.json --predictions predictions.jsonl --evidence evidence.json --timing timing.json --spend spend.json --out result.json
python -m qualification report --result result.json --out Qualification.html
```

`--development` on `score` allows small development reference sets. Development
results always have `qualified: false`, even with perfect reference agreement.
Missing evidence/timing/spend is recorded as unknown, not success. Missing final
review/seal blocks qualification. Duplicate attempts are retained and reject
attempt integrity; the scorer never selects the most favorable retry.

Final manifests use `schema: planproof-qualification-manifest-v1`,
`split: final`, `input_track: single_file` or `sibling_files`, and a `cases` list.
Each case has `id`, `group_id`, `drawing_id`, `source_sha256`, `source_path`,
`page_index`, `family` (`count`, `measurement`, `scope`, `text`), `language`
(`en`, `de`, `fi`, `fr`), `style`, `real_world`, `question`, and optionally `unit`.
Source paths are relative to the explicit source root; absolute URLs, traversal
and symlink escapes are rejected. Files must hash to their declared identity.
`timing_style` maps a source style to a declared cold-time bucket: `vector_pdf`,
`raster_plan`, or `large_sheet`. Scans ordinarily use the raster-plan bucket.

The final set additionally needs `freshness` with `known_training_excluded`,
`prior_use_excluded` and supporting `evidence`, plus `rights` with `license`,
`allowed_use: ["private_noncommercial_research"]`, `source_url`, and `reviewed`.
These are provenance claims that must be backed by source records; code cannot
prove that an unknown foundation-model pretraining corpus excluded a drawing.
Unknown provenance keeps the broader generalization claim unavailable.

Canonical exclusion files contain `group_ids`, `drawing_ids`, `source_sha256`.
The loader also accepts the previous consumed-development exclusion receipt,
including nested `prior_v2` and PDF/DXF hash fields. Provide consumed sets for
development, validation and final selection separately; related inputs may not
cross splits. Single-file cases cannot include `companions`; the richer track
may explicitly provide companions `{role,source_path,source_sha256}`.

## Independent human annotation

An annotator and a different competent human reviewer independently derive answers
from the supplied drawing. Each receives a packet without model outputs or gold
suggestions. Draw source boxes, specify answerability, expected value/text, units,
tolerance, counting conventions and missing-fact reasons. Reviewers enter their own
answer rather than automatically approving the first annotator's value.

Each export includes actor identity, competent languages and attestations that the
person is human, checked the source independently and did not use candidate
predictions. These records provide auditability, not biometric proof of identity.
Generated labels and agents cannot truthfully supply these human attestations.
Partially completed exports remain resumable drafts; no completion checkboxes
are preselected. Never commit completed labels or reviewer personal data.

`merge-reviews` preserves both export hashes and the final-label binding.
Disagreements stay pending. Resolve them in an explicit evaluator-only adjudication
file containing the agreed final label plus `adjudication` actor attestations and
`resolution`; pass it with `--adjudication`. Sealing checks distinct annotator and
reviewer identities, language competence, final-label hashes and disagreement
resolution. It refuses unknown/incomplete review, quota violations and reused
sources. Refusal wording accepted by the evaluator must be human-reviewed in
`missing_fact`/`accepted_missing_facts`; a generic unrelated abstention does not
become a correct refusal merely because the requested number was unavailable.

All source anchors use `[x0,y0,x1,y1]` normalized 0–1000 on the original displayed
selected page, with the original `source_sha256` and `page_index`. The packet
renders PDF pages remotely and embeds PNG previews; no later source fetch is
required in the browser. Annotator/reviewer results bind to the exact candidate
manifest hash. Counts have zero tolerance; measurement tolerances are explicit
absolute/relative values. Text normalization is NFKC, case folding and whitespace
normalization, with explicit human-approved variants rather than substring grading.

## Candidate separation and prediction bindings

The sealed output has `candidate/manifest.json`, `candidate/binding.json`,
`evaluator/annotations.json`, `evaluator/spec.json`, `evaluator/exclusions.json`,
`seal.json` and `access-log.json`. Only candidate files and approved source files
are mounted for inference. Evaluator files, human markups and cached answers must
not be candidate mounts. Answer keys are joined after predictions close.

Every prediction JSONL row has `case_id`, `manifest_sha256`, `source_sha256`,
`status`, `value`, and `unit`. Status is `answered`, `abstain`, `clarification`,
`unsupported`, `failed`, or `timeout`. Refusals include `refusal_reason`
(`source_insufficient`/`clarification_needed`) and the actual `missing_fact`.
Optional `confident` and `runtime_failure` are recorded, not used to hide attempts.
Numeric strings must be plain numbers; unit-bearing prose is not a numeric answer.

`canonical_hash(value)` is SHA256 over UTF-8 JSON with sorted keys, compact
separators, Unicode retained and nonfinite numbers rejected. The result reports
`prediction_set_sha256` for the complete ordered prediction list. Each structural
or human evidence check binds to `canonical_hash(prediction_row)`.

Evidence is `{checks: [{case_id,prediction_sha256,source_anchors_valid,ids_valid,
scope_preserved,units_valid,scale_supported,calculation_replayed,visual_grounding,
visual_review}]}`. Numeric outputs require calculation replay. Structural flags
must come from actual source/scene/query validation. `visual_review` has the same
human identity/language/independence/source attestations as label review, except
that a post-run evidence reviewer must see the returned answer/marks and does not
attest absence of predictions. Hide system identity where practical. It records
actual independent inspection, not a detector's confidence or agreement vote.
Missing human visual review keeps that gate unknown even if arithmetic is exact.

Timing receipts bind to `prediction_set_sha256`, declare
`hardware: {processor: "CPU", profile: "..."}`, and include
`samples: [{case_id,kind: "warm"|"cold",style,seconds,success}]`.
At least20warm samples and5cold samples per present timing style are required.
Full ingestion and compiler/model startup belong in cold measurements. Failed or
nonfinite samples cannot be discarded. GPU-only profiles do not satisfy CPU gates.

Spend receipts bind to `prediction_set_sha256`, set `observed: true`, and record
`new_paid_eur`, `hosted_calls`, `cpu_seconds`, `gpu_seconds` from actual execution.
Zero invoiced spend is distinct from zero economic compute cost.

## V6 comparison remains separate

The free candidate's absolute gates can pass while `replaces_v6` remains false.
`--baseline` must be a full matched fresh output set, not historical39/50.
`--comparative` identifies `baseline_identity: qualified-v6`, the baseline and
candidate prediction-set hashes, exact `input_track`, and `workloads` keyed by
`5` and `20`, with measured `baseline_eur`, `candidate_eur`, `same_questions`,
`includes_ingestion` and `tariffs_verified`. Missing pricing/provider access means
unknown cost/promotion gates. Grouped intervals resample building/source `group_id`,
not correlated individual questions. Small-sample intervals do not guarantee a
population accuracy threshold.
