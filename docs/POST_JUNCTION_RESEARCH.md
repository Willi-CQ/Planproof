# Post-Junction research release

This release preserves the open-model agent work completed after Junction:
real LoRA/QLoRA training, data generation/admission, component evaluation,
learned-plus-deterministic floor-plan processing, and source-linked review.
The public CPU Reader and its existing interface remain available. The research
adapters and offline reviewer are optional components, not a silent replacement
of the deployed model or a new end-to-end accuracy claim.

## What is included

| Component | Reproduction entry point |
| --- | --- |
| Owned synthetic scene/question generation | `tools/free_agent_data.py`, [data contract](../tools/free-agent-data-contract.md) |
| External source-bound English/German corpus | `tools/free_agent_real_data.py`, [external contract](../tools/free-agent-external-data-contract.md) |
| Bounded LoRA/QLoRA training and full-state resume | `tools/free_agent_train.py`, `tools/free_agent_external_remote.py` |
| Matched base/adapter scoring and crop experiments | `tools/free_agent_adapter_evaluate_remote.py`, `tools/free_agent_grounding_score.py` |
| Actual trained adapters and immutable hashes | [Four model cards and downloader](../models/lora-v1/README.md) |
| Standalone bilingual room-program classifier | [Model, training rows and CLI](../models/room-intent-v1/README.md) |
| Original-pixel room/opening/evidence research | [Research reviewer](../tools/research/direct/README.md) |
| Natural-language routing comparisons | `tools/research/plain_router/`; historical remote-worker modules require the operator's input packet |

The root README remains unchanged. Source drawings, benchmark labels, private
run exports, access credentials and the original base-model tensors are not
part of this source release.

## Trained language and vision components

The language router starts from `Qwen/Qwen3-1.7B` at
`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. The vision component starts from
`Qwen/Qwen3.5-4B` at `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`.
Both use rank-8, alpha-16 LoRA. The router trains over a frozen NF4
double-quantized base; the vision run uses a frozen FP16 base and frozen vision
encoder/projector. Adapter masters and audited gradients were FP32.

The implementation verifies source/image/token bindings, assistant-only loss
masks, complete non-truncated targets, finite gradients and changed weights.
It saves and restores optimizer, scheduler, AMP scaler and RNG state, then
checks same-runtime save/reload parity. The historical runtime and wheel pins
live under `tools/free_agent_policy/` and the training environment code.

### Owned synthetic experiment, 18 November 2026

The completed fits used 3,000 router and 800 vision examples generated from
executable owned scenes, controlled EN/DE prompts and disjoint topology/style
families. The router completed 95 optimizer steps; vision completed 32. Both
stopped at the declared time budget, rather than establishing convergence.

The fixed V3 comparison used 16 cases per role with the same inputs and decoding
allowances for base and adapter. All 64 attempts were retained.

| Component metric | Base | Adapter |
| --- | ---: | ---: |
| Router valid typed programs | 0/16 | 16/16 |
| Router complete exact programs | 0/16 | 11/16 |
| Vision valid typed output | 16/16 | 14/16 |
| Vision complete exact targets | 0/16 | 2/16 |
| Vision local grounding, IoU at least 0.5 | 0/8 | 7/8 |
| Vision exact local count | 6/8 | 7/8 |

These are small synthetic component diagnostics, not real-building or full-agent
qualification. Model/evaluation source is `8acf96b95194c30e2e4272e8377728f427f8c297`.

### Balanced external-data pilot, 18 November 2026

The corpus generator prepared 419,882 canonical EN/DE questions from 18,659
source plans: 15,746 rendered ResPlan geometries and 2,913 native FloorPlanCAD
training crops. Those are corpus counts, not examples all consumed by training.
Router projections are deduplicated and must not be added to that question count.
The upstream data retain their respective terms: [ResPlan](https://github.com/m-agour/ResPlan)
and [FloorPlanCAD](https://floorplancad.github.io/). The admitted CAD taxonomy is
pinned separately; ResPlan split IDs and near-duplicate families are tracked.

The actual pilot sampled 512 router rows from 447 plans and 256 vision rows
from 256 plans, balanced 50/50 by source. It completed 32 router and 20 vision
optimizer steps. The matched comparison used 32 fixed validation cases per role,
with source images, prompts and complete outputs preserved outside this repo.

| Primary component metric | Base | Adapter |
| --- | ---: | ---: |
| Router complete exact programs | 0/32 | 0/32 |
| Router valid schema | 0/32 | 30/32 |
| Vision complete exact targets | 2/32 | 9/32 |
| Vision valid schema | 15/32 | 32/32 |
| Vision localized objects at IoU 0.5 | 0/19 | 1/19 |

A separate post-hoc diagnostic found 30/32 correct router tool/argument
sequences and 28/32 operations. These do not replace the complete-program
metric, which also requires scope and metadata. The corpus is same-source
diagnostic evidence, not independent ResPlan-FP qualification. Source is
`380ca53`; no production-default promotion follows from these component scores.

## Learned room proposals checked against original pixels

The later reviewer combines the pinned Junction ONNX detector with wall-flank
scans, native-pixel enclosure tracing, opening profiles, separate jamb/swing
evidence and geometric candidate selection. Model boxes and original-pixel
evidence retain their own provenance. Selecting a point does not imply that an
unprompted model detected every room in the drawing.

The 25 November comparison used twelve fixed CVC-FP transfer drawings and the
same 121 reference interior points for each method. A contour hit requires
room IoU at least 0.75 against the independent reference outline.

| Method | Correct contours | Emitted contours |
| --- | ---: | ---: |
| Previous room check | 29/121 | 57 |
| Native pixels from the supplied point | 41/121 | 74 |
| Junction model alone | 46/121 | 121 |
| Junction plus original-pixel check | 57/121 | 104 |

The combined method won 29 paired cases and lost one. Eleven drawings improved;
one tied. Some proposals still merge adjacent rooms: 38/104 overlap at least
20% of another reference room. Median boundary IoU did not improve, so these
results support increased contour coverage, not universally sharper edges.
Source/geometry exclusions were applied, but the underlying building identity
of anonymous sheets is not fully known. Data and annotations must be supplied
under the CVC-FP publisher's terms, not downloaded from this release.

The frozen previous engine is included with SHA-256
`cb10a26f89bdfab488cdd3c92e35ff37a9e6488a392923f0419aad4b8549008c`.
The unchanged detector hash is
`9f8be121f5b78ee5d1f4eda5968dc5b9d8ca846e42eeabb366e413695dce0587`.
The original transfer result document hashes to the value in
[`research-results.json`](research-results.json); no model inference was rerun
while preparing this publication.

## Validation and publication

The integrated release keeps current Reader behavior and exposes the earlier
scene reviewer in the explicit `?workspace=agent` route. Source-only tests run
on GitHub CPU runners; they do not call hosted models, launch training, or
re-score the historical corpus. Private-archive replay tests are explicitly
skipped when their required inputs are absent. GPU/HF-specific admissions need
their separately pinned remote runtime and are not implied by a CPU test pass.

The model archives contain Safetensors and their original configuration, with
per-file and archive SHA-256 checks. GitHub release assets preserve the trained
bytes independently of Git LFS; existing LFS baseline payloads stay unchanged.
Download all model assets before selecting which research variant to run.
