# PlanProof external-vision LoRA adapter

Experimental vision component, trained 18 November 2026.

- Base: `Qwen/Qwen3.5-4B` at `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`.
- Training source commit: `380ca53eaab84474aa09340674af081702392367`.
- Rank 8, alpha 16; frozen base weights. Vision encoder/projector remain frozen.
- Completed optimizer steps: 20. This was a bounded pilot, not a convergence claim.
- Data: 512 router / 256 vision examples balanced across FloorPlanCAD and rendered ResPlan sources; controlled English/German templates, source-group splits.
- Original adapter SHA-256: `0f17a4c6a25314ac6aa23243f1232d1801162fa2a3b7854d0935a47f70144434`.
- Original configuration SHA-256: `53c4017f9d0b77c3b99f3ee958bfa3749c603aa634ca78ba53e3537b23f61a05`.

The files are the original PEFT exports. Their `base_model_name_or_path` records the training worker path; load the pinned public base explicitly, then attach this adapter. Original base weights, tokenizer and processor are obtained from the pinned base repository, not copied into this asset.

The owned synthetic generator uses PlanProof-created scenes. External-pilot supervision derives from FloorPlanCAD and ResPlan; those sources keep their own terms and attribution. No source drawings, dataset archives, evaluation keys, credentials or optimizer pickle files are included. This release makes no new blanket license grant over upstream models or data. Consult the pinned base model and dataset terms before reuse.

These are trained research components, not a claim of complete real-drawing accuracy or production qualification. Historical component results and reproduction steps are in `docs/POST_JUNCTION_RESEARCH.md`.
