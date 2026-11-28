# PlanProof owned-vision LoRA adapter

Experimental vision component, trained 18 November 2026.

- Base: `Qwen/Qwen3.5-4B` at `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`.
- Training source commit: `8acf96b95194c30e2e4272e8377728f427f8c297`.
- Rank 8, alpha 16; frozen base weights. Vision encoder/projector remain frozen.
- Completed optimizer steps: 32. This was a bounded pilot, not a convergence claim.
- Data: 3,000 router / 800 vision examples from executable owned synthetic scenes; controlled English/German templates, source-group splits.
- Original adapter SHA-256: `7c9ecf2196cc7ad30400ba2fe6f6f68bed3f7c4766a86a2710b3efea4d10f9c4`.
- Original configuration SHA-256: `53c4017f9d0b77c3b99f3ee958bfa3749c603aa634ca78ba53e3537b23f61a05`.

The files are the original PEFT exports. Their `base_model_name_or_path` records the training worker path; load the pinned public base explicitly, then attach this adapter. Original base weights, tokenizer and processor are obtained from the pinned base repository, not copied into this asset.

The owned synthetic generator uses PlanProof-created scenes. External-pilot supervision derives from FloorPlanCAD and ResPlan; those sources keep their own terms and attribution. No source drawings, dataset archives, evaluation keys, credentials or optimizer pickle files are included. This release makes no new blanket license grant over upstream models or data. Consult the pinned base model and dataset terms before reuse.

These are trained research components, not a claim of complete real-drawing accuracy or production qualification. Historical component results and reproduction steps are in `docs/POST_JUNCTION_RESEARCH.md`.
