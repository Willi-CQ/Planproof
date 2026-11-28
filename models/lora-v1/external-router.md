# PlanProof external-router LoRA adapter

Experimental router component, trained 18 November 2026.

- Base: `Qwen/Qwen3-1.7B` at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.
- Training source commit: `380ca53eaab84474aa09340674af081702392367`.
- Rank 8, alpha 16; frozen base weights. Vision encoder/projector remain frozen.
- Completed optimizer steps: 32. This was a bounded pilot, not a convergence claim.
- Data: 512 router / 256 vision examples balanced across FloorPlanCAD and rendered ResPlan sources; controlled English/German templates, source-group splits.
- Original adapter SHA-256: `339f25e2827b8c6b08af56ec38b29a4a64df30ce7cea64304e3d258566135ac0`.
- Original configuration SHA-256: `8b941c2c94cf83ef6590559f36fffb8cd1678b1f801f3b9c046b6ca07c816595`.

The files are the original PEFT exports. Their `base_model_name_or_path` records the training worker path; load the pinned public base explicitly, then attach this adapter. Original base weights, tokenizer and processor are obtained from the pinned base repository, not copied into this asset.

The owned synthetic generator uses PlanProof-created scenes. External-pilot supervision derives from FloorPlanCAD and ResPlan; those sources keep their own terms and attribution. No source drawings, dataset archives, evaluation keys, credentials or optimizer pickle files are included. This release makes no new blanket license grant over upstream models or data. Consult the pinned base model and dataset terms before reuse.

These are trained research components, not a claim of complete real-drawing accuracy or production qualification. Historical component results and reproduction steps are in `docs/POST_JUNCTION_RESEARCH.md`.
