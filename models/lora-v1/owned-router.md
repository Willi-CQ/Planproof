# PlanProof owned-router LoRA adapter

Experimental router component, trained 18 November 2026.

- Base: `Qwen/Qwen3-1.7B` at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.
- Training source commit: `8acf96b95194c30e2e4272e8377728f427f8c297`.
- Rank 8, alpha 16; frozen base weights. Vision encoder/projector remain frozen.
- Completed optimizer steps: 95. This was a bounded pilot, not a convergence claim.
- Data: 3,000 router / 800 vision examples from executable owned synthetic scenes; controlled English/German templates, source-group splits.
- Original adapter SHA-256: `3517ac893384bcfe4ae39ac8f14113fcaad8ef654ac5c06fecc7954cc2355b1f`.
- Original configuration SHA-256: `552ed6a6a56fdb2bc3c2b3177aa3003f0bbae5281cd776a1fa43c0c1129ecbb3`.

The files are the original PEFT exports. Their `base_model_name_or_path` records the training worker path; load the pinned public base explicitly, then attach this adapter. Original base weights, tokenizer and processor are obtained from the pinned base repository, not copied into this asset.

The owned synthetic generator uses PlanProof-created scenes. External-pilot supervision derives from FloorPlanCAD and ResPlan; those sources keep their own terms and attribution. No source drawings, dataset archives, evaluation keys, credentials or optimizer pickle files are included. This release makes no new blanket license grant over upstream models or data. Consult the pinned base model and dataset terms before reuse.

These are trained research components, not a claim of complete real-drawing accuracy or production qualification. Historical component results and reproduction steps are in `docs/POST_JUNCTION_RESEARCH.md`.
