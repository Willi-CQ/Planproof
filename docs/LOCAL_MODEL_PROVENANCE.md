# Local research model provenance

This capsule uses imported public models already cached during the 15 November
2026 peer research. PlanProof has not trained these weights. The local CPU route
was authorized after the owner reported that no cloud credits remain.

Source: [NiceK1/stoa-spike](https://github.com/NiceK1/stoa-spike/tree/32671c2d9a1387dcfc2037429b4d13dfe9c76159/models),
revision `32671c2d9a1387dcfc2037429b4d13dfe9c76159`.

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| floorplan-yolo11m-1280.onnx | 81,021,488 | `3cce0752caa41f436b80a7ba28e85c7828cb2cd1a46aa405a1343bff000479aa` |
| floorplan-symbols-yolo11l-1280.onnx | 102,082,058 | `cf9899dadbbb55e0daaaaf7ca3fa7bafad908b59d5ae679160bc464fbe74f0c7` |

Original specifications are preserved beside the weights. They declare
"Ultralytics YOLO (AGPL-3.0), trained on CubiCasa5k annotations (CC BY-NC-SA 4.0)".
This is the publisher's declaration. It does not establish rights to commercialize
the combined system or that every upstream artifact shares one license. No clear
root LICENSE was found in the pinned Blueline snapshot. This capsule is private
non-commercial research; it is not a public redistributable release.

The original pinned README is retained under `notices/BLUELINE-README.md` in the
private package. Its scores and claims belong to its authors. They are not our
measurements. CubiCasa's publisher records are at
[CubiCasa/CubiCasa5k](https://github.com/CubiCasa/CubiCasa5k); Ultralytics source and
license are at [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics).

The launcher verifies weight SHA-256 and original specification fingerprints,
then records local class routing and source identity in `models/capsule.json`.
Original ONNX-path thresholds and preprocessing are retained. Training overlap
with the diagnostic drawings is unknown, even though PlanProof's own known
training/prior-use group audits passed. Do not call this an unseen accuracy test.

No competitor application code or interpreter weights are included. The scene,
query engine, offline parser, adapter, launcher and provider guards are PlanProof
source. The original GPU s/m experiments and compiler adaptation are unfinished;
these imported ONNX files are not substitutes for recovered owned checkpoints.
