# Original-pixel evidence and room contours

This research package combines learned room proposals with deterministic wall,
opening and source checks. It preserves image hashes and original coordinates,
keeps model observations separate from additional evidence, and produces an
interactive HTML review or a vector-annotated PDF. It does not change the default
public Reader or certify that a complete drawing was understood.

Install the existing backend/ML requirements plus NumPy, SciPy, OpenCV and Shapely.
OCR needs an operator-installed Tesseract; the geometry-only entry point does not.
The Junction ONNX weights are the existing pinned baseline, obtained through Git
LFS or passed explicitly with `--junction-model PATH`.

```sh
python tools/research/direct/view.py --drawing drawing.png \
  --room-selection selection.json --native-rooms --out review.html
```

`selection.json` contains `context.selection_point_px` in the unchanged image,
`context.sheet_sha256`, and `context.original_size`. The loader checks that the
selection belongs to that drawing. To add learned proposals, pass
`--junction-model models/baselines/v1/corrected-3500-global/detector.onnx`.

An existing vision response can be inspected with `--drawing`, `--vision` and
`--out`. Batch replay tools require operator-supplied source and response
manifests; source drawings, private annotations and historical run archives are
not bundled. The frozen remote-worker scripts describe those experiment inputs
and do not launch jobs merely by importing the review code.

## Evaluating a supplied public-data cohort

```sh
python tools/research/direct/room_recognition_eval.py CVC-FP.zip \
  --cohort cohort.json --factory room_recognition_factories:fused_factory \
  --out results.json
```

Obtain the original CVC-FP archive under its publisher's terms. Supply your cohort
and reference annotations separately; this repository does not redistribute them.
The old comparison engine is preserved as `legacy_room_trace.py`, so replay does
not depend on private Git history. See the dated result summary in
[`POST_JUNCTION_RESEARCH.md`](../../../docs/POST_JUNCTION_RESEARCH.md).

## Tests

`python -m unittest discover -s tools/research/direct -p '*_checks.py' -v`
checks synthetic source/frame, topology, opening and viewer regressions. Tests
requiring historical source archives report explicit skips when those inputs are
absent. These checks never establish new model accuracy and do not run fine-tuning.
