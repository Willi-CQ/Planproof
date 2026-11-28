# Single-leaf swing and marked opening evidence from vector PDFs

This research CLI reads the actual drawing paths and native PDF words. It runs on CPU and requires no model weights or network. Install PyMuPDF 1.26.7, NumPy and SciPy in your Python environment.

```sh
python tools/vector_doors/vector_doors.py drawing.pdf --page 2 > page-2.json
python tools/vector_doors/vector_doors.py drawing.pdf --page 2 --region 20 40 600 420
```

The page number starts at 1. The region and all output boxes use points at the displayed page size after PDF cropping and rotation. The origin is the top left. Boxes have the order `[left, top, right, bottom]`. Multiply by the displayed target pixel width divided by the returned page width for x, and the corresponding height ratio for y.

`python tools/vector_doors/check_fixtures.py` runs the generated PDF rotation, cropping, region, swing and mark regression controls. The private CPU check exercised all four rotations. A separate worker ran five CLI subprocesses across three source-derived Innerscene PDFs and the published Osborne pages. Each JSON output exactly reproduced the prior closed batch, including page coordinates and evidence.

* `swings` contains single-swing candidates with fitted hinge, open tip, closed jamb, radius and sweep. Candidates require a circular arc and a nearby radial leaf. Adjacent wall evidence is recorded when available. Seemingly paired leaves are listed separately. Door pairing can fail if the closed jamb and open leaf both appear as straight lines.
* `marked_openings` contains printed door IDs and their evidence. `text_bbox` is the label and `anchor` its center. A `profile` adds a nearby measured thin frame or leaf bounding box. `ambiguous` and `unresolved` keep `bbox` empty. A mark may also occur in a legend or schedule. A mark alone does not establish a leaf count.
* An optional `--schedule schedule.json` accepts an independently supplied JSON object such as `{"D-204":"single leaf"}`. The corresponding `schedule_class` records the caller's description for that exact printed mark. Geometry evidence and associative matches remain available separately.
* `no_supported_evidence` means the method found no qualifying input on the requested page or region. The correct number of doors can still be positive. Image-only PDFs and drawings whose text has been converted to outline paths can have no usable marks. For a trusted zero count a separate completeness assessment is needed.

In a frozen test of three Innerscene sheets, all four single doors on two related hotel plans matched their publisher CAD boxes. Two additional single-leaf proposals appeared in a separate event plan with a paired opening. Full question results were two of three. Two Osborne pages produced no supported proposals and had no independent reference key. This tool is intended for inspectable, source-specific evidence. [Innerscene publisher drawing](https://www.innerscene.com/tools/library/drawings/hotel-room-plan-1-50-king-7dbee604) · [Osborne drawings](https://www.amatect.com/farmhouse)

On four issued HomeSpec Bastide PDFs, the separate mark reader located all 11 door IDs near the published opening centers, with no extras. Seven of its nine proposed frame boxes also matched the independent frame bounds at IoU ≥ 0.50. It returned one ambiguous and one unresolved mark. The arc method returned no supported evidence for the seven single-leaf openings in this closed-frame representation. This experiment ran without a supplied door schedule. [HomeSpec publisher](https://github.com/maccman/homespec)

On PDFs reconstructed from two other HomeSpec development projects, it found all 12 door IDs, including one sliding-door ID, and five correct frames. It proposed three incorrect frames, returned three ambiguous marks and left the sliding-door mark without a frame. Those two documents were reconstructed from publisher SVGs.
