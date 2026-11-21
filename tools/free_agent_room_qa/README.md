# Grounded room and door questions

This CPU reader answers one floor-plan question over one original PDF page or image. The output identifies the source by SHA-256, page number, displayed width and height, and coordinate system. Every evidence box uses top-left origin and `[left, top, right, bottom]`.

From the repository root, use Python with the packages listed in `models/sheet-doors-v1/requirements.txt`, Shapely 2.x, and the Tesseract executable with English language data for pixel text. Keep the bundled door reader and its weight file in their repository locations.

```sh
python -m tools.free_agent_room_qa floorplan.pdf "Which door directly connects CORRIDOR and BED2?" --page 1
python -m tools.free_agent_room_qa drawing.png "What floor area is printed for room R01, in m²?"
```

The text grammar covers printed door identifiers, named-room adjacency and counts, a printed project title, and a printed room area in square metres. Certified fire ratings and as-built opening widths always produce a reasoned abstention. This version has no schedule or site-measurement reader. A German ground-floor qualifier requires the corresponding visible page title.

## Read once and ask several questions

```python
from tools.free_agent_room_qa import answer, answer_program, build_scene, compile_question

scene = build_scene("floorplan.pdf", page_number=1)
result = answer(scene, "Where is the door marked D6 on this sheet?")

program = compile_question("How many labeled doors directly connect to CORRIDOR?")
result = answer_program(scene, program)
```

Both the scene and the program serialize as ordinary JSON. A supported typed program contains `op` and `args`. For example, `{"op":"adjacent_doors","args":{"rooms":["CORRIDOR","BED2"]}}` selects labelled openings shared by both rooms. `arm="facts"` disables relationship answers and reads the same cached page facts. `arm="relations"` adds room-to-opening queries. A new scene is required after replacing a drawing or changing pages.

## Evidence and coverage

Native PDF extraction checks glyph visibility and keeps the word locations. On raster inputs Tesseract supplies word boxes. Room polygons come from closed PDF paths or separated white components on the drawing. Opposite-side tests use door frames or paired polygon boundaries. For open rooms on native PDFs, the reader can trace unobstructed rays from both sides of a verified frame to named interiors. The answer records the marks, labels and available polygons or probe points. Raw CNN proposals stay in `scene["suggestions"]`.

Use `status` when displaying or evaluating a result. `answered` is the reader's claim of a complete answer within the requested scope. `partial` carries positively observed items with a coverage reason. `unresolved` carries a missing-evidence or unsupported-question reason. The distinct mark count recognizes D, DR and DOOR conventions with numeric identifiers. An all-vector visible text layer is used as a coverage proxy. Unknown identifier conventions and outlined glyphs can defeat that proxy. OCR coverage and OCR spelling on scans can also fail, especially for small or rotated text. Physical room-contact inference remains sensitive to open boundaries and furniture strokes.
