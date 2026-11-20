# Experimental visual question answering

From the repository root, call `python -m tools.free_agent_visual_dispatch --image plan.png --context question.json --cad-model FloorPlanCAD.npz`. The program returns one JSON record with the image digest, the selected reader and an answer or an unresolved reason. Omit the weight argument for semantic renders. The reader uses NumPy, SciPy and Pillow plus the repository's existing public question parser. FloorPlanCAD weights are supplied separately under the research-data terms.

For an application that holds the original PNG and a question, build the public context with the registered source format and the supplied region. Here the caller provides a FloorPlanCAD raster with a known region in normalized page coordinates from 0 to 1000.

```python
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from PIL import Image

from tools.free_agent_grounding import public_context
from tools.free_agent_visual_dispatch import answer_png

png = Path("plan.png").read_bytes()
region = [100, 200, 350, 420]
with Image.open(BytesIO(png)) as image:
    context = public_context(
        f"Identify the annotated object whose bounding box is {region}.",
        region,
        source_id="user-supplied-cad-drawing",
        source_image_sha256=sha256(png).hexdigest(),
        image_size=image.size,
        source_kind="publisher_CAD_raster",
        coverage="publisher_annotations",
    )
result = answer_png(png, context, Path("FloorPlanCAD.npz"))
```

The CAD route returns a classification of the supplied region. Its coordinate frame refers to the original image. The resulting `answer.objects` list is empty because the caller supplied the region. The active route requires the frozen SHA-256 `7f38759eade9fac64b62af97a49ecf0ecb30d023f71451f93dd164382bffa357`. CAD counts and free localization return `unresolved`.

For a registered PlanProof ResPlan render, use `source_kind="rendered_publisher_geometry_with_added_labels_and_semantic_legend"` and `coverage="rendered_publisher_geometry"`. The reader checks the 640×640 frame and all visible swatches. It supports the compiler's English/German question forms for counts, locations and supplied-region classification. For page-wide counts and localization pass `region=None`. Use the source declaration from the drawing's actual registration. Ordinary scans, unsupported questions, missing weights and mismatched registrations yield `unresolved`.
