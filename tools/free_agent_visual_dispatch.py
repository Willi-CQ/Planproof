"""Opt-in visual QA for registered ResPlan semantic renders and native FloorPlanCAD PNGs.

Run from the repository root:
    python -m tools.free_agent_visual_dispatch --image plan.png --context question.json --cad-model FloorPlanCAD.npz
The public JSON context follows tools.free_agent_grounding.public_context.
"""
from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

from PIL import Image
from tools import free_agent_grounding as grounding
from tools import free_agent_real_data as corpus
from tools import free_agent_roi_specialist as roi
from tools import free_agent_specialist as specialist


CAD_WEIGHTS = "7f38759eade9fac64b62af97a49ecf0ecb30d023f71451f93dd164382bffa357"
CAD_SOURCE = "publisher_CAD_raster"
CAD_COVERAGE = "publisher_annotations"
RENDER_COVERAGE = "rendered_publisher_geometry"


def answer_png(png, context, cad_model=None):
    """Return a bounded answer or explicit unresolved status for one public question."""
    digest = hashlib.sha256(png).hexdigest()
    reader = "none"
    try:
        request = grounding.parse_request(context)
        if digest != context["source_image_sha256"]:
            raise ValueError("Image digest differs from registered public context")
        with Image.open(BytesIO(png)) as image:
            if image.format != "PNG" or list(image.size) != context["image_size"]:
                raise ValueError("Expected a PNG of the registered dimensions")
            route = (context["source_kind"], context["coverage"])
            if route == (specialist.RENDER_KIND, RENDER_COVERAGE):
                reader = "visible_semantic_palette"
                observations = specialist.palette_observations(image.convert("RGB"))
                result = specialist.answer_request(request, observations, RENDER_COVERAGE)
            elif route == (CAD_SOURCE, CAD_COVERAGE) and request["kind"] == "classify":
                reader = "floorplancad_supplied_region_classifier"
                if cad_model is None:
                    raise ValueError("A frozen FloorPlanCAD ROI weight file is required")
                path = Path(cad_model)
                if hashlib.sha256(path.read_bytes()).hexdigest() != CAD_WEIGHTS:
                    raise ValueError("FloorPlanCAD ROI weight hash differs from the frozen fit")
                model = roi.load_model(path)
                if str(model["dataset"]) != "FloorPlanCAD":
                    raise ValueError("Expected the FloorPlanCAD ROI classifier")
                label = roi.predict(model, image, request["region"])
                result = dict(status="candidate", answer=corpus.answer("classify", label, label, CAD_COVERAGE),
                              query_box_supplied=True, weights_sha256=CAD_WEIGHTS)
            else:
                raise ValueError("No enabled visual reader for this source and question")
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
        result = {"status": "unresolved", "reason": str(exc)}
    return {**result, "reader": reader, "source_image_sha256": digest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--context", required=True, type=Path)
    parser.add_argument("--cad-model", type=Path)
    args = parser.parse_args()
    context = json.loads(args.context.read_text(encoding="utf-8-sig"))
    result = answer_png(args.image.read_bytes(), context, args.cad_model)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
