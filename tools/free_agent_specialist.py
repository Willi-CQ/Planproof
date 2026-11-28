"""Question answering from a declared ResPlan render palette or a frozen CAD detector.

Color interpretation applies only to the publisher-geometry render produced by
free_agent_real_data.render_resplan. All coordinates refer to the original PNG.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import time

from tools import free_agent_environment as env
from tools import free_agent_grounding as grounding
from tools import free_agent_real_data as corpus
from tools.free_agent_train import bbox_iou


PROTOCOL = "planproof-visual-specialist-v1"
RENDER_KIND = "rendered_publisher_geometry_with_added_labels_and_semantic_legend"
CAD_CHECKPOINT = "0d5af95117cd0bf4a3ba60b4111bd7dfc23778d82560354c1fb1dff520375f03"
CAD_CALIBRATION = "5efe2184e02bc72e8437115d6313e117339a06a136530fa42d842593ceebf16e"


@dataclass
class Observations:
    reader: str
    supported: set[str]
    objects: list[dict]


def palette_observations(image):
    import numpy as np
    from PIL import ImageColor
    from scipy import ndimage

    # The versioned renderer reserves the top 144 rows for a fixed two-row
    # legend. Check every swatch before treating the image as a semantic render.
    width, height = image.size
    if (width, height) != (640, 640):
        raise ValueError("Expected the original 640px ResPlan render")
    rgb = np.asarray(image)
    palette = {label: ImageColor.getrgb(color) for label, color in corpus.RENDER_PALETTE.items()}
    for index, color in enumerate(palette.values()):
        x = 13 + (index % 7) * 89
        y = 35 + (index // 7) * 23
        if tuple(rgb[y, x]) != color:
            raise ValueError("Visible semantic legend differs from the render contract")

    objects = []
    for label, color in palette.items():
        if label == "wall":
            continue  # This corpus defines objects only for rooms and openings.
        mask = np.all(rgb[144:] == color, axis=2)
        components, _ = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
        for bounds in ndimage.find_objects(components):
            if bounds is None:
                continue
            ys, xs = bounds
            # PIL draws a one-pixel outline over the fill of every polygon.
            pixel_box = [max(0, xs.start - 1), max(144, 144 + ys.start - 1),
                         min(width, xs.stop + 1), min(height, 144 + ys.stop + 1)]
            objects.append({"category": label, "bbox": corpus.norm_box(pixel_box, width, height)})
    return Observations("visible_semantic_palette", set(palette) - {"wall"}, objects)


class CadDetector:
    """Use the released global model, its bound calibration and native pixel decoder."""

    def __init__(self, bundle):
        from planproof_ml.model import load_detector

        root = Path(bundle)
        checkpoint = root / "detector.pt"
        calibration = root / "calibration.json"
        if env.digest(checkpoint) != CAD_CHECKPOINT or env.digest(calibration) != CAD_CALIBRATION:
            raise ValueError("Expected the frozen CAD-3000 checkpoint and calibration")
        self.model, _ = load_detector(checkpoint, "cpu")
        self.config = json.loads(calibration.read_text(encoding="utf-8"))

    def observe(self, image, source_digest):
        from planproof_ml.inference import detect
        import numpy as np

        output = detect(self.model, np.asarray(image), device="cpu", size=self.config["image_size"],
                        thresholds=self.config["thresholds"], tiled=False, document_id=source_digest,
                        model_version=CAD_CHECKPOINT)
        # The CAD v2 map merges six door and three window classes. Only stairs
        # have a one-to-one class mapping in the fine-grained QA vocabulary.
        objects = [{"category": "stairs", "bbox": corpus.norm_box(item["bbox"], *image.size)}
                   for item in output["instances"] if item["class"] == "stairs"]
        return Observations("cad_3000_global:" + CAD_CHECKPOINT, {"stairs"}, objects)


def answer_request(request, observations, coverage):
    kind, category, region = request["kind"], request["category"], request["region"]
    if kind == "classify":
        ranked = sorted(((bbox_iou(obj["bbox"], region), obj["category"]) for obj in observations.objects),
                        reverse=True)
        if not ranked or ranked[0][0] < 0.5:
            return {"status": "unresolved", "reason": "No instance overlaps half of the query union"}
        score, label = ranked[0]
        if any(other == score and other_label != label for other, other_label in ranked[1:]):
            return {"status": "unresolved", "reason": "Ambiguous overlapping classes"}
        return {"status": "candidate", "answer": corpus.answer(kind, label, label, coverage),
                "query_box_supplied": True, "matched_instance_iou": score}
    if kind not in ("count", "locate") or category not in observations.supported:
        return {"status": "unresolved", "reason": "Requested task or exact class outside reader coverage"}

    selected = []
    for obj in observations.objects:
        x0, y0, x1, y1 = obj["bbox"]
        center = ((x0 + x1) / 2, (y0 + y1) / 2)
        if obj["category"] == category and (region is None or
                region[0] <= center[0] <= region[2] and region[1] <= center[1] <= region[3]):
            selected.append(obj)
    if len(selected) > corpus.ANSWER_SCHEMA["properties"]["objects"]["maxItems"]:
        return {"status": "unresolved", "reason": "Inventory exceeds bounded answer capacity"}
    value = len(selected) if kind == "count" else category
    return {"status": "candidate", "answer": corpus.answer(kind, category, value, coverage, selected),
            "inventory": {"status": "candidate", "objects": selected, "value": len(selected),
                          "recognition_completeness_verified": False}}


def predict(row, packet, detector):
    from PIL import Image

    context = row["context"]
    request = grounding.parse_request(context)
    if context["source_id"] != row["source_id"] or request["kind"] != row["task"]:
        raise ValueError("Public source or task differs from packet row")
    source = env.safe_file(packet, row["source"]).read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != context["source_image_sha256"]:
        raise ValueError("Source image digest differs from registration")
    with Image.open(io.BytesIO(source)) as original:
        if list(original.size) != context["image_size"]:
            raise ValueError("Source image dimensions differ from registration")
        image = original.convert("RGB")
    if context["source_kind"] == RENDER_KIND and context["coverage"] == "rendered_publisher_geometry":
        observations = palette_observations(image)
    elif context["source_kind"] == "publisher_CAD_raster" and detector is not None:
        observations = detector.observe(image, digest)
    else:
        return {"status": "unresolved", "reason": "No enabled reader for this source",
                "source_image_sha256": digest}
    result = answer_request(request, observations, context["coverage"])
    result.update(reader=observations.reader, source_image_sha256=digest)
    return result


def run_packet(packet_dir, out_dir, *, cad_bundle=None):
    env.remote_guard()
    packet_dir, out_dir = Path(packet_dir), Path(out_dir)
    manifest = packet_dir / "inputs.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    rows = data["inputs"]
    if (data["protocol"] != grounding.PROTOCOL or data["phase"] != "A"
            or data["heldout_gold_included"] is not False or len(rows) != 16
            or len({row["id"] for row in rows}) != len(rows)
            or any(row["split"] != "validation" for row in rows)):
        raise ValueError("Expected the 16 public Phase A development inputs")
    detector = CadDetector(cad_bundle) if cad_bundle is not None else None
    out_dir.mkdir(parents=True, exist_ok=False)
    pending = out_dir / "predictions.partial"
    with pending.open("x", encoding="utf-8") as stream:
        for row in rows:
            start = time.monotonic()
            try:
                result = predict(row, packet_dir, detector)
            except Exception as exc:
                result = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}
            result.update(id=row["id"], seconds=time.monotonic() - start)
            if result["seconds"] > 45:
                result = {"id": row["id"], "seconds": result["seconds"], "status": "timeout"}
            stream.write(corpus.canonical(result) + "\n")
    output = out_dir / "predictions.jsonl"
    pending.replace(output)
    receipt = {"protocol": PROTOCOL, "status": "predictions_closed", "cases": len(rows),
               "paid_spend_eur": 0, "qualified": False, "cad_checkpoint": CAD_CHECKPOINT if detector else None,
               "code_sha256": env.digest(Path(__file__)), "inputs_sha256": env.digest(manifest),
               "predictions_sha256": env.digest(output)}
    env.dump(out_dir / "receipt.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cad-bundle", type=Path)
    args = parser.parse_args()
    print(json.dumps(run_packet(args.packet, args.out, cad_bundle=args.cad_bundle)))
