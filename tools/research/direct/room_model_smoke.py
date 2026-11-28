"""Run the published FloorPlanNet-Lite model on two known archive plans."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import Point, Polygon


MODEL_SHA256 = "8d6fbe7e58b9866001475e2e77c625f8f57384309ac6fcb93b92c4767d1714d4"
SHEETS = {
    "S01": (
        (1620, 1950, 2980, 4860),
        {"office_north": (2740, 4090), "office_south": (2540, 4495), "shop": (2250, 3600)},
    ),
    "S03": (
        (1290, 565, 5740, 3820),
        {
            "watch": (3980, 2630), "porch": (5100, 2760), "mess": (3070, 2700),
            "engine_1": (3980, 1345), "engine_2": (2020, 2290),
        },
    ),
}


def overlay(im, geometry, polygons, probes, offset):
    preview = im.copy()
    preview.thumbnail((1200, 1000))
    scale_x = preview.width / im.width
    scale_y = preview.height / im.height
    canvas = preview.convert("RGBA")
    layer = Image.new("RGBA", canvas.size)
    draw = ImageDraw.Draw(layer)
    for room in geometry.rooms:
        fill = (0, 116, 106, 64)
        edge = (0, 79, 73, 235)
        if not polygons[room.id].is_valid:
            fill = (190, 70, 28, 55)
            edge = (170, 50, 19, 235)
        rings = [room.polygon, *room.holes]
        rings = [[(x * scale_x, y * scale_y) for x, y in ring] for ring in rings]
        draw.polygon(rings[0], fill=fill, outline=edge, width=2)
        for hole in rings[1:]:
            draw.polygon(hole, fill=(0, 0, 0, 0), outline=edge, width=2)
    for x, y in probes.values():
        x = (x - offset[0]) * scale_x
        y = (y - offset[1]) * scale_y
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(179, 47, 22, 245), outline="white")
    return Image.alpha_composite(canvas, layer).convert("RGB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True, help="Unpacked FloorPlanNet source at 9987ced")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    upstream = args.upstream.resolve()
    weights = upstream / "web/public/models/floorplannet_lite.onnx"
    if hashlib.sha256(weights.read_bytes()).hexdigest() != MODEL_SHA256:
        raise SystemExit("The model does not match the pinned FloorPlanNet-Lite release.")
    sys.path.insert(0, str(upstream))
    from floorplannet.inference.predictor import OnnxPredictor, PredictorConfig
    from floorplannet.vectorize import vectorize

    manifest_path = Path(__file__).resolve().parents[1] / "sheets.json"
    manifest = {s["id"]: s for s in json.loads(manifest_path.read_text(encoding="utf-8"))}
    repo = manifest_path.parents[2]
    checks = [("control", upstream / "web/public/samples/plan-1.png", None, {}, 512)]
    for sheet_id, (crop, probes) in SHEETS.items():
        source = manifest[sheet_id]
        path = repo / source["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
            raise SystemExit(f"The input does not match {sheet_id} in the source manifest.")
        checks.extend((
            (sheet_id + "-full", path, None, probes, 2048),
            (sheet_id + "-crop", path, crop, probes, 2048),
        ))

    args.out.mkdir(parents=True, exist_ok=True)
    predictor = OnnxPredictor(str(weights), 5, providers=["CPUExecutionProvider"])
    results = {}
    for name, path, crop, probes, max_side in checks:
        with Image.open(path) as source:
            im = source.convert("RGB")
        if crop:
            im = im.crop(crop)
        offset = crop[:2] if crop else (0, 0)
        predictor.cfg = PredictorConfig(max_side=max_side, batch_tiles=1)
        probs, _ = predictor.predict_proba(np.asarray(im))
        labels = probs.argmax(0).astype(np.uint8)
        geometry = vectorize(labels, image_size=im.size)
        polygons = {r.id: Polygon(r.polygon, r.holes) for r in geometry.rooms}
        valid_polygons = {room_id: poly for room_id, poly in polygons.items() if poly.is_valid}
        membership = {
            label: [room_id for room_id, poly in valid_polygons.items()
                    if poly.covers(Point(x - offset[0], y - offset[1]))]
            for label, (x, y) in probes.items()
        }
        stats = {
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "crop": crop,
            "size_px": im.size,
            "working_size_px": [labels.shape[1], labels.shape[0]],
            "summary": geometry.summary(),
            "probe_membership_in_valid_polygons": membership,
            "valid_polygons": len(valid_polygons),
            "largest_area_ratio": round(max((p.area for p in polygons.values()), default=0) / (im.width * im.height), 4),
        }
        (args.out / f"{name}.json").write_text(geometry.to_json(), encoding="utf-8")
        overlay(im, geometry, polygons, probes, offset).save(args.out / f"{name}-rooms.jpg", quality=88)
        results[name] = stats
        print(name, json.dumps(stats), flush=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
