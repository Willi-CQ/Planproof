"""Private CPU development probe for CAD symbol spotting using labeled training crops."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from tools import free_agent_environment as env
from tools import free_agent_grounding as g
from tools import free_agent_real_data as corpus
from tools.free_agent_specialist import Observations, answer_request
from tools.free_agent_train import bbox_iou

PROTOCOL = "cad-exemplar-dev-a-v1"
PREPARED_SHA = "45d8a216ab51b358a2e66e4e5ff4ff0a94e4bc865e36cf5a2c2a809bfbb43ace"
PACKET_SHA = "d065b43927592c7642f6735e8ef6e7380f295b667ed2d9087f9938fcd63669f4"
BASELINE_SHA = "f12394e29c38b44a3d69dd8a0916657752a3eccc3757b6b5753b7186c692c8e6"
DETECTION_THRESHOLD = .72
NMS_IOU = .35
SOURCE_LIMIT = 8
LONG_SIDE = 896
SCALES = (.8, 1., 1.25)


def only_mount(relative):
    matches = list(Path("/kaggle/input").rglob(relative))
    if len(matches) != 1:
        raise ValueError(f"Expected one mount for {relative}")
    return matches[0]


def image_plane(image):
    # Preserve thin CAD lines when reducing resolution. Both black and colored
    # strokes become dark ink relative to the white page.
    rgb = np.array(image.convert("RGB"), dtype=np.uint8)
    return 255 - rgb.min(axis=2)


def exemplar_choices(bank, classes, groups):
    allowed, held = set(groups["training"]), set(groups["A"]) | set(groups["B"]) | set(groups["excluded_old"])
    if allowed & held:
        raise ValueError("Training and inspected source families intersect")
    available = {label: [] for label in classes}
    for row in bank:
        if row["dataset"] != "FloorPlanCAD" or row["task"] not in ("classify", "locate"):
            continue
        if row["split"] != "train" or row["group_id"] not in allowed:
            raise ValueError("CAD exemplar outside the registered training groups")
        for obj in row["target"]["objects"]:
            if obj["category"] in available:
                fingerprint = g.sha([row["id"], obj["bbox"]])
                available[obj["category"]].append((fingerprint, row, obj["bbox"]))
    return available


def extract_templates(prepared, receipt, choices):
    templates = {}
    for label, examples in choices.items():
        kept, used = [], set()
        for _, row, box in sorted(examples, key=lambda r: r[0]):
            if row["group_id"] in used:
                continue
            path = row["images"][0]
            source = env.safe_file(prepared, path)
            if env.digest(source) != receipt["files"][path]:
                raise ValueError("Training crop changed")
            with Image.open(source) as image:
                bounds = g.pixel_bounds(box, image.size)
                crop = image_plane(image.crop(bounds))
            h, w = crop.shape
            if min(h, w) < 3 or crop.std() < 12:
                continue
            used.add(row["group_id"])
            kept.append((crop, max(row["view"]["source_image_size"])))
            if len(kept) == SOURCE_LIMIT:
                break
        templates[label] = kept
    return templates


def locate(image, templates, label, deadline):
    orig_w, orig_h = image.size
    factor = min(1., LONG_SIDE / max(image.size))
    w, h = round(orig_w * factor), round(orig_h * factor)
    canvas = cv2.resize(image_plane(image), (w, h), interpolation=cv2.INTER_AREA)
    proposals = []
    for template, source_side in templates:
        for rotation in range(4):
            rotated = np.rot90(template, rotation)
            for scale in SCALES:
                if time.monotonic() > deadline:
                    raise TimeoutError("CAD query exceeded its 45 second development budget")
                size = max(w, h) * scale / source_side
                tw, th = round(rotated.shape[1] * size), round(rotated.shape[0] * size)
                if min(th, tw) < 3 or tw > w or th > h:
                    continue
                patch = cv2.resize(rotated, (tw, th), interpolation=cv2.INTER_AREA)
                if patch.std() < 12:
                    continue
                surface = cv2.matchTemplate(canvas, patch, cv2.TM_CCOEFF_NORMED)
                peaks = (surface >= DETECTION_THRESHOLD) & (surface == cv2.dilate(surface, np.ones((3, 3), np.uint8)))
                ys, xs = np.nonzero(peaks)
                # Any larger inventory exceeds the bounded question contract.
                # Do not turn an incomplete search into a count.
                if len(xs) > 128:
                    raise ValueError("One search returned more than 128 peaks")
                for x, y in zip(xs.tolist(), ys.tolist()):
                    proposals.append((float(surface[y, x]), corpus.norm_box([x, y, x+tw, y+th], w, h)))
    retained = []
    for _, box in sorted(proposals, key=lambda item: (-item[0], item[1])):
        if all(bbox_iou(box, obj["bbox"]) < NMS_IOU for obj in retained):
            retained.append({"category": label, "bbox": box})
    return retained


def run():
    env.remote_guard()
    cv2.setNumThreads(1)
    prepared = only_mount("grounding-v2-prepared/receipt.json").parent
    if env.digest(prepared / "receipt.json") != PREPARED_SHA:
        raise ValueError("Wrong crop-bank preparation")
    receipt = json.loads((prepared / "receipt.json").read_text())

    def checked(relative):
        source = env.safe_file(prepared, relative)
        if env.digest(source) != receipt["files"][relative]:
            raise ValueError(f"Prepared bytes differ for {relative}")
        return source

    packet = checked("packet-A/inputs.json")
    if env.digest(packet) != PACKET_SHA:
        raise ValueError("Changed Phase A packet")
    rows = json.loads(packet.read_text())["inputs"]
    baseline = only_mount("palette-dev/predictions.jsonl")
    if env.digest(baseline) != BASELINE_SHA:
        raise ValueError("Changed palette predictions")
    previous = [json.loads(line) for line in baseline.read_text().splitlines()]
    if len(rows) != 16 or [r["id"] for r in rows] != [r["id"] for r in previous]:
        raise ValueError("Expected 16 paired rows")
    cad_queries = {r["id"]: g.parse_request(r["context"]) for r in rows
                   if r["dataset"] == "FloorPlanCAD" and r["task"] in ("count", "locate")}
    classes = {query["category"] for query in cad_queries.values()}
    if len(cad_queries) != 4:
        raise ValueError("Expected four free CAD development tasks")
    bank = [json.loads(line) for line in checked("bank/all.jsonl").read_text().splitlines()]
    groups = json.loads(checked("source-groups.json").read_text())
    templates = extract_templates(prepared, receipt, exemplar_choices(bank, classes, groups))
    predictions = []
    for row, old in zip(rows, previous):
        if row["id"] not in cad_queries:
            predictions.append(old)
            continue
        start = time.monotonic()
        source = env.safe_file(packet.parent, row["source"])
        digest = env.digest(source)
        if digest != row["context"]["source_image_sha256"]:
            raise ValueError("Native test raster changed")
        query = cad_queries[row["id"]]
        label = query["category"]
        try:
            if not templates[label]:
                result = {"status": "unresolved", "reason": "No usable training exemplar for requested class"}
            else:
                with Image.open(source) as image:
                    if list(image.size) != row["context"]["image_size"]:
                        raise ValueError("Registered native dimensions differ")
                    objects = locate(image, templates[label], label, start + 45)
                result = answer_request(query, Observations(PROTOCOL, {label}, objects), row["context"]["coverage"])
        except TimeoutError as exc:
            result = {"status": "timeout", "reason": str(exc)}
        except (ValueError, cv2.error) as exc:
            result = {"status": "unresolved", "reason": str(exc)}
        seconds = time.monotonic() - start
        if seconds > 45:
            result = {"status": "timeout", "reason": "45 second development budget exceeded"}
        result.update(id=row["id"], reader=PROTOCOL, source_image_sha256=digest,
                      category=label, training_template_count=len(templates[label]), seconds=seconds)
        predictions.append(result)
    out = Path("/kaggle/working/cad-spot")
    out.mkdir()
    file = out / "predictions.jsonl"
    file.write_text("".join(corpus.canonical(r) + "\n" for r in predictions), encoding="utf-8")
    env.dump(out / "receipt.json", dict(protocol=PROTOCOL, status="predictions_closed", cases=len(rows),
             inputs_sha256=PACKET_SHA, predictions_sha256=env.digest(file), palette_sha256=BASELINE_SHA,
             exemplars={k: len(v) for k, v in templates.items()}, threshold=DETECTION_THRESHOLD,
             nms_iou=NMS_IOU, canvas=LONG_SIDE, scales=SCALES, rotations=[0, 90, 180, 270],
             cad_cases=4, budget_seconds_per_case=45, paid_spend_eur=0, qualified=False))


if __name__ == "__main__":
    run()
