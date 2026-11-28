"""Measure complete room inventories without delivering points, text, or gold to the readers."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from shapely.affinity import affine_transform
from shapely.geometry import Point, Polygon

from junction_room_ml import JunctionRoomML
from room_recognition_eval import COHORT, HABS_REFERENCES, ROOT
from room_trace_cvc import annotations


TAKEOFF_COMMIT = "fa8c3a961cd716b4e22dfddcabbba7ec787ac3f3"
HIT_IOU = .75
TAKEOFF_MAX_SIDE = 1600


def takeoff_rooms(image):
    from takeoff_vision import rooms, walls
    from takeoff_vision.preprocess import binarize, deskew, despeckle, estimate_skew_deg

    scaled = image.convert("L")
    scaled.thumbnail((TAKEOFF_MAX_SIDE, TAKEOFF_MAX_SIDE), Image.Resampling.LANCZOS)
    ink = binarize(np.asarray(scaled))
    angle = estimate_skew_deg(ink)
    binary = despeckle(deskew(ink, angle))
    segments = walls.merge_collinear(walls.detect_segments(binary))
    graph = walls.build_graph(segments, binary)
    closed = walls.close_openings(binary, walls.median_wall_thickness_px(graph))
    width, height = scaled.size
    transform = cv2.getRotationMatrix2D((width / 2, height / 2), angle if abs(angle) >= .05 else 0, 1)
    transform = np.diag([image.width / width, image.height / height]) @ cv2.invertAffineTransform(transform)
    a, b, xoff = transform[0]
    d, e, yoff = transform[1]
    return [affine_transform(Polygon([(point.x, point.y) for point in room.polygon]), [a, b, d, e, xoff, yoff])
            for room in rooms.segment_rooms(closed)]


def junction_rooms(model, image):
    return [Polygon(room["polygon"], room["holes"]) for room in model.infer(image).rooms]


def boundary_f1(prediction, reference, tolerance):
    proposed, actual = prediction.boundary, reference.boundary
    precision = proposed.intersection(actual.buffer(tolerance)).length / proposed.length
    recall = actual.intersection(proposed.buffer(tolerance)).length / actual.length
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def score_inventory(shapes, gold, tolerance):
    proposals = [shape for shape in shapes if shape.is_valid and shape.area > 0]
    common = np.array([[p.intersection(r).area for r in gold] for p in proposals]).reshape(len(proposals), len(gold))
    predicted_areas = np.array([p.area for p in proposals])[:, None]
    reference_areas = np.array([r.area for r in gold])
    iou = common / (predicted_areas + reference_areas - common)
    eligible = iou >= HIT_IOU
    indexes = linear_sum_assignment(eligible * (min(iou.shape) + 1) + iou, maximize=True)
    scores = [boundary_f1(proposals[p], gold[r], tolerance) for p, r in zip(*indexes) if eligible[p, r]]
    return {"reference_rooms": len(gold), "proposed": len(shapes), "invalid": len(shapes) - len(proposals),
            "matched": len(scores), "matched_boundary_f1": scores,
            "merged_proposals": int(np.count_nonzero((common >= .20 * reference_areas).sum(axis=1) >= 2)),
            "split_references": int(np.count_nonzero(((common >= .20 * reference_areas) &
                                                       (common >= .50 * predicted_areas)).sum(axis=0) >= 2))}


def score_witnesses(shapes, room):
    valid = [shape for shape in shapes if shape.is_valid and shape.area > 0]
    center = Point(room["inside"]["center"])
    covering = [shape for shape in valid if shape.covers(center)]
    values = [{"inside_missing": [key for key, point in room["inside"].items() if not shape.covers(Point(point))],
               "outside_covered": [key for key, point in room["outside"].items() if shape.covers(Point(point))]}
              for shape in covering]
    report = {"proposed": len(shapes), "covering_center_after_inference": values}
    if "polygon" in room:
        gold = Polygon(room["polygon"])
        report["best_iou"] = max((shape.intersection(gold).area / shape.union(gold).area for shape in valid), default=0.)
    return report


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def summarize(sheets):
    totals = {key: sum(sheet[key] for sheet in sheets) for key in (
        "reference_rooms", "proposed", "invalid", "matched", "merged_proposals", "split_references")}
    scores = [score for sheet in sheets for score in sheet["matched_boundary_f1"]]
    totals["inventory_f1"] = 2 * totals["matched"] / (totals["reference_rooms"] + totals["proposed"])
    totals["median_boundary_f1_among_matched"] = median(scores) if scores else None
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cvc", type=Path, required=True)
    parser.add_argument("--takeoff", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    version = subprocess.check_output(["git", "-C", str(args.takeoff), "rev-parse", "HEAD"], text=True).strip()
    if version != TAKEOFF_COMMIT:
        raise ValueError(f"Takeoff source differs from {TAKEOFF_COMMIT}")
    sys.path.insert(0, str(args.takeoff / "src"))
    manifest = json.loads(COHORT.read_bytes())
    if digest(args.cvc) != manifest["archive_sha256"]:
        raise ValueError("CVC-FP source differs from the fixed cohort")

    model = JunctionRoomML.from_workspace(ROOT, threads=1)
    readers = {"takeoff": takeoff_rooms, "junction_global": lambda image: junction_rooms(model, image)}
    cvc = {name: {} for name in readers}
    with ZipFile(args.cvc) as archive:
        for entry in manifest["cohort"]:
            image, rooms = annotations(archive, entry["name"])
            with image:
                gold = [shape for _, shape in rooms if shape.is_valid and shape.area > 0]
                tolerance = max(2, round(max(image.size) * .002))
                for name, read in readers.items():
                    record = score_inventory(read(image), gold, tolerance)
                    cvc[name][entry["name"]] = {"boundary_tolerance_px": tolerance, **record}
            print(entry["name"], flush=True)

    habs = {name: {} for name in readers}
    catalogue = {entry["id"]: entry for entry in json.loads((ROOT / "research_notes/broad_pilot/sheets.json").read_bytes())}
    for sheet_id, ref in json.loads(HABS_REFERENCES.read_bytes())["sheets"].items():
        original = ROOT / catalogue[sheet_id]["path"]
        if digest(original) != ref["sha256"]:
            raise ValueError(f"HABS witness frame mismatch for {sheet_id}")
        with Image.open(original) as image:
            for name, read in readers.items():
                proposals = read(image)
                habs[name][sheet_id] = {room["id"]: score_witnesses(proposals, room) for room in ref["rooms"]}
        print(sheet_id, flush=True)

    args.out.write_text(json.dumps({"takeoff_commit": version, "takeoff_max_side_px": TAKEOFF_MAX_SIDE,
                                   "cohort_sha256": digest(COHORT), "habs_witness_sha256": digest(HABS_REFERENCES),
                                   "match_threshold": HIT_IOU, "cvc": cvc,
                                   "summary": {name: summarize(list(sheets.values())) for name, sheets in cvc.items()},
                                   "habs": habs}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
