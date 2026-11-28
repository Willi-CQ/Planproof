"""Compare point-selected room contours on the frozen, second CVC-FP cohort."""

import argparse
from collections import Counter
from functools import cache
from hashlib import file_digest, sha256
from importlib import import_module
import json
import math
from pathlib import Path, PurePosixPath
from statistics import median
import subprocess
import time
from types import ModuleType
from zipfile import ZipFile

from PIL import Image
from shapely.geometry import Point, Polygon
from shapely.ops import polylabel

from room_trace_cvc import annotations, boundary_iou


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
COHORT = HERE / "room_recognition_eval_cohort.json"
HABS_REFERENCES = HERE / "room_recognition_eval_habs.json"
LEGACY_COMMIT = "c59614e"
HIT_IOU = .75
MERGE_SHARE = .20


def legacy_factory(image):
    """Build the exact deployed c59614e geometry engine once for this sheet."""
    engine = _legacy_engine()(image)

    def predict(anchor):
        trace, = engine.inspect([(anchor, "", "selection")], [], "en")
        shape = next((mark for mark in trace["marks"] if mark["kind"] in {"area", "outline"}), {})
        return {"status": trace["status"], "polygon": shape.get("polygon"), "holes": shape.get("holes", [])}

    return predict


def native_factory(image):
    """Ablate model and whole-sheet proposals while keeping the actual native reader."""
    from room_local_pixels import NativeRoomReader

    engine = NativeRoomReader(image)

    def predict(anchor):
        report = engine.inspect(anchor)
        return {**report, "method": "native"}

    return predict


def junction_factory(image):
    """Use the best mask at the point, preferring the calibrated global view."""
    views = []
    for prediction in _junction_model().infer_layout(image):
        pairs = [(Polygon(room["polygon"], room.get("holes", [])), room) for room in prediction.rooms]
        selected = [(poly, room) for poly, room in pairs if poly.is_valid and poly.area > 0]
        views.append(sorted(selected, key=lambda pair: pair[1]["score"], reverse=True))

    def predict(anchor):
        point = Point(anchor)
        for i, candidates in enumerate(views):
            for poly, room in candidates:
                if poly.covers(point):
                    return {"status": "proposal", "method": "junction" if not i else "junction_crop",
                            "polygon": room["polygon"], "holes": room.get("holes", [])}
        return {"status": "unresolved", "polygon": None}

    return predict


def evaluate(archive_path, predictor_factory, *, cohort_path=COHORT, progress=None):
    cohort_path = Path(cohort_path)
    manifest_data = cohort_path.read_bytes()
    manifest = json.loads(manifest_data)
    archive_path = Path(archive_path)
    with archive_path.open("rb") as stream:
        archive_hash = file_digest(stream, "sha256").hexdigest()
    if archive_hash != manifest["archive_sha256"]:
        raise ValueError("Archive differs from the frozen CVC-FP source")
    per_sheet = {}
    with ZipFile(archive_path) as archive:
        for entry in manifest["cohort"]:
            name = entry["name"]
            stem = "ImagesGT/" + name
            raster, = [p for p in archive.namelist() if PurePosixPath(p).with_suffix("").as_posix() == stem]
            svg, = [p for p in archive.namelist() if p.startswith(stem + "_gt_") and p.endswith(".svg")]
            for path, key in ((raster, "raster_sha256"), (svg, "svg_sha256")):
                if sha256(archive.read(path)).hexdigest() != entry[key]:
                    raise ValueError(f"Frozen sheet mismatch for {path}")
            image, gold = annotations(archive, name)
            with image:
                start = time.perf_counter()
                predict = predictor_factory(image)
                setup = time.perf_counter() - start
                cases = _score_sheet(predict, gold, image.size)
                sheet = {"size": list(image.size), "setup_seconds": round(setup, 3),
                         "seconds": round(time.perf_counter() - start, 3), "summary": summarize(cases), "cases": cases}
                per_sheet[name] = sheet
                if progress:
                    progress(name, sheet)
    all_cases = [case for sheet in per_sheet.values() for case in sheet["cases"]]
    return {"cohort_sha256": sha256(manifest_data).hexdigest(), "archive_sha256": archive_hash,
            "summary": summarize(all_cases), "sheets": per_sheet}


def summarize(cases):
    eligible = [case for case in cases if case["status"] != "invalid_reference"]
    emitted = [case for case in eligible if case["emitted"]]
    valid = [case for case in emitted if "iou" in case]
    hit = [case for case in valid if case["iou"] >= HIT_IOU]
    recall, precision = _fraction(len(hit), len(eligible)), _fraction(len(hit), len(emitted))
    return {
        "eligible": len(eligible), "invalid_reference": len(cases) - len(eligible),
        "emitted": len(emitted), "valid_estimates": len(valid), "correct_at_075": len(hit),
        "precision_at_075": precision, "recall_at_075": recall,
        "f1_at_075": _fraction(2 * len(hit), len(eligible) + len(emitted)),
        "coverage": _fraction(len(emitted), len(eligible)),
        "adjacent_room_overlaps": sum(bool(case["spans_other_rooms"]) for case in valid),
        "exclusive_room_overlaps": sum(bool(case["spans_nonoverlapping_room_parts"]) for case in valid),
        "adjacent_room_overlaps_on_correct": sum(bool(case["spans_other_rooms"]) for case in hit),
        "median_boundary_iou_emitted": median(case["boundary_iou"] for case in valid) if valid else None,
        "median_area_error_emitted": median(case["area_error"] for case in valid) if valid else None,
        "statuses": dict(Counter(case["status"] for case in cases)),
        "emitted_by_method": dict(Counter(case["method"] for case in emitted if "method" in case)),
        "correct_by_method": dict(Counter(case["method"] for case in hit if "method" in case)),
        "oracle_candidate_hits": sum(max(case.get("iou", 0), case.get("candidate_oracle_iou", 0)) >= HIT_IOU
                                     for case in eligible),
    }


def compare(base, test):
    """Compare only identical original frames and reference anchors."""
    if (base["cohort_sha256"] != test["cohort_sha256"] or base["archive_sha256"] != test["archive_sha256"]
            or base["sheets"].keys() != test["sheets"].keys()):
        raise ValueError("Unpaired results")
    transitions = Counter()
    per_sheet = {}
    for name, old_sheet in base["sheets"].items():
        new_sheet = test["sheets"][name]
        sheet_transitions = Counter()
        for old, new in zip(old_sheet["cases"], new_sheet["cases"], strict=True):
            if (old["id"], old.get("anchor")) != (new["id"], new.get("anchor")):
                raise ValueError(f"Unpaired anchors on {name}")
            if old["status"] == "invalid_reference":
                continue
            before, after = old.get("iou", 0) >= HIT_IOU, new.get("iou", 0) >= HIT_IOU
            outcome = "retained_hit" if before and after else "regression" if before else "gain" if after else "retained_miss"
            sheet_transitions[outcome] += 1
        transitions.update(sheet_transitions)
        per_sheet[name] = dict(sheet_transitions)
    differences = [data.get("gain", 0) - data.get("regression", 0) for data in per_sheet.values()]
    nonzero = [delta for delta in differences if delta]
    threshold = abs(sum(nonzero))
    signed_sums = Counter({0: 1})
    for delta in nonzero:
        next_sums = Counter()
        for subtotal, count in signed_sums.items():
            next_sums[subtotal + delta] += count
            next_sums[subtotal - delta] += count
        signed_sums = next_sums
    as_extreme = sum(count for subtotal, count in signed_sums.items() if abs(subtotal) >= threshold)
    return {"transitions": dict(transitions), "per_sheet": per_sheet,
            "sheets_with_more_hits": sum(delta > 0 for delta in differences),
            "sheets_with_fewer_hits": sum(delta < 0 for delta in differences),
            "sheet_signflip_two_sided_p": as_extreme / (2**len(nonzero)),
            "sheet_signflip_note": "Exploratory paired sign-flip over sheet counts. Anonymous building and dependence remain unverified."}


def evaluate_habs(predictor_factory, *, project_root=ROOT):
    """Check clear-floor and label anchors against manual witnesses on the HABS examples."""
    project_root = Path(project_root)
    catalogue_path = project_root / "research_notes/broad_pilot/sheets.json"
    catalogue = {entry["id"]: entry for entry in json.loads(catalogue_path.read_bytes())}
    annotations_data = HABS_REFERENCES.read_bytes()
    references = json.loads(annotations_data)["sheets"]
    results = {}
    for sheet_id, reference in references.items():
        original = project_root / catalogue[sheet_id]["path"]
        with original.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != reference["sha256"]:
                raise ValueError(f"HABS witness frame mismatch for {sheet_id}")
        with Image.open(original) as image:
            if list(image.size) != reference["size"]:
                raise ValueError(f"HABS witness size mismatch for {sheet_id}")
            predict = predictor_factory(image)
            for room in reference["rooms"]:
                for anchor_type in ("label_anchor", "clear_floor_anchor"):
                    anchor = room[anchor_type]
                    report = predict(anchor.copy())
                    case = {"status": report["status"], "anchor": anchor, "emitted": report.get("polygon") is not None}
                    if case["emitted"]:
                        poly = _checked_polygon(report["polygon"], report.get("holes", []), Point(anchor), *image.size)
                        if poly is None:
                            case["status"] = "invalid_prediction"
                        else:
                            case["inside_witness_missing"] = [key for key, point in room["inside"].items()
                                                                if not poly.covers(Point(point))]
                            case["outside_witness_covered"] = [key for key, point in room["outside"].items()
                                                                if poly.covers(Point(point))]
                            if "polygon" in room:
                                gold = Polygon(room["polygon"])
                                case["iou"] = poly.intersection(gold).area / poly.union(gold).area
                    results[f"{sheet_id}/{room['id']}/{anchor_type}"] = case
    return {"witness_sha256": sha256(annotations_data).hexdigest(), "cases": results}


def _score_sheet(predict, gold, image_size):
    references = [(room_id, poly) for room_id, poly in gold if poly.is_valid and poly.area > 0]
    width, height = image_size
    tolerance = max(2, round(.004 * max(image_size)))
    results = []
    for room_id, target in gold:
        if not target.is_valid or target.area <= 0:
            results.append({"id": room_id, "status": "invalid_reference", "emitted": False})
            continue
        point = polylabel(target, tolerance=2)
        anchor = [point.x, point.y]
        report = predict(anchor.copy())
        ring = report.get("polygon")
        case = {"id": room_id, "anchor": anchor, "status": report["status"], "emitted": ring is not None}
        if report.get("method"):
            case["method"] = report["method"]
        alternatives = []
        for proposal in report.get("candidates", []):
            geometry = proposal.get("mark", proposal)
            if geometry.get("polygon") is None:
                continue
            alternative = _checked_polygon(geometry["polygon"], geometry.get("holes", []), point, width, height)
            if alternative is not None:
                overlap = alternative.intersection(target).area
                alternatives.append(overlap / (alternative.area + target.area - overlap))
        if alternatives:
            case["candidate_oracle_iou"] = max(alternatives)
        if ring is not None:
            shape = _checked_polygon(ring, report.get("holes", []), point, width, height)
            if shape is None:
                case.update(status="invalid_prediction", predictor_status=report["status"])
            else:
                overlap = shape.intersection(target).area
                misses = [(other_id, poly) for other_id, poly in references if other_id != room_id]
                case.update(iou=overlap / (shape.area + target.area - overlap),
                            boundary_iou=boundary_iou(shape, target, tolerance),
                            area_error=abs(shape.area / target.area - 1),
                            spans_other_rooms=[other for other, poly in misses if shape.intersection(poly).area >= MERGE_SHARE * poly.area],
                            spans_nonoverlapping_room_parts=[other for other, poly in misses
                                                             if shape.intersection(poly).difference(target).area >= MERGE_SHARE * poly.area])
        results.append(case)
    return results


def _checked_polygon(shell, holes, anchor, width, height):
    try:
        for ring in (shell, *holes):
            if len(ring) < 3 or any(not (math.isfinite(x) and math.isfinite(y) and 0 <= x <= width and 0 <= y <= height)
                                    for x, y in ring):
                return None
        shape = Polygon(shell, holes)
    except (TypeError, ValueError):
        return None
    return shape if shape.is_valid and shape.area > 0 and shape.covers(anchor) else None


def _fraction(numerator, denominator):
    return numerator / denominator if denominator else None


@cache
def _legacy_engine():
    pinned = f"{LEGACY_COMMIT}:room_trace.py"
    data = (HERE / "legacy_room_trace.py").read_bytes()
    legacy = ModuleType("legacy_room_trace")
    legacy.__file__ = str(HERE / "room_trace.py")
    exec(compile(data, pinned, "exec"), legacy.__dict__)
    return legacy.SheetWalls


@cache
def _junction_model():
    from junction_room_ml import JunctionRoomML

    return JunctionRoomML.from_workspace(ROOT, threads=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--factory", help="Production predictor factory as module:name. Defaults to the pinned previous pipeline.")
    parser.add_argument("--compare", type=Path, help="JSON output of a prior run using the same cohort")
    parser.add_argument("--habs", action="store_true", help="Use the three HABS witness sheets instead of CVC-FP.")
    parser.add_argument("--cohort", type=Path, help="External evaluation cohort JSON; drawings and labels are not bundled")
    parser.add_argument("--habs-references", type=Path, help="External original-drawing reference manifest")
    args = parser.parse_args()
    global COHORT, HABS_REFERENCES
    if args.cohort:
        COHORT = args.cohort
    if args.habs_references:
        HABS_REFERENCES = args.habs_references
    if args.factory:
        module, name = args.factory.split(":", 1)
        factory = getattr(import_module(module), name)
    else:
        factory = legacy_factory

    def print_sheet(name, result):
        s = result["summary"]
        print(name, f"{s['correct_at_075']}/{s['eligible']} correct", f"{s['emitted']} outlined",
              f"{s['adjacent_room_overlaps']} overlaps", f"{result['seconds']:.1f} s", flush=True)

    if args.habs and args.compare:
        parser.error("--compare is for the CVC-FP cohort only")
    if not args.habs and args.archive is None:
        parser.error("Provide the original CVC-FP zip or --habs")
    result = evaluate_habs(factory) if args.habs else evaluate(args.archive, factory, progress=print_sheet)
    result.update(factory=args.factory or f"{LEGACY_COMMIT}:SheetWalls")
    if args.compare:
        result["compared_to"] = compare(json.loads(args.compare.read_bytes()), result)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["cases"] if args.habs else result["summary"]))


if __name__ == "__main__":
    main()
