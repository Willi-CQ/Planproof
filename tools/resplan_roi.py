"""Fit or run the ResPlan region classifier in a standalone Python environment.

predict accepts a raster and a user-supplied region. Coordinates default to
normalized x0 y0 x1 y1 in 0..1000. Use --units pixels for pixel edges.

fit accepts UTF-8 JSON Lines. The compact format requires image (relative file
path), bbox (normalized coordinates), label, group_id and split ("train").
Example: {"image":"plan.png","bbox":[50,100,200,400],"label":"bedroom",
"group_id":"plan-001","split":"train"}. A complete original PlanProof crop
bank/all.jsonl can also be supplied with --image-root pointing to its parent
dataset directory. In that format only ResPlan classification rows enter fit.
"""
from __future__ import annotations

import argparse
from contextlib import suppress
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import warnings

import numpy as np
from PIL import Image

if __package__:
    from .free_agent_roi_specialist import FEATURE_VERSION, features, load_model, predict
else:
    from free_agent_roi_specialist import FEATURE_VERSION, features, load_model, predict


DATASET = "ResPlan"
SEED = 20261120


def normalized_box(box, width, height, units):
    if (not isinstance(box, (list, tuple)) or len(box) != 4
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in box)):
        raise ValueError("Expected four finite region coordinates")
    if units == "pixels":
        box = [v * 1000 / axis for v, axis in zip(box, (width, height, width, height))]
    if not (0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000):
        raise ValueError("The region must have positive area and lie inside the raster")
    return list(box)


def read_model(path):
    model = load_model(path)
    if str(model["dataset"]) != DATASET:
        raise ValueError("Expected a ResPlan weight file")
    classes = model["classes"]
    if (classes.ndim != 1 or len(classes) < 2 or classes.dtype.kind != "U"
            or len(set(classes)) != len(classes) or any(not label.strip() for label in classes)):
        raise ValueError("The weight file contains invalid class names")
    if not all(np.all(np.isfinite(model[k])) for k in ("coef", "intercept")):
        raise ValueError("The weight file contains non-finite parameters")
    return model


def predict_region(args):
    model = read_model(args.model)
    with Image.open(args.image) as image:
        box = normalized_box(args.bbox, *image.size, args.units)
        if getattr(args, "style", "original") == "neutral":
            if getattr(args, "gray_model", None):
                raise ValueError("Choose the neutral model or supply a grayscale model for automatic routing")
            image = neutral_resplan_render(image)
        elif getattr(args, "gray_model", None) and is_grayscale_page(image):
            model = read_model(args.gray_model)
        label = predict(model, image, box)
    return {"class": label, "supplied_bbox_normalized_0_1000": box, "feature_version": FEATURE_VERSION}


def is_grayscale_page(image):
    """Use the grayscale head only when all three channels agree everywhere on the page."""
    rgb = np.asarray(image.convert("RGB"))
    return np.array_equal(rgb[:, :, 0], rgb[:, :, 1]) and np.array_equal(rgb[:, :, 1], rgb[:, :, 2])


def neutral_resplan_render(image):
    """Collapse the known PlanProof ResPlan semantic palette, preserving walls and printed text."""
    fills = (0xe6d3b1, 0x88b4e3, 0x90c9bd, 0xc5a0d8, 0xd9b567, 0xc5d57c,
             0xf39d82, 0xb3a899, 0xacd7a4, 0x75cbdc, 0xb65143, 0x1263a7, 0x8d4e95)
    rgb = np.array(image.convert("RGB"))
    code = (rgb[:, :, 0].astype(np.uint32) << 16) + (rgb[:, :, 1].astype(np.uint32) << 8) + rgb[:, :, 2]
    rgb[np.isin(code, fills)] = 192
    return Image.fromarray(rgb).convert("L").convert("RGB")


def training_example(row):
    if "target" in row:
        if row["dataset"] != DATASET or row["task"] != "classify":
            return None
        target = row["target"]
        if (target["kind"] != "classify" or len(target["objects"]) != 1 or len(row["images"]) != 1
                or target["objects"][0]["category"] != target["category"]):
            raise ValueError("Expected one labeled region per classification row")
        image, box, label = row["images"][0], target["objects"][0]["bbox"], target["category"]
    else:
        if row.get("dataset", DATASET) != DATASET:
            raise ValueError("Compact manifests must contain ResPlan training rows")
        image, box, label = row["image"], row["bbox"], row["label"]
    if row["split"] != "train":
        raise ValueError("A classification example is outside the train split")
    if not all(isinstance(s, str) and s.strip() for s in (image, label, row["group_id"])):
        raise ValueError("Expected a nonempty image path, label and source group")
    return image, box, label, row["group_id"]


def design_matrix(manifest, image_root, grayscale=False, style="original"):
    root = image_root.resolve()
    vectors, labels, groups = [], [], set()
    with manifest.open(encoding="utf-8-sig") as records:
        for line_number, line in enumerate(records, 1):
            try:
                example = training_example(json.loads(line))
                if example is None:
                    continue
                name, region, label, group = example
                path = (root / name).resolve()
                if Path(name).is_absolute() or not path.is_relative_to(root):
                    raise ValueError("Image path must be relative to the image root")
                with Image.open(path) as image:
                    box = normalized_box(region, *image.size, "normalized")
                    raster = image.convert("L").convert("RGB") if grayscale else image
                    if style == "neutral":
                        raster = neutral_resplan_render(image)
                    vectors.append(features(raster, box))
                labels.append(label)
                groups.add(group)
            except (OSError, KeyError, TypeError, IndexError, ValueError) as exc:
                raise ValueError(f"Manifest line {line_number}: {exc}") from exc
    if len(set(labels)) < 2:
        raise ValueError("Training requires at least two represented classes")
    return np.stack(vectors), labels, groups


def fit_model(args):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    import sklearn

    grayscale = getattr(args, "grayscale", False)
    style = getattr(args, "style", "original")
    if grayscale and style == "neutral":
        raise ValueError("Choose one training transformation")
    x, labels, groups = design_matrix(args.manifest, args.image_root or args.manifest.parent, grayscale=grayscale, style=style)
    estimator = LogisticRegression(C=1, class_weight="balanced", solver="lbfgs",
                                   max_iter=500, random_state=SEED)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always", ConvergenceWarning)
        estimator.fit(x, labels)
    coef, intercept = estimator.coef_, estimator.intercept_
    if len(estimator.classes_) == 2 and len(coef) == 1:
        # sklearn stores the positive logit only for binary models.
        coef = np.vstack((np.zeros_like(coef), coef))
        intercept = np.asarray([0.0, intercept[0]])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".npz", dir=args.out.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        np.savez_compressed(temporary, classes=estimator.classes_, coef=coef, intercept=intercept,
                            dataset=DATASET, feature_version=FEATURE_VERSION)
        reloaded = read_model(temporary)
        exported_predictions = reloaded["classes"][(x @ reloaded["coef"].T + reloaded["intercept"]).argmax(axis=1)]
        if not np.array_equal(exported_predictions, estimator.predict(x)):
            raise ValueError("Reloaded weight file differs from estimator predictions")
        os.replace(temporary, args.out)
    finally:
        with suppress(FileNotFoundError):
            temporary.unlink()
    return {"model": str(args.out), "sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
            "feature_version": FEATURE_VERSION, "grayscale_training": grayscale, "style": style, "training_examples": len(labels), "source_groups": len(groups),
            "classes": estimator.classes_.tolist(), "seed": SEED, "sklearn": sklearn.__version__,
            "converged": not any(issubclass(w.category, ConvergenceWarning) for w in recorded),
            "optimizer_iterations": estimator.n_iter_.tolist(), "export_prediction_parity": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="action", required=True)
    infer = commands.add_parser("predict", help="Classify a supplied rectangular image region")
    infer.add_argument("--model", required=True, type=Path)
    infer.add_argument("--gray-model", type=Path, help="Optional weights fitted on grayscale renders for pages with identical RGB channels")
    infer.add_argument("--style", choices=("original", "neutral"), default="original", help="Use neutral with a neutral-trained head on known PlanProof ResPlan renders")
    infer.add_argument("--image", required=True, type=Path)
    infer.add_argument("--bbox", required=True, nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"))
    infer.add_argument("--units", choices=("normalized", "pixels"), default="normalized")
    infer.set_defaults(handler=predict_region)
    fit = commands.add_parser("fit", help="Fit the reference classifier from labeled regions")
    fit.add_argument("--manifest", required=True, type=Path)
    fit.add_argument("--grayscale", action="store_true", help="Convert each training raster to grayscale before extracting features")
    fit.add_argument("--style", choices=("original", "neutral"), default="original", help="Use neutral to train with the known ResPlan semantic fill colors collapsed")
    fit.add_argument("--image-root", type=Path, help="Base for relative raster paths (default: manifest directory)")
    fit.add_argument("--out", required=True, type=Path, help="Destination NPZ, replaced after verified export")
    fit.set_defaults(handler=fit_model)
    args = parser.parse_args()
    try:
        result = args.handler(args)
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    json.dump(result, sys.stdout, indent=2, allow_nan=False)
    print()


if __name__ == "__main__":
    main()
