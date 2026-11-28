"""Optional local CPU adapter for PlanProof's frozen Junction detector."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np


RELEASE = "corrected-3500-global"
MODEL_SHA256 = "9f8be121f5b78ee5d1f4eda5968dc5b9d8ca846e42eeabb366e413695dce0587"
CALIBRATION_SHA256 = "a3044cc77a94ae5737eb13673ec76df4343b72c9794c8e83f8c9c30daedc9b93"
CANVAS = 1024
CHANNELS = ("wall", "room", "door", "window", "stairs", "boundary")
THRESHOLDS = {"masks": [0.35, 0.65, 0.5, 0.5, 0.5], "centers": [0.1] * 4, "min_pixels": 2048, "nms_iou": .5}


@dataclass(frozen=True)
class JunctionPrediction:
    """Unpadded maps sampled across `crop`, with instances in full source pixels."""

    image_size: tuple[int, int]
    crop: tuple[int, int, int, int]
    instances: list[dict]
    probabilities: dict[str, np.ndarray]

    @property
    def provenance(self):
        full = self.crop == (0, 0, *self.image_size)
        return {"release": RELEASE, "model_sha256": MODEL_SHA256, "canvas": CANVAS,
                "view": "global" if full else "layout_crop", "crop": list(self.crop),
                "threshold_profile_sha256": CALIBRATION_SHA256,
                "calibration_view": "global1024",
                "calibrated_view_match": full,
                "score_semantics": "model probability; not a correctness probability"}

    @property
    def rooms(self):
        """Return valid polygon parts from the model watershed in full source pixels."""
        from shapely import make_valid
        from shapely.geometry import Polygon

        rooms = []

        def valid_parts(geometry):
            if geometry.geom_type == "Polygon":
                if geometry.area > 0:
                    yield geometry
            elif geometry.geom_type in {"MultiPolygon", "GeometryCollection"}:
                for part in geometry.geoms:
                    yield from valid_parts(part)

        for index, instance in enumerate(self.instances):
            if instance["class"] != "room":
                continue
            for path in instance["polygons"]:
                polygon = Polygon(path["outer"], path["holes"])
                for part in valid_parts(polygon if polygon.is_valid else make_valid(polygon)):
                    rooms.append({"polygon": [list(p) for p in part.exterior.coords[:-1]],
                                  "holes": [[list(p) for p in hole.coords[:-1]] for hole in part.interiors],
                                  "score": instance["confidence"], "instance": index})
        return rooms

    def sample(self, channel, size, *, bbox=None):
        """Sample model pixels in any source-aligned analysis grid, padding outside the view with zero."""
        import cv2

        left, top, right, bottom = (0, 0, *self.image_size) if bbox is None else bbox
        width, height = size
        if min(width, height) < 1 or not (left < right and top < bottom):
            raise ValueError("Empty Junction sampling grid")
        a, b, c, d = self.crop
        values = self.probabilities[channel]
        sx = values.shape[1] / (c - a)
        sy = values.shape[0] / (d - b)
        dx, dy = (right - left) / width, (bottom - top) / height
        mapping = np.array([[dx * sx, 0., (left + dx / 2 - a) * sx - .5],
                            [0., dy * sy, (top + dy / 2 - b) * sy - .5]], dtype=np.float64)
        return cv2.warpAffine(values, mapping, (width, height), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def refinement_crop(self):
        """Propose one tighter layout view from the strongest contiguous room group."""
        import cv2

        room = (self.probabilities["room"] >= THRESHOLDS["masks"][1]).astype(np.uint8)
        height, width = room.shape
        kernel_size = max(7, round(max(width, height) * .045)) | 1
        linked = cv2.dilate(room, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)))
        _, labels, _, _ = cv2.connectedComponentsWithStats(linked, connectivity=4)
        masses = np.bincount(labels[room > 0])
        if masses.size < 2:
            return None
        best = int(np.argmax(masses[1:]) + 1)
        if masses[best] < .012 * width * height or masses[best] < .65 * masses.sum():
            return None
        ys, xs = np.where((labels == best) & (room > 0))
        pad = max(kernel_size, round(.085 * max(np.ptp(xs), np.ptp(ys))))
        x, X = max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, width)
        y, Y = max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, height)
        if not .12 <= (X - x) * (Y - y) / (width * height) <= .76:
            return None
        a, b, c, d = self.crop
        return (a + round(x * (c - a) / width), b + round(y * (d - b) / height),
                a + round(X * (c - a) / width), b + round(Y * (d - b) / height))


class JunctionRoomML:
    """Reuse the verified Junction weights and the original room watershed and opening decoder."""

    def __init__(self, checkpoint, *, threads=2):
        import onnxruntime as ort

        path = Path(checkpoint)
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != MODEL_SHA256:
                raise ValueError(f"Unexpected Junction model digest for {path.name}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, min(4, int(threads)))
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        self.checkpoint = path

    @classmethod
    def from_workspace(cls, workspace, checkpoint=None, *, threads=2):
        """Resolve the local private release or open an explicitly supplied matching ONNX file."""
        if checkpoint is not None:
            return cls(checkpoint, threads=threads)
        workspace = Path(workspace)
        candidates = (workspace / "models/baselines/v1" / RELEASE / "detector.onnx",
                      workspace / "_planproof_ml/.artifacts/releases" / RELEASE / "detector.onnx",
                      workspace / "_planproof_main/models/baselines/v1" / RELEASE / "detector.onnx")
        for candidate in candidates:
            # A Git LFS pointer is not a runtime model.
            if candidate.is_file() and candidate.stat().st_size == 97_770_758:
                return cls(candidate, threads=threads)
        raise FileNotFoundError(f"Local Junction release {RELEASE} is unavailable")

    def infer_layout(self, image):
        """Keep the calibrated full view first and an optional automatic layout crop second."""
        global_prediction = self.infer(image)
        crop = global_prediction.refinement_crop()
        return (global_prediction, self.infer(image, crop=crop)) if crop is not None else (global_prediction,)

    def infer(self, image, *, crop=None):
        from PIL import Image
        import cv2
        from scipy import ndimage
        from scipy.special import expit
        from planproof_ml.inference import nms, split_rooms, view_boxes
        from planproof_ml.spatial import Frame, mask_polygons
        from planproof_ml.targets import normalize_image

        box = tuple(crop) if crop is not None else (0, 0, *image.size)
        a, b, c, d = box
        if not (0 <= a < c <= image.width and 0 <= b < d <= image.height) or any(type(v) is not int for v in box):
            raise ValueError("Junction layout view must be an integer box in the original drawing")
        source = image if box == (0, 0, *image.size) else image.crop(box)
        if "A" in source.getbands() or "transparency" in source.info:
            rgb = Image.new("RGB", source.size, "white")
            rgba = source.convert("RGBA")
            rgb.paste(rgba, mask=rgba.getchannel("A"))
        else:
            rgb = source if source.mode == "RGB" else source.convert("RGB")
        pixels = np.asarray(rgb)
        frame = Frame.fit(*source.size, CANVAS)
        image_input = normalize_image(frame.image(pixels))[None]
        masks, boundary, centers, boxes = [output[0] for output in self.session.run(
            ["masks", "boundary", "centers", "boxes"], {"image": image_input})]
        for logits in (masks, boundary, centers):
            expit(logits, out=logits)
        h = slice(frame.top, frame.top + frame.scaled_height)
        w = slice(frame.left, frame.left + frame.scaled_width)
        probabilities = {name: value[h, w].copy() for name, value in zip(CHANNELS, (*masks, boundary[0]))}
        instances = nms(view_boxes({"centers": centers, "boxes": boxes}, frame, (a, b), THRESHOLDS),
                        THRESHOLDS["nms_iou"])

        # Use the release's 4096-limited working frame for the area cutoff and watershed.
        scale = min(1., 4096 / max(source.size))
        work = (max(1, round(source.width * scale)), max(1, round(source.height * scale)))
        room = cv2.resize(probabilities["room"], work, interpolation=cv2.INTER_LINEAR)
        edges = cv2.resize(probabilities["boundary"], work, interpolation=cv2.INTER_LINEAR)
        room_centers = cv2.resize(centers[0, h, w], work, interpolation=cv2.INTER_LINEAR)
        room_ids = split_rooms(room, edges, room_centers, THRESHOLDS)
        counts = np.bincount(room_ids.ravel())
        sx, sy = source.width / work[0], source.height / work[1]
        for label, extent in enumerate(ndimage.find_objects(room_ids), 1):
            if extent is None or counts[label] < THRESHOLDS["min_pixels"]:
                continue
            region = room_ids[extent] == label
            paths = mask_polygons(region)
            if not paths:
                continue
            y, x = extent

            def restore(path):
                return [[a + (px + x.start) * sx, b + (py + y.start) * sy] for px, py in path]

            instances.append({"class": "room", "confidence": float(room[extent][region].mean()),
                              "bbox": [a + x.start * sx, b + y.start * sy, a + x.stop * sx, b + y.stop * sy],
                              "polygons": [{"outer": restore(p["outer"]), "holes": [restore(h) for h in p["holes"]]}
                                           for p in paths]})
        return JunctionPrediction(image.size, box, instances, probabilities)
