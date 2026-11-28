"""Check an explicit room-to-room door question against a native-resolution drawing."""

import math
import re
import unicodedata

from PIL import Image

from source_grounding import LocalTextReader


ROOM_TERMS = {
    "veranda": "porch",
    "verandah": "porch",
    "küche": "kitchen",
    "esszimmer": "dining room",
    "schlafzimmer": "bedroom",
    "wohnzimmer": "living room",
    "badezimmer": "bathroom",
    "büro": "office",
    "bibliothek": "library",
    "flur": "corridor",
    "hallway": "corridor",
    "treppenhaus": "stairwell",
    "eingangshalle": "entrance hall",
    "wachraum": "watch room",
}


def _compact(text):
    return "".join(ch for ch in unicodedata.normalize("NFKC", text).casefold() if ch.isalnum())


def _opening_question(question):
    door = re.search(r"\b(?:door(?:way)?s?|tür(?:en)?|durchgang)\b", question, re.I)
    transit = re.search(
        r"\b(?:between|through|into|from|connect\w*|access\w*|zwischen|durch|von|verbind\w*|gelange|komme)\b",
        question,
        re.I,
    )
    attribute = re.search(
        r"\b(?:how many|wie viele|width|wide|breit\w*|fire|brand\w*|material|height|hoch|höhe|cost|preis|locked|offen|geschlossen|abgeschlossen|verriegelt|barrierefrei|accessible width|remove|entfern\w*|abbrech\w*)\b",
        question,
        re.I,
    )
    return bool(door and transit and not attribute)


def _room_hints(response, question):
    """Require two room names traceable to the question or its short destination answer."""
    tokens = re.findall(r"[^\W_]+", question.casefold())
    words = {
        "".join(ROOM_TERMS.get(t, t).replace(" ", "") for t in tokens[i : i + n])
        for i in range(len(tokens))
        for n in range(1, min(6, len(tokens) - i) + 1)
    }
    answer = _compact(response.get("answer", ""))
    hints = {}
    for mark in response.get("evidence", []):
        if mark.get("role") != "target" or not mark.get("bbox"):
            continue
        raw = mark.get("text", "")
        names = [raw, *re.findall(r"\(([^()]+)\)", raw)]
        for name in names:
            key = _compact(name)
            if len(key) < 3:
                continue
            question_key = _compact(ROOM_TERMS.get(name.casefold(), name))
            if question_key not in words and (answer != key or len(name.split()) > 6):
                continue
            if key not in hints:
                hints[key] = (name, mark)
    return list(hints.values())


def _center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _word_hit(lines, term):
    matches = []
    for line in lines:
        for start in range(len(line)):
            words = []
            for word in line[start : start + len(term.split()) + 3]:
                if words and word["bbox"][0] - words[-1]["bbox"][2] > 1.8 * (
                    word["bbox"][3] - word["bbox"][1]
                ):
                    break
                words.append(word)
                if _compact("".join(w["text"] for w in words)) == _compact(term):
                    boxes = [w["bbox"] for w in words]
                    matches.append(
                        [
                            min(b[0] for b in boxes),
                            min(b[1] for b in boxes),
                            max(b[2] for b in boxes),
                            max(b[3] for b in boxes),
                        ]
                    )
                    break
    return matches


def _text_rows(gray, term, point):
    """Group letter-sized ink components to recover labels missed amidst floor hatching."""
    import cv2
    import numpy as np

    _, _, stats, _ = cv2.connectedComponentsWithStats((gray < 155).astype(np.uint8))
    if len(stats) > 24_000:
        return []
    letters = sorted(
        (
            (int(x), int(y), int(w), int(h))
            for x, y, w, h, pixels in stats[1:]
            if 5 <= h <= min(gray.shape) * 0.16
            and 0.08 * h <= w <= 2.2 * h
            and 0.07 * w * h <= pixels <= 0.93 * w * h
        ),
        key=lambda r: r[0],
    )
    if len(letters) > 6000:
        return []
    groups = []
    for x, y, w, h in letters:
        found = next(
            (
                g
                for g in reversed(groups)
                if -0.15 * h <= x - g[2] <= 1.25 * h
                and abs(y + h - g[3]) <= 0.27 * h
                and 0.68 * h <= g[3] - g[1] <= 1.55 * h
            ),
            None,
        )
        if found is None:
            groups.append([x, y, x + w, y + h, 1])
        else:
            found[1], found[2], found[3] = min(y, found[1]), max(x + w, found[2]), max(y + h, found[3])
            found[4] += 1
    length = len(_compact(term))
    options = [b for b in groups if max(2, 0.68 * length) <= b[4] <= 1.28 * length + 2]
    options.sort(key=lambda b: (abs(b[4] - length) / length + math.dist(_center(b), point) / max(gray.shape)))
    return options[:12]


def _read_name(reader, name, mark):
    import numpy as np

    box = mark["bbox"]
    x, y, X, Y = box
    # A proposed box is a search window, never a label position.
    px = max(min(1.25 * (X - x), 0.14 * reader.width), 0.035 * reader.width)
    py = max(0.55 * (Y - y), 0.018 * reader.height)
    crop = (
        max(0, math.floor(x - px)),
        max(0, math.floor(y - py)),
        min(reader.width, math.ceil(X + px)),
        min(reader.height, math.ceil(Y + py)),
    )
    if max(crop[2] - crop[0], crop[3] - crop[1]) > 3200:
        return None
    hits = _word_hit(reader.read_crop(crop, psm=11), name)
    if not hits:
        # Sparse-text segmentation varies when a text line spans several columns.
        left, top, right, bottom = crop
        step = (right - left) * 0.24
        for part in ((left, top, round(right - step), bottom), (round(left + step), top, right, bottom)):
            for hit in _word_hit(reader.read_crop(part, psm=11), name):
                if not any(
                    math.dist(_center(hit), _center(other)) < 0.4 * (hit[3] - hit[1]) for other in hits
                ):
                    hits.append(hit)
    if not hits:
        gray = np.asarray(reader.image.crop(crop))
        point = tuple(a - b for a, b in zip(_center(box), crop[:2]))
        for x, y, X, Y, _ in _text_rows(gray, name, point):
            pad = max(2, round(0.12 * (Y - y)))
            tight = [
                max(0, crop[0] + x - pad),
                max(0, crop[1] + y - pad),
                min(reader.width, crop[0] + X + pad),
                min(reader.height, crop[1] + Y + pad),
            ]
            hits.extend(_word_hit(reader.read_crop(tight, psm=7), name))
    return hits[0] if len(hits) == 1 else None


def _samples(image, x, y):
    import numpy as np

    return image[
        np.rint(y).astype("int32").clip(0, image.shape[0] - 1),
        np.rint(x).astype("int32").clip(0, image.shape[1] - 1),
    ]


def _swings(gray, rooms, text_height):
    """Look for axis-aligned single and double swings across the two labels' corridor.

    A quarter-circle, radial leaf, two continuing jambs and clear opening are
    tested separately. Dimensions and search coordinates derive from the image.
    """
    import cv2
    import numpy as np

    left, right = sorted(rooms, key=lambda p: p[0])
    dx = right[0] - left[0]
    if dx < 22 or dx < 1.2 * abs(right[1] - left[1]):
        return []
    low, high = max(9.0, 0.70 * text_height, 0.027 * dx), min(0.46 * dx, 0.33 * min(gray.shape))
    if high <= low:
        return []
    blur = cv2.GaussianBlur(gray, (3, 3), 0.7)
    gx, gy = (cv2.Sobel(blur, cv2.CV_32F, *k) for k in ((1, 0), (0, 1)))
    small, large = np.minimum(abs(gx), abs(gy)), np.maximum(abs(gx), abs(gy))
    edge = cv2.Canny(blur, 45, 120) > 0
    distance = cv2.distanceTransform((gray >= 160).astype("uint8"), cv2.DIST_L2, 5)
    radii = np.geomspace(low, high, math.ceil(math.log(high / low) / math.log(1.045)) + 1)
    angles = np.deg2rad(np.linspace(12, 78, 15))
    along = np.linspace(0.10, 0.90, 15)
    candidates = {}
    for polarity in (-1, 1):
        oblique = edge & (gx * gy * polarity > 0)
        field = cv2.distanceTransform((~(oblique & (small > 0.09 * large))).astype("uint8"), cv2.DIST_L2, 5)
        ys, xs = np.where(oblique & (small > 0.75 * large))
        if len(xs) > 100_000:
            return []
        _, ids = np.unique((ys // 3) * (gray.shape[1] + 1) + xs // 3, return_index=True)
        for sx in (-1, 1):
            sy = polarity * sx
            for r in radii:
                cx, cy = xs[ids] - sx * 0.7071 * r, ys[ids] - sy * 0.7071 * r
                axis_y = cy + sy * 0.5 * r
                projections = (cx - left[0]) / dx
                corridor = (
                    (projections > 0.08)
                    & (projections < 0.92)
                    & (abs(axis_y - left[1] - projections * (right[1] - left[1])) < 0.33 * dx)
                    & (cx - r > 0)
                    & (cx + r < gray.shape[1] - 1)
                    & (cy - r > 0)
                    & (cy + r < gray.shape[0] - 1)
                )
                cx, cy = cx[corridor], cy[corridor]
                tol = max(1.6, 0.034 * r)
                for angle in (0.28, 1.25):
                    good = _samples(field, cx + sx * r * math.cos(angle), cy + sy * r * math.sin(angle)) <= tol
                    cx, cy = cx[good], cy[good]
                if not len(cx):
                    continue

                def radial(dist, radius):
                    return _samples(
                        dist,
                        cx[:, None] + sx * radius * np.cos(angles),
                        cy[:, None] + sy * radius * np.sin(angles),
                    )

                arc = radial(field, r)
                clear = max(4.0, 0.13 * r)
                clutter = np.maximum(
                    (radial(distance, r - clear) < tol).mean(1), (radial(distance, r + clear) < tol).mean(1)
                )
                leaf = _samples(distance, cx[:, None] + sx * r * along, cy[:, None] + 0 * along)
                good = ((arc <= tol).mean(1) >= 0.93) & (clutter < 0.57) & ((leaf <= tol).mean(1) >= 0.87)
                quality = arc.mean(1) / tol + clutter + np.minimum(leaf, tol * 2).mean(1) / tol * 0.3
                for i in np.flatnonzero(good):
                    x, y = cx[i], cy[i]
                    key = (
                        round(x / max(3, 0.09 * r)),
                        round(y / max(3, 0.09 * r)),
                        round(math.log(r) / 0.085),
                        sx,
                        sy,
                    )
                    if key not in candidates or quality[i] < candidates[key][0]:
                        candidates[key] = (float(quality[i]), x, y, r, sx, sy)
                    if len(candidates) > 2500:
                        return []
    leaves = sorted(candidates.values())
    frames = []
    for score, x, y, r, sx, sy in leaves:
        for count in (1, 2):
            span = r * count
            if count == 2 and not any(
                t == sx
                and d == -sy
                and abs(r - rr) < 0.14 * r
                and math.hypot(x - xx, y + sy * span - yy) < 0.13 * r
                for _, xx, yy, rr, t, d in leaves
            ):
                continue
            end = y + sy * span
            if min(y, end) < 0.24 * r or max(y, end) > gray.shape[0] - 0.24 * r:
                continue
            # The wall may have two thin outlines or a filled cross-section.
            # Inspect common support offsets at both jambs for a real interruption.
            offsets = np.arange(-0.52 * r, 0.09 * r + 1)
            xx = x + sx * offsets
            stub = np.linspace(0.09, 0.27, 9)[:, None]
            first = _samples(distance, xx, y - sy * r * stub)
            last = _samples(distance, xx, end + sy * r * stub)
            thin = max(1.45, 0.014 * r)
            supported = ((first < thin).mean(0) > 0.72) & ((last < thin).mean(0) > 0.72)
            if supported.sum() < 2:
                continue
            gap = _samples(distance, xx, y + sy * span * np.linspace(0.12, 0.88, 23)[:, None])
            open_at = supported & ((gap < thin).mean(0) < 0.30)
            if open_at.sum() < max(2, 0.65 * supported.sum()):
                continue
            # Reject a continuous heavy wall next to an incidental thin interruption.
            if np.any(
                np.convolve(
                    ((gap < 0.75).mean(0) > 0.85).astype(int), np.ones(max(3, round(r * 0.04)), int), "valid"
                )
                >= max(3, round(r * 0.04))
            ):
                continue
            jamb_x = float(np.median(xx[open_at]))
            frame = (float(score), jamb_x, min(y, end), max(y, end), sx, float(r), count, float(x))
            if not any(
                abs(jamb_x - f[1]) < 0.22 * r
                and abs(frame[2] - f[2]) < 0.22 * r
                and abs(frame[3] - f[3]) < 0.22 * r
                for f in frames
            ):
                frames.append(frame)
                if len(frames) > 100:
                    return []
    return frames


def _clear_side(gray, room_box, jamb_x, low, high):
    """Test sight lines from the label edge to the opening for intervening wall strokes."""
    import numpy as np

    x, y = _center(room_box)
    span = high - low
    sign = 1 if x < jamb_x else -1
    start = (room_box[2] if sign == 1 else room_box[0]) + sign * 2
    finish = jamb_x - sign * max(4, span * 0.30)
    if (finish - start) * sign <= 0 or abs(jamb_x - x) > 9 * span:
        return False
    xx = np.linspace(start, finish, max(2, round(abs(finish - start)) + 1))
    for t in (0.30, 0.50, 0.70):
        target = low + span * t
        yy = y + (target - y) * (xx - x) / (jamb_x - x)
        half = max(6, span * 0.23)
        offsets = np.linspace(-half, half, max(9, round(half * 2) + 1))
        ink = (_samples(gray, xx, yy + offsets[:, None]) < 165).mean(0) > 0.72
        runs = np.split(np.flatnonzero(ink), np.flatnonzero(np.diff(np.flatnonzero(ink)) > 1) + 1)
        runs = [r for r in runs if len(r)]
        if not runs:
            continue
        # A regular array of equally thin strokes is common in a tiled floor.
        # An isolated structural stroke or an irregular extra stroke blocks this ray.
        centers = np.array([r.mean() for r in runs])
        widths = np.array([len(r) for r in runs])
        if (
            len(runs) < 3
            or max(widths) > max(2.8, 0.023 * span)
            or max(widths) > min(widths) + 2
            or max(np.diff(centers)) > 1.24 * min(np.diff(centers))
        ):
            return False
    return True


def _other_wall_face(distance, hinge_x, low, high, swing, radius):
    """Trace both jamb caps to the other wall face before interpreting a threshold as a barrier."""
    import numpy as np

    steps = np.arange(0, max(4, round(1.8 * radius)))
    xs = hinge_x - swing * steps
    if min(xs) < 0 or max(xs) >= distance.shape[1]:
        return hinge_x
    offsets = np.arange(-max(2, round(0.24 * radius)), max(2, round(0.24 * radius)) + 1)
    supported = np.ones(len(steps), bool)
    for end, direction in ((low, -1), (high, 1)):
        ink = _samples(distance, xs, end + offsets[:, None]) < 1.75
        # One line across the wall at each jamb connects both wall faces.
        supported &= (np.cumsum(ink, axis=1) / (steps + 1)).max(0) > 0.90
        stub = _samples(distance, xs, end + direction * radius * np.linspace(0.14, 0.42, 12)[:, None])
        supported &= (stub < 1.75).mean(0) > 0.72
    outer = steps[supported]
    return float(hinge_x - swing * outer[-1]) if len(outer) else hinge_x


def _find_openings(reader, rooms):
    import cv2
    import numpy as np

    centers = [_center(b) for b in rooms]
    dx, dy = (abs(a - b) for a, b in zip(*centers))
    size = max(dx, dy)
    if size < 20:
        return [], None
    margin = 0.47 * size
    crop = (
        max(0, math.floor(min(p[0] for p in centers) - margin)),
        max(0, math.floor(min(p[1] for p in centers) - margin)),
        min(reader.width, math.ceil(max(p[0] for p in centers) + margin)),
        min(reader.height, math.ceil(max(p[1] for p in centers) + margin)),
    )
    detail = reader.image.crop(crop)
    detail.thumbnail((1152, 1152), Image.Resampling.LANCZOS)
    fx, fy = detail.width / (crop[2] - crop[0]), detail.height / (crop[3] - crop[1])
    local = [
        [fx * (a - crop[0]), fy * (b - crop[1]), fx * (c - crop[0]), fy * (d - crop[1])]
        for a, b, c, d in rooms
    ]
    text_height = min(b[3] - b[1] for b in local)
    gray = np.asarray(detail)
    if dy > dx:
        gray = np.ascontiguousarray(gray.T)
        local = [[y, x, Y, X] for x, y, X, Y in local]

    def original(x, y):
        if dy > dx:
            x, y = y, x
        return [round(float(crop[0] + x / fx), 2), round(float(crop[1] + y / fy), 2)]

    results = []
    distance = cv2.distanceTransform((gray >= 165).astype("uint8"), cv2.DIST_L2, 5)
    for _, x, lo, hi, sign, r, count, hinge_x in _swings(gray, [_center(b) for b in local], text_height):
        other = _other_wall_face(distance, hinge_x, lo, hi, sign, r)
        faces = (x, other)
        left, right = sorted(local, key=lambda b: b[0])
        opposite = left[2] < min(faces) and right[0] > max(faces)
        side_ok = opposite and all(
            _clear_side(gray, b, min(faces, key=lambda f: abs(f - _center(b)[0])), lo, hi) for b in local
        )
        corners = [original(xx, yy) for xx in (*faces, hinge_x + sign * r) for yy in (lo, hi)]
        xs, ys = zip(*corners)
        swing_side = next((i for i, b in enumerate(local) if (_center(b)[0] - x) * sign > 0), None)
        mark = {
            "id": "T1",
            "bbox": [min(xs), min(ys), max(xs), max(ys)],
            "line": [original(x, lo), original(x, hi)],
            "text": "Öffnung und Türschwenk",
            "role": "door",
            "origin": "raster_geometry",
            "leaves": count,
            "swing_side": swing_side,
        }
        # Different offsets across one hollow wall can trace the same swing.
        # Merge only substantially overlapping footprints with the same leaf count.
        duplicate = False
        for old_ok, old in results:
            a, b, c, d = old["bbox"]
            X, Y, R, B = mark["bbox"]
            overlap = max(0, min(c, R) - max(a, X)) * max(0, min(d, B) - max(b, Y))
            if (
                old_ok == side_ok
                and old["leaves"] == count
                and overlap >= 0.75 * min((c - a) * (d - b), (R - X) * (B - Y))
            ):
                duplicate = True
                break
        if not duplicate:
            results.append((side_ok, mark))
    return results, crop


def ground_opening(question, response, sheet, *, image_path=None, reader=None, lang="de"):
    """Return a claim-specific decision, or None for questions outside room connectivity.

    Call with a validated original-frame Vision response. Optional shared reader
    avoids reloading the sheet and caches OCR. Missing evidence never establishes
    a negative answer to a connectivity question.
    """
    if not _opening_question(question):
        return None
    de = lang.lower().startswith("de")
    hints = _room_hints(response, question)
    result = {
        "status": "unresolved",
        "method": "raster_swing_and_room_labels_v1",
        "marks": [],
        "context_ids": [m["id"] for m in response.get("evidence", []) if m.get("role") == "target"],
        "answer": "Die direkte Türverbindung ist im Plan noch ungeklärt."
        if de
        else "The direct doorway is unconfirmed.",
        "observation": "Für den Durchgang müssen beide Räume und dieselbe Öffnung zugeordnet werden."
        if de
        else "Both rooms and the opening between them still need to be located.",
    }
    if len(hints) != 2 or (reader is None and image_path is None):
        return result
    if reader is None:
        reader = LocalTextReader(image_path, sheet_sha256=sheet["sha256"])
    if (
        reader.sheet_sha256 != sheet["sha256"]
        or (reader.width, reader.height) != (sheet["width"], sheet["height"])
        or response.get("source_sha256") != sheet["sha256"]
        or response.get("coordinates") != "image_pixels"
        or (response.get("width", reader.width), response.get("height", reader.height))
        != (reader.width, reader.height)
    ):
        raise ValueError("Door evidence requires the same source image and pixel frame")
    if not reader.available():
        return result
    try:
        import cv2  # noqa: F401 - permit an honest fallback on Pillow-only installations
        import numpy  # noqa: F401
    except ImportError:
        return result
    rooms = []
    for name, mark in hints:
        box = _read_name(reader, name, mark)
        if box:
            result["marks"].append(
                {
                    "id": f"R{len(rooms) + 1}",
                    "text": name,
                    "bbox": box,
                    "role": "context",
                    "origin": "local_tesseract_crop",
                }
            )
            rooms.append(box)
    if len(rooms) != 2:
        if rooms:
            result.update(
                status="partial",
                observation=(
                    "Eine Raumbezeichnung ist im Ausschnitt lesbar. Der zweite Raum und die Öffnung sind noch ungeklärt."
                    if de
                    else "One room label is legible. The other room and the opening are still unconfirmed."
                ),
            )
        return result
    candidates, _ = _find_openings(reader, rooms)
    supported = [mark for ok, mark in candidates if ok]
    names = [name for name, _ in hints]
    if len(supported) == 1:
        mark = supported[0]
        mark["text"] = "Öffnung und Türschwenk" if de else "Opening and door swing"
        result["marks"].insert(0, mark)
        label = (
            ("Eine Doppeltür" if mark["leaves"] == 2 else "Eine Tür")
            if de
            else ("A double door" if mark["leaves"] == 2 else "A door")
        )
        answer = (
            f"{label} verbindet {names[0]} und {names[1]}."
            if de
            else f"{label} connects {names[0]} and {names[1]}."
        )
        for name in names:
            if _compact(response.get("answer", "")) == _compact(name):
                answer = f"Du kommst in den Raum „{name}“." if de else f"You enter {name}."
        destination = names[mark["swing_side"]]
        result.update(
            status="verified",
            answer=answer,
            observation=(
                f"An der markierten Wandöffnung liegt der Türschwenk auf der Seite „{destination}“. "
                "Beide Raumbezeichnungen sind im Original lesbar."
                if de
                else f"The swing at the marked opening is on the {destination} side. Both room labels are visible."
            ),
        )
    else:
        result.update(
            status="partial",
            observation=(
                "Beide Raumbezeichnungen sind im Original lesbar. Die gemeinsame Türöffnung ist noch ungeklärt."
                if de
                else "Both room labels are legible. The shared doorway is still unconfirmed."
            ),
        )
        if len(candidates) == 1:
            mark = candidates[0][1]
            mark.update(id="T1", role="candidate", text="Mögliche Öffnung" if de else "Possible opening")
            result["marks"].append(mark)
    return result
