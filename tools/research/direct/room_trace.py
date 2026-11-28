"""Find and explain raster enclosures in the original sheet's coordinate frame."""

import math
import re


VERSION = 6

ROOM_WORDS = re.compile(
    r"office|b[uü]ro|kitchen|k[uü]che|watch\s*room|wachraum|engine\s*room|maschinenraum|"
    r"reception.?room|library|bibliothek|music\s*room|musikzimmer|study\b|zeichensaal|zeichenraum|"
    r"hallway|corridor|flur|veranda|porch|mess\s*room|aufenthaltsraum|boiler\s*room|heizraum|"
    r"\braum\b|\bzimmer\b|\brooms?\b|\bclassroom\b|schlafzimmer|wohnzimmer|badezimmer|"
    r"bedroom|bathroom|living\s*room|dining\s*room", re.I,
)
ROOM_TERMS = (
    (r"watch\s*room|wachraum", "WATCH ROOM"), (r"kitchen|k[uü]che", "KITCHEN"),
    (r"reception.?room", "RECEPTION-ROOM"), (r"zeichensaal|zeichenraum|drafting\s*room", "DRAFTING ROOM"),
    (r"office|b[uü]ro", "OFFICE"), (r"bibliothek|library", "LIBRARY"),
    (r"musikzimmer|music\s*room", "MUSIC ROOM"), (r"\bstudy\b", "STUDY"), (r"porch|veranda", "PORCH"),
    (r"mess\s*room|aufenthaltsraum", "MESS ROOM"), (r"boiler\s*room|heizraum", "BOILER ROOM"),
)


MESSAGES = {
    "de": {
        "closed": "Die gelesenen Linien schließen eine Fläche bei zwei Lesestärken. Prüfe am Original, ob sie genau dem gewünschten Raum entspricht.",
        "candidate": "Die Wandzüge ergeben einen möglichen Umriss. An den gestrichelten Stellen schließt der Vorschlag eine Lücke. Diese Abschnitte sind noch offen.",
        "open": "Die gefundene Freifläche reicht bis zum Rand des Prüfausschnitts. Grün zeigt lesbare Randstücke, die gestrichelten Linien zeigen mögliche Lücken.",
        "overlap": "Dieselbe gefundene Fläche enthält mehrere gewählte Bezugspunkte. Ihre Trennlinie bleibt ungeklärt.",
        "wall_sensitivity": "Bei einer anderen Lesestärke entsteht eine andere oder keine geschlossene Fläche. Die Grenze bleibt offen.",
        "sill_sensitivity": "Die beiden Lesestärken verbinden die Türschwelle unterschiedlich mit der Wand. Die Raumgrenze bleibt offen.",
        "invalid_outline": "Um die Fläche ließ sich kein gültiges Polygon mit eindeutigen Randlinien bilden.",
        "anchor_on_line": "Der Bezugspunkt liegt auf einer erkannten Linie. Ein Punkt in der freien Bodenfläche kann die Zuordnung klären.",
        "area_range": "Die gefundene Fläche ist für den Prüfausschnitt sehr klein oder reicht fast über die gesamte untersuchte Umgebung.",
        "wall": "Langes, wandartiges Randstück",
        "gap": "Mögliche Lücke zwischen zwei Randstücken",
        "threshold": "Türschwelle mit zwei Wandanschlüssen und geprüftem Türschwenk",
        "sill_variant": "Vorschlag für die Schwellenlage · Wandanschluss variiert",
        "door": "Geprüfte Türöffnung im Plan",
        "area": "Geschlossener Konturvorschlag",
        "outline": "Vorgeschlagene Innenkontur",
        "bridge": "Überbrückte Lücke im Konturvorschlag",
        "point": "Bezugspunkt zur Zuordnung",
    },
    "en": {
        "closed": "The detected lines enclose an area at both wall thresholds. Check its extent against the intended room in the original drawing.",
        "candidate": "The wall runs suggest this outline. The dashes show gaps the outline bridges. Those sections remain unconfirmed.",
        "open": "The free area runs to the edge of the inspection crop. Green shows detected segments, and dashes show possible gaps.",
        "overlap": "The same detected area includes multiple selected anchors. Their dividing boundary remains unresolved.",
        "wall_sensitivity": "Changing the wall threshold changes or opens the enclosed area. Its boundary remains unresolved.",
        "sill_sensitivity": "The two wall thresholds connect the door sill to different wall points. The room boundary remains open.",
        "invalid_outline": "The area could not be represented as a valid polygon with unambiguous edges.",
        "anchor_on_line": "The anchor falls on a detected line. A point on clear floor can help identify the area.",
        "area_range": "The detected area is very small or occupies nearly the whole inspection crop.",
        "wall": "Long wall-like boundary segment",
        "gap": "Possible gap between two boundary segments",
        "threshold": "Sill attached to both ends of a wall gap with a verified door swing",
        "sill_variant": "Proposed sill location with an unstable wall connection",
        "door": "Verified doorway in the drawing",
        "area": "Closed outline proposal",
        "outline": "Proposed interior outline",
        "bridge": "Gap bridged in the outline proposal",
        "point": "Anchor used to select an area",
    },
}


def room_query(question, assessment, response, locate=None, *, boxes=False, known=()):
    """Select the geometry from user points or explicit room marks, after extraction."""
    context = question.get("context") or {}
    point = context.get("selection_point_px")
    if point is not None:
        return [(point, "", "selection", None)] if boxes else [(point, "", "selection")]
    target = question["question"] + " " + str(context.get("selection_text", ""))
    if not ROOM_WORDS.search(target):
        return []
    terms = [(expression,name) for expression,name in ROOM_TERMS if re.search(expression,target,re.I)]

    def names_target(text):
        return not terms or any(re.search(expression,text,re.I) for expression,_ in terms)

    selected = []
    if assessment:
        checked_pair = assessment["status"]=="verified" and any(m["role"]=="door" for m in assessment["marks"])
        for mark in assessment["marks"]:
            if (mark["origin"] in ("ocr", "local_tesseract_crop") and ROOM_WORDS.search(mark["text"])
                    and (checked_pair or names_target(mark["text"]))):
                selected.append((mark, "drawing_text"))
    if not selected and known:
        names = {term.casefold() for _,term in terms}
        selected.extend((m,"drawing_text") for m in known if m["text"].casefold().strip() in names)
    if not selected and locate:
        for _,term in terms:
            selected.extend((m, "drawing_text") for m in locate(term)[:3])
    if not selected:
        selected = [(mark, "model") for mark in response.get("evidence", [])
                    if mark.get("role") == "target" and ROOM_WORDS.search(mark.get("text", ""))
                    and names_target(mark["text"]) and mark.get("bbox")]
    points = []
    for mark, origin in selected:
        x, y, X, Y = mark["bbox"]
        center = [(x + X) / 2, (y + Y) / 2]
        if not any(math.dist(center, known[0]) < max(16, 0.12 * min(X-x, Y-y)) for known in points):
            points.append((center, mark["text"], origin, mark["bbox"] if origin == "drawing_text" else None))
    answer = response.get("answer", "")
    if answer:
        points.sort(key=lambda entry: entry[1].casefold().strip() != answer.casefold().strip())
    return points[:3] if boxes else [p[:3] for p in points[:3]]


class SheetWalls:
    """Two structural readings built from pixels with no question or OCR input."""

    def __init__(self, image):
        import cv2
        import numpy as np
        from PIL import Image
        from shapely.geometry import Polygon

        self.image = image
        self.size = image.size
        self.swing_cache = {}
        self.polygon = Polygon
        scale = min(1., 3200 / max(self.size))
        width, height = (max(1, round(scale * side)) for side in self.size)
        self.working_size = (width, height)
        self.sx, self.sy = image.width / width, image.height / height
        if "A" in image.getbands() or "transparency" in image.info:
            rgba = image.convert("RGBA")
            background = Image.new("RGBA", image.size, "white")
            background.alpha_composite(rgba)
            gray = background.convert("L")
        else:
            gray = image.convert("L")
        gray = np.asarray(gray.resize((width, height), Image.Resampling.LANCZOS))
        side = max(gray.shape)
        self.span = max(11, round(side * .008)) | 1
        self.band = max(3, round(side * .0024)) | 1
        self.junction = max(3, round(side * .0016)) | 1
        self.radius = max(120, round(side * .255))
        ink = np.clip((215. - gray.astype("float32")) / 125., 0., 1.)
        layers = [self._read_axis(axis) for axis in (ink, ink.T)]
        self.walls = tuple(layers[axis][variant] for variant in range(2) for axis in range(2))
        self.strong_walls = (layers[0][2], layers[1][2].T)

    def _read_axis(self, ink):
        import cv2
        import numpy as np

        density = cv2.blur(ink, (self.span, self.band))
        # Keep extended wall bands. An isolated glyph or crossing will not survive this length test.
        along = np.ones((1, self.span), "uint8")
        line = cv2.morphologyEx((ink >= .30).astype("uint8"), cv2.MORPH_OPEN,
                                np.ones((1, max(7, 2*self.span//3)), "uint8"))
        close_to_line = cv2.dilate(line, np.ones((self.band, 1), "uint8"))
        bands = [(cv2.morphologyEx((density >= cutoff).astype("uint8"),cv2.MORPH_OPEN,along) & close_to_line)
                 for cutoff in (.36,.42)]
        paired = parallel_faces(ink, self.span, self.band)
        return bands[0] | paired, bands[1] | paired, bands[0]

    def _crop(self, x, y):
        height, width = self.walls[0].shape
        return (max(0, x-self.radius), max(0, y-self.radius),
                min(width, x+self.radius+1), min(height, y+self.radius+1))

    def _working_point(self, point):
        width, height = self.working_size
        return min(width-1, round(point[0]/self.sx)), min(height-1, round(point[1]/self.sy))

    def _mark(self, points, kind, text, offset):
        x0, y0 = offset
        points = [[round((x+x0)*self.sx, 2), round((y+y0)*self.sy, 2)] for x, y in points]
        xs, ys = zip(*points)
        box = [max(0, min(xs)-2), max(0, min(ys)-2), min(self.size[0], max(xs)+2), min(self.size[1], max(ys)+2)]
        key = "polygon" if kind in {"area", "outline"} else "point" if kind == "point" else "line"
        return {"bbox":box, key:points if kind != "point" else points[0], "kind":kind, "text":text}

    def _barriers(self, spans, index):
        import cv2
        import numpy as np

        x, y, X, Y = spans
        horizontal = self.walls[index][y:Y, x:X].copy()
        vertical = self.walls[index+1].T[y:Y, x:X].copy()
        # Join local raster dropouts at the width of a wall band, not whole door gaps.
        micro = np.ones((1, self.junction), "uint8")
        wall_h = cv2.morphologyEx(horizontal, cv2.MORPH_CLOSE, micro)
        wall_v = cv2.morphologyEx(vertical, cv2.MORPH_CLOSE, micro.T)
        wall = cv2.bitwise_or(wall_h, wall_v)
        return wall, (wall_h, wall_v)

    def _place_sills(self, wall, axes, offset, door_lines, seed):
        import cv2

        x,y = offset
        sills = []
        for a, b in door_lines:
            a, b = [(u-x,v-y) for u,v in (self._working_point(a), self._working_point(b))]
            axis = int(abs(b[0]-a[0]) < abs(b[1]-a[1]))
            if a[axis] > b[axis]:
                a, b = b, a
            span = b[axis] - a[axis]
            if span < self.band or abs(a[1-axis]-b[1-axis]) > self.band:
                continue
            placed = sill_on_wall(axes[axis], a, b, axis, self.band, seed[1-axis])
            if placed:
                cv2.line(wall, *placed, 1, 1, cv2.LINE_8)
                sills.append(placed)
        return sills

    def _opening_candidates(self, axes, local, offset):
        gaps = scan_wall_gaps(axes, local, self.span, self.band)
        accepted = []
        for axis, row, lo, hi in gaps:
            x,y = offset
            line = ((row,lo),(row,hi)) if axis else ((lo,row),(hi,row))
            original = tuple((round((x+a)*self.sx),round((y+b)*self.sy)) for a,b in line)
            key = (axis, *[round(v/8) for p in original for v in p])
            if key not in self.swing_cache:
                self.swing_cache[key] = check_jamb_opening(self.image, original, axis)
            if self.swing_cache[key]:
                accepted.append(self.swing_cache[key])
        return accepted

    def _propose(self, wall, axes, local):
        import cv2
        import numpy as np

        candidates = []
        for multiplier in (4.0,5.15):
            kernel = np.ones((1, round(multiplier*self.span)|1), "uint8")
            repair = cv2.morphologyEx(axes[0],cv2.MORPH_CLOSE,kernel) | cv2.morphologyEx(axes[1],cv2.MORPH_CLOSE,kernel.T)
            merged = wall | repair
            merged = cv2.morphologyEx(merged,cv2.MORPH_CLOSE,np.ones((3,3),"uint8"))
            region, _ = interior(merged, local, self.span)
            if region is None:
                return None, None, []
            candidates.append((region, repair & (1-wall)))
        a, repair = candidates[0]
        b, _ = candidates[1]
        agreement = float(np.count_nonzero(a & b) / np.count_nonzero(a | b))
        if agreement < .91:
            return None, agreement, []
        near = np.ones((5,5), "uint8")
        rim = cv2.dilate(a.astype("uint8"),near) & ~a
        effective = rim & (wall | repair)
        reliance = np.count_nonzero(effective & repair)/max(1,np.count_nonzero(effective))
        if not .012 <= reliance <= .29:
            return None, agreement, []
        lines = bridge_segments(repair, rim, self.band)
        if not lines:
            return None, agreement, []
        return a, agreement, lines

    def inspect(self, anchors, door_lines, lang="de"):
        import cv2
        import numpy as np

        messages = MESSAGES["de" if lang.lower().startswith("de") else "en"]
        result = []
        for point, label, origin in anchors:
            if not (len(point) == 2 and all(type(v) in (int,float) and math.isfinite(v) for v in point)
                    and all(0 <= v < limit for v, limit in zip(point, self.size))):
                continue
            x, y = self._working_point(point)
            crop = self._crop(x,y)
            offset = crop[:2]
            local = (x-offset[0], y-offset[1])
            other_points = [(a-offset[0], b-offset[1]) for p,_,_ in anchors if p != point
                            for a,b in [self._working_point(p)]]
            wall, axes = self._barriers(crop, 0)
            alternate, other_axes = self._barriers(crop, 2)
            automatic = self._opening_candidates(axes, local, offset)
            door_candidates = list(door_lines)
            for suggestion in automatic:
                center = [(a+b)/2 for a,b in zip(*suggestion)]
                if not any(math.dist(center, [(a+b)/2 for a,b in zip(*line)]) <= self.band*max(self.sx,self.sy)*2
                           for line in door_candidates):
                    door_candidates.append(suggestion)
            sills = self._place_sills(wall, axes, offset, door_candidates, local)
            other_sills = self._place_sills(alternate, other_axes, offset, door_candidates, local)
            region, observation = interior(wall, local, self.span)
            status = "unresolved" if observation in {"anchor_on_line", "area_range"} else observation
            check, _ = interior(alternate, local, self.span)
            agreement = None
            if region is not None:
                overlap = 0 if check is None else np.count_nonzero(region & check) / np.count_nonzero(region | check)
                agreement = round(float(overlap), 3)
                neighbors = any(0 <= a < wall.shape[1] and 0 <= b < wall.shape[0] and region[b,a]
                                for a,b in other_points)
                same_sills = len(sills)==len(other_sills) and all(
                    max(math.dist(a,b) for a,b in zip(left,right)) <= self.band for left,right in zip(sills,other_sills))
                if agreement < .90 or not same_sills or neighbors:
                    region, status = None, "unstable"
                    observation = "overlap" if neighbors else "wall_sensitivity" if agreement < .90 else "sill_sensitivity"
            bridges = []
            if region is None and status != "unresolved":
                proposed, alternate_agreement, bridges = self._propose(wall, axes, local)
                if proposed is not None and not any(0 <= a < wall.shape[1] and 0 <= b < wall.shape[0] and proposed[b,a]
                                                    for a,b in other_points):
                    region, agreement, status = proposed, round(alternate_agreement,3), "candidate"
                    observation = status
                else:
                    bridges = []
            anchor_mark = self._mark([local], "point", messages["point"], offset)
            anchor_mark.update(point=list(point), bbox=[max(0,point[0]-2), max(0,point[1]-2),
                                                        min(self.size[0],point[0]+2), min(self.size[1],point[1]+2)])
            marks = [anchor_mark]
            if region is not None:
                contours, tree = cv2.findContours(region.astype("uint8"), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                outer = [contour for contour,h in zip(contours,tree[0]) if h[3]<0]
                if len(outer)==1:
                    vertices = cv2.approxPolyDP(outer[0],.9,True).reshape(-1,2)
                    if len(vertices)>=3:
                        kind = "area" if status == "closed" else "outline"
                        mark = self._mark(vertices.tolist(),kind,messages[kind],offset)
                        holes = [cv2.approxPolyDP(contour,.9,True).reshape(-1,2).tolist()
                                 for contour,h in zip(contours,tree[0]) if h[3]>=0 and cv2.contourArea(contour) >= self.band**2]
                        mark["holes"] = [self._mark(hole,kind,messages[kind],offset)["polygon"]
                                         for hole in holes if len(hole)>=3]
                        shape = self.polygon(mark["polygon"], mark["holes"])
                        if shape.is_valid and shape.area > 0:
                            marks.insert(0,mark)
                            marks.extend(self._mark(line,"bridge",messages["bridge"],offset) for line in bridges)
                if marks[0]["kind"] == "point":
                    region, status = None, "unstable"
                    observation = "invalid_outline"
            tentative_sill = observation == "sill_sensitivity"
            sill_text = messages["sill_variant" if tentative_sill else "threshold"]
            marks.extend({**self._mark(line,"threshold",sill_text,offset), "provisional":tentative_sill} for line in sills)
            for line in door_lines:
                ends = [(a-offset[0],b-offset[1]) for a,b in map(self._working_point,line)]
                if (all(0 <= a < wall.shape[1] and 0 <= b < wall.shape[0] for a,b in ends)
                        and not any(max(math.dist(a,b) for a,b in zip(sill,ends)) <= 3*self.band for sill in sills)):
                    marks.append(self._mark(ends, "door", messages["door"], offset))
            # With no accepted outline, expose the strong bands only. Parallel strokes can come from a floor grid.
            if region is None:
                a,b,A,B = crop
                axes = tuple(field[b:B,a:A] for field in self.strong_walls)
            for kind, line in inspected_segments(axes, local, self.span, self.band, region, sills):
                marks.append(self._mark(line, kind, messages[kind], offset))
            result.append({"label":label, "origin":origin, "status":status, "observation":messages[observation],
                           "cause":observation, "agreement":agreement, "marks":marks})
        for i, region in enumerate(result, 1):
            for j, mark in enumerate(region["marks"], 1):
                mark["id"] = f"G{i}.{j}"
        return result


def sill_on_wall(wall, a, b, axis, band, interior_row):
    """Place the checked doorway only where both sill ends attach to the same wall band."""
    import numpy as np

    field = wall.T if axis else wall
    lo, hi = a[axis], b[axis]
    at = round((a[1-axis] + b[1-axis]) / 2)
    h, w = field.shape
    depth = max(2*band, round(.66*(hi-lo)))
    reach = max(band, round(.18*(hi-lo)))
    if lo-reach < 0 or hi+reach >= w or at+depth < 0 or at-depth >= h:
        return None
    rows = range(max(0, at-depth), min(h, at+depth+1))
    start_search, end_search = slice(lo-reach,lo+reach+1), slice(hi-reach,hi+reach+1)
    middle = slice(lo+reach+1,hi-reach)
    if middle.stop <= middle.start:
        return None
    row = next((r for r in sorted(rows, key=lambda r: abs(r-interior_row))
                if field[r, start_search].sum() >= max(2,reach*.35)
                and field[r, end_search].sum() >= max(2,reach*.35)
                and field[r, middle].mean() <= .22), None)
    if row is None:
        return None
    start = start_search.start+int(np.flatnonzero(field[row,start_search])[-1])
    end = end_search.start+int(np.flatnonzero(field[row,end_search])[0])
    return ((row,start),(row,end)) if axis else ((start,row),(end,row))


def parallel_faces(ink, span, band):
    """Fill supported double wall strokes and omit regularly repeated lines such as hatching grids."""
    import cv2
    import numpy as np

    h,w = ink.shape
    run = np.ones((1,span),"uint8")
    lines = (ink >= .48).astype("uint8")
    lines = cv2.morphologyEx(lines,cv2.MORPH_CLOSE,np.ones((1,3),"uint8"))
    lines = cv2.morphologyEx(lines,cv2.MORPH_OPEN,run)
    soft = cv2.dilate(lines,np.ones((3,1),"uint8"))
    result = np.zeros((h,w),"uint8")
    max_depth = min(h//5, max(10, round(2.65*band)))
    for depth in range(max(4,band//2), max_depth+1):
        pair = lines[:-depth] & soft[depth:]
        # Avoid giving a grid or staircase tread the thickness of a wall.
        pair[depth:] &= 1-soft[:-2*depth]
        pair[:-depth] &= 1-soft[2*depth:]
        pair = cv2.morphologyEx(pair,cv2.MORPH_OPEN,run)
        whole = cv2.copyMakeBorder(pair,0,depth,0,0,cv2.BORDER_CONSTANT,value=0)
        result |= cv2.dilate(whole,np.ones((depth+1,1),"uint8"),anchor=(0,depth),
                             borderType=cv2.BORDER_CONSTANT,borderValue=0)
    return result


def interior(wall, point, span):
    import cv2

    x,y = point
    h,w = wall.shape
    if not (0 <= x < w and 0 <= y < h) or wall[y,x]:
        return None, "anchor_on_line"
    _, labels, stats, _ = cv2.connectedComponentsWithStats(1-wall, connectivity=4)
    index = labels[y,x]
    a,b,W,H,n = map(int, stats[index])
    if a == 0 or b == 0 or a+W == w or b+H == h:
        return None, "open"
    if min(W,H) < 2*span or n < 4*span*span or n > .65*w*h:
        return None, "area_range"
    region = labels == index
    return region, "closed"


def bridge_segments(repair, rim, band):
    """Describe only inferred parts that touch the proposed boundary."""
    import cv2
    import numpy as np

    _, labels, stats, _ = cv2.connectedComponentsWithStats(repair, connectivity=8)
    hits = set(np.unique(labels[rim.astype(bool)])) - {0}
    lines = []
    for i in sorted(hits):
        x,y,w,h,_ = map(int,stats[i])
        if max(w,h) < band or max(w,h) < 1.8*min(w,h):
            continue
        if w >= h:
            row = y + int(np.argmax((labels[y:y+h,x:x+w] == i).sum(axis=1)))
            xs = np.flatnonzero(labels[row,x:x+w] == i)
            line = [[x+int(xs[0]),row],[x+int(xs[-1]),row]]
        else:
            col = x + int(np.argmax((labels[y:y+h,x:x+w] == i).sum(axis=0)))
            ys = np.flatnonzero(labels[y:y+h,col] == i)
            line = [[col,y+int(ys[0])],[col,y+int(ys[-1])]]
        if math.dist(*line) >= band:
            lines.append(line)
    return lines


def inspected_segments(axes, point, span, band, region, sills):
    """Show the facing segments and plausible gaps, never closing a gap on this basis."""
    import cv2
    import numpy as np

    candidates = []
    gaps = []
    for axis, source in enumerate(axes):
        mask = source.T if axis else source
        contour = region.T if axis and region is not None else region
        across, along = point[1-axis], point[axis]
        h,w = mask.shape
        if not (0 <= across < h and 0 <= along < w):
            continue
        if contour is not None:
            rim = cv2.dilate(contour.astype("uint8"), np.ones((2*band+1, 2*band+1), "uint8"))
            mask = mask & rim
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        lines = []
        for x,y,width,height,_ in stats[1:]:
            if width < span or height > max(3*band, width*.25):
                continue
            left, right = int(x), int(x+width-1)
            y = int(y)
            vertical_slack = abs(across-(y+height/2))
            horizontal_slack = max(left-along, along-right, 0)
            if region is None and (vertical_slack > .44*h or horizontal_slack > .29*w):
                continue
            # Use the observed row on the interior side, where the run is continuous.
            facing = range(y + int(height)-1, y-1, -1) if across >= y+height/2 else range(y,y+int(height))
            row = next((r for r in facing if mask[r,left:right+1].mean() >= .78), None)
            if row is None:
                continue
            pixels = np.flatnonzero(mask[row,left:right+1]) + left
            start, end = int(pixels[0]), int(pixels[-1])
            if left-band <= along <= right+band and abs(row-across) <= 2*band:
                # An interior anchor cannot sit on the claimed face. Exclude local ink such as the name itself.
                continue
            grade = vertical_slack + 1.6*horizontal_slack - min(width, 5*span)*.2
            lines.append((grade,row,start,end))
        best = sorted(lines)[:9 if region is None else 11]

        def endpoints(a, b, row):
            return [[row,a],[row,b]] if axis else [[a,row],[b,row]]

        candidates.extend((grade, endpoints(a,b,row)) for grade,row,a,b in best)
        if region is not None:
            continue
        for i,(grade,r,a,b) in enumerate(best):
            for other,s,c,d in best[i+1:]:
                edge, far = (b,c) if b < c else (d,a)
                distance = far-edge
                if 2*band < distance <= 5*span and abs(r-s) <= 2*band:
                    near = (r+s)//2
                    line = endpoints(edge,far,near)
                    mid = [(a+b)/2 for a,b in zip(*line)]
                    if not any(math.dist(mid, [(a+b)/2 for a,b in zip(*sill)]) <= 2*band for sill in sills):
                        gaps.append((grade+other, line))
    return ([('wall',line) for _,line in sorted(candidates)[:12]]
            + [('gap',line) for _,line in sorted(gaps)[:5]])


def scan_wall_gaps(axes, point, span, band):
    """Rank interrupted, collinear bands near the selected interior, without using text."""
    import numpy as np

    candidates = []
    for axis, source in enumerate(axes):
        mask = source.T if axis else source
        across, along = point[1-axis], point[axis]
        search = max(90, 12*span)
        y0,y1 = max(0, across-search), min(mask.shape[0], across+search+1)
        x0,x1 = max(0, along-search), min(mask.shape[1], along+search+1)
        for row in range(y0,y1,2):
            fragments = np.flatnonzero(np.diff(np.pad(mask[row,x0:x1], (1,1)))).reshape(-1,2)
            for (a,b),(c,d) in zip(fragments,fragments[1:]):
                gap = c-b
                if not max(10, band*1.35) <= gap <= 4.6*span or min(b-a,d-c) < max(.6*span,.20*gap):
                    continue
                lo,hi = int(x0+b)-1,int(x0+c)
                score = abs(row-across)+abs((lo+hi)/2-along) - min(2*span,b-a,d-c)*.3
                candidates.append((score,axis,row,lo,hi))
    distinct = []
    for _,axis,row,lo,hi in sorted(candidates):
        if any(axis==other and abs(row-r)<=2*band and abs(lo-a)+abs(hi-b) <= max(band,.28*(hi-lo))
               for other,r,a,b in distinct):
            continue
        distinct.append((axis,row,lo,hi))
        if len(distinct)==14:
            break
    return distinct


def check_jamb_opening(image, endpoints, axis):
    """Use only the jamb gap to ask the existing door reader for a leaf, arc and wall check."""
    import numpy as np
    from opening_grounding import _swings

    a,b = endpoints
    span = b[axis]-a[axis]
    x,y = ((a[0]+b[0])/2, (a[1]+b[1])/2)
    radius = 1.72*span
    l,t = max(0,math.floor(x-radius)),max(0,math.floor(y-radius))
    r,d = min(image.width,math.ceil(x+radius)),min(image.height,math.ceil(y+radius))
    if min(r-l,d-t) < 2.5*span:
        return None
    gray = np.asarray(image.crop((l,t,r,d)).convert("L"))
    true_x, true_y = (x-l,y-t) if axis else (y-t,x-l)
    if not axis:
        gray = np.ascontiguousarray(gray.T)
    pair = [(true_x-1.35*span,true_y),(true_x+1.35*span,true_y)]
    candidates = _swings(gray, pair, .28*span)
    matching = [(f, low, high) for _,f,low,high,*_ in candidates
                if abs(f-true_x) <= .24*span and abs(low-true_y+.5*span)+abs(high-true_y-.5*span) <= .44*span]
    if len(matching) != 1:
        return None
    f,low,high = matching[0]
    return ((l+f,t+low),(l+f,t+high)) if axis else ((l+low,t+f),(l+high,t+f))
