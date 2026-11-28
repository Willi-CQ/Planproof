"""Read room-facing wall edges outward from a point on the original raster."""

from dataclasses import dataclass
from itertools import product
import math

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Band:
    lo: int
    hi: int
    start: int
    stop: int
    source: str
    facing: str = "both"


@dataclass(frozen=True)
class Face:
    at: int
    segments: tuple


SIDES = ("north", "south", "west", "east")


def _components(mask, min_run, kind):
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return [Band(int(y), int(y + h - 1), int(x), int(x + w - 1), kind)
            for x, y, w, h, area in stats[1:]
            if w >= min_run and h <= max(3, .17*w) and area >= .44*w*h]


def _solid_faces(tracks, min_run, min_depth):
    """Read normal transitions without joining connected walls through their corners."""
    bands = []
    depth = np.ones((min_depth,1),np.uint8)
    previous = np.pad(tracks[:-1], ((1,0),(0,0)))
    following = np.pad(tracks[1:], ((0,1),(0,0)))
    for offset, adjacent, side in ((0,previous,"low"), (min_depth-1,following,"high")):
        body = cv2.erode(tracks, depth, anchor=(0,offset), borderType=cv2.BORDER_CONSTANT,borderValue=0)
        ends = body & (1-adjacent)
        _,_,stats,_ = cv2.connectedComponentsWithStats(ends, connectivity=8)
        bands.extend(Band(int(y),int(y+h-1),int(x),int(x+w-1),"solid_stroke",side)
                     for x,y,w,h,n in stats[1:]
                     if w>=min_run and h<=max(5,.055*w) and n>=.62*w)
    return bands


def _ink_bands(ink, min_run, min_depth, max_depth):
    """Locate continuous solid strokes or two outlines with physical ink between them."""
    kernel = np.ones((1, min_run), np.uint8)
    stable = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((1,3),np.uint8))
    tracks = cv2.morphologyEx(stable, cv2.MORPH_OPEN, kernel)
    solid = cv2.morphologyEx(tracks, cv2.MORPH_OPEN,
                             np.ones((min_depth, min_run), np.uint8))
    confirmed = _solid_faces(tracks, min_run, min_depth)
    lines = sorted(_components(tracks & (1-solid), min_run, "thin_line"), key=lambda s: s.lo)
    for i, top in enumerate(lines):
        for bottom in lines[i+1:]:
            depth = bottom.lo - top.hi - 1
            if depth > max_depth:
                break
            if depth < min_depth:
                continue
            x, X = max(top.start, bottom.start), min(top.stop, bottom.stop)
            span = X-x+1
            if span < min_run or span < .45*min(top.stop-top.start+1, bottom.stop-bottom.start+1):
                continue
            # Check the middle, away from perpendicular endpoints. A tiled floor contains many lines,
            # but fills the space between two adjacent lines in very few columns.
            trim = max(1, span//10)
            fill = ink[top.hi+1:bottom.lo, x+trim:X+1-trim]
            minimum_column = max(1, round(.095*depth))
            if fill.mean() >= .12 and np.mean(fill.sum(axis=0) >= minimum_column) >= .55:
                confirmed.append(Band(top.lo, bottom.hi, x, X, "filled_between_faces"))
                continue
            # A hollow wall needs a cap that actually connects both lines at an endpoint.
            def cap(a, b):
                return np.max(np.mean(ink[top.hi:bottom.lo+1, a:b], axis=0), initial=0) >= .86

            bound = max(2, min(depth//3, min_run//5))
            shares_start = abs(top.start-bottom.start) <= bound
            shares_end = abs(top.stop-bottom.stop) <= bound
            if ((shares_start and cap(max(0,x-bound), x+bound+1)) or
                    (shares_end and cap(max(0,X-bound), X+bound+1))):
                confirmed.append(Band(top.lo, bottom.hi, x, X, "capped_wall_faces"))
                continue
            # Two empty outlines on a long structural run are useful as a weaker candidate.
            # Look at the actual surrounding stroke field and reject regularly spaced alternates.
            period = bottom.lo-top.lo
            if span < max(2*min_run, 4*period):
                continue
            if any(np.mean(tracks[max(0,k-2):min(tracks.shape[0],k+3), x+trim:X+1-trim].any(axis=0))>=.45
                    for k in (top.lo-period,bottom.lo+period) if 0<=k<tracks.shape[0]):
                continue
            confirmed.append(Band(top.lo, bottom.hi, x, X, "parallel_strokes"))
    return confirmed


def _intervals(spans, start, stop, slack=0):
    intervals = []
    for lo, hi in sorted(spans):
        lo, hi = max(start, lo), min(stop, hi)
        if hi <= lo:
            continue
        if intervals and lo <= intervals[-1][1] + slack:
            intervals[-1] = intervals[-1][0], max(hi, intervals[-1][1])
        else:
            intervals.append((lo, hi))
    return intervals


def _face_choices(bands, anchor, cross, positive, radius, tolerance, min_run):
    queue = []
    for band in bands:
        if band.facing not in {"both", "low" if positive else "high"}:
            continue
        face = band.lo if positive else band.hi
        distance = face - anchor if positive else anchor - face
        if distance < max(tolerance*2, min_run//3):
            continue
        if band.start > cross+.76*radius or band.stop < cross-.76*radius:
            continue
        queue.append((face, band))
    groups = []
    for face, band in sorted(queue, key=lambda item: item[0]):
        if groups and abs(face-groups[-1][0][0]) <= tolerance:
            groups[-1].append((face, band))
        else:
            groups.append([(face, band)])
    ranked = []
    for group in groups:
        at = max(face for face, _ in group) if not positive else min(face for face, _ in group)
        spans = [(b.start, b.stop, b.source) for _, b in group]
        compared = _intervals([(a,b) for a,b,_ in spans], cross-.42*radius, cross+.42*radius)
        center_support = sum(hi-lo for lo,hi in compared)
        if center_support < min_run:
            continue
        miss = min(max(0, lo-cross, cross-hi) for lo, hi in compared)
        priority = center_support*.72 - abs(at-anchor)*.60 - miss*1.4
        ranked.append((priority, Face(at, tuple(spans))))
    return [face for _, face in sorted(ranked, key=lambda item: -item[0])[:7]]


def _coverage(face, a, b):
    intervals = _intervals([(l,r) for l,r,_ in face.segments], a, b)
    return sum(r-l for l,r in intervals)/(b-a), intervals


def _has_divider(faces, extent, low, high, tolerance):
    a, b = extent
    for face in faces:
        if not low + 2*tolerance < face.at < high - 2*tolerance:
            continue
        support, ranges = _coverage(face, a, b)
        margin = max(3*tolerance, .045*(b-a))
        if support >= .61 and ranges[0][0] <= a+margin and ranges[-1][1] >= b-margin:
            return True
    return False


def _rectangle(choices, point, radius, min_run, tolerance):
    best = None
    crossing = False
    for sides in product(*choices):
        north, south, west, east = sides
        x0, y0, x1, y1 = west.at, north.at, east.at, south.at
        width, height = x1-x0, y1-y0
        if min(width,height) < 1.8*min_run or min(width,height)/max(width,height) < .13:
            continue
        arcs = [(x0,x1),(x0,x1),(y0,y1),(y0,y1)]
        extents = [_coverage(face, *span) for face, span in zip(sides, arcs)]
        scores = [support for support, _ in extents]
        if min(scores) < .42:
            continue
        # Prefer physical wall junctions over rectangles whose corners need four virtual joins.
        tol = max(4*tolerance, .065*min(width,height))
        near_corner = [(segments[0][0]-a <= tol, b-segments[-1][1] <= tol)
                       for (_, segments), (a,b) in zip(extents, arcs)]
        corners = sum(near_corner[h][v] and near_corner[2+v][h] for h in (0,1) for v in (0,1))
        if corners < 2:
            continue
        dx, dy = point
        if (_has_divider(choices[0] + choices[1], (x0,x1), y0,y1,tolerance) or
                _has_divider(choices[2] + choices[3], (y0,y1), x0,x1,tolerance)):
            crossing = True
            continue
        center_offset = (abs(2*dx-x0-x1)+abs(2*dy-y0-y1))/max(1,width+height)
        mean = sum(scores)*.25
        confidence = .39*min(scores)+.39*mean+.055*corners - .13*(width+height)/radius - .05*center_offset
        if best is None or confidence > best[0]:
            best = confidence, sides, (x0,y0,x1,y1), scores, corners
    return best, crossing


def _segments(face, start, stop, axis, tolerance, opening_lines, side):
    def mark(kind, begin, end, source):
        line = [[begin,face.at],[end,face.at]] if axis == 0 else [[face.at,begin],[face.at,end]]
        return {"kind":kind,"line":line,"side":side,"support":1.0 if kind != "gap" else 0.0,"source":source}

    strong = [(a,b,source) for a,b,source in face.segments if source!="parallel_strokes"]
    firm_ranges = _intervals([(a,b) for a,b,_ in strong],start,stop,slack=2)
    supports = _intervals([(a,b) for a,b,_ in face.segments],start,stop,slack=2)
    output = []
    for a,b in firm_ranges:
        kinds = [source for l,r,source in strong if min(r,b)-max(l,a)>0]
        source = next(k for k in ("solid_stroke","filled_between_faces","capped_wall_faces") if k in kinds)
        output.append(mark("wall",a,b,source))
    remainder = list(zip([start]+[b for _,b in firm_ranges],[a for a,_ in firm_ranges]+[stop]))
    for a,b in remainder:
        for l,r in _intervals(supports,a,b):
            if r-l>tolerance:
                output.append({**mark("wall",l,r,"parallel_strokes"),"support":.6})
    missing = zip([start]+[b for _,b in supports], [a for a,_ in supports]+[stop])
    for a,b in missing:
        if b-a <= 2*tolerance:
            continue
        supported = False
        for p1,p2 in opening_lines:
            l,r = sorted((p1[axis],p2[axis]))
            limit = max(4*tolerance, .36*(r-l))
            jamb_slack = max(2*tolerance,.23*(r-l))
            double_jamb = any(abs(end-a)<=2*tolerance for _,end in firm_ranges) and any(
                abs(begin-b)<=2*tolerance for begin,_ in firm_ranges)
            if (double_jamb and abs(p1[1-axis]-p2[1-axis]) <= limit and
                    max(abs(p[1-axis]-face.at) for p in (p1,p2)) <= limit and
                    abs(l-a)<=jamb_slack and abs(r-b)<=jamb_slack and
                    min(r,b)-max(l,a) >= .66*(b-a) and .60*(b-a) < r-l <= 1.5*(b-a)):
                output.append(mark("threshold",a,b,"opening_and_two_jambs"))
                supported = True
                break
        if not supported:
            output.append(mark("gap",a,b,"unverified_between_wall_segments"))
    return output


def _crop_gray(image, bounds):
    crop = image.crop(bounds)
    if "A" in crop.getbands() or "transparency" in crop.info:
        rgba = crop.convert("RGBA")
        white = Image.new("RGBA", rgba.size, "white")
        white.alpha_composite(rgba)
        crop = white
    return np.array(crop.convert("L"))


def _partial_face(faces, normal, tangent, radius, min_run, axis, tolerance, opening_lines):
    """Favor the nearest wall bracketing the anchor. A far continuous wall can be another room."""
    ranked = []
    for face in faces:
        measured = [(a,b) for a,b,source in face.segments if source != "parallel_strokes"]
        span = .46*radius
        spans = _intervals(measured,tangent-span,tangent+span)
        if not spans:
            continue
        support = sum(b-a for a,b in spans)
        if support < max(1.6*min_run,.075*radius):
            continue
        miss = min(max(0,a-tangent,tangent-b) for a,b in spans)
        bracket = spans[0][0] <= tangent <= spans[-1][1]
        score = abs(face.at-normal)+1.05*miss-.22*support-.095*radius*bracket
        evidence = _segments(face, min(a for a,b,_ in face.segments),max(b for a,b,_ in face.segments),
                             axis,tolerance,opening_lines,"") if opening_lines else []
        if any(m["kind"]=="threshold" for m in evidence):
            score -= .36*radius
        ranked.append((score,face))
    return min(ranked, key=lambda item:item[0])[1] if ranked else None


def _floor_seed(ink, anchor, label_bbox, tolerance):
    """Recover clear paper near a glyph while retaining the original selection."""
    x,y = anchor
    if not ink[y,x]:
        return anchor
    limit = min(48, max(12, (label_bbox[3]-label_bbox[1])//2+tolerance if label_bbox else 3*tolerance))
    # The threshold checks clearance to real ink. No OCR bounding box is erased from the plan.
    x0,y0,x1,y1 = max(0,x-limit),max(0,y-limit),min(ink.shape[1],x+limit+1),min(ink.shape[0],y+limit+1)
    crop = ink[y0:y1,x0:x1]
    _, components, stats, _ = cv2.connectedComponentsWithStats(crop, connectivity=8)
    c = int(components[y-y0,x-x0])
    p,q,w,h,_ = map(int,stats[c])
    if p==0 or q==0 or p+w==crop.shape[1] or q+h==crop.shape[0]:
        return None
    paper = 1-crop
    _, free = cv2.connectedComponents(paper,connectivity=4)
    exterior = np.unique(np.concatenate((free[:,0],free[:,-1],free[0],free[-1])))
    distance = cv2.distanceTransform(paper,cv2.DIST_L2,5)
    ys,xs = np.nonzero((distance>=max(2,tolerance*.7)) & np.isin(free, exterior))
    if not len(xs):
        return None
    ds = (xs+x0-x)**2+(ys+y0-y)**2
    best = int(np.argmin(ds))
    return int(xs[best]+x0),int(ys[best]+y0)


class NativeRoomReader:
    """A compact wall-face search. The label starts the search and supplies no wall measurements."""

    def __init__(self, image):
        self.image = image

    def inspect(self, point, label_bbox=None, opening_lines=()):
        width, height = self.image.size
        if len(point) != 2 or not all(math.isfinite(v) and 0 <= v < bound
                                      for v, bound in zip(point, (width,height))):
            raise ValueError("Room point is outside the original raster")
        extent = max(width,height)
        radius = int(min(1650, max(185, .27*extent)))
        x,y = (min(round(v),size-1) for v,size in zip(point,(width,height)))
        u,v,U,V = max(0,x-radius),max(0,y-radius),min(width,x+radius+1),min(height,y+radius+1)
        gray = _crop_gray(self.image,(u,v,U,V))
        cut, _ = cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        ink = (gray <= min(173,max(80,cut+3))).astype(np.uint8)
        crop_label = None
        if label_bbox is not None and len(label_bbox)==4:
            a,b,A,B = (round(p) for p in label_bbox)
            if 0 < B-b <= .064*radius and 0 < A-a <= .44*radius and a<=x<=A and b<=y<=B:
                crop_label = (a-u,b-v,A-u,B-v)
        run = max(15,round(.029*radius))
        depth = max(3,round(.0039*radius))
        tolerance = max(3,round(.0048*radius))
        local = _floor_seed(ink,(x-u,y-v),crop_label,tolerance)
        if local is None:
            return {"status":"unresolved","point":list(point),"seed":None,"polygon":None,"segments":[],
                    "metrics":{"crop":[u,v,U,V],"native":True,"cause":"anchor_on_ink"}}
        lx,ly = local
        def facing(thickness):
            bands = [_ink_bands(view,run,thickness,max(10,round(.075*radius))) for view in (ink,ink.T)]
            return [_face_choices(bands[i], normal,cross,positive,radius,tolerance,run)
                    for i,(normal,cross) in enumerate(((ly,lx),(lx,ly))) for positive in (False,True)]

        choices = facing(depth)
        best, crossing = _rectangle(choices,local,radius,run,tolerance)
        valid_lines = [line for line in opening_lines if len(line) == 2 and all(
            len(p)==2 and all(math.isfinite(c) for c in p) for p in line)]
        local_openings = [tuple((a-u,b-v) for a,b in line) for line in valid_lines]
        polygon = None
        segments = []
        observed_faces = {}
        metrics = {"crop":[u,v,U,V],"native":True,"axis_candidates":list(map(len,choices)),
                   "competing_divider":crossing}
        if best is not None:
            _, selected, (a,b,A,B), scores,corners = best
            # A rectangular result is one shape hypothesis, even if it has measurable wall support.
            if min(scores)>=.49 and sum(scores)/4>=.66:
                polygon = [[u+a,v+b],[u+A,v+b],[u+A,v+B],[u+a,v+B]]
                for index,(face,span) in enumerate(zip(selected,((a,A),(a,A),(b,B),(b,B)))):
                    segments.extend(_segments(face,*span,index//2,tolerance,local_openings,SIDES[index]))
                    observed_faces[SIDES[index]] = face.at + (v if index<2 else u)
            metrics.update(side_coverage=dict(zip(SIDES,(round(s,3) for s in scores))), corner_count=corners,
                           coverage_mean=round(sum(scores)/4,3), coverage_min=round(min(scores),3),
                           candidate_bounds=[u+a,v+b,u+A,v+B])
        if polygon is None:
            detail = max(3,round(.0025*radius))
            details = facing(detail) if detail<depth else [[] for _ in SIDES]
            for index,faces in enumerate([a+b for a,b in zip(choices,details)]):
                normal,tangent = (ly,lx) if index<2 else (lx,ly)
                face = _partial_face(faces,normal,tangent,radius,run,index//2,tolerance,local_openings)
                if face is None:
                    continue
                observed_faces[SIDES[index]] = face.at + (v if index<2 else u)
                a,b = min(l for l,_,_ in face.segments), max(r for _,r,_ in face.segments)
                span = round(.44*radius)
                segments.extend(_segments(face,max(a,tangent-span),min(b,tangent+span),index//2,tolerance,
                                          local_openings,SIDES[index]))
            metrics["cause"] = "incomplete_wall_support" if best else "no_four_side_fit"
        for mark in segments:
            mark["line"] = [[a+u,b+v] for a,b in mark["line"]]
        seed = list(point) if local==(x-u,y-v) else [u+lx,v+ly]
        metrics.update(wall_count=sum(m["kind"]=="wall" for m in segments),
                       gap_count=sum(m["kind"]=="gap" for m in segments),
                       threshold_count=sum(m["kind"]=="threshold" for m in segments),
                       observed_face_coordinates=observed_faces,
                       seed_shift=round(math.dist(point,seed),3))
        return {"status":"outline" if polygon else "partial" if segments else "unresolved",
                "point":list(point),"seed":seed,"polygon":polygon,"segments":segments,"metrics":metrics}
