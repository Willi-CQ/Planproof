"""Check door candidates along room-facing wall lines in the original raster."""

import math

import cv2
import numpy as np

from opening_grounding import _swings
from room_local_pixels import _crop_gray


def _coordinates(bbox, axis):
    x, y, right, bottom = bbox
    return (x, right, y, bottom) if axis == 0 else (y, bottom, x, right)


def _xy(s, n, axis):
    return [round(float(s), 2), round(float(n), 2)] if axis == 0 else [round(float(n), 2), round(float(s), 2)]


def _crop(image, axis, s, end, n, far):
    return _crop_gray(image, (s, n, end, far)).T if axis == 0 else _crop_gray(image, (n, s, far, end))


def _bounds(image, axis, s, end, n, far):
    return (max(0, math.floor(s)), min(image.size[axis], math.ceil(end)),
            max(0, math.floor(n)), min(image.size[1-axis], math.ceil(far)))


def _matches(line, axis, lo, hi, middle):
    a, b = sorted(line, key=lambda p: p[axis])
    span = hi-lo
    return (abs(b[axis]-a[axis]) > 1.5*abs(b[1-axis]-a[1-axis])
            and max(abs(a[axis]-lo), abs(b[axis]-hi)) <= .28*span
            and abs((a[1-axis]+b[1-axis])/2-middle) <= .40*span)


def _read_swing(image, axis, lo, hi, n):
    """Reuse the raster leaf/arc check in a corridor around the opening."""
    span = hi-lo
    center = (lo+hi)/2
    s, end, near, far = _bounds(image, axis, center-1.25*span, center+1.25*span, n-1.65*span, n+1.65*span)
    gray = _crop(image, axis, s, end, near, far)
    corridor = [(n-near-1.24*span, center-s), (n-near+1.24*span, center-s)]
    for _, x, low, high, _, _, leaves, _ in _swings(np.ascontiguousarray(gray), corridor, .37*span):
        line = [_xy(s+low, near+x, axis), _xy(s+high, near+x, axis)]
        if _matches(line, axis, lo, hi, n) and .58*span <= high-low <= 1.5*span:
            return line, leaves
    return None, None


def inspect_profile(image, bbox, axis, face, *, verified_line=None):
    """Return the measured gap, each jamb witness, and any independent door evidence."""
    lo, hi, n0, n1 = _coordinates(bbox, axis)
    middle = (n0+n1)/2
    symbol, leaves = (verified_line, None) if verified_line is not None else _read_swing(image, axis, lo, hi, middle)
    if symbol:
        lo, hi = sorted(p[axis] for p in symbol)
    width = hi-lo
    s, end, n, far = _bounds(image, axis, lo-.44*width, hi+.44*width, n0-.09*width, n1+.09*width)
    band = [_xy(s,n,axis), _xy(end,n,axis), _xy(end,far,axis), _xy(s,far,axis)]
    hint_normal = max(n,min(face,far))
    hint = [_xy(lo,hint_normal,axis), _xy(hi,hint_normal,axis)]
    result = {"band":band, "jambs":[None,None], "extent":hint, "line":None,
              "door_evidence":"earlier_swing" if verified_line else "local_swing" if symbol else None,
              "leaves":leaves}
    positions = np.arange(s, end)
    before = (positions >= lo-.23*width) & (positions <= lo-.045*width)
    after = (positions >= hi+.045*width) & (positions <= hi+.23*width)
    inside = (positions >= lo+.19*width) & (positions <= hi-.19*width)
    if not (before.any() and after.any() and inside.any() and far > n):
        return result
    raw = (_crop(image, axis, s, end, n, far) < 175).astype("uint8")
    # Suppress short transverse strokes such as a floor grid without filling ink over the opening.
    ink = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((max(3,round(.055*width)) | 1, 1),"uint8"))
    inner = ink[inside].mean(0)
    flank_profiles = [ink[side].mean(0) for side in (before,after)]
    flank_columns = [(p >= .35) & (inner <= .60*p) for p in flank_profiles]

    for i, (found, probe) in enumerate(zip(flank_columns,(before,after))):
        if found.sum() >= 2:
            column = min(np.flatnonzero(found),key=lambda c:abs(n+c-face))
            hits = positions[probe & (ink[:,column] > 0)]
            result["jambs"][i] = _xy(hits[-1 if i == 0 else 0], n+column, axis)

    overlap = flank_columns[0] & flank_columns[1]
    if overlap.sum() < 2:
        return result
    profile = ink[:,overlap].mean(1)
    smooth = max(3,round(.024*width)) | 1
    profile = np.convolve(profile,np.full(smooth,1/smooth),mode="same")
    wall_level = min(profile[before].mean(), profile[after].mean())
    if wall_level < .32:
        return result
    clear = profile <= .52*wall_level
    cuts = np.flatnonzero(clear[1:] != clear[:-1])+1
    run = next((run for run in np.split(positions,cuts)
                if clear[run[0]-s] and run[0] <= (lo+hi)/2 <= run[-1]),None)
    if (run is None or not .58*width <= len(run) <= 1.40*width
            or max(abs(run[0]-lo),abs(run[-1]-hi)) > .23*width
            or run[0] == s or run[-1] == end-1):
        return result
    cross = min(np.flatnonzero(overlap),key=lambda c:abs(n+c-face))
    result["extent"] = [_xy(run[0],n+cross,axis),_xy(run[-1],n+cross,axis)]
    if symbol and all(result["jambs"]) and abs(n+cross-face) <= max(4,.17*width):
        result["line"] = result["extent"]
    return result


def overlaps_profile(line, check):
    """Compare an older gap or threshold with the checked line in original pixels."""
    axis = check["axis"]
    a,b = check["extent"]
    return _matches(line, axis, a[axis], b[axis], (a[1-axis]+b[1-axis])/2)


def review_openings(image, segments, model_doors, verified_lines):
    """Bind detector search windows to this room's observed wall pieces."""
    walls = [m for m in segments if m["kind"] == "wall" and m["source"] != "parallel_strokes"]
    candidates = [{"bbox":m["bbox"], "source":"junction"} for m in model_doors]
    for line in verified_lines:
        axis = int(abs(line[0][1]-line[1][1]) > abs(line[0][0]-line[1][0]))
        lo, hi = sorted(p[axis] for p in line)
        normal = sum(p[1-axis] for p in line)/2
        if not any(_matches(line,axis,*_coordinates(c["bbox"],axis)[:2],
                            sum(_coordinates(c["bbox"],axis)[2:])/2) for c in candidates):
            pad = .16*(hi-lo)
            points = [_xy(lo,normal-pad,axis),_xy(hi,normal+pad,axis)]
            candidates.insert(0,{"bbox":[*points[0],*points[1]],"source":"checked_opening"})

    results = []
    for candidate in candidates:
        x,y,X,Y = candidate["bbox"]
        axis = int(Y-y > X-x)
        lo,hi,n0,n1 = _coordinates(candidate["bbox"],axis)
        span = hi-lo
        if span < 18 or span > .17*min(image.size) or span < 1.35*(n1-n0):
            continue
        mid, normal = (lo+hi)/2, (n0+n1)/2
        nearby = []
        for wall in walls:
            a,b = wall["line"]
            start,end = sorted((a[axis],b[axis]))
            behind = max(start-mid, mid-end, 0)
            offset = abs(a[1-axis]-normal)
            if end-start >= .19*span and offset <= .44*span and behind <= .80*span:
                nearby.append((offset+.22*behind, a[1-axis], wall["side"]))
        if not nearby:
            continue
        _, face, side = min(nearby)
        verified = next((line for line in verified_lines if _matches(line,axis,lo,hi,normal)),None)
        check = inspect_profile(image,candidate["bbox"],axis,face,verified_line=verified)
        results.append({**check, "side":side, "axis":axis, "source":candidate["source"]})
        if len(results) == 8:
            break
    return results
