"""Score PlanProof's point-selected contours against the original CVC-FP annotations."""

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
from xml.etree import ElementTree
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import polylabel

from room_trace import SheetWalls
from sheet_enclosures import regions as baseline_regions


ZIP_SHA = "3c636ed188fb4877f7070e138ae500c1105add561d913f5a359725d03d4c881a"
DEVELOPMENT = ("3", "Ic_JN0702_sommaire", "IIa_BA0710")
TEST = ("p1", "6", "9", "Ia_GY0401_sommaire", "Ib_PR0901_sommaire", "Ib_GY0301_sommaire",
        "IIa_MN0605", "IIb_CS0801", "IId_HT0601")


def annotations(archive, name):
    stem = "ImagesGT/" + name
    reference, = [p for p in archive.namelist() if p.startswith(stem+"_gt_") and p.endswith(".svg")]
    image, = [p for p in archive.namelist() if str(PurePosixPath(p).with_suffix("")) == stem]
    root = ElementTree.fromstring(archive.read(reference))
    im = Image.open(io.BytesIO(archive.read(image)))
    size = tuple(int(root.find("{*}" + name).text) for name in ("width", "height"))
    if size != im.size:
        raise ValueError(f"Reference geometry differs from source image frame for {name}")
    rooms = []
    for element in root.findall("{*}polygon"):
        if element.get("class") != "Room":
            continue
        source = re.findall(r"-?\d+(?:\.\d+)?", element.get("points"))
        coords = list(zip(map(float, source[::2]), map(float, source[1::2]), strict=True))
        if len(coords) >= 3:
            shape = Polygon(coords)
            rooms.append((element.get("id"), shape))
    return im, rooms


def boundary_iou(a, b, tolerance):
    """Overlap of the inner boundary bands at the fixed original-pixel tolerance."""
    x,y,X,Y = a.union(b).bounds
    left, top, right, bottom = [int(v) for v in (x-2, y-2, X+3, Y+3)]
    bands = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*tolerance+1, 2*tolerance+1))
    for polygon in (a,b):
        mask = np.zeros((bottom-top, right-left), dtype="uint8")
        for part in polygon.geoms if isinstance(polygon, MultiPolygon) else (polygon,):
            outer = np.rint(np.array(part.exterior.coords)-[left,top]).astype("int32")
            cv2.fillPoly(mask, [outer], 1)
            holes = [np.rint(np.array(h.coords)-[left,top]).astype("int32") for h in part.interiors]
            if holes:
                cv2.fillPoly(mask, holes, 0)
        bands.append(mask ^ cv2.erode(mask, kernel))
    return np.count_nonzero(bands[0] & bands[1]) / max(1, np.count_nonzero(bands[0] | bands[1]))


def run(archive, name, baseline=False):
    im, refs = annotations(archive, name)
    if baseline:
        scaled = im.convert("L")
        scaled.thumbnail((2400,2400),Image.Resampling.LANCZOS)
        sx,sy = im.width/scaled.width,im.height/scaled.height
        contours = [Polygon([(x*sx,y*sy) for x,y in region["polygon"]])
                    for region in baseline_regions(np.asarray(scaled))]
    else:
        walls = SheetWalls(im)
    output = []
    for room_id, reference in refs:
        if not reference.is_valid or reference.area <= 0:
            output.append({"id":room_id,"status":"invalid_reference"})
            continue
        anchor = polylabel(reference, tolerance=2)
        result = {"id":room_id, "point":[anchor.x,anchor.y]}
        if baseline:
            selected = [p for p in contours if p.is_valid and p.covers(anchor)]
            poly = selected[0] if len(selected)==1 else None
            result["status"] = "baseline" if poly is not None else "unresolved"
        else:
            trace, = walls.inspect([([anchor.x,anchor.y], "", "selection")], [], "en")
            result.update(status=trace["status"],thresholds=sum(mark["kind"] == "threshold" for mark in trace["marks"]))
            geometry = next((m for m in trace["marks"] if m["kind"] in {"area", "outline"}),None)
            poly = Polygon(geometry["polygon"], geometry.get("holes", [])) if geometry else None
        if poly is not None:
            if not poly.is_valid:
                result.update(status="invalid_prediction")
            else:
                common = poly.intersection(reference).area
                result.update(iou=common / poly.union(reference).area,
                              boundary_iou=boundary_iou(poly,reference,max(2,round(.004*max(im.size)))),
                              area_error=abs(poly.area/reference.area-1),
                              spans_other_rooms=[other for other,region in refs if region.is_valid and other!=room_id
                                                 and poly.intersection(region).area >= .2*region.area])
        output.append(result)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--split",choices=("dev","test"),required=True)
    parser.add_argument("--baseline",action="store_true",help="Use the earlier whole-sheet enclosure reader")
    args = parser.parse_args()
    if hashlib.sha256(args.archive.read_bytes()).hexdigest() != ZIP_SHA:
        raise ValueError("Unexpected CVC-FP archive version")
    summary = {}
    with ZipFile(args.archive) as archive:
        for name in DEVELOPMENT if args.split=="dev" else TEST:
            records = run(archive,name,args.baseline)
            summary[name] = records
            print(name, "rooms", len(records), "polygons", sum("iou" in r for r in records),
                  "IoU >= .75", sum(r.get("iou",0)>=.75 for r in records), flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
