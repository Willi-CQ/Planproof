"""Find stable enclosed regions without seeing any questions, model boxes or references."""
import hashlib
import io
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np
from PIL import Image


def region_labels(walls, gap):
    def closed(size):
        return cv2.morphologyEx(walls, cv2.MORPH_CLOSE, np.ones(size, np.uint8))
    boundary = cv2.bitwise_or(closed((1,gap)), closed((gap,1)))
    # Give 1-pixel diagonal connections a closed boundary in the paper raster.
    return cv2.connectedComponentsWithStats(255-cv2.dilate(boundary,np.ones((3,3),np.uint8)), connectivity=4)


def regions(gray):
    h,w = gray.shape
    scale = max(w,h)
    _,ink = cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    length = max(5, round(scale*.005))
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1,length),np.uint8))
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((length,1),np.uint8))
    walls = cv2.bitwise_or(horizontal,vertical)
    first, labels, stats, _ = region_labels(walls, max(3,round(scale*.008))|1)
    _, check, check_stats, _ = region_labels(walls, max(3,round(scale*.016))|1)
    near_ink = cv2.dilate(ink,np.ones((7,7),np.uint8))
    result = []
    for k in range(1,first):
        x,y,rw,rh,area = map(int,stats[k])
        if (x<=0 or y<=0 or x+rw>=w or y+rh>=h or min(rw,rh)<scale*.012
                or not .00025*w*h <= area <= .13*w*h or area < .25*rw*rh):
            continue
        local = labels[y:y+rh,x:x+rw] == k
        overlap = np.bincount(check[y:y+rh,x:x+rw][local])
        if len(overlap) < 2:
            continue
        alt = 1+int(overlap[1:].argmax())
        shared = int(overlap[alt])
        union = area+int(check_stats[alt,cv2.CC_STAT_AREA])-shared
        agreement = shared/union
        if agreement < .9:
            continue
        candidates,_ = cv2.findContours(local.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        contour = max(candidates,key=cv2.contourArea)
        outline = np.zeros((rh,rw),np.uint8)
        cv2.drawContours(outline,[contour],-1,255,1)
        ink_fraction = np.mean(near_ink[y:y+rh,x:x+rw][outline>0]>0)
        # Exclude cells dominated by hatching and require visible wall strokes.
        if ink_fraction < .80 or np.mean(ink[y:y+rh,x:x+rw][local]>0) > .24:
            continue
        points = cv2.approxPolyDP(contour,1.25,True).reshape(-1,2)
        if len(points)<3:
            continue
        result.append({"polygon":(points+[x,y]).tolist(),"stability_iou":round(agreement,4),
                       "ink_near_boundary":round(float(ink_fraction),4)})
    return result


def main():
    root = Path("/kaggle/input")
    files = list(root.glob("**/planproof-direct-public-inputs-20261124/**/input.json"))
    if files:
        manifest, = files
        payload = json.loads(manifest.read_bytes())
        read = lambda name:(manifest.parent/name).read_bytes()
    else:
        archive, = root.glob("**/planproof-direct-public-inputs-20261124/**/direct-public.zip")
        zipped = zipfile.ZipFile(archive)
        payload = json.loads(zipped.read("input.json"))
        read = zipped.read
    report = {"packet_sha256":payload["packet_sha256"],"worker_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "method":"axis_aligned_enclosures_v1","opencv":cv2.__version__,"sheets":{}}
    for sheet in payload["sheets"]:
        raw = read(sheet["file"])
        if hashlib.sha256(raw).hexdigest() != sheet["sha256"]:
            raise ValueError("Sheet bytes differ from manifest")
        with Image.open(io.BytesIO(raw)) as img:
            width,height = img.size
            factor = min(1,2400/max(img.size))
            gray = np.asarray(img.convert("L").resize((round(width*factor),round(height*factor)),Image.Resampling.LANCZOS))
        results = regions(gray)
        report["sheets"][sheet["id"]] = {"sha256":sheet["sha256"],"original_size":[width,height],
            "working_size":[gray.shape[1],gray.shape[0]],"regions":results}
        print(sheet["id"],len(results),flush=True)
    Path("/kaggle/working/enclosures.json").write_text(json.dumps(report),encoding="utf8")


if __name__ == "__main__":
    main()
