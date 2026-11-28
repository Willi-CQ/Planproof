"""Compare reported source centres with question-independent whole-sheet enclosures."""
import hashlib
import json
from pathlib import Path
import sys

from outline_checks import DATA, write_report
from view import PILOT, ROOT


KERNEL = "https://www.kaggle.com/code/wishley12345/planproof-sheet-enclosures-20261124"
READER = "Kontursuche des PlanProof-Readers am Modellpunkt"
LINES = "Liniengeometrie des Gesamtblatts · kostenlose Kaggle-CPU"


def contains(poly, px, py):
    return sum((y>py)!=(Y>py) and px < (X-x)*(py-y)/(Y-y)+x
               for (x,y),(X,Y) in zip(poly,poly[1:]+poly[:1])) % 2 == 1


def combine(point_path, sheet_path, destination):
    report = json.loads(point_path.read_bytes())
    sheet_bytes = sheet_path.read_bytes()
    whole = json.loads(sheet_bytes)
    neutral_sha = hashlib.sha256(sheet_bytes).hexdigest()
    worker = Path(__file__).with_name("sheet_enclosures.py").read_bytes()
    # Kaggle materialises Python sources with LF line endings.
    if whole["worker_sha256"] not in {hashlib.sha256(worker).hexdigest(),hashlib.sha256(worker.replace(b"\r\n",b"\n")).hexdigest()}:
        raise ValueError("Whole-sheet output used another worker")
    if whole["packet_sha256"] != report["packet_sha256"]:
        raise ValueError("Conflicting drawing packets")
    sheets = json.loads((PILOT/"sheets.json").read_bytes())
    if set(whole["sheets"]) != {s["id"] for s in sheets}:
        raise ValueError("Unexpected set of original sheets")
    for meta in sheets:
        sheet = whole["sheets"][meta["id"]]
        if sheet["sha256"]!=meta["sha256"] or sheet["original_size"]!=[meta["width"],meta["height"]]:
            raise ValueError("Unknown drawing")
        if hashlib.sha256((ROOT/meta["path"]).read_bytes()).hexdigest()!=sheet["sha256"]:
            raise ValueError("Modified local drawing")
    report["geometry_run"] = dict(url=KERNEL, raw_sha256=neutral_sha,worker_sha256=whole["worker_sha256"],
                                  method=whole["method"],opencv=whole["opencv"])
    for row in report["rows"]:
        sheet = whole["sheets"][row["sheet_id"]]
        w,h = sheet["working_size"]
        W,H = sheet["original_size"]
        for ev in row["evidence"]:
            ev["method"] = READER
        for old in list(row["attempts"]):
            old["method"] = READER
            x,y = old["seed_px"]
            hits = [(i,region) for i,region in enumerate(sheet["regions"]) if contains(region["polygon"],x*w/W,y*h/H)]
            new = dict(seed_px=old["seed_px"],model_source_ids=old["model_source_ids"],method=LINES,
                       capture="sheet-"+old["capture"],matched_region_ids=[i for i,_ in hits],
                       status="no_enclosing_contour" if not hits else "candidate" if len(hits)==1 else "ambiguous")
            row["attempts"].append(new)
            if len(hits)==1:
                i,region = hits[0]
                poly = [[a*W/w,b*H/h] for a,b in region["polygon"]]
                xs,ys = zip(*poly)
                row["evidence"].append(dict(id=f"K{len(row['evidence'])+1}",text="Umschlossene Fläche am Modellpunkt",
                      bbox=[min(xs),min(ys),max(xs),max(ys)],polygon=poly,region_id=i,
                      stability_iou=region["stability_iou"],ink_near_boundary=region["ink_near_boundary"],
                      **{k:new[k] for k in ("seed_px","model_source_ids","method","capture")}))
        row["method"] = "Vergleich zweier geometrischer Verfahren am selben Modellpunkt"
    write_report(destination,report)


if __name__ == "__main__":
    combine(Path(sys.argv[1]),Path(sys.argv[2]),DATA/"outline-checks.json")
