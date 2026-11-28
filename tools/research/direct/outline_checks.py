"""Probe enclosed geometry around reported object centres on the eight public sheets."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from reader import ROOT, URL, call, health
from view import PILOT, load_system


DATA = ROOT / ".brain/free-agent/20261124"
CACHE = ROOT / ".artifacts/evidence-review-20261124/point-captures"
# The deployed point tool routes a room request using a syntactically valid room
# identifier. With room_point supplied, inspect_room uses only the point.
QUERY = "Locate room R-1."


def write_report(path, value):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def verified_outline(body, transport, seed):
    if (body.get("source_sha256") != transport["payload_sha256"] or body.get("coordinates") != "image_pixels"
        or [body.get("width"), body.get("height")] != [transport["payload_width"], transport["payload_height"]]
        or body.get("page") != 1 or body.get("program", {}).get("op") != "locate_room"):
        raise ValueError("Reader returned an unexpected operation, image or coordinate frame")
    if body.get("status") != "answered":
        return None
    marks = [m for m in body.get("evidence", []) if m.get("kind") == "room_polygon"]
    if len(marks) != 1:
        raise ValueError("Expected one returned outline")
    polygon = marks[0]["polygon"]
    w,h = body["width"],body["height"]
    if len(polygon) < 3 or not all(len(p) == 2 and all(type(x) in (int,float) and math.isfinite(x) for x in p)
                                  and 0 <= p[0] <= w and 0 <= p[1] <= h for p in polygon):
        raise ValueError("Invalid polygon coordinates")
    sx, sy = seed[0]*w, seed[1]*h
    edges = list(zip(polygon, polygon[1:]+polygon[:1]))
    if not sum((y1>sy)!=(y2>sy) and sx < (x2-x1)*(sy-y1)/(y2-y1)+x1
               for (x1,y1),(x2,y2) in edges) % 2:
        return None
    return [[x*transport["original_width"]/w, y*transport["original_height"]/h] for x,y in polygon]


def run(archived=None, destination=None):
    question_bytes = (PILOT / "questions.json").read_bytes()
    sheet_bytes = (PILOT / "sheets.json").read_bytes()
    packet = hashlib.sha256(sheet_bytes + question_bytes).hexdigest()
    sheets = json.loads(sheet_bytes)
    questions = json.loads(question_bytes)["questions"]
    vision = load_system(DATA/"vision-evidence.json", questions, sheets, packet)
    reader = load_system(DATA/"reader.json", questions, sheets, packet)
    transports = json.loads((ROOT/".artifacts/direct-review-20261124/reader-transport/transport.json").read_bytes())
    if archived is None:
        revision = health()["revision"]
        CACHE.mkdir(parents=True, exist_ok=True)
    else:
        if archived["provenance"]["endpoint"]!=URL or archived["provenance"]["query"]!=QUERY:
            raise ValueError("Archive belongs to another endpoint or operation")
        revision = archived["provenance"]["revision"]
    rows, captures = [], {}
    for sheet in sheets:
        original = (ROOT/sheet["path"]).resolve(strict=True)
        source = (ROOT/transports[sheet["id"]]["path"]).resolve(strict=True)
        if not (sheet["url"].startswith("https://www.loc.gov/resource/") and original.is_relative_to(ROOT)
                and source.is_relative_to(ROOT) and hashlib.sha256(original.read_bytes()).hexdigest()==sheet["sha256"]):
            raise ValueError("Expected public archival original")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        for q in (q for q in questions if q["sheet_id"]==sheet["id"]):
            response = vision["rows"][q["id"]]["response"]
            transport = reader["rows"][q["id"]]["transport"]
            if digest != transport["payload_sha256"] or not transport["full_frame"]:
                raise ValueError("Unverified full-sheet derivative")
            attempts, evidence = [], []
            seeds = {}
            for ev in response["evidence"]:
                if ev["role"] in {"target","candidate","item"}:
                    x,y,X,Y = ev["bbox"]
                    seed = (round((x+X)/(2*sheet["width"]),8), round((y+Y)/(2*sheet["height"]),8))
                    seeds.setdefault(seed, []).append(ev["id"])
            for seed, model_ids in seeds.items():
                key = hashlib.sha256(json.dumps([URL, revision, digest, QUERY, seed]).encode()).hexdigest()
                cache = CACHE / (key+".json")
                if archived is not None:
                    body = archived["captures"][key]["response"]
                elif cache.exists():
                    body = json.loads(cache.read_bytes())
                else:
                    status, body = call("-F", f"file=@{source};type={transports[sheet['id']]['mime']}", "-F", "page=1",
                                       "--form-string", "question="+QUERY, "--form-string",
                                       "room_point="+",".join(f"{v:.8f}" for v in seed))
                    if status != 200:
                        raise RuntimeError(f"Reader HTTP {status}: {body}")
                    verified_outline(body, transport, seed)
                    write_report(cache, body)
                polygon = verified_outline(body, transport, seed)
                captures[key] = dict(sheet_id=sheet["id"], normalized_seed=seed, transport=transport, response=body)
                origin = dict(seed_px=[seed[0]*sheet["width"],seed[1]*sheet["height"]],model_source_ids=model_ids,capture=key)
                attempts.append(dict(**origin,status="candidate" if polygon else body.get("reason_code","no_enclosing_contour")))
                if polygon:
                    xs,ys = zip(*polygon)
                    evidence.append(dict(**origin,id=f"K{len(evidence)+1}",text="Umschlossene Fläche am Modellpunkt",
                                         bbox=[min(xs),min(ys),max(xs),max(ys)],polygon=polygon))
            if attempts:
                rows.append(dict(id=q["id"],sheet_id=sheet["id"],sheet_sha256=sheet["sha256"],width=sheet["width"],
                                 height=sheet["height"],coordinates="image_pixels",method="Kontursuche um den Mittelpunkt der Modellmarkierung",
                                 evidence=evidence,attempts=attempts))
                print(q["id"],len(evidence),"/",len(attempts),flush=True)
    if archived is None and health()["revision"] != revision:
        raise ValueError("Deployment changed during capture")
    if archived is not None and archived["captures"] != json.loads(json.dumps(captures)):
        raise ValueError("Archived coordinates or model point provenance differ")
    write_report(destination or CACHE.parent/"reader-outline-checks.json",dict(packet_sha256=packet,raw_report_sha256=vision["raw_report_sha256"],
                 rows=rows,captures=captures,provenance=dict(endpoint=URL,revision=revision,query=QUERY)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--replay",type=Path,help="Reuse the exact recorded HTTP responses without calling the reader")
    args = cli.parse_args()
    run(json.loads(args.replay.read_bytes()) if args.replay else None)
