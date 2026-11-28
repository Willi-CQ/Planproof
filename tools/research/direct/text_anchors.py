"""Locate model-proposed text independently in public review rasters, preserving every OCR candidate."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re

from reader import HERE, ROOT, URL, call, health
from visual_evidence import validate_response

PILOT = HERE.parent
RECORDS = ROOT / ".brain/free-agent/20261124"
CACHE = ROOT / ".artifacts/evidence-review-20261124/text-search-cache"
DEST = RECORDS / "text-anchors.json"
MODEL = RECORDS / "vision-evidence.json"
TRANSPORT = ROOT / ".artifacts/direct-review-20261124/reader-transport/transport.json"

# Extract literal candidates only. Descriptive text and ambiguous numbers are never translated into object annotations.
DIMENSION = re.compile(r"""(?<!\w)(?:\d+\s*['′]\s*[-–]?\s*(?:\d+/\d+|\d+(?:[ -]\d+/\d+)?)?\s*["″]?|\d+\s*[x×]\s*\d+\s*["″]|\d+(?:[ .]\d+|/\d+)?\s*["″]|\d+(?:[.,]\d+)?\s*(?:mm|cm|m²|m|ft|in)\b|1\s*:\s*\d+\b)""", re.I)
DESCRIPTION = re.compile(r"\b(?:boundary|dimensions?|width|approx|estimate|links|rechts|near|upper|lower|shown|shows|indicates|mit|about|on the|in the|area|outer|maßlinie)\b",re.I)
LETTERS = re.compile(r"[^\W\d_]+(?:[-'][^\W\d_]+)*",re.U)


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def alignment(ocr_bbox, model_box):
    """Distance of the OCR region's center to the model box, in original image pixels."""
    x = (ocr_bbox[0] + ocr_bbox[2]) / 2
    y = (ocr_bbox[1] + ocr_bbox[3]) / 2
    dx = max(model_box[0] - x, 0, x - model_box[2])
    dy = max(model_box[1] - y, 0, y - model_box[3])
    return {"ocr_center_inside_model_box": dx == dy == 0,
            "ocr_center_distance_to_model_box_px": round(math.hypot(dx, dy), 2)}


def literal_candidates(label):
    """Propose reproducible literal searches; case carries no evidential significance."""
    values = [m.group(0).strip() for m in DIMENSION.finditer(label)]
    stem = re.split(r"[:(,]", label, maxsplit=1)[0]
    stem = DIMENSION.split(stem, maxsplit=1)[0].strip()
    stem = DESCRIPTION.split(stem, maxsplit=1)[0].strip()
    words = LETTERS.findall(stem)
    generic = {"text", "scale", "zeichnung", "zeichentext", "grundriss"}
    if stem.casefold() not in generic and 1 <= len(words) <= 5 and " ".join(words).casefold() == " ".join(stem.split()).casefold():
        values.append(stem)
    # An all-uppercase parenthesis can be a second printed line, unlike a model's explanatory aside.
    for aside in re.findall(r"\(([^()]+)\)", label):
        if aside.isupper() and 1 <= len(LETTERS.findall(aside)) <= 5:
            values.append(aside)
    result = []
    for value in values:
        value = " ".join(value.split())
        if len(value) > 1 and len(value) <= 90 and value.casefold() not in {v.casefold() for v in result}:
            result.append(value)
    return result


def query_for(text):
    return f"Find the label «{text}»."


def checked_hits(status, response, frame, query):
    if status != 200:
        return [], "reader_error"
    width, height = frame["payload_width"], frame["payload_height"]
    if (response.get("coordinates"), response.get("width"), response.get("height"), response.get("source_sha256")) != (
            "image_pixels", width, height, frame["payload_sha256"]):
        raise ValueError("Reader returned a different raster or coordinate system")
    program = response.get("program", {})
    if program.get("op") != "locate_text" or program.get("args", {}).get("text", "").casefold() != query.casefold():
        return [], "reader_error"
    result = []
    for ev in response.get("evidence", []):
        if ev.get("kind") != "printed_label" or ev.get("text", "").casefold() != query.casefold():
            continue
        box = ev.get("bbox")
        if not isinstance(box, list) or len(box) != 4 or not all(type(n) in (float,int) and math.isfinite(n) for n in box):
            raise ValueError("Invalid OCR source geometry")
        x, y, x2, y2 = box
        if not (0 <= x < x2 <= width and 0 <= y < y2 <= height):
            raise ValueError("OCR source outside the transmitted raster")
        result.append(dict(reader_id=ev["id"], payload_bbox=box,
                           bbox=[x * frame["width"] / width, y * frame["height"] / height,
                                 x2 * frame["width"] / width, y2 * frame["height"] / height]))
    coverage = response.get("raster_coverage", {})
    partial = (response.get("status") == "partial" or coverage.get("line_limit_reached") or
               coverage.get("deadline_reached") or coverage.get("tiles_timed_out") or
               coverage.get("tiles_read", 0) < coverage.get("tiles_total", 0) or len(result) >= 60)
    if partial:
        return result, "incomplete"
    if result:
        return result, "one_hit" if len(result) == 1 else "multiple_hits"
    return [], "no_hit" if response.get("reason_code") == "text_not_found" else "reader_error"


def frames_for(sheets, recorded):
    transport = read(TRANSPORT)
    frames = {}
    for sheet in sheets:
        sheet_id = sheet["id"]
        src = (ROOT/sheet["path"]).resolve(strict=True)
        t = transport[sheet_id]
        payload = (ROOT/t["path"]).resolve(strict=True)
        original_hash, payload_hash = digest(src), digest(payload)
        if (not src.is_relative_to(ROOT) or not payload.is_relative_to(ROOT) or
                not sheet["url"].startswith("https://www.loc.gov/resource/") or
                sheet["sha256"] != original_hash or payload.stat().st_size > 4_000_000 or
                t["mime"] not in {"image/png","image/jpeg"}):
            raise ValueError("Expected verified public review image and previously transmitted full raster")
        frame = dict(width=sheet["width"], height=sheet["height"], sheet_sha256=original_hash,
                     payload_sha256=payload_hash, payload_width=t["width"], payload_height=t["height"])
        receipts = [r["transport"] for r in recorded if r["sheet_id"] == sheet_id]
        if not receipts or not all(r.get("full_frame") is True and r["original_sha256"] == original_hash and
                (r["original_width"],r["original_height"]) == (frame["width"],frame["height"]) and
                all(r[k] == frame[k] for k in ("payload_sha256","payload_width","payload_height")) for r in receipts):
            raise ValueError("Unverified full-frame OCR transport")
        frames[sheet_id] = (frame, payload, t["mime"])
    return frames


def old_capture(query, revision, frame, prior):
    """Use a previous raw OCR capture only for the exact same revision, literal, image and frame."""
    p = prior.get("provenance", {})
    response = p.get("original_response", {})
    if (p.get("endpoint") == URL and p.get("revision") == revision and
            response.get("source_sha256") == frame["payload_sha256"] and
            response.get("program",{}).get("args",{}).get("text","").casefold() == query.casefold()):
        checked_hits(200,response,frame,query)
        return {"http_status":200, "request_question":p["query"], "response":response,
                "capture_origin":"archived_reader_response"}
    return None


def fetch(key, query, revision, frame_info, prior):
    frame, payload, mime = frame_info
    path = CACHE / (key + ".json")
    if path.is_file():
        cached = read(path)
        if cached.get("key") != key or cached.get("http_status") != 200:
            raise ValueError("Invalid cached capture")
        checked_hits(200, cached["response"], frame, query)
        return cached
    captured = old_capture(query, revision, frame, prior)
    if captured is None:
        question = query_for(query)
        status, response = call("-F", f"file=@{payload};type={mime}", "-F", "page=1",
                                "--form-string", "question=" + question)
        captured = dict(http_status=status, request_question=question, response=response,
                        observed_utc=datetime.now(timezone.utc).isoformat(), capture_origin="live_reader")
    checked_hits(captured["http_status"], captured["response"], frame, query)
    captured.update(key=key, revision=revision, payload_sha256=frame["payload_sha256"])
    if captured["http_status"] == 200:
        write(path, captured)
    return captured


def collect(dry_run=False, replay=None):
    report = read(MODEL)
    sheets = read(PILOT/"sheets.json")
    packet = hashlib.sha256((PILOT/"sheets.json").read_bytes() + (PILOT/"questions.json").read_bytes()).hexdigest()
    original = read(RECORDS/"reader.json")
    if report["packet_sha256"] != packet or original["packet_sha256"] != packet:
        raise ValueError("Packet identity mismatch")
    raw_path = RECORDS/"vision-evidence-raw.json"
    if report["raw_report_sha256"] != digest(raw_path):
        raise ValueError("Unverified model report")
    raw_report = read(raw_path)
    if raw_report["packet_sha256"] != packet:
        raise ValueError("Raw generation packet mismatch")
    frames = frames_for(sheets, original["rows"])
    requests, rows = {}, []
    for entry, raw_entry in zip(report["rows"], raw_report["rows"], strict=True):
        sid = entry["sheet_id"]
        frame = frames[sid][0]
        if (entry["sheet_sha256"] != frame["sheet_sha256"] or raw_entry["id"] != entry["id"] or
                raw_entry["sheet_id"] != sid or raw_entry["sheet_sha256"] != frame["sheet_sha256"] or
                raw_entry["original_size"] != [frame["width"], frame["height"]]):
            raise ValueError("Vision source image mismatch")
        bounded = validate_response(raw_entry["response"],sheet_sha256=frame["sheet_sha256"],
                                    original_size=raw_entry["original_size"],question=raw_entry["question"])
        # Reproduce the OCR queries for the marks that reached this archived review.
        # A newer parser may additionally recover sources from the same generation.
        used_ids = {m["id"] for m in entry["response"]["evidence"]}
        retained = [m for m in bounded["evidence"] if m["id"] in used_ids]
        if retained != entry["response"]["evidence"]:
            raise ValueError("Model citations differ from actual generated labels or coordinates")
        row = dict(id=entry["id"],sheet_id=sid,coordinates="image_pixels",**frame,
                   method="Separate OCR-Wortsuche auf dem vollständigen Blatt. Beim Textabgleich können Satzzeichen entfallen",
                   evidence=[],searches=[])
        sources = {}
        for ev in entry["response"]["evidence"]:
            for query in literal_candidates(ev["text"]):
                key = (sid,query.casefold())
                requests.setdefault(key,query)
                sources.setdefault(key,[]).append(ev["id"])
        for key, ids in sources.items():
            row["searches"].append(dict(query=requests[key],model_source_ids=ids))
        rows.append(row)
    if dry_run:
        print(json.dumps(sorted(requests),ensure_ascii=True))
        return
    prior = read(RECORDS/"office-labels.json")
    archived = read(replay) if replay else None
    if archived and (archived["packet_sha256"] != packet or archived["provenance"]["endpoint"] != URL or
                     archived["applies_to_raw_sha256"] != report["raw_report_sha256"]):
        raise ValueError("Replay belongs to a different packet, model output or endpoint")
    revision = archived["provenance"]["revision"] if archived else health()["revision"]
    CACHE.mkdir(parents=True,exist_ok=True)
    captures = {}
    def retrieve(request):
        (sid, _), query = request
        frame = frames[sid][0]
        key = hashlib.sha256(json.dumps([URL,revision,frame["payload_sha256"],query.casefold()]).encode()).hexdigest()
        capture = archived["captures"][key] if archived else fetch(key,query,revision,frames[sid],prior)
        if (capture["key"] != key or capture["revision"] != revision or
                capture["payload_sha256"] != frame["payload_sha256"]):
            raise ValueError("Invalid capture provenance")
        return sid,query.casefold(),key,capture
    references = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for sid, literal, key, capture in pool.map(retrieve, requests.items()):
            captures[key] = capture
            references[sid,literal] = key
            print(sid,literal,capture["http_status"],len(capture["response"].get("evidence",[])),flush=True)
    if not archived and health()["revision"] != revision:
        raise RuntimeError("Reader revision changed while collecting sources")
    for entry, row in zip(report["rows"], rows, strict=True):
        model_boxes = {ev["id"]:ev["bbox"] for ev in entry["response"]["evidence"]}
        for search in row["searches"]:
            key = references[row["sheet_id"],search["query"].casefold()]
            raw = captures[key]
            hits, state = checked_hits(raw["http_status"],raw["response"],row,search["query"])
            search.update(status=state,capture_id=key,hit_ids=[])
            for hit in hits:
                hit_id = "printed-"+str(len(row["evidence"])+1)
                row["evidence"].append(dict(id=hit_id,text=search["query"],query=search["query"],
                    model_source_ids=search["model_source_ids"], capture_id=key, **hit,
                    alignment_by_model_source={eid:alignment(hit["bbox"],model_boxes[eid])
                                               for eid in search["model_source_ids"]}))
                search["hit_ids"].append(hit_id)
    data = dict(packet_sha256=packet,applies_to_raw_sha256=report["raw_report_sha256"],rows=rows,
                    provenance=dict(endpoint=URL,revision=revision,method="OCR candidate locations for literal search terms"),
                    captures=captures)
    if archived and data != archived:
        raise ValueError("Replayed results differ from the published comparison")
    if not archived:
        write(DEST,data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dry-run",action="store_true")
    cli.add_argument("--replay",type=Path,help="Verify a saved comparison offline against original responses")
    args = cli.parse_args()
    collect(args.dry_run,args.replay)
