"""Capture exact production Reader responses for direct review of the eight public sheets."""
import hashlib
import json
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / ".artifacts/direct-review-20261124"
URL = "https://planproof-silk.vercel.app/api/reader"
# Translate the roster's two pre-existing named selections to interior clicks.
# The normalized frame is the uncropped full sheet displayed to a reader.
POINTS = {"Q08": (410 / 917, 522 / 1350), "Q17": (954 / 1350, 444 / 928)}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def call(*multipart):
    for attempt in range(3):
        result = subprocess.run(["curl.exe", "-sS", "--max-time", "160", "-w", "\n%{http_code}",
                                 *multipart, URL], capture_output=True)
        if result.returncode == 0:
            body, status = result.stdout.rsplit(b"\n", 1)
            status = int(status)
            try:
                response = json.loads(body)
            except ValueError:
                response = {"error": body.decode("utf-8", errors="replace")}
            if status not in {429, 502, 503, 504} or attempt == 2:
                return status, response
        elif attempt == 2:
            return 0, {"error": result.stderr.decode("utf-8", errors="replace")}
        time.sleep(2**attempt)


def health():
    code, body = call()
    if code != 200 or not body.get("revision"):
        raise RuntimeError(f"Reader health check failed: {code} {body}")
    return body


def run():
    questions = load(HERE.parent/"questions.json")["questions"]
    sheets = {s["id"]: s for s in load(HERE.parent/"sheets.json")}
    transports = load(OUT/"reader-transport/transport.json")
    assert len(questions) == len({q["id"] for q in questions}) == 40 and len(sheets) == 8
    packet_hash = hashlib.sha256((HERE.parent/"sheets.json").read_bytes()
                                 + (HERE.parent/"questions.json").read_bytes()).hexdigest()
    revision = health()["revision"]
    transport_by_sheet = {}
    for sheet_id, t in transports.items():
        sheet = sheets[sheet_id]
        payload = (ROOT/t["path"]).resolve(strict=True)
        assert payload.is_relative_to(ROOT) and sheet["url"].startswith("https://www.loc.gov/resource/")
        data = payload.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        assert len(data) <= 4_000_000
        assert hashlib.sha256((ROOT/sheet["path"]).read_bytes()).hexdigest() == sheet["sha256"]
        transport_by_sheet[sheet_id] = dict(original_sha256=sheet["sha256"], payload_sha256=digest,
            original_width=sheet["width"], original_height=sheet["height"], payload_width=t["width"],
            payload_height=t["height"], full_frame=True, representation="original" if digest==sheet["sha256"] else "image",
            mime=t["mime"], payload_bytes=len(data))
    report = dict(system_id="vercel-reader-"+revision, revision=revision, endpoint=URL, packet_sha256=packet_hash,
                  started_utc=datetime.now(timezone.utc).isoformat(), rows=[])
    for q in questions:
        sheet_id = q["sheet_id"]
        t = transports[sheet_id]
        info = transport_by_sheet[sheet_id]
        point = POINTS.get(q["id"])
        assert bool(q["context"]) == bool(point)
        form = ["-F",f"file=@{ROOT/t['path']};type={t['mime']}","-F","page=1","--form-string","question="+q["question"]]
        with_point = ["--form-string","room_point="+",".join(f"{v:.8f}" for v in point)] if point else []
        code, response = call(*form, *with_point)
        if code == 200:
            assert response["source_sha256"] == info["payload_sha256"], q["id"]
            assert (response["width"],response["height"]) == (info["payload_width"],info["payload_height"]), q["id"]
            assert response["coordinates"] == "image_pixels", q["id"]
        row = dict(id=q["id"], sheet_id=sheet_id, question=q["question"], context=q["context"],
                   room_point=point, context_handling="previous named selection as full-sheet point" if point else "none",
                   http_status=code, transport=info, response=response)
        report["rows"].append(row)
        print(q["id"],code,response.get("status"),response.get("reason_code"),flush=True)
    assert revision == health()["revision"], "Reader revision changed during the capture."
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    dest = OUT/"reader.json"
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    temp.replace(dest)
    print(Counter(row["response"].get("status",f'HTTP {row["http_status"]}') for row in report["rows"]))


if __name__ == "__main__":
    run()
