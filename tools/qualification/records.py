"""Small strict record helpers shared by review, sealing and evaluation."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re


MANIFEST_SCHEMA = "planproof-qualification-manifest-v1"
ANNOTATION_SCHEMA = "planproof-qualification-annotations-v1"
PUBLIC_CASE_FIELDS = {
    "id", "group_id", "drawing_id", "source_sha256", "source_path", "page_index",
    "family", "language", "style", "real_world", "question", "unit", "companions",
    "freshness", "rights", "timing_style", "question_type",
}
REQUIRED_CASE_FIELDS = {
    "id", "group_id", "drawing_id", "source_sha256", "source_path", "page_index",
    "family", "language", "style", "real_world", "question",
}
FAMILIES = {"count", "measurement", "scope", "text"}
TRACKS = {"single_file", "sibling_files"}


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def canonical_hash(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def decoded_image_hash(path):
    """Match the historical pixel identity, independent of file re-encoding.

    Do not EXIF-transpose, resize, normalize or use rendered thumbnails here:
    the consumed/training receipts hash the decoded original size and RGB bytes.
    """
    try:
        from PIL import Image
        with Image.open(path) as image:
            return hashlib.sha256(str(image.size).encode() + image.convert("RGB").tobytes()).hexdigest()
    except Exception as exc:
        raise ValueError("Raster decoded identity could not be established") from exc


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), parse_constant=lambda value: invalid("Nonfinite JSON: " + value))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def invalid(message):
    raise ValueError(message)


def is_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def sha(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def source_path(case, root):
    """Never follow an absolute/source URL or traversal out of the supplied root."""
    base = Path(root).resolve()
    relative = Path(case["source_path"])
    if relative.is_absolute() or ".." in relative.parts or ":" in case["source_path"]:
        invalid("Source paths must be safe relative paths")
    target = (base / relative).resolve()
    if base not in target.parents or not target.is_file():
        invalid("Source file is absent or escapes source root")
    return target


def load_spec(path=None):
    location = Path(path) if path else Path(__file__).resolve().parents[2] / "data/qualification-spec.json"
    result = read_json(location)
    if result.get("schema") != "planproof-qualification-spec-v1":
        invalid("Unknown qualification specification")
    if sum(result["family_quotas"].values()) != result["final_cases"]:
        invalid("Specification family quotas do not match final denominator")
    if sum(result["language_quotas"].values()) != result["final_cases"]:
        invalid("Specification language quotas do not match final denominator")
    return result


def case_map(rows):
    result = {}
    for row in rows:
        identifier = row.get("case_id", row.get("id"))
        if not isinstance(identifier, str) or not identifier or identifier in result:
            invalid("Absent or duplicate case ID")
        result[identifier] = row
    return result


def human(record, language, excluded_id=None, *, require_without_predictions=True):
    """Attestation/provenance gate, not biometric proof of reviewer identity."""
    return (
        isinstance(record, dict)
        and record.get("actor_type") == "human"
        and isinstance(record.get("actor_id"), str)
        and bool(record["actor_id"].strip())
        and record["actor_id"] != excluded_id
        and record.get("attested_independent") is True
        and record.get("attested_source_checked") is True
        and (not require_without_predictions or record.get("attested_without_predictions") is True)
        and isinstance(record.get("languages"), list)
        and all(isinstance(item, str) for item in record["languages"])
        and language in record.get("languages", [])
    )


def normalized_text(value):
    import unicodedata
    return " ".join(unicodedata.normalize("NFKC", str(value)).casefold().split())


def label_value(row):
    """The meaning a second human must confirm; anchors may differ legitimately."""
    return {key: row.get(key) for key in ("answerable", "answer_type", "expected", "unit", "tolerance", "accepted_text", "missing_fact", "accepted_missing_facts")}


def label_binding(row):
    return {**label_value(row), "source_anchors": row.get("source_anchors"), "notes": row.get("notes")}


def gate(passed=None, reason="", **measurement):
    return {"status": "unknown" if passed is None else ("pass" if passed else "fail"), "reason": reason, **measurement}
