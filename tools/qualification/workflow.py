"""Source-bound review and an immutable separation of candidate inputs and keys."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .records import (
    ANNOTATION_SCHEMA, FAMILIES, MANIFEST_SCHEMA, PUBLIC_CASE_FIELDS,
    REQUIRED_CASE_FIELDS, TRACKS, canonical_hash, case_map, decoded_image_hash, file_hash, human,
    invalid, is_number, label_binding, sha, source_path, write_json,
)


def exclusions_from(value):
    result = {"group_ids": set(), "drawing_ids": set(), "source_sha256": set(), "decoded_sha256": set()}
    aliases = {
        "group_ids": "group_ids", "native_building_groups": "group_ids",
        "drawing_ids": "drawing_ids", "raster_drawing_ids": "drawing_ids",
        "native_drawing_paths": "drawing_ids", "input_sha256": "source_sha256",
        "source_sha256": "source_sha256", "raster_input_sha256": "source_sha256",
        "native_pdf_sha256": "source_sha256", "native_dxf_sha256": "source_sha256",
        "decoded_sha256": "decoded_sha256", "raster_decoded_sha256": "decoded_sha256",
    }
    def collect(item):
        if not isinstance(item, dict):
            return
        for key, values in item.items():
            if key in aliases and isinstance(values, list):
                if not all(isinstance(v, str) and v for v in values):
                    invalid("Exclusion identities must be nonempty strings")
                result[aliases[key]].update(values)
            elif isinstance(values, dict):
                collect(values)
    collect(value)
    return result


def public_manifest(manifest):
    """Do not copy evaluator keys, suggested labels or annotations to a worker."""
    return {
        "schema": MANIFEST_SCHEMA, "split": manifest["split"],
        "input_track": manifest["input_track"],
        "cases": [{key: case[key] for key in sorted(PUBLIC_CASE_FIELDS) if key in case}
                  for case in manifest["cases"]],
    }


def validate_manifest(manifest, spec, *, source_root=None, exclusions=None, final=False):
    problems = []
    def require(condition, message):
        if not condition:
            problems.append(message)
    require(manifest.get("schema") == MANIFEST_SCHEMA, "Unknown manifest schema")
    require(manifest.get("split") in {"development", "validation", "final"}, "Unknown split")
    require(manifest.get("input_track") in TRACKS, "Unknown input track")
    allowed_top = {"schema", "split", "input_track", "cases"}
    if not final:
        allowed_top |= {"review_status", "qualified"}
        require(manifest.get("qualified") in (None, False), "Draft metadata cannot assert qualification")
    require(set(manifest) <= allowed_top, "Unknown manifest field; keep gold separately")
    cases = manifest.get("cases", [])
    require(isinstance(cases, list) and bool(cases), "No cases")
    if not isinstance(cases, list):
        return {"valid": False, "problems": problems}
    if not all(isinstance(case, dict) for case in cases):
        return {"valid": False, "problems": problems + ["Case records must be objects"]}
    try:
        case_map(cases)
    except (ValueError, TypeError):
        problems.append("Duplicate/missing case identities")
    omitted = exclusions_from(exclusions or {})
    drawings = {}
    group_by_source = {}
    decoded_cache = {}
    decoded_groups = {}
    semantic_sources = set()
    for index, case in enumerate(cases):
        prefix = str(case.get("id", index)) + ": "
        require(REQUIRED_CASE_FIELDS <= set(case), prefix + "Missing public fields")
        require(set(case) <= PUBLIC_CASE_FIELDS, prefix + "Unknown field; evaluator data must not enter candidate manifest")
        for field in ("id", "group_id", "drawing_id", "source_path", "question", "language", "style"):
            require(isinstance(case.get(field), str) and bool(case[field].strip()), prefix + "Invalid " + field)
        require(sha(case.get("source_sha256")), prefix + "Invalid source hash")
        require(type(case.get("page_index")) is int and case["page_index"] >= 0, prefix + "Invalid page index")
        require(type(case.get("real_world")) is bool, prefix + "real_world must be boolean")
        require(case.get("family") in FAMILIES, prefix + "Unknown family")
        require(case.get("group_id") not in omitted["group_ids"], prefix + "Previously used/trained group")
        require(case.get("drawing_id") not in omitted["drawing_ids"], prefix + "Previously used drawing")
        require(case.get("source_sha256") not in omitted["source_sha256"], prefix + "Previously used source bytes")
        binding = (case.get("source_sha256"), case.get("page_index"))
        drawing = case.get("drawing_id")
        require(drawing not in drawings or drawings[drawing] == binding, prefix + "Drawing ID has conflicting source/page")
        drawings[drawing] = binding
        require(binding not in group_by_source or group_by_source[binding] == case.get("group_id"), prefix + "Source/page aliases cross groups")
        group_by_source[binding] = case.get("group_id")
        semantic_binding = ("raw", *binding)
        companions = case.get("companions", [])
        require(isinstance(companions, list), prefix + "Companions must be a list")
        require(manifest.get("input_track") != "single_file" or not companions, prefix + "Single-file track cannot receive siblings")
        if source_root and REQUIRED_CASE_FIELDS <= set(case):
            try:
                path = source_path(case, source_root)
                require(file_hash(path) == case["source_sha256"], prefix + "Source bytes changed")
                if omitted["decoded_sha256"] and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}:
                    try:
                        cache_key = str(path)
                        if cache_key not in decoded_cache:
                            decoded_cache[cache_key] = decoded_image_hash(path)
                        decoded = decoded_cache[cache_key]
                        require(decoded not in omitted["decoded_sha256"], prefix + "Previously used/trained decoded raster pixels")
                        require(decoded not in decoded_groups or decoded_groups[decoded] == case["group_id"],
                                prefix + "Re-encoded raster aliases cross building/source groups")
                        decoded_groups[decoded] = case["group_id"]
                        semantic_binding = ("decoded", decoded)
                    except ValueError:
                        problems.append(prefix + "Cannot establish raster decoded identity for required exclusion audit")
            except (ValueError, OSError):
                problems.append(prefix + "Unsafe or missing source file")
        semantic_sources.add(semantic_binding)
        for companion in companions if isinstance(companions, list) else []:
            require(isinstance(companion, dict), prefix + "Invalid companion")
            if not isinstance(companion, dict):
                continue
            require(set(companion) == {"role", "source_path", "source_sha256"}, prefix + "Companion has unrecognized fields")
            require(sha(companion.get("source_sha256")), prefix + "Invalid companion hash")
            require(companion.get("source_sha256") not in omitted["source_sha256"], prefix + "Previously used companion")
            if source_root:
                try:
                    path = source_path(companion, source_root)
                    require(file_hash(path) == companion["source_sha256"], prefix + "Companion changed")
                    if omitted["decoded_sha256"] and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}:
                        cache_key = str(path)
                        if cache_key not in decoded_cache:
                            decoded_cache[cache_key] = decoded_image_hash(path)
                        require(decoded_cache[cache_key] not in omitted["decoded_sha256"], prefix + "Previously used/trained companion raster pixels")
                except (ValueError, OSError, KeyError):
                    problems.append(prefix + "Unsafe/missing companion or unavailable required decoded identity")
        if final:
            freshness = case.get("freshness", {})
            require(freshness.get("known_training_excluded") is True and freshness.get("prior_use_excluded") is True
                    and bool(freshness.get("evidence")), prefix + "Unseen-source/prior-use exclusion not substantiated")
            rights = case.get("rights", {})
            require(rights.get("reviewed") is True and bool(rights.get("license"))
                    and "private_noncommercial_research" in rights.get("allowed_use", [])
                    and bool(rights.get("source_url")), prefix + "Source use rights not recorded")
        if set(case.get("freshness", {})) - {"known_training_excluded", "prior_use_excluded", "evidence"}:
            problems.append(prefix + "Unknown freshness field")
        if set(case.get("rights", {})) - {"reviewed", "license", "allowed_use", "source_url"}:
            problems.append(prefix + "Unknown rights field")
    counts = Counter(c.get("family") for c in cases)
    groups = Counter(c.get("group_id") for c in cases)
    stats = {"questions": len(cases), "groups": len(groups), "drawings": len(drawings),
             "distinct_source_pages": len(semantic_sources), "families": dict(counts),
             "decoded_rasters_checked": len(decoded_cache),
             "languages": dict(Counter(c.get("language") for c in cases)),
             "real_world": sum(c.get("real_world") is True for c in cases)}
    if final:
        require(manifest.get("split") == "final", "A development/validation cohort cannot become final")
        require(len(cases) == spec["final_cases"], "Final denominator does not match specification")
        require(counts == Counter(spec["family_quotas"]), "Family quotas differ from frozen specification")
        require(stats["languages"] == spec["language_quotas"], "Language quotas differ from frozen specification")
        require(stats["groups"] >= spec["minimum_groups"], "Too few building/source groups")
        require(stats["drawings"] >= spec["minimum_drawings"] and stats["distinct_source_pages"] >= spec["minimum_drawings"], "Too few distinct source pages/drawings")
        require(max(groups.values(), default=0) <= spec["maximum_cases_per_group"], "Too many correlated questions per group")
        require(stats["real_world"] >= spec["minimum_real_world_cases"], "Too few real-world drawing cases")
    return {"valid": not problems, "problems": problems, "stats": stats}


def validate_label(label, case, *, reviewed):
    problems = []
    prefix = case["id"] + ": "
    if type(label.get("answerable")) is not bool:
        problems.append(prefix + "Answerability must be explicitly reviewed")
    if label.get("answerable"):
        expected = label.get("expected")
        if case["family"] == "text" or label.get("answer_type") == "text":
            if not isinstance(expected, str) or not expected.strip():
                problems.append(prefix + "Text key must be nonempty text")
        elif not is_number(expected):
            problems.append(prefix + "Numeric key must be finite and not boolean")
        if not isinstance(label.get("unit"), str) or not label["unit"]:
            problems.append(prefix + "Unit required")
        tolerance = label.get("tolerance", {"absolute": 0, "relative": 0})
        if not isinstance(tolerance, dict) or set(tolerance) - {"absolute", "relative"} or any(
            not is_number(v) or v < 0 for v in tolerance.values()
        ):
            problems.append(prefix + "Invalid explicit numeric tolerance")
        elif case["family"] == "count" and any(tolerance.values()):
            problems.append(prefix + "Counts require exact integer equality")
        if case["family"] == "count" and (not is_number(expected) or int(expected) != expected or expected < 0):
            problems.append(prefix + "Count reference must be a nonnegative integer")
        if any(not isinstance(item, str) or not item.strip() for item in label.get("accepted_text", [])):
            problems.append(prefix + "Text alternatives must be explicit nonempty strings")
        anchors = label.get("source_anchors", [])
        if not anchors:
            problems.append(prefix + "Gold answer needs source anchors")
        for anchor in anchors:
            box = anchor.get("bbox", [])
            if anchor.get("source_sha256") != case["source_sha256"] or anchor.get("page_index") != case["page_index"]:
                problems.append(prefix + "Gold source anchor is bound to another source/page")
            if len(box) != 4 or not all(is_number(v) for v in box) or not (0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000):
                problems.append(prefix + "Gold boxes use normalized original-page coordinates 0..1000")
    elif not isinstance(label.get("missing_fact"), str) or not label["missing_fact"].strip():
        problems.append(prefix + "Unanswerability needs an actual missing-fact explanation")
    if any(not isinstance(item, str) or not item.strip() for item in label.get("accepted_missing_facts", [])):
        problems.append(prefix + "Missing-fact alternatives must be explicit nonempty strings")
    if reviewed:
        annotation = label.get("annotation", {})
        review = label.get("review", {})
        if not human(annotation, case["language"]):
            problems.append(prefix + "Independent human annotation/source attestation missing")
        if not human(review, case["language"], annotation.get("actor_id")):
            problems.append(prefix + "A distinct competent human reviewer is required")
        if label.get("reviewed_label_sha256") != canonical_hash(label_binding(label)):
            problems.append(prefix + "Human review is not bound to the final label")
        if label.get("disagreement") is True:
            adjudication = label.get("adjudication", {})
            if not human(adjudication, case["language"]) or not adjudication.get("resolution"):
                problems.append(prefix + "Unresolved reviewer disagreement")
    return problems


def validate_annotations(annotations, manifest, spec, *, reviewed=False):
    problems = []
    if annotations.get("schema") != ANNOTATION_SCHEMA:
        problems.append("Unknown annotation schema")
    if annotations.get("manifest_sha256") != canonical_hash(public_manifest(manifest)):
        problems.append("Labels/reviews belong to another candidate manifest")
    try:
        keys = case_map(annotations.get("cases", []))
    except (ValueError, TypeError):
        return {"valid": False, "problems": problems + ["Duplicate/missing label IDs"]}
    if set(keys) != {c["id"] for c in manifest["cases"]}:
        problems.append("Exactly one annotation is required for every frozen case")
    for case in manifest["cases"]:
        if case["id"] in keys:
            problems.extend(validate_label(keys[case["id"]], case, reviewed=reviewed))
    if reviewed:
        unanswerable = Counter(c["family"] for c in manifest["cases"] if not keys.get(c["id"], {}).get("answerable", True))
        if unanswerable != Counter(spec["unanswerable_quotas"]):
            problems.append("Unanswerable family quotas differ from frozen specification")
        zeros = sum(key.get("answerable") is True and is_number(key.get("expected")) and key["expected"] == 0
                    and next(c["family"] for c in manifest["cases"] if c["id"] == identifier) in {"count", "scope"}
                    for identifier, key in keys.items() if identifier in {c["id"] for c in manifest["cases"]})
        if zeros < spec["minimum_answerable_zeros"]:
            problems.append("Insufficient reviewed answerable zero/absence cases")
    return {"valid": not problems, "problems": problems}


def seal(manifest, annotations, spec, destination, *, source_root, exclusions):
    """Create evaluator/candidate directories only after all source/review gates pass."""
    destination = Path(destination)
    if destination.exists():
        invalid("Sealed destination already exists; never overwrite final evidence")
    checks = validate_manifest(manifest, spec, source_root=source_root, exclusions=exclusions, final=True)
    labels = validate_annotations(annotations, manifest, spec, reviewed=True)
    if not checks["valid"] or not labels["valid"]:
        invalid("Cannot seal: " + "; ".join(checks["problems"] + labels["problems"]))
    candidate = public_manifest(manifest)
    receipt = {
        "schema": "planproof-qualification-seal-v1",
        "manifest_sha256": canonical_hash(candidate), "annotations_sha256": canonical_hash(annotations),
        "spec_sha256": canonical_hash(spec), "exclusions_sha256": canonical_hash(exclusions),
        "created_at": datetime.now(timezone.utc).isoformat(), "review_status": "independently_reviewed",
        "final_gate_checks": checks,
    }
    (destination / "candidate").mkdir(parents=True)
    (destination / "evaluator").mkdir()
    write_json(destination / "candidate/manifest.json", candidate)
    write_json(destination / "candidate/binding.json", {"manifest_sha256": receipt["manifest_sha256"], "spec_sha256": receipt["spec_sha256"]})
    write_json(destination / "evaluator/annotations.json", annotations)
    write_json(destination / "evaluator/spec.json", spec)
    write_json(destination / "evaluator/exclusions.json", exclusions)
    write_json(destination / "seal.json", receipt)
    write_json(destination / "access-log.json", [{"action": "sealed", "at": receipt["created_at"], "manifest_sha256": receipt["manifest_sha256"]}])
    return receipt


def check_seal(sealed, manifest, annotations, spec):
    expected = {"manifest_sha256": canonical_hash(public_manifest(manifest)),
                "annotations_sha256": canonical_hash(annotations), "spec_sha256": canonical_hash(spec)}
    return (sealed.get("schema") == "planproof-qualification-seal-v1"
            and sealed.get("review_status") == "independently_reviewed"
            and sealed.get("final_gate_checks", {}).get("valid") is True
            and all(sealed.get(key) == value for key, value in expected.items()))
