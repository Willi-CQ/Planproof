"""Selectively extend source-only review drafts from the public reference corpus.

Run only on an authorized private Kaggle CPU worker. Inventory the full ZIP first;
never open its combined/final question table, never download the complete archive,
and never create answer keys, model outputs or human review attestations.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
import zipfile


FULL_ARCHIVE = "https://fwjydgxpttajiqpfmqtj.supabase.co/storage/v1/object/public/stoa-junction-2026/junction-dataset.zip"
REFERENCE_SHA256 = "69ab6fda09565620ef198fd986ab00b45b5f30058c348a6c806319dc6063eb23"
RANGE_BUDGET = 512 * 1024 * 1024
FILE_LIMIT = 10 * 1024 * 1024
QUESTION_FIELDS = {"path", "question", "type", "unit"}
QUOTAS = {
    "final": {"count": 80, "measurement": 40, "scope": 24, "text": 16},
    "validation": {"count": 40, "measurement": 20, "scope": 12, "text": 8},
    "development": {"count": 100, "measurement": 50, "scope": 30, "text": 20},
}
RASTERS = {".png", ".jpg", ".jpeg"}


def guard():
    if not Path("/kaggle/working").is_dir() or not Path("/kaggle/input").is_dir():
        raise RuntimeError("Source extension requires the authorized remote Kaggle worker; no laptop execution fallback")


def digest(value):
    return hashlib.sha256(value).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def bounded_input(relative):
    root = Path("/kaggle/input")
    return [*root.glob("datasets/*/*/" + relative), *root.glob("*/" + relative)]


def source_code(explicit=None):
    candidates = [Path(explicit) / "tools/qualification_remote.py"] if explicit else []
    candidates += [Path("/kaggle/working/source/tools/qualification_remote.py"), Path(__file__).with_name("qualification_remote.py")]
    candidates += bounded_input("qualification-source/source/tools/qualification_remote.py")
    for path in candidates:
        if path.is_file():
            spec = importlib.util.spec_from_file_location("qualification_source_preparation_helper", path)
            helper = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(helper)
            if explicit:
                return Path(explicit), helper
            if path == Path("/kaggle/working/source/tools/qualification_remote.py"):
                return path.parents[1], helper
            return helper.source_tree(), helper
    raise FileNotFoundError("Committed source preparation helper not mounted")


def relative_name(value):
    if not isinstance(value, str):
        raise ValueError("Archive/source paths must be strings")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "\\" in value or ":" in value:
        raise ValueError("Unsafe archive/source path")
    if any("final" in part.casefold() for part in path.parts):
        raise ValueError("Final partition paths are sealed and cannot be opened")
    return value.removeprefix("junction-dataset/")


def inventory(archive, remote):
    members = {}
    questions = []
    extensions = Counter()
    for item in archive.infolist():
        if item.is_dir():
            continue
        name = item.filename.removeprefix("junction-dataset/")
        if name in members:
            raise ValueError("Archive has ambiguous duplicate member paths")
        members[name] = item
        extensions[PurePosixPath(name).suffix.lower()] += 1
        if "question" in PurePosixPath(name).name.casefold() and PurePosixPath(name).suffix.lower() in {".jsonl", ".json", ".csv"}:
            questions.append({"name": item.filename, "bytes": item.file_size, "compressed_bytes": item.compress_size,
                              "partition_contents_opened": False})
    metadata = {"url": FULL_ARCHIVE, "actual_archive_bytes": remote.size, "entries": len(members),
                "range_bytes_after_inventory": remote.downloaded, "candidate_question_members": questions,
                "extensions": dict(extensions), "full_archive_downloaded": False}
    return members, metadata


def reference_member_choice(members):
    """Only explicit reference/public names; generic questions.jsonl is sealed."""
    matches = []
    allowed_basenames = {"stoa-client-eval-reference.jsonl", "questions-reference.jsonl", "reference-questions.jsonl"}
    for name in members:
        path = PurePosixPath(name)
        if any("final" in p.casefold() for p in path.parts):
            continue
        if path.name.casefold() in allowed_basenames or name.casefold() in {"reference/questions.jsonl", "public/questions.jsonl"}:
            matches.append(name)
    if len(matches) > 1:
        raise ValueError("Ambiguous reference question partitions; inventory only, no partition guessed")
    return matches[0] if matches else None


def project_question(row, *, already_projected=False):
    if already_projected and set(row) - QUESTION_FIELDS:
        raise ValueError("Reference projection includes non-public fields; answer keys must not be mounted")
    result = {key: row.get(key) for key in QUESTION_FIELDS}
    if not isinstance(result["question"], str) or not result["question"].strip() or len(result["question"]) > 4096:
        return None
    try:
        result["path"] = relative_name(result["path"])
    except ValueError:
        return None
    return result


def read_projection(root):
    """Verify source-only shards against the previously pinned reference identity."""
    receipt_path = Path(root) / "reference-projection-receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8-sig"))
    if (receipt.get("partition") != "reference_only"
            or receipt.get("original_reference_sha256", "").lower() != REFERENCE_SHA256
            or set(receipt.get("fields", [])) != QUESTION_FIELDS):
        raise ValueError("Source projection is not bound to the exact approved reference-only file")
    shards = receipt.get("shards", [])
    if not shards or len({s.get("file") for s in shards}) != len(shards):
        raise ValueError("Reference projection shards missing or duplicated")
    rows = []
    raw_rows = 0
    for shard in shards:
        name = shard["file"]
        if PurePosixPath(name).name != name or not re.fullmatch(r"reference-source-[0-9]+\.jsonl", name):
            raise ValueError("Only explicitly named reference source shards may be opened")
        path = Path(root) / name
        if not path.is_file() or path.stat().st_size > FILE_LIMIT:
            raise ValueError("Reference metadata shard missing or exceeds per-file bound")
        payload = path.read_bytes()
        if digest(payload) != shard["sha256"].lower():
            raise ValueError("Reference projection shard hash changed")
        for line in payload.decode("utf-8-sig").splitlines():
            if not line.strip():
                continue
            raw_rows += 1
            original = json.loads(line)
            row = project_question(original, already_projected=True)
            if row:
                rows.append(row)
    expected = receipt.get("rows", receipt.get("reference_rows"))
    if expected is not None and expected != raw_rows:
        raise ValueError("Reference projection row count changed")
    return rows, {"selection": "hash-bound source-only projection of exact reference file",
                  "original_reference_sha256": REFERENCE_SHA256, "projected_rows": len(rows),
                  "reference_projection_rows_seen": raw_rows, "filtered_source_metadata_rows": raw_rows - len(rows),
                  "projection_receipt_sha256": digest(receipt_path.read_bytes()), "shards": shards,
                  "use_policy": "evaluation_reference_only_no_training_or_tuning", "answer_keys_retained": False}


def read_reference(archive, members, projection_root):
    chosen = reference_member_choice(members)
    if projection_root:
        return read_projection(projection_root)
    if not chosen:
        raise ValueError("Inventory requires exact hash-bound reference projection; combined questions table remains unopened")
    info = members[chosen]
    if info.file_size > FILE_LIMIT or info.compress_size > FILE_LIMIT:
        raise ValueError("Explicit reference question member exceeds per-file limit; attach source-only shards")
    payload = archive.read(info)
    rows = []
    for line in payload.decode("utf-8-sig").splitlines():
        if line.strip():
            row = project_question(json.loads(line))
            if row:
                rows.append(row)
    return rows, {"selection": "one explicitly named archive reference/public partition", "member": chosen,
                  "sha256": digest(payload), "projected_rows": len(rows), "answer_keys_retained": False,
                  "use_policy": "evaluation_reference_only_no_training_or_tuning"}


def bounded_member(archive, info):
    relative_name(info.filename)
    if info.file_size > FILE_LIMIT or info.compress_size > FILE_LIMIT or info.flag_bits & 1:
        raise ValueError("Source member exceeds per-file bound or is encrypted")
    payload = archive.read(info)
    if len(payload) != info.file_size or len(payload) > FILE_LIMIT:
        raise ValueError("Source extraction length exceeds declared bound")
    return payload


class Assets:
    def __init__(self, archive, members, remote, exclusions, scratch, output, decoded_hash):
        self.archive, self.members, self.remote = archive, members, remote
        self.exclusions, self.scratch, self.output = exclusions, Path(scratch), Path(output)
        self.decoded_hash = decoded_hash
        self.cache = {}
        self.skipped = Counter()
        self.exhausted = False
        self.claimed_identities = {}

    def load(self, path):
        if path in self.cache:
            return self.cache[path]
        info = self.members.get(path)
        self.cache[path] = None
        if info is None:
            self.skipped["source_not_in_archive"] += 1
            return None
        if info.file_size > FILE_LIMIT or info.compress_size > FILE_LIMIT:
            self.skipped["source_exceeds_10MiB"] += 1
            return None
        try:
            payload = bounded_member(self.archive, info)
        except ValueError as exc:
            if "budget exceeded" in str(exc).lower():
                self.exhausted = True
                self.skipped["range_budget_exhausted"] += 1
                return None
            raise
        raw_hash = digest(payload)
        if raw_hash in self.exclusions["source_sha256"]:
            self.skipped["known_source_bytes"] += 1
            return None
        suffix = PurePosixPath(path).suffix.lower()
        local = self.scratch / (raw_hash + suffix)
        local.write_bytes(payload)
        if suffix in RASTERS and self.exclusions["decoded_sha256"]:
            try:
                decoded = self.decoded_hash(local)
            except ValueError:
                self.skipped["undecodable_raster"] += 1
                return None
            if decoded in self.exclusions["decoded_sha256"]:
                self.skipped["known_training_or_prior_pixels"] += 1
                return None
        result = (local, raw_hash, "sources/" + local.name)
        self.cache[path] = result
        return result

    def retain(self, asset):
        local, _, relative = asset
        target = self.output / relative
        target.parent.mkdir(exist_ok=True)
        if not target.exists():
            shutil.copyfile(local, target)
        return relative


    def claim(self, asset, split, group_id):
        identities = [("raw", asset[1])]
        if asset[0].suffix.lower() in RASTERS:
            identities.append(("decoded", self.decoded_hash(asset[0])))
        owner = (split, group_id)
        if any(identity in self.claimed_identities and self.claimed_identities[identity] != owner for identity in identities):
            self.skipped["new_source_alias_already_claimed"] += 1
            return False
        for identity in identities:
            self.claimed_identities[identity] = owner
        return True


def source_groups(path, helper):
    ordinary = helper.group(path)
    stem = PurePosixPath(path).stem
    if "/ifc_models/" in "/" + path:
        grouped = re.split(r"_(?:plan|elevation|section)-", stem, maxsplit=1, flags=re.I)[0]
        grouped = re.sub(r"(?:[_-](?:level|floor|storey|story)[_-]?\d+|[_-]L\d+)$", "", grouped, flags=re.I)
        return "ifc:" + grouped, {ordinary, "ifc:" + grouped, "ifc_models/" + grouped}
    parts = PurePosixPath(path).parts
    if "opening_design" in parts:
        index = parts.index("opening_design")
        if len(parts) > index + 2:
            project = parts[index + 1]
            canonical = "opening_design:" + project.casefold()
            return canonical, {ordinary, canonical, "opening_design/" + project}
    return ordinary, {ordinary}


def reserved_group_aliases(packs, exclusions, helper):
    blocked = set(exclusions["group_ids"])
    paths = {case["drawing_id"] for pack in packs.values() for case in pack["cases"]}
    paths.update(exclusions["drawing_ids"])
    paths.update(value.removeprefix("drawing:") for value in exclusions["group_ids"] if value.startswith("drawing:"))
    paths.update(value for value in exclusions["group_ids"] if value.startswith(("ifc_models/", "opening_design/")))
    for path in paths:
        canonical, aliases = source_groups(path, helper)
        blocked.update(aliases)
        blocked.add(canonical)
    blocked.update(case["group_id"] for pack in packs.values() for case in pack["cases"])
    return blocked


def audit_base_collisions(packs, helper, output, decoded_hash):
    """Final sources win; retain every final row but remove leaked dev/val rows."""
    owners, removed, canonical_stats = {}, [], {}
    for split in ("final", "validation", "development"):
        kept = []
        counts = Counter()
        for case in packs[split]["cases"]:
            canonical = source_groups(case["drawing_id"], helper)[0]
            identities = [("group", canonical), ("raw", case["source_sha256"])]
            if PurePosixPath(case["source_path"]).suffix.lower() in RASTERS:
                identities.append(("decoded", decoded_hash(output / case["source_path"])))
            conflicts = {owners[identity] for identity in identities if identity in owners and owners[identity] != split}
            if conflicts and split != "final":
                removed.append({"case_id": case["id"], "split": split, "canonical_group": canonical,
                                "reserved_by": sorted(conflicts), "reason": "Inherited source/building alias crosses split"})
                continue
            kept.append(case)
            counts[canonical] += 1
            for identity in identities:
                owners[identity] = split
        packs[split]["cases"] = kept
        canonical_stats[split] = {"canonical_groups": len(counts), "maximum_cases_per_canonical_group": max(counts.values(), default=0),
                                  "groups_above_three_cases": {key: value for key, value in counts.items() if value > 3}}
    return {"removed_nonfinal_cases": removed, "canonical_group_stats": canonical_stats,
            "original_final_rows_preserved": True, "final_overfull_groups_require_review_reallocation": bool(canonical_stats["final"]["groups_above_three_cases"])}


def copy_base(base, output):
    packs = {}
    for split in QUOTAS:
        path = base / (split + "-draft.json")
        packs[split] = json.loads(path.read_text(encoding="utf-8-sig"))
        for case in packs[split]["cases"]:
            relative = relative_name(case["source_path"])
            original = (base / relative).resolve()
            if base.resolve() not in original.parents or not original.is_file() or original.stat().st_size > FILE_LIMIT:
                raise ValueError("Base source asset missing, unsafe or exceeds per-file bound")
            if digest(original.read_bytes()) != case["source_sha256"]:
                raise ValueError("Base source bytes changed")
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copyfile(original, target)
    notices = base / "source-notices"
    if notices.is_dir():
        shutil.copytree(notices, output / "source-notices", dirs_exist_ok=True)
    return packs


def room_text_proposal(path, source_path):
    """Read native PDF words only; return a coordinate question, never its key."""
    import pymupdf
    with pymupdf.open(source_path) as document:
        page = document[0]
        words = page.get_text("words", sort=True)
        for word in words:
            if not re.fullmatch(r"[A-Za-z]?\d+\.\d+", word[4].strip()):
                continue
            if any(other[5:7] == word[5:7] and other[4].strip().casefold() in {"m2", "m²", "sqm"} for other in words):
                continue
            box = list(pymupdf.Rect(word[:4]) * page.rotation_matrix)
            coords = [round(v * 1000 / (page.rect.width if i % 2 == 0 else page.rect.height), 2) for i, v in enumerate(box)]
            if not (0 <= coords[0] < coords[2] <= 1000 and 0 <= coords[1] < coords[3] <= 1000):
                continue
            return {"path": path, "question": f"What room number is printed inside page region {coords} (normalized 0..1000)? Return only the number",
                    "type": "text", "unit": "text", "language": "en"}
    return None


def new_case(row, asset, helper, group_id):
    _, raw_hash, relative = asset
    return {"id": digest((row["path"] + "\n" + row["question"]).encode()), "group_id": group_id,
            "drawing_id": row["path"], "source_sha256": raw_hash, "source_path": relative,
            "page_index": 0, "family": helper.family(row), "language": row.get("language", helper.language(row["question"])),
            "question_type": row["type"],
            "style": "pdf_unknown" if row["path"].endswith(".pdf") else "raster_plan", "real_world": True,
            "question": row["question"], "unit": row.get("unit"),
            "freshness": {"known_training_excluded": False, "prior_use_excluded": True,
                          "evidence": "Known group/raw/decoded exclusions applied; independent source/pretraining audit pending"},
            "rights": {"license": "source_notice_pending_review", "allowed_use": [], "source_url": FULL_ARCHIVE, "reviewed": False}}


def describe_pack(manifest, spec):
    split = manifest["split"]
    cases = manifest["cases"]
    counts = Counter(case["family"] for case in cases)
    groups = Counter(case["group_id"] for case in cases)
    languages = Counter(case["language"] for case in cases)
    minimum_groups = {"development": 60, "validation": 30, "final": 60}[split]
    return {"cases": len(cases), "groups": len(groups), "drawings": len({c["drawing_id"] for c in cases}),
            "families": dict(counts), "languages": dict(languages),
            "quota_deficits": {key: max(0, target - counts[key]) for key, target in QUOTAS[split].items()},
            "minimum_group_deficit": max(0, minimum_groups - len(groups)),
            "minimum_drawing_deficit": max(0, (80 if split == "final" else minimum_groups) - len({c["drawing_id"] for c in cases})),
            "maximum_cases_per_group": max(groups.values(), default=0),
            "language_deficits": {key: max(0, target - languages[key]) for key, target in spec["language_quotas"].items()} if split == "final" else {},
            "language_excesses": {key: max(0, languages[key] - target) for key, target in spec["language_quotas"].items()} if split == "final" else {},
            "reviewed_labels": 0, "sealed": False, "qualified": False}


def extend(packs, rows, members, assets, output, helper, exclusions, spec):
    original_reserved = reserved_group_aliases(packs, exclusions, helper)
    inherited = audit_base_collisions(packs, helper, output, assets.decoded_hash)
    assets.exclusions["source_sha256"].update(c["source_sha256"] for pack in packs.values() for c in pack["cases"])
    for pack in packs.values():
        for case in pack["cases"]:
            if PurePosixPath(case["source_path"]).suffix.lower() in RASTERS:
                assets.exclusions["decoded_sha256"].add(assets.decoded_hash(output / case["source_path"]))
    blocked = original_reserved
    all_ids = {c["id"] for pack in packs.values() for c in pack["cases"]}
    final = packs["final"]["cases"]
    final_groups = Counter(source_groups(c["drawing_id"], helper)[0] for c in final)
    final_missing_text = max(0, QUOTAS["final"]["text"] - sum(c["family"] == "text" for c in final))
    needed_new_drawings = max(0, spec["minimum_drawings"] - len({c["drawing_id"] for c in final}))
    existing_text_allowance = max(0, final_missing_text - needed_new_drawings)
    final_authored = 0
    seen_final_paths = set()
    # Existing final sources stay reserved; only new source-coordinate questions
    # may be proposed there, never inferred answers or replacement original rows.
    for case in list(final):
        if final_authored >= existing_text_allowance:
            break
        canonical = source_groups(case["drawing_id"], helper)[0]
        if (not case["source_path"].lower().endswith(".pdf") or final_groups[canonical] >= 3
                or case["source_path"] in seen_final_paths):
            continue
        seen_final_paths.add(case["source_path"])
        try:
            row = room_text_proposal(case["drawing_id"], output / case["source_path"])
        except (ValueError, RuntimeError):
            continue
        if not row:
            continue
        asset = (output / case["source_path"], case["source_sha256"], case["source_path"])
        candidate = new_case(row, asset, helper, case["group_id"])
        if candidate["id"] in all_ids:
            continue
        final.append(candidate)
        all_ids.add(candidate["id"])
        final_groups[canonical] += 1
        final_authored += 1
    pools = defaultdict(list)
    eligible_pdf_paths = set()
    for row in rows:
        path = row["path"]
        if path not in members or PurePosixPath(path).suffix.lower() not in RASTERS | {".pdf"}:
            continue
        group_id, aliases = source_groups(path, helper)
        if aliases & blocked:
            continue
        family, language = helper.family(row), helper.language(row["question"])
        if family and language in {"en", "de", "fi", "fr"}:
            pools[family].append({**row, "language": language, "group_id": group_id})
            if path.endswith(".pdf"):
                eligible_pdf_paths.add(path)
    # Native coordinate-explicit text proposals use reference-group PDFs only,
    # with a bounded source count and no rendered images/OCR/model predictions.
    authored = 0
    attempted_text = 0
    authoring_start = assets.remote.downloaded
    authoring_limit = 64 * 1024 * 1024
    text_needed = sum(max(0, QUOTAS[s]["text"] - sum(c["family"] == "text" for c in packs[s]["cases"]))
                      for s in QUOTAS)
    ordered_pdfs = sorted(eligible_pdf_paths, key=lambda p: ("/swiss_dwellings/" not in "/" + p,
                                                           members[p].file_size, digest(("text:" + p).encode())))
    for path in ordered_pdfs:
        if (authored >= text_needed + 8 or assets.exhausted or attempted_text >= 48
                or assets.remote.downloaded - authoring_start >= authoring_limit):
            break
        if members[path].compress_size + 4 * assets.remote.block_size + assets.remote.downloaded - authoring_start > authoring_limit:
            continue
        attempted_text += 1
        asset = assets.load(path)
        if not asset:
            continue
        try:
            row = room_text_proposal(path, asset[0])
        except (ValueError, RuntimeError):
            continue
        if row:
            row["group_id"] = source_groups(path, helper)[0]
            pools["text"].append(row)
            authored += 1
    authoring_downloaded = assets.remote.downloaded - authoring_start
    claimed = {}
    # Finish reserved final text first, then validation before the larger dev set.
    for split in ("final", "validation", "development"):
        cases = packs[split]["cases"]
        counts = Counter(c["family"] for c in cases)
        new_group_counts = Counter()
        for maximum in (1, 2, 3):
            for family in ("text", "scope", "measurement", "count"):
                if split == "final" and family != "text":
                    continue
                ordered = sorted(pools[family], key=lambda r: digest((split + r["path"] + r["question"]).encode()))
                for row in ordered:
                    if counts[family] >= QUOTAS[split][family] or assets.exhausted:
                        break
                    group_id = row["group_id"]
                    if group_id in blocked or claimed.get(group_id, split) != split or new_group_counts[group_id] >= maximum:
                        continue
                    identifier = digest((row["path"] + "\n" + row["question"]).encode())
                    if identifier in all_ids:
                        continue
                    asset = assets.load(row["path"])
                    if not asset:
                        continue
                    if not assets.claim(asset, split, group_id):
                        continue
                    assets.retain(asset)
                    cases.append(new_case(row, asset, helper, group_id))
                    all_ids.add(identifier)
                    counts[family] += 1
                    new_group_counts[group_id] += 1
                    claimed[group_id] = split
        packs[split]["review_status"] = "pending_human_review"
        packs[split]["qualified"] = False
        write_json(output / (split + "-draft.json"), packs[split])
        print(json.dumps({"phase": "source_extension_split", "split": split,
                          **describe_pack(packs[split], spec)}, ensure_ascii=False), flush=True)
    return {**{split: describe_pack(pack, spec) for split, pack in packs.items()},
            "inherited_split_audit": inherited,
            "canonical_group_stats_after_extension": {
                split: {"canonical_groups": len(Counter(source_groups(c["drawing_id"], helper)[0] for c in pack["cases"])),
                        "minimum_canonical_group_deficit": max(0, {"development": 60, "validation": 30, "final": 60}[split] - len({source_groups(c["drawing_id"], helper)[0] for c in pack["cases"]})),
                        "maximum_cases_per_canonical_group": max(Counter(source_groups(c["drawing_id"], helper)[0] for c in pack["cases"]).values(), default=0)}
                for split, pack in packs.items()},
            "transcription_source_budget": {"existing_final_proposals_added": final_authored,
                                             "new_pdf_attempts": attempted_text, "new_text_proposals": authored,
                                             "range_bytes": authoring_downloaded,
                                             "maximum_attempts": 48, "maximum_range_bytes": authoring_limit,
                                             "source_priority": "small native Swiss reference PDFs first"}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working/qualification-results"))
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--projection-root", type=Path)
    args = parser.parse_args(argv)
    guard()
    if Path("/kaggle/working").resolve() not in args.out.resolve().parents or args.out.exists():
        raise ValueError("New source outputs must be a fresh directory under /kaggle/working")
    args.out.mkdir(parents=True)
    receipt = {"schema": "planproof-qualification-source-extension-v1", "mode": "data",
               "status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
               "qualified": False, "review_status": "pending_human_review", "final_inference_performed": False,
               "training": False, "hosted_calls": 0, "new_paid_eur": 0,
               "range_budget_bytes": RANGE_BUDGET, "per_file_limit_bytes": FILE_LIMIT,
               "answer_keys_retained": False, "use_policy": "evaluation_reference_only_no_training_or_tuning"}
    try:
        source, helper = source_code(args.source_root)
        # Required in this long-lived source process, not only in pip subprocesses.
        sys.path.insert(0, str(source / "feedback/src"))
        sys.path.insert(0, str(source / "tools"))
        with (args.out / "dependencies.log").open("w") as log:
            subprocess.run([sys.executable, "-m", "pip", "install", "PyMuPDF==1.28.2", "Pillow==12.3.0"],
                           stdout=log, stderr=subprocess.STDOUT, timeout=300, check=True)
        from planproof_feedback.archive import RangeArchive
        from qualification.records import decoded_image_hash, load_spec
        from qualification.workflow import exclusions_from
        original_exclusions, _, _ = helper.exclusions()
        exclusions = exclusions_from(original_exclusions)
        receipt["exclusions"] = {key: len(values) for key, values in exclusions.items()}
        base = args.base_root if (args.base_root / "development-draft.json").is_file() else args.base_root / "qualification-results"
        packs = copy_base(base, args.out)
        receipt["base_manifest_sha256"] = {s: digest((base / (s + "-draft.json")).read_bytes()) for s in QUOTAS}
        # Persist the preserved base drafts even if partition inventory cannot
        # establish an authorized reference selection.
        for split, pack in packs.items():
            write_json(args.out / (split + "-draft.json"), pack)
        projection_root = args.projection_root
        if projection_root is None:
            matches = bounded_input("reference-projection-receipt.json")
            projection_root = matches[0].parent if len(matches) == 1 else None
        with RangeArchive(FULL_ARCHIVE, budget=RANGE_BUDGET) as remote, zipfile.ZipFile(remote) as archive:
            members, metadata = inventory(archive, remote)
            receipt["full_archive_inventory"] = metadata
            write_json(args.out / "archive-inventory.json", metadata)
            print(json.dumps({"phase": "full_archive_metadata_only", **metadata}), flush=True)
            rows, selection = read_reference(archive, members, projection_root)
            receipt["reference_selection"] = selection
            print(json.dumps({"phase": "reference_projection_selected", **selection}), flush=True)
            # Copy source credit notices only; never question tables or final keys.
            for name, info in members.items():
                if PurePosixPath(name).name.casefold() in {"license.md", "license.txt", "license"}:
                    payload = bounded_member(archive, info)
                    target = args.out / "source-notices" / digest(name.encode())[:12] / PurePosixPath(name).name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(payload)
            with tempfile.TemporaryDirectory(prefix="qualification-extension-cache-") as scratch:
                assets = Assets(archive, members, remote, exclusions, scratch, args.out, decoded_image_hash)
                receipt.update(extend(packs, rows, members, assets, args.out, helper, exclusions, load_spec()))
                selected_assets = {(args.out / case["source_path"]).resolve() for pack in packs.values() for case in pack["cases"]}
                for path in (args.out / "sources").iterdir():
                    if path.is_file() and path.resolve() not in selected_assets:
                        path.unlink()
                receipt["source_filter_skips"] = dict(assets.skipped)
                receipt["range_budget_exhausted"] = assets.exhausted
            receipt["range_downloaded_bytes"] = remote.downloaded
            receipt["archive_bytes"] = remote.size
        receipt["status"] = "completed"
    except Exception as exc:
        receipt.update(status="stopped_inventory_or_source_gate", error_type=type(exc).__name__, error=str(exc)[:500])
        (args.out / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
    receipt["finished_at"] = datetime.now(timezone.utc).isoformat()
    write_json(args.out / "packet-instructions.json", {
        "status": "pending_human_review", "qualified": False, "final_inference_performed": False,
        "instructions": "Source-only drafts. Independent answers, missing-fact/zero labels, source rights/freshness, language quotas and adjudication still required before sealing.",
        "use_policy": "Stoa reference materials are evaluation/reference only; no model training or tuning.",
        "source_scope": "Full archive central-directory inventory plus <=512MiB selective ranges, not a full archive download; final question partition never opened.",
        "source_gate_status": receipt["status"],
    })
    write_json(args.out / "receipt.json", receipt)
    print(json.dumps(receipt, ensure_ascii=False), flush=True)
    return 0 if receipt["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
