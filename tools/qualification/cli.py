"""Remote-only orchestration CLI; human review HTML itself works offline."""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import sys

from .evaluator import evaluate, validate_attempts
from .records import ANNOTATION_SCHEMA, canonical_hash, case_map, invalid, label_binding, label_value, load_spec, read_json, write_json
from .review import build_review, report
from .workflow import public_manifest, seal, validate_annotations, validate_manifest


def require_remote():
    if not Path("/kaggle/working").is_dir() or not Path("/kaggle/input").is_dir():
        invalid("Qualification data generation/scoring must run on the authorized remote Kaggle worker; no laptop testing fallback")


def merge_reviews(manifest, annotation, review, adjudication=None):
    binding = canonical_hash(public_manifest(manifest))
    for export, role in ((annotation, "annotation"), (review, "review")):
        if (export.get("schema") != "planproof-qualification-human-export-v1"
                or export.get("role") != role or export.get("manifest_sha256") != binding):
            invalid("Human exports must have the proper role and exact source manifest binding")
    first, second = case_map(annotation.get("cases", [])), case_map(review.get("cases", []))
    resolved = case_map((adjudication or {}).get("cases", []))
    cases = []
    pending = []
    for case in manifest["cases"]:
        identifier = case["id"]
        if identifier not in first or identifier not in second:
            pending.append(identifier + ": annotation/review missing")
            continue
        a, b = first[identifier], second[identifier]
        disagreement = canonical_hash(label_value(a)) != canonical_hash(label_value(b))
        final = resolved.get(identifier) if disagreement else a
        if final is None:
            pending.append(identifier + ": independent labels disagree; human adjudication required")
            continue
        merged = {key: value for key, value in final.items() if key not in {"annotation", "review", "draft_cases"}}
        merged.update(case_id=identifier, annotation=a.get("annotation", annotation.get("actor", {})),
                      review=b.get("review", review.get("actor", {})), disagreement=disagreement)
        if disagreement:
            merged["adjudication"] = final.get("adjudication", {})
            merged["independent_original_labels"] = {"annotation": label_value(a), "review": label_value(b)}
        merged["reviewed_label_sha256"] = canonical_hash(label_binding(merged))
        cases.append(merged)
    return {"schema": ANNOTATION_SCHEMA, "manifest_sha256": binding, "cases": cases,
            "review_status": "pending_review" if pending else "human_exports_merged_not_yet_validated",
            "pending": pending,
            "human_export_sha256": {"annotation": canonical_hash(annotation), "review": canonical_hash(review),
                                    "adjudication": canonical_hash(adjudication) if adjudication else None}}


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("build-review", "validate", "seal", "merge-reviews", "score"):
        command = sub.add_parser(name)
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--spec", type=Path)
        if name in {"build-review", "validate", "seal"}:
            command.add_argument("--source-root", type=Path, required=name == "seal")
        if name in {"validate", "seal"}:
            command.add_argument("--annotations", type=Path, required=name == "seal")
            command.add_argument("--exclusions", type=Path, required=name == "seal")
        if name == "validate":
            command.add_argument("--final", action="store_true")
        if name == "build-review":
            command.add_argument("--role", choices=("annotation", "review"), default="annotation")
        if name == "merge-reviews":
            command.add_argument("--annotation-export", type=Path, required=True)
            command.add_argument("--review-export", type=Path, required=True)
            command.add_argument("--adjudication", type=Path)
        if name == "score":
            for option in ("annotations", "predictions"):
                command.add_argument("--" + option, type=Path, required=True)
            for option in ("seal", "evidence", "timing", "spend", "baseline", "comparative"):
                command.add_argument("--" + option, type=Path)
            command.add_argument("--development", action="store_true")
        command.add_argument("--out", type=Path, required=True)
    command = sub.add_parser("report")
    command.add_argument("--result", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


def read_predictions(path):
    """Retain exact admitted row order for prediction-set bindings."""
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def main(argv=None):
    args = arguments(argv)
    try:
        require_remote()
        if args.out.exists():
            invalid("Output destination already exists; preserve prior review/evaluation artifacts")
        if args.command == "report":
            report(read_json(args.result), args.out)
            print(json.dumps({"status": "written", "path": str(args.out)}))
            return 0
        manifest = read_json(args.manifest)
        spec = load_spec(args.spec)
        if args.command == "build-review":
            source_root = args.source_root or args.manifest.parent
            validation = validate_manifest(manifest, spec, source_root=source_root)
            if not validation["valid"]:
                invalid("; ".join(validation["problems"]))
            result = build_review(manifest, source_root, args.out, role=args.role)
        elif args.command == "merge-reviews":
            result = merge_reviews(manifest, read_json(args.annotation_export), read_json(args.review_export),
                                   read_json(args.adjudication) if args.adjudication else None)
            write_json(args.out, result)
        elif args.command == "validate":
            result = validate_manifest(manifest, spec, source_root=args.source_root,
                                       exclusions=read_json(args.exclusions) if args.exclusions else None, final=args.final)
            if args.annotations:
                result["annotations"] = validate_annotations(read_json(args.annotations), manifest, spec, reviewed=args.final)
                result["valid"] = result["valid"] and result["annotations"]["valid"]
            write_json(args.out, result)
        elif args.command == "seal":
            result = seal(manifest, read_json(args.annotations), spec, args.out, source_root=args.source_root,
                          exclusions=read_json(args.exclusions))
        else:
            predictions = read_predictions(args.predictions)
            # Deliberately before reading annotations/evidence: an incomplete or
            # swapped final run must not trigger opening evaluator-only keys.
            admission_issues = validate_attempts(manifest, predictions, development=args.development)
            if admission_issues and not args.development:
                result = {"schema": "planproof-qualification-result-v1", "mode": "final",
                          "qualified": False, "issues": admission_issues, "attempts": predictions,
                          "checks": {"attempt_integrity": {"status": "fail", "reason": "; ".join(admission_issues)}}}
                write_json(args.out, result)
                print(json.dumps({"qualified": False, "status": "rejected_before_opening_keys"}))
                return 2
            optional = {key: read_json(getattr(args, key)) if getattr(args, key) else None
                        for key in ("evidence", "timing", "spend", "comparative")}
            result = evaluate(manifest, read_json(args.annotations), predictions, spec,
                              sealed=read_json(args.seal) if args.seal else None,
                              baseline=read_predictions(args.baseline) if args.baseline else None,
                              development=args.development, **optional)
            write_json(args.out, result)
        print(json.dumps({key: result[key] for key in ("valid", "status", "qualified", "mode", "review_status", "pending") if key in result}))
        return 2 if result.get("valid") is False else 0
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(json.dumps({"status": "rejected", "error": str(exc)}), file=sys.stderr)
        return 2
