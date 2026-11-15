"""Audit a historical direct-Gemini run against a retained product run, offline."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "feedback/src"))
from planproof_feedback.scoring import score_answer


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def trace_path(root, name):
    path = (root / name.replace("\\", "/")).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Trace escapes its trial directory")
    return path


def usage(result):
    totals = Counter()
    calls = result.get("gemini_calls", [])
    reported = 0
    for call in calls:
        item = call.get("usage") or {}
        if item.get("total_token_count") is not None:
            reported += 1
        for key in ("prompt_token_count", "cached_content_token_count",
                    "candidates_token_count", "thoughts_token_count", "total_token_count"):
            totals[key] += item.get(key) or 0
    totals["calls_with_usage"] = reported
    totals["recorded_generation_entries"] = len(calls)
    totals["cases_without_usage"] = int(not reported)
    totals["uncached_prompt_tokens"] = totals["prompt_token_count"] - totals["cached_content_token_count"]
    if totals["uncached_prompt_tokens"] < 0:
        raise ValueError("Cached prompt tokens cannot exceed prompt tokens")
    return dict(totals)


def normalized(row, result, seconds, trace):
    if row["answer"] != result["answer"]:
        raise ValueError("Reported answer differs from raw trace")
    if row["raster_sha256"] != result["source_raster_sha256"]:
        raise ValueError("Raw trace raster differs from report")
    if result.get("labels_used_for_inference") is not False:
        raise ValueError("Inference-label exclusion is not established")
    if seconds < 0:
        raise ValueError("Invalid recorded duration")
    return {"answer": row["answer"], "score": row["score"], "seconds": seconds,
            "execution_status": result["status"], "stop_reason": result["stop_reason"],
            "usage": usage(result), "nemotron_calls": result.get("nemotron_calls", 0),
            "algorithm_used": result.get("algorithm_used", False),
            "tool_calls": dict(Counter(t["name"] for t in result.get("tool_trace", []))),
            "trace_sha256": digest(trace)}


def summarize(rows):
    correct = sum(r["score"]["correct"] is True for r in rows)
    answered = sum(r["answer"]["status"] == "answered" for r in rows)
    total_usage = Counter()
    tools = Counter()
    for row in rows:
        total_usage.update(row["usage"])
        tools.update(row["tool_calls"])
    return {"cases": len(rows), "correct": correct, "accuracy": correct / len(rows),
            "answered": answered, "wrong_answers": answered - correct,
            "no_answer": len(rows) - answered,
            "median_seconds": statistics.median(r["seconds"] for r in rows),
            "mean_seconds": statistics.mean(r["seconds"] for r in rows),
            "summed_seconds": sum(r["seconds"] for r in rows),
            "usage": dict(total_usage), "nemotron_calls": sum(r["nemotron_calls"] for r in rows),
            "algorithm_cases": sum(r["algorithm_used"] for r in rows), "tool_calls": dict(tools)}


def compare(direct_dir, product_dir, pack, *, translations=None, expected_cases=50):
    before, after = read(direct_dir / "report.json"), read(product_dir / "report.json")
    ids = before["binding"]["case_ids"]
    if len(ids) != expected_cases or len(ids) != len(set(ids)) or ids != after["binding"]["case_ids"]:
        raise ValueError("Trials must contain the exact same complete ordered cohort")
    if digest(pack / "manifest.json") != before["binding"]["manifest_sha256"]:
        raise ValueError("Original reference pack changed")
    manifest = read(pack / "manifest.json")
    if digest(pack / "evaluator/answers.json") != manifest["answers_sha256"]:
        raise ValueError("Reference answers changed")
    references = read(pack / "evaluator/answers.json")
    sources = {r["id"]: r for r in manifest["cases"]}
    left = [r for r in before["cases"] if r["mode"] == "direct"]
    right = after["cases"]
    if Counter(r["id"] for r in left) != Counter(ids) or [r["id"] for r in right] != ids:
        raise ValueError("Missing or duplicate case results")
    left = {r["id"]: r for r in left}
    model = before["binding"]["model"]
    if model != after["binding"]["model"]:
        raise ValueError("The coordinator model changed")
    english = read(translations) if translations else {}
    rows = []
    for index, b in enumerate(right, 1):
        a = left[b["id"]]
        for key in ("source_sha256", "raster_sha256", "question", "category", "type", "source"):
            if a[key] != b[key]:
                raise ValueError(f"Matched case changed {key}")
        source = sources[b["id"]]
        if source["input_sha256"] != b["source_sha256"] or source["question"] != b["question"]:
            raise ValueError("Report differs from frozen source manifest")
        reference = references[b["id"]]
        if b["reference"] != reference:
            raise ValueError("Product reference differs from original evaluator")
        ap, bp = trace_path(direct_dir, a["trace"]), trace_path(product_dir, b["trace"])
        ar, br = read(ap), read(bp)
        if br["id"] != b["id"] or br["run"]["status"] not in {"completed", "failed", "interrupted"}:
            raise ValueError("Mismatched or nonterminal product record")
        br = br["run"]["result"]
        if ar["model"] != model or br["model"] != model:
            raise ValueError("Raw model identity differs from binding")
        if ar["mode"] != "direct" or ar.get("tool_trace") or ar.get("nemotron_calls") or ar.get("algorithm_used"):
            raise ValueError("Direct baseline used architecture tools")
        for report_row in (a, b):
            if score_answer(reference, report_row["answer"]) != report_row["score"]:
                raise ValueError("Saved score differs from the unchanged evaluator")
        direct = normalized(a, ar, a["seconds"], ap)
        product = normalized(b, br, b["seconds_http"], bp)
        for row, token_key, norm in ((a, "gemini_reported_tokens", direct), (b, "gemini_tokens", product)):
            if row[token_key] != norm["usage"]["total_token_count"]:
                raise ValueError("Token summary differs from retained generation usage")
        rows.append({"case": index, "id": b["id"], "category": b["category"],
                     "question": b["question"], "question_english": english.get(b["id"]),
                     "reference": reference, "source_sha256": b["source_sha256"],
                     "raster_sha256": b["raster_sha256"], "direct": direct, "product": product})
    direct, product = (summarize([r[k] for r in rows]) for k in ("direct", "product"))
    gains = [r for r in rows if not r["direct"]["score"]["correct"] and r["product"]["score"]["correct"]]
    losses = [r for r in rows if r["direct"]["score"]["correct"] and not r["product"]["score"]["correct"]]
    both = [r for r in rows if all(r[k]["answer"]["status"] == "answered" for k in ("direct", "product"))]
    common = {"cases": len(both), **{k + "_median_seconds": statistics.median(r[k]["seconds"] for r in both)
                                      if both else None for k in ("direct", "product")}}
    return {"schema": "planproof-historical-impact-v1", "model": model, "cases": rows,
            "direct": direct, "product": product,
            "accuracy_gain_points": (product["accuracy"] - direct["accuracy"]) * 100,
            "relative_correct_gain_percent": (product["correct"] / direct["correct"] - 1) * 100 if direct["correct"] else None,
            "median_reduction_percent": (1 - product["median_seconds"] / direct["median_seconds"]) * 100,
            "mean_reduction_percent": (1 - product["mean_seconds"] / direct["mean_seconds"]) * 100,
            "gains": [r["case"] for r in gains], "losses": [r["case"] for r in losses],
            "gain_previous_status": dict(Counter(r["direct"]["execution_status"] for r in gains)),
            "both_answered": common,
            "categories": [{"category": c, "cases": n,
                            **{k: sum(r[k]["score"]["correct"] for r in rows if r["category"] == c)
                               for k in ("direct", "product")}} for c, n in Counter(r["category"] for r in rows).items()],
            "money": {"measured": False, "cost_savings_established": False,
                      "reason": "No verified Carbon/event endpoint tariffs or complete billing records; failed requests have missing usage, and Nemotron/GPU costs are additional."},
            "provenance": {"direct_report_sha256": digest(direct_dir / "report.json"),
                           "product_report_sha256": digest(product_dir / "report.json"),
                           "manifest_sha256": digest(pack / "manifest.json"),
                           "references_sha256": digest(pack / "evaluator/answers.json"),
                           "product_revision": after["binding"].get("revision"),
                           "same_source_hashes_questions_references_model": True},
            "limitations": [
                "Historical comparison on the same 50 cases, not a simultaneous architecture ablation. Prompt, thinking settings, retries, budgets, host and provider conditions changed.",
                "The fixed 50 were reused during development. Detector publisher-ID overlap exists; this is not an unseen-data generalization claim.",
                "All failures and abstentions remain in the denominator. Exact counts; compatible area units within the frozen 2% tolerance.",
                "Direct time is recorded agent execution; product time is post-upload question HTTP elapsed including polling. Neither includes file upload/rendering. Summed request times are not parallel benchmark wall time.",
                "Usage is reported tokens, not billed cost. Cached prompt tokens are a subset of prompt tokens; missing failed-request usage is not free usage.",
                "Structural evidence provenance does not independently certify object identity or citation semantics."]}


def write_report(data, out):
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    for template, destination in (("impact_report.html", "Planproof-Impact.html"),
                                  ("impact_slide.html", "Planproof-Impact-Slide.html")):
        html = Path(__file__).with_name(template).read_text(encoding="utf-8")
        (out / destination).write_text(html.replace("__IMPACT_DATA__", payload), encoding="utf-8")
    fields = ["case", "category", "question", "reference", "direct_answer", "product_answer",
              "direct_correct", "product_correct", "direct_seconds", "product_seconds"]
    with (out / "cases.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in data["cases"]:
            writer.writerow({"case": row["case"], "category": row["category"], "question": row["question"],
                             "reference": row["reference"]["answer"],
                             **{k + "_" + f: row[k]["answer"].get("answer") if f == "answer"
                                else row[k]["score"]["correct"] if f == "correct" else row[k]["seconds"]
                                for k in ("direct", "product") for f in ("answer", "correct", "seconds")}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct", type=Path, required=True)
    parser.add_argument("--product", type=Path, required=True)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--translations", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.direct, args.product, args.pack, translations=args.translations)
    write_report(report, args.out)
    print(json.dumps({"direct_correct": report["direct"]["correct"],
                      "product_correct": report["product"]["correct"],
                      "gains": report["gains"], "losses": report["losses"],
                      "monetary_cost_measured": False, "output": str(args.out)}))
