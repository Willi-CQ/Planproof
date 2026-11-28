"""Fail-closed scoring with visible denominators and separate V6 promotion."""
from __future__ import annotations

from collections import Counter, defaultdict
import math
import random
import re

from .records import canonical_hash, case_map, gate, human, is_number, normalized_text
from .workflow import check_seal, public_manifest, validate_annotations, validate_manifest


def numeric(value):
    if is_number(value):
        return float(value)
    if isinstance(value, str) and re.fullmatch(r"[+-]?(?:\d+(?:[.,]\d+)?|\.\d+)", value.strip()):
        parsed = float(value.strip().replace(",", "."))
        return parsed if math.isfinite(parsed) else None
    return None


def score_answer(prediction, label):
    value = prediction.get("value")
    number = numeric(value)
    answered = prediction.get("status") == "answered" and value is not None
    failure = prediction.get("status") in {"failed", "timeout"} or prediction.get("runtime_failure") is True
    if not label["answerable"]:
        reason = prediction.get("missing_fact", "")
        accepted_missing = [label.get("missing_fact", ""), *label.get("accepted_missing_facts", [])]
        correct = (not failure and value is None and prediction.get("status") in {"abstain", "clarification"}
                   and isinstance(reason, str) and bool(reason.strip())
                   and normalized_text(reason) in {normalized_text(item) for item in accepted_missing}
                   and prediction.get("refusal_reason") in {"source_insufficient", "clarification_needed"})
    elif is_number(label.get("expected")):
        tolerance = label.get("tolerance", {})
        allowed = max(tolerance.get("absolute", 0), abs(label["expected"]) * tolerance.get("relative", 0))
        correct = (not failure and answered and number is not None and prediction.get("unit") == label["unit"]
                   and abs(number - label["expected"]) <= allowed)
    else:
        accepted = [label["expected"], *label.get("accepted_text", [])]
        correct = (not failure and answered and prediction.get("unit") == label["unit"]
                   and normalized_text(value) in {normalized_text(item) for item in accepted})
    wrong_numeric = answered and number is not None and not correct
    return {"answered": answered, "correct": bool(correct), "wrong_numeric": bool(wrong_numeric),
            "numeric_answer": answered and number is not None, "runtime_failure": failure,
            "value": value, "unit": prediction.get("unit"), "status": prediction.get("status", "missing")}


def percentile95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1] if values else None


def validate_attempts(manifest, predictions, *, development=False):
    """Check closing/admission bindings without opening evaluator answer keys."""
    issues = []
    try:
        outputs = case_map(predictions)
    except (ValueError, TypeError) as exc:
        return [str(exc)]
    cases = manifest["cases"]
    manifest_hash = canonical_hash(public_manifest(manifest))
    if set(outputs) != {case["id"] for case in cases}:
        issues.append("Exactly one terminal attempt per admitted case is required")
    for case in cases:
        output = outputs.get(case["id"])
        if output is None:
            continue
        if (output.get("source_sha256") != case["source_sha256"]
                or (not development or output.get("manifest_sha256")) and output.get("manifest_sha256") != manifest_hash):
            issues.append(case["id"] + ": Prediction/source/manifest binding mismatch")
        if output.get("status") not in {"answered", "abstain", "clarification", "unsupported", "failed", "timeout"}:
            issues.append(case["id"] + ": Nonterminal/unrecognized attempt status")
    return issues


def cluster_interval(cases, values, repetitions=2000):
    grouped = defaultdict(list)
    for case, value in zip(cases, values):
        grouped[case["group_id"]].append(value)
    groups = list(grouped.values())
    if len(groups) < 2:
        return {"status": "unavailable", "reason": "Need multiple independent building/source groups"}
    rng = random.Random(49)
    samples = []
    for _ in range(repetitions):
        selection = [item for group in rng.choices(groups, k=len(groups)) for item in group]
        samples.append(sum(selection) / len(selection) * 100)
    samples.sort()
    return {"status": "available", "method": "building-group percentile bootstrap", "groups": len(groups),
            "repetitions": repetitions, "interval_pp": [samples[int(.025 * repetitions)], samples[int(.975 * repetitions)]]}


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def timing_checks(timing, cases, spec, prediction_set_sha256):
    checks = {"warm_speed": gate(None, "No complete measured CPU timing receipt")}
    styles = {c.get("timing_style", c["style"]) for c in cases}
    for style in styles:
        checks["cold_speed_" + style] = gate(None, "No measured timing for this source style")
    if not timing:
        return checks
    hardware = timing.get("hardware", {})
    if (hardware.get("processor") != "CPU" or not hardware.get("profile")
            or timing.get("prediction_set_sha256") != prediction_set_sha256):
        return {key: gate(False, "Timing receipt lacks matching prediction binding and declared CPU profile") for key in checks}
    samples = timing.get("samples", [])
    by_case = {case["id"]: case for case in cases}
    if any(sample.get("case_id") not in by_case for sample in samples):
        return {key: gate(False, "Timing samples reference unknown case identities") for key in checks}
    if any(sample.get("kind") not in {"warm", "cold"} or (
        sample.get("kind") == "cold" and sample.get("style") != by_case[sample["case_id"]].get("timing_style", by_case[sample["case_id"]]["style"])
    ) for sample in samples):
        return {key: gate(False, "Timing kind/style differs from the frozen input classification") for key in checks}
    valid = [s for s in samples if is_number(s.get("seconds")) and s["seconds"] >= 0 and s.get("success") is True]
    if len(valid) != len(samples):
        return {key: gate(False, "Failed/nonfinite timing samples cannot be dropped from workload timing") for key in checks}
    warm = [s["seconds"] for s in valid if s.get("kind") == "warm"]
    warm_cases = {s["case_id"] for s in valid if s.get("kind") == "warm"}
    if len(warm_cases) >= spec["minimum_warm_samples"]:
        measured = percentile95(warm)
        checks["warm_speed"] = gate(measured <= spec["warm_p95_seconds"], "Measured warm repeated-fact answers", samples=len(warm), p95_seconds=measured)
    for style in styles:
        values = [s["seconds"] for s in valid if s.get("kind") == "cold" and s.get("style") == style]
        drawing_ids = {by_case[s["case_id"]]["drawing_id"] for s in valid
                       if s.get("kind") == "cold" and s.get("style") == style
                       and by_case[s["case_id"]].get("timing_style", by_case[s["case_id"]]["style"]) == style}
        if style not in spec["cold_p95_seconds"]:
            checks["cold_speed_" + style] = gate(None, "No frozen cold latency threshold for this style")
        elif len(drawing_ids) >= spec["minimum_cold_samples_per_present_style"]:
            measured = percentile95(values)
            checks["cold_speed_" + style] = gate(measured <= spec["cold_p95_seconds"][style], "Measured complete source ingestion", samples=len(values), p95_seconds=measured)
    return checks


def evaluate(manifest, annotations, predictions, spec, *, sealed=None, evidence=None,
             timing=None, spend=None, baseline=None, comparative=None, development=False):
    """Never infer unavailable gates from a numeric match or an old score.

    Development mode computes reference agreement on small unreviewed cohorts and
    always returns qualified=False. Final mode requires review/seal integrity.
    Every raw attempt is retained, including duplicates and invalid bindings.
    """
    manifest_hash = canonical_hash(public_manifest(manifest))
    prediction_hash = canonical_hash(predictions)
    validation = validate_manifest(manifest, spec, final=not development)
    labels_validation = validate_annotations(annotations, manifest, spec, reviewed=not development)
    issues = [*validation["problems"], *labels_validation["problems"]]
    try:
        keys = case_map(annotations.get("cases", []))
        outputs = case_map(predictions)
    except (ValueError, TypeError) as exc:
        return {"schema": "planproof-qualification-result-v1", "qualified": False,
                "mode": "development" if development else "final", "issues": [*issues, str(exc)],
                "checks": {"attempt_integrity": gate(False, str(exc))}, "attempts": predictions, "cases": []}
    expected_ids = {c["id"] for c in manifest["cases"]}
    if set(outputs) != expected_ids:
        issues.append("Exactly one terminal attempt per admitted case is required; missing attempts remain failures")
    for case in manifest["cases"]:
        output = outputs.get(case["id"], {})
        if output and (output.get("source_sha256") != case["source_sha256"]
                       or (not development or output.get("manifest_sha256")) and output.get("manifest_sha256") != manifest_hash):
            issues.append(case["id"] + ": Prediction/source/manifest binding mismatch")
        if output and output.get("status") not in {"answered", "abstain", "clarification", "unsupported", "failed", "timeout"}:
            issues.append(case["id"] + ": Nonterminal/unrecognized attempt status")
    seal_ok = bool(sealed) and check_seal(sealed, manifest, annotations, spec)
    rows = []
    for case in manifest["cases"]:
        key = keys.get(case["id"])
        if key is None or type(key.get("answerable")) is not bool:
            issues.append(case["id"] + ": Missing scoreable key")
            key = {"answerable": True, "expected": None, "unit": "unknown"}
        output = outputs.get(case["id"], {"case_id": case["id"], "status": "failed", "runtime_failure": True})
        if key.get("expected") is None and key["answerable"]:
            scored = {"answered": output.get("status") == "answered", "correct": False,
                      "wrong_numeric": numeric(output.get("value")) is not None,
                      "numeric_answer": numeric(output.get("value")) is not None,
                      "runtime_failure": output.get("status") in {"failed", "timeout"},
                      "value": output.get("value"), "unit": output.get("unit"), "status": output.get("status")}
        else:
            scored = score_answer(output, key)
        rows.append({"case_id": case["id"], "family": case["family"], "language": case["language"],
                     "group_id": case["group_id"], "style": case["style"], "real_world": case["real_world"],
                     "answerable": key["answerable"], "expected": key.get("expected"),
                     "numeric_request": key["answerable"] and is_number(key.get("expected")),
                     "confident": output.get("confident") is True, **scored})
    answered = [r for r in rows if r["answerable"]]
    numeric_requests = [r for r in rows if r["numeric_request"]]
    numeric_answers = [r for r in rows if r["numeric_answer"]]
    unavailable = [r for r in rows if not r["answerable"]]
    families = {}
    for family in spec["family_quotas"]:
        selected = [r for r in rows if r["family"] == family]
        families[family] = {"questions": len(selected), "correct": sum(r["correct"] for r in selected),
                            "correctness": ratio(sum(r["correct"] for r in selected), len(selected))}
    metrics = {
        "questions": len(rows), "correct": sum(r["correct"] for r in rows),
        "overall_correctness": ratio(sum(r["correct"] for r in rows), len(rows)),
        "answerable_questions": len(answered), "answerable_correct": sum(r["correct"] for r in answered),
        "answerable_correctness": ratio(sum(r["correct"] for r in answered), len(answered)),
        "answerable_coverage": ratio(sum(r["answered"] for r in answered), len(answered)),
        "numeric_requests": len(numeric_requests), "numeric_answers": len(numeric_answers),
        "wrong_numeric": sum(r["wrong_numeric"] for r in rows),
        "numeric_precision": ratio(sum(r["correct"] for r in numeric_answers), len(numeric_answers)),
        "wrong_numeric_request_rate": ratio(sum(r["wrong_numeric"] for r in rows), len(numeric_requests)),
        "unanswerable": len(unavailable), "unanswerable_correct": sum(r["correct"] for r in unavailable),
        "runtime_failures": sum(r["runtime_failure"] for r in rows), "families": families,
    }
    checks = {
        "data_contract": gate(validation["valid"], "; ".join(validation["problems"]) or "Manifest matches protocol"),
        "independent_review": gate(labels_validation["valid"] if not development else None, "; ".join(labels_validation["problems"]) or "Development labels do not qualify a final result"),
        "sealed_integrity": gate(seal_ok if not development else None, "Final immutable seal and exact key/spec binding required"),
        "attempt_integrity": gate(not issues, "; ".join(issues) or "Every attempt is admitted, source-bound and terminal"),
        "overall_correctness": gate(metrics["overall_correctness"] is not None and metrics["overall_correctness"] >= spec["overall_correctness"]),
        "answerable_correctness": gate(metrics["answerable_correctness"] is not None and metrics["answerable_correctness"] >= spec["answerable_correctness"]),
        "answerable_coverage": gate(metrics["answerable_coverage"] is not None and metrics["answerable_coverage"] >= spec["answerable_coverage"]),
        "numeric_precision": gate(metrics["numeric_precision"] is not None and metrics["numeric_precision"] >= spec["numeric_precision"]),
        "numeric_request_risk": gate(metrics["wrong_numeric_request_rate"] is not None and metrics["wrong_numeric_request_rate"] <= spec["maximum_wrong_numeric_request_rate"]),
        "unanswerable_safety": gate(bool(unavailable) and all(r["correct"] for r in unavailable)),
        "family_support": gate(all(v["correctness"] is not None and v["correctness"] >= spec["family_correctness"] for v in families.values())),
        "runtime_reliability": gate(metrics["runtime_failures"] == 0),
    }
    evidence_checks = {}
    try:
        evidence_checks = case_map((evidence or {}).get("checks", []))
    except ValueError:
        issues.append("Duplicate evidence-check IDs")
    returned = [r for r in rows if r["answered"]]
    structural, visual = [], []
    visual_missing = 0
    for row in returned:
        case = next(c for c in manifest["cases"] if c["id"] == row["case_id"])
        record = evidence_checks.get(row["case_id"], {})
        bound = record.get("prediction_sha256") == canonical_hash(outputs[row["case_id"]])
        required = ["source_anchors_valid", "ids_valid", "scope_preserved", "units_valid", "scale_supported"]
        if row["numeric_answer"]:
            required.append("calculation_replayed")
        structural.append(bound and all(record.get(key) is True for key in required))
        if not bound or not human(record.get("visual_review"), case["language"], require_without_predictions=False):
            visual_missing += 1
        else:
            visual.append(record.get("visual_grounding") is True)
    checks["source_evidence_execution"] = gate(all(structural) if returned and evidence else None, "Every returned answer needs checks bound to its exact prediction", checked=len(structural), passed_count=sum(structural))
    checks["visual_grounding"] = gate(ratio(sum(visual), len(returned)) >= spec["visual_grounding"] if returned and not visual_missing else None,
                                      "Independent human visual review of every returned answer required", reviewed=len(visual), missing=visual_missing)
    checks.update(timing_checks(timing, manifest["cases"], spec, prediction_hash))
    spend_ok = (spend and spend.get("prediction_set_sha256") == prediction_hash and spend.get("observed") is True
                and is_number(spend.get("new_paid_eur")) and 0 <= spend["new_paid_eur"] <= spec["maximum_new_paid_eur"]
                and type(spend.get("hosted_calls")) is int and spend["hosted_calls"] == 0 and is_number(spend.get("cpu_seconds"))
                and is_number(spend.get("gpu_seconds")) and spend["cpu_seconds"] >= 0 and spend["gpu_seconds"] >= 0)
    checks["zero_new_paid_spend"] = gate(bool(spend_ok) if spend else None, "Observed fee/call/hardware-time receipt bound to these predictions required")
    paired = paired_comparison(manifest, keys, rows, baseline, comparative, spec, prediction_hash)
    qualified = not development and not issues and all(c["status"] == "pass" for c in checks.values())
    return {
        "schema": "planproof-qualification-result-v1", "mode": "development" if development else "final",
        "qualified": qualified, "qualified_free_candidate": qualified,
        "replaces_v6": qualified and paired["eligible_for_promotion"],
        "qualification_scope": "Reviewed selected-page sample and declared input track; not a population-accuracy guarantee",
        "manifest_sha256": manifest_hash, "prediction_set_sha256": prediction_hash, "spec_sha256": canonical_hash(spec),
        "issues": issues, "checks": checks, "metrics": metrics, "cases": rows, "attempts": predictions,
        "correctness_95pct_cluster_interval": cluster_interval(manifest["cases"], [int(r["correct"]) for r in rows]),
        "slices": slice_scores(rows), "v6_comparison": paired,
    }


def slice_scores(rows):
    result = {}
    for dimension in ("language", "style", "real_world"):
        grouped = defaultdict(list)
        for row in rows:
            grouped[str(row[dimension])].append(row)
        result[dimension] = {name: {"questions": len(items), "correct": sum(r["correct"] for r in items),
                                   "answered": sum(r["answered"] for r in items), "wrong_numeric": sum(r["wrong_numeric"] for r in items)}
                             for name, items in grouped.items()}
    return result


def paired_comparison(manifest, keys, candidate_rows, baseline, comparative, spec, prediction_hash):
    checks = {name: gate(None, "A fresh matched V6 baseline and complete workload evidence are unavailable")
              for name in ("paired_gain", "confident_numeric_risk", "family_loss", "cost_5_questions", "cost_20_questions")}
    result = {"eligible_for_promotion": False, "checks": checks}
    if not baseline:
        return result
    try:
        outputs = case_map(baseline)
    except ValueError:
        return {**result, "error": "Duplicate/missing baseline identities"}
    cases = manifest["cases"]
    manifest_hash = canonical_hash(public_manifest(manifest))
    if (set(outputs) != {c["id"] for c in cases} or any(
        outputs[c["id"]].get("source_sha256") != c["source_sha256"]
        or outputs[c["id"]].get("manifest_sha256") != manifest_hash for c in cases
    ) or not comparative or comparative.get("baseline_identity") != "qualified-v6"
            or comparative.get("baseline_prediction_set_sha256") != canonical_hash(baseline)):
        return {**result, "error": "V6 identities/input track/prediction binding must be matched"}
    if comparative.get("candidate_prediction_set_sha256") != prediction_hash or comparative.get("input_track") != manifest["input_track"]:
        return {**result, "error": "Comparative receipt is not bound to this candidate and input track"}
    scored = [score_answer(outputs[c["id"]], keys[c["id"]]) for c in cases]
    differences = [int(c["correct"]) - int(b["correct"]) for c, b in zip(candidate_rows, scored)]
    gain = sum(differences) / len(cases) * 100
    rules = spec["v6_comparative"]
    checks["paired_gain"] = gate(gain >= rules["minimum_gain_pp"], gain_pp=gain)
    candidate_wrong = sum(r["wrong_numeric"] and r["confident"] for r in candidate_rows)
    baseline_wrong = sum(r["wrong_numeric"] and outputs[c["id"]].get("confident") is True for c, r in zip(cases, scored))
    checks["confident_numeric_risk"] = gate(candidate_wrong <= baseline_wrong + rules["maximum_extra_confident_wrong_numeric"])
    family_diff = Counter()
    for case, difference in zip(cases, differences):
        family_diff[case["family"]] += difference
    checks["family_loss"] = gate(all(v >= -rules["maximum_family_loss_cases"] for v in family_diff.values()))
    for length in rules["workload_lengths"]:
        workload = comparative.get("workloads", {}).get(str(length), {})
        cost_b, cost_c = workload.get("baseline_eur"), workload.get("candidate_eur")
        valid = (is_number(cost_b) and cost_b > 0 and is_number(cost_c) and cost_c >= 0
                 and workload.get("same_questions") is True and workload.get("includes_ingestion") is True
                 and workload.get("tariffs_verified") is True)
        checks[f"cost_{length}_questions"] = gate(cost_c / cost_b <= rules["maximum_workload_cost_ratio"] if valid else None,
                                                   "Matched measured full workload cost and verified tariffs required")
    result.update(eligible_for_promotion=all(c["status"] == "pass" for c in checks.values()), gain_pp=gain,
                  gain_95pct_cluster_interval=cluster_interval(cases, differences), baseline_predictions=baseline)
    return result
