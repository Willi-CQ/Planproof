"""Reporting must reject mismatched comparisons and preserve missing-usage limits."""

from copy import deepcopy
from hashlib import sha256
import json

import pytest

from build_impact_report import compare, usage, write_report
from plot_impact_report import VIEWS, correct_limits, series


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def trials(tmp_path):
    direct, product, pack = (tmp_path / x for x in ("direct", "product", "pack"))
    ref = {"answer": 1, "unit": "count", "type": "count"}
    answer = {"answer": 1, "status": "answered", "unit": "count", "explanation": "One."}
    score = {"scorable": True, "correct": True, "reason": "exact_count", "absolute_error": 0.0}
    write(pack / "evaluator/answers.json", {"id1": ref})
    source = {"id": "id1", "input_sha256": "source", "question": "How many?"}
    write(pack / "manifest.json", {"cases": [source], "answers_sha256": sha256((pack / "evaluator/answers.json").read_bytes()).hexdigest()})
    binding = {"case_ids": ["id1"], "model": "same-model",
               "manifest_sha256": sha256((pack / "manifest.json").read_bytes()).hexdigest()}
    row = {"id": "id1", "source_sha256": "source", "raster_sha256": "raster", "question": "How many?",
           "category": "rooms", "type": "count", "source": "fixture", "answer": answer, "score": score}
    result = {"answer": answer, "source_raster_sha256": "raster", "labels_used_for_inference": False,
              "model": "same-model", "mode": "direct", "status": "ok", "stop_reason": "answered",
              "gemini_calls": [{"usage": {"total_token_count": 9, "prompt_token_count": 7,
                                          "candidates_token_count": 2}}], "tool_trace": []}
    write(direct / "trace.json", result)
    write(direct / "report.json", {"binding": binding, "cases": [{**row, "mode": "direct",
          "seconds": 2, "gemini_reported_tokens": 9, "trace": "trace.json"}]})
    write(product / "trace.json", {"id": "id1", "run": {"status": "completed", "result": {**result, "mode": "auto"}}})
    write(product / "report.json", {"binding": binding, "cases": [{**row, "reference": ref,
          "seconds_http": 3, "gemini_tokens": 9, "trace": "trace.json"}]})
    return direct, product, pack


def test_complete_comparison_has_no_invented_cost_or_speedup(trials):
    data = compare(*trials, expected_cases=1)
    assert data["direct"]["correct"] == data["product"]["correct"] == 1
    assert data["gains"] == data["losses"] == []
    assert data["median_reduction_percent"] == -50
    assert data["money"]["measured"] is False
    assert data["both_answered"]["cases"] == 1


@pytest.mark.parametrize("field,value", [("source_sha256", "different"), ("raster_sha256", "different"),
                                       ("question", "A different question"), ("category", "different")])
def test_changed_inputs_are_not_comparable(trials, field, value):
    path = trials[1] / "report.json"
    data = json.loads(path.read_text())
    data["cases"][0][field] = value
    write(path, data)
    with pytest.raises(ValueError, match="Matched case changed"):
        compare(*trials, expected_cases=1)


def test_reference_tampering_is_rejected(trials):
    write(trials[2] / "evaluator/answers.json", {"id1": {"answer": 2, "type": "count"}})
    with pytest.raises(ValueError, match="Reference answers changed"):
        compare(*trials, expected_cases=1)


def test_duplicate_results_are_not_accepted_as_complete(trials):
    path = trials[0] / "report.json"
    data = json.loads(path.read_text())
    data["cases"].append(deepcopy(data["cases"][0]))
    write(path, data)
    with pytest.raises(ValueError, match="Missing or duplicate"):
        compare(*trials, expected_cases=1)


def test_direct_baseline_cannot_hide_tool_use(trials):
    path = trials[0] / "trace.json"
    data = json.loads(path.read_text())
    data["tool_trace"] = [{"name": "inspect_nemotron"}]
    write(path, data)
    with pytest.raises(ValueError, match="baseline used"):
        compare(*trials, expected_cases=1)


def test_changed_raw_answer_cannot_keep_the_old_score(trials):
    path = trials[0] / "trace.json"
    data = json.loads(path.read_text())
    data["answer"]["answer"] = 2
    write(path, data)
    with pytest.raises(ValueError, match="differs from raw trace"):
        compare(*trials, expected_cases=1)


def test_changed_saved_score_is_rejected(trials):
    path = trials[0] / "report.json"
    data = json.loads(path.read_text())
    data["cases"][0]["score"]["correct"] = False
    write(path, data)
    with pytest.raises(ValueError, match="unchanged evaluator"):
        compare(*trials, expected_cases=1)


def test_missing_usage_is_preserved_as_missing_not_free():
    data = usage({"gemini_calls": [{"usage": None}]})
    assert data["cases_without_usage"] == 1
    assert data["calls_with_usage"] == 0


def test_cached_tokens_are_a_subset_not_added_to_input():
    data = usage({"gemini_calls": [{"usage": {"prompt_token_count": 100,
                   "cached_content_token_count": 60, "total_token_count": 110}}]})
    assert data["uncached_prompt_tokens"] == 40
    assert data["total_token_count"] == 110


def test_output_cannot_break_out_of_json_script(trials, tmp_path):
    data = compare(*trials, expected_cases=1)
    data["cases"][0]["question"] = "</script><script>alert(1)</script>"
    write_report(data, tmp_path / "out")
    html = (tmp_path / "out/Planproof-Impact.html").read_text(encoding="utf-8")
    assert "</script><script>alert(1)" not in html
    assert "\\u003c/script>" in html


def test_line_series_keep_failures_in_accumulated_correct_and_time(trials):
    data = compare(*trials, expected_cases=1)
    second = deepcopy(data["cases"][0])
    second["case"] = 2
    second["direct"]["score"]["correct"] = False
    second["direct"]["seconds"] = 4
    data["cases"].append(second)
    data["product"]["correct"] = 2
    for key in ("direct", "product"):
        data[key]["usage"]["total_token_count"] *= 2
    result = series(data)
    assert result["correct"] == {"direct": [1, 1], "product": [1, 2]}
    assert result["time"]["direct"] == [2, 3]
    assert set(result) == set(VIEWS) == {"correct", "time"}


def test_tighter_axis_preserves_zero_and_every_observation():
    limits = correct_limits({"correct": {"direct": [0, 27], "product": [0, 39]}})
    assert limits == (0, 41)
    assert limits[0] <= 0 and limits[1] > 39
    assert "so far" not in VIEWS["time"][1]


def test_graph_cannot_silently_use_reordered_cases(trials):
    data = compare(*trials, expected_cases=1)
    data["cases"][0]["case"] = 2
    with pytest.raises(ValueError, match="complete fixed case order"):
        series(data)


def test_graph_cannot_mislabel_its_endpoint(trials):
    data = compare(*trials, expected_cases=1)
    data["direct"]["correct"] = 2
    with pytest.raises(ValueError, match="endpoints disagree"):
        series(data)
