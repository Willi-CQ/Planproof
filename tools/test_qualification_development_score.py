"""Remote-only grading isolation and closure regressions; all data simulated."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from tools import qualification_development as prediction
from tools import qualification_development_score as evaluator

pytestmark = pytest.mark.skipif(not Path('/kaggle/working').is_dir(), reason='Remote-only evaluator regression suite')


def fixture(tmp_path):
    root = tmp_path / 'closed'
    root.mkdir()
    cases = []
    for index in range(2):
        source = root / ('simulated-' + str(index) + '.png')
        source.write_bytes(b'Engineering metadata fixture, not a real drawing: ' + str(index).encode())
        cases.append({'id': str(index), 'drawing_id': source.name, 'question': 'Synthetic count question ' + str(index),
                      'source_path': source.name, 'source_sha256': prediction.digest(source), 'family': 'count',
                      'unit': 'count', 'question_type': 'count'})
    prediction.dump(root / 'selected-manifest.json', {'split': 'development', 'input_track': 'single_file',
                                                     'keys_in_candidate_context': False, 'qualified': False, 'cases': cases})
    for variant in ('baseline', 'candidate'):
        rows = [{'case_id': case['id'], 'variant': variant, 'source_sha256': case['source_sha256'],
                 'question': case['question'], 'status': 'completed', 'hosted_calls': 0,
                 'answer': {'status': 'answered', 'answer': 2, 'unit': 'count'}} for case in cases]
        (root / (variant + '-predictions.jsonl')).write_text(''.join(json.dumps(row) + '\n' for row in rows))
    prediction.close_predictions(root)
    export = {'schema': 'planproof-selected-reference-keys-v1', 'partition': 'reference_only',
              'original_reference_sha256': evaluator.REFERENCE_SHA256, 'labels_independently_reviewed': False,
              'use_policy': 'evaluation_reference_only_no_training_or_tuning',
              'cases': [{**{key: case[key] for key in ('drawing_id', 'question', 'source_sha256')},
                         'case_id': case['id'], 'expected': 2, 'type': 'count', 'unit': 'count'} for case in cases]}
    key_path = tmp_path / 'selected-reference-keys.json'
    bind_export(root, key_path, export)
    return root, key_path, cases


def bind_export(root, key_path, export):
    closure = json.loads((root / 'predictions-closed.json').read_text())
    export.update(selected_manifest_sha256=closure['selected_manifest_sha256'],
                  prediction_sha256=closure['prediction_sha256'],
                  predictions_closed_sha256=prediction.digest(root / 'predictions-closed.json'))
    prediction.dump(key_path, export)


def test_predict_only_never_opens_keys_and_closes_exact_stream_hashes(tmp_path, monkeypatch):
    root, _, cases = fixture(tmp_path)
    def forbidden(*unused):
        pytest.fail('Prediction-only protocol opened reference keys')
    monkeypatch.setattr(prediction, 'fetch_gold', forbidden)
    result = prediction.finish_prediction_protocol(root, None, cases, {}, True)
    assert result['predictions_closed']
    assert result['grading'] == 'pending_separate_reference_only_evaluator'
    assert result['prediction_sha256']['candidate'] == prediction.digest(root / 'candidate-predictions.jsonl')
    assert not (root / 'development-publisher-keys.json').exists()
    assert not (root / 'development-summary.json').exists()


def test_isolated_score_preserves_unreviewed_development_identity(tmp_path):
    root, key_path, _ = fixture(tmp_path)
    result = evaluator.score_closed(root, key_path, prediction.digest(key_path))
    assert result['summary']['candidate']['reference_matches'] == 2
    assert not result['receipt']['qualified'] and not result['receipt']['model_inference']
    assert not result['receipt']['labels_independently_reviewed']
    assert result['receipt']['partition'] == 'reference_only'


@pytest.mark.parametrize('filename', ['selected-manifest.json', 'candidate-predictions.jsonl'])
def test_post_closure_manifest_or_prediction_byte_tamper_is_rejected(tmp_path, filename):
    root, key_path, _ = fixture(tmp_path)
    with (root / filename).open('a') as stream:
        stream.write(' ')
    with pytest.raises(ValueError, match='changed after'):
        evaluator.score_closed(root, key_path, prediction.digest(key_path))


@pytest.mark.parametrize('change', ['source', 'duplicate', 'variant', 'question'])
def test_even_rehashed_stream_cannot_change_case_source_or_identity(tmp_path, change):
    root, key_path, _ = fixture(tmp_path)
    path = root / 'candidate-predictions.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if change == 'source':
        rows[0]['source_sha256'] = 'c' * 64
    elif change == 'duplicate':
        rows[1]['case_id'] = rows[0]['case_id']
    elif change == 'variant':
        rows[0]['variant'] = 'baseline'
    else:
        rows[0]['question'] = 'A different synthetic question'
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    export = json.loads(key_path.read_text())
    prediction.close_predictions(root)
    bind_export(root, key_path, export)
    with pytest.raises(ValueError, match='source|variant|IDs|question'):
        evaluator.score_closed(root, key_path, prediction.digest(key_path))


@pytest.mark.parametrize('field,value', [('drawing_id', 'other.pdf'), ('question', 'other question'),
                                         ('source_sha256', 'c' * 64), ('case_id', 'unselected')])
def test_reference_key_join_requires_exact_path_question_source_and_selected_id(tmp_path, field, value):
    root, key_path, _ = fixture(tmp_path)
    export = json.loads(key_path.read_text())
    export['cases'][0][field] = value
    prediction.dump(key_path, export)
    with pytest.raises(ValueError, match='identity|unselected'):
        evaluator.score_closed(root, key_path, prediction.digest(key_path))


@pytest.mark.parametrize('field,value', [('partition', 'final'), ('original_reference_sha256', 'f' * 64),
                                         ('predictions_closed_sha256', 'f' * 64)])
def test_final_unpinned_or_unbound_reference_export_is_rejected(tmp_path, field, value):
    root, key_path, _ = fixture(tmp_path)
    export = json.loads(key_path.read_text())
    export[field] = value
    prediction.dump(key_path, export)
    with pytest.raises(ValueError, match='REFERENCE|bound'):
        evaluator.score_closed(root, key_path, prediction.digest(key_path))


def test_unknown_reference_keys_remain_in_total_denominator(tmp_path):
    root, key_path, _ = fixture(tmp_path)
    export = json.loads(key_path.read_text())
    export['cases'] = export['cases'][:1]
    prediction.dump(key_path, export)
    result = evaluator.score_closed(root, key_path, prediction.digest(key_path))
    candidate = result['summary']['candidate']
    assert candidate['questions'] == 2 and candidate['graded_questions'] == 1
    assert candidate['reference_matches'] == 1 and candidate['unavailable_numeric_keys'] == 1
    assert result['receipt']['unavailable_numeric_key_ids'] == ['1']


def test_key_input_must_match_the_separately_approved_export_hash(tmp_path):
    root, key_path, _ = fixture(tmp_path)
    with pytest.raises(ValueError, match='hash mismatch'):
        evaluator.score_closed(root, key_path, 'f' * 64)


def test_count_area_grading_is_identical_to_original_frozen_protocol():
    cases = [{'id': str(index)} for index in range(6)]
    rows = [
        {'case_id': '0', 'status': 'completed', 'answer': {'status': 'answered', 'answer': 2, 'unit': 'count'}},
        {'case_id': '1', 'status': 'completed', 'answer': {'status': 'answered', 'answer': 10.19, 'unit': 'm2'}},
        {'case_id': '2', 'status': 'completed', 'answer': {'status': 'answered', 'answer': 10.21, 'unit': 'm2'}},
        {'case_id': '3', 'status': 'completed', 'answer': {'status': 'answered', 'answer': 10, 'unit': 'ft2'}},
        {'case_id': '4', 'status': 'failed', 'answer': None},
        {'case_id': '5', 'status': 'completed', 'answer': {'status': 'abstain', 'answer': 7, 'unit': 'count'}},
    ]
    gold = {'0': {'expected': 2, 'type': 'count'},
            '1': {'expected': 10, 'type': 'area', 'unit': 'm2'},
            '2': {'expected': 10, 'type': 'area', 'unit': 'm2'},
            '3': {'expected': 10, 'type': 'area', 'unit': 'm2'},
            '5': {'expected': 7, 'type': 'count'}}
    assert evaluator.grade(cases, deepcopy(rows), deepcopy(gold)) == prediction.grade(cases, rows, gold)


def test_selection_excludes_explicit_length_and_unknown_measurement_before_inference(tmp_path):
    root, _, cases = fixture(tmp_path)
    pdf = root / 'simulated.pdf'
    pdf.write_bytes(b'Synthetic metadata only, never rendered')
    base = {**cases[0], 'family': 'measurement', 'source_path': pdf.name, 'source_sha256': prediction.digest(pdf)}
    rows = [{**base, 'id': 'area', 'question_type': 'area', 'unit': 'm2'},
            {**base, 'id': 'length', 'question_type': 'length', 'unit': 'm'},
            {**base, 'id': 'unknown', 'question_type': None, 'unit': None}]
    selected, _ = prediction.select_cases({'split': 'development', 'input_track': 'single_file', 'cases': rows}, root)
    assert [case['id'] for case in selected] == ['area']
