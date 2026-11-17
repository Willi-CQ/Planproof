"""Isolated remote grading of CLOSED development predictions and REFERENCE keys.

This stdlib-only evaluator imports no candidate/app/model code and performs no
inference, source downloads or training. It never reads FINAL/combined questions.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import traceback


REFERENCE_SHA256 = '69ab6fda09565620ef198fd986ab00b45b5f30058c348a6c806319dc6063eb23'


def guard():
    if not Path('/kaggle/working').is_dir() or not Path('/kaggle/input').is_dir():
        raise RuntimeError('Private remote evaluator required; no laptop scoring fallback')


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def load(path, maximum=4 * 1024 * 1024):
    if Path(path).stat().st_size > maximum:
        raise ValueError('Evaluator metadata exceeds bounded input size')
    return json.loads(Path(path).read_text(encoding='utf-8'))


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def numeric(value):
    if type(value) in (int, float):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, str) and re.fullmatch(r'[+-]?\d+(?:\.\d+)?', value.strip()):
        return float(value)
    return None


def grade(cases, rows, gold):
    """Same frozen count/area protocol as qualification_development.grade.

    Kept pure here so evaluator workers never import candidate orchestration.
    Remote parity regressions bind the two implementations.
    """
    counts = Counter({key: 0 for key in ('runtime_failures', 'returned_answers', 'unavailable_numeric_keys',
                                       'graded_questions', 'numeric_answers', 'reference_matches', 'wrong_numeric', 'unresolved_or_wrong_type')})
    counts['questions'] = len(cases)
    for row in rows:
        counts['runtime_failures'] += row['status'] != 'completed'
        answer = row.get('answer') or {}
        answered = answer.get('status') == 'answered' and answer.get('answer') is not None
        counts['returned_answers'] += answered
        key = gold.get(row['case_id'])
        expected = numeric(key.get('expected')) if key else None
        if key is None or expected is None or key.get('type') not in ('count', 'area'):
            counts['unavailable_numeric_keys'] += 1
            continue
        counts['graded_questions'] += 1
        value = answer.get('answer')
        returned = type(value) in (int, float) and math.isfinite(value) and answered
        counts['numeric_answers'] += returned
        tolerance = 0 if key['type'] == 'count' else abs(expected) * .02
        expected_unit = 'count' if key['type'] == 'count' else str(key.get('unit') or 'm2').replace('²', '2')
        actual_unit = str(answer.get('unit') or '').replace('²', '2')
        if actual_unit in ('items', 'doors', 'windows'):
            actual_unit = 'count'
        match = returned and actual_unit == expected_unit and abs(value - expected) <= max(tolerance, 1e-9 if tolerance else 0)
        counts['reference_matches'] += match
        counts['wrong_numeric'] += returned and not match
        counts['unresolved_or_wrong_type'] += not returned
    return {**dict(counts), 'qualified': False, 'labels_independently_reviewed': False,
            'limits': 'Publisher development reference agreement only; no final/validation data or qualification claim'}


def normalized_unit(value):
    unit = str(value or '').replace('²', '2')
    return 'count' if unit in ('items', 'doors', 'windows') else unit


def input_track(case):
    suffix = Path(case.get('source_path') or case.get('drawing_id') or '').suffix.lower()
    return 'single_pdf' if suffix == '.pdf' else 'raster_image' if suffix in ('.png', '.jpg', '.jpeg') else 'other_input'


def case_diagnostic(case, row, gold):
    """Describe recorded outcomes, not an inferred root cause or visual truth."""
    key = gold.get(case['id'])
    single = grade([case], [row], {case['id']: key} if key is not None else {})
    answer = row.get('answer') or {}
    value = answer.get('answer')
    answered = answer.get('status') == 'answered' and value is not None
    returned_numeric = answered and type(value) in (int, float) and math.isfinite(value)
    if key is None:
        reason = 'reference_key_unavailable'
    elif numeric(key.get('expected')) is None:
        reason = 'reference_value_not_numeric'
    elif key.get('type') not in ('count', 'area'):
        reason = 'reference_type_not_graded'
    elif single['reference_matches']:
        reason = 'reference_match'
    elif row['status'] != 'completed':
        reason = 'recorded_runtime_failure'
    elif not returned_numeric:
        reason = 'no_returned_numeric_answer'
    else:
        expected_unit = 'count' if key['type'] == 'count' else str(key.get('unit') or 'm2').replace('²', '2')
        reason = 'returned_unit_mismatch' if normalized_unit(answer.get('unit')) != expected_unit else 'numeric_reference_mismatch'
    computation = row.get('computation') or {}
    plan = computation.get('plan') or {}
    queries = plan.get('queries') or {}
    targets, scopes = [], []
    for query in queries.values():
        for selection in (query.get('selection'), query.get('other')):
            if not selection:
                continue
            if selection.get('category') is not None:
                targets.append(selection['category'])
            if selection.get('within') is not None:
                scopes.append(selection['within'])
            scopes.extend(selection.get('exclude_within') or [])
    proof = row.get('scene_proof') or {}
    scene = row.get('scene') or {}
    warnings = proof.get('warnings', scene.get('warnings', []))
    return {'runtime_status': row['status'], 'runtime_error_type': row.get('error_type'),
            'returned_answer': answered, 'returned_numeric': returned_numeric,
            'graded': bool(single['graded_questions']), 'graded_numeric_answer': bool(single['numeric_answers']),
            'reference_match': bool(single['reference_matches']) if single['graded_questions'] else None,
            'wrong_numeric': bool(single['wrong_numeric']) if single['graded_questions'] else None,
            'grading_reason': reason, 'answer': value, 'answer_status': answer.get('status'), 'unit': answer.get('unit'),
            'selected_targets': list(dict.fromkeys(targets)), 'recorded_scope_ids': list(dict.fromkeys(scopes)),
            'recorded_plan': plan or None, 'recorded_stop_reason': row.get('stop_reason'),
            'recorded_uncertainties': answer.get('uncertainties', []), 'compiler_origin': row.get('compiler_origin'),
            'local_compiler_calls': row.get('local_compiler_calls'), 'seconds': row.get('seconds'),
            'ingestion_seconds': scene.get('ingestion_seconds'), 'scene_warnings': warnings,
            'scene_warnings_source': 'scene_proof' if 'warnings' in proof else 'scene_summary' if 'warnings' in scene else 'not_recorded'}


def diagnostics(cases, predictions, gold, evaluated_revision=None, current_revision=None):
    by_variant = {variant: {row['case_id']: row for row in rows} for variant, rows in predictions.items()}
    records = []
    paired = Counter({key: 0 for key in ('both_correct', 'baseline_only', 'candidate_only', 'neither', 'unknown')})
    for case in cases:
        outcomes = {variant: case_diagnostic(case, rows[case['id']], gold) for variant, rows in by_variant.items()}
        baseline, candidate = outcomes['baseline']['reference_match'], outcomes['candidate']['reference_match']
        pair = 'unknown' if baseline is None or candidate is None else 'both_correct' if baseline and candidate else 'baseline_only' if baseline else 'candidate_only' if candidate else 'neither'
        paired[pair] += 1
        records.append({'case_id': case['id'], 'drawing_id': case['drawing_id'], 'source_sha256': case['source_sha256'],
                        'question': case['question'], 'input_track': input_track(case), 'family': case.get('family') or 'unknown',
                        'language': case.get('language') or 'unknown', 'reference': gold.get(case['id']),
                        'paired_outcome': pair, **outcomes})
    slices = {}
    for name, categorizer in [('input_track', input_track), ('family', lambda case: case.get('family') or 'unknown'),
                              ('language', lambda case: case.get('language') or 'unknown')]:
        groups = {}
        for case in cases:
            groups.setdefault(categorizer(case), []).append(case)
        slices[name] = {}
        for label, selected in sorted(groups.items()):
            slices[name][label] = {'questions': len(selected), **{
                variant: grade(selected, [rows[case['id']] for case in selected], gold)
                for variant, rows in by_variant.items()}}
    limits = ('Exploratory publisher-reference diagnostics of already frozen predictions only. '
              'Recorded metadata does not establish failure causes or visual correctness. '
              'Later native/text or other code changes are not evaluated by these predictions; '
              'this is not qualification or a score for the current checkout.')
    context = {'evaluated_source_revision': evaluated_revision, 'current_source_revision': current_revision,
               'qualified': False, 'labels_independently_reviewed': False, 'limits': limits}
    return {'cases': {'schema': 'planproof-development-case-diagnostics-v1', 'questions': len(cases),
                      'comparison_context': context, 'cases': records}, 'slices': slices,
            'paired': {'questions': len(cases), 'graded_pairs': len(cases) - paired['unknown'], **dict(paired),
                       'qualified': False, 'limits': 'All admitted questions retained; missing/ungraded keys stay unknown.'},
            'comparison_context': context}


def score_closed(closed_root, key_path, expected_key_sha256, evaluated_revision=None, current_revision=None):
    guard()
    if not isinstance(expected_key_sha256, str) or not re.fullmatch(r'[a-f0-9]{64}', expected_key_sha256):
        raise ValueError('Exact separately approved REFERENCE key export SHA256 is required')
    key_path = Path(key_path)
    if digest(key_path) != expected_key_sha256:
        raise ValueError('Isolated REFERENCE key input hash mismatch')
    root = Path(closed_root)
    closure_path = root / 'predictions-closed.json'
    closure = load(closure_path)
    manifest_path = root / 'selected-manifest.json'
    if closure.get('schema') != 'planproof-development-predictions-closed-v1' or closure.get('split') != 'development':
        raise ValueError('Expected a closed development prediction receipt')
    if closure.get('publisher_keys_opened') is not False or closure.get('final_manifest_opened') is not False:
        raise ValueError('Candidate prediction job must not have opened publisher keys or final data')
    if closure.get('selected_manifest_sha256') != digest(manifest_path):
        raise ValueError('Selected manifest changed after prediction closure')
    manifest = load(manifest_path)
    if manifest.get('split') != 'development' or manifest.get('input_track') != 'single_file' or manifest.get('keys_in_candidate_context') is not False:
        raise ValueError('Only key-free single-file development selections are eligible')
    cases = manifest.get('cases', [])
    if not isinstance(cases, list) or not 1 <= len(cases) <= 40 or closure.get('case_count') != len(cases):
        raise ValueError('Closed selection must contain one to forty cases')
    if any('answer' in case or 'expected' in case for case in cases):
        raise ValueError('Answer fields entered the candidate selection')
    by_id = {case['id']: case for case in cases}
    if len(by_id) != len(cases):
        raise ValueError('Duplicate selected case identities')
    prediction_hashes = closure.get('prediction_sha256')
    if not isinstance(prediction_hashes, dict) or set(prediction_hashes) != {'baseline', 'candidate'}:
        raise ValueError('Both exact baseline and candidate streams must be closed')
    predictions = {}
    for variant, expected in prediction_hashes.items():
        path = root / (variant + '-predictions.jsonl')
        if digest(path) != expected:
            raise ValueError('Prediction stream changed after closure: ' + variant)
        if path.stat().st_size > 256 * 1024 * 1024:
            raise ValueError('Prediction evidence stream exceeds evaluator budget')
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        if len(rows) != len(cases) or len({row['case_id'] for row in rows}) != len(cases) or {row['case_id'] for row in rows} != set(by_id):
            raise ValueError('Prediction IDs do not exactly match admitted case IDs')
        for row in rows:
            case = by_id[row['case_id']]
            if row.get('source_sha256') != case['source_sha256'] or row.get('variant') != variant:
                raise ValueError('Prediction belongs to another source or variant')
            if row.get('question') is not None and row['question'] != case['question']:
                raise ValueError('Prediction belongs to a different question')
            if row.get('status') not in ('completed', 'failed') or row.get('hosted_calls') != 0:
                raise ValueError('Nonterminal or hosted prediction entered the free development evaluator')
        predictions[variant] = rows
    export = load(key_path)
    if export.get('schema') != 'planproof-selected-reference-keys-v1' or export.get('partition') != 'reference_only':
        raise ValueError('Only an isolated selected REFERENCE key export is eligible')
    if export.get('original_reference_sha256') != REFERENCE_SHA256:
        raise ValueError('Unrecognized original REFERENCE question source')
    if export.get('labels_independently_reviewed') is not False or export.get('use_policy') != 'evaluation_reference_only_no_training_or_tuning':
        raise ValueError('Publisher key provenance must remain unreviewed development evaluation only')
    if (export.get('selected_manifest_sha256') != digest(manifest_path)
            or export.get('prediction_sha256') != prediction_hashes
            or export.get('predictions_closed_sha256') != digest(closure_path)):
        raise ValueError('REFERENCE keys are not bound to the exact closed prediction run')
    records = export.get('cases')
    if not isinstance(records, list) or len(records) > len(cases):
        raise ValueError('REFERENCE export must contain selected cases only')
    gold = {}
    for key in records:
        identifier = key['case_id']
        if identifier in gold or identifier not in by_id:
            raise ValueError('Duplicate or unselected REFERENCE key identity')
        case = by_id[identifier]
        if any(key.get(field) != case[field] for field in ('drawing_id', 'question', 'source_sha256')):
            raise ValueError('REFERENCE key path/question/source identity mismatch')
        declared = case.get('question_type', case.get('type'))
        if declared is not None and key.get('type') != declared:
            raise ValueError('REFERENCE type differs from the pre-inference question metadata')
        if case.get('unit') is not None and key.get('unit') is not None and normalized_unit(case['unit']) != normalized_unit(key['unit']):
            raise ValueError('REFERENCE unit differs from the pre-inference question metadata')
        gold[identifier] = {'expected': key.get('expected'), 'type': key.get('type'), 'unit': key.get('unit')}
    summary = {variant: grade(cases, rows, gold) for variant, rows in predictions.items()}
    summary['timing_limit'] = 'Original run order/hardware/cache caveats remain; this separate grading job performs no inference or latency comparison.'
    details = diagnostics(cases, predictions, gold, evaluated_revision, current_revision)
    summary.update(slices=details['slices'], paired=details['paired'], comparison_context=details['comparison_context'])
    unavailable = [case['id'] for case in cases if case['id'] not in gold or numeric(gold[case['id']].get('expected')) is None or gold[case['id']].get('type') not in ('count', 'area')]
    receipt = {'schema': 'planproof-isolated-development-reference-score-v1', 'status': 'completed_development_only',
               'qualified': False, 'training': False, 'model_inference': False, 'hosted_calls': 0, 'new_paid_eur': 0,
               'partition': 'reference_only', 'final_manifest_opened': False, 'labels_independently_reviewed': False,
               'key_export_sha256': expected_key_sha256, 'original_reference_sha256': REFERENCE_SHA256,
               'selected_manifest_sha256': digest(manifest_path), 'predictions_closed_sha256': digest(closure_path),
               'prediction_sha256': prediction_hashes, 'questions': len(cases), 'available_key_records': len(gold),
               'unavailable_numeric_key_ids': unavailable, 'grading_protocol': 'publisher-count-exact-area-2percent-v1'}
    receipt['comparison_context'] = details['comparison_context']
    return {'summary': summary, 'receipt': receipt, 'cases': details['cases']}


def mounted(relative, kind):
    root = Path('/kaggle/input')
    return [*root.glob(f'{kind}/*/*/{relative}'), *root.glob(f'*/{relative}')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--closed-root')
    parser.add_argument('--keys')
    parser.add_argument('--key-sha256', default=os.getenv('QUALIFICATION_REFERENCE_KEYS_SHA256'))
    parser.add_argument('--evaluated-source-revision', default=os.getenv('QUALIFICATION_EVALUATED_SOURCE_REVISION'))
    parser.add_argument('--current-source-revision', default=os.getenv('QUALIFICATION_CURRENT_SOURCE_REVISION'))
    args = parser.parse_args()
    guard()
    out = Path('/kaggle/working/development-score-results')
    out.mkdir(exist_ok=False)
    try:
        roots = [Path(args.closed_root)] if args.closed_root else [path.parent for path in mounted('development-results/predictions-closed.json', 'notebooks')]
        keys = [Path(args.keys)] if args.keys else mounted('selected-reference-keys.json', 'datasets')
        if len(roots) != 1 or len(keys) != 1:
            raise ValueError('Attach exactly one closed prediction output and one isolated selected REFERENCE key export')
        result = score_closed(roots[0], keys[0], args.key_sha256, args.evaluated_source_revision, args.current_source_revision)
        receipt = result['receipt']
        dump(out / 'development-summary.json', result['summary'])
        dump(out / 'development-cases.json', result['cases'])
    except Exception as exc:
        receipt = {'schema': 'planproof-isolated-development-reference-score-v1', 'status': 'failed',
                   'qualified': False, 'model_inference': False, 'training': False, 'hosted_calls': 0,
                   'error_type': type(exc).__name__, 'error': str(exc)[:300]}
        (out / 'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
    receipt['finished_at'] = datetime.now(timezone.utc).isoformat()
    dump(out / 'receipt.json', receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
