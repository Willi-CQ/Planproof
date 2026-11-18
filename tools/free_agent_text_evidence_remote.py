"""Paired full-agent text-ID engineering diagnostic on one consumed owned PNG.

Both conditions receive the same explicitly framed question. This new protocol
does not rewrite the previous raw-question score or establish accuracy.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import signal
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import free_agent_backend_smoke_remote as smoke  # noqa: E402
from tools import free_agent_evaluate as evaluation  # noqa: E402
from tools.free_agent_baseline_remote import remaining, verified_model, verified_runtime  # noqa: E402
from tools.free_agent_gpu import gpu_snapshot, mounted, start_server, stop_server  # noqa: E402
from tools.free_agent_prebuilt import copy_runtime_tree  # noqa: E402
from tools.free_agent_remote import ROOT, POLICY, command, digest, dump, prepare_font, python311, remote_guard  # noqa: E402

PROTOCOL = 'planproof-explicit-frame-text-evidence-pair-v1'
CONDITIONS = ('feature_off', 'feature_on')
FEATURE_ENV = 'PLANPROOF_OPEN_TEXT_EVIDENCE'
WALL_CAP = 810
HARD_CAP = 900
WORKER_CAP = 550
SETUP_CAP = 240


def clarify_case(original):
    """Declare the generator's documented normalized frame, never infer by range."""
    match = re.fullmatch(r'Read the room number in region (\[[^\[\]]+\])\.', original['question'])
    if match is None:
        raise ValueError('Consumed source-only question differs from this declared protocol')
    # This explicit V1->new-protocol wording change is recorded, not hidden in
    # the old question or inferred from a model answer/citation.
    return {**original, 'question': 'Read the room number in region ' + match[1] + ' (normalized 0..1000).'}


def select_pair(data, out):
    original, manifest, projection = smoke.load_case(data)
    case = clarify_case(original)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    selected = out / 'selected-manifest.json'
    value = {'schema': PROTOCOL, 'cases': [case], 'original_case': original,
             'conditions': list(CONDITIONS), 'manifest_sha256': smoke.MANIFEST_SHA256,
             'projection_sha256': digest(projection), 'frame_contract': 'normalized original page coordinates0..1000',
             'same_question_source_unit_both_conditions': True, 'consumed_engineering_case': True,
             'old_raw_question_scores_unchanged': True, 'fresh_accuracy_claim': False, 'qualified': False}
    if selected.exists():
        if json.loads(selected.read_text()) != value:
            raise ValueError('Paired source selection changed')
    else:
        dump(selected, value)
    return original, case, manifest, selected


@contextmanager
def condition_environment(condition):
    if condition not in CONDITIONS:
        raise ValueError('Unknown text-evidence condition')
    previous = os.environ.get(FEATURE_ENV)
    os.environ[FEATURE_ENV] = 'true' if condition == 'feature_on' else 'false'
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(FEATURE_ENV, None)
        else:
            os.environ[FEATURE_ENV] = previous


def close_pair(out, case, records):
    """Retain two terminal slots, even if cancelled before either model case."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    by_condition = {row['condition']: row for row in records}
    if len(by_condition) != len(records) or set(by_condition) - set(CONDITIONS):
        raise ValueError('Duplicate or unknown paired condition')
    rows = [by_condition.get(condition) or {
        'condition': condition, 'id': case['id'], 'source_sha256': case['source_sha256'],
        'status': 'not_run_interrupted', 'case_attempted': False, 'hosted_calls': 0,
    } for condition in CONDITIONS]
    if any(row.get('id') != case['id'] or row.get('source_sha256') != case['source_sha256'] for row in rows):
        raise ValueError('A paired prediction refers to another source')
    prediction = out / 'predictions.jsonl'
    closure = out / 'predictions-closed.json'
    if closure.exists():
        receipt = json.loads(closure.read_text())
        if (receipt['predictions_sha256'] != digest(prediction)
                or receipt['selection_sha256'] != digest(out / 'selected-manifest.json')):
            raise ValueError('Paired prediction bytes changed after closure')
        return receipt
    with prediction.open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    receipt = {'schema': PROTOCOL + '-closed', 'closed_at': evaluation.utc(), 'conditions': list(CONDITIONS),
               'case_count': 1, 'attempt_slots': 2, 'case_attempts': sum(row.get('case_attempted') is True for row in rows),
               'predictions_sha256': digest(prediction), 'selection_sha256': digest(out / 'selected-manifest.json'),
               'oracle_opened': False, 'qualified': False}
    dump(closure, receipt)
    return receipt


def issued_text_observations(value):
    """Bounded traversal of returned tool records, never prompt/oracle extraction."""
    found = {}
    stack = [value]
    visited = 0
    while stack and visited < 20000:
        item = stack.pop()
        visited += 1
        if isinstance(item, dict):
            if isinstance(item.get('text_evidence_id'), str) and isinstance(item.get('text'), str):
                found[item['text_evidence_id']] = item['text']
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return found


def score_pair(data, manifest, out, original, case):
    """Open the existing owned key only after BOTH unchanged predictions close."""
    out = Path(out)
    closure = json.loads((out / 'predictions-closed.json').read_text())
    selection = json.loads((out / 'selected-manifest.json').read_text())
    if (closure.get('oracle_opened') is not False or closure.get('attempt_slots') != 2
            or closure.get('predictions_sha256') != digest(out / 'predictions.jsonl')
            or closure.get('selection_sha256') != digest(out / 'selected-manifest.json')
            or selection.get('cases') != [case] or selection.get('original_case') != original):
        raise ValueError('Both source-bound predictions must close before oracle access')
    rows = [json.loads(line) for line in (out / 'predictions.jsonl').read_text().splitlines()]
    if [row['condition'] for row in rows] != list(CONDITIONS):
        raise ValueError('Every paired condition must remain in order')
    path = evaluation.source_path(data, manifest['evaluation_paths'][evaluation.SPLIT])
    if digest(path) != manifest['files'].get(manifest['evaluation_paths'][evaluation.SPLIT]):
        raise ValueError('Frozen owned oracle changed')
    keys = [json.loads(line) for line in path.read_text().splitlines() if json.loads(line).get('id') == original['id']]
    if (len(keys) != 1 or keys[0].get('source_sha256') != original['source_sha256']
            or keys[0].get('question') != original['question']):
        raise ValueError('Original owned oracle source/question identity changed')
    expected = keys[0]['expected']
    if expected.get('abstain') is not False or expected.get('unit') != 'text' or not isinstance(expected.get('value'), str):
        raise ValueError('Owned reference is not an original string transcription')
    grades = []
    for row in rows:
        result = row.get('result') or {}
        answer = result.get('answer') or {}
        identity = answer.get('text_evidence_id')
        issued = issued_text_observations(result.get('tool_trace', []))
        grades.append({'condition': row['condition'], 'status': row['status'],
            'case_attempted': row.get('case_attempted') is True, 'stop_reason': result.get('stop_reason'),
            'original_answer_type': type(answer.get('answer')).__name__,
            'strict_string_value_match': row['status'] == 'completed' and result.get('stop_reason') == 'answered'
                and answer.get('status') == 'answered' and answer.get('unit') == 'text'
                and isinstance(answer.get('answer'), str) and answer['answer'] == expected['value'],
            'selected_registered_literal': isinstance(identity, str) and identity in issued and issued[identity] == answer.get('answer'),
            'text_evidence_id': identity, 'citations_present': bool(answer.get('citations')),
            'hosted_calls': result.get('hosted_calls', row.get('hosted_calls'))})
    return {'schema': PROTOCOL + '-diagnostic', 'grades': grades, 'attempt_slots': 2,
            'predictions_closed_before_oracle': True, 'closure_sha256': digest(out / 'predictions-closed.json'),
            'oracle_sha256': digest(path), 'fresh_accuracy_claim': False, 'qualified': False,
            'limitation': 'One consumed synthetic engineering case, new explicit-frame protocol, fixed off-then-on order; not an accuracy estimate or a rewrite of old scores.'}


def worker(data, out, worker_seconds=WORKER_CAP):
    remote_guard()
    evaluation.imports()
    original, case, manifest, chosen = select_pair(data, out)
    out = Path(out)
    if (out / 'worker-receipt.json').exists() or (out / 'predictions.jsonl').exists():
        raise ValueError('Paired diagnostic cannot overwrite attempts')
    if not 1 <= worker_seconds <= WORKER_CAP:
        raise ValueError('Invalid paired shared-worker budget')
    os.environ.update(PLANPROOF_AGENT_PROFILE='open-agent', PLANPROOF_SCENE_OFFLINE='true',
        PLANPROOF_OPEN_MODEL=smoke.FAMILY, PLANPROOF_OPEN_MAX_TOKENS='1024', PLANPROOF_OPEN_ENABLE_THINKING='false')
    deadline = time.monotonic() + worker_seconds
    previous = signal.signal(signal.SIGALRM, evaluation.cancelled)
    signal.alarm(max(1, int(worker_seconds)))
    records = []
    receipt = {'schema': PROTOCOL + '-worker', 'status': 'running', 'conditions': list(CONDITIONS),
        'training_performed': False, 'oracle_opened': False, 'case_attempts': 0, 'fresh_accuracy_claim': False,
        'qualified': False, 'case_id': case['id'], 'question': case['question'],
        'policy': {'host_seconds': 120, 'provider_attempt_seconds': 35, 'case_process_seconds': 150,
            'max_output_tokens': 1024, 'context_tokens': 16384, 'enable_thinking': False,
            'neutral_warmup_seconds': 110, 'native_wire_total_seconds': 110}}
    try:
        smoke.require_time(deadline, smoke.WARMUP_SECONDS, 'neutral warmup')
        receipt['language_warmup'] = smoke.language_warmup(out)
        smoke.require_time(deadline, evaluation.SMOKE_TOTAL_SECONDS, 'native wire gate')
        wire = evaluation.mixed_image_tool_smoke(smoke.FAMILY, out)
        receipt['native_wire_status'] = wire['status']
        if wire['status'] != 'passed':
            receipt['status'] = 'adapter_gate_failed'
        else:
            for condition in CONDITIONS:
                smoke.require_time(deadline, evaluation.CASE_TIMEOUT, 'full isolated case process')
                receipt['case_attempts'] += 1
                dump(out / condition / 'case-started.json', {'condition': condition, 'id': case['id'],
                     'source_sha256': case['source_sha256'], 'case_attempted': True})
                try:
                    with condition_environment(condition):
                        prediction = evaluation.run_attempt(case, SimpleNamespace(data_root=data, serveralias=smoke.FAMILY),
                                                            chosen, out / condition)
                    prediction = {**prediction, 'condition': condition, 'case_attempted': True}
                    if prediction.get('status') == 'completed':
                        result = prediction.get('result') or {}
                        if (result.get('hosted_calls') != 0
                                or result.get('text_evidence_finalization_enabled') is not (condition == 'feature_on')):
                            prediction.update(status='failed', error_type='CandidatePolicyMismatch')
                    records.append(prediction)
                except Exception as exc:
                    records.append({'condition': condition, 'id': case['id'], 'source_sha256': case['source_sha256'],
                        'status': 'failed', 'case_attempted': True, 'error_type': type(exc).__name__, 'hosted_calls': 0})
                except BaseException:
                    records.append({'condition': condition, 'id': case['id'], 'source_sha256': case['source_sha256'],
                        'status': 'interrupted', 'case_attempted': True, 'hosted_calls': 0})
                    raise
            receipt['prediction_closure'] = close_pair(out, case, records)
            diagnostic = score_pair(data, manifest, out, original, case)
            dump(out / 'strict-paired-text-diagnostic.json', diagnostic)
            receipt.update(status='diagnostic_completed', oracle_opened=True,
                           strict_matches=sum(row['strict_string_value_match'] for row in diagnostic['grades']))
    except BaseException as exc:
        receipt.update(status='failed', error_type=type(exc).__name__)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
        receipt['prediction_closure'] = close_pair(out, case, records)
        receipt['finished_utc'] = evaluation.utc()
        dump(out / 'worker-receipt.json', receipt)
    return receipt


def run(out):
    remote_guard()
    out = Path(out).resolve()
    if Path('/kaggle/working') not in out.parents:
        raise ValueError('Paired outputs must remain in private Kaggle working storage')
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    deadline = started + WALL_CAP
    receipt = {'schema': PROTOCOL + '-driver', 'status': 'running', 'paid_spend_eur': 0,
        'training_performed': False, 'fresh_accuracy_claim': False, 'qualified': False, 'steps': {},
        'whole_soft_seconds': WALL_CAP, 'hard_job_seconds_required': HARD_CAP,
        'source_sha256': digest(__file__), 'case_id': smoke.CASE_ID, 'family': smoke.FAMILY}
    stop, samples = threading.Event(), []
    def sample():
        while not stop.is_set():
            try:
                samples.append({'seconds': time.monotonic()-started, 'gpus': gpu_snapshot()})
            except Exception as exc:
                samples.append({'error_type': type(exc).__name__})
            stop.wait(2)
    monitor = threading.Thread(target=sample, daemon=True)
    def expired(*unused):
        raise TimeoutError('Paired text-evidence whole allocation expired')
    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(WALL_CAP)
    process = log = None
    case = None
    evaluation_out = out / 'evaluation'
    scratch = tempfile.TemporaryDirectory(prefix='planproof-text-evidence-')
    try:
        hardware = gpu_snapshot()
        if len(hardware) != 2 or any(not re.search(r'\bT4\b', row) for row in hardware):
            raise RuntimeError('The matched two-T4 allocation is required')
        receipt['hardware'] = hardware
        monitor.start()
        pins = json.loads((POLICY / 'runtime-pins.json').read_text())
        cache = mounted('free-agent-results/gguf').parent
        data = mounted('free-agent-results/owned-data')
        preflight = mounted('free-agent-gpu-preflight/llama-runtime/llama-server').parents[1]
        _, case, _, _ = select_pair(data, evaluation_out)
        binary, runtime = verified_runtime(preflight, cache, pins)
        if not runtime.get('runtime_tree'):
            raise RuntimeError('Complete approved prebuilt runtime is required')
        executable = copy_runtime_tree(binary.parent, Path(scratch.name) / 'runtime', runtime['runtime_tree'])
        model_root, model = verified_model(cache, next(item for item in pins['models'] if item['family'] == smoke.FAMILY))
        receipt.update(runtime=runtime, model=model, runtime_pins_sha256=digest(POLICY / 'runtime-pins.json'))
        python = python311(out)
        setup_deadline = min(deadline, started + SETUP_CAP)
        receipt['steps']['ensurepip'] = command([python, '-m', 'ensurepip'], out / 'ensurepip.log', timeout=remaining(setup_deadline, 60))
        receipt['steps']['dependencies'] = command([python, '-m', 'pip', 'install', '-r', 'backend/requirements-scene.txt', '-e', 'feedback'],
            out / 'dependencies.log', timeout=remaining(setup_deadline, 180))
        receipt['font'] = prepare_font(out)
        process, log, receipt['server'] = start_server(executable, model_root, smoke.FAMILY, out, context=16384)
        driver = out / 'driver-receipt.json'
        dump(driver, receipt)
        worker_seconds = remaining(deadline, WORKER_CAP)
        env = {**os.environ, 'PYTHONPATH': os.pathsep.join((str(ROOT),str(ROOT/'backend'),str(ROOT/'feedback/src'))),
            'PLANPROOF_AGENT_PROFILE': 'open-agent', 'PLANPROOF_SCENE_OFFLINE': 'true',
            'PLANPROOF_OPEN_BASE_URL': 'http://127.0.0.1:8080/v1', 'PLANPROOF_OPEN_MODEL': smoke.FAMILY,
            'PLANPROOF_OPEN_MODEL_FAMILY': smoke.FAMILY, 'PLANPROOF_OPEN_MAX_TOKENS': '1024',
            'PLANPROOF_OPEN_ENABLE_THINKING': 'false', 'PLANPROOF_OPEN_DRIVER_RECEIPT': str(driver),
            'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'}
        receipt['steps']['worker'] = command([python, ROOT/'tools/free_agent_text_evidence_remote.py', '--worker',
            '--data-root', data, '--out', evaluation_out, '--worker-seconds', str(worker_seconds)],
            out/'worker.log', env=env, timeout=worker_seconds)
        recorded = json.loads((evaluation_out/'worker-receipt.json').read_text())
        receipt.update(status=recorded['status'], worker_receipt_sha256=digest(evaluation_out/'worker-receipt.json'))
    except BaseException as exc:
        receipt.update(status='failed', error_type=type(exc).__name__)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
        if process is not None:
            try:
                stop_server(process, log)
            except Exception as exc:
                receipt['cleanup_error_type'] = type(exc).__name__
        stop.set()
        if monitor.is_alive():
            monitor.join(timeout=4)
        if case is not None:
            try:
                rows = []
                prediction = evaluation_out/'predictions.jsonl'
                if prediction.exists():
                    rows = [json.loads(line) for line in prediction.read_text().splitlines()]
                else:
                    for condition in CONDITIONS:
                        child = evaluation_out/condition/'attempts'/(case['id']+'.json')
                        if child.exists():
                            rows.append({**json.loads(child.read_text()), 'condition': condition, 'case_attempted': True})
                        elif (evaluation_out/condition/'case-started.json').exists():
                            rows.append({'condition': condition, 'id': case['id'], 'source_sha256': case['source_sha256'],
                                         'status': 'interrupted', 'case_attempted': True, 'hosted_calls': 0})
                receipt['prediction_closure'] = close_pair(evaluation_out, case, rows)
            except Exception as exc:
                receipt['prediction_recovery_error_type'] = type(exc).__name__
        try:
            scratch.cleanup()
        except OSError as exc:
            receipt['runtime_scratch_cleanup_error_type'] = type(exc).__name__
        receipt.update(elapsed_wall_seconds=time.monotonic()-started,
                       observed_allocated_device_seconds=(time.monotonic()-started)*2)
        receipt['within_1800_device_second_cap'] = receipt['observed_allocated_device_seconds'] <= HARD_CAP*2
        dump(out/'gpu-memory-samples.json', samples)
        dump(out/'receipt.json', receipt)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--worker-seconds', type=float, default=WORKER_CAP)
    args = parser.parse_args()
    if args.worker:
        if args.data_root is None:
            parser.error('Internal worker requires --data-root')
        signal.signal(signal.SIGTERM, evaluation.cancelled)
        result = worker(args.data_root, args.out, args.worker_seconds)
    else:
        result = run(args.out)
    if result['status'] != 'diagnostic_completed':
        raise SystemExit(1)
