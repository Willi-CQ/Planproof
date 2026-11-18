"""One private two-T4 allocation, two serial admitted training attempts.

Models/data/wheels and CPU loss-mask admissions must already be staged. This
wrapper downloads no model and retries no task. All elapsed allocation time,
including failed setup/stages, is reported; failed reservations are retained.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time

from tools import free_agent_environment as environment
from tools.free_agent_admit_remote import verify_wheelhouse
from tools.free_agent_gpu import gpu_snapshot, mounted
from tools.free_agent_remote import ROOT, command, digest, dump, python311, remote_guard as guard

TASKS = ('router', 'vision')
SETUP_SECONDS = 300
CHILD_SECONDS = 1620
SOFT_SECONDS = 3420
HARD_SECONDS = 3600
QUOTA_AGE_SECONDS = 3600
STAGE_MIN_SECONDS = 180
FINALIZE_SECONDS = 30
PROFILE_ENV = 'PLANPROOF_TRAIN_EXECUTION_PROFILE'
PRIOR_LEDGER_SHA256 = '59a6eda4d93ddc0e2f02c8a013b85fb576fe05a5560ca59f13eb43aaefd110a0'
RETRY30_PRIOR_LEDGER_SHA256 = '0d13a77346af3d856c1f5362de7ffcbebf6b35e6666a2558aa4035f475edc34e'
RETRY30_AUTHORIZATION = 'explicit_owner_retry30_after_four_failed_attempts'
RETRY30_CLOSED_ACTUAL_MIN = 10656
SCHEMAFULL_PRIOR_LEDGER_SHA256 = 'dc72c4cb4d4f1eb48f78ee074e24bfc97bea0038047814b1cf47da8a94a97bb4'


def profile_limits(profile='default'):
    if profile == 'default':
        return {'setup': SETUP_SECONDS, 'child': CHILD_SECONDS, 'soft': SOFT_SECONDS,
                'hard': HARD_SECONDS, 'reservation': 3600, 'training': 7200, 'historical': 0}
    if profile == 'repair40':
        return {'setup': 300, 'child': 1020, 'soft': 2370, 'hard': 2400,
                'reservation': 2400, 'training': 4800, 'historical': 7200}
    if profile == 'retry30':
        return {'setup': 300, 'child': 720, 'soft': 1770, 'hard': 1800,
                'reservation': 1800, 'training': 3600, 'historical': 12000}
    if profile == 'schemafull':
        return {'setup': 240, 'child': 3000, 'soft': 3270, 'hard': 3300,
                'reservation': 6600, 'training': 6600, 'historical': 15600}
    raise ValueError('Unknown training execution profile')


def validate_profile(profile):
    limits = profile_limits(profile)
    if os.environ.get(PROFILE_ENV, 'default') != profile:
        raise ValueError('CLI and environment training execution profiles must match explicitly')
    return limits


def quota_attestation(observed_at, other_seconds, *, now=None, profile='default', other_open_seconds=0):
    limits = profile_limits(profile)
    minimum = RETRY30_CLOSED_ACTUAL_MIN if profile in ('retry30', 'schemafull') else 0
    historical_charge = 0 if profile in ('retry30', 'schemafull') else limits['historical']
    maximum = 43200 if profile == 'schemafull' else 21600
    if type(other_open_seconds) is not int or other_open_seconds < 0 or (profile != 'schemafull' and other_open_seconds):
        raise ValueError('Other open reservations are exclusive to the explicit schemafull accounting phase')
    if type(other_seconds) is not int or not minimum <= other_seconds <= maximum - limits['training'] - historical_charge - other_open_seconds:
        raise ValueError('Prior nontraining accounting must leave historical and new training reservations intact')
    try:
        observed = datetime.fromisoformat(observed_at.replace('Z', '+00:00'))
    except (ValueError, AttributeError) as exc:
        raise ValueError('An explicit UTC quota observation timestamp is required') from exc
    if observed.tzinfo is None:
        raise ValueError('Quota observation must include a timezone')
    current = now or datetime.now(timezone.utc)
    age = (current - observed).total_seconds()
    if not 0 <= age <= QUOTA_AGE_SECONDS:
        raise ValueError('Free quota observation is future-dated or older than one hour')
    return {'free_quota_verified': True, 'quota_observed_at': observed.isoformat(),
            'quota_age_seconds_at_start': age, 'other_development_device_seconds': other_seconds,
            'attestation_source': 'Explicit root CLI observation; no paid capacity or alternate account'}


def private_output(path):
    destination = Path(path).resolve()
    if Path('/kaggle/working').resolve() not in destination.parents:
        raise ValueError('Training orchestration output must remain in private Kaggle working storage')
    destination.mkdir(parents=True, exist_ok=False)
    return destination


def discover_inputs():
    data = mounted('free-agent-results/owned-data')
    wheels = mounted('free-agent-results/training-wheels')
    models = {task: mounted(f'free-agent-models/{task}') for task in TASKS}
    admissions = {task: mounted(f'**/admits/{task}/cpu-admission.json') for task in TASKS}
    return data, wheels, models, admissions


def verify_cpu_proofs(data, wheels, models, admissions, *, profile='default'):
    """Metadata gate before setup or training; child repeats complete binding checks."""
    manifest = json.loads((data / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('schema') != 'planproof-owned-data-v1':
        raise ValueError('Owned data manifest is missing or has another schema')
    model_inputs, proof_inputs = {}, {}
    for task in TASKS:
        proof = json.loads(admissions[task].read_text(encoding='utf-8'))
        model = json.loads((models[task] / 'model-receipt.json').read_text(encoding='utf-8'))
        if (proof.get('schema') != 'planproof-training-cpu-admission-v1' or proof.get('task') != task
                or proof.get('status') != 'admitted_cpu_only' or proof.get('failures')
                or proof.get('all_prompt_padding_image_masks_verified') is not True):
            raise ValueError(f'{task} has no completely passed CPU admission')
        if any(proof.get(key) is not False for key in ('models_loaded', 'gpu_attempt_reserved', 'cuda_initialized')):
            raise ValueError('CPU receipt crossed the no-model/no-GPU admission boundary')
        admission = proof.get('data_admission', {})
        count = admission.get('train_examples')
        if type(count) is not int or count <= 0 or proof.get('examples_scanned') != count:
            raise ValueError('CPU admission did not inspect every admitted example')
        if admission.get('manifest_sha256') != digest(data / 'manifest.json'):
            raise ValueError('CPU admission refers to another owned data packet')
        binding = proof.get('binding', {})
        if profile in ('repair40', 'retry30', 'schemafull'):
            from tools.free_agent_train import config, identity
            if proof.get('execution_profile') != profile or binding.get('configuration_sha256') != identity(config(task)):
                raise ValueError('Training requires a fresh CPU admission for its exact execution profile')
        expected = {'model_receipt_sha256': digest(models[task] / 'model-receipt.json'),
                    'base_revision': environment.MODELS[task]['revision'],
                    'environment_lock_sha256': digest(wheels / 'environment-lock.json'),
                    'driver_sha256': digest(ROOT / 'tools/free_agent_train.py'),
                    'environment_helper_sha256': digest(ROOT / 'tools/free_agent_environment.py')}
        if any(binding.get(key) != value for key, value in expected.items()):
            raise ValueError('CPU admission source/model/environment binding changed')
        if (model.get('schema') != 'planproof-hf-model-v1' or model.get('task') != task
                or model.get('model_id') != environment.MODELS[task]['model_id']
                or model.get('revision') != environment.MODELS[task]['revision']):
            raise ValueError('Mounted model is not the pinned task model')
        model_inputs[task] = expected['model_receipt_sha256']
        proof_inputs[task] = {'sha256': digest(admissions[task]), 'examples_scanned': count,
                              'status': 'admitted_cpu_only'}
    return {'data_manifest_sha256': digest(data / 'manifest.json'), 'models': model_inputs,
            'cpu_admissions': proof_inputs}


def prior_history(path):
    """Only the explicitly approved failed V1 ledger can open the repair phase."""
    path = Path(path)
    if digest(path) != PRIOR_LEDGER_SHA256:
        raise ValueError('Original failed training ledger bytes do not match the approved SHA256')
    prior = json.loads(path.read_text(encoding='utf-8'))
    rows = prior.get('attempts', [])
    if (prior.get('schema') != 'planproof-training-ledger-v1' or prior.get('paid_spend_eur') != 0
            or prior.get('training_device_seconds_max') != 7200
            or prior.get('development_device_seconds_max') != 21600
            or prior.get('reserved_final_device_seconds') != 7200 or len(rows) != 2
            or {row.get('task') for row in rows} != set(TASKS)
            or len({row.get('id') for row in rows}) != 2
            or any(row.get('status') != 'failed' or row.get('reserved_device_seconds') != 3600
                   or row.get('allocated_gpus') != 2 or row.get('receipt', {}).get('global_step') not in (None, 0)
                   for row in rows)):
        raise ValueError('Original ledger must retain both failed zero-step reservations')
    return {'schema': 'planproof-training-ledger-history-v1', 'source_ledger_sha256': digest(path),
            'source_ledger_path': 'prior-training-ledger.json', 'attempts': rows, 'reserved_device_seconds': 7200}


def retry_history(repair_path, original_path):
    """Keep both raw ledger generations and all four immutable failed rows."""
    repair_path = Path(repair_path)
    if digest(repair_path) != RETRY30_PRIOR_LEDGER_SHA256:
        raise ValueError('Prior repair ledger bytes do not match the approved SHA256')
    original_history = prior_history(original_path)
    repair = json.loads(repair_path.read_text(encoding='utf-8'))
    rows = repair.get('attempts', [])
    if (repair.get('schema') != 'planproof-training-ledger-v1' or repair.get('paid_spend_eur') != 0
            or repair.get('execution_profile') != 'repair40' or repair.get('training_device_seconds_max') != 4800
            or repair.get('development_device_seconds_max') != 21600 or repair.get('reserved_final_device_seconds') != 7200
            or repair.get('max_lifetime_attempts') != 4 or repair.get('max_attempts_per_task') != 2
            or repair.get('history') != original_history or len(rows) != 2
            or {row.get('task') for row in rows} != set(TASKS)
            or any(row.get('status') != 'failed' or row.get('reserved_device_seconds') != 2400
                   or row.get('allocated_gpus') != 2 or row.get('execution_profile') != 'repair40'
                   or row.get('receipt', {}).get('global_step') not in (None, 0) for row in rows)):
        raise ValueError('Prior repair ledger must retain all four failed zero-step reservations')
    all_rows = original_history['attempts'] + rows
    if len({row.get('id') for row in all_rows}) != 4:
        raise ValueError('Historical attempt identities are duplicated')
    return {'schema': 'planproof-training-ledger-history-v2', 'source_ledger_path': 'prior-repair-ledger.json',
            'source_ledger_sha256': digest(repair_path), 'original_ledger_path': 'prior-training-ledger.json',
            'original_ledger_sha256': digest(original_path), 'attempts': all_rows, 'reserved_device_seconds': 12000}


def retry_accounting(closed_actual_seconds):
    if type(closed_actual_seconds) is not int or not RETRY30_CLOSED_ACTUAL_MIN <= closed_actual_seconds <= 18000:
        raise ValueError('Retry closed actual allocation must preserve the development cap and final reserve')
    return {'basis': 'closed_actual_allocation', 'closed_actual_device_seconds': closed_actual_seconds,
            'historical_reserved_device_seconds': 12000, 'released_unused_reservation': True,
            'historical_cost_already_in_global_actual': True,
            'owner_instruction': 'okay, then go on and please try again',
            'authorization': RETRY30_AUTHORIZATION,
            'attestation_source': 'Fresh explicit root Kaggle quota upper bound includes all prior GPU allocation, training, nontraining and startup'}


def schemafull_history(retry_path, repair_path, original_path):
    if digest(retry_path) != SCHEMAFULL_PRIOR_LEDGER_SHA256:
        raise ValueError('Completed pilot retry ledger bytes changed')
    previous = retry_history(repair_path, original_path)
    retry = json.loads(Path(retry_path).read_text(encoding='utf-8'))
    rows = retry.get('attempts', [])
    if (retry.get('schema') != 'planproof-training-ledger-v1' or retry.get('paid_spend_eur') != 0
            or retry.get('execution_profile') != 'retry30' or retry.get('training_device_seconds_max') != 3600
            or retry.get('development_device_seconds_max') != 21600 or retry.get('reserved_final_device_seconds') != 7200
            or retry.get('max_lifetime_attempts') != 6 or retry.get('max_attempts_per_task') != 3
            or retry.get('history') != previous or len(rows) != 2 or {row.get('task') for row in rows} != set(TASKS)
            or any(row.get('status') != 'completed' or row.get('reserved_device_seconds') != 1800
                   or row.get('execution_profile') != 'retry30' or row.get('allocated_gpus') != 2
                   or type(row.get('receipt', {}).get('global_step')) is not int
                   or row['receipt']['global_step'] < 2 for row in rows)):
        raise ValueError('Schemafull must preserve both completed pilots and all earlier failures')
    retained = previous['attempts'] + rows
    if len({row.get('id') for row in retained}) != 6:
        raise ValueError('The six historical attempt IDs must be unique')
    return {'schema': 'planproof-training-ledger-history-v3', 'source_ledger_path': 'prior-retry-ledger.json',
            'source_ledger_sha256': digest(retry_path), 'repair_ledger_path': 'prior-repair-ledger.json',
            'repair_ledger_sha256': digest(repair_path), 'original_ledger_path': 'prior-training-ledger.json',
            'original_ledger_sha256': digest(original_path), 'attempts': retained, 'reserved_device_seconds': 15600}


def schemafull_accounting(closed_actual_seconds, other_open_seconds):
    if (type(closed_actual_seconds) is not int or closed_actual_seconds < RETRY30_CLOSED_ACTUAL_MIN
            or type(other_open_seconds) is not int or other_open_seconds < 0
            or closed_actual_seconds + other_open_seconds + 6600 > 43200):
        raise ValueError('Global closed actual plus this job and other open reservations exceeds twelve device-hours')
    return {'basis': 'closed_actual_allocation', 'closed_actual_device_seconds': closed_actual_seconds,
            'other_open_reserved_device_seconds': other_open_seconds, 'historical_reserved_device_seconds': 15600,
            'released_unused_reservation': True, 'historical_cost_already_in_global_actual': True,
            'owner_instruction': 'free hand over night surprise me with a good result',
            'authorization': 'explicit_owner_overnight_schemafull',
            'attestation_source': 'Fresh root Kaggle quota upper bound includes all past allocation/startup; other open jobs reserved separately'}


def initial_ledger(attestation, *, profile='default', prior_training_ledger=None, original_training_ledger=None,
                   repair_training_ledger=None, task=None, other_open_seconds=0):
    limits = profile_limits(profile)
    ledger = {'schema': 'planproof-training-ledger-v1', 'paid_spend_eur': 0,
              'training_device_seconds_max': limits['training'], 'development_device_seconds_max': 43200 if profile == 'schemafull' else 21600,
              'reserved_final_device_seconds': 7200, 'attempts': [], **attestation}
    if profile == 'repair40':
        if prior_training_ledger is None or original_training_ledger is not None:
            raise ValueError('Repair profile requires the original failed training ledger')
        ledger.update(execution_profile=profile, history=prior_history(prior_training_ledger),
                      max_lifetime_attempts=4, max_attempts_per_task=2)
    elif profile == 'retry30':
        if prior_training_ledger is None or original_training_ledger is None:
            raise ValueError('Retry profile requires both original and repair raw training ledgers')
        ledger.update(execution_profile=profile,
                      history=retry_history(prior_training_ledger, original_training_ledger),
                      max_lifetime_attempts=6, max_attempts_per_task=3,
                      accounting=retry_accounting(attestation.get('other_development_device_seconds')))
    elif profile == 'schemafull':
        if task not in TASKS or any(value is None for value in (prior_training_ledger, repair_training_ledger, original_training_ledger)):
            raise ValueError('Schemafull requires one task and the complete three-generation raw ledger chain')
        ledger.update(execution_profile=profile, task=task,
                      history=schemafull_history(prior_training_ledger, repair_training_ledger, original_training_ledger),
                      max_lifetime_attempts=8, max_attempts_per_task=4, global_phase_max_attempts=2,
                      accounting=schemafull_accounting(attestation.get('other_development_device_seconds'), other_open_seconds))
    elif prior_training_ledger is not None or original_training_ledger is not None:
        raise ValueError('Historical ledger is only permitted for the explicit repair profile')
    return ledger


def training_arguments(python, task, data, model, wheels, admission, ledger, out):
    if task not in TASKS:
        raise ValueError('Unknown serial training stage')
    return [python, ROOT / 'tools/free_agent_train.py', '--task', task, '--data-root', data,
            '--manifest', data / 'manifest.json', '--model-root', model,
            '--environment-lock', wheels / 'environment-lock.json', '--admission-receipt', admission,
            '--quota-ledger', ledger, '--out', out]


def stage_timeout(elapsed_seconds, *, profile='default'):
    """Shared whole-job time wins over an individual child's maximum allowance."""
    if type(elapsed_seconds) not in (int, float) or not math.isfinite(elapsed_seconds) or elapsed_seconds < 0:
        raise ValueError('Invalid elapsed serial-job accounting')
    limits = profile_limits(profile)
    remaining = max(0, math.floor(limits['soft'] - elapsed_seconds - FINALIZE_SECONDS))
    return min(limits['child'], remaining)


def retained_reservation(ledger_path, task, elapsed, status, proof_hash, *, profile='default'):
    """Retain a launched stage even if failure happened before driver reservation."""
    if task not in TASKS or type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError('Invalid retained training-stage accounting')
    ledger = json.loads(Path(ledger_path).read_text(encoding='utf-8'))
    limits = profile_limits(profile)
    if (ledger.get('schema') != 'planproof-training-ledger-v1' or ledger.get('paid_spend_eur') != 0
            or ledger.get('training_device_seconds_max') != limits['training']
            or ledger.get('development_device_seconds_max') != (43200 if profile == 'schemafull' else 21600)
            or ledger.get('reserved_final_device_seconds') != 7200):
        raise RuntimeError('Training ledger changed outside the frozen budget')
    if profile == 'repair40':
        expected_history = prior_history(Path(ledger_path).parent / 'prior-training-ledger.json')
        if (ledger.get('execution_profile') != profile or ledger.get('history') != expected_history
                or ledger.get('max_lifetime_attempts') != 4 or ledger.get('max_attempts_per_task') != 2):
            raise RuntimeError('Repair training history changed or dropped its failed reservations')
        other = ledger.get('other_development_device_seconds')
        if type(other) is not int or other < 0 or other + limits['historical'] + limits['training'] > 21600:
            raise RuntimeError('Repair phase exceeds combined development accounting')
    elif profile == 'retry30':
        expected_history = retry_history(Path(ledger_path).parent / 'prior-repair-ledger.json',
                                         Path(ledger_path).parent / 'prior-training-ledger.json')
        if (ledger.get('execution_profile') != profile or ledger.get('history') != expected_history
                or ledger.get('max_lifetime_attempts') != 6 or ledger.get('max_attempts_per_task') != 3):
            raise RuntimeError('Retry training history changed or dropped its four failed reservations')
        if ledger.get('accounting') != retry_accounting(ledger.get('other_development_device_seconds')):
            raise RuntimeError('Retry closed actual accounting changed or omitted explicit authorization')
    elif profile == 'schemafull':
        parent = Path(ledger_path).parent
        expected = schemafull_history(parent / 'prior-retry-ledger.json', parent / 'prior-repair-ledger.json', parent / 'prior-training-ledger.json')
        if (ledger.get('execution_profile') != profile or ledger.get('history') != expected or ledger.get('task') != task
                or ledger.get('max_lifetime_attempts') != 8 or ledger.get('max_attempts_per_task') != 4
                or ledger.get('global_phase_max_attempts') != 2):
            raise RuntimeError('Schemafull lineage, task or lifetime attempt scope changed')
        accounting = ledger.get('accounting', {})
        if accounting != schemafull_accounting(ledger.get('other_development_device_seconds'), accounting.get('other_open_reserved_device_seconds')):
            raise RuntimeError('Global actual/open-reservation accounting changed')
    attempts = ledger['attempts']
    if (not isinstance(attempts, list) or any(not isinstance(item, dict)
            or item.get('reserved_device_seconds') != limits['reservation'] or item.get('allocated_gpus') != 2
            or (profile in ('repair40', 'retry30', 'schemafull') and item.get('execution_profile') != profile)
            or type(item.get('elapsed_wall_seconds')) not in (int, float)
            or not math.isfinite(item['elapsed_wall_seconds']) or item['elapsed_wall_seconds'] < 0 for item in attempts)):
        raise RuntimeError('Training stage reservation accounting is invalid')
    matching = [row for row in attempts if row.get('task') == task]
    if len(matching) > 1:
        raise RuntimeError('A task was launched more than once')
    if not matching:
        if status == 'completed':
            raise RuntimeError('Completed driver did not retain an admitted attempt')
        row = {'id': f'{task}-outer-{proof_hash[:16]}', 'task': task, 'binding_sha256': proof_hash,
               'binding_kind': 'CPU admission identity; driver failed before its own training admission',
               'allocated_gpus': 2, 'reserved_device_seconds': limits['reservation'], 'elapsed_wall_seconds': elapsed,
               'status': status, 'attempts_retained_regardless_success': True,
               'driver_admission_completed': False}
        if profile in ('repair40', 'retry30', 'schemafull'):
            row['execution_profile'] = profile
        attempts.append(row)
    else:
        row = matching[0]
        if row.get('reserved_device_seconds') != limits['reservation'] or row.get('allocated_gpus') != 2:
            raise RuntimeError('Driver reservation no longer matches the two-T4 stage cap')
        row['elapsed_wall_seconds'] = max(row.get('elapsed_wall_seconds', 0), elapsed)
        if status != 'completed' or row.get('status') == 'running':
            row['status'] = status
    row['observed_device_seconds'] = row['elapsed_wall_seconds'] * 2
    row['outer_command_status'] = status
    if len(attempts) > (1 if profile == 'schemafull' else 2) or any(item.get('task') not in TASKS for item in attempts) or len({item['task'] for item in attempts}) != len(attempts) or sum(item['reserved_device_seconds'] for item in attempts) > limits['training']:
        raise RuntimeError('Serial training exceeded the frozen attempt/allocation budget')
    if profile in ('repair40', 'retry30', 'schemafull'):
        lifetime = ledger['history']['attempts'] + attempts
        if len({item.get('id') for item in lifetime}) != len(lifetime):
            raise RuntimeError('Training lifetime attempt identities were reused')
    dump(ledger_path, ledger)
    return dict(row)


def child_environment(*, profile='default'):
    validate_profile(profile)
    env = os.environ.copy()
    for key in list(env):
        if any(word in key.upper() for word in ('OPENAI_API', 'ANTHROPIC_API', 'GEMINI_API', 'NVIDIA_API', 'NEMOTRON_API')):
            env.pop(key, None)
    env.update(PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES='0', PIP_NO_INDEX='1', PIP_DISABLE_PIP_VERSION_CHECK='1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
               HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false', WANDB_DISABLED='true', DO_NOT_TRACK='1')
    env[PROFILE_ENV] = profile
    return env


def train_both(out, *, other_development_device_seconds=None, quota_observed_at,
               execution_profile='default', prior_training_ledger=None, original_training_ledger=None,
               closed_actual_device_seconds=None, repair_training_ledger=None, task=None, other_open_device_seconds=0):
    guard()
    limits = validate_profile(execution_profile)
    if execution_profile in ('retry30', 'schemafull'):
        if other_development_device_seconds is not None or closed_actual_device_seconds is None:
            raise ValueError('Retry profile requires exclusively explicit closed actual allocation accounting')
        accounting_seconds = closed_actual_device_seconds
    else:
        if closed_actual_device_seconds is not None or other_development_device_seconds is None:
            raise ValueError('Original profiles require their original nontraining development accounting')
        accounting_seconds = other_development_device_seconds
    if execution_profile == 'schemafull':
        if task not in TASKS:
            raise ValueError('Schemafull runs exactly one explicit task per allocation')
        stages = (task,)
    else:
        if task is not None or repair_training_ledger is not None or other_open_device_seconds:
            raise ValueError('Task selection and additional lineage/open reservations are exclusive to schemafull')
        stages = TASKS
    attestation = quota_attestation(quota_observed_at, accounting_seconds, profile=execution_profile,
                                    other_open_seconds=other_open_device_seconds)
    ledger = initial_ledger(attestation, profile=execution_profile, prior_training_ledger=prior_training_ledger,
                            original_training_ledger=original_training_ledger, repair_training_ledger=repair_training_ledger,
                            task=task, other_open_seconds=other_open_device_seconds)
    out = private_output(out)
    started = time.monotonic()
    ledger_path = out / 'quota-ledger.json'
    if execution_profile == 'repair40':
        # Copy the complete original bytes; re-serialization would break its pin.
        (out / 'prior-training-ledger.json').write_bytes(Path(prior_training_ledger).read_bytes())
        if prior_history(out / 'prior-training-ledger.json') != ledger['history']:
            raise ValueError('Historical ledger changed during preservation')
    elif execution_profile == 'retry30':
        (out / 'prior-repair-ledger.json').write_bytes(Path(prior_training_ledger).read_bytes())
        (out / 'prior-training-ledger.json').write_bytes(Path(original_training_ledger).read_bytes())
        if retry_history(out / 'prior-repair-ledger.json', out / 'prior-training-ledger.json') != ledger['history']:
            raise ValueError('Historical retry ledger chain changed during preservation')
    elif execution_profile == 'schemafull':
        for name, source in (('prior-retry-ledger.json', prior_training_ledger),
                             ('prior-repair-ledger.json', repair_training_ledger),
                             ('prior-training-ledger.json', original_training_ledger)):
            (out / name).write_bytes(Path(source).read_bytes())
        if schemafull_history(out / 'prior-retry-ledger.json', out / 'prior-repair-ledger.json', out / 'prior-training-ledger.json') != ledger['history']:
            raise ValueError('Historical schemafull ledger chain changed during preservation')
    dump(ledger_path, ledger)
    receipt = {'schema': 'planproof-training-serial-job-v1', 'status': 'preparing', 'tasks': {}, 'steps': {},
               'started_utc': datetime.now(timezone.utc).isoformat(), 'source_sha256': digest(__file__),
               'paid_spend_eur': 0, 'qualified': False, 'models_downloaded_on_gpu': False,
               'retries_performed': 0, 'execution_profile': execution_profile,
               'whole_job_soft_seconds': limits['soft'], 'whole_job_hard_seconds': limits['hard'],
               'setup_seconds_max': limits['setup'], 'child_seconds_max': limits['child'],
               'stages_share_whole_job_time_budget': True, 'finalize_seconds_reserved': FINALIZE_SECONDS,
               'reserved_device_seconds_per_launched_stage': limits['reservation'],
               'combined_training_device_seconds_max': limits['training'],
               'historical_training_reserved_device_seconds': limits['historical'],
               'lifetime_training_reserved_device_seconds_max': limits['historical'] + limits['training'],
               'nontraining_development_device_seconds': accounting_seconds,
               'combined_development_reserved_device_seconds': accounting_seconds + limits['historical'] + limits['training'],
               'nontraining_accounting_basis': 'Fresh explicit root quota attestation; excludes separately preserved historical training reservations',
               'setup_counts_inside_whole_job_time_budget': True,
               'quota': attestation, 'quota_ledger': ledger_path.name}
    if execution_profile == 'repair40':
        receipt.update(prior_training_ledger_sha256=ledger['history']['source_ledger_sha256'],
                       prior_training_ledger_path=ledger['history']['source_ledger_path'],
                       historical_attempts_retained=2, phase_attempts_max=2,
                       lifetime_attempts_max=4, lifetime_attempts_per_task_max=2)
    elif execution_profile == 'retry30':
        receipt.pop('nontraining_development_device_seconds')
        receipt.pop('nontraining_accounting_basis')
        receipt.update(accounting=ledger['accounting'],
                       combined_development_reserved_device_seconds=accounting_seconds + limits['training'],
                       prior_training_ledger_sha256=ledger['history']['source_ledger_sha256'],
                       prior_training_ledger_path=ledger['history']['source_ledger_path'],
                       original_training_ledger_sha256=ledger['history']['original_ledger_sha256'],
                       original_training_ledger_path=ledger['history']['original_ledger_path'],
                       historical_attempts_retained=4, phase_attempts_max=2,
                       lifetime_attempts_max=6, lifetime_attempts_per_task_max=3)
    elif execution_profile == 'schemafull':
        receipt.pop('nontraining_development_device_seconds')
        receipt.pop('nontraining_accounting_basis')
        receipt.update(accounting=ledger['accounting'], single_task=task, global_development_max_device_seconds=43200,
                       combined_development_reserved_device_seconds=accounting_seconds + other_open_device_seconds + limits['training'],
                       historical_attempts_retained=6, phase_attempts_max=1, global_phase_attempts_max=2,
                       lifetime_attempts_max=8, lifetime_attempts_per_task_max=4)
    previous_handler = signal.getsignal(signal.SIGALRM)
    setup = True
    def expired(*unused):
        raise TimeoutError(f'Training setup exceeded {limits["setup"]} seconds' if setup else 'Serial training reached its whole-job soft deadline')
    signal.signal(signal.SIGALRM, expired)
    signal.alarm(limits['setup'])
    try:
        data, wheels, models, admissions = discover_inputs()
        receipt['inputs'] = verify_cpu_proofs(data, wheels, models, admissions, profile=execution_profile)
        devices = gpu_snapshot()
        if len(devices) != 2 or any('T4' not in device for device in devices):
            raise RuntimeError('The admitted allocation requires exactly two T4s; memory is not pooled')
        receipt['allocated_devices'] = devices
        receipt['allocated_gpu_count'] = 2
        receipt['inputs']['wheelhouse'] = verify_wheelhouse(wheels)
        python = python311(out)
        env = child_environment(profile=execution_profile)
        def setup_timeout(limit):
            remaining = int(limits['setup'] - (time.monotonic() - started))
            if remaining < 1:
                raise TimeoutError('No setup budget remains')
            return min(limit, remaining)
        receipt['steps']['ensurepip'] = command([python, '-m', 'ensurepip'], out / 'ensurepip.log', env=env, timeout=setup_timeout(60))
        receipt['steps']['offline_install'] = command(
            [python, '-m', 'pip', 'install', '--no-index', '--find-links', wheels / 'wheelhouse', '--require-hashes',
             '-r', wheels / 'requirements.lock'], out / 'offline-install.log', env=env, timeout=setup_timeout(150))
        receipt['steps']['environment_verify'] = command(
            [python, ROOT / 'tools/free_agent_environment.py', 'verify', '--environment-lock', wheels / 'environment-lock.json'],
            out / 'environment-verify.log', env=env, timeout=setup_timeout(45))
        setup = False
        receipt['setup_elapsed_wall_seconds'] = time.monotonic() - started
        receipt['status'] = 'running_serial_stages'
        signal.alarm(max(1, math.floor(limits['soft'] - (time.monotonic() - started))))
        dump(out / 'receipt.json', receipt)
        for task in stages:
            allowance = stage_timeout(time.monotonic() - started, profile=execution_profile)
            if allowance < STAGE_MIN_SECONDS:
                receipt['tasks'][task] = {'status': 'not_started_budget_exhausted', 'attempt_reserved': False}
                continue
            row = {'status': 'running', 'command_timeout_seconds': allowance, 'attempts_launched': 1,
                   'full_child_allowance_available': allowance == limits['child'],
                   'reserved_device_seconds': limits['reservation'],
                   'whole_job_elapsed_before_stage': time.monotonic() - started}
            receipt['tasks'][task] = row
            dump(out / 'receipt.json', receipt)
            stage_started = time.monotonic()
            destination = out / task
            try:
                row['command'] = command(training_arguments(python, task, data, models[task], wheels, admissions[task], ledger_path, destination),
                                         out / f'train-{task}.log', env=env, timeout=row['command_timeout_seconds'])
                driver = json.loads((destination / 'training-receipt.json').read_text(encoding='utf-8'))
                if driver.get('status') != 'completed' or driver.get('task') != task:
                    raise RuntimeError('Training command exited without a completed task receipt')
                row.update(status='completed', driver_receipt_sha256=digest(destination / 'training-receipt.json'),
                           training_started=driver.get('training_started') is True, global_step=driver.get('global_step'))
            except Exception as exc:
                row.update(status='outer_timeout' if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)) else 'failed',
                           error_type=type(exc).__name__, error=str(exc)[:500])
                if (destination / 'training-receipt.json').is_file():
                    row['driver_receipt_sha256'] = digest(destination / 'training-receipt.json')
            finally:
                row['elapsed_wall_seconds'] = time.monotonic() - stage_started
                row['reservation'] = retained_reservation(ledger_path, task, row['elapsed_wall_seconds'], row['status'],
                                                           receipt['inputs']['cpu_admissions'][task]['sha256'], profile=execution_profile)
                dump(out / 'receipt.json', receipt)
        completed = all(receipt['tasks'].get(task, {}).get('status') == 'completed' for task in stages)
        receipt['status'] = ('completed_task' if execution_profile == 'schemafull' else 'completed_both') if completed else 'completed_with_failed_or_skipped_stages'
        return receipt
    except BaseException as exc:
        receipt.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:500])
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)
        elapsed = time.monotonic() - started
        receipt.update(finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_wall_seconds=elapsed,
                       observed_allocated_device_seconds=elapsed * 2, hard_wall_limit_exceeded=elapsed > limits['hard'])
        if ledger_path.is_file():
            receipt['ledger_sha256'] = digest(ledger_path)
        dump(out / 'receipt.json', receipt)
        print(json.dumps({'stage': 'serial_training', 'status': receipt['status'], 'paid_spend_eur': 0}), flush=True)


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--other-development-device-seconds', type=int)
    parser.add_argument('--closed-actual-device-seconds', type=int)
    parser.add_argument('--quota-observed-at', required=True)
    parser.add_argument('--execution-profile', choices=('default', 'repair40', 'retry30', 'schemafull'), default='default')
    parser.add_argument('--prior-training-ledger', type=Path)
    parser.add_argument('--original-training-ledger', type=Path)
    parser.add_argument('--repair-training-ledger', type=Path)
    parser.add_argument('--task', choices=TASKS)
    parser.add_argument('--other-open-device-seconds', type=int)
    args = parser.parse_args(argv)
    if args.execution_profile == 'schemafull':
        if (args.closed_actual_device_seconds is None or args.other_development_device_seconds is not None
                or args.task is None or args.other_open_device_seconds is None
                or any(value is None for value in (args.prior_training_ledger, args.repair_training_ledger, args.original_training_ledger))):
            parser.error('schemafull requires --task, --closed-actual-device-seconds, --other-open-device-seconds and all three raw ledger paths')
    elif args.task is not None or args.repair_training_ledger is not None or args.other_open_device_seconds is not None:
        parser.error('Single-task selection, third-generation lineage and other open reservations require schemafull')
    elif args.execution_profile == 'retry30':
        if (args.closed_actual_device_seconds is None or args.other_development_device_seconds is not None
                or args.prior_training_ledger is None or args.original_training_ledger is None):
            parser.error('retry30 requires --closed-actual-device-seconds and both raw ledger paths, without --other-development-device-seconds')
    elif (args.other_development_device_seconds is None or args.closed_actual_device_seconds is not None
          or args.original_training_ledger is not None
          or (args.execution_profile == 'repair40') != (args.prior_training_ledger is not None)):
        parser.error('Original profiles require --other-development-device-seconds; prior ledger is exclusive to repair40')
    return args


def main(argv=None):
    args = cli(argv)
    receipt = train_both(args.out, other_development_device_seconds=args.other_development_device_seconds,
                         quota_observed_at=args.quota_observed_at, execution_profile=args.execution_profile,
                         prior_training_ledger=args.prior_training_ledger,
                         original_training_ledger=args.original_training_ledger,
                         closed_actual_device_seconds=args.closed_actual_device_seconds,
                         repair_training_ledger=args.repair_training_ledger, task=args.task,
                         other_open_device_seconds=args.other_open_device_seconds or 0)
    if receipt['status'] not in ('completed_both', 'completed_task'):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
