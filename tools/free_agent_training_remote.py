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


def quota_attestation(observed_at, other_seconds, *, now=None):
    if type(other_seconds) is not int or not 0 <= other_seconds <= 14400:
        raise ValueError('Prior development accounting must leave 7200 device-seconds for both attempts')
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


def verify_cpu_proofs(data, wheels, models, admissions):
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


def initial_ledger(attestation):
    return {'schema': 'planproof-training-ledger-v1', 'paid_spend_eur': 0,
            'training_device_seconds_max': 7200, 'development_device_seconds_max': 21600,
            'reserved_final_device_seconds': 7200, 'attempts': [], **attestation}


def training_arguments(python, task, data, model, wheels, admission, ledger, out):
    if task not in TASKS:
        raise ValueError('Unknown serial training stage')
    return [python, ROOT / 'tools/free_agent_train.py', '--task', task, '--data-root', data,
            '--manifest', data / 'manifest.json', '--model-root', model,
            '--environment-lock', wheels / 'environment-lock.json', '--admission-receipt', admission,
            '--quota-ledger', ledger, '--out', out]


def stage_timeout(elapsed_seconds):
    """Shared whole-job time wins over an individual child's maximum allowance."""
    if type(elapsed_seconds) not in (int, float) or not math.isfinite(elapsed_seconds) or elapsed_seconds < 0:
        raise ValueError('Invalid elapsed serial-job accounting')
    remaining = max(0, math.floor(SOFT_SECONDS - elapsed_seconds - FINALIZE_SECONDS))
    return min(CHILD_SECONDS, remaining)


def retained_reservation(ledger_path, task, elapsed, status, proof_hash):
    """Retain a launched stage even if failure happened before driver reservation."""
    if task not in TASKS or type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError('Invalid retained training-stage accounting')
    ledger = json.loads(Path(ledger_path).read_text(encoding='utf-8'))
    if (ledger.get('schema') != 'planproof-training-ledger-v1' or ledger.get('paid_spend_eur') != 0
            or ledger.get('training_device_seconds_max') != 7200 or ledger.get('development_device_seconds_max') != 21600
            or ledger.get('reserved_final_device_seconds') != 7200):
        raise RuntimeError('Training ledger changed outside the frozen budget')
    attempts = ledger['attempts']
    matching = [row for row in attempts if row.get('task') == task]
    if len(matching) > 1:
        raise RuntimeError('A task was launched more than once')
    if not matching:
        if status == 'completed':
            raise RuntimeError('Completed driver did not retain an admitted attempt')
        row = {'id': f'{task}-outer-{proof_hash[:16]}', 'task': task, 'binding_sha256': proof_hash,
               'binding_kind': 'CPU admission identity; driver failed before its own training admission',
               'allocated_gpus': 2, 'reserved_device_seconds': 3600, 'elapsed_wall_seconds': elapsed,
               'status': status, 'attempts_retained_regardless_success': True,
               'driver_admission_completed': False}
        attempts.append(row)
    else:
        row = matching[0]
        if row.get('reserved_device_seconds') != 3600 or row.get('allocated_gpus') != 2:
            raise RuntimeError('Driver reservation no longer matches the two-T4 stage cap')
        row['elapsed_wall_seconds'] = max(row.get('elapsed_wall_seconds', 0), elapsed)
        if status != 'completed' or row.get('status') == 'running':
            row['status'] = status
    row['observed_device_seconds'] = row['elapsed_wall_seconds'] * 2
    row['outer_command_status'] = status
    if len(attempts) > 2 or len({item['task'] for item in attempts}) != len(attempts) or sum(item['reserved_device_seconds'] for item in attempts) > 7200:
        raise RuntimeError('Serial training exceeded the frozen attempt/allocation budget')
    dump(ledger_path, ledger)
    return dict(row)


def child_environment():
    env = os.environ.copy()
    for key in list(env):
        if any(word in key.upper() for word in ('OPENAI_API', 'ANTHROPIC_API', 'GEMINI_API', 'NVIDIA_API', 'NEMOTRON_API')):
            env.pop(key, None)
    env.update(PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES='0', PIP_NO_INDEX='1', PIP_DISABLE_PIP_VERSION_CHECK='1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
               HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false', WANDB_DISABLED='true', DO_NOT_TRACK='1')
    return env


def train_both(out, *, other_development_device_seconds, quota_observed_at):
    guard()
    attestation = quota_attestation(quota_observed_at, other_development_device_seconds)
    out = private_output(out)
    started = time.monotonic()
    ledger_path = out / 'quota-ledger.json'
    dump(ledger_path, initial_ledger(attestation))
    receipt = {'schema': 'planproof-training-serial-job-v1', 'status': 'preparing', 'tasks': {}, 'steps': {},
               'started_utc': datetime.now(timezone.utc).isoformat(), 'source_sha256': digest(__file__),
               'paid_spend_eur': 0, 'qualified': False, 'models_downloaded_on_gpu': False,
               'retries_performed': 0, 'whole_job_soft_seconds': SOFT_SECONDS, 'whole_job_hard_seconds': HARD_SECONDS,
               'setup_seconds_max': SETUP_SECONDS, 'child_seconds_max': CHILD_SECONDS,
               'stages_share_whole_job_time_budget': True, 'finalize_seconds_reserved': FINALIZE_SECONDS,
               'reserved_device_seconds_per_launched_stage': 3600, 'combined_training_device_seconds_max': 7200,
               'setup_counts_inside_whole_job_time_budget': True,
               'quota': attestation, 'quota_ledger': ledger_path.name}
    previous_handler = signal.getsignal(signal.SIGALRM)
    setup = True
    def expired(*unused):
        raise TimeoutError(f'Training setup exceeded {SETUP_SECONDS} seconds' if setup else 'Serial training reached its whole-job soft deadline')
    signal.signal(signal.SIGALRM, expired)
    signal.alarm(SETUP_SECONDS)
    try:
        data, wheels, models, admissions = discover_inputs()
        receipt['inputs'] = verify_cpu_proofs(data, wheels, models, admissions)
        devices = gpu_snapshot()
        if len(devices) != 2 or any('T4' not in device for device in devices):
            raise RuntimeError('The admitted allocation requires exactly two T4s; memory is not pooled')
        receipt['allocated_devices'] = devices
        receipt['allocated_gpu_count'] = 2
        receipt['inputs']['wheelhouse'] = verify_wheelhouse(wheels)
        python = python311(out)
        env = child_environment()
        def setup_timeout(limit):
            remaining = int(SETUP_SECONDS - (time.monotonic() - started))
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
        signal.alarm(max(1, math.floor(SOFT_SECONDS - (time.monotonic() - started))))
        dump(out / 'receipt.json', receipt)
        for task in TASKS:
            allowance = stage_timeout(time.monotonic() - started)
            if allowance < STAGE_MIN_SECONDS:
                receipt['tasks'][task] = {'status': 'not_started_budget_exhausted', 'attempt_reserved': False}
                continue
            row = {'status': 'running', 'command_timeout_seconds': allowance, 'attempts_launched': 1,
                   'full_child_allowance_available': allowance == CHILD_SECONDS,
                   'reserved_device_seconds': 3600,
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
                                                           receipt['inputs']['cpu_admissions'][task]['sha256'])
                dump(out / 'receipt.json', receipt)
        receipt['status'] = 'completed_both' if all(receipt['tasks'].get(task, {}).get('status') == 'completed' for task in TASKS) else 'completed_with_failed_or_skipped_stages'
        return receipt
    except BaseException as exc:
        receipt.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:500])
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)
        elapsed = time.monotonic() - started
        receipt.update(finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_wall_seconds=elapsed,
                       observed_allocated_device_seconds=elapsed * 2, hard_wall_limit_exceeded=elapsed > HARD_SECONDS)
        if ledger_path.is_file():
            receipt['ledger_sha256'] = digest(ledger_path)
        dump(out / 'receipt.json', receipt)
        print(json.dumps({'stage': 'serial_training', 'status': receipt['status'], 'paid_spend_eur': 0}), flush=True)


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--other-development-device-seconds', type=int, required=True)
    parser.add_argument('--quota-observed-at', required=True)
    return parser.parse_args(argv)


def main(argv=None):
    args = cli(argv)
    receipt = train_both(args.out, other_development_device_seconds=args.other_development_device_seconds,
                         quota_observed_at=args.quota_observed_at)
    if receipt['status'] != 'completed_both':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
