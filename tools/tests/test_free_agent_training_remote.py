"""Remote CPU orchestration fixtures; never install, load or train a model."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import pytest

from tools import free_agent_training_remote as remote


def fixture_inputs(tmp_path):
    data, wheels = tmp_path / 'data', tmp_path / 'wheels'
    data.mkdir()
    wheels.mkdir()
    remote.dump(data / 'manifest.json', {'schema': 'planproof-owned-data-v1', 'synthetic_fixture': True})
    remote.dump(wheels / 'environment-lock.json', {'synthetic_fixture': True})
    models, proofs = {}, {}
    for task in remote.TASKS:
        model = tmp_path / 'models' / task
        remote.dump(model / 'model-receipt.json', {'schema': 'planproof-hf-model-v1', 'task': task, **remote.environment.MODELS[task],
                                                'synthetic_metadata_fixture_only': True})
        models[task] = model
        proof = tmp_path / 'admits' / task / 'cpu-admission.json'
        remote.dump(proof, {'schema': 'planproof-training-cpu-admission-v1', 'task': task, 'status': 'admitted_cpu_only',
                           'failures': [], 'all_prompt_padding_image_masks_verified': True, 'models_loaded': False,
                           'gpu_attempt_reserved': False, 'cuda_initialized': False, 'examples_scanned': 2,
                           'data_admission': {'train_examples': 2, 'manifest_sha256': remote.digest(data / 'manifest.json')},
                           'binding': {'model_receipt_sha256': remote.digest(model / 'model-receipt.json'),
                                       'base_revision': remote.environment.MODELS[task]['revision'],
                                       'environment_lock_sha256': remote.digest(wheels / 'environment-lock.json'),
                                       'driver_sha256': remote.digest(remote.ROOT / 'tools/free_agent_train.py'),
                                       'environment_helper_sha256': remote.digest(remote.ROOT / 'tools/free_agent_environment.py')}})
        proofs[task] = proof
    return data, wheels, models, proofs


def test_quota_recency_and_combined_development_reserve():
    now = datetime(2026, 11, 17, 12, 0, tzinfo=timezone.utc)
    assert remote.quota_attestation(now.isoformat(), 14400, now=now)['free_quota_verified']
    for observed in ((now + timedelta(seconds=1)).isoformat(), (now - timedelta(hours=2)).isoformat(), '2026-11-17T12:00:00'):
        with pytest.raises(ValueError):
            remote.quota_attestation(observed, 0, now=now)
    for used in (-1, 14401, True):
        with pytest.raises(ValueError):
            remote.quota_attestation(now.isoformat(), used, now=now)


def test_measured_setup_allowance_reduces_later_stage_time_without_expanding_total_budget():
    assert remote.SETUP_SECONDS == 300
    assert remote.CHILD_SECONDS == 1620 and remote.SOFT_SECONDS == 3420 and remote.HARD_SECONDS == 3600
    # Actual analogous setup was194.95s. It fits the new setup cap and still
    # leaves the first full stage; a worst-case full first stage shares the rest.
    assert 194.95 < remote.SETUP_SECONDS
    assert remote.stage_timeout(194.95) == 1620
    assert remote.stage_timeout(300 + 1620) == 1470
    assert 300 + 1620 + remote.stage_timeout(300 + 1620) + remote.FINALIZE_SECONDS == remote.SOFT_SECONDS
    assert remote.stage_timeout(remote.SOFT_SECONDS) == 0
    assert remote.stage_timeout(remote.SOFT_SECONDS - remote.FINALIZE_SECONDS - 100) < remote.STAGE_MIN_SECONDS
    ledger = remote.initial_ledger({'free_quota_verified': True})
    assert ledger['training_device_seconds_max'] == 7200 and ledger['reserved_final_device_seconds'] == 7200
    for bad in (-1, float('inf'), True):
        with pytest.raises(ValueError):
            remote.stage_timeout(bad)


@pytest.mark.parametrize('mutation', ['failed', 'partial', 'gpu', 'source', 'model', 'environment'])
def test_every_task_requires_complete_bound_cpu_admission_before_gpu_stage(tmp_path, mutation):
    data, wheels, models, proofs = fixture_inputs(tmp_path)
    assert remote.verify_cpu_proofs(data, wheels, models, proofs)['cpu_admissions']['vision']['examples_scanned'] == 2
    proof = json.loads(proofs['vision'].read_text())
    if mutation == 'failed':
        proof['status'] = 'rejected_cpu_only'
    elif mutation == 'partial':
        proof['examples_scanned'] = 1
    elif mutation == 'gpu':
        proof['models_loaded'] = True
    elif mutation == 'source':
        proof['data_admission']['manifest_sha256'] = '0' * 64
    elif mutation == 'model':
        proof['binding']['model_receipt_sha256'] = '0' * 64
    else:
        proof['binding']['environment_lock_sha256'] = '0' * 64
    remote.dump(proofs['vision'], proof)
    with pytest.raises(ValueError):
        remote.verify_cpu_proofs(data, wheels, models, proofs)


def test_training_commands_use_only_staged_inputs_and_never_retry_or_admit(tmp_path):
    data, wheels, models, proofs = fixture_inputs(tmp_path)
    args = list(map(str, remote.training_arguments(Path('python311'), 'vision', data, models['vision'], wheels,
                                                   proofs['vision'], tmp_path / 'ledger.json', tmp_path / 'vision')))
    assert '--admission-receipt' in args and '--quota-ledger' in args
    assert not {'--resume', '--admit-only', '--smoke-only', '--download'} & set(args)
    assert args[args.index('--model-root') + 1] == str(models['vision'])
    env = remote.child_environment()
    assert env['CUDA_VISIBLE_DEVICES'] == '0' and env['PIP_NO_INDEX'] == '1'
    assert env['HF_HUB_OFFLINE'] == '1' and env['TRANSFORMERS_OFFLINE'] == '1'


def test_pre_admission_child_failure_is_still_reserved_and_never_refunded(tmp_path):
    ledger = tmp_path / 'ledger.json'
    remote.dump(ledger, remote.initial_ledger({'free_quota_verified': True, 'other_development_device_seconds': 500,
                                             'quota_observed_at': '2026-11-17T12:00:00+00:00'}))
    row = remote.retained_reservation(ledger, 'router', 20, 'failed', 'a' * 64)
    assert row['reserved_device_seconds'] == 3600 and row['allocated_gpus'] == 2
    assert row['observed_device_seconds'] == 40 and row['driver_admission_completed'] is False
    remote.retained_reservation(ledger, 'vision', 30, 'outer_timeout', 'b' * 64)
    result = json.loads(ledger.read_text())
    assert len(result['attempts']) == 2 and sum(row['reserved_device_seconds'] for row in result['attempts']) == 7200
    assert result['other_development_device_seconds'] == 500
    with pytest.raises(ValueError):
        remote.retained_reservation(ledger, 'router', -1, 'failed', 'a' * 64)
    result['reserved_final_device_seconds'] = 0
    remote.dump(ledger, result)
    with pytest.raises(RuntimeError, match='frozen budget'):
        remote.retained_reservation(ledger, 'router', 25, 'failed', 'a' * 64)


def test_router_failure_preserves_receipts_and_runs_vision_once_in_same_allocation(tmp_path, monkeypatch):
    inputs = fixture_inputs(tmp_path)
    out = tmp_path / 'result'
    out.mkdir()
    monkeypatch.setattr(remote, 'guard', lambda: None)
    monkeypatch.setattr(remote, 'private_output', lambda unused: out)
    monkeypatch.setattr(remote, 'discover_inputs', lambda: inputs)
    monkeypatch.setattr(remote, 'gpu_snapshot', lambda: ['Tesla T4, 15360 MiB, fixture-driver'] * 2)
    monkeypatch.setattr(remote, 'verify_wheelhouse', lambda unused: {'synthetic_fixture': True})
    monkeypatch.setattr(remote, 'python311', lambda unused: Path('/fixture/python311'))
    launched = []
    def fake_command(args, log, **kwargs):
        args = list(map(str, args))
        log.write_text('Synthetic orchestration command fixture; no process executed')
        if '--task' not in args:
            if 'install' in args:
                assert '--no-index' in args and '--require-hashes' in args
            return {'seconds': 0, 'returncode': 0}
        task = args[args.index('--task') + 1]
        launched.append(task)
        assert kwargs['timeout'] <= 1620
        if task == 'router':
            raise RuntimeError('Synthetic first-stage failure before driver admission')
        destination = Path(args[args.index('--out') + 1])
        remote.dump(destination / 'training-receipt.json', {'task': task, 'status': 'completed', 'training_started': True,
                                                          'global_step': 2, 'synthetic_fixture_only': True})
        ledger = Path(args[args.index('--quota-ledger') + 1])
        value = json.loads(ledger.read_text())
        value['attempts'].append({'id': 'fixture-vision', 'task': 'vision', 'reserved_device_seconds': 3600,
                                  'allocated_gpus': 2, 'elapsed_wall_seconds': 0, 'status': 'completed'})
        remote.dump(ledger, value)
        return {'seconds': 0, 'returncode': 0}
    monkeypatch.setattr(remote, 'command', fake_command)
    result = remote.train_both(out, other_development_device_seconds=100, quota_observed_at=datetime.now(timezone.utc).isoformat())
    assert launched == ['router', 'vision']
    assert result['status'] == 'completed_with_failed_or_skipped_stages'
    assert result['tasks']['router']['status'] == 'failed' and result['tasks']['vision']['status'] == 'completed'
    assert result['retries_performed'] == 0 and result['paid_spend_eur'] == 0
    assert result['setup_seconds_max'] == 300 and result['stages_share_whole_job_time_budget']
    assert result['combined_training_device_seconds_max'] == 7200 and result['whole_job_hard_seconds'] == 3600
    ledger = json.loads((out / 'quota-ledger.json').read_text())
    assert sum(row['reserved_device_seconds'] for row in ledger['attempts']) == 7200
    assert json.loads((out / 'receipt.json').read_text())['ledger_sha256'] == remote.digest(out / 'quota-ledger.json')
