"""Remote CPU orchestration fixtures; never install, load or train a model."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import pytest

from tools import free_agent_training_remote as remote


def fixture_prior_ledger(tmp_path, monkeypatch):
    prior = tmp_path / 'prior-original.json'
    old = remote.initial_ledger({'free_quota_verified': True, 'other_development_device_seconds': 12570,
                                 'quota_observed_at': '2026-11-17T20:10:24+00:00'})
    old['attempts'] = [{'id': f'{task}-original', 'task': task, 'status': 'failed',
                        'reserved_device_seconds': 3600, 'allocated_gpus': 2, 'elapsed_wall_seconds': 42,
                        'receipt': {'global_step': None, 'retained_original_metadata': task}}
                       for task in remote.TASKS]
    # Explicit fixture-only pin. Production accepts only the actual V1 byte pin.
    prior.write_text(json.dumps(old, indent=2) + '\n', encoding='utf-8')
    monkeypatch.setattr(remote, 'PRIOR_LEDGER_SHA256', remote.digest(prior))
    return prior


def fixture_retry_ledgers(tmp_path, monkeypatch):
    original = fixture_prior_ledger(tmp_path, monkeypatch)
    repair = remote.initial_ledger({'free_quota_verified': True, 'other_development_device_seconds': 7300,
                                   'quota_observed_at': '2026-11-17T21:21:50+00:00'},
                                  profile='repair40', prior_training_ledger=original)
    repair['attempts'] = [{'id': f'{task}-repair', 'task': task, 'status': 'failed',
                           'execution_profile': 'repair40', 'reserved_device_seconds': 2400,
                           'allocated_gpus': 2, 'elapsed_wall_seconds': 60, 'receipt': {'global_step': None}}
                          for task in remote.TASKS]
    path = tmp_path / 'repair-original.json'
    path.write_text(json.dumps(repair, indent=2) + '\n', encoding='utf-8')
    monkeypatch.setattr(remote, 'RETRY30_PRIOR_LEDGER_SHA256', remote.digest(path))
    return path, original


def fixture_completed_retry(tmp_path, monkeypatch):
    repair, original = fixture_retry_ledgers(tmp_path, monkeypatch)
    retry = remote.initial_ledger({'free_quota_verified': True, 'other_development_device_seconds': 10656,
                                  'quota_observed_at': '2026-11-17T23:36:56+00:00'}, profile='retry30',
                                 prior_training_ledger=repair, original_training_ledger=original)
    retry['attempts'] = [{'id': f'{task}-pilot', 'task': task, 'status': 'completed', 'execution_profile': 'retry30',
                         'reserved_device_seconds': 1800, 'allocated_gpus': 2, 'elapsed_wall_seconds': 400,
                         'receipt': {'global_step': 7 if task == 'router' else 9}} for task in remote.TASKS]
    path = tmp_path / 'retry-completed.json'
    remote.dump(path, retry)
    monkeypatch.setattr(remote, 'SCHEMAFULL_PRIOR_LEDGER_SHA256', remote.digest(path))
    return path, repair, original


def test_schemafull_reserves_one_job_peer_and_evaluation_without_double_charging_history(tmp_path, monkeypatch):
    retry, repair, original = fixture_completed_retry(tmp_path, monkeypatch)
    attestation = remote.quota_attestation(datetime.now(timezone.utc).isoformat(), 14000,
                                          profile='schemafull', other_open_seconds=10200)
    ledger = remote.initial_ledger(attestation, profile='schemafull', task='vision', prior_training_ledger=retry,
                                   repair_training_ledger=repair, original_training_ledger=original, other_open_seconds=10200)
    assert ledger['development_device_seconds_max'] == 43200 and ledger['reserved_final_device_seconds'] == 7200
    assert len(ledger['history']['attempts']) == 6 and ledger['history']['reserved_device_seconds'] == 15600
    assert ledger['accounting']['closed_actual_device_seconds'] + ledger['accounting']['other_open_reserved_device_seconds'] + ledger['training_device_seconds_max'] == 30800
    limits = remote.profile_limits('schemafull')
    assert limits['setup'] + limits['child'] + remote.FINALIZE_SECONDS == limits['soft']
    assert limits['hard'] == 3300 and limits['reservation'] == 6600
    # Actual prior matched-GPU setup took246.47s: include it inside the same
    # allocation instead of failing before any optimizer work or hiding warmup.
    assert 246.47 < limits['setup'] == 300
    assert remote.stage_timeout(limits['setup'], profile='schemafull') == 2940
    with pytest.raises(ValueError):
        remote.quota_attestation(datetime.now(timezone.utc).isoformat(), 30000, profile='schemafull', other_open_seconds=10200)
    with pytest.raises(ValueError):
        remote.initial_ledger(attestation, profile='schemafull', prior_training_ledger=retry,
                              repair_training_ledger=repair, original_training_ledger=original, other_open_seconds=10200)


def test_schemafull_single_task_wrapper_uses_real_driver_reservation_and_preserves_raw_lineage(tmp_path, monkeypatch):
    from tools import free_agent_train as train
    retry, repair, original = fixture_completed_retry(tmp_path, monkeypatch)
    monkeypatch.setattr(train, 'SCHEMAFULL_PRIOR_LEDGER_SHA256', remote.digest(retry))
    monkeypatch.setattr(train, 'RETRY30_PRIOR_LEDGER_SHA256', remote.digest(repair))
    monkeypatch.setattr(train, 'REPAIR40_PRIOR_LEDGER_SHA256', remote.digest(original))
    monkeypatch.setenv(remote.PROFILE_ENV, 'schemafull')
    inputs = fixture_inputs(tmp_path)
    for task, proof_path in inputs[3].items():
        proof = json.loads(proof_path.read_text())
        proof['execution_profile'] = 'schemafull'
        proof['binding']['configuration_sha256'] = train.identity(train.config(task))
        remote.dump(proof_path, proof)
    out = tmp_path / 'single-result'
    out.mkdir()
    monkeypatch.setattr(remote, 'guard', lambda: None)
    monkeypatch.setattr(remote, 'private_output', lambda unused: out)
    monkeypatch.setattr(remote, 'discover_inputs', lambda: inputs)
    monkeypatch.setattr(remote, 'gpu_snapshot', lambda: ['Tesla T4 fixture'] * 2)
    monkeypatch.setattr(remote, 'verify_wheelhouse', lambda unused: {'synthetic_fixture': True})
    monkeypatch.setattr(remote, 'python311', lambda unused: Path('/fixture/python311'))
    launched = []
    def fake_command(args, log, **kwargs):
        args = list(map(str, args))
        log.write_text('Synthetic orchestration fixture, no model process executed')
        if '--task' in args:
            task = args[args.index('--task') + 1]
            launched.append(task)
            assert task == 'router' and kwargs['timeout'] <= 2940
            ledger = Path(args[args.index('--quota-ledger') + 1])
            attempt = train.reserve_attempt(ledger, task, '8' * 64, 2)
            train.finish_attempt(ledger, attempt['id'], 'completed', 100, {'global_step': 2})
            destination = Path(args[args.index('--out') + 1])
            remote.dump(destination / 'training-receipt.json', {'task': task, 'status': 'completed',
                        'global_step': 2, 'training_started': True, 'synthetic_fixture_only': True})
        return {'returncode': 0, 'seconds': 0}
    monkeypatch.setattr(remote, 'command', fake_command)
    receipt = remote.train_both(out, execution_profile='schemafull', task='router', closed_actual_device_seconds=14000,
                                other_open_device_seconds=10200, quota_observed_at=datetime.now(timezone.utc).isoformat(),
                                prior_training_ledger=retry, repair_training_ledger=repair, original_training_ledger=original)
    assert launched == ['router'] and receipt['status'] == 'completed_task'
    assert receipt['historical_attempts_retained'] == 6 and receipt['combined_development_reserved_device_seconds'] == 30800
    for name, source in (('prior-retry-ledger.json', retry), ('prior-repair-ledger.json', repair), ('prior-training-ledger.json', original)):
        assert (out / name).read_bytes() == source.read_bytes()
    ledger = json.loads((out / 'quota-ledger.json').read_text())
    assert len(ledger['attempts']) == 1 and len(ledger['history']['attempts']) == 6
    with pytest.raises(ValueError, match='single declared task'):
        train.reserve_attempt(out / 'quota-ledger.json', 'vision', '9' * 64, 2)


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


def test_repair40_profile_and_cli_require_explicit_matching_environment_and_prior(monkeypatch):
    monkeypatch.delenv(remote.PROFILE_ENV, raising=False)
    assert remote.validate_profile('default')['hard'] == 3600
    with pytest.raises(ValueError, match='must match'):
        remote.validate_profile('repair40')
    monkeypatch.setenv(remote.PROFILE_ENV, 'repair40')
    assert remote.validate_profile('repair40') == {'setup': 300, 'child': 1020, 'soft': 2370,
                                                  'hard': 2400, 'reservation': 2400, 'training': 4800, 'historical': 7200}
    assert remote.child_environment(profile='repair40')[remote.PROFILE_ENV] == 'repair40'
    with pytest.raises(ValueError, match='must match'):
        remote.child_environment()
    with pytest.raises(ValueError, match='Unknown'):
        remote.profile_limits('repair41')
    base = ['--out', '/kaggle/working/repair', '--other-development-device-seconds', '7300',
            '--quota-observed-at', '2026-11-17T20:10:24Z']
    for extra in (['--execution-profile', 'repair40'], ['--prior-training-ledger', '/fixture/old.json']):
        with pytest.raises(SystemExit):
            remote.cli(base + extra)
    args = remote.cli(base + ['--execution-profile', 'repair40', '--prior-training-ledger', '/fixture/old.json'])
    assert args.execution_profile == 'repair40'


def test_repair40_shared_wall_and_fresh_accounting_preserve_historical_and_final_reserves():
    now = datetime(2026, 11, 17, 22, 0, tzinfo=timezone.utc)
    quota = remote.quota_attestation(now.isoformat(), 7300, now=now, profile='repair40')
    assert quota['other_development_device_seconds'] + 7200 + 4800 == 19300
    assert remote.stage_timeout(300, profile='repair40') == 1020
    assert remote.stage_timeout(300 + 1020, profile='repair40') == 1020
    assert 300 + 1020 + 1020 + remote.FINALIZE_SECONDS == 2370
    assert remote.stage_timeout(2370, profile='repair40') == 0
    for other in (9601, -1, True):
        with pytest.raises(ValueError):
            remote.quota_attestation(now.isoformat(), other, now=now, profile='repair40')


def test_repair40_original_bytes_pin_and_failed_history_are_mandatory(tmp_path, monkeypatch):
    assert remote.PRIOR_LEDGER_SHA256 == '59a6eda4d93ddc0e2f02c8a013b85fb576fe05a5560ca59f13eb43aaefd110a0'
    prior = fixture_prior_ledger(tmp_path, monkeypatch)
    original = prior.read_bytes()
    history = remote.prior_history(prior)
    assert history['source_ledger_sha256'] == remote.digest(prior)
    assert history['attempts'] == json.loads(original)['attempts']
    assert sum(row['reserved_device_seconds'] for row in history['attempts']) == 7200
    prior.write_bytes(original + b' ')
    with pytest.raises(ValueError, match='SHA256'):
        remote.prior_history(prior)
    prior.write_bytes(original)
    broken = json.loads(original)
    broken['attempts'][0]['receipt']['global_step'] = 1
    remote.dump(prior, broken)
    monkeypatch.setattr(remote, 'PRIOR_LEDGER_SHA256', remote.digest(prior))
    with pytest.raises(ValueError, match='zero-step'):
        remote.prior_history(prior)
    with pytest.raises(ValueError, match='requires'):
        remote.initial_ledger({}, profile='repair40')


def test_repair40_retains_both_new_failures_and_refuses_history_tamper(tmp_path, monkeypatch):
    prior = fixture_prior_ledger(tmp_path, monkeypatch)
    sidecar = tmp_path / 'prior-training-ledger.json'
    sidecar.write_bytes(prior.read_bytes())
    path = tmp_path / 'ledger.json'
    remote.dump(path, remote.initial_ledger({'other_development_device_seconds': 7300},
                                           profile='repair40', prior_training_ledger=prior))
    for task in remote.TASKS:
        row = remote.retained_reservation(path, task, 50, 'failed', 'a' * 64, profile='repair40')
        assert row['reserved_device_seconds'] == 2400
    ledger = json.loads(path.read_text())
    assert len(ledger['attempts']) + len(ledger['history']['attempts']) == 4
    assert sum(row['reserved_device_seconds'] for row in ledger['attempts']) == 4800
    assert ledger['history']['attempts'] == json.loads(prior.read_text())['attempts']
    assert json.loads(sidecar.read_text())['other_development_device_seconds'] == 12570
    assert ledger['other_development_device_seconds'] == 7300
    ledger['history']['attempts'][0]['status'] = 'refunded'
    remote.dump(path, ledger)
    with pytest.raises(RuntimeError, match='history changed'):
        remote.retained_reservation(path, 'router', 51, 'failed', 'a' * 64, profile='repair40')


def test_repair40_outer_failure_remains_compatible_with_real_driver_second_admission(tmp_path, monkeypatch):
    from tools import free_agent_train as driver
    monkeypatch.setenv(remote.PROFILE_ENV, 'repair40')
    prior = fixture_prior_ledger(tmp_path, monkeypatch)
    monkeypatch.setattr(driver, 'REPAIR40_PRIOR_LEDGER_SHA256', remote.digest(prior))
    (tmp_path / 'prior-training-ledger.json').write_bytes(prior.read_bytes())
    ledger_path = tmp_path / 'ledger.json'
    remote.dump(ledger_path, remote.initial_ledger(
        {'free_quota_verified': True, 'other_development_device_seconds': 7300,
         'quota_observed_at': '2026-11-17T22:00:00+00:00'},
        profile='repair40', prior_training_ledger=prior))
    # Router fails before reserve_attempt; wrapper must retain its reservation
    # in a format the actual vision driver accepts, without refunding it.
    fallback = remote.retained_reservation(ledger_path, 'router', 10, 'failed', 'a' * 64, profile='repair40')
    assert fallback['execution_profile'] == 'repair40' and fallback['driver_admission_completed'] is False
    vision = driver.reserve_attempt(ledger_path, 'vision', 'b' * 64, 2)
    assert vision['execution_profile'] == 'repair40' and vision['reserved_device_seconds'] == 2400
    driver.finish_attempt(ledger_path, vision['id'], 'failed', 5, {'global_step': None})
    remote.retained_reservation(ledger_path, 'vision', 6, 'failed', 'b' * 64, profile='repair40')
    result = json.loads(ledger_path.read_text())
    assert len(result['attempts']) == 2 and len(result['history']['attempts']) == 2
    assert sum(row['reserved_device_seconds'] for row in result['attempts']) == 4800
    assert result['history']['attempts'] == json.loads(prior.read_text())['attempts']
    assert (tmp_path / 'prior-training-ledger.json').read_bytes() == prior.read_bytes()
    with pytest.raises(ValueError, match='At most one'):
        driver.reserve_attempt(ledger_path, 'router', 'c' * 64, 2)


@pytest.mark.parametrize('profile', ['repair40', 'retry30'])
def test_repair40_requires_profile_bound_cpu_admission_before_any_model_stage(tmp_path, monkeypatch, profile):
    from tools.free_agent_train import config, identity
    monkeypatch.setenv(remote.PROFILE_ENV, profile)
    data, wheels, models, proofs = fixture_inputs(tmp_path)
    with pytest.raises(ValueError, match='fresh CPU admission'):
        remote.verify_cpu_proofs(data, wheels, models, proofs, profile=profile)
    for task in remote.TASKS:
        proof = json.loads(proofs[task].read_text())
        proof['execution_profile'] = profile
        proof['binding']['configuration_sha256'] = identity(config(task))
        remote.dump(proofs[task], proof)
    assert remote.verify_cpu_proofs(data, wheels, models, proofs, profile=profile)['cpu_admissions']['router']['examples_scanned'] == 2
    proof['binding']['configuration_sha256'] = '0' * 64
    remote.dump(proofs[task], proof)
    with pytest.raises(ValueError, match='fresh CPU admission'):
        remote.verify_cpu_proofs(data, wheels, models, proofs, profile=profile)


def test_retry30_explicit_cli_environment_and_closed_actual_budget_isolate_old_profiles(monkeypatch):
    monkeypatch.setenv(remote.PROFILE_ENV, 'retry30')
    limits = remote.validate_profile('retry30')
    assert limits == {'setup': 300, 'child': 720, 'soft': 1770, 'hard': 1800,
                      'reservation': 1800, 'training': 3600, 'historical': 12000}
    assert remote.stage_timeout(300, profile='retry30') == 720
    assert remote.stage_timeout(300 + 720, profile='retry30') == 720
    assert 300 + 720 + 720 + remote.FINALIZE_SECONDS == 1770
    base = ['--out', '/kaggle/working/retry', '--quota-observed-at', '2026-11-18T00:00:00Z']
    retry = ['--execution-profile', 'retry30', '--closed-actual-device-seconds', '10656',
             '--prior-training-ledger', '/fixture/repair.json', '--original-training-ledger', '/fixture/original.json']
    assert remote.cli(base + retry).closed_actual_device_seconds == 10656
    for args in (base + retry + ['--other-development-device-seconds', '0'],
                 base + retry[:-2], base + retry[:2], base + retry[2:],
                 base + ['--closed-actual-device-seconds', '10656']):
        with pytest.raises(SystemExit):
            remote.cli(args)
    for old in ('default', 'repair40'):
        with pytest.raises(ValueError, match='must match'):
            remote.validate_profile(old)
    now = datetime(2026, 11, 18, tzinfo=timezone.utc)
    quota = remote.quota_attestation(now.isoformat(), 10656, now=now, profile='retry30')
    assert quota['other_development_device_seconds'] + limits['training'] == 14256
    for invalid in (10655, 18001, True):
        with pytest.raises(ValueError):
            remote.quota_attestation(now.isoformat(), invalid, now=now, profile='retry30')
    for timestamp in ((now - timedelta(hours=2)).isoformat(), (now + timedelta(seconds=1)).isoformat()):
        with pytest.raises(ValueError):
            remote.quota_attestation(timestamp, 10656, now=now, profile='retry30')


def test_retry30_raw_lineage_all_four_rows_and_explicit_actual_basis(tmp_path, monkeypatch):
    assert remote.RETRY30_PRIOR_LEDGER_SHA256 == '0d13a77346af3d856c1f5362de7ffcbebf6b35e6666a2558aa4035f475edc34e'
    repair, original = fixture_retry_ledgers(tmp_path, monkeypatch)
    ledger = remote.initial_ledger({'other_development_device_seconds': 10656}, profile='retry30',
                                  prior_training_ledger=repair, original_training_ledger=original)
    history = ledger['history']
    assert history['attempts'] == json.loads(original.read_text())['attempts'] + json.loads(repair.read_text())['attempts']
    assert len(history['attempts']) == 4 and sum(row['reserved_device_seconds'] for row in history['attempts']) == 12000
    assert history['source_ledger_path'] == 'prior-repair-ledger.json'
    assert history['original_ledger_path'] == 'prior-training-ledger.json'
    assert ledger['accounting']['historical_cost_already_in_global_actual'] is True
    assert ledger['accounting']['released_unused_reservation'] is True
    assert ledger['accounting']['authorization'] == 'explicit_owner_retry30_after_four_failed_attempts'
    assert ledger['reserved_final_device_seconds'] == 7200
    raw = repair.read_bytes()
    repair.write_bytes(raw + b' ')
    with pytest.raises(ValueError, match='SHA256'):
        remote.retry_history(repair, original)
    repair.write_bytes(raw)
    original.write_bytes(original.read_bytes() + b' ')
    with pytest.raises(ValueError, match='SHA256'):
        remote.retry_history(repair, original)


def test_retry30_fallback_real_driver_reserve_preserves_six_attempt_lifetime_and_no_double_charge(tmp_path, monkeypatch):
    from tools import free_agent_train as driver
    monkeypatch.setenv(remote.PROFILE_ENV, 'retry30')
    repair, original = fixture_retry_ledgers(tmp_path, monkeypatch)
    monkeypatch.setattr(driver, 'REPAIR40_PRIOR_LEDGER_SHA256', remote.digest(original))
    monkeypatch.setattr(driver, 'RETRY30_PRIOR_LEDGER_SHA256', remote.digest(repair))
    (tmp_path / 'prior-repair-ledger.json').write_bytes(repair.read_bytes())
    (tmp_path / 'prior-training-ledger.json').write_bytes(original.read_bytes())
    ledger_path = tmp_path / 'ledger.json'
    remote.dump(ledger_path, remote.initial_ledger(
        {'free_quota_verified': True, 'other_development_device_seconds': 10656,
         'quota_observed_at': '2026-11-18T00:00:00+00:00'},
        profile='retry30', prior_training_ledger=repair, original_training_ledger=original))
    fallback = remote.retained_reservation(ledger_path, 'router', 10, 'failed', 'a' * 64, profile='retry30')
    assert fallback['execution_profile'] == 'retry30' and fallback['reserved_device_seconds'] == 1800
    # This must succeed despite 12,000 past reservations: their actual cost is
    # already inside 10,656. Adding both again would incorrectly exceed 21,600.
    vision = driver.reserve_attempt(ledger_path, 'vision', 'b' * 64, 2)
    assert vision['reserved_device_seconds'] == 1800 and vision['execution_profile'] == 'retry30'
    driver.finish_attempt(ledger_path, vision['id'], 'failed', 5, {'global_step': None})
    remote.retained_reservation(ledger_path, 'vision', 6, 'failed', 'b' * 64, profile='retry30')
    ledger = json.loads(ledger_path.read_text())
    assert len(ledger['attempts']) + len(ledger['history']['attempts']) == 6
    assert sum(row['reserved_device_seconds'] for row in ledger['attempts']) == 3600
    assert ledger['accounting']['closed_actual_device_seconds'] + ledger['training_device_seconds_max'] == 14256
    assert ledger['history']['attempts'] == json.loads(original.read_text())['attempts'] + json.loads(repair.read_text())['attempts']
    assert (tmp_path / 'prior-repair-ledger.json').read_bytes() == repair.read_bytes()
    assert (tmp_path / 'prior-training-ledger.json').read_bytes() == original.read_bytes()
    with pytest.raises(ValueError):
        driver.reserve_attempt(ledger_path, 'router', 'c' * 64, 2)
    for mutation in ('authorization', 'history', 'final_reserve', 'actual_cap', 'identity_reuse'):
        changed = json.loads(json.dumps(ledger))
        if mutation == 'authorization':
            changed['accounting']['authorization'] = ''
        elif mutation == 'history':
            changed['history']['attempts'].pop()
        elif mutation == 'final_reserve':
            changed['reserved_final_device_seconds'] = 0
        elif mutation == 'actual_cap':
            changed['other_development_device_seconds'] = 18001
        else:
            changed['attempts'][0]['id'] = changed['history']['attempts'][0]['id']
        remote.dump(ledger_path, changed)
        with pytest.raises((RuntimeError, ValueError)):
            remote.retained_reservation(ledger_path, 'vision', 7, 'failed', 'b' * 64, profile='retry30')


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


@pytest.mark.parametrize('profile', ['default', 'repair40', 'retry30'])
def test_router_failure_preserves_receipts_and_runs_vision_once_in_same_allocation(tmp_path, monkeypatch, profile):
    from tools.free_agent_train import config, identity
    monkeypatch.setenv(remote.PROFILE_ENV, profile)
    limits = remote.profile_limits(profile)
    inputs = fixture_inputs(tmp_path)
    original = None
    if profile == 'retry30':
        prior, original = fixture_retry_ledgers(tmp_path, monkeypatch)
    else:
        prior = fixture_prior_ledger(tmp_path, monkeypatch) if profile == 'repair40' else None
    if prior:
        for task, proof_path in inputs[3].items():
            proof = json.loads(proof_path.read_text())
            proof['execution_profile'] = profile
            proof['binding']['configuration_sha256'] = identity(config(task))
            remote.dump(proof_path, proof)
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
        assert kwargs['timeout'] <= limits['child']
        assert kwargs['env'][remote.PROFILE_ENV] == profile
        if task == 'router':
            raise RuntimeError('Synthetic first-stage failure before driver admission')
        destination = Path(args[args.index('--out') + 1])
        remote.dump(destination / 'training-receipt.json', {'task': task, 'status': 'completed', 'training_started': True,
                                                          'global_step': 2, 'synthetic_fixture_only': True})
        ledger = Path(args[args.index('--quota-ledger') + 1])
        value = json.loads(ledger.read_text())
        value['attempts'].append({'id': 'fixture-vision', 'task': 'vision', 'reserved_device_seconds': limits['reservation'],
                                  'allocated_gpus': 2, 'elapsed_wall_seconds': 0, 'status': 'completed'})
        if profile != 'default':
            value['attempts'][-1]['execution_profile'] = profile
        remote.dump(ledger, value)
        return {'seconds': 0, 'returncode': 0}
    monkeypatch.setattr(remote, 'command', fake_command)
    accounting = {'closed_actual_device_seconds': 10656} if profile == 'retry30' else {'other_development_device_seconds': 7300}
    result = remote.train_both(out, **accounting,
                              quota_observed_at=datetime.now(timezone.utc).isoformat(),
                              execution_profile=profile, prior_training_ledger=prior, original_training_ledger=original)
    assert launched == ['router', 'vision']
    assert result['status'] == 'completed_with_failed_or_skipped_stages'
    assert result['tasks']['router']['status'] == 'failed' and result['tasks']['vision']['status'] == 'completed'
    assert result['retries_performed'] == 0 and result['paid_spend_eur'] == 0
    assert result['setup_seconds_max'] == 300 and result['stages_share_whole_job_time_budget']
    assert result['combined_training_device_seconds_max'] == limits['training'] and result['whole_job_hard_seconds'] == limits['hard']
    ledger = json.loads((out / 'quota-ledger.json').read_text())
    assert sum(row['reserved_device_seconds'] for row in ledger['attempts']) == limits['training']
    assert json.loads((out / 'receipt.json').read_text())['ledger_sha256'] == remote.digest(out / 'quota-ledger.json')
    if profile == 'repair40':
        assert (out / 'prior-training-ledger.json').read_bytes() == prior.read_bytes()
        assert ledger['history']['attempts'] == json.loads(prior.read_text())['attempts']
        assert result['combined_development_reserved_device_seconds'] == 19300
    elif profile == 'retry30':
        assert (out / 'prior-repair-ledger.json').read_bytes() == prior.read_bytes()
        assert (out / 'prior-training-ledger.json').read_bytes() == original.read_bytes()
        assert result['combined_development_reserved_device_seconds'] == 14256
        assert 'nontraining_development_device_seconds' not in result
        assert result['historical_attempts_retained'] == 4 and result['lifetime_attempts_max'] == 6
