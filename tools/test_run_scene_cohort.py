import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_matched_baseline_releases_unused_retry_reservations(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    runner=importlib.import_module('run_scene_cohort')
    ledger=tmp_path/'spend.sqlite3'
    monkeypatch.setenv('PLANPROOF_SCENE_SPEND_LEDGER',str(ledger))
    rates={'model':'test','max_call_eur':6,'input_eur_per_million':4,'output_eur_per_million':20}
    monkeypatch.setattr(runner,'HostedCompiler',lambda *args:SimpleNamespace(pricing=rates))
    class Transport:
        policy=SimpleNamespace(attempts=3)
        request_count=0
        def generate(self,fail=False):
            self.request_count+=1
            if fail:
                raise RuntimeError('synthetic failure')
            return SimpleNamespace(usage_metadata={'prompt_tokens':100,'completion_tokens':20})
    monkeypatch.setattr(runner.question_agent,'GeminiTransport',Transport)
    monkeypatch.setattr(runner.agent_pipeline,'specialist_service',lambda:None)
    runner.metered_legacy(SimpleNamespace(),tmp_path)
    transport=runner.question_agent.GeminiTransport()
    transport.generate()
    assert runner.SpendLedger(ledger).summary()['committed_upper_bound_eur']==pytest.approx(.0008)
    with pytest.raises(RuntimeError):
        transport.generate(fail=True)
    assert runner.SpendLedger(ledger).summary()['committed_upper_bound_eur']==pytest.approx(18.0008)
