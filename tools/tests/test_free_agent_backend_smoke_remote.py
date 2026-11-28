"""One-case regression scope/closure contracts; scripted remote CPU fixtures."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools import free_agent_backend_smoke_remote as smoke  # noqa: E402
REAL_WARMUP=smoke.language_warmup


@pytest.fixture(autouse=True)
def isolated_worker_environment(monkeypatch):
    monkeypatch.setattr(smoke,'language_warmup',lambda out:{'status':'completed','seconds':0})
    for name in ('PLANPROOF_AGENT_PROFILE','PLANPROOF_SCENE_OFFLINE','PLANPROOF_OPEN_MODEL',
                 'PLANPROOF_OPEN_MAX_TOKENS','PLANPROOF_OPEN_ENABLE_THINKING'):
        monkeypatch.setenv(name,smoke.os.environ.get(name,''))


def owned_packet(tmp_path,monkeypatch):
    data=tmp_path/'data'
    data.mkdir()
    source=data/'page.png'
    source.write_bytes(b'owned source identity; not decoded by scripted fixture')
    source_sha=smoke.digest(source)
    monkeypatch.setattr(smoke,'SOURCE_SHA256',source_sha)
    case={'id':smoke.CASE_ID,'source_sha256':source_sha,'kind':'read_text','unit':'text',
          'language':'en','split':smoke.evaluation.SPLIT,'scene_family':'cross','group_id':'owned-family-09-cross',
          'source_path':'page.png','question':'Read the independently authored identifier.'}
    projection=data/'inputs.jsonl'
    projection.write_text(json.dumps(case)+'\n')
    oracle=data/'oracle.jsonl'
    oracle.write_text(json.dumps({**case,'expected':{'abstain':False,'unit':'text','value':'007.40'}})+'\n')
    manifest={'schema':'planproof-owned-data-v1','generator':'owned-synthetic-scene-v1',
              'evaluation_input_paths':{smoke.evaluation.SPLIT:projection.name},
              'evaluation_paths':{smoke.evaluation.SPLIT:oracle.name},
              'files':{path.name:smoke.digest(path) for path in (source,projection,oracle)}}
    smoke.dump(data/'manifest.json',manifest)
    monkeypatch.setattr(smoke,'MANIFEST_SHA256',smoke.digest(data/'manifest.json'))
    return data,case


def test_fixed_single_case_selection_cannot_expand_or_switch_source(tmp_path,monkeypatch):
    data,case=owned_packet(tmp_path,monkeypatch)
    assert smoke.load_case(data)[0]==case
    assert smoke.select_one([{'id':'unrelated'},case])==case
    with pytest.raises(ValueError,match='one predeclared'):
        smoke.select_one([case,case])
    with pytest.raises(ValueError,match='binding'):
        smoke.select_one([{**case,'source_sha256':'f'*64}])
    with pytest.raises(ValueError,match='binding'):
        smoke.select_one([{**case,'kind':'count'}])
    (data/'page.png').write_bytes(b'changed')
    with pytest.raises(ValueError,match='content hash'):
        smoke.load_case(data)


@pytest.mark.parametrize('actual,status',[('007.40','passed'),(7.4,'diagnostic_failed')])
def test_worker_runs_exactly_one_case_and_closes_before_strict_text_oracle(tmp_path,monkeypatch,actual,status):
    data,case=owned_packet(tmp_path,monkeypatch)
    monkeypatch.setattr(smoke,'remote_guard',lambda:None)
    monkeypatch.setattr(smoke.evaluation,'imports',lambda:None)
    order=[]
    monkeypatch.setattr(smoke,'language_warmup',lambda out:order.append('warmup') or {'status':'completed'})
    monkeypatch.setattr(smoke.evaluation,'mixed_image_tool_smoke',lambda *args:order.append('wire') or {'status':'passed'})
    attempts=[]
    def attempt(selected,args,selection,out):
        attempts.append(selected)
        order.append('case')
        assert selected==case and args.serveralias=='Qwen3.5-9B'
        assert smoke.os.environ['PLANPROOF_OPEN_ENABLE_THINKING']=='false'
        return {'id':case['id'],'source_sha256':case['source_sha256'],'status':'completed','hosted_calls':0,
                'result':{'hosted_calls':0,'stop_reason':'answered','answer':{'status':'answered','answer':actual,'unit':'text'}}}
    monkeypatch.setattr(smoke.evaluation,'run_attempt',attempt)
    original=smoke.evaluation.score_closed
    def score(root,manifest,out,selected):
        order.append('oracle')
        assert (out/'predictions-closed.json').is_file()
        closure=json.loads((out/'predictions-closed.json').read_text())
        assert closure['oracle_opened'] is False and closure['case_count']==1
        assert smoke.digest(out/'predictions.jsonl')==closure['predictions_sha256']
        return original(root,manifest,out,selected)
    monkeypatch.setattr(smoke.evaluation,'score_closed',score)
    result=smoke.worker(data,tmp_path/'output')
    assert result['status']==status and len(attempts)==1 and result['case_attempts']==1
    assert result['consumed_engineering_case'] and result['fresh_accuracy_claim'] is False
    assert result['policy']['host_seconds']==120 and result['policy']['provider_attempt_seconds']==35
    assert result['original_answer_type']==type(actual).__name__
    assert order==['warmup','wire','case','oracle']


def test_failed_wire_gate_closes_one_unrun_slot_without_opening_oracle(tmp_path,monkeypatch):
    data,_=owned_packet(tmp_path,monkeypatch)
    monkeypatch.setattr(smoke,'remote_guard',lambda:None)
    monkeypatch.setattr(smoke.evaluation,'imports',lambda:None)
    monkeypatch.setattr(smoke.evaluation,'mixed_image_tool_smoke',lambda *args:{'status':'failed'})
    monkeypatch.setattr(smoke.evaluation,'run_attempt',lambda *args:pytest.fail('Must not run case'))
    monkeypatch.setattr(smoke.evaluation,'score_closed',lambda *args:pytest.fail('Must not open oracle'))
    result=smoke.worker(data,tmp_path/'output')
    assert result['status']=='adapter_gate_failed' and result['case_attempts']==0
    assert result['oracle_opened'] is False and result['prediction_closure']['case_count']==1


def test_interrupted_child_is_retained_without_oracle_or_second_case(tmp_path,monkeypatch):
    data,_=owned_packet(tmp_path,monkeypatch)
    monkeypatch.setattr(smoke,'remote_guard',lambda:None)
    monkeypatch.setattr(smoke.evaluation,'imports',lambda:None)
    monkeypatch.setattr(smoke.evaluation,'mixed_image_tool_smoke',lambda *args:{'status':'passed'})
    monkeypatch.setattr(smoke.evaluation,'run_attempt',lambda *args:(_ for _ in ()).throw(smoke.evaluation.EvaluationCancelled()))
    monkeypatch.setattr(smoke.evaluation,'score_closed',lambda *args:pytest.fail('Must not grade interrupted child'))
    result=smoke.worker(data,tmp_path/'output')
    assert result['status']=='failed' and result['error_type']=='EvaluationCancelled'
    assert result['case_attempts']==1 and result['oracle_opened'] is False
    assert result['prediction_closure']['case_count']==1


def test_fixed_protocol_has_no_new_baseline_or_training_attempt():
    assert smoke.FAMILY=='Qwen3.5-9B' and smoke.CASE_ID=='owned-family-09-cross-v0015-en-q5'
    assert smoke.WALL_CAP==510 and smoke.WORKER_CAP==390
    assert smoke.evaluation.CASE_TIMEOUT==150


def test_neutral_language_warmup_is_request_local_and_contains_no_scene_or_answer(tmp_path,monkeypatch):
    import httpx
    from types import SimpleNamespace
    seen=[]
    options=[]
    real_client=httpx.Client
    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200,json={'choices':[{'finish_reason':'length','message':{'content':'OK'}}],
            'usage':{'prompt_tokens':525,'completion_tokens':2,'total_tokens':527}})
    def client(**kwargs):
        options.append(kwargs)
        return real_client(**kwargs,transport=httpx.MockTransport(handler))
    monkeypatch.setattr(httpx,'Client',client)
    monkeypatch.setitem(sys.modules,'open_model_transport',SimpleNamespace(
        settings=lambda:('http://127.0.0.1:8080/v1',smoke.FAMILY),strict_json=json.loads))
    monkeypatch.setenv('PLANPROOF_OPEN_MAX_TOKENS','1024')
    receipt=REAL_WARMUP(tmp_path)
    body=seen[0]
    assert len(seen)==1 and body['max_tokens']==2 and body['temperature']==0
    assert body['chat_template_kwargs']=={'enable_thinking':False}
    assert body['messages']==[{'role':'user','content':smoke.NEUTRAL_WARMUP_TEXT}]
    assert body['messages'][0]['content'].split().count('neutral')==512
    assert smoke.CASE_ID not in json.dumps(body) and '10.01' not in json.dumps(body)
    assert 'tools' not in body and 'image_url' not in json.dumps(body)
    assert options[0]['trust_env'] is False and options[0]['follow_redirects'] is False
    assert options[0]['timeout'].read==110 and smoke.os.environ['PLANPROOF_OPEN_MAX_TOKENS']=='1024'
    assert receipt['accuracy_gate'] is False and receipt['usage']['completion_tokens']==2


def test_shared_deadline_preserves_case_budget_or_refuses_before_case(tmp_path,monkeypatch):
    data,_=owned_packet(tmp_path,monkeypatch)
    monkeypatch.setattr(smoke,'remote_guard',lambda:None)
    monkeypatch.setattr(smoke.evaluation,'imports',lambda:None)
    clock=[0.0]
    monkeypatch.setattr(smoke.time,'monotonic',lambda:clock[0])
    def warmup(out):
        clock[0]+=100
        return {'status':'completed'}
    def wire(*args):
        clock[0]+=100
        return {'status':'passed'}
    monkeypatch.setattr(smoke,'language_warmup',warmup)
    monkeypatch.setattr(smoke.evaluation,'mixed_image_tool_smoke',wire)
    monkeypatch.setattr(smoke.evaluation,'run_attempt',lambda *args:pytest.fail('Full150s case allowance no longer fits'))
    result=smoke.worker(data,tmp_path/'output',worker_seconds=300)
    assert result['status']=='failed' and result['error_type']=='TimeoutError'
    assert result['case_attempts']==0 and result['oracle_opened'] is False
    assert result['policy']['provider_attempt_seconds']==35 and result['policy']['host_seconds']==120


def test_cancelled_language_warmup_never_runs_wire_or_case(tmp_path,monkeypatch):
    data,_=owned_packet(tmp_path,monkeypatch)
    monkeypatch.setattr(smoke,'remote_guard',lambda:None)
    monkeypatch.setattr(smoke.evaluation,'imports',lambda:None)
    monkeypatch.setattr(smoke,'language_warmup',lambda *args:(_ for _ in ()).throw(smoke.evaluation.EvaluationCancelled()))
    monkeypatch.setattr(smoke.evaluation,'mixed_image_tool_smoke',lambda *args:pytest.fail('Warmup cancelled'))
    monkeypatch.setattr(smoke.evaluation,'run_attempt',lambda *args:pytest.fail('No case may follow cancellation'))
    result=smoke.worker(data,tmp_path/'output')
    assert result['status']=='failed' and result['error_type']=='EvaluationCancelled'
    assert result['case_attempts']==0 and result['oracle_opened'] is False
