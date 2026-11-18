"""Paired text-ID protocol fixtures; no model, GPU or real case inference."""
from copy import deepcopy
import json

import pytest

from tools import free_agent_text_evidence_remote as pair


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch):
    for name in ('PLANPROOF_AGENT_PROFILE','PLANPROOF_SCENE_OFFLINE','PLANPROOF_OPEN_MODEL',
                 'PLANPROOF_OPEN_MAX_TOKENS','PLANPROOF_OPEN_ENABLE_THINKING',pair.FEATURE_ENV):
        monkeypatch.setenv(name,pair.os.environ.get(name,''))
    monkeypatch.setattr(pair,'remote_guard',lambda:None)
    monkeypatch.setattr(pair.evaluation,'imports',lambda:None)
    monkeypatch.setattr(pair.smoke,'language_warmup',lambda out:{'status':'completed'})
    monkeypatch.setattr(pair.evaluation,'mixed_image_tool_smoke',lambda *args:{'status':'passed'})


def owned_packet(tmp_path,monkeypatch,expected='004.70'):
    data=tmp_path/'data'
    data.mkdir()
    image=data/'page.png'
    image.write_bytes(b'owned fixture identity, not a decoded model input')
    image_sha=pair.digest(image)
    monkeypatch.setattr(pair.smoke,'SOURCE_SHA256',image_sha)
    raw={'id':pair.smoke.CASE_ID,'source_sha256':image_sha,'kind':'read_text','unit':'text',
         'language':'en','split':pair.evaluation.SPLIT,'group_id':'owned-family-09-cross','scene_family':'cross',
         'source_path':'page.png','question':'Read the room number in region [120.0,80.0,260.0,140.0].'}
    inputs=data/'inputs.jsonl'
    inputs.write_text(json.dumps(raw)+'\n')
    oracle=data/'oracle.jsonl'
    oracle.write_text(json.dumps({**raw,'expected':{'abstain':False,'unit':'text','value':expected}})+'\n')
    manifest={'schema':'planproof-owned-data-v1','generator':'owned-synthetic-scene-v1',
        'evaluation_input_paths':{pair.evaluation.SPLIT:inputs.name},
        'evaluation_paths':{pair.evaluation.SPLIT:oracle.name},
        'files':{p.name:pair.digest(p) for p in (image,inputs,oracle)}}
    pair.dump(data/'manifest.json',manifest)
    monkeypatch.setattr(pair.smoke,'MANIFEST_SHA256',pair.digest(data/'manifest.json'))
    return data,raw,manifest


def completion(case,value,enabled,*,evidence=False):
    identity='T-independent-1'
    answer={'status':'answered','answer':value,'unit':'text','citations':[{'image_id':'crop-1','bbox':[1,1,8,8]}]}
    if evidence:
        answer['text_evidence_id']=identity
    return {'id':case['id'],'source_sha256':case['source_sha256'],'status':'completed','hosted_calls':0,
        'result':{'stop_reason':'answered','hosted_calls':0,'text_evidence_finalization_enabled':enabled,
            'answer':answer,'tool_trace':[{'result':{'text_evidence':[{'text_evidence_id':identity,'text':value}]}}]
                if evidence else []}}


def test_new_protocol_clarifies_same_source_input_without_mutating_old_question(tmp_path,monkeypatch):
    data,raw,_=owned_packet(tmp_path,monkeypatch)
    before=deepcopy(raw)
    original,case,_,selected=pair.select_pair(data,tmp_path/'selected')
    assert case['question']=='Read the room number in region [120.0,80.0,260.0,140.0] (normalized 0..1000).'
    assert raw==before==original==pair.smoke.load_case(data)[0]
    assert case['source_path']==raw['source_path'] and case['source_sha256']==raw['source_sha256']
    assert 'expected' not in selected.read_text() and '004.70' not in selected.read_text()
    assert json.loads(selected.read_text())['old_raw_question_scores_unchanged']
    with pytest.raises(ValueError):
        pair.clarify_case({**raw,'question':'Read an arbitrary selected room.'})


def test_paired_workers_get_identical_clarified_inputs_and_close_both_before_oracle(tmp_path,monkeypatch):
    data,raw,_=owned_packet(tmp_path,monkeypatch)
    order=[]
    seen=[]
    monkeypatch.setattr(pair.smoke,'language_warmup',lambda out:order.append('neutral') or {'status':'completed'})
    monkeypatch.setattr(pair.evaluation,'mixed_image_tool_smoke',lambda *args:order.append('wire') or {'status':'passed'})
    def attempt(case,args,selection,out):
        enabled=pair.os.environ[pair.FEATURE_ENV]=='true'
        order.append('on' if enabled else 'off')
        seen.append((deepcopy(case),str(selection),pair.os.environ[pair.FEATURE_ENV]))
        assert case==json.loads(selection.read_text())['cases'][0]
        assert case['question'].endswith('(normalized 0..1000).')
        assert pair.os.environ['PLANPROOF_OPEN_MAX_TOKENS']=='1024'
        assert pair.os.environ['PLANPROOF_OPEN_ENABLE_THINKING']=='false'
        return completion(case,'004.70' if enabled else 4.7,enabled,evidence=enabled)
    monkeypatch.setattr(pair.evaluation,'run_attempt',attempt)
    real_score=pair.score_pair
    def score(*args):
        order.append('oracle')
        out=args[2]
        closure=json.loads((out/'predictions-closed.json').read_text())
        assert closure['attempt_slots']==2 and closure['case_attempts']==2 and not closure['oracle_opened']
        assert pair.digest(out/'predictions.jsonl')==closure['predictions_sha256']
        return real_score(*args)
    monkeypatch.setattr(pair,'score_pair',score)
    result=pair.worker(data,tmp_path/'out')
    assert result['status']=='diagnostic_completed' and result['strict_matches']==1 and result['case_attempts']==2
    assert seen[0][:2]==seen[1][:2] and [item[2] for item in seen]==['false','true']
    assert seen[0][0]['question']!=raw['question']
    assert order==['neutral','wire','off','on','oracle']
    grades=json.loads((tmp_path/'out/strict-paired-text-diagnostic.json').read_text())['grades']
    assert not grades[0]['strict_string_value_match'] and grades[1]['strict_string_value_match']
    assert grades[1]['selected_registered_literal'] and not grades[0]['selected_registered_literal']
    assert not result['qualified'] and result['policy']['host_seconds']==120 and result['policy']['provider_attempt_seconds']==35


@pytest.mark.parametrize('answer,matched', [('"004.70"',False),('004.70',True),(' 004.70 ',False),(4.7,False)])
def test_strict_pair_keeps_quotes_zeros_and_whitespace_significant(tmp_path,monkeypatch,answer,matched):
    data,raw,manifest=owned_packet(tmp_path,monkeypatch)
    _,case,_,_=pair.select_pair(data,tmp_path/'out')
    rows=[{**completion(case,answer,condition=='feature_on'),'condition':condition,'case_attempted':True}
          for condition in pair.CONDITIONS]
    pair.close_pair(tmp_path/'out',case,rows)
    score=pair.score_pair(data,manifest,tmp_path/'out',raw,case)
    assert [grade['strict_string_value_match'] for grade in score['grades']]==[matched,matched]


def test_exception_in_first_condition_retained_and_second_still_runs(tmp_path,monkeypatch):
    data,_,_=owned_packet(tmp_path,monkeypatch)
    def attempt(case,*args):
        if pair.os.environ[pair.FEATURE_ENV]=='false':
            raise ValueError('Independent scripted invalid invocation')
        return completion(case,'004.70',True)
    monkeypatch.setattr(pair.evaluation,'run_attempt',attempt)
    result=pair.worker(data,tmp_path/'out')
    rows=[json.loads(line) for line in (tmp_path/'out/predictions.jsonl').read_text().splitlines()]
    assert result['case_attempts']==2 and result['oracle_opened']
    assert rows[0]['status']=='failed' and rows[1]['status']=='completed'


@pytest.mark.parametrize('cancel_at',['warmup','wire','case'])
def test_cancellation_closes_all_slots_and_never_opens_oracle(tmp_path,monkeypatch,cancel_at):
    data,_,_=owned_packet(tmp_path,monkeypatch)
    def cancel(*args): raise pair.evaluation.EvaluationCancelled()
    if cancel_at=='warmup':
        monkeypatch.setattr(pair.smoke,'language_warmup',cancel)
    elif cancel_at=='wire':
        monkeypatch.setattr(pair.evaluation,'mixed_image_tool_smoke',cancel)
    else:
        monkeypatch.setattr(pair.evaluation,'run_attempt',cancel)
    monkeypatch.setattr(pair,'score_pair',lambda *args:pytest.fail('Oracle opened despite cancellation'))
    result=pair.worker(data,tmp_path/'out')
    assert result['status']=='failed' and not result['oracle_opened']
    assert result['prediction_closure']['attempt_slots']==2
    assert result['prediction_closure']['case_attempts']==(1 if cancel_at=='case' else 0)


def test_failed_wire_and_insufficient_budget_refuse_inference(tmp_path,monkeypatch):
    data,_,_=owned_packet(tmp_path,monkeypatch)
    monkeypatch.setattr(pair.evaluation,'mixed_image_tool_smoke',lambda *args:{'status':'failed'})
    monkeypatch.setattr(pair.evaluation,'run_attempt',lambda *args:pytest.fail('Wire failed'))
    result=pair.worker(data,tmp_path/'wire')
    assert result['status']=='adapter_gate_failed' and result['case_attempts']==0 and not result['oracle_opened']
    result=pair.worker(data,tmp_path/'short',worker_seconds=1)
    assert result['status']=='failed' and result['case_attempts']==0


def test_postclosure_mutation_rejected_before_gold_and_duplicate_conditions_refused(tmp_path,monkeypatch):
    data,raw,manifest=owned_packet(tmp_path,monkeypatch)
    _,case,_,_=pair.select_pair(data,tmp_path/'out')
    rows=[{**completion(case,'004.70',condition=='feature_on'),'condition':condition,'case_attempted':True}
          for condition in pair.CONDITIONS]
    with pytest.raises(ValueError,match='Duplicate'):
        pair.close_pair(tmp_path/'out',case,[rows[0],rows[0]])
    pair.close_pair(tmp_path/'out',case,rows)
    with (tmp_path/'out/predictions.jsonl').open('a') as stream:
        stream.write('{}\n')
    monkeypatch.setattr(pair.evaluation,'source_path',lambda *args:pytest.fail('Gold opened before closure verification'))
    with pytest.raises(ValueError,match='close'):
        pair.score_pair(data,manifest,tmp_path/'out',raw,case)


def test_feature_environment_restored_and_policy_mismatch_is_not_counted_as_success(tmp_path,monkeypatch):
    monkeypatch.setenv(pair.FEATURE_ENV,'original')
    with pair.condition_environment('feature_on'):
        assert pair.os.environ[pair.FEATURE_ENV]=='true'
    assert pair.os.environ[pair.FEATURE_ENV]=='original'
    data,_,_=owned_packet(tmp_path,monkeypatch)
    monkeypatch.setattr(pair.evaluation,'run_attempt',lambda case,*args:completion(case,'004.70',False))
    result=pair.worker(data,tmp_path/'out')
    rows=[json.loads(line) for line in (tmp_path/'out/predictions.jsonl').read_text().splitlines()]
    assert result['strict_matches']==1 and rows[1]['error_type']=='CandidatePolicyMismatch'
    assert pair.os.environ[pair.FEATURE_ENV]=='original'


def test_fixed_budget_and_old_helper_policy_unchanged():
    assert pair.HARD_CAP==900 and pair.WALL_CAP<900
    assert pair.WORKER_CAP>=110+110+2*150
    assert pair.evaluation.CASE_TIMEOUT==150
    assert pair.smoke.WALL_CAP==510 and pair.smoke.WORKER_CAP==390
