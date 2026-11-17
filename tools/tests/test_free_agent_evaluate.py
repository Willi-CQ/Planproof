"""Answer-blind selection/closure/scoring contracts; remote-only execution."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import free_agent_evaluate as evaluation  # noqa: E402


def packet(tmp_path):
    rows=[]
    files={}
    for variant in range(8):
        relative=f'sources/v{variant}/page.png'
        path=tmp_path/relative
        path.parent.mkdir(parents=True)
        path.write_bytes(f'synthetic source identity {variant}'.encode())
        source_hash=evaluation.digest(path)
        files[relative]=source_hash
        for language,index,kind in evaluation.SLOTS:
            rows.append({'id':f'owned-family-09-cross-v{variant:04d}-{language}-q{index}',
                'group_id':'owned-family-09-cross','scene_family':'cross','split':evaluation.SPLIT,
                'kind':kind,'language':language,'question':f'Independent {kind} request {index} source{variant}',
                'unit':'m2' if kind=='measure_area' else 'text' if kind=='read_text' else 'count',
                'source_path':relative,'source_sha256':source_hash})
    public='evaluation_inputs/training_source_test.jsonl'
    path=tmp_path/public
    path.parent.mkdir()
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows),encoding='utf-8')
    files[public]=evaluation.digest(path)
    manifest={'schema':'planproof-owned-data-v1','generator':'owned-synthetic-scene-v1',
        'evaluation_input_paths':{evaluation.SPLIT:public},
        'evaluation_paths':{evaluation.SPLIT:'evaluation/training_source_test.jsonl'},'files':files}
    return rows,manifest


def prediction(case,*,value=1,unit='count',status='answered',stop='answered',terminal='completed'):
    return {'id':case['id'],'source_sha256':case['source_sha256'],'status':terminal,
        'result':{'stop_reason':stop,'answer':{'status':status,'answer':value,'unit':unit}}}


def test_six_predeclared_balanced_slots_prefer_distinct_sources_without_keys(tmp_path):
    _,manifest=packet(tmp_path)
    # There is intentionally no oracle file: admission/selection must not open it.
    rows,_=evaluation.input_rows(tmp_path,manifest)
    selected=evaluation.select_cases(rows)
    assert [(row['language'],int(row['id'][-1]),row['kind']) for row in selected]==list(evaluation.SLOTS)
    assert len({row['source_sha256'] for row in selected})==6
    assert {row['scene_family'] for row in selected}=={'cross'}
    assert evaluation.select_cases(list(reversed(rows)))==selected
    manifest['files']['evaluation/training_source_test.jsonl']='f'*64
    assert evaluation.select_cases(evaluation.input_rows(tmp_path,manifest)[0])==selected


@pytest.mark.parametrize('change',[
    {'expected':{'value':99}}, {'target':{'answer':99}}, {'source_facts':{'oracle':99}},
    {'split':'final'}, {'language':'fi'}, {'source_path':'../private.png'},
])
def test_unadmitted_or_answer_bearing_inputs_refuse(tmp_path,change):
    rows,manifest=packet(tmp_path)
    rows[0].update(change)
    public=manifest['evaluation_input_paths'][evaluation.SPLIT]
    path=tmp_path/public
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows),encoding='utf-8')
    manifest['files'][public]=evaluation.digest(path)
    with pytest.raises(ValueError):
        evaluation.input_rows(tmp_path,manifest)


def test_missing_projection_changed_hash_duplicate_id_and_wrong_limit_refuse(tmp_path):
    rows,manifest=packet(tmp_path)
    with pytest.raises(ValueError,match='six'):
        evaluation.select_cases(rows,5)
    with pytest.raises(ValueError,match='projection'):
        evaluation.input_rows(tmp_path,{**manifest,'evaluation_input_paths':{}})
    public=manifest['evaluation_input_paths'][evaluation.SPLIT]
    path=tmp_path/public
    with path.open('a',encoding='utf-8') as stream:
        stream.write(json.dumps(rows[0])+'\n')
    with pytest.raises(ValueError,match='hash'):
        evaluation.input_rows(tmp_path,manifest)
    manifest['files'][public]=evaluation.digest(path)
    with pytest.raises(ValueError,match='Duplicate'):
        evaluation.input_rows(tmp_path,manifest)


def test_source_path_never_escapes_owned_packet(tmp_path):
    with pytest.raises(ValueError):
        evaluation.source_path(tmp_path,'../source.png')
    with pytest.raises(ValueError):
        evaluation.source_path(tmp_path,str(tmp_path/'source.png'))


def test_only_deliberate_completed_abstention_matches_missing_fact_oracle():
    case={'id':'case','source_sha256':'source'}
    expected={'abstain':True,'value':None,'unit':'count'}
    assert evaluation.grade_one(prediction(case,value=None,status='abstain'),expected)['reference_agreement']
    assert not evaluation.grade_one(prediction(case,value=None,status='abstain',stop='time_budget'),expected)['reference_agreement']
    assert not evaluation.grade_one(prediction(case,value=None,status='abstain',terminal='timeout'),expected)['reference_agreement']
    assert not evaluation.grade_one(prediction(case,value=0),expected)['reference_agreement']


@pytest.mark.parametrize('actual,unit,wanted,expected_unit,matched',[
    (3,'count',3,'count',True),(3.1,'count',3,'count',False),(True,'count',1,'count',False),
    ('3','count',3,'count',False),(3,'m2',3,'count',False),
    (10.19,'m2',10,'m2',True),(10.21,'m2',10,'m2',False),
    (' 7.44 ','text','7.44','text',True),('7.45','text','7.44','text',False),
    (float('nan'),'m2',10,'m2',False),
])
def test_frozen_numeric_and_transcription_reference_rules(actual,unit,wanted,expected_unit,matched):
    case={'id':'case','source_sha256':'source'}
    expected={'value':wanted,'unit':expected_unit,'abstain':False}
    assert evaluation.grade_one(prediction(case,value=actual,unit=unit),expected)['reference_agreement'] is matched


def test_prediction_closure_precedes_oracle_and_binds_all_cases(tmp_path):
    _,manifest=packet(tmp_path)
    selected=evaluation.select_cases(evaluation.input_rows(tmp_path,manifest)[0])
    out=tmp_path/'predictions-out'
    out.mkdir()
    evaluation.write_json(out/'selected-manifest.json',{'cases':selected})
    predictions=[prediction(case,unit=case['unit'],value='x' if case['unit']=='text' else 1) for case in selected]
    (out/'predictions.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in predictions),encoding='utf-8')
    closure=evaluation.close_predictions(out,selected,'manifest-hash')
    assert closure['oracle_opened'] is False
    keys=[]
    for case in selected[:-1]:
        keys.append({'id':case['id'],'question':case['question'],'source_sha256':case['source_sha256'],
                     'expected':{'unit':case['unit'],'value':'x' if case['unit']=='text' else 1,'abstain':False}})
    oracle=tmp_path/manifest['evaluation_paths'][evaluation.SPLIT]
    oracle.parent.mkdir()
    oracle.write_text(''.join(json.dumps(row)+'\n' for row in keys),encoding='utf-8')
    manifest['files'][manifest['evaluation_paths'][evaluation.SPLIT]]=evaluation.digest(oracle)
    scored=evaluation.score_closed(tmp_path,manifest,out,selected)
    assert scored['available_references']==5 and scored['reference_matches']==5
    assert scored['grades'][-1]['outcome']=='reference_unavailable'
    assert scored['qualified'] is False
    with (out/'predictions.jsonl').open('a',encoding='utf-8') as stream:
        stream.write(json.dumps(predictions[0])+'\n')
    with pytest.raises(ValueError,match='closure'):
        evaluation.score_closed(tmp_path,manifest,out,selected)


def test_close_refuses_lost_duplicate_or_reordered_attempts(tmp_path):
    selected=[{'id':'a'},{'id':'b'}]
    evaluation.write_json(tmp_path/'selected-manifest.json',{'cases':selected})
    for ids in (['a'],['a','a'],['b','a']):
        (tmp_path/'predictions.jsonl').write_text(''.join(json.dumps({'id':identity})+'\n' for identity in ids),encoding='utf-8')
        with pytest.raises(ValueError,match='exactly once'):
            evaluation.close_predictions(tmp_path,selected,hashlib.sha256(b'manifest').hexdigest())


def test_supervisor_cancellation_stops_active_child_before_unwinding(tmp_path,monkeypatch):
    events=[]

    class Child:
        pid=19431

        def poll(self):
            return None

        def wait(self,timeout):
            events.append(('wait',timeout))
            if len(events)==1:
                raise evaluation.EvaluationCancelled()
            return -9

    monkeypatch.setattr(evaluation.subprocess,'Popen',lambda *args,**kwargs:Child())
    monkeypatch.setattr(evaluation.os,'killpg',lambda pid,signum:events.append(('kill',pid,signum)))
    args=SimpleNamespace(data_root=tmp_path,serveralias='owned-test')
    with pytest.raises(evaluation.EvaluationCancelled):
        evaluation.run_attempt({'id':'owned','source_sha256':'owned-source'},args,tmp_path/'selection.json',tmp_path)
    assert events==[('wait',evaluation.CASE_TIMEOUT),('kill',19431,evaluation.signal.SIGKILL),('wait',10)]


def test_cold_wire_gate_disables_thinking_and_shares_one_110_second_deadline(tmp_path,monkeypatch):
    created=[]
    requests=[]
    closed=[]
    class Transport:
        events=[]

        def __init__(self,*args,**kwargs):
            created.append(kwargs)

        def generate(self,history,tools,**kwargs):
            requests.append(kwargs)
            call=SimpleNamespace(name='record_visual_probe',id='owned-probe',
                                 args={'image_id':'probe','marker':'7319','color':'blue'}) if len(requests)==1 else SimpleNamespace(
                                     name='finish_visual_probe',args={'probe_id':'receipt-4d91'})
            return SimpleNamespace(content=SimpleNamespace(parts=[SimpleNamespace(function_call=call)]))

        def close(self):
            closed.append(True)

    monkeypatch.setitem(sys.modules,'gemini_transport',SimpleNamespace(RetryPolicy=lambda **kwargs:SimpleNamespace(**kwargs),
        response_candidate=lambda response:response,failure_info=lambda exc:{'error_type':type(exc).__name__}))
    monkeypatch.setitem(sys.modules,'open_model_transport',SimpleNamespace(OpenModelTransport=Transport,
        settings=lambda:('http://127.0.0.1:8080/v1','owned')))
    monkeypatch.setitem(sys.modules,'question_agent',SimpleNamespace(declaration=lambda *args:None))
    # Real SDK Content type remains in use; first candidate.content must be typed.
    from google.genai import types
    original=Transport.generate
    def typed_generate(self,*args,**kwargs):
        result=original(self,*args,**kwargs)
        call=result.content.parts[0].function_call
        result.content=types.Content(role='model',parts=[types.Part(function_call=types.FunctionCall(
            name=call.name,args=call.args,id=getattr(call,'id','owned-finish')))])
        return result
    monkeypatch.setattr(Transport,'generate',typed_generate)
    monkeypatch.setattr(evaluation.time,'monotonic',lambda:100.0)
    receipt=evaluation.mixed_image_tool_smoke('owned',tmp_path)
    assert receipt['status']=='passed' and closed==[True]
    assert created[0]['enable_thinking'] is False
    assert created[0]['policy'].attempt_seconds==75 and created[0]['policy'].turn_seconds==110
    assert requests==[{'deadline':210.0},{'deadline':210.0}]
    assert evaluation.CASE_TIMEOUT==150
