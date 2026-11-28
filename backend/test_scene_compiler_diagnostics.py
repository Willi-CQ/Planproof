"""Synthetic compiler failures retain bounded stages, not prompts or quantities."""
import io
import json
import queue
import threading
from types import SimpleNamespace

import pytest

from scene_local_compiler import BluelineCompiler,translate_raster_call,typed_call_metadata
from test_scene_literal_labels import inventory


def call(**fields):
    return {'operation':'count_known','targets':['window'],'whole_drawing':True,
            'items':'','locate':False,'answer_type':'count',**fields}


def test_accepted_typed_call_and_guard_failure_have_distinct_outcomes():
    diagnostics={}
    translate_raster_call(call(),'Count windows',inventory(),diagnostics=diagnostics)
    assert diagnostics['outcome']=='accepted'
    assert diagnostics['typed_call']['targets']==['window']
    with pytest.raises(ValueError):
        translate_raster_call(call(),'Count frosted windows',inventory(),diagnostics=diagnostics)
    assert diagnostics['outcome']=='semantic_guard_failure'
    assert diagnostics['reason_code']=='unrecognized_target_or_modifier'
    assert 'frosted' not in json.dumps(diagnostics)


def test_unsupported_route_retains_safe_metadata_without_free_form_text():
    diagnostics={}
    private='Do not log this free-form source or instruction text: '+('x'*8000)
    assert translate_raster_call(call(operation='read',answer_type='text',items=private),
                                 'Read a label',inventory(),diagnostics=diagnostics) is None
    assert diagnostics['outcome']=='unsupported_route'
    assert diagnostics['typed_call']['operation']=='read'
    assert diagnostics['typed_call']['items_characters']==len(private)
    assert len(diagnostics['typed_call']['items_sha256'])==64
    assert private not in json.dumps(diagnostics)
    assert len(json.dumps(diagnostics))<1000


@pytest.mark.parametrize('malformed',[
    {'answer':999},call(targets=[{'secret':'not an enum'}]),
    call(operation='private unexpected operation'),call(whole_drawing=1),call(items=['bad']),
])
def test_invalid_calls_are_not_reported_as_semantic_or_runtime_failures(malformed):
    diagnostics={}
    with pytest.raises(ValueError):
        translate_raster_call(malformed,'Count windows',inventory(),diagnostics=diagnostics)
    assert diagnostics['outcome']=='invalid_call'
    assert 'secret' not in json.dumps(diagnostics)
    assert 'private unexpected operation' not in json.dumps(diagnostics)


def test_metadata_bounds_unknown_values_and_extra_fields():
    metadata=typed_call_metadata(call(targets=['unknown']*100,answer=123,items='untrusted'))
    assert metadata['targets']==['invalid']*8
    assert metadata['target_count']==100
    assert metadata['unexpected_fields'] is True
    assert 'answer' not in metadata
    assert 'untrusted' not in json.dumps(metadata)


class Process:
    def __init__(self):
        self.stdin=io.StringIO()
        self.killed=False

    def poll(self):
        return None

    def kill(self):
        self.killed=True

    def wait(self,timeout):
        return 0


def worker(*responses):
    compiler=BluelineCompiler.__new__(BluelineCompiler)
    compiler.lock=threading.Lock()
    compiler.process=Process()
    compiler.responses=queue.Queue()
    for response in responses:
        compiler.responses.put(response)
    return compiler


def test_invalid_completion_is_bounded_to_one_retry_and_then_identified():
    compiler=worker({'ok':False,'error':'InvalidCompletion'},{'ok':False,'error':'InvalidCompletion'})
    process=compiler.process
    diagnostics={}
    with pytest.raises(RuntimeError):
        compiler.plan('Count windows',inventory(),None,diagnostics)
    assert diagnostics['outcome']=='invalid_completion'
    assert diagnostics['attempts']==2
    assert diagnostics['invalid_completions']==2
    assert len(process.stdin.getvalue().splitlines())==2
    assert process.killed


def test_retry_recovery_and_worker_failure_are_distinct():
    diagnostics={}
    compiler=worker({'ok':False,'error':'InvalidCompletion'},{'ok':True,'call':call()})
    assert compiler.plan('Count windows',inventory(),None,diagnostics) is not None
    assert diagnostics['outcome']=='accepted'
    assert diagnostics['invalid_completions']==1
    compiler=worker({'ok':False,'error':'arbitrary private runtime error'})
    diagnostics={}
    with pytest.raises(RuntimeError):
        compiler.plan('Count windows',inventory(),None,diagnostics)
    assert diagnostics['outcome']=='runtime_error'
    assert diagnostics['reason_code']=='worker_failed'
    assert 'private' not in json.dumps(diagnostics)


@pytest.mark.parametrize('response', [[],None,{'ok':'true','call':call()}])
def test_malformed_worker_protocol_is_an_invalid_completion(response):
    diagnostics={}
    compiler=worker(response)
    with pytest.raises(RuntimeError):
        compiler.plan('Count windows',inventory(),None,diagnostics)
    assert diagnostics['outcome']=='invalid_completion'
    assert diagnostics['reason_code']=='worker_response_shape_invalid'


def test_admission_and_generation_deadlines_are_identified_without_waiting(monkeypatch):
    compiler=worker()
    compiler.lock=SimpleNamespace(acquire=lambda timeout:False)
    diagnostics={}
    with pytest.raises(TimeoutError):
        compiler.plan('Count windows',inventory(),None,diagnostics)
    assert diagnostics['reason_code']=='admission_deadline'
    compiler=worker()
    def expired(**unused):
        raise queue.Empty
    monkeypatch.setattr(compiler.responses,'get',expired)
    diagnostics={}
    with pytest.raises(TimeoutError):
        compiler.plan('Count windows',inventory(),None,diagnostics)
    assert diagnostics['outcome']=='timeout'
    assert diagnostics['reason_code']=='generation_deadline'


def test_unavailable_capsule_has_no_path_or_previous_call_leak(tmp_path):
    from scene_local_compiler import local_plan
    diagnostics={'typed_call':{'items':'old private text'}}
    with pytest.raises(OSError):
        local_plan(tmp_path/'private-path','Count windows',inventory(),diagnostics=diagnostics)
    assert diagnostics=={'outcome':'unavailable','reason_code':'capsule_or_runtime_unavailable',
                         'attempts':0,'invalid_completions':0}


@pytest.fixture
def answer_with_scene(tmp_path,monkeypatch):
    import scene_agent
    monkeypatch.setenv('PLANPROOF_SCENE_OFFLINE','true')
    monkeypatch.setenv('PLANPROOF_SCENE_ROOT',str(tmp_path/'scene'))
    monkeypatch.setenv('PLANPROOF_SCENE_MODEL_SPECS','[]')
    monkeypatch.setenv('PLANPROOF_SCENE_STRUCTURAL','false')
    capsule=tmp_path/'capsule'
    capsule.mkdir()
    (capsule/'capsule.json').write_text('{}')
    monkeypatch.setenv('PLANPROOF_SCENE_COMPILER_CAPSULE',str(capsule))
    monkeypatch.setattr(scene_agent,'recipe',lambda *args:{})
    monkeypatch.setattr(scene_agent,'scene_key',lambda *args:'synthetic')
    def answer(question,scene,local=None):
        if local is not None:
            monkeypatch.setattr('scene_local_compiler.local_plan',local)
        store=SimpleNamespace(get_or_build=lambda *args:(scene,False),load_plan=lambda *args:None,
                              save_plan=lambda *args:None)
        request=SimpleNamespace(question=question,unit='count',mode='default',allow_gemini=False)
        result=scene_agent.answer_scene(SimpleNamespace(page_index=0),request,store=store)
        saved=json.loads((tmp_path/'scene/questions'/f"{result['request_id']}.json").read_text(encoding='utf-8'))
        assert saved['compiler_diagnostics']==result['compiler_diagnostics']
        assert saved['execution_diagnostics']==result['execution_diagnostics']
        return result
    return answer


def test_agent_retains_semantic_rejection_instead_of_reporting_runtime_unavailable(answer_with_scene):
    def local(directory,question,scene,unit,diagnostics):
        return translate_raster_call(call(),question,scene,unit,diagnostics)
    result=answer_with_scene('Could you count frosted windows?',inventory(),local)
    assert result['compiler_diagnostics']['outcome']=='semantic_guard_failure'
    assert result['compiler_diagnostics']['typed_call']['targets']==['window']
    assert result['execution_diagnostics']['outcome']=='not_started'
    assert result['stop_reason']=='MissingEvidence'
    assert result['local_compiler_calls']==1
    assert result['gemini_calls']==0
    assert any(event.get('compiler_diagnostics',{}).get('outcome')=='semantic_guard_failure' for event in result['events'])


@pytest.mark.parametrize('mode,expected', [('unsupported','unsupported_route'),('timeout','timeout'),('runtime','unavailable')])
def test_agent_distinguishes_unsupported_route_timeout_and_runtime(answer_with_scene,mode,expected):
    def local(directory,question,scene,unit,diagnostics):
        if mode=='unsupported':
            return translate_raster_call(call(operation='read'),question,scene,unit,diagnostics)
        if mode=='timeout':
            diagnostics.update(outcome='timeout',reason_code='generation_deadline')
            raise TimeoutError('private path or prompt must not be logged')
        raise ImportError('private path or prompt must not be logged')
    result=answer_with_scene('Please interpret the requested thing',inventory(),local)
    assert result['compiler_diagnostics']['outcome']==expected
    assert result['execution_diagnostics']['outcome']=='not_started'
    assert 'private path' not in json.dumps(result)


def test_agent_distinguishes_missing_room_coverage_from_compiler_failure(answer_with_scene):
    result=answer_with_scene('Count rooms labelled "Café d’art"',inventory('Café d’art','partial'))
    assert result['compiler_origin']=='offline_rule'
    assert result['compiler_diagnostics']['outcome']=='not_attempted'
    assert result['execution_diagnostics']=={'outcome':'missing_coverage','reason_code':'class_search_incomplete'}
    result=answer_with_scene('Count rooms labelled "Café d’art"',inventory('Café d’art'))
    assert result['execution_diagnostics']['outcome']=='completed'
    assert result['computation']['object_ids']==['printed','room1']


def test_agent_retains_accepted_model_translation_before_missing_coverage(answer_with_scene):
    def local(directory,question,scene,unit,diagnostics):
        return translate_raster_call(call(),question,scene,unit,diagnostics)
    result=answer_with_scene('Could you please give me the number of windows shown?',inventory(),local)
    assert result['compiler_origin']=='local_model'
    assert result['compiler_diagnostics']['outcome']=='accepted'
    assert result['execution_diagnostics']['outcome']=='missing_coverage'
