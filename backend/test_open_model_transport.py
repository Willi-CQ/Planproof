"""Scripted loopback transport/full-agent checks; no model accuracy claims."""
import io
import json
from types import SimpleNamespace

import httpx
from google.genai import types
from PIL import Image
import pytest

from agent_profile import OPEN,QUALIFIED,active_profile
from gemini_transport import ProviderFailure,ResilientGeminiTransport,RetryPolicy,response_candidate
from open_model_transport import OpenModelBackend,OpenModelTransport,bridge_response,configured_thinking,local_endpoint,settings,wire_messages,wire_tools
from question_agent import AgentRequest,agent_instruction,declaration,declarations


def native(function=None,args=None,*,text=None,identifier='call-0',finish=None):
    message={'role':'assistant','content':text}
    if function:
        message['tool_calls']=[{'id':identifier,'type':'function','function':{'name':function,'arguments':json.dumps(args)}}]
    return {'choices':[{'message':message,'finish_reason':finish or ('tool_calls' if function else 'stop')}],
            'usage':{'prompt_tokens':20,'completion_tokens':10,'total_tokens':30}}


def menu():
    return [declaration('read_label','Read a source label',{'label':{'type':'string'}},('label',))]


@pytest.mark.parametrize('endpoint',[
    'https://127.0.0.1:8080/v1','http://localhost:8080/v1','http://example.com:8080/v1',
    'http://169.254.169.254:80/v1','http://user:secret@127.0.0.1:8080/v1',
    'http://127.0.0.1/v1','http://127.0.0.1:0/v1','http://127.0.0.1:8080/v1?secret=x',
    'http://127.0.0.1:8080/v1#secret','http://127.0.0.1:8080/v1/other','file:///tmp/model',
])
def test_only_explicit_literal_loopback_model_endpoint_allowed(endpoint):
    with pytest.raises(ValueError):
        local_endpoint(endpoint)


def test_settings_require_explicit_endpoint_and_model_without_credential_fallback(monkeypatch):
    monkeypatch.delenv('PLANPROOF_OPEN_BASE_URL',raising=False)
    monkeypatch.setenv('GEMINI_API_KEY','must-never-be-used')
    with pytest.raises(ValueError):
        settings()
    monkeypatch.setenv('PLANPROOF_OPEN_BASE_URL','http://127.0.0.1:8080/v1')
    monkeypatch.delenv('PLANPROOF_OPEN_MODEL',raising=False)
    with pytest.raises(ValueError):
        settings()
    monkeypatch.setenv('PLANPROOF_OPEN_MODEL','planproof-open')
    assert settings()==('http://127.0.0.1:8080/v1','planproof-open')
    assert local_endpoint('http://[::1]:8080/v1/')=='http://[::1]:8080/v1'


def test_conductor_thinking_default_and_explicit_runtime_adaptation_are_strict(monkeypatch):
    monkeypatch.delenv('PLANPROOF_OPEN_ENABLE_THINKING',raising=False)
    assert configured_thinking() is True
    transport=OpenModelTransport('http://127.0.0.1:8080/v1','owned',instruction='Preserve full host tools')
    assert transport.generation_profile()['enable_thinking'] is True
    transport.close()
    monkeypatch.setenv('PLANPROOF_OPEN_ENABLE_THINKING','false')
    transport=OpenModelTransport('http://127.0.0.1:8080/v1','owned',instruction='Preserve full host tools')
    profile=transport.generation_profile()
    assert profile['enable_thinking'] is False and profile['temperature']==.7 and profile['top_p']==.8
    assert transport.policy.attempt_seconds==35 and transport.policy.turn_seconds==70
    transport.close()
    for invalid in ('yes','0','disabled',''):
        monkeypatch.setenv('PLANPROOF_OPEN_ENABLE_THINKING',invalid)
        with pytest.raises(ValueError,match='true or false'):
            OpenModelTransport('http://127.0.0.1:8080/v1','owned',instruction='Preserve full host tools')


def test_native_tools_preserve_exact_host_schema_and_unicode_arguments():
    tools=menu()
    converted=wire_tools(tools)
    assert converted[0]['function']['parameters']==tools[0].parameters_json_schema
    response=bridge_response(native('read_label',{'label':"L’atelier"}),converted,1)
    function=response_candidate(response).content.parts[0].function_call
    assert function.args['label']=='L’atelier'
    assert function.id.startswith('pp-open-1-')
    assert response.usage_metadata.prompt_token_count==20


@pytest.mark.parametrize('change',[
    {'function':'unregistered','args':{}},
    {'function':'read_label','args':{'label':17}},
    {'function':'read_label','args':{'label':'x','extra':'ignored modifiers forbidden'}},
    {'function':'read_label','args':{}},
])
def test_malformed_or_schema_invalid_native_call_never_executes(change):
    with pytest.raises(ProviderFailure) as caught:
        bridge_response(native(**change),wire_tools(menu()),1)
    assert caught.value.info['finish_reason']=='MALFORMED_FUNCTION_CALL'
    assert 'ignored modifiers' not in str(caught.value)


@pytest.mark.parametrize('raw',['{"label":"x","label":"y"}','{"label":NaN}','[]'])
def test_duplicate_nonfinite_and_nonobject_arguments_refuse(raw):
    payload=native('read_label',{})
    payload['choices'][0]['message']['tool_calls'][0]['function']['arguments']=raw
    with pytest.raises(ProviderFailure):
        bridge_response(payload,wire_tools(menu()),1)


def test_parallel_native_calls_have_distinct_ids_and_namespaced_ids_across_turns():
    payload=native('read_label',{'label':'A'})
    payload['choices'][0]['message']['tool_calls'].append({'id':'call-1','type':'function','function':{'name':'read_label','arguments':'{"label":"B"}'}})
    first=response_candidate(bridge_response(payload,wire_tools(menu()),1))
    second=response_candidate(bridge_response(native('read_label',{'label':'C'}),wire_tools(menu()),2))
    ids=[part.function_call.id for part in first.content.parts]+[second.content.parts[0].function_call.id]
    assert len(set(ids))==3
    payload['choices'][0]['message']['tool_calls'][1]['id']='call-0'
    with pytest.raises(ProviderFailure):
        bridge_response(payload,wire_tools(menu()),1)


def test_call_result_and_registered_image_order_round_trip_with_stable_ids():
    candidate=response_candidate(bridge_response(native('read_label',{'label':'A'}),wire_tools(menu()),1))
    identifier=candidate.content.parts[0].function_call.id
    history=[types.Content(role='user',parts=[types.Part.from_text(text='Question')]),candidate.content,
             types.Content(role='user',parts=[types.Part(function_response=types.FunctionResponse(name='read_label',id=identifier,response={'label':'A'})),
                 types.Part.from_text(text='{"image_id":"crop-1"}'),types.Part.from_bytes(data=b'synthetic-image',mime_type='image/png')]),
             types.Content(role='user',parts=[types.Part.from_text(text='Previously requested algorithm ready')])]
    converted=wire_messages(history,'Host instruction')
    assert converted[1]['role']=='user'
    assert converted[2]['tool_calls'][0]['id']==identifier
    assert converted[3]['role']=='tool' and converted[3]['tool_call_id']==identifier
    assert converted[4]['content'][0]['text']=='{"image_id":"crop-1"}'
    assert converted[4]['content'][1]['image_url']['url'].startswith('data:image/png;base64,')
    assert converted[5]['content'][0]['text']=='Previously requested algorithm ready'
    history[2].parts[0].function_response.id='wrong'
    with pytest.raises(ValueError,match='pending'):
        wire_messages(history,'Host instruction')


def test_own_reasoning_is_separate_and_foreign_thought_signatures_are_not_forwarded():
    payload=native('read_label',{'label':'A'})
    payload['choices'][0]['message']['reasoning_content']='Own model reasoning'
    candidate=response_candidate(bridge_response(payload,wire_tools(menu()),1))
    identifier=candidate.content.parts[-1].function_call.id
    candidate.content.parts[0].thought_signature=b'foreign-signature'
    history=[candidate.content,types.Content(role='user',parts=[types.Part(function_response=types.FunctionResponse(name='read_label',id=identifier,response={}))])]
    messages=wire_messages(history,'Instruction')
    assert messages[1]['reasoning_content']=='Own model reasoning'
    assert 'foreign-signature' not in json.dumps(messages)


def install_http(monkeypatch,handler):
    original=httpx.AsyncClient
    options=[]
    def factory(**kwargs):
        options.append(kwargs)
        return original(transport=httpx.MockTransport(handler),**kwargs)
    monkeypatch.setattr(httpx,'AsyncClient',factory)
    return options


def test_loopback_http_uses_no_proxies_credentials_or_redirects_and_respects_offline(monkeypatch):
    monkeypatch.setenv('PLANPROOF_SCENE_OFFLINE','true')
    monkeypatch.setenv('HTTP_PROXY','http://private-proxy.invalid:8000')
    monkeypatch.setenv('GEMINI_API_KEY','secret-not-to-send')
    monkeypatch.setattr('gemini_transport.genai.Client',lambda **kwargs:pytest.fail('Hosted SDK client initialized'))
    seen=[]
    def handler(request):
        seen.append(request)
        return httpx.Response(200,json=native('read_label',{'label':'A'}))
    options=install_http(monkeypatch,handler)
    transport=OpenModelTransport('http://127.0.0.1:8091/v1','synthetic',instruction='Instruction')
    response=transport.generate([types.Content(role='user',parts=[types.Part.from_text(text='Read A')])],menu())
    assert response_candidate(response).content.parts[0].function_call.name=='read_label'
    assert options[0]['trust_env'] is False and options[0]['follow_redirects'] is False
    assert 'authorization' not in seen[0].headers
    assert b'secret-not-to-send' not in seen[0].content
    assert transport.request_count==1 and transport.events[0]['status']=='ok'
    hosted=ResilientGeminiTransport('no-network','synthetic',instruction='Instruction')
    with pytest.raises(ProviderFailure,match='OfflineMode'):
        hosted.generate([],[])


def test_redirect_http_body_and_token_limit_failures_are_sanitized(monkeypatch):
    install_http(monkeypatch,lambda request:httpx.Response(302,headers={'location':'https://paid.invalid'},text='secret response body'))
    transport=OpenModelTransport('http://127.0.0.1:8092/v1','synthetic',instruction='Instruction')
    with pytest.raises(ProviderFailure) as caught:
        transport.generate([],[])
    assert caught.value.info['http_status']==302
    assert 'secret' not in json.dumps(transport.events)
    response=bridge_response(native(text='partial',finish='length'),[],1)
    with pytest.raises(ProviderFailure) as caught:
        response_candidate(response)
    assert caught.value.info['finish_reason']=='MAX_TOKENS'


def test_request_budget_is_shared_with_existing_host_recovery(monkeypatch):
    install_http(monkeypatch,lambda request:httpx.Response(200,json=native('read_label',{'label':'A'})))
    policy=RetryPolicy(attempts=1,max_requests=1,attempt_seconds=10,turn_seconds=10)
    transport=OpenModelTransport('http://127.0.0.1:8093/v1','synthetic',instruction='Instruction',policy=policy)
    transport.generate([],menu())
    with pytest.raises(ProviderFailure,match='ProviderBudgetExhausted'):
        transport.generate([],menu())
    assert transport.request_count==1


def test_explicit_gpu_output_cap_applies_to_conductor_and_specialist(monkeypatch):
    monkeypatch.setenv('PLANPROOF_OPEN_MAX_TOKENS','1024')
    received=[]
    def handler(request):
        payload=json.loads(request.content)
        received.append(payload)
        response=native('read_label',{'label':'A'}) if payload.get('tools') else native(text='{"status":"uncertain"}')
        return httpx.Response(200,json=response)
    install_http(monkeypatch,handler)
    transport=OpenModelTransport('http://127.0.0.1:8097/v1','synthetic',instruction='Instruction')
    transport.generate([],menu())
    backend=OpenModelBackend(transport)
    backend.settings['max_tokens']=6144
    backend.complete([{'role':'user','content':'Inspect'}])
    assert [row['max_tokens'] for row in received]==[1024,1024]
    assert transport.generation_profile()['max_output_tokens']==1024
    monkeypatch.setenv('PLANPROOF_OPEN_MAX_TOKENS','0')
    with pytest.raises(ValueError,match='token cap'):
        OpenModelTransport('http://127.0.0.1:8097/v1','synthetic',instruction='Instruction')


def test_nonthinking_runtime_profile_preserves_native_tools_and_output_cap(monkeypatch):
    monkeypatch.setenv('PLANPROOF_OPEN_ENABLE_THINKING','false')
    monkeypatch.setenv('PLANPROOF_OPEN_MAX_TOKENS','1024')
    received=[]
    def handler(request):
        received.append(json.loads(request.content))
        return httpx.Response(200,json=native('read_label',{'label':'Owned source'}))
    install_http(monkeypatch,handler)
    transport=OpenModelTransport('http://127.0.0.1:8098/v1','synthetic',instruction='Unchanged host instruction')
    answer=response_candidate(transport.generate([],menu()))
    assert answer.content.parts[0].function_call.args['label']=='Owned source'
    assert received[0]['chat_template_kwargs']=={'enable_thinking':False}
    assert received[0]['tools']==wire_tools(menu()) and received[0]['max_tokens']==1024
    assert received[0]['messages'][0]['content']=='Unchanged host instruction'
    assert transport.events[0]['enable_thinking'] is False


def test_specialist_rejects_external_image_url_before_http():
    transport=OpenModelTransport('http://127.0.0.1:8094/v1','synthetic',instruction='Instruction')
    backend=OpenModelBackend(transport)
    with pytest.raises(ValueError,match='inline image'):
        backend.complete([{'role':'user','content':[{'type':'image_url','image_url':{'url':'https://not-a-crop.invalid'}}]}])


def test_open_profile_keeps_all_frozen_qualified_tools_and_instructions(monkeypatch):
    monkeypatch.delenv('PLANPROOF_AGENT_PROFILE',raising=False)
    assert active_profile()==QUALIFIED
    expected=[tool.model_dump(mode='json') for tool in declarations('auto',True,orchestrated=True,native_text=True,native_vectors=True)]
    instruction=agent_instruction(True)
    monkeypatch.setenv('PLANPROOF_AGENT_PROFILE',OPEN)
    assert active_profile()==OPEN
    assert [tool.model_dump(mode='json') for tool in declarations('auto',True,orchestrated=True,native_text=True,native_vectors=True)]==expected
    assert agent_instruction(True)==instruction


def test_open_profile_requires_explicit_request_and_never_uses_hosted_configuration(monkeypatch):
    import agent_pipeline
    monkeypatch.setenv('PLANPROOF_AGENT_PROFILE',OPEN)
    monkeypatch.setattr('question_agent.settings',lambda:pytest.fail('Hosted settings accessed'))
    monkeypatch.setattr(agent_pipeline,'specialist_service',lambda:pytest.fail('Hosted specialist initialized'))
    result=agent_pipeline.ask('synthetic',None,AgentRequest(question='Read a number'))
    assert result['error_code']=='open_model_permission_required'
    monkeypatch.delenv('PLANPROOF_OPEN_BASE_URL',raising=False)
    result=agent_pipeline.ask('synthetic',None,AgentRequest(question='Read a number',allow_open_model=True))
    assert result['error_code']=='open_model_configuration_required'
    assert result['hosted_calls']==0


def test_full_agent_crops_inspects_and_submits_through_loopback_native_tool_calls(tmp_path,monkeypatch):
    import agent_pipeline
    monkeypatch.setenv('PLANPROOF_AGENT_PROFILE',OPEN)
    monkeypatch.setenv('PLANPROOF_SCENE_OFFLINE','true')
    monkeypatch.setenv('PLANPROOF_OPEN_BASE_URL','http://127.0.0.1:8095/v1')
    monkeypatch.setenv('PLANPROOF_OPEN_MODEL','synthetic-open')
    monkeypatch.setenv('PLANPROOF_AGENT_TRACE_ROOT',str(tmp_path))
    monkeypatch.setattr('question_agent.settings',lambda:pytest.fail('Hosted settings accessed'))
    monkeypatch.setattr(agent_pipeline,'specialist_service',lambda:pytest.fail('Hosted specialist initialized'))
    monkeypatch.setattr(agent_pipeline,'get_job',lambda *args,**kwargs:pytest.fail('Unrequested algorithm executed'))
    final={'status':'answered','answer':'17','unit':'text','explanation':'The selected mark reads17.',
           'citations':[{'image_id':'crop-1','bbox':[10,5,20,15]}],
           'coverage':'Selected detail inspected.','uncertainties':[]}
    conductor=[native('crop_region',{'bbox':[0,0,500,500]}),
               native('inspect_nemotron',{'image_ids':['crop-1'],'question':'Read the printed mark','purpose':'inspect'}),
               native('submit_answer',final)]
    received=[]
    def handler(request):
        body=json.loads(request.content)
        received.append(body)
        if body.get('tools'):
            return httpx.Response(200,json=conductor.pop(0))
        observed={'status':'observed','answer':'17','findings':['Visible printed17.'],'verdict':'uncertain',
                  'citations':[{'image_id':'crop-1','bbox':[100,100,500,500]}]}
        return httpx.Response(200,json=native(text=json.dumps(observed)))
    install_http(monkeypatch,handler)
    stream=io.BytesIO()
    Image.new('RGB',(200,100),'white').save(stream,format='PNG')
    page=SimpleNamespace(png=stream.getvalue(),width=200,height=100,raster_sha256='a'*64,labels={})
    request=AgentRequest(question='Read the printed mark in the detail.',unit='text',allow_open_model=True)
    result=agent_pipeline.ask('synthetic',page,request)
    assert result['answer']['status']=='answered' and result['answer']['answer']=='17'
    assert result['agent_profile']==OPEN and result['stage']=='open_model_question_agent'
    assert result['hosted_calls']==0 and result['gemini_calls']==[] and result['nemotron_calls']==0
    assert len(result['open_model_calls'])==3 and result['open_specialist_calls']==1
    assert len(result['open_specialist_attempts'])==1
    assert [row['name'] for row in result['tool_trace']]==['crop_region','inspect_nemotron']
    assert len(received)==4
    assert any(item.get('type')=='image_url' for item in received[0]['messages'][1]['content'])
    second=received[1]['messages']
    call_id=next(message['tool_calls'][0]['id'] for message in second if message['role']=='assistant')
    assert next(message['tool_call_id'] for message in second if message['role']=='tool')==call_id
    assert request.allow_gemini is False and request.allow_nemotron is False


def test_open_profile_status_is_configuration_only_and_paid_legacy_reason_route_is_closed(monkeypatch):
    import app
    import agent_pipeline
    monkeypatch.setenv('PLANPROOF_AGENT_PROFILE',OPEN)
    monkeypatch.setenv('PLANPROOF_OPEN_BASE_URL','http://127.0.0.1:8096/v1')
    monkeypatch.setenv('PLANPROOF_OPEN_MODEL','synthetic-open')
    status=app.question_agent_status()
    assert status['configured'] and status['connection_verified'] is False
    assert status['provider']=='open-model-loopback'
    result=agent_pipeline.reason('synthetic',None,None)
    assert result['error_code']=='open_model_profile_requires_full_agent_ask'
