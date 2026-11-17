"""Job-local full-agent transport; native GGUF chat/tools, no hosted fallback.

The host retains tools, budgets, image registration and evidence validation.
Only the wire protocol changes. Model/tool text is untrusted data.
"""
from __future__ import annotations

import asyncio
import base64
import copy
import ipaddress
import json
import math
import os
import re
import threading
import time
from types import SimpleNamespace
from urllib.parse import urlsplit

import httpx
from google.genai import types
from jsonschema import Draft202012Validator,SchemaError,ValidationError

from gemini_transport import ProviderFailure,ProviderGate,ResilientGeminiTransport,RetryPolicy,failure_info

MAX_BODY=32*1024*1024
MAX_REPLY=2*1024*1024
_gates={}
_lock=threading.Lock()


def configured_thinking():
    """Explicit local-provider runtime adaptation; existing default stays true."""
    value=os.getenv('PLANPROOF_OPEN_ENABLE_THINKING','true').strip().lower()
    if value not in ('true','false'):
        raise ValueError('PLANPROOF_OPEN_ENABLE_THINKING must be true or false')
    return value=='true'


def failure(code,category='client_error',retryable=False,**fields):
    return ProviderFailure({'error_code':code,'category':category,'retryable':retryable,**fields})


def local_endpoint(value):
    """Literal loopback only: no DNS, proxies, redirects, credentials or URLs."""
    try:
        parsed=urlsplit(value)
        address=ipaddress.ip_address(parsed.hostname or '')
        port=parsed.port
    except (TypeError,ValueError):
        raise ValueError('A literal loopback model endpoint is required') from None
    if (parsed.scheme!='http' or not address.is_loopback or port is None or not 1<=port<=65535
            or parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment
            or parsed.path.rstrip('/')!='/v1'):
        raise ValueError('A loopback HTTP endpoint with explicit port and /v1 path is required')
    return value.rstrip('/')


def settings():
    endpoint=local_endpoint(os.getenv('PLANPROOF_OPEN_BASE_URL',''))
    model=os.getenv('PLANPROOF_OPEN_MODEL','').strip()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_./:-]{0,119}',model):
        raise ValueError('An explicit served open model alias is required')
    return endpoint,model


def shared_local_gate(endpoint,model):
    with _lock:
        identity=(endpoint,model)
        if identity not in _gates:
            if len(_gates)>=16:
                raise ValueError('Too many local model endpoints in one process')
            gate=ProviderGate()
            # One GGUF worker initially: parallel host tools queue with a deadline.
            gate.slots=threading.BoundedSemaphore(1)
            _gates[identity]=gate
        return _gates[identity]


def strict_json(raw):
    def pairs(items):
        result={}
        for key,value in items:
            if key in result:
                raise ValueError('Duplicate JSON key')
            result[key]=value
        return result
    def constant(value):
        raise ValueError('Nonfinite JSON number')
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=constant)


def bounded_json(value):
    """Reject oversized/nonfinite/deep argument or tool-result structures."""
    pending=[(value,0)]
    visited=0
    while pending:
        item,depth=pending.pop()
        visited+=1
        if depth>32 or visited>20000:
            raise ValueError('JSON structure exceeds bounds')
        if isinstance(item,dict):
            if any(not isinstance(key,str) for key in item):
                raise ValueError('JSON object keys must be strings')
            pending.extend((child,depth+1) for child in item.values())
        elif isinstance(item,list):
            pending.extend((child,depth+1) for child in item)
        elif isinstance(item,float) and not math.isfinite(item):
            raise ValueError('Nonfinite JSON value')
        elif item is not None and not isinstance(item,(str,int,float,bool)):
            raise ValueError('Unsupported JSON value')
    return json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':'))


def validate_image_url(value):
    if not isinstance(value,str) or len(value)>MAX_BODY or not re.fullmatch(
            r'data:image/(?:jpeg|png|webp);base64,[A-Za-z0-9+/]+={0,2}',value):
        raise ValueError('Only bounded inline image data is allowed')
    return value


def wire_tools(tools):
    converted=[]
    for tool in tools:
        name=tool.name
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,79}',name or ''):
            raise ValueError('Invalid host tool name')
        schema=tool.parameters_json_schema
        if not isinstance(schema,dict):
            raise ValueError('A host JSON tool schema is required')
        Draft202012Validator.check_schema(schema)
        converted.append({'type':'function','function':{'name':name,'description':tool.description or '',
                                                        'parameters':copy.deepcopy(schema)}})
    if len(converted)>48 or len({tool['function']['name'] for tool in converted})!=len(converted):
        raise ValueError('Invalid host tool menu')
    return converted


def wire_messages(history,instruction):
    messages=[{'role':'system','content':instruction}]
    pending={}
    seen=set()
    for content in history:
        if content.role not in ('model','user'):
            raise ValueError('Unsupported conversation role')
        model=content.role=='model'
        if model and pending:
            raise ValueError('Tool results must follow their assistant call')
        chunks=[]
        calls=[]
        reasoning=[]
        for part in content.parts or []:
            if part.function_call:
                function=part.function_call
                identifier=function.id
                if not model or not identifier or identifier in seen:
                    raise ValueError('Tool calls require unique stable IDs')
                args=dict(function.args or {})
                calls.append({'id':identifier,'type':'function','function':{'name':function.name,'arguments':bounded_json(args)}})
                pending[identifier]=function.name
                seen.add(identifier)
            elif part.function_response:
                response=part.function_response
                identifier=response.id
                if model or identifier not in pending or pending[identifier]!=response.name:
                    raise ValueError('Tool result does not match a pending call')
                if chunks:
                    messages.append({'role':'user','content':chunks})
                    chunks=[]
                messages.append({'role':'tool','tool_call_id':identifier,'content':bounded_json(dict(response.response or {}))})
                del pending[identifier]
            elif part.inline_data:
                if model or part.inline_data.mime_type not in ('image/jpeg','image/png','image/webp'):
                    raise ValueError('Unexpected inline media')
                encoded=base64.b64encode(part.inline_data.data).decode('ascii')
                value=validate_image_url('data:'+part.inline_data.mime_type+';base64,'+encoded)
                chunks.append({'type':'image_url','image_url':{'url':value}})
            elif part.text:
                if model and part.thought:
                    reasoning.append(part.text)
                else:
                    chunks.append({'type':'text','text':part.text})
            else:
                raise ValueError('Unsupported conversation part')
        if model:
            if any(chunk['type']!='text' for chunk in chunks):
                raise ValueError('Unexpected assistant media')
            message={'role':'assistant','content':'\n'.join(chunk['text'] for chunk in chunks) or None}
            if calls:
                message['tool_calls']=calls
            if reasoning:
                message['reasoning_content']='\n'.join(reasoning)
            messages.append(message)
        elif chunks:
            if pending:
                raise ValueError('Tool responses must precede new user images/text')
            messages.append({'role':'user','content':chunks})
    if pending:
        raise ValueError('Unresolved tool calls in conversation')
    return messages


def usage_metadata(value):
    value=value if isinstance(value,dict) else {}
    fields={}
    for source,target in (('prompt_tokens','prompt_token_count'),('completion_tokens','candidates_token_count'),('total_tokens','total_token_count')):
        number=value.get(source)
        if type(number) is int and 0<=number<=100000000:
            fields[target]=number
    return types.GenerateContentResponseUsageMetadata(**fields)


def bridge_response(payload,tools,request_number):
    """Interpret only native server fields; never scrape arbitrary prose as tools."""
    try:
        choices=payload['choices']
        if not isinstance(choices,list) or len(choices)!=1:
            raise ValueError('Expected one model choice')
        choice=choices[0]
        message=choice['message']
        finish=choice.get('finish_reason')
        if not isinstance(message,dict):
            raise ValueError('Invalid model message')
        if finish=='length':
            return types.GenerateContentResponse(candidates=[types.Candidate(finish_reason='MAX_TOKENS')],usage_metadata=usage_metadata(payload.get('usage')))
        if finish not in ('stop','tool_calls'):
            raise failure('OpenModelIncompleteResponse','incomplete_response',True,finish_reason='OTHER')
        allowed={tool['function']['name']:tool['function']['parameters'] for tool in tools}
        calls=message.get('tool_calls') or []
        if not isinstance(calls,list) or len(calls)>12:
            raise ValueError('Invalid native tool calls')
        parts=[]
        reasoning=message.get('reasoning_content')
        if reasoning:
            if not isinstance(reasoning,str):
                raise ValueError('Invalid reasoning field')
            parts.append(types.Part(text=reasoning,thought=True))
        text=message.get('content')
        if text is not None:
            if not isinstance(text,str):
                raise ValueError('Invalid content field')
            if text:
                parts.append(types.Part.from_text(text=text))
        identifiers=set()
        for index,call in enumerate(calls):
            if not isinstance(call,dict) or call.get('type')!='function':
                raise ValueError('Invalid native function call')
            function=call['function']
            name=function['name']
            if name not in allowed:
                raise ValueError('Unregistered host tool')
            raw=function['arguments']
            args=strict_json(raw) if isinstance(raw,str) and len(raw)<=200000 else raw
            if not isinstance(args,dict) or len(bounded_json(args))>200000:
                raise ValueError('Invalid function arguments')
            Draft202012Validator(allowed[name]).validate(args)
            native_id=call.get('id') or f'generated-{index}'
            if not isinstance(native_id,str) or not re.fullmatch(r'[A-Za-z0-9_.:-]{1,128}',native_id) or native_id in identifiers:
                raise ValueError('Invalid tool call ID')
            identifiers.add(native_id)
            # Some local servers restart call numbering each turn. Namespace
            # once, then retain the exact host ID through call/result history.
            identifier=f'pp-open-{request_number}-{index}-{native_id[:80]}'
            parts.append(types.Part(function_call=types.FunctionCall(name=name,args=args,id=identifier)))
        if not parts or not calls and not text:
            raise ValueError('Empty model response')
        return types.GenerateContentResponse(candidates=[types.Candidate(finish_reason='STOP',content=types.Content(role='model',parts=parts))],
                                             usage_metadata=usage_metadata(payload.get('usage')))
    except ProviderFailure:
        raise
    except (ValueError,KeyError,TypeError,RecursionError,ValidationError,SchemaError):
        raise failure('OpenModelInvalidResponse','incomplete_response',True,finish_reason='MALFORMED_FUNCTION_CALL') from None


class OpenModelTransport(ResilientGeminiTransport):
    """Use the original bounded transport/host state machine with loopback I/O."""
    is_local=True

    def __init__(self,endpoint,model,*,instruction,policy=None,enable_thinking=None):
        self.endpoint=local_endpoint(endpoint)
        if not isinstance(model,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_./:-]{0,119}',model):
            raise ValueError('An explicit served open model alias is required')
        self.enable_thinking=configured_thinking() if enable_thinking is None else bool(enable_thinking)
        try:
            self.max_tokens=int(os.getenv('PLANPROOF_OPEN_MAX_TOKENS','8192'))
        except ValueError:
            raise ValueError('Invalid local model output token cap') from None
        if not 1<=self.max_tokens<=8192:
            raise ValueError('Local model output token cap must be1..8192')
        self.specialist_events=[]
        super().__init__('no-hosted-credential',model,instruction=instruction,
                         policy=policy or RetryPolicy(attempts=2,attempt_seconds=35,turn_seconds=70,max_requests=10,minimum_attempt_seconds=10),
                         gate=shared_local_gate(self.endpoint,model))

    def _check_execution(self):
        # The explicit local profile may run with hosted providers disabled.
        local_endpoint(self.endpoint)

    def generation_profile(self):
        return {'max_output_tokens':self.max_tokens,'enable_thinking':self.enable_thinking,
                'temperature':1.0 if self.enable_thinking else .7,'top_p':.95 if self.enable_thinking else .8,
                'top_k':20,'presence_penalty':1.5,'repeat_penalty':1.0}

    async def request(self,messages,tools,seconds,*,max_tokens,enable_thinking,response_format=None):
        body={'model':self.model,'messages':messages,'stream':False,'max_tokens':max_tokens,
              'temperature':1.0 if enable_thinking else .7,'top_p':.95 if enable_thinking else .8,
              'top_k':20,'presence_penalty':1.5,'repeat_penalty':1.0,
              'chat_template_kwargs':{'enable_thinking':enable_thinking}}
        if tools:
            body.update(tools=tools,tool_choice='auto',parallel_tool_calls=True)
        if response_format:
            body['response_format']=response_format
        data=bounded_json(body).encode('utf-8')
        if len(data)>MAX_BODY:
            raise failure('OpenModelRequestTooLarge','configuration')
        async with httpx.AsyncClient(trust_env=False,follow_redirects=False,timeout=httpx.Timeout(seconds,connect=min(5,seconds))) as client:
            async with asyncio.timeout(seconds):
                async with client.stream('POST',self.endpoint+'/chat/completions',content=data,headers={'Content-Type':'application/json'}) as response:
                    if response.status_code!=200:
                        code=response.status_code
                        category='rate_limit' if code==429 else 'timeout' if code==408 else 'server_error' if code>=500 else 'request_error'
                        raise failure('OpenModelHTTPError',category,code in (408,429,500,502,503,504),http_status=code)
                    chunks=[]
                    size=0
                    async for chunk in response.aiter_bytes():
                        size+=len(chunk)
                        if size>MAX_REPLY:
                            raise failure('OpenModelResponseTooLarge','incomplete_response')
                        chunks.append(chunk)
        try:
            payload=strict_json(b''.join(chunks))
            if not isinstance(payload,dict):
                raise ValueError('Invalid response shape')
        except (ValueError,UnicodeError,RecursionError):
            raise failure('OpenModelInvalidJSON','incomplete_response',True) from None
        return payload

    async def _generate_async(self,history,tools,seconds):
        try:
            converted=wire_tools(tools)
            messages=wire_messages(history,self.instruction)
        except (ValueError,SchemaError):
            raise failure('OpenModelInvalidHostContract','configuration') from None
        payload=await self.request(messages,converted,seconds,max_tokens=self.max_tokens,enable_thinking=self.enable_thinking)
        return bridge_response(payload,converted,self.request_count)


class OpenModelBackend:
    """VisualSpecialist-compatible backend; reuses its existing strict evidence checks."""
    def __init__(self,transport):
        self.transport=transport
        self.settings={'timeout_seconds':30,'retries':0,'max_tokens':2048}

    def complete(self,messages):
        # Only registered in-memory images are accepted, never server-side URLs.
        for message in messages:
            content=message.get('content')
            if isinstance(content,list):
                for item in content:
                    if item.get('type')=='image_url':
                        validate_image_url(item.get('image_url',{}).get('url'))
                    elif item.get('type')!='text' or not isinstance(item.get('text'),str):
                        raise ValueError('Unsupported local specialist content')
        seconds=max(1,min(30,float(self.settings['timeout_seconds'])))
        started=time.monotonic()
        gate=self.transport.gate
        acquired=False
        try:
            gate.check()
            acquired=gate.slots.acquire(timeout=seconds)
            if not acquired:
                raise failure('OpenModelSpecialistQueueTimeout','timeout',True)
            remaining=seconds-(time.monotonic()-started)
            if remaining<=0:
                raise failure('OpenModelSpecialistDeadline','timeout',True)
            payload=asyncio.run(self.transport.request(messages,[],remaining,
                max_tokens=min(6144,self.transport.max_tokens,int(self.settings['max_tokens'])),enable_thinking=False,response_format={'type':'json_object'}))
            response=bridge_response(payload,[],0)
            from gemini_transport import response_candidate
            candidate=response_candidate(response)
            text=''.join(part.text for part in candidate.content.parts if part.text and not part.thought)
            self.transport.specialist_events.append({'status':'ok','seconds':round(time.monotonic()-started,3),
                                                     'provider':'open-model-loopback','role':'specialist'})
            return {'content':text,'usage':usage_metadata(payload.get('usage')).model_dump(mode='json',exclude_none=True),
                    'provider':'open-model-loopback','model':self.transport.model}
        except Exception as exc:
            self.transport.specialist_events.append({**failure_info(exc),'seconds':round(time.monotonic()-started,3),
                                                     'provider':'open-model-loopback','role':'specialist'})
            raise
        finally:
            if acquired:
                gate.slots.release()


def specialist_service(transport):
    from visual_specialist import VisualSpecialist
    return VisualSpecialist(SimpleNamespace(backends={'feedback':OpenModelBackend(transport)}))
