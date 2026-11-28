"""Optional locally adapted compiler capsule; no network or remote Python code."""
import json
import atexit
import hashlib
from pathlib import Path
import queue
import re
import shutil
import subprocess
import threading
import time

from scene_readers import digest
from scene_query import QueryPlan

_instances={}
_lock=threading.Lock()
BLUELINE_MODEL_SHA256='dda239ad2dc467cf934c7ff9f2aaa4039f99f41f9387a6291a5e554b5e81ddbc'
BLUELINE_PROTOCOL='blueline-raster-functiongemma-v1'


def compiler_diagnostic(diagnostics,outcome,reason_code,**fields):
    if diagnostics is not None:
        diagnostics.update(outcome=outcome,reason_code=reason_code,**fields)


def typed_call_metadata(call):
    """Bounded, untrusted route metadata; never retain completion/prompt text.

    Free-form items may echo source text or instructions, so only its hash and
    length are retained. Unknown enum values and extra fields are not logged.
    """
    if not isinstance(call,dict):
        return {'shape':'invalid'}
    targets=call.get('targets')
    items=call.get('items')
    return {'operation':call.get('operation') if call.get('operation') in ('count_known','count_other','read') else 'invalid',
            'targets':[target if isinstance(target,str) and target in KINDS else 'invalid' for target in targets[:8]] if isinstance(targets,list) else [],
            'target_count':min(len(targets),1000) if isinstance(targets,list) else None,
            'whole_drawing':call.get('whole_drawing') if type(call.get('whole_drawing')) is bool else None,
            'locate':call.get('locate') if type(call.get('locate')) is bool else None,
            'answer_type':call.get('answer_type') if call.get('answer_type') in ('count','area','length','text') else 'invalid',
            'items_characters':min(len(items),1000000) if isinstance(items,str) else None,
            'items_sha256':hashlib.sha256(items.encode('utf-8',errors='replace')).hexdigest() if isinstance(items,str) else None,
            'unexpected_fields':bool(set(call)-{'operation','targets','whole_drawing','items','locate','answer_type'})}


def semantic_reason(exc):
    """Map our fixed guard messages to stable codes without logging input."""
    reasons={
        'Unresolved conditions cannot become a whole-page count':'unresolved_condition',
        'Unrecognized target or modifier cannot be dropped by the local compiler':'unrecognized_target_or_modifier',
        'Compiler changed requested unit':'requested_unit_changed',
        'Compiler changed requested answer type':'answer_type_changed',
        'Compiler changed recognized count meaning':'recognized_meaning_changed',
        'Unresolved scope or exclusion cannot become a whole-page count':'unresolved_scope_or_exclusion',
        'Unresolved qualifier cannot become a whole-page count':'unresolved_qualifier',
        'Compiler invented a literal source label':'invented_literal_label',
        'Compiler invented a literal source number':'invented_literal_number',
        'Compiler changed recognized area meaning':'recognized_area_meaning_changed',
        'The requested area semantics cannot be completely resolved':'unresolved_area_semantics',
    }
    return reasons.get(str(exc),'semantic_contract_rejected')


def inspect_capsule(directory):
    root=Path(directory).resolve()
    receipt=json.loads((root/'capsule.json').read_text(encoding='utf-8'))
    if receipt.get('task') not in ('drawing-query-plan-v1','blueline-raster-compiler-v1'):
        raise ValueError('Unknown local compiler task')
    if receipt.get('contract_sha256')!=digest(Path(__file__).with_name('scene_query.py')):
        raise ValueError('Compiler capsule does not match query contract')
    if not isinstance(receipt.get('files'),dict) or not receipt['files']:
        raise ValueError('Compiler capsule has no pinned files')
    for relative,expected in receipt['files'].items():
        if not isinstance(relative,str) or not isinstance(expected,str) or not re.fullmatch(r'[a-f0-9]{64}',expected):
            raise ValueError('Compiler capsule has malformed hash records')
        relative_path=Path(relative)
        if relative_path.is_absolute() or '..' in relative_path.parts:
            raise ValueError('Compiler capsule file paths must stay relative')
        target=(root/relative).resolve()
        if root not in target.parents or digest(target)!=expected:
            raise ValueError('Compiler capsule hash mismatch')
    if receipt['task']=='blueline-raster-compiler-v1':
        model=receipt.get('model')
        if receipt.get('protocol')!=BLUELINE_PROTOCOL or receipt['files'].get(model)!=BLUELINE_MODEL_SHA256:
            raise ValueError('Unpinned Blueline model/protocol')
        if receipt.get('worker_sha256')!=digest(Path(__file__).with_name('scene_gguf_worker.mjs')):
            raise ValueError('Compiler worker hash mismatch')
        runtime=Path(receipt.get('runtime_module','')).resolve()
        package=runtime.parent.parent/'package.json'
        if runtime.name!='index.js' or runtime.parent.name!='dist' or runtime.parent.parent.name!='node-llama-cpp' or not runtime.is_file() or not package.is_file():
            raise ValueError('Install the pinned node-llama-cpp runtime before using this capsule')
        metadata=json.loads(package.read_text())
        if metadata.get('name')!='node-llama-cpp' or metadata.get('version')!='3.22.3':
            raise ValueError('Compiler runtime must be node-llama-cpp 3.22.3')
        if receipt.get('runtime_entry_sha256')!=digest(runtime):
            raise ValueError('Compiler runtime entry hash mismatch')
        if receipt.get('runtime_package_sha256')!=digest(package):
            raise ValueError('Compiler runtime package metadata hash mismatch')
    return receipt


def prepare_blueline_capsule(model,destination,runtime_module):
    """Package an already downloaded public model; never installs or fetches files."""
    model=Path(model).resolve()
    destination=Path(destination).resolve()
    runtime_module=Path(runtime_module).resolve()
    if digest(model)!=BLUELINE_MODEL_SHA256:
        raise ValueError('Blueline compiler model does not match reviewed pin')
    destination.mkdir(parents=True,exist_ok=True)
    target=destination/'interpreter-q8_0.gguf'
    if model!=target:
        shutil.copyfile(model,target)
    receipt={'task':'blueline-raster-compiler-v1','protocol':BLUELINE_PROTOCOL,
             'contract_sha256':digest(Path(__file__).with_name('scene_query.py')),
             'worker_sha256':digest(Path(__file__).with_name('scene_gguf_worker.mjs')),
             'files':{target.name:BLUELINE_MODEL_SHA256},'model':target.name,
             'runtime_module':str(runtime_module),'runtime_entry_sha256':digest(runtime_module),
             'runtime_package_sha256':digest(runtime_module.parent.parent/'package.json'),
             'source_revision':'e021f772a83b468796a64ae7e31c9979f9c9be7c',
             'source':'https://huggingface.co/NiceK1/blueline-interpreter-functiongemma-270m',
             'terms':'Gemma terms; upstream card specifies non-commercial provenance',
             'qualified':False}
    (destination/'capsule.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    inspect_capsule(destination)
    return destination


KINDS={
    'window':'windows',
    'door':'doors (doorways fitted with a door leaf)',
    'toilet':'toilet bowls (the fixture: toilets, WCs, WC seats, loos)',
    'sink':'sinks and wash basins (in kitchens and bathrooms together)',
    'shower':'showers','bathtub':'bathtubs','sauna':'saunas (sauna rooms)',
    'kitchen':'kitchens (including kitchenettes)','bedroom':'bedrooms',
    'wc_room':'separate WC rooms (toilet rooms as rooms, not the fixture in them)',
    'bathroom':'bathrooms (bathrooms and washrooms; a separate WC room is not one)',
    'balcony':'balconies','floor':'storeys (how many floors or storeys the image shows)',
}


def raster_request(question):
    """Reimplement the model card's public wire protocol, not upstream code.

    This preserves original token framing, first instruction line, schema ordering
    and raster menu vocabulary. No image or evaluator answer enters the prompt.
    """
    if any(token in question for token in ('<start_of_turn>','<end_of_turn>','<bos>','<eos>')):
        raise ValueError('Question contains reserved compiler framing tokens')
    schema={'type':'object','properties':{
        'operation':{'type':'string','enum':['count_known','count_other','read']},
        'targets':{'type':'array','items':{'type':'string','enum':list(KINDS)}},
        'whole_drawing':{'type':'boolean'},'items':{'type':'string'},
        'locate':{'type':'boolean'},'answer_type':{'type':'string','enum':['count','area','length','text']},
    },'additionalProperties':False}
    schema['required']=list(schema['properties'])
    hint='Call: operation count_known|count_other|read; targets ['+'|'.join(KINDS)+']; whole_drawing true|false; items text; locate true|false; answer_type count|area|length|text'
    developer='You decide how a question about a drawing image (a floor plan, or a sheet of a drawing set) is answered. The program has three ways:\n'+hint+'\n\nKinds for count_known:\n'+'\n'.join('- '+key+': '+description for key,description in KINDS.items())
    prompt='<start_of_turn>developer\n'+developer+'<end_of_turn>\n<start_of_turn>user\nQuestion: '+question+'<end_of_turn>\n<start_of_turn>model\n'
    return {'prompt':prompt,'schema':schema}


def translate_raster_call(call,question,scene,unit=None,diagnostics=None):
    from scene_intent import guard_plan
    if diagnostics is not None:
        diagnostics['typed_call']=typed_call_metadata(call)
    expected={'operation','targets','whole_drawing','items','locate','answer_type'}
    if not isinstance(call,dict) or set(call)!=expected:
        compiler_diagnostic(diagnostics,'invalid_call','call_fields_invalid')
        raise ValueError('Unexpected interpreter call fields')
    if (call['operation'] not in ('count_known','count_other','read')
            or type(call['whole_drawing']) is not bool or type(call['locate']) is not bool
            or call['answer_type'] not in ('count','area','length','text')
            or not isinstance(call['items'],str) or not isinstance(call['targets'],list)):
        compiler_diagnostic(diagnostics,'invalid_call','call_types_invalid')
        raise ValueError('Interpreter returned incompatible call types')
    if call['operation']!='count_known' or call['whole_drawing'] is not True or call['answer_type']!='count':
        compiler_diagnostic(diagnostics,'unsupported_route','route_requires_unimplemented_evidence')
        return None  # Other upstream routes need facts/vision not present here.
    targets=call['targets']
    if not isinstance(targets,list) or not targets or len(targets)>8 or any(not isinstance(t,str) or t not in KINDS for t in targets) or len(set(targets))!=len(targets):
        compiler_diagnostic(diagnostics,'invalid_call','targets_invalid')
        raise ValueError('Interpreter returned unknown/duplicate targets')
    if not isinstance(call['locate'],bool) or not isinstance(call['items'],str) or call['items']:
        compiler_diagnostic(diagnostics,'invalid_call','count_fields_incompatible')
        raise ValueError('Interpreter returned incompatible count fields')
    queries={f'q{i}':{'operation':'count','selection':{'category':target}} for i,target in enumerate(targets)}
    plan=QueryPlan.model_validate({'queries':queries,'formula':'+'.join(queries) if len(queries)>1 else None,
                                  'unit':'count','interpretation':'model:blueline-raster-270m'})
    try:
        plan=guard_plan(question,scene,plan,unit)
    except ValueError as exc:
        compiler_diagnostic(diagnostics,'semantic_guard_failure',semantic_reason(exc))
        raise
    compiler_diagnostic(diagnostics,'accepted','typed_plan_accepted')
    return plan


class BluelineCompiler:
    """Hash-verified CPU GGUF worker; serialized requests and bounded wall time."""
    def __init__(self,directory):
        self.root=Path(directory).resolve()
        self.receipt=inspect_capsule(self.root)
        self.lock=threading.Lock()
        self.process=None
        self.responses=queue.Queue()
        atexit.register(self.close)

    def close(self):
        process=self.process
        self.process=None
        if process is not None and process.poll() is None:
            process.kill()
            process.wait(timeout=5)

    def _start(self):
        worker=Path(__file__).with_name('scene_gguf_worker.mjs')
        self.responses=queue.Queue()
        self.process=subprocess.Popen(['node',str(worker),str(self.root/self.receipt['model']),self.receipt['runtime_module']],
                                      stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,encoding='utf-8',bufsize=1)
        process=self.process
        responses=self.responses
        def collect():
            try:
                for line in process.stdout:
                    if line.startswith('PLANPROOF_JSON:'):
                        responses.put(json.loads(line.removeprefix('PLANPROOF_JSON:')))
            except (OSError,ValueError):
                pass
            finally:
                responses.put({'ok':False,'error':'WorkerExited'})
        threading.Thread(target=collect,daemon=True).start()

    def plan(self,question,scene,unit,diagnostics=None):
        if len(question)>8000:
            compiler_diagnostic(diagnostics,'invalid_call','question_context_limit')
            raise ValueError('Question exceeds compiler context limit')
        deadline=time.monotonic()+30
        if not self.lock.acquire(timeout=30):
            compiler_diagnostic(diagnostics,'timeout','admission_deadline')
            raise TimeoutError('Local compiler admission exceeded 30 second budget')
        try:
            if self.process is None or self.process.poll() is not None:
                self._start()
            for attempt in range(2):
                if diagnostics is not None:
                    diagnostics['attempts']=attempt+1
                if time.monotonic()>=deadline:
                    compiler_diagnostic(diagnostics,'timeout','generation_deadline')
                    raise TimeoutError('Local compiler exceeded 30 second budget')
                self.process.stdin.write(json.dumps(raster_request(question))+'\n')
                self.process.stdin.flush()
                try:
                    answer=self.responses.get(timeout=max(.01,deadline-time.monotonic()))
                except queue.Empty as exc:
                    self.close()
                    compiler_diagnostic(diagnostics,'timeout','generation_deadline')
                    raise TimeoutError('Local compiler exceeded 30 second budget') from exc
                if not isinstance(answer,dict) or type(answer.get('ok')) is not bool:
                    self.close()
                    compiler_diagnostic(diagnostics,'invalid_completion','worker_response_shape_invalid')
                    raise RuntimeError('Local compiler worker returned an invalid response')
                if answer.get('ok'):
                    return translate_raster_call(answer.get('call'),question,scene,unit,diagnostics)
                invalid=answer.get('error')=='InvalidCompletion'
                if invalid and diagnostics is not None:
                    diagnostics['invalid_completions']=diagnostics.get('invalid_completions',0)+1
                if answer.get('error')!='InvalidCompletion' or attempt or time.monotonic()>=deadline:
                    self.close()
                    compiler_diagnostic(diagnostics,'invalid_completion' if invalid else 'runtime_error',
                                        'completion_decode_failed' if invalid else 'worker_failed')
                    raise RuntimeError('Local compiler worker failed')
            return None
        finally:
            self.lock.release()


class LocalCompiler:
    def __init__(self,directory):
        root=Path(directory).resolve()
        receipt=inspect_capsule(root)
        if receipt['task']!='drawing-query-plan-v1':
            raise ValueError('Expected a PlanProof transformer compiler capsule')
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch=torch
        self.tokenizer=AutoTokenizer.from_pretrained(str(root),local_files_only=True,trust_remote_code=False)
        self.model=AutoModelForCausalLM.from_pretrained(str(root),local_files_only=True,trust_remote_code=False,use_safetensors=True).eval()
        self.lock=threading.Lock()

    def plan(self,question,scene,unit,diagnostics=None):
        payload=json.dumps({'question':question,'unit':unit,'inventory':scene.inventory()},ensure_ascii=False)
        if len(payload)>16000:
            compiler_diagnostic(diagnostics,'unsupported_route','inventory_context_limit')
            return None
        prompt='Compile a drawing query into JSON QueryPlan. Unsupported questions return null. Never answer a quantity.\n'+payload+'\nPLAN:\n'
        with self.lock,self.torch.inference_mode():
            inputs=self.tokenizer(prompt,return_tensors='pt')
            if inputs.input_ids.shape[-1]>4096:
                compiler_diagnostic(diagnostics,'unsupported_route','inventory_context_limit')
                return None
            output=self.model.generate(**inputs,max_new_tokens=512,max_time=2,do_sample=False,pad_token_id=self.tokenizer.eos_token_id)
        raw=self.tokenizer.decode(output[0,inputs.input_ids.shape[-1]:],skip_special_tokens=True).strip()
        try:
            parsed=json.loads(raw)
        except ValueError:
            compiler_diagnostic(diagnostics,'invalid_completion','completion_decode_failed')
            raise
        if parsed is None:
            compiler_diagnostic(diagnostics,'unsupported_route','model_returned_null')
            return None
        from scene_intent import guard_plan
        try:
            plan=QueryPlan.model_validate(parsed)
        except ValueError:
            compiler_diagnostic(diagnostics,'invalid_call','query_schema_invalid')
            raise
        try:
            plan=guard_plan(question,scene,plan,unit)
        except ValueError as exc:
            compiler_diagnostic(diagnostics,'semantic_guard_failure',semantic_reason(exc))
            raise
        compiler_diagnostic(diagnostics,'accepted','typed_plan_accepted')
        return plan


def local_plan(directory,question,scene,unit=None,diagnostics=None):
    if diagnostics is not None:
        diagnostics.clear()
        diagnostics.update(outcome='pending',reason_code='compiler_not_finished',attempts=0,invalid_completions=0)
    try:
        with _lock:
            root=Path(directory).resolve()
            identity=(str(root),digest(root/'capsule.json'))
            if identity not in _instances:
                receipt=inspect_capsule(root)
                _instances[identity]=BluelineCompiler(root) if receipt['task']=='blueline-raster-compiler-v1' else LocalCompiler(root)
            compiler=_instances[identity]
    except (ImportError,OSError,ValueError,RuntimeError):
        compiler_diagnostic(diagnostics,'unavailable','capsule_or_runtime_unavailable')
        raise
    try:
        return compiler.plan(question,scene,unit,diagnostics)
    except (TimeoutError,ImportError,OSError,ValueError,RuntimeError) as exc:
        if diagnostics is not None and diagnostics['outcome']=='pending':
            compiler_diagnostic(diagnostics,'timeout' if isinstance(exc,TimeoutError) else 'runtime_error',
                                'compiler_deadline' if isinstance(exc,TimeoutError) else 'compiler_execution_failed')
        raise
