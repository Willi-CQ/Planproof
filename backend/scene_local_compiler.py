"""Optional locally adapted compiler capsule; no network or remote Python code."""
import json
import atexit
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


def translate_raster_call(call,question,scene,unit=None):
    from scene_intent import guard_plan
    expected={'operation','targets','whole_drawing','items','locate','answer_type'}
    if not isinstance(call,dict) or set(call)!=expected:
        raise ValueError('Unexpected interpreter call fields')
    if call['operation']!='count_known' or call['whole_drawing'] is not True or call['answer_type']!='count':
        return None  # Other upstream routes need facts/vision not present here.
    targets=call['targets']
    if not isinstance(targets,list) or not targets or len(targets)>8 or len(set(targets))!=len(targets) or any(t not in KINDS for t in targets):
        raise ValueError('Interpreter returned unknown/duplicate targets')
    if not isinstance(call['locate'],bool) or not isinstance(call['items'],str) or call['items']:
        raise ValueError('Interpreter returned incompatible count fields')
    queries={f'q{i}':{'operation':'count','selection':{'category':target}} for i,target in enumerate(targets)}
    plan=QueryPlan.model_validate({'queries':queries,'formula':'+'.join(queries) if len(queries)>1 else None,
                                  'unit':'count','interpretation':'model:blueline-raster-270m'})
    return guard_plan(question,scene,plan,unit)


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

    def plan(self,question,scene,unit):
        if len(question)>8000:
            raise ValueError('Question exceeds compiler context limit')
        deadline=time.monotonic()+30
        if not self.lock.acquire(timeout=30):
            raise TimeoutError('Local compiler admission exceeded 30 second budget')
        try:
            if self.process is None or self.process.poll() is not None:
                self._start()
            for attempt in range(2):
                if time.monotonic()>=deadline:
                    raise TimeoutError('Local compiler exceeded 30 second budget')
                self.process.stdin.write(json.dumps(raster_request(question))+'\n')
                self.process.stdin.flush()
                try:
                    answer=self.responses.get(timeout=max(.01,deadline-time.monotonic()))
                except queue.Empty as exc:
                    self.close()
                    raise TimeoutError('Local compiler exceeded 30 second budget') from exc
                if answer.get('ok'):
                    return translate_raster_call(answer['call'],question,scene,unit)
                if answer.get('error')!='InvalidCompletion' or attempt or time.monotonic()>=deadline:
                    self.close()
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

    def plan(self,question,scene,unit):
        payload=json.dumps({'question':question,'unit':unit,'inventory':scene.inventory()},ensure_ascii=False)
        if len(payload)>16000:
            return None
        prompt='Compile a drawing query into JSON QueryPlan. Unsupported questions return null. Never answer a quantity.\n'+payload+'\nPLAN:\n'
        with self.lock,self.torch.inference_mode():
            inputs=self.tokenizer(prompt,return_tensors='pt')
            if inputs.input_ids.shape[-1]>4096:
                return None
            output=self.model.generate(**inputs,max_new_tokens=512,max_time=2,do_sample=False,pad_token_id=self.tokenizer.eos_token_id)
        raw=self.tokenizer.decode(output[0,inputs.input_ids.shape[-1]:],skip_special_tokens=True).strip()
        parsed=json.loads(raw)
        if parsed is None:
            return None
        from scene_intent import guard_plan
        return guard_plan(question,scene,QueryPlan.model_validate(parsed),unit)


def local_plan(directory,question,scene,unit=None):
    with _lock:
        root=Path(directory).resolve()
        identity=(str(root),digest(root/'capsule.json'))
        if identity not in _instances:
            receipt=inspect_capsule(root)
            _instances[identity]=BluelineCompiler(root) if receipt['task']=='blueline-raster-compiler-v1' else LocalCompiler(root)
        compiler=_instances[identity]
    return compiler.plan(question,scene,unit)
