"""Optional locally adapted compiler capsule; no network or remote Python code."""
import json
from pathlib import Path
import threading

from scene_readers import digest
from scene_query import QueryPlan

_instances={}
_lock=threading.Lock()


class LocalCompiler:
    def __init__(self,directory):
        root=Path(directory).resolve()
        receipt=json.loads((root/'capsule.json').read_text())
        if receipt.get('task')!='drawing-query-plan-v1' or receipt.get('contract_sha256')!=digest(Path(__file__).with_name('scene_query.py')):
            raise ValueError('Compiler capsule does not match query contract')
        for relative,expected in receipt['files'].items():
            target=(root/relative).resolve()
            if root not in target.parents or digest(target)!=expected:
                raise ValueError('Compiler capsule hash mismatch')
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
        return None if parsed is None else QueryPlan.model_validate(parsed)


def local_plan(directory,question,scene,unit=None):
    with _lock:
        if directory not in _instances:
            _instances[directory]=LocalCompiler(directory)
        compiler=_instances[directory]
    return compiler.plan(question,scene,unit)
