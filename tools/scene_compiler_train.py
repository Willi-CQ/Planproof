"""One optional supervised 270M adaptation from an already licensed LOCAL base.

Never downloads gated weights or uses challenge questions. Training records must
be independently generated from the QueryPlan contract and not sealed cases.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train(base,records,output,contract,minutes):
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainerCallback, TrainingArguments
    import torch
    if output.exists():
        raise ValueError('One immutable adaptation attempt; choose a fresh output')
    rows=[json.loads(line) for line in records.read_text().splitlines()]
    if any(r.get('origin')!='synthetic-contract-v1' for r in rows):
        raise ValueError('Only synthetic contract examples may train the compiler')
    tokenizer=AutoTokenizer.from_pretrained(str(base),local_files_only=True,trust_remote_code=False)
    tokenizer.pad_token=tokenizer.eos_token
    model=AutoModelForCausalLM.from_pretrained(str(base),local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.bfloat16)
    items=[]
    for row in rows:
        prompt=row['prompt']+'\nPLAN:\n'
        prefix=tokenizer(prompt,add_special_tokens=False)['input_ids']
        answer=tokenizer(json.dumps(row['plan'],separators=(',',':'))+tokenizer.eos_token,add_special_tokens=False)['input_ids']
        if len(prefix)+len(answer)>2048:
            continue
        items.append({'input_ids':prefix+answer,'attention_mask':[1]*(len(prefix)+len(answer)), 'labels':[-100]*len(prefix)+answer})
    if len(items)<100:
        raise ValueError('Need at least100 bounded synthetic contract examples')
    started=time.monotonic()
    class Deadline(TrainerCallback):
        def on_step_end(self,args,state,control,**kwargs):
            if time.monotonic()-started>minutes*60:
                control.should_training_stop=True
            return control
    args=TrainingArguments(output_dir=str(output),num_train_epochs=2,max_steps=300,per_device_train_batch_size=4,gradient_accumulation_steps=4,
                           learning_rate=2e-5,bf16=True,save_strategy='no',report_to=[],seed=49,dataloader_num_workers=2)
    Trainer(model=model,args=args,train_dataset=Dataset.from_list(items),data_collator=DataCollatorForSeq2Seq(tokenizer,padding=True),callbacks=[Deadline()]).train()
    model.save_pretrained(output,safe_serialization=True)
    tokenizer.save_pretrained(output)
    files={p.name:sha(p) for p in output.iterdir() if p.is_file()}
    receipt={'task':'drawing-query-plan-v1','contract_sha256':sha(contract),'files':files,'training_records_sha256':sha(records),
             'base_config_sha256':sha(base/'config.json'),'seconds':time.monotonic()-started,'qualified':False,
             'limit':'Synthetic grammar fit; no claim of general question accuracy'}
    (output/'capsule.json').write_text(json.dumps(receipt,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('base','records','output','contract'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--minutes',type=float,default=15)
    args=p.parse_args()
    if not 0<args.minutes<=15:
        p.error('Compiler adaptation limit15minutes')
    train(args.base,args.records,args.output,args.contract,args.minutes)
