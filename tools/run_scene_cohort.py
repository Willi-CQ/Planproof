"""One terminal attempt per frozen question, without opening evaluator files.

Supports the candidate, its gold-fact reasoning isolation, and unchanged V6 with
conservative per-provider reservations covering all permitted internal retries.
Use one shared spend ledger for every trial. Partial outputs are never overwritten.
"""
# ruff: noqa: E402
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'backend'))
from app import get_page, register_image, register_page
import agent_pipeline
import question_agent
from question_agent import AgentRequest
from scene_agent import HostedCompiler, answer_scene, stored_scene
from scene_budget import SpendLedger,usage_upper_bound
from scene_contracts import DrawingScene
from scene_store import SceneStore
from scene_readers import recipe, scene_key
from scene_protocol import digest


def metered_legacy(request,root):
    """Runner-local wrappers only; qualified production implementation unchanged."""
    pricing=HostedCompiler(request,root).pricing
    ledger=SpendLedger(Path(os.environ['PLANPROOF_SCENE_SPEND_LEDGER']))
    Base=question_agent.GeminiTransport
    class MeteredTransport(Base):
        def generate(self,*args,**kwargs):
            # A failed attempt may be billable. Reserve for every permitted retry.
            ceiling=float(pricing['max_call_eur'])
            token=ledger.admit(ceiling*self.policy.attempts,'qualified-v6:gemini','qualification')
            before=self.request_count
            response=super().generate(*args,**kwargs)
            price=usage_upper_bound(getattr(response,'usage_metadata',None),pricing)
            if price is not None:
                ledger.settle(token,price+max(0,self.request_count-before-1)*ceiling)
            return response
    original_factory=agent_pipeline.specialist_service
    class MeteredSpecialist:
        def __init__(self):
            self.inner=original_factory()
        def __getattr__(self,name):
            target=getattr(self.inner,name)
            if name not in ('inspect','answer','review'):
                return target
            def wrapped(*args,**kwargs):
                tariff=pricing.get('nemotron')
                actual=self.inner.service.backends['feedback'].settings.get('model')
                if not tariff or tariff.get('model')!=actual:
                    raise ValueError('Nemotron tariff must match qualified provider model')
                token=ledger.admit(float(tariff['max_call_eur']),'qualified-v6:nemotron','qualification')
                response=target(*args,**kwargs)
                price=usage_upper_bound(response.get('completion',{}).get('usage',{}),tariff)
                if price is not None:
                    ledger.settle(token,price)
                return response
            return wrapped
    question_agent.GeminiTransport=MeteredTransport
    agent_pipeline.specialist_service=MeteredSpecialist


def run(args):
    if args.output.exists():
        raise ValueError('Never overwrite or automatically replay an existing trial')
    binding=json.loads((args.pack/'binding.json').read_text())
    if digest(args.pack/'manifest.json')!=binding['manifest_sha256']:
        raise ValueError('Frozen manifest changed')
    cases=json.loads((args.pack/'manifest.json').read_text())['cases']
    def source_path(case):
        path=case['input_path']
        if args.input_prefix_from:
            if not path.startswith(args.input_prefix_from):
                raise ValueError('Source path outside explicit migration prefix')
            path=str(args.input_prefix_to)+path[len(args.input_prefix_from):].replace('\\','/')
        return Path(path)
    if any('expected' in c or 'answer' in c for c in cases):
        raise ValueError('Evaluator labels leaked into public cases')
    for case in cases:
        if digest(source_path(case))!=case['input_sha256']:
            raise ValueError('Frozen drawing changed')
    os.environ['PLANPROOF_AGENT_PROFILE']=args.profile
    os.environ['PLANPROOF_SCENE_ROOT']=str(args.output.parent/(args.output.stem+'-scene-cache'))
    os.environ['PLANPROOF_SCENE_SPEND_LEDGER']=str(args.ledger.resolve())
    os.environ['PLANPROOF_SCENE_SPEND_PHASE']='qualification'
    args.output.parent.mkdir(parents=True,exist_ok=True)
    request=AgentRequest(question='preflight',allow_gemini=args.allow_gemini,allow_nemotron=args.allow_nemotron)
    if args.profile=='qualified-v6':
        if not args.allow_gemini or not args.allow_nemotron:
            raise ValueError('Qualified V6 requires both existing provider permissions')
        metered_legacy(request,args.output.parent)
    with args.output.open('x',encoding='utf-8') as stream:
        for case in cases:
            started=time.monotonic()
            row={'id':case['id'],'manifest_sha256':binding['manifest_sha256'],'input_sha256':case['input_sha256'],
                 'question':case['question'],'profile':args.profile,'started_at':datetime.now(timezone.utc).isoformat(),
                 'labels_used_for_inference':False,'reasoning_isolation':args.gold_facts is not None}
            try:
                path=source_path(case)
                payload=path.read_bytes()
                page_number=case.get('page_index',0)+1
                uploaded=register_page(payload,page_number) if path.suffix.lower()=='.pdf' else register_image(payload,page_number)
                _,page=get_page(uploaded.document_id)
                request=AgentRequest(question=case['question'],unit=case.get('unit'),allow_gemini=args.allow_gemini,allow_nemotron=args.allow_nemotron)
                if args.gold_facts:
                    snapshot=DrawingScene.model_validate_json((args.gold_facts/(case['drawing_id']+'.json')).read_text())
                    config=recipe(json.loads(os.getenv('PLANPROOF_SCENE_MODEL_SPECS','[]')))
                    if snapshot.source_sha256!=page.source_sha256 or snapshot.key!=scene_key(page,page.page_index,config):
                        raise ValueError('Gold facts do not match source or serving recipe')
                    store=SceneStore(args.output.parent/(args.output.stem+'-gold-cache')/case['drawing_id'])
                    try:
                        store.save(snapshot)
                        result=answer_scene(page,request,store=store)
                        row['scene_snapshot']=store.load(snapshot.key).model_dump()
                    finally:
                        store.close()
                else:
                    result=agent_pipeline.ask(uploaded.document_id,page,request)
                    if args.profile=='scene-v1':
                        _,snapshot=stored_scene(page)
                        if snapshot:
                            row['scene_snapshot']=snapshot.model_dump()
                row.update(status='completed',result=result)
            except Exception as exc:
                row.update(status='failed',error_code=type(exc).__name__,result={})
            row['seconds']=time.monotonic()-started
            stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
            stream.flush()
            print(json.dumps({'id':case['id'],'status':row['status'],'seconds':row['seconds']}),flush=True)
    return args.output


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('pack','output','ledger'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--profile',choices=['scene-v1','qualified-v6'],required=True)
    p.add_argument('--gold-facts',type=Path)
    p.add_argument('--allow-gemini',action='store_true')
    p.add_argument('--allow-nemotron',action='store_true')
    p.add_argument('--input-prefix-from')
    p.add_argument('--input-prefix-to',type=Path)
    args=p.parse_args()
    if args.gold_facts and args.profile!='scene-v1':
        p.error('Gold facts are a separate scene-v1 reasoning isolation only')
    if bool(args.input_prefix_from)!=bool(args.input_prefix_to):
        p.error('Source migration needs both explicit path prefixes')
    run(args)
