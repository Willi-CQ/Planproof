"""Fresh-process ingestion plus five/twenty local questions; no hosted providers."""
# ruff: noqa: E402
import argparse
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'backend'))
sys.path.insert(0,str(ROOT/'feedback/src'))
from scene_offline_runtime import configure_local

QUESTIONS=[
    'How many doors are there?','How many windows are there?','How many toilets are there?','How many sinks are there?','How many showers are there?',
    'How many bathtubs are there?','How many bedrooms are there?','How many bathrooms are there?','How many kitchens are there?','How many saunas are there?',
    'How many wc rooms are there?','How many showers and bathtubs are shown on this plan?','How many doors and windows are shown on this plan?',
    'How many more doors than windows are shown on this plan?','How many more toilets than sinks are shown on this plan?',
    'Wie viele Fenster sind auf diesem Grundriss dargestellt?','Kuinka monta wc-istuinta pohjapiirustukseen on piirretty?',
    'Combien de baignoires sont dessinées sur ce plan?','Count the doors','Count the windows']


def workload(source,state,specs,count,output):
    configure_local(state,specs)
    from app import register_image,register_page,get_page
    from question_agent import AgentRequest
    from scene_agent import answer_scene
    from scene_readers import build_scene,recipe,scene_key
    from scene_store import SceneStore
    started=time.perf_counter()
    payload=source.read_bytes()
    uploaded=register_page(payload,1) if source.suffix.lower()=='.pdf' else register_image(payload,1)
    _,page=get_page(uploaded.document_id)
    config=recipe(specs)
    store=SceneStore(state/'workload-scenes')
    records=[]
    try:
        scene,_=store.get_or_build(scene_key(page,0,config),lambda:build_scene(page,0,config,specs))
        ingestion_elapsed=time.perf_counter()-started
        for question in QUESTIONS[:count]:
            result=answer_scene(page,AgentRequest(question=question),store=store)
            if result['gemini_calls'] or result['nemotron_calls']:
                raise RuntimeError('Local workload contacted a hosted provider')
            records.append({'question':question,'seconds':result['seconds'],'answer':result['answer']['answer'],'status':result['answer']['status'],'cached':result['scene']['cached']})
    finally:
        store.close()
    latencies=[r['seconds'] for r in records]
    report={'questions':count,'records':records,'ingestion_seconds_including_setup':ingestion_elapsed,
            'reader_ingestion_seconds':scene.seconds,'total_runtime_seconds':time.perf_counter()-started,
            'cached_question_p95_seconds':sorted(latencies)[math.ceil(.95*len(latencies))-1],
            'provider_calls':0,'this_run_hosted_cost_eur':0,'includes_ingestion':True,'fresh_process':True,
            'limits':'Fixed multi-question fixture inventory workload, including paraphrases and joint counts. CPU energy/hardware and OS file-cache state are not monetary API cost.'}
    output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='records'}))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--state',type=Path,required=True)
    p.add_argument('--spec',type=Path,nargs='+',required=True)
    p.add_argument('--count',type=int,choices=[5,20],required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    workload(args.source,args.state,args.spec,args.count,args.output)
