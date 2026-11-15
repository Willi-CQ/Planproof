"""Offline native-reader smoke/latency report, explicitly not a real-data score."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
from app import get_page, register_image, register_page
from question_agent import AgentRequest
from scene_agent import answer_scene


def run(manifest_path,output):
    output.mkdir(parents=True,exist_ok=False)
    os.environ['PLANPROOF_SCENE_ROOT']=str(output/'scene-cache')
    os.environ.pop('PLANPROOF_SCENE_MODEL_SPECS',None)
    manifest=json.loads(manifest_path.read_text())
    rows=[]
    warm_page=None
    for case in manifest['cases']:
        path=manifest_path.parent/case['input_path']
        payload=path.read_bytes()
        if hashlib.sha256(payload).hexdigest()!=case['input_sha256']:
            raise ValueError('Smoke source changed')
        uploaded=register_page(payload,1) if path.suffix.lower()=='.pdf' else register_image(payload,1)
        _,page=get_page(uploaded.document_id)
        result=answer_scene(page,AgentRequest(question=case['question'],unit=case['unit']))
        rows.append({'id':case['id'],'question':case['question'],'result':result})
        if result['status']=='ok' and warm_page is None:
            warm_page=(page,case)
    (output/'outputs.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    warm=[]
    if warm_page:
        page,case=warm_page
        for _ in range(20):
            started=time.perf_counter()
            result=answer_scene(page,AgentRequest(question=case['question'],unit=case['unit']))
            warm.append(time.perf_counter()-started)
            if result['status']!='ok' or result['gemini_calls']:
                raise ValueError('Warm native replay changed or requested a provider')
    report={'synthetic_only':True,'cases':len(rows),'answered':sum(r['result']['status']=='ok' for r in rows),
            'hosted_calls':sum(r['result']['gemini_calls']+r['result']['nemotron_calls'] for r in rows),
            'warm_seconds':warm,'warm_p95_seconds':sorted(warm)[18] if len(warm)==20 else None,
            'limits':['No detector or visual provider enabled','Not a real-drawing accuracy score','No comparison-cost claim']}
    (output/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='warm_seconds'}))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    run(args.manifest,args.output)
