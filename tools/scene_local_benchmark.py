"""One-pass LOCAL IMPORTED-MODEL diagnostic; never paired qualification.

Protocol amendment: after all frozen attempts finish, --score-draft may open the
unreviewed publisher key for descriptive reference agreement only. This cannot
promote a model or support unseen accuracy/gain claims. No tuning/retry follows.
"""
# ruff: noqa: E402
import argparse
from collections import Counter
from datetime import datetime,timezone
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'backend'))
sys.path.insert(0,str(ROOT/'feedback/src'))
from scene_offline_runtime import prepare_models,configure_local
from scene_protocol import digest,read_outputs,score


def run_local(pack,model_dir,output,revision,score_draft):
    if output.exists():
        raise ValueError('Diagnostic already exists; never overwrite or automatically retry it')
    output.mkdir(parents=True)
    specs=prepare_models(model_dir,output/'models')
    configure_local(output/'state',specs)
    from run_scene_cohort import run
    from importlib.metadata import version
    protocol={'schema':'planproof-local-imported-diagnostic-v1','revision':revision,'started_at':datetime.now(timezone.utc).isoformat(),
              'manifest_sha256':digest(pack/'manifest.json'),'frozen_capsule_sha256':digest(output/'models/capsule.json'),
              'source_sha256':{p.relative_to(ROOT).as_posix():digest(p) for group in ['backend/scene_*.py','feedback/src/planproof_feedback/offline.py'] for p in ROOT.glob(group)},
              'runtime':{'python':sys.version,'platform':platform.platform(),'processor':platform.processor(),'logical_cpus':os.cpu_count(),'onnxruntime':version('onnxruntime'),'pymupdf':version('PyMuPDF')},
              'hosted_providers_disabled':True,'score_unreviewed_reference_after_all_outputs':score_draft,
              'paired_qualification':False,'tuning_on_outputs':False,'prior_experiment_reserved_eur_last_verified':6,'prior_billed_cost_eur':None,
              'limits':['Imported weights may overlap evaluation sources; upstream training exclusion is not established','Reference labels are drafts','No live V6 baseline, no accuracy-gain or monetary-savings percentage claim']}
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    args=SimpleNamespace(pack=pack,output=output/'outputs.jsonl',ledger=ROOT/'.artifacts/scene-experiment-spend.sqlite3',profile='scene-v1',
                         gold_facts=None,allow_gemini=False,allow_nemotron=False,input_prefix_from=None,input_prefix_to=None)
    run(args)
    binding=json.loads((pack/'binding.json').read_text())
    manifest=json.loads((pack/'manifest.json').read_text())
    rows=read_outputs(args.output,manifest,binding)
    if any(r.get('result',{}).get('gemini_calls',0) or r.get('result',{}).get('nemotron_calls',0) for r in rows.values()):
        raise ValueError('Local-only diagnostic unexpectedly recorded a hosted call')
    summary={'cases':len(rows),'answered':sum((r.get('result',{}).get('answer') or {}).get('status')=='answered' for r in rows.values()),
             'terminal_statuses':Counter(r['status'] for r in rows.values()),'qualified':False,'provider_calls':0,'this_run_hosted_cost_eur':0,
             'outputs_sha256':digest(args.output),'protocol_sha256':digest(output/'protocol.json'),'reference_agreement':None,
             'limits':protocol['limits']}
    if score_draft:
        # Deliberately after validation of the entire immutable output set.
        if digest(pack/'evaluator/answers.json')!=binding['answers_sha256']:
            raise ValueError('Frozen evaluator changed')
        keys=json.loads((pack/'evaluator/answers.json').read_text())
        grades={case['id']:score(rows[case['id']],keys[case['id']]) for case in manifest['cases']}
        (output/'reference-grades.json').write_text(json.dumps(grades,indent=2),encoding='utf-8')
        summary['reference_agreement']={'correct':sum(g['correct'] for g in grades.values()),'total':len(grades),
            'wrong_numeric':sum(g['wrong_numeric'] for g in grades.values()),
            'numeric_provenance_failed':sum(not g['provenance'] for g in grades.values()),
            'by_category':{category:{'correct':sum(grades[c['id']]['correct'] for c in manifest['cases'] if c['category']==category),
                                     'total':sum(c['category']==category for c in manifest['cases'])} for category in ('count','measurement','scope','text')}}
    # Fixed workloads are chosen from public input order, not successful outputs.
    first=Path(manifest['cases'][0]['input_path'])
    workloads={}
    for count in (5,20):
        destination=output/f'workload-{count}.json'
        command=[sys.executable,str(ROOT/'tools/scene_local_workload.py'),'--source',str(first),'--state',str(output/f'workload-{count}-state'),
                 '--count',str(count),'--output',str(destination),'--spec',*[str(s) for s in specs]]
        started=time.perf_counter()
        with (output/f'workload-{count}.log').open('w') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
        workloads[str(count)]=json.loads(destination.read_text())
        workloads[str(count)]['wall_seconds_including_process_startup']=time.perf_counter()-started
    summary['workloads']=workloads
    times=[r['seconds'] for r in rows.values()]
    summary['question_p95_seconds']=sorted(times)[math.ceil(.95*len(times))-1]
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='workloads'}),flush=True)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('pack','model-dir','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--revision',required=True)
    p.add_argument('--score-draft',action='store_true')
    args=p.parse_args()
    run_local(args.pack,args.model_dir,args.output,args.revision,args.score_draft)
