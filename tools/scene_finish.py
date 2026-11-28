"""Finish initial candidates, repeat validation-selected winner once, package exports."""
import json
from pathlib import Path
import subprocess
import sys
import urllib.error
import urllib.request
import sqlite3

from scene_export import export

ROOT=Path('/experiment')
if (ROOT/'PAUSED.json').exists():
    raise RuntimeError('Experiment is paused; record explicit resumption before running compute')
manifest=ROOT/'data/manifest.jsonl'
reports=[]
for size,family in [('s','general'),('m','general'),('l','symbols')]:
    run=ROOT/'runs'/f'yolo11{size}-seed49'
    try:
        reports.append(export(run,manifest,family,ROOT/'exports'))
    except Exception as exc:
        reports.append({'run':run.name,'failed':type(exc).__name__})
valid=[r for r in reports if r.get('parity_passed')]
if valid and not (ROOT/'quarantine-registration-error.json').exists():
    best=max(valid,key=lambda r:r['shared6_macro_exact'])
    size=best['run'][6]
    family=best['family']
    name=f'yolo11{size}-seed149'
    subprocess.run([sys.executable,'/source/scene_training.py','bounded-train','--output',str(ROOT/'runs'),
                    '--data',str(ROOT/'data'/(family+'.yaml')),'--size',size,'--name',name,'--seed','149','--minutes','15'],check=True)
    try:
        reports.append(export(ROOT/'runs'/name,manifest,family,ROOT/'exports'))
    except Exception as exc:
        reports.append({'run':name,'failed':type(exc).__name__})
# Optional compiler access preflight. Do not silently accept licenses/use tokens.
url='https://huggingface.co/google/functiongemma-270m-it/resolve/main/config.json'
try:
    with urllib.request.urlopen(url,timeout=30) as response:
        status=response.status
except urllib.error.HTTPError as exc:
    status=exc.code
except urllib.error.URLError:
    status=None
compiler={'model':'google/functiongemma-270m-it','source':url,'http_status':status,
          'status':'access_blocked' if status in (401,403) else 'access_probe_only',
          'adaptation_completed':False,'reason':'Original trainable gated weights/license access required; peer Q8 GGUF is not a PyTorch training checkpoint'}
(ROOT/'compiler-access.json').write_text(json.dumps(compiler,indent=2))
ledger=ROOT/'shared-spend.sqlite3'
committed=None
if ledger.exists():
    with sqlite3.connect('file:'+str(ledger)+'?mode=ro',uri=True) as conn:
        committed=conn.execute('SELECT COALESCE(SUM(amount),0) FROM charges').fetchone()[0]
(ROOT/'experiment-report.json').write_text(json.dumps({'runs':reports,'compiler':compiler,'qualified':False,
    'spend_eur_upper_bound':committed,'billed_incremental_spend_eur':None,'training_hosted_generation_calls':0,
    'qualification_blockers':['No independently adjudicated sealed160/60-drawing question pack','No paired qualified-v6 outputs on that pack','No matched paid five/20-question workload evidence'],
    'training_budget':'Three corrected15-minute fits; first misregistered fit quarantined and consumes the fourth-fit allowance; no further repeat; existing server only'},indent=2))
print('Experiment packaging complete',flush=True)
