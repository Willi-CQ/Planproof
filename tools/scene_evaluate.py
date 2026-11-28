"""Existing-server, frozen-source OFFLINE candidate run after validation selection.

Provider auth is currently unavailable. Neither provider is authorized in this
trial; do not turn outages into160 paid retries or an alleged paired accuracy gain.
Evaluator keys stay sealed until a matched baseline can actually run.
"""
from collections import Counter
import html
import base64
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
from PIL import Image
import pymupdf

from run_scene_cohort import run
from scene_budget import SpendLedger
from scene_protocol import digest

root=Path('/experiment')
reports=[]
for path in (root/'exports').glob('*-report.json'):
    report=json.loads(path.read_text())
    if report.get('parity_passed'):
        reports.append(report)
generals=[r for r in reports if r['family']=='general']
specialists=[r for r in reports if r['family']=='symbols']
if not generals:
    raise ValueError('No parity-checked general model; no sealed inference allowed')
chosen=[max(generals,key=lambda r:r['shared6_macro_exact'])]
if specialists:
    chosen.append(max(specialists,key=lambda r:r['shared6_macro_exact']))
specs=[]
for index,report in enumerate(chosen):
    original=root/'exports'/(report['run']+'.json')
    spec=json.loads(original.read_text())
    if index:
        # Specialist only takes classes where its validation exact-count
        # agreement improves on the selected general, never on sealed outcomes.
        general=chosen[0]['validation_count_agreement']
        spec['serve_classes']=[c for c in spec['serve_classes'] if c not in general or report['validation_count_agreement'][c]['exact']>general[c]['exact']]
    path=root/'exports'/(report['run']+'-selected.json')
    path.write_text(json.dumps(spec,indent=2))
    specs.append(str(path))
os.environ['PLANPROOF_SCENE_MODEL_SPECS']=json.dumps(specs)
os.environ['PLANPROOF_SCENE_STRUCTURAL']='false'
pack=root/'scene160-v2-draft/pack'
args=SimpleNamespace(pack=pack,output=root/'offline-scene160.jsonl',ledger=root/'shared-spend.sqlite3',profile='scene-v1',
                     gold_facts=None,allow_gemini=False,allow_nemotron=False,
                     input_prefix_from='C:\\Users\\deepn\\OneDrive\\Desktop\\Planproof\\_planproof_scene\\.artifacts\\scene160-v2-draft',
                     input_prefix_to=root/'scene160-v2-draft')
run(args)
rows=[json.loads(line) for line in args.output.read_text().splitlines()]
summary={'profile':'scene-v1','trial':'offline extraction plus deterministic/local query path only','cases':len(rows),
         'answered':sum((r.get('result',{}).get('answer') or {}).get('status')=='answered' for r in rows),
         'terminal_statuses':Counter(r['status'] for r in rows),'provider_calls':0,'selected_on_publisher_validation_only':[r['run'] for r in chosen],
         'output_sha256':digest(args.output),'manifest_sha256':digest(pack/'manifest.json'),
         'spend':SpendLedger(args.ledger).summary(),'qualified':False,'accuracy_score':None,
         'blockers':['Configured Gemini model metadata returns401','No matched V6 execution','Draft labels unreviewed','No matched workload costs','Gold-fact reasoning isolation not yet adjudicated'],
         'evaluator_keys_opened':False,'limits':'Answer/abstention totals are not accuracy. Do not compare this restricted offline trial against earlier full-provider V6 scores.'}
(root/'offline-scene160-summary.json').write_text(json.dumps(summary,indent=2))
cases={c['id']:c for c in json.loads((pack/'manifest.json').read_text())['cases']}
cards=[]
for row in rows:
    case=cases[row['id']]
    source=root/'scene160-v2-draft/inputs'/Path(case['input_path'].replace('\\','/')).name
    if source.suffix=='.pdf':
        with pymupdf.open(source) as document:
            pix=document[0].get_pixmap()
            image=Image.open(io.BytesIO(pix.tobytes('png'))).convert('RGB')
    else:
        image=Image.open(source).convert('RGB')
    image.thumbnail((900,900))
    stream=io.BytesIO()
    image.save(stream,format='JPEG',quality=75)
    data=base64.b64encode(stream.getvalue()).decode()
    snapshot=row.get('scene_snapshot',{})
    width,height=snapshot.get('width',image.width),snapshot.get('height',image.height)
    rectangles=[]
    for citation in row.get('result',{}).get('canonical_citations',[]):
        x0,y0,x1,y1=citation['canonical_bbox']
        rectangles.append(f'<rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" fill="none" stroke="#db3c24" stroke-width="2" vector-effect="non-scaling-stroke"/>')
    answer=(row.get('result',{}).get('answer') or {})
    cards.append('<details><summary>'+html.escape(row['id'][:12]+' '+row['question']+' → '+str(answer.get('answer'))+' ('+str(answer.get('status'))+')')+'</summary><svg viewBox="0 0 '+str(width)+' '+str(height)+'" style="width:100%;max-height:800px"><image href="data:image/jpeg;base64,'+data+'" width="'+str(width)+'" height="'+str(height)+'"/>'+''.join(rectangles)+'</svg><pre>'+html.escape(json.dumps({'source':case['source'],'scene_revision':snapshot.get('revision'),'computation':row.get('result',{}).get('computation'),'uncertainties':answer.get('uncertainties')},indent=2))+'</pre></details>')
body='<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src \'none\';img-src data:;style-src \'unsafe-inline\'"><style>body{font:16px system-ui;margin:28px;max-width:1200px}pre{white-space:pre-wrap}details{border-top:1px solid #ccc;padding:14px}summary{cursor:pointer}svg{background:white}</style><h1>PlanProof scene-v1 offline evidence review</h1><p>Unscored, provider-disabled candidate. Production is unchanged. Source notices accompany the private pack. Red rectangles show the actual canonical citations; no labels or keys are loaded.</p><pre>'+html.escape(json.dumps(summary,indent=2))+'</pre>'+''.join(cards)
(root/'PlanProof-Scene-Offline-Review.html').write_text(body)
print(json.dumps(summary),flush=True)
