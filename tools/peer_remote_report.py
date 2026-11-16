"""Analyze SAVED remote outputs and build a private offline comparison report.

No training, detector or language-model inference. Fixed-target replay is labeled
as an extraction diagnostic, separate from end-to-end reference agreement.
"""
import base64
import hashlib
import html
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import traceback


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def dump(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,default=str),encoding='utf-8')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mounted_file(path,root):
    return root/Path(path).relative_to('/kaggle/working')


def mounted_matches(relative,kind='notebooks'):
    root=Path('/kaggle/input')
    return [*root.glob(f'{kind}/*/*/{relative}'),*root.glob(f'*/{relative}')]


def fixed_target_replay(raster_root,output):
    source=raster_root/'work/planproof/source'
    # Saved-query replay needs the runtime dependencies, not an editable install
    # into Kaggle's read-only attached source directory.
    subprocess.run([sys.executable,'-m','pip','install','-r',str(source/'backend/requirements.txt'),'ruff==0.11.13'],
                   stdout=(output/'analysis-dependencies.log').open('w'),stderr=subprocess.STDOUT,check=True,timeout=600)
    harnesses=[p.parent for p in mounted_matches('remote-harness/peer_remote_report.py','datasets')]
    if harnesses:
        programs=[str(harnesses[0]/name) for name in ('peer_remote_checks.py','peer_remote_reproduce.py','peer_remote_native.py','peer_remote_report.py','test_count_evidence.py')]
        with (output/'final-source-lint.log').open('w') as log:
            subprocess.run([sys.executable,'-m','ruff','check',*programs],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=60)
        dump(output/'final-source-hashes.json',{Path(name).name:digest(Path(name)) for name in programs})
    stock=raster_root/'work/peers/blueline'
    manifest=raster_root/'results/pilot-manifest.json'
    with tempfile.TemporaryDirectory(prefix='planproof-replay-') as temporary:
        # This keyword function only depends on TARGETS. Execute the exact two
        # source slices using Node's native type stripping; no image runtime,
        # dependency copy, esbuild, detector or model is needed for this replay.
        stock_file=stock/'app/server/src/solvers/raster.ts'
        text=stock_file.read_text()
        patterns=[r'export const TARGETS: Target\[\] = \[.*?\n\];',
                  r'export function rasterTarget\(question: string\): Target \| null \{.*?\n\}']
        slices=[]
        for pattern in patterns:
            matches=re.findall(pattern,text,re.S)
            if len(matches)!=1:
                raise ValueError('Pinned pure keyword source shape changed')
            slices.append(matches[0])
        pure='\n'.join(slices)
        dump(output/'target-parser-source.json',{'stock_file_sha256':digest(stock_file),
             'unchanged_slices_sha256':hashlib.sha256(pure.encode()).hexdigest(),
             'execution':'Exact TARGETS and rasterTarget slices, Node native type stripping'})
        script=Path(temporary)/'targets.mts'
        script.write_text('''import {readFileSync,writeFileSync} from 'node:fs';
'''+pure+'''
const cases=JSON.parse(readFileSync(process.env.MANIFEST!,'utf8')).cases;
writeFileSync(process.env.TARGETS!,JSON.stringify(Object.fromEntries(cases.map((c:any)=>[c.id,rasterTarget(c.question)?.detectorClasses??null]))));
''')
        env={**os.environ,'MANIFEST':str(manifest),'TARGETS':str(output/'fixed-targets.json')}
        result=subprocess.run(['node','--experimental-strip-types',str(script)],env=env,capture_output=True,text=True,timeout=90)
        (output/'target-parser.log').write_text(result.stdout+result.stderr)
        if result.returncode:
            raise RuntimeError('Saved stock target parser could not be loaded')
    sys.path.insert(0,str(source/'backend'))
    from scene_contracts import DrawingScene
    from scene_query import execute,QueryPlan
    targets=read(output/'fixed-targets.json')
    gold=read(raster_root/'results/evaluator-only.json')
    rows=lines(raster_root/'results/planproof-pilot.jsonl')
    records={}
    correct=answered=0
    for row in rows:
        record={'id':row['id'],'classes':targets.get(row['id']),'value':None,'reference_match':False,'new_inference':False}
        try:
            classes=record['classes']
            if not classes:
                raise ValueError('Stock target unavailable')
            scene=DrawingScene.model_validate(row['scene_snapshot'])
            if scene.source_sha256!=row['input_sha256']:
                raise ValueError('Saved scene/source binding mismatch')
            queries={f'q{i}':{'operation':'count','selection':{'category':category}} for i,category in enumerate(classes)}
            plan=QueryPlan.model_validate({'queries':queries,'formula':'+'.join(queries),'unit':'count'})
            calculation=execute(scene,plan)
            record.update(value=calculation['value'],object_ids=calculation['object_ids'],calculation=calculation)
            record['reference_match']=calculation['value']==float(gold[row['id']]['expected'])
            answered+=1
            correct+=record['reference_match']
        except Exception as exc:
            record['unavailable_reason']=type(exc).__name__
        records[row['id']]=record
    result={'questions':len(rows),'answered':answered,'reference_matches':correct,'wrong_numeric':answered-correct,'new_inference':False,
            'kind':'Saved detections replayed with stock keyword target; diagnostic, not end-to-end or manually adjudicated oracle accuracy',
            'records':records}
    dump(output/'fixed-intent-diagnostic.json',result)
    return result


def image_data(path):
    from PIL import Image,ImageOps
    if path.suffix.lower()=='.pdf':
        import pymupdf
        with pymupdf.open(path) as doc:
            pix=doc[0].get_pixmap()
            picture=Image.open(io.BytesIO(pix.tobytes('png'))).convert('RGB')
    else:
        picture=ImageOps.exif_transpose(Image.open(path)).convert('RGB')
    picture.thumbnail((1100,1100))
    buffer=io.BytesIO()
    picture.save(buffer,format='JPEG',quality=78)
    return 'data:image/jpeg;base64,'+base64.b64encode(buffer.getvalue()).decode()


def table(rows):
    body='<table><tr><th>System / configured route</th><th>Input</th><th>Questions</th><th>Answered</th><th>Reference matches</th><th>Wrong numbers</th></tr>'
    for name,input_type,item in rows:
        body+='<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in (name,input_type,item.get('questions',20),item.get('answered','unavailable'),item.get('reference_matches','unavailable'),item.get('wrong_numeric','unavailable')))+'</tr>'
    return body+'</table>'


def main():
    if not Path('/kaggle/working').is_dir():
        raise RuntimeError('Remote analysis only; no laptop testing/scoring fallback')
    output=Path('/kaggle/working/report')
    output.mkdir(exist_ok=True)
    receipt={'schema':'planproof-peer-independent-review-v1','new_inference':False,'training':False,'hosted_calls':0,'qualified':False}
    try:
        raster_path=mounted_matches('results/pilot-summary.json')[0]
        raster_root=raster_path.parent.parent
        native_path=mounted_matches('native-results/native-summary.json')[0]
        native_root=native_path.parent.parent
        audits=next(p for p in mounted_matches('results/peer-source-audit.json') if (p.parent.parent/'work/peers').is_dir())
        raster=read(raster_path)
        native=read(native_path)
        source_audit=read(audits)
        for path in (raster_path,native_path,raster_path.parent/'execution-receipt.json',native_path.parent/'native-execution-receipt.json'):
            shutil.copyfile(path,output/path.name)
        shutil.copyfile(audits,output/audits.name)
        receipt['input_receipt_sha256']={str(p.name):digest(p) for p in (raster_path,native_path,raster_path.parent/'execution-receipt.json',native_path.parent/'native-execution-receipt.json')}
        fixed=None
        try:
            fixed=fixed_target_replay(raster_root,output)
            receipt['fixed_intent_replay']='completed'
        except Exception as exc:
            receipt['fixed_intent_replay']='unavailable: '+type(exc).__name__
            (output/'replay-failure.txt').write_text(traceback.format_exc())
        # Explicit arithmetic check on Pointer's top-level published source totals.
        pointer=audits.parent.parent/'work/peers/pointer/eval/results/final_test_hybrid_r2.json'
        original=read(pointer)
        totals=original['results']
        arithmetic={'project':'Pointer','correct':sum(r['correct'] for r in totals),'questions':sum(r['n'] for r in totals),
                    'evidence_level':'Arithmetic consistency of reported aggregate rows only, not independently regraded drawings or fresh inference'}
        dump(output/'pointer-aggregate-consistency.json',arithmetic)
        rows=[]
        for name,label in [('blueline_templates','Blueline original template route'),('blueline_model','Blueline original FunctionGemma route'),('planproof_local_2555676','PlanProof restricted local candidate')]:
            rows.append((label,'Same PNGs',raster[name]))
        if fixed:
            rows.append(('PlanProof saved detections + fixed stock intent (diagnostic)','Same PNGs',fixed))
        intro='''<h1>PlanProof: remote peer reproduction</h1><p><strong>Development evidence, not release qualification or a winner leaderboard.</strong> All model runs, tests and scoring ran on private Kaggle workers. No training, paid model APIs or laptop inference. Publisher references are unreviewed; known template/training exposure may flatter these samples. Missing models and unavailable provider routes are not silently replaced.</p><h2>Raster: same20questions on10drawings</h2><p>Original Blueline application/model source and weights were retained. Its broken committed npm lock required dependency resolution within the unchanged package manifest; original and installed lock hashes are recorded. The FunctionGemma path really interpreted all20questions. Templates ran first, so later model-route timing reused detector cache: no fair speedup comparison.</p>'''
        body=intro+table(rows)
        if fixed:
            body+=f"<p>Fixed-intent replay: {fixed['reference_matches']}/{fixed['questions']} reference matches from our already-saved detections, without any new inference. This bypasses question interpretation for diagnosis and is not our end-to-end result.</p>"
        body+='<h2>Native routes:20questions on5building groups</h2><p>PDF-only and DXF-twin tracks have different information access and must not be ranked as equivalent inputs. These are original configured native routes: Blueprint cached forms with no LLM, Pointer keyword DXF, Blueline Python keyword DXF, and our native-only PDF path. This does not reproduce their full hosted/vision applications. Prior V2drawing groups/hashes were excluded, but these remain development publisher references.</p>'
        body+=table([(name,item.get('input_track','unavailable'),item) for name,item in native.items()])
        body+='<h2>What we could reproduce</h2><table><tr><th>Repository</th><th>Actual evidence</th><th>Limit</th></tr>'
        actual={'blueline':'Fresh original ONNX + FunctionGemma/template raster runs; original Python DXF route',
                'blueprint_answers':'Fresh original native PDF adapter + cached question forms',
                'pointer':'Fresh original keyword/DXF route; published aggregate arithmetic checked'}
        for entry in source_audit:
            name=entry['name']
            evidence=actual.get(name,'Pinned source/artifact inventory and available aggregate arithmetic audit')
            limit='Unreviewed development references; configured routes only' if name in actual else 'Full fresh neural/hosted pipeline not reproduced; required assets/provider access incomplete'
            if entry['demo_association']!='confirmed':
                limit+='; candidate is not confirmed as the supplied demo'
            body+='<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in (entry['repo'],evidence,limit))+'</tr>'
        body+='</table><p>Pointer aggregate totals recompute to '+str(arithmetic['correct'])+'/'+str(arithmetic['questions'])+'. This establishes arithmetic consistency, not the authenticity/correctness of those predictions. Other teams’ published percentages remain reported claims unless the corresponding inference path was reproduced above.</p>'
        body+='<h2>Inspect the actual raster evidence</h2><p>Blue boxes are the original FunctionGemma-route answer marks. Amber dashed boxes are our saved detections selected by the fixed-intent diagnostic, when available. Different preprocessing/thresholds are preserved; a correct calculation does not establish correct detection.</p>'
        manifest=read(raster_root/'results/pilot-manifest.json')
        gold=read(raster_root/'results/evaluator-only.json')
        stock={r['id']:r for r in lines(raster_root/'results/blueline-pilot.jsonl') if r['variant']=='model'}
        ours={r['id']:r for r in lines(raster_root/'results/planproof-pilot.jsonl')}
        for case in manifest['cases']:
            result=stock[case['id']].get('result',{})
            evidence=result.get('evidence') or {}
            width,height=evidence.get('width',1000),evidence.get('height',1000)
            if not width or not height:
                width=height=1000
            rectangles=[]
            for mark in evidence.get('marks',[]):
                if mark.get('w') is not None and mark.get('h') is not None:
                    rectangles.append(f'<rect x="{mark["x"]}" y="{mark["y"]}" width="{mark["w"]}" height="{mark["h"]}" class="stock"/>')
            if fixed and case['id'] in fixed['records']:
                item=fixed['records'][case['id']]
                scene=ours[case['id']].get('scene_snapshot',{})
                objects={o['id']:o for o in scene.get('objects',[])}
                for identifier in item.get('object_ids',[]):
                    x0,y0,x1,y1=objects[identifier]['bbox']
                    sx,sy=width/scene['width'],height/scene['height']
                    rectangles.append(f'<rect x="{x0*sx}" y="{y0*sy}" width="{(x1-x0)*sx}" height="{(y1-y0)*sy}" class="ours"/>')
            image=image_data(mounted_file(case['file'],raster_root))
            displayed={'original_reference':gold[case['id']],'blueline':result,'planproof_answer':ours[case['id']].get('result',{}).get('answer'),
                       'fixed_intent_diagnostic':fixed['records'].get(case['id']) if fixed else None,'source_sha256':case['input_sha256']}
            title=html.escape(case['question']+' | Blueline '+str(result.get('value'))+' | Reference '+str(gold[case['id']]['expected']))
            body+='<details class="raster"><summary>'+title+'</summary><svg viewBox="0 0 '+str(width)+' '+str(height)+'"><image href="'+image+'" width="'+str(width)+'" height="'+str(height)+'"/>'+''.join(rectangles)+'</svg><pre>'+html.escape(json.dumps(displayed,indent=2,ensure_ascii=False))+'</pre></details>'
        body+='<h2>Inspect native-route outputs</h2>'
        native_manifest=read(native_path.parent/'native-manifest.json')
        native_gold=read(native_path.parent/'evaluator-only.json')
        native_rows={name:{r['id']:r for r in lines(native_path.parent/(name+'.jsonl'))} for name in native if (native_path.parent/(name+'.jsonl')).exists()}
        for case in native_manifest['cases']:
            source=native_root/'native-work/native-data'/case['path']
            data=image_data(source)
            values={name:rows.get(case['id'],{}).get('result',{}) for name,rows in native_rows.items()}
            body+='<details class="native"><summary>'+html.escape(case['question'])+'</summary><img alt="Original public native drawing" src="'+data+'"><pre>'+html.escape(json.dumps({'original_reference':native_gold[case['id']],'source_sha256':case['input_sha256'],'configured_route_outputs':values},indent=2,ensure_ascii=False,default=str))+'</pre></details>'
        body+='''<h2>Decision supported by this evidence</h2><p>Improve interpretation coverage and native geometry extraction before spending effort on detector retraining. The same imported detector family is much more useful behind the peer’s complete question path than behind our bounded parser. Template mode already matches the small compiler on these fixed question forms, so this pilot does not prove that the compiler improves accuracy over its own templates.</p><p>Next: use a separate development set for broader question/scope handling and investigate the fixed-intent disagreements. Fresh qualification still needs independently reviewed labels, source/training exclusions and a matched baseline. No new qualification, training or production promotion is asserted here.</p><p>Original failed setup/test attempts, raw predictions, source notices, model/source pins and dependency adjustments are preserved in the private run artifacts. No public demos were bulk-benchmarked.</p>'''
        style="body{font:16px system-ui;margin:24px auto;padding:0 18px;max-width:1250px;background:#f6f7f5;color:#183126}table{border-collapse:collapse;width:100%;display:block;overflow-x:auto;margin:18px 0}td,th{padding:10px;text-align:left;border-bottom:1px solid #bdc9be;vertical-align:top}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}summary{cursor:pointer;overflow-wrap:anywhere}details{background:white;border:1px solid #ccd5cb;padding:14px;margin:10px 0;border-radius:8px}svg,img{width:100%;max-height:950px;object-fit:contain}rect{fill:none;stroke-width:2;vector-effect:non-scaling-stroke}.stock{stroke:#2166d1}.ours{stroke:#e29b16;stroke-dasharray:6 3}"
        document='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src \'none\';img-src data:;style-src \'unsafe-inline\'"><title>PlanProof remote peer reproduction</title><style>'+style+'</style>'+body+'</html>'
        path=output/'PlanProof-Remote-Peer-Review.html'
        path.write_text(document,encoding='utf-8')
        receipt.update(status='completed',raster_cases=20,native_cases=20,report_sha256=digest(path),report_bytes=path.stat().st_size,
                       recommendation='Interpretation and native-reader coverage before training; original benchmark semantics preserved')
        # Browser validation also belongs on the remote worker, never the laptop.
        try:
            with (output/'browser-setup.log').open('w') as log:
                subprocess.run([sys.executable,'-m','pip','install','playwright'],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
                subprocess.run([sys.executable,'-m','playwright','install','--with-deps','chromium'],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
            from playwright.sync_api import sync_playwright
            requests=[]
            errors=[]
            with sync_playwright() as p:
                browser=p.chromium.launch(headless=True,args=['--no-sandbox'])
                page=browser.new_page(viewport={'width':1440,'height':1000})
                def route(request):
                    if request.request.url.startswith(('file:','data:')):
                        request.continue_()
                    else:
                        requests.append(request.request.url)
                        request.abort()
                page.route('**/*',route)
                page.on('pageerror',lambda error:errors.append(str(error)))
                page.goto(path.as_uri())
                assert page.locator('details.raster').count()==20
                assert page.locator('details.native').count()==20
                page.screenshot(path=str(output/'review-desktop.png'),full_page=False)
                first=page.locator('details.raster summary').first
                first.click()
                first.scroll_into_view_if_needed()
                page.screenshot(path=str(output/'review-raster-evidence.png'),full_page=False)
                page.set_viewport_size({'width':390,'height':844})
                page.evaluate('window.scrollTo(0,0)')
                assert not page.evaluate('document.documentElement.scrollWidth > window.innerWidth')
                page.screenshot(path=str(output/'review-mobile.png'),full_page=False)
                browser.close()
            if requests or errors:
                raise ValueError('Report attempted external requests or browser errors')
            receipt['browser_verification']={'raster_cases':20,'native_cases':20,'external_requests':requests,'page_errors':errors,'mobile_overflow':False}
        except Exception as exc:
            receipt['browser_verification']={'status':'failed','error_type':type(exc).__name__}
            (output/'browser-failure.txt').write_text(traceback.format_exc())
    except Exception as exc:
        receipt.update(status='failed',error_type=type(exc).__name__,error=str(exc)[:300])
        (output/'report-failure.txt').write_text(traceback.format_exc())
    dump(output/'review-receipt.json',receipt)
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    main()
