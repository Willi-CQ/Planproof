"""Bounded, private remote DEVELOPMENT comparison; never final qualification.

Only development-draft.json is opened. Predict-only mode closes/hashes predictions
without opening keys; separate remote scoring can use an isolated REFERENCE key
export. Legacy preview scoring opens publisher keys only after both streams close.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile


PINS={
    'floorplan-yolo11m-1280.onnx':'3cce0752caa41f436b80a7ba28e85c7828cb2cd1a46aa405a1343bff000479aa',
    'floorplan-symbols-yolo11l-1280.onnx':'cf9899dadbbb55e0daaaaf7ca3fa7bafad908b59d5ae679160bc464fbe74f0c7',
    'interpreter/interpreter-q8_0.gguf':'dda239ad2dc467cf934c7ff9f2aaa4039f99f41f9387a6291a5e554b5e81ddbc',
}


def digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            value.update(block)
    return value.hexdigest()


def dump(path,value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False,default=str),encoding='utf-8')


def guard():
    if not Path('/kaggle/working').is_dir() or not Path('/kaggle/input').is_dir():
        raise RuntimeError('Private Kaggle worker required; no laptop execution fallback')


def mounted(relative,kind='datasets'):
    root=Path('/kaggle/input')
    return [*root.glob(f'{kind}/*/*/{relative}'),*root.glob(f'*/{relative}')]


def load_module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def helpers():
    candidates=[Path(__file__).with_name('qualification_remote.py'),
                *mounted('qualification-source/source/tools/qualification_remote.py')]
    path=next((p for p in candidates if p.is_file()),None)
    if path is None:
        archives=mounted('qualification-source.zip')
        if not archives:
            raise FileNotFoundError('Committed qualification_remote.py helper is missing')
        with zipfile.ZipFile(archives[0]) as archive:
            code=archive.read('source/tools/qualification_remote.py')
        path=Path(tempfile.mkdtemp(prefix='development-helper-'))/'qualification_remote.py'
        path.write_bytes(code)
    return load_module(path,'qualification_development_helpers')


def source_path(case,root):
    root=Path(root).resolve()
    relative=Path(case['source_path'])
    if relative.is_absolute() or '..' in relative.parts or ':' in str(relative):
        raise ValueError('Development source path must be relative')
    path=(root/relative).resolve()
    if root not in path.parents or not path.is_file() or digest(path)!=case['source_sha256']:
        raise ValueError('Development source file/hash mismatch')
    return path


def select_cases(manifest,root,maximum=40):
    if manifest.get('split')!='development' or manifest.get('input_track')!='single_file':
        raise ValueError('Only the single-file development draft is eligible')
    if maximum!=40:
        raise ValueError('This development protocol freezes a forty-case maximum')
    rows=manifest.get('cases',[])
    if any('answer' in row or 'expected' in row for row in rows):
        raise ValueError('Answer keys must not enter the prediction manifest')
    if len({row['id'] for row in rows})!=len(rows):
        raise ValueError('Duplicate development case IDs')
    def order(row):
        return (row['family'],row['source_sha256'],hashlib.sha256(row['question'].encode()).hexdigest(),row['id'])
    def numeric_kind(row):
        declared=row.get('question_type',row.get('type'))
        if declared is not None:
            return declared if declared in ('count','area') else None
        unit=str(row.get('unit') or '').replace('²','2').casefold()
        if row['family']=='measurement':
            return 'area' if unit in ('m2','ft2','sf','sq ft','sq. ft') else None
        return 'count' if row['family'] in ('count','scope') and unit in ('','count','items','doors','windows') else None
    raster=sorted([row for row in rows if row['family']=='count' and numeric_kind(row)=='count'
                   and Path(row['source_path']).suffix.lower() in ('.png','.jpg','.jpeg')],key=order)
    native=sorted([row for row in rows if row['family'] in ('count','measurement','scope')
                   and Path(row['source_path']).suffix.lower()=='.pdf' and numeric_kind(row) in ('count','area')],key=order)
    selected=[]
    # Prefer distinct drawings first, then admit additional questions where the
    # pre-existing development allocation has enough cases. No result/key is read.
    for bucket,quota in ((raster,20),(native,20)):
        chosen=[]
        drawings=set()
        for unique_only in (True,False):
            for row in bucket:
                if len(chosen)>=quota:
                    break
                if any(c['id']==row['id'] for c in chosen) or (unique_only and row['source_sha256'] in drawings):
                    continue
                source_path(row,root)
                chosen.append(row)
                drawings.add(row['source_sha256'])
        selected.extend(chosen)
    limits={'raster_count_available':len(raster),'native_numeric_available':len(native),
            'raster_count_selected':sum(Path(c['source_path']).suffix.lower()!='.pdf' for c in selected),
            'native_numeric_selected':sum(Path(c['source_path']).suffix.lower()=='.pdf' for c in selected),
            'selected_families':dict(Counter(c['family'] for c in selected)),
            'selected_question_types':dict(Counter(c.get('question_type',c.get('type','undeclared')) for c in selected))}
    limits['reason']='Selected before inference using source/family/question hashes; fewer cases reflect source allocation availability, not outputs'
    return selected,limits


def close_predictions(out):
    """Bind all terminal streams to their exact pre-inference selection."""
    out=Path(out)
    manifest=out/'selected-manifest.json'
    selected=json.loads(manifest.read_text(encoding='utf-8'))
    if selected.get('split')!='development' or selected.get('input_track')!='single_file':
        raise ValueError('Only development prediction streams may be closed here')
    closure={'schema':'planproof-development-predictions-closed-v1','split':'development',
             'closed_at':datetime.now(timezone.utc).isoformat(),
             'selected_manifest_sha256':digest(manifest),
             'prediction_sha256':{variant:digest(out/(variant+'-predictions.jsonl')) for variant in ('baseline','candidate')},
             'case_count':len(selected['cases']),'publisher_keys_opened':False,'final_manifest_opened':False,
             'qualified':False}
    dump(out/'predictions-closed.json',closure)
    return closure


def baseline_source(target):
    directories=mounted('source-code-2555676/source/backend')
    if directories:
        shutil.copytree(directories[0].parent,target)
        return target
    archives=mounted('source-code-2555676.zip')
    if not archives:
        raise FileNotFoundError('Frozen baseline2555676 source input is absent')
    with zipfile.ZipFile(archives[0]) as archive:
        for name in archive.namelist():
            path=PurePosixPath(name)
            if path.is_absolute() or '..' in path.parts or any(p in ('.env','.git','.brain','.aws','.kaggle') for p in path.parts):
                raise ValueError('Unsafe frozen source archive path')
        archive.extractall(target.parent)
    extracted=target.parent/'source'
    if extracted!=target:
        shutil.move(extracted,target)
    return target


def model_root():
    candidates=mounted('work/peers/blueline/models/floorplan-yolo11m-1280.onnx','notebooks')
    for path in candidates:
        root=path.parent
        if all((root/name).is_file() for name in PINS):
            for name,expected in PINS.items():
                if digest(root/name)!=expected:
                    raise ValueError('Attached public model pin mismatch: '+name)
            return root
    raise FileNotFoundError('Original peer-r2 notebook model output is missing')


def block_library(scratch,helper,out):
    if sys.platform!='linux' or not shutil.which('gcc'):
        raise RuntimeError('Linux GCC required for the native/Python network-denial boundary')
    code=scratch/'deny_network.c'
    library=scratch/'deny_network.so'
    code.write_text('''#include <errno.h>
#include <netdb.h>
#include <sys/socket.h>
#include <sys/types.h>
int connect(int fd,const struct sockaddr *addr,socklen_t length){errno=EACCES;return -1;}
int getaddrinfo(const char *node,const char *service,const struct addrinfo *hints,struct addrinfo **result){return EAI_FAIL;}
ssize_t sendto(int fd,const void *buf,size_t len,int flags,const struct sockaddr *dest,socklen_t addrlen){errno=EACCES;return -1;}
''')
    helper.command(['gcc','-shared','-fPIC','-O2','-o',str(library),str(code)],scratch,out/'network-boundary-build.log',60)
    return library


def child(args):
    guard()
    source=Path(args.source).resolve()
    state=Path(args.state).resolve()
    state.mkdir(parents=True,exist_ok=True)
    sys.path[:0]=[str(source/'backend'),str(source/'feedback/src')]
    from scene_offline_runtime import configure_local,prepare_models
    specs=prepare_models(args.models,state/'detector-capsule')
    if args.variant=='candidate':
        from scene_local_compiler import prepare_blueline_capsule
        capsule=prepare_blueline_capsule(Path(args.models)/'interpreter/interpreter-q8_0.gguf',state/'compiler-capsule',args.runtime_module)
        configure_local(state,specs,compiler_capsule=capsule)
    else:
        configure_local(state,specs)
    # Verify the inherited libc boundary before importing or running the app.
    connection=socket.socket()
    try:
        connection.connect(('192.0.2.1',80))
    except OSError as exc:
        if exc.errno!=13:
            raise RuntimeError('Python network-denial boundary did not return EACCES') from exc
    else:
        raise RuntimeError('Python network was not blocked')
    finally:
        connection.close()
    subprocess.run(['node','-e',"const n=require('net');const s=n.createConnection({host:'192.0.2.1',port:80});s.on('error',e=>process.exit(e.code==='EACCES'?0:2));setTimeout(()=>process.exit(3),2000);"],check=True,timeout=5)
    if args.variant=='candidate':
        from scene_local_compiler import local_plan as compiler_plan,raster_request
        smoke_started=time.monotonic()
        smoke=compiler_plan(capsule,'How many windows are shown on this floor plan?',None,'count')
        if smoke is None or len(smoke.queries)!=1 or next(iter(smoke.queries.values())).selection.category!='window':
            raise RuntimeError('Actual GGUF structured-call smoke did not preserve the window target')
        dump(Path(args.predictions).with_suffix('.compiler-smoke.json'),
             {'purpose':'Real GGUF load/generation/translation smoke, not drawing accuracy',
              'model_inference':True,'seconds':time.monotonic()-smoke_started,'plan':smoke.model_dump(),
              'prompt_template_sha256':hashlib.sha256(raster_request('')['prompt'].encode()).hexdigest(),
              'schema_sha256':hashlib.sha256(json.dumps(raster_request('')['schema'],sort_keys=True).encode()).hexdigest()})
    from app import register_image,register_page,get_page
    from agent_pipeline import ask
    from question_agent import AgentRequest
    from scene_agent import stored_scene
    cases=json.loads(Path(args.manifest).read_text())['cases']
    output=Path(args.predictions)
    def expired(*unused):
        raise TimeoutError('Development case exceeded120seconds')
    signal.signal(signal.SIGALRM,expired)
    with output.open('x',encoding='utf-8') as stream:
        for case in cases:
            start=time.monotonic()
            row={'case_id':case['id'],'variant':args.variant,'source_sha256':case['source_sha256'],
                 'family':case['family'],'question':case['question'],'hosted_calls':0}
            signal.setitimer(signal.ITIMER_REAL,120)
            try:
                path=source_path(case,args.source_root)
                payload=path.read_bytes()
                uploaded=register_page(payload,case.get('page_index',0)+1) if path.suffix.lower()=='.pdf' else register_image(payload,1)
                _,page=get_page(uploaded.document_id)
                result=ask(uploaded.document_id,page,AgentRequest(question=case['question'],unit=case.get('unit'),allow_gemini=False,allow_nemotron=False))
                if result.get('gemini_calls',0) or result.get('nemotron_calls',0):
                    raise RuntimeError('Hosted call counters are nonzero')
                _,scene=stored_scene(page)
                if scene is not None and scene.source_sha256!=case['source_sha256']:
                    raise ValueError('Scene is bound to another original file')
                computation=result.get('computation')
                ids=set((computation or {}).get('object_ids',[]))
                row.update(status='completed',answer=result.get('answer'),computation=computation,
                           compiler_origin=result.get('compiler_origin','baseline_rule_or_unresolved'),
                           compiler_diagnostics=result.get('compiler_diagnostics'),
                           execution_diagnostics=result.get('execution_diagnostics'),
                           local_compiler_calls=result.get('local_compiler_calls',0),
                           stop_reason=result.get('stop_reason'),scene=result.get('scene'),
                           scene_proof={'source_sha256':scene.source_sha256,'revision':scene.revision,
                                        'objects':[obj.model_dump() for obj in scene.objects if obj.id in ids],
                                        'coverage':[cover.model_dump() for cover in scene.coverage],
                                        'warnings':scene.warnings} if scene else None)
                if args.variant=='candidate' and result.get('local_compiler_calls',0):
                    row['model_prompt_sha256']=hashlib.sha256(raster_request(case['question'])['prompt'].encode()).hexdigest()
            except Exception as exc:
                row.update(status='failed',error_type=type(exc).__name__)
            finally:
                signal.setitimer(signal.ITIMER_REAL,0)
            row['seconds']=time.monotonic()-start
            stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
            stream.flush()
    if args.variant=='candidate':
        receipt=json.loads((state/'compiler-capsule/capsule.json').read_text())
        dump(output.with_suffix('.capsule.json'),receipt)
    dump(output.with_suffix('.network.json'),{'boundary':'LD_PRELOAD libc connect/getaddrinfo/sendto denial',
         'python_denial_verified':True,'node_denial_verified':True,'hosted_calls':0,
         'caveat':'Reviewed dynamic worker processes; not a sandbox for arbitrary hostile native binaries'})


def run_child(command,env,log,timeout):
    with log.open('w') as stream:
        process=subprocess.Popen(command,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGKILL)
            process.wait(timeout=10)
            return -signal.SIGKILL


def finish_attempts(path,cases,variant):
    rows=[]
    malformed=False
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                malformed=True
    ids=[row['case_id'] for row in rows]
    if len(set(ids))!=len(ids) or not set(ids)<={case['id'] for case in cases}:
        raise ValueError('Unexpected or duplicate development prediction IDs')
    if malformed:
        shutil.copyfile(path,path.with_suffix('.partial.jsonl'))
    by_id={row['case_id']:row for row in rows}
    for case in cases:
        if case['id'] not in by_id:
            by_id[case['id']]={'case_id':case['id'],'variant':variant,'source_sha256':case['source_sha256'],
                              'family':case['family'],'status':'failed','error_type':'ChildInterruptedBeforeTerminalAttempt','hosted_calls':0,'seconds':None}
    ordered=[by_id[case['id']] for case in cases]
    path.write_text(''.join(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n' for row in ordered),encoding='utf-8')
    return ordered


def numeric(value):
    if type(value) in (int,float):
        return float(value) if math.isfinite(value) else None
    if isinstance(value,str) and re.fullmatch(r'[+-]?\d+(?:\.\d+)?',value.strip()):
        return float(value)
    return None


def grade(cases,rows,gold):
    counts=Counter({key:0 for key in ('runtime_failures','returned_answers','unavailable_numeric_keys',
                                    'graded_questions','numeric_answers','reference_matches','wrong_numeric','unresolved_or_wrong_type')})
    counts['questions']=len(cases)
    for row in rows:
        counts['runtime_failures']+=row['status']!='completed'
        answer=row.get('answer') or {}
        answered=answer.get('status')=='answered' and answer.get('answer') is not None
        counts['returned_answers']+=answered
        key=gold.get(row['case_id'])
        expected=numeric(key.get('expected')) if key else None
        if key is None or expected is None or key.get('type') not in ('count','area'):
            counts['unavailable_numeric_keys']+=1
            continue
        counts['graded_questions']+=1
        value=answer.get('answer')
        returned=type(value) in (int,float) and math.isfinite(value) and answered
        counts['numeric_answers']+=returned
        tolerance=0 if key['type']=='count' else abs(expected)*.02
        expected_unit='count' if key['type']=='count' else str(key.get('unit') or 'm2').replace('²','2')
        actual_unit=str(answer.get('unit') or '').replace('²','2')
        if actual_unit in ('items','doors','windows'):
            actual_unit='count'
        match=returned and actual_unit==expected_unit and abs(value-expected)<=max(tolerance,1e-9 if tolerance else 0)
        counts['reference_matches']+=match
        counts['wrong_numeric']+=returned and not match
        counts['unresolved_or_wrong_type']+=not returned
    return {**dict(counts),'qualified':False,'labels_independently_reviewed':False,
            'limits':'Publisher development reference agreement only; no final/validation data or qualification claim'}


def self_checks():
    """Remote regression checks for admission, unknown keys and unit-aware grading."""
    guard()
    cases=[{'id':str(i)} for i in range(4)]
    rows=[{'case_id':'0','status':'completed','answer':{'status':'answered','answer':2,'unit':'count'}},
          {'case_id':'1','status':'completed','answer':{'status':'answered','answer':3,'unit':'count'}},
          {'case_id':'2','status':'completed','answer':{'status':'answered','answer':10,'unit':'ft2'}},
          {'case_id':'3','status':'completed','answer':{'status':'abstain','answer':3,'unit':'count'}}]
    gold={'0':{'expected':2,'type':'count'},'2':{'expected':10,'type':'area','unit':'m2'},'3':{'expected':3,'type':'count'}}
    score=grade(cases,rows,gold)
    assert score['reference_matches']==1 and score['wrong_numeric']==1
    assert score['unavailable_numeric_keys']==1 and score['unresolved_or_wrong_type']==1
    try:
        select_cases({'split':'final','input_track':'single_file','cases':[]},Path('/tmp'))
    except ValueError:
        pass
    else:
        raise AssertionError('Final data admitted into development runner')
    with tempfile.TemporaryDirectory(prefix='development-protocol-check-') as temporary:
        path=Path(temporary)/'predictions.jsonl'
        complete=finish_attempts(path,[{'id':'x','source_sha256':'simulated','family':'count'}],'simulated')
        assert len(complete)==1 and complete[0]['status']=='failed'
    return {'status':'passed','checks':['final_admission','unknown_key_denominator','unit_mismatch','numeric_abstention','interrupted_attempt_retention'],
            'simulated':True,'model_inference':False}


def fetch_gold(helper,cases):
    ranges=mounted('remote-harness/peer_remote_reproduce.py')
    if not ranges:
        raise FileNotFoundError('Reviewed public range-download helper missing')
    remote=load_module(ranges[0],'qualification_development_public_range')
    wanted={(case['drawing_id'],case['question']):case['id'] for case in cases}
    gold={}
    with zipfile.ZipFile(remote.RemoteZip(remote.PREVIEW)) as archive:
        questions=next(info for info in archive.infolist() if info.filename.endswith('/questions.jsonl'))
        for line in archive.read(questions).decode('utf-8').splitlines():
            row=json.loads(line)
            identifier=wanted.get((row.get('path'),row.get('question')))
            if identifier:
                if identifier in gold:
                    raise ValueError('Duplicate publisher key for selected development case')
                gold[identifier]={'expected':row.get('answer'),'type':row.get('type'),'unit':row.get('unit')}
    return gold


def finish_prediction_protocol(out,helper,cases,rows_by_variant,predict_only):
    closure=close_predictions(out)
    result={'predictions_closed':True,'prediction_sha256':closure['prediction_sha256'],
            'prediction_closure_sha256':digest(Path(out)/'predictions-closed.json')}
    if predict_only:
        return {**result,'grading':'pending_separate_reference_only_evaluator'}
    gold=fetch_gold(helper,cases)
    dump(Path(out)/'development-publisher-keys.json',{'labels_independently_reviewed':False,'cases':gold})
    summary={variant:grade(cases,rows,gold) for variant,rows in rows_by_variant.items()}
    summary['timing_limit']='One shared free CPU worker, baseline first; separate caches, candidate compiler warmed by separately timed GGUF smoke, OS cache/order confounded. No fair cold/warm speedup claim.'
    dump(Path(out)/'development-summary.json',summary)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--child',action='store_true')
    parser.add_argument('--predict-only',action='store_true',
                        help='Close predictions without fetching any publisher keys; score in an isolated later job')
    for option in ('variant','source','state','models','runtime-module','manifest','source-root','predictions'):
        parser.add_argument('--'+option)
    args=parser.parse_args()
    guard()
    if args.child:
        child(args)
        return
    out=Path('/kaggle/working/development-results')
    out.mkdir(exist_ok=False)
    receipt={'schema':'planproof-qualification-development-v1','started_at':datetime.now(timezone.utc).isoformat(),
             'qualified':False,'training':False,'hosted_calls':0,'new_paid_eur':0,
             'final_inference_performed':False,'final_manifest_opened':False,'stages':{},'predictions_closed':False}
    try:
        predict_only=args.predict_only or os.getenv('QUALIFICATION_DEVELOPMENT_PREDICT_ONLY','').casefold() in ('1','true','yes')
        receipt['predict_only']=predict_only
        helper=helpers()
        receipt['protocol_checks']=self_checks()
        helper.clean_credentials()
        paths=mounted('qualification-results/development-draft.json','notebooks')
        if not paths:
            raise FileNotFoundError('Completed source-only development data job is missing')
        packet=paths[0]
        manifest=json.loads(packet.read_text())
        cases,selection=select_cases(manifest,packet.parent)
        if not cases:
            raise ValueError('No eligible new development cases are available')
        selected={'schema':'planproof-development-selection-v1','split':'development','input_track':'single_file',
                  'cases':cases,'selection':selection,'qualified':False,'keys_in_candidate_context':False}
        dump(out/'selected-manifest.json',selected)
        receipt['development_manifest_sha256']=digest(packet)
        receipt['selected_manifest_sha256']=digest(out/'selected-manifest.json')
        receipt['selection']=selection
        with tempfile.TemporaryDirectory(prefix='qualification-development-') as temporary:
            scratch=Path(temporary)
            extracted=helper.source_tree()
            candidate=Path(shutil.move(str(extracted),str(scratch/'candidate')))
            baseline=baseline_source(scratch/'baseline')
            models=model_root()
            receipt['model_sha256']=dict(PINS)
            receipt['source_fingerprints']={variant:{path.name:digest(path) for path in sorted((source/'backend').glob('scene*.py'))}
                                            for variant,source in (('baseline_2555676',baseline),('candidate',candidate))}
            receipt['stages']['dependencies']=helper.command([sys.executable,'-m','pip','install','-r',str(candidate/'backend/requirements-scene.txt'),'-e',str(candidate/'feedback')],scratch,out/'dependencies.log',600)
            runtime=scratch/'runtime'
            runtime.mkdir()
            receipt['stages']['compiler_install']=helper.command(['npm','install','--prefix',str(runtime),'--no-audit','--no-fund','node-llama-cpp@3.22.3'],scratch,out/'compiler-install.log',600)
            receipt['npm_lock_sha256']=digest(runtime/'package-lock.json')
            entry=runtime/'node_modules/node-llama-cpp/dist/index.js'
            receipt['runtime_entry_sha256']=digest(entry)
            receipt['runtime_package_sha256']=digest(entry.parent.parent/'package.json')
            library=block_library(scratch,helper,out)
            receipt['network_boundary_sha256']=digest(library)
            receipt['runtime_versions']={name:importlib.metadata.version(name) for name in ('PyMuPDF','numpy','onnxruntime','Pillow','fastapi')}
            receipt['node_version']=subprocess.check_output(['node','--version'],text=True).strip()
            rows_by_variant={}
            for variant,source in (('baseline',baseline),('candidate',candidate)):
                predictions=out/(variant+'-predictions.jsonl')
                env={**os.environ,'LD_PRELOAD':str(library),'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2',
                     'MKL_NUM_THREADS':'2','NUMEXPR_NUM_THREADS':'2','CUDA_VISIBLE_DEVICES':'','PYTHONHASHSEED':'0'}
                command=[sys.executable,str(candidate/'tools/qualification_development.py'),'--child','--variant',variant,
                         '--source',str(source),'--state',str(scratch/(variant+'-state')),'--models',str(models),
                         '--runtime-module',str(entry),'--manifest',str(out/'selected-manifest.json'),
                         '--source-root',str(packet.parent),'--predictions',str(predictions)]
                started=time.monotonic()
                code=run_child(command,env,out/(variant+'-worker.log'),1000)
                receipt['stages'][variant]={'returncode':code,'seconds':time.monotonic()-started,'worker_timeout_seconds':1000}
                rows_by_variant[variant]=finish_attempts(predictions,cases,variant)
            receipt.update(finish_prediction_protocol(out,helper,cases,rows_by_variant,predict_only))
        receipt['status']='completed_predictions_only' if predict_only else 'completed_development_only'
    except Exception as exc:
        receipt.update(status='failed',error_type=type(exc).__name__,error=str(exc)[:300])
        (out/'failure.txt').write_text(traceback.format_exc())
    receipt['finished_at']=datetime.now(timezone.utc).isoformat()
    dump(out/'development-receipt.json',receipt)
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    main()
