"""Private, zero-provider Kaggle reproduction. Never execute on the laptop.

The first cohort is DEVELOPMENT publisher-reference agreement, not qualification.
Peer source remains unmodified; the TypeScript driver calls its exported router.
"""
from collections import Counter,OrderedDict
from datetime import datetime,timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.request
import zipfile

PEERS={
 'blueline':('NiceK1/stoa-spike','32671c2d9a1387dcfc2037429b4d13dfe9c76159','confirmed'),
 'hour49':('Hour49/Junction26','8ed526b2d631ca71f8e4bff992d091b164b92f2a','confirmed'),
 'blueprint_answers':('Ryenhails/blueprint-answers','825d4516fbd2bc4f151da1b968098fb64033383b','confirmed'),
 'pointer':('Chibuike-Agbo/pointer','137903a87dd642d91e0f2782e464f269fa243d6c','confirmed'),
 'plumb':('lalashutosh/constructionsite','af5c27e8764cb0451e3e6f027303986579eab4c9','confirmed'),
 'wren':('discapes/wren','5fbe5261f9188cbd26549f81d136ee84f41c5b29','confirmed'),
 'architype':('d-m-g/architype','3af8ba545714e79cdffc0003f25e9549556e2e13','confirmed'),
 'trace_candidate':('TRACE-Montree/Trace','fb8c8a95e47475eb7110b4ea15fae87a6ba06a68','unconfirmed_demo_identity'),
 'bob_candidate':('ts7832/Bob','70cef1ce88b36d24b41c39b2dfb04055cc677c8d','unconfirmed_demo_identity'),
}
MODELS={
 'floorplan-yolo11m-1280.onnx':('https://media.githubusercontent.com/media/NiceK1/stoa-spike/32671c2d9a1387dcfc2037429b4d13dfe9c76159/models/floorplan-yolo11m-1280.onnx','3cce0752caa41f436b80a7ba28e85c7828cb2cd1a46aa405a1343bff000479aa'),
 'floorplan-symbols-yolo11l-1280.onnx':('https://media.githubusercontent.com/media/NiceK1/stoa-spike/32671c2d9a1387dcfc2037429b4d13dfe9c76159/models/floorplan-symbols-yolo11l-1280.onnx','cf9899dadbbb55e0daaaaf7ca3fa7bafad908b59d5ae679160bc464fbe74f0c7'),
 'interpreter/interpreter-q8_0.gguf':('https://huggingface.co/NiceK1/blueline-interpreter-functiongemma-270m/resolve/e021f772a83b468796a64ae7e31c9979f9c9be7c/interpreter-q8_0.gguf','dda239ad2dc467cf934c7ff9f2aaa4039f99f41f9387a6291a5e554b5e81ddbc'),
}
PREVIEW='https://fwjydgxpttajiqpfmqtj.supabase.co/storage/v1/object/public/stoa-junction-2026/junction-dataset-preview.zip'


def dump(path,body):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(body,indent=2,ensure_ascii=False),encoding='utf-8')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def fetch(url,target,limit=400_000_000):
    target.parent.mkdir(parents=True,exist_ok=True)
    request=urllib.request.Request(url,headers={'User-Agent':'PlanProof-reproduction/1'})
    count=0
    with urllib.request.urlopen(request,timeout=90) as response,target.open('wb') as stream:
        while chunk:=response.read(1<<20):
            count+=len(chunk)
            if count>limit:
                raise ValueError('Public download exceeded declared byte cap')
            stream.write(chunk)
    return count


def unpack_zip(archive,destination,strip_root=False):
    with zipfile.ZipFile(archive) as z:
        if sum(i.file_size for i in z.infolist())>800_000_000:
            raise ValueError('Source archive expands past cap')
        for item in z.infolist():
            parts=Path(item.filename).parts
            if strip_root:
                parts=parts[1:]
            if not parts or item.is_dir():
                continue
            rel=Path(*parts)
            if rel.is_absolute() or '..' in rel.parts:
                raise ValueError('Unsafe source archive path')
            target=destination/rel
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(z.read(item))


def command(args,cwd,log,timeout=600,env=None):
    started=time.monotonic()
    with log.open('w') as stream:
        result=subprocess.run(args,cwd=cwd,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=timeout)
    receipt={'command':args,'returncode':result.returncode,'seconds':time.monotonic()-started,'log':log.name}
    print(json.dumps(receipt),flush=True)
    if result.returncode:
        print(log.read_text(errors='replace')[-3500:],flush=True)
        raise RuntimeError('Remote command failed: '+log.name)
    return receipt


def aggregate_nodes(value,path='$',depth=0):
    """Arithmetic/availability audit only; not verification of drawing accuracy."""
    if depth>7:
        return []
    out=[]
    if isinstance(value,dict):
        correct=value.get('correct')
        total=value.get('n',value.get('total'))
        if type(correct) in (int,float) and type(total) in (int,float) and 0<=correct<=total and total>0:
            out.append({'path':path,'correct':correct,'total':total,'recomputed_fraction':correct/total,
                        'reported_accuracy':value.get('accuracy'),'status':'aggregate_arithmetic_only_not_independent_accuracy'})
        for key,child in value.items():
            if isinstance(child,(dict,list)):
                out.extend(aggregate_nodes(child,path+'.'+str(key),depth+1))
    elif isinstance(value,list) and len(value)<=10000:
        for index,child in enumerate(value):
            out.extend(aggregate_nodes(child,path+f'[{index}]',depth+1))
    return out


def audit_sources(work,out):
    receipts=[]
    for name,(repo,revision,identity) in PEERS.items():
        receipt={'name':name,'repo':repo,'revision':revision,'demo_association':identity,'fresh_inference':False}
        destination=work/'peers'/name
        try:
            archive=work/(name+'.zip')
            fetch(f'https://codeload.github.com/{repo}/zip/{revision}',archive,150_000_000)
            receipt['archive_sha256']=sha(archive)
            unpack_zip(archive,destination,True)
            files=[p for p in destination.rglob('*') if p.is_file() and '.git' not in p.parts]
            receipt['files']=len(files)
            receipt['weight_artifacts']=[]
            arithmetic=[]
            for path in files:
                if path.suffix in ('.onnx','.pt','.gguf','.safetensors','.joblib'):
                    pointer=path.read_bytes()[:130].startswith(b'version https://git-lfs.github.com/spec/v1')
                    receipt['weight_artifacts'].append({'path':str(path.relative_to(destination)),'bytes':path.stat().st_size,'lfs_pointer':pointer})
                if path.suffix=='.json' and path.stat().st_size<15_000_000 and not path.name.endswith('lock.json'):
                    try:
                        for node in aggregate_nodes(json.loads(path.read_text(encoding='utf-8'))):
                            arithmetic.append({'file':str(path.relative_to(destination)),**node})
                    except (UnicodeError,ValueError,RecursionError):
                        pass
            dump(out/(name+'-aggregate-audit.json'),arithmetic)
            receipt['aggregate_nodes_recomputed']=len(arithmetic)
            receipt['status']='source_and_aggregate_audit_complete'
            receipt['full_original_system_reproduced']=False
        except Exception as exc:
            receipt.update(status='source_access_failed',error_type=type(exc).__name__,error=str(exc)[:200])
        receipts.append(receipt)
        dump(out/'peer-source-audit.json',receipts)
        print(json.dumps(receipt),flush=True)
    return receipts


class RemoteZip(io.RawIOBase):
    BLOCK=1<<20

    def __init__(self,url):
        self.url=url
        with urllib.request.urlopen(urllib.request.Request(url,method='HEAD'),timeout=30) as response:
            self.size=int(response.headers['Content-Length'])
        self.pos=0
        self.blocks=OrderedDict()

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self,offset,whence=0):
        self.pos={0:offset,1:self.pos+offset,2:self.size+offset}[whence]
        return self.pos

    def read(self,size=-1):
        size=self.size-self.pos if size<0 else min(size,self.size-self.pos)
        result=bytearray()
        while size>0:
            index,offset=divmod(self.pos,self.BLOCK)
            if index not in self.blocks:
                start=index*self.BLOCK
                end=min(start+self.BLOCK,self.size)-1
                request=urllib.request.Request(self.url,headers={'Range':f'bytes={start}-{end}'})
                with urllib.request.urlopen(request,timeout=60) as response:
                    if response.status!=206 or not response.headers.get('Content-Range','').startswith(f'bytes {start}-'):
                        raise ValueError('Preview host did not honor bounded range download')
                    self.blocks[index]=response.read(self.BLOCK+1)
                if len(self.blocks)>64:
                    self.blocks.popitem(last=False)
            chunk=self.blocks[index][offset:offset+size]
            if not chunk:
                raise EOFError('Range reader returned no bytes')
            result+=chunk
            self.pos+=len(chunk)
            size-=len(chunk)
        return bytes(result)


def prepare_pilot(peer,work,out):
    """Choose development cases by public order, before any model outputs."""
    dataset=work/'development-dataset'
    dataset.mkdir()
    with zipfile.ZipFile(RemoteZip(PREVIEW)) as z:
        members={i.filename.split('/',1)[1]:i for i in z.infolist() if '/' in i.filename and not i.is_dir()}
        questions=z.read(members['questions.jsonl']).decode('utf-8')
        by_file={}
        for line in questions.splitlines():
            row=json.loads(line)
            if row.get('type')=='count' and re.match(r'^(How|What) ',row['question']):
                by_file.setdefault(row['path'],[]).append(row)
        paths=[line.strip() for line in (peer/'raster-sample.txt').read_text().splitlines() if line.strip()]
        paths=[p for p in paths if p in members and len(by_file.get(p,[]))>=2][:10]
        if len(paths)!=10:
            raise ValueError('Preview lacks ten fixed public development drawings; do not silently change cohort')
        cases=[]
        gold={}
        for index,path in enumerate(paths):
            payload=z.read(members[path])
            target=dataset/path
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(payload)
            rows=by_file[path]
            for choice in ((index*2)%len(rows),(index*2+1)%len(rows)):
                row=rows[choice]
                identifier=hashlib.sha256((path+'\n'+row['question']).encode()).hexdigest()
                cases.append({'id':identifier,'drawing_id':path,'file':str(target),'input_sha256':sha(target),
                              'question':row['question'],'type':row['type'],'unit':row.get('unit')})
                gold[identifier]={'expected':row['answer'],'type':row['type'],'unit':row.get('unit')}
        notices=[]
        for name,member in members.items():
            if 'cubicasa' in name.lower() and 'licen' in name.lower():
                target=out/'source-notices'/Path(name).name
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(z.read(member))
                notices.append(name)
        if not notices:
            raise ValueError('Original source notice unavailable; pilot not started')
    dump(out/'pilot-manifest.json',{'schema':'planproof-public-development-pilot-v1','cases':cases,
         'source':PREVIEW,'source_notices':notices,'selection':'First ten available publisher raster-sample drawings, two rotating English count questions each',
         'qualified':False,'labels_independently_reviewed':False,'pretraining_overlap':'Publisher sample may have been used for method development; never an unseen test'})
    dump(out/'evaluator-only.json',gold)
    return cases


STOCK_DRIVER=r'''
import { readFileSync,appendFileSync } from 'node:fs';
import { join } from 'node:path';
const root=process.env.PEER_ROOT!;
const {ask}=await import(join(root,'app/server/src/router.ts'));
const {createDetector}=await import(join(root,'app/server/src/models/detector.ts'));
const {createPlanner,NoVision}=await import(join(root,'app/server/src/models/vision.ts'));
const manifest=JSON.parse(readFileSync(process.env.PILOT_MANIFEST!,'utf8'));
const detector=createDetector();
const planner=createPlanner();
globalThis.fetch=async()=>{throw new Error('Hosted/network fetch blocked during reproduction inference');};
for(const variant of ['templates','model']) {
  const deps={vision:new NoVision(),planner,detector,interpreter:variant,fileUrl:(p:string)=>p,useDetector:true,rasterScope:'all',voteSymbols:false};
  for(const c of manifest.cases) {
    const started=performance.now();
    const row:any={id:c.id,variant,question:c.question,input_sha256:c.input_sha256,hosted_calls:0};
    try {row.result=await ask({file:c.file,question:c.question,type:c.type},deps);row.status='completed';}
    catch(error:any) {row.status='failed';row.error_type=error?.constructor?.name;row.error=String(error).slice(0,400);}
    row.seconds=(performance.now()-started)/1000;
    appendFileSync(process.env.PILOT_OUTPUT!,JSON.stringify(row)+'\n');
    console.log(JSON.stringify({id:c.id,variant,status:row.status,seconds:row.seconds}));
  }
}
process.exit(0);
'''


def setup_node(work,out):
    try:
        existing=subprocess.check_output(['node','--version'],text=True,timeout=10).strip()
        if int(existing.lstrip('v').split('.')[0])>=22:
            return {'node':existing,'source':'worker_preinstalled'}
    except (OSError,ValueError,subprocess.SubprocessError):
        pass
    index=work/'node-index.json'
    fetch('https://nodejs.org/dist/index.json',index,3_000_000)
    version=next(r['version'] for r in json.loads(index.read_text()) if r['version'].startswith('v24.') and r.get('lts'))
    name=f'node-{version}-linux-x64.tar.xz'
    checks=work/'node-shas.txt'
    fetch(f'https://nodejs.org/dist/{version}/SHASUMS256.txt',checks,100_000)
    expected=next(line.split()[0] for line in checks.read_text().splitlines() if line.endswith('  '+name))
    archive=work/name
    fetch(f'https://nodejs.org/dist/{version}/{name}',archive,80_000_000)
    if sha(archive)!=expected:
        raise ValueError('Official Node archive checksum mismatch')
    with tarfile.open(archive) as tar:
        tar.extractall(work,filter='data')
    os.environ['PATH']=str(work/f'node-{version}-linux-x64/bin')+os.pathsep+os.environ['PATH']
    return {'node':version,'archive_sha256':expected,'source':'official_nodejs_download'}


def planproof_pilot(cases,peer,work,out):
    archives=list(Path('/kaggle/input').rglob('source-code-2555676.zip'))
    source=work/'planproof/source'
    if archives:
        unpack_zip(archives[0],work/'planproof')
    else:
        candidates=[p.parent for p in Path('/kaggle/input').rglob('source/backend')]
        if not candidates:
            raise FileNotFoundError('Pinned PlanProof source input missing')
        shutil.copytree(candidates[0],source)
    command([sys.executable,'-m','pip','install','-r',str(source/'backend/requirements-scene.txt'),'-e',str(source/'feedback')],work,out/'planproof-install.log',600)
    sys.path.insert(0,str(source/'backend'))
    sys.path.insert(0,str(source/'feedback/src'))
    from scene_offline_runtime import prepare_models,configure_local
    specs=prepare_models(peer/'models',work/'planproof-model-capsule')
    configure_local(work/'planproof-state',specs)
    from app import register_image,get_page
    from agent_pipeline import ask
    from question_agent import AgentRequest
    from scene_agent import stored_scene
    destination=out/'planproof-pilot.jsonl'
    with destination.open('x') as stream:
        for case in cases:
            started=time.monotonic()
            row={'id':case['id'],'question':case['question'],'input_sha256':case['input_sha256'],'variant':'planproof_local_2555676','hosted_calls':0}
            try:
                uploaded=register_image(Path(case['file']).read_bytes(),1)
                _,page=get_page(uploaded.document_id)
                result=ask(uploaded.document_id,page,AgentRequest(question=case['question'],unit=case.get('unit'),allow_gemini=False,allow_nemotron=False))
                if result['gemini_calls'] or result['nemotron_calls']:
                    raise RuntimeError('Hosted calls in local-only pilot')
                row.update(status='completed',result=result)
                _,snapshot=stored_scene(page)
                if snapshot:
                    row['scene_snapshot']=snapshot.model_dump()
            except Exception as exc:
                row.update(status='failed',error_type=type(exc).__name__)
            row['seconds']=time.monotonic()-started
            stream.write(json.dumps(row,ensure_ascii=False)+'\n')
            stream.flush()
    return destination


def score_completed(out):
    cases=json.loads((out/'pilot-manifest.json').read_text())['cases']
    gold=json.loads((out/'evaluator-only.json').read_text())
    expected_ids={c['id'] for c in cases}
    systems={}
    for name in ('blueline-pilot.jsonl','planproof-pilot.jsonl'):
        path=out/name
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            row=json.loads(line)
            variant=row['variant']
            key=('blueline_'+variant if name.startswith('blueline') else variant)
            systems.setdefault(key,[]).append(row)
    summaries={}
    for name,rows in systems.items():
        if len(rows)!=len(cases) or {r['id'] for r in rows}!=expected_ids:
            summaries[name]={'complete':False,'terminal_attempts':len(rows),'agreement':None}
            continue
        correct=answered=wrong=0
        by_interpreter=Counter()
        errors=Counter()
        for row in rows:
            result=row.get('result',{})
            value=result.get('value') if name.startswith('blueline') else (result.get('answer') or {}).get('answer')
            key=gold[row['id']]
            numeric=type(value) in (int,float)
            hit=numeric and value==key['expected']
            correct+=hit
            answered+=numeric
            wrong+=numeric and not hit
            by_interpreter[result.get('source',{}).get('understoodBy',{}).get('by','planproof_local')]+=1
            if row['status']=='failed':
                errors[row.get('error_type','unknown')]+=1
        summaries[name]={'complete':True,'questions':len(rows),'answered':answered,'reference_matches':correct,'wrong_numeric':wrong,
                         'total_seconds':sum(r['seconds'] for r in rows),'interpreted_by':by_interpreter,'errors':errors,
                         'qualified':False,'limits':'Unreviewed publisher development references; source/training exposure possible; different model preprocessing is preserved and recorded.'}
    dump(out/'pilot-summary.json',summaries)
    print(json.dumps(summaries),flush=True)


def main():
    if not Path('/kaggle/working').is_dir() or not Path('/kaggle/input').is_dir():
        raise RuntimeError('Remote Kaggle execution required; no laptop fallback')
    work=Path('/kaggle/working/work')
    out=Path('/kaggle/working/results')
    work.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    report={'schema':'planproof-peer-remote-reproduction-v1','started_at':datetime.now(timezone.utc).isoformat(),
            'host':platform.platform(),'logical_cpus':os.cpu_count(),'hosted_calls':0,'training':False,'qualified':False,'stages':[]}
    dump(out/'execution-protocol.json',report)
    try:
        previous=list(Path('/kaggle/input').rglob('peer-source-audit.json'))
        reusable=next((p for p in previous if (p.parent.parent/'work/peers/blueline').is_dir()),None)
        if reusable:
            previous_root=reusable.parent.parent
            shutil.copytree(previous_root/'work/peers',work/'peers')
            for path in reusable.parent.glob('*audit.json'):
                shutil.copyfile(path,out/path.name)
            report['source_audit_reused_from']='private original setup run; source archives/pins unchanged'
        else:
            audit_sources(work,out)
        peer=work/'peers/blueline'
        for name,(url,expected) in MODELS.items():
            target=peer/'models'/name
            if not target.exists() or sha(target)!=expected:
                fetch(url,target)
            if sha(target)!=expected:
                raise ValueError('Original published model checksum mismatch: '+name)
        dump(out/'model-pins.json',{name:{'url':url,'sha256':expected} for name,(url,expected) in MODELS.items()})
        report['runtime']=setup_node(work,out)
        env=dict(os.environ)
        for key in list(env):
            if any(word in key.upper() for word in ('API_KEY','SECRET','ACCESS_TOKEN','PASSWORD')):
                env.pop(key,None)
        env.update(VISION_PROVIDER='none',PLANNER_PROVIDER='gemma-local',DETECTOR='onnx',PLANNER_THREADS='2',DETECTOR_THREADS='2',ONNXRUNTIME_NODE_INSTALL_CUDA='skip')
        os.environ.update(env)
        package=peer/'app'
        lock=package/'package-lock.json'
        report['original_package_lock_sha256']=sha(lock) if lock.exists() else None
        # First setup attempt preserved npm-ci's missing-lock-entry failure.
        # Repair only dependency resolution within the unchanged package manifest.
        # This environment deviation is explicit; application/model code is intact.
        report['dependency_resolution_note']='Original npm ci failed on missing @emnapi lock entries. npm install repairs the lock within the original unchanged package.json ranges.'
        install=['npm','install','--no-audit','--no-fund']
        report['stages'].append(command(install,package,out/'blueline-install.log',900,env))
        report['installed_package_lock_sha256']=sha(lock) if lock.exists() else None
        shutil.copyfile(lock,out/'installed-package-lock.json')
        cases=prepare_pilot(peer,work,out)
        driver=package/'peer-reproduction-driver.mts'
        driver.write_text(STOCK_DRIVER)
        env.update(PEER_ROOT=str(peer),PILOT_MANIFEST=str(out/'pilot-manifest.json'),PILOT_OUTPUT=str(out/'blueline-pilot.jsonl'))
        report['stages'].append(command([str(package/'node_modules/.bin/tsx'),str(driver)],package,out/'blueline-pilot.log',900,env))
        planproof_pilot(cases,peer,work,out)
        score_completed(out)
        report['status']='development_pilot_completed'
    except Exception as exc:
        report.update(status='setup_or_execution_failed',error_type=type(exc).__name__,error=str(exc)[:400])
        (out/'failure-trace.txt').write_text(traceback.format_exc())
        print(traceback.format_exc(),flush=True)
    finally:
        report['completed_at']=datetime.now(timezone.utc).isoformat()
        dump(out/'execution-receipt.json',report)
        print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
