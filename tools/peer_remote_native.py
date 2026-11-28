"""Remote native-reader DEVELOPMENT comparison; never a general-system ranking."""
from dataclasses import asdict
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time
import traceback
import zipfile


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,default=str),encoding='utf-8')


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    loaded=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def child(adapter,work,out):
    if not Path('/kaggle/working').is_dir():
        raise RuntimeError('Remote Kaggle child execution required; no laptop fallback')
    cases=json.loads((out/'native-manifest.json').read_text())['cases']
    if adapter=='blueline_dxf_keywords':
        sys.path.insert(0,str(work/'peers/blueline'))
        from takeoff.swiss import solve
        def run(case):
            kind,result=solve(str(work/'native-data'),{'path':case['path'],'question':case['question'],'type':case['type']})
            return {'kind':kind,'answer':asdict(result) if result else None,'value':result.value if result else None,'track':'dxf_twin'}
    elif adapter=='blueprint_pdf_cached_forms':
        sys.path.insert(0,str(work/'peers/blueprint_answers/src'))
        import qa
        def run(case):
            result=qa.ask(str(work/'native-data'/case['path']),case['question'],llm=None)
            return {**result,'value':result.get('answer'),'track':'single_pdf'}
    elif adapter=='pointer_dxf_keywords':
        sys.path.insert(0,str(work/'peers/pointer'))
        from pointer import engine
        engine.DATA_ROOTS=[work/'native-data']
        def run(case):
            return {**engine.ask(case['path'],case['question'],planner_mode='keywords',use_cache=False),'track':'dxf_twin'}
    elif adapter=='planproof_native_pdf':
        sys.path.insert(0,str(work/'planproof/source/backend'))
        sys.path.insert(0,str(work/'planproof/source/feedback/src'))
        from scene_offline_runtime import configure_local
        configure_local(work/'native-planproof-state',[])
        from app import register_page,get_page
        from scene_agent import answer_scene
        from question_agent import AgentRequest
        def run(case):
            uploaded=register_page((work/'native-data'/case['path']).read_bytes(),1)
            _,page=get_page(uploaded.document_id)
            result=answer_scene(page,AgentRequest(question=case['question'],unit=case.get('unit')))
            return {**result,'value':(result.get('answer') or {}).get('answer'),'track':'single_pdf_native_only'}
    else:
        raise ValueError('Unknown native adapter')
    blocked=[]
    def deny(*args,**kwargs):
        blocked.append('socket_connect')
        raise PermissionError('Network disabled during native evaluation')
    socket.socket.connect=deny
    socket.create_connection=deny
    with (out/(adapter+'.jsonl')).open('x') as stream:
        for case in cases:
            started=time.monotonic()
            row={'id':case['id'],'adapter':adapter,'question':case['question'],'input_sha256':case['input_sha256']}
            try:
                row.update(status='completed',result=run(case))
            except Exception as exc:
                row.update(status='failed',error_type=type(exc).__name__,error=str(exc)[:400])
            row['seconds']=time.monotonic()-started
            stream.write(json.dumps(row,ensure_ascii=False,default=str)+'\n')
            stream.flush()
    dump(out/(adapter+'-network.json'),{'blocked_connection_attempts':blocked,'successful_inference_network_calls':0})


def main():
    if not Path('/kaggle/working').is_dir():
        raise RuntimeError('Remote Kaggle worker required; no laptop fallback')
    work=Path('/kaggle/working/native-work')
    out=Path('/kaggle/working/native-results')
    work.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    receipt={'schema':'planproof-remote-native-development-v1','qualified':False,'hosted_calls':0,'training':False,'stages':[]}
    try:
        helpers=[p for p in Path('/kaggle/input').rglob('peer_remote_reproduce.py') if p.parent.name=='remote-harness']
        if not helpers:
            raise FileNotFoundError('Private remote harness input not mounted')
        helper=module(helpers[0],'peer_remote_helpers')
        prior=next(p for p in Path('/kaggle/input').rglob('peer-source-audit.json') if (p.parent.parent/'work/peers').is_dir())
        for peer in ('blueline','blueprint_answers','pointer'):
            shutil.copytree(prior.parent.parent/'work/peers'/peer,work/'peers'/peer,
                            ignore=shutil.ignore_patterns('models','node_modules','.cache','*.zip'))
        excluded_path=next(Path('/kaggle/input').rglob('prior-diagnostic-exclusions.json'))
        excluded=json.loads(excluded_path.read_text())
        data=work/'native-data'
        data.mkdir()
        with zipfile.ZipFile(helper.RemoteZip(helper.PREVIEW)) as archive:
            members={i.filename.split('/',1)[1]:i for i in archive.infolist() if '/' in i.filename and not i.is_dir()}
            by_file={}
            for line in archive.read(members['questions.jsonl']).decode('utf-8').splitlines():
                row=json.loads(line)
                path=row['path']
                if '/swiss_dwellings/' in path and path.endswith('.pdf') and row['type'] in ('count','area') and re.match(r'^(How|What) ',row['question']):
                    by_file.setdefault(path,[]).append(row)
            cases=[]
            gold={}
            drawings=0
            used_groups=set()
            for path,rows in sorted(by_file.items()):
                dxf=str(Path(path).with_suffix('.dxf')).replace('\\','/')
                building=re.match(r'(site\d+_bldg\d+)',Path(path).stem)
                group='swiss:'+building[1] if building else path
                if group in excluded['group_ids'] or group in used_groups:
                    continue
                if path not in members or dxf not in members or len(rows)<4:
                    continue
                payload=archive.read(members[path])
                digest=hashlib.sha256(payload).hexdigest()
                if digest in excluded['input_sha256']:
                    continue
                for name,contents in ((path,payload),(dxf,archive.read(members[dxf]))):
                    target=data/name
                    target.parent.mkdir(parents=True,exist_ok=True)
                    target.write_bytes(contents)
                # File order and evenly spaced questions, never selected by model success.
                for index in range(4):
                    row=rows[index*len(rows)//4]
                    identifier=hashlib.sha256((path+'\n'+row['question']).encode()).hexdigest()
                    cases.append({'id':identifier,'path':path,'question':row['question'],'type':row['type'],
                                  'unit':row.get('unit'),'input_sha256':digest,'dxf_sha256':helper.sha(data/dxf)})
                    gold[identifier]={'expected':row['answer'],'type':row['type'],'unit':row.get('unit')}
                drawings+=1
                used_groups.add(group)
                if drawings==5:
                    break
            if drawings!=5:
                raise ValueError('Five paired PDF/DXF development drawings unavailable; no silent source substitution')
            notices=[]
            for name,member in members.items():
                if 'swiss' in name.lower() and 'licen' in name.lower():
                    target=out/'source-notices'/Path(name).name
                    target.parent.mkdir(parents=True,exist_ok=True)
                    target.write_bytes(archive.read(member))
                    notices.append(name)
            if not notices:
                raise ValueError('Original Swiss source license unavailable')
        dump(out/'native-manifest.json',{'cases':cases,'drawing_groups':drawings,'source':helper.PREVIEW,'source_notices':notices,
             'qualified':False,'labels_independently_reviewed':False,'selection':'First five available paired source drawings excluding prior V2 groups/hashes; four evenly spaced English numeric questions each',
             'limits':'Development publisher references; prior non-V2 exposure/pretraining unknown. PDF-only and DXF-twin systems have separate input tracks. Original configured native routes, not full hosted applications.'})
        dump(out/'evaluator-only.json',gold)
        archives=list(Path('/kaggle/input').rglob('source-code-2555676.zip'))
        if archives:
            helper.unpack_zip(archives[0],work/'planproof')
        else:
            source=next(p.parent for p in Path('/kaggle/input').rglob('source/backend'))
            shutil.copytree(source,work/'planproof/source')
        install=[sys.executable,'-m','pip','install','-r',str(work/'planproof/source/backend/requirements.txt'),'-e',str(work/'planproof/source/feedback'),
                 'ezdxf==1.4.5','httpx==0.28.1','python-dotenv==1.2.4']
        receipt['stages'].append(helper.command(install,work,out/'native-install.log',600))
        # Blueprint's original adapter pins a different PyMuPDF; isolate its wheel.
        bp_deps=work/'blueprint-deps'
        receipt['stages'].append(helper.command([sys.executable,'-m','pip','install','--target',str(bp_deps),'pymupdf==1.24.14'],work,out/'blueprint-deps.log',600))
        script=work/'native-driver.py'
        # Kaggle executes scripts as notebook cells; recover the submitted code
        # from a normal attached harness file for isolated child processes.
        attached=[p for p in Path('/kaggle/input').rglob('peer_remote_native.py') if p.parent.name=='remote-harness']
        if not attached:
            raise FileNotFoundError('Native child program missing from private harness input')
        shutil.copyfile(attached[0],script)
        adapters=('blueline_dxf_keywords','blueprint_pdf_cached_forms','pointer_dxf_keywords','planproof_native_pdf')
        for adapter in adapters:
            env=dict(os.environ)
            for key in list(env):
                if any(word in key.upper() for word in ('API_KEY','ACCESS_TOKEN','SECRET','PASSWORD','PLANPROOF_')):
                    env.pop(key,None)
            if adapter.startswith('blueprint'):
                env['PYTHONPATH']=str(bp_deps)
            with (out/(adapter+'.log')).open('w') as stream:
                result=subprocess.run([sys.executable,str(script),'child',adapter,str(work),str(out)],cwd=work,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=420)
            receipt['stages'].append({'adapter':adapter,'returncode':result.returncode})
        # Evaluator keys are opened for grading only after all adapters terminated.
        summary={}
        for adapter in adapters:
            path=out/(adapter+'.jsonl')
            if not path.exists():
                summary[adapter]={'available':False,'questions':20,'reason':'Native component environment/import failure; not scored as zero accuracy'}
                continue
            rows=[json.loads(line) for line in path.read_text().splitlines()]
            if len(rows)!=20 or {r['id'] for r in rows}!={c['id'] for c in cases}:
                summary[adapter]={'available':False,'terminal_attempts':len(rows),'reason':'Incomplete output set'}
                continue
            correct=answered=wrong=failures=0
            for row in rows:
                key=gold[row['id']]
                value=row.get('result',{}).get('value')
                numeric=type(value) in (int,float)
                expected=key['expected']
                tolerance=0 if key['type']=='count' else .02*abs(float(expected))
                hit=numeric and abs(value-float(expected))<=tolerance
                correct+=hit
                answered+=numeric
                wrong+=numeric and not hit
                failures+=row['status']=='failed'
            summary[adapter]={'available':True,'questions':20,'answered':answered,'reference_matches':correct,'wrong_numeric':wrong,
                              'runtime_failures':failures,'total_seconds':sum(r['seconds'] for r in rows),'qualified':False,
                              'input_track':'dxf_twin' if 'dxf' in adapter else 'single_pdf'}
        dump(out/'native-summary.json',summary)
        receipt['status']='native_development_comparison_completed'
    except Exception as exc:
        receipt.update(status='setup_failed',error_type=type(exc).__name__,error=str(exc)[:400])
        (out/'failure-trace.txt').write_text(traceback.format_exc())
    dump(out/'native-execution-receipt.json',receipt)
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='child':
        child(sys.argv[2],Path(sys.argv[3]),Path(sys.argv[4]))
    else:
        main()
