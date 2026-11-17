"""One bounded private GPU job for matched C1/C2 full-agent baselines.

Reuse verified cache/preflight binary. No CUDA rebuild, training or paid fallback.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import tarfile
import threading
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.free_agent_gpu import mounted,gpu_snapshot,start_server,stop_server  # noqa: E402
from tools.free_agent_remote import ROOT,POLICY,python311,command,remote_guard,digest,dump,prepare_font  # noqa: E402
from tools import free_agent_evaluate as evaluation  # noqa: E402
from tools.free_agent_prebuilt import copy_runtime_tree,verify_cache,verify_runtime_tree  # noqa: E402


FAMILIES=('Qwen3.5-4B','Qwen3.5-9B')
WALL_CAP=2400
EVALUATOR_CAP=1020
SETUP_CAP=300


def remaining(deadline,cap):
    value=min(cap,deadline-time.monotonic()-25)
    if value<1:
        raise TimeoutError('Free baseline wall budget exhausted')
    return value


def offload_summary(text):
    matches=re.findall(r'offloaded\s+(\d+)\s*/\s*(\d+)\s+layers\s+to\s+GPU',text,re.I)
    if not matches:
        raise RuntimeError('All-layer GPU offload was not confirmed by the server log')
    loaded,total=map(int,matches[-1])
    if total<=0 or loaded!=total:
        raise RuntimeError('Partial model CPU offload is outside the baseline protocol')
    return {'offloaded_layers':loaded,'total_layers':total,'all_gpu_layers':True}


def verified_runtime(preflight,cache,pins):
    preflight,cache=Path(preflight),Path(cache)
    proof=json.loads((preflight/'receipt.json').read_text())
    if proof.get('status')!='passed' or proof.get('multimodal_tool_smoke',{}).get('passed') is not True:
        raise RuntimeError('A passed real multimodal/native-tool GPU preflight is required')
    server=proof.get('server',{})
    allocation=server.get('gpu_allocation',{})
    if server.get('backend_diagnostic',{}).get('status')!='passed' or allocation.get('all_gpu_layers') is not True or allocation.get('gpu0_memory_increase_mib',0)<=0:
        raise RuntimeError('Actual CUDA backend/full-layer/VRAM preflight proof is required')
    binary=preflight/'llama-runtime/llama-server'
    if pins['runtime'].get('prebuilt'):
        prebuilt=mounted('free-agent-prebuilt-runtime/runtime').parent
        cached=verify_cache(prebuilt,pins)
        if proof.get('prebuilt_cache',{}).get('receipt_sha256')!=digest(prebuilt/'receipt.json') or proof.get('runtime_tree')!=cached['runtime_tree']:
            raise RuntimeError('Actual preflight is not bound to the approved full prebuilt tree')
        verify_runtime_tree(preflight/'llama-runtime',cached['runtime_tree'])
        archive=preflight/'runtime-source.tar'
        if digest(archive)!=cached['runtime_source_sha256'] or proof.get('source_commit')!=pins['runtime']['commit']:
            raise RuntimeError('Actual preflight source archive differs from prebuilt policy')
        return binary,{'server_sha256':cached['runtime_build']['server_sha256'],'runtime_tree':cached['runtime_tree'],
            'preflight_receipt_sha256':digest(preflight/'receipt.json'),'cache_receipt_sha256':digest(prebuilt/'receipt.json'),
            'runtime_source_sha256':cached['runtime_source_sha256'],'runtime_commit':cached['source_commit'],
            'source_commit_verification':'prebuilt verified assets + git-archive PAX comment','actual_preflight_passed':True}
    expected=proof.get('runtime_build',{}).get('server_sha256')
    cached=json.loads((cache/'receipt.json').read_text())
    if not expected:
        expected=cached.get('runtime_build',{}).get('server_sha256')
    if not binary.is_file() or not expected or digest(binary)!=expected:
        raise RuntimeError('Preflight runtime binary is missing or its hash differs')
    archive=cache/'llama-source.tar'
    if not archive.is_file() or digest(archive)!=cached.get('runtime_source_sha256'):
        raise RuntimeError('Runtime source archive identity is not established')
    with tarfile.open(archive) as bundle:
        archived_commit=bundle.pax_headers.get('comment')
    if archived_commit!=pins['runtime']['commit']:
        raise RuntimeError('Runtime source commit does not match the approved policy')
    return binary,{'server_sha256':expected,'preflight_receipt_sha256':digest(preflight/'receipt.json'),
        'cache_receipt_sha256':digest(cache/'receipt.json'),'runtime_source_sha256':digest(archive),
        'runtime_commit':archived_commit,'source_commit_verification':'git-archive global PAX comment',
        'actual_preflight_passed':True}


def verified_model(cache,pin):
    root=Path(cache)/'gguf'/pin['family']
    files=[]
    for item in pin['files']:
        path=root/item['filename']
        if Path(item['filename']).name!=item['filename'] or not path.is_file() or path.stat().st_size!=item['bytes'] or digest(path)!=item['sha256_from_lfs_metadata']:
            raise RuntimeError('Pinned GGUF/projector bytes or SHA256 differ')
        files.append({'name':item['filename'],'bytes':item['bytes'],'sha256':item['sha256_from_lfs_metadata']})
    return root,{'family':pin['family'],'repository':pin['quantized_repository'],'revision':pin['quantized_revision'],'files':files}


def close_interrupted(out,cases,manifest_sha):
    """Preserve original bytes, recover terminal children, retain every other slot."""
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    selection=out/'selected-manifest.json'
    if not selection.is_file():
        evaluation.write_json(selection,{'schema':'planproof-owned-agent-six-v1','cases':cases,
            'input_manifest_sha256':manifest_sha,'qualified':False,'recovered_after_supervisor_stop':True})
    elif json.loads(selection.read_text())['cases']!=cases:
        raise ValueError('Interrupted evaluator selected another comparison set')
    path=out/'predictions.jsonl'
    closure=out/'predictions-closed.json'
    if closure.is_file():
        closed=json.loads(closure.read_text())
        if not path.is_file() or digest(path)!=closed['predictions_sha256'] or digest(selection)!=closed['selection_sha256']:
            raise ValueError('Previously closed predictions changed')
        return closed
    original_sha=None
    rows={}
    admitted={case['id']:case for case in cases}
    malformed=0
    if path.is_file():
        original_sha=digest(path)
        backup=out/'interrupted-predictions.original.jsonl'
        if backup.exists():
            raise ValueError('Refusing to overwrite an interruption backup')
        shutil.copy2(path,backup)
        for line in path.read_text(encoding='utf-8',errors='replace').splitlines():
            try:
                row=json.loads(line)
            except ValueError:
                malformed+=1
                continue
            if not isinstance(row,dict):
                raise ValueError('Unexpected non-object prediction in interrupted stream')
            identifier=row.get('id')
            if identifier not in admitted or identifier in rows or row.get('source_sha256')!=admitted[identifier]['source_sha256']:
                raise ValueError('Unexpected/duplicate source-bound prediction in interrupted stream')
            rows[identifier]=row
    for case in cases:
        if case['id'] in rows:
            continue
        child=out/'attempts'/(case['id']+'.json')
        if child.is_file():
            row=json.loads(child.read_text())
            if row.get('id')!=case['id'] or row.get('source_sha256')!=case['source_sha256']:
                raise ValueError('Interrupted child result has another source identity')
            rows[case['id']]={**row,'recovered_from_terminal_child':True}
        else:
            rows[case['id']]={'id':case['id'],'source_sha256':case['source_sha256'],
                'status':'not_run_supervisor_budget','hosted_calls':0,
                'error_type':'EvaluatorStoppedBeforeTerminalPrediction'}
    with path.open('w',encoding='utf-8') as stream:
        for case in cases:
            stream.write(json.dumps(rows[case['id']],ensure_ascii=False,allow_nan=False)+'\n')
        stream.flush()
        os.fsync(stream.fileno())
    closed=evaluation.close_predictions(out,cases,manifest_sha)
    dump(out/'supervisor-recovery.json',{'original_predictions_sha256':original_sha,'malformed_lines_preserved':malformed,
        'recovered_prediction_sha256':closed['predictions_sha256'],'oracle_opened':False,'qualified':False})
    return closed


def comparison_state(model_rows):
    return len(model_rows)==2 and all(row.get('status')=='completed' and row.get('evaluation_status')=='completed' and row.get('actual_case_attempts')==6
                                     and row.get('closed_case_count')==6 for row in model_rows)


def run(out):
    remote_guard()
    out=Path(out).resolve()
    out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    deadline=started+WALL_CAP
    receipt={'stage':'owned_full_agent_baselines','started_utc':evaluation.utc(),'status':'running',
        'qualified':False,'paid_spend_eur':0,'training_performed':False,'final_sources_opened':False,
        'allocated_devices_charged':2,'soft_wall_cap_seconds':WALL_CAP,'models':[],'steps':{},
        'protocol':{'families':list(FAMILIES),'context_tokens':16384,'max_output_tokens':1024,
                    'variant':'v2-nonthinking-hardware-adaptation','conductor_enable_thinking':False,
                    'interactive_seconds':120,'limit_per_family':6,'split':evaluation.SPLIT,
                    'gpu_layers_requested':99,'automatic_cpu_fit_allowed':False,'cuda_rebuild_allowed':False}}
    stop=threading.Event()
    samples=[]
    def sample():
        while not stop.is_set():
            try:
                samples.append({'seconds':round(time.monotonic()-started,3),'gpus':gpu_snapshot()})
            except Exception as exc:
                samples.append({'seconds':round(time.monotonic()-started,3),'error_type':type(exc).__name__})
            stop.wait(2)
    monitor=threading.Thread(target=sample,daemon=True)
    def expired(*unused):
        raise TimeoutError('Free GPU comparison wall cap reached')
    previous=signal.signal(signal.SIGALRM,expired)
    signal.alarm(WALL_CAP)
    process=log=None
    cases=[]
    try:
        hardware=gpu_snapshot()
        if len(hardware)!=2 or any(not re.search(r'\bT4\b',row) for row in hardware):
            raise RuntimeError('The approved two-T4 hardware allocation was not observed')
        receipt['hardware']=hardware
        monitor.start()
        pins_path=POLICY/'runtime-pins.json'
        pins=json.loads(pins_path.read_text())
        receipt['runtime_pins_sha256']=digest(pins_path)
        cache=mounted('free-agent-results/gguf').parent
        data=mounted('free-agent-results/owned-data')
        preflight=mounted('free-agent-gpu-preflight/llama-runtime/llama-server').parents[1]
        binary,runtime=verified_runtime(preflight,cache,pins)
        # /kaggle/input can be noexec: copy only the hash-verified runtime binary.
        executable=out/'llama-runtime/llama-server'
        if runtime.get('runtime_tree'):
            executable=copy_runtime_tree(binary.parent,executable.parent,runtime['runtime_tree'])
        else:
            executable.parent.mkdir()
            shutil.copy2(binary,executable)
            executable.chmod(0o755)
        if digest(executable)!=runtime['server_sha256']:
            raise RuntimeError('Runtime copy hash mismatch')
        receipt['runtime']=runtime
        manifest_path=data/'manifest.json'
        manifest=json.loads(manifest_path.read_text())
        cases=evaluation.select_cases(evaluation.input_rows(data,manifest)[0])
        manifest_sha=digest(manifest_path)
        receipt['input_manifest_sha256']=manifest_sha
        receipt['case_ids']=[case['id'] for case in cases]
        receipt['source_groups']=sorted({case['group_id'] for case in cases})
        receipt['limitations']='Owned synthetic test family only; zero real-drawing qualification or V6 provider parity claim'
        dump(out/'receipt.json',receipt)
        signal.alarm(max(1,int(min(SETUP_CAP,remaining(deadline,SETUP_CAP)))))
        try:
            python=python311(out)
            receipt['steps']['ensurepip']=command([python,'-m','ensurepip'],out/'ensurepip.log',timeout=remaining(deadline,90))
            receipt['steps']['dependencies']=command([python,'-m','pip','install','-r','backend/requirements-scene.txt','-e','feedback'],
                out/'dependencies.log',timeout=remaining(deadline,SETUP_CAP))
            receipt['font']=prepare_font(out)
            receipt['steps']['dependency_freeze']=command([python,'-m','pip','freeze'],out/'inference-dependencies.txt',timeout=remaining(deadline,30))
        finally:
            signal.alarm(max(1,int(deadline-time.monotonic())))
        for family in FAMILIES:
            row={'family':family,'started_utc':evaluation.utc(),'status':'running','actual_case_attempts':0,'closed_case_count':0}
            receipt['models'].append(row)
            family_out=out/family
            family_out.mkdir()
            evaluation_out=family_out/'evaluation'
            process=log=None
            try:
                remaining(deadline,130)
                row['phase']='verify_model'
                pin=next(item for item in pins['models'] if item['family']==family)
                model_root,model_proof=verified_model(cache,pin)
                row['model']=model_proof
                row['phase']='load_server'
                process,log,row['server']=start_server(executable,model_root,family,family_out,context=16384)
                row['phase']='verify_gpu_offload'
                row['offload']=offload_summary((family_out/(family+'-server.log')).read_text(errors='replace'))
                if '--fit' not in row['server']['arguments'] or row['server']['arguments'][row['server']['arguments'].index('--fit')+1]!='off':
                    raise RuntimeError('Explicit automatic-fit disabling was not confirmed')
                row['gpu_after_load']=gpu_snapshot()
                driver=family_out/'driver-receipt.json'
                dump(driver,{'runtime':runtime,'model':model_proof,'server':row['server'],'offload':row['offload'],
                    'hardware':hardware,'context_tokens':16384,'max_output_tokens':1024,'qualified':False,
                    'protocol_variant':'v2-nonthinking-hardware-adaptation','conductor_enable_thinking':False})
                env={**os.environ,'PYTHONPATH':os.pathsep.join((str(ROOT),str(ROOT/'backend'),str(ROOT/'feedback/src'))),
                    'PLANPROOF_AGENT_PROFILE':'open-agent','PLANPROOF_SCENE_OFFLINE':'true',
                    'PLANPROOF_OPEN_BASE_URL':'http://127.0.0.1:8080/v1','PLANPROOF_OPEN_MODEL':family,
                    'PLANPROOF_OPEN_MODEL_FAMILY':family,'PLANPROOF_OPEN_MAX_TOKENS':'1024',
                    'PLANPROOF_OPEN_ENABLE_THINKING':'false',
                    'PLANPROOF_OPEN_DRIVER_RECEIPT':str(driver),'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2',
                    'MKL_NUM_THREADS':'2','CUDA_VISIBLE_DEVICES':''}
                row['phase']='evaluate'
                row['evaluator']=command([python,'tools/free_agent_evaluate.py','--data-root',data,'--manifest','manifest.json',
                    '--out',evaluation_out,'--limit','6','--split',evaluation.SPLIT,'--serveralias',family],
                    family_out/'evaluation.log',timeout=remaining(deadline,EVALUATOR_CAP),env=env)
                row['status']='completed'
            except Exception as exc:
                row.update(status='failed',error_type=type(exc).__name__,reason_code=row.get('phase','budget')+'_failed')
            finally:
                if process is not None:
                    try:
                        stop_server(process,log)
                    except Exception as exc:
                        row['server_cleanup_error_type']=type(exc).__name__
                    if process.poll() is not None:
                        if log is not None and not log.closed:
                            log.close()
                        process=log=None
                try:
                    close_interrupted(evaluation_out,cases,manifest_sha)
                    predictions=[json.loads(line) for line in (evaluation_out/'predictions.jsonl').read_text().splitlines()]
                    row['closed_case_count']=len(predictions)
                    row['actual_case_attempts']=sum(item.get('status') in ('completed','failed','timeout') for item in predictions)
                    result=evaluation_out/'evaluation-receipt.json'
                    if result.is_file():
                        evaluated=json.loads(result.read_text())
                        row['evaluation_status']=evaluated.get('status')
                        row['synthetic_reference_matches']=evaluated.get('synthetic_reference_matches')
                        row['evaluation_receipt_sha256']=digest(result)
                except Exception as exc:
                    row['prediction_recovery_error_type']=type(exc).__name__
                row['finished_utc']=evaluation.utc()
                dump(family_out/'receipt.json',row)
                dump(out/'receipt.json',receipt)
            if process is not None:
                raise RuntimeError('Previous model server remains active; refusing to start another family')
        receipt['comparison_complete']=comparison_state(receipt['models'])
        receipt['status']='completed' if receipt['comparison_complete'] else 'incomplete_comparison'
    except Exception as exc:
        receipt.update(status='failed',error_type=type(exc).__name__,comparison_complete=False)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM,previous)
        stop.set()
        if monitor.is_alive():
            monitor.join(timeout=4)
        if process is not None:
            try:
                stop_server(process,log)
            except Exception as exc:
                receipt['cleanup_error_type']=type(exc).__name__
        for family in FAMILIES:
            if not any(row['family']==family for row in receipt['models']):
                receipt['models'].append({'family':family,'status':'not_run_prerequisite_or_budget',
                    'actual_case_attempts':0,'closed_case_count':0})
        receipt.update(finished_utc=evaluation.utc(),elapsed_wall_seconds=time.monotonic()-started)
        receipt['conservative_device_seconds']=receipt['elapsed_wall_seconds']*2
        receipt['within_1_5_device_hour_cap']=receipt['conservative_device_seconds']<=5400
        dump(out/'gpu-memory-samples.json',samples)
        dump(out/'receipt.json',receipt)
        print(json.dumps({key:receipt[key] for key in ('stage','status','conservative_device_seconds')}),flush=True)
    return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    result=run(parser.parse_args().out)
    if result['status']!='completed':
        raise SystemExit(1)
