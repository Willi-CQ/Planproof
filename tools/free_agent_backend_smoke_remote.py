"""One consumed owned text-case regression; remote inference, never qualification."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import signal
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools import free_agent_evaluate as evaluation  # noqa: E402
from tools.free_agent_baseline_remote import close_interrupted,remaining,verified_model,verified_runtime  # noqa: E402
from tools.free_agent_gpu import gpu_snapshot,mounted,start_server,stop_server  # noqa: E402
from tools.free_agent_prebuilt import copy_runtime_tree  # noqa: E402
from tools.free_agent_remote import ROOT,POLICY,command,digest,dump,prepare_font,python311,remote_guard  # noqa: E402

FAMILY='Qwen3.5-9B'
CASE_ID='owned-family-09-cross-v0015-en-q5'
SOURCE_SHA256='18ef83f1012e48a7113516c7292189456c1bfdb1d6848d66a0b22928ecd37940'
MANIFEST_SHA256='dec0a911f1a220f58943c503716d15e55ac9654ae55b6100875a114e5658d914'
WALL_CAP=510
WORKER_CAP=390
WARMUP_SECONDS=110
NEUTRAL_WARMUP_TEXT='Emit a short acknowledgment. '+('neutral '*512).strip()


def language_warmup(out):
    """Initialize language kernels with neutral text, never a scene or answer."""
    import httpx
    from open_model_transport import settings,strict_json
    endpoint,model=settings()
    if model!=FAMILY:
        raise ValueError('Warmup model alias differs from the one admitted family')
    body={'model':model,'messages':[{'role':'user','content':NEUTRAL_WARMUP_TEXT}],
          'stream':False,'max_tokens':2,'temperature':0,
          'chat_template_kwargs':{'enable_thinking':False}}
    started=time.monotonic()
    receipt={'schema':'planproof-neutral-language-warmup-v1','status':'failed',
             'scene_input_used':False,'accuracy_gate':False,'retries':0,
             'max_output_tokens':2,'timeout_seconds':WARMUP_SECONDS,'temperature':0,
             'enable_thinking':False,'neutral_word_repetitions':512}
    try:
        with httpx.Client(trust_env=False,follow_redirects=False,timeout=httpx.Timeout(WARMUP_SECONDS,connect=5)) as client:
            with client.stream('POST',endpoint+'/chat/completions',json=body) as response:
                if response.status_code!=200:
                    raise RuntimeError('Neutral warmup HTTP admission failed')
                chunks=[]
                size=0
                for chunk in response.iter_bytes():
                    size+=len(chunk)
                    if size>2*1024**2:
                        raise ValueError('Neutral warmup reply exceeded its bound')
                    chunks.append(chunk)
        payload=strict_json(b''.join(chunks))
        if not isinstance(payload,dict) or not payload.get('choices'):
            raise ValueError('Neutral warmup returned invalid completion metadata')
        receipt.update(status='completed',usage={key:value for key,value in (payload.get('usage') or {}).items()
            if key in ('prompt_tokens','completion_tokens','total_tokens') and type(value) is int and 0<=value<=10**9},
            finish_reason=str(payload['choices'][0].get('finish_reason',''))[:80])
    except BaseException as exc:
        receipt['error_type']=type(exc).__name__
        raise
    finally:
        receipt['seconds']=time.monotonic()-started
        dump(Path(out)/'language-warmup.json',receipt)
    return receipt


def require_time(deadline,seconds,stage):
    if deadline-time.monotonic()<seconds+5:
        raise TimeoutError('Global regression budget cannot preserve the full '+stage+' allowance')


def select_one(rows):
    selected=[row for row in rows if row['id']==CASE_ID]
    if len(selected)!=1:
        raise ValueError('Exactly the one predeclared consumed case must be present')
    case=selected[0]
    if (case['source_sha256']!=SOURCE_SHA256 or case['kind']!='read_text' or case['unit']!='text'
            or case['language']!='en' or case['split']!=evaluation.SPLIT
            or case['group_id']!='owned-family-09-cross' or case['scene_family']!='cross'):
        raise ValueError('The consumed regression case source/task binding changed')
    return dict(case)


def load_case(data):
    data=Path(data)
    path=data/'manifest.json'
    if digest(path)!=MANIFEST_SHA256:
        raise ValueError('Regression requires the exact previously consumed owned packet')
    manifest=json.loads(path.read_text())
    rows,projection=evaluation.input_rows(data,manifest)
    case=select_one(rows)
    if digest(evaluation.source_path(data,case['source_path']))!=case['source_sha256']:
        raise ValueError('Consumed PNG content hash changed')
    return case,manifest,projection


def selection(out,case,projection):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    path=out/'selected-manifest.json'
    value={'schema':'planproof-consumed-text-regression-selection-v1','cases':[case],
           'input_manifest_sha256':MANIFEST_SHA256,'input_projection_sha256':digest(projection),
           'selection_policy':'One fixed previously consumed case ID; never expected values',
           'consumed_engineering_case':True,'fresh_accuracy_claim':False,'qualified':False}
    if path.exists():
        if json.loads(path.read_text())!=value:
            raise ValueError('Regression selection changed across worker handoff')
    else:
        dump(path,value)
    return path


def write_prediction(out,prediction):
    with (Path(out)/'predictions.jsonl').open('x',encoding='utf-8') as stream:
        stream.write(json.dumps(prediction,ensure_ascii=False,allow_nan=False)+'\n')
        stream.flush()
        os.fsync(stream.fileno())


def worker(data,out,worker_seconds=WORKER_CAP):
    remote_guard()
    evaluation.imports()
    case,manifest,projection=load_case(data)
    out=Path(out)
    chosen=selection(out,case,projection)
    if (out/'predictions.jsonl').exists() or (out/'worker-receipt.json').exists():
        raise ValueError('Regression cannot overwrite a previous attempt')
    os.environ.update(PLANPROOF_AGENT_PROFILE='open-agent',PLANPROOF_SCENE_OFFLINE='true',
        PLANPROOF_OPEN_MODEL=FAMILY,PLANPROOF_OPEN_MAX_TOKENS='1024',PLANPROOF_OPEN_ENABLE_THINKING='false')
    if not 1<=worker_seconds<=WORKER_CAP:
        raise ValueError('Invalid remaining shared regression budget')
    worker_started=time.monotonic()
    deadline=worker_started+worker_seconds
    previous_signal=signal.signal(signal.SIGALRM,evaluation.cancelled)
    previous_alarm=signal.alarm(max(1,int(worker_seconds)))
    receipt={'schema':'planproof-consumed-backend-text-regression-v1','status':'running',
             'started_utc':evaluation.utc(),'case_id':CASE_ID,'consumed_engineering_case':True,
             'fresh_accuracy_claim':False,'qualified':False,'training_performed':False,
             'oracle_opened':False,'case_attempts':0,'source_manifest_sha256':MANIFEST_SHA256,
             'source_hashes':{name:digest(ROOT/'backend'/name) for name in
                ('question_agent.py','open_model_transport.py','agent_pipeline.py')},
             'policy':{'host_seconds':120,'provider_attempt_seconds':35,'case_process_seconds':150,
                       'max_output_tokens':1024,'context_tokens':16384,'conductor_enable_thinking':False,
                       'separate_wire_total_seconds':110,'separate_wire_attempt_seconds':75,
                       'neutral_language_warmup_seconds':110,'remaining_shared_worker_seconds':worker_seconds}}
    try:
        require_time(deadline,WARMUP_SECONDS,'neutral language warmup')
        receipt['language_warmup']=language_warmup(out)
        require_time(deadline,evaluation.SMOKE_TOTAL_SECONDS,'native wire gate')
        smoke=evaluation.mixed_image_tool_smoke(FAMILY,out)
        receipt['wire_gate_status']=smoke['status']
        if smoke['status']=='passed':
            require_time(deadline,evaluation.CASE_TIMEOUT,'case process')
            receipt['case_attempts']=1
            prediction=evaluation.run_attempt(case,SimpleNamespace(data_root=data,serveralias=FAMILY),chosen,out)
        else:
            prediction={'id':CASE_ID,'source_sha256':SOURCE_SHA256,'status':'not_run_smoke_failed','hosted_calls':0}
        write_prediction(out,prediction)
        receipt['prediction_closure']=evaluation.close_predictions(out,[case],MANIFEST_SHA256)
        if smoke['status']=='passed':
            # Only now may the expected synthetic text be opened. No key enters
            # app.register_image -> AgentRequest -> full DrawingAgent execution.
            score=evaluation.score_closed(data,manifest,out,[case])
            receipt['oracle_opened']=True
            dump(out/'strict-text-diagnostic.json',score)
            result=prediction.get('result') or {}
            answer=result.get('answer') or {}
            receipt.update(original_answer_type=type(answer.get('answer')).__name__,
                answer_status=answer.get('status'),stop_reason=result.get('stop_reason'),
                hosted_calls=result.get('hosted_calls',prediction.get('hosted_calls')),
                strict_text_value_agreement=score['reference_matches']==1,
                case_seconds=prediction.get('seconds'),
                status='passed' if score['reference_matches']==1 else 'diagnostic_failed')
        else:
            receipt['status']='adapter_gate_failed'
    except BaseException as exc:
        receipt.update(status='failed',error_type=type(exc).__name__)
        if (receipt['case_attempts']==1 and not (out/'predictions.jsonl').exists()
                and not (out/'attempts'/(CASE_ID+'.json')).exists()):
            write_prediction(out,{'id':CASE_ID,'source_sha256':SOURCE_SHA256,'status':'failed',
                                 'error_type':type(exc).__name__,'hosted_calls':0})
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM,previous_signal)
        if previous_alarm:
            signal.alarm(max(1,int(previous_alarm-(time.monotonic()-worker_started))))
        receipt['prediction_closure']=close_interrupted(out,[case],MANIFEST_SHA256)
        receipt['finished_utc']=evaluation.utc()
        dump(out/'worker-receipt.json',receipt)
    return receipt


def run(out):
    remote_guard()
    out=Path(out).resolve()
    if Path('/kaggle/working') not in out.parents:
        raise ValueError('Regression outputs must stay in private Kaggle working storage')
    out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    deadline=started+WALL_CAP
    receipt={'schema':'planproof-consumed-backend-regression-driver-v1','status':'running',
             'started_utc':evaluation.utc(),'case_id':CASE_ID,'family':FAMILY,
             'consumed_engineering_case':True,'fresh_accuracy_claim':False,'qualified':False,
             'training_performed':False,'paid_spend_eur':0,'soft_wall_seconds':WALL_CAP,
             'hard_job_seconds_required':600,'allocated_devices_charged':2,'steps':{}}
    stop=threading.Event()
    samples=[]
    def sample():
        while not stop.is_set():
            try:
                samples.append({'seconds':time.monotonic()-started,'gpus':gpu_snapshot()})
            except Exception as exc:
                samples.append({'seconds':time.monotonic()-started,'error_type':type(exc).__name__})
            stop.wait(2)
    monitor=threading.Thread(target=sample,daemon=True)
    def expired(*unused):
        raise TimeoutError('Consumed backend regression reached its510second soft cap')
    previous=signal.signal(signal.SIGALRM,expired)
    signal.alarm(WALL_CAP)
    process=log=None
    case=None
    evaluation_out=out/'evaluation'
    scratch=tempfile.TemporaryDirectory(prefix='planproof-backend-smoke-')
    try:
        hardware=gpu_snapshot()
        if len(hardware)!=2 or any(not re.search(r'\bT4\b',row) for row in hardware):
            raise RuntimeError('The approved two-T4 allocation is required')
        receipt['hardware']=hardware
        monitor.start()
        pins=json.loads((POLICY/'runtime-pins.json').read_text())
        receipt['runtime_pins_sha256']=digest(POLICY/'runtime-pins.json')
        cache=mounted('free-agent-results/gguf').parent
        data=mounted('free-agent-results/owned-data')
        preflight=mounted('free-agent-gpu-preflight/llama-runtime/llama-server').parents[1]
        case,_,projection=load_case(data)
        selection(evaluation_out,case,projection)
        binary,runtime=verified_runtime(preflight,cache,pins)
        if not runtime.get('runtime_tree'):
            raise RuntimeError('This regression requires the approved complete prebuilt runtime')
        executable=copy_runtime_tree(binary.parent,Path(scratch.name)/'runtime',runtime['runtime_tree'])
        model_root,model=verified_model(cache,next(item for item in pins['models'] if item['family']==FAMILY))
        receipt.update(runtime=runtime,model=model,input_manifest_sha256=MANIFEST_SHA256)
        python=python311(out)
        receipt['steps']['ensurepip']=command([python,'-m','ensurepip'],out/'ensurepip.log',timeout=remaining(deadline,60))
        receipt['steps']['dependencies']=command([python,'-m','pip','install','-r','backend/requirements-scene.txt','-e','feedback'],
            out/'dependencies.log',timeout=remaining(deadline,180))
        receipt['font']=prepare_font(out)
        receipt['steps']['dependency_freeze']=command([python,'-m','pip','freeze'],out/'inference-dependencies.txt',timeout=remaining(deadline,30))
        process,log,receipt['server']=start_server(executable,model_root,FAMILY,out,context=16384)
        driver=out/'driver-receipt.json'
        dump(driver,receipt)
        worker_seconds=remaining(deadline,WORKER_CAP)
        env={**os.environ,'PYTHONPATH':os.pathsep.join((str(ROOT),str(ROOT/'backend'),str(ROOT/'feedback/src'))),
             'PLANPROOF_AGENT_PROFILE':'open-agent','PLANPROOF_SCENE_OFFLINE':'true',
             'PLANPROOF_OPEN_BASE_URL':'http://127.0.0.1:8080/v1','PLANPROOF_OPEN_MODEL':FAMILY,
             'PLANPROOF_OPEN_MODEL_FAMILY':FAMILY,'PLANPROOF_OPEN_MAX_TOKENS':'1024',
             'PLANPROOF_OPEN_ENABLE_THINKING':'false','PLANPROOF_OPEN_DRIVER_RECEIPT':str(driver),
             'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}
        receipt['steps']['worker']=command([python,ROOT/'tools/free_agent_backend_smoke_remote.py','--worker',
            '--data-root',data,'--out',evaluation_out,'--worker-seconds',str(worker_seconds)],
            out/'worker.log',env=env,timeout=worker_seconds)
        result=json.loads((evaluation_out/'worker-receipt.json').read_text())
        receipt.update(status=result['status'],worker_receipt_sha256=digest(evaluation_out/'worker-receipt.json'))
    except BaseException as exc:
        receipt.update(status='failed',error_type=type(exc).__name__)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM,previous)
        if process is not None:
            try:
                stop_server(process,log)
            except Exception as exc:
                receipt['cleanup_error_type']=type(exc).__name__
        stop.set()
        if monitor.is_alive():
            monitor.join(timeout=4)
        if case is not None:
            try:
                receipt['prediction_closure']=close_interrupted(evaluation_out,[case],MANIFEST_SHA256)
            except Exception as exc:
                receipt['prediction_recovery_error_type']=type(exc).__name__
        worker_receipt=evaluation_out/'worker-receipt.json'
        if worker_receipt.is_file():
            recorded=json.loads(worker_receipt.read_text())
            receipt.update(worker_status=recorded.get('status'),case_attempts=recorded.get('case_attempts'),
                           worker_receipt_sha256=digest(worker_receipt),
                           strict_text_value_agreement=recorded.get('strict_text_value_agreement'))
        # Runtime execution copies stay outside published outputs; retain only
        # their already recorded hashes, logs and source-bound result receipts.
        try:
            scratch.cleanup()
        except OSError as exc:
            receipt['runtime_scratch_cleanup_error_type']=type(exc).__name__
        receipt.update(finished_utc=evaluation.utc(),elapsed_wall_seconds=time.monotonic()-started)
        receipt['conservative_device_seconds']=receipt['elapsed_wall_seconds']*2
        receipt['within_1200_device_second_cap']=receipt['conservative_device_seconds']<=1200
        dump(out/'gpu-memory-samples.json',samples)
        dump(out/'receipt.json',receipt)
        print(json.dumps({key:receipt[key] for key in ('status','case_id','conservative_device_seconds')}),flush=True)
    return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--data-root',type=Path)
    parser.add_argument('--worker-seconds',type=float,default=WORKER_CAP)
    args=parser.parse_args()
    if args.worker:
        if not args.data_root:
            parser.error('--data-root is required for the internal worker')
        signal.signal(signal.SIGTERM,evaluation.cancelled)
        result=worker(args.data_root,args.out,args.worker_seconds)
    else:
        result=run(args.out)
    if result['status']!='passed':
        raise SystemExit(1)
