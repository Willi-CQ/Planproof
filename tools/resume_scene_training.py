"""Resume an owned interrupted checkpoint within its ORIGINAL wall-clock budget.

spent_seconds must be an externally verified upper bound (process receipts / log
creation-to-stop time), not merely the last completed epoch's CSV time. The parent
enforces the remaining budget including worker startup, validation and saving.
"""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def remaining_seconds(total,spent,completed_epoch_seconds=0):
    if not all(math.isfinite(v) for v in (total,spent,completed_epoch_seconds)):
        raise ValueError('Training times must be finite')
    if not 0<total<=4500 or spent<0 or completed_epoch_seconds<0 or spent<completed_epoch_seconds:
        raise ValueError('Invalid total budget or unaccounted completed training time')
    return max(0,total-spent)


def worker(checkpoint,seconds):
    # Ultralytics resumes optimizer/EMA/scheduler state. Disable its relative time
    # scheduler: resetting args.time to remaining minutes can collapse resumed
    # epochs below start_epoch. This worker and its parent enforce the deadline.
    started=time.monotonic()
    from ultralytics import YOLO
    model=YOLO(str(checkpoint))
    def stop_for_save(trainer):
        if time.monotonic()-started>=max(0,seconds-30):
            trainer.stop=True
    model.add_callback('on_train_batch_end',stop_for_save)
    model.train(resume=True,time=0.0,device=0,workers=4,plots=False)


def resume(checkpoint,total,spent,output,completed_epoch_seconds=0):
    remaining=remaining_seconds(total,spent,completed_epoch_seconds)
    if output.exists():
        raise ValueError('Resume receipt already exists; never replay a segment')
    if not checkpoint.is_file():
        raise ValueError('Owned checkpoint is unavailable')
    if remaining<=0:
        raise ValueError('Original training budget is exhausted; retain the existing best checkpoint')
    output.parent.mkdir(parents=True,exist_ok=True)
    log=output.with_suffix('.log')
    if log.exists():
        raise ValueError('Resume log already exists; reconcile the previous segment')
    command=[sys.executable,__file__,'--worker','--checkpoint',str(checkpoint),'--remaining-seconds',str(remaining)]
    receipt={'checkpoint':str(checkpoint),'total_budget_seconds':total,'prior_wall_seconds_upper_bound':spent,
             'completed_epoch_seconds':completed_epoch_seconds,'remaining_seconds':remaining,
             'started_at':datetime.now(timezone.utc).isoformat(),'status':'admitted'}
    # An interrupted admission consumes its ENTIRE remaining bound unless an
    # explicit terminal receipt proves otherwise. This prevents resetting caps.
    receipt['cumulative_wall_seconds_upper_bound']=total
    with output.open('x') as admitted:
        admitted.write(json.dumps(receipt,indent=2))
    started=time.monotonic()
    process=None
    status='failed'
    code=None
    def interrupted(*_):
        raise KeyboardInterrupt
    previous_handler=signal.signal(signal.SIGTERM,interrupted)
    try:
        with log.open('x') as stream:
            process=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,start_new_session=os.name!='nt')
            try:
                code=process.wait(timeout=remaining)
                status='completed' if code==0 else 'failed'
            except subprocess.TimeoutExpired:
                status='wall_clock_limit'
            except KeyboardInterrupt:
                status='paused'
            finally:
                if process.poll() is None:
                    if os.name=='nt':
                        process.kill()
                    else:
                        os.killpg(process.pid,signal.SIGKILL)
                    process.wait()
    finally:
        signal.signal(signal.SIGTERM,previous_handler)
        elapsed=time.monotonic()-started
        receipt.update(status=status,exit_code=code,segment_wall_seconds=elapsed,
                       cumulative_wall_seconds_upper_bound=spent+elapsed,
                       finished_at=datetime.now(timezone.utc).isoformat())
        output.write_text(json.dumps(receipt,indent=2))
    return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--total-seconds',type=float)
    p.add_argument('--spent-seconds',type=float)
    p.add_argument('--completed-epoch-seconds',type=float,default=0)
    p.add_argument('--output',type=Path)
    p.add_argument('--worker',action='store_true')
    p.add_argument('--remaining-seconds',type=float)
    args=p.parse_args()
    if args.worker:
        if args.remaining_seconds is None or not 0<args.remaining_seconds<=4500:
            p.error('A bounded remaining duration is required')
        worker(args.checkpoint,args.remaining_seconds)
    else:
        if args.total_seconds is None or args.spent_seconds is None or args.output is None:
            p.error('Original total, verified prior wall time and immutable receipt path required')
        print(json.dumps(resume(args.checkpoint,args.total_seconds,args.spent_seconds,args.output,args.completed_epoch_seconds)))
