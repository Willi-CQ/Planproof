"""Pause only this isolated experiment; preserve checkpoints and production."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess


def pause():
    root=Path('/srv/planproof-data/scene-v1-20261115')
    stopped_supervisors=[]
    processes=subprocess.check_output(['ps','-eo','pid=,args='],text=True)
    for line in processes.splitlines():
        pid,_,command=line.strip().partition(' ')
        if command.strip() in ('sh '+str(root/'source/scene_finish.sh'),'/bin/sh '+str(root/'source/scene_finish.sh')):
            os.kill(int(pid),signal.SIGTERM)
            stopped_supervisors.append(int(pid))
    rows=subprocess.check_output(['docker','ps','--format','{{json .}}'],text=True)
    names=[r['Names'] for r in map(json.loads,rows.splitlines()) if r['Names'].startswith('planproof-scene-')]
    if names:
        subprocess.run(['docker','stop','-t','10',*names],check=True,capture_output=True)
    remaining=subprocess.check_output(['docker','ps','--format','{{json .}}'],text=True)
    active=[r['Names'] for r in map(json.loads,remaining.splitlines()) if r['Names'].startswith('planproof-scene-')]
    receipt={'status':'paused_by_user','observed_at':datetime.now(timezone.utc).isoformat(),
             'stopped_supervisors':stopped_supervisors,'stopped_containers':names,'remaining_scene_containers':active,
             'checkpoints_preserved':True,'production_touched':False}
    (root/'PAUSED.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt))


if __name__=='__main__':
    pause()
