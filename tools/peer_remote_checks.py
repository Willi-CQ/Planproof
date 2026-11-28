"""Run the committed PlanProof checks on a private Kaggle CPU worker only."""
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time
import zipfile


def main():
    if not Path('/kaggle/working').is_dir() or not Path('/kaggle/input').is_dir():
        raise RuntimeError('Remote Kaggle execution required; no laptop testing fallback')
    root=Path('/kaggle/working')
    report={'schema':'planproof-remote-source-checks-v1','revision':'2555676','hosted_model_calls':0,
            'platform':platform.platform(),'gpu_requested':False,'steps':[]}
    archives=list(Path('/kaggle/input').rglob('source-code-2555676.zip'))
    if archives:
        archive=archives[0]
        report['source_zip_sha256']=hashlib.sha256(archive.read_bytes()).hexdigest()
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                path=Path(name)
                if path.is_absolute() or '..' in path.parts or path.name=='.env' or any(p in ('.brain','.git','.venv') for p in path.parts):
                    raise ValueError('Source archive contains an excluded path')
            z.extractall(root)
    else:
        candidates=[p.parent for p in Path('/kaggle/input').rglob('source/backend')]
        if not candidates:
            raise FileNotFoundError('Private committed source input not mounted')
        shutil.copytree(candidates[0],root/'source',dirs_exist_ok=True)
    source=root/'source'
    (source/'.artifacts').mkdir(exist_ok=True)
    harnesses=list(Path('/kaggle/input').rglob('remote-harness.zip'))
    expanded_harnesses=[p.parent for p in Path('/kaggle/input').rglob('peer_remote_checks.py') if p.parent.name=='remote-harness']
    if harnesses or expanded_harnesses:
        def harness_bytes(name):
            if expanded_harnesses:
                return (expanded_harnesses[0]/name).read_bytes()
            with zipfile.ZipFile(harnesses[0]) as archive:
                return archive.read(name)
        for name in ('peer_remote_checks.py','peer_remote_reproduce.py','peer_remote_native.py','peer_remote_report.py'):
            (source/'tools'/name).write_bytes(harness_bytes(name))
        test=source/'backend/test_count_evidence.py'
        report['test_before_sha256']=hashlib.sha256(test.read_bytes()).hexdigest()
        test.write_bytes(harness_bytes('test_count_evidence.py'))
        report['test_after_sha256']=hashlib.sha256(test.read_bytes()).hexdigest()
        report['test_portability_patch']='Concurrent specialist requests may arrive in either order; assert purpose independently of thread scheduling. Production source unchanged.'
        report['harness_source']='private source input, supports original ZIP or Kaggle-expanded directory'
    # Remove inherited inference credentials without recording their values.
    for name in list(os.environ):
        if any(word in name.upper() for word in ('GEMINI','NEMOTRON','NVIDIA_API','ANTHROPIC_API','OPENAI_API','PLANPROOF_')):
            os.environ.pop(name,None)
    commands=[
        ('install',[sys.executable,'-m','pip','install','-r','backend/requirements.txt','-e','feedback[test]']),
        ('lint',[sys.executable,'-m','ruff','check','tools/peer_remote_checks.py','tools/peer_remote_reproduce.py','tools/peer_remote_native.py','tools/peer_remote_report.py','backend/test_count_evidence.py']),
        ('tests',[sys.executable,'-m','pytest','backend','feedback/tests',
         'tools/test_agent_cohort.py','tools/test_mvp.py','tools/test_extend_case_review.py','tools/test_production_cohort.py',
         'tools/test_production_audit_report.py','tools/test_agent_lab.py','tools/test_agent_lab_report.py','tools/test_agent_policy_suite.py',
         'tools/test_compare_agent_trials.py','tools/test_audit_agent_evidence.py','tools/test_scene_protocol.py','tools/test_scene_training.py',
         'tools/test_run_scene_cohort.py','-q','--disable-warnings','--tb=short']),
        ('concurrency_repeats',[sys.executable,'-c',"import subprocess,sys; [subprocess.run([sys.executable,'-m','pytest','backend/test_count_evidence.py','-q','--disable-warnings','--tb=short'],check=True) for _ in range(8)]"]),
    ]
    for stage,command in commands:
        started=time.monotonic()
        with (root/(stage+'.log')).open('w') as stream:
            result=subprocess.run(command,cwd=source,stdout=stream,stderr=subprocess.STDOUT,timeout=900)
        item={'stage':stage,'returncode':result.returncode,'seconds':time.monotonic()-started}
        if stage=='tests':
            tail=(root/'tests.log').read_text(errors='replace')[-12000:]
            item['passed_counts']=re.findall(r'(\d+) passed',tail)
            print(tail[-2200:],flush=True)
        report['steps'].append(item)
        if result.returncode:
            break
    report['passed']=len(report['steps'])==4 and all(s['returncode']==0 for s in report['steps'])
    (root/'source-checks-receipt.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
