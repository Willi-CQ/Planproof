"""Existing-server isolated candidate launcher; credentials stay in memory.

Reuse only allowed configuration from the running owner's container. Docker
arguments contain variable NAMES, never secret values. No env dump, private file
copy, production restart, public port, GPU allocation or new server occurs.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess


def launch(action):
    root=Path('/srv/planproof-data/scene-v1-20261115')
    prod=json.loads(subprocess.check_output(['docker','inspect','planproof-product-api-1']))[0]
    allowed={'GEMINI_API_KEY','GEMINI_MODEL','PLANPROOF_ENV_FILE','PLANPROOF_GEMINI_ENV_FILE','PLANPROOF_FEEDBACK_CONFIG'}
    configured={}
    for item in prod['Config']['Env']:
        name,_,value=item.partition('=')
        if name in allowed:
            configured[name]=value
    env={**os.environ,**configured}
    args=['docker','run','-d','--name','planproof-scene-'+action,'--cpus=6','--memory=20g','--volumes-from','planproof-product-api-1:ro',
          '-v',str(root)+':/experiment','-v',str(root/'candidate-source')+':/candidate:ro']
    for name in configured:
        args+=['--env',name]
    args+=['--env','PYTHONPATH=/candidate/backend:/candidate/feedback/src:/candidate/tools',
           '--env','PLANPROOF_SCENE_ROOT=/experiment/provider-probe-cache',
           '--env','PLANPROOF_SCENE_SPEND_LEDGER=/experiment/shared-spend.sqlite3',
           '--env','PLANPROOF_SCENE_PRICING_FILE=/experiment/gemini-pricing.json',
           '--entrypoint','sh','planproof-product:330076e','/candidate/tools/scene_candidate.sh',action]
    result=subprocess.run(args,env=env,check=True,capture_output=True,text=True)
    print(json.dumps({'container':result.stdout.strip(),'action':action,'credential_values_written_or_printed':False,'ports_published':False}))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['probe','evaluate'])
    launch(p.parse_args().action)
