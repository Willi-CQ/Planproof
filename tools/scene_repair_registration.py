"""Quarantine only this experiment's invalid viewport-normalized artifacts."""
import json
from pathlib import Path
import time

root=Path('/srv/planproof-data/scene-v1-20261115').resolve()
quarantine=root/'quarantine-viewport-registration'
quarantine.mkdir(exist_ok=False)
moved=[]
for name in ('data','runs','exports','prepare.log','finish.log'):
    target=(root/name).resolve()
    if root not in target.parents:
        raise ValueError('Target outside isolated experiment')
    if target.exists():
        target.rename(quarantine/name)
        moved.append(name)
receipt={'status':'invalidated before selection','observed_at_unix':time.time(),'reason':'SVG viewport scaling is incorrect; labels are F1_scaled pixel coordinates',
         'quarantined':moved,'budget_policy':'The invalid first fitted model consumes the optional fourth-fit allowance; run corrected s/m/l once each, no seed repeat',
         'incremental_hosted_spend_eur':0}
(root/'quarantine-registration-error.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt))
