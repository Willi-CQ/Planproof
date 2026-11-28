"""Check only public source identities against every known training inventory."""
import argparse
import json
from pathlib import Path

from scene_protocol import digest, source_group, training_identities


def audit(pack, inventory):
    manifest=json.loads((pack/'manifest.json').read_text())
    rows=[json.loads(line) for line in inventory.read_text().splitlines()]
    hashes,groups=training_identities(rows)
    group_overlap=sorted({source_group(c['group_id']) for c in manifest['cases']}&groups)
    hash_overlap=sorted({c.get('decoded_sha256') for c in manifest['cases']}&hashes)
    return {'manifest_sha256':digest(pack/'manifest.json'),'training_inventory_sha256':digest(inventory),
            'known_training_groups':len(groups),'group_overlap':group_overlap,'decoded_hash_overlap':hash_overlap,
            'passed':not group_overlap and not hash_overlap,'keys_opened':False,
            'limits':'Known inventory exclusion only; not proof that all upstream pretraining data is known'}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pack',type=Path,required=True)
    p.add_argument('--inventory',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    result=audit(args.pack,args.inventory)
    args.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
