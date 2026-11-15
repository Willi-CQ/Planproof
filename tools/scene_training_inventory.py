"""Export source identities only; never includes annotation geometry or answers."""
import json
from pathlib import Path

root=Path('/srv/planproof-data')
output=root/'scene-v1-20261115/training-inventory.jsonl'
sources=[root/'scene-v1-20261115/data/manifest.jsonl',root/'processed/cubicasa-clean-manifest.jsonl']
rows=[]
for source in sources:
    for line in source.read_text().splitlines():
        record=json.loads(line)
        group=record['group_id'].removeprefix('cubicasa5k:').removeprefix('cubicasa5k/')
        rows.append({'group_id':group,'split':record.get('split',record['publisher_split']),
                     'publisher_split':record['publisher_split'],'decoded_sha256':record.get('decoded_sha256',record.get('image_sha256')),
                     'image_sha256':record['image_sha256'],'inventory_origin':str(source.relative_to(root))})
output.write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows))
print(json.dumps({'rows':len(rows),'output':str(output)}))
