"""Audit frozen draft against all known prior public manifests, without keys."""
import argparse
import json
from pathlib import Path

from prepare_scene_pack import group


def used_groups(directories):
    used=set()
    for directory in directories:
        for pattern in ('inputs.json','manifest.json','cohort-inputs.json'):
            for path in directory.glob('**/'+pattern):
                try:
                    data=json.loads(path.read_text(encoding='utf-8-sig'))
                    cases=data if isinstance(data,list) else data.get('cases',[])
                    for case in cases:
                        source=case.get('path') or case.get('archive_member') or case.get('input_path','')
                        source=source.replace('\\','/').removeprefix('junction-dataset/').removeprefix('inputs/')
                        if source.startswith(('data/cubicasa5k/','data/swiss_dwellings/')):
                            used.add(group(source))
                except (OSError,ValueError,AttributeError):
                    continue
    return used


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pack',type=Path,required=True)
    p.add_argument('--exclude',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    groups=used_groups(args.exclude)
    manifest=json.loads((args.pack/'manifest.json').read_text())
    overlap=sorted({c['group_id'] for c in manifest['cases']}&groups)
    result={'prior_groups':len(groups),'overlap_groups':overlap,'passed':not overlap,'keys_opened':False}
    args.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
