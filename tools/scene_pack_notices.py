"""Retain original source notices beside private evaluation copies."""
import argparse
import csv
import json
from pathlib import Path
import sys
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'feedback/src'))
from planproof_feedback.archive import RangeArchive


def fetch(inventory,output):
    members={r['Path'] for r in csv.DictReader(inventory.open(encoding='utf-8-sig'))}
    wanted=[m for m in members if m in {'junction-dataset/README.md','junction-dataset/data/cubicasa5k/LICENSE.md','junction-dataset/data/swiss_dwellings/LICENSE.md'}]
    output.mkdir(parents=True,exist_ok=True)
    with RangeArchive('https://fwjydgxpttajiqpfmqtj.supabase.co/storage/v1/object/public/stoa-junction-2026/junction-dataset.zip',budget=16*1024*1024) as remote:
        with zipfile.ZipFile(remote) as archive:
            for member in wanted:
                target=output/member.removeprefix('junction-dataset/').replace('/','-')
                target.write_bytes(archive.read(member))
    print(json.dumps({'notices_retained':len(wanted)}))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--inventory',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    fetch(args.inventory,args.output)
