"""Package only allowlisted source/assets and pinned research models, privately."""
# ruff: noqa: E402
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'backend'))
sys.path.insert(0,str(ROOT/'feedback/src'))
from scene_offline_runtime import prepare_models


def package(model_dir,notices,output,revision):
    if output.exists():
        raise ValueError('Refuse to overwrite a delivered package')
    entries={}
    for directory,pattern in [('backend','*.py'),('feedback/src','*.py'),('frontend/dist','*')]:
        for path in (ROOT/directory).rglob(pattern):
            if path.is_file() and '__pycache__' not in path.parts and not path.name.startswith('test_'):
                entries[path.relative_to(ROOT).as_posix()]=path.read_bytes()
    for name in ['backend/requirements.txt','backend/requirements-scene.txt','feedback/pyproject.toml','feedback/config.toml','tools/run_scene_local.py','docs/LOCAL_SCENE.md','docs/SCENE_V1.md','docs/LOCAL_MODEL_PROVENANCE.md']:
        entries[name]=(ROOT/name).read_bytes()
    # Only declared public-source/model notices, never evaluation drawings/keys.
    for path in notices.rglob('*'):
        if path.is_file() and path.suffix.lower() in ('.md','.txt','.json'):
            entries['notices/'+path.relative_to(notices).as_posix()]=path.read_bytes()
    with tempfile.TemporaryDirectory(prefix='planproof-local-',dir=output.parent) as staging:
        destination=Path(staging)/'models'
        prepare_models(model_dir,destination)
        for path in destination.iterdir():
            entries['models/'+path.name]=path.read_bytes()
    entries['START_LOCAL.ps1']=b"$ErrorActionPreference = 'Stop'\r\nSet-Location $PSScriptRoot\r\n& .venv\\Scripts\\python.exe tools\\run_scene_local.py --model-dir models --port 8008\r\n"
    entries['SETUP.txt']=b'Private non-commercial research capsule. Read docs/LOCAL_SCENE.md and notices/.\nRequires Python 3.12; install dependencies once (internet):\npython -m venv .venv\n.venv\\Scripts\\python.exe -m pip install -r backend\\requirements-scene.txt -e feedback\nThen run START_LOCAL.ps1 or:\n.venv\\Scripts\\python.exe tools\\run_scene_local.py --model-dir models --port 8008\nInference is local. Open http://127.0.0.1:8008. No API key required.\n'
    manifest={'revision':revision,'schema':'planproof-private-local-package-v1','qualified':False,
              'files':{name:{'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()} for name,data in sorted(entries.items())}}
    entries['PACKAGE.json']=json.dumps(manifest,indent=2).encode()
    with zipfile.ZipFile(output,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for name,data in sorted(entries.items()):
            archive.writestr(name,data)
    return {'path':str(output),'bytes':output.stat().st_size,'files':len(entries),'sha256':hashlib.sha256(output.read_bytes()).hexdigest()}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('model-dir','notices','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--revision',required=True)
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    print(json.dumps(package(args.model_dir,args.notices,args.output,args.revision)))
