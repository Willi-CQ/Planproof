"""Pinned research models and a credential-free local runtime configuration."""
import json
import os
from pathlib import Path
import shutil

from scene_contracts import fingerprint
from scene_readers import digest

PINS={
    'floorplan-yolo11m-1280':('3cce0752caa41f436b80a7ba28e85c7828cb2cd1a46aa405a1343bff000479aa','4c141cc6b9d6620e6b64a97197ae86b14f6104b77883e7bd1c0c1f048f9e220f'),
    'floorplan-symbols-yolo11l-1280':('cf9899dadbbb55e0daaaaf7ca3fa7bafad908b59d5ae679160bc464fbe74f0c7','35e50118f197cf5c40f50876b8c1963b892d6ca796fc88c39a86cec12632f3cf'),
}
SPECIALIST={'window','sink','shower','bathtub','doorway'}


def prepare_models(source,destination):
    source,destination=Path(source).resolve(),Path(destination).resolve()
    destination.mkdir(parents=True,exist_ok=True)
    specs=[]
    artifacts=[]
    for index,(stem,(expected_weight,expected_spec)) in enumerate(PINS.items()):
        original=source/(stem+'.json')
        body=json.loads(original.read_text(encoding='utf-8'))
        weights=source/(stem+'.onnx')
        if body.get('model')!=weights.name or fingerprint(body)!=expected_spec or digest(weights)!=expected_weight:
            raise ValueError('Cached model/specification does not match the reviewed source pin: '+stem)
        target=destination/weights.name
        if not target.exists():
            pending=target.with_suffix('.onnx.partial')
            shutil.copyfile(weights,pending)
            if digest(pending)!=expected_weight:
                raise ValueError('Copied model failed hash verification')
            pending.replace(target)
        elif digest(target)!=expected_weight:
            raise ValueError('Existing local capsule contains a changed model')
        (destination/(stem+'.json')).write_text(original.read_text(encoding='utf-8'),encoding='utf-8')
        body['weights_sha256']=expected_weight
        body['serve_classes']=[c for c in body['classes'] if not index or c in SPECIALIST]
        body['tile_size']=0  # Preserve the publisher's calibrated whole-page path.
        body['qualified']=False
        body['provenance']='Imported Blueline research model; not the unfinished PlanProof training candidate'
        path=destination/(stem+'-local.json')
        path.write_text(json.dumps(body,indent=2),encoding='utf-8')
        specs.append(path)
        artifacts.append({'model':target.name,'sha256':expected_weight,'spec':path.name,'source_spec_fingerprint':expected_spec,
                          'serve_classes':body['serve_classes']})
    manifest={'schema':'planproof-local-research-capsule-v1','artifacts':artifacts,'qualified':False,
              'source':'https://github.com/NiceK1/stoa-spike/tree/32671c2d9a1387dcfc2037429b4d13dfe9c76159/models',
              'use':'Non-commercial research; retain upstream notices. No unseen-data or new-training claim.',
              'source_license_declarations':[json.loads((source/(stem+'.json')).read_text())['source'] for stem in PINS]}
    (destination/'capsule.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return specs


def configure_local(state,specs,compiler_capsule=None):
    state=Path(state).resolve()
    state.mkdir(parents=True,exist_ok=True)
    # The launcher owns this process. Do not inherit inference credentials from
    # a previously configured cloud development session.
    for name in list(os.environ):
        upper=name.upper()
        if any(word in upper for word in ('KEY','TOKEN','SECRET','PASSWORD')):
            os.environ.pop(name,None)
    empty=state/'no-credentials.env'
    empty.write_text('# Local-only runtime: no inference credentials.\n')
    os.environ.update(PLANPROOF_AGENT_PROFILE='scene-v1',PLANPROOF_SCENE_OFFLINE='true',
                      PLANPROOF_SCENE_ROOT=str(state/'scenes'),PLANPROOF_AGENT_TRACE_ROOT=str(state/'history'),
                      PLANPROOF_SCENE_MODEL_SPECS=json.dumps([str(Path(s).resolve()) for s in specs]),
                      PLANPROOF_SCENE_STRUCTURAL='false',PLANPROOF_ENV_FILE=str(empty),PLANPROOF_GEMINI_ENV_FILE=str(empty),
                      HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_DISABLED='true')
    os.environ.pop('PLANPROOF_SCENE_PRICING_FILE',None)
    os.environ.pop('PLANPROOF_SCENE_COMPILER_CAPSULE',None)
    if compiler_capsule is not None:
        from scene_local_compiler import inspect_capsule
        compiler_capsule=Path(compiler_capsule).resolve()
        inspect_capsule(compiler_capsule)
        os.environ['PLANPROOF_SCENE_COMPILER_CAPSULE']=str(compiler_capsule)


def local_app(frontend=None):
    from app import app
    if frontend is None:
        return app
    from fastapi.responses import FileResponse,JSONResponse
    frontend=Path(frontend).resolve()
    if not (frontend/'index.html').is_file():
        raise ValueError('Build the unchanged frontend before serving it locally')
    async def frozen_ui(request,call_next):
        path=request.url.path
        if request.method in ('GET','HEAD') and (path=='/' or path.startswith('/assets/')):
            target=(frontend/('index.html' if path=='/' else path.lstrip('/'))).resolve()
            if frontend not in target.parents or not target.is_file():
                return JSONResponse({'detail':'Asset unavailable'},status_code=404)
            return FileResponse(target)
        return await call_next(request)
    from starlette.middleware.base import BaseHTTPMiddleware
    return BaseHTTPMiddleware(app,dispatch=frozen_ui)
