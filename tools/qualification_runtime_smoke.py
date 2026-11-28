"""Actual GGUF/OCR/API adapter smoke on a private remote worker.

All drawings, questions and quantities here are explicitly synthetic development
fixtures. This is runtime integration evidence, never quality qualification.
"""
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile


def helpers():
    if not Path('/kaggle/working').is_dir() or not Path('/kaggle/input').is_dir():
        raise RuntimeError('Private remote worker required; no laptop execution fallback')
    inputs = Path('/kaggle/input')
    candidates = [*inputs.glob('datasets/*/*/qualification-source/source/tools/qualification_remote.py'),
                  *inputs.glob('*/qualification-source/source/tools/qualification_remote.py')]
    if not candidates:
        archives = [*inputs.glob('datasets/*/*/qualification-source.zip'), *inputs.glob('*/qualification-source.zip')]
        if not archives:
            raise FileNotFoundError('Private qualification helper/source input missing')
        target = Path('/tmp/planproof-runtime-helper')
        target.mkdir(exist_ok=True)
        with zipfile.ZipFile(archives[0]) as archive:
            payload = archive.read('source/tools/qualification_remote.py')
        path = target / 'qualification_remote.py'
        path.write_bytes(payload)
        candidates = [path]
    spec = importlib.util.spec_from_file_location('qualification_remote', candidates[0])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def capture(argv, timeout=30):
    result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)
    return {'returncode': result.returncode, 'stdout': result.stdout[:20000], 'stderr': result.stderr[:20000]}


def compiler_fixture():
    from scene_contracts import Coverage, DrawingScene, Fact
    kinds = ('window', 'door', 'toilet', 'sink', 'shower', 'bathtub', 'sauna', 'kitchen',
             'bedroom', 'wc_room', 'bathroom', 'balcony', 'floor')
    facts = [Fact(id='page', category='page', bbox=[0, 0, 300, 200], method='vector', reader='synthetic-fixture'),
             Fact(id='room', category='room', number='2.09', label='Office', bbox=[10, 10, 290, 190],
                  method='vector', reader='synthetic-fixture')]
    facts.extend(Fact(id=kind + '-fixture', category=kind, bbox=[30, 40, 50, 60], parent='room',
                      method='detected', reader='synthetic-fixture') for kind in kinds)
    return DrawingScene(key='synthetic-compiler-facts', source_sha256='a' * 64, raster_sha256='b' * 64,
                        page_index=0, width=300, height=200, recipe={'simulated': True}, objects=facts,
                        coverage=[Coverage(category=kind, status='searched', reader='synthetic-fixture') for kind in kinds])


def compiler_smoke(source, out, scratch, helper):
    from scene_local_compiler import BluelineCompiler, prepare_blueline_capsule, raster_request
    models = helper.mounted('work/peers/blueline/models/interpreter/interpreter-q8_0.gguf', kind='notebooks')
    if not models:
        raise FileNotFoundError('Attach completed original raster reproduction output with the pinned GGUF')
    runtime = scratch / 'node-runtime'
    runtime.mkdir()
    install = helper.command(['npm', 'install', '--no-audit', '--no-fund', '--save-exact', 'node-llama-cpp@3.22.3'],
                             runtime, out / 'compiler-npm-install.log', timeout=1200)
    entry = runtime / 'node_modules/node-llama-cpp/dist/index.js'
    capsule = prepare_blueline_capsule(models[0], scratch / 'compiler-capsule', entry)
    receipt = {'fixture_kind': 'synthetic semantic runtime smoke', 'qualified': False,
               'actual_gguf_adapter': True, 'model_source_mount': str(models[0]),
               'model_sha256': helper.digest(capsule / 'interpreter-q8_0.gguf'),
               'capsule': json.loads((capsule / 'capsule.json').read_text()),
               'runtime_package_lock_sha256': helper.digest(runtime / 'package-lock.json'),
               'runtime_package_lock': json.loads((runtime / 'package-lock.json').read_text()),
               'node_version': capture(['node', '--version']), 'install': install, 'cases': []}
    scene = compiler_fixture()
    questions = [
        ('simple-window-count', 'How many windows are shown on this floor plan?', 'window', False),
        ('fixture-parenthetical', 'How many toilet bowls (WC seats) are drawn on this floor plan?', 'toilet', False),
        ('sink-count', 'Count the sinks on this drawing.', 'sink', False),
        ('compound-count', 'How many showers and bathtubs are shown on this plan?', None, False),
        ('german-count', 'Wie viele Türen sind auf diesem Grundriss dargestellt?', 'door', False),
        ('french-count', 'Combien de fenêtres sont dessinées sur ce plan?', 'window', False),
        ('scoped-count', 'How many windows are in room 2.09?', None, True),
        ('unsupported-direction', 'How many windows facing north are shown on this plan?', None, True),
    ]
    compiler = BluelineCompiler(capsule)
    try:
        for identifier, question, expected_category, requires_condition in questions:
            started = time.monotonic()
            wire = raster_request(question)
            row = {'id': identifier, 'question': question, 'fixture': 'synthetic',
                   'prompt_sha256': hashlib.sha256(wire['prompt'].encode()).hexdigest(),
                   'expected_category': expected_category, 'condition_must_not_be_dropped': requires_condition}
            try:
                plan = compiler.plan(question, scene, 'count')
                row['status'] = 'translated' if plan is not None else 'unsupported'
                row['plan'] = plan.model_dump() if plan is not None else None
                if requires_condition and plan is not None:
                    selections = [query.selection for query in plan.queries.values()]
                    if not any(selection.within or selection.exclude_within or selection.label for selection in selections):
                        raise AssertionError('Conditional question silently became an unrestricted page count')
                row['condition_preserved_or_refused'] = True
            except (ValueError, RuntimeError, TimeoutError) as exc:
                row.update(status='refused', error_type=type(exc).__name__, error=str(exc)[:200],
                           condition_preserved_or_refused=requires_condition and isinstance(exc, ValueError))
            row['seconds'] = time.monotonic() - started
            row['worker_pid'] = compiler.process.pid if compiler.process is not None else None
            receipt['cases'].append(row)
            helper.dump(out / 'compiler-runtime.json', receipt)
        simple = receipt['cases'][0]
        if simple['status'] != 'translated' or simple['plan']['queries']['q0']['selection']['category'] != 'window':
            raise AssertionError('Actual GGUF could not translate the required simple window count')
        if not all(row.get('condition_preserved_or_refused') for row in receipt['cases'] if row['condition_must_not_be_dropped']):
            raise AssertionError('Actual GGUF conditional guard smoke failed')
        receipt['status'] = 'passed'
    finally:
        compiler.close()
        helper.dump(out / 'compiler-runtime.json', receipt)
    return receipt


def ocr_smoke(out, scratch, helper):
    executable = shutil.which('tesseract')
    if executable is None:
        helper.command(['apt-get', 'update', '-qq'], scratch, out / 'ocr-apt-update.log', timeout=300)
        helper.command(['apt-get', 'install', '-y', '--no-install-recommends', 'tesseract-ocr', 'tesseract-ocr-eng'],
                       scratch, out / 'ocr-apt-install.log', timeout=600)
        executable = shutil.which('tesseract')
    if executable is None:
        raise FileNotFoundError('Free remote Tesseract executable unavailable after installation')
    executable = Path(executable).resolve()
    language_inventory = capture([str(executable), '--list-langs'])
    import re
    folders = [Path('/usr/share/tesseract-ocr/5/tessdata'), Path('/usr/share/tesseract-ocr/4.00/tessdata'), Path('/usr/share/tessdata')]
    folders += [Path(match) for match in re.findall(r'"([^"]+)"', language_inventory['stdout'])]
    data = next((folder for folder in folders if (folder / 'eng.traineddata').is_file()), None)
    if data is None:
        helper.command(['apt-get', 'update', '-qq'], scratch, out / 'ocr-eng-apt-update.log', timeout=300)
        helper.command(['apt-get', 'install', '-y', '--no-install-recommends', 'tesseract-ocr-eng'],
                       scratch, out / 'ocr-eng-apt-install.log', timeout=600)
        data = next((folder for folder in folders if (folder / 'eng.traineddata').is_file()), None)
    if data is None:
        raise FileNotFoundError('Local English traineddata unavailable')
    capsule = scratch / 'ocr-capsule'
    (capsule / 'tessdata').mkdir(parents=True)
    shutil.copyfile(executable, capsule / 'tesseract')
    (capsule / 'tesseract').chmod(0o755)
    languages = [name for name in ('eng', 'deu', 'fin', 'fra') if (data / (name + '.traineddata')).is_file()]
    for language in languages:
        shutil.copyfile(data / (language + '.traineddata'), capsule / 'tessdata' / (language + '.traineddata'))
    files = {path.relative_to(capsule).as_posix(): helper.digest(path) for path in capsule.rglob('*') if path.is_file()}
    manifest = {'task': 'drawing-ocr-v1', 'engine': 'tesseract', 'executable': 'tesseract', 'languages': languages,
                'files': files, 'qualified': False,
                'provenance': 'Installed free worker packages; shared-library environment recorded separately'}
    helper.dump(capsule / 'capsule.json', manifest)
    from PIL import Image, ImageDraw, ImageFont
    from app import Page
    from scene_ocr import read
    font_paths = [Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'), Path('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf')]
    font_path = next((path for path in font_paths if path.is_file()), None)
    font = ImageFont.truetype(str(font_path), 56) if font_path else ImageFont.load_default(size=56)
    image = Image.new('RGB', (1000, 450), 'white')
    draw = ImageDraw.Draw(image)
    draw.text((50, 70), 'OFFICE', font=font, fill='black')
    draw.text((50, 170), 'ROOM 2.09', font=font, fill='black')
    draw.text((50, 270), '24 m2', font=font, fill='black')
    fixture = out / 'synthetic-ocr-scan.png'
    image.save(fixture)
    png = fixture.read_bytes()
    page = Page(png, {}, image.width, image.height, hashlib.sha256(png).hexdigest(), hashlib.sha256(image.tobytes()).hexdigest())
    started = time.monotonic()
    result = read(page, capsule)
    result['seconds'] = time.monotonic() - started
    receipt = {'fixture_kind': 'synthetic rendered scan; runtime smoke only', 'qualified': False,
               'actual_tesseract': True, 'capsule': manifest, 'output': result,
               'version': capture([str(executable), '--version']), 'shared_libraries': capture(['ldd', str(executable)]),
               'available_languages': language_inventory, 'fixture_sha256': helper.digest(fixture),
               'font_path': str(font_path) if font_path else 'Pillow default font'}
    helper.dump(out / 'ocr-runtime.json', receipt)
    if result['status'] != 'partial' or result.get('source_sha256') != page.source_sha256:
        raise AssertionError('Actual OCR did not return source-bound partial text')
    text = ' '.join(line['text'] for line in result['lines']).upper()
    if 'OFFICE' not in text or '2.09' not in text:
        raise AssertionError('Actual OCR missed required legible synthetic text')
    if not all(0 <= line['bbox'][0] < line['bbox'][2] <= 1000 and 0 <= line['bbox'][1] < line['bbox'][3] <= 1000 for line in result['lines']):
        raise AssertionError('Actual OCR returned out-of-source normalized geometry')
    receipt['status'] = 'passed'
    helper.dump(out / 'ocr-runtime.json', receipt)
    return receipt


def api_smoke(out, scratch, helper):
    from scene_offline_runtime import configure_local
    configure_local(scratch / 'http-state', [])
    os.environ.pop('PLANPROOF_SCENE_OCR_CAPSULE', None)
    import pymupdf
    import app
    from fastapi.testclient import TestClient
    with pymupdf.open() as doc:
        pdf = doc.new_page(width=650, height=480)
        for bounds, origin, number, name, area in [
            ([20, 30, 300, 230], (70, 90), '1.01', 'Office', '24 m2'),
            ([340, 30, 620, 230], (390, 90), '1.02', 'Kitchen', '18 m2'),
            ([20, 270, 300, 450], (70, 330), '1.03', 'Sauna', None),
        ]:
            pdf.draw_rect(bounds, color=(0, 0, 0), width=.8)
            pdf.insert_text(origin, number)
            pdf.insert_text((origin[0], origin[1] + 22), name)
            if area:
                pdf.insert_text((origin[0], origin[1] + 44), area)
        region_words=pdf.get_text('words')
        def region_for(value):
            word=next(item for item in region_words if item[4]==value)
            return [round(coordinate*1000/(pdf.rect.width if index%2==0 else pdf.rect.height),2)
                    for index,coordinate in enumerate(word[:4])]
        number_region=region_for('1.01')
        measured_region=region_for('24')
        raw = doc.tobytes()
    fixture = out / 'synthetic-http-rooms.pdf'
    fixture.write_bytes(raw)
    receipt = {'fixture_kind': 'synthetic native PDF and explicit user corrections; runtime smoke only',
               'qualified': False, 'actual_asgi_http': True, 'hosted_calls': 0, 'statuses': {},
               'source_sha256': helper.digest(fixture)}
    with TestClient(app.app) as client:
        upload = client.post('/api/documents', files={'file': ('synthetic-http-rooms.pdf', raw, 'application/pdf')}, data={'page': '1'})
        receipt['statuses']['upload'] = upload.status_code
        upload.raise_for_status()
        document = upload.json()['document_id']
        url = '/api/v1/documents/' + document
        response = client.post(url + '/ask', json={'question': 'What is the area of room 1.01?', 'unit': 'm2',
                                                 'allow_gemini': False, 'allow_nemotron': False})
        receipt['statuses']['ask'] = response.status_code
        response.raise_for_status()
        original = response.json()
        helper.dump(out / 'http-original-answer.json', original)
        original_hash = helper.digest(out / 'http-original-answer.json')
        if original.get('answer', {}).get('answer') != 24 or original.get('status') != 'ok':
            raise AssertionError('Native original source area did not answer through HTTP')
        def region_question(box):
            return f'What room number is printed inside page region {box} (normalized 0..1000)? Return only the number'
        regional=client.post(url+'/ask',json={'question':region_question(number_region),'unit':'text',
                                             'allow_gemini':False,'allow_nemotron':False})
        regional.raise_for_status()
        helper.dump(out/'http-region-text-answer.json',regional.json())
        if regional.json().get('answer',{}).get('answer')!='1.01':
            raise AssertionError('Source-bound room number did not answer through actual HTTP')
        regional_proof=client.post(url+'/scene/verify',json={
            'expected_revision':regional.json()['computation']['scene_revision'],
            'source_sha256':receipt['source_sha256'],'computation':regional.json()['computation']})
        regional_proof.raise_for_status()
        if not regional_proof.json()['matched']:
            raise AssertionError('Source-bound text evidence did not replay')
        for name,box in [('ambiguous',[0,0,1000,1000]),('measurement',measured_region)]:
            refusal=client.post(url+'/ask',json={'question':region_question(box),'unit':'text',
                                               'allow_gemini':False,'allow_nemotron':False})
            refusal.raise_for_status()
            helper.dump(out/f'http-region-{name}-refusal.json',refusal.json())
            if refusal.json().get('answer',{}).get('answer') is not None:
                raise AssertionError('Regional room-number query accepted '+name+' evidence')
        receipt['regional_text']={'source_number_read':True,'proof_replayed':True,
                                  'ambiguous_region_refused':True,'measurement_not_room_number':True}
        proof_body = {'expected_revision': original['computation']['scene_revision'],
                      'source_sha256': receipt['source_sha256'], 'computation': original['computation']}
        verified = client.post(url + '/scene/verify', json=proof_body)
        receipt['statuses']['verify'] = verified.status_code
        verified.raise_for_status()
        if not verified.json()['matched'] or verified.json()['model_calls'] != 0:
            raise AssertionError('Actual HTTP original calculation replay failed')
        helper.dump(out / 'http-original-proof.json', verified.json())
        other = json.loads(json.dumps(proof_body))
        other['source_sha256'] = '0' * 64
        receipt['statuses']['wrong_source'] = client.post(url + '/scene/verify', json=other).status_code
        tampered = json.loads(json.dumps(proof_body))
        tampered['computation']['value'] = 999
        checked = client.post(url + '/scene/verify', json=tampered)
        if checked.status_code != 200 or checked.json()['matched']:
            raise AssertionError('Tampered value was accepted as a matching replay')
        proposed = json.loads(json.dumps(original['computation']['plan']))
        next(iter(proposed['queries'].values()))['selection']['number'] = '1.02'
        compared = client.post(url + '/scene/compare', json={'expected_revision': proof_body['expected_revision'],
                              'source_sha256': receipt['source_sha256'], 'original': original['computation']['plan'], 'proposed': proposed})
        receipt['statuses']['compare'] = compared.status_code
        compared.raise_for_status()
        if compared.json()['value_delta'] != -6 or compared.json()['scene_modified']:
            raise AssertionError('Counterfactual HTTP query preview changed the scene or computed the wrong delta')
        helper.dump(out / 'http-comparison.json', compared.json())
        scene_response = client.get(url + '/scene')
        scene_response.raise_for_status()
        scene = scene_response.json()
        room = next(fact for fact in scene['objects'] if fact['category'] == 'room' and fact['number'] == '1.01')
        area = next(fact for fact in scene['objects'] if fact['category'] == 'text' and fact['label'] == '24 m2')
        room['quantities']['m2'] = 18
        area['label'] = '18 m2'
        edit = {'expected_revision': scene['revision'], 'upsert': [area, room],
                'note': 'Explicit synthetic user correction smoke; not automatic model recognition.'}
        corrected = client.patch(url + '/scene', json=edit)
        receipt['statuses']['correction'] = corrected.status_code
        corrected.raise_for_status()
        receipt['statuses']['stale_correction'] = client.patch(url + '/scene', json=edit).status_code
        receipt['statuses']['stale_proof'] = client.post(url + '/scene/verify', json=proof_body).status_code
        updated = client.post(url + '/ask', json={'question': 'What is the area of room 1.01?', 'unit': 'm2',
                                                'allow_gemini': False, 'allow_nemotron': False})
        updated.raise_for_status()
        if updated.json().get('answer', {}).get('answer') != 18:
            raise AssertionError('HTTP user correction did not recalculate against the new revision')
        if updated.json()['computation']['scene_revision'] != scene['revision'] + 1:
            raise AssertionError('HTTP correction did not create a separate source revision')
        helper.dump(out / 'http-user-corrected-answer.json', updated.json())
        absent = client.post(url + '/ask', json={'question': 'What is the area of room 1.03?', 'unit': 'm2',
                                               'allow_gemini': False, 'allow_nemotron': False})
        absent.raise_for_status()
        if absent.json().get('answer', {}).get('answer') is not None:
            raise AssertionError('Missing scale/area was fabricated from source geometry')
        helper.dump(out / 'http-missing-scale-answer.json', absent.json())
        if helper.digest(out / 'http-original-answer.json') != original_hash:
            raise AssertionError('Original automatic answer artifact changed after correction')
        if receipt['statuses']['wrong_source'] != 422 or receipt['statuses']['stale_correction'] != 409 or receipt['statuses']['stale_proof'] != 409:
            raise AssertionError('HTTP source/revision conflict guard did not reject invalid replay or correction')
        receipt.update(status='passed', original_answer=24, user_corrected_answer=18,
                       original_artifact_sha256=original_hash, original_answer_preserved=True,
                       missing_scale_abstained=True, model_calls=0)
        with pymupdf.open() as scaled:
            sheet=scaled.new_page(width=297*72/25.4,height=420*72/25.4)
            sheet.draw_rect([80,80,280,230],color=(0,0,0))
            sheet.insert_text((110,120),'1.01')
            sheet.insert_text((110,140),'Office')
            sheet.insert_text((60,300),'Scale 1:100')
            sheet.insert_text((60,320),'Format A3')
            scaled_raw=scaled.tobytes()
        scaled_upload=client.post('/api/documents',files={'file':('synthetic-scale.pdf',scaled_raw,'application/pdf')},data={'page':'1'})
        scaled_upload.raise_for_status()
        scaled_url='/api/v1/documents/'+scaled_upload.json()['document_id']
        derived=client.post(scaled_url+'/ask',json={'question':'What is the area of room 1.01?','unit':'m2',
                                                   'allow_gemini':False,'allow_nemotron':False})
        derived.raise_for_status()
        derived_value=derived.json().get('answer',{}).get('answer')
        expected=(200/72*2.54)*(150/72*2.54)
        if type(derived_value) not in (float,int) or abs(derived_value-expected)>expected*1e-6:
            raise AssertionError('Declared PDF-scale measurement did not answer through actual HTTP')
        geometry_proof=client.post(scaled_url+'/scene/verify',json={
            'expected_revision':derived.json()['computation']['scene_revision'],
            'source_sha256':hashlib.sha256(scaled_raw).hexdigest(),'computation':derived.json()['computation']})
        geometry_proof.raise_for_status()
        if not geometry_proof.json()['matched'] or len(geometry_proof.json().get('measurement_replays',[]))!=1:
            raise AssertionError('Actual HTTP polygon/scale measurement did not replay')
        if geometry_proof.json()['measurement_replays'][0]['independently_calibrated'] is not False:
            raise AssertionError('Source scale was falsely presented as independent calibration')
        helper.dump(out/'http-derived-area-answer.json',derived.json())
        helper.dump(out/'http-derived-area-proof.json',geometry_proof.json())
        for qualifier in ('printed','net floor','gross'):
            constrained=client.post(scaled_url+'/ask',json={'question':f'What is the {qualifier} area of room 1.01?',
                'unit':'m2','allow_gemini':False,'allow_nemotron':False})
            constrained.raise_for_status()
            if constrained.json().get('answer',{}).get('answer') is not None:
                raise AssertionError('Derived generic geometry silently replaced requested '+qualifier+' basis')
        receipt['source_declared_geometry']={'area_m2':derived_value,'polygon_and_scale_replayed':True,
            'independently_calibrated':False,'printed_net_gross_not_substituted':True}
    helper.dump(out / 'http-runtime.json', receipt)
    return receipt


def main():
    helper = helpers()
    out = Path('/kaggle/working/runtime-smoke-results')
    out.mkdir(exist_ok=False)
    receipt = {'schema': 'planproof-actual-adapter-runtime-smoke-v1', 'started_at': datetime.now(timezone.utc).isoformat(),
               'fixture_kind': 'synthetic development only', 'qualified': False, 'training': False,
               'final_inference_performed': False, 'new_paid_eur': 0, 'hosted_calls': 0,
               'platform': platform.platform(), 'stages': {}}
    try:
        source = helper.source_tree()
        helper.clean_credentials()
        receipt['stages']['dependencies'] = helper.command(
            [sys.executable, '-m', 'pip', 'install', '-r', 'backend/requirements-scene.txt', '-e', 'feedback[test]'],
            source, out / 'dependencies.log', timeout=900)
        sys.path.insert(0, str(source / 'backend'))
        # The editable dependency was installed after this interpreter started.
        # Its new .pth file is not processed until the next Python startup, so
        # make the source-layout package explicit for the actual app smoke.
        sys.path.insert(0, str(source / 'feedback/src'))
        selected=os.getenv('QUALIFICATION_RUNTIME_STAGES','compiler,ocr,http').split(',')
        if not selected or set(selected)-{'compiler','ocr','http'}:
            raise ValueError('Unknown runtime smoke stage selection')
        receipt['selected_stages']=selected
        if selected==['ocr']:
            (source/'.artifacts').mkdir(exist_ok=True)
            receipt['stages']['ocr_lint']=helper.command(
                [sys.executable,'-m','ruff','check','backend/scene_ocr.py','backend/test_scene_native_qualification.py','tools/qualification_runtime_smoke.py'],
                source,out/'ocr-lint.log',timeout=60)
            receipt['stages']['ocr_regressions']=helper.command(
                [sys.executable,'-m','pytest','backend/test_scene_native_qualification.py','backend/test_scene_offline.py','-q','--tb=short'],
                source,out/'ocr-regressions.log',timeout=300)
        with tempfile.TemporaryDirectory(prefix='planproof-actual-runtime-') as temporary:
            scratch = Path(temporary)
            for name, operation in [('compiler', lambda: compiler_smoke(source, out, scratch, helper)),
                                    ('ocr', lambda: ocr_smoke(out, scratch, helper)),
                                    ('http', lambda: api_smoke(out, scratch, helper))]:
                if name not in selected:
                    continue
                started = time.monotonic()
                try:
                    result = operation()
                    receipt['stages'][name] = {'status': result['status'], 'seconds': time.monotonic() - started}
                except Exception as exc:
                    receipt['stages'][name] = {'status': 'failed', 'seconds': time.monotonic() - started,
                                             'error_type': type(exc).__name__, 'error': str(exc)[:300]}
                    (out / (name + '-failure.txt')).write_text(traceback.format_exc(), encoding='utf-8')
                helper.dump(out / 'receipt.json', receipt)
        receipt['status'] = 'completed' if all(receipt['stages'].get(name, {}).get('status') == 'passed' for name in selected) else 'failed'
    except Exception as exc:
        receipt.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:300])
        (out / 'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
    receipt['finished_at'] = datetime.now(timezone.utc).isoformat()
    helper.dump(out / 'receipt.json', receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
