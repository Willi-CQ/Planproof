"""Private Kaggle orchestration. Never run tests/inference/data builds on laptop.

Modes are explicitly development or source preparation; final inference requires
the separate human-reviewed seal workflow and is intentionally absent here.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request
import zipfile


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mounted(relative, kind='datasets'):
    root = Path('/kaggle/input')
    return [*root.glob(f'{kind}/*/*/{relative}'), *root.glob(f'*/{relative}')]


def guard():
    if not Path('/kaggle/working').is_dir() or not Path('/kaggle/input').is_dir():
        raise RuntimeError('Private remote worker required; no laptop execution fallback')


def command(argv, cwd, log, timeout=900):
    start = time.monotonic()
    with log.open('w') as stream:
        result = subprocess.run(argv, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)
    if result.returncode:
        print(log.read_text(errors='replace')[-5000:], flush=True)
        raise RuntimeError(f'{log.name}: exit {result.returncode}')
    return {'seconds': time.monotonic()-start, 'returncode': result.returncode}


def source_tree():
    target = Path('/kaggle/working/source')
    archives = mounted('qualification-source.zip')
    directories = mounted('qualification-source/source/backend')
    if archives:
        with zipfile.ZipFile(archives[0]) as archive:
            for name in archive.namelist():
                path = PurePosixPath(name)
                if path.is_absolute() or '..' in path.parts or any(p in ('.env', '.git', '.brain', '.aws', '.kaggle') for p in path.parts):
                    raise ValueError('Excluded source path')
            archive.extractall('/kaggle/working')
    elif directories:
        shutil.copytree(directories[0].parent, target)
    else:
        raise FileNotFoundError('Committed private qualification source input is missing')
    return target


def clean_credentials():
    for name in list(os.environ):
        if any(word in name.upper() for word in ('GEMINI', 'NEMOTRON', 'NVIDIA_API', 'ANTHROPIC_API', 'OPENAI_API', 'PLANPROOF_')):
            os.environ.pop(name, None)


def checks(source, out, receipt):
    clean_credentials()
    (source/'.artifacts').mkdir(exist_ok=True)
    stages = receipt['stages']
    stages['dependencies'] = command([sys.executable, '-m', 'pip', 'install', '-r', 'backend/requirements-scene.txt', '-e', 'feedback[test]', 'ruff==0.11.13'], source, out/'dependencies.log')
    paths = []
    for pattern in ('backend/scene*.py', 'backend/test_scene*.py', 'tools/qualification*.py', 'tools/qualification/*.py', 'tools/test_qualification*.py', 'tools/prepare_scene_compiler.py'):
        paths.extend(str(p.relative_to(source)) for p in source.glob(pattern))
    stages['lint'] = command([sys.executable, '-m', 'ruff', 'check', *sorted(set(paths))], source, out/'lint.log')
    tests = ['backend', 'feedback/tests', 'tools/test_agent_cohort.py', 'tools/test_mvp.py',
             'tools/test_extend_case_review.py', 'tools/test_production_cohort.py',
             'tools/test_production_audit_report.py', 'tools/test_agent_lab.py',
             'tools/test_agent_lab_report.py', 'tools/test_agent_policy_suite.py',
             'tools/test_compare_agent_trials.py', 'tools/test_audit_agent_evidence.py',
             'tools/test_scene_protocol.py', 'tools/test_scene_training.py', 'tools/test_run_scene_cohort.py']
    tests += [str(p.relative_to(source)) for p in source.glob('tools/test_qualification*.py')]
    stages['tests'] = command([sys.executable, '-m', 'pytest', *tests, '-q', '--disable-warnings', '--tb=short'], source, out/'tests.log')
    receipt['test_counts'] = re.findall(r'(\d+) passed', (out/'tests.log').read_text(errors='replace')[-15000:])
    for i in range(4):
        stages[f'concurrency_{i+1}'] = command([sys.executable, '-m', 'pytest', 'backend/test_count_evidence.py', '-q'], source, out/f'concurrency-{i+1}.log')
    # Keep bulky npm/browser dependencies out of retained working outputs.
    with tempfile.TemporaryDirectory(prefix='qualification-ui-') as temporary:
        frontend = Path(temporary)/'frontend'
        shutil.copytree(source/'frontend', frontend, ignore=shutil.ignore_patterns('node_modules', 'dist', 'test-results'))
        (Path(temporary)/'tools').mkdir()
        shutil.copyfile(source/'tools/build_visual_replay.mjs', Path(temporary)/'tools/build_visual_replay.mjs')
        stages['frontend_dependencies'] = command(['npm', 'ci', '--no-audit', '--no-fund'], frontend, out/'frontend-dependencies.log')
        stages['typescript'] = command(['npm', 'run', 'lint'], frontend, out/'typescript.log')
        stages['build'] = command(['npm', 'run', 'build'], frontend, out/'build.log')
        stages['browser_install'] = command(['npx', 'playwright', 'install', '--with-deps', 'chromium'], frontend, out/'browser-install.log', 300)
        stages['browser'] = command(['npx', 'playwright', 'test', '--reporter=line', '--workers=2'], frontend, out/'browser.log', 600)
        if (frontend/'test-results').exists():
            for path in (frontend/'test-results').rglob('*.png'):
                shutil.copyfile(path, out/('browser-'+path.parent.name+'-'+path.name))
        shutil.copytree(frontend/'dist', out/'frontend-dist')
    receipt['source_hashes'] = {p:digest(source/p) for p in paths}


def exclusions():
    paths = mounted('qualification-exclusions.json')
    if not paths:
        raise FileNotFoundError('Known prior/training exclusion metadata required')
    body = json.loads(paths[0].read_text())
    return body, set(body['group_ids']), set(body['source_sha256'])


def group(path):
    stem = PurePosixPath(path).stem
    building = re.match(r'(site\d+_bldg\d+)', stem)
    if building:
        return 'swiss:'+building[1]
    if 'cubicasa' in path.lower():
        return 'cubi:'+stem.replace('-', '/')
    return 'drawing:'+path


def language(question):
    text = question.casefold().strip()
    if text.startswith(('wie ', 'was ', 'welche ', 'wieviel')):
        return 'de'
    if text.startswith(('kuinka ', 'mikä ', 'mitä ', 'montako ')):
        return 'fi'
    if text.startswith(('combien ', 'quel', 'quelle ')):
        return 'fr'
    return 'en' if text.startswith(('how ', 'what ', 'which ', 'where ', 'is ', 'are ')) else 'unknown'


def family(row):
    question = row['question'].casefold()
    if row.get('type') in ('area', 'length'):
        return 'measurement'
    if row.get('type') == 'count':
        return 'scope' if any(s in question for s in ('apartment', 'unit ', 'wohn', 'huoneisto', 'appartement', 'excluding', 'not counting')) else 'count'
    return 'text' if row.get('type') in ('text', 'string') else None


@contextmanager
def preview_archive(helper, receipt):
    """Materialize only the already inventoried small public preview, not full data.

    Thousands of one-MiB HTTPS range round trips exceeded the first job cap.
    A bounded sequential transfer to worker scratch avoids repeated remote reads.
    """
    limit=600*1024*1024
    expected_url='https://fwjydgxpttajiqpfmqtj.supabase.co/storage/v1/object/public/stoa-junction-2026/junction-dataset-preview.zip'
    if helper.PREVIEW!=expected_url:
        raise ValueError('Only the reviewed public preview URL is allowed')
    with urllib.request.urlopen(urllib.request.Request(expected_url,method='HEAD'),timeout=30) as response:
        size=int(response.headers['Content-Length'])
    if not 0<size<=limit:
        raise ValueError('Preview exceeds approved small-archive resource bound')
    print(json.dumps({'phase':'bounded_preview_download','expected_bytes':size,'maximum_bytes':limit}),flush=True)
    with tempfile.TemporaryDirectory(prefix='planproof-public-preview-') as directory:
        target=Path(directory)/'preview.zip'
        transferred=0
        started=time.monotonic()
        hasher=hashlib.sha256()
        with urllib.request.urlopen(expected_url,timeout=60) as response,target.open('wb') as stream:
            while True:
                block=response.read(1024*1024)
                if not block:
                    break
                transferred+=len(block)
                if transferred>size or transferred>limit or time.monotonic()-started>600:
                    raise ValueError('Preview transfer exceeded its declared resource bound')
                hasher.update(block)
                stream.write(block)
        if transferred!=size:
            raise ValueError('Preview transfer did not match advertised bytes')
        receipt['preview_archive']={'url':expected_url,'bytes':transferred,'sha256':hasher.hexdigest(),
                                    'download_seconds':time.monotonic()-started,'retained_raw_archive':False}
        print(json.dumps({'phase':'public_preview_materialized',**receipt['preview_archive']}),flush=True)
        with zipfile.ZipFile(target) as archive:
            yield archive


def data_packet(source, out, receipt):
    # Only public metadata/source fetches. No candidate answers or final keys.
    helpers = mounted('remote-harness/peer_remote_reproduce.py')
    if not helpers:
        raise FileNotFoundError('Reviewed range-download helper input required')
    spec = importlib.util.spec_from_file_location('public_range_helper', helpers[0])
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    command([sys.executable, '-m', 'pip', 'install', 'PyMuPDF>=1.26,<2'], Path('/tmp'), out/'data-dependencies.log', 300)
    import pymupdf
    excluded, groups, hashes = exclusions()
    decoded_hashes=set(excluded.get('decoded_sha256', []))
    receipt['exclusions_sha256'] = hashlib.sha256(json.dumps(excluded, sort_keys=True).encode()).hexdigest()
    pools = defaultdict(list)
    selected_groups = set()
    notices = []
    # The preview is deliberately development material. Final source draft gets
    # explicit unknown-training status until its independent rights/freshness audit.
    with preview_archive(helper,receipt) as archive:
        members = {info.filename.split('/', 1)[1]: info for info in archive.infolist() if '/' in info.filename and not info.is_dir()}
        for name in members:
            if PurePosixPath(name).name.lower() in ('license.md', 'license.txt', 'license'):
                text = archive.read(members[name])
                notice = out/'source-notices'/hashlib.sha256(name.encode()).hexdigest()[:12]/PurePosixPath(name).name
                notice.parent.mkdir(parents=True, exist_ok=True)
                notice.write_bytes(text)
                notices.append({'path':name, 'sha256':digest(notice)})
        for line in archive.read(members['questions.jsonl']).decode('utf-8').splitlines():
            original = json.loads(line)
            # Keys are not retained by the source/review-packet preparation path.
            row = {key:original.get(key) for key in ('path', 'question', 'type', 'unit')}
            if not row.get('question') or not row.get('path') or row['path'] not in members:
                continue
            if PurePosixPath(row['path']).suffix.lower() not in ('.pdf', '.png', '.jpg', '.jpeg'):
                continue
            kind, lang = family(row), language(row['question'])
            if kind and lang != 'unknown' and group(row['path']) not in groups:
                pools[kind].append({**row, 'language':lang})
        receipt['available_question_rows'] = {key:len(rows) for key, rows in pools.items()}
        receipt['language_inventory'] = dict(Counter(row['language'] for rows in pools.values() for row in rows))
        receipt['source_notices'] = notices
        print(json.dumps({'phase':'public_source_inventory','families':receipt['available_question_rows'],
                          'languages':receipt['language_inventory']}),flush=True)
        # Source-only authoring of coordinate-explicit transcription tasks. No
        # extracted string becomes a key; the human annotator must read the source.
        text_pdf_files=text_pdf_bytes=0
        for path in sorted(members):
            if not path.endswith('.pdf') or group(path) in groups or len(pools['text']) >= 48:
                continue
            if text_pdf_files>=48 or text_pdf_bytes>=128*1024*1024:
                break
            if members[path].file_size>10*1024*1024 or text_pdf_bytes+members[path].file_size>128*1024*1024:
                continue
            payload = archive.read(members[path])
            text_pdf_files+=1
            text_pdf_bytes+=len(payload)
            if text_pdf_files%8==1:
                print(json.dumps({'phase':'source_text_file','index':text_pdf_files,'path':path,'bytes':len(payload)}),flush=True)
            if hashlib.sha256(payload).hexdigest() in hashes:
                continue
            try:
                with pymupdf.open(stream=payload, filetype='pdf') as doc:
                    page = doc[0]
                    # DICT defaults to embedding image binaries. Transcription
                    # needs only text; decoding/re-encoding large scan images here
                    # can dominate preparation despite a small PDF file size.
                    flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
                    for block in page.get_text('dict',flags=flags)['blocks']:
                        for line in block.get('lines', []):
                            for span in line.get('spans', []):
                                if re.fullmatch(r'[a-zA-Z]?\d+\.\d+', span['text'].strip()):
                                    bbox = list(pymupdf.Rect(span['bbox'])*page.rotation_matrix)
                                    coords = [round(v*1000/(page.rect.width if i%2 == 0 else page.rect.height), 2) for i, v in enumerate(bbox)]
                                    pools['text'].append({'path':path, 'question':f'What room number is printed inside page region {coords} (normalized 0..1000)? Return only the number',
                                                          'type':'text', 'unit':'text', 'language':'en'})
                                    break
                            else:
                                continue
                            break
                        else:
                            continue
                        break
            except (ValueError, RuntimeError):
                continue
        receipt['transcription_source_budget']={'pdf_files':text_pdf_files,'bytes':text_pdf_bytes,
                                                'maximum_pdf_files':48,'maximum_bytes':128*1024*1024}
        print(json.dumps({'phase':'transcription_sources_prepared',**receipt['transcription_source_budget']}),flush=True)
        # Reserve potential final groups first; building groups cannot leak into
        # development just because its larger quota was filled first.
        allocations = [('final', {'count':80, 'measurement':40, 'scope':24, 'text':16}),
                       ('validation', {'count':40, 'measurement':20, 'scope':12, 'text':8}),
                       ('development', {'count':100, 'measurement':50, 'scope':30, 'text':20})]
        asset_cache = {}
        for split, quotas in allocations:
            cases = []
            group_counts = Counter()
            for kind, target in quotas.items():
                # One case per group where possible, at most three for this pack.
                rows = sorted(pools[kind], key=lambda r:hashlib.sha256((split+r['path']+r['question']).encode()).hexdigest())
                for row in rows:
                    if sum(c['family'] == kind for c in cases) >= target:
                        break
                    identity = group(row['path'])
                    if identity in selected_groups or group_counts[identity] >= 3:
                        continue
                    if row['path'] not in asset_cache:
                        payload = archive.read(members[row['path']])
                        sha = hashlib.sha256(payload).hexdigest()
                        if sha in hashes:
                            asset_cache[row['path']] = None
                            continue
                        if PurePosixPath(row['path']).suffix.lower() in ('.png', '.jpg', '.jpeg'):
                            from PIL import Image
                            with Image.open(io.BytesIO(payload)) as image:
                                decoded=hashlib.sha256(str(image.size).encode()+image.convert('RGB').tobytes()).hexdigest()
                            if decoded in decoded_hashes:
                                asset_cache[row['path']]=None
                                continue
                        asset = Path('sources')/(sha+PurePosixPath(row['path']).suffix.lower())
                        destination = out/asset
                        destination.parent.mkdir(exist_ok=True)
                        destination.write_bytes(payload)
                        asset_cache[row['path']] = (asset.as_posix(), sha)
                    cached = asset_cache[row['path']]
                    if cached is None:
                        continue
                    asset, sha = cached
                    case_id = hashlib.sha256((row['path']+'\n'+row['question']).encode()).hexdigest()
                    if any(c['id'] == case_id for c in cases):
                        continue
                    cases.append({'id':case_id, 'group_id':identity, 'drawing_id':row['path'],
                                  'source_sha256':sha, 'source_path':asset, 'page_index':0,
                                  'family':kind, 'language':row['language'], 'style':'vector_pdf' if row['path'].endswith('.pdf') else 'raster_plan',
                                  'real_world':True, 'question':row['question'], 'unit':row.get('unit'),
                                  'freshness':{'known_training_excluded':False, 'prior_use_excluded':True,
                                               'evidence':'Known metadata filtered; publisher/pretraining overlap requires independent source audit'},
                                  'rights':{'license':'source_notice_pending_review', 'allowed_use':[],
                                            'source_url':helper.PREVIEW, 'reviewed':False}})
                    group_counts[identity] += 1
            selected_groups.update(c['group_id'] for c in cases)
            manifest = {'schema':'planproof-qualification-manifest-v1', 'split':split, 'input_track':'single_file',
                        'cases':cases, 'review_status':'pending_human_review', 'qualified':False}
            dump(out/(split+'-draft.json'), manifest)
            receipt[split] = {'cases':len(cases), 'groups':len(group_counts),
                              'families':dict(Counter(c['family'] for c in cases)),
                              'languages':dict(Counter(c['language'] for c in cases)),
                              'quota_deficits':{key:max(0,target-sum(c['family']==key for c in cases)) for key,target in quotas.items()},
                              'reviewed_labels':0, 'sealed':False, 'training_exclusion_confirmed':False}
            print(json.dumps({'phase':'source_draft_prepared','split':split,**receipt[split]}),flush=True)
    dump(out/'packet-instructions.json', {'status':'pending_human_review', 'final_inference_performed':False,
         'instructions':'Use qualification build-review with each draft. Labels, missing facts, unanswerable/zero cases, language quotas, rights and source freshness require adjudication before seal. Never call these drafts qualification.',
         'source_limit':'Preview corpus only; no organizer final partition or blind10GB download. Missing strata remain deficits.'})
    sys.path.insert(0, str(source/'tools'))
    from qualification.review import build_review
    for split in ('development', 'validation', 'final'):
        manifest = json.loads((out/(split+'-draft.json')).read_text())
        if not manifest['cases']:
            continue
        for role in ('annotation', 'review'):
            receipt[split][role+'_packet'] = build_review(manifest, out, out/f'{split}-{role}.html', role=role)
    with zipfile.ZipFile(out/'review-packets.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(out.rglob('*')):
            if path.is_file() and path.suffix != '.zip':
                archive.write(path, path.relative_to(out))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('checks', 'data'), default=os.getenv('QUALIFICATION_REMOTE_MODE', 'checks'))
    args = parser.parse_args()
    guard()
    out = Path('/kaggle/working/qualification-results')
    out.mkdir(exist_ok=False)
    receipt = {'schema':'planproof-qualification-remote-v1', 'mode':args.mode,
               'started_at':datetime.now(timezone.utc).isoformat(), 'stages':{},
               'new_paid_eur':0, 'hosted_calls':0, 'training':False, 'qualified':False,
               'final_inference_performed':False}
    try:
        if args.mode == 'checks':
            checks(source_tree(), out, receipt)
        else:
            data_packet(source_tree(), out, receipt)
        receipt['status'] = 'completed'
    except Exception as exc:
        receipt.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:300])
        (out/'failure.txt').write_text(traceback.format_exc())
    receipt['finished_at'] = datetime.now(timezone.utc).isoformat()
    dump(out/'receipt.json', receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
