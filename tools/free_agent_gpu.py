"""Bounded private T4 runtime build and real multimodal/native-tool preflight."""
from __future__ import annotations

import argparse
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import signal
import subprocess
import tarfile
import threading
import time
import urllib.request

from tools.free_agent_remote import POLICY, build_runtime, digest, dump, prepare_font, remote_guard
from tools.free_agent_prebuilt import copy_runtime_tree,verify_cache


def mounted(relative):
    root = Path('/kaggle/input')
    matches = []
    for prefix in ('kernels/*/*/', 'notebooks/*/*/', '*/'):
        matches.extend(root.glob(prefix + relative))
    unique = sorted(set(p.resolve() for p in matches))
    if len(unique) != 1:
        raise RuntimeError(f'Expected one private input for{relative}')
    return unique[0]


def local_json(path, body=None, timeout=30):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request('http://127.0.0.1:8080' + path,
                                     data=None if body is None else json.dumps(body).encode(),
                                     headers={} if body is None else {'Content-Type': 'application/json'})
    with opener.open(request, timeout=timeout) as response:
        return json.load(response)


def gpu_snapshot():
    result = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,memory.used,driver_version',
                             '--format=csv,noheader'], capture_output=True, text=True, timeout=10)
    if result.returncode:
        raise RuntimeError('GPU metadata unavailable; no model execution')
    return result.stdout.strip().splitlines()


def runtime_from_cache(cache, out, receipt):
    pins=json.loads((POLICY/'runtime-pins.json').read_text())
    if pins['runtime'].get('prebuilt'):
        # Selecting a prebuilt policy makes absence/invalidity fatal: never compile
        # the old GGUF cache source under the new source identity.
        prebuilt=mounted('free-agent-prebuilt-runtime/runtime').parent
        proof=verify_cache(prebuilt,pins)
        binary=copy_runtime_tree(prebuilt/'runtime',out/'llama-runtime',proof['runtime_tree'])
        import shutil
        shutil.copy2(prebuilt/'runtime-source.tar',out/'runtime-source.tar')
        receipt.update(runtime_build=proof['runtime_build'],runtime_tree=proof['runtime_tree'],
                       runtime_source_sha256=proof['runtime_source_sha256'],source_commit=proof['source_commit'],
                       prebuilt_cache={'receipt_sha256':digest(prebuilt/'receipt.json'),'assets':proof['assets']})
        return binary
    source_receipt = json.loads((cache / 'receipt.json').read_text())
    built = cache / 'llama-runtime/llama-server'
    if built.is_file():
        expected = source_receipt.get('runtime_build', {}).get('server_sha256')
        if not expected or digest(built) != expected:
            raise RuntimeError('Cached runtime binary hash mismatch')
        destination = out / 'llama-runtime'
        destination.mkdir()
        import shutil
        shutil.copy2(built, destination / 'llama-server')
        (destination / 'llama-server').chmod(0o755)
        return destination / 'llama-server'
    archive = cache / 'llama-source.tar'
    if digest(archive) != source_receipt['runtime_source_sha256']:
        raise RuntimeError('Pinned runtime source archive hash mismatch')
    source = Path('/tmp/planproof-gpu-llama-source')
    source.mkdir()
    with tarfile.open(archive) as bundle:
        for member in bundle.getmembers():
            target = (source / member.name).resolve()
            if source.resolve() not in target.parents or member.issym() or member.islnk() or not (member.isfile() or member.isdir()):
                raise RuntimeError('Unsafe source archive member')
        bundle.extractall(source, filter='data')
    receipt['runtime_build'] = build_runtime(source, out)
    return out / 'llama-runtime/llama-server'


def server_arguments(binary, model_root, family, *, context=16384):
    return [str(binary), '--model', str(model_root / f'{family}-Q4_K_M.gguf'), '--mmproj', str(model_root / 'mmproj-F16.gguf'),
            '--alias', family, '--host', '127.0.0.1', '--port', '8080', '--ctx-size', str(context),
            '--n-gpu-layers', '99', '--parallel', '1', '--threads', '4', '--jinja']


def start_server(binary, model_root, family, out, *, context=16384):
    args = server_arguments(binary, model_root, family, context=context)
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = '0'
    # These directories contain only copied, manifest-verified runtime files.
    # Prefer matchedCUDA12.8 libraries to unrelated imageCUDA13 defaults.
    runtime=Path(binary).resolve().parent
    library_dirs=sorted({str(path.parent) for path in runtime.rglob('*') if '.so' in path.name and path.is_file()})
    env['LD_LIBRARY_PATH']=os.pathsep.join([str(runtime),*library_dirs])
    env.pop('LD_PRELOAD',None)
    help_result = subprocess.run([str(binary), '--help'], capture_output=True, text=True, timeout=20,env=env)
    if help_result.returncode:
        raise RuntimeError('Verified runtime dependency/help admission failed')
    help_text = help_result.stdout + help_result.stderr
    if '--fit' in help_text:
        args += ['--fit', 'off']
    if '--flash-attn' in help_text:
        args += ['--flash-attn', 'off']
    log = (out / f'{family}-server.log').open('w')
    process = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=env)
    started = time.monotonic()
    try:
        while time.monotonic() - started < 100:
            if process.poll() is not None:
                raise RuntimeError(f'{family} server exited during loading')
            try:
                if local_json('/health', timeout=2).get('status') == 'ok':
                    return process, log, {'load_seconds': time.monotonic() - started, 'arguments': args,
                                         'trusted_library_directories':[str(runtime),*library_dirs]}
            except Exception:
                pass
            time.sleep(1)
        raise RuntimeError('Model server did not become ready inside load budget')
    except BaseException:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)
        log.close()
        raise


def stop_server(process, log):
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10)
    log.close()


def image_and_native_tool_smoke(family):
    from PIL import Image, ImageDraw, ImageFont
    tool = {'type': 'function', 'function': {'name': 'report_visible_label', 'description': 'Report exactly the label visible in the image.',
            'parameters': {'type': 'object', 'properties': {'label': {'type': 'string'}}, 'required': ['label'], 'additionalProperties': False}}}
    rows = []
    for expected in ('PP7', 'PP9'):
        image = Image.new('RGB', (256, 128), 'white')
        draw = ImageDraw.Draw(image)
        font = ImageFont.truetype(os.environ['PLANPROOF_FREE_FONT_PATH'], 56)
        draw.text((32, 28), expected, font=font, fill='black')
        buffer = BytesIO()
        image.save(buffer, format='PNG')
        url = 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()
        body = {'model': family, 'messages': [{'role': 'user', 'content': [
            {'type': 'text', 'text': 'Read the label visible in the image. Call report_visible_label with exactly that label.'},
            {'type': 'image_url', 'image_url': {'url': url}}]}], 'tools': [tool],
            'tool_choice': {'type': 'function', 'function': {'name': 'report_visible_label'}},
            'max_tokens': 256, 'temperature': 0, 'chat_template_kwargs': {'enable_thinking': False}}
        started = time.monotonic()
        response = local_json('/v1/chat/completions', body, timeout=70)
        message = response['choices'][0]['message']
        calls = message.get('tool_calls', [])
        valid = len(calls) == 1 and calls[0].get('function', {}).get('name') == 'report_visible_label'
        arguments = json.loads(calls[0]['function']['arguments']) if valid else {}
        rows.append({'image_sha256': __import__('hashlib').sha256(buffer.getvalue()).hexdigest(),
                     'expected': expected, 'arguments': arguments, 'native_tool': valid,
                     'correct': valid and arguments == {'label': expected}, 'usage': response.get('usage'),
                     'seconds': time.monotonic() - started, 'finish_reason': response['choices'][0].get('finish_reason')})
    return {'cases': rows, 'passed': all(row['correct'] for row in rows),
            'claim': 'Two owned image counterfactuals plus actual native tool parsing; not drawing QA accuracy'}


def preflight(out):
    remote_guard()
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    receipt = {'stage': 'gpu_runtime_preflight', 'paid_spend_eur': 0, 'qualified': False,
               'gpu_requested': True, 'allocated_devices_charged': 2, 'training_attempts': 0,
               'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    previous = signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('GPU preflight wall cap reached')))
    signal.alarm(780)
    samples = []
    stop = threading.Event()
    def sample():
        while not stop.is_set():
            try:
                samples.append({'seconds': time.monotonic() - started, 'gpus': gpu_snapshot()})
            except Exception:
                pass
            stop.wait(2)
    thread = threading.Thread(target=sample, daemon=True)
    process = log = None
    try:
        receipt['hardware'] = gpu_snapshot()
        receipt['render_font'] = prepare_font(out)
        thread.start()
        cache = mounted('free-agent-results/gguf').parent
        binary = runtime_from_cache(cache, out, receipt)
        family = 'Qwen3.5-4B'
        pin = next(m for m in json.loads((POLICY / 'runtime-pins.json').read_text())['models'] if m['family'] == family)
        model_root = cache / 'gguf' / family
        for item in pin['files']:
            path = model_root / item['filename']
            if path.stat().st_size != item['bytes'] or digest(path) != item['sha256_from_lfs_metadata']:
                raise RuntimeError('Pinned model file identity mismatch')
        process, log, receipt['server'] = start_server(binary, model_root, family, out)
        receipt['multimodal_tool_smoke'] = image_and_native_tool_smoke(family)
        if not receipt['multimodal_tool_smoke']['passed']:
            raise RuntimeError('Actual image/native-tool preflight failed')
        receipt['status'] = 'passed'
    except BaseException as exc:
        receipt.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:500])
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
        stop.set()
        if thread.is_alive():
            thread.join(timeout=4)
        if process:
            stop_server(process, log)
        receipt['elapsed_wall_seconds'] = time.monotonic() - started
        receipt['conservative_device_seconds'] = receipt['elapsed_wall_seconds'] * 2
        receipt['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        dump(out / 'gpu-memory-samples.json', samples)
        dump(out / 'receipt.json', receipt)
        print(json.dumps({k: receipt[k] for k in ('stage', 'status', 'conservative_device_seconds')}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    preflight(parser.parse_args().out)
