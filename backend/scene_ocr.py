"""Optional pinned local Tesseract OCR; no downloads or hosted-model calls."""
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile


class OCRProtocolError(ValueError):
    """Sanitized protocol failure; never includes text from the source drawing."""


def _digest(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def _capsule(directory):
    root = Path(directory).resolve()
    manifest = root / 'capsule.json'
    if manifest.stat().st_size > 64000:
        raise ValueError('OCR capsule metadata exceeds budget')
    body = json.loads(manifest.read_text(encoding='utf-8'))
    if not isinstance(body, dict) or body.get('task') != 'drawing-ocr-v1' or body.get('engine') != 'tesseract':
        raise ValueError('Unsupported OCR capsule')
    languages = body.get('languages')
    if not isinstance(languages, list) or not 1 <= len(languages) <= 4 or any(not isinstance(lang, str) or not re.fullmatch(r'[a-z]{3}', lang) for lang in languages):
        raise ValueError('OCR languages must name one to four pinned traineddata files')
    executable = body.get('executable')
    files = body.get('files')
    if not isinstance(executable, str) or not isinstance(files, dict) or not 1 <= len(files) <= 16:
        raise ValueError('OCR capsule lacks pinned resources')
    required = {executable, *(f'tessdata/{lang}.traineddata' for lang in languages)}
    if not required <= files.keys():
        raise ValueError('OCR executable and traineddata must all be pinned')
    for relative, expected in files.items():
        if not isinstance(relative, str) or Path(relative).is_absolute() or '..' in Path(relative).parts:
            raise ValueError('OCR resource escapes capsule')
        target = (root / relative).resolve()
        if root not in target.parents or not target.is_file() or not isinstance(expected, str) or not re.fullmatch(r'[a-f0-9]{64}', expected):
            raise ValueError('OCR resource is missing or unpinned')
        if _digest(target) != expected:
            raise ValueError('OCR resource hash mismatch')
    return root, body


def recipe(directory=None):
    directory = directory or os.getenv('PLANPROOF_SCENE_OCR_CAPSULE')
    if not directory:
        return {'enabled': False}
    try:
        _, body = _capsule(directory)
        return {'enabled': True, 'engine': 'tesseract', 'languages': body['languages'], 'files': body['files']}
    except (OSError, ValueError, TypeError, KeyError):
        # The same invalid path cannot collide with a correctly configured cache.
        path = Path(directory) / 'capsule.json'
        try:
            manifest_hash = _digest(path) if path.is_file() else None
        except OSError:
            manifest_hash = None
        return {'enabled': True, 'status': 'unavailable',
                'manifest_sha256': manifest_hash}


def read(page, directory=None, runner=None):
    directory = directory or os.getenv('PLANPROOF_SCENE_OCR_CAPSULE')
    if not directory:
        return {'status': 'disabled', 'lines': [], 'reason': 'Local OCR is not configured'}
    try:
        root, body = _capsule(directory)
        with tempfile.TemporaryDirectory(prefix='planproof-ocr-') as temporary:
            source = Path(temporary) / 'source.png'
            source.write_bytes(page.png)
            command = [str(root / body['executable']), str(source), 'stdout', '--tessdata-dir', str(root / 'tessdata'),
                       '-l', '+'.join(body['languages']), '--oem', '1', '--psm', '11',
                       '-c', 'tessedit_create_txt=0', '-c', 'tessedit_create_tsv=1']
            env = {key: value for key, value in os.environ.items()
                   if not any(word in key.upper() for word in ('TOKEN', 'SECRET', 'PASSWORD', 'API_KEY'))}
            env['OMP_THREAD_LIMIT'] = '2'
            result = (runner or subprocess.run)(command, cwd=temporary, env=env, capture_output=True,
                                                text=True, timeout=30, check=False)
        if result.returncode != 0:
            raise RuntimeError('Local OCR execution failed')
        if len(result.stdout) > 2_000_000:
            raise ValueError('Local OCR output exceeds budget')
        groups = {}
        reader = csv.DictReader(io.StringIO(result.stdout), delimiter='\t', quoting=csv.QUOTE_NONE)
        required = {'level', 'page_num', 'block_num', 'par_num', 'line_num', 'word_num',
                    'left', 'top', 'width', 'height', 'conf', 'text'}
        if not reader.fieldnames or not required <= set(reader.fieldnames):
            raise OCRProtocolError('Local OCR protocol unavailable: required TSV header missing')
        rows = list(reader)
        if len(rows) > 10000:
            raise ValueError('Local OCR word budget exceeded')
        for row in rows:
            if None in row or any(row.get(field) is None for field in required):
                raise OCRProtocolError('Local OCR protocol unavailable: malformed TSV row')
            if row['level'] != '5' or not row['text'].strip():
                continue
            confidence = float(row['conf'])
            if not math.isfinite(confidence) or confidence < 70:
                continue
            x, y, width, height = (float(row[name]) for name in ('left', 'top', 'width', 'height'))
            if not all(math.isfinite(v) for v in (x, y, width, height)) or not (0 <= x < x + width <= page.width and 0 <= y < y + height <= page.height):
                raise ValueError('Local OCR returned out-of-source geometry')
            key = tuple(row[name] for name in ('page_num', 'block_num', 'par_num', 'line_num'))
            groups.setdefault(key, []).append((x, y, x + width, y + height, row['text'].strip(), confidence))
        lines = []
        for words in groups.values():
            words.sort(key=lambda word: word[0])
            box = [min(word[0] for word in words), min(word[1] for word in words),
                   max(word[2] for word in words), max(word[3] for word in words)]
            lines.append({'text': ' '.join(word[4] for word in words)[:1000],
                          'bbox': [v * 1000 / (page.width if i % 2 == 0 else page.height) for i, v in enumerate(box)],
                          'visible': True, 'ocr': True, 'confidence': min(word[5] for word in words) / 100})
        return {'status': 'partial', 'lines': lines, 'reader': 'tesseract:' + body['files'][body['executable']],
                'source_sha256': page.source_sha256, 'raster_sha256': page.raster_sha256,
                'reason': 'OCR text proposals only; low-confidence or undetected characters may be missing'}
    except OCRProtocolError as exc:
        return {'status': 'unavailable', 'lines': [], 'reason': str(exc), 'error_type': 'OCRProtocolError'}
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.TimeoutExpired) as exc:
        return {'status': 'unavailable', 'lines': [], 'reason': 'Local OCR unavailable: ' + type(exc).__name__}
