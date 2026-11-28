"""Read-only remote preflight. Never prints environment values or credentials."""
import importlib.util
import json
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET

root = Path('/srv/planproof-data/extracted/cubicasa5k/cubicasa5k')
svg = root / 'high_quality/4548/model.svg'
tree = ET.parse(svg).getroot()
print(json.dumps({
    'packages': {m: bool(importlib.util.find_spec(m)) for m in ['torch', 'ultralytics', 'onnx', 'onnxruntime', 'transformers', 'peft']},
    'svg_root': tree.attrib,
    'classes': Counter(e.get('class') for e in tree.iter() if e.get('class')),
    'transforms': list({e.get('transform') for e in tree.iter() if e.get('transform')})[:8],
    'sample_elements': [{'tag': e.tag, 'attrs': e.attrib} for e in tree.iter() if e.get('class')][:5],
    'splits': {s: len((root / (s + '.txt')).read_text().splitlines()) for s in ['train','val','test']},
}, indent=2))
