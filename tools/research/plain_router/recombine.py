"""Post-hoc ablation using only saved Kaggle predictions; never reads an answer key."""
import argparse
import json
import re
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("predictions", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
data = json.loads(args.predictions.read_text(encoding="utf-8"))
for old, new in zip(data["baseline"], data["candidate"], strict=True):
    assert old["question"] == new["question"]
    if old["op"] != new["op"] or old["op"] in {"clarify","unsupported"} or not old["target"]:
        continue
    name = old["target"].strip()
    match = re.search(r"(?<!\w)"+re.escape(name)+r"(?!\w)",old["question"],re.I)
    if match:
        new["target"] = match.group()
args.output.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
