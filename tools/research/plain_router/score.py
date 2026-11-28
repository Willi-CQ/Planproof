"""Score a finished Kaggle run offline, without executing the model."""
import argparse
import csv
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("phase", choices=("dev", "test", "confirm"))
parser.add_argument("predictions", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
with (root / "cases.tsv").open(encoding="utf-8", newline="") as file:
    keys = [r for r in csv.DictReader(file, delimiter="\t") if r["split"] == args.phase]
if args.phase == "confirm":
    with (root / "confirmation.tsv").open(encoding="utf-8",newline="") as file:
        keys = list(csv.DictReader(file,delimiter="\t"))
predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
assert predictions["adapter_sha256"] == "339f25e2827b8c6b08af56ec38b29a4a64df30ce7cea64304e3d258566135ac0"

def norm(value):
    return unicodedata.normalize("NFC", value).strip().casefold() if value else None

def score(name):
    rows = []
    for key, pred in zip(keys, predictions[name], strict=True):
        assert key["question"] == pred["question"]
        op_ok = key["op"] == pred["op"]
        target = norm(pred["target"])
        in_question = not target or bool(re.search(r"(?<!\w)" + re.escape(target) + r"(?!\w)", norm(key["question"])))
        exact = op_ok and target == norm(key["target"]) and in_question
        full = exact and pred.get("unit") == (key["unit"] or None) if name == "candidate" else None
        rows.append(dict(key=key, prediction=pred, op_ok=op_ok, op_and_target=exact, full=full))
    metrics = {}
    for lang in ("all", "de", "en"):
        subset = [r for r in rows if lang == "all" or r["key"]["lang"] == lang]
        metrics[lang] = dict(n=len(subset), op=sum(r["op_ok"] for r in subset),
                             op_and_target=sum(r["op_and_target"] for r in subset))
        if name == "candidate":
            metrics[lang]["full"] = sum(r["full"] for r in subset)
    guarded = [r for r in rows if r["key"]["op"] in {"clarify","unsupported"}]
    metrics["guarded"] = dict(correct=sum(r["op_and_target"] for r in guarded), n=len(guarded))
    metrics["wrong_choices"] = dict(Counter(r["key"]["op"]+" -> "+r["prediction"]["op"]
                                            for r in rows if not r["op_ok"]))
    return {"metrics":metrics,"rows":rows}

report = {name: score(name) for name in (("baseline","candidate") if args.phase != "dev" else ("baseline",))}
if args.phase != "dev":
    m = report["candidate"]["metrics"]
    report["gate_passed"] = (m["all"]["full"] >= 36 and all(m[lang]["full"] >= 17 for lang in ("de","en"))
                             and m["guarded"]["correct"] == m["guarded"]["n"]
                             and m["all"]["op_and_target"] >= report["baseline"]["metrics"]["all"]["op_and_target"])
args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
print(json.dumps({k:v["metrics"] if isinstance(v,dict) else v for k,v in report.items()}, indent=2))
