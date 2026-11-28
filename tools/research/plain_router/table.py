"""Create a readable comparison from the scored Kaggle predictions."""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("scored", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
data = json.loads(args.scored.read_text(encoding="utf-8"))
labels = dict(measure_room="Fläche", locate_room="Raum zeigen", locate_text="Schrift suchen",
              clarify="Rückfrage", unsupported="außerhalb des Umfangs")

def show(record):
    parts = [labels[record["op"]], record["target"], {"m2":"m²","ft2":"ft²"}.get(record.get("unit"))]
    return " · ".join(p for p in parts if p).replace("|", "\\|").replace("\n"," ")

lines = ["# Alle 40 Kontrollfragen", "",
         "Der Haken bewertet beim bisherigen Router Aufgabe und Ziel. Beim optimierten Router gehört auch die Einheit zum Ergebnis.", "",
         "| Frage | Erwarteter Auftrag | Bisher | Optimiert |",
         "|---|---|---|---|"]
for before, after in zip(data["baseline"]["rows"], data["candidate"]["rows"], strict=True):
    key = before["key"]
    assert key == after["key"]
    cells = [key["question"], show(key),
             ("✓ " if before["op_and_target"] else "✗ ") + show(before["prediction"]),
             ("✓ " if after["full"] else "✗ ") + show(after["prediction"])]
    lines.append("| "+" | ".join(cells)+" |")
args.output.write_text("\n".join(lines)+"\n", encoding="utf-8")
