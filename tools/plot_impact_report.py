"""Export measured benchmark line graphs with Matplotlib; no inference or smoothing."""

import argparse
import base64
from itertools import accumulate
import json
from pathlib import Path


VIEWS = {
    "correct": ("Correct answers across 50 questions", "Correct answers accumulated", "Planproof-Correct-Answers-Line"),
    "accuracy": ("Running accuracy across 50 questions", "Correct answers so far (%)", "Planproof-Accuracy-Line"),
    "time": ("Average response time across the question set", "Mean elapsed time so far (seconds)", "Planproof-Time-Line"),
    "usage": ("Reported Gemini token usage", "Reported Gemini tokens accumulated (millions)", "Planproof-Usage-Line"),
}
COLORS = {"direct": "#26495b", "product": "#25836c"}
LABELS = {"direct": "Gemini Carbon alone", "product": "Planproof"}


def series(data):
    rows = data["cases"]
    if not rows or [r["case"] for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("Use the complete fixed case order; do not reorder outcomes")
    result = {key: {} for key in VIEWS}
    for key in ("direct", "product"):
        correct = list(accumulate(int(row[key]["score"]["correct"]) for row in rows))
        elapsed = list(accumulate(row[key]["seconds"] for row in rows))
        tokens = list(accumulate(row[key]["usage"]["total_token_count"] for row in rows))
        if correct[-1] != data[key]["correct"] or tokens[-1] != data[key]["usage"]["total_token_count"]:
            raise ValueError("Line endpoints disagree with audited totals")
        result["correct"][key] = correct
        result["accuracy"][key] = [value / index * 100 for index, value in enumerate(correct, 1)]
        result["time"][key] = [value / index for index, value in enumerate(elapsed, 1)]
        result["usage"][key] = [value / 1_000_000 for value in tokens]
    return result


def plot(data, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                                "svg.fonttype": "none", "pdf.fonttype": 42})
    lines = series(data)
    count = len(data["cases"])
    x = list(range(1, count + 1))
    output.mkdir(parents=True, exist_ok=True)

    def chart(ax, key, *, compact=False):
        ax.set_facecolor("white")
        ax.grid(axis="y", color="#e4e9e6", linewidth=.8)
        ax.set_axisbelow(True)
        for edge in ("top", "right", "left"):
            ax.spines[edge].set_visible(False)
        ax.spines["bottom"].set_color("#d7dfda")
        ax.tick_params(length=0, pad=10, colors="#60716a", labelsize=10 if compact else 12)
        ax.set_xlim(0, count + (16 if compact else 12))
        ax.set_xticks([0, 10, 20, 30, 40, 50] if count == 50 else x)
        if key == "correct":
            ax.set_ylim(0, count)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        elif key == "accuracy":
            ax.set_ylim(0, 105)
            ax.set_yticks([0, 20, 40, 60, 80, 100])
        elif key == "time":
            ax.set_ylim(0, max(max(v) for v in lines[key].values()) * 1.2)
        else:
            ax.set_ylim(0, max(max(v) for v in lines[key].values()) * 1.18)
        for model in ("direct", "product"):
            values = lines[key][model]
            xx, yy = ([0, *x], [0, *values]) if key in {"correct", "usage"} else (x, values)
            ax.plot(xx, yy, color=COLORS[model], linewidth=2.5 if compact else 3,
                    solid_capstyle="round", label=LABELS[model])
            ax.scatter([count], [values[-1]], s=38 if compact else 65, color=COLORS[model],
                       edgecolors="white", linewidths=1.5, zorder=3)
            value = (f"{values[-1]:.0f}/{count} · {data[model]['accuracy']:.0%}" if key == "correct"
                     else f"{values[-1]:.0f}%" if key == "accuracy"
                     else f"{values[-1]:.1f}s" if key == "time" else f"{values[-1]:.3f}M")
            text = ("Planproof" if model == "product" else "Gemini alone") + "\n" + value
            ax.annotate(text, (count, values[-1]), xytext=(12, 0), textcoords="offset points",
                        color=COLORS[model], fontsize=9 if compact else 12, fontweight="bold", va="center")
        ax.set_xlabel("Questions evaluated · fixed case order", labelpad=18, color="#60716a", fontsize=10 if compact else 12)
        ax.set_ylabel(VIEWS[key][1], labelpad=14, color="#60716a", fontsize=10 if compact else 12)

    notes = {
        "correct": "All 12 gains were cases where direct Gemini returned no answer. All 27 previously correct answers are retained.",
        "accuracy": "Running percentage uses every attempted question so far; failures and abstentions count as incorrect.",
        "time": "All attempts included. On the 29 pairs where both answered, medians were 36.1s and 37.4s respectively.",
        "usage": "Not monetary cost: 20 direct failures lack returned usage. Cached tokens are included; Nemotron and GPU costs are additional.",
    }
    for key, (title, _, name) in VIEWS.items():
        fig, ax = plt.subplots(figsize=(16, 9))
        fig.patch.set_facecolor("#f8f9f5")
        fig.subplots_adjust(left=.08, right=.95, bottom=.23, top=.76)
        fig.text(.08, .93, "PLANPROOF / BENCHMARK EVIDENCE", color="#557467", fontsize=12, weight="bold")
        fig.text(.08, .85, title, color="#19342a", fontsize=27, weight="bold")
        chart(ax, key)
        ax.legend(loc="upper left", frameon=False, fontsize=11, ncol=2)
        fig.text(.08, .115, notes[key], fontsize=10.5, color="#405d50")
        fig.text(.08, .07, "Same 50 drawings, questions and frozen scoring. Historical runs with different settings and provider conditions.\n"
                 "The fixed order is not a timeline or learning curve; this is not a controlled architecture ablation.",
                 fontsize=10, color="#68786f", linespacing=1.65)
        for extension in ("png", "svg", "pdf"):
            fig.savefig(output / (name + "." + extension), dpi=200, facecolor=fig.get_facecolor())
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(18, 8.7))
    fig.patch.set_facecolor("#f8f9f5")
    fig.subplots_adjust(left=.06, right=.97, top=.72, bottom=.27, wspace=.38)
    fig.text(.06, .93, "PLANPROOF / SAME 50 DRAWING QUESTIONS", fontsize=12, color="#557467", weight="bold")
    fig.text(.06, .84, "12 more correct answers. Every attempt included.", fontsize=28, color="#19342a", weight="bold")
    for ax, key, title in zip(axes, ("correct", "time", "usage"),
                              ("Accuracy", "Response time", "Token usage · not cost")):
        chart(ax, key, compact=True)
        ax.set_title(title, loc="left", pad=18, fontsize=15, weight="bold", color="#19342a")
    fig.text(.06, .15, "27/50 → 39/50 correct. All 12 gains were previous non-answers; no previously correct answers lost.", fontsize=12, color="#405d50")
    fig.text(.06, .105, "Historical comparison: different settings, retries and provider conditions. On 29 both-answered pairs, median latency was similar (36.1s → 37.4s).", fontsize=10, color="#68786f")
    fig.text(.06, .065, "Fixed case order, not a learning curve. Token totals have missing failed-request usage; no verified monetary-cost reduction. Timing excludes upload/rendering.", fontsize=10, color="#68786f")
    for extension in ("png", "svg", "pdf"):
        fig.savefig(output / ("Planproof-Benchmark-Lines." + extension), dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    (output / "line-series.json").write_text(json.dumps({"case_order": x, "series": lines}, indent=2), encoding="utf-8")
    embedded = {key: "data:image/svg+xml;base64," + base64.b64encode((output / (view[2] + ".svg")).read_bytes()).decode()
                for key, view in VIEWS.items()}
    html = Path(__file__).with_name("impact_lines.html").read_text(encoding="utf-8")
    payload = json.dumps({"images": embedded, "views": VIEWS}).replace("<", "\\u003c")
    (output / "Planproof-Line-Graphs.html").write_text(html.replace("__LINE_DATA__", payload), encoding="utf-8")
    return {"graphs": len(VIEWS), "series_points_per_graph": count, "smoothing": False,
            "correct_endpoints": {m: lines["correct"][m][-1] for m in ("direct", "product")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(plot(json.loads(args.metrics.read_text(encoding="utf-8")), args.out)))
