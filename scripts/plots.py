"""Draws the README figures from results/*.json."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import get_font_names

FONTS = get_font_names()
INK, MUTED, GRID, BLUE, ORANGE, AQUA = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": [f for f in ("Segoe UI", "Arial", "DejaVu Sans") if f in FONTS], "font.size": 11,
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
                     "grid.linewidth": 1, "axes.axisbelow": True, "ytick.major.size": 0, "savefig.dpi": 200,
                     "figure.facecolor": "white", "legend.frameon": False})
LINE = dict(linewidth=2, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5)
results = Path(__file__).resolve().parents[1] / "results"


def read(name):
    return json.loads((results / f"{name}.json").read_text())


def title(ax, head, sub):
    ax.set_title(head, loc="left", fontsize=12, fontweight="bold", color=INK, pad=24)
    ax.text(0, 1.03, sub, transform=ax.transAxes, color=MUTED, fontsize=10)


def quality():
    """One group per collection, with ColBERT's published BEIR score as a line.

    ArguAna has no line: BEIR's published ArguAna scores let each query find its own text (see the README).
    """
    rows = read("scores")["rows"]
    names = {"scifact": "SciFact", "nfcorpus": "NFCorpus", "scidocs": "SCIDOCS", "arguana": "ArguAna", "fiqa": "FiQA"}
    published = {"scifact": 0.671, "nfcorpus": 0.305, "scidocs": 0.145, "fiqa": 0.317}
    score = {(r["method"], r["dataset"]): r["ndcg10"] for r in rows if "ndcg10" in r and "probes" not in r}
    order = [d for d in names if ("late", d) in score]
    fig, ax = plt.subplots(figsize=(9, 4))
    for k, (method, label, color) in enumerate((("bm25", "BM25 (word matching)", MUTED), ("single", "One vector per text", ORANGE),
                                                ("late", "ColBERT, this repository", BLUE))):
        x = [i + (k - 1) * 0.27 for i in range(len(order))]
        values = [score[method, d] for d in order]
        ax.bar(x, values, width=0.25, color=color, label=label)
        for a, v, d in zip(x, values, order):
            top = v
            if method == "late" and d in published and abs(published[d] - v) < 0.04:
                top = max(v, published[d])  # keep the number clear of the line
            ax.text(a, top + 0.008, f"{v:.2f}".lstrip("0"), ha="center", fontsize=9)
    for i, d in enumerate(d for d in order if d in published):
        x = order.index(d)
        ax.plot([x + 0.135, x + 0.405], [published[d]] * 2, color=INK, linewidth=2,
                label="ColBERT as published in BEIR" if not i else None)
    ax.set_xticks(range(len(order)), [names[d] for d in order], color=INK)
    ax.tick_params(axis="x", length=0)
    ax.set(ylabel="nDCG@10", ylim=(0, None))
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, -0.1), ncols=4)
    title(ax, "Search quality on subjects not seen in training", "Higher is better. 1 would be a perfect ranking")
    fig.savefig(results / "quality.png", bbox_inches="tight")


def training():
    """How often each model ranks a query's own passage first among the 64 passages of its batch."""
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for kind, label, color in (("single", "One vector per text", ORANGE), ("late", "ColBERT", BLUE)):
        log = read(f"train_{kind}")["log"]
        steps, right = [r["step"] for r in log], [100 * r["right"] for r in log]
        smooth = [sum(right[max(0, i - 4):i + 1]) / len(right[max(0, i - 4):i + 1]) for i in range(len(right))]
        ax.plot(steps, smooth, color=color, linewidth=2)
        ax.text(steps[-1] + 300, smooth[-1] + (0.8 if kind == "late" else -0.8), label, color=INK, va="center", fontsize=10)
    ax.set(xlabel="Training step (32 questions each)", ylabel="Ranked first (%)", ylim=(60, 95), xlim=(0, 26_500))
    ax.set_xticks(range(0, 22_001, 5_000), [f"{s:,}" for s in range(0, 22_001, 5_000)])
    title(ax, "Learning to pick the right passage", "Share of questions whose answer scores highest among the batch's 64 passages")
    fig.savefig(results / "training.png", bbox_inches="tight")


if __name__ == "__main__":
    quality()
    training()
