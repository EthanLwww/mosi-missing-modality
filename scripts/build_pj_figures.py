"""Render compact evidence charts for the course report from final metrics."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results" / "mvp"
LABELS = {
    "text": "Text only", "audio": "Audio only", "vision": "Vision only",
    "concat": "Concatenation", "concat_dropout": "Concat + MD",
    "gated_no_dropout": "Gated (no MD)", "gated": "Gated + MD",
    "train_median": "Training median",
}


def main():
    rows = json.loads((RUN / "summary.json").read_text(encoding="utf-8"))
    indexed = {(r["model"], r["condition"]): r for r in rows}
    methods = list(LABELS)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    values = [indexed[m, "complete"]["mae_mean"] for m in methods]
    std = [indexed[m, "complete"]["mae_std"] for m in methods]
    colors = ["#B9C7CE"] * len(methods)
    colors[0], colors[6] = "#5589AD", "#24715C"
    positions = np.arange(len(methods))
    ax.barh(positions, values, xerr=std, color=colors, height=.66, capsize=3)
    ax.set_yticks(positions, [LABELS[m] for m in methods])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.72)
    ax.set_xlabel("Test MAE (lower is better)")
    ax.set_title("Complete inputs: 686 test clips", loc="left", fontsize=15, pad=12)
    ax.xaxis.grid(True, alpha=.18)
    ax.set_axisbelow(True)
    for p, v, s in zip(positions, values, std):
        ax.text(v+s+.025, p, f"{v:.3f}", va="center", fontsize=13)
    fig.savefig(RUN / "figures" / "pj_full_mae.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.1), layout="constrained")
    rates = [0, .1, .3, .5, .7]
    conditions = ["complete", "random_0.1", "random_0.3", "random_0.5", "random_0.7"]
    styles = {"text": ("#5589AD", "--", "o"), "concat": ("#B3654D", ":", "s"), "concat_dropout": ("#8A72AE", "-.", "^"), "gated": ("#24715C", "-", "D")}
    for m, (color, style, marker) in styles.items():
        y = np.asarray([indexed[m,c]["mae_mean"] for c in conditions])
        s = np.asarray([indexed[m,c]["mae_std"] for c in conditions])
        ax.plot(rates, y, color=color, linestyle=style, marker=marker, lw=2, label=LABELS[m])
        ax.fill_between(rates, y-s, y+s, color=color, alpha=.10)
    ax.axhline(indexed["train_median", "complete"]["mae_mean"], color="#888888", linestyle="--", lw=1, label="Training-median reference")
    ax.set_xticks(rates, [f"{r:.0%}" for r in rates])
    ax.set_xlabel("Independent missing probability per modality")
    ax.set_ylabel("Test MAE (lower is better)")
    ax.set_title("Fixed test clips and shared missingness masks", loc="left", fontsize=15, pad=12)
    ax.grid(alpha=.2)
    ax.legend(loc="upper left", fontsize=13, frameon=False)
    fig.savefig(RUN / "figures" / "pj_missing_mae.png", dpi=220)
    plt.close(fig)
    print("Saved two report charts from final summary.json")


if __name__ == "__main__":
    main()
