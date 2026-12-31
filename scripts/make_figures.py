"""Draw the README figure from results/evaluation.json.

Run: python scripts/make_figures.py (needs matplotlib).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BLUE, GREY = "#257de0", "#c4c4c4"
INK, MUTED = "#191919", "#666666"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK})


def main():
    data = json.loads((ROOT / "results" / "evaluation.json").read_text())
    names = {"majority_class": "always \"did not survive\"", "sex_only": "sex only",
             "model": "class, sex, age, family, fare"}

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    y = range(len(names))[::-1]
    for ax, key, title in zip(axes, ["accuracy", "roc_auc"], ["Accuracy", "ROC AUC"],
                              strict=True):
        values = [data[name][key] for name in names]
        ax.barh(list(y), values, height=0.6,
                color=[BLUE if name == "model" else GREY for name in names])
        for yi, value in zip(y, values, strict=True):
            ax.text(value + 0.01, yi, f"{value:.3f}", va="center", fontsize=10)
        ax.set_xlim(0, 1)
        ax.set_xticks([])
        ax.set_title(title, loc="left", fontsize=11)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_yticks(list(y), list(names.values()))
    fig.suptitle("Over sex alone, more features add little accuracy but rank passengers better",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(w_pad=3)
    out = ROOT / "docs" / "evaluation.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=160, facecolor="white")


if __name__ == "__main__":
    main()
