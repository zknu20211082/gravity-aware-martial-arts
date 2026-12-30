"""Figure 9: agreement of generated explanations with the measurements."""

import numpy as np
import pandas as pd

from gravattn.figstyle import FROST, MEDIUM, PLUM, STEEL, figure, panel, save
from gravattn.paths import RESULTS

CONDITIONS = {
    "name": "name only",
    "evidence": "evidence\nin prompt",
    "constrained": "constrained",
}
MODELS = {
    "qwen-9b": (PLUM, "D", "Qwen3.5-9B"),
    "qwen-vl-2b": (FROST, "o", "Qwen3-VL-2B"),
}
MEASURES = {
    "numbers_supported": "Numbers agree",
    "wrong_direction": "Wrong direction",
    "wrong_criterion": "Wrong criterion",
    "unsupported_code": "No support",
}


def main():
    S = pd.read_csv(RESULTS / "explanations" / "summary.csv")
    S = S[S.lang == "both"].set_index(["model", "condition"])
    fig = figure(MEDIUM, 62)
    axes = fig.subplots(1, len(MEASURES), sharey=True)
    for ax, letter, (measure, title) in zip(axes, "abcd", MEASURES.items()):
        for i, (model, (color, marker, label)) in enumerate(MODELS.items()):
            for x, condition in enumerate(CONDITIONS):
                r = 100 * S.loc[(model, condition), [measure, f"{measure}_lo", f"{measure}_hi"]]
                value, lo, hi = r.astype(float)
                if np.isfinite(value):
                    error = [[max(0, value - lo)], [max(0, hi - value)]]
                    style = dict(fmt=marker, color=color, ms=4.6, lw=1.2)
                    style["label"] = label if x == 1 else None
                    ax.errorbar([x + (i - 0.5) * 0.24], [value], yerr=error, **style)
                elif i == 0:
                    ax.text(x - 0.12, 8, "n/a", ha="center", fontsize=6.5, color=STEEL)
        ax.set(xticks=range(3), xlim=(-0.5, 2.5), ylim=(-4, 104))
        rotated = dict(rotation=40, ha="right", rotation_mode="anchor", fontsize=6.6)
        ax.set_xticklabels(CONDITIONS.values(), **rotated)
        ax.grid(axis="x", visible=False)
        panel(ax, letter, title)
    axes[0].set_ylabel("Share (%)")
    axes[2].legend(loc="upper left", borderaxespad=0.2)
    save(fig, "Fig9_explanations")


if __name__ == "__main__":
    main()
