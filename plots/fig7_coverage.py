"""Figure 7: coverage and width of prediction intervals for new participants."""

import numpy as np
import pandas as pd

from gravattn.figstyle import FROST, INK, MEDIUM, PLUM, STEEL, figure, panel, save
from gravattn.paths import RESULTS

SCHEMES = {
    "A": (STEEL, "s", "clips split at random (A)"),
    "B": (FROST, "o", "people split, clips pooled (B)"),
    "C": (PLUM, "D", "people split, hierarchical (C)"),
}


def main():
    S = pd.read_csv(RESULTS / "coverage" / "summary.csv").set_index(["data", "scheme"])
    names = list(S.index.unique("data"))
    ticks = [n.replace(", ", "\n") for n in names]
    fig = figure(MEDIUM, 64)
    ax = fig.subplots(1, 2, width_ratios=[1.35, 1])
    for i, name in enumerate(names):
        nominal = 100 * S.nominal[name, "A"]
        ax[0].plot([i - 0.42, i + 0.42], [nominal] * 2, color=INK, lw=1, ls=(0, (4, 2)))
        for k, (scheme, (color, marker, label)) in enumerate(SCHEMES.items()):
            r = S.loc[(name, scheme)]
            error = [[100 * (r.coverage - r.lo)], [100 * (r.hi - r.coverage)]]
            style = dict(fmt=marker, color=color, ms=5, lw=1.3, label=None if i else label)
            ax[0].errorbar([i + (k - 1) * 0.24], [100 * r.coverage], yerr=error, **style)

            x = i + (k - 1) * 0.26
            width = r.median_half_width / S.median_half_width[name, "B"]
            ax[1].bar(x, width, 0.22, color=color)
            ax[1].text(x, width + 0.03, f"{width:.2f}", ha="center", fontsize=6.5)
    bottom = np.floor(10 * S.lo.min()) * 10
    ax[0].set(ylabel="Coverage for new people (%)", xlim=(-0.55, len(names) - 0.45))
    ax[0].set(ylim=(bottom - 2, 124), yticks=np.arange(bottom, 101, 10))
    ax[0].legend(loc="upper left")
    ax[1].axhline(1, color=INK, lw=0.7)
    ax[1].set(ylabel="Half-width relative to B")
    for a in ax:
        a.set(xticks=range(len(names)), xticklabels=ticks)
        a.grid(axis="x", visible=False)
    panel(ax[0], "a", "Coverage")
    panel(ax[1], "b", "Interval width")
    save(fig, "Fig7_coverage")


if __name__ == "__main__":
    main()
