"""Figure 8: majority votes of diving judges and Brier scores."""

import numpy as np
import pandas as pd

from gravattn.figstyle import (
    FROST,
    GRAPHITE,
    INK,
    MEDIUM,
    PLUM,
    STEEL,
    VIOLET,
    figure,
    panel,
    save,
)
from gravattn.paths import RESULTS


def main():
    curve = pd.read_csv(RESULTS / "judges" / "majority_curve.csv")
    brier = pd.read_csv(RESULTS / "judges" / "brier.csv")
    brier = brier[brier.scope == "disagreement"]
    fig = figure(MEDIUM, 66)
    ax = fig.subplots(1, 2, width_ratios=[1.1, 1])

    a = ax[0]
    p = np.linspace(0, 1, 101)
    a.plot(p, 3 * p**2 - 2 * p**3, color=PLUM, label="$h(p)=3p^2-2p^3$")
    a.plot(p, p, color=STEEL, ls="--", label="single-judge share $p$")
    markers = ((6, "o", FROST, -0.018), (7, "^", VIOLET, 0), (8, "s", GRAPHITE, 0.018))
    for threshold, marker, color, shift in markers:
        d = curve[curve.threshold == threshold]
        style = dict(marker=marker, ls="none", color=color, mfc="white", mew=1.2, ms=5)
        label = f"observed, score < {threshold}"
        a.plot(d.positive_of_4 / 4 + shift, d.majority_frequency, **style, label=label)
    a.set(xlabel="Share of four judges below the threshold", xticks=np.arange(0, 1.1, 0.25))
    a.set(ylabel="Confirmation by 2 of the other 3", xlim=(-0.04, 1.04), ylim=(-0.03, 1.03))
    compact = dict(handlelength=1.7, handletextpad=0.5, borderaxespad=0.2, labelspacing=0.35)
    a.legend(loc="upper left", fontsize=6.2, **compact)
    panel(a, "a", "Confirmation curve")

    a = ax[1]
    methods = (
        ("majority, posterior", PLUM, "D", "formula, Beta-binomial"),
        ("majority, plug-in", FROST, "o", "formula, plug-in"),
        ("share, posterior", STEEL, "s", "share, Beta-binomial"),
    )
    for k, (method, color, marker, label) in enumerate(methods):
        d = 1000 * brier[brier.method == method][["difference", "lo", "hi"]]
        y = np.arange(3)[::-1] + (1 - k) * 0.22
        error = [d.difference - d.lo, d.hi - d.difference]
        style = dict(fmt=marker, color=color, mfc="white" if k else color, mew=1.2, ms=4.5, lw=1.2)
        a.errorbar(d.difference, y, xerr=error, **style, label=label)
    a.axvline(0, color=INK, lw=0.8)
    a.set(yticks=[2, 1, 0], yticklabels=["score < 6", "score < 7", "score < 8"])
    a.set(xlabel="Brier score difference vs. $k$/4 (×10$^{-3}$)", ylim=(-0.5, 3.35))
    a.grid(axis="y", visible=False)
    a.legend(loc="upper left", fontsize=6.5)
    panel(a, "b", "Panels that disagree")
    save(fig, "Fig8_judge_confirmation")


if __name__ == "__main__":
    main()
