"""Figure 5: normalized errors of all methods and participant-level contrasts."""

import numpy as np
import pandas as pd

from gravattn.figstyle import INK, PALE, PLUM, SILVER, STEEL, WIDE, figure, panel, save
from gravattn.paths import RESULTS

SOURCE = RESULTS / "accuracy"
LABELS = {
    "ours": "Ours",
    "ours_tiltaug": "Ours + tilt aug.",
    "const": "Training mean",
    "B0": "B0 rule program",
    "B0c": "B0c rules + offset",
    "B1": "B1 raw",
    "B2": "B2 yaw aug.",
    "B3": "B3 canonical yaw",
    "B4a": "B4a ST-GCN",
    "B4b": "B4b CTR-GCN",
    "B5": "B5 rotation-invariant",
    "B6": "B6 ridge",
}


def draw_methods(ax):
    S = pd.read_csv(SOURCE / "taijiquan_summary.csv").set_index("method")
    order = sorted(LABELS, key=lambda m: -S.gravity[m])
    S = S.loc[order]
    y = np.arange(len(order))
    styles = (
        ("gravity", 0.16, dict(fmt="D", color=PLUM, mec=PLUM, mfc=PLUM)),
        ("joint", -0.16, dict(fmt="s", color=SILVER, mec=STEEL, mfc="white")),
    )
    for kind, shift, style in styles:
        v = S[kind]
        error = [v - S[f"{kind}_lo"], S[f"{kind}_hi"] - v]
        ax.errorbar(
            v, y + shift, xerr=error, **style, mew=1.1, ms=4.4, lw=1.2, label=f"{kind} codes"
        )
    ax.set(yticks=y, yticklabels=[LABELS[m] for m in order], ylim=(-0.6, len(order) + 0.5))
    ax.set(xlabel="Normalized error, nMAE (lower is better)")
    for tick, m in zip(ax.get_yticklabels(), order):
        tick.set_fontweight("bold" if m in ("ours", "B5") else "normal")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper right", ncol=2, columnspacing=1.2, handletextpad=0.3)
    panel(ax, "a", "All methods, Taijiquan")


def draw_participants(ax, dataset, letter, title):
    D = pd.read_csv(SOURCE / f"{dataset}_participants.csv")
    T = pd.read_csv(SOURCE / f"{dataset}_contrasts.csv").set_index("contrast")
    gravity, joint = [D[f"B5|{k}"] - D[f"ours|{k}"] for k in ("gravity", "joint")]
    for pair in zip(gravity, joint):
        ax.plot([0, 1], pair, color=PALE, lw=0.8, zorder=1)
    n = len(D)
    ax.scatter(np.zeros(n), gravity, marker="D", s=16, color=PLUM, zorder=3, lw=0)
    open_marker = dict(marker="s", s=16, facecolor="white", edgecolor=STEEL, lw=1.1)
    ax.scatter(np.ones(n), joint, **open_marker, zorder=3)
    ax.axhline(0, color=INK, lw=0.8)
    for x, kind in ((-0.28, "gravity"), (1.28, "joint")):
        r = T.loc[f"B5 - ours, {kind}"]
        error = [[r["mean"] - r.lo], [r.hi - r["mean"]]]
        style = dict(fmt="_", color=INK, ms=9, mew=1.6, lw=1.4, zorder=4)
        ax.errorbar([x], [r["mean"]], yerr=error, **style)
    lo, hi = min(gravity.min(), joint.min(), 0), max(gravity.max(), joint.max())
    ax.set(xlim=(-0.55, 1.55), ylim=(lo - 0.08 * (hi - lo), hi + 0.24 * (hi - lo)))
    ax.set(xticks=[0, 1], xticklabels=["gravity codes", "joint codes"])
    ax.set(ylabel="nMAE of B5 minus ours")
    r = T.loc["interaction"]
    p = "P < 0.0001" if r.p < 1e-4 else f"P = {r.p:.3f}"
    text = f"interaction {r['mean']:.3f} [{r.lo:.3f}, {r.hi:.3f}]\n{p}, n = {int(r.n)}"
    box = dict(facecolor="white", edgecolor="none", pad=1.0)
    place = dict(transform=ax.transAxes, ha="center", va="top", fontsize=6.8, bbox=box)
    ax.text(0.5, 0.985, text.replace("-", "−"), **place)
    ax.grid(axis="x", visible=False)
    panel(ax, letter, title)


def main():
    fig = figure(WIDE, 74)
    ax = fig.subplots(1, 3, width_ratios=[1.25, 0.95, 0.95])
    draw_methods(ax[0])
    draw_participants(ax[1], "taijiquan", "b", "Per person, Taijiquan")
    draw_participants(ax[2], "karate", "c", "Per person, karate")
    save(fig, "Fig5_main_comparison")


if __name__ == "__main__":
    main()
