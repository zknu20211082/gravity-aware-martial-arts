"""Figure 4: attention bound, error floor and rule decisions under tilt."""

import numpy as np
import pandas as pd

from gravattn.figstyle import FROST, INK, PLUM, SILVER, STEEL, WIDE, figure, panel, save
from gravattn.paths import RESULTS

SOURCE = RESULTS / "theory"


def draw_attention(ax):
    D = pd.read_csv(SOURCE / "attention_random.csv")
    C = pd.read_csv(SOURCE / "attention_constructed.csv")
    for kind, color, marker in (("rotation", FROST, "o"), ("direction", SILVER, "s")):
        d = D[D.kind == kind]
        open_marker = dict(s=9, marker=marker, facecolor="none", edgecolor=color, lw=0.7)
        ax.scatter(d.bound, d.observed, **open_marker, label=f"{kind}, random and CMU tokens")
    style = dict(s=12, marker="D", color=PLUM, lw=0, zorder=4)
    ax.scatter(C.bound, C.observed, **style, label="adversarial pair")
    ax.plot([5e-3, 2], [5e-3, 2], color=INK, lw=1)
    text = dict(rotation=37, rotation_mode="anchor", fontsize=6.5, color=INK)
    ax.text(0.02, 0.036, "observed = bound", **text)
    ax.set(xscale="log", yscale="log", xlim=(5e-3, 2.4), ylim=(5e-4, 2.6))
    ax.set(xlabel="Bound of Proposition 2")
    ax.set(ylabel=r"Observed max$_a$ $\Vert \Delta w_a \Vert_1$")
    ax.legend(loc="lower right", handletextpad=0.2, borderpad=0.1, fontsize=6.3)
    panel(ax, "a", "Attention perturbation")


def draw_floor(ax):
    F = pd.read_csv(SOURCE / "floor.csv")
    invariant, aware = [F[F.model == m] for m in ("rotation-invariant", "gravity-aware")]
    label = "theoretical floor $v$"
    ax.plot(invariant.sigma, invariant.floor, color=INK, lw=1, zorder=1, label=label)
    style = dict(fmt="s", color=STEEL, mfc="white", mew=1.2, ms=5, label="fully rotation-invariant")
    ax.errorbar(invariant.sigma, invariant.rmse_gravity, invariant.ci_gravity, **style)
    style = dict(fmt="D", ls="-", color=PLUM, ms=4, label="gravity-aware")
    ax.errorbar(aware.sigma, aware.rmse_gravity, aware.ci_gravity, **style)
    ax.set(xlabel="SD of whole-body tilt (deg)", ylabel="RMSE of thigh elevation (deg)")
    ax.set(ylim=(0, 15), xticks=[0, 5, 10, 15, 20])
    ax.legend(loc="upper left")
    panel(ax, "b", "Error floor, synthetic poses")


def draw_decisions(ax):
    D = pd.read_csv(SOURCE / "rule_decisions.csv")
    for group, color, marker in (("Taijiquan", PLUM, "D"), ("Karate", FROST, "o")):
        d = D[D.group == group]
        ax.fill_between(d.tilt, d.lo, d.hi, color=color, alpha=0.18, lw=0)
        ax.plot(d.tilt, d.gravity, color=color, marker=marker, label=f"gravity rule, {group}")
    joint = D.groupby("tilt").joint.max()
    style = dict(color=STEEL, marker="s", ls="--", mfc="white", clip_on=False)
    ax.plot(joint.index, joint, **style, label="joint rule, both")
    ax.set(xlabel="Tilt of the recording (deg)", ylabel="Frames with a changed decision (%)")
    ax.set(ylim=(0, 35), xticks=np.arange(0, 16, 5))
    ax.legend(loc="upper left")
    panel(ax, "c", "Rule decisions, CMU data")


def main():
    fig = figure(WIDE, 62)
    ax = fig.subplots(1, 3, width_ratios=[1.05, 1, 1])
    draw_attention(ax[0])
    draw_floor(ax[1])
    draw_decisions(ax[2])
    save(fig, "Fig4_theory_checks")


if __name__ == "__main__":
    main()
