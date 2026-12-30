"""Figure 6: effects of tilted test recordings, tilted training data and measured sensor tilt."""

import json

import numpy as np
import pandas as pd

from gravattn.figstyle import (
    DEEP,
    FROST,
    GRAPHITE,
    INK,
    LILAC,
    METHOD_STYLE,
    PLUM,
    SNOW,
    WIDE,
    figure,
    panel,
    save,
)
from gravattn.paths import RESULTS

LABELS = {
    "ours": "ours",
    "B5": "B5 rotation-invariant",
    "B3": "B3 canonical yaw",
    "B6": "B6 ridge",
    "ours_tiltaug": "ours + tilt augmentation",
}


def style(method):
    main = method in ("ours", "B5")
    color = METHOD_STYLE[method]["color"]
    fill = "white" if method in ("B5", "B6") else color
    out = dict(METHOD_STYLE[method], mfc=fill, mew=1, label=LABELS[method])
    out.update(lw=1.8 if main else 1.2, zorder=5 if main else 3)
    return out


def draw_curves(ax, dataset, sensor_tilt, ylim):
    T = pd.read_csv(RESULTS / "accuracy" / f"{dataset}_tilt.csv")
    for m in ("B5", "B3", "B6", "ours_tiltaug", "ours"):
        d = T[(T.method == m) & (T.kind == "gravity")]
        if len(d):
            ax.plot(d.tilt, d.nMAE, **style(m))
    ax.axvspan(*sensor_tilt, color=LILAC, alpha=0.45, lw=0, zorder=0)
    text = dict(ha="center", va="top", fontsize=6.8, color=DEEP)
    ax.text(np.mean(sensor_tilt), ylim[1] - 0.012, "sensor tilt", **text)
    ax.set(xlabel="Added tilt of the test recording (deg)", ylabel="nMAE, gravity codes")
    ax.set(xlim=(-0.8, 30.8), ylim=ylim, xticks=[0, 5, 10, 15, 20, 30])


def mark_critical(ax, x, height, color):
    ax.axvline(x, ymax=height, color=color, lw=0.9, ls=":")


def label_critical(ax, x, height, text, va="center"):
    lo, hi = ax.get_ylim()
    y = lo + (height - 0.025) * (hi - lo)
    ax.text(x + 0.4, y, text, fontsize=6.8, va=va, linespacing=1.3)


def critical_tilts(dataset):
    path = RESULTS / "accuracy" / f"{dataset}_critical_tilt.json"
    values = json.loads(path.read_text(encoding="utf-8"))
    return {m: v["critical_tilt"] for m, v in values.items()}


def draw_controlled(ax):
    Q = pd.read_csv(RESULTS / "controlled_tilt" / "errors.csv")
    b5 = Q[Q.method == "B5"]
    ax.fill_between(b5.sigma, 0, b5.floor, color=SNOW, lw=0, zorder=0)
    ax.plot(b5.sigma, b5.floor, color=GRAPHITE, lw=1.1, zorder=2)
    ax.text(14.5, 0.30, "below lower bound", fontsize=6.8, ha="left", va="center")
    dotted = dict(color=INK, lw=1, ls=(0, (1, 1.5)), zorder=4)
    ax.plot(b5.sigma, b5.predicted, **dotted, label="B5, quadrature estimate")
    for m, shift in (("B5", 0.12), ("B3", -0.3), ("B6", 0.3), ("ours", -0.12)):
        d = Q[Q.method == m]
        error = [d.nRMSE - d.lo, d.hi - d.nRMSE]
        ax.errorbar(d.sigma + shift, d.nRMSE, yerr=error, elinewidth=0.8, **style(m))
    ax.set(xlabel=r"Spread $\sigma$ of the controlled tilt (deg)")
    ax.set(ylabel="RMSE / SD, codes 23a, 26, 50a", xticks=b5.sigma, xlim=(-0.9, 20.9))
    ax.set_ylim(0, None)
    ax.legend(loc="upper left", ncol=2, columnspacing=1.4)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.22)


def draw_sessions(ax, clips):
    S = pd.read_csv(RESULTS / "sensor" / "session_tilt.csv")
    error = [S["median"] - S.p05, S.p95 - S["median"]]
    marks = dict(fmt="o", color=FROST, ms=3.6, lw=1.1)
    ax.errorbar(S["median"], np.arange(len(S)), xerr=error, **marks)
    ax.set(yticks=[], ylabel=f"Recording sessions (n = {len(S)})")
    ax.set(xlabel=r"Error of the vertical $\delta$ (deg)")
    ax.set_xlim(0, max(6, clips.tilt.quantile(0.99) * 1.1))
    ax.grid(axis="y", visible=False)


def main():
    quality = RESULTS / "quality_control"
    clips = pd.read_csv(quality / "alignment.csv")
    clips = clips[clips["clip"].isin(pd.read_csv(quality / "labels.csv")["clip"])]
    sensor_tilt = clips.tilt.quantile([0.05, 0.95]).values

    fig = figure(WIDE, 122)
    ax = fig.subplots(2, 2)

    draw_curves(ax[0, 0], "taijiquan", sensor_tilt, (0.46, 1.34))
    x = critical_tilts("taijiquan")["B6"]
    mark_critical(ax[0, 0], x, 0.50, GRAPHITE)
    label_critical(ax[0, 0], x, 0.50, rf"$\delta^*$ B6: {x:.1f}°")
    ax[0, 0].legend(loc="upper left", bbox_to_anchor=(0.255, 1.02))
    panel(ax[0, 0], "a", "Tilted test recordings, Taijiquan")

    draw_curves(ax[0, 1], "karate", sensor_tilt, (0.18, 1.40))
    ax[0, 1].set_yticks(np.arange(2, 15, 2) / 10)
    x = critical_tilts("karate")
    mark_critical(ax[0, 1], x["B6"], 0.66, GRAPHITE)
    mark_critical(ax[0, 1], x["B3"], 0.66, METHOD_STYLE["B3"]["color"])
    mark_critical(ax[0, 1], x["ours"], 0.95, PLUM)
    both = rf"$\delta^*$ B3: {x['B3']:.1f}°" + "\n" + rf"$\delta^*$ B6: {x['B6']:.1f}°"
    label_critical(ax[0, 1], x["B6"], 0.66, both, va="top")
    label_critical(ax[0, 1], x["ours"], 0.95, rf"$\delta^*$ ours: {x['ours']:.1f}°")
    panel(ax[0, 1], "b", "Tilted test recordings, karate")

    draw_controlled(ax[1, 0])
    panel(ax[1, 0], "c", "Models trained on tilted performances")
    draw_sessions(ax[1, 1], clips)
    panel(ax[1, 1], "d", "Measured tilt of the depth camera")
    save(fig, "Fig6_critical_tilt")


if __name__ == "__main__":
    main()
