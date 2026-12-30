"""Side views of the selected frames for visual inspection.

    python data_prep/check_frames.py --clips 10
"""

import argparse

import numpy as np
import pandas as pd

from gravattn.figstyle import DEEP, LAVENDER, SILVER, plt
from gravattn.paths import results_dir
from gravattn.rules import from_optical, heading
from gravattn.umons import load_optical, participants

ROWS = [
    ("G11", "23a"),
    ("G09", "26"),
    ("G08", "50a"),
    ("G10", "50a"),
    ("G12", "50a"),
    ("G13", "50a"),
]


def draw(ax, rec, frame, leg):
    forward = heading(rec, frame)
    points = {
        k: np.array([v[frame] @ forward, v[frame][2]]) for k, v in rec.items() if k != "stature"
    }
    x0 = points["PELVIS"][0]

    def line(keys, **style):
        z = np.array([points[k] for k in keys])
        ax.plot(z[:, 0] - x0, z[:, 1], **style)

    for s, color in (("L", DEEP), ("R", SILVER)):
        width = 2.2 if s == leg else 1.2
        lower = ["PELVIS", f"HIP_{s}", f"KNE_{s}", f"ANK_{s}", f"HEEL_{s}", f"TOE_{s}"]
        upper = ["NECK", f"SHO_{s}", f"ELB_{s}", f"WRI_{s}"]
        for chain in (lower, upper):
            line(chain, color=color, marker="o", ms=2, lw=width)
    line(["PELVIS", "NECK", "HEAD"], color="black", lw=1.5)
    path = (rec["COM"] - rec["PELVIS"][frame]) @ forward
    ax.plot(path, rec["COM"][:, 2], color=LAVENDER, lw=0.8)
    ax.axhline(0, color="0.7", lw=0.6)
    ax.set(xlim=(-900, 900), ylim=(-60, 1900), aspect="equal")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clips", type=int, default=10, help="clips per technique")
    args = parser.parse_args()
    out = results_dir("quality_control")
    labels = pd.read_csv(out / "labels.csv", dtype={"code": str})
    names, optical = load_optical()
    people = participants()
    rng = np.random.default_rng(3)
    size = (1.9 * args.clips, 2.3 * len(ROWS))
    fig, axes = plt.subplots(len(ROWS), args.clips, figsize=size, squeeze=False)
    for row, (technique, code) in zip(axes, ROWS):
        q = labels[(labels.technique == technique) & (labels.code == code)]
        q = q.iloc[rng.permutation(len(q))[: args.clips]]
        for ax in row:
            ax.axis("off")
        for ax, r in zip(row, q.itertuples()):
            stature = 10 * people.height[r.participant]
            draw(ax, from_optical(optical[r.clip][0], names, stature), r.frame, r.leg)
            ax.set_title(f"{r.clip}\n{code} = {r.value:.0f}, t = {r.time:.2f}", fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "selected_frames.png", dpi=110)


if __name__ == "__main__":
    main()
