"""Figure A1: angular error of the Kinect bone directions."""

import numpy as np
import pandas as pd

from gravattn.figstyle import FROST, LILAC, NARROW, PLUM, figure, save
from gravattn.paths import RESULTS


def main():
    R = pd.read_csv(RESULTS / "sensor" / "bone_errors.csv")
    R = R[R.quantity != "vertical"].sort_values("median")
    names = R.quantity.str.replace(r"^L ", "left ", regex=True)
    names = names.str.replace(r"^R ", "right ", regex=True)
    y = np.arange(len(R))
    fig = figure(NARROW, 66)
    ax = fig.subplots()
    ax.hlines(y, R["median"], R.p95, color=LILAC, lw=2.2)
    ax.scatter(R["median"], y, marker="D", s=18, color=PLUM, zorder=3, label="median")
    end = dict(marker="|", s=40, color=FROST, zorder=3, lw=1.6)
    ax.scatter(R.p95, y, **end, label="95th percentile")
    ax.set(yticks=y, yticklabels=names, xlabel=r"Error of bone direction $\varepsilon$ (deg)")
    ax.set(xlim=(0, None), ylim=(-0.7, len(R) - 0.3))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    save(fig, "FigA1_bone_errors")


if __name__ == "__main__":
    main()
