"""Figure style: Arial, purple and grey palette, 190 / 140 / 85 mm width, PDF and 600 dpi PNG."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gravattn.paths import FIGURES

FROST, DEEP, LAVENDER, LILAC = "#8D83B8", "#5D527D", "#B7AED3", "#CFC8E1"
SILVER, PALE, SNOW, GRAPHITE = "#A8ADB6", "#D4D7DE", "#ECEBF1", "#4C4D5B"
INK, PLUM, VIOLET, STEEL = "#2E2A3D", "#3F2A66", "#7B62AE", "#7A808C"

# Colour, marker and line style of a method in all figures
METHOD_STYLE = {
    "ours": dict(color=PLUM, marker="D", ls="-"),
    "ours_tiltaug": dict(color=FROST, marker="o", ls="-"),
    "B3": dict(color=VIOLET, marker="^", ls="-."),
    "B5": dict(color=STEEL, marker="s", ls="--"),
    "B6": dict(color=GRAPHITE, marker="v", ls=":"),
}

MM = 1 / 25.4
WIDE, MEDIUM, NARROW = 190, 140, 85

plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 7.5,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": GRAPHITE,
        "xtick.color": GRAPHITE,
        "ytick.color": GRAPHITE,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": PALE,
        "grid.linewidth": 0.5,
        "grid.linestyle": (0, (3, 2)),
        "lines.linewidth": 1.4,
        "lines.markersize": 4.2,
        "legend.frameon": False,
        "figure.dpi": 120,
        "savefig.dpi": 600,
    }
)


def figure(width_mm, height_mm):
    return plt.figure(figsize=(width_mm * MM, height_mm * MM), layout="constrained")


def panel(ax, letter, title):
    """Panel letter in a filled badge, followed by the title."""
    ax.set_title("     " + title, loc="left", x=0, pad=7, fontweight="bold", color=INK)
    ax.annotate(
        letter,
        xy=(0, 1),
        xycoords="axes fraction",
        xytext=(4.2, 10.2),
        textcoords="offset points",
        ha="center",
        va="center",
        fontsize=8,
        fontweight="bold",
        color="white",
        bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.25", fc=FROST, ec="none"),
        annotation_clip=False,
    )


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf")
    fig.savefig(FIGURES / f"{name}.png", dpi=600)
    plt.close(fig)
