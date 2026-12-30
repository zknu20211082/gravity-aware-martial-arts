"""Figure 2: error floor of invariant predictors and attention bound under a vertical error."""

import numpy as np

from gravattn.figstyle import FROST, INK, MEDIUM, PLUM, STEEL, VIOLET, figure, panel, save
from gravattn.random_tilt import elevation_sd


def main():
    fig = figure(MEDIUM, 60)
    ax = fig.subplots(1, 2)

    a = ax[0]
    sigma = np.linspace(0, 20, 41)
    first_order = r"first order: $\sigma/\sqrt{2}$"
    a.plot(sigma, sigma / np.sqrt(2), color=INK, lw=1, ls=(0, (4, 2)), label=first_order)
    for elevation, color, ls in ((0, PLUM, "-"), (45, FROST, "-"), (70, STEEL, "--")):
        floor = [elevation_sd(elevation, s) for s in sigma]
        a.plot(sigma, floor, color=color, ls=ls, label=f"bone at {elevation}° elevation")
    a.set(xlabel=r"SD of random tilt $\sigma$ (deg)", ylabel="Error floor $v$ (deg)")
    a.set(xlim=(0, 20), ylim=(0, 18.5), xticks=[0, 5, 10, 15, 20], yticks=[0, 3, 6, 9, 12, 15])
    a.legend(loc="upper left")
    panel(a, "a", "Error floor under rotation invariance")

    a = ax[1]
    delta = np.linspace(0, 20, 81)
    styles = ((0.1, PLUM, "-"), (0.3, VIOLET, "-."), (1.0, FROST, "-"), (3.0, STEEL, "--"))
    for tau2, color, ls in styles:
        bound = 2 * np.tanh(2 * np.radians(delta) / tau2)
        a.plot(delta, bound, color=color, ls=ls, label=rf"$\tau_2={tau2:g}$")
    a.set(xlabel=r"Error of the vertical $\delta$ (deg)")
    a.set(ylabel=r"Bound on max$_a$ $\Vert\Delta w_a\Vert_1$")
    a.set(xlim=(0, 20), ylim=(0, 2.75), xticks=[0, 5, 10, 15, 20], yticks=[0, 0.5, 1, 1.5, 2])
    a.legend(loc="upper left", ncol=2, columnspacing=1.6)
    panel(a, "b", "Attention sensitivity to vertical error")
    save(fig, "Fig2_gain_and_cost")


if __name__ == "__main__":
    main()
