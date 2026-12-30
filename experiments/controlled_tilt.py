"""Errors after random rotations of the reference movement (Figure 6c, Section 7.3).

    python experiments/controlled_tilt.py

Errors are divided by the SD of the original reference values, so that the unit is the same at
every tilt scale. The first three seeds are used throughout. The predicted error of B5 combines
its error without tilt and the rotation-induced SD in quadrature for each code and then averages
over the codes.
"""

import numpy as np
import pandas as pd

from gravattn.evaluation import Predictions
from gravattn.paths import results_dir
from gravattn.statistics import contrast

SIGMAS = (0, 5, 10, 20)
METHODS = ("ours", "B5", "B3", "B6", "B0c", "const")
CODES_BY_KIND = {"gravity": ["23a", "26", "50a"], "joint": ["23b", "50b"]}
N_SEEDS, N_RESAMPLES = 3, 4000


def dataset(sigma):
    return f"taijiquan_tilt{sigma}" if sigma else "taijiquan"


def sums_of_squares(P, method, codes):
    """Squared errors averaged over seeds, summed per participant and code, and clip counts."""
    squared = ((P.value[method] - P.reference) ** 2).mean(0)
    total, count = np.zeros((2, len(P.participants), len(codes)))
    for j, c in enumerate(codes):
        for i, p in enumerate(P.participants):
            rows = (P.code == c) & (P.participant == p)
            total[i, j], count[i, j] = squared[rows].sum(), rows.sum()
    return total, count


def pooled_rmse(total, count, index):
    return np.sqrt(total[index].sum(0) / np.maximum(count[index].sum(0), 1))


def main():
    out = results_dir("controlled_tilt")
    codes = CODES_BY_KIND["gravity"]
    reference_sd = Predictions("taijiquan").sd
    sd = np.array([reference_sd[c] for c in codes])
    rotation_sd = pd.read_csv(out / "rotation_sd.csv").set_index(["sigma", "code"]).rotation_sd
    rng = np.random.default_rng(0)
    rows, code_rows, tests, untilted = [], [], [], {}
    for sigma in SIGMAS:
        P = Predictions(dataset(sigma), N_SEEDS)
        P.sd = reference_sd
        floor = rotation_sd[sigma][codes].values if sigma else np.zeros(len(codes))
        for m in METHODS:
            total, count = sums_of_squares(P, m, codes)
            n = len(P.participants)
            rmse = pooled_rmse(total, count, np.arange(n))
            resampled = [
                (pooled_rmse(total, count, rng.integers(0, n, n)) / sd).mean()
                for _ in range(N_RESAMPLES)
            ]
            lo, hi = np.quantile(resampled, [0.025, 0.975])
            untilted.setdefault(m, rmse / sd)
            predicted = np.sqrt(untilted[m] ** 2 + (floor / sd) ** 2).mean()
            level = (floor / sd).mean()
            rows.append((sigma, m, (rmse / sd).mean(), lo, hi, level, predicted))
            code_rows += [(sigma, m, c, e, v) for c, e, v in zip(codes, rmse, floor)]
        nmae = {(m, k): P.participant_nmae(m, c) for m in METHODS for k, c in CODES_BY_KIND.items()}
        for m in ("ours", "B3", "B6"):
            gravity, joint = [nmae["B5", k] - nmae[m, k] for k in CODES_BY_KIND]
            for name, d in (
                ("gravity", gravity),
                ("joint", joint),
                ("interaction", gravity - joint),
            ):
                tests.append({"sigma": sigma, "method": m, **contrast(name, d)})
    names = "sigma method nRMSE lo hi floor predicted".split()
    table = pd.DataFrame(rows, columns=names)
    table.to_csv(out / "errors.csv", index=False)
    names = "sigma method code RMSE floor".split()
    pd.DataFrame(code_rows, columns=names).to_csv(out / "errors_by_code.csv", index=False)
    tests = pd.DataFrame(tests)
    tests.to_csv(out / "contrasts.csv", index=False)
    print(table.round(3).to_string())
    print(tests[tests.method == "ours"].round(4).to_string())


if __name__ == "__main__":
    main()
