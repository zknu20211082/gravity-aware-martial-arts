"""Two-of-three confirmation in diving panels (Table 8, Figure 8).

    python experiments/judging_panels.py

A judge votes positive when the score is below a threshold. Four of the seven judges estimate the
probability p of a positive vote, and the other three show whether at least two vote positive. All
35 divisions of the panel are used. The main analysis is restricted to divisions in which the four
estimating judges disagree.
"""

import itertools
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import betaln

from gravattn.paths import DATA, METADATA, results_dir

SHEETS = DATA / "judges" / "MTL-AQA_dataset_release"
THRESHOLDS = (6, 7, 8)
N_JUDGES = 7
# Column of the first judge by the number of columns of a sheet. The remaining sheet has panels of
# six and five judges and is not used.
FIRST_JUDGE = {17: 10, 19: 12, 20: 12}
N_SIMULATIONS = 499
N_RESAMPLES = 10000
REFERENCE = "share"


def majority(p):
    """Probability that at least two of three independent judges vote positive."""
    return 3 * p**2 - 2 * p**3


def load_scores():
    """Scores (dives, 7), the sheet of every dive, and an overview of the sheets."""
    scores, sheets, overview = [], [], []
    for path in sorted(SHEETS.rglob("Raw_Annotations/*.xlsx")):
        table = pd.read_excel(path, header=None)
        first = FIRST_JUDGE.get(table.shape[1])
        if first is None:
            overview.append((path.stem, 0, 0))
            continue
        block = table.iloc[1:, first : first + N_JUDGES]
        block = block.apply(pd.to_numeric, errors="coerce").dropna().values.astype(float)
        valid = ((block >= 0) & (block <= 10)).all(1)
        overview.append((path.stem, len(block), int(valid.sum())))
        scores.append(block[valid])
        sheets += [path.stem] * int(valid.sum())
    names = ["sheet", "dives_with_seven_scores", "dives_used"]
    return np.concatenate(scores), np.array(sheets), pd.DataFrame(overview, columns=names)


def fit_beta_binomial(k, n):
    """Maximum-likelihood parameters of a beta-binomial distribution."""

    def negative_log_likelihood(theta):
        a, b = np.exp(theta)
        return -np.sum(betaln(k + a, n - k + b) - betaln(a, b))

    return np.exp(minimize(negative_log_likelihood, [-0.5, -0.5], method="Nelder-Mead").x)


def posterior_predictions(k, n, a, b):
    """Posterior means of the majority probability and of p after k of n positive votes."""
    A, B = a + k, b + n - k
    m1 = A / (A + B)
    m2 = m1 * (A + 1) / (A + B + 1)
    m3 = m2 * (A + 2) / (A + B + 2)
    return 3 * m2 - 2 * m3, m1


def trade_votes(M, rng, n_trades):
    """Random binary matrix with the row and column sums of M (curveball algorithm)."""
    rows = [set(np.flatnonzero(r)) for r in M]
    for _ in range(n_trades):
        i, j = rng.choice(len(rows), 2, replace=False)
        common = rows[i] & rows[j]
        a, b = list(rows[i] - common), list(rows[j] - common)
        pool = np.array(a + b, dtype=int)
        rng.shuffle(pool)
        rows[i] = common | set(pool[: len(a)].tolist())
        rows[j] = common | set(pool[len(a) :].tolist())
    out = np.zeros_like(M)
    for r, s in enumerate(rows):
        out[r, list(s)] = 1
    return out


def pair_agreement(M):
    """Number of shared positive votes for every pair of judges."""
    return (M @ M.T)[np.triu_indices(N_JUDGES, 1)].astype(float)


def rasch_test(votes, sheets, rng):
    """Conditional Monte Carlo test of independent votes given judge and dive totals.

    The statistic sums the squared standardized agreement over judge pairs and sheets.
    """
    observed, simulated = 0.0, np.zeros(N_SIMULATIONS)
    for sheet in np.unique(sheets):
        M = votes[sheets == sheet].T
        M = M[:, (M.sum(0) > 0) & (M.sum(0) < N_JUDGES)]
        if M.shape[1] < 5:
            continue
        current = trade_votes(M, rng, 300)
        draws = []
        for _ in range(N_SIMULATIONS):
            current = trade_votes(current, rng, 30)
            draws.append(pair_agreement(current))
        draws = np.array(draws)
        mean, sd = draws.mean(0), draws.std(0) + 1e-9
        observed += (((pair_agreement(M) - mean) / sd) ** 2).sum()
        simulated += (((draws - mean) / sd) ** 2).sum(1)
    p = (1 + (simulated >= observed).sum()) / (N_SIMULATIONS + 1)
    return {"statistic": observed, "expected": simulated.mean(), "p": p}


def residual_correlation(votes):
    """Mean correlation between two judges after subtracting the share of the other five."""
    out = []
    for i, j in itertools.combinations(range(N_JUDGES), 2):
        share = np.delete(votes, [i, j], axis=1).mean(1)
        m = (share > 0) & (share < 1)
        out.append(np.corrcoef(votes[m, i] - share[m], votes[m, j] - share[m])[0, 1])
    return np.mean(out)


def brier_scores(pred, outcome, mask, sheets, rng):
    """Brier scores and differences from the empirical share, resampling competition sheets."""
    names = np.unique(sheets)

    def by_sheet(v):
        return np.array([v[sheets == s].sum() for s in names])

    weight = by_sheet(mask.sum(1))
    loss = {m: by_sheet(np.where(mask, (v - outcome) ** 2, 0).sum(1)) for m, v in pred.items()}
    index = rng.integers(0, len(names), (N_RESAMPLES, len(names)))
    rows = []
    for m in pred:
        d = loss[m] - loss[REFERENCE]
        lo, hi = np.quantile(d[index].sum(1) / weight[index].sum(1), [0.025, 0.975])
        rows.append(
            {
                "method": m,
                "dives": int(mask.any(1).sum()),
                "brier": loss[m].sum() / weight.sum(),
                "difference": d.sum() / weight.sum(),
                "lo": lo,
                "hi": hi,
            }
        )
    return rows


def main():
    out = results_dir("judges")
    rng = np.random.default_rng(20261224)
    scores, sheets, overview = load_scores()
    overview.to_csv(METADATA / "judging_sheets.csv", index=False)
    info = {
        "sheets": len(np.unique(sheets)),
        "dives_with_seven_scores": int(overview.dives_with_seven_scores.sum()),
        "dives_used": len(scores),
    }
    judges = range(N_JUDGES)
    estimating = list(itertools.combinations(judges, 4))
    confirming = [[j for j in judges if j not in c] for c in estimating]
    curve, brier, dependence = [], [], []
    for threshold in THRESHOLDS:
        votes = (scores < threshold).astype(int)
        # The prior for a sheet is fitted on the other sheets
        prior = {s: fit_beta_binomial(votes[sheets != s].sum(1), 7) for s in np.unique(sheets)}
        prior = np.array([prior[s] for s in sheets])
        k = np.stack([votes[:, list(c)].sum(1) for c in estimating], 1)
        outcome = np.stack([(votes[:, c].sum(1) >= 2).astype(int) for c in confirming], 1)
        posterior_majority, posterior_share = posterior_predictions(
            k, 4, prior[:, :1], prior[:, 1:]
        )
        pred = {
            "majority, plug-in": majority(k / 4),
            "share": k / 4,
            "majority, posterior": posterior_majority,
            "share, posterior": posterior_share,
            "majority, population mean": np.full(k.shape, majority(votes.mean())),
        }
        for v in range(5):
            m = k == v
            frequency = outcome[m].mean()
            curve.append((threshold, v, int(m.any(1).sum()), int(m.sum()), frequency))
        disagree = (k >= 1) & (k <= 3)
        for scope, mask in (("disagreement", disagree), ("all", np.ones_like(disagree))):
            for row in brier_scores(pred, outcome, mask, sheets, rng):
                brier.append({"threshold": threshold, "scope": scope, **row})
        test = rasch_test(votes, sheets, rng)
        dependence.append(
            {
                "threshold": threshold,
                "unanimous": np.isin(votes.sum(1), [0, N_JUDGES]).mean(),
                **test,
                "residual_correlation": residual_correlation(votes),
            }
        )
    names = "threshold positive_of_4 dives divisions majority_frequency".split()
    curve = pd.DataFrame(curve, columns=names)
    brier, dependence = pd.DataFrame(brier), pd.DataFrame(dependence)
    curve.to_csv(out / "majority_curve.csv", index=False)
    brier.to_csv(out / "brier.csv", index=False)
    dependence.to_csv(out / "dependence.csv", index=False)
    (out / "info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(info)
    for table in (curve, brier[brier.scope == "disagreement"], dependence):
        print(table.round(4).to_string())


if __name__ == "__main__":
    main()
