"""Deviation rates and balanced accuracy for different limits (Table A2).

    python experiments/threshold_sensitivity.py

Decisions are obtained by applying each limit to the predicted continuous measure.
"""

import pandas as pd

from gravattn.evaluation import Predictions
from gravattn.paths import results_dir
from gravattn.rules import FOOT_LIMIT, KNEE_LIMIT, is_deviation

METHODS = ("ours", "B5", "B3", "B0c", "B6")
KNEE_LIMITS = (160, 165, 170)
FOOT_LIMITS = (20, 30, 40)
CASES = [("23a", "rule", {})]
CASES += [("23b", x, {"knee": x}) for x in KNEE_LIMITS]
CASES += [("26", "rule", {}), ("50a", "rule", {})]
CASES += [("50b", x, {"knee": x}) for x in KNEE_LIMITS]
CASES += [("50c", x, {"foot": x}) for x in FOOT_LIMITS]


def balanced_accuracy(decision, truth):
    """Balanced accuracy pooled over clips, averaged over seeds (first axis)."""
    correct = (decision == truth).mean(0)
    return 0.5 * (correct[truth == 1].mean() + correct[truth == 0].mean())


def main():
    assert KNEE_LIMIT in KNEE_LIMITS and FOOT_LIMIT in FOOT_LIMITS
    rows = []
    for dataset in ("taijiquan", "karate"):
        P = Predictions(dataset)
        for code, limit, options in CASES:
            if code not in P.codes:
                continue
            r = P.code == code
            truth = is_deviation(code, P.reference[r], **options)
            share = pd.Series(truth).groupby(P.participant[r]).mean()
            row = {
                "dataset": dataset,
                "code": code,
                "limit": limit,
                "clips": int(r.sum()),
                "deviation_rate": truth.mean(),
                "participants_with_both": int(((share > 0) & (share < 1)).sum()),
            }
            if 0.02 < truth.mean() < 0.98:
                for m in METHODS:
                    decision = is_deviation(code, P.value[m][:, r], **options)
                    row[m] = balanced_accuracy(decision, truth)
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(results_dir("accuracy") / "threshold_sensitivity.csv", index=False)
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
