"""Coverage of prediction intervals for new participants (Table 7, Figure 7).

    python experiments/coverage.py taijiquan_ridge
    python experiments/coverage.py taijiquan_network --part 0 --parts 2
    python experiments/coverage.py karate
    python experiments/coverage.py summary

Scheme A divides clips at random, so that participants contribute to training and calibration.
Scheme B divides participants and pools the calibration clips. Scheme C divides participants and
uses hierarchical conformal prediction.
"""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from gravattn.baselines import N_TECHNIQUES, descriptors, ridge_predict
from gravattn.intervals import hierarchical, pooled
from gravattn.paths import METADATA, PROCESSED, results_dir
from gravattn.rules import CODES
from gravattn.statistics import N_BOOTSTRAP

N_TRAIN = 7  # Taijiquan practitioners for training, four remain for calibration
KARATE_SPLIT = (19, 31)  # 19 athletes for training, 12 for calibration, 6 for testing
ALPHA = {"taijiquan": 0.2, "karate": 0.1}
RIDGE_PENALTY = {"taijiquan": 300.0, "karate": 1000.0}


def score(record, schemes, residual, group, test_residual, test_participant, alpha):
    """Coverage of every test participant for the given schemes."""
    rows = []
    for scheme in schemes:
        if scheme == "C":
            half_width = hierarchical(residual, group, alpha)
        else:
            half_width = pooled(residual, alpha)
        for p in np.unique(test_participant):
            covered = test_residual[test_participant == p] <= half_width
            rows.append(
                {
                    **record,
                    "scheme": scheme,
                    "participant": p,
                    "coverage": covered.mean(),
                    "half_width": half_width,
                    "clips": len(covered),
                }
            )
    return rows


def evaluate_splits(predict, y, participant, train, calibration, test, rng, record, alpha):
    """Schemes B and C on the given split, and scheme A after mixing the clips.

    predict(train, index) returns predictions for the clips in index.
    """
    mixed = rng.permutation(np.r_[train, calibration])
    splits = (("BC", train, calibration), ("A", mixed[: len(train)], mixed[len(train) :]))
    rows = []
    for schemes, tr, ca in splits:
        index = np.r_[ca, test]
        residual = np.abs(predict(tr, index) - y[index])
        n = len(ca)
        rows += score(
            record,
            schemes,
            residual[:n],
            participant[ca],
            residual[n:],
            participant[test],
            alpha,
        )
    return rows


def run_taijiquan_ridge(repeats=60):
    with np.load(PROCESSED / "taijiquan.npz") as z:
        value, rule, participant = z["value"], np.nan_to_num(z["kinect_value"]), z["participant"]
        F = descriptors(z["X"].astype(float))
        F = np.concatenate([F, np.eye(N_TECHNIQUES)[z["technique"]]], 1)
    names = np.unique(participant)
    rng = np.random.default_rng(0)
    rows = []
    for repeat in range(repeats):
        for held_out in names:
            rest = rng.permutation(names[names != held_out])
            for c, code in enumerate(CODES):
                known = np.isfinite(value[:, c])
                test = np.flatnonzero(known & (participant == held_out))
                if not len(test):
                    continue
                train = np.flatnonzero(known & np.isin(participant, rest[:N_TRAIN]))
                calibration = np.flatnonzero(known & np.isin(participant, rest[N_TRAIN:]))
                y = value[:, c] / value[known, c].std()
                G = np.column_stack([F, rule[:, c]])

                def predict(tr, index, G=G, y=y):
                    return ridge_predict(G, y, tr, index, RIDGE_PENALTY["taijiquan"])

                rows += evaluate_splits(
                    predict,
                    y,
                    participant,
                    train,
                    calibration,
                    test,
                    rng,
                    {"repeat": repeat, "code": code},
                    ALPHA["taijiquan"],
                )
    pd.DataFrame(rows).to_csv(results_dir("coverage") / "taijiquan_ridge.csv", index=False)


def run_taijiquan_network(part, parts, repeats=5, epochs=20):
    """Gravity-aware network with the settings chosen most often in the main analysis."""
    from gravattn.protocol import load_predictions
    from gravattn.training import ClipData, fit, predict

    data = ClipData("taijiquan")
    participant, names = data.participant, np.unique(data.participant)
    configs = load_predictions("taijiquan", "ours")["config"]
    unique, counts = np.unique(configs, axis=0, return_counts=True)
    layers, lr = int(unique[counts.argmax()][0]), float(unique[counts.argmax()][1])
    sd = np.nanstd(data.value, 0)
    jobs = [(repeat, p) for repeat in range(repeats) for p in names][part::parts]
    rows = []
    for repeat, held_out in jobs:
        rng = np.random.default_rng(1000 * repeat + int(held_out[1:]))
        rest = rng.permutation(names[names != held_out])
        test = data.select(held_out)
        train, calibration = data.select(rest[:N_TRAIN]), data.select(rest[N_TRAIN:])
        mixed = rng.permutation(np.r_[train, calibration])
        splits = (("BC", train, calibration), ("A", mixed[: len(train)], mixed[len(train) :]))
        for schemes, tr, ca in splits:
            model, mean, scale = fit(data, "ours", tr, layers, lr, seed=repeat, epochs=epochs)
            index = np.r_[ca, test]
            residual = np.abs(predict(data, model, mean, scale, index) - data.value[index]) / sd
            for c, code in enumerate(CODES):
                r, r_test = residual[: len(ca), c], residual[len(ca) :, c]
                i, j = np.isfinite(r), np.isfinite(r_test)
                if i.any() and j.any():
                    record = {"repeat": repeat, "code": code}
                    groups = participant[ca][i], participant[test][j]
                    rows += score(
                        record, schemes, r[i], groups[0], r_test[j], groups[1], ALPHA["taijiquan"]
                    )
        print(f"repeat {repeat}, {held_out}", flush=True)
    path = results_dir("coverage") / f"taijiquan_network_{part}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)


def run_karate(repeats=200):
    athletes = pd.read_csv(METADATA / "karate_athletes.csv").set_index("participant")
    with np.load(PROCESSED / "karate_kicks.npz") as z:
        participant = z["participant"]
        labels = [z["technique"] == "S04"]
        labels += [z["condition"] == c for c in ("E01", "E02", "E03")]
        F = np.column_stack([descriptors(z["X"].astype(float)), *labels])
    y = athletes.grade[participant].values.astype(float)
    names = np.unique(participant)

    def predict(train, index):
        return ridge_predict(F, y, train, index, RIDGE_PENALTY["karate"])

    rng = np.random.default_rng(0)
    rows = []
    for repeat in range(repeats):
        parts = np.split(rng.permutation(names), KARATE_SPLIT)
        split = [np.flatnonzero(np.isin(participant, p)) for p in parts]
        record = {"repeat": repeat}
        rows += evaluate_splits(predict, y, participant, *split, rng, record, ALPHA["karate"])
    pd.DataFrame(rows).to_csv(results_dir("coverage") / "karate.csv", index=False)
    grade_and_age(predict, participant, athletes)


def grade_and_age(predict, participant, athletes):
    """Rank correlations between predicted grade, recorded grade and age."""
    names = np.unique(participant)
    pred = np.array(
        [
            predict(np.flatnonzero(participant != p), np.flatnonzero(participant == p)).mean()
            for p in names
        ]
    )
    grade, age = athletes.grade[names].values, athletes.age[names].values

    def residual_rank(a, b):
        a, b = rankdata(a), rankdata(b)
        return a - np.polyval(np.polyfit(b, a, 1), b)

    rows = []
    for group, m in (("all", age > 0), ("under 18", age < 18), ("adult", age >= 18)):
        partial = np.corrcoef(
            residual_rank(pred[m], age[m]), residual_rank(grade[m].astype(float), age[m])
        )[0, 1]
        rows.append(
            {
                "group": group,
                "athletes": int(m.sum()),
                "grade_and_age": spearmanr(grade[m], age[m])[0],
                "prediction_and_grade": spearmanr(pred[m], grade[m])[0],
                "prediction_and_grade_given_age": partial,
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(results_dir("coverage") / "karate_grade_and_age.csv", index=False)
    print(table.round(3).to_string())


def run_summary():
    out = results_dir("coverage")
    sources = {
        "Taijiquan, ridge": [out / "taijiquan_ridge.csv"],
        "Taijiquan, ours": sorted(out.glob("taijiquan_network_*.csv")),
        "Karate grade, ridge": [out / "karate.csv"],
    }
    rng = np.random.default_rng(1)
    rows = []
    for name, paths in sources.items():
        table = pd.concat([pd.read_csv(p) for p in paths])
        nominal = 1 - ALPHA["karate" if name.startswith("Karate") else "taijiquan"]
        for scheme in "ABC":
            d = table[table.scheme == scheme]
            c = d.groupby("participant").coverage.mean()
            resampled = c.values[rng.integers(0, len(c), (N_BOOTSTRAP, len(c)))].mean(1)
            lo, hi = np.quantile(resampled, [0.025, 0.975])
            width = d.half_width.replace(np.inf, np.nan).median()
            rows.append((name, scheme, nominal, c.mean(), lo, hi, c.min(), width, len(c)))
    names = "data scheme nominal coverage lo hi minimum median_half_width participants".split()
    table = pd.DataFrame(rows, columns=names)
    table.to_csv(out / "summary.csv", index=False)
    print(table.round(3).to_string())


def main():
    parser = argparse.ArgumentParser()
    steps = ["taijiquan_ridge", "taijiquan_network", "karate", "summary"]
    parser.add_argument("step", choices=steps)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1, help="number of parallel runs")
    args = parser.parse_args()
    if args.step == "taijiquan_network":
        run_taijiquan_network(args.part, args.parts)
    else:
        {"taijiquan_ridge": run_taijiquan_ridge, "karate": run_karate, "summary": run_summary}[
            args.step
        ]()


if __name__ == "__main__":
    main()
