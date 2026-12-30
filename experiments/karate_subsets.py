"""Karate analysis with training sets of 11 athletes.

    python experiments/karate_subsets.py train
    python experiments/karate_subsets.py export
    python experiments/karate_subsets.py summary

Thirty-six athletes are divided at random into three groups of 12. Within each group the
gravity-aware model and B5 are evaluated by leave-one-athlete-out cross-validation. Sixty epochs
give about as many gradient updates as the analysis of the full data set.
"""

import argparse

import numpy as np
import pandas as pd

from gravattn.evaluation import Predictions
from gravattn.paths import PREDICTIONS, PROCESSED, results_dir
from gravattn.protocol import FOLDS, load_predictions, participant_folds
from gravattn.rules import CODES
from gravattn.statistics import contrast

N_GROUPS, GROUP_SIZE = 3, 12
N_SEEDS, EPOCHS = 3, 60
METHODS = ("ours", "B5")


def athlete_groups(participant):
    order = np.random.default_rng(12).permutation(np.unique(participant))
    return [order[GROUP_SIZE * k : GROUP_SIZE * (k + 1)] for k in range(N_GROUPS)]


def train():
    from gravattn.training import ClipData, fit, predict

    data = ClipData("karate")
    folds = participant_folds(data.participant, FOLDS["karate"])
    for method in METHODS:
        config = load_predictions("karate", method)["config"]
        value = np.full((N_SEEDS,) + data.value.shape, np.nan, np.float32)
        for group in athlete_groups(data.participant):
            for athlete in group:
                # Settings of the full analysis, which were chosen without this athlete
                fold = next(i for i, f in enumerate(folds) if athlete in f)
                layers, lr = int(config[fold][0]), float(config[fold][1])
                train_index = data.select(np.setdiff1d(group, athlete))
                test_index = data.select(athlete)
                for seed in range(N_SEEDS):
                    model, mean, sd = fit(data, method, train_index, layers, lr, seed, EPOCHS)
                    value[seed, test_index] = predict(data, model, mean, sd, test_index)
            print(f"{method}: group of {group[0]} done", flush=True)
        np.savez_compressed(PREDICTIONS / f"karate_subsets_{method}.npz", value=value)


def export():
    """Write the predictions in the form published with the paper."""
    with np.load(PROCESSED / "karate.npz") as z:
        value, clip, participant = z["value"], z["clip"], z["participant"]
    selected = np.isin(participant, np.concatenate(athlete_groups(participant)))
    rows, columns = np.nonzero(np.isfinite(value) & selected[:, None])
    table = {"clip": clip[rows], "kick": rows, "participant": participant[rows]}
    table.update(code=np.array(CODES)[columns], reference=value[rows, columns])
    for method in METHODS:
        with np.load(PREDICTIONS / f"karate_subsets_{method}.npz") as z:
            for seed, v in enumerate(z["value"]):
                table[f"{method}_s{seed}"] = v[rows, columns]
    path = results_dir("predictions") / "karate_subsets.csv"
    pd.DataFrame(table).to_csv(path, index=False, float_format="%.9g")


def summary():
    P, full = Predictions("karate_subsets"), Predictions("karate")
    P.sd = full.sd  # normalization of the full analysis
    P.participants = np.concatenate(athlete_groups(full.participants))
    nmae = {
        (m, k): P.participant_nmae(m, P.codes_of(k)) for m in METHODS for k in ("gravity", "joint")
    }
    gravity, joint = [nmae["B5", k] - nmae["ours", k] for k in ("gravity", "joint")]
    table = pd.DataFrame(
        [
            contrast("interaction", gravity - joint),
            contrast("B5 - ours, gravity", gravity),
            contrast("B5 - ours, joint", joint),
        ]
    )
    table.to_csv(results_dir("accuracy") / "karate_subsets_contrasts.csv", index=False)
    print({f"{m}, {k}": round(v.mean(), 3) for (m, k), v in nmae.items()})
    print(table.round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["train", "export", "summary"])
    {"train": train, "export": export, "summary": summary}[parser.parse_args().step]()
