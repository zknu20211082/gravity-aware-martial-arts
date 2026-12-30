"""Validation error after 20 and 40 training epochs (Section 6.2).

    python experiments/training_length.py

Networks with two layers are trained in every second Taijiquan fold on the inner split that is also
used to choose the hyperparameters. The better of the two learning rates counts for each length.
"""

import argparse

import numpy as np
import pandas as pd
from train import LEARNING_RATES, inner_split, normalized_error

from gravattn.paths import results_dir
from gravattn.protocol import FOLDS, participant_folds
from gravattn.training import ClipData, fit, predict

METHODS = ("ours", "B5", "B3")
EPOCHS = (20, 40)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("methods", nargs="*", default=METHODS)
    methods = parser.parse_args().methods
    data = ClipData("taijiquan")
    folds = participant_folds(data.participant, FOLDS["taijiquan"])
    out = results_dir("accuracy") / "training_length.csv"
    rows = []
    for method in methods:
        for f in range(0, len(folds), 2):
            train, valid = inner_split(data, np.setdiff1d(data.participant, folds[f]), f)
            for lr in LEARNING_RATES:
                for epochs in EPOCHS:
                    model, mean, sd = fit(data, method, train, 2, lr, seed=0, epochs=epochs)
                    pred = predict(data, model, mean, sd, valid)
                    error = normalized_error(pred, data.value[valid], sd)
                    rows.append((method, f, lr, epochs, error))
            print(f"{method}: fold {f + 1} of {len(folds)}", flush=True)
    table = pd.DataFrame(rows, columns=["method", "fold", "learning_rate", "epochs", "nMAE"])
    table.to_csv(out, index=False)
    best = table.groupby(["method", "fold", "epochs"]).nMAE.min().unstack()
    print(best.groupby("method").mean().round(3).to_string())


if __name__ == "__main__":
    main()
