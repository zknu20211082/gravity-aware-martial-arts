"""Train the networks with held-out participants.

    python experiments/train.py taijiquan ours B5 B3 --save-models
    python experiments/train.py taijiquan ours_tiltaug ours_pre ours_logdist ours_notime
    python experiments/train.py taijiquan_tilt10 ours B5 B3 --seeds 3 --config-from taijiquan

Depth and learning rate are chosen for each fold with one inner split of the training
participants. Variants of a method use the values chosen for the parent method in the same fold.
Out-of-fold predictions for the original and the tilted test recordings are written to
outputs/predictions.
"""

import argparse
import itertools
import time

import numpy as np

from gravattn.paths import MODELS
from gravattn.protocol import (
    AZIMUTHS,
    FOLDS,
    TILTS,
    load_predictions,
    participant_folds,
    save_predictions,
)
from gravattn.training import ClipData, fit, predict, save_model, tilt_matrix

LAYERS, LEARNING_RATES = (2, 3), (1e-3, 3e-3)
PARENT = {
    "ours_pre": "ours",
    "ours_tiltaug": "ours",
    "ours_logdist": "ours",
    "ours_notime": "ours",
    "ours_optical": "ours",
    "B5_optical": "B5",
}


def normalized_error(pred, value, sd):
    """Mean absolute error in units of sd, averaged over the available codes."""
    e = np.abs(pred - value) / sd
    e = e[:, np.isfinite(e).any(0)]
    return np.nanmean(np.nanmean(e, 0))


def inner_split(data, participants, fold):
    """Clips for training and validation. A fifth of the participants (at least three) validate."""
    rng = np.random.default_rng(100 + fold)
    validation = rng.permutation(participants)[: max(3, len(participants) // 5)]
    return data.select(np.setdiff1d(participants, validation)), data.select(validation)


def select_config(data, method, participants, fold, epochs):
    """Best (layers, learning rate) on the inner split."""
    train, valid = inner_split(data, participants, fold)
    scores = {}
    for layers, lr in itertools.product(LAYERS, LEARNING_RATES):
        model, mean, sd = fit(data, method, train, layers, lr, seed=0, epochs=epochs)
        pred = predict(data, model, mean, sd, valid)
        scores[layers, lr] = normalized_error(pred, data.value[valid], sd)
    return min(scores, key=scores.get)


def cross_validate(dataset, method, args):
    data = ClipData(dataset, optical=method.endswith("optical"))
    N, C = data.value.shape
    folds = participant_folds(data.participant, FOLDS[dataset])
    tilts = [] if args.no_tilt else TILTS[1:]
    value = np.full((args.seeds, N, C), np.nan, np.float32)
    tilted = np.full((args.seeds, len(tilts), len(AZIMUTHS), N, C), np.nan, np.float32)
    given = None
    if method in PARENT or args.config_from:
        given = load_predictions(args.config_from or dataset, PARENT.get(method, method))["config"]
    configs = []
    start = time.time()
    for f, test in enumerate(folds):
        rest = np.setdiff1d(data.participant, test)
        if given is None:
            layers, lr = select_config(data, method, rest, f, args.epochs)
        else:
            layers, lr = int(given[f][0]), float(given[f][1])
        configs.append((layers, lr))
        train_index, test_index = data.select(rest), data.select(test)
        for s in range(args.seeds):
            model, mean, sd = fit(data, method, train_index, layers, lr, s, args.epochs)
            value[s, test_index] = predict(data, model, mean, sd, test_index)
            for i, degrees in enumerate(tilts):
                for j, azimuth in enumerate(AZIMUTHS):
                    R = tilt_matrix(degrees, azimuth)
                    tilted[s, i, j, test_index] = predict(data, model, mean, sd, test_index, R)
            if args.save_models:
                path = MODELS / f"{dataset}_{method}_f{f}_s{s}.pt"
                save_model(path, model, layers, mean, sd, test)
        minutes = (time.time() - start) / 60
        print(
            f"{dataset} {method}: fold {f + 1}/{len(folds)}, layers {layers}, lr {lr}, "
            f"{minutes:.1f} min",
            flush=True,
        )
    save_predictions(dataset, method, value, tilted if tilts else None, configs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=list(FOLDS))
    parser.add_argument("methods", nargs="+")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--no-tilt", action="store_true", help="skip the tilted test recordings")
    parser.add_argument("--save-models", action="store_true")
    parser.add_argument("--config-from", metavar="DATASET", help="use the settings chosen there")
    args = parser.parse_args()
    for method in args.methods:
        cross_validate(args.dataset, method, args)


if __name__ == "__main__":
    main()
