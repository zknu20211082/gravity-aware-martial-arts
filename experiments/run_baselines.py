"""Predictions of the methods without a network: training mean, B0, B0c and B6.

    python experiments/run_baselines.py taijiquan
    python experiments/run_baselines.py karate
    python experiments/run_baselines.py taijiquan_tilt5 taijiquan_tilt10 taijiquan_tilt20
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from gravattn.baselines import (
    descriptors,
    kick_rule_program,
    ridge_baseline,
    rule_program,
    tilted_descriptors,
    tilted_rule_program,
)
from gravattn.geometry import tilt
from gravattn.paths import PROCESSED, RESULTS
from gravattn.protocol import AZIMUTHS, FOLDS, TILTS, participant_folds, save_predictions
from gravattn.random_tilt import in_kinect_frame, sample_tilts
from gravattn.rules import CODES
from gravattn.umons import load_kinect, participants


def load(dataset):
    with np.load(PROCESSED / f"{dataset}.npz") as z:
        data = {k: z[k] for k in z.files}
    folds = participant_folds(data["participant"], FOLDS[dataset])
    fold_of = {p: f for f, group in enumerate(folds) for p in group}
    data["fold"] = np.array([fold_of[p] for p in data["participant"]])
    return data


def training_mean(data):
    """Mean of the training participants for each code and technique."""
    value, technique, fold = data["value"], data["technique"], data["fold"]
    out = np.full(value.shape, np.nan, np.float32)
    for f in np.unique(fold):
        for t in np.unique(technique):
            test = (fold == f) & (technique == t)
            train = value[(fold != f) & (technique == t)]
            known = np.isfinite(train).any(0) if len(train) else np.zeros(len(CODES), bool)
            out[np.ix_(test, known)] = np.nanmean(train[:, known], 0)
    return out


def add_offset(rule, tilted, data):
    """Subtract the median error of the rule program on the training participants."""
    value, fold = data["value"], data["fold"]
    error = value - rule
    rule = rule.copy()
    tilted = None if tilted is None else tilted.copy()
    known = np.isfinite(value).any(0)
    for f in np.unique(fold):
        test = np.flatnonzero(fold == f)
        for c in np.flatnonzero(known):
            offset = np.nanmedian(error[fold != f, c])
            rule[test, c] += offset
            if tilted is not None:
                tilted[:, :, test, c] += offset
    return rule, tilted


def taijiquan_rules(data, workers):
    """Rule program at every tilt, computed from the original Kinect recordings."""
    kinect, people = load_kinect(), participants()
    clips = [
        (kinect[c][0], f"G{c[10:12]}", 10 * people.height[c[:3]]) for c in map(str, data["clip"])
    ]
    n_parts = 30
    out = np.empty((len(TILTS), len(AZIMUTHS), len(clips), len(CODES)), np.float32)
    with ProcessPoolExecutor(workers) as pool:
        parts = pool.map(tilted_rule_program, [clips[i::n_parts] for i in range(n_parts)])
        for i, part in enumerate(parts):
            out[:, :, i::n_parts] = part
    return out[0, 0], out[1:]


def controlled_rules(sigma, data):
    """Rule program after the random rotation of the recording used in build_tilted.py."""
    kinect, people = load_kinect(), participants()
    alignment = pd.read_csv(RESULTS / "quality_control" / "alignment.csv").set_index("clip")
    clips = [str(c) for c in data["clip"]]
    angles, azimuths = sample_tilts(sigma, len(clips))
    out = np.empty((len(clips), len(CODES)))
    for n, c in enumerate(clips):
        R = in_kinect_frame(tilt(angles[n], azimuths[n : n + 1])[0], alignment.yaw[c])
        x = kinect[c][0].astype(float) @ R.T
        out[n] = rule_program(x, f"G{c[10:12]}", 10 * people.height[c[:3]])
    return out


def run(dataset, workers):
    data = load(dataset)
    X = data["X"].astype(float)
    if dataset == "karate":
        rule = kick_rule_program(X)
        tilted = np.stack(
            [[kick_rule_program(X @ R.T) for R in tilt(d, AZIMUTHS)] for d in TILTS[1:]]
        )
    elif dataset == "taijiquan":
        rule, tilted = taijiquan_rules(data, workers)
    else:
        rule, tilted = controlled_rules(float(dataset.removeprefix("taijiquan_tilt")), data), None

    save_predictions(dataset, "const", training_mean(data)[None])
    if tilted is not None:
        save_predictions(dataset, "B0", rule[None], tilted[None])
    shifted, shifted_tilted = add_offset(rule, tilted, data)
    if tilted is None:
        save_predictions(dataset, "B0c", shifted[None])
    else:
        save_predictions(dataset, "B0c", shifted[None], shifted_tilted[None])

    F_tilted = None if tilted is None else tilted_descriptors(X)
    pred, pred_tilted = ridge_baseline(
        descriptors(X),
        np.nan_to_num(rule),
        data["value"],
        data["fold"],
        data["technique"],
        F_tilted,
        None if tilted is None else np.nan_to_num(tilted),
    )
    if tilted is None:
        save_predictions(dataset, "B6", pred[None])
    else:
        save_predictions(dataset, "B6", pred[None], pred_tilted[None])
    print(f"{dataset}: done", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="+", choices=list(FOLDS))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    for dataset in args.datasets:
        run(dataset, args.workers)


if __name__ == "__main__":
    main()
