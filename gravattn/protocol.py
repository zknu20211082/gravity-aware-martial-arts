"""Evaluation protocol shared by all methods."""

import numpy as np

from gravattn.paths import PREDICTIONS

# Data sets: number of folds (at most one participant per fold)
FOLDS = {
    "taijiquan": 12,
    "taijiquan_tilt5": 12,
    "taijiquan_tilt10": 12,
    "taijiquan_tilt20": 12,
    "karate": 10,
}

# Tilts added to the test recordings, in degrees, and the number of horizontal axes
TILTS = [0, 1, 2, 3, 5, 7.5, 10, 15, 20, 30]
N_AZIMUTHS = 8
AZIMUTHS = 2 * np.pi * np.arange(N_AZIMUTHS) / N_AZIMUTHS

METHODS = {
    "const": "Constant (training mean)",
    "B0": "B0 rule program",
    "B0c": "B0c rule program + offset",
    "B6": "B6 descriptors + ridge",
    "B1": "B1 Transformer, raw",
    "B2": "B2 yaw augmentation",
    "B3": "B3 canonical yaw",
    "B4a": "B4a ST-GCN",
    "B4b": "B4b CTR-GCN",
    "B5": "B5 rotation-invariant",
    "ours": "Ours",
    "ours_tiltaug": "Ours + tilt augmentation",
    "ours_pre": "Ours + pretraining",
    "ours_logdist": "Ours, logarithmic distance",
    "ours_notime": "Ours, no time term",
    "ours_optical": "Ours, optical input",
    "B5_optical": "B5, optical input",
}


def participant_folds(participant, k):
    """Split participants into k folds. With k participants or fewer, leave one out."""
    names = np.unique(participant)
    if k >= len(names):
        return [[p] for p in names]
    names = np.random.default_rng(0).permutation(names)
    return [list(names[i::k]) for i in range(k)]


def save_predictions(dataset, method, value, value_tilted=None, config=None):
    """Store predictions (seed, clip, code) and (seed, tilt, azimuth, clip, code)."""
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    arrays = {"value": np.float32(value)}
    if value_tilted is not None:
        arrays["value_tilted"] = np.float32(value_tilted)
        arrays["tilts"] = np.array(TILTS[1:])
    if config is not None:
        arrays["config"] = np.array(config)
    np.savez_compressed(PREDICTIONS / f"{dataset}_{method}.npz", **arrays)


def load_predictions(dataset, method):
    with np.load(PREDICTIONS / f"{dataset}_{method}.npz") as z:
        return {k: z[k] for k in z.files}
