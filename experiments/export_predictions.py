"""Export out-of-fold predictions and tilt errors in the form published with the paper.

    python experiments/export_predictions.py

Writes for each data set:
    results/predictions/<dataset>.csv         one row per clip and code: reference value and the
                                              predictions of every method and seed
    results/predictions/<dataset>_tilt.csv    nMAE per participant, method and added tilt
    metadata/hyperparameters.csv              depth and learning rate chosen in every fold

All further statistics are computed from these files and need neither raw data nor a GPU.
"""

import numpy as np
import pandas as pd

from gravattn.paths import METADATA, PREDICTIONS, PROCESSED, results_dir
from gravattn.protocol import FOLDS, METHODS, TILTS, load_predictions, participant_folds
from gravattn.rules import CODES, KIND


def tilt_errors(P, value, participant):
    """nMAE (tilt, participant) for gravity-dependent and joint-angle codes."""
    sd = np.array([np.nanstd(v) if np.isfinite(v).any() else np.nan for v in value.T])
    error = [np.abs(P["value"] - value).mean(0) / sd]
    error += [
        np.abs(P["value_tilted"][:, i] - value).mean((0, 1)) / sd for i in range(len(TILTS) - 1)
    ]
    out = {}
    for kind in ("gravity", "joint"):
        codes = [i for i, c in enumerate(CODES) if KIND[c] == kind]
        for p in np.unique(participant):
            for degrees, e in zip(TILTS, error):
                e = e[participant == p][:, codes]
                e = e[:, np.isfinite(e).any(0)]
                out[kind, p, degrees] = np.nanmean(e, 0).mean() if e.size else np.nan
    return out


def main():
    out = results_dir("predictions")
    configs = []
    for dataset in FOLDS:
        with np.load(PROCESSED / f"{dataset}.npz") as z:
            value, clip, participant = z["value"], z["clip"], z["participant"]
        methods = [m for m in METHODS if (PREDICTIONS / f"{dataset}_{m}.npz").exists()]
        rows, columns = np.nonzero(np.isfinite(value))
        table = {
            "clip": clip[rows],
            "participant": participant[rows],
            "code": np.array(CODES)[columns],
            "reference": value[rows, columns],
        }
        curves = []
        for m in methods:
            P = load_predictions(dataset, m)
            for s, v in enumerate(P["value"]):
                table[f"{m}_s{s}" if len(P["value"]) > 1 else m] = v[rows, columns]
            if "value_tilted" in P:
                for (kind, p, degrees), e in tilt_errors(P, value, participant).items():
                    curves.append((m, kind, p, degrees, e))
            if "config" in P and not dataset.startswith("taijiquan_tilt"):
                folds = participant_folds(participant, FOLDS[dataset])
                for f, (layers, lr) in enumerate(P["config"]):
                    configs.append((dataset, m, f, " ".join(folds[f]), int(layers), lr))
        table = pd.DataFrame(table)
        if dataset == "karate":
            table.insert(1, "kick", rows)
        table.to_csv(out / f"{dataset}.csv", index=False, float_format="%.9g")
        if curves:
            names = ["method", "kind", "participant", "tilt", "nMAE"]
            curves = pd.DataFrame(curves, columns=names)
            curves.to_csv(out / f"{dataset}_tilt.csv", index=False, float_format="%.9g")
        print(f"{dataset}: {len(table)} rows, {len(methods)} methods")
    names = ["dataset", "method", "fold", "test_participants", "layers", "learning_rate"]
    pd.DataFrame(configs, columns=names).to_csv(METADATA / "hyperparameters.csv", index=False)


if __name__ == "__main__":
    main()
