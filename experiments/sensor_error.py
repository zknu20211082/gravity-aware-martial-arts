"""Kinect errors, attention changes in trained networks and the terms of Corollary 1.

    python experiments/sensor_error.py bones
    python experiments/sensor_error.py attention
    python experiments/sensor_error.py condition

bones      Angular error of every bone and vertical misalignment (Figures 6d and A1).
attention  Change of the attention weights of the trained networks after a tilt of the input,
           compared with Proposition 2.
condition  r0 and L for the network trained on optical data, and errors of B5 (Table 6).
"""

import argparse

import numpy as np
import pandas as pd

from gravattn.evaluation import Predictions
from gravattn.geometry import BONE_NAMES
from gravattn.paths import RESULTS, results_dir
from gravattn.rules import CODES, KIND


def rms(x):
    return np.sqrt(np.nanmean(x**2))


def run_bones():
    A = pd.read_csv(RESULTS / "quality_control" / "alignment.csv")
    labels = pd.read_csv(RESULTS / "quality_control" / "labels.csv")
    A = A[A["clip"].isin(labels["clip"])]
    rows = [(b, A[f"median {b}"].median(), A[f"p95 {b}"].median()) for b in BONE_NAMES]
    rows.append(("vertical", A.tilt.median(), A.tilt.quantile(0.95)))
    table = pd.DataFrame(rows, columns=["quantity", "median", "p95"])
    table.to_csv(results_dir("sensor") / "bone_errors.csv", index=False)
    sessions = A.groupby("session").tilt.quantile([0.05, 0.5, 0.95]).unstack()
    sessions.columns = ["p05", "median", "p95"]
    sessions.sort_values("median").to_csv(results_dir("sensor") / "session_tilt.csv")
    print(f"{len(A)} clips, {len(sessions)} sessions")
    print(table.round(1).to_string())


def run_attention(clips_per_model=32):
    import torch

    from gravattn.networks import average_pairs
    from gravattn.training import ClipData, load_models, tilt_matrix

    data = ClipData("taijiquan")
    rng = np.random.default_rng(0)
    rows = []
    for fold, seed, model, checkpoint in load_models("taijiquan", "ours"):
        if seed != 0:
            continue
        index = rng.permutation(data.select(checkpoint["test"]))[:clips_per_model]
        X = data.X[torch.tensor(index, device=data.X.device)]

        def distances(X):
            return model.distances(model.features(average_pairs(X))[1])

        before = distances(X)
        for degrees in (1, 2, 5, 10, 15):
            R = tilt_matrix(degrees, rng.uniform(0, 2 * np.pi))
            after = distances(X @ R.T)
            for layer, block in enumerate(model.blocks):
                with torch.no_grad():
                    change = (block.weights(*before) - block.weights(*after)).abs().sum(-1)
                for head, tau2 in enumerate(torch.exp(block.log_tau2).tolist()):
                    c = change[:, head]
                    limit = 2 * np.tanh(2 * np.radians(degrees) / tau2)
                    observed = (float(c.max()), float(c.median()))
                    rows.append((fold, layer, head, tau2, degrees, *observed, limit))
    names = "fold layer head tau2 tilt observed_max observed_median bound".split()
    table = pd.DataFrame(rows, columns=names)
    table.to_csv(results_dir("sensor") / "attention_trained.csv", index=False)
    ratio = table.observed_max / table.bound
    print(f"{len(table)} combinations, largest ratio to the bound {ratio.max():.2f}")
    print(f"tau2 between {table.tau2.min():.2f} and {table.tau2.max():.2f}")
    print(table.groupby("tilt").observed_median.median().round(3).to_string())


def optical_models(method, data):
    """Out-of-fold predictions of models trained on optical data, for every input in data."""
    from gravattn.training import load_models, predict

    first = next(iter(data.values()))
    pred = {}
    for _, seed, model, c in load_models("taijiquan", method):
        index = first.select(c["test"])
        for name, d in data.items():
            pred.setdefault((name, seed), np.full(first.value.shape, np.nan))
            pred[name, seed][index] = predict(d, model, c["mean"], c["sd"], index)
    n_seeds = len(pred) // len(data)
    return {name: np.stack([pred[name, s] for s in range(n_seeds)]) for name in data}


def run_condition():
    from gravattn.training import ClipData

    data = {"kinect": ClipData("taijiquan"), "optical": ClipData("taijiquan", optical=True)}
    value = data["kinect"].value
    ours = optical_models("ours_optical", data)
    invariant = optical_models("B5_optical", data)
    P = Predictions("taijiquan")
    rows = []
    for i, code in enumerate(CODES):
        r0 = rms(ours["optical"][..., i] - value[:, i])
        L = rms(ours["kinect"][..., i] - ours["optical"][..., i])
        rows.append(
            {
                "code": code,
                "kind": KIND[code],
                "sd": np.nanstd(value[:, i]),
                "r0": r0,
                "L": L,
                "r0_plus_L": r0 + L,
                "B5_optical_input": rms(invariant["optical"][..., i] - value[:, i]),
                "ours_sensor_input": P.rmse("ours", code),
                "B5_sensor_input": P.rmse("B5", code),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(results_dir("sensor") / "condition.csv", index=False)
    print(table.round(2).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    steps = {"bones": run_bones, "attention": run_attention, "condition": run_condition}
    parser.add_argument("step", choices=list(steps))
    steps[parser.parse_args().step]()
