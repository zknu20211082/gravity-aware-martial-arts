"""Numerical evaluation of the theoretical results (Figure 4).

    python experiments/theory_checks.py attention
    python experiments/theory_checks.py decisions
    python experiments/theory_checks.py floor

attention  Change of attention weights under perturbed tokens and a perturbed vertical compared
           with the bound of Proposition 2, |dw|_1 <= 2 tanh(M / 2), where
               M = 8 sin(eps) / tau1 + 4 sin(eps + delta) / tau2    for rotation tokens,
               M = 4 sin(eps) / tau1 + 4 (eps + delta) / tau2       for direction tokens.
decisions  Share of frames in the CMU recordings in which a tilt changes a rule decision.
floor      Prediction error on synthetic poses with random tilt compared with the error floor.
"""

import argparse

import numpy as np
import pandas as pd

from gravattn.bvh import read_bvh
from gravattn.geometry import EZ, angle, elevation, random_rotations, rodrigues, tilt, unit
from gravattn.paths import DATA, results_dir
from gravattn.random_tilt import elevation_sd

CMU = DATA / "cmu" / "data"
TAIJIQUAN_FILES = [CMU / "012" / "12_04.bvh"]
KARATE_FILES = sorted((CMU / "135").glob("*.bvh"))
TEMPERATURES = (0.5, 1, 2, 4, 8)


def softmax(s):
    e = np.exp(s - s.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def bound(kind, eps, delta, tau1, tau2):
    if kind == "rotation":
        M = 8 * np.sin(eps) / tau1 + 4 * np.sin(eps + delta) / tau2
    else:
        M = 4 * np.sin(eps) / tau1 + 4 * (eps + delta) / tau2
    return 2 * np.tanh(M / 2)


def direction_distance(kind, R):
    """Squared distances between rotation matrices or between the directions R e_z."""
    if kind == "rotation":
        F = R.reshape(len(R), 9)
        return 6 - 2 * F @ F.T
    d = R[:, :, 2]
    return 2 - 2 * d @ d.T


def height_distance(kind, R, vertical):
    if kind == "rotation":
        u = np.einsum("nji,j->ni", R, vertical)
        return 2 - 2 * u @ u.T
    z = R[:, :, 2] @ vertical
    return (z[:, None] - z[None]) ** 2


def attention_weights(kind, R, vertical, tau1, tau2, bias):
    d1, d2 = direction_distance(kind, R), height_distance(kind, R, vertical)
    return softmax(-d1 / tau1 - d2 / tau2 + bias)


def random_tokens(rng):
    """Bound and observed change for random tokens and for tokens from the CMU recordings."""
    recordings = [read_bvh(p)[1][::12] for p in TAIJIQUAN_FILES + KARATE_FILES[:3]]
    rows = []
    for n in (32, 128, 512):
        for kind in ("rotation", "direction"):
            for repeat in range(120):
                source = "random" if repeat % 2 == 0 else "CMU"
                if source == "random":
                    R = random_rotations(n, rng)
                else:
                    C = recordings[rng.integers(len(recordings))]
                    k = int(np.ceil(n / C.shape[1]))
                    start = rng.integers(0, len(C) - k)
                    R = C[start : start + k].reshape(-1, 3, 3)[:n]
                eps = np.radians(rng.choice([1, 2, 5, 10, 20]))
                delta = np.radians(rng.choice([0, 2, 5, 10, 15]))
                tau1, tau2 = rng.choice(TEMPERATURES, 2)
                E = rodrigues(rng.normal(size=(n, 3)), np.full(n, eps))
                azimuth = np.array([rng.uniform(0, 2 * np.pi)])
                vertical = tilt(np.degrees(delta), azimuth)[0] @ EZ
                bias = rng.normal(0, 1, (n, n))
                w = attention_weights(kind, R, EZ, tau1, tau2, bias)
                w2 = attention_weights(kind, E @ R, vertical, tau1, tau2, bias)
                observed = np.abs(w - w2).sum(-1).max()
                limit = bound(kind, eps, delta, tau1, tau2)
                angles = (np.degrees(eps), np.degrees(delta))
                rows.append((n, kind, source, *angles, tau1, tau2, observed, limit))
    names = "tokens kind source eps delta tau1 tau2 observed bound".split()
    return pd.DataFrame(rows, columns=names)


def constructed_tokens():
    """One query and two keys whose distances change in opposite directions.

    The keys lie at 90 degrees from the query on either side. The perturbation moves one key away
    and the other one closer by twice eps, and the bias balances the two weights.
    """

    def about_y(theta):
        return rodrigues(np.array([0, 1.0, 0]), np.array(theta))

    rows = []
    for kind in ("rotation", "direction"):
        for degrees in (1, 2, 5, 10, 20):
            for tau in TEMPERATURES:
                e = np.radians(degrees)
                keys = (np.pi / 2 - e, -(np.pi / 2 + e))
                R = np.stack([about_y(0.0), *map(about_y, keys)])
                R2 = np.stack([about_y(-e), *(about_y(k + e) for k in keys)])
                s = -direction_distance(kind, R)[0] / tau
                s2 = -direction_distance(kind, R2)[0] / tau
                bias = -(s + s2) / 2
                bias[0] = -60
                observed = np.abs(softmax(s + bias) - softmax(s2 + bias)).sum()
                factor = 8 if kind == "rotation" else 4
                limit = 2 * np.tanh(factor * np.sin(e) / tau / 2)
                rows.append((kind, degrees, tau, observed, limit))
    return pd.DataFrame(rows, columns="kind eps tau1 observed bound".split())


def run_attention():
    out = results_dir("theory")
    D, C = random_tokens(np.random.default_rng(1)), constructed_tokens()
    D.to_csv(out / "attention_random.csv", index=False)
    C.to_csv(out / "attention_constructed.csv", index=False)
    for name, T in (("random and CMU tokens", D), ("constructed tokens", C)):
        ratio = T.observed / T.bound
        print(f"{name}: {(ratio > 1 + 1e-9).sum()} of {len(T)} tests exceed the bound")
        print(ratio.groupby(T.kind).agg(["min", "median", "max"]).round(3).to_string())


def run_decisions():
    rng = np.random.default_rng(2)
    rows = []
    for group, files in (("Taijiquan", TAIJIQUAN_FILES), ("Karate", KARATE_FILES)):
        thighs, shanks = [], []
        for path in files:
            names, _, P, fps = read_bvh(path)
            P = P[:: max(1, int(round(fps / 30)))]
            joint = {n: P[:, i] for i, n in enumerate(names)}
            sides = ("Left", "Right")
            thighs.append(np.stack([joint[f"{s}UpLeg"] - joint[f"{s}Leg"] for s in sides], 1))
            shanks.append(np.stack([joint[f"{s}Foot"] - joint[f"{s}Leg"] for s in sides], 1))
        thigh, shank = np.concatenate(thighs), np.concatenate(shanks)
        knee = angle(thigh, shank)
        front = knee.argmin(1)  # leg with the more flexed knee
        i = np.arange(len(knee))
        front_thigh = unit(thigh[i, front])
        rear_thigh, rear_shank = thigh[i, 1 - front], shank[i, 1 - front]
        limit = np.median(knee[i, 1 - front]) + 1e-6

        def gravity_rule(R):
            e = elevation(front_thigh @ R.T)
            return (e >= 0) & (e < 45)

        def joint_rule(R):
            return angle(rear_thigh @ R.T, rear_shank @ R.T) > limit

        for degrees in (0, 1, 2, 3, 5, 7.5, 10, 12.5, 15):
            rotations = tilt(degrees, rng.uniform(0, 2 * np.pi, 100))
            reference = gravity_rule(np.eye(3)), joint_rule(np.eye(3))
            changed = [100 * np.mean(gravity_rule(R) != reference[0]) for R in rotations]
            joint_changed = [100 * np.mean(joint_rule(R) != reference[1]) for R in rotations[:20]]
            lo, hi = np.percentile(changed, [5, 95])
            rows.append((group, len(i), degrees, np.mean(changed), lo, hi, np.mean(joint_changed)))
    table = pd.DataFrame(rows, columns="group frames tilt gravity lo hi joint".split())
    table.to_csv(results_dir("theory") / "rule_decisions.csv", index=False)
    print(table.round(2).to_string())


# Segment lengths of the synthetic figure in units of stature
LENGTH = {
    "trunk": 0.30,
    "head": 0.10,
    "shoulder": 0.11,
    "hip": 0.06,
    "upper_arm": 0.17,
    "forearm": 0.15,
    "thigh": 0.245,
    "shank": 0.246,
    "foot": 0.12,
}


def synthetic_poses(n, rng):
    """Random limb positions with an upright trunk and a level pelvis."""

    def direction(elevations, azimuths):
        e, a = (np.radians(rng.uniform(*r, n)) for r in (elevations, azimuths))
        return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1)

    X = np.zeros((n, 17, 3))
    X[:, 1] = [0, 0, LENGTH["trunk"]]
    X[:, 2] = [0, 0, LENGTH["trunk"] + LENGTH["head"]]
    X[:, 3] = [0, LENGTH["shoulder"], LENGTH["trunk"]]
    X[:, 4] = [0, -LENGTH["shoulder"], LENGTH["trunk"]]
    X[:, 9], X[:, 10] = [0, LENGTH["hip"], 0], [0, -LENGTH["hip"], 0]
    for side in (0, 1):
        shoulder, elbow, wrist = 3 + side, 5 + side, 7 + side
        hip, knee, ankle, toe = 9 + side, 11 + side, 13 + side, 15 + side
        X[:, elbow] = X[:, shoulder] + LENGTH["upper_arm"] * direction((-80, 40), (-60, 60))
        X[:, wrist] = X[:, elbow] + LENGTH["forearm"] * direction((-60, 60), (-60, 60))
        X[:, knee] = X[:, hip] + LENGTH["thigh"] * direction((-90, 10), (-40, 40))
        X[:, ankle] = X[:, knee] + LENGTH["shank"] * direction((-110, -60), (-20, 20))
        X[:, toe] = X[:, ankle] + LENGTH["foot"] * direction((-10, 10), (-30, 30))
    return X


def fit_poses(X, y, n_train, gravity, steps=1500, batch_size=1024):
    """Predictions for the poses after the first n_train."""
    import torch

    from gravattn.networks import GeometricAttention

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    model = GeometricAttention(n_codes=2, n_techniques=1, layers=2, gravity=gravity).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), 3e-3, weight_decay=1e-4, fused=device == "cuda"
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, steps)
    mean, sd = y[:n_train].mean(0), y[:n_train].std(0)
    X = torch.tensor(X, dtype=torch.float32, device=device)[:, None]
    target = torch.tensor((y - mean) / sd, dtype=torch.float32, device=device)

    def forward(x):
        label = torch.zeros(len(x), dtype=torch.long, device=device)
        return model(x, label, label)

    for _ in range(steps):
        i = torch.randint(0, n_train, (batch_size,), device=device)
        loss = ((forward(X[i]) - target[i]) ** 2).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
    model.eval()
    with torch.no_grad():
        pred = torch.cat([forward(x) for x in X[n_train:].split(4000)])
    return pred.cpu().numpy() * sd + mean


def run_floor():
    n_train = n_test = 40000
    N = n_train + n_test
    rows = []
    for sigma in (0, 5, 10, 15, 20):
        rng = np.random.default_rng(3)  # the same upright poses at every tilt scale
        upright = synthetic_poses(N, rng)
        angles = np.abs(rng.normal(0, sigma, N)) if sigma else np.zeros(N)
        R = tilt(angles, rng.uniform(0, 2 * np.pi, N))
        R = R @ rodrigues(np.tile(EZ, (N, 1)), rng.uniform(0, 2 * np.pi, N))
        X = np.einsum("nij,nkj->nki", R, upright)
        thigh = elevation(X[:, 9] - X[:, 11])
        knee = 180 - angle(X[:, 11] - X[:, 9], X[:, 13] - X[:, 11])
        y = np.stack([thigh, knee], 1)
        sample = slice(n_train, n_train + 5000)
        upright_elevation = elevation(upright[sample, 9] - upright[sample, 11])
        floor = np.sqrt(np.mean([elevation_sd(e, sigma) ** 2 for e in upright_elevation]))
        for gravity, name in ((True, "gravity-aware"), (False, "rotation-invariant")):
            squared = (fit_poses(X, y, n_train, gravity) - y[n_train:]) ** 2
            rmse = np.sqrt(squared.mean(0))
            half_width = 1.96 * squared.std(0) / np.sqrt(n_test) / (2 * rmse)
            rows.append((sigma, name, floor, rmse[0], half_width[0], rmse[1], half_width[1]))
            print(f"sigma {sigma}: floor {floor:.2f}, {name} {rmse.round(2)}", flush=True)
    names = "sigma model floor rmse_gravity ci_gravity rmse_joint ci_joint".split()
    pd.DataFrame(rows, columns=names).to_csv(results_dir("theory") / "floor.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    steps = {"attention": run_attention, "decisions": run_decisions, "floor": run_floor}
    parser.add_argument("step", choices=list(steps))
    steps[parser.parse_args().step]()
