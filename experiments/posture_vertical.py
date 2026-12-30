"""Vertical direction estimated from posture, and the resulting upper bounds on the error floor.

    python experiments/posture_vertical.py markers
    python experiments/posture_vertical.py kicks

Three estimates are computed without the known vertical: the mean trunk direction, the normal to
the plane of heel and toe contacts with the trunk direction as prior, and this normal corrected
for the average lean of the other participants in the same technique. The estimates turn with the
recording. Rule measures relative to them are therefore rotation invariant, and their errors are
upper bounds on the error floor of invariant predictors.

markers  All Taijiquan codes from the optical markers (Table 6).
kicks    Leg elevation from the 17 common joints for Taijiquan and karate (Table A5).
"""

import argparse
import json

import numpy as np
import pandas as pd

from gravattn.geometry import EZ, elevation, tilt
from gravattn.paths import PROCESSED, results_dir
from gravattn.rules import CODES, KIND, evaluate, from_optical, kick_frame
from gravattn.umons import FPS_OPTICAL, load_optical, participants

ESTIMATES = ("trunk", "contacts", "contacts and lean")
PRIOR_SD = 0.13  # radians, spread of the mean trunk direction about the vertical
CONTACT_SD = 10.0  # millimetres, scatter of the contact points
CONTACT_HEIGHT = (60, 40, 25, 25)  # millimetres above the lowest foot positions, per iteration
CONTACT_SPEED = 150.0  # millimetres per second
MEAN_STATURE = 1700.0  # millimetres


def normalize(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def degrees_from_vertical(u):
    return np.degrees(np.arccos(np.clip(u @ EZ, -1, 1)))


def contact_normal(feet, speeds, trunk, heights, slow, weight):
    """Normal to the plane of the contact points with the trunk direction as prior.

    feet holds pairs of trajectories (left and right heel, left and right toe). Contacts are slow
    samples close to the lowest positions along the current normal.
    """
    n = trunk
    for height in heights:
        scatter, count = np.zeros((3, 3)), 0
        for pair, speed in zip(feet, speeds):
            points = []
            for p, v in zip(pair, speed):
                h = p @ n
                points.append(p[(h < np.percentile(h, 5) + height) & slow(v)])
            points = np.concatenate(points)
            if len(points) > 5:
                scatter += len(points) * np.cov(points.T)
                count += len(points)
        if not count:
            break
        n = normalize(np.linalg.solve(scatter / count + weight * np.eye(3), trunk))
        n = n * np.sign(n @ trunk)
    return n


def body_frame(across, n):
    """Orthonormal frame (left, back, up) from the mean hip axis and the estimated vertical."""
    a = normalize(across).mean(0)
    a = normalize(a - (a @ n) * n)
    return np.stack([a, np.cross(n, a), n])


def upright(u):
    """Rotation that turns u to the z axis."""
    helper = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    a = normalize(np.cross(u, helper))
    return np.stack([a, np.cross(u, a), u])


def lean_corrected(frames, participant, technique):
    """Vertical from the mean lean of the other participants in the same technique."""
    lean = np.array([frame @ EZ for frame in frames])
    out = []
    for frame, p, t in zip(frames, participant, technique):
        others = (technique == t) & (participant != p)
        out.append(normalize(lean[others].mean(0)) @ frame)
    return np.array(out)


def remove_offset(error, participant):
    """Subtract from each participant the mean error of the others."""
    out = error.copy()
    for p in np.unique(participant):
        out[participant == p] -= error[participant != p].mean()
    return out


def rmse_without_offset(error, participant):
    return np.sqrt(np.mean(remove_offset(error, participant) ** 2))


def frame_from_markers(rec):
    trunk = normalize(normalize(rec["NECK"] - rec["PELVIS"]).mean(0))
    feet = [[rec[f"{k}_{s}"] for s in "LR"] for k in ("HEEL", "TOE")]
    speeds = [
        [np.linalg.norm(np.gradient(p, 1 / FPS_OPTICAL, axis=0), axis=1) for p in pair]
        for pair in feet
    ]
    n = contact_normal(
        feet,
        speeds,
        trunk,
        CONTACT_HEIGHT,
        lambda v: v < CONTACT_SPEED,
        CONTACT_SD**2 / PRIOR_SD**2,
    )
    return trunk, body_frame(rec["WAIST_L"] - rec["WAIST_R"], n)


def frame_from_joints(x):
    trunk = normalize(normalize(x[:, 1] - x[:, 0]).mean(0))
    feet = [(x[:, 13], x[:, 14]), (x[:, 15], x[:, 16])]
    speeds = [[np.linalg.norm(np.gradient(p, axis=0), axis=1) for p in pair] for pair in feet]
    n = contact_normal(
        feet,
        speeds,
        trunk,
        [h / MEAN_STATURE for h in CONTACT_HEIGHT],
        lambda v: v <= np.quantile(v, 0.4),
        (CONTACT_SD / MEAN_STATURE) ** 2 / PRIOR_SD**2,
    )
    return trunk, body_frame(x[:, 9] - x[:, 10], n)


def check_equivariance(estimate, x, R):
    """The estimated frame must rotate with the recording."""
    difference = np.abs(estimate(x @ R.T)[1] - estimate(x)[1] @ R.T).max()
    if difference > 1e-6:
        raise ValueError("the estimated vertical does not rotate with the recording")


def run_markers():
    people = participants()
    names, optical = load_optical()
    with np.load(PROCESSED / "taijiquan.npz") as z:
        clips, value, participant = z["clip"].astype(str), z["value"], z["participant"]
    technique = np.array([c[9:12] for c in clips])
    stature = [10 * people.height[c[:3]] for c in clips]
    recordings = [optical[c][0].astype(float) for c in clips]

    frames = [frame_from_markers(from_optical(x, names, h)) for x, h in zip(recordings, stature)]
    R = tilt(37.0, np.array([1.1]))[0]
    for x, h in list(zip(recordings, stature))[::50]:
        check_equivariance(lambda y, h=h: frame_from_markers(from_optical(y, names, h)), x, R)
    trunk = np.array([u for u, _ in frames])
    bodies = [frame for _, frame in frames]
    vertical = {
        "trunk": trunk,
        "contacts": np.array([frame[2] for frame in bodies]),
        "contacts and lean": lean_corrected(bodies, participant, technique),
    }

    measured = {e: np.full(value.shape, np.nan) for e in ESTIMATES}
    for e in ESTIMATES:
        for i, x in enumerate(recordings):
            rec = from_optical(x @ upright(vertical[e][i]).T, names, stature[i])
            for code, (v, _, _) in evaluate(rec, technique[i], FPS_OPTICAL).items():
                measured[e][i, CODES.index(code)] = v
    rows = []
    for j, code in enumerate(CODES):
        known = np.isfinite(value[:, j])
        row = {"code": code, "kind": KIND[code], "sd": value[known, j].std()}
        for e in ESTIMATES:
            error = measured[e][known, j] - value[known, j]
            row[e] = rmse_without_offset(error, participant[known])
        row["upper_bound"] = min(row[e] for e in ESTIMATES)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(results_dir("posture") / "taijiquan_codes.csv", index=False)
    angles = {}
    for e in ESTIMATES:
        a = degrees_from_vertical(vertical[e])
        angles[e] = {"median": np.median(a), "p95": np.quantile(a, 0.95)}
    path = results_dir("posture") / "vertical_error.json"
    path.write_text(json.dumps(angles, indent=1), encoding="utf-8")
    print(table.round(2).to_string())
    print(pd.DataFrame(angles).round(2).to_string())


def kicking_side(x):
    """0 for the left and 1 for the right leg, whichever ankle moves more in height."""
    return 0 if np.ptp(x[:, 13, 2]) >= np.ptp(x[:, 14, 2]) else 1


def leg_elevation(x, u, frame=None):
    """Elevation of the kicking leg relative to the direction u, at the kick or a given frame."""
    y = x @ upright(u).T
    side = kicking_side(y if frame is None else x)
    if frame is None:
        frame = kick_frame(y[:, 13 + side], y[:, 9 + side])
    return float(elevation(y[frame, 13 + side] - y[frame, 9 + side]))


def kick_table_row(name, dataset, technique):
    with np.load(PROCESSED / f"{dataset}.npz") as z:
        c = CODES.index("23a")
        use = np.isfinite(z["value"][:, c])
        if technique is not None:
            use &= z["technique"] == technique
        X, reference = z["X_optical"][use].astype(float), z["value"][use, c]
        participant = z["participant"][use]
    predictions = pd.read_csv(results_dir("predictions") / f"{dataset}.csv", dtype={"code": str})
    predictions = predictions[predictions.code == "23a"].reset_index(drop=True)
    if technique is not None:
        predictions = predictions[predictions.kick.isin(np.flatnonzero(use))]

    frames = [frame_from_joints(x) for x in X]
    R = tilt(37.0, np.array([1.1]))[0]
    for x in X[:20]:
        check_equivariance(frame_from_joints, x, R)
    bodies = [frame for _, frame in frames]
    vertical = {
        "trunk": np.array([u for u, _ in frames]),
        "contacts": np.array([frame[2] for frame in bodies]),
        "contacts and lean": lean_corrected(bodies, participant, np.zeros(len(X))),
    }

    i = np.arange(len(X))
    kick = []
    for x in X:
        side = kicking_side(x)
        kick.append(kick_frame(x[:, 13 + side], x[:, 9 + side]))
    trunk_at_kick = normalize(X[i, kick, 1] - X[i, kick, 0])
    local = [leg_elevation(x, u, f) for x, u, f in zip(X, trunk_at_kick, kick)]
    row = {
        "kicks": name,
        "clips": len(X),
        "participants": len(np.unique(participant)),
        "sd": reference.std(),
        "trunk_lean_at_kick": np.median(degrees_from_vertical(trunk_at_kick)),
        "trunk_at_kick": rmse_without_offset(np.array(local) - reference, participant),
    }
    for e in ESTIMATES:
        error = np.array([leg_elevation(x, u) for x, u in zip(X, vertical[e])]) - reference
        row[e] = rmse_without_offset(error, participant)
        row[f"{e}: angle"] = np.median(degrees_from_vertical(vertical[e]))
    row["upper_bound"] = min(row[e] for e in ESTIMATES)
    for m in ("B5", "ours"):
        error = predictions.filter(regex=rf"^{m}_s\d+$").sub(predictions.reference, axis=0)
        row[m] = np.sqrt((error**2).values.mean())
    return row


def run_kicks():
    table = pd.DataFrame(
        [
            kick_table_row("Taijiquan, heel kick", "taijiquan", None),
            kick_table_row("Karate, front kick", "karate", 0),
            kick_table_row("Karate, roundhouse kick", "karate", 1),
        ]
    )
    table.to_csv(results_dir("posture") / "kicks.csv", index=False)
    print(table.set_index("kicks").T.round(2).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    steps = {"markers": run_markers, "kicks": run_kicks}
    parser.add_argument("step", choices=list(steps))
    steps[parser.parse_args().step]()
