"""Angles of the bow stance in Figure 1 at camera tilts from -15 to 15 degrees. Requires the raw data."""

import numpy as np
import pandas as pd

from gravattn.paths import results_dir
from gravattn.rules import from_optical, heading
from gravattn.umons import load_optical, participants

OUT = results_dir("quality_control")


def example_pose():
    """Side view of a bow stance (G10) with a front thigh close to 40 degrees, and the front leg."""
    labels = pd.read_csv(OUT / "labels.csv", dtype={"code": str})
    use = (labels.code == "50a") & (labels.technique == "G10") & labels.value.between(39, 41.5)
    r = labels[use].iloc[0]
    names, optical = load_optical()
    rec = from_optical(optical[r["clip"]][0], names, 10 * participants().height[r.participant])
    forward = heading(rec, r.frame)
    points = {
        k: np.array([v[r.frame] @ forward, v[r.frame][2]]) for k, v in rec.items() if k != "stature"
    }
    return points, r.leg


def tilt_pose(P, degrees):
    a = np.radians(degrees)
    R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    return {k: R @ v for k, v in P.items()}


def thigh_elevation(P, front):
    d = P[f"HIP_{front}"] - P[f"KNE_{front}"]
    return np.degrees(np.arctan2(d[1], abs(d[0])))


def knee_angle(P, rear):
    a, b = P[f"HIP_{rear}"] - P[f"KNE_{rear}"], P[f"ANK_{rear}"] - P[f"KNE_{rear}"]
    return np.degrees(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))


def main():
    P, front = example_pose()
    rear = "R" if front == "L" else "L"
    rows = []
    for degrees in range(-15, 16, 5):
        Q = tilt_pose(P, degrees)
        rows.append([degrees, thigh_elevation(Q, front), knee_angle(Q, rear)])
    table = pd.DataFrame(rows, columns=["tilt", "front_thigh_elevation", "rear_knee_angle"])
    table.round(1).to_csv(OUT / "example_stance.csv", index=False)
    print(table.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
