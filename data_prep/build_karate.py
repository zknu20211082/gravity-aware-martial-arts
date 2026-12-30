"""Model input for karate with simulated depth-camera error: data/processed/karate.npz

    python data_prep/build_karate.py

Each kick receives the joint residual (Kinect minus optical) of a randomly drawn Taijiquan clip on
one leg (heel kick G11 or golden rooster G09). Residuals are expressed in the heading frame of the
pelvis in units of stature. The two sensors are aligned in heading, position and time only, so the
residual includes the vertical misalignment of the recording session.
"""

import numpy as np
import pandas as pd

from gravattn.baselines import kick_rule_program
from gravattn.paths import PROCESSED, RESULTS
from gravattn.rules import CODES, is_deviation
from gravattn.umons import kinect_input, load_kinect, load_optical, optical_input, participants

TRUNK = [0, 1, 9, 10]  # pelvis, neck and hips


def heading_angle(X):
    """Mean heading of the pelvis in radians."""
    across = (X[..., 9, :2] - X[..., 10, :2]).mean(-2)
    return np.arctan2(-across[..., 0], across[..., 1])


def rotate(X, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return X @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])


def donor_residuals():
    people = participants()
    kinect = load_kinect()
    names, optical = load_optical()
    alignment = pd.read_csv(RESULTS / "quality_control" / "alignment.csv")
    residuals = []
    for clip in alignment["clip"][alignment.technique.isin(["G09", "G11"])]:
        stature = 10 * people.height[clip[:3]]
        q = optical_input(optical, names, clip, stature)
        k = kinect_input(kinect, clip, stature)
        r = rotate(k, -heading_angle(k)) - rotate(q, -heading_angle(q))
        residuals.append(r - r[:, TRUNK].mean((0, 1)))
    return np.array(residuals)


def main():
    residuals = donor_residuals()
    kicks = np.load(PROCESSED / "karate_kicks.npz")
    X = kicks["X"].astype(float)
    N = len(X)
    donor = np.random.default_rng(11).integers(0, len(residuals), N)
    noisy = np.empty_like(X)
    for i in range(N):
        yaw = heading_angle(X[i])
        noisy[i] = rotate(rotate(X[i], -yaw) + residuals[donor[i]], yaw)

    value = np.full((N, len(CODES)), np.nan)
    for code in ("23a", "23b"):
        value[:, CODES.index(code)] = kicks[code]
    np.savez(
        PROCESSED / "karate.npz",
        X=np.float32(noisy),
        X_optical=np.float32(X),
        value=value,
        deviation=np.stack([is_deviation(c, value[:, i]) for i, c in enumerate(CODES)], 1),
        kinect_value=kick_rule_program(noisy),
        clip=kicks["trial"],
        participant=kicks["participant"],
        technique=(kicks["technique"] == "S04").astype(int),
        side=np.zeros(N, int),
    )
    print(f"{N} kicks, {len(residuals)} donor clips")


if __name__ == "__main__":
    main()
