"""Taijiquan data with random rotations of the reference movement.

    python data_prep/build_tilted.py 5 10 20

Both recordings of a clip are rotated by the same angle |N(0, sigma)| about a uniformly oriented
horizontal axis, and the reference values of codes 23a, 26 and 50a are recomputed in the frames
selected before. The joint-angle codes do not change. Codes 50c and 59 are left out because they
refer to the floor and to a trajectory. The standard deviation caused by the rotation is computed
by quadrature for each clip and written to results/controlled_tilt/rotation_sd.csv.
"""

import sys

import numpy as np
import pandas as pd

from gravattn.geometry import KINECT_JOINTS, elevation, mirror, resample, tilt
from gravattn.paths import PROCESSED, RESULTS, results_dir
from gravattn.random_tilt import in_kinect_frame, sample_tilts, tilt_nodes
from gravattn.rules import CODES, from_optical, is_deviation
from gravattn.umons import (
    N_FRAMES,
    common_joints,
    is_mirrored,
    load_kinect,
    load_optical,
    participants,
)

# End points of the vector whose elevation or height defines the measure
SEGMENT = {"23a": ("ANK", "HIP"), "26": ("KNE", "WAIST"), "50a": ("HIP", "KNE")}


def measure(code, v, stature):
    return 100 * v[..., 2] / stature if code == "26" else elevation(v)


def build(sigma, base, labels, yaw, kinect, names, optical, people):
    clips = [str(c) for c in base["clip"]]
    angles, azimuths = sample_tilts(sigma, len(clips))
    grid = tilt_nodes(sigma).transpose(0, 2, 1)
    value = base["value"].copy()
    value[:, [CODES.index("50c"), CODES.index("59")]] = np.nan
    variance = np.full(value.shape, np.nan)
    X, X_optical = [], []
    for n, clip in enumerate(clips):
        stature = 10 * people.height[clip[:3]]
        R = tilt(angles[n], azimuths[n : n + 1])[0]
        k = resample(kinect[clip][0][:, KINECT_JOINTS].astype(float), N_FRAMES) / stature
        k = k @ in_kinect_frame(R, yaw[clip]).T
        o = resample(common_joints(optical[clip][0], names), N_FRAMES) / stature @ R.T
        X.append(mirror(k) if is_mirrored(clip) else k)
        X_optical.append(mirror(o) if is_mirrored(clip) else o)
        rec = from_optical(optical[clip][0], names, stature)
        for r in labels[clip].itertuples():
            if r.code not in SEGMENT:
                continue
            a, b = SEGMENT[r.code]
            v = rec[f"{a}_{r.leg}"][r.frame] - rec[f"{b}_{r.leg}"][r.frame]
            c = CODES.index(r.code)
            if abs(measure(r.code, v, stature) - value[n, c]) > 1e-3:
                raise ValueError(f"reference value of {clip}, code {r.code} is not reproduced")
            value[n, c] = measure(r.code, R @ v, stature)
            variance[n, c] = measure(r.code, v @ grid, stature).var()
    deviation = np.stack([is_deviation(c, value[:, i]) for i, c in enumerate(CODES)], 1)
    rotation_sd = {c: np.sqrt(np.nanmean(variance[:, CODES.index(c)])) for c in SEGMENT}
    np.savez(
        PROCESSED / f"taijiquan_tilt{sigma:g}.npz",
        X=np.float32(X),
        X_optical=np.float32(X_optical),
        value=value,
        deviation=deviation,
        clip=base["clip"],
        participant=base["participant"],
        technique=base["technique"],
        side=base["side"],
    )
    print(f"sigma {sigma:g}:", {c: round(float(v), 2) for c, v in rotation_sd.items()})
    return [(sigma, c, v) for c, v in rotation_sd.items()]


def main():
    quality = RESULTS / "quality_control"
    labels = pd.read_csv(quality / "labels.csv", dtype={"code": str})
    labels = dict(tuple(labels[labels.paired].groupby("clip")))
    yaw = pd.read_csv(quality / "alignment.csv").set_index("clip").yaw
    base = np.load(PROCESSED / "taijiquan.npz")
    data = (base, labels, yaw, load_kinect(), *load_optical(), participants())
    rows = []
    for sigma in sys.argv[1:] or ("5", "10", "20"):
        rows += build(float(sigma), *data)
    table = pd.DataFrame(rows, columns=["sigma", "code", "rotation_sd"])
    table.to_csv(results_dir("controlled_tilt") / "rotation_sd.csv", index=False)


if __name__ == "__main__":
    main()
