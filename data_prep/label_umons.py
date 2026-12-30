"""Reference values, clip inventory and sensor alignment for UMONS-TAICHI.

    python data_prep/label_umons.py

Writes to results/quality_control:
    clips.csv      all clips with the available sensors and durations
    labels.csv     measures of all codes from the optical markers, and from Kinect where available
    alignment.csv  rigid alignment of the two sensors: vertical misalignment and bone errors
"""

import numpy as np
import pandas as pd

from gravattn.geometry import BONE_NAMES, BONES, EZ, KINECT_JOINTS, resample, rigid_fit, unit
from gravattn.paths import results_dir
from gravattn.rules import evaluate, from_kinect, from_optical, is_deviation
from gravattn.umons import (
    CLIP_NAME,
    FPS_KINECT,
    FPS_OPTICAL,
    common_joints,
    load_kinect,
    load_optical,
    participants,
)

N_FRAMES = 200  # frames per clip for the alignment
N_CORE = 15  # joints used for the alignment, without the toes


def degrees_between(a, b):
    return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))


def align(kinect, optical):
    """Rigid fit of the Kinect skeleton to the optical skeleton of the same performance."""
    q, k = resample(optical, N_FRAMES), resample(kinect, N_FRAMES)
    R, t, sign = rigid_fit(k[:, :N_CORE].reshape(-1, 3), q[:, :N_CORE].reshape(-1, 3))
    k = k @ R.T + t
    vertical = R.T @ EZ
    directions = [unit(z[:, BONES[:, 1]] - z[:, BONES[:, 0]]) for z in (q, k)]
    error = degrees_between(*directions)
    distance = np.sqrt(((k - q)[:, :N_CORE] ** 2).sum(-1).mean())
    return {
        "mirrored": sign < 0,
        "tilt": degrees_between(vertical, EZ),
        "yaw": np.degrees(np.arctan2(R[1, 0], R[0, 0])),
        "rmse_mm": distance,
        **{f"median {b}": np.median(error[:, i]) for i, b in enumerate(BONE_NAMES)},
        **{f"p95 {b}": np.percentile(error[:, i], 95) for i, b in enumerate(BONE_NAMES)},
    }


def main():
    out = results_dir("quality_control")
    people = participants()
    kinect = load_kinect()
    names, optical = load_optical()

    clips, labels, alignment = [], [], []
    for clip in sorted(set(kinect) | set(optical)):
        p, session, _, technique, side, _ = CLIP_NAME.match(clip).groups()
        participant, technique = f"P{p}", f"G{technique}"
        has_kinect, has_optical = clip in kinect, clip in optical
        clips.append(
            {
                "clip": clip,
                "participant": participant,
                "session": f"P{p}T{session}",
                "technique": technique,
                "side": "left" if side == "01" else "right",
                "optical": has_optical,
                "kinect": has_kinect,
                "duration_optical": optical[clip][1]["duration"] if has_optical else np.nan,
                "duration_kinect": kinect[clip][1]["duration"] if has_kinect else np.nan,
                "incomplete_landmarks": (
                    " ".join(optical[clip][1]["incomplete"]) if has_optical else ""
                ),
            }
        )
        if not has_optical or not np.isfinite(optical[clip][0]).all():
            continue

        stature = 10 * people.height[participant]
        x = optical[clip][0]
        reference = evaluate(from_optical(x, names, stature), technique, FPS_OPTICAL)
        sensor = {}
        if has_kinect:
            y = kinect[clip][0]
            sensor = evaluate(from_kinect(y, stature), technique, FPS_KINECT)
            fit = align(y[:, KINECT_JOINTS].astype(float), common_joints(x, names))
            alignment.append(
                {
                    "clip": clip,
                    "participant": participant,
                    "session": f"P{p}T{session}",
                    "technique": technique,
                    **fit,
                }
            )
        for code, (value, frame, leg) in reference.items():
            kinect_value, kinect_frame, kinect_leg = sensor.get(code, (np.nan, np.nan, ""))
            labels.append(
                {
                    "clip": clip,
                    "participant": participant,
                    "technique": technique,
                    "code": code,
                    "value": value,
                    "deviation": float(is_deviation(code, value)),
                    "frame": frame,
                    "time": frame / len(x),
                    "leg": leg,
                    "paired": has_kinect,
                    "kinect_value": kinect_value,
                    "kinect_time": kinect_frame / len(y) if has_kinect else np.nan,
                    "kinect_leg": kinect_leg,
                }
            )

    clips, labels, alignment = map(pd.DataFrame, (clips, labels, alignment))
    clips.to_csv(out / "clips.csv", index=False)
    labels.to_csv(out / "labels.csv", index=False)
    alignment.to_csv(out / "alignment.csv", index=False)

    paired = clips[clips.optical & clips.kinect]
    print(
        f"{clips.optical.sum()} optical and {clips.kinect.sum()} Kinect clips, {len(paired)} paired"
    )
    print(f"{alignment.mirrored.sum()} mirrored fits")
    print("tilt (median, 95th percentile):", *alignment.tilt.quantile([0.5, 0.95]).round(2))
    summary = labels.groupby("code").agg(
        clips=("value", "size"),
        participants=("participant", "nunique"),
        median=("value", "median"),
        deviations=("deviation", "mean"),
    )
    print(summary.round(2).to_string())


if __name__ == "__main__":
    main()
