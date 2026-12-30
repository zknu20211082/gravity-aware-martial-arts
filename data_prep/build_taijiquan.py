"""Model input for Taijiquan: data/processed/taijiquan.npz

    python data_prep/build_taijiquan.py

One entry per clip that was recorded by both sensors and carries at least one code (G06 to G13).
X holds the Kinect joints and X_optical the corresponding optical joints, both with 64 frames in
units of stature. The arrays value, deviation and kinect_value have one column per code.
"""

import numpy as np
import pandas as pd

from gravattn.paths import PROCESSED, RESULTS
from gravattn.rules import CODES
from gravattn.umons import (
    is_mirrored,
    kinect_input,
    load_kinect,
    load_optical,
    optical_input,
    participants,
)

FIRST_TECHNIQUE = 6


def main():
    people = participants()
    kinect = load_kinect()
    names, optical = load_optical()
    labels = pd.read_csv(RESULTS / "quality_control" / "labels.csv", dtype={"code": str})
    labels = labels[labels.paired]

    def table(column):
        return labels.pivot(index="clip", columns="code", values=column).reindex(columns=CODES)

    value = table("value")
    clips = list(value.index)
    stature = {c: 10 * people.height[c[:3]] for c in clips}
    np.savez(
        PROCESSED / "taijiquan.npz",
        X=np.float32([kinect_input(kinect, c, stature[c]) for c in clips]),
        X_optical=np.float32([optical_input(optical, names, c, stature[c]) for c in clips]),
        value=value.values,
        deviation=table("deviation").values,
        kinect_value=table("kinect_value").values,
        clip=np.array(clips),
        participant=np.array([c[:3] for c in clips]),
        technique=np.array([int(c[10:12]) - FIRST_TECHNIQUE for c in clips]),
        side=np.array([int(is_mirrored(c)) for c in clips]),
    )
    print(f"{len(clips)} clips of {len({c[:3] for c in clips})} practitioners")
    print("clips per code:", value.notna().sum().to_dict())


if __name__ == "__main__":
    main()
