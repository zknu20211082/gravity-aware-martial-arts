"""Access to the UMONS-TAICHI recordings."""

import pickle
import re

import numpy as np
import pandas as pd

from gravattn.geometry import KINECT_JOINTS, mirror, resample
from gravattn.paths import DATA, PROCESSED

RAW = DATA / "umons"
CLIP_NAME = re.compile(r"P(\d\d)T(\d\d)C(\d\d)G(\d\d)D(\d\d)S(\d\d)")
FPS_OPTICAL, FPS_KINECT = 60.0, 30.0
N_FRAMES = 64


def participants():
    """Metadata of the 12 practitioners, indexed by participant. Height is given in cm."""
    columns = "participant sex age weight height years level T1 T2 T3 score".split()
    rows = []
    for line in (RAW / "Metadata.txt").read_text(encoding="latin1").splitlines()[1:]:
        f = line.split("\t")
        if f[0].startswith("P"):
            rows.append([f[0], f[1], *map(float, f[2:6]), f[6], *map(float, f[7:11])])
    return pd.DataFrame(rows, columns=columns).set_index("participant")


def load_kinect():
    """{clip: (positions (frames, 25, 3) in mm at 30 Hz, information)}"""
    with open(PROCESSED / "umons_kinect.pkl", "rb") as f:
        return pickle.load(f)


def load_optical():
    """Landmark names and {clip: (positions (frames, 30, 3) in mm at 60 Hz, information)}"""
    with open(PROCESSED / "umons_optical.pkl", "rb") as f:
        data = pickle.load(f)
    return data["landmarks"], data["clips"]


def common_joints(x, names):
    """The 17 common joints from optical landmarks.

    The hip is the greater trochanter, the ankle the midpoint of the malleoli, and the toe the head
    of the second metatarsal.
    """
    g = {n: x[:, i].astype(float) for i, n in enumerate(names)}
    pelvis = (g["IAS_L"] + g["IAS_R"] + g["IPS_L"] + g["IPS_R"]) / 4
    pairs = ("SHO", "ELB", "WRI", "FTC", "KNE", "ANK", "FM2")
    limbs = [g[f"{p}_{s}"] for p in pairs for s in "LR"]
    return np.stack([pelvis, g["NECK"], g["HEAD"], *limbs], 1)


def is_mirrored(clip):
    """Performances towards the right (D02) are reflected to share one representation."""
    return "D02" in clip


def model_input(x, clip, stature):
    """Resampled joints in units of stature, reflected if necessary."""
    x = resample(x, N_FRAMES) / stature
    return mirror(x) if is_mirrored(clip) else x


def kinect_input(kinect, clip, stature):
    return model_input(kinect[clip][0][:, KINECT_JOINTS].astype(float), clip, stature)


def optical_input(clips, names, clip, stature):
    return model_input(common_joints(clips[clip][0], names), clip, stature)
