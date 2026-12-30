"""Geometric measures for the Taijiquan deduction codes 23, 26, 50 and 59 (IWUF rules, 2024).

A recording is a dictionary of trajectories (frames, 3) in millimetres, z-up, with the keys
HIP, KNE, ANK, HEEL, TOE, SHO, ELB, WRI and WAIST (suffix _L or _R), PELVIS, NECK, HEAD, COM,
and the scalar "stature". The same functions are applied to optical markers, which give the
reference values, and to Kinect joints, which give baseline B0.
"""

import numpy as np

from gravattn.geometry import EZ, angle, elevation, unit

TECHNIQUES = {
    "23a": ["G11"],
    "23b": ["G11"],
    "26": ["G09"],
    "50a": ["G08", "G10", "G12", "G13"],
    "50b": ["G08", "G10", "G12", "G13"],
    "50c": ["G08", "G10", "G12", "G13"],
    "59": ["G06", "G07", "G12"],
}
CODES = list(TECHNIQUES)
KIND = {
    "23a": "gravity",
    "23b": "joint",
    "26": "gravity",
    "50a": "gravity",
    "50b": "joint",
    "50c": "gravity",
    "59": "gravity",
}
UNIT = {
    "23a": "°",
    "23b": "°",
    "26": "% stature",
    "50a": "°",
    "50b": "°",
    "50c": "mm",
    "59": "% stature",
}

KNEE_LIMIT = 165.0  # degrees, 180 = fully extended
FOOT_LIMIT = 30.0  # millimetres above the standing height of the foot
THIGH_LIMIT = 45.0  # degrees above the horizontal


def is_deviation(code, value, knee=KNEE_LIMIT, foot=FOOT_LIMIT):
    """Rule decision (0 or 1) from the continuous measure. Code 59 has no numerical limit."""
    s = np.asarray(value, float)
    if code == "59":
        return np.full(s.shape, np.nan)
    decision = {
        "23a": s < 0,
        "23b": s < knee,
        "26": s < 0,
        "50a": (s < 0) | (s >= THIGH_LIMIT),
        "50b": s < knee,
        "50c": s > foot,
    }[code]
    return np.where(np.isfinite(s), decision.astype(float), np.nan)


def knee_angle(rec, side, frame=slice(None)):
    thigh = rec[f"KNE_{side}"][frame] - rec[f"HIP_{side}"][frame]
    shank = rec[f"ANK_{side}"][frame] - rec[f"KNE_{side}"][frame]
    return 180.0 - angle(thigh, shank)


def foot_ground_level(rec):
    """Standing height of the heel and toe landmarks (5th percentile over the clip)."""
    return {k: np.percentile(rec[k][:, 2], 5) for k in ("HEEL_L", "HEEL_R", "TOE_L", "TOE_R")}


def hold_frame(rec, fps):
    """Frame that represents the held bow stance.

    Candidates are frames with both feet on the floor, after the first 15% of the clip, whose
    fore-aft step length is at least 80% of the maximum. The largest weight shift from the rear to
    the front foot is located among them. The hold is the frame with the slowest pelvis within 10%
    of the clip length around that instant, among candidates whose weight shift is within 0.1 of
    the maximum.
    """
    ground = foot_ground_level(rec)
    T = len(rec["COM"])
    lift = np.stack(
        [
            np.minimum(
                rec[f"HEEL_{s}"][:, 2] - ground[f"HEEL_{s}"],
                rec[f"TOE_{s}"][:, 2] - ground[f"TOE_{s}"],
            )
            for s in "LR"
        ],
        axis=1,
    )
    support = (lift < 40).all(1)
    if support.sum() < 5:
        support[:] = True

    between_feet = (rec["ANK_L"] - rec["ANK_R"])[:, :2]
    forward = unit(np.cross(rec["WAIST_L"] - rec["WAIST_R"], EZ))[:, :2]
    signed_step = (between_feet * forward).sum(1)
    step = np.abs(signed_step)

    start = int(0.15 * T)
    support[:start] = False
    if not support.any():
        support[start:] = True
    candidate = support & (step >= 0.8 * step[support].max())

    # Position of the centre of mass between the feet: 0 = rear foot, 1 = front foot
    distance = np.maximum(np.linalg.norm(between_feet, axis=1), 1)
    p = ((rec["COM"] - rec["ANK_R"])[:, :2] * between_feet).sum(1) / distance**2
    shift = np.where(signed_step > 0, p, 1 - p)

    peak = int(np.argmax(np.where(candidate, shift, -9)))
    half = int(round(0.10 * T))
    lo, hi = max(0, peak - half), min(T, peak + half + 1)
    eligible = candidate[lo:hi] & (shift[lo:hi] >= shift[peak] - 0.1)
    speed = np.linalg.norm(np.gradient(rec["PELVIS"][:, :2], 1 / fps, axis=0), axis=1)
    return lo + int(np.argmin(np.where(eligible, speed[lo:hi], np.inf)))


def kick_frame(ankle, hip):
    """Frame of a kick: the highest ankle among frames with an extended, raised leg.

    The foot must be above half of its largest lift, and the distance from hip to ankle must be at
    least 95% of its maximum in that phase. This excludes the folded position before extension.
    """
    z = ankle[:, 2]
    lift = z - np.percentile(z, 5)
    raised = lift >= 0.5 * lift.max()
    reach = np.linalg.norm(ankle - hip, axis=1)
    extended = reach >= 0.95 * reach[raised].max()
    return int(np.argmax(np.where(raised & extended, z, -np.inf)))


def heading(rec, frame):
    """Horizontal forward direction of the pelvis."""
    return unit(np.cross(rec["WAIST_L"][frame] - rec["WAIST_R"][frame], EZ))


def front_leg(rec, frame):
    forward = heading(rec, frame)
    ahead = {s: np.dot(rec[f"ANK_{s}"][frame], forward) for s in "LR"}
    return "L" if ahead["L"] > ahead["R"] else "R"


def evaluate(rec, technique, fps):
    """Measures of all codes that apply to a technique: {code: (value, frame, leg)}."""
    out = {}
    if technique == "G11":
        ground = min(np.percentile(rec[f"ANK_{s}"][:, 2], 5) for s in "LR")
        height = {s: rec[f"ANK_{s}"][:, 2].max() - ground for s in "LR"}
        leg = max(height, key=height.get)
        f = kick_frame(rec[f"ANK_{leg}"], rec[f"HIP_{leg}"])
        out["23a"] = (float(elevation(rec[f"ANK_{leg}"][f] - rec[f"HIP_{leg}"][f])), f, leg)
        out["23b"] = (float(knee_angle(rec, leg, f)), f, leg)
    if technique == "G09":
        height = {s: rec[f"KNE_{s}"][:, 2].max() for s in "LR"}
        leg = max(height, key=height.get)
        f = int(np.argmax(rec[f"KNE_{leg}"][:, 2]))
        above_waist = rec[f"KNE_{leg}"][f, 2] - rec[f"WAIST_{leg}"][f, 2]
        out["26"] = (float(100 * above_waist / rec["stature"]), f, leg)
    if technique in TECHNIQUES["50a"]:
        f = hold_frame(rec, fps)
        front = front_leg(rec, f)
        rear = "R" if front == "L" else "L"
        ground = foot_ground_level(rec)
        lift = max(
            rec[f"HEEL_{rear}"][f, 2] - ground[f"HEEL_{rear}"],
            rec[f"TOE_{rear}"][f, 2] - ground[f"TOE_{rear}"],
        )
        out["50a"] = (float(elevation(rec[f"HIP_{front}"][f] - rec[f"KNE_{front}"][f])), f, front)
        out["50b"] = (float(knee_angle(rec, rear, f)), f, rear)
        out["50c"] = (float(lift), f, rear)
    if technique in TECHNIQUES["59"]:
        z = rec["COM"][:, 2]
        out["59"] = (float(100 * (z.max() - z.min()) / rec["stature"]), int(np.argmax(z)), "-")
    return out


# Segment masses (share of body mass) and centres of mass (share of segment length from the
# proximal end), de Leva (1996), averaged over the sexes
SEGMENT_MASS = {
    "trunk": 0.432,
    "head": 0.068,
    "upper_arm": 0.0263,
    "forearm": 0.015,
    "hand": 0.00585,
    "thigh": 0.1447,
    "shank": 0.0457,
    "foot": 0.0133,
}
SEGMENT_CENTRE = {
    "trunk": 0.50,
    "head": 0.50,
    "upper_arm": 0.577,
    "forearm": 0.457,
    "hand": 0.0,
    "thigh": 0.386,
    "shank": 0.444,
    "foot": 0.42,
}
LIMB_SEGMENTS = [
    ("upper_arm", "SHO", "ELB"),
    ("forearm", "ELB", "WRI"),
    ("hand", "WRI", "WRI"),
    ("thigh", "HIP", "KNE"),
    ("shank", "KNE", "ANK"),
    ("foot", "HEEL", "TOE"),
]


def centre_of_mass(rec):
    m, c = SEGMENT_MASS, SEGMENT_CENTRE
    trunk = c["trunk"] * rec["PELVIS"] + (1 - c["trunk"]) * rec["NECK"]
    total = m["trunk"] * trunk + m["head"] * rec["HEAD"]
    weight = m["trunk"] + m["head"]
    for s in "LR":
        for name, a, b in LIMB_SEGMENTS:
            centre = (1 - c[name]) * rec[f"{a}_{s}"] + c[name] * rec[f"{b}_{s}"]
            total = total + m[name] * centre
            weight += m[name]
    return total / weight


def from_optical(x, names, stature):
    """Recording from optical landmarks. The hip is the greater trochanter."""
    g = {n: x[:, i].astype(float) for i, n in enumerate(names)}
    rec = {
        "PELVIS": (g["IAS_L"] + g["IAS_R"] + g["IPS_L"] + g["IPS_R"]) / 4,
        "NECK": g["NECK"],
        "HEAD": g["HEAD"],
        "stature": stature,
    }
    for s in "LR":
        rec[f"HIP_{s}"] = g[f"FTC_{s}"]
        rec[f"KNE_{s}"] = g[f"KNE_{s}"]
        rec[f"ANK_{s}"] = g[f"ANK_{s}"]
        rec[f"HEEL_{s}"] = g[f"FCC_{s}"]
        rec[f"TOE_{s}"] = (g[f"FM1_{s}"] + g[f"FM5_{s}"]) / 2
        rec[f"WAIST_{s}"] = g[f"IAS_{s}"]
        rec[f"SHO_{s}"] = g[f"SHO_{s}"]
        rec[f"ELB_{s}"] = g[f"ELB_{s}"]
        rec[f"WRI_{s}"] = g[f"WRI_{s}"]
    rec["COM"] = centre_of_mass(rec)
    return rec


KINECT_LEFT = dict(SHO=4, ELB=5, WRI=6, HIP=12, KNE=13, ANK=14, HEEL=14, TOE=15, WAIST=12)
KINECT_RIGHT = dict(SHO=8, ELB=9, WRI=10, HIP=16, KNE=17, ANK=18, HEEL=18, TOE=19, WAIST=16)


def from_kinect(x, stature):
    """Recording from Kinect V2 joints.

    Kinect tracks neither the heel nor the iliac spines. The ankle joint replaces the heel, and
    the hip joint defines the waist level.
    """
    x = x.astype(float)
    rec = {"PELVIS": x[:, 0], "NECK": x[:, 20], "HEAD": x[:, 3], "stature": stature}
    for s, joints in (("L", KINECT_LEFT), ("R", KINECT_RIGHT)):
        rec.update({f"{name}_{s}": x[:, i] for name, i in joints.items()})
    rec["COM"] = centre_of_mass(rec)
    return rec
