"""Joint positions for pretraining from KungfuAthleteBot: data/processed/kungfu.npz

    python data_prep/prepare_kungfu.py

The motions are joint angles of a humanoid robot with 29 joints. The fixed transforms of the
kinematic tree are recovered from one file that also stores body positions. Forward kinematics
gives the 17 common joints, which are cut into half-overlapping windows of 2 s and 4 s.
"""

import numpy as np
import pandas as pd

from gravattn.geometry import resample, rodrigues
from gravattn.paths import DATA, PROCESSED, results_dir

SOURCE = DATA / "kungfu"
AXES = {"x": np.eye(3)[0], "y": np.eye(3)[1], "z": np.eye(3)[2]}

# (joint and link, parent link, rotation axis)
SIDE_JOINTS = [
    ("hip_pitch", "pelvis", "y"),
    ("hip_roll", "hip_pitch", "x"),
    ("hip_yaw", "hip_roll", "z"),
    ("knee", "hip_yaw", "y"),
    ("ankle_pitch", "knee", "y"),
    ("ankle_roll", "ankle_pitch", "x"),
    ("shoulder_pitch", "torso", "y"),
    ("shoulder_roll", "shoulder_pitch", "x"),
    ("shoulder_yaw", "shoulder_roll", "z"),
    ("elbow", "shoulder_yaw", "y"),
    ("wrist_roll", "elbow", "x"),
    ("wrist_pitch", "wrist_roll", "y"),
    ("wrist_yaw", "wrist_pitch", "z"),
]
TREE = [
    ("waist_yaw_link", "pelvis", "waist_yaw_joint", "z"),
    ("waist_roll_link", "waist_yaw_link", "waist_roll_joint", "x"),
    ("torso_link", "waist_roll_link", "waist_pitch_joint", "y"),
]
for side in ("left", "right"):
    for name, parent, axis in SIDE_JOINTS:
        parent_link = {"pelvis": "pelvis", "torso": "torso_link"}.get(parent)
        parent_link = parent_link or f"{side}_{parent}_link"
        TREE.append((f"{side}_{name}_link", parent_link, f"{side}_{name}_joint", axis))

# Points that are rigidly attached to a link
ATTACHED = {"head_mocap": "torso_link"}
for side in ("left", "right"):
    for k in range(1, 6):
        ATTACHED[f"{side}_ankle_roll_sphere_{k}_link"] = f"{side}_ankle_roll_link"

LIMB_LINKS = ["shoulder_roll", "elbow", "wrist_yaw", "hip_yaw", "knee", "ankle_roll"]


def quaternion_to_matrix(q):
    w, x, y, z = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    rows = [
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ]  # fmt: skip
    return np.stack(rows, -1).reshape(q.shape[:-1] + (3, 3))


def joint_rotation(axis, theta):
    return rodrigues(np.tile(AXES[axis], (len(theta), 1)), theta)


def calibrate(z):
    """Fixed rotation and offset of every link relative to its parent, averaged over frames."""
    body = {str(s): i for i, s in enumerate(z["body_names"])}
    joint = {str(s): i for i, s in enumerate(z["joint_names"])}
    P, R = z["body_pos_w"], quaternion_to_matrix(z["body_quat_w"])
    q = z["joint_pos"][:, 7:]

    def offset(link, parent):
        d = P[:, body[link]] - P[:, body[parent]]
        return np.einsum("nji,nj->ni", R[:, body[parent]], d).mean(0)

    links = {}
    for link, parent, name, axis in TREE:
        relative = R[:, body[parent]].transpose(0, 2, 1) @ R[:, body[link]]
        fixed = relative @ joint_rotation(axis, -q[:, joint[name]])
        links[link] = (fixed.mean(0), offset(link, parent))
    points = {name: (parent, offset(name, parent)) for name, parent in ATTACHED.items()}
    return links, points, joint


def forward_kinematics(qpos, links, points, joint):
    """Positions of all links and attached points."""
    P, R = {"pelvis": qpos[:, :3]}, {"pelvis": quaternion_to_matrix(qpos[:, 3:7])}
    for link, parent, name, axis in TREE:
        fixed, offset = links[link]
        P[link] = P[parent] + R[parent] @ offset
        R[link] = R[parent] @ fixed @ joint_rotation(axis, qpos[:, 7 + joint[name]])
    for name, (parent, offset) in points.items():
        P[name] = P[parent] + R[parent] @ offset
    return P


def common_joints(P, toe_points):
    neck = (P["left_shoulder_pitch_link"] + P["right_shoulder_pitch_link"]) / 2
    out = [P["pelvis"], neck, P["head_mocap"]]
    out += [P[f"{side}_{link}_link"] for link in LIMB_LINKS for side in ("left", "right")]
    for side in ("left", "right"):
        toes = [P[f"{side}_ankle_roll_sphere_{k}_link"] for k in toe_points]
        out.append(np.mean(toes, 0))
    return np.stack(out, 1)


def standing_height(X):
    """Length of the chain from ankle to head in the first frame, plus 5 cm for the foot."""
    chain = ((2, 0), (0, 9), (9, 11), (11, 13))
    return sum(np.linalg.norm(X[0, a] - X[0, b]) for a, b in chain) + 0.05


def windows(X, fps):
    for seconds in (2.0, 4.0):
        n = int(seconds * fps)
        if len(X) < n and seconds > 2:
            continue
        n = min(n, len(X))
        for start in range(0, len(X) - n + 1, max(1, n // 2)):
            yield resample(X[start : start + n], 64)


def main():
    z = np.load(SOURCE / "body_positions.npz")
    links, points, joint = calibrate(z)
    P = forward_kinematics(z["joint_pos"], links, points, joint)
    body = [str(s) for s in z["body_names"]]
    error = max(np.abs(P[n] - z["body_pos_w"][:, body.index(n)]).max() for n in P)
    if error > 0.002:
        raise ValueError(f"forward kinematics deviates by {1000 * error:.1f} mm")
    forward_offset = {k: points[f"left_ankle_roll_sphere_{k}_link"][1][0] for k in range(1, 6)}
    toe_points = sorted(forward_offset, key=forward_offset.get)[-2:]

    X, motion, status, height = [], [], [], None
    for i, path in enumerate(sorted((SOURCE / "qpos").glob("*.npz"))):
        d = np.load(path)
        qpos, fps = d["qpos"], float(d["fps"])
        subset, name = path.stem.split("__")
        status.append((name, subset, len(qpos), fps))
        if len(qpos) < fps:
            continue
        J = common_joints(forward_kinematics(qpos, links, points, joint), toe_points)
        height = height or standing_height(J)
        for w in windows(J, fps):
            X.append(w / height)
            motion.append(i)
    X, motion = np.float32(X), np.array(motion)
    jump = np.abs(np.diff(X, axis=1)).max((1, 2, 3)) > 0.25
    keep = np.isfinite(X).all((1, 2, 3)) & ~jump
    np.savez(PROCESSED / "kungfu.npz", X=X[keep], motion=motion[keep])

    table = pd.DataFrame(status, columns=["motion", "subset", "frames", "fps"])
    table["windows"] = np.bincount(motion[keep], minlength=len(table))
    table.to_csv(results_dir("quality_control") / "pretraining_motions.csv", index=False)
    print(f"{len(table)} motions, {(table.frames < table.fps).sum()} shorter than 1 s")
    print(f"{keep.sum()} windows of {len(set(motion[keep]))} motions")


if __name__ == "__main__":
    main()
