"""Common 17-joint skeleton and geometric helpers.

Positions are z-up. Trajectories have shape (frames, joints, 3).
"""

import numpy as np

JOINTS = [
    "pelvis", "neck", "head", "l_sho", "r_sho", "l_elb", "r_elb", "l_wri", "r_wri",
    "l_hip", "r_hip", "l_kne", "r_kne", "l_ank", "r_ank", "l_toe", "r_toe",
]  # fmt: skip
JOINT_INDEX = {name: i for i, name in enumerate(JOINTS)}

BONE_NAMES = [
    "trunk", "neck-head", "shoulders", "pelvis axis", "L upper arm", "R upper arm",
    "L forearm", "R forearm", "L thigh", "R thigh", "L shank", "R shank", "L foot", "R foot",
]  # fmt: skip
BONE_ENDS = [
    ("pelvis", "neck"), ("neck", "head"), ("l_sho", "r_sho"), ("l_hip", "r_hip"),
    ("l_sho", "l_elb"), ("r_sho", "r_elb"), ("l_elb", "l_wri"), ("r_elb", "r_wri"),
    ("l_hip", "l_kne"), ("r_hip", "r_kne"), ("l_kne", "l_ank"), ("r_kne", "r_ank"),
    ("l_ank", "l_toe"), ("r_ank", "r_toe"),
]  # fmt: skip
BONES = np.array([(JOINT_INDEX[a], JOINT_INDEX[b]) for a, b in BONE_ENDS])

# Index of each common joint in the 25-joint Kinect V2 skeleton
KINECT_JOINTS = [0, 20, 3, 4, 8, 5, 9, 6, 10, 12, 16, 13, 17, 14, 18, 15, 19]

# Joint order after exchanging left and right
SWAP_SIDES = [0, 1, 2, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]

EZ = np.array([0.0, 0.0, 1.0])


def unit(v, axis=-1):
    return v / np.maximum(np.linalg.norm(v, axis=axis, keepdims=True), 1e-9)


def angle(a, b):
    """Angle between two vectors in degrees."""
    a, b = unit(a), unit(b)
    half = np.arctan2(np.linalg.norm(a - b, axis=-1), np.linalg.norm(a + b, axis=-1))
    return np.degrees(2 * half)


def elevation(v):
    """Signed angle between v and the horizontal plane in degrees, positive upwards."""
    return np.degrees(np.arctan2(v[..., 2], np.linalg.norm(v[..., :2], axis=-1)))


def rodrigues(axis, theta):
    """Rotation matrices for axes (..., 3) and angles (...) in radians."""
    axis = unit(np.asarray(axis, float))
    theta = np.asarray(theta, float)[..., None, None]
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    K = np.zeros(axis.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0] = -z, y, z
    K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -x, -y, x
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


def random_rotations(n, rng):
    """Uniform rotations from normalized Gaussian quaternions."""
    w, x, y, z = unit(rng.normal(size=(n, 4))).T
    rows = [
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ]  # fmt: skip
    return np.stack(rows, -1).reshape(n, 3, 3)


def tilt(degrees, azimuth):
    """Rotations about horizontal axes at the given azimuths (radians)."""
    axis = np.stack([np.cos(azimuth), np.sin(azimuth), np.zeros_like(azimuth)], -1)
    return rodrigues(axis, np.radians(degrees) * np.ones_like(azimuth))


def fill_gaps(x):
    """Interpolate missing samples along the first axis. Returns the data and the missing share."""
    x = x.astype(float).copy()
    flat = x.reshape(len(x), -1)
    missing = ~np.isfinite(flat)
    t = np.arange(len(flat))
    for c in np.flatnonzero(missing.any(0)):
        m = missing[:, c]
        if not m.all():
            flat[m, c] = np.interp(t[m], t[~m], flat[~m, c])
    return flat.reshape(x.shape), missing.mean()


def interpolate(x, t, t_new):
    """Linear interpolation of a trajectory sampled at times t."""
    flat = x.reshape(len(x), -1)
    i = np.clip(np.searchsorted(t, t_new, side="right") - 1, 0, len(t) - 2)
    w = ((t_new - t[i]) / (t[i + 1] - t[i]))[:, None]
    return ((1 - w) * flat[i] + w * flat[i + 1]).reshape((len(t_new),) + x.shape[1:])


def resample(x, n):
    """Resample a trajectory to n frames."""
    return interpolate(x, np.linspace(0, 1, len(x)), np.linspace(0, 1, n))


def mirror(X):
    """Reflect a skeleton in the sagittal plane and exchange the left and right labels."""
    return X[..., SWAP_SIDES, :] * np.array([-1.0, 1.0, 1.0])


def rigid_fit(A, B):
    """Least-squares rotation R and translation t with A @ R.T + t close to B.

    The third value is the determinant sign of the unconstrained solution.
    """
    a, b = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - a).T @ (B - b))
    sign = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, sign]) @ U.T
    return R, b - R @ a, sign
