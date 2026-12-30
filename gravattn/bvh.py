"""Reader for BVH motion files of the CMU motion capture database."""

from pathlib import Path

import numpy as np

from gravattn.geometry import rodrigues

Y_UP_TO_Z_UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
AXES = {"X": np.eye(3)[0], "Y": np.eye(3)[1], "Z": np.eye(3)[2]}


def parse_hierarchy(text):
    names, parents, offsets, channels, stack = [], [], [], [], []
    for line in text.splitlines():
        f = line.split()
        if not f:
            continue
        if f[0] in ("ROOT", "JOINT", "End"):
            names.append(f"{names[stack[-1]]}_end" if f[0] == "End" else f[1])
            parents.append(stack[-1] if stack else -1)
            offsets.append([0, 0, 0])
            channels.append([])
        elif f[0] == "{":
            stack.append(len(names) - 1)
        elif f[0] == "}":
            stack.pop()
        elif f[0] == "OFFSET":
            offsets[-1] = [float(v) for v in f[1:4]]
        elif f[0] == "CHANNELS":
            channels[-1] = f[2:]
    return names, parents, np.array(offsets, float), channels


def read_bvh(path):
    """Joint names, global rotations (T, J, 3, 3), positions (T, J, 3) and frame rate.

    The coordinate system is z-up. The first frame, a T-pose, is dropped.
    """
    header, motion = Path(path).read_text().split("MOTION")
    names, parents, offsets, channels = parse_hierarchy(header)
    lines = motion.strip().splitlines()
    fps = 1 / float(lines[1].split(":")[1])
    data = np.array(" ".join(lines[2:]).split(), float).reshape(len(lines) - 2, -1)[1:]
    T, J = len(data), len(names)
    R, P = np.zeros((T, J, 3, 3)), np.zeros((T, J, 3))
    column = 0
    for j in range(J):
        local, t = np.tile(np.eye(3), (T, 1, 1)), np.tile(offsets[j], (T, 1))
        for channel in channels[j]:
            v = data[:, column]
            column += 1
            if channel.endswith("position"):
                t[:, "XYZ".index(channel[0])] = v
            else:
                local = local @ rodrigues(np.tile(AXES[channel[0]], (T, 1)), np.radians(v))
        p = parents[j]
        R[:, j] = local if p < 0 else R[:, p] @ local
        P[:, j] = t if p < 0 else P[:, p] + np.einsum("tij,tj->ti", R[:, p], t)
    return names, Y_UP_TO_Z_UP @ R, P @ Y_UP_TO_Z_UP.T, fps
