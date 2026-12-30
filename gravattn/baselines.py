"""Baselines without a neural network: rule programs (B0, B0c) and ridge regression (B6)."""

import numpy as np

from gravattn.geometry import angle, elevation, tilt
from gravattn.protocol import AZIMUTHS, N_AZIMUTHS, TILTS
from gravattn.rules import CODES, evaluate, from_kinect, kick_frame
from gravattn.umons import FPS_KINECT

ALPHAS = np.logspace(0, 4, 9)
N_TECHNIQUES = 8


def rule_program(x, technique, stature):
    """Rule measures of one Kinect recording as a vector over the codes."""
    out = np.full(len(CODES), np.nan)
    for code, (value, _, _) in evaluate(from_kinect(x, stature), technique, FPS_KINECT).items():
        out[CODES.index(code)] = value
    return out


def tilted_rule_program(clips):
    """Rule program on tilted recordings.

    clips is a list of (positions, technique, stature). The result has the shape
    (tilt, azimuth, clip, code). All azimuths coincide at zero tilt.
    """
    out = np.empty((len(TILTS), N_AZIMUTHS, len(clips), len(CODES)), np.float32)
    for n, (x, technique, stature) in enumerate(clips):
        x = x.astype(float)
        x = x - x[:1, :1]
        out[0, :, n] = rule_program(x, technique, stature)
        for i, degrees in enumerate(TILTS[1:], 1):
            for j, R in enumerate(tilt(degrees, AZIMUTHS)):
                out[i, j, n] = rule_program(x @ R.T, technique, stature)
    return out


def kick_rule_program(X):
    """Codes 23a and 23b for karate kicks, where the kicking leg is always the left one."""
    frame = np.array([kick_frame(x[:, 13], x[:, 9]) for x in X])
    P = X[np.arange(len(X)), frame]
    out = np.full((len(X), len(CODES)), np.nan)
    out[:, CODES.index("23a")] = elevation(P[:, 13] - P[:, 9])
    out[:, CODES.index("23b")] = 180 - angle(P[:, 11] - P[:, 9], P[:, 13] - P[:, 11])
    return out


def descriptors(X):
    """Kinematic descriptors (clips, 154) from joints in units of stature.

    Fourteen angle, height and speed series are summarized by five percentiles, range, standard
    deviation and their mean between 63% and 81% of the clip. The values at the highest ankle, the
    highest knee and the widest stance are added.
    """
    z = X[..., 2]
    floor = z[:, :, 13:].min((1, 2))[:, None]
    series = []
    for hip, knee, ankle in ((9, 11, 13), (10, 12, 14)):
        thigh, shank = X[:, :, knee] - X[:, :, hip], X[:, :, ankle] - X[:, :, knee]
        series += [
            angle(thigh, shank),
            elevation(-thigh),
            elevation(X[:, :, ankle] - X[:, :, hip]),
            100 * (z[:, :, knee] - z[:, :, hip]),
            100 * (z[:, :, ankle] - floor),
        ]
    series += [
        elevation(X[:, :, 1] - X[:, :, 0]),
        100 * (z[:, :, 0] - floor),
        100 * np.linalg.norm((X[:, :, 13] - X[:, :, 14])[..., :2], axis=-1),
        100 * np.linalg.norm(np.gradient(X[:, :, 0], axis=1), axis=-1),
    ]
    S = np.stack(series, -1)
    summary = [
        *np.percentile(S, [2, 10, 50, 90, 98], axis=1),
        S.max(1) - S.min(1),
        S.std(1),
        S[:, 40:52].mean(1),
    ]
    highest_ankle = np.maximum(S[..., 4], S[..., 9])
    highest_knee = np.maximum(S[..., 3], S[..., 8])
    stance_width = S[..., 12]
    clip = np.arange(len(S))
    events = [S[clip, key.argmax(1)] for key in (highest_ankle, highest_knee, stance_width)]
    return np.concatenate(summary + events, -1)


def tilted_descriptors(X):
    """Descriptors for every nonzero tilt and azimuth."""
    return np.stack([[descriptors(X @ R.T) for R in tilt(d, AZIMUTHS)] for d in TILTS[1:]])


def ridge_solve(Z, y, alpha):
    mean = y.mean()
    return np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (y - mean)), mean


class Scaler:
    """Standardization with clipping at five standard deviations."""

    def __init__(self, F):
        self.mean, self.sd = F.mean(0), F.std(0) + 1e-6

    def __call__(self, F):
        return np.clip((F - self.mean) / self.sd, -5, 5)


def ridge_predict(F, y, train, test, alpha):
    scale = Scaler(F[train])
    b, mean = ridge_solve(scale(F[train]), y[train], alpha)
    return scale(F[test]) @ b + mean


def ridge_baseline(F, rule, value, group, technique, F_tilted=None, rule_tilted=None):
    """B6: one ridge model per code on descriptors, technique and the rule-program output.

    Groups are held out in turn. The penalty is chosen by the same scheme inside the training
    groups. Returns predictions (clip, code) and, if tilted input is given, (tilt, azimuth, clip,
    code).
    """
    N, C = value.shape
    one_hot = np.eye(N_TECHNIQUES)[technique]

    def inputs(F, rule, c):
        labels = np.broadcast_to(one_hot, F.shape[:-1] + (N_TECHNIQUES,))
        return np.concatenate([F, rule[..., c : c + 1], labels], -1)

    pred = np.full((N, C), np.nan, np.float32)
    pred_tilted = None
    if F_tilted is not None:
        pred_tilted = np.full(F_tilted.shape[:2] + (N, C), np.nan, np.float32)
    for c in range(C):
        known = np.isfinite(value[:, c])
        G = inputs(F, rule, c)
        G_tilted = None if F_tilted is None else inputs(F_tilted, rule_tilted, c)
        for held_out in np.unique(group):
            train = np.flatnonzero(known & (group != held_out))
            test = np.flatnonzero(known & (group == held_out))
            if not len(test):
                continue
            scale = Scaler(G[train])
            Z, y = scale(G[train]), value[train, c]
            error = np.zeros(len(ALPHAS))
            for inner in np.unique(group[train]):
                v = group[train] == inner
                for k, alpha in enumerate(ALPHAS):
                    b, mean = ridge_solve(Z[~v], y[~v], alpha)
                    error[k] += np.abs(Z[v] @ b + mean - y[v]).sum()
            b, mean = ridge_solve(Z, y, ALPHAS[error.argmin()])
            pred[test, c] = scale(G[test]) @ b + mean
            if G_tilted is not None:
                pred_tilted[:, :, test, c] = scale(G_tilted[:, :, test]) @ b + mean
    return pred, pred_tilted
