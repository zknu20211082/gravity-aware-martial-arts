"""Random whole-body tilts with angle |N(0, sigma)| about a uniform horizontal axis."""

import numpy as np
from scipy.stats import norm

from gravattn.geometry import EZ, rodrigues, tilt

N_AZIMUTH_NODES = 72


def angle_nodes(sigma, n):
    """Midpoint quantiles of |N(0, sigma)|."""
    return sigma * norm.ppf(0.5 + 0.5 * (np.arange(n) + 0.5) / n)


def azimuth_nodes():
    return 2 * np.pi * (np.arange(N_AZIMUTH_NODES) + 0.5) / N_AZIMUTH_NODES


def tilt_nodes(sigma, n=200):
    """Rotation matrices at the quadrature nodes of the tilt distribution."""
    return np.concatenate([tilt(a, azimuth_nodes()) for a in angle_nodes(sigma, n)])


def elevation_sd(elevation, sigma, n=400):
    """Standard deviation of the elevation of a bone after a random tilt, in degrees.

    This is the error floor of a rotation-invariant predictor for an otherwise known pose.
    """
    e = np.radians(elevation)
    t = np.radians(angle_nodes(sigma, n))[:, None]
    sine = np.cos(t) * np.sin(e) + np.sin(t) * np.cos(azimuth_nodes()) * np.cos(e)
    return np.degrees(np.arcsin(np.clip(sine, -1, 1))).std()


def sample_tilts(sigma, n):
    """Angles (degrees) and azimuths for the controlled experiment. The seed depends on sigma."""
    rng = np.random.default_rng(int(1000 + 10 * sigma))
    return np.abs(rng.normal(0, sigma, n)), rng.uniform(0, 2 * np.pi, n)


def in_kinect_frame(R, yaw):
    """The rotation R expressed in the Kinect coordinate system, which is turned by yaw degrees."""
    Z = rodrigues(EZ, np.radians(yaw))
    return Z.T @ R @ Z
