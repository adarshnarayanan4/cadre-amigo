"""Ground station position and line of sight."""

import numpy as np

from orbit.dynamics import RE

LAT = 42.2708
LON = -83.7264
ALT = 0.256


def quaternion_matrix(q):
    """Rotation matrices of quaternions as Comm_EarthsSpinMtx and Comm_AntRotationMtx."""
    A = np.array(
        [
            [q[0], -q[3], q[2]],
            [q[3], q[0], -q[1]],
            [-q[2], q[1], q[0]],
            [q[1], q[2], q[3]],
        ]
    )
    B = np.array(
        [
            [q[0], q[3], -q[2]],
            [-q[3], q[0], q[1]],
            [q[2], -q[1], q[0]],
            [q[1], q[2], q[3]],
        ]
    )
    return np.einsum("ru...,rv...->uv...", A, B)


def ground_station(t):
    """Earth to ground station vector in the inertial frame as Comm_GSposEarth and Comm_GSposECI."""
    theta = np.pi / 3600.0 / 24.0 * t
    zero = np.zeros_like(theta)
    O_IE = quaternion_matrix(np.array([np.cos(theta), zero, zero, -np.sin(theta)]))

    d2r = np.pi / 180.0
    cos_lat = np.cos(d2r * LAT)
    r_GS = RE + ALT
    r_e2g_E = np.array(
        [
            r_GS * cos_lat * np.cos(d2r * LON),
            r_GS * cos_lat * np.sin(d2r * LON),
            r_GS * np.sin(d2r * LAT),
        ]
    )
    return np.einsum("uvn,v->un", O_IE, r_e2g_E)


def ground_visibility(r_b2g_I, r_e2g_I):
    """Satellite to ground station line of sight with the smooth horizon of Comm_LOS."""
    Rb = 100.0
    proj = np.sum(r_b2g_I * r_e2g_I, axis=0) / RE
    x = (proj - 0) / (-Rb - 0)
    return np.where(proj > 0, 0.0, np.where(proj < -Rb, 1.0, 3 * x**2 - 2 * x**3))
