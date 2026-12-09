"""Rolled frame and its rates."""

import numpy as np


def rolled_frame(r_e2b_I):
    """Rotation from the inertial frame to the rolled frame as Attitude_Attitude."""
    r = r_e2b_I[0:3]
    v = r_e2b_I[3:]
    normr = np.sqrt(np.sum(r * r, axis=0))
    normv = np.sqrt(np.sum(v * v, axis=0))
    normr = np.where(normr < 1e-10, 1e-10, normr)
    normv = np.where(normv < 1e-10, 1e-10, normv)
    r = r / normr
    v = v / normv

    # The cross product matrix of v applied to r and then to iB
    iB = np.array(
        [
            -v[2] * r[1] + v[1] * r[2],
            v[2] * r[0] - v[0] * r[2],
            -v[1] * r[0] + v[0] * r[1],
        ]
    )
    jB = -np.array(
        [
            -v[2] * iB[1] + v[1] * iB[2],
            v[2] * iB[0] - v[0] * iB[2],
            -v[1] * iB[0] + v[0] * iB[1],
        ]
    )
    return np.stack([iB, jB, -v])


def frame_rates(orbit, t, delta=10.0):
    """Rolled frame with its first and second time derivatives by fourth order central differences."""
    O = [rolled_frame(orbit(t + k * delta)) for k in (-2, -1, 0, 1, 2)]
    O1 = (O[0] - 8.0 * O[1] + 8.0 * O[3] - O[4]) / (12.0 * delta)
    O2 = (-O[0] + 16.0 * O[1] - 30.0 * O[2] + 16.0 * O[3] - O[4]) / (12.0 * delta**2)
    return O[2], O1, O2
