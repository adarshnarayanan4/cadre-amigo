"""Sun direction and line of sight."""

import numpy as np


def sun_direction(LD, t):
    """Earth to sun direction in the inertial frame as Sun_PositionECI."""
    d2r = np.pi / 180.0
    T = LD + t / 3600.0 / 24.0
    L = d2r * 280.460 + d2r * 0.9856474 * T
    g = d2r * 357.528 + d2r * 0.9856003 * T
    Lambda = L + d2r * 1.914666 * np.sin(g) + d2r * 0.01999464 * np.sin(2 * g)
    eps = d2r * 23.439 - d2r * 3.56e-7 * T
    return np.array(
        [np.cos(Lambda), np.sin(Lambda) * np.cos(eps), np.sin(Lambda) * np.sin(eps)]
    )


def sun_visibility(r_e2b_I, r_e2s_I):
    """Satellite to sun line of sight with the smooth penumbra of Sun_LOS."""
    r1 = 6378.137 * 0.85
    r2 = 6378.137
    rb = r_e2b_I[:3]
    dot = np.sum(rb * r_e2s_I, axis=0)
    cross = np.cross(rb.T, r_e2s_I.T).T
    dist = np.sqrt(np.sum(cross * cross, axis=0))
    x = (dist - r1) / (r2 - r1)
    shade = np.where(dist <= r1, 0.0, np.where(dist >= r2, 1.0, 3 * x**2 - 2 * x**3))
    return np.where(dot >= 0.0, 1.0, shade)
