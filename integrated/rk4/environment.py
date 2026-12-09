"""Case geometry assembled from the orbit, attitude, sun, and ground station disciplines."""

import numpy as np

from attitude.frame import rolled_frame, frame_rates
from communication.ground import ground_station, ground_visibility
from orbit.dynamics import orbit_dense, orbit_rate, orbit_rk4
from sun.geometry import sun_direction, sun_visibility


def geometry(r_e2b_I, LD, t):
    """Frame, sun, and ground station data at the time points of one case.

    The roll is a rotation about the third axis of the rolled frame, so the
    sun elevation, the ground station distance, and both lines of sight do not
    depend on the design. The sun and ground station vectors are kept in the
    rolled frame, where the components rotate them by the roll angle.
    """
    O_RI = rolled_frame(r_e2b_I)
    r_e2s_I = sun_direction(LD, t)
    r_e2g_I = ground_station(t)
    r_b2g_I = r_e2g_I - r_e2b_I[:3]

    sun = np.einsum("uvn,vn->un", O_RI, r_e2s_I)
    ground = np.einsum("uvn,vn->un", O_RI, r_b2g_I)
    norm = np.sqrt(np.sum(sun * sun, axis=0))
    norm = np.where(norm < 1e-15, 1e-5, norm)
    return {
        "O_RI": O_RI,
        "sun": sun,
        "elevation": np.arccos(sun[2] / norm),
        "LOS": sun_visibility(r_e2b_I, r_e2s_I),
        "ground": ground,
        "dist": np.sqrt(np.sum(ground * ground, axis=0)),
        "CommLOS": ground_visibility(r_b2g_I, r_e2g_I),
    }
