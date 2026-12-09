"""Orbit dynamics and orbit integration."""

import numpy as np
from scipy.integrate import solve_ivp

MU = 398600.44
RE = 6378.137
J2 = 1.08264e-3
J3 = -2.51e-6
J4 = -1.60e-6
C1 = -MU
C2 = -1.5 * MU * J2 * RE**2
C3 = -2.5 * MU * J3 * RE**3
C4 = 1.875 * MU * J4 * RE**4


def orbit_rate(state):
    """Rate of the position and velocity in km and km/s as Orbit_Dynamics.f_dot."""
    x = state[0]
    y = state[1]
    z = state[2] if abs(state[2]) > 1e-15 else 1e-5

    z2 = z * z
    z3 = z2 * z
    z4 = z3 * z
    r = np.sqrt(x * x + y * y + z2)
    r2 = r * r
    r3 = r2 * r
    r4 = r3 * r
    r5 = r4 * r
    r7 = r5 * r * r

    T2 = 1 - 5 * z2 / r2
    T3 = 3 * z - 7 * z3 / r2
    T4 = 1 - 14 * z2 / r2 + 21 * z4 / r4
    T3z = 3 * z - 0.6 * r2 / z
    T4z = 4 - 28.0 / 3.0 * z2 / r2

    f = np.zeros(6)
    f[0:3] = state[3:]
    f[3:] = state[0:3] * (C1 / r3 + C2 / r5 * T2 + C3 / r7 * T3 + C4 / r7 * T4)
    f[5] += z * (2.0 * C2 / r5 + C3 / r7 * T3z + C4 / r7 * T4z)
    return f


def orbit_rk4(r0, n, h):
    """Orbit on the CADRE grid by the RK4 steps of rk4.py, one column per node."""
    y = np.zeros((n, 6))
    y[0] = r0
    for k in range(n - 1):
        a = orbit_rate(y[k])
        b = orbit_rate(y[k] + h / 2.0 * a)
        c = orbit_rate(y[k] + h / 2.0 * b)
        d = orbit_rate(y[k] + h * c)
        y[k + 1] = y[k] + h / 6.0 * (a + 2 * (b + c) + d)
    return y.T


def orbit_dense(r0, t_end, margin=60.0):
    """Continuous orbit from a tight integration that also covers a margin past both ends."""
    rate = lambda s, y: orbit_rate(y)
    opts = dict(method="DOP853", rtol=1e-13, atol=1e-10, dense_output=True)
    ahead = solve_ivp(rate, (0.0, t_end + margin), r0, **opts)
    behind = solve_ivp(rate, (0.0, -margin), r0, **opts)

    def orbit(t):
        t = np.atleast_1d(np.asarray(t, dtype=float))
        out = np.empty((6, len(t)))
        past = t < 0.0
        out[:, ~past] = ahead.sol(t[~past])
        if np.any(past):
            out[:, past] = behind.sol(t[past])
        return out

    return orbit
