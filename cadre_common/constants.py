"""Problem dimensions, physical constants, and geometric helpers."""

import amigo as am
import numpy as np

# Problem sizes of the CADRE paper
num_nodes = 1500
num_ctrl = 300
num_cases = 6

# The 12 hour window in seconds
horizon = 43200.0

# Thermal constants of thermal_temperature.py in SI units
m_f, m_b = 0.4, 2.0
cp_f, cp_b = 0.6e3, 2.0e3
A_T = 2.66e-3
alpha_c, alpha_r = 0.9, 0.2
eps_c, eps_r = 0.87, 0.88
q_sol = 1360.0
K_sb = 5.67051e-8

# Battery constants of battery.py with the capacity in coulombs
sigma = 1e-10
eta = 0.99
Cp = 2900.0 * 0.001 * 3600.0
IR = 0.9
T0 = 293.0
alpha_b = np.log(1 / 1.1**5)

# Reaction wheel constants of reactionwheel.py
V_rw, a_rw, b_rw, I0_rw = 4.0, 4.9e-4, 4.5e2, 0.017
J_RW = 2.8e-5

# Spacecraft inertia of Attitude_Torque
J_sc = (0.018, 0.018, 0.006)

# Units of the body rates and wheel torques that keep the wheel steps of order one
rate_unit = 1e-2
torque_unit = 1e-6

# Link budget of Comm_BitRate
alpha_comm = (
    299792458**2
    * 10 ** (12.9 / 10.0)
    * 10 ** (-2.0 / 10.0)
    / 16.0
    / (2 * np.arccos(0.0)) ** 2
    / 437e6**2
    / 1.3806503e-23
    / 10 ** (5.0 / 10.0)
    / 500.0
    / 1e6
)


def panel_side(p):
    """Temperature that heats panel p and the mass and heat capacity it heats."""
    if p < 4:
        return 4, m_b * cp_b
    return (p + 1) % 4, m_f * cp_f


def voltage_side(p):
    """Temperature that sets the cell voltage of panel p."""
    return 4 if p < 4 else p % 4


def rotate_roll(gamma, v):
    """Components of a rolled frame vector in the body frame."""
    c = am.cos(gamma)
    s = am.sin(gamma)
    return [c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2]]


def azimuth_of(x, y):
    """Azimuth on [0, 2 pi) with the branch of kinematics.arctan."""
    return np.pi + am.atan2(-y, -x)
