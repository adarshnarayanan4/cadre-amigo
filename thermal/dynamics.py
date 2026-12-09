"""Thermal state equation and RK4 residual."""

import amigo as am

from cadre_common.constants import A_T, K_sb, cp_b, m_b
from cadre_common.integration import rk4_step


def thermal_rate(T, Q, E, P_comm):
    """Temperature rates of the fins and the body."""
    f = [Q[i] - K_sb * A_T * E[i] * T[i] ** 4 for i in range(5)]
    f[4] = f[4] + 4.0 * P_comm / m_b / cp_b
    return f


class ThermalStep(am.Component):
    """One RK4 step of the five temperatures."""

    def __init__(self):
        super().__init__()

        self.add_data("h")

        self.add_input("T1", shape=5)
        self.add_input("T2", shape=5)
        self.add_input("Q", shape=5)
        self.add_input("E", shape=5)
        self.add_input("P_comm")

        self.add_constraint("res", shape=5)

    def compute(self):
        T1 = self.inputs["T1"]
        T2 = self.inputs["T2"]
        Q = self.inputs["Q"]
        E = self.inputs["E"]
        P_comm = self.inputs["P_comm"]

        # The heating and transmitter power hold their start values over the step
        rate = lambda T: thermal_rate(T, Q, E, P_comm)
        end = rk4_step(rate, [T1[i] for i in range(5)], self.data["h"])

        self.constraints["res"] = [T2[i] - end[i] for i in range(5)]
