"""Battery charge state equation and RK4 residual."""

import amigo as am
import numpy as np

from cadre_common.constants import Cp, IR, T0, alpha_b, eta, sigma
from cadre_common.integration import rk4_step


def charge_rate(SOC, P_bat, T_body):
    """Charge rate from the battery power at the derated cell voltage."""
    voc = 3 + (am.exp(SOC) - 1.0) / (np.e - 1)
    V = IR * voc * (2.0 - am.exp(alpha_b * (T_body - T0) / T0))
    return -sigma / 24 * SOC + eta / Cp * (P_bat / V)


class ChargeStep(am.Component):
    """One RK4 step of the state of charge."""

    def __init__(self):
        super().__init__()

        self.add_data("h")

        self.add_input("SOC1")
        self.add_input("SOC2")
        self.add_input("P_bat")
        self.add_input("T_body")

        self.add_constraint("res")

    def compute(self):
        rate = lambda s: [
            charge_rate(s[0], self.inputs["P_bat"], self.inputs["T_body"])
        ]
        end = rk4_step(rate, [self.inputs["SOC1"]], self.data["h"])

        self.constraints["res"] = self.inputs["SOC2"] - end[0]
