"""Battery current and power-balance component."""

import amigo as am
import numpy as np

from cadre_common.constants import I0_rw, IR, T0, V_rw, a_rw, alpha_b, b_rw, torque_unit


class Battery(am.Component):
    """Battery power after the loads and the battery current at one node."""

    def __init__(self):
        super().__init__()

        self.add_input("T", shape=5, label="temperatures")
        self.add_input("w_RW", shape=3)
        self.add_input("T_RW", shape=3, label="wheel torques in torque_unit")
        self.add_input("SOC")
        self.add_input("P_comm")
        self.add_input("P_bat", label="battery power")
        self.add_input("I_bat", label="battery current")

        # Battery power with the loads that the twelve panel powers complete
        self.add_constraint("power")
        self.add_constraint("current")

    def compute(self):
        T = self.inputs["T"]
        w = self.inputs["w_RW"]
        T_RW = self.inputs["T_RW"]
        P_bat = self.inputs["P_bat"]

        # Transmitter, wheels, and the 2 W bus load
        P_RW = [
            V_rw * (a_rw * w[k] + b_rw * torque_unit * T_RW[k]) ** 2 + V_rw * I0_rw
            for k in range(3)
        ]
        load = 5.0 * self.inputs["P_comm"] + (P_RW[0] + P_RW[1] + P_RW[2]) + 2.0

        self.constraints["power"] = P_bat + load

        # Battery current at the open circuit voltage derated by the body temperature
        voc = 3.0 + (am.exp(self.inputs["SOC"]) - 1.0) / (np.e - 1)
        V_bat = IR * voc * (2.0 - am.exp(alpha_b * (T[4] - T0) / T0))

        self.constraints["current"] = self.inputs["I_bat"] - P_bat / V_bat
