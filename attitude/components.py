"""Attitude rate and reaction-wheel torque components."""

import amigo as am
import numpy as np

from cadre_common.constants import J_sc, rate_unit, torque_unit


class BodyRate(am.Component):
    """Body rates from central differences of the attitude as Attitude_RotationMtxRates and Attitude_Angular."""

    def __init__(self):
        super().__init__()

        # Rolled frames at the previous, this, and the next node
        self.add_data("O_RI", shape=(3, 9))
        self.add_data("w_prev")
        self.add_data("w_next")
        self.add_data("inv_h")

        self.add_input("gamma", shape=3)
        self.add_input("w_B", shape=3, label="body rates in rate_unit")

        self.add_constraint("res", shape=3)

    def compute(self):
        R = self.data["O_RI"]
        gamma = self.inputs["gamma"]
        w_B = self.inputs["w_B"]

        # Body frame rows at the three nodes
        O = []
        for s in range(3):
            c = am.cos(gamma[s])
            sn = am.sin(gamma[s])
            rows = [[c * R[s, j] + sn * R[s, 3 + j] for j in range(3)]]
            rows.append([-sn * R[s, j] + c * R[s, 3 + j] for j in range(3)])
            rows.append([R[s, 6 + j] for j in range(3)])
            O.append(rows)

        # Time derivative of the body frame
        inv_h = self.data["inv_h"]
        dO = [
            [
                (self.data["w_next"] * O[2][u][v] - self.data["w_prev"] * O[0][u][v])
                * inv_h
                for v in range(3)
            ]
            for u in range(3)
        ]

        rate = [0.0, 0.0, 0.0]
        for v in range(3):
            rate[0] = rate[0] + dO[2][v] * O[1][1][v]
            rate[1] = rate[1] + dO[0][v] * O[1][2][v]
            rate[2] = rate[2] + dO[1][v] * O[1][0][v]

        self.constraints["res"] = [w_B[k] - rate[k] / rate_unit for k in range(3)]


class Torque(am.Component):
    """Wheel torque from central differences of the body rates as Attitude_AngularRates and Attitude_Torque."""

    def __init__(self):
        super().__init__()

        self.add_data("w_prev")
        self.add_data("w_next")
        self.add_data("inv_h")

        self.add_input(
            "w_B", shape=(3, 3), label="body rates at the three nodes in rate_unit"
        )
        self.add_input("T_RW", shape=3, label="wheel torques in torque_unit")

        self.add_constraint("res", shape=3)

    def compute(self):
        T_RW = self.inputs["T_RW"]
        inv_h = self.data["inv_h"]

        # Body rates at the three nodes in rad/s
        w = [[rate_unit * self.inputs["w_B"][s, k] for k in range(3)] for s in range(3)]
        wdot = [
            (self.data["w_next"] * w[2][k] - self.data["w_prev"] * w[0][k]) * inv_h
            for k in range(3)
        ]

        # Angular momentum balance of the body
        Jw = [J_sc[k] * w[1][k] for k in range(3)]
        torque = [
            J_sc[0] * wdot[0] + (w[1][1] * Jw[2] - w[1][2] * Jw[1]),
            J_sc[1] * wdot[1] + (w[1][2] * Jw[0] - w[1][0] * Jw[2]),
            J_sc[2] * wdot[2] + (w[1][0] * Jw[1] - w[1][1] * Jw[0]),
        ]

        self.constraints["res"] = [T_RW[k] - torque[k] / torque_unit for k in range(3)]
