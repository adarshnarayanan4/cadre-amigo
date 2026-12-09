"""Reaction wheel state equation and RK4 residual."""

import amigo as am

from cadre_common.constants import J_RW, rate_unit, torque_unit
from cadre_common.integration import rk4_step


def wheel_rate(w, w_B, T_RW):
    """Wheel speed rates in the rotating body frame."""
    cross = [
        -w_B[2] * w[1] + w_B[1] * w[2],
        w_B[2] * w[0] - w_B[0] * w[2],
        -w_B[1] * w[0] + w_B[0] * w[1],
    ]
    return [-T_RW[k] / J_RW - cross[k] for k in range(3)]


class WheelStep(am.Component):
    """One RK4 step of the three wheel speeds."""

    def __init__(self):
        super().__init__()

        self.add_data("h")

        self.add_input("w1", shape=3)
        self.add_input("w2", shape=3)
        self.add_input("w_B", shape=3)
        self.add_input("T_RW", shape=3)

        self.add_constraint("res", shape=3)

    def compute(self):
        w1 = self.inputs["w1"]
        w2 = self.inputs["w2"]

        # Body rates and wheel torques in rad/s and N m
        w_B = [rate_unit * self.inputs["w_B"][k] for k in range(3)]
        T_RW = [torque_unit * self.inputs["T_RW"][k] for k in range(3)]

        rate = lambda w: wheel_rate(w, w_B, T_RW)
        end = rk4_step(rate, [w1[k] for k in range(3)], self.data["h"])

        self.constraints["res"] = [w2[k] - end[k] for k in range(3)]
