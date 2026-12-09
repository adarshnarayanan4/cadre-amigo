"""Antenna gain and communication component."""

import amigo as am
import numpy as np

from cadre_common.constants import alpha_comm, azimuth_of, rotate_roll


class Comm(am.Component):
    """Antenna gain and download rate as Comm_VectorAnt, Comm_GainPattern, and Comm_BitRate."""

    def __init__(self):
        super().__init__()

        # Ground station vector in the rolled frame, its distance, and line of sight
        self.add_data("ground", shape=3)
        self.add_data("dist")
        self.add_data("CommLOS")

        # Gain spline over azimuth with one column per elevation control point
        self.add_data("cx_az", shape=15)
        self.add_data("cx_el", shape=15)
        self.add_data("gain", shape=(15, 15))

        self.add_input("gamma")
        self.add_input("antAngle")
        self.add_input("P_comm")
        self.add_input("Gt", label="transmitter gain")
        self.add_input("Dr", label="download rate")

        self.add_constraint("res", shape=2)

    def compute(self):
        r_B = rotate_roll(self.inputs["gamma"], self.data["ground"])

        # Antenna rotation about the diagonal axis of the body frame
        half = 0.5 * self.inputs["antAngle"]
        q = [am.cos(half), am.sin(half) / np.sqrt(2), -am.sin(half) / np.sqrt(2), 0.0]
        A = [
            [q[0], -q[3], q[2]],
            [q[3], q[0], -q[1]],
            [-q[2], q[1], q[0]],
            [q[1], q[2], q[3]],
        ]
        B = [
            [q[0], q[3], -q[2]],
            [-q[3], q[0], q[1]],
            [q[2], -q[1], q[0]],
            [q[1], q[2], q[3]],
        ]

        r_A = []
        for u in range(3):
            value = 0.0
            for v in range(3):
                O_uv = (
                    A[0][u] * B[0][v]
                    + A[1][u] * B[1][v]
                    + A[2][u] * B[2][v]
                    + A[3][u] * B[3][v]
                )
                value = value + O_uv * r_B[v]
            r_A.append(value)

        # Gain at the azimuth and elevation of the station in the antenna frame
        dist = self.data["dist"]
        t_az = am.bspline_inverse(self.data["cx_az"], azimuth_of(r_A[0], r_A[1]), 4)
        t_el = am.bspline_inverse(self.data["cx_el"], am.acos(r_A[2] / dist), 4)

        gain = 0.0
        for j in range(15):
            gain = gain + am.bspline_basis(t_el, j, 15, 4) * am.bspline(
                self.data["gain"], t_az, 4, column=j
            )

        # Download rate of the link budget
        rate = (
            alpha_comm
            * self.inputs["P_comm"]
            * self.inputs["Gt"]
            * self.data["CommLOS"]
            / (dist * 1e3) ** 2
        )

        self.constraints["res"] = [self.inputs["Gt"] - gain, self.inputs["Dr"] - rate]
