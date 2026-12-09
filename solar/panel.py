"""Solar exposure, voltage, and heating components."""

import amigo as am
import numpy as np

from cadre_common.constants import alpha_c, alpha_r, azimuth_of, q_sol, rotate_roll


class Panel(am.Component):
    """Exposed areas, absorbed sunlight, and electric power of one solar panel at one node."""

    def __init__(self):
        super().__init__()

        # Exposed area spline over azimuth of the seven cells with the elevation axis contracted
        self.add_data("area", shape=(10, 28))

        # Sun direction in the rolled frame and the sun line of sight
        self.add_data("sun", shape=3)
        self.add_data("LOS")

        # Mass times specific heat of the fin or the body that the panel heats
        self.add_data("mcp")

        # Coordinate splines of the fin, azimuth, temperature, area, and current axes
        self.add_data("cx_fin", shape=4)
        self.add_data("cx_az", shape=10)
        self.add_data("cx_T", shape=6)
        self.add_data("cx_A", shape=6)
        self.add_data("cx_I", shape=15)

        # Cell voltage spline over current with one column per temperature and area pair
        self.add_data("voltage", shape=(15, 36))

        self.add_input("gamma")
        self.add_input("finAngle")
        self.add_input("cellInstd", shape=7)
        self.add_input("T", label="temperature that sets the cell voltage")
        self.add_input("Isetpt", label="panel current")
        self.add_input("A_exp", label="exposed area of the panel")

        # Shares of the heating of the fin or the body and of the battery power
        self.add_constraint("heat")
        self.add_constraint("power")
        self.add_constraint("exposed")

    def compute(self):
        LOS = self.data["LOS"]
        ci = self.inputs["cellInstd"]
        Isetpt = self.inputs["Isetpt"]

        # Sun azimuth in the body frame and the exposed area of each cell
        sun = rotate_roll(self.inputs["gamma"], self.data["sun"])
        t_az = am.bspline_inverse(self.data["cx_az"], azimuth_of(sun[0], sun[1]), 4)
        t_fin = am.bspline_inverse(self.data["cx_fin"], self.inputs["finAngle"], 4)
        fin = [am.bspline_basis(t_fin, a, 4, 4) for a in range(4)]

        area = []
        for c in range(7):
            value = 0.0
            for a in range(4):
                value = value + fin[a] * am.bspline(
                    self.data["area"], t_az, 4, column=7 * a + c
                )
            area.append(value)

        # Exposed area of the panel before the line of sight
        total_area = area[0]
        for c in range(1, 7):
            total_area = total_area + area[c]

        self.constraints["exposed"] = self.inputs["A_exp"] - total_area

        # Sunlight absorbed by the cells and the radiators
        absorbed = 0.0
        for c in range(7):
            alpha = alpha_c * ci[c] + alpha_r - alpha_r * ci[c]
            absorbed = absorbed + alpha * area[c]

        self.constraints["heat"] = -(absorbed * (q_sol * LOS) / self.data["mcp"])

        # Temperature and current axes of the voltage spline contracted once for the panel
        tT = am.bspline_inverse(self.data["cx_T"], self.inputs["T"], 3)
        tI = am.bspline_inverse(self.data["cx_I"], Isetpt, 3)

        W = []
        for b in range(6):
            value = 0.0
            for a in range(6):
                spline = am.bspline(self.data["voltage"], tI, 3, column=6 * a + b)
                value = value + am.bspline_basis(tT, a, 6, 3) * spline
            W.append(value)

        # Panel voltage as the sum of its seven cell voltages
        V = 0.0
        for c in range(7):
            tA = am.bspline_inverse(self.data["cx_A"], LOS * area[c], 3)
            cell = 0.0
            for b in range(6):
                cell = cell + am.bspline_basis(tA, b, 6, 3) * W[b]
            V = V + cell

        self.constraints["power"] = -(V * Isetpt)
