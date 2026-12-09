"""Initial conditions, periodicity, shared design, and objective."""

import amigo as am
import numpy as np

from cadre_common.constants import eps_c, eps_r, num_cases, panel_side


class InitialConditions(am.Component):
    """Temperatures of 273 K, wheels at rest, and no data at the start of every case."""

    def __init__(self):
        super().__init__()

        self.add_input("T", shape=5)
        self.add_input("w_RW", shape=3)
        self.add_input("Data")

        self.add_constraint("res", shape=9)

    def compute(self):
        T = self.inputs["T"]
        w = self.inputs["w_RW"]

        self.constraints["res"] = (
            [T[i] - 273.0 for i in range(5)]
            + [w[k] for k in range(3)]
            + [self.inputs["Data"]]
        )


class Periodicity(am.Component):
    """The battery ends each case at its initial charge."""

    def __init__(self):
        super().__init__()

        self.add_input("SOCi")
        self.add_input("SOCf")

        self.add_constraint("res")

    def compute(self):
        self.constraints["res"] = self.inputs["SOCi"] - self.inputs["SOCf"]


class Shared(am.Component):
    """Design shared by all cases and the radiating emittance of the fins and the body."""

    def __init__(self):
        super().__init__()

        self.add_input("cellInstd", shape=(7, 12), lower=0.0, upper=1.0, value=1.0)
        self.add_input("finAngle", lower=0.0, upper=np.pi / 2.0, value=np.pi / 4.0)
        self.add_input("antAngle", lower=-np.pi / 4.0, upper=np.pi / 4.0, value=0.0)
        self.add_input("E", shape=5, label="emittance over heat capacity")

        self.add_constraint("res", shape=5)

    def compute(self):
        ci = self.inputs["cellInstd"]
        E = self.inputs["E"]

        total = [0.0] * 5
        for p in range(12):
            emittance = 0.0
            for c in range(7):
                emittance = emittance + (eps_c * ci[c, p] + eps_r - eps_r * ci[c, p])
            i, mcp = panel_side(p)
            total[i] = total[i] + emittance / mcp

        self.constraints["res"] = [E[i] - total[i] for i in range(5)]


class Objective(am.Component):
    """The data downloaded over all cases, maximized."""

    def __init__(self, num_cases):
        super().__init__()
        self.num_cases = num_cases

        self.add_input("Data", shape=num_cases, label="final downloaded data")

        self.add_objective("obj")

    def compute(self):
        Data = self.inputs["Data"]

        total = 0.0
        for i in range(self.num_cases):
            total = total - Data[i]

        self.objective["obj"] = total
