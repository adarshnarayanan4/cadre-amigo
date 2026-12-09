"""Control point and spline components."""

import amigo as am
import numpy as np


class ControlPoints(am.Component):
    """Control points of the three profiles of one case."""

    def __init__(self):
        super().__init__()

        # Control point bounds and starting values of examples/mdp.py
        self.add_input("CP_P_comm", lower=0.0, upper=25.0, value=0.1)
        self.add_input("CP_gamma", lower=0.0, upper=np.pi / 2.0, value=np.pi / 4.0)
        self.add_input("CP_Isetpt", shape=12, lower=0.0, upper=0.4, value=0.2)


class ControlSpline(am.Component):
    """Profile values at one node from the four control points of its span."""

    def __init__(self):
        super().__init__()

        # Weights of the four nonzero basis functions at this node
        self.add_data("N", shape=4)

        self.add_input("CP_P_comm", shape=4)
        self.add_input("CP_gamma", shape=4)
        self.add_input("CP_Isetpt", shape=(4, 12))

        self.add_input("P_comm", label="communication power")
        self.add_input("gamma", label="roll angle")
        self.add_input("Isetpt", shape=12, label="panel currents")

        self.add_constraint("res", shape=14)

    def compute(self):
        N = self.data["N"]
        CP_P_comm = self.inputs["CP_P_comm"]
        CP_gamma = self.inputs["CP_gamma"]
        CP_Isetpt = self.inputs["CP_Isetpt"]
        Isetpt = self.inputs["Isetpt"]

        P_comm = 0.0
        gamma = 0.0
        for j in range(4):
            P_comm = P_comm + N[j] * CP_P_comm[j]
            gamma = gamma + N[j] * CP_gamma[j]

        res = [self.inputs["P_comm"] - P_comm, self.inputs["gamma"] - gamma]
        for p in range(12):
            current = 0.0
            for j in range(4):
                current = current + N[j] * CP_Isetpt[j, p]
            res.append(Isetpt[p] - current)

        self.constraints["res"] = res
