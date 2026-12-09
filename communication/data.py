"""Downloaded data RK4 residual."""

import amigo as am

from cadre_common.integration import rk4_step


class DataStep(am.Component):
    """One RK4 step of the downloaded data."""

    def __init__(self):
        super().__init__()

        self.add_data("h")

        self.add_input("Data1")
        self.add_input("Data2")
        self.add_input("Dr")

        self.add_constraint("res")

    def compute(self):
        rate = lambda s: [self.inputs["Dr"]]
        end = rk4_step(rate, [self.inputs["Data1"]], self.data["h"])

        self.constraints["res"] = self.inputs["Data2"] - end[0]
