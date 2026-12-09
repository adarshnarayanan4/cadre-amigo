"""Thermal heat-balance component."""

import amigo as am
import numpy as np


class Heat(am.Component):
    """Absorbed solar heating of the four fins and the body that the panels add up."""

    def __init__(self):
        super().__init__()

        self.add_input("Q", shape=5, label="absorbed solar heating")

        self.add_constraint("res", shape=5)

    def compute(self):
        Q = self.inputs["Q"]
        self.constraints["res"] = [Q[i] for i in range(5)]
