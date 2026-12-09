"""Extract CADRE trajectories and optimizer history."""

import numpy as np

from cadre_common.constants import (
    I0_rw,
    V_rw,
    a_rw,
    b_rw,
    num_cases,
    num_nodes,
    torque_unit,
)


def data_trajectory(x, pt):
    """Downloaded data of a case at every node, zero at the start."""
    return np.concatenate([[0.0], np.asarray(x[f"{pt}.data.Data2"])])


def solar_power(x, pt):
    """Solar power of a case as the battery power plus the transmitter, wheel, and bus loads."""
    w = np.asarray(x[f"{pt}.battery.w_RW"])
    T_RW = np.asarray(x[f"{pt}.torque.T_RW"])
    P_RW = V_rw * (a_rw * w + b_rw * torque_unit * T_RW) ** 2 + V_rw * I0_rw
    return (
        np.asarray(x[f"{pt}.battery.P_bat"])
        + 5.0 * np.asarray(x[f"{pt}.spline.P_comm"])
        + P_RW.sum(axis=1)
        + 2.0
    )


class Snapshots:
    """Data and charge trajectories of every case at every fiftieth iterate."""

    def __init__(self, every=50):
        self.every = every
        self.iters = []
        self.data = []
        self.SOC = []

    def __call__(self, k, x):
        if k % self.every:
            return

        x.copy_device_to_host()
        self.iters.append(k)
        self.data.append([data_trajectory(x, f"pt{i}") for i in range(num_cases)])
        self.SOC.append([np.asarray(x[f"pt{i}.battery.SOC"]) for i in range(num_cases)])


def solution_of(
    model, x, t, cases, problem, opt_data=None, solve_time=0.0, snapshots=None
):
    """The design, the trajectories of every case, and the history of the solve at a point."""
    x.copy_device_to_host()

    solution = {
        "problem": problem,
        "t": t,
        "fin_angle_deg": np.degrees(float(x["shared.finAngle"][0])),
        "antenna_angle_deg": np.degrees(float(x["shared.antAngle"][0])),
        "cellInstd": np.asarray(x["shared.cellInstd"]).reshape(7, 12),
        "iterations": 0 if opt_data is None else len(opt_data["iterations"]),
        "solve_time": solve_time,
        "converged": False if opt_data is None else bool(opt_data["converged"]),
    }

    total = 0.0
    for i, (geo, _) in enumerate(cases):
        pt = f"pt{i}"
        data = data_trajectory(x, pt)
        total += data[-1]

        solution[f"{pt}.data"] = data[-1]
        solution[f"{pt}.data_t"] = data
        solution[f"{pt}.P_sol"] = solar_power(x, pt)
        solution[f"{pt}.LOS"] = np.asarray(geo["LOS"])
        solution[f"{pt}.CommLOS"] = np.asarray(geo["CommLOS"])
        for name in ("T", "w_RW", "SOC", "I_bat"):
            solution[f"{pt}.{name}"] = np.asarray(x[f"{pt}.battery.{name}"])
        for name in ("P_comm", "gamma", "Isetpt"):
            solution[f"{pt}.{name}"] = np.asarray(x[f"{pt}.spline.{name}"])
        solution[f"{pt}.gain"] = np.asarray(x[f"{pt}.comm.Gt"])
        solution[f"{pt}.A_exp"] = np.asarray(x[f"{pt}.panel.A_exp"]).reshape(
            num_nodes, 12
        )

    solution["total_data"] = total

    if opt_data is not None:
        for name in (
            "nlp_error",
            "inf_pr",
            "inf_du",
            "compl",
            "barrier_param",
            "objective",
        ):
            solution[f"hist_{name}"] = np.array(
                [it[name] for it in opt_data["iterations"]]
            )

    if snapshots is not None and snapshots.iters:
        solution["snap_iters"] = np.array(snapshots.iters)
        solution["snap_data"] = np.array(snapshots.data)
        solution["snap_SOC"] = np.array(snapshots.SOC)

    return solution


def parse_value(text):
    """Option value as a bool, an int, a float, or a string."""
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text
