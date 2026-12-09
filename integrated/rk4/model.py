"""Assemble and initialize the six-case RK4 AMIGO model."""

from pathlib import Path

import amigo as am
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import environment as env
from . import mbi
from attitude.components import BodyRate, Torque
from battery.charge import ChargeStep
from power.balance import Battery
from communication.components import Comm
from communication.data import DataStep
from parameters.controls import ControlPoints, ControlSpline
from parameters.design import InitialConditions, Objective, Periodicity, Shared
from reaction_wheel.dynamics import WheelStep
from solar.panel import Panel
from thermal.dynamics import ThermalStep
from thermal.heat import Heat
from cadre_common.constants import (
    eps_c,
    eps_r,
    horizon,
    num_cases,
    num_ctrl,
    num_nodes,
    panel_side,
    voltage_side,
)
from .tables import case_data, control_weights


def link_controls(model, group, first, n):
    """Link the control points of the four nonzero basis functions of every node."""
    for j in range(4):
        idx = first + j
        model.link("ctrl.CP_P_comm", f"{group}.CP_P_comm[:, {j}]", src_indices=idx)
        model.link("ctrl.CP_gamma", f"{group}.CP_gamma[:, {j}]", src_indices=idx)
        model.link("ctrl.CP_Isetpt", f"{group}.CP_Isetpt[:, {j}, :]", src_indices=idx)


def link_panels(case):
    """Link every panel to its controls and temperature and add its shares to the heating and the battery power."""
    for p in range(12):
        panel = f"[{p}::12]"
        case.link("spline.gamma", f"panel.gamma{panel}")
        case.link(f"spline.Isetpt[:, {p}]", f"panel.Isetpt{panel}")
        case.link(f"battery.T[:, {voltage_side(p)}]", f"panel.T{panel}")
        case.link(f"panel.heat{panel}", f"heat.res[:, {panel_side(p)[0]}]")
        case.link(f"panel.power{panel}", "battery.power")


def build_case(first):
    """One CADRE case on its node grid with the RK4 steps."""
    N = num_nodes
    K = N - 1

    case = am.Model("case")
    case.add_component("ctrl", num_ctrl, ControlPoints())
    case.add_component("spline", N, ControlSpline())
    case.add_component("rate", N, BodyRate())
    case.add_component("torque", N, Torque())
    case.add_component("panel", 12 * N, Panel())
    case.add_component("heat", N, Heat())
    case.add_component("battery", N, Battery())
    case.add_component("comm", N, Comm())
    case.add_component("thermal", K, ThermalStep())
    case.add_component("wheel", K, WheelStep())
    case.add_component("charge", K, ChargeStep())
    case.add_component("data", K, DataStep())
    case.add_component("ic", 1, InitialConditions())
    case.add_component("periodic", 1, Periodicity())

    link_controls(case, "spline", first, N)

    # Central differences with one sided ends as in attitude.py
    nodes = np.arange(N)
    prev = np.maximum(nodes - 1, 0)
    nxt = np.minimum(nodes + 1, N - 1)
    for s, idx in enumerate((prev, nodes, nxt)):
        case.link("spline.gamma", f"rate.gamma[:, {s}]", src_indices=idx)
        case.link("rate.w_B", f"torque.w_B[:, {s}, :]", src_indices=idx)

    # Controls and states shared by the node components
    link_panels(case)
    case.link("spline.gamma", "comm.gamma")
    case.link("spline.P_comm", "battery.P_comm")
    case.link("spline.P_comm", "comm.P_comm")
    case.link("torque.T_RW", "battery.T_RW")

    # RK4 steps with the inputs held at the start of each step
    case.link("battery.T[:-1, :]", "thermal.T1")
    case.link("battery.T[1:, :]", "thermal.T2")
    case.link("heat.Q[:-1, :]", "thermal.Q")
    case.link("spline.P_comm[:-1]", "thermal.P_comm")
    case.link("battery.w_RW[:-1, :]", "wheel.w1")
    case.link("battery.w_RW[1:, :]", "wheel.w2")
    case.link("rate.w_B[:-1, :]", "wheel.w_B")
    case.link("torque.T_RW[:-1, :]", "wheel.T_RW")
    case.link("battery.SOC[:-1]", "charge.SOC1")
    case.link("battery.SOC[1:]", "charge.SOC2")
    case.link("battery.P_bat[:-1]", "charge.P_bat")
    case.link("battery.T[:-1, 4]", "charge.T_body")
    case.link("data.Data2[:-1]", "data.Data1[1:]")
    case.link("comm.Dr[:-1]", "data.Dr")

    # Initial states and the periodic charge
    case.link("battery.T[0, :]", "ic.T[0, :]")
    case.link("battery.w_RW[0, :]", "ic.w_RW[0, :]")
    case.link("data.Data1[0]", "ic.Data[0]")
    case.link("battery.SOC[0]", "periodic.SOCi[0]")
    case.link(f"battery.SOC[{N - 1}]", "periodic.SOCf[0]")

    return case


def build_model(case):
    """The six cases linked to the shared design and the total data objective."""
    model = am.Model("cadre_rk4")
    for i in range(num_cases):
        model.add_model(f"pt{i}", case)
    model.add_component("shared", 1, Shared())
    model.add_component("obj", 1, Objective(num_cases))

    # Shared design and emittance at every node of every case
    N = num_nodes
    cells = np.tile(np.arange(7), (N, 1))
    for i in range(num_cases):
        pt = f"pt{i}"
        for p in range(12):
            model.link(
                f"shared.cellInstd[0, :, {p}]",
                f"{pt}.panel.cellInstd[{p}::12, :]",
                src_indices=cells,
            )
        model.link("shared.finAngle[0]", f"{pt}.panel.finAngle")
        model.link("shared.antAngle[0]", f"{pt}.comm.antAngle")
        model.link(
            "shared.E", f"{pt}.thermal.E", src_indices=np.zeros(N - 1, dtype=int)
        )
        model.link(f"{pt}.data.Data2[{N - 2}]", f"obj.Data[0, {i}]")

    # One copy of the tables that do not change from node to node
    panel_tables = (
        "panel.cx_fin",
        "panel.cx_az",
        "panel.cx_T",
        "panel.cx_A",
        "panel.cx_I",
        "panel.voltage",
    )
    comm_tables = ("comm.cx_az", "comm.cx_el", "comm.gain")
    for names, count in ((panel_tables, 12 * N), (comm_tables, N)):
        for name in names:
            for i in range(num_cases):
                model.link(
                    f"pt0.{name}",
                    f"pt{i}.{name}",
                    src_indices=np.zeros(count, dtype=int),
                )

    return model


def launch_cases(data_dir):
    """Initial orbit and launch day of each case from launch1.dat as CADRE_mdp.py reads them."""
    launch = np.loadtxt(Path(data_dir) / "launch1.dat")
    return launch[1::2, 1:], launch[1::2, 0] - 2451545


def layout(tables, data_dir):
    """Grid, control weights, and node data of every case."""
    N = num_nodes
    h = horizon / (N - 1)
    t = np.arange(N) * h
    weights, first = control_weights(mbi.paramuni(4, num_ctrl, N))

    # Central difference weights with one sided ends
    nodes = np.arange(N)
    prev = np.maximum(nodes - 1, 0)
    nxt = np.minimum(nodes + 1, N - 1)
    w_side = np.where((nodes == 0) | (nodes == N - 1), 1.0, 0.5)

    r0s, LDs = launch_cases(data_dir)
    cases = []
    for i in range(num_cases):
        r_e2b_I = env.orbit_rk4(r0s[i], N, h)
        geo, data = case_data(tables, r_e2b_I, LDs[i], t)

        O = geo["O_RI"].reshape(9, N).T
        data["spline.N"] = weights
        data["rate.O_RI"] = np.stack([O[prev], O, O[nxt]], axis=1)
        for group in ("rate", "torque"):
            data[f"{group}.w_prev"] = w_side
            data[f"{group}.w_next"] = w_side
            data[f"{group}.inv_h"] = np.full(N, 1.0 / h)
        for group in ("thermal", "wheel", "charge", "data"):
            data[f"{group}.h"] = np.full(N - 1, h)

        cases.append((geo, data))

    return t, first, cases


def set_guess(model):
    """CADRE's starting design with resting states and the matching emittance."""
    ci = np.ones((7, 12))
    E = np.zeros(5)
    for p in range(12):
        i, mcp = panel_side(p)
        E[i] += np.sum(eps_c * ci[:, p] + eps_r - eps_r * ci[:, p]) / mcp
    model.set_meta("value", "shared.E", E)

    for i in range(num_cases):
        pt = f"pt{i}"
        model.set_meta("value", f"{pt}.spline.P_comm", 0.1)
        model.set_meta("value", f"{pt}.spline.gamma", np.pi / 4.0)
        model.set_meta("value", f"{pt}.spline.Isetpt", 0.2)
        model.set_meta("value", f"{pt}.battery.T", 273.0)
        model.set_meta("value", f"{pt}.battery.SOC", 0.5)


def set_bounds(model):
    """The battery limits of the paper as bounds on the charge and the current at every node."""
    for i in range(num_cases):
        pt = f"pt{i}"
        model.set_meta("lower", f"{pt}.battery.SOC", 0.2)
        model.set_meta("upper", f"{pt}.battery.SOC", 1.0)
        model.set_meta("lower", f"{pt}.battery.I_bat", -10.0)
        model.set_meta("upper", f"{pt}.battery.I_bat", 5.0)


def fix_problem(model, problem):
    """Equal bounds that hold the design the paper's baseline and geometry problems leave out."""
    if problem == "full":
        return

    for i in range(num_cases):
        model.set_meta("lower", f"pt{i}.ctrl.CP_gamma", np.pi / 4.0)
        model.set_meta("upper", f"pt{i}.ctrl.CP_gamma", np.pi / 4.0)

    if problem == "baseline":
        model.set_meta("lower", "shared.finAngle", np.pi / 4.0)
        model.set_meta("upper", "shared.finAngle", np.pi / 4.0)
        model.set_meta("lower", "shared.antAngle", 0.0)
        model.set_meta("upper", "shared.antAngle", 0.0)


def design_names():
    """Design variables of the CADRE MDP."""
    names = []
    for i in range(num_cases):
        pt = f"pt{i}"
        names += [
            f"{pt}.ctrl.CP_P_comm",
            f"{pt}.ctrl.CP_gamma",
            f"{pt}.ctrl.CP_Isetpt",
            f"{pt}.battery.SOC[0]",
        ]
    return names + ["shared.cellInstd", "shared.finAngle", "shared.antAngle"]


def periodic_names():
    """Periodic charge rows that the optimizer enforces and the analysis leaves out"""
    names = []
    for i in range(num_cases):
        names.append(f"pt{i}.periodic.res")
    return names


def simulate(model, x, tol=1e-9, max_iter=20):
    """States of the design in x by Newton's method on the state rows with the design held."""
    n = model.num_variables
    cons = np.asarray(model.constraint_indices)
    design = np.ravel(model.get_indices(design_names()))
    periodic = np.ravel(model.get_indices(periodic_names()))

    # The design holds its values and every row but the periodic charge defines a state
    states = np.setdiff1d(np.setdiff1d(np.arange(n), cons), design)
    rows = np.setdiff1d(cons, periodic)
    if rows.size != states.size:
        raise ValueError(f"{rows.size} state equations for {states.size} states")

    xv = x.get_vector().get_array()
    xv[cons] = 0.0
    g = model.create_vector()
    mat = model.create_matrix()

    # The model reads its data on the device when it runs there
    model.get_data_vector().copy_host_to_device()

    for it in range(max_iter):
        # Residuals of the state rows at x
        x.copy_host_to_device()
        model.eval_gradient(x, g, zero_fixed_rows=False)
        g.copy_device_to_host()
        r = np.array(g.get_vector().get_array()[rows])
        if np.max(np.abs(r)) < tol:
            return

        model.eval_hessian(x, mat, zero_fixed_rows_and_columns=False)
        mat.copy_data_device_to_host()
        _, _, _, rowp, cols = mat.get_nonzero_structure()
        K = sp.csr_matrix(
            (np.array(mat.get_data()), np.asarray(cols), np.asarray(rowp)), shape=(n, n)
        )
        xv[states] -= spla.splu(K[rows][:, states].tocsc()).solve(r)

    raise RuntimeError(
        f"The simulation of the design did not converge in {max_iter} iterations"
    )
