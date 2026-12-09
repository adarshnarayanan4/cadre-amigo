"""Run the modular six-case CADRE RK4 model."""

import argparse
import sys
import time
from pathlib import Path

import amigo as am
import numpy as np

from cadre_common.constants import num_cases
from .model import (
    build_case,
    build_model,
    fix_problem,
    layout,
    set_bounds,
    set_guess,
    simulate,
)
from .results import Snapshots, parse_value, solution_of
from .tables import load_tables

if __name__ == "__main__":
    src = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(
        description="The six case CADRE problem of Hwang et al. 2014"
    )
    parser.add_argument(
        "--build", action="store_true", help="compile the model before solving"
    )
    parser.add_argument(
        "--problem",
        choices=("full", "geometry", "baseline"),
        default="full",
        help="the paper's problem",
    )
    parser.add_argument(
        "--bound",
        action="append",
        default=[],
        metavar="NAME=LOWER,UPPER",
        help="bounds for a study",
    )
    parser.add_argument(
        "--opt", action="append", default=[], metavar="KEY=VALUE", help="solver option"
    )
    args = parser.parse_args()

    data_dir = src / "data"
    build = src / "build"
    results = src / "results"
    results.mkdir(exist_ok=True)
    sys.path.insert(0, str(build))

    # The model with the data of every case
    tables = load_tables(data_dir, data_dir / "cadre_tables.npz")
    t, first, cases = layout(tables, data_dir)

    model = build_model(build_case(first))
    for i, (geo, data) in enumerate(cases):
        for name, value in data.items():
            model.set_data(f"pt{i}.{name}", value)

    set_guess(model)
    set_bounds(model)
    fix_problem(model, args.problem)
    for spec in args.bound:
        name, _, values = spec.partition("=")
        lower, upper = (float(v) for v in values.split(","))
        model.set_meta("lower", name, lower)
        model.set_meta("upper", name, upper)

    if args.build:
        model.build_module(source_dir=build, build_dir=build / "cmake")
    model.initialize()
    print(f"{model.num_variables} variables and {model.num_constraints} constraints")

    # The settings the paper's problem solves with
    options = {
        "max_iterations": 600,
        "initial_barrier_param": 0.1,
        "fraction_to_boundary": 0.995,
        "hessian_perturbation_indices": "free",
        "objective_tolerance": 1e-6,
    }
    for kv in args.opt:
        key, _, val = kv.partition("=")
        options[key] = parse_value(val)

    snapshots = Snapshots()
    options["iteration_callback"] = snapshots

    # CADRE's start, the default design with the states its run computes
    x = model.create_vector()
    x.copy(model.get_initial_point())
    t0 = time.perf_counter()
    simulate(model, x)
    print(f"Simulated the default design in {time.perf_counter() - t0:.1f} s")
    np.savez(
        results / "cadre_initial.npz", **solution_of(model, x, t, cases, "initial")
    )

    # The solve
    t0 = time.perf_counter()
    opt = am.Optimizer(model, x)
    opt_data = opt.optimize(options)
    solve_time = time.perf_counter() - t0

    x = opt.get_optimized_point()
    solution = solution_of(
        model, x, t, cases, args.problem, opt_data, solve_time, snapshots
    )

    # The result
    for i in range(num_cases):
        pt = f"pt{i}"
        SOC, I_bat = solution[f"{pt}.SOC"], solution[f"{pt}.I_bat"]
        print(
            f"Case {i}: data {solution[f'{pt}.data']:.3f}, SOC {SOC.min():.3f} to {SOC.max():.3f}, I_bat {I_bat.min():.2f} to {I_bat.max():.2f} A"
        )

    print(f"Total data {solution['total_data']:.3f}")
    print(
        f"Fin {solution['fin_angle_deg']:.2f} deg, antenna {solution['antenna_angle_deg']:.2f} deg"
    )
    print(
        f"Converged {solution['converged']} in {solution['iterations']} iterations and {solve_time:.0f} s"
    )

    # A study with its own bounds or options leaves the solutions of the paper's problems in place
    name = "cadre_study.npz" if args.bound or args.opt else f"cadre_{args.problem}.npz"
    np.savez(results / name, **solution)
    print(f"Saved {results / name}")
