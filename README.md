# CADRE-AMIGO

CADRE-AMIGO implements the six-case
[CADRE CubeSat benchmark](https://github.com/OpenMDAO/CADRE) with
[AMIGO](https://github.com/Mersoltane/amigo). Each case uses 1,500 time nodes
and fourth-order Runge–Kutta (RK4) integration. The spacecraft disciplines
live in separate top-level packages and are coupled in `integrated/rk4`.

## Code layout

- `orbit/`, `attitude/`, `sun/`, `solar/`, `thermal/`, `battery/`, `power/`, `reaction_wheel/`, and `communication/` contain the discipline components.
- `parameters/` contains the control splines and shared design variables.
- `cadre_common/` contains constants and the shared RK4 step.
- `integrated/rk4/model.py` couples the disciplines across six launch cases.
- `integrated/rk4/cadre.py` sets up and solves the optimization problem.
- `integrated/reporting/` contains the saved-result plotter and XDSM generator.
- `integrated/validation/rk4_refactor.py` checks the modular code against the merged single-file AMIGO implementation.
- `six_case_rk4/` retains that merged single-file implementation for comparison.
- `bspline_rk4/` retains the earlier B-spline development example.

## Run and validation

The model requires a compatible AMIGO installation. The PACE run described
below used [Mersoltane/amigo](https://github.com/Mersoltane/amigo) revision
`60df638a7dc4440930b21715676ed29ca9a1157d`, METIS 5.2.1, and eight
CPU cores. From the repository root, the model entry point is:

```sh
python -m integrated.rk4.cadre --build --problem full
```

The PACE submission script is `scripts/pace_modular_rk4_full_job.sh`. It uses
local dependencies under `.external/`, including a Pixi environment and the
pinned AMIGO and METIS builds. Those dependencies must be prepared before
submitting the script from a new checkout. Run outputs are written under
`.external/pace/JOB_ID/`.

The modular RK4 model converged in PACE job `16876948` in 38 minutes
19 seconds. It took 288 optimizer iterations and reached an NLP error of
`2.5061907413e-9`. Its six-case total downloaded data was
`34241.35435175233` CADRE units. The source definitions, generated build
files, and saved solution were compared with the merged single-file AMIGO
implementation; details are in the [RK4 validation notes](integrated/rk4/README.md).
To compare the modular source with the merged single-file implementation:

```sh
python -m integrated.validation.rk4_refactor --original six_case_rk4
```

## Relationship to the OpenMDAO reference

The AMIGO model follows the CADRE disciplines and RK4 time integration. It
applies the battery state-of-charge and current limits at every time node;
the [OpenMDAO reference](https://github.com/OpenMDAO/CADRE/blob/master/CADRE/battery.py)
aggregates each limit across time with a KS function. The control profiles
and lookup tables use B-splines as in the reference. AMIGO evaluates the
lookup-table splines, while a Python MBI port prepares the spline basis and
lookup-table fits. The optimization uses AMIGO's optimizer rather than the
reference's pyOptSparse/SNOPT setup. These differences matter when comparing
optimized results.

## Citation

When citing this implementation, use the
[smdogroup/cadre-amigo repository](https://github.com/smdogroup/cadre-amigo)
and identify the commit used for the reported results. Cite the
[original CADRE repository](https://github.com/OpenMDAO/CADRE) and its
associated paper for the benchmark formulation.
