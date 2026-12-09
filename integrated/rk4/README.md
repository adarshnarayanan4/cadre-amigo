# Six-case RK4 model

`integrated/rk4/model.py` couples the discipline modules in the top-level
folders. `cadre.py` builds and solves the model, while `tables.py` loads its
lookup data and `results.py` saves the trajectories and optimizer history.

The implementation follows the merged `six-case-rk4` CADRE revision
`814f62cebeac7ad891f2d33c107aa7a6b680a526`. The bundled data, `mbi.py`,
and `plot_cadre.py` are unchanged copies of that revision. The physics,
model links, bounds, and optimizer settings retain the same definitions.
The source definitions can be checked from the repository root with
`python -m integrated.validation.rk4_refactor --original six_case_rk4`.

## Validation on PACE

The top-level discipline layout converged in job `16876948` using eight cores,
Mersoltane AMIGO revision `60df638a7dc4440930b21715676ed29ca9a1157d`,
and METIS 5.2.1. Wall time was 38 minutes 19 seconds. The solve took 288
optimizer iterations, reached an NLP error of `2.5061907413e-9`, and
downloaded `34241.35435175233` data units.

The 46 source definitions and 33 generated build files match the original
single-file model. All 289 optimizer log rows match the earlier modular run
`16690050`. The saved initial values match in all 93 fields, and the final
result matches in 101 of 102 fields. Only `solve_time` differs.

The PACE script requires the local `.external` Pixi, AMIGO, and METIS
installations described in the [repository README](../../README.md). Once
those are prepared, submit it from the repository root:

```sh
sbatch scripts/pace_modular_rk4_full_job.sh
```
