#!/bin/bash
# Run the modular six-case RK4 model with the same AMIGO/METIS stack as job 15845715.
#SBATCH --job-name=cadre-rk4-modular
#SBATCH --account=gts-gkennedy9
#SBATCH --partition=cpu-small
#SBATCH --qos=inferno
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=.external/pace/modular-rk4-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the cadre-amigo repository root}"
module purge

project_root="$PWD"
source_root="$PWD/integrated/rk4"
run_root="$PWD/.external/pace/${SLURM_JOB_ID:?}/modular_rk4"
run_pkg="$run_root/integrated/rk4"
metis_root="$PWD/.external/metis521-20261118/.pixi/envs/default"
amigo_site="$PWD/.external/metis521-20261118/site"

test "$(git -C "$PWD/.external/mersoltane-20261112/amigo" rev-parse HEAD)" = 60df638a7dc4440930b21715676ed29ca9a1157d
test -f "$metis_root/conda-meta/metis-5.2.1-h685c380_2.json"
test -f "$amigo_site/amigo/amigo.cpython-313-x86_64-linux-gnu.so"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PIXI_HOME="$PWD/.external/pixi-home"
export RATTLER_CACHE_DIR="$PWD/.external/cache/rattler"
export XDG_CACHE_HOME="$PWD/.external/cache"
export MPLCONFIGDIR="$PWD/.external/cache/matplotlib"
export CMAKE_BUILD_PARALLEL_LEVEL="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONPATH="$run_root:$amigo_site:$PWD/.external/amigo/.pixi/envs/default/lib/python3.13/site-packages"
export LD_PRELOAD="/lib64/libm.so.6:$metis_root/lib/libmetis.so"
export MODULAR_RK4_RUN_ROOT="$run_root"
export MODULAR_RK4_METIS_ROOT="$metis_root"

mkdir -p "$run_pkg/data" "$run_pkg/build" "$run_pkg/results"
cp integrated/__init__.py "$run_root/integrated/__init__.py"
while IFS= read -r -d '' source; do
    relative="${source#"$source_root"/}"
    mkdir -p "$run_pkg/$(dirname "$relative")"
    cp "$source" "$run_pkg/$relative"
done < <(find "$source_root" -type f -name '*.py' -not -path '*/__pycache__/*' -print0)
cp "$source_root/data/"* "$run_pkg/data/"
for relative in \
    cadre_common/__init__.py cadre_common/constants.py cadre_common/integration.py \
    orbit/__init__.py orbit/dynamics.py \
    attitude/__init__.py attitude/components.py attitude/frame.py \
    sun/__init__.py sun/geometry.py \
    solar/__init__.py solar/panel.py \
    thermal/__init__.py thermal/dynamics.py thermal/heat.py \
    battery/__init__.py battery/charge.py \
    power/__init__.py power/balance.py \
    reaction_wheel/__init__.py reaction_wheel/dynamics.py \
    communication/__init__.py communication/components.py communication/data.py communication/ground.py \
    parameters/__init__.py parameters/controls.py parameters/design.py; do
    mkdir -p "$run_root/$(dirname "$relative")"
    cp "$project_root/$relative" "$run_root/$relative"
done

"$PWD/.external/bin/pixi" run --locked --manifest-path "$PWD/.external/amigo/pixi.toml" python -S - <<'PY'
import hashlib
import importlib
import json
import os
from pathlib import Path
import amigo

run_root = Path(os.environ["MODULAR_RK4_RUN_ROOT"])
amigo_site = Path(os.environ["PYTHONPATH"].split(":")[1]).resolve()
native = importlib.import_module("amigo.amigo")
for module in (amigo, native):
    if not Path(module.__file__).is_relative_to(amigo_site):
        raise RuntimeError(f"Unexpected AMIGO installation: {module.__file__}")
expected_metis = (Path(os.environ["MODULAR_RK4_METIS_ROOT"]) / "lib/libmetis.so").resolve()
loaded_metis = {
    Path(line.split()[-1]).resolve()
    for line in Path("/proc/self/maps").read_text().splitlines()
    if "/libmetis.so" in line
}
if loaded_metis != {expected_metis}:
    raise RuntimeError(f"Unexpected loaded METIS libraries: {loaded_metis}")
files = sorted(path for path in run_root.rglob("*") if path.is_file() and (
    path.suffix == ".py" or path.parent.name == "data"
))
report = {
    "slurm_job_id": os.environ["SLURM_JOB_ID"],
    "source": "merged six-case-rk4 PR #3, top-level disciplines coupled in integrated/rk4",
    "amigo_revision": "60df638a7dc4440930b21715676ed29ca9a1157d",
    "amigo_python_module": amigo.__file__,
    "amigo_native_module": native.__file__,
    "metis_version": "5.2.1",
    "loaded_metis_library": str(expected_metis),
    "omp_num_threads": int(os.environ["OMP_NUM_THREADS"]),
    "start": "default_initial_design_no_checkpoint",
    "source_sha256": {
        str(path.relative_to(run_root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files
    },
    "command": "python -S -m integrated.rk4.cadre --build --problem full",
}
(run_root / "provenance.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2), flush=True)
PY

cd "$run_root"
"$project_root/.external/bin/pixi" run --locked --manifest-path "$project_root/.external/amigo/pixi.toml" \
    python -S -m integrated.rk4.cadre --build --problem full
