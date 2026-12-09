import argparse
import shutil
import subprocess
import sys
from pathlib import Path


SYSTEMS = (
    ("orbit", "implicit", r"\text{Orbit Dynamics}"),
    ("attitude", "implicit", r"\text{Attitude Dynamics}"),
    ("illumination", "explicit", r"\text{Cell Illumination}"),
    ("temperature", "implicit", r"\text{Temperature}"),
    ("solar", "explicit", r"\text{Solar Power}"),
    ("energy", "implicit", r"\text{Energy Storage}"),
    ("communication", "implicit", r"\text{Communication}"),
)

INPUTS = (
    ("attitude", r"\text{Roll angle}"),
    ("temperature", r"\text{Comm power}"),
    ("solar", r"\text{Panel current}"),
    ("energy", r"\text{Comm power}"),
    ("communication", r"\text{Comm power}"),
)

CONNECTIONS = (
    ("orbit", "illumination", r"\text{Position}"),
    ("orbit", "communication", r"\text{Position}"),
    ("attitude", "illumination", r"\text{Attitude}"),
    ("attitude", "energy", r"\text{Actuator power}"),
    ("attitude", "communication", r"\text{Attitude}"),
    ("illumination", "temperature", r"\text{Exp. area}"),
    ("illumination", "solar", r"\text{Exp. area}"),
    ("temperature", "solar", r"\text{Temperature}"),
    ("temperature", "energy", r"\text{Temperature}"),
    ("solar", "energy", r"\text{Solar power}"),
)

OUTPUTS = (
    ("energy", r"\text{Constraints}"),
    ("communication", r"\text{Data downloaded}"),
)


def draw(pyxdsm_root: Path, output_dir: Path) -> None:
    pyxdsm_root = pyxdsm_root.resolve()
    if not (pyxdsm_root / "pyxdsm/XDSM.py").is_file():
        raise FileNotFoundError(f"pyXDSM not found at {pyxdsm_root}")

    branch = subprocess.check_output(
        ["git", "-C", str(pyxdsm_root), "branch", "--show-current"], text=True
    ).strip()
    if branch != "new-colors":
        raise ValueError(f"Expected pyXDSM's new-colors branch, found {branch!r}")

    sys.path.insert(0, str(pyxdsm_root))
    from pyxdsm.XDSM import XDSM, FUNC, IFUNC, LEFT

    diagram = XDSM(use_sfmath=False)
    for name, kind, label in SYSTEMS:
        diagram.add_system(name, IFUNC if kind == "implicit" else FUNC, label)
    for name, label in INPUTS:
        diagram.add_input(name, label)
    for source, target, label in CONNECTIONS:
        diagram.connect(source, target, label)
    for name, label in OUTPUTS:
        diagram.add_output(name, label, side=LEFT)

    output_dir.mkdir(parents=True, exist_ok=True)
    diagram.write("cadre_xdsm", build=False, outdir=str(output_dir))

    # Keep the generated TikZ self-contained in the output directory.
    style_source = pyxdsm_root / "pyxdsm/diagram_styles.tex"
    shutil.copy2(style_source, output_dir / "diagram_styles.tex")
    tikz = output_dir / "cadre_xdsm.tikz"
    tikz.write_text(
        tikz.read_text().replace(str(style_source.with_suffix("")), "diagram_styles")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pyxdsm-root", type=Path, default=Path(".external/pyxdsm-new-colors")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("visualizations/xdsm")
    )
    args = parser.parse_args()
    draw(args.pyxdsm_root, args.output)


if __name__ == "__main__":
    main()
