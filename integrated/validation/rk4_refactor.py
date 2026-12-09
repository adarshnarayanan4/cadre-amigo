"""Compare the modular RK4 model with the merged single-file source."""

import argparse
import ast
from pathlib import Path

SOURCE_SHA256 = "e883785a4c9a80b0d9d4ccbd0d0052daa0f6ab13606bf052b6030672459857e0"


def definitions(path):
    tree = ast.parse(path.read_text())
    return {
        node.name: ast.dump(node, include_attributes=False)
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    }


def compare_sources(original, modular, disciplines):
    from hashlib import sha256

    source = original / "cadre.py"
    actual_hash = sha256(source.read_bytes()).hexdigest()
    if actual_hash != SOURCE_SHA256:
        raise ValueError(f"Unexpected original cadre.py revision: {actual_hash}")

    original_defs = definitions(source)
    modules = [modular / name for name in ("tables.py", "model.py", "results.py")]
    modules.extend(
        disciplines / name
        for name in (
            "cadre_common/constants.py",
            "cadre_common/integration.py",
            "attitude/components.py",
            "battery/charge.py",
            "power/balance.py",
            "communication/components.py",
            "communication/data.py",
            "parameters/controls.py",
            "parameters/design.py",
            "reaction_wheel/dynamics.py",
            "solar/panel.py",
            "thermal/dynamics.py",
            "thermal/heat.py",
        )
    )
    environment_paths = {
        disciplines / name
        for name in (
            "orbit/dynamics.py",
            "attitude/frame.py",
            "sun/geometry.py",
            "communication/ground.py",
        )
    }
    modular_defs = {}
    for path in modules:
        for name, definition in definitions(path).items():
            if name in modular_defs:
                raise ValueError(f"Duplicate definition: {name}")
            modular_defs[name] = definition
    if original_defs != modular_defs:
        missing = sorted(original_defs.keys() - modular_defs.keys())
        added = sorted(modular_defs.keys() - original_defs.keys())
        changed = sorted(
            name
            for name in original_defs.keys() & modular_defs.keys()
            if original_defs[name] != modular_defs[name]
        )
        raise AssertionError(
            f"Definition mismatch: missing={missing}, added={added}, changed={changed}"
        )

    original_main = next(
        node for node in ast.parse(source.read_text()).body if isinstance(node, ast.If)
    )
    modular_main = next(
        node
        for node in ast.parse((modular / "cadre.py").read_text()).body
        if isinstance(node, ast.If)
    )
    if ast.dump(original_main, include_attributes=False) != ast.dump(
        modular_main, include_attributes=False
    ):
        raise AssertionError("Run driver differs from the original")

    original_environment = definitions(original / "environment.py")
    environment_modules = [modular / "environment.py"]
    environment_modules.extend(sorted(environment_paths))
    modular_environment = {}
    for path in environment_modules:
        for name, definition in definitions(path).items():
            if name in modular_environment:
                raise ValueError(f"Duplicate environment definition: {name}")
            modular_environment[name] = definition
    if original_environment != modular_environment:
        raise AssertionError(
            "Orbit, attitude, sun, or ground geometry differs from the original"
        )

    copied = ["mbi.py", "plot_cadre.py"]
    copied.extend(
        str(path.relative_to(original)) for path in (original / "data").iterdir()
    )
    for name in copied:
        if (original / name).read_bytes() != (modular / name).read_bytes():
            raise AssertionError(f"Copied file differs: {name}")
    return len(original_defs), len(copied)


def compare_generated(original_build, modular_build):
    names = [
        path.name
        for pattern in ("*.cpp", "*.h", "CMakeLists.txt")
        for path in original_build.glob(pattern)
    ]
    for name in names:
        if (original_build / name).read_bytes() != (modular_build / name).read_bytes():
            raise AssertionError(f"Generated file differs: {name}")
    return len(names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--modular", type=Path, default=Path("integrated/rk4"))
    parser.add_argument("--disciplines", type=Path, default=Path("."))
    parser.add_argument("--original-build", type=Path)
    parser.add_argument("--modular-build", type=Path)
    args = parser.parse_args()

    count, copied = compare_sources(args.original, args.modular, args.disciplines)
    print(f"Matched {count} definitions and {copied} copied files")
    if args.original_build or args.modular_build:
        if not (args.original_build and args.modular_build):
            parser.error("Supply both build directories")
        generated = compare_generated(args.original_build, args.modular_build)
        print(f"Matched {generated} generated build files")


if __name__ == "__main__":
    main()
