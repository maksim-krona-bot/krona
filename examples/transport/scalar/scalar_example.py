"""Shared snapshot commands for the scalar transport examples."""

import argparse
from pathlib import Path
import sys
import tomllib

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from krona_fields import OwnedMesh


def axial_speed(config):
    """Return the prescribed x-speed for a convection example."""
    velocity = config.get("velocity", {}).get("value", [0, 0, 0])
    if not config.get("physics", {}).get("convection", True) or any(velocity[1:]):
        raise ValueError("this reference requires convection with velocity along x")
    return velocity[0]


def diffusivity(config):
    """Return Gamma/rho when diffusion is enabled."""
    physics = config.get("physics", {})
    if not physics.get("diffusion", True):
        return 0.0
    return physics.get("diffusion_coefficient", 0.01) / physics.get("density", 1.0)


def main(reference, default_config, diagnostics=None):
    """Generate or compare a case's reference field on a partitioned mesh."""
    parser = argparse.ArgumentParser(description="Evaluate the scalar example on a KRONA mesh")
    commands = parser.add_subparsers(dest="command", required=True)
    initial = commands.add_parser("initial", help="write an initial snapshot")
    exact = commands.add_parser("exact", help="write an analytical snapshot")
    check = commands.add_parser("check", help="compare a solver snapshot with the reference")
    for command in (initial, exact, check):
        command.add_argument("mesh", type=Path, help="partitioned KRONA mesh")
        command.add_argument("--config", type=Path, default=default_config, help="transport TOML")
        command.add_argument("--field", default="phi", help="scalar name in the TOML and snapshot")
    initial.add_argument("-o", "--output", type=Path, default=Path("initial.h5"))
    exact.add_argument("-o", "--output", type=Path, default=Path("exact.h5"))
    time = exact.add_mutually_exclusive_group(required=True)
    time.add_argument("--time", type=float, help="physical time")
    time.add_argument("--snapshot", type=Path, help="copy step and time from this snapshot")
    check.add_argument("snapshot", type=Path, help="solver snapshot to compare")
    check.add_argument("-o", "--output", type=Path, help="write the numerical, exact and error fields")
    args = parser.parse_args()

    try:
        with args.config.open("rb") as config_file:
            config = tomllib.load(config_file)["scalars"][args.field]
        if config.get("source", {}).get("value", 0) != 0 or config.get("time", {}).get("scheme") == "steady":
            raise ValueError("this reference requires transient transport with zero source")

        with h5py.File(args.mesh, "r") as mesh_file:
            mesh = OwnedMesh(mesh_file)
            if args.command == "initial":
                step = 0, 0.0, 0.0
                mesh.write_snapshot(args.output, step, {args.field: reference(mesh, 0.0, config)})
                return
            if args.command == "exact":
                step = mesh.snapshot_step(args.snapshot) if args.snapshot else (0, args.time, 0.0)
                mesh.write_snapshot(args.output, step, {f"{args.field}_exact": reference(mesh, step[1], config)})
                return

            step, values = mesh.read_scalar(args.snapshot, args.field)
            target = reference(mesh, step[1], config)
            volumes = mesh.cell_data("volume").astype(np.float64)
            if not np.all(np.isfinite(volumes) & (volumes > 0)) or not np.isfinite(target).all():
                raise ValueError("invalid cell volumes or reference values")
            error = values - target
            rms = np.sqrt(np.average(error**2, weights=volumes))
            print(f"step={step[0]} t={step[1]:.12g} RMS={rms:.12g} Linf={np.max(np.abs(error)):.12g}")
            if diagnostics is not None:
                diagnostics(values, volumes)
            if args.output is not None:
                mesh.write_snapshot(args.output, step, {
                    args.field: values,
                    f"{args.field}_exact": target,
                    f"{args.field}_error": error,
                })
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")
