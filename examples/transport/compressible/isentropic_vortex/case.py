"""Initial field and analytical reference for the 2D isentropic Euler vortex."""

import argparse
from pathlib import Path
import sys
import tomllib

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from krona_fields import OwnedMesh
from mesh_converters.detail.krona_snapshot import (
    FIELDS_MAGIC, FIELDS_VERSION, field_group, read_owned_field, snapshot_metadata,
)

DEFAULT_CENTER = (5.0, 5.0)
DEFAULT_BETA = 5.0


def vortex_state(x, y, time, cfg, center=DEFAULT_CENTER, beta=DEFAULT_BETA):
    """Evaluate exact primitive (p, u, T) for the convecting isentropic vortex."""
    gamma = float(cfg["physics"]["gamma"])
    gas_constant = float(cfg["physics"]["gas_constant"])
    bc_state = cfg["reference"]
    p_inf = float(bc_state["pressure"])
    t_inf = float(bc_state["temperature"])
    u_inf = float(bc_state["velocity"][0])
    v_inf = float(bc_state["velocity"][1])

    a_inf = np.sqrt(gamma * gas_constant * t_inf)
    dx = x - (center[0] + u_inf * time)
    dy = y - (center[1] + v_inf * time)
    r2 = dx**2 + dy**2

    # Radial momentum balance requires dividing the velocity scale by sqrt(gamma).
    c_du = beta * a_inf / (2.0 * np.pi * np.sqrt(gamma))
    c_dt = (gamma - 1.0) * beta**2 / (8.0 * gamma * np.pi**2)

    u = u_inf - c_du * np.exp(0.5 * (1.0 - r2)) * dy
    v = v_inf + c_du * np.exp(0.5 * (1.0 - r2)) * dx
    w = np.zeros_like(u)
    temperature_ratio = 1.0 - c_dt * np.exp(1.0 - r2)
    temperature = t_inf * temperature_ratio
    pressure = p_inf * np.power(temperature_ratio, gamma / (gamma - 1.0))
    velocity = np.stack([u, v, w], axis=-1)
    return pressure, velocity, temperature


def load_reference_config(flow_path, bc_path):
    """Read gas constants from flow.toml and ambient state from the farfield patch in bc.toml."""
    with flow_path.open("rb") as f:
        flow_cfg = tomllib.load(f)["flow"]
    with bc_path.open("rb") as f:
        bcs = tomllib.load(f)["boundary_condition"]
    farfield = next((entry for entry in bcs if entry.get("type") == "FAR_FIELD"), None)
    if farfield is None:
        raise ValueError(f"{bc_path}: expected a FAR_FIELD boundary condition")
    return {"physics": flow_cfg["physics"], "reference": farfield}


def write_flow_snapshot(path, mesh, step, pressure, velocity, temperature):
    """Write owned primitive flow fields as a decomposition-bound KRONA snapshot."""
    index, time, dt = step
    with h5py.File(path, "x") as snapshot:
        meta = snapshot.create_group("meta")
        meta.create_dataset("header", data=[FIELDS_MAGIC, FIELDS_VERSION, index], dtype="<u8")
        meta.create_dataset("decomposition_id", data=mesh.id, dtype="u1")
        meta.create_dataset("time", data=[time, dt], dtype="<f8")
        owned = snapshot.create_group("fields/owned_cells")
        snapshot.create_group("fields/cells")
        snapshot.create_group("fields/boundary_faces")
        owned.create_dataset("pressure", data=np.asarray(pressure, dtype="<f8")[:, None])
        owned.create_dataset("velocity", data=np.asarray(velocity, dtype="<f8"))
        owned.create_dataset("temperature", data=np.asarray(temperature, dtype="<f8")[:, None])
        snapshot.flush()
        meta.create_dataset("complete", data=[1], dtype="u1")


def read_field(snapshot_path, mesh, name, components):
    """Read one owned scalar or vector field from a matching snapshot."""
    with h5py.File(snapshot_path, "r") as snapshot:
        step = snapshot_metadata(snapshot, mesh.id)
        dataset = field_group(snapshot, "owned_cells").get(name)
        if dataset is None:
            dataset = field_group(snapshot, "cells").get(name)
            rows = int(mesh.counts[:, 0].sum())
            from_cells = True
        else:
            rows = mesh.size
            from_cells = False
        if not isinstance(dataset, h5py.Dataset) or dataset.shape != (rows, components):
            raise ValueError(f"{snapshot_path}: expected field {name!r} with shape ({rows}, {components})")
        values = read_owned_field(dataset, mesh.counts[:, [0, 13]], mesh.size) if from_cells else dataset[:]
        return step, np.asarray(values, dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(description="Evaluate the 2D isentropic Euler vortex on a KRONA mesh")
    commands = parser.add_subparsers(dest="command", required=True)
    initial = commands.add_parser("initial", help="write an initial flow snapshot")
    exact = commands.add_parser("exact", help="write an analytical snapshot")
    check = commands.add_parser("check", help="compare a solver snapshot with the exact vortex")
    for command in (initial, exact, check):
        command.add_argument("mesh", type=Path, help="partitioned KRONA mesh")
        command.add_argument("--config", type=Path, default=Path(__file__).with_name("flow.toml"))
        command.add_argument("--bc", type=Path, default=Path(__file__).with_name("bc.toml"))
    initial.add_argument("-o", "--output", type=Path, default=Path("initial.h5"))
    exact.add_argument("-o", "--output", type=Path, default=Path("exact.h5"))
    time_group = exact.add_mutually_exclusive_group(required=True)
    time_group.add_argument("--time", type=float)
    time_group.add_argument("--snapshot", type=Path)
    check.add_argument("snapshot", type=Path)
    args = parser.parse_args()

    try:
        cfg = load_reference_config(args.config, args.bc)
        with h5py.File(args.mesh, "r") as mesh_file:
            mesh = OwnedMesh(mesh_file)
            x = mesh.cell_data("centroid_x").astype(np.float64)
            y = mesh.cell_data("centroid_y").astype(np.float64)
            if args.command == "initial":
                p, u, t = vortex_state(x, y, 0.0, cfg)
                write_flow_snapshot(args.output, mesh, (0, 0.0, 0.0), p, u, t)
                return
            if args.command == "exact":
                step = mesh.snapshot_step(args.snapshot) if args.snapshot else (0, args.time, 0.0)
                p, u, t = vortex_state(x, y, step[1], cfg)
                write_flow_snapshot(args.output, mesh, step, p, u, t)
                return

            step, p_num = read_field(args.snapshot, mesh, "pressure", 1)
            _, u_num = read_field(args.snapshot, mesh, "velocity", 3)
            _, t_num = read_field(args.snapshot, mesh, "temperature", 1)
            p_ex, u_ex, t_ex = vortex_state(x, y, step[1], cfg)
            volumes = mesh.cell_data("volume").astype(np.float64)
            gas_constant = float(cfg["physics"]["gas_constant"])
            gamma = float(cfg["physics"]["gamma"])
            p_inf = float(cfg["reference"]["pressure"])
            t_inf = float(cfg["reference"]["temperature"])
            rho_inf = p_inf / (gas_constant * t_inf)
            a_inf = np.sqrt(gamma * gas_constant * t_inf)

            rho_num = p_num[:, 0] / (gas_constant * t_num[:, 0])
            rho_ex = p_ex / (gas_constant * t_ex)
            e_rho = (rho_num - rho_ex) / rho_inf
            e_p = (p_num[:, 0] - p_ex) / p_inf
            e_t = (t_num[:, 0] - t_ex) / t_inf
            e_u = np.hypot(u_num[:, 0] - u_ex[:, 0], u_num[:, 1] - u_ex[:, 1]) / a_inf
            rms = lambda err: float(np.sqrt(np.average(err**2, weights=volumes)))
            print(
                f"step={step[0]} t={step[1]:.12g} "
                f"rho_RMS={rms(e_rho):.6e} rho_Linf={float(np.max(np.abs(e_rho))):.6e} "
                f"p_RMS={rms(e_p):.6e} u_RMS={rms(e_u):.6e} T_RMS={rms(e_t):.6e}"
            )
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")


if __name__ == "__main__":
    main()
