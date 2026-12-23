"""Exact cell averages of the axial pulse with transverse modulation."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scalar_example import axial_speed, main
from smooth_advection.case import pulse_average


def reference(mesh, time, config):
    if config.get("physics", {}).get("diffusion", True):
        raise ValueError("the moving pulse requires diffusion disabled")
    lo, hi = mesh.box_bounds()
    axial = pulse_average(lo[:, 0], hi[:, 0], axial_speed(config) * time)
    y = (lo[:, 1] + hi[:, 1]) / 2
    width = hi[:, 1] - lo[:, 1]
    transverse = 1 + 0.8 * np.cos(8 * np.pi * y) * np.sinc(4 * width)
    return axial * transverse


if __name__ == "__main__":
    main(reference, Path(__file__).with_name("transport.toml"))
