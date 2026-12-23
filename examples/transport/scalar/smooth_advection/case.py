"""Exact cell averages of the smooth axial advection pulse."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scalar_example import axial_speed, main


def pulse_average(left, right, shift):
    """Integrate the compact sin^4 pulse over each cell interval."""
    width = 0.5
    origin = 0.25 + shift

    def integral(s):
        s = np.clip(s, 0, 1)
        return 3 * s / 8 - np.sin(2 * np.pi * s) / (4 * np.pi) + np.sin(4 * np.pi * s) / (32 * np.pi)

    return width * (integral((right - origin) / width) - integral((left - origin) / width)) / (right - left)


def reference(mesh, time, config):
    if config.get("physics", {}).get("diffusion", True):
        raise ValueError("the moving pulse requires diffusion disabled")
    lo, hi = mesh.box_bounds()
    return pulse_average(lo[:, 0], hi[:, 0], axial_speed(config) * time)


if __name__ == "__main__":
    main(reference, Path(__file__).with_name("transport.toml"))
