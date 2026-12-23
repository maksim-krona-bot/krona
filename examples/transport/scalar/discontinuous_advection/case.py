"""Exact cell averages and pulse diagnostics for discontinuous advection."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scalar_example import axial_speed, main


def reference(mesh, time, config):
    if config.get("physics", {}).get("diffusion", True):
        raise ValueError("the moving pulse requires diffusion disabled")
    lo, hi = mesh.box_bounds()
    left = lo[:, 0]
    right = hi[:, 0]
    shift = axial_speed(config) * time
    overlap = np.minimum(right, 0.75 + shift) - np.maximum(left, 0.25 + shift)
    return np.maximum(0, overlap) / (right - left)


def pulse_bounds(values, volumes):
    minimum, maximum = values.min(), values.max()
    transition = 100 * volumes[(values > 0.1) & (values < 0.9)].sum() / volumes.sum()
    print(f"min={minimum:.12g} max={maximum:.12g} undershoot={max(0, -minimum):.12g} "
          f"overshoot={max(0, maximum - 1):.12g} transition_volume_percent={transition:.12g}")


if __name__ == "__main__":
    main(reference, Path(__file__).with_name("transport.toml"), pulse_bounds)
