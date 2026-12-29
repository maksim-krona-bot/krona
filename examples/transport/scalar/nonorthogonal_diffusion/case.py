"""Initial field and analytical reference for nonorthogonal diffusion of a sine mode."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scalar_example import diffusivity, main


def reference(mesh, time, config):
    physics = config.get("physics", {})
    if physics.get("convection", True) or not physics.get("diffusion", True):
        raise ValueError("the sine mode requires diffusion with convection disabled")
    x = mesh.cell_data("centroid_x").astype(np.float64)
    return np.sin(np.pi * x) * np.exp(-np.pi**2 * diffusivity(config) * time)


if __name__ == "__main__":
    main(reference, Path(__file__).with_name("transport.toml"))
