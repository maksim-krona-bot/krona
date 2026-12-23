"""Initial field and infinite-line reference for a moving Gaussian pulse."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scalar_example import axial_speed, diffusivity, main


def reference(mesh, time, config):
    width = 0.12
    variance = width**2 + 2 * diffusivity(config) * time
    x = mesh.cell_data("centroid_x").astype(np.float64)
    offset = x - 1.25 - axial_speed(config) * time
    return width / np.sqrt(variance) * np.exp(-offset**2 / (2 * variance))


if __name__ == "__main__":
    main(reference, Path(__file__).with_name("transport.toml"))
