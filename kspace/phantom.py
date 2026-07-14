"""A self-contained Shepp-Logan phantom generator.

The Shepp-Logan phantom is the standard synthetic head image used to test MRI
and CT reconstruction. Generating it here means the library ships with a
realistic test image and needs no external data.
"""

from __future__ import annotations

import numpy as np

# Each ellipse: (intensity, semi-axis a, semi-axis b, center x, center y, angle deg)
_ELLIPSES = [
    (1.0, 0.69, 0.92, 0.0, 0.0, 0.0),
    (-0.8, 0.6624, 0.874, 0.0, -0.0184, 0.0),
    (-0.2, 0.11, 0.31, 0.22, 0.0, -18.0),
    (-0.2, 0.16, 0.41, -0.22, 0.0, 18.0),
    (0.1, 0.21, 0.25, 0.0, 0.35, 0.0),
    (0.1, 0.046, 0.046, 0.0, 0.1, 0.0),
    (0.1, 0.046, 0.046, 0.0, -0.1, 0.0),
    (0.1, 0.046, 0.023, -0.08, -0.605, 0.0),
    (0.1, 0.023, 0.023, 0.0, -0.606, 0.0),
    (0.1, 0.023, 0.046, 0.06, -0.605, 0.0),
]


def shepp_logan(size: int = 256) -> np.ndarray:
    """Return a ``size`` by ``size`` Shepp-Logan phantom as float64 in [0, 1]."""
    grid = np.linspace(-1.0, 1.0, size)
    x, y = np.meshgrid(grid, grid)
    img = np.zeros((size, size), dtype=np.float64)

    for intensity, a, b, cx, cy, angle in _ELLIPSES:
        theta = np.deg2rad(angle)
        xr = (x - cx) * np.cos(theta) + (y - cy) * np.sin(theta)
        yr = -(x - cx) * np.sin(theta) + (y - cy) * np.cos(theta)
        mask = (xr / a) ** 2 + (yr / b) ** 2 <= 1.0
        img[mask] += intensity

    img = np.clip(img, 0.0, None)
    m = img.max()
    if m > 0:
        img /= m
    return img
