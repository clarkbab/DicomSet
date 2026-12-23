from __future__ import annotations

import numpy as np

from ..typing import Image3D, Spacing3D
from .conversion import to_numpy
from .logging import logger


def fill_background(
    volume: Image3D,
    spacing: Spacing3D,
    ) -> Image3D:
    """Replace synthetic CT background outside the axial field of view with air.

    The air value is the median of voxels between -1500 and -500 HU.
    The input is not modified.
    """
    volume = to_numpy(volume)
    spacing = to_numpy(spacing)
    if volume is None or volume.ndim != 3:
        raise ValueError('volume must be a 3D NumPy array.')
    if spacing is None or spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError('spacing must contain three finite positive values.')
    if not np.any(volume <= -2000):
        return volume
    if not np.isclose(
        spacing[0],
        spacing[1],
    ):
        raise ValueError('CT background filling requires isotropic axial spacing.')
    air = volume[(volume > -2000) & (volume >= -1500) & (volume <= -500)]
    if air.size == 0:
        raise ValueError('Cannot fill CT background: no voxels found in the air range [-1500, -500] HU.')
    air_hu = float(np.median(air))
    logger.info(f"Filling CT background with air HU value: {air_hu:.2f}")
    nx, ny = volume.shape[:2]
    x = np.arange(
        nx,
        dtype=np.float64,
    ) - (nx - 1) / 2
    y = np.arange(
        ny,
        dtype=np.float64,
    ) - (ny - 1) / 2
    radius = (nx - 1) / 2
    outside = x[:, None] ** 2 + y[None, :] ** 2 > (radius - 1) ** 2
    return np.where(
        outside[..., None],
        air_hu,
        volume,
    )