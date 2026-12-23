from __future__ import annotations

from typing import Callable, List, Literal, Tuple

import numpy as np
import torch

from ..typing import AffineMatrix3D, BatchChannelImage2D, BatchChannelLabelImage2D, BatchImage2D, ChannelLabelImage3D, Image3D, Point2D, Point3D, Signal, Size2D, Spacing2D
from .conversion import to_numpy, to_tensor
from .ct import fill_background as fill_ct_background
from .geometry import affine_spacing, fov_centre
from .logging import logger

def create_projections(
    volume: Image3D,
    affine: AffineMatrix3D,
    treatment_iso: Point3D,
    sid: float,
    sdd: float,
    det_size: Size2D,
    det_spacing: Spacing2D,
    det_offset: Point2D,
    kv_source_angles: float | List[float] | Signal,
    couch_shift: Point3D = (0.0, 0.0, 0.0),
    fill_background: bool = True,
    labels: ChannelLabelImage3D | None = None,
    labels_output: Literal['boolean', 'density'] = 'boolean',
    n_angles_batch: int | None = 20,
    projection_method: Literal['DD', 'SF', 'ray', 'voxel'] = 'ray',
    progress_callback: Callable[[int, int], None] | None = None,
    verbose: bool = False,
    ) -> BatchImage2D | Tuple[BatchImage2D, BatchChannelImage2D | BatchChannelLabelImage2D]:
    volume = to_numpy(volume)
    labels = to_numpy(labels)
    matrix = to_numpy(affine)
    iso = to_numpy(treatment_iso)
    shift = to_numpy(couch_shift)
    size = to_numpy(det_size)
    pixel_spacing = to_numpy(det_spacing)
    offset = to_numpy(det_offset)
    angles = to_numpy(kv_source_angles)
    if volume is None or volume.ndim != 3 or any(n == 0 for n in volume.shape):
        raise ValueError('volume must be a non-empty 3D NumPy array.')
    if matrix is None or matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError('affine must be a finite 4x4 matrix.')
    linear = matrix[:3, :3]
    diagonal = np.diag(linear)
    if not np.allclose(linear, np.diag(diagonal)) or np.any(diagonal <= 0) or not np.allclose(matrix[3], [0, 0, 0, 1]):
        raise ValueError('CTorch requires an axis-aligned affine with positive spacing.')
    matrix = matrix.astype(float, copy=False)
    spacing = to_numpy(affine_spacing(matrix))
    for name, value, shape in (
        ('treatment_iso', iso, (3,)), ('couch_shift', shift, (3,)),
        ('det_size', size, (2,)), ('det_spacing', pixel_spacing, (2,)), ('det_offset', offset, (2,)),
    ):
        if value is None or value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f'{name} must contain {shape[0]} finite values.')
    if np.any(size <= 0) or np.any(size != np.floor(size)):
        raise ValueError('det_size must contain positive integers.')
    if np.any(pixel_spacing <= 0) or not np.isfinite([sid, sdd]).all() or sid <= 0 or sdd <= 0:
        raise ValueError('Detector spacing, sid and sdd must be finite and positive.')
    if angles is None:
        raise ValueError('kv_source_angles must contain at least one finite angle.')
    if angles.ndim == 0:
        angles = angles.reshape(1)
    if angles.ndim != 1 or angles.size == 0 or not np.isfinite(angles).all():
        raise ValueError('kv_source_angles must contain at least one finite angle.')
    if n_angles_batch is not None and (not isinstance(n_angles_batch, int) or isinstance(n_angles_batch, bool) or n_angles_batch <= 0):
        raise ValueError('n_angles_batch must be a positive integer or None.')
    if labels_output not in ('boolean', 'density'):
        raise ValueError("labels_output must be 'boolean' or 'density'.")
    if projection_method not in ('DD', 'SF', 'ray', 'voxel'):
        raise ValueError(f"Unknown CTorch projection method '{projection_method}'.")
    if labels is not None and (
        labels.ndim != 4
        or labels.shape[0] == 0 or tuple(labels.shape[1:]) != tuple(volume.shape)
    ):
        raise ValueError('labels must have shape (channels, X, Y, Z), matching volume, with at least one channel.')

    try:
        from CTorch.utils.geometry import CircGeom3D
        from CTorch.projector.projector_interface import Projector
    except ModuleNotFoundError as e:
        if e.name == 'CTorch':
            raise ModuleNotFoundError('CTorch is required to create projections; install CTorch in the active environment.') from e
        raise

    if not torch.cuda.is_available():
        raise RuntimeError('CTorch projections require a CUDA-enabled PyTorch installation and GPU.')
    device = torch.device('cuda')
    if verbose:
        logger.info('Creating CTorch projections.')
    if not np.isfinite(volume).all():
        raise ValueError('volume must contain only finite values.')
    data = volume
    if fill_background:
        data = fill_ct_background(
            data,
            spacing,
        )
    data = to_tensor(
        np.ascontiguousarray(data),
        dtype=torch.float32,
        device=device,
    )
    attenuation = torch.clamp(0.013 * (1.0 + data / 1000.0), min=0.0)
    channels = attenuation.unsqueeze(0)
    if labels is not None:
        label_data = to_tensor(
            np.ascontiguousarray(labels),
            device=device,
            dtype=torch.bool,
        ).float()
        if labels_output == 'density':
            label_data = label_data * attenuation
        channels = torch.cat((channels, label_data), dim=0)
    projector_input = channels.unsqueeze(0).flip(4).permute(0, 1, 4, 3, 2).contiguous()

    nx, ny, nz = volume.shape
    dx, dy, dz = map(float, spacing)
    nu, nv = map(int, size)
    du, dv = map(float, pixel_spacing)
    centre = to_numpy(fov_centre(
        volume.shape,
        affine=matrix,
    ))
    image_offset = centre - iso - shift
    image_offset[2] = -image_offset[2]
    detector_angles = np.deg2rad(-np.round((angles + 180) % 360, decimals=3))
    batch_size = len(detector_angles) if n_angles_batch is None else n_angles_batch
    n_batches = (len(detector_angles) + batch_size - 1) // batch_size
    volume_chunks = []
    label_chunks = []
    for index in range(n_batches):
        batch = detector_angles[index * batch_size:(index + 1) * batch_size].tolist()
        geometry = CircGeom3D(
            nx,
            ny,
            nz,
            dx,
            dy,
            dz,
            nu,
            nv,
            len(batch),
            batch,
            du,
            dv,
            'flat',
            [sid],
            [sdd],
            xOfst=[float(image_offset[0])],
            yOfst=[float(image_offset[1])],
            zOfst=[float(image_offset[2])],
            uOfst=[float(offset[0])],
            vOfst=[float(offset[1])],
            xSrc=[0.0],
            zSrc=[0.0],
            fixed=True,
        )
        projector = Projector(
            geometry,
            'proj',
            projection_method,
            'forward',
        )
        with torch.no_grad():
            projected = projector(projector_input)
        volume_chunks.append(projected[0, 0].permute(0, 2, 1).cpu())
        if labels is not None:
            label_proj = projected[0, 1:].permute(1, 0, 3, 2).cpu()
            if labels_output == 'boolean':
                label_proj = label_proj > 1e-3 * min(dx, dy, dz)
            label_chunks.append(label_proj)
        if progress_callback is not None:
            progress_callback(index + 1, n_batches)
        del projected, projector, geometry

    volume_proj = torch.cat(volume_chunks, dim=0).flip((1, 2))
    labels_proj = torch.cat(label_chunks, dim=0).flip((2, 3)) if labels is not None else None
    result = to_numpy(volume_proj)
    return (result, to_numpy(labels_proj)) if labels_proj is not None else result