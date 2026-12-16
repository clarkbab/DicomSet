import numpy as np
import pandas as pd
from typing import Callable, Dict, List

from ..typing import AffineMatrix, BatchImage, BatchLabelImage, Box, Image, LabelImage, Landmarks, Number, Point, Points, SpatialDim
from .args import alias_kwargs, arg_to_list, bubble_kwargs
from .conversion import to_list, to_numpy
from .geometry import affine_spacing, centre_of_mass
from .landmarks import landmarks_dim, points_to_landmarks
from .logging import logger
from .transforms import crop

# Allows us to compute metrics on image batches by applying metric to 
# the underlying spatial volumes.

# This doesn't allow for vectorised metric calcs - do metrics need to
# be more efficient?
def __spatial_centroid_error(
    a: LabelImage,
    b: LabelImage,
    affine: AffineMatrix | None = None,
    ) -> float:
    a = to_numpy(a, dtype=bool)
    b = to_numpy(b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError(f"Metric 'centroid_error' expects arrays of equal shape. Got '{a.shape}' and '{b.shape}'.")
    if a.sum() == 0 or b.sum() == 0:
        raise ValueError(f"Metric 'centroid_error' can't be calculated on empty labels.")

    # Compute centroids - these are the same as centre-of-mass for label images.
    a_centroid = centre_of_mass(a, affine=affine)    
    b_centroid = centre_of_mass(b, affine=affine)

    # Compute error.
    error = np.linalg.norm(np.array(b_centroid) - np.array(a_centroid))

    return error

@alias_kwargs(
    ('a', 'affine'),
    ('bg', 'bg_box'),
    ('fg', 'fg_box'),
)
def __spatial_cnr(
    image: Image,
    fg_box: Box,
    bg_box: Box,
    affine: AffineMatrix | None = None,
    ) -> float:
    # Boxes are in world coords if 'affine' is provided, otherwise voxels. 
    image = to_numpy(image)
    fg = to_numpy(crop(image, fg_box, affine=affine, dim=image.ndim)).astype(np.float64)
    bg = to_numpy(crop(image, bg_box, affine=affine, dim=image.ndim)).astype(np.float64)
    if fg.size == 0 or bg.size == 0:
        raise ValueError(f"Metric 'cnr' expects 'fg_box' and 'bg_box' to overlap with the image.")

    # Contrast between regions relative to the noise (std) in the background.
    bg_std = bg.std()
    if bg_std == 0:
        raise ValueError(f"Metric 'cnr' can't be calculated when the background region has zero variance.")

    return float(np.abs(fg.mean() - bg.mean()) / bg_std)

def __spatial_dice(
    a: LabelImage,
    b: LabelImage,
    ) -> float:
    if a.shape != b.shape:
        raise ValueError(f"Metric 'dice' expects arrays of equal shape. Got '{a.shape}' and '{b.shape}'.")

    # 'SimpleITK' filter doesn't handle empty a/b.
    if a.sum() == 0 and b.sum() == 0:
        return 1.0

    # Slow import so postponing until method call.
    import SimpleITK as sitk

    # Convert types for SimpleITK.
    a = a.astype(np.int64)
    b = b.astype(np.int64)

    a = sitk.GetImageFromArray(a)
    b = sitk.GetImageFromArray(b)
    filter = sitk.LabelOverlapMeasuresImageFilter()
    filter.Execute(a, b)
    dice = filter.GetDiceCoefficient()
    return dice

def __spatial_distances(
    a: LabelImage,
    b: LabelImage, 
    affine: AffineMatrix | None = None,    
    tol: Number | List[Number] | None = None, 
    ) -> Dict[str, float]:
    a = to_numpy(a, dtype=bool)
    b = to_numpy(b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError(f"Metric 'distances' expects arrays of equal shape. Got '{a.shape}' and '{b.shape}'.")
    if a.sum() == 0 or b.sum() == 0:
        raise ValueError(f"Metric 'distances' can't be calculated on empty labels.")

    # Slow import so postponing until method call.
    from surface_distance import compute_average_surface_distance, compute_robust_hausdorff, compute_surface_dice_at_tolerance, compute_surface_distances

    # Calculate surface distances.
    if affine is not None:
        spacing = affine_spacing(affine)
    else:
        spacing = (1,) * a.ndim
    surf_dists = compute_surface_distances(a, b, spacing) 

    # Compute metrics.
    metrics = {
        'hd': compute_robust_hausdorff(surf_dists, 100),
        'hd-95': compute_robust_hausdorff(surf_dists, 95),
        'msd': np.mean(compute_average_surface_distance(surf_dists)),
    }
    if tol is not None:
        tols = arg_to_list(tol, (int, float))
        for t in tols:
            metrics[f'surface-dice-{t}'] = compute_surface_dice_at_tolerance(surf_dists, t)

    return metrics

def __spatial_kll(
    a: Image,
    b: Image,
    bins: int = 50,
    eps: float = 1e-10,
    ) -> float:
    from scipy.stats import entropy
    im_min = min(a.min(), b.min())
    im_max = max(a.max(), b.max())
    a_hist, _ = np.histogram(a.ravel(), bins=bins, density=True, range=(im_min, im_max))
    b_hist, _ = np.histogram(b.ravel(), bins=bins, density=True, range=(im_min, im_max))
    a_hist += eps
    b_hist += eps
    a_hist /= a_hist.sum()
    b_hist /= b_hist.sum()
    return entropy(a_hist, b_hist)

def __spatial_mse(
    a: Image,
    b: Image,
    ) -> float:
    if a.shape != b.shape:
        raise ValueError(f"Metric 'mse' expects arrays of equal shape. Got '{a.shape}' and '{b.shape}'.")
    if (a.dtype != np.float32 and a.dtype != np.float64) or (b.dtype != np.float32 and b.dtype != np.float64):
        raise ValueError(f"Metric 'mse' expects float32/64 arrays. Got '{a.dtype}' and '{b.dtype}'.")

    # Calculate mean squared error.
    error = np.mean((a - b) ** 2)
    return error

def __spatial_ncc(
    a: np.ndarray,
    b: np.ndarray,
    ) -> float:
    if a.shape != b.shape:
        raise ValueError(f"Metric 'ncc' expects arrays of equal shape. Got '{a.shape}' and '{b.shape}'.")
    if (a.dtype != np.float32 and a.dtype != np.float64) or (b.dtype != np.float32 and b.dtype != np.float64):
        raise ValueError(f"Metric 'ncc' expects float32/64 arrays. Got '{a.dtype}' and '{b.dtype}'.")

    # Calculate normalised cross-correlation.
    norm_a = (a - np.mean(a)) / np.std(a)
    norm_b = (b - np.mean(b)) / np.std(b)
    result = (1 / a.size) * np.sum(norm_a * norm_b)

    return result

def __spatial_ssim(
    a: Image,
    b: Image,
    dim: SpatialDim = 3,
    ) -> float:
    if a.shape != b.shape:
        raise ValueError(f"Metric 'ssim' expects arrays of equal shape. Got '{a.shape}' and '{b.shape}'.")
    from skimage.metrics import structural_similarity
    im_min = min(a.min(), b.min())
    im_max = max(a.max(), b.max())
    im_range = im_max - im_min
    return structural_similarity(a, b, data_range=im_range)

# Should I return a list of floats for metrics or a numpy array?
@alias_kwargs(
    ('d', 'dim'),
)
def compute_channel_or_spatial_metrics(
    spatial_metric_fn: Callable,
    # Images that are batched together, e.g. [a, b] for dice or [image] for cnr.
    data: List[Image] | List[LabelImage],
    # Passed unchanged to every call of the spatial metric (don't affect batching), e.g. boxes for cnr.
    *args,
    dim: SpatialDim | None = None, 
    **kwargs,
    ) -> float | List[float]:
    if data[0].ndim == 2:    # 2D image.
        return spatial_metric_fn(*data, *args, **kwargs) 
    elif data[0].ndim == 3:  # 2D batch or 3D image.
        # Could be 3D label or batch of 2D labels - assume 3D. 
        if dim is None or dim == 3: # 3D image.
            if dim is None:
                logger.warning(f"Metric function '{spatial_metric_fn.__name__}' received 3D arrays with no specified 'dim'. Assuming 3D labels. If these are batches of 2D labels, specify 'dim=2' to compute metric per image in batch.")
            return spatial_metric_fn(*data, *args, **kwargs)
        elif dim == 2:                       # Batch of 2D images.
            # Split data into lists.
            interleaved_data = list(zip(*data)) 
            return [spatial_metric_fn(*d, *args, **kwargs) for d in interleaved_data]
        else:
            raise ValueError(f"Invalid 'dim' argument '{dim}'. Expected 2 or 3.")
    elif data[0].ndim == 4:  # Batch of 3D images.
        # Split data into lists.
        interleaved_data = list(zip(*data)) 
        return [spatial_metric_fn(*d, *args, **kwargs) for d in interleaved_data]
    else:
        raise ValueError(f"Metric function '{spatial_metric_fn.__name__}' expects arrays of spatial dimension 2 or 3, with optional batch dimension. Got arrays of shape '{data[0].shape}' with inferred spatial dimension {data[0].ndim}. Specify 'dim' to override inference.")        

@alias_kwargs(
    ('a', 'affine'),
    ('d', 'dim'),
)
@bubble_kwargs(
    compute_channel_or_spatial_metrics,
    __spatial_centroid_error,
)
def centroid_error(
    a: LabelImage | BatchLabelImage,
    b: LabelImage | BatchLabelImage,
    **kwargs,
    ) -> float | List[float]:
    return compute_channel_or_spatial_metrics(__spatial_centroid_error, [a, b], **kwargs)

@alias_kwargs(
    ('d', 'dim'),
)
@bubble_kwargs(
    compute_channel_or_spatial_metrics,
    __spatial_dice,
)
def dice(
    a: LabelImage | BatchLabelImage,
    b: LabelImage | BatchLabelImage,
    **kwargs,
    ) -> float | List[float]:
    return compute_channel_or_spatial_metrics(__spatial_dice, [a, b], **kwargs)

@alias_kwargs(
    ('a', 'affine'),
    ('d', 'dim'),
    ('t', 'tol'),
)
@bubble_kwargs(
    compute_channel_or_spatial_metrics,
    __spatial_distances,
)
def distances(
    a: LabelImage | BatchLabelImage,
    b: LabelImage | BatchLabelImage,
    **kwargs,
    ) -> Dict[str, float] | List[Dict[str, float]]:
    return compute_channel_or_spatial_metrics(__spatial_distances, [a, b], **kwargs)

@alias_kwargs(
    ('b', 'bins'),
    ('d', 'dim'),
    ('e', 'eps'),
)
@bubble_kwargs(
    compute_channel_or_spatial_metrics,
    __spatial_kll,
)
def kll(
    a: Image | BatchImage,
    b: Image | BatchImage,
    **kwargs,
    ) -> float | List[float]:
    return compute_channel_or_spatial_metrics(__spatial_kll, [a, b], **kwargs)

@alias_kwargs(
    ('d', 'dim'),
)
@bubble_kwargs(
    compute_channel_or_spatial_metrics,
    __spatial_mse,
)
def mse(
    a: Image | BatchImage,
    b: Image | BatchImage,
    **kwargs,
    ) -> float | List[float]:
    return compute_channel_or_spatial_metrics(__spatial_mse, [a, b], **kwargs)

@alias_kwargs(
    ('d', 'dim'),
)
@bubble_kwargs(
    compute_channel_or_spatial_metrics,
    __spatial_ncc,
)
def ncc(
    a: Image | BatchImage,
    b: Image | BatchImage,
    **kwargs,
    ) -> float | List[float]:
    return compute_channel_or_spatial_metrics(__spatial_ncc, [a, b], **kwargs)

@alias_kwargs(
    ('d', 'dim'),
)
@bubble_kwargs(
    compute_channel_or_spatial_metrics,
    __spatial_ssim,
)
def ssim(
    a: Image | BatchImage,
    b: Image | BatchImage,
    **kwargs,
    ) -> float | List[float]:
    return compute_channel_or_spatial_metrics(__spatial_ssim, [a, b], **kwargs)

def tre(
    a: Point | Points | Landmarks,
    b: Point | Points | Landmarks,
    ) -> List[float] | Landmarks:
    assert len(a) == len(b), f"Metric 'tre' expects inputs of equal length. Got '{len(a)}' and '{len(b)}'."

    # If either of the inputs are points arrays, promote to a dataframe as
    # we might want to return the tre x/y/z components.
    was_frame = True
    if isinstance(a, np.ndarray) and isinstance(b, pd.DataFrame):
        landmark_ids = b['landmark-id'].values
        # What about patient/study/series ID?
        a = points_to_landmarks(a, landmark_ids)
    elif isinstance(a, pd.DataFrame) and isinstance(b, np.ndarray):
        landmark_ids = a['landmark-id'].values
        b = points_to_landmarks(b, landmark_ids)
    elif isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        was_frame = False
        a = points_to_landmarks(a, list(range(len(a))))
        b = points_to_landmarks(b, list(range(len(b))))

    # Compute TRE - saving intermediate values in frame.
    on_cols = ['landmark-id']
    # Don't merge on study/series IDs as the same landmark could
    # be annotated on different studies or series.
    # if 'series-id' in a.columns and 'series-id' in b.columns:
    #     on_cols.insert(0, 'series-id')
    # if 'study-id' in a.columns and 'study-id' in b.columns:
    #     on_cols.insert(0, 'study-id')
    if 'patient-id' in a.columns and 'patient-id' in b.columns:
        on_cols.insert(0, 'patient-id')
    tre_df = a.merge(b, on=on_cols)
    assert len(tre_df) == len(a), f"Expected {len(a)} corresponding landmarks, but got {len(tre_df)}."
    dim = landmarks_dim(a)
    for i in range(dim):
        tre_df[f'tre-{i}'] = np.abs(tre_df[f'{i}_x'] - tre_df[f'{i}_y'])
    tre_ss = np.sum([tre_df[f'tre-{i}'] ** 2 for i in range(dim)], axis=0)
    tre_df['tre'] = np.sqrt(tre_ss)

    if was_frame:
        result = tre_df
    else:
        result = to_list(tre_df['tre'].values)

    return result

@alias_kwargs(
    ('a', 'affine'),
    ('d', 'dim'),
)
@bubble_kwargs(
    compute_channel_or_spatial_metrics,
    __spatial_cnr,
)
def cnr(
    image: Image | BatchImage,
    *args,
    **kwargs,
    ) -> float | List[float]:
    return compute_channel_or_spatial_metrics(__spatial_cnr, [image], *args, **kwargs)
