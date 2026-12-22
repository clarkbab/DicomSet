import itertools
import matplotlib as mpl
import matplotlib.pyplot as plt
from numbers import Integral
import numpy as np
import os
import pandas as pd
import scipy.stats
import seaborn as sns
from typing import Any, Dict, List, Literal, Tuple, Union

from ..config import get_orientation
from ..dicom.series import DicomSeries
from ..nifti.series import NiftiSeries
from ..typing import AffineMatrix, AffineMatrix2D, AffineMatrix3D, BatchBox, BatchBox2D, BatchBox3D, BatchLabelImage, BatchLabelImage2D, BatchLabelImage3D, BatchPoints, BatchPoints2D, BatchPoints3D, BatchVoxelBox, Box, Box2D, Box3D, FilePath, Image, Image2D, Image3D, LabelImage, LabelImage2D, LabelImage3D, Landmark, Landmark2D, Landmark3D, LandmarkID, Landmarks, Landmarks2D, Landmarks3D, Number, Orientation, Orientation2D, Orientation3D, Pixel, PixelBox, Planes3D, Point, Point2D, Point3D, Points, Points2D, Points3D, RegionID, Size, View, Voxel, VoxelBox, Window
from .args import alias_kwargs, arg_default, arg_to_list, assert_2d, assert_3d, resolve_filepath
from .assertions import assert_orientation
from .conversion import to_numpy, to_tuple
from .geometry import affine_origin, affine_spacing, centre_of_mass, change_image_orientation, create_affine, foreground_fov, foreground_fov_centre, to_image_coords, to_world_coords
from .landmarks import landmarks_to_points
from .logging import logger
from .transforms import crop, hist_eq as hist_eq_fn, resample, rotate_image

VIEWS = ['Sagittal', 'Coronal', 'Axial']

def resolve_views(
    views: View | List[View] | Literal['all'],
    ) -> List[Literal[0, 1, 2]]:
    if views == 'all':
        return [0, 1, 2]
    views = views if isinstance(views, list) else [views]
    if not views:
        raise ValueError("'views' must contain at least one view.")

    names: Dict[str, Literal[0, 1, 2]] = {'sagittal': 0, 'coronal': 1, 'axial': 2}
    indices: Dict[int, Literal[0, 1, 2]] = {0: 0, 1: 1, 2: 2}
    resolved: List[Literal[0, 1, 2]] = []
    for v in views:
        if isinstance(v, str) and v.lower() in names:
            resolved.append(names[v.lower()])
        elif isinstance(v, Integral) and not isinstance(v, bool) and v in indices:
            resolved.append(indices[int(v)])
        else:
            raise ValueError(f"Invalid view '{v}'; expected 0, 1, 2, sagittal, coronal, or axial.")
    return resolved

# CT windowing presets: (width, level).
WINDOW_PRESETS = {
    'bone': (1800, 400),
    'brain': (80, 40),
    'liver': (150, 30),
    'lung': (1400, -500),
    'mediastinum': (350, 50),
    'tissue': (400, 50),
}

def __get_origin_2d(
    orientation: Orientation2D,
    ) -> Tuple[Literal['lower', 'upper'], Literal['lower', 'upper']]:
    assert_orientation(orientation, 2)
    origin_x = 'lower' if orientation[0] == 'L' else 'upper'
    origin_y = 'lower' if orientation[1] == 'S' else 'upper'
    return (origin_x, origin_y)

def __get_view_aspect(
    view: Literal[0, 1, 2],
    affine: AffineMatrix3D | None,
    ) -> float | None:
    if affine is None:
        return None
    spacing = affine_spacing(affine)
    axes = [i for i in range(3) if i != view]
    aspect = float(np.abs(spacing[axes[1]] / spacing[axes[0]]))
    return aspect

# Assuming data is in LPS orientation.
def __get_view_origin(
    view: Literal[0, 1, 2],
    ) -> Tuple[Literal['lower', 'upper'], Literal['lower', 'upper']]:
    # Sagittal: x=P+, y=S+
    if view == 0:
        return ('lower', 'lower')
    # Coronal: x=L+, y=S+
    elif view == 1:
        return ('lower', 'lower')
    # Axial: x=L+, y=P+
    else:
        return ('lower', 'upper')

def __get_view_slice(
    view: Literal[0, 1, 2],
    data: np.ndarray,
    idx: int,
    ) -> np.ndarray:
    slicing: list[int | slice] = [slice(None)] * 3
    slicing[view] = idx
    return data[tuple(slicing)]

def __get_view_xy(
    view: Literal[0, 1, 2],
    values: tuple | np.ndarray,
    ) -> tuple:
    axes = [i for i in range(3) if i != view]
    return values[axes[0]], values[axes[1]]

_PAIR_PRIORITY = {'L': 0, 'R': 0, 'A': 1, 'P': 1, 'I': 2, 'S': 2}

# Returns True for anything other than scaling/translation.
def __affine_has_rotation(
    affine: AffineMatrix,
    tol: float = 1e-6,
    ) -> bool:
    # Normalise column vectors.
    dim = affine.shape[0] - 1
    cols = affine[:dim, :dim]
    norms = np.linalg.norm(cols, axis=0)
    if np.any(norms < 1e-9):
        return True
    dirs = cols / norms

    # Check if column vector maps image axis to the same world axis or
    # deviates from this (rotation).
    for j in range(dim):
        if abs(abs(dirs[j, j]) - 1) > tol:
            return True

    return False

# Returns True for anything other than scaling/translation.
def __get_plane_line(v, plane, view_idx, crop_offset=None):
    p, n = plane
    x_axis, y_axis = __get_view_xy(v, list(range(3)))
    nx, ny, nv = n[x_axis], n[y_axis], n[v]
    px, py, pv = p[x_axis], p[y_axis], p[v]
    d = nx * px + ny * py - nv * (view_idx - pv)
    return nx, ny, d, x_axis, y_axis

def __figsize_to_inches(figsize: Tuple[float, float]) -> Tuple[float, float]:
    cm_to_inch = 1 / 2.54
    figsize = figsize[0] * cm_to_inch if figsize[0] is not None else None, figsize[1] * cm_to_inch if figsize[1] is not None else None
    return figsize

# Okabe & Ito (2008) colour-blind-safe palette: https://jfly.uni-koeln.de/color/
OKABE_ITO_PALETTE = [
    '#E69F00',  # orange
    '#56B4E9',  # sky blue
    '#009E73',  # bluish green
    '#F0E442',  # yellow
    '#0072B2',  # blue
    '#D55E00',  # vermillion
    '#CC79A7',  # reddish purple
    '#000000',  # black
]

def __resolve_palette(
    palette: str,
    n_colors: int,
    ) -> List[Tuple[float, float, float]]:
    # Hard-code the canonical 8-colour Okabe-Ito palette rather than relying on
    # 'sns.color_palette'/matplotlib's built-in (version-dependent, and currently
    # only 6 colours) - this guarantees consistent results across environments.
    # Strip common separators (hyphen, en/em dash, underscore, space) so aliases
    # like 'okabe_ito', 'okabe-ito' and 'Okabe\u2013Ito' (en dash) all match.
    separators = str.maketrans('', '', '-\u2013\u2014_ ')
    normalised = palette.lower().translate(separators)
    if normalised == 'okabeito':
        if n_colors > len(OKABE_ITO_PALETTE):
            raise ValueError(f"Okabe-Ito palette has {len(OKABE_ITO_PALETTE)} colours, but {n_colors} were requested.")
        return sns.color_palette(OKABE_ITO_PALETTE[:n_colors])
    return sns.color_palette(palette, n_colors=n_colors)

def __resolve_colour(colour: str) -> str:
    # Accepts any matplotlib-recognised colour - named colour (e.g. 'black') or
    # hex code (e.g. '#000000'/'#000') - and fails fast with a clear error message
    # rather than a deep matplotlib stack trace at render time.
    if not mpl.colors.is_color_like(colour):
        raise ValueError(f"'{colour}' is not a valid colour - use a named matplotlib colour (e.g. 'black') or hex code (e.g. '#000000').")
    return colour

def __set_legend_alpha(legend: mpl.legend.Legend, alpha: float) -> None:
    if alpha != 1:
        for artist in legend.findobj():
            artist.set_alpha(alpha)

def __resolve_kwarg(*values: Any) -> Any:
    # Returns the first non-None value - used to implement cascading overrides,
    # e.g. (x_label_fontsize, label_fontsize, fontsize), where the most specific
    # setting wins, falling back through progressively more general settings.
    for v in values:
        if v is not None:
            return v
    return None

@alias_kwargs(
    ('spi', 'stats_pairs_index'),
    ('shp', 'show_hue_pairs'),
    ('a', 'ax'),
    ('at', 'axis_title'),
    ('atr', 'axis_title_rotation'),
    ('atx', 'axis_title_x'),
    ('aty', 'axis_title_y'),
    ('d', 'dpi'),
    ('ex', 'exclude_x'),
    ('fp', 'figsize_pixels'),
    ('hh', 'hue_hatches'),
    ('hl', 'hue_labels'),
    ('ho', 'hue_order'),
    ('hw', 'hue_width'),
    ('ix', 'include_x'),
    ('lp', 'label_pad'),
    ('la', 'legend_alpha'),
    ('ll', 'legend_loc'),
    ('ms', 'marker_size'),
    ('nc', 'n_cols'),
    ('nr', 'n_rows'),
    ('oll', 'outlier_legend_loc'),
    ('sy', 'share_y'),
    ('sb', 'show_boxes'),
    ('shpi', 'show_hue_pairs_inliers'),
    ('sl', 'show_legend'),
    ('sxtlc', 'show_x_tick_label_counts'),
    ('sxtl', 'show_x_tick_labels'),
    ('sa', 'stats_alt'),
    ('sbaull', 'stats_bar_alg_use_lowest_level'),
    ('sbgo', 'stats_bar_grid_offset'),
    ('sbgow', 'stats_bar_grid_offset_wiggle'),
    ('sbgs', 'stats_bar_grid_spacing'),
    ('sbh', 'stats_bar_height'),
    ('sbl', 'stats_bar_linecolour'),
    ('sbsd', 'stats_bar_show_direction'),
    ('sbto', 'stats_bar_text_offset'),
    ('sbd', 'stats_boot_df'),
    ('sbdc', 'stats_boot_df_cols'),
    ('se', 'stats_exclude'),
    ('sel', 'stats_exclude_left'),
    ('ser', 'stats_exclude_right'),
    ('sn', 'stats_normality'),
    ('tlp', 'tick_label_pad'),
    ('tl', 'tick_length'),
    ('t', 'title'),
    ('ta', 'title_above'),
    ('tp', 'title_pad'),
    ('xlp', 'x_label_pad'),
    ('xlx', 'x_label_x'),
    ('xly', 'x_label_y'),
    ('xo', 'x_order'),
    ('xtl', 'x_tick_label'),
    ('xtlp', 'x_tick_label_pad'),
    ('xtlr', 'x_tick_label_rot'),
    ('xw', 'x_width'),
    ('ylp', 'y_label_pad'),
    ('ylx', 'y_label_x'),
    ('yly', 'y_label_y'),
    ('ytlp', 'y_tick_label_pad'),
)
def plot_dataframe(
    data: pd.DataFrame,
    x: str | None = None,
    y: str | None = None,
    hue: str | None = None,
    ax: mpl.axes.Axes | None = None,
    axis_title: Union[str, List[str]] = None,
    axis_title_fontsize: Number | None = None,
    axis_title_fontweight: str = 'normal',
    axis_title_rotation: Union[str, List[str]] = 'horizontal',
    axis_title_x: Union[Number, List[Number]] = 0.5,
    axis_title_y: Union[Number, List[Number]] = 0.98,
    dpi: float = 300,
    exclude_x: str | List[str] | None = None,
    figsize: Tuple[Number, Number] = (16, 6),
    figsize_pixels: Tuple[int, int] | None = None,
    filt: Dict[str, Any] | None = {},
    fontcolour: str = 'black',
    fontsize: float = 6,
    fontweight: str = 'normal',
    hue_hatches: str | List[str] | None = None,
    hue_labels: str | List[str] | None = None,
    hue_order: List[str] | None = None,
    hue_width: float | None = None,
    hspace: float | None = None,
    include_x: str | List[str] | None = None,
    label_fontcolour: str | None = None,
    label_fontsize: float | None = None,
    label_fontweight: str | None = None,
    label_pad: float | None = None,
    legend_bbox: Tuple[float, float] = (1.0, 1.0),
    # legend_borderaxespad: float = 1.0,
    legend_borderpad: float = 0,
    legend_fontcolour: str | None = None,
    legend_fontsize: float | None = None,
    legend_fontweight: str | None = None,
    legend_loc: str = 'upper left',
    linecolour: str = 'black',
    linewidth: float = 0.25,
    major_tick_freq: float | None = None,
    marker_size: float = 4,
    minor_tick_freq: float | None = None,
    n_cols: int | None = None,
    n_rows: int | None = None,
    outlier_legend_loc: str = 'upper left',
    pad: float = 0,
    palette: str = 'colorblind',
    savepath: FilePath | None = None,
    save_pad: float = 0,
    share_y: bool = True,
    show_boxes: bool = True,
    show_hue_pairs: bool = False,
    show_hue_pairs_inliers: bool = False,
    show_legend: Union[bool, List[bool]] = True,
    show_points: bool = True,
    show_stats: bool = False,
    show_x_tick_labels: bool = True,
    show_x_tick_label_counts: bool = True,
    stats_alt: Literal['greater', 'less', 'two-sided'] = 'two-sided',
    stats_bar_alg_use_lowest_level: bool = True,
    stats_bar_fontcolour: str | None = None,
    stats_bar_fontsize: float | None = None,
    # Stats bars must sit at least this high above data points.
    stats_bar_grid_offset: float = 0.015,           # Proportion of window height.
    # This value is important! Without this number, the first grid line
    # will only have one bar, which means our bars will be stacked much higher. This allows
    # a little wiggle room.
    stats_bar_grid_offset_wiggle: float = 0.01,     # Proportion of window height.
    stats_bar_grid_spacing: float = 0.04,          # Proportion of window height.
    stats_bar_height: float = 0.007,                # Proportion of window height.
    stats_bar_linecolour: str | None = None,
    stats_bar_show_direction: bool = False,
    stats_bar_text_offset: float = 0.008,            # Proportion of window height.
    stats_boot_df: pd.DataFrame | None = None,
    stats_boot_df_cols: List[str] | None = None,
    stats_exclude: List[str] = [],
    stats_exclude_left: List[str] = [],
    stats_exclude_right: List[str] = [],
    stats_normality: bool | None = None,
    stats_paired: bool = True,
    stats_pairs_index: str | List[str] | None = None,
    stats_sig: List[float] = [0.05, 0.01, 0.001],
    style: Literal['box', 'violin'] | None = 'box',
    tick_label_fontcolour: str | None = None,
    tick_label_fontsize: float | None = None,
    tick_label_fontweight: str | None = None,
    tick_label_pad: float | None = None,
    tick_length: float = 1.0,
    title: str | None = None,
    title_fontsize: float | None = None,
    title_pad: float | None = None,
    x_label: str | None = None,
    x_label_fontcolour: str | None = None,
    x_label_fontsize: float | None = None,
    x_label_fontweight: str | None = None,
    x_label_pad: float | None = None,
    x_label_x: float = 0.5,
    x_label_y: float = 0.02,
    x_lim: Tuple[float | None, float | None] | None = (None, None),
    x_order: List[str] | None = None,
    x_tick_label: List[str] | None = None,
    x_tick_label_fontcolour: str | None = None,
    x_tick_label_fontsize: float | None = None,
    x_tick_label_fontweight: str | None = None,
    x_tick_label_pad: float | None = None,
    x_tick_label_rot: float = 0,
    x_width: float = 0.8,
    y_label: str | None = None,
    y_label_fontcolour: str | None = None,
    y_label_fontsize: float | None = None,
    y_label_fontweight: str | None = None,
    y_label_pad: float | None = None,
    y_label_x: float = 0,
    y_label_y: float = 0.5,
    y_lim: Tuple[float | None, float | None] | None = (None, None),
    y_tick_label_fontcolour: str | None = None,
    y_tick_label_fontsize: float | None = None,
    y_tick_label_fontweight: str | None = None,
    y_tick_label_pad: float | None = None,
    title_fontcolour: str | None = None,
    title_above: bool = True,
    legend_alpha: float = 1,
    fontfamily: str = 'sans-serif',
    axis_title_fontfamily: str | None = None,
    label_fontfamily: str | None = None,
    legend_fontfamily: str | None = None,
    stats_bar_fontfamily: str | None = None,
    tick_label_fontfamily: str | None = None,
    title_fontfamily: str | None = None,
    x_label_fontfamily: str | None = None,
    x_tick_label_fontfamily: str | None = None,
    y_label_fontfamily: str | None = None,
    y_tick_label_fontfamily: str | None = None,
    ) -> None:
    if not 0 <= legend_alpha <= 1:
        raise ValueError("'legend_alpha' must be between 0 and 1.")
    if data is None:
        raise ValueError("'data' is None.")
    elif len(data) == 0:
        raise ValueError("DataFrame is empty.")
    hue_hatches = arg_to_list(hue_hatches, str)
    hue_labels = arg_to_list(hue_labels, str)
    include_xs = arg_to_list(include_x, str)
    exclude_xs = arg_to_list(exclude_x, str)
    if show_hue_pairs and stats_pairs_index is None:
        raise ValueError(f"Please set 'stats_pairs_index' to allow matching points between hues.")
    if show_stats and stats_pairs_index is None:
        raise ValueError(f"Please set 'stats_pairs_index' to determine sample pairing for stats tests.")
    linecolour = __resolve_colour(linecolour)
    fontcolour = __resolve_colour(fontcolour)
    stats_bar_linecolour = __resolve_colour(stats_bar_linecolour) if stats_bar_linecolour is not None else linecolour
    stats_bar_fontcolour = __resolve_colour(stats_bar_fontcolour) if stats_bar_fontcolour is not None else fontcolour
    x_tick_labels = arg_to_list(x_tick_label, str)

    # Set default fontsizes.
    axis_title_fontsize = axis_title_fontsize if axis_title_fontsize is not None else fontsize
    axis_title_fontfamily = __resolve_kwarg(axis_title_fontfamily, fontfamily)
    legend_fontfamily = __resolve_kwarg(legend_fontfamily, fontfamily)
    stats_bar_fontfamily = __resolve_kwarg(stats_bar_fontfamily, fontfamily)
    title_fontfamily = __resolve_kwarg(title_fontfamily, fontfamily)
    legend_fontcolour = __resolve_colour(__resolve_kwarg(legend_fontcolour, fontcolour))
    legend_fontsize = __resolve_kwarg(legend_fontsize, fontsize)
    legend_fontweight = __resolve_kwarg(legend_fontweight, fontweight)
    if stats_bar_fontsize is None:
        stats_bar_fontsize = fontsize
    if title_fontsize is None:
        title_fontsize = fontsize
    title_fontcolour = __resolve_colour(__resolve_kwarg(title_fontcolour, fontcolour))

    # Resolve cascading overrides for axis label/tick label styling. Each property
    # falls back, in order, from the most specific setting (e.g. 'x_label_fontsize')
    # to the shared axis-label/tick-label setting (e.g. 'label_fontsize'/'tick_label_fontsize')
    # to the global setting (e.g. 'fontsize'). Padding values are offsets (in points)
    # from Matplotlib's defaults. Matplotlib's rc pads are absolute points tuned for
    # its default 'font.size', so they are scaled by the element's fontsize to keep
    # the same visual pad-to-text ratio at any fontsize/figure scale.
    rc_fontsize = mpl.rcParams['font.size']
    x_label_fontfamily = __resolve_kwarg(x_label_fontfamily, label_fontfamily, fontfamily)
    y_label_fontfamily = __resolve_kwarg(y_label_fontfamily, label_fontfamily, fontfamily)
    x_tick_label_fontfamily = __resolve_kwarg(x_tick_label_fontfamily, tick_label_fontfamily, fontfamily)
    y_tick_label_fontfamily = __resolve_kwarg(y_tick_label_fontfamily, tick_label_fontfamily, fontfamily)
    x_label_fontcolour = __resolve_colour(__resolve_kwarg(x_label_fontcolour, label_fontcolour, fontcolour))
    x_label_fontsize = __resolve_kwarg(x_label_fontsize, label_fontsize, fontsize)
    x_label_fontweight = __resolve_kwarg(x_label_fontweight, label_fontweight, fontweight)
    x_label_pad = mpl.rcParams['axes.labelpad'] * x_label_fontsize / rc_fontsize + __resolve_kwarg(x_label_pad, label_pad, pad)
    y_label_fontcolour = __resolve_colour(__resolve_kwarg(y_label_fontcolour, label_fontcolour, fontcolour))
    y_label_fontsize = __resolve_kwarg(y_label_fontsize, label_fontsize, fontsize)
    y_label_fontweight = __resolve_kwarg(y_label_fontweight, label_fontweight, fontweight)
    y_label_pad = mpl.rcParams['axes.labelpad'] * y_label_fontsize / rc_fontsize + __resolve_kwarg(y_label_pad, label_pad, pad)
    x_tick_label_fontcolour = __resolve_colour(__resolve_kwarg(x_tick_label_fontcolour, tick_label_fontcolour, fontcolour))
    x_tick_label_fontsize = __resolve_kwarg(x_tick_label_fontsize, tick_label_fontsize, fontsize)
    x_tick_label_fontweight = __resolve_kwarg(x_tick_label_fontweight, tick_label_fontweight, fontweight)
    x_tick_label_pad = mpl.rcParams['xtick.major.pad'] * x_tick_label_fontsize / rc_fontsize + __resolve_kwarg(x_tick_label_pad, tick_label_pad, pad)
    y_tick_label_fontcolour = __resolve_colour(__resolve_kwarg(y_tick_label_fontcolour, tick_label_fontcolour, fontcolour))
    y_tick_label_fontsize = __resolve_kwarg(y_tick_label_fontsize, tick_label_fontsize, fontsize)
    y_tick_label_fontweight = __resolve_kwarg(y_tick_label_fontweight, tick_label_fontweight, fontweight)
    y_tick_label_pad = mpl.rcParams['ytick.major.pad'] * y_tick_label_fontsize / rc_fontsize + __resolve_kwarg(y_tick_label_pad, tick_label_pad, pad)
    title_pad = __resolve_kwarg(title_pad, pad)
    save_pad = mpl.rcParams['savefig.pad_inches'] * fontsize / rc_fontsize + save_pad

    # Filter data.
    for k, v in filt.items():
        data = data[data[k] == v]
    if len(data) == 0:
        raise ValueError(f"DataFrame is empty after applying filters: {filt}.")
        
    # Include/exclude.
    if include_xs is not None:
        data = data[data[x].isin(include_xs)]
    if exclude_xs is not None:
        data = data[~data[x].isin(exclude_xs)]

    # Add outlier data.
    data = __add_outlier_info(data, x, y, hue)

    # Calculate global min/max values for when sharing y-limits across
    # rows (share_y=True).
    global_min_y = data[y].min()
    global_max_y = data[y].max()

    # Get x values.
    if x_order is None:
        x_order = list(sorted(data[x].unique()))

    # Determine x labels.
    # 'observed=True' ensures we only count (x, hue) combinations that actually
    # appear in the data - otherwise, if 'x'/'hue' are categorical (e.g. due to
    # 'hue_order'), we'd get a count of 0 for every category not present for a
    # given 'x' value, polluting the 'n=' label with zeros for hues that aren't
    # actually plotted.
    groupby = x if hue is None else [x, hue]
    count_map = data.groupby(groupby, observed=True)[y].count()
    if x_tick_labels is None:
        x_tick_labels = []
        for x_val in x_order:
            count = count_map.loc[x_val]
            if hue is not None:
                ns = count.values
                # Use a single number, e.g. (n=99) if all hues have the same number of points.
                if len(np.unique(ns)) == 1:
                    ns = ns[:1]
            else:
                ns = [count]
            label = f"{x_val}\n(n={','.join([str(n) for n in ns])})" if show_x_tick_label_counts else x_val
            x_tick_labels.append(label)

    # Create subplots if required.
    figsize = __figsize_to_inches(figsize)
    if figsize_pixels is not None:
        figsize = tuple(np.array(figsize_pixels) / dpi)
    if n_cols is None:
        n_cols = len(x_order)
    if n_rows is None:
        n_rows = int(np.ceil(len(x_order) / n_cols))
    if ax is not None:
        # Figure created externally - figsize handled.
        assert n_rows == 1
        axs = [ax]
        show_figure = False
    elif n_rows > 1:
        # Expand figsize height to match number of rows.
        if figsize_pixels is None:
            figsize = (figsize[0], n_rows * figsize[1])

        # Use gridspec, this is required so we can create a final row that is smaller
        # than the other rows to preserve scale across rows. Sharing the x-axes doesn't work
        # here because the last one has smaller x-lim and will affect all rows - unless we use
        # inset axes? But this might be the reason our plotting was breaking.
        fig = plt.figure(dpi=dpi, figsize=figsize)
        hr = [1] * n_rows
        n_cols_final_row = len(x_order) % n_cols if len(x_order) % n_cols != 0 else n_cols
        width_ratios = [n_cols_final_row, n_cols - n_cols_final_row]
        gs = mpl.gridspec.GridSpec(n_rows, height_ratios=hr, hspace=hspace, ncols=2, width_ratios=width_ratios)
        axs = []
        for r in range(n_rows):
            for c in range(2):  # since you used ncols=2
                ax = fig.add_subplot(gs[r, c])
                axs.append(ax)
        show_figure = True
    else:
        fig = plt.figure(dpi=dpi, figsize=figsize)
        axs = [plt.gca()]
        show_figure = True

    # Get hue order/colour/labels.
    if hue is not None:
        if hue_order is None:
            hue_order = list(sorted(data[hue].unique()))

        # Calculate x width for each hue, unless overridden.
        if hue_width is None:
            hue_width = x_width / len(hue_order)

        # Create map from hue to colour.
        hue_palette = __resolve_palette(palette, len(hue_order))
        hue_colours = dict((h, hue_palette[i]) for i, h in enumerate(hue_order))

        if hue_labels is not None:
            if len(hue_labels) != len(hue_order):
                raise ValueError(f"Length of 'hue_labels' ({hue_labels}) should match hues ({hue_order}).")
    
    # Expand args to match number of rows.
    axis_titles = arg_to_list(axis_title, (None, str), broadcast=n_rows)
    axis_title_rotations = arg_to_list(axis_title_rotation, str, broadcast=n_rows)
    axis_title_xs = arg_to_list(axis_title_x, (int, float), broadcast=n_rows)
    axis_title_ys = arg_to_list(axis_title_y, (int, float), broadcast=n_rows)
    if isinstance(show_legend, bool):
        show_legends = [show_legend] * n_rows
    else: 
        if len(show_legend) != n_rows:
            raise ValueError(f"Length of 'show_legend' ({len(show_legend)}) should match number of rows ({n_rows}).")
        else:
            show_legends = show_legend
    # Plot rows.
    # Plot rows.
    for i, show_legend in zip(range(n_rows), show_legends):
        # Split data.
        row_x_order = x_order[i * n_cols:(i + 1) * n_cols]
        row_x_tick_labels = x_tick_labels[i * n_cols:(i + 1) * n_cols]

        # Get x colours.
        if hue is None:
            row_palette = __resolve_palette(palette, len(row_x_order))
            x_colours = dict((x, row_palette[i]) for i, x in enumerate(row_x_order))

        # Get row data.
        row_df = data[data[x].isin(row_x_order)].copy()

        # Get x-axis limits.
        x_lim_row = list(x_lim)
        n_cols_row = len(row_x_order)
        if x_lim_row[0] is None:
            x_lim_row[0] = -0.5
        if x_lim_row[1] is None:
            x_lim_row[1] = n_cols_row - 0.5

        # Get y-axis limits.
        y_margin = 0.05
        row_min_y = row_df[y].min()
        row_max_y = row_df[y].max()
        min_y = global_min_y if share_y else row_min_y
        max_y = global_max_y if share_y else row_max_y
        y_lim_row = list(y_lim)
        if y_lim_row[0] is None:
            if y_lim_row[1] is None:
                width = max_y - min_y
                y_lim_row[0] = min_y - y_margin * width
                y_lim_row[1] = max_y + y_margin * width
            else:
                width = y_lim_row[1] - min_y
                y_lim_row[0] = min_y - y_margin * width
        else:
            if y_lim_row[1] is None:
                width = max_y - y_lim_row[0]
                y_lim_row[1] = max_y + y_margin * width

        # Get axis object.
        if n_rows > 1:
            # Create axis on gridspec.
            if i != n_rows - 1:
                ax = fig.add_subplot(gs[i, :])
            else:
                ax = fig.add_subplot(gs[i, 0])
        else:
            ax = axs[i]

        # Set axis limits.
        # This has to be done twice - once to set parent axes, and once to set child (inset) axes.
        # I can't remember why we made inset axes...?
        # Make this a function, as we need to call when stats bars exceed the y-axis limit.
        inset_ax = __set_axes_limits(ax, x_lim_row, y_lim_row)

        # Keep track of legend items.
        hue_artists = {}

        for j, x_val in enumerate(row_x_order):
            # Add x positions.
            if hue is not None:
                for k, hue_name in enumerate(hue_order):
                    x_pos = j - 0.5 * x_width + (k + 0.5) * hue_width
                    row_df.loc[(row_df[x] == x_val) & (row_df[hue] == hue_name), 'x_pos'] = x_pos
            else:
                x_pos = j
                row_df.loc[row_df[x] == x_val, 'x_pos'] = x_pos
                
            # Plot boxes.
            if show_boxes:
                if hue is not None:
                    for k, hue_name in enumerate(hue_order):
                        # Get hue data and pos.
                        hue_df = row_df[(row_df[x] == x_val) & (row_df[hue] == hue_name)]
                        if len(hue_df) == 0:
                            continue
                        hue_pos = hue_df.iloc[0]['x_pos']

                        # Get hue 'label' - allows us to use names more display-friendly than the data values.
                        hue_label = hue_name if hue_labels is None else hue_labels[k]

                        hatch = hue_hatches[k] if hue_hatches is not None else None
                        if style == 'box':
                            # Plot box.
                            with mpl.rc_context({'hatch.linewidth': linewidth}):
                                res = inset_ax.boxplot(hue_df[y].dropna(), boxprops=dict(color=linecolour, facecolor=hue_colours[hue_name], linewidth=linewidth), capprops=dict(color=linecolour, linewidth=linewidth), flierprops=dict(color=linecolour, linewidth=linewidth, marker='D', markeredgecolor=linecolour), medianprops=dict(color=linecolour, linewidth=linewidth), patch_artist=True, positions=[hue_pos], showfliers=False, whiskerprops=dict(color=linecolour, linewidth=linewidth), widths=hue_width)
                            if hatch is not None:
                                res['boxes'][0].set_hatch(hatch)

                            # Save reference to plot for legend.
                            if not hue_label in hue_artists:
                                hue_artists[hue_label] = res['boxes'][0]
                        elif style == 'violin':
                            # Plot violin.
                            res = inset_ax.violinplot(hue_df[y], positions=[hue_pos], widths=hue_width)

                            # Save reference to plot for legend.
                            if not hue_label in hue_artists:
                                hue_artists[hue_label] = res['boxes'][0]
                else:
                    # Plot box.
                    x_df = row_df[row_df[x] == x_val]
                    if len(x_df) == 0:
                        continue
                    x_pos = x_df.iloc[0]['x_pos']
                    if style == 'box':
                        inset_ax.boxplot(x_df[y], boxprops=dict(color=linecolour, facecolor=x_colours[x_val], linewidth=linewidth), capprops=dict(color=linecolour, linewidth=linewidth), flierprops=dict(color=linecolour, linewidth=linewidth, marker='D', markeredgecolor=linecolour), medianprops=dict(color=linecolour, linewidth=linewidth), patch_artist=True, positions=[x_pos], showfliers=False, whiskerprops=dict(color=linecolour, linewidth=linewidth), widths=x_width)
                    elif style == 'violin':
                        inset_ax.violinplot(x_df[y], positions=[x_pos], widths=x_width)

            # Plot points.
            if show_points:
                if hue is not None:
                    for j, hue_name in enumerate(hue_order):
                        hue_df = row_df[(row_df[x] == x_val) & (row_df[hue] == hue_name)]
                        if len(hue_df) == 0:
                            continue
                        res = inset_ax.scatter(hue_df['x_pos'], hue_df[y], color=hue_colours[hue_name], edgecolors=linecolour, linewidth=linewidth, s=marker_size, zorder=100)
                        if not hue_label in hue_artists:
                            hue_artists[hue_label] = res
                else:
                    x_df = row_df[row_df[x] == x_val]
                    inset_ax.scatter(x_df['x_pos'], x_df[y], color=x_colours[x_val], edgecolors=linecolour, linewidth=linewidth, s=marker_size, zorder=100)

            # Identify connections between hues.
            if hue is not None and show_hue_pairs:
                # Get column/value pairs to group across hue levels.
                # line_ids = row_df[(row_df[x] == x_val) & row_df['outlier']][outlier_cols]
                x_df = row_df[(row_df[x] == x_val)]
                if not show_hue_pairs_inliers:
                    line_ids = x_df[x_df['outlier']][stats_pairs_index]
                else:
                    line_ids = x_df[stats_pairs_index]

                # Drop duplicates.
                line_ids = line_ids.drop_duplicates()

                # Get palette.
                line_palette = sns.color_palette('husl', n_colors=len(line_ids))

                # Plot lines.
                artists = []
                labels = []
                for j, (_, line_id) in enumerate(line_ids.iterrows()):
                    # Get line data.
                    x_df = row_df[(row_df[x] == x_val)]
                    for k, v in zip(line_ids.columns, line_id):
                        x_df = x_df[x_df[k] == v]
                    x_df = x_df.sort_values('x_pos')
                    x_pos = x_df['x_pos'].tolist()
                    y_data = x_df[y].tolist()

                    # Plot line.
                    lines = inset_ax.plot(x_pos, y_data, color=line_palette[j])

                    # Save line/label for legend.
                    artists.append(lines[0])
                    label = ':'.join(str(v) for v in line_id.tolist())
                    labels.append(label)

                # Annotate outlier legend.
                if show_legend:
                    # Save main legend.
                    main_legend = inset_ax.get_legend()

                    # Show outlier legend.
                    outlier_legend = inset_ax.legend(artists, labels, bbox_to_anchor=legend_bbox, borderpad=mpl.rcParams['legend.borderpad'] + legend_borderpad, fontsize=legend_fontsize, labelcolor=legend_fontcolour, loc=legend_loc)
                    for text in outlier_legend.get_texts():
                        text.set_fontfamily(legend_fontfamily)
                        text.set_fontweight(legend_fontweight)
                    __set_legend_alpha(outlier_legend, legend_alpha)

                    # Re-add main legend, if one has been created yet. The main hue legend
                    # is only added after this per-'x_val' loop completes, so 'main_legend'
                    # will be None until the first time this block runs on a later 'x_val'.
                    if main_legend is not None:
                        inset_ax.add_artist(main_legend)

        # Show legend.
        if hue is not None:
            if show_legend:
                # Filter 'hue_labels' based on hue 'artists'. Some hues may not be present in this row,
                # and 'hue_labels' is a global (across all rows) tracker.
                hue_labels = hue_order if hue_labels is None else hue_labels
                labels, artists = list(zip(*[(h, hue_artists[h]) for h in hue_labels if h in hue_artists]))

                # Show legend.
                # legend = inset_ax.legend(artists, labels, borderaxespad=legend_borderaxespad, borderpad=legend_borderpad, bbox_to_anchor=legend_bbox, fontsize=legend_fontsize, loc=legend_loc)
                # Calculate anchor point for 'upper left' of legend.
                with mpl.rc_context({'hatch.linewidth': linewidth}):
                    legend = inset_ax.legend(artists, labels, bbox_to_anchor=legend_bbox, borderpad=mpl.rcParams['legend.borderpad'] + legend_borderpad, fontsize=legend_fontsize, labelcolor=legend_fontcolour, loc=legend_loc)
                for text in legend.get_texts():
                    text.set_fontfamily(legend_fontfamily)
                    text.set_fontweight(legend_fontweight)
                frame = legend.get_frame()
                frame.set_boxstyle('square')
                frame.set_edgecolor('black')
                frame.set_linewidth(linewidth)
                __set_legend_alpha(legend, legend_alpha)

        # Get pairs for stats tests.
        if show_stats:
            if hue is None:
                # Create pairs of 'x' values.
                if n_rows != 1:
                    raise ValueError(f"Can't show stats between 'x' values with multiple rows - not handled.")

                pairs = []
                max_skips = len(x_order) - 1
                for skip in range(1, max_skips + 1):
                    for j, x_val in enumerate(x_order):
                        other_x_idx = j + skip
                        if other_x_idx < len(x_order):
                            pair = (x_val, x_order[other_x_idx])
                            pairs.append(pair)
            else:
                # Create pairs of 'hue' values.
                pairs = []
                for x_val in row_x_order:
                    # Create pairs - start at lower numbers of skips as this will result in a 
                    # condensed plot.
                    hue_pairs = []
                    max_skips = len(hue_order) - 1
                    for skip in range(1, max_skips + 1):
                        for j, hue_val in enumerate(hue_order):
                            other_hue_index = j + skip
                            if other_hue_index < len(hue_order):
                                pair = (hue_val, hue_order[other_hue_index])
                                hue_pairs.append(pair)
                    pairs.append(hue_pairs)

        # Get p-values for each pair.
        if show_stats:
            nonsig_pairs = []
            nonsig_p_vals = []
            sig_pairs = []
            sig_p_vals = []

            if hue is None:
                for x_l, x_r in pairs:
                    row_pivot_df = row_df.pivot(columns=x, index=stats_pairs_index, values=y)
                    if x_l in row_pivot_df.columns and x_r in row_pivot_df.columns:
                        vals_l = row_pivot_df[x_l]
                        vals_r = row_pivot_df[x_r]

                        pair_label = f"{x}s: '{x_l}, {x_r}'"
                        p_val = __calculate_p_val(vals_l, vals_r, stats_alt, stats_paired, stats_sig, stats_normality, pair_label)
                        if p_val is None:
                            continue

                        if p_val < stats_sig[0]:
                            sig_pairs.append((x_l, x_r))
                            sig_p_vals.append(p_val)
                        else:
                            nonsig_pairs.append((x_l, x_r))
                            nonsig_p_vals.append(p_val)
            else:
                for x_val, hue_pairs in zip(row_x_order, pairs):
                    x_df = row_df[row_df[x] == x_val]

                    hue_nonsig_pairs = []
                    hue_nonsig_p_vals = []
                    hue_sig_pairs = []
                    hue_sig_p_vals = []
                    for hue_l, hue_r in hue_pairs:
                        if stats_boot_df is not None:
                            # Load p-values from 'stats_boot_df'.
                            x_pivot_df = x_df.pivot(columns=[hue], index=stats_pairs_index, values=[y]).reset_index()
                            if (y, hue_l) in x_pivot_df.columns and (y, hue_r) in x_pivot_df.columns:
                                vals_l = x_pivot_df[y][hue_l]
                                vals_r = x_pivot_df[y][hue_r]

                                # Don't add stats pair if main data is empty.
                                if len(vals_l) == 0 or len(vals_r) == 0:
                                    continue
                            else:
                                # Don't add stats pair if main data is empty.
                                continue
                            
                            # Get ('*', '<direction>') from dataframe. We have 'x_val' which is our region.
                            x_boot_df = stats_boot_df[stats_boot_df[x] == x_val]
                            boot_hue_l, boot_hue_r, boot_p_val = stats_boot_df_cols
                            x_pair_boot_df = x_boot_df[(x_boot_df[boot_hue_l] == hue_l) & (x_boot_df[boot_hue_r] == hue_r)]
                            if len(x_pair_boot_df) == 0:
                                raise ValueError(f"No matches found in 'stats_boot_df' for '{x}' ('{x_val}') '{boot_hue_l}' ('{hue_l}') and '{boot_hue_r}' ('{hue_r}').")
                            if len(x_pair_boot_df) > 1:
                                raise ValueError(f"Found multiple matches in 'stats_boot_df' for '{x}' ('{x_val}') '{boot_hue_l}' ('{hue_l}') and '{boot_hue_r}' ('{hue_r}').")
                            p_val = x_pair_boot_df.iloc[0][boot_p_val]

                            if p_val != '':
                                hue_sig_pairs.append((hue_l, hue_r))
                                hue_sig_p_vals.append(p_val)
                            else:
                                hue_nonsig_pairs.append((hue_l, hue_r))
                                hue_nonsig_p_vals.append(p_val)
                    else:
                        # Calculate p-values using stats tests.
                        for hue_l, hue_r in hue_pairs:
                            x_pivot_df = x_df.pivot(columns=[hue], index=stats_pairs_index, values=[y])
                            if (y, hue_l) in x_pivot_df.columns and (y, hue_r) in x_pivot_df.columns:
                                vals_l = x_pivot_df[y][hue_l]
                                vals_r = x_pivot_df[y][hue_r]

                                pair_label = f"{x}: {x_val}, {hue}s: '{hue_l}, {hue_r}'"
                                p_val = __calculate_p_val(vals_l, vals_r, stats_alt, stats_paired, stats_sig, stats_normality, pair_label)
                                if p_val is None:
                                    continue

                                if p_val < stats_sig[0]:
                                    hue_sig_pairs.append((hue_l, hue_r))
                                    hue_sig_p_vals.append(p_val)
                                else:
                                    hue_nonsig_pairs.append((hue_l, hue_r))
                                    hue_nonsig_p_vals.append(p_val)
                
                    nonsig_pairs.append(hue_nonsig_pairs)
                    nonsig_p_vals.append(hue_nonsig_p_vals)
                    sig_pairs.append(hue_sig_pairs)
                    sig_p_vals.append(hue_sig_p_vals)

        # Format p-values.
        if show_stats:
            if hue is None:
                sig_p_vals = __format_p_vals(sig_p_vals, stats_sig)
            else:
                sig_p_vals = [__format_p_vals(p, stats_sig) for p in sig_p_vals]

        # Remove 'excluded' pairs.
        if show_stats:
            filt_pairs = []
            filt_p_vals = []
            if hue is None:
                for (x_l, x_r), p_val in zip(sig_pairs, sig_p_vals):
                    if (x_l in stats_exclude or x_r in stats_exclude) or (x_l in stats_exclude_left) or (x_r in stats_exclude_right):
                        continue
                    filt_pairs.append((x_l, x_r))
                    filt_p_vals.append(p_val)
            else:
                for ps, p_vals in zip(sig_pairs, sig_p_vals):
                    hue_filt_pairs = []
                    hue_filt_p_vals = []
                    for (hue_l, hue_r), p_val in zip(ps, p_vals):
                        if (hue_l in stats_exclude or hue_r in stats_exclude) or (hue_l in stats_exclude_left) or (hue_r in stats_exclude_right):
                            continue
                        hue_filt_pairs.append((hue_l, hue_r))
                        hue_filt_p_vals.append(p_val)
                    filt_pairs.append(hue_filt_pairs)
                    filt_p_vals.append(hue_filt_p_vals)

        # Display stats bars.
        # To display stats bars, we fit a vertical grid over the plot and place stats bars
        # on the grid lines - so they look nice.
        if show_stats:
            # Calculate heights based on window height.
            y_height = max_y - min_y
            stats_bar_height = y_height * stats_bar_height
            stats_bar_grid_spacing = y_height * stats_bar_grid_spacing
            stats_bar_grid_offset = y_height * stats_bar_grid_offset
            stats_bar_grid_offset_wiggle = y_height * stats_bar_grid_offset_wiggle
            stats_bar_text_offset = y_height * stats_bar_text_offset
                
            if hue is None:
                # Calculate 'y_grid_offset' - the bottom of the grid.
                # For each pair, we calculate the max value of the data, as the bar should
                # lie above this. Then we find the smallest of these max values across all pairs.
                # 'stats_bar_grid_offset' is added to give spacing between the data and the bar.
                y_grid_offset = np.inf
                min_skip = None
                for x_l, x_r in filt_pairs:
                    if stats_bar_alg_use_lowest_level:
                        skip = x_order.index(x_r) - x_order.index(x_l) - 1
                        if min_skip is None:
                            min_skip = skip
                        elif skip > min_skip:
                            continue

                    x_l_df = row_df[row_df[x] == x_l]
                    x_r_df = row_df[row_df[x] == x_r]
                    y_max = max(x_l_df[y].max(), x_r_df[y].max())
                    y_max = y_max + stats_bar_grid_offset
                    if y_max < y_grid_offset:
                        y_grid_offset = y_max

                # Add data offset.
                y_grid_offset = y_grid_offset + stats_bar_grid_offset_wiggle

                # Annotate figure.
                # We keep track of bars we've plotted using 'y_idxs'.
                # This is a mapping from the hue to the grid positions that have already
                # been used for either a left or right hand side of a bar.
                y_idxs: Dict[str, List[int]] = {}
                for (x_l, x_r), p_val in zip(filt_pairs, filt_p_vals):
                    # Get plot 'x_pos' for each x value.
                    x_l_df = row_df[row_df[x] == x_l]
                    x_r_df = row_df[row_df[x] == x_r]
                    x_left = x_l_df['x_pos'].iloc[0]
                    x_right = x_r_df['x_pos'].iloc[0]

                    # Get 'y_idx_min' (e.g. 0, 1, 2,...) which tells us the lowest grid line
                    # we can use based on our data points.
                    # We calculate this by finding the max data value for the pair, and also
                    # the max values for any hues between the pair values - as our bar should
                    # not collide with these 'middle' hues. 
                    y_data_maxes = [x_end_df[y].max() for x_end_df in [x_l_df, x_r_df]]
                    n_mid_xs = x_order.index(x_r) - x_order.index(x_l) - 1
                    for j in range(n_mid_xs):
                        x_mid = x_order[x_order.index(x_l) + j + 1]
                        x_mid_df = row_df[row_df[x] == x_mid]
                        y_data_max = x_mid_df[y].max()
                        y_data_maxes.append(y_data_max)
                    y_data_max = max(y_data_maxes) + stats_bar_grid_offset
                    y_idx_min = int(np.ceil((y_data_max - y_grid_offset) / stats_bar_grid_spacing))

                    # We don't want our new stats bar to collide with any existing bars.
                    # Get the y positions for all stats bar that have already been plotted
                    # and that have their left or right end at one of the 'middle' hues for
                    # our current pair.
                    n_mid_xs = x_order.index(x_r) - x_order.index(x_l) - 1
                    y_idxs_mid_xs = []
                    for j in range(n_mid_xs):
                        x_mid = x_order[x_order.index(x_l) + j + 1]
                        if x_mid in y_idxs:
                            y_idxs_mid_xs += y_idxs[x_mid]

                    # Get the next free position that doesn't collide with any existing bars.
                    y_idx_max = 100
                    for y_idx in range(y_idx_min, y_idx_max):
                        if y_idx not in y_idxs_mid_xs:
                            break

                    # Plot bar.
                    y_min = y_grid_offset + y_idx * stats_bar_grid_spacing
                    y_max = y_min + stats_bar_height
                    inset_ax.plot([x_left, x_left, x_right, x_right], [y_min, y_max, y_max, y_min], color=stats_bar_linecolour, linewidth=linewidth)    

                    # Adjust y-axis limits if bar would be plotted outside of window.
                    # Unless y_lim is set manually.
                    y_lim_top = y_max + 1.5 * stats_bar_grid_spacing
                    if y_lim[1] is None and y_lim_top > y_lim_row[1]:
                        y_lim_row[1] = y_lim_top
                        inset_ax = __set_axes_limits(axs[i], x_lim_row, y_lim_row, inset_ax=inset_ax)

                    # Plot p-value.
                    x_text = (x_left + x_right) / 2
                    y_text = y_max + stats_bar_text_offset
                    inset_ax.text(x_text, y_text, p_val, color=stats_bar_fontcolour, fontfamily=stats_bar_fontfamily, fontsize=stats_bar_fontsize, horizontalalignment='center', verticalalignment='center')

                    # Save position of plotted stats bar.
                    if not x_l in y_idxs:
                        y_idxs[x_l] = [y_idx]
                    elif y_idx not in y_idxs[x_l]:
                        y_idxs[x_l] = list(sorted(y_idxs[x_l] + [y_idx]))
                    if not x_r in y_idxs:
                        y_idxs[x_r] = [y_idx]
                    elif y_idx not in y_idxs[x_r]:
                        y_idxs[x_r] = list(sorted(y_idxs[x_r] + [y_idx]))
            else:
                for x_val, hue_pairs, hue_p_vals in zip(row_x_order, filt_pairs, filt_p_vals):
                    # Re-filter 'x_df' to the current 'x_val' - this is required because 'x_df'
                    # was left over (pointing at the last 'x_val') from the p-value calculation loop above.
                    x_df = row_df[row_df[x] == x_val]

                    # Calculate 'y_grid_offset' - the bottom of the grid.
                    # For each pair, we calculate the max value of the data, as the bar should
                    # lie above this. Then we find the smallest of these max values across all pairs.
                    # 'stats_bar_grid_offset' is added to give spacing between the data and the bar.
                    y_grid_offset = np.inf
                    min_skip = None
                    for hue_l, hue_r in hue_pairs:
                        if stats_bar_alg_use_lowest_level:
                            skip = hue_order.index(hue_r) - hue_order.index(hue_l) - 1
                            if min_skip is None:
                                min_skip = skip
                            elif skip > min_skip:
                                continue

                        hue_l_df = x_df[x_df[hue] == hue_l]
                        hue_r_df = x_df[x_df[hue] == hue_r]
                        y_max = max(hue_l_df[y].max(), hue_r_df[y].max())
                        y_max = y_max + stats_bar_grid_offset
                        if y_max < y_grid_offset:
                            y_grid_offset = y_max

                    # Add data offset.
                    y_grid_offset = y_grid_offset + stats_bar_grid_offset_wiggle

                    # Annotate figure.
                    # We keep track of bars we've plotted using 'y_idxs'.
                    # This is a mapping from the hue to the grid positions that have already
                    # been used for either a left or right hand side of a bar.
                    y_idxs: Dict[str, List[int]] = {}
                    for (hue_l, hue_r), p_val in zip(hue_pairs, hue_p_vals):
                        # Get plot 'x_pos' for each hue.
                        hue_l_df = x_df[x_df[hue] == hue_l]
                        hue_r_df = x_df[x_df[hue] == hue_r]
                        if len(hue_l_df) == 0 or len(hue_r_df) == 0:
                            continue
                        x_left = hue_l_df['x_pos'].iloc[0]
                        x_right = hue_r_df['x_pos'].iloc[0]

                        # Get 'y_idx_min' (e.g. 0, 1, 2,...) which tells us the lowest grid line
                        # we can use based on our data points.
                        # We calculate this by finding the max data value for the pair, and also
                        # the max values for any hues between the pair values - as our bar should
                        # not collide with these 'middle' hues. 
                        y_data_maxes = [hue_df[y].max() for hue_df in [hue_l_df, hue_r_df]]
                        n_mid_hues = hue_order.index(hue_r) - hue_order.index(hue_l) - 1
                        for j in range(n_mid_hues):
                            hue_mid = hue_order[hue_order.index(hue_l) + j + 1]
                            hue_mid_df = x_df[x_df[hue] == hue_mid]
                            y_data_max = hue_mid_df[y].max()
                            y_data_maxes.append(y_data_max)
                        y_data_max = max(y_data_maxes) + stats_bar_grid_offset
                        y_idx_min = int(np.ceil((y_data_max - y_grid_offset) / stats_bar_grid_spacing))

                        # We don't want our new stats bar to collide with any existing bars.
                        # Get the y positions for all stats bar that have already been plotted
                        # and that have their left or right end at one of the 'middle' hues for
                        # our current pair.
                        n_mid_hues = hue_order.index(hue_r) - hue_order.index(hue_l) - 1
                        y_idxs_mid_hues = []
                        for j in range(n_mid_hues):
                            hue_mid = hue_order[hue_order.index(hue_l) + j + 1]
                            if hue_mid in y_idxs:
                                y_idxs_mid_hues += y_idxs[hue_mid]

                        # Get the next free position that doesn't collide with any existing bars.
                        y_idx_max = 100
                        for y_idx in range(y_idx_min, y_idx_max):
                            if y_idx not in y_idxs_mid_hues:
                                break

                        # Plot bar.
                        y_min = y_grid_offset + y_idx * stats_bar_grid_spacing
                        y_max = y_min + stats_bar_height
                        inset_ax.plot([x_left, x_left, x_right, x_right], [y_min, y_max, y_max, y_min], color=stats_bar_linecolour, linewidth=linewidth)    

                        # Adjust y-axis limits if bar would be plotted outside of window.
                        # Unless y_lim is set manually.
                        y_lim_top = y_max + 1.5 * stats_bar_grid_spacing
                        if y_lim[1] is None and y_lim_top > y_lim_row[1]:
                            y_lim_row[1] = y_lim_top
                            inset_ax = __set_axes_limits(axs[i], x_lim_row, y_lim_row, inset_ax=inset_ax)

                        # Plot p-value.
                        x_text = (x_left + x_right) / 2
                        y_text = y_max + stats_bar_text_offset
                        inset_ax.text(x_text, y_text, p_val, color=stats_bar_fontcolour, fontfamily=stats_bar_fontfamily, fontsize=stats_bar_fontsize, horizontalalignment='center', verticalalignment='center')

                        # Save position of plotted stats bar.
                        if not hue_l in y_idxs:
                            y_idxs[hue_l] = [y_idx]
                        elif y_idx not in y_idxs[hue_l]:
                            y_idxs[hue_l] = list(sorted(y_idxs[hue_l] + [y_idx]))
                        if not hue_r in y_idxs:
                            y_idxs[hue_r] = [y_idx]
                        elif y_idx not in y_idxs[hue_r]:
                            y_idxs[hue_r] = list(sorted(y_idxs[hue_r] + [y_idx]))
          
        # Set axis title and labels.
        x_label = x_label if x_label is not None else ''
        y_label = y_label if y_label is not None else ''
        inset_ax.set_xlabel(x_label, color=x_label_fontcolour, fontfamily=x_label_fontfamily, fontsize=x_label_fontsize, fontweight=x_label_fontweight, labelpad=x_label_pad, x=x_label_x, y=x_label_y)
        inset_ax.set_ylabel(y_label, color=y_label_fontcolour, fontfamily=y_label_fontfamily, fontsize=y_label_fontsize, fontweight=y_label_fontweight, labelpad=y_label_pad, x=y_label_x, y=y_label_y)
        if axis_titles[i] is not None:
            inset_ax.set_title(axis_titles[i], color=fontcolour, fontfamily=axis_title_fontfamily, fontsize=axis_title_fontsize, fontweight=axis_title_fontweight, rotation=axis_title_rotations[i], x=axis_title_xs[i], y=axis_title_ys[i])
                
        # Set axis tick labels.
        inset_ax.set_xticks(list(range(len(row_x_tick_labels))))
        if show_x_tick_labels:
            inset_ax.set_xticklabels(row_x_tick_labels, color=x_tick_label_fontcolour, fontfamily=x_tick_label_fontfamily, fontsize=x_tick_label_fontsize, fontweight=x_tick_label_fontweight, rotation=x_tick_label_rot)
        else:
            inset_ax.set_xticklabels([])

        inset_ax.tick_params(length=tick_length, which='both', width=linewidth)

        # Set tick label font size and padding.
        inset_ax.tick_params(axis='x', labelcolor=x_tick_label_fontcolour, labelsize=x_tick_label_fontsize, pad=x_tick_label_pad, which='major')
        inset_ax.tick_params(axis='y', labelcolor=y_tick_label_fontcolour, labelsize=y_tick_label_fontsize, pad=y_tick_label_pad, which='major')
        # 'tick_params' doesn't support a 'fontweight'/'labelweight' kwarg - x tick label
        # fontweight is already set via 'set_xticklabels' above, so only the y-axis
        # (auto-generated numeric) tick labels need setting directly here.
        for tick_label in inset_ax.get_yticklabels():
            tick_label.set_fontweight(y_tick_label_fontweight)

        # Set y axis major ticks.
        if major_tick_freq is not None:
            major_tick_min = y_lim[0]
            if major_tick_min is None:
                major_tick_min = inset_ax.get_ylim()[0]
            major_tick_max = y_lim[1]
            if major_tick_max is None:
                major_tick_max = inset_ax.get_ylim()[1]
            
            # Round range to nearest multiple of 'major_tick_freq'.
            major_tick_min = np.ceil(major_tick_min / major_tick_freq) * major_tick_freq
            major_tick_max = np.floor(major_tick_max / major_tick_freq) * major_tick_freq
            n_major_ticks = int((major_tick_max - major_tick_min) / major_tick_freq) + 1
            major_ticks = np.linspace(major_tick_min, major_tick_max, n_major_ticks)
            major_tick_labels = [str(round(t, 3)) for t in major_ticks]     # Some weird str() conversion without rounding.
            inset_ax.set_yticks(major_ticks)
            inset_ax.set_yticklabels(major_tick_labels)

        # Set y axis minor ticks.
        if minor_tick_freq is not None:
            minor_tick_min = y_lim[0]
            if minor_tick_min is None:
                minor_tick_min = inset_ax.get_ylim()[0]
            minor_tick_max = y_lim[1]
            if minor_tick_max is None:
                minor_tick_max = inset_ax.get_ylim()[1]
            
            # Round range to nearest multiple of 'minor_tick_freq'.
            minor_tick_min = np.ceil(minor_tick_min / minor_tick_freq) * minor_tick_freq
            minor_tick_max = np.floor(minor_tick_max / minor_tick_freq) * minor_tick_freq
            n_minor_ticks = int((minor_tick_max - minor_tick_min) / minor_tick_freq) + 1
            minor_ticks = np.linspace(minor_tick_min, minor_tick_max, n_minor_ticks)
            inset_ax.set_yticks(minor_ticks, minor=True)

        for axis, family in [(inset_ax.xaxis, x_tick_label_fontfamily), (inset_ax.yaxis, y_tick_label_fontfamily)]:
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                tick.label1.set_fontfamily(family)
                tick.label2.set_fontfamily(family)
            axis.get_offset_text().set_fontfamily(family)

        # Set y grid lines.
        inset_ax.grid(alpha=0.1, axis='y', color='grey', linewidth=linewidth)
        inset_ax.set_axisbelow(True)

        # Set axis spine linewidths.
        spines = ['top', 'bottom','left','right']
        for spine in spines:
            inset_ax.spines[spine].set_linewidth(linewidth)

    # Set title.
    okwargs = dict(
        color=title_fontcolour,
        fontfamily=title_fontfamily,
        fontsize=title_fontsize,
        style='italic',
    )
    # Matplotlib positions a default suptitle at y=0.98; title_pad adds points
    # above or below that position.
    fig_height_inches = fig.get_size_inches()[1]
    pad_fraction = title_pad / (72.0 * fig_height_inches)
    if title_above:
        okwargs['y'] = 0.98 + pad_fraction
    else:
        # Include tick/axis labels in the bottom boundary, not just the axes box.
        fig.draw_without_rendering()
        bottom_y = min(
            bbox.transformed(fig.transFigure.inverted()).y0
            for axis in fig.axes
            if (bbox := axis.get_tightbbox()) is not None
        )
        baseline_gap = mpl.rcParams['axes.titlepad'] * title_fontsize / rc_fontsize / (72.0 * fig_height_inches)
        okwargs['y'] = min(0.02, bottom_y - baseline_gap) - pad_fraction
    fig.suptitle(title, **okwargs)

    # Save plot to disk.
    if savepath is not None:
        savepath = resolve_filepath(savepath)
        dirpath = os.path.dirname(savepath)
        if not os.path.exists(dirpath):
            os.makedirs(dirpath)
        fig.savefig(savepath, bbox_inches='tight', pad_inches=save_pad)
        logger.info(f"Saved plot to '{savepath}'.")

    # Show plot.
    if show_figure:
        fig.show()

def __add_outlier_info(df, x, y, hue):
    if hue is not None:
        groupby = [hue, x]
    else:
        groupby = x
    q1_map = df.groupby(groupby, observed=True)[y].quantile(.25)
    q3_map = df.groupby(groupby, observed=True)[y].quantile(.75)
    def q_func_build(qmap):
        def q_func(row):
            if isinstance(groupby, list):
                key = tuple(row[groupby])
            else:
                key = row[groupby]
            return qmap[key]
        return q_func
    q1 = df.apply(q_func_build(q1_map), axis=1)
    df = df.assign(q1=q1)
    df = df.assign(q3=df.apply(q_func_build(q3_map), axis=1))
    df = df.assign(iqr=df.q3 - df.q1)
    df = df.assign(outlier_lim_low=df.q1 - 1.5 * df.iqr)
    df = df.assign(outlier_lim_high=df.q3 + 1.5 * df.iqr)
    df = df.assign(outlier=(df[y] < df.outlier_lim_low) | (df[y] > df.outlier_lim_high))
    return df

def __calculate_p_val(
    a: pd.Series,
    b: pd.Series,
    stats_alt: Literal['greater', 'less', 'two-sided'],
    stats_paired: bool,
    stats_sig: List[float],
    stats_normality: bool | None,
    pair_label: str,
    ) -> float | None:

    if stats_paired:
        if np.any(a.isna()) or np.any(b.isna()):
            missing_a = a.index[a.isna()].tolist()
            missing_b = b.index[b.isna()].tolist()
            raise ValueError(
                f"[{pair_label}] Unpaired data when pairing by {a.index.names}. Missing or NaN values found for: "
                f"{a.name!r} - {missing_a}; {b.name!r} - {missing_b}."
            )

        # Can't calculate paired test without differences - skip this pair rather
        # than failing the whole plot.
        if np.all(b - a == 0):
            logger.info(f"[{pair_label}]: paired data is identical, skipping stats test.")
            return None
    else:
        # Remove 'nan' values.
        a = a[~a.isna()]
        b = b[~b.isna()]

    # Check for presence of data.
    if len(a) == 0 or len(b) == 0:
        raise ValueError(f"Empty data... add more info.")

    # Decide whether to treat the data as normally distributed. If 'stats_normality' is
    # explicitly set, honour it. Otherwise test for normality using the Shapiro-Wilk test
    # (on the paired differences for the paired case, as that's the quantity assumed
    # normal by a paired t-test; on each group separately for the unpaired case).
    normality_alpha = 0.05
    min_shapiro_n = 3
    if stats_normality is not None:
        is_normal = stats_normality
    elif stats_paired:
        diffs = np.asarray(b) - np.asarray(a)
        if len(diffs) >= min_shapiro_n:
            _, normality_p_val = scipy.stats.shapiro(diffs)
            is_normal = normality_p_val >= normality_alpha
        else:
            is_normal = False
    else:
        if len(a) >= min_shapiro_n and len(b) >= min_shapiro_n:
            _, normality_p_val_a = scipy.stats.shapiro(a)
            _, normality_p_val_b = scipy.stats.shapiro(b)
            is_normal = normality_p_val_a >= normality_alpha and normality_p_val_b >= normality_alpha
        else:
            is_normal = False

    # Calculate p-value using the appropriate test.
    if stats_paired:
        if is_normal:
            test_name = 'paired t-test'
            _, p_val = scipy.stats.ttest_rel(a, b, alternative=stats_alt)
        else:
            test_name = 'Wilcoxon signed-rank test'
            _, p_val = scipy.stats.wilcoxon(a, b, alternative=stats_alt)
    else:
        if is_normal:
            test_name = "Welch's t-test"
            _, p_val = scipy.stats.ttest_ind(a, b, alternative=stats_alt, equal_var=False)
        else:
            test_name = 'Mann-Whitney U test'
            _, p_val = scipy.stats.mannwhitneyu(a, b, alternative=stats_alt)

    logger.info(f"[{pair_label}]: {'normality violated' if not is_normal else 'normality met'}, using {test_name}.")

    return p_val

def __format_p_vals(
    p_vals: List[float],
    stats_sig: List[float]) -> List[str]:
    p_vals_f = []
    for p in p_vals:
        p_f = ''
        for s in stats_sig:
            if p < s:
                p_f += '*'
            else:
                break
        p_vals_f.append(p_f)
    return p_vals_f

def __set_axes_limits(
    parent_ax: mpl.axes.Axes,
    x_lim: Tuple[float, float],
    y_lim: Tuple[float, float],
    inset_ax: mpl.axes.Axes | None = None) -> mpl.axes.Axes:
    # Set parent axes limits.
    parent_ax.set_xlim(*x_lim)
    parent_ax.set_ylim(*y_lim)
    # parent_ax.axis('off')

    # Create inset if not passed.
    if inset_ax is None:
        # Don't create inset for now.
        # inset_ax = parent_ax.inset_axes([x_lim[0], y_lim[0], x_lim[1] - x_lim[0], y_lim[1] - y_lim[0]], transform=parent_ax.transData)
        inset_ax = parent_ax

    # Set inset axis limits.
    inset_ax.set_xlim(*x_lim)
    inset_ax.set_ylim(*y_lim)

    return inset_ax

@alias_kwargs(
    ('p', 'points'),
    ('a', 'ax'),
    ('b', 'bins'),
    ('ls', 'log_scale'),
    ('r', 'range'),
    ('ra', 'return_axis'),
    ('t', 'title'),
    ('xl', 'x_label'),
    ('yl', 'y_label'),
)
def plot_hist(
    data: Image,
    ax: mpl.axes.Axes | None = None,
    bins: int = 50,
    log_scale: bool = False,
    points: float | List[float] | None = None,
    range: Tuple[float | None, float | None] | None = None,
    return_axis: bool = False,
    title: str | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    ) -> mpl.axes.Axes | None:
    if ax is None:
        ax = plt.gca()
        show = True
    else:
        show = False
    flat = data.flatten()
    if range is not None:
        range_min = range[0] if range[0] is not None else flat.min()
        range_max = range[1] if range[1] is not None else flat.max()
        flat = flat[(flat >= range_min) & (flat <= range_max)]
    ax.hist(flat, bins=bins, color='gray')
    if log_scale:
        ax.set_yscale('log')

    # Add vertical lines at the given points.
    if points is not None:
        if not isinstance(points, (list, tuple)):
            points = [points]
        for point in points:
            ax.axvline(color='yellow', linestyle='--', x=point)

    # Add text.
    if title is not None:
        ax.set_title(title)
    if x_label is not None:
        ax.set_xlabel(x_label)
    if y_label is not None:
        ax.set_ylabel(y_label)

    if show:
        plt.show()

    if return_axis:
        return ax

@alias_kwargs(
    ('a', 'affine'),
    ('b', 'box'),
    ('c', 'crop'),
    ('cm', 'crop_margin'),
    ('ga', 'grid_affine'),
    ('gal', 'grid_alpha'),
    ('he', 'hist_eq'),
    ('ii', 'invert_intensity'),
    ('l', 'labels'),
    ('ln', 'label_names'),
    ('o', 'orientation'),
    ('p', 'points'),
    ('pa', 'points_alpha'),
    ('pc', 'points_colour'),
    ('sg', 'show_grid'),
    ('sl', 'show_labels'),
    ('spn', 'show_point_names'),
    ('sat', 'show_axis_ticks'),
    ('satl', 'show_axis_tick_labels'),
    ('t', 'title'),
    ('w', 'window'),
    ('f', 'figsize'),
    ('la', 'labels_alpha'),
    ('pn', 'point_names'),
    ('pm', 'points_marker'),
    ('ps', 'points_size'),
    ('ra', 'return_axis'),
    ('sgo', 'show_grid_origin'),
    ('spi', 'show_point_idxs'),
    ('tf', 'title_fontsize'),
    ('uic', 'use_image_coords'),
    ('xl', 'x_label'),
    ('yl', 'y_label'),
)
def plot_slice(
    data: Image2D | None,
    affine: AffineMatrix2D | None = None,
    aspect: Number | None = None,
    ax: mpl.axes.Axes | None = None,
    box: Box2D | BatchBox2D | RegionID | List[Box2D | RegionID] | None = None,
    cmap: str = 'gray',
    crop: Box2D | Point2D | RegionID | None = None,
    crop_margin: Number = 100.0,
    figsize: Tuple[Number, Number] = (8, 8),
    grid_affine: AffineMatrix2D | None = None,
    grid_alpha: Number = 1.0,
    hist_eq: bool = False,
    invert_intensity: bool = False,
    labels: LabelImage2D | BatchLabelImage2D | List[LabelImage2D] | None = None,
    labels_alpha: Number = 0.3,
    label_names: RegionID | List[RegionID] | None = None,
    orientation: Orientation2D | None = None,
    points: Point2D | Points2D | BatchPoints2D | List[Points2D] | Landmark2D | Landmarks2D | None = None,
    points_alpha: Number = 0.3,
    points_colour: str = 'yellow',
    points_marker: str = 'o',
    points_size: Number = 20,
    point_names: LandmarkID | List[LandmarkID] | None = None,
    return_axis: bool = False,
    show_axis_ticks: bool = True,
    show_axis_tick_labels: bool = True,
    show_grid: bool = False,
    show_grid_origin: bool | None = None,   # Follows 'show_grid'.
    show_labels: bool = True,
    show_point_idxs: bool = False,
    show_point_names: bool = False,
    title: str | None = None,
    title_fontsize: float = 10,
    use_image_coords: bool = False,
    vmin: Number | None = None,
    vmax: Number | None = None,
    window: Window | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    ) -> mpl.axes.Axes | None:
    # Resolve labels.
    labels = to_numpy(labels)
    labels = __resolve_labels(labels, dim=2)

    if data is None:
        assert labels is not None, "Labels must be provided if data is None."
        data = np.zeros(labels.shape[-2:])
    data = to_numpy(data)
    data = data.squeeze()  # Remove any singleton dimensions.
    assert_2d(data)
    affine = to_numpy(affine)
    orientation = arg_default(orientation, orientation, get_orientation(2))

    data, affine, _, labels = __resolve_orientation(orientation, data, affine=affine, labels=labels)

    origin_x, origin_y = __get_origin_2d(orientation)

    if invert_intensity:
        data = np.max(data) - data
    if hist_eq:
        data = hist_eq_fn(data)

    # Resolve window to vmin/vmax.
    vmin, vmax = __resolve_window(window, affine=affine, data=data, label_names=label_names, labels=labels, vmax=vmax, vmin=vmin)

    # Resolve points and point names.
    points, point_names = __resolve_points(points, affine=affine, point_names=point_names)

    # Resolve crop.
    crop_box = __resolve_crop(crop, crop_margin, data.shape, affine=affine, label_names=label_names, labels=labels, point_names=point_names, points=points)

    # Resolve boxes for overlay.
    boxes = __resolve_boxes(box, data.shape, affine=affine, label_names=label_names, labels=labels, point_names=point_names, points=points)

    # Resolve grid lines - a set of parallel lines per grid axis, for a reference grid.
    if show_grid or (show_grid_origin if show_grid_origin is not None else False):
        grid_affine = to_numpy(grid_affine) if grid_affine is not None else to_numpy(create_affine([50, 50], dim=2))
    if show_grid:
        grid_lines = __resolve_grid_planes(grid_affine, data.shape, affine=affine)
    else:
        grid_lines = None

    # Resolve grid origin point - follows 'show_grid' unless explicitly set.
    show_grid_origin = show_grid if show_grid_origin is None else show_grid_origin
    if show_grid_origin:
        grid_origin_vox = to_image_coords(affine_origin(grid_affine), affine, truncate=False) if affine is not None else affine_origin(grid_affine)
    else:
        grid_origin_vox = None

    if ax is None:
        _, axs = plt.subplots(1, 1, figsize=figsize)
        ax = axs
        show = True
    else:
        show = False

    # Get aspect ratio.
    if aspect is None and affine is not None:
        spacing = affine_spacing(affine)
        aspect = float(spacing[1] / spacing[0])

    # Plot the image.
    if crop_box is not None:
        data = data[crop_box[0, 0]:crop_box[1, 0] + 1, crop_box[0, 1]:crop_box[1, 1] + 1]
    ax.imshow(data.T, aspect=aspect, cmap=cmap, origin=origin_y, vmax=vmax, vmin=vmin)
    if origin_x == 'upper':
        ax.invert_xaxis()

    # Plot labels.
    if show_labels and labels is not None:
        label_palette = sns.color_palette('colorblind', len(labels))
        for i, l in enumerate(labels):
            if crop_box is not None:
                l = l[crop_box[0, 0]:crop_box[1, 0] + 1, crop_box[0, 1]:crop_box[1, 1] + 1]
            l_bin = (l > 0).astype(float)
            cmap_label = mpl.colors.ListedColormap(((1, 1, 1, 0), label_palette[i]))
            ax.imshow(l_bin.T, alpha=labels_alpha, cmap=cmap_label, origin=origin_y)
            ax.contour(l_bin.T, colors=[label_palette[i]], levels=[0.5], linestyles='solid')

        # Add legend.
        if label_names is not None:
            label_names_list = arg_to_list(label_names, str)
            handles = [mpl.patches.Patch(facecolor=label_palette[i], label=label_names_list[i]) for i in range(len(labels)) if i < len(label_names_list)]
            ax.legend(fontsize='small', framealpha=0.7, handles=handles, loc='upper right')

    # Plot points.
    if points is not None:
        n_batches = len(points)
        batch_palette = sns.color_palette('colorblind', n_batches)
        for bi, (batch, batch_names) in enumerate(zip(points, point_names)):
            batch_colour = batch_palette[bi]
            if points_colour == 'gradient' and len(batch) > 1:
                r, g, b = batch_colour[:3]
                light = (r + (1 - r) * 0.7, g + (1 - g) * 0.7, b + (1 - b) * 0.7)
                points_cmap = mpl.colors.LinearSegmentedColormap.from_list('batch_grad', [light, batch_colour])
                p_colours = [points_cmap(i / (len(batch) - 1)) for i in range(len(batch))]
            elif points_colour == 'batch':
                p_colours = [batch_colour] * len(batch)
            else:
                p_colours = [points_colour] * len(batch)
            for pi, p in enumerate(batch):
                if crop_box is not None:
                    p = p - crop_box[0]
                ax.scatter(p[0], p[1], alpha=points_alpha, c=[p_colours[pi]], marker=points_marker, s=points_size, zorder=5)
                if show_point_names and batch_names is not None:
                    ax.annotate(batch_names[pi], (p[0], p[1]),
                        color=p_colours[pi], fontsize=8,
                        textcoords='offset points', xytext=(5, 5), zorder=5)
                elif show_point_idxs:
                    ax.annotate(str(pi), (p[0], p[1]),
                        color=p_colours[pi], fontsize=8,
                        textcoords='offset points', xytext=(5, 5), zorder=5)

    # Box overlays.
    if boxes is not None:
        # Get 2D boxes.
        box_palette = sns.color_palette('colorblind', len(boxes))
        for bi, b in enumerate(boxes):
            # Boxes are in uncropped voxel coords - shift to the cropped image.
            if crop_box is not None:
                b = b - crop_box[0]
            # Draw rectangle from min/max corners.
            width = b[1][0] - b[0][0]
            height = b[1][1] - b[0][1]
            rect = mpl.patches.Rectangle((b[0][0], b[0][1]), width, height, edgecolor=box_palette[bi % len(box_palette)], facecolor='none', linestyle='dotted', linewidth=2, zorder=10)
            ax.add_patch(rect)

    # Reference grid - lines from families of lines parallel to each grid axis, spanning the image FOV.
    if grid_lines is not None:
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        for pl in grid_lines:
            p, n = pl
            nx, ny = n
            if abs(nx) < 1e-9 and abs(ny) < 1e-9:
                continue
            d = nx * p[0] + ny * p[1]
            if crop_box is not None:
                d -= nx * crop_box[0, 0] + ny * crop_box[0, 1]
            if abs(ny) > 1e-9:
                xs = np.array(xlim)
                ys = (d - nx * xs) / ny
            else:
                ys = np.array(ylim)
                xs = np.full(2, d / nx)
            ax.plot(xs, ys, alpha=grid_alpha, color='yellow', linestyle='dashed', linewidth=0.5, zorder=4)
        ax.set_xlim(xlim); ax.set_ylim(ylim)

    # Grid origin.
    if grid_origin_vox is not None:
        go_x, go_y = grid_origin_vox
        if crop_box is not None:
            go_x -= crop_box[0, 0]
            go_y -= crop_box[0, 1]
        ax.scatter(go_x, go_y, color='red', marker='o', s=points_size, zorder=6)

    # Get tick positions in image coords.
    if show_axis_ticks:
        size = data.shape
        x_tick_spacing = np.unique(np.diff(ax.get_xticks()))[0]
        x_ticks = np.arange(0, size[0], x_tick_spacing)
        y_tick_spacing = np.unique(np.diff(ax.get_yticks()))[0]
        y_ticks = np.arange(0, size[1], y_tick_spacing)
        ax.set_xticks(x_ticks)
        ax.set_yticks(y_ticks)

        if show_axis_tick_labels:
            # Create tick labels.
            # Apply crop. Only the labels get the offset applied,
            # positions in image coords don't change.
            if crop_box is not None:
                x_ticks = x_ticks + crop_box[0, 0]
                y_ticks = y_ticks + crop_box[0, 1]
            # Convert tick labels to world coords.
            if not use_image_coords and affine is not None:
                sx, sy = affine_spacing(affine)
                ox, oy = affine_origin(affine)
                x_ticks = (x_ticks * sx + ox)
                y_ticks = (y_ticks * sy + oy)
            ax.set_xticklabels([f'{t:.1f}' for t in x_ticks])
            ax.set_yticklabels([f'{t:.1f}' for t in y_ticks])
        else:
            ax.set_xticklabels([])
            ax.set_yticklabels([])
    else:
        ax.set_xticks([])
        ax.set_yticks([])

    # Hide axis spines.
    for p in ['right', 'top', 'bottom', 'left']:
        ax.spines[p].set_visible(False)

    # Add text.
    if title is not None:
        ax.set_title(title, fontsize=title_fontsize)
    if x_label is not None:
        ax.set_xlabel(x_label)
    if y_label is not None:
        ax.set_ylabel(y_label)

    if show:
        plt.show()

    if return_axis:
        return ax

@alias_kwargs(
    ('a', 'affine'),
    ('b', 'box'),
    ('c', 'crop'),
    ('ch', 'crosshairs'),
    ('cm', 'crop_margin'),
    ('ga', 'grid_affine'),
    ('gal', 'grid_alpha'),
    ('d', 'dose'),
    ('i', 'idx'),
    ('l', 'labels'),
    ('ln', 'label_names'),
    ('p', 'points'),
    ('pa', 'points_alpha'),
    ('pc', 'points_colour'),
    ('pl', 'planes'),
    ('sat', 'show_axis_ticks'),
    ('satl', 'show_axis_tick_labels'),
    ('scc', 'show_crosshairs_coords'),
    ('sg', 'show_grid'),
    ('sl', 'show_labels'),
    ('spn', 'show_point_names'),
    ('t', 'title'),
    ('uic', 'use_image_coords'),
    ('v', 'views'),
    ('w', 'window'),
    ('cc', 'crosshairs_colour'),
    ('dc', 'dose_cmap'),
    ('dct', 'dose_cmap_trunc'),
    ('ev', 'expand_views'),
    ('f', 'figsize'),
    ('he', 'hist_eq'),
    ('la', 'labels_alpha'),
    ('o', 'orientation'),
    ('pn', 'point_names'),
    ('pm', 'points_marker'),
    ('ps', 'points_size'),
    ('ra', 'return_axis'),
    ('sgo', 'show_grid_origin'),
    ('spi', 'show_point_idxs'),
    ('sp', 'show_points'),
    ('st', 'show_title'),
    ('tf', 'title_fontsize'),
)
def plot_volume(
    data: Image3D | DicomSeries | NiftiSeries | None,
    affine: AffineMatrix3D | None = None,
    ax: mpl.axes.Axes | List[mpl.axes.Axes] | List[List[mpl.axes.Axes]] | None = None,
    box: Box3D | BatchBox3D | RegionID | List[Box3D | RegionID] | None = None,
    cmap: str = 'gray',
    crop: Box3D | Point3D | RegionID | None = None,
    crop_margin: Number = 100.0,
    dose: Image3D | None = None,
    dose_alpha_min: Number = 0.3,
    dose_alpha_max: Number = 1.0,
    dose_cmap: str = 'turbo',
    dose_cmap_trunc: Number = 0.15,
    figsize: Tuple[Number, Number] = (16, 6),
    grid_affine: AffineMatrix3D | None = None,
    grid_alpha: Number = 1.0,
    hist_eq: bool = False,
    idx: int | float | str | Point3D | List[int | float | str | Point3D | None] | None = None,
    labels: LabelImage3D | BatchLabelImage3D | List[LabelImage3D] | None = None,
    label_names: RegionID | List[RegionID] | None = None,
    centre_method: Literal['com', 'fov'] = 'com',
    orientation: Orientation3D | None = None,   # Remains None because can be set in config.
    labels_alpha: Number = 0.3,
    planes: Planes3D | None = None,
    points: Point3D | Points3D | BatchPoints3D | List[Points3D] | Landmark3D | Landmarks3D | None = None,
    points_alpha: Number = 0.3,
    points_colour: str = 'yellow',
    points_marker: str = 'o',
    points_size: Number = 20,
    point_names: LandmarkID | List[LandmarkID] | None = None,
    crosshairs: Point3D | str | None = None,
    crosshairs_colour: str = 'yellow',
    return_axis: bool = False,
    show_axis_ticks: bool = True,
    show_axis_tick_labels: bool = True,
    show_crosshairs_coords: bool = True,
    show_grid: bool = False,
    show_grid_origin: bool | None = None,   # Follows 'show_grid'.
    show_labels: bool = True,
    show_point_idxs: bool = False,
    show_points: bool = True,
    show_point_names: bool = False,
    show_title: bool = True,
    title: str | None = None,
    title_fontsize: float = 10,
    use_image_coords: bool = False,
    views: View | List[View] | Literal['all'] = 'all',
    vmin: Number | None = None,
    vmax: Number | None = None,
    window: Window | None = None,
    expand_views: Literal['cols', 'rows'] = 'rows',
    ) -> List[mpl.axes.Axes] | np.ndarray | None:
    views = resolve_views(views)
    indices = idx if isinstance(idx, list) else [idx]
    if not indices:
        raise ValueError("'idx' must contain at least one slice.")
    if len(indices) > 1 and expand_views not in ('cols', 'rows'):
        raise ValueError("'expand_views' must be 'cols' or 'rows'.")

    # Resolve labels.
    labels = to_numpy(labels)
    labels = __resolve_labels(labels, dim=3)

    if data is None:
        assert labels is not None, "Labels must be provided if data is None."
        data = np.zeros(labels.shape[-3:])
    elif isinstance(data, (DicomSeries, NiftiSeries)):
        # This saves passing affine - just pass the image series.
        series = data
        data = series.data
        affine = series.affine
    data = to_numpy(data)
    data = data.squeeze()  # Remove any singleton dimensions.
    assert_3d(data)
    affine = to_numpy(affine)
    orientation = arg_default(orientation, orientation, get_orientation(3))

    # Changes to the display orientation (i.e. LPS+ by default) if passed data is in a
    # different orientation.
    data, affine, dose, labels = __resolve_orientation(orientation, data, affine=affine, dose=dose, labels=labels)

    # If the affine has a rotation, we'll need to resample the image to display.
    if affine is not None and __affine_has_rotation(affine):
        logger.warning("Resampling images for display due to affine with rotational component.")
        # 'theta=0' - the rotation is already present in 'affine', we just need to resample
        # onto an axis-aligned grid for display.
        data, out_affine = rotate_image(data, 0, affine=affine)
        if dose is not None:
            dose, _ = rotate_image(dose, 0, affine=affine, fill=0.0, output_affine=out_affine, output_size=data.shape)
        if labels is not None:
            labels, _ = rotate_image(labels, 0, affine=affine, fill=0, output_affine=out_affine, output_size=data.shape)
        affine = out_affine

    # Histogram equalisation is applied to the full volume for consistent slices across views.
    if hist_eq:
        data = hist_eq_fn(data)

    # Resolve window to vmin/vmax.
    vmin, vmax = __resolve_window(window, affine=affine, data=data, label_names=label_names, labels=labels, vmax=vmax, vmin=vmin)

    # Resolve planes.
    planes = __resolve_planes(planes, affine=affine)

    # Resolve grid lines - a set of parallel planes per grid axis, for a reference grid.
    if show_grid or (show_grid_origin if show_grid_origin is not None else False):
        grid_affine = to_numpy(grid_affine) if grid_affine is not None else to_numpy(create_affine([50, 50, 50], dim=3))
    if show_grid:
        grid_planes = __resolve_grid_planes(grid_affine, data.shape, affine=affine)
    else:
        grid_planes = None

    # Resolve grid origin point - follows 'show_grid' unless explicitly set.
    show_grid_origin = show_grid if show_grid_origin is None else show_grid_origin
    if show_grid_origin:
        grid_origin_vox = to_image_coords(affine_origin(grid_affine), affine, truncate=False) if affine is not None else affine_origin(grid_affine)
    else:
        grid_origin_vox = None

    # Resolve points and point names.
    points, point_names = __resolve_points(points, affine=affine, point_names=point_names)

    # Resolve each idx to a 3D voxel point.
    idx_voxs = []
    for i in indices:
        point = __resolve_point(i, data.shape, affine=affine, centre_method=centre_method, data=data, label_names=label_names, labels=labels, point_names=point_names, points=points)
        idx_voxs.append(to_tuple(np.round(to_numpy(point)).astype(int)))

    # Resolve crosshairs to image coords.
    crosshairs_vox = __resolve_crosshairs(crosshairs, data.shape, affine=affine, centre_method=centre_method, data=data, label_names=label_names, labels=labels, point_names=point_names, points=points)

    # Resolve crop to a voxel bounding box.
    crop_box = __resolve_crop(crop, crop_margin, data.shape, affine=affine, label_names=label_names, labels=labels, point_names=point_names, points=points)

    # Resolve boxes for overlay.
    boxes = __resolve_boxes(box, data.shape, affine=affine, label_names=label_names, labels=labels, point_names=point_names, points=points)

    if len(indices) == 1:
        shape = (1, len(views))
    elif expand_views == 'rows':
        shape = (len(views), len(indices))
    else:
        shape = (len(indices), len(views))

    if ax is not None:
        axs = np.asarray(ax, dtype=object)
        if axs.size != shape[0] * shape[1] or (axs.ndim == 2 and axs.shape != shape) or axs.ndim > 2:
            raise ValueError(f"Expected axes in a flat list or grid of shape {shape}, but got shape {axs.shape}.")
        axs_grid = axs.reshape(shape)
        if not all(isinstance(a, mpl.axes.Axes) for a in axs_grid.flat):
            raise ValueError("'ax' must contain matplotlib axes.")
        show = False
    else:
        _, axs_grid = plt.subplots(*shape, figsize=figsize, squeeze=False)
        show = True

    for i, col_ax in enumerate(axs_grid.flat):
        row, col = divmod(i, shape[1])
        if len(indices) == 1:
            v, idx_vox = views[col], idx_voxs[0]
        elif expand_views == 'rows':
            v, idx_vox = views[row], idx_voxs[col]
        else:
            v, idx_vox = views[col], idx_voxs[row]
        view_idx = idx_vox[v]

        # Compute the view crop box.
        x_axis, y_axis = __get_view_xy(v, list(range(3)))
        view_crop_box = crop_box[:, [x_axis, y_axis]] if crop_box is not None else None

        image = __get_view_slice(v, data, view_idx)
        if view_crop_box is not None:
            image = image[view_crop_box[0, 0]:view_crop_box[1, 0] + 1, view_crop_box[0, 1]:view_crop_box[1, 1] + 1]
        aspect = __get_view_aspect(v, affine)
        origin_x, origin_y = __get_view_origin(v)

        # The two non-view axes: first is displayed on x, second on y.
        col_ax.imshow(image.T, aspect=aspect, cmap=cmap, origin=origin_y, vmax=vmax, vmin=vmin)
        if origin_x == 'upper':
            col_ax.invert_xaxis()

        # Box overlays.
        if boxes is not None:
            # Get 2D boxes.
            x_axis, y_axis = __get_view_xy(v, list(range(3)))
            boxes2d = boxes[:, :, [x_axis, y_axis]]
            box_palette = sns.color_palette('colorblind', len(boxes2d))
            for bi, b in enumerate(boxes2d):
                # Boxes are in uncropped voxel coords - shift to the cropped image.
                if view_crop_box is not None:
                    b = b - view_crop_box[0]
                # Draw rectangle from min/max corners.
                width = b[1][0] - b[0][0]
                height = b[1][1] - b[0][1]
                rect = mpl.patches.Rectangle((b[0][0], b[0][1]), width, height, edgecolor=box_palette[bi % len(box_palette)], facecolor='none', linestyle='dotted', linewidth=2, zorder=10)
                col_ax.add_patch(rect)

        # Dose overlay.
        if dose is not None:
            dose_slice = __get_view_slice(v, dose, view_idx)
            if view_crop_box is not None:
                dose_slice = dose_slice[view_crop_box[0, 0]:view_crop_box[1, 0] + 1, view_crop_box[0, 1]:view_crop_box[1, 1] + 1]
            base_cmap = plt.get_cmap(dose_cmap)
            trunc_cmap = mpl.colors.LinearSegmentedColormap.from_list(
                f'{base_cmap.name}_truncated',
                base_cmap(np.linspace(dose_cmap_trunc, 1.0, 256)),
            )
            colours = trunc_cmap(np.arange(trunc_cmap.N))
            colours[0, -1] = 0
            colours[1:, -1] = np.linspace(dose_alpha_min, dose_alpha_max, trunc_cmap.N - 1)
            alpha_cmap = mpl.colors.ListedColormap(colours)
            col_ax.imshow(dose_slice.T, aspect=aspect, cmap=alpha_cmap, origin=origin_y)

        # Label overlays.
        if show_labels and labels is not None:
            label_palette = sns.color_palette('colorblind', len(labels))
            label_names_list = arg_to_list(label_names, str) if label_names is not None else None
            for j, lab in enumerate(labels):
                label_slice = __get_view_slice(v, lab, view_idx)
                if view_crop_box is not None:
                    label_slice = label_slice[view_crop_box[0, 0]:view_crop_box[1, 0] + 1, view_crop_box[0, 1]:view_crop_box[1, 1] + 1]
                label_bin = (label_slice > 0).astype(float)
                cmap_label = mpl.colors.ListedColormap(((1, 1, 1, 0), label_palette[j]))
                col_ax.imshow(label_bin.T, alpha=labels_alpha, aspect=aspect, cmap=cmap_label, origin=origin_y)
                col_ax.contour(label_bin.T, colors=[label_palette[j]], levels=[0.5], linestyles='solid')

            # Add legend on first view only.
            if label_names_list is not None and col_ax is axs_grid[0, 0]:
                handles = [mpl.patches.Patch(facecolor=label_palette[j], label=label_names_list[j]) for j in range(len(labels)) if j < len(label_names_list)]
                col_ax.legend(fontsize='small', framealpha=0.7, handles=handles, loc='upper right')

        # Point overlays.
        if show_points and points is not None:
            n_batches = len(points)
            batch_palette = sns.color_palette('colorblind', n_batches)
            for bi, (batch, batch_names) in enumerate(zip(points, point_names)):
                batch_colour = batch_palette[bi]
                if points_colour == 'gradient' and len(batch) > 1:
                    r, g, b = batch_colour[:3]
                    light = (r + (1 - r) * 0.7, g + (1 - g) * 0.7, b + (1 - b) * 0.7)
                    points_cmap = mpl.colors.LinearSegmentedColormap.from_list('batch_grad', [light, batch_colour])
                    p_colours = [points_cmap(i / (len(batch) - 1)) for i in range(len(batch))]
                elif points_colour == 'batch':
                    p_colours = [batch_colour] * len(batch)
                else:
                    p_colours = [points_colour] * len(batch)
                for pi, p in enumerate(batch):
                    p_x, p_y = __get_view_xy(v, p)
                    if view_crop_box is not None:
                        p_x -= view_crop_box[0, 0]
                        p_y -= view_crop_box[0, 1]
                    col_ax.scatter(p_x, p_y, alpha=points_alpha, c=[p_colours[pi]], marker=points_marker, s=points_size, zorder=5)
                    if show_point_names and batch_names is not None:
                        col_ax.annotate(batch_names[pi], (p_x, p_y),
                            color=p_colours[pi], fontsize=8,
                            textcoords='offset points', xytext=(5, 5), zorder=5)
                    elif show_point_idxs:
                        col_ax.annotate(str(pi), (p_x, p_y),
                            color=p_colours[pi], fontsize=8,
                            textcoords='offset points', xytext=(5, 5), zorder=5)

        # Crosshairs.
        if crosshairs_vox is not None:
            ch_x, ch_y = __get_view_xy(v, crosshairs_vox)
            if view_crop_box is not None:
                ch_x -= view_crop_box[0, 0]
                ch_y -= view_crop_box[0, 1]
            col_ax.axvline(color=crosshairs_colour, linestyle='dashed', linewidth=0.5, x=ch_x)
            col_ax.axhline(color=crosshairs_colour, linestyle='dashed', linewidth=0.5, y=ch_y)

            if show_crosshairs_coords:
                # Convert point back to world coords for label if necesssary.
                if not use_image_coords and affine is not None:
                    crosshairs_world = to_world_coords(crosshairs_vox, affine)
                    ch_x_world, ch_y_world = __get_view_xy(v, crosshairs_world)
                    label = f'({ch_x_world:.1f}, {ch_y_world:.1f})'
                else:
                    label = f'({ch_x}, {ch_y})'
                col_ax.text(ch_x + 10, ch_y - 10, label, color=crosshairs_colour, fontsize=8)

        # Inside the view loop, after crosshairs block:
        if planes is not None:
            # plane_palette = sns.color_palette('colorblind', len(planes))
            xlim, ylim = col_ax.get_xlim(), col_ax.get_ylim()
            for pi, pl in enumerate(planes):
                nx, ny, d, _, _ = __get_plane_line(v, pl, view_idx)
                if view_crop_box is not None:
                    d -= nx * view_crop_box[0, 0] + ny * view_crop_box[0, 1]
                if abs(ny) > 1e-9:
                    xs = np.array(xlim)
                    ys = (d - nx * xs) / ny
                else:
                    ys = np.array(ylim)
                    xs = np.full(2, d / nx)
                # col_ax.plot(xs, ys, color=plane_palette[pi % len(plane_palette)], linestyle='solid', linewidth=1, zorder=8)
                col_ax.plot(xs, ys, color='yellow', linestyle='dashed', linewidth=1, zorder=8)
            col_ax.set_xlim(xlim); col_ax.set_ylim(ylim)

        # Get tick positions in image coords.
        if show_axis_ticks:
            size_x, size_y = image.shape
            x_tick_spacing = np.unique(np.diff(col_ax.get_xticks()))[0]
            x_ticks = np.arange(0, size_x, x_tick_spacing)
            y_tick_spacing = np.unique(np.diff(col_ax.get_yticks()))[0]
            y_ticks = np.arange(0, size_y, y_tick_spacing)
            col_ax.set_xticks(x_ticks)
            col_ax.set_yticks(y_ticks)
        else:
            col_ax.set_xticks([])
            col_ax.set_yticks([])

        # Labels.
        if affine is not None:
            s = affine_spacing(affine)
            sx, sy = __get_view_xy(v, s)
            if not use_image_coords:
                col_ax.set_xlabel(f'mm [@ {sx:.3f} mm]')
                col_ax.set_ylabel(f'mm [@ {sy:.3f} mm]')
            else:
                col_ax.set_xlabel(f'voxel [@ {sx:.3f} mm]')
                col_ax.set_ylabel(f'voxel [@ {sy:.3f} mm]')
        else:
            col_ax.set_xlabel('voxel')
            col_ax.set_ylabel('voxel')

        # Reference grid - lines from families of planes parallel to the view axis are skipped,
        # as they'd coincide with the whole slice rather than a line.
        if grid_planes is not None:
            xlim, ylim = col_ax.get_xlim(), col_ax.get_ylim()
            for pl in grid_planes:
                nx, ny, d, _, _ = __get_plane_line(v, pl, view_idx)
                if abs(nx) < 1e-9 and abs(ny) < 1e-9:
                    continue
                if view_crop_box is not None:
                    d -= nx * view_crop_box[0, 0] + ny * view_crop_box[0, 1]
                if abs(ny) > 1e-9:
                    xs = np.array(xlim)
                    ys = (d - nx * xs) / ny
                else:
                    ys = np.array(ylim)
                    xs = np.full(2, d / nx)
                col_ax.plot(xs, ys, alpha=grid_alpha, color='yellow', linestyle='dashed', linewidth=0.5, zorder=4)
            col_ax.set_xlim(xlim); col_ax.set_ylim(ylim)

        # Grid origin.
        if grid_origin_vox is not None:
            go_x, go_y = __get_view_xy(v, grid_origin_vox)
            if view_crop_box is not None:
                go_x -= view_crop_box[0, 0]
                go_y -= view_crop_box[0, 1]
            col_ax.scatter(go_x, go_y, color='red', marker='o', s=points_size, zorder=6)

        # Tick labels.
        if show_axis_ticks and show_axis_tick_labels:
            # Apply crop. Only the labels get the offset applied,
            # positions in image coords don't change.
            if view_crop_box is not None:
                x_ticks = x_ticks + view_crop_box[0, 0]
                y_ticks = y_ticks + view_crop_box[0, 1]

            # Convert tick labels to world coords. Build full voxel points (holding the
            # depth axis at 'view_idx' and the other in-plane axis at 0) so rotated
            # affines are handled correctly.
            if not use_image_coords and affine is not None:
                x_points = np.zeros((len(x_ticks), 3), dtype=np.float32)
                x_points[:, v] = view_idx
                x_points[:, x_axis] = x_ticks
                x_ticks = to_world_coords(x_points, affine)[:, x_axis]

                y_points = np.zeros((len(y_ticks), 3), dtype=np.float32)
                y_points[:, v] = view_idx
                y_points[:, y_axis] = y_ticks
                y_ticks = to_world_coords(y_points, affine)[:, y_axis]
            col_ax.set_xticklabels([f'{t:.1f}' for t in x_ticks])
            col_ax.set_yticklabels([f'{t:.1f}' for t in y_ticks])
        elif show_axis_ticks:
            col_ax.set_xticklabels([])
            col_ax.set_yticklabels([])

        # Hide spines.
        for p in ['right', 'top', 'bottom', 'left']:
            col_ax.spines[p].set_visible(False)

        # Title.
        if show_title:
            view_title = f'{VIEWS[v]}, slice {view_idx}'
            if affine is not None:
                point = np.zeros(3, dtype=np.float32)
                point[v] = view_idx
                world_pos = to_world_coords(point, affine)[v]
                view_title += f' ({world_pos:.1f}mm)'
            col_ax.set_title(view_title, fontsize=title_fontsize)

    # Overall title above all views.
    if title is not None:
        axs_grid[0, 0].figure.suptitle(title, fontsize=title_fontsize)

    if show:
        plt.tight_layout()
        plt.show()

    if return_axis:
        return list(axs_grid[0]) if len(indices) == 1 else axs_grid

def __resolve_boxes(
    box: Box | BatchBox | RegionID | List[Box | RegionID] | None,
    size: Size,
    affine: AffineMatrix | None = None,
    labels: LabelImage | BatchLabelImage | None = None,
    label_names: List[RegionID] | None = None,
    points: Point | Points | BatchPoints | None = None,
    point_names: List[LandmarkID] | List[List[LandmarkID]] | None = None,
    ) -> BatchVoxelBox | None:
    if box is None:
        return None

    # Normalise to a list of items, each either a region ID (str) or an
    # explicit box array - supports mixing both within a single list.
    if isinstance(box, str):
        items = [box]
    elif isinstance(box, (list, tuple)):
        items = [i if isinstance(i, str) else to_numpy(i) for i in box]
        # A single box given as nested lists/tensors, e.g. [[x0, y0], [x1, y1]].
        if all(not isinstance(i, str) and i.ndim == 1 for i in items):
            items = [np.stack(items)]
    else:
        box = to_numpy(box)
        items = list(box) if box.ndim == 3 else [box]

    label_names_list = arg_to_list(label_names, str) if label_names is not None else None

    boxes = []
    for item in items:
        if isinstance(item, str):
            if labels is None:
                raise ValueError("If box is a region ID, labels must be provided.")
            if label_names_list is None:
                raise ValueError("Label names must be provided for string region IDs.")
            if item not in label_names_list:
                raise ValueError(f"Region name '{item}' not found in label_names: {label_names_list}.")
            idx = label_names_list.index(item)
            fov = foreground_fov(labels[idx])
            if fov is None:
                continue
            boxes.append(fov)
        else:
            b = item.copy() if isinstance(item, np.ndarray) else np.array(item)
            if affine is not None:
                b = to_image_coords(b, affine)
                b = np.clip(b, 0, np.array(size) - 1)
            boxes.append(b)

    if not boxes:
        return None
    return np.stack(boxes)

def __resolve_crop(
    crop: Box | Point | str | None,
    crop_margin: int,
    size: Size,
    affine: AffineMatrix | None = None,
    labels: BatchLabelImage | None = None,
    label_names: List[RegionID] | None = None,
    points: List[np.ndarray] | None = None,
    point_names: List[List[str]] | None = None,
    ) -> PixelBox | VoxelBox | None:
    if crop is None:
        return None

    size = to_numpy(size)
    dim = len(size)

    if affine is not None:
        spacing = affine_spacing(affine)
        # Use absolute spacing - a negative value (e.g. for a flipped anatomical
        # axis) would otherwise invert the margin direction and shrink the box.
        margin_vox = np.full(dim, crop_margin, dtype=np.float32) / np.abs(spacing)
    else:
        margin_vox = np.full(dim, crop_margin, dtype=np.float32)

    apply_margin = True

    if isinstance(crop, str):
        source, value = crop.split(':', 1)

        if source in ('l', 'label', 'labels'):
            if labels is None:
                raise ValueError(f"crop='{crop}' but no labels were provided.")
            if value.lstrip('-').isdigit():
                label_idx = int(value)
            else:
                if label_names is None:
                    raise ValueError(f"crop='{crop}' uses a label name but no 'label_names' were provided.")
                label_names_list = arg_to_list(label_names, str)
                if value not in label_names_list:
                    raise ValueError(f"Label name '{value}' not found in label_names: {label_names_list}.")
                label_idx = label_names_list.index(value)
            fov_box = foreground_fov(labels[label_idx])
            if fov_box is None:
                return None
            box_vox = fov_box.astype(np.float32)

        elif source in ('p', 'point', 'points'):
            if points is None:
                raise ValueError(f"crop='{crop}' but no points were provided.")
            value_parts = value.split(':')
            if len(value_parts) == 1:
                batch_idx, point_ref = 0, value_parts[0]
            else:
                batch_idx, point_ref = int(value_parts[0]), value_parts[1]
            batch = points[batch_idx]
            if point_ref.lstrip('-').isdigit():
                point_vox = batch[int(point_ref)]
            else:
                batch_names = point_names[batch_idx] if point_names is not None else None
                if batch_names is None:
                    raise ValueError(f"crop='{crop}' uses a point name but no 'point_names' were provided.")
                if point_ref not in batch_names:
                    raise ValueError(f"Point name '{point_ref}' not found in point_names: {batch_names}.")
                point_vox = batch[batch_names.index(point_ref)]
            box_vox = np.stack([point_vox, point_vox])

        else:
            raise ValueError(f"Unknown crop prefix '{source}'. Expected 'l'/'label'/'labels' or 'p'/'point'/'points'.")

    elif isinstance(crop, np.ndarray) and crop.ndim == 2:
        # Box3D - crop directly, no margin applied.
        if affine is not None:
            box_vox = to_image_coords(crop, affine, truncate=False)
            # A flipped anatomical axis (negative affine spacing) can swap the
            # min/max corners per-axis after conversion - sort to restore order.
            box_vox = np.sort(box_vox, axis=0)
        else:
            box_vox = crop
        apply_margin = False

    else:
        # Point3D - create a box of crop_margin around the point.
        point = to_numpy(crop)
        if affine is not None:
            point_vox = to_image_coords(point, affine, truncate=False)
        else:
            point_vox = point
        box_vox = np.stack([point_vox, point_vox])

    if apply_margin:
        box_vox[0] -= margin_vox
        box_vox[1] += margin_vox

    # Clip to data bounds and convert to int.
    box_vox = np.stack([
        np.clip(np.floor(box_vox[0]).astype(np.int32), 0, size - 1),
        np.clip(np.ceil(box_vox[1]).astype(np.int32), 0, size - 1),
    ])
    return box_vox

def __resolve_crosshairs(
    crosshairs: Point3D | str | None,
    size: Size,
    affine: AffineMatrix | None = None,
    centre_method: Literal['com', 'fov'] = 'com',
    data: Image | None = None,
    labels: BatchLabelImage | None = None,
    label_names: List[RegionID] | None = None,
    points: List[np.ndarray] | None = None,
    point_names: List[List[LandmarkID]] | None = None,
    ) -> Voxel | None:
    if crosshairs is None:
        return None
    return __resolve_point(crosshairs, size, affine=affine, centre_method=centre_method, data=data, label_names=label_names, labels=labels, point_names=point_names, points=points)

def __resolve_grid_planes(
    grid_affine: AffineMatrix,
    size: Size,
    affine: AffineMatrix | None = None,
    ) -> np.ndarray:
    dim = len(size)

    # Grid origin/spacing/directions, as defined by 'grid_affine' - directions may be
    # rotated relative to the image axes.
    origin = affine_origin(grid_affine)
    spacing = affine_spacing(grid_affine)
    directions = grid_affine[:dim, :dim] / spacing

    # Get image FOV corners in world coords, so the grid can be extended to cover them.
    corners_vox = np.array(list(itertools.product(*[(0, s - 1) for s in size])), dtype=np.float32)
    corners_world = to_world_coords(corners_vox, affine) if affine is not None else corners_vox

    # Build parallel planes along each grid axis, spanning the image FOV.
    planes = []
    for i in range(dim):
        direction = directions[:, i]
        offsets = (corners_world - origin) @ direction
        n_min = int(np.floor(offsets.min() / spacing[i]))
        n_max = int(np.ceil(offsets.max() / spacing[i]))
        for n in range(n_min, n_max + 1):
            point = origin + n * spacing[i] * direction
            planes.append(np.stack([point, direction]))

    return __resolve_planes(planes, affine=affine)

def __resolve_labels(
    labels: LabelImage | BatchLabelImage | List[LabelImage] | None,
    dim: int,
    ) -> BatchLabelImage | None:
    if labels is None:
        return None
    # Stack a list of individual labels (e.g. one per region) into batch form.
    if isinstance(labels, list):
        labels = np.stack([to_numpy(l) for l in labels])
    # Normalise to batch form (B, ...).
    if labels.ndim == dim:
        labels = labels[np.newaxis]
    if labels.dtype != bool:
        if labels.min() < 0 or labels.max() > 1:
            logger.warning(f"Labels values are outside the range [0, 1]. Got min={labels.min():.3f}, max={labels.max():.3f}. Performing minmax norm.")
            labels_min, labels_max = labels.min(), labels.max()
            if labels_max > labels_min:
                labels = (labels - labels_min) / (labels_max - labels_min)
    return labels

def __resolve_orientation(
    orientation: Orientation,
    data: Image,
    affine: AffineMatrix | None = None,
    dose: Image | None = None,
    labels: LabelImage | None = None,
    ) -> Tuple[Image, AffineMatrix | None, Image | None, LabelImage | None]:
    dim = len(orientation)
    assert_orientation(orientation, dim)
    if dim == 2:
        target = orientation if _PAIR_PRIORITY[orientation[0]] <= _PAIR_PRIORITY[orientation[1]] else orientation[1] + orientation[0]
    else:
        target = 'LPS'
    if orientation == target:
        return data, affine, dose, labels
    # Reorient data. If no affine was given, 'change_image_orientation' uses
    # an identity affine; discard the result so 'affine is None' semantics
    # (voxel-space plotting) are preserved downstream.
    data, new_aff = change_image_orientation(data, orientation, target, affine=affine)
    if affine is None:
        new_aff = None
    if dose is not None:
        dose, _ = change_image_orientation(dose, orientation, target)
    if labels is not None:
        labels = np.stack([change_image_orientation(labels[i], orientation, target)[0] for i in range(len(labels))])
    return data, new_aff, dose, labels

def __resolve_planes(planes, affine=None):
    if planes is None:
        return None
    planes = np.array(planes)
    if planes.ndim == 2:
        planes = planes[None]

    if affine is not None:
        dim = affine.shape[0] - 1
        A = affine[:dim, :dim]
        A_inv = np.linalg.inv(A)
        o = affine[:dim, -1]
        for i, (p, n) in enumerate(planes):
            p_vox = A_inv @ (p - o)
            n_vox = A.T @ n          # <-- was A_inv.T @ n
            n_vox = n_vox / np.linalg.norm(n_vox)
            planes[i] = np.stack([p_vox, n_vox])

    return planes

def __resolve_point(
    idx: int | float | str | Point | None,
    size: Size,
    affine: AffineMatrix | None = None,
    centre_method: Literal['com', 'fov'] = 'com',
    data: Image | None = None,
    labels: BatchLabelImage | None = None,
    label_names: List[RegionID] | None = None,
    points: List[np.ndarray] | None = None,
    point_names: List[List[str]] | None = None,
    ) -> Pixel | Voxel:
    if idx is None:
        idx = 'f:0.5'
    size = to_numpy(size)

    # Point.
    if isinstance(idx, (tuple, list, np.ndarray)) and not isinstance(idx, bool):
        idx = np.asarray(idx, dtype=float).flatten()
        if len(idx) != len(size):
            raise ValueError(f"Expected a {len(size)}-element point but got {len(idx)} elements.")
        if affine is not None:
            idx = to_image_coords(idx, affine).astype(float)
        return np.clip(np.round(idx), 0, size - 1).astype(int)

    if not isinstance(idx, str):
        raise ValueError(f"Invalid idx: {idx}. Expected Point3D, str, or None.")

    source, value = idx.split(':', 1) if ':' in idx else (idx, '')

    # Proportion of field-of-view - applied equally to all axes.
    if source == 'f':
        p = float(value)
        return np.clip(np.round(p * (size - 1)), 0, size - 1).astype(int)

    # Label channels - by index (e.g. "labels:0") or name (e.g. "labels:Brainstem").
    if source in ('l', 'label', 'labels'):
        if labels is None:
            raise ValueError(f"idx='{idx}' but no labels were provided.")
        if value.lstrip('-').isdigit():
            label_idx = int(value)
        else:
            if label_names is None:
                raise ValueError(f"idx='{idx}' uses a label name but no 'label_names' were provided.")
            label_names_list = arg_to_list(label_names, str)
            if value not in label_names_list:
                raise ValueError(f"Label name '{value}' not found in label_names: {label_names_list}.")
            label_idx = label_names_list.index(value)
        if centre_method == 'com':
            point = centre_of_mass(labels[label_idx], affine=affine)
        elif centre_method == 'fov':
            point = foreground_fov_centre(labels[label_idx], affine=affine)
        else:
            raise ValueError(f"Unknown centre_method '{centre_method}'. Expected 'com' or 'fov'.")

        # centre_of_mass/foreground_fov_centre return world coords.
        if affine is not None:
            point = to_image_coords(point, affine)

    # Centre of mass of the data.
    elif source == 'com':
        if data is None:
            raise ValueError(f"idx='{idx}' but no data was provided.")
        point = centre_of_mass(data, affine=affine, dim=data.ndim)
        if point is None:
            raise ValueError(f"idx='{idx}' but the data has no centre of mass (sum is zero).")
        # centre_of_mass returns world coords.
        if affine is not None:
            point = to_image_coords(point, affine)

    # Points.
    elif source in ('p', 'point', 'points'):
        if points is None:
            raise ValueError(f"idx='{idx}' but no points were provided.")
        value_parts = value.split(':')
        if len(value_parts) == 1:
            batch_idx, point_ref = 0, value_parts[0]
        else:
            batch_idx, point_ref = int(value_parts[0]), value_parts[1]
        batch = points[batch_idx]
        if point_ref.lstrip('-').isdigit():
            point = batch[int(point_ref)]
        else:
            batch_names = point_names[batch_idx] if point_names is not None else None
            if batch_names is None:
                raise ValueError(f"idx='{idx}' uses a point name but no 'point_names' were provided.")
            if point_ref not in batch_names:
                raise ValueError(f"Point name '{point_ref}' not found in point_names: {batch_names}.")
            point = batch[batch_names.index(point_ref)]
        # points are already in voxel coords (converted in __resolve_points), no further conversion needed.

    else:
        raise ValueError(f"Unknown idx prefix '{source}'. Expected 'f', 'com', 'labels', or 'points'.")

    # Truncate to image bounds.
    point = np.clip(point, 0, size - 1)

    return point

def __resolve_points(
    points: Point | Points | BatchPoints | List[Points] | Landmark | Landmarks | None,
    affine: AffineMatrix | None = None,
    point_names: LandmarkID | List[LandmarkID] | None = None,
    # Returns a list of points (instead of a batchpoints) because this allows
    # different batch sizes.
    ) -> Tuple[List[Points] | None, List[List[LandmarkID]] | None]:
    if points is None:
        return None, None

    # Handle Landmark/Landmarks (pd.DataFrame/pd.Series).
    if isinstance(points, (pd.DataFrame, pd.Series)):
        if point_names is None:
            point_names = points['landmark-id'].astype(str).tolist()
        points = landmarks_to_points(points)

    # Normalise to List[Points].
    if isinstance(points, list):
        # List[Points] — convert each batch element, normalise (dim,) → (1, dim).
        points = [to_numpy(p) for p in points]
        points = [p[np.newaxis] if p.ndim == 1 else p for p in points]
    else:
        if not isinstance(points, np.ndarray):
            points = to_numpy(points)
        # Normalise to (B, N, dim): single point (dim,) → (1, 1, dim), unbatched (N, dim) → (1, N, dim).
        if points.ndim == 1:
            points = [points[np.newaxis]]
        elif points.ndim == 2:
            points = [points]
        else:
            points = [p for p in points]

    # Resolve point names — applied uniformly across all batches.
    n_points = points[0].shape[0] if points else 0
    if point_names is None:
        per_point_names = [str(i) for i in range(n_points)]
    else:
        per_point_names = arg_to_list(point_names, str)
        assert len(per_point_names) == n_points, f"Expected point_names of length {n_points} but got {len(per_point_names)}."

    # Convert from world to image coords.
    if affine is not None:
        points = [to_image_coords(p, affine, truncate=False) for p in points]

    # Skip empty batches.
    batches = []
    batch_names_list = []
    for b in points:
        if b.shape[0] == 0:
            continue
        batches.append(b)
        batch_names_list.append(list(per_point_names))

    if not batches:
        logger.warning("Points array is empty. No points will be plotted.")
        return None, None

    return batches, batch_names_list

def __resolve_window(
    window: Window | None,
    affine: AffineMatrix | None = None,
    data: Image | None = None,
    labels: BatchLabelImage | None = None,
    label_names: List[RegionID] | None = None,
    label_margin: float = 50,
    vmin: float | None = None,
    vmax: float | None = None,
    ) -> tuple[float | None, float | None]:
    if window is not None:
        assert vmin is None, "vmin must be None if window is specified."
        assert vmax is None, "vmax must be None if window is specified."
    if window is None:
        return vmin, vmax
    # A box (2 x dim) - window to the min/max intensity within it.
    if not isinstance(window, str) and np.ndim(window[0]) > 0:
        if data is None:
            raise ValueError("window is a box but no data was provided.")
        region = crop(data, to_numpy(window), affine=affine, dim=data.ndim)
        if region.size == 0:
            raise ValueError(f"window box '{to_numpy(window).tolist()}' doesn't overlap with the data.")
        return float(region.min()), float(region.max())
    if isinstance(window, str):
        if window in WINDOW_PRESETS:
            width, level = WINDOW_PRESETS[window]
        elif window.startswith('p:'):   # E.g. "p:99".
            percentile = float(window[2:])
            p = (100 - percentile) / 2
            if data is None:
                raise ValueError(f"window='{window}' but no data was provided.")
            low_p = np.percentile(data, p)
            high_p = np.percentile(data, 100 - p)
            width = high_p - low_p
            level = (low_p + high_p) / 2
        else:
            source, value = window.split(':', 1)
            if source in ('l', 'label', 'labels'):
                if labels is None:
                    raise ValueError(f"window='{window}' but no labels were provided.")
                if value.lstrip('-').isdigit():
                    label_idx = int(value)
                else:
                    if label_names is None:
                        raise ValueError(f"window='{window}' uses a label name but no 'label_names' were provided.")
                    label_names_list = arg_to_list(label_names, str)
                    if value not in label_names_list:
                        raise ValueError(f"Label name '{value}' not found in label_names: {label_names_list}.")
                    label_idx = label_names_list.index(value)
                label = labels[label_idx]
                fov = foreground_fov(label, affine=affine)
                fov[0] -= label_margin
                fov[1] += label_margin
                fov_data = crop(data, fov)
                width = fov_data.max() - fov_data.min()
                level = (fov_data.max() + fov_data.min()) / 2
            else:
                raise ValueError(f"Unknown window preset '{window}'. Expected one of {list(WINDOW_PRESETS.keys())}, or 'labels:<idx>'.")
    else:
        width, level = window
    vmin = level - width / 2
    vmax = level + width / 2
    return vmin, vmax
