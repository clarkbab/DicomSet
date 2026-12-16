import os
from typing import Tuple

from .typing import DirPath, Orientation, SpatialDim
from .utils.assertions import assert_orientation

DEFAULT_DIM = 3
DEFAULT_ORIENTATION_2D = 'LS'
DEFAULT_ORIENTATION_3D = 'LPS'

datasets: DirPath
files: DirPath

def __getattr__(name: str) -> DirPath:
    if name in ('datasets', 'files'):
        if root is None:
            raise RuntimeError(
                "DicomSet root is not set. Set the DS_ROOT environment variable "
                "or call dicomset.config.set_root(path)."
            )
        return os.path.join(root, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

def get_dim() -> SpatialDim:
    return dim

def get_orientation(dim: SpatialDim) -> Orientation:
    if dim not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, got {dim}.")
    if dim == 2:
        return orientation_2d
    elif dim == 3:
        return orientation_3d

def init_root() -> DirPath | None:
    d = os.environ.get('DS_ROOT')
    if d is not None:
        if not os.path.exists(d):
            raise ValueError(f"Root directory '{d}' does not exist.")
        return d
    return d

def init_dim() -> SpatialDim:
    dim = os.environ.get('DS_DIM')
    if dim is not None:
        try:
            dim = int(dim)
        except ValueError:
            raise ValueError(f"DS_DIM environment variable must be an integer (2 or 3), got '{dim}'.")
        if dim not in (2, 3):
            raise ValueError(f"DS_DIM environment variable must be 2 or 3, got {dim}.")
        return dim
    return DEFAULT_DIM

def init_orientation() -> Tuple[Orientation, Orientation]:
    o2d = os.environ.get('DS_ORIENTATION_2D')
    if o2d is not None:
        assert_orientation(o2d, 2)
    else:
        o2d = DEFAULT_ORIENTATION_2D
    o3d = os.environ.get('DS_ORIENTATION_3D')
    if o3d is not None:
        assert_orientation(o3d, 3)
    else:
        o3d = DEFAULT_ORIENTATION_3D
    return o2d, o3d

def set_root(r: DirPath) -> None:
    if not os.path.exists(r):
        raise ValueError(f"Root directory '{r}' does not exist.")
    global root
    root = r
    datasets = os.path.join(root, 'datasets')
    files = os.path.join(root, 'files')
    os.makedirs(datasets, exist_ok=True)
    os.makedirs(files, exist_ok=True)

def set_dim(d: SpatialDim) -> None:
    if d not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, got {d}.")
    global dim
    dim = d

def set_orientation(
    o: Orientation,
    dim: SpatialDim,
    ) -> None:
    assert_orientation(o, dim)
    global orientation_2d, orientation_3d
    if dim == 2:
        orientation_2d = o
    elif dim == 3:
        orientation_3d = o

root = init_root()
if root is not None:
    os.makedirs(os.path.join(root, 'datasets'), exist_ok=True)
    os.makedirs(os.path.join(root, 'files'), exist_ok=True)
dim = init_dim()
orientation_2d, orientation_3d = init_orientation()
