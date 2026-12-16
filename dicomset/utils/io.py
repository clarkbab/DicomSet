from __future__ import annotations
from dicomset.utils._aliases import alias_kwargs

import ast
import json
import numpy as np
import os
import pandas as pd
from typing import Any, Dict, List, Literal, Tuple, TYPE_CHECKING
import yaml
if TYPE_CHECKING:
    import SimpleITK as sitk

from ..typing import AffineMatrix3D, DirPath, FilePath, Image3D, Orientation3D
from .args import arg_to_list, resolve_filepath
from .geometry import change_image_orientation, create_affine
from .transforms import from_sitk_image, to_sitk_image

def assert_writeable(filepath: FilePath | List[FilePath]) -> None:
    filepaths = arg_to_list(filepath, str)
    for f in filepaths:
        f = resolve_filepath(f)
        if os.path.exists(f):
            try:
                open(f, 'a')
            except (OSError, IOError):
                raise PermissionError(f"File '{f}' is open or read-only, cannot overwrite.")

def is_dir(
    path: DirPath | FilePath,
    ) -> bool:
    return not is_file(path)

def is_file(
    path: DirPath | FilePath,
    ) -> bool:
    path = resolve_filepath(path)
    _, ext = os.path.splitext(path)
    return bool(ext)

@alias_kwargs(
    ('dc', 'date_cols'),
    ('ec', 'eval_cols'),
    ('eo', 'exists_only'),
    ('f', 'filters'),
    ('mc', 'map_cols'),
    ('mt', 'map_types'),
)
def load_csv(
    filepath: FilePath | List[FilePath],
    date_cols: str | List[str] | None = None,
    exists_only: bool = False,
    filters: Dict[str, Any] = {},
    map_cols: Dict[str, str] = {},
    map_types: Dict[str, Any] = {},
    eval_cols: str | List[str] | None = None,
    **kwargs,
    ) -> pd.DataFrame | bool:
    filepaths = arg_to_list(filepath, str)
    filepaths = [resolve_filepath(f) for f in filepaths]
    missing_filepaths = [f for f in filepaths if not os.path.exists(f)]
    if exists_only:
        return len(missing_filepaths) == 0
    elif len(missing_filepaths) > 0:
        raise ValueError(f"CSV(s) not found: {missing_filepaths}.")

    # Load CSVs.
    map_types['patient-id'] = str
    map_types['study-id'] = str
    map_types['series-id'] = str
    eval_cols = arg_to_list(eval_cols, str)
    date_cols = arg_to_list(date_cols, str)
    dfs = []
    for f in filepaths:
        df = pd.read_csv(f, dtype=map_types, **kwargs)

        # Filter out nan rows - was messing with "ast.literal_eval".
        df = df.dropna(axis=0, how='all')

        # Map column names.
        df = df.rename(columns=map_cols)

        # Evaluate columns as literals.
        if eval_cols is not None:
            for c in eval_cols:
                if c in df.columns:
                    df[c] = df[c].apply(lambda s: ast.literal_eval(s))

        if date_cols is not None:
            for c in date_cols:
                if c in df.columns:
                    parsed = pd.to_datetime(df[c], errors='coerce')
                    df[c] = parsed.dt.to_pydatetime()
                    df[c] = df[c].where(parsed.notna(), None)

        dfs.append(df)

    # Concatenate CSVs loaded from multiple filepaths.
    df = pd.concat(dfs, axis=0, ignore_index=True)

    # Apply filters.
    for k, v in filters.items():
        df = df[df[k] == v]

    return df

def load_json(filepath: FilePath) -> Any:
    filepath = resolve_filepath(filepath)
    with open(filepath, 'r') as f:
        return json.load(f)

@alias_kwargs(
    ('o', 'orientation'),
)
def load_mha(
    filepath: FilePath,
    orientation: Orientation3D = 'LPS',
    ) -> Tuple[Image3D, AffineMatrix3D]:
    # Slow import so postponing until method call.
    import SimpleITK as sitk
    filepath = resolve_filepath(filepath)
    assert filepath.endswith('.mha'), f"Filepath must end with .mha, got: {filepath}"
    img = sitk.ReadImage(filepath)
    data, affine = from_sitk_image(img)
    if orientation != 'LPS':
        data, affine = change_image_orientation(data, affine, 'LPS', orientation)
    return data, affine

def load_nifti(
    filepath: FilePath,
    ) -> Tuple[Image3D, AffineMatrix3D]:
    # Slow import so postponing until method call.
    import nibabel as nib
    filepath = resolve_filepath(filepath)
    assert filepath.endswith('.nii') or filepath.endswith('.nii.gz'), f"Filepath must end with .nii or .nii.gz, got: {filepath}"
    img = nib.load(filepath)
    data = img.get_fdata()
    affine = img.affine
    return data, affine

def load_nrrd(
    filepath: FilePath,
    ) -> Tuple[Image3D, AffineMatrix3D]:
    # Slow import so postponing until method call.
    import nrrd
    filepath = resolve_filepath(filepath)
    data, header = nrrd.read(filepath)
    affine = create_affine(dim=3)
    affine[:3, :3] = header['space directions']
    affine[:3, 3] = header['space origin']
    affine[3, 3] = 1.0
    return data, affine

@alias_kwargs(
    ('k', 'keys'),
)
def load_numpy(
    filepath: FilePath,
    keys: str | List[str] | Literal['all'] = 'all',
    ) -> np.ndarray | List[np.ndarray]:
    filepath = resolve_filepath(filepath)
    assert filepath.endswith('.npy') or filepath.endswith('.npz'), f"Filepath must end with .npy or .npz, got: {filepath}"
    data = np.load(filepath)
    if filepath.endswith('.npz'):
        keys = arg_to_list(keys, str, literals={ 'all': list(data.keys()) })
        items = []
        for k in keys:
            try:
                items.append(data[k])
            except KeyError as e:
                raise KeyError(f"Key '{k}' not found in .npz file. Available keys are: {list(data.keys())}. Filepath: '{filepath}'.")
        data = items[0] if len(items) == 1 else items
    else:
        data = data
    return data

def load_transform(
    filepath: FilePath,
    ) -> None:
    # Slow import so postponing until method call.
    import SimpleITK as sitk
    filepath = resolve_filepath(filepath)
    if not os.path.exists(filepath):
        raise ValueError(f"No transform found at: {filepath}")
    return sitk.ReadTransform(filepath)

def load_yaml(filepath: FilePath) -> Any:
    filepath = resolve_filepath(filepath)
    with open(filepath, 'r') as f:
        return yaml.safe_load(f)

def make_serialisable(
    data: Any,
    ) -> Any:
    if isinstance(data, dict):
        return {k: make_serialisable(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [make_serialisable(v) for v in data]
    elif isinstance(data, tuple):
        return tuple(make_serialisable(v) for v in data)
    elif isinstance(data, np.ndarray):
        return data.tolist()
    elif isinstance(data, (np.integer, np.floating, np.bool_)):
        return data.item()
    else:
        return data

@alias_kwargs(
    ('i', 'index'),
    ('o', 'overwrite'),
)
def save_csv(
    data: pd.DataFrame,
    filepath: FilePath,
    index: bool = False,
    overwrite: bool = True,
    ) -> None:
    filepath = resolve_filepath(filepath)
    if os.path.exists(filepath) and not overwrite:
        raise ValueError(f"File '{filepath}' already exists, use overwrite=True.")
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    data.to_csv(filepath, index=index)

@alias_kwargs(
    ('o', 'overwrite'),
)
def save_json(
    data: Any,
    filepath: FilePath,
    overwrite: bool = True,
    ) -> None:
    filepath = resolve_filepath(filepath)
    if os.path.exists(filepath) and not overwrite:
        raise ValueError(f"File '{filepath}' already exists, use overwrite=True.")
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    data = make_serialisable(data)
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=4)

def save_mha(
    data: Image3D,
    affine: AffineMatrix3D,
    filepath: FilePath,
    orientation: Orientation3D = 'LPS',
    overwrite: bool = True,
    ) -> None:
    # Slow import so postponing until method call.
    import SimpleITK as sitk
    filepath = resolve_filepath(filepath)
    assert filepath.endswith('.mha'), f"Filepath must end with .mha, got: {filepath}"
    if os.path.exists(filepath) and not overwrite:
        raise ValueError(f"File '{filepath}' already exists, use overwrite=True.")
    if orientation != 'LPS':
        data, affine = change_image_orientation(data, 'LPS', orientation, affine=affine, negative_spacing=False)
    img = to_sitk_image(data, affine=affine)
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    sitk.WriteImage(img, filepath)

@alias_kwargs(
    ('o', 'overwrite'),
)
def save_nifti(
    data: Image3D,
    affine: AffineMatrix3D,
    filepath: FilePath,
    overwrite: bool = True,
    ) -> None:
    # Slow import so postponing until method call.
    import nibabel as nib
    filepath = resolve_filepath(filepath)
    assert filepath.endswith('.nii.gz') or filepath.endswith('.nii'), f"Filepath must end with .nii or .nii.gz, got: {filepath}"
    if os.path.exists(filepath) and not overwrite:
        raise ValueError(f"File '{filepath}' already exists, use overwrite=True.")
    if data.dtype == bool:
        data = data.astype(np.uint32)
    img = nib.nifti1.Nifti1Image(data, affine)
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    nib.save(img, filepath)

@alias_kwargs(
    ('k', 'keys'),
    ('o', 'overwrite'),
)
def save_numpy(
    data: np.ndarray | List[np.ndarray],
    filepath: FilePath,
    keys: str | List[str] = 'data',
    overwrite: bool = True,
    ) -> None:
    filepath = resolve_filepath(filepath)
    assert filepath.endswith('.npy') or filepath.endswith('.npz'), f"Filepath must end with .npy or .npz, got: {filepath}"
    if os.path.exists(filepath) and not overwrite:
        raise ValueError(f"File '{filepath}' already exists, use overwrite=True.")
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    if filepath.endswith('.npz'):
        keys = arg_to_list(keys, str)
        if isinstance(data, dict):
            np.savez_compressed(filepath, **data)
        else:
            items = data if isinstance(data, list) else [data]
            np.savez_compressed(filepath, **{k: v for k, v in zip(keys, items)})
    else:
        np.save(filepath, data)

@alias_kwargs(
    ('o', 'overwrite'),
)
def save_transform(
    transform: sitk.Transform,
    filepath: FilePath,
    overwrite: bool = True,
    ) -> None:
    # Slow import so postponing until method call.
    import SimpleITK as sitk
    filepath = resolve_filepath(filepath)
    if os.path.exists(filepath) and not overwrite:
        raise ValueError(f"File '{filepath}' already exists, use overwrite=True.")
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    sitk.WriteTransform(transform, filepath)

@alias_kwargs(
    ('o', 'overwrite'),
)
def save_yaml(
    data: Any,
    filepath: FilePath,
    overwrite: bool = True,
    ) -> None:
    filepath = resolve_filepath(filepath)
    if os.path.exists(filepath) and not overwrite:
        raise ValueError(f"File '{filepath}' already exists, use overwrite=True.")
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    data = make_serialisable(data)
    with open(filepath, 'w') as f:
        yaml.dump(data, f)
