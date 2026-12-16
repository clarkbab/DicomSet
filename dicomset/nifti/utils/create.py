from __future__ import annotations
from dicomset.utils._aliases import alias_kwargs

import os
import pandas as pd
import shutil
from typing import List, TYPE_CHECKING
if TYPE_CHECKING:
    import SimpleITK as sitk

from ... import config
from ...typing import AffineMatrix3D, BatchLabelImage3D, DatasetID, Image3D, LabelImage3D, Landmarks3D, ModelID, NiftiModality, PatientID, RegionID, SeriesID, StudyID
from ...utils.args import arg_to_list
from ...utils.io import load_csv, save_csv, save_nifti, save_transform
from ..dataset import NiftiDataset

def append_landmarks(
    dataset: DatasetID,
    patient_id: PatientID,
    study_id: StudyID,
    series_id: SeriesID,
    data: Landmarks3D,
    ) -> None:
    """Append landmarks, replacing all existing rows with matching IDs.

    Incoming landmark IDs must be unique, non-empty strings. Identical
    pre-existing duplicates are removed; conflicting existing duplicates must
    be replaced by incoming landmarks or resolved before saving.
    """
    set = NiftiDataset(dataset)
    filepath = os.path.join(set.path, 'data', 'patients', patient_id, study_id, 'landmarks', f'{series_id}.csv')
    if not os.path.exists(filepath):
        raise ValueError(f"Landmarks file does not exist for patient {patient_id}, study {study_id}, series {series_id}. Use create_landmarks to create a new file.")
    if 'landmark-id' not in data.columns:
        raise ValueError("Incoming landmarks must have a 'landmark-id' column.")
    if not data['landmark-id'].map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError("Incoming landmark IDs must be non-empty strings.")
    if data['landmark-id'].duplicated().any():
        raise ValueError("Incoming landmark IDs must be unique.")
    df = load_csv(filepath, map_cols={ '0': 0, '1': 1, '2': 2 }, map_types={'landmark-id': str})
    if 'landmark-id' not in df.columns:
        raise ValueError(f"Existing landmarks file '{filepath}' has no 'landmark-id' column.")
    df = df.loc[~df['landmark-id'].isin(data['landmark-id'])]
    df = df.drop_duplicates()
    conflicts = df.loc[df['landmark-id'].duplicated(keep=False), 'landmark-id'].unique()
    if len(conflicts):
        raise ValueError(f"Existing landmarks have conflicting duplicate IDs in '{filepath}': {conflicts.tolist()}")
    df = pd.concat([df, data], ignore_index=True)
    save_csv(df, filepath)

def create_ct(
    dataset: DatasetID,
    patient_id: PatientID,
    study_id: StudyID,
    series_id: SeriesID,
    data: Image3D,
    affine: AffineMatrix3D,
    ) -> None:
    set = NiftiDataset(dataset)
    filepath = os.path.join(set.path, 'data', 'patients', patient_id, study_id, 'ct', f'{series_id}.nii.gz')
    save_nifti(data, affine, filepath)

@alias_kwargs(
    ('r', 'recreate'),
)
def create_dataset(
    dataset_id: DatasetID,
    recreate: bool = False,
    ) -> NiftiDataset:
    ds_path = os.path.join(config.datasets, 'nifti', dataset_id)
    if os.path.exists(ds_path):
        if recreate:
            shutil.rmtree(ds_path)
    os.makedirs(ds_path, exist_ok=True)
    return NiftiDataset(dataset_id)

def create_index(
    dataset: DatasetID,
    index: pd.DataFrame,
    ) -> None:
    set = NiftiDataset(dataset)
    filepath = os.path.join(set.path, 'index.csv')
    save_csv(index, filepath)

def create_landmarks(
    dataset: DatasetID,
    patient_id: PatientID,
    study_id: StudyID,
    series_id: SeriesID,
    data: Landmarks3D,
    ) -> None:
    set = NiftiDataset(dataset)
    filepath = os.path.join(set.path, 'data', 'patients', patient_id, study_id, 'landmarks', f'{series_id}.csv')
    save_csv(data, filepath)

def create_region(
    dataset: DatasetID,
    patient_id: PatientID,
    study_id: StudyID,
    series_id: SeriesID,
    region_id: RegionID,
    data: LabelImage3D,
    affine: AffineMatrix3D,
    ) -> None:
    set = NiftiDataset(dataset)
    filepath = os.path.join(set.path, 'data', 'patients', patient_id, study_id, 'regions', series_id, f'{region_id}.nii.gz')
    save_nifti(data, affine, filepath)

@alias_kwargs(
    (('fss', 'fixed_series', 'fixed_series_ids'), 'fixed_series_id'),
    (('fs', 'fixed_study', 'fixed_studies', 'fixed_study_ids'), 'fixed_study_id'),
    (('mp', 'moving_pat', 'moving_pat_id', 'moving_patient', 'moving_patients', 'moving_patient_ids'), 'moving_patient_id'),
    (('mss', 'moving_series', 'moving_series_ids'), 'moving_series_id'),
    (('ms', 'moving_study', 'moving_studies', 'moving_study_ids'), 'moving_study_id'),
)
def create_registration_moved_image(
    dataset: DatasetID,
    fixed_patient_id: PatientID,
    model: ModelID,
    data: Image3D,
    affine: AffineMatrix3D,
    modality: NiftiModality,
    fixed_series_id: SeriesID = 'series_0',
    fixed_study_id: StudyID = 'study_1',
    moving_patient_id: PatientID | None = None,
    moving_series_id: SeriesID = 'series_0',
    moving_study_id: StudyID = 'study_0',
    ) -> None:
    set = NiftiDataset(dataset)
    moving_patient_id = fixed_patient_id if moving_patient_id is None else moving_patient_id
    filepath = os.path.join(set.path, 'data', 'predictions', 'registration', 'patients', fixed_patient_id, fixed_study_id, fixed_series_id, moving_patient_id, moving_study_id, moving_series_id, modality, f'{model}.nii.gz')
    save_nifti(data, affine, filepath)

@alias_kwargs(
    (('fss', 'fixed_series', 'fixed_series_ids'), 'fixed_series_id'),
    (('fs', 'fixed_study', 'fixed_studies', 'fixed_study_ids'), 'fixed_study_id'),
    (('mp', 'moving_pat', 'moving_pat_id', 'moving_patient', 'moving_patients', 'moving_patient_ids'), 'moving_patient_id'),
    (('mss', 'moving_series', 'moving_series_ids'), 'moving_series_id'),
    (('ms', 'moving_study', 'moving_studies', 'moving_study_ids'), 'moving_study_id'),
)
def create_registration_moved_landmarks(
    dataset: DatasetID,
    fixed_patient_id: PatientID,
    model: ModelID,
    data: Landmarks3D,
    fixed_series_id: SeriesID = 'series_0',
    fixed_study_id: StudyID = 'study_1',
    moving_patient_id: PatientID | None = None,
    moving_series_id: SeriesID = 'series_0',
    moving_study_id: StudyID = 'study_0',
    ) -> None:
    set = NiftiDataset(dataset)
    moving_patient_id = fixed_patient_id if moving_patient_id is None else moving_patient_id
    filepath = os.path.join(set.path, 'data', 'predictions', 'registration', 'patients', fixed_patient_id, fixed_study_id, fixed_series_id, moving_patient_id, moving_study_id, moving_series_id, 'landmarks', f'{model}.csv')
    save_csv(data, filepath)

@alias_kwargs(
    (('fss', 'fixed_series', 'fixed_series_ids'), 'fixed_series_id'),
    (('fs', 'fixed_study', 'fixed_studies', 'fixed_study_ids'), 'fixed_study_id'),
    (('mp', 'moving_pat', 'moving_pat_id', 'moving_patient', 'moving_patients', 'moving_patient_ids'), 'moving_patient_id'),
    (('mss', 'moving_series', 'moving_series_ids'), 'moving_series_id'),
    (('ms', 'moving_study', 'moving_studies', 'moving_study_ids'), 'moving_study_id'),
)
def create_registration_moved_regions(
    dataset: DatasetID,
    fixed_patient_id: PatientID,
    model: ModelID,
    data: LabelImage3D | BatchLabelImage3D,
    affine: AffineMatrix3D,
    region_ids: RegionID | List[RegionID], 
    fixed_series_id: SeriesID = 'series_0',
    fixed_study_id: StudyID = 'study_1',
    moving_patient_id: PatientID | None = None,
    moving_series_id: SeriesID = 'series_0',
    moving_study_id: StudyID = 'study_0',
    ) -> None:
    region_ids = arg_to_list(region_ids, str)
    if len(data.shape) == 3:
        data = data[None, ...]  # Add batch dimension if not present
    assert len(region_ids) == data.shape[0], "Number of region IDs must match the number of regions in the data."
    set = NiftiDataset(dataset)
    moving_patient_id = fixed_patient_id if moving_patient_id is None else moving_patient_id
    for r, d in zip(region_ids, data): 
        filepath = os.path.join(set.path, 'data', 'predictions', 'registration', 'patients', fixed_patient_id, fixed_study_id, fixed_series_id, moving_patient_id, moving_study_id, moving_series_id, 'regions', r, f'{model}.nii.gz')
        save_nifti(d, affine, filepath)

@alias_kwargs(
    (('fss', 'fixed_series', 'fixed_series_ids'), 'fixed_series_id'),
    (('fs', 'fixed_study', 'fixed_studies', 'fixed_study_ids'), 'fixed_study_id'),
    (('mp', 'moving_pat', 'moving_pat_id', 'moving_patient', 'moving_patients', 'moving_patient_ids'), 'moving_patient_id'),
    (('mss', 'moving_series', 'moving_series_ids'), 'moving_series_id'),
    (('ms', 'moving_study', 'moving_studies', 'moving_study_ids'), 'moving_study_id'),
)
def create_registration_transform(
    dataset: DatasetID,
    fixed_patient_id: PatientID,
    model: ModelID,
    transform: sitk.Transform,
    fixed_series_id: SeriesID = 'series_0',
    fixed_study_id: StudyID = 'study_1',
    moving_patient_id: PatientID | None = None,
    moving_series_id: SeriesID = 'series_0',
    moving_study_id: StudyID = 'study_0',
    ) -> None:
    set = NiftiDataset(dataset)
    moving_patient_id = fixed_patient_id if moving_patient_id is None else moving_patient_id
    filepath = os.path.join(set.path, 'data', 'predictions', 'registration', 'patients', fixed_patient_id, fixed_study_id, fixed_series_id, moving_patient_id, moving_study_id, moving_series_id, 'transform', f'{model}.hdf5')
    save_transform(transform, filepath)

def create_segmentation(
    dataset: DatasetID,
    patient_id: PatientID,
    study_id: StudyID,
    series_id: SeriesID,
    region_id: RegionID,
    data: LabelImage3D,
    affine: AffineMatrix3D,
    ) -> None:
    set = NiftiDataset(dataset)
    filepath = os.path.join(set.path, 'data', 'patients', patient_id, study_id, 'segmentation', series_id, f'{region_id}.nii.gz')
    save_nifti(data, affine, filepath)

def landmarks_exist(
    dataset: DatasetID,
    patient_id: PatientID,
    study_id: StudyID,
    series_id: SeriesID,
    ) -> bool:
    set = NiftiDataset(dataset)
    filepath = os.path.join(set.path, 'data', 'patients', patient_id, study_id, 'landmarks', f'{series_id}.csv')
    return os.path.exists(filepath)
