from __future__ import annotations

import os
import shutil
import tempfile
from typing import Callable, Dict, List, Literal

from ...typing import DatasetID, FilePath, PatientID, RegionID, SeriesID, StudyID
from ...utils.args import arg_to_list
from ...utils.logging import logger
from ...utils.totalseg import create_totalseg_predictions as create_file_predictions
from ..dataset import NiftiDataset


def create_totalseg_predictions(
    dataset: DatasetID,
    ct_series_ids: SeriesID | List[SeriesID] | Literal['all'] = 'series_0',
    overwrite: bool = True,
    patient_ids: PatientID | List[PatientID] | Literal['all'] = 'all',
    regions_series_ids: SeriesID | List[SeriesID] | None = None,
    rename_regions: Dict[RegionID, RegionID] | Callable[[str, RegionID], RegionID] | None = None,
    save_as_labels: bool = False,
    save_as_predictions: bool = True,
    study_ids: StudyID | List[StudyID] | Literal['all'] = 'all',
    task_regions: Dict[str, RegionID | List[RegionID] | Literal['all']] | None = None,
    ) -> List[FilePath]:
    """Create masks for selected CTs as dataset predictions, labels, or both."""
    if not save_as_labels and not save_as_predictions:
        raise ValueError('Enable save_as_labels, save_as_predictions, or both.')
    ct_ids = arg_to_list(ct_series_ids, str)
    region_ids = None if regions_series_ids is None else arg_to_list(regions_series_ids, str)
    if not isinstance(ct_ids, list) or not ct_ids or not all(isinstance(i, str) and i for i in ct_ids):
        raise ValueError('ct_series_ids must be a non-empty string or list of strings.')
    if 'all' in ct_ids and ct_ids != ['all']:
        raise ValueError("'all' must be specified on its own for ct_series_ids.")
    if region_ids is not None and (
        not isinstance(region_ids, list) or not region_ids
        or not all(isinstance(i, str) and i and i not in ('.', '..') and '/' not in i and '\\' not in i for i in region_ids)
    ):
        raise ValueError('regions_series_ids must contain non-empty series names.')
    if region_ids is not None and ct_ids != ['all'] and len(ct_ids) != len(region_ids):
        raise ValueError('regions_series_ids must match the number of ct_series_ids.')

    dataset_obj = NiftiDataset(dataset)
    written = []
    for patient_id in dataset_obj.list_patients(patient_ids=patient_ids):
        patient = dataset_obj.patient(patient_id)
        for study_id in patient.list_studies(study_ids=study_ids):
            study = patient.study(study_id)
            if ct_ids == ['all']:
                selected = study.list_series('ct')
                target_ids = selected if region_ids is None else region_ids
                if len(selected) != len(target_ids):
                    raise ValueError(f"regions_series_ids must match CT series in {patient_id}/{study_id}.")
                pairs = list(zip(selected, target_ids))
            else:
                pairs = []
                for index, selector in enumerate(ct_ids):
                    selected = study.list_series('ct', series_id=selector)
                    if not selected:
                        logger.warning(f"No CT series matching '{selector}' in {patient_id}/{study_id}.")
                    if region_ids is not None and len(selected) > 1:
                        raise ValueError(f"CT selector '{selector}' matches multiple series with an explicit regions series.")
                    pairs.extend((series_id, series_id if region_ids is None else region_ids[index]) for series_id in selected)
            if len({target for _, target in pairs}) != len(pairs):
                raise ValueError(f"Multiple CT series map to the same output series in {patient_id}/{study_id}.")

            for ct_id, regions_id in pairs:
                image = study.series(ct_id, 'ct')
                output_dirs = []
                if save_as_predictions:
                    output_dirs.append(os.path.join(dataset_obj.path, 'data', 'predictions', 'segmentation', patient_id, study_id, regions_id, 'totalseg'))
                if save_as_labels:
                    output_dirs.append(os.path.join(dataset_obj.path, 'data', 'patients', patient_id, study_id, 'regions', regions_id))
                with tempfile.TemporaryDirectory() as temp_dir:
                    masks = create_file_predictions(
                        image.filepath, output_dir=temp_dir, rename_regions=rename_regions,
                        task_regions=task_regions,
                    )
                    copies = [(mask, os.path.join(directory, os.path.basename(mask))) for directory in output_dirs for mask in masks]
                    if not overwrite:
                        existing = [destination for _, destination in copies if os.path.exists(destination)]
                        if existing:
                            raise FileExistsError(f"Output masks already exist: {existing}. Use overwrite=True.")
                    for directory in output_dirs:
                        os.makedirs(directory, exist_ok=True)
                    for source, destination in copies:
                        shutil.copyfile(source, destination)
                        written.append(destination)
    return written
