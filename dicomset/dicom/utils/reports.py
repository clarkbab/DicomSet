import os
import pandas as pd
from tqdm import tqdm

from ...typing import DatasetID
from ...utils.geometry import centre_of_mass, diameter, volume
from ...utils.io import load_csv, save_csv
from ...utils.pandas import append_row
from ..dataset import DicomDataset

def create_regions_report(
    dataset: DatasetID,
    ) -> None:
    # List patients.
    set = DicomDataset(dataset)
    pat_ids = set.list_patients()

    # Create dataframe.
    cols = {
        'patient-id': str,
        'study-id': str,
        'series-id': str,
        'region': str,
        'metric': str,
        'value': float,
    }
    df = pd.DataFrame(columns=cols.keys())

    # Add rows.
    for p in tqdm(pat_ids):
        pat = set.patient(p)
        study_ids = pat.list_studies()
        for s in study_ids:
            study = pat.study(s)
            series_ids = study.list_rtstruct_series()
            for ss in series_ids:
                # Load data.
                series = study.rtstruct_series(ss)
                regions, regions_data = series.regions_data()
                if len(regions) == 0:
                    continue
                if regions_data is None:
                    raise ValueError(f"No region data found for series '{ss}' in study '{s}' for patient '{p}'.")
                if len(regions) == 1:
                    regions_data = regions_data[None, ...]
                affine = series.ref_ct.affine

                for r, rd in zip(regions, regions_data):
                    # Handle empty labels.
                    if rd.sum() == 0:
                        continue

                    # Calculate metrics.
                    metrics = [
                        'centroid',
                        'diameter-cm',
                        'diameter-mm',
                        'volume-cm3',
                        'volume-mm3',
                    ]
                    centroid = centre_of_mass(rd, affine=affine, dim=3)
                    diam_mm = diameter(rd, affine=affine, dim=3)
                    vol_mm3 = volume(rd, affine=affine, dim=3)
                    values = [
                        centroid,
                        diam_mm / 10,
                        diam_mm,
                        vol_mm3 / 1000,
                        vol_mm3,
                    ]

                    for m, v in zip(metrics, values):
                        data = {
                            'patient-id': p,
                            'study-id': s,
                            'series-id': ss,
                            'region': r,
                            'metric': m,
                            'value': v,
                        }
                        df = append_row(df, data)

    # Save separately from the DICOM region lookup cache at 'regions.csv'.
    f = os.path.join(set.path, 'reports', 'regions-metrics.csv')
    save_csv(df, f)

def load_regions_report(
    dataset: DatasetID,
    ) -> pd.DataFrame:
    set = DicomDataset(dataset)
    f = os.path.join(set.path, 'reports', 'regions-metrics.csv')
    if not os.path.exists(f):
        raise ValueError(f"Regions report not found for dataset '{dataset}'. Expected at: {f}")
    return load_csv(f)

def create_ct_report(
    dataset: DatasetID,
    ) -> None:
    # List patients.
    set = DicomDataset(dataset)
    pat_ids = set.list_patients()

    # Create dataframe.
    cols = {
        'patient-id': str,
        'study-id': str,
        'series-id': str,
        'axis': int,
        'size': int,
        'spacing': float,
        'fov': float,
    }
    df = pd.DataFrame(columns=cols.keys())

    # Add rows.
    for p in tqdm(pat_ids):
        pat = set.patient(p)
        study_ids = pat.list_studies()
        for s in study_ids:
            study = pat.study(s)
            series_ids = study.list_ct_series()
            for ss in series_ids:
                series = study.ct_series(ss)
                size = series.size
                spacing = series.spacing
                fov = [size[i] * spacing[i] for i in range(len(size))]

                for axis in range(len(size)):
                    data = {
                        'patient-id': p,
                        'study-id': s,
                        'series-id': ss,
                        'axis': axis,
                        'size': size[axis],
                        'spacing': spacing[axis],
                        'fov': fov[axis],
                    }
                    df = append_row(df, data)

    # Set column types as 'append' crushes them.
    df = df.astype(cols)

    # Save report.
    f = os.path.join(set.path, 'reports', 'ct.csv')
    save_csv(df, f)

def load_ct_report(
    dataset: DatasetID,
    ) -> pd.DataFrame:
    set = DicomDataset(dataset)
    f = os.path.join(set.path, 'reports', 'ct.csv')
    if not os.path.exists(f):
        raise ValueError(f"CT report not found for dataset '{dataset}'. Expected at: {f}")
    return load_csv(f)