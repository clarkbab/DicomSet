import os
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm
from typing import List, Literal
from uuid import uuid1

from ...typing import DatasetID, PatientID, RegionID, View
from ...utils.args import alias_kwargs, regions_to_list
from ...utils.geometry import centre_of_mass, diameter, volume
from ...utils.io import load_csv, save_csv
from ...utils.logging import logger
from ...utils.pandas import append_row
from ...utils.plotting import plot_volume, resolve_views
from ..dataset import NiftiDataset

def create_regions_report(
    dataset: DatasetID,
    ) -> pd.DataFrame:
    # List patients.
    set = NiftiDataset(dataset)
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
            series_ids = study.list_regions_series()
            for ss in series_ids:
                # Load data.
                series = study.regions_series(ss)
                regions, regions_data = series.data()
                if len(regions) == 0:
                    continue
                if regions_data is None:
                    raise ValueError(f"No region data found for series '{ss}' in study '{s}' for patient '{p}'.")
                if len(regions) == 1:
                    regions_data = regions_data[None, ...]
                affine = series.affine

                for r, rd in zip(regions, regions_data):
                    # Handle empty labels.
                    if rd.sum() == 0:
                        continue

                    # Calculate metrics.
                    metrics = [
                        'centroid',     # Same as the centre of mass for uniform-density objects (e.g. regions).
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

    # Save report.
    f = os.path.join(set.path, 'reports', 'regions.csv')
    save_csv(df, f)

def create_ct_report(
    dataset: DatasetID,
    ) -> None:
    # List patients.
    set = NiftiDataset(dataset)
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

@alias_kwargs(
    (('cr', 'centre_region'), 'centre_region_id'),
    (('p', 'patient', 'patients', 'patient_id'), 'patient_ids'),
    (('r', 'region', 'regions', 'region_id'), 'region_ids'),
    ('rn', 'report_name'),
    ('v', 'views'),
    (('centre_regions', 'centre_region_ids'), 'centre_region_id'),
    (('pat', 'pat_id'), 'patient_ids'),
)
def create_ct_images_report(
    dataset: DatasetID,
    centre_region_id: RegionID | None = None,
    patient_ids: PatientID | List[PatientID] = 'all',
    region_ids: RegionID | list[RegionID] = 'all',
    report_name: str = 'ct-images',
    views: View | List[View] | Literal['all'] = 'all',
    **kwargs,
    ) -> None:
    from fpdf import FPDF

    views = resolve_views(views)
    idx_override = kwargs.pop('i', kwargs.pop('idx', None))

    set = NiftiDataset(dataset)
    region_ids = regions_to_list(region_ids, literals={ 'all': set.list_regions }, struct_map=set.struct_map)

    report = FPDF()
    report.set_font('Arial', 'B', 16)
    n_plots = 0

    patient_ids = set.list_patients(patient_ids=patient_ids)
    for p in tqdm(patient_ids):
        pat = set.patient(p)
        for s in pat.list_studies():
            study = pat.study(s)

            for ss in study.list_ct_series():
                ct_series = study.ct_series(ss)
                region_names = []
                regions_data = None
                if study.has_series(ss, 'regions'):
                    regions_series = study.series(ss, 'regions')
                    req_region_ids = list(region_ids)
                    if centre_region_id is not None and centre_region_id not in req_region_ids:
                        req_region_ids.append(centre_region_id)
                    region_names, regions_data = regions_series.data(region_ids=req_region_ids)
                    if regions_data is not None and getattr(regions_data, 'ndim', 0) == 3:
                        regions_data = regions_data[None, ...]

                if centre_region_id is not None and centre_region_id not in region_names:
                    logger.warning(f"Centre region '{centre_region_id}' not found for patient '{p}', study '{s}', series '{ss}'; plotting CT without centring on a region.")

                plot_indices = [
                    i for i, name in enumerate(region_names)
                    if name in region_ids or name == centre_region_id
                ]
                plot_names = [region_names[i] for i in plot_indices]
                plot_data = regions_data[plot_indices] if regions_data is not None and plot_indices else None
                centre_idx = f'labels:{centre_region_id}' if centre_region_id in region_names else None
                plot_idx = idx_override if idx_override is not None else centre_idx
                n_indices = len(plot_idx) if isinstance(plot_idx, list) else 1
                expand_views = kwargs.get('expand_views', 'rows')
                if n_indices == 1:
                    subplot_shape = (1, len(views))
                elif expand_views == 'rows':
                    subplot_shape = (len(views), n_indices)
                else:
                    subplot_shape = (n_indices, len(views))

                filepath = os.path.join(set.path, 'reports', f'{uuid1().hex}.png')
                os.makedirs(os.path.dirname(filepath), exist_ok=True)
                fig, axs = plt.subplots(*subplot_shape, figsize=(16, 6), squeeze=False)
                try:
                    plot_volume(
                        ct_series,
                        ax=axs,
                        labels=plot_data,
                        label_names=plot_names if plot_names else None,
                        idx=plot_idx,
                        show_title=False,
                        views=views,
                        **kwargs,
                    )
                    fig.savefig(filepath, bbox_inches='tight')
                    with Image.open(filepath) as image:
                        width, height = image.size
                    image_w = min(200, 75 * width / height)
                    image_h = image_w * height / width
                    row = n_plots % 3
                    if row == 0:
                        report.add_page()
                    y = 10 + row * 90
                    report.set_xy(10, y)
                    report.cell(0, 6, f"Patient: {p}, Study: {s}, Series: {ss}", ln=1)
                    report.image(filepath, (210 - image_w) / 2, y + 8 + (75 - image_h) / 2, w=image_w, h=image_h)
                    n_plots += 1
                finally:
                    plt.close(fig)
                    if os.path.exists(filepath):
                        os.remove(filepath)

    if report.page_no() == 0:
        logger.warning(f"No CT images found for dataset '{dataset}'; report was not saved.")
        return
    filepath = os.path.join(set.path, 'reports', f'{report_name}.pdf')
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    report.output(filepath)

def load_ct_report(
    dataset: DatasetID,
    ) -> pd.DataFrame:
    set = NiftiDataset(dataset)
    f = os.path.join(set.path, 'reports', 'ct.csv')
    if not os.path.exists(f):
        raise ValueError(f"CT report not found for dataset '{dataset}'. Expected at: {f}")
    return load_csv(f)

def load_regions_report(
    dataset: DatasetID,
    ) -> pd.DataFrame:
    set = NiftiDataset(dataset)
    f = os.path.join(set.path, 'reports', 'regions.csv')
    if not os.path.exists(f):
        raise ValueError(f"Regions report not found for dataset '{dataset}'. Expected at: {f}")
    return load_csv(f)
