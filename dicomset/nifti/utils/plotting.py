from dicomset.utils._aliases import alias_kwargs
from typing import Literal

from ...typing import DatasetID, PatientID, SeriesID
from ...utils.plotting import plot_volume
from ..dataset import NiftiDataset

@alias_kwargs(
    (('s', 'series', 'series_ids'), 'series_id'),
    ('sm', 'series_modality'),
)
def plot_patient(
    dataset: DatasetID,
    patient_id: PatientID,
    series_id: SeriesID = 'i:0',
    series_modality: Literal['ct', 'mr'] = 'ct',
    **kwargs,
    ) -> None:
    set = NiftiDataset(dataset)
    pat = set.patient(patient_id)
    study = pat.default_study
    if study is None:
        raise ValueError(f"No study found for patient '{patient_id}' in dataset '{dataset}'.")

    series = study.series(series_id, series_modality)
    plot_volume(series, **kwargs)
