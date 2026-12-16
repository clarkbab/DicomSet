from dicomset.utils._aliases import alias_kwargs
import os
import shutil

from ... import config
from ...typing import DatasetID
from ..dataset import DicomDataset

@alias_kwargs(
    ('r', 'recreate'),
)
def create_dataset(
    dataset_id: DatasetID,
    recreate: bool = False,
    ) -> DicomDataset:
    ds_path = os.path.join(config.datasets, 'dicom', dataset_id)
    if os.path.exists(ds_path):
        if recreate:
            shutil.rmtree(ds_path)
    os.makedirs(ds_path, exist_ok=True)
    return DicomDataset(dataset_id)
