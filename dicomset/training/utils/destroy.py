from dicomset.utils._aliases import alias_kwargs
import os
import shutil

from ... import config
from ...typing import DatasetID
from ...utils.python import with_makeitso

@alias_kwargs(
    ('m', 'makeitso'),
)
def destroy(
    dataset_id: DatasetID,
    makeitso: bool = True,
    ) -> None:
    ds_path = os.path.join(config.datasets, 'training', dataset_id)
    if os.path.exists(ds_path):
        with_makeitso(makeitso, lambda: shutil.rmtree(ds_path), f"Destroying training dataset '{dataset_id}' at {ds_path}.")
