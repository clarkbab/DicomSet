from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

LAZY_IMPORTS = {
    'create': [
        'append_landmarks', 'create_ct', 'create_dataset', 'create_index', 'create_landmarks', 'create_region',
        'create_registration_moved_image', 'create_registration_moved_regions', 'create_registration_moved_landmarks',
        'create_registration_transform',
        'landmarks_exist',
    ],
    'load': [
        'dataset_exists', 'list_datasets', 'load_ct', 'load_dataset', 'load_index', 'load_region',
        'load_registered_image', 'load_registered_landmarks',
        'load_registered_regions', 'load_registration', 'load_registration_transform',
    ],
    'plotting': ['plot_patient'],
    'rename': ['rename_patients'],
    'totalseg': ['create_totalseg_predictions'],
    'reports': [
        'create_ct_report',
        'create_ct_images_report',
        'create_regions_report',
        'load_ct_report',
        'load_regions_report',
    ],
}

__all__ = [attr for attrs in LAZY_IMPORTS.values() for attr in attrs]

if TYPE_CHECKING:
    for module, attrs in LAZY_IMPORTS.items():
        for attr in attrs:
            exec(f"from .{module} import {attr}")

def __getattr__(name):
    for module, attrs in LAZY_IMPORTS.items():
        if name in attrs:
            return getattr(importlib.import_module(f"{__name__}.{module}"), name)
    raise AttributeError(f"Module {__name__} has no attribute {name}")
