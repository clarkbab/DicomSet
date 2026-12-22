import numpy as np
import os
import pandas as pd
import re
from tqdm import tqdm
from typing import Callable, List, Literal

from .. import config
from ..dataset import CT_FROM_REGEXP, Dataset
from ..mixins import IndexWithErrorsMixin
from ..struct_map import StructMap
from ..typing import DatasetID, GroupID, PatientID, RegionID
from ..utils.args import alias_kwargs, arg_to_list, regions_to_list, resolve_id
from ..utils.io import load_csv, load_yaml
from ..utils.logging import logger
from ..utils.python import alias_method, ensure_loaded
from .index import DICOM_ERROR_INDEX_COLS, DICOM_INDEX_COLS, build_index as build_index_base, has_index
from .patient import DicomPatient

class DicomDataset(Dataset, IndexWithErrorsMixin):
    def __init__(
        self,
        id: DatasetID,
        ) -> None:
        self.__dirpath = os.path.join(config.datasets, 'dicom', str(id))
        if not os.path.exists(self.__dirpath):
            raise ValueError(f"No dicom dataset '{id}' found at path: {self.__dirpath}")
        ct_from = None
        for f in os.listdir(self.__dirpath):
            match = re.match(CT_FROM_REGEXP, f)
            if match:
                ct_from = match.group(1)
        ct_from = DicomDataset(ct_from) if ct_from is not None else None
        super().__init__(id, ct_from=ct_from)

    def build_index(
        self,
        **kwargs,
        ) -> None:
        build_index_base(self.__id, **kwargs)

    @alias_kwargs(
        ('a', 'any'),
    )
    def has_patient(
        self,
        ids: PatientID | List[PatientID],
        any: bool = False,
        **kwargs,
        ) -> bool:
        real_ids = self.list_patients(patient_ids=ids, **kwargs)
        req_ids = arg_to_list(ids, str)
        n_overlap = len(np.intersect1d(real_ids, req_ids))
        return n_overlap > 0 if any else n_overlap == len(req_ids)

    @alias_kwargs(
        ('g', 'group_ids'),
        ('p', 'patient_ids'),
        (('r', 'region', 'regions', 'region_id'), 'region_ids'),
        (('group', 'groups', 'group_id'), 'group_ids'),
        (('pat', 'pat_id', 'patient', 'patients', 'patient_id'), 'patient_ids'),
        ('sp', 'show_progress'),
        ('s', 'sort'),
        ('um', 'use_mapping'),
        ('urr', 'use_regions_report'),
    )
    @ensure_loaded(
        ('__index', 'load_index'),
        ('__groups', 'load_groups'),
    )
    def list_patients(
        self,
        group_ids: GroupID | List[GroupID] | Literal['all'] = 'all',
        patient_ids: PatientID | List[PatientID] | Literal['all'] = 'all', 
        region_ids: RegionID | List[RegionID] | Literal['all'] = 'all',
        show_progress: bool = False,
        sort: Callable[DicomPatient, int] | None = None,    # Not yet implemented.
        use_mapping: bool = True,
        use_regions_report: bool = True,
        ) -> List[PatientID]:
        # Load the region report for fast region filtering.
        if region_ids != 'all' and use_regions_report:
            # Can't use 'load_patient_regions_report' due to circularity.
            filename = 'regions.csv' if use_mapping else 'unmapped-regions.csv'
            filepath = os.path.join(self.__dirpath, 'reports', filename)
            if os.path.exists(filepath):
                region_ids = regions_to_list(region_ids, literals={ 'all': self.list_regions }, struct_map=self.__struct_map)
                df = pd.read_csv(filepath)
                df = df[df['region'].isin(region_ids)]
                ids = list(sorted(df['patient-id'].unique()))
            else:
                logger.warning(f"No patient regions report for dataset '{self}'. Would speed up queries filtered by 'region'.")
        else:
            # Load patient IDs from index.
            ids = list(sorted(self.__index['patient-id'].unique()))

            # Filter by region ID.
            if region_ids != 'all':
                def filter_fn(p: PatientID) -> bool:
                    pat_regions = self.patient(p).list_regions(region_ids=region_ids, use_mapping=use_mapping)
                    return True if len(pat_regions) > 0 else False
                ids = list(filter(filter_fn, tqdm(ids, disable=not show_progress)))

        # Filter by patient ID.
        if patient_ids != 'all':
            patient_ids = arg_to_list(patient_ids, str)
            all_ids = ids
            selected_ids = []
            for pid in patient_ids:
                resolved = resolve_id(pid, all_ids, allow_range=True)
                if isinstance(resolved, list):
                    selected_ids.extend(resolved)
                elif resolved in all_ids:
                    selected_ids.append(resolved)
            ids = [id for id in all_ids if id in selected_ids]

        # Filter by group ID.
        if group_ids != 'all':
            if self.__groups is None:
                raise ValueError(f"File 'groups.csv' not found for dicom dataset '{self.__id}'.")
            all_groups = self.list_groups()
            group_ids = arg_to_list(group_ids, str, literals={ 'all': all_groups })
            for g in group_ids:
                if g not in all_groups:
                    raise ValueError(f"Group '{g}' not found.")

            def filter_fn(p: PatientID) -> bool:
                pat_groups = self.__groups[self.__groups['patient-id'] == p]
                if len(pat_groups) == 0:
                    return False
                elif len(pat_groups) > 1:
                    raise ValueError(f"Patient '{p}' is a member of more than one group.")
                pat_group = pat_groups.iloc[0]['group-id']
                if pat_group in group_ids:
                    return True
                else:
                    return False
            ids = list(filter(filter_fn, ids))

        return ids

    @alias_kwargs(
        (('g', 'group', 'groups', 'group_id'), 'group_ids'),
        (('p', 'pat', 'pat_id', 'patient', 'patients', 'patient_id'), 'patient_ids'),
        ('um', 'use_mapping'),
        ('urr', 'use_regions_report'),
    )
    def list_regions(
        self,
        group_ids: GroupID | List[GroupID] | Literal['all'] = 'all',
        patient_ids: PatientID | List[PatientID] | Literal['all'] = 'all',
        use_mapping: bool = True,
        use_regions_report: bool = True,
        ) -> List[RegionID]:
        # Load all patients.
        patient_ids = self.list_patients(group_ids=group_ids, patient_ids=patient_ids)

        if use_regions_report:
            # Can't use 'load_patient_regions_report' due to circularity.
            filename = 'regions.csv' if use_mapping else 'unmapped-regions.csv'
            filepath = os.path.join(self.__dirpath, 'reports', filename)
            if os.path.exists(filepath):
                df = pd.read_csv(filepath)
                df = df[df['patient-id'].isin(patient_ids)]
                ids = list(sorted(df['region'].unique()))
                return ids
            else:
                logger.warning(f"No regions report for dataset '{self}'. Would speed up 'list_regions' query.")

        # Get patient regions.
        # Trawl the depths for region IDs.
        ids = []
        for p in tqdm(patient_ids):
            pat = self.patient(p)
            study_ids = pat.list_studies()
            for s in study_ids:
                study = pat.study(s)
                series_ids = study.list_rtstruct_series()
                for s in series_ids:
                    series = study.rtstruct_series(s)
                    ids += series.list_regions(use_mapping=use_mapping)
        ids = list(np.unique(ids))

        return ids

    def load_groups(self) -> None:
        # Load groups.
        filepath = os.path.join(self.__dirpath, 'groups.csv')
        self.__groups = load_csv(filepath) if os.path.exists(filepath) else None

    def load_index(self) -> None:
        # Trigger index build if necessary.
        if not has_index(self.__id):
            build_index_base(self.__id) 

        # Load index.
        filepath = os.path.join(self.__dirpath, 'index.csv')
        try:
            self.__index = load_csv(filepath, eval_cols='dicom-tags', map_types=DICOM_INDEX_COLS)
        except pd.errors.EmptyDataError as e:
            logger.info(f"Index empty for dataset '{self}'. Error: {e}")
            self.__index = pd.DataFrame(columns=DICOM_INDEX_COLS.keys())

        # Load error index.
        try:
            filepath = os.path.join(self.__dirpath, 'index-errors.csv')
            self.__index_errors = load_csv(filepath, eval_cols='dicom-tags', map_types=DICOM_ERROR_INDEX_COLS)
        except pd.errors.EmptyDataError as e:
            logger.info(f"Error index empty for dataset '{self}'.")
            self.__index_errors = pd.DataFrame(columns=DICOM_ERROR_INDEX_COLS.keys())

        # Load index policy.
        filepath = os.path.join(self.__dirpath, 'index-policy.yaml')
        self.__index_policy = load_yaml(filepath)

    @alias_method('load_structmap')
    def load_struct_map(self) -> None:
        self.__struct_map = StructMap.load(self.__dirpath)

    @alias_kwargs(
        (('g', 'group', 'groups', 'group_id'), 'group_ids'),
    )
    @ensure_loaded(
        ('__index', 'load_index'),
        ('__struct_map', 'load_struct_map'),
    )
    def patient(
        self,
        id: PatientID | int,
        group_ids: GroupID | List[GroupID] | Literal['all'] = 'all',
        **kwargs,
        ) -> DicomPatient:
        id = resolve_id(id, lambda: self.list_patients(group_ids=group_ids), allow_range=False)
        if not self.has_patient(id):
            raise ValueError(f"Patient '{id}' not found in dataset '{self}'.")
        index = self.__index[self.__index['patient-id'] == str(id)]
        index_errors = self.__index_errors[self.__index_errors['patient-id'] == str(id)]
        ct_from = self.__ct_from.patient(id) if self.__ct_from is not None and self.__ct_from.has_patient(id) else None
        return DicomPatient(self, id, index, self.__index_policy, index_errors, config=self.__config, ct_from=ct_from, struct_map=self.__struct_map, **kwargs)

    def __str__(self) -> str:
        return super().__str__(self.__class__.__name__)

    @property
    @alias_method('structmap')
    @ensure_loaded('__struct_map', 'load_struct_map')
    def struct_map(self) -> StructMap | None:
        return self.__struct_map
