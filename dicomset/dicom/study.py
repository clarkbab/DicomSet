from __future__ import annotations

from datetime import datetime as dt
import numpy as np
import pandas as pd
from typing import Any, Callable, Dict, List, Literal, TYPE_CHECKING

from ..dataset import Dataset
from ..mixins import IndexWithErrorsMixin
from ..patient import Patient
from ..struct_map import StructMap
from ..study import Study
from ..typing import DicomModality, SeriesID, StudyID
from ..utils.args import alias_kwargs, arg_to_list, resolve_id
from ..utils.dicom import DICOM_DATE_FORMAT, DICOM_TIME_FORMAT
from ..utils.logging import logger
from .series import DICOM_RTSTRUCT_REF_CT_KEY
from .series import DicomCtSeries, DicomMrSeries, DicomRtDoseSeries, DicomRtPlanSeries, DicomRtStructSeries
if TYPE_CHECKING:
    from .series import DicomSeries

class DicomStudy(IndexWithErrorsMixin, Study):
    def __init__(
        self,
        dataset: Dataset,
        patient: Patient,
        id: StudyID,
        index: pd.DataFrame,
        index_policy: Dict[str, Any],
        index_errors: pd.DataFrame,
        config: Dict[str, Any] | None = None,
        ct_from: DicomStudy | None = None,
        struct_map: StructMap | None = None,
        ) -> None:
        super().__init__(dataset, patient, id, config=config, ct_from=ct_from, struct_map=struct_map)
        self.__ct_from = ct_from
        self.__index = index
        self.__index_errors = index_errors
        self.__index_policy = index_policy

    @property
    def date(self) -> str:
        date_str = self.__index['study-date'].iloc[0]
        time_str = self.__index['study-time'].iloc[0]
        return f'{date_str}:{time_str}'

    @property
    def datetime(self) -> dt:
        parsed_dt = dt.strptime(self.date, f'{DICOM_DATE_FORMAT}:{DICOM_TIME_FORMAT}')
        return parsed_dt

    @alias_kwargs(
        ('sw', 'show_warning'),
    )
    def default_series(
        self,
        modality: DicomModality,
        show_warning: bool = True,
        ) -> DicomSeries | None:
        serieses = self.list_series(modality)
        if show_warning and len(serieses) > 1:
            logger.warning(f"More than one '{modality}' series found for '{self}', defaulting to latest.")
        return self.series(serieses[-1], modality) if len(serieses) > 0 else None

    @alias_kwargs(
        ('a', 'any'),
    )
    def has_series(
        self,
        series_id: SeriesID | List[SeriesID],
        modality: DicomModality,
        any: bool = False,
        **kwargs,
        ) -> bool:
        real_ids = self.list_series(modality, series_id=series_id, **kwargs)
        req_ids = arg_to_list(series_id, SeriesID)
        n_overlap = len(np.intersect1d(real_ids, req_ids))
        return n_overlap > 0 if any else n_overlap == len(req_ids)

    @alias_kwargs(
        ('sd', 'show_date'),
        ('sf', 'show_filepath'),
        (('s', 'series', 'series_ids'), 'series_id'),
    )
    def list_series(
        self,
        modality: DicomModality,
        series_id: SeriesID | List[SeriesID] | Literal['all'] = 'all', 
        show_date: bool = False,
        show_filepath: bool = False,
        sort: Callable[[DicomSeries], int] | None = None,   # Not implemented.
        ) -> List[SeriesID]:
        if modality not in DicomModality.__args__:
            raise ValueError(f"Unrecognised modality '{modality}'. Should be one of {DicomModality.__args__}.")
        index = self.__ct_from.index().copy() if modality == 'ct' and self.__ct_from is not None else self.__index.copy()
        index = index[index['modality'] == modality]
        index = index.sort_values(['series-date', 'series-time'], ascending=[True, True])
        ids = list(index['series-id'].unique())

        # Filter by series ID.
        if series_id != 'all':
            all_ids = ids
            selected_ids = []
            for sid in arg_to_list(series_id, str):
                resolved = resolve_id(sid, all_ids, allow_range=True)
                if isinstance(resolved, list):
                    selected_ids.extend(resolved)
                elif resolved in all_ids:
                    selected_ids.append(resolved)
            ids = [id for id in all_ids if id in selected_ids]

        # Add extra info if requested.
        def append_info(s: SeriesID) -> str:
            series = self.series(s, modality)
            if show_date:
                s = f'{s} ({series.date})'
            if show_filepath:
                s = f'{s} ({series.filepath})'
            return s

        if show_date or show_filepath:
            ids = [append_info(i) for i in ids]

        return ids

    @alias_kwargs(
        ('m', 'modality'),
    )
    def series(
        self,
        id: SeriesID | int,
        modality: DicomModality | None = None,
        **kwargs: Dict,
        ) -> DicomSeries:
        if modality is None:
            modality = self.series_modality(id)
        elif modality not in DicomModality.__args__:
            raise ValueError(f"Unrecognised modality '{modality}'. Should be one of {DicomModality.__args__}.")
        else:
            id = resolve_id(id, lambda: self.list_series(modality), allow_range=False)

        if not self.has_series(id, modality):
            raise ValueError(f"{modality.upper()} series '{id}' not found for study '{self}'.")

        # Get series-specific data.
        index = self.__index[(self.__index['modality'] == modality) & (self.__index['series-id'] == id)].copy()
        if modality in ['rtdose', 'rtplan', 'rtstruct']:
            index = index.iloc[0]
        index_policy = self.__index_policy[modality]

        if modality == 'ct':
            if self.__ct_from is not None:
                return self.__ct_from.series(id, modality, **kwargs)
            else:
                return DicomCtSeries(self.__dataset, self.__patient, self, id, index, index_policy, **kwargs)
        elif modality == 'mr':
            return DicomMrSeries(self.__dataset, self.__patient, self, id, index, index_policy, **kwargs)
        elif modality == 'rtdose':
            return DicomRtDoseSeries(self.__dataset, self.__patient, self, id, index, index_policy, **kwargs)
        elif modality == 'rtplan':
            return DicomRtPlanSeries(self.__dataset, self.__patient, self, id, index, index_policy, **kwargs)
        elif modality == 'rtstruct':
            ref_study = self.__ct_from if self.__ct_from is not None else self

            # Load ref CT series - required for the frame of reference.
            ref_ct_id = index['dicom-tags'][DICOM_RTSTRUCT_REF_CT_KEY]
            if not index_policy['no-ref-ct']['allow']:
                # Require use of the referenced CT.
                ref_ct = ref_study.series(ref_ct_id, 'ct')
            else:
                # Preference the referenced ct, but allow the first ct in the study otherwise.
                if ref_study.has_series(ref_ct_id, 'ct'):
                    ref_ct = ref_study.series(ref_ct_id, 'ct')
                else:
                    ref_ct = ref_study.default_series('ct')

            return DicomRtStructSeries(self.__dataset, self.__patient, self, id, ref_ct, index, index_policy, config=self.__config, struct_map=self.__struct_map, **kwargs)

    def series_modality(
        self,
        id: SeriesID,
        ) -> DicomModality:
        # Get modality from index.
        index = self.__index.copy()
        index = index[index['series-id'] == id]
        if len(index) == 0:
            raise ValueError(f"Series '{id}' not found in study '{self}'.")
        modality = index.iloc[0]['modality']
        return modality

    def __str__(self) -> str:
        return super().__str__(self.__class__.__name__)

# Add 'has_{mod}' properties.
mods = ['ct', 'mr', 'rtdose', 'rtplan', 'rtstruct']
for m in mods:
    setattr(DicomStudy, f'has_{m}', property(lambda self, m=m: self.default_series(m, show_warning=False) is not None))

# Add 'list_{mod}_series' methods.
mods = ['ct', 'mr', 'rtdose', 'rtplan', 'rtstruct']
for m in mods:
    setattr(DicomStudy, f'list_{m}_series', lambda self, m=m, **kwargs: self.list_series(m, **kwargs))

# Add '{mod}_series' methods.
mods = ['ct', 'mr', 'rtdose', 'rtplan', 'rtstruct']
for m in mods:
    setattr(DicomStudy, f'{m}_series', lambda self, series, m=m, **kwargs: self.series(series, m, **kwargs))

# Add 'default_{mod}' properties.
mods = ['ct', 'mr', 'rtdose', 'rtplan', 'rtstruct']
for m in mods:
    setattr(DicomStudy, f'default_{m}', property(lambda self, m=m: self.default_series(m)))

# Add image property shortcuts from 'default_series(mod)' methods.
mods = ['ct', 'mr', 'rtdose']
props = ['affine', 'data', 'fov', 'origin', 'size', 'spacing']
for m in mods:
    n = 'dose' if m == 'rtdose' else m
    for p in props:
        setattr(DicomStudy, f'{n}_{p}', property(lambda self, m=m, n=n, p=p: getattr(self.default_series(m), p) if self.default_series(m) is not None else None))

# Add landmark/region method shortcuts from 'default_rtstruct'.
mods = ['landmarks', 'regions']
for m in mods:
    setattr(DicomStudy, f'has_{m[:-1]}', lambda self, *args, m=m, **kwargs: getattr(self.default_rtstruct, f'has_{m[:-1]}')(*args, **kwargs) if self.default_rtstruct is not None else False)
    setattr(DicomStudy, f'list_{m}', lambda self, *args, m=m, **kwargs: getattr(self.default_rtstruct, f'list_{m}')(*args, **kwargs) if self.default_rtstruct is not None else [])
    setattr(DicomStudy, f'{m}_data', lambda self, *args, m=m, **kwargs: getattr(self.default_rtstruct, f'{m}_data')(*args, **kwargs) if self.default_rtstruct is not None else None)
