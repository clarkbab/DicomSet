from __future__ import annotations

import numpy as np
import os
import pandas as pd
from typing import List, Literal, Tuple, TYPE_CHECKING

from ...dicom import DicomDataset
from ...struct_map import StructMap
from ...typing import AffineMatrix3D, BatchLabelImage3D, FilePath, RegionID, SeriesID
from ...utils.args import alias_kwargs, arg_to_list, regions_to_list
from ...utils.io import load_nifti, load_nrrd
from .. import config
from .images.image import NiftiImageSeries
from .shared import IMAGE_EXTENSIONS
if TYPE_CHECKING:
    from ...dicom import DicomRtStructSeries
    from ..dataset import NiftiDataset
    from ..patient import NiftiPatient
    from ..study import NiftiStudy

# Behaves differently to other 'NiftiImageSeries' because 'data' can return
# a variable batch size of regions and return region names alongside the data.
class NiftiRegionsSeries(NiftiImageSeries):
    def __init__(
        self,
        dataset: NiftiDataset,
        patient: NiftiPatient,
        study: NiftiStudy,
        id: SeriesID,
        index: pd.DataFrame | None = None,
        struct_map: StructMap | None = None,
        ) -> None:
        super().__init__('regions', dataset, patient, study, id, index=index)
        dirpath = os.path.join(config.datasets, 'nifti', self.__dataset.id, 'data', 'patients', self.__patient.id, self.__study.id, self.__modality, self.__id)
        if not os.path.exists(dirpath):
            raise ValueError(f"No regions series '{self.__id}' found for study '{self.__study.id}'. Dirpath: {dirpath}")
        self.__dirpath = dirpath
        self.__affine: AffineMatrix3D | None = None
        self.__struct_map = struct_map

    @alias_kwargs(
        (('r', 'region', 'regions', 'region_id'), 'region_ids'),
        ('rr', 'return_regions'),
        ('sr', 'sort_regions'),
        ('um', 'use_mapping'),
    )
    def data(
        self,
        region_ids: RegionID | List[RegionID] | Literal['all'] = 'all',
        # Maybe you could be smarter about this.
        # I.e. if patient passes "region_ids" (i.e. it's not 'all'), don't return
        # the region_ids unless requested. It could be annoying if they ask for a 
        # mapped list of regions but don't get the individual regions back. Going 
        # further, if the list of regions returned is different from the list of
        # regions passed, maybe we should return it to the user? I.e. you should
        # probably take note of these regions, they're different to what you expected.
        # This could be a reasonable default, that could then be overridden with
        # return_regions True/False. This could actually be really annoying for 
        # the user if the output format changes depending on the input data. Might
        # be best to keep it simple and always return the region IDs. This is the
        # safer option.
        return_regions: bool = True,
        # Should probably not exist. Just sort if 'region_ids' is 'all',
        # otherwise, use the passed order of 'region_ids'.
        sort_regions: bool = True,
        use_mapping: bool = True,
        ) -> Tuple[List[RegionID], LabelImage3D | BatchLabelImage3D] | Tuple[LabelImage3D | BatchLabelImage3D]:
        if self.__struct_map is None:
            use_mapping = False
        region_ids = self.list_regions(region_ids=region_ids, sort_regions=sort_regions, use_mapping=use_mapping)

        # Required for region mapping with regexps.
        true_disk_regions = self.__list_disk_regions()

        # Add regions data.
        regions_data = None    # We don't know the shape yet.
        for i, r in enumerate(region_ids):
            # Get disk regions.
            if use_mapping:
                disk_regions = self.__struct_map.map_api_to_disk(r, disk_ids=true_disk_regions)
            else:
                disk_regions = [r]

            # Load and sum multiple regions.
            reg_data = []
            for reg in disk_regions:
                matched = False
                for e in IMAGE_EXTENSIONS:
                    filepath = os.path.join(self.__dirpath, f'{reg}{e}')
                    if os.path.exists(filepath):
                        matched = True
                        if e in ('.nii', '.nii.gz'):
                            d, affine = load_nifti(filepath)
                        else:
                            d, affine = load_nrrd(filepath)
                        if self.__affine is None:
                            self.__affine = affine
                        # Check this because labels could be written by saving predictions
                        # as labels can could have wrong dimensions.
                        assert len(d.shape) == 3, f"Expected 3D region data but got {d.shape} at filepath: {filepath}"
                        reg_data.append(d)
                        break
            if len(reg_data) == 0:
                continue
            reg_data = np.sum(reg_data, axis=0).clip(0, 1).astype(bool)

            # Add to main tensor.
            if regions_data is None:
                regions_data = np.zeros((len(region_ids), *reg_data.shape), dtype=bool)
            regions_data[i] = reg_data

        # Collapse batch dimension if singular.
        # TODO: Is this a good idea? Should I collapse the region IDs also?
        if regions_data is not None and len(regions_data) == 1:
            regions_data = regions_data[0]

        if return_regions:
            return region_ids, regions_data
        else:
            return regions_data

    @property
    def dicom(self) -> DicomRtStructSeries:
        if self.__index is None:
            raise ValueError(f"Dataset did not originate from dicom (no 'index.csv').")
        index = self.__index[['dataset', 'patient-id', 'study-id', 'series-id', 'modality', 'dicom-dataset', 'dicom-patient-id', 'dicom-study-id', 'dicom-series-id']]
        index = index[(index['dataset'] == self.__dataset.id) & (index['patient-id'] == self.__patient.id) & (index['study-id'] == self.__study.id) & (index['series-id'] == self.__id) & (index['modality'] == 'regions')].drop_duplicates()
        assert len(index) == 1, f"Expected one row in index for series '{self.id}', but found {len(index)}. Index: {index}"
        row = index.iloc[0]
        return DicomDataset(row['dicom-dataset']).patient(row['dicom-patient-id']).study(row['dicom-study-id']).rtstruct_series(row['dicom-series-id'])

    @alias_kwargs(
        (('r', 'region', 'regions', 'region_id'), 'region_ids'),
        ('rim', 'regions_ignore_missing'),
    )
    def filepaths(
        self,
        region_ids: RegionID | List[RegionID] | Literal['all'] = 'all',
        regions_ignore_missing: bool = True,
        ) -> List[FilePath]:
        region_ids = regions_to_list(region_ids, disk_region_ids=self.__list_disk_regions(), literals={ 'all': self.list_regions }, struct_map=self.__struct_map)
        if not regions_ignore_missing and not self.has_regions(region_ids):
            raise ValueError(f'Regions {region_ids} not found in series {self.id}.')
        region_ids = [r for r in region_ids if self.has_regions(r)]  # Filter out missing regions.
        # Region mapping is many-to-one, so we could get multiple files on disk for the same mapped region.
        disk_ids = self.__struct_map.map_api_to_disk(region_ids, disk_ids=self.list_regions(use_mapping=False)) if self.__struct_map is not None else region_ids
        disk_ids = arg_to_list(disk_ids, str)
        # Check all possible file extensions.
        filepaths = [os.path.join(self.__dirpath, f'{i}{e}') for i in disk_ids for e in IMAGE_EXTENSIONS if os.path.exists(os.path.join(self.__dirpath, f'{i}{e}'))]
        return filepaths

    @alias_kwargs(
        (('r', 'region', 'regions', 'region_id'), 'region_ids'),
        ('a', 'any'),
    )
    def has_regions(
        self,
        region_ids: RegionID | List[RegionID] | Literal['all'] = 'all',
        any: bool = False,
        **kwargs,
        ) -> bool:
        all_ids = self.list_regions(**kwargs)
        region_ids = regions_to_list(region_ids, literals={ 'all': all_ids }, struct_map=self.__struct_map)
        n_overlap = len(np.intersect1d(region_ids, all_ids))
        return n_overlap > 0 if any else n_overlap == len(region_ids)

    def __list_disk_regions(self) -> List[RegionID]:
        files = os.listdir(self.__dirpath)
        disk_regions = [f.replace(e, '') for f in files for e in IMAGE_EXTENSIONS if f.endswith(e)]
        return list(sorted(set(disk_regions)))

    @alias_kwargs(
        (('r', 'region', 'regions', 'region_id'), 'region_ids'),
        ('um', 'use_mapping'),
        ('sr', 'sort_regions'),
    )
    def list_regions(
        self,
        region_ids: RegionID | List[RegionID] | Literal['all'] = 'all',
        sort_regions: bool = True,
        use_mapping: bool = True,
        ) -> List[RegionID]:
        if self.__struct_map is None:
            use_mapping = False

        true_disk_regions = self.__list_disk_regions()
        
        # Map disk regions back to API regions.
        if region_ids == 'all':
            if use_mapping:
                # Map back to the API region names.
                api_regions = self.__struct_map.map_disk_to_api(true_disk_regions)
            else:
                api_regions = true_disk_regions
            api_regions = list(dict.fromkeys(api_regions))    # Remove duplicates without sorting.
        else:
            region_ids = regions_to_list(region_ids, disk_region_ids=true_disk_regions, literals={ 'all': self.list_regions }, sort_regions=sort_regions, struct_map=self.__struct_map)
            api_regions = []
            for r in region_ids:
                # Only keep regions that map to one or more disk regions.
                if use_mapping:
                    disk_regions = self.__struct_map.map_api_to_disk(r, disk_ids=true_disk_regions)
                    if len(np.intersect1d(disk_regions, true_disk_regions)) > 0:
                        api_regions.append(r)
                else:
                    if r in true_disk_regions:
                        api_regions.append(r)

        if sort_regions:
            api_regions = list(sorted(api_regions))
        return api_regions

    @property
    def affine(self) -> AffineMatrix3D:
        if self.__affine is None:
            filepath = next(
                (
                    os.path.join(self.__dirpath, f'{region}{extension}')
                    for region in self.__list_disk_regions()
                    for extension in IMAGE_EXTENSIONS
                    if os.path.exists(os.path.join(self.__dirpath, f'{region}{extension}'))
                ),
                None,
            )
            if filepath is None:
                raise ValueError(f"No region data found in series '{self.id}'.")
            if filepath.endswith(('.nii', '.nii.gz')):
                _, affine = load_nifti(filepath)
            else:
                _, affine = load_nrrd(filepath)
            self.__affine = affine
        return self.__affine

    def __str__(self) -> str:
        return super().__str__(self.__class__.__name__)
