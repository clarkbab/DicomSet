from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from typing import Callable, Dict, List, Literal

from ..typing import DirPath, FilePath, RegionID
from .args import resolve_filepath
from .logging import logger


def _absolute_path(path: str) -> str:
    path = os.fspath(path)
    return os.path.abspath(path if os.path.isabs(path) else resolve_filepath(path))


def _image_name(filepath: str) -> str | None:
    name = os.path.basename(filepath)
    for extension in ('.nii.gz', '.nii', '.nrrd'):
        if name.lower().endswith(extension):
            return name[:-len(extension)]
    return None


def create_totalseg_predictions(
    filepaths: DirPath | FilePath | List[FilePath],
    output_dir: DirPath | None = None,
    overwrite: bool = True,
    rename_regions: Dict[RegionID, RegionID] | Callable[[str, RegionID], RegionID] | None = None,
    task_regions: Dict[str, RegionID | List[RegionID] | Literal['all']] | None = None,
    ) -> List[FilePath]:
    """Segment image files independently or one DICOM CT series.

    A directory is scanned non-recursively. Multiple NIfTI/NRRD images use
    image-named output subfolders; a DICOM list or directory is one CT volume.
    DICOM lists spanning directories require an explicit output directory.
    """
    import pydicom

    paths = filepaths if isinstance(filepaths, list) else [filepaths]
    if not paths:
        raise ValueError('At least one input path is required.')
    paths = [_absolute_path(path) for path in paths]
    if len(set(os.path.normcase(os.path.realpath(path)) for path in paths)) != len(paths):
        raise ValueError('Input paths must not contain duplicates.')
    directories = [path for path in paths if os.path.isdir(path)]
    if directories and (len(paths) != 1 or len(directories) != 1):
        raise ValueError('Pass one directory or a list of files, not both.')
    input_dir = directories[0] if directories else None
    if input_dir is not None:
        paths = sorted(os.path.join(input_dir, name) for name in os.listdir(input_dir)
                       if os.path.isfile(os.path.join(input_dir, name)))
    elif any(not os.path.isfile(path) for path in paths):
        missing = [path for path in paths if not os.path.isfile(path)]
        raise FileNotFoundError(f"Input files not found: {missing}.")

    images = []
    dicoms = []
    dicom_paths = []
    for path in paths:
        if _image_name(path) is not None:
            images.append(path)
            continue
        try:
            dicom = pydicom.dcmread(path, force=False)
        except pydicom.errors.InvalidDicomError:
            if input_dir is None:
                raise ValueError(f"Input is not a NIfTI, NRRD, or DICOM file: '{path}'.")
            logger.warning(f"Skipping unrecognised file in input directory: '{path}'.")
            continue
        if getattr(dicom, 'Modality', None) != 'CT':
            raise ValueError(f"Expected a CT DICOM file: '{path}'.")
        dicoms.append(dicom)
        dicom_paths.append(path)
    if images and dicoms:
        raise ValueError('NIfTI/NRRD and DICOM inputs cannot be mixed in one call.')
    if not images and not dicoms:
        raise ValueError('No NIfTI, NRRD, or CT DICOM input files found.')
    if dicoms:
        series_uids = {str(getattr(dicom, 'SeriesInstanceUID', '')) for dicom in dicoms}
        if len(series_uids) != 1 or '' in series_uids:
            raise ValueError('DICOM inputs must belong to one CT series with a SeriesInstanceUID.')
        parents = {os.path.dirname(path) for path in dicom_paths}
        if output_dir is None and len(parents) != 1:
            raise ValueError('DICOM files from different directories require output_dir.')
    output_dir = _absolute_path(output_dir) if output_dir is not None else None
    protected_paths = {os.path.normcase(os.path.realpath(path)) for path in paths}
    jobs = []
    if images:
        for path in images:
            directory = output_dir if output_dir is not None else os.path.dirname(path)
            if len(images) > 1:
                directory = os.path.join(directory, _image_name(path))
            jobs.append((path, directory))
        destinations = [os.path.normcase(os.path.realpath(directory)) for _, directory in jobs]
        if len(destinations) != len(set(destinations)):
            raise ValueError('Multiple images map to the same output directory.')
    else:
        jobs.append((None, output_dir if output_dir is not None else os.path.dirname(dicom_paths[0])))

    tasks = {'total': 'all'} if task_regions is None else task_regions
    if not tasks:
        raise ValueError('At least one TotalSegmentator task is required.')

    selected_tasks = []
    for task, regions in tasks.items():
        if not isinstance(task, str) or not task:
            raise ValueError('Task names must be non-empty strings.')
        if regions == 'all':
            selected = None
        else:
            selected = [regions] if isinstance(regions, str) else regions
            if not isinstance(selected, list) or not selected or not all(isinstance(r, str) and r for r in selected):
                raise ValueError(f"Regions for task '{task}' must be 'all' or a non-empty list of names.")
            if 'all' in selected:
                raise ValueError(f"'all' must be specified on its own for task '{task}'.")
        selected_tasks.append((task, selected))

    with tempfile.TemporaryDirectory() as temp_dir:
        outputs = {}
        for job_index, (filepath, destination_dir) in enumerate(jobs):
            job_dir = os.path.join(temp_dir, f'image-{job_index}')
            os.makedirs(job_dir)
            if filepath is None:
                import nibabel as nib
                import numpy as np
                from .dicom import from_ct_dicom

                data, affine = from_ct_dicom(dicoms)
                # DICOM coordinates are LPS; NIfTI uses RAS world coordinates.
                ras_affine = np.diag([-1, -1, 1, 1]) @ affine
                input_path = os.path.join(job_dir, 'input.nii.gz')
                nib.save(nib.Nifti1Image(data, ras_affine), input_path)
                input_description = f'DICOM CT series {next(iter(series_uids))}'
            elif filepath.lower().endswith('.nrrd'):
                import SimpleITK as sitk
                input_path = os.path.join(job_dir, 'input.nii.gz')
                sitk.WriteImage(sitk.ReadImage(filepath), input_path)
                input_description = filepath
            else:
                input_path = filepath
                input_description = filepath
            for index, (task, regions) in enumerate(selected_tasks):
                task_dir = os.path.join(job_dir, f'task-{index}')
                os.makedirs(task_dir)
                command = [
                    'TotalSegmentator', '--task', task, '-i', input_path,
                    '-o', task_dir, '--output_type', 'nifti',
                ]
                if 'TOTALSEG_LICENCE' in os.environ:
                    command.extend(['-l', os.environ['TOTALSEG_LICENCE']])
                if task in ('total', 'total_mr') and regions is not None:
                    command.extend(['--roi_subset', *regions])
                logger.info(f"Running TotalSegmentator task '{task}' on '{input_description}'.")
                subprocess.run(command, check=True)

                masks = sorted(f for f in os.listdir(task_dir) if f.endswith('.nii.gz') and os.path.isfile(os.path.join(task_dir, f)))
                if regions is not None:
                    available = {name[:-7] for name in masks}
                    missing = set(regions) - available
                    if missing:
                        raise ValueError(f"TotalSegmentator task '{task}' did not produce requested regions: {sorted(missing)}.")
                    masks = [name for name in masks if name[:-7] in regions]
                if not masks:
                    raise ValueError(f"TotalSegmentator task '{task}' produced no NIfTI masks.")
                for name in masks:
                    region = name[:-7]
                    if callable(rename_regions):
                        region = rename_regions(task, region)
                    elif rename_regions is not None:
                        region = rename_regions.get(region, region)
                    if not isinstance(region, str) or not region or region in ('.', '..') or '/' in region or '\\' in region:
                        raise ValueError(f"Invalid output region name: {region!r}.")
                    destination = os.path.join(destination_dir, f'{region}.nii.gz')
                    key = os.path.normcase(os.path.realpath(destination))
                    if key in outputs:
                        raise ValueError(f"Multiple TotalSegmentator masks map to '{destination}'.")
                    if key in protected_paths:
                        raise ValueError(f"Output mask would overwrite an input image: '{destination}'.")
                    outputs[key] = (os.path.join(task_dir, name), destination)

        if not overwrite:
            existing = [dest for _, dest in outputs.values() if os.path.exists(dest)]
            if existing:
                raise FileExistsError(f"Output masks already exist: {existing}. Use overwrite=True.")
        for source, destination in outputs.values():
            os.makedirs(os.path.dirname(destination), exist_ok=True)
            shutil.copyfile(source, destination)
        return [destination for _, destination in outputs.values()]
