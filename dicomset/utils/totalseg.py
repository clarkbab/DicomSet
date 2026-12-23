from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from typing import Callable, Dict, List, Literal

from ..typing import DirPath, FilePath, RegionID
from .args import resolve_filepath
from .logging import logger

def create_totalseg_predictions(
    filepath: FilePath,
    output_dir: DirPath | None = None,
    overwrite: bool = True,
    rename_regions: Dict[RegionID, RegionID] | Callable[[str, RegionID], RegionID] | None = None,
    task_regions: Dict[str, RegionID | List[RegionID] | Literal['all']] | None = None,
    ) -> List[FilePath]:
    filepath = os.fspath(filepath)
    filepath = os.path.abspath(filepath if os.path.isabs(filepath) else resolve_filepath(filepath))
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Input image not found: '{filepath}'.")
    if not filepath.lower().endswith(('.nii', '.nii.gz', '.nrrd')):
        raise ValueError(f"Expected a NIfTI or NRRD input image: '{filepath}'.")
    if output_dir is None:
        output_dir = os.path.dirname(filepath)
    else:
        output_dir = os.fspath(output_dir)
        output_dir = os.path.abspath(output_dir if os.path.isabs(output_dir) else resolve_filepath(output_dir))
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
        input_path = filepath
        if filepath.lower().endswith('.nrrd'):
            import SimpleITK as sitk
            input_path = os.path.join(temp_dir, 'input.nii.gz')
            sitk.WriteImage(sitk.ReadImage(filepath), input_path)

        outputs = {}
        for index, (task, regions) in enumerate(selected_tasks):
            task_dir = os.path.join(temp_dir, f'task-{index}')
            os.makedirs(task_dir)
            command = [
                'TotalSegmentator', '--task', task, '-i', input_path,
                '-o', task_dir, '--output_type', 'nifti',
            ]
            if 'TOTALSEG_LICENCE' in os.environ:
                command.extend(['-l', os.environ['TOTALSEG_LICENCE']])
            if task in ('total', 'total_mr') and regions is not None:
                command.extend(['--roi_subset', *regions])
            logger.info(f"Running TotalSegmentator task '{task}' on '{filepath}'.")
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
                destination = os.path.join(output_dir, f'{region}.nii.gz')
                key = os.path.normcase(destination)
                if key in outputs:
                    raise ValueError(f"Multiple TotalSegmentator masks map to '{destination}'.")
                if os.path.normcase(os.path.realpath(destination)) == os.path.normcase(os.path.realpath(filepath)):
                    raise ValueError(f"Output mask would overwrite the input image: '{filepath}'.")
                outputs[key] = (os.path.join(task_dir, name), destination)

        if not overwrite:
            existing = [dest for _, dest in outputs.values() if os.path.exists(dest)]
            if existing:
                raise FileExistsError(f"Output masks already exist: {existing}. Use overwrite=True.")
        os.makedirs(output_dir, exist_ok=True)
        for source, destination in outputs.values():
            shutil.copyfile(source, destination)
        return [destination for _, destination in outputs.values()]
