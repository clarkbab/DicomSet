from __future__ import annotations
from dicomset.utils._aliases import alias_kwargs

import numpy as np
import os
import re
from typing import Any, Dict, List

from .typing import DirPath, DiskLandmarkID, DiskRegionID, FilePath, LandmarkID, LandmarkList, RegExp, RegionID, RegionList
from .utils.args import arg_to_list
from .utils.conversion import to_list
from .utils.io import load_yaml
from .utils.logging import logger
from .utils.python import ensure_loaded

SM_FILENAME_REGEXP = r"struct[-_]?map\.ya?ml"

class StructMap:
    def __init__(
        self,
        # Maps regions to disk regions or lists of regions (or disk regions).
        # data: Dict[RegionID, DiskRegionID | RegionID | List[DiskRegionID | RegionID]],
        data: Dict[str, Any],
        filepath: FilePath,
        ) -> None:
        self.__data = data.copy()
        self.__filepath = filepath
        for aliases, key in (
            (('m', 'mapping', 'mappings'), 'mappings'),
            (('l', 'list', 'lists'), 'lists'),
            (('lm', 'landmark', 'landmarks'), 'landmarks'),
        ):
            present = [a for a in aliases if a in self.__data]
            if len(present) > 1:
                raise ValueError(f"Conflicting keys {present} in struct map '{filepath}'; use only one for '{key}'.")
            if present and present[0] != key:
                self.__data[key] = self.__data.pop(present[0])

    @alias_kwargs(
        ('di', 'disk_ids'),
        ('s', 'sort'),
    )
    def expand_list(
        self,
        ids: LandmarkID | RegionID | LandmarkList | RegionList | List[LandmarkID | RegionID | LandmarkList | RegionList],
        disk_ids: List[DiskLandmarkID | DiskRegionID] | None = None,
        sort: bool = True,
        ) -> List[LandmarkID | RegionID]:
        ids = arg_to_list(ids, str)
        expanded = []
        for i in ids:
            if self.lists is not None and i in self.lists:
                v = self.lists[i]
                # Resolve any regexps.
                for vi in v:
                    if vi.startswith('re:'):
                        assert disk_ids is not None, "Disk IDs must be provided for regexp mapping."
                        regex = re.compile(vi[3:], flags=re.IGNORECASE)
                        matched_one = False
                        for d in disk_ids:
                            if regex.match(d):
                                expanded.append(d)
                                matched_one = True
                        if not matched_one:
                            logger.warning(f"StructMap regexp '{vi}' did not match any disk IDs. Is it correct?")
                    else:
                        expanded.append(vi)
            else:
                expanded.append(i)
        if sort:
            return list(sorted(set(expanded)))
        return list(dict.fromkeys(expanded))    # Remove duplicates without sorting.

    @property
    def filepath(self) -> FilePath:
        return self.__filepath

    @property
    def landmark_regexps(self) -> List[RegExp] | None:
        if self.landmarks is None:
            return None
        regexps = []
        for v in self.landmarks:
            if isinstance(v, str) and v.startswith('re:'):
                regexps.append(v[3:])
        return to_list(np.unique(regexps)) if regexps else None

    @property
    @ensure_loaded('__landmarks', '__load_landmarks')
    def landmarks(self) -> List[str] | None:
        return self.__landmarks

    @property
    @ensure_loaded('__lists', '__load_lists')
    def lists(self) -> Dict[LandmarkList | RegionList, List[LandmarkID | RegionID]]:
        return self.__lists

    @classmethod
    def load(
        cls,
        dirpath: DirPath,
        ) -> StructMap | None:
        files = os.listdir(dirpath)
        files = [f for f in files if re.match(SM_FILENAME_REGEXP, f, flags=re.IGNORECASE)]
        if not files:
            return None
        filepath = os.path.join(dirpath, files[0])
        data = load_yaml(filepath)
        return cls(data, filepath)

    def __load_landmarks(self) -> None:
        if 'landmarks' not in self.__data:
            self.__landmarks = None
            return

        landmarks = self.__data['landmarks']
        self.__landmarks = arg_to_list(landmarks, str)

    # This does some pre-compute to resolve lists of lists,
    # so that it doesn't need to be done each time we map.
    def __load_list(
        self,
        l: List[LandmarkID | RegionID | LandmarkList | RegionList | RegExp],
        ) -> List[LandmarkID | RegionID]:
        loaded = []
        for li in l:
            # Literal match with another list name.
            if li in self.__data['lists']:
                v = arg_to_list(self.__data['lists'][li], str)
                loaded.extend(self.__load_list(v))
            # Just copy the item as is.
            else:
                loaded.append(li)
        return loaded

    # This also does some pre-compute to resolve intermediate
    # mappings, e.g. [Brainstem, re:^Parotid(\s_)?L$] -> 
    # [BrainStem, Parotid_L] -> HN_OARs.
    def __load_lists(self) -> None:
        if 'lists' not in self.__data:
            self.__lists = None
            return

        self.__lists = {}
        for k, v in self.__data['lists'].items():
            v = arg_to_list(v, str)
            self.__lists[k] = self.__load_list(v)

    # Recursively resolves intermediate mappings so that recursion doesn't
    # need to be applied with each mapping call.
    def __load_mapping(
        self,
        l: List[LandmarkID | RegionID | RegExp],
        stack: List[str],
        ) -> List[LandmarkID | RegionID]:
        loaded = []
        for li in l:
            # Literal match with another mapping name.
            if li in self.__mapping_sources:
                if li in stack:
                    raise ValueError(f"Circular struct mapping in '{self.filepath}': {' -> '.join(stack + [li])}.")
                v = self.__mapping_sources[li]
                loaded.extend(self.__load_mapping(v, stack + [li]))
            # Just copy the item as is.
            else:
                loaded.append(li)
        return loaded

    def __load_mappings(self) -> None:
        if 'mappings' not in self.__data:
            self.__mappings = None
            self.__mapping_sources = {}
            self.__mapping_policies = {}
            return

        mappings = self.__data['mappings']
        self.__mapping_sources = {}
        self.__mapping_policies = {}
        for k, v in mappings.items():
            if k in ('retain', 'remove'):
                if not isinstance(v, dict):
                    raise ValueError(f"Struct mapping '{k}' in '{self.filepath}' must contain mappings.")
                entries = v.items()
                policy = k
            else:
                entries = [(k, v)]
                policy = 'default'
            for name, value in entries:
                if name in self.__mapping_sources:
                    raise ValueError(f"Duplicate struct mapping '{name}' in '{self.filepath}'.")
                if not isinstance(value, str) and not (
                    isinstance(value, list) and all(isinstance(i, str) for i in value)
                ):
                    raise ValueError(f"Struct mapping '{name}' in '{self.filepath}' must be a string or list of strings.")
                self.__mapping_sources[name] = arg_to_list(value, str)
                self.__mapping_policies[name] = policy

        mappings = {}
        for k, v in self.__mapping_sources.items():
            mappings[k] = self.__load_mapping(v, [k])
        self.__mappings = mappings

    def __resolve_mapping(self, id: str, disk_ids: List[str]) -> List[str]:
        values = self.mappings.get(id, []) if self.mappings is not None else []
        resolved = set()
        for v in values:
            if v.startswith('re:'):
                regex = re.compile(v[3:], flags=re.IGNORECASE)
                resolved.update(d for d in disk_ids if regex.match(d))
            elif v in disk_ids:
                resolved.add(v)
        if id in disk_ids:
            resolved.add(id)
        return list(sorted(resolved))

    def __visible_ids(self, disk_ids: List[str]) -> List[str]:
        visible = set(disk_ids)
        hidden = set()
        if self.mappings is not None:
            for k, values in self.__mapping_sources.items():
                resolved = self.__resolve_mapping(k, disk_ids)
                if not resolved:
                    continue
                visible.add(k)
                policy = self.__mapping_policies[k]
                if policy == 'retain' or (policy == 'default' and len(resolved) != 1):
                    continue
                for v in values:
                    if v.startswith('re:'):
                        regex = re.compile(v[3:], flags=re.IGNORECASE)
                        hidden.update(d for d in disk_ids if d != k and regex.match(d))
                    elif v != k and self.__resolve_mapping(v, disk_ids):
                        hidden.add(v)
        return list(sorted(visible - hidden))

    # Mappings are expanded during load and matched against the disk IDs here.
    @alias_kwargs(
        ('di', 'disk_ids'),
    )
    def map_api_to_disk(
        self,
        api_ids: LandmarkID | RegionID | List[LandmarkID | RegionID],
        disk_ids: List[DiskLandmarkID | DiskRegionID] | None = None,
        ) -> List[DiskRegionID]:
        api_ids = arg_to_list(api_ids, str)
        if disk_ids is None:
            raise ValueError("Disk IDs must be provided to resolve struct mappings.")
        visible = set(self.__visible_ids(disk_ids))
        resolved = set()
        for i in api_ids:
            if i in visible:
                resolved.update(self.__resolve_mapping(i, disk_ids))
        return list(sorted(resolved))

    # Resolve visibility against the complete set of disk IDs in the series.
    def map_disk_to_api(
        self,
        disk_ids: DiskLandmarkID | DiskRegionID | List[DiskLandmarkID | DiskRegionID],
        ) -> List[LandmarkID | RegionID]:
        disk_ids = arg_to_list(disk_ids, str)
        return self.__visible_ids(disk_ids)

    @property
    @ensure_loaded('__mappings', '__load_mappings')
    def mappings(self) -> Dict[str, List[str]] | None:
        return self.__mappings

    def __repr__(self) -> str:
        return str(self)

    def __str__(self) -> str:
        return f"{self.__class__.__name__}(landmarks={self.landmarks}, lists={self.lists}, mappings={self.mappings})"
