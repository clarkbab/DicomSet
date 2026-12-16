from __future__ import annotations

import ast
from dicomset import config
from functools import wraps
import inspect
import numpy as np
import os
import textwrap
from typing import Any, Callable, Dict, List, Literal, Tuple, TYPE_CHECKING

from ..typing import DiskLandmarkID, DiskRegionID, FilePath, ID, LandmarkID, LandmarkList, RegionID, RegionList
from .python import isinstance_generic
if TYPE_CHECKING:
    from ..struct_map import StructMap

# Does 'arg' have a value?
def arg_default(
    arg: Any | List[Any] | None,
    return_arg: Any | None,  # Return this value if at least one arg is not None.
    default: Any,    # Return this value is all args are None.
    ) -> Any:
    if not isinstance(arg, list) and not isinstance(arg, tuple):
        args = [arg]
    else:
        args = arg
    all_none = True
    for a in args:
        if a is not None:
            all_none = False
            break
    if all_none:
        return default
    else:
        return return_arg if return_arg is not None else arg

def alias_kwargs(
    *aliases: Tuple[str | Tuple[str, ...], str],
    ) -> Callable:
    alias_map = {}
    for shortcuts, full_name in aliases:
        if isinstance(shortcuts, str):
            shortcuts = (shortcuts,)
        for shortcut in shortcuts:
            alias_map[shortcut] = full_name

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for shortcut, full_name in alias_map.items():
                if shortcut in kwargs:
                    kwargs[full_name] = kwargs.pop(shortcut)
            return func(*args, **kwargs)
        return wrapper
    return decorator

def arg_to_list(
    arg: Any | None,
    types: Any | List[Any],     # Check if 'arg' matches any of these types.
    broadcast: int = 1,         # Expand a match to multiple elements, e.g. None -> [None, None, None].
    literals: Dict[Any, List[Any]] | None = None,   # Check if 'arg' matches any of these literal values.
    out_type: Any | None = None,    # Convert a match to a different output type.
    return_matched: bool = False,   # If arg matched 'types' or 'literals' then return True.
    ) -> List[Any] | Tuple[List[Any], bool]:
    # Convert types to list.
    if not isinstance(types, list) and not isinstance(types, tuple):
        types = [types]
    
    # Check literal matches.
    if literals is not None:
        for k, v in literals.items():
            if isinstance(arg, type(k)) and arg == k:
                arg = v

                # If arg is a function, run it now. This means the function
                # is not evaluated every time 'arg_to_list' is called, only when
                # the arg matches the appropriate literal (e.g. 'all').
                if isinstance(arg, Callable):
                    arg = arg()

                if return_matched:
                    return arg, True
                return arg

    # Check types.
    matched = False
    for t in types:
        if isinstance_generic(arg, t):
            matched = True
            arg = [arg] * broadcast
            break
        
    # Convert to output type.
    if matched and out_type is not None:
        arg = [out_type(a) for a in arg]

    if return_matched:
        return arg, matched
    return arg

def assert_2d(
    data: np.ndarray,
    message: str = "Data must be 2D.",
    ) -> None:
    assert data.ndim == 2, message

# Expands an arg to the required length based on 'dim'.
def assert_3d(
    data: np.ndarray,
    message: str = "Data must be 3D.",
    ) -> None:
    assert data.ndim == 3, message

def bubble_kwargs(*inner_fns: Callable) -> Callable:
    """Expose keyword options from the named functions in the forwarding chain.

    The forwarding chain must use named functions and pass the function's
    keyword dictionary directly via **kwargs. Callback functions may be passed
    as named arguments. The resulting signature is for introspection only.
    """
    targets = tuple(inspect.unwrap(fn) for fn in inner_fns)

    def resolve(node: ast.AST, namespace: Dict[str, Any]) -> Any:
        if isinstance(node, ast.Name):
            return namespace.get(node.id)
        if isinstance(node, ast.Attribute):
            owner = resolve(node.value, namespace)
            if owner is not None:
                return inspect.getattr_static(owner, node.attr, None)
        return None

    def discover(
        fn: Callable,
        bindings: Dict[str, Any],
        blocked: set,
        visited: set,
        ) -> Tuple[bool, Dict[str, inspect.Parameter]]:
        fn = inspect.unwrap(fn)
        if not inspect.isfunction(fn):
            return False, {}
        visit_key = (fn, tuple(sorted((name, value) for name, value in bindings.items() if inspect.isfunction(value))))
        if visit_key in visited:
            return False, {}
        signature = getattr(fn, '__bubble_kwargs_signature__', None)
        if signature is None:
            signature = inspect.signature(fn, follow_wrapped=False)
        options = {
            name: param.replace(kind=inspect.Parameter.KEYWORD_ONLY)
            for name, param in signature.parameters.items()
            if (param.kind == inspect.Parameter.KEYWORD_ONLY or (
                param.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
                and param.default is not inspect.Parameter.empty
            ))
            and name not in blocked
        } if fn in targets else {}

        kwargs_name = next((p.name for p in signature.parameters.values() if p.kind == inspect.Parameter.VAR_KEYWORD), None)
        if kwargs_name is None:
            return fn in targets, options
        namespace = dict(fn.__globals__)
        namespace.update(inspect.getclosurevars(fn).nonlocals)
        namespace.update(bindings)
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        found = fn in targets
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not any(
                keyword.arg is None and isinstance(keyword.value, ast.Name) and keyword.value.id == kwargs_name
                for keyword in node.keywords
            ):
                continue
            callee = resolve(node.func, namespace)
            if not inspect.isfunction(callee):
                continue
            unwrapped_callee = inspect.unwrap(callee)
            callee_sig = getattr(unwrapped_callee, '__bubble_kwargs_signature__', None)
            if callee_sig is None:
                callee_sig = inspect.signature(unwrapped_callee, follow_wrapped=False)
            positional = [
                p.name for p in callee_sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            bound = {}
            for name, arg in zip(positional, node.args):
                if isinstance(arg, ast.Starred):
                    break
                bound[name] = arg
            bound.update((kw.arg, kw.value) for kw in node.keywords if kw.arg is not None)
            child_bindings = {name: resolve(value, namespace) for name, value in bound.items()}
            consumed = {
                name for name, param in signature.parameters.items()
                if param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
            }
            child_found, child_options = discover(
                callee, child_bindings, blocked | consumed | set(bound), visited | {visit_key}
            )
            if child_found:
                found = True
                for name, param in child_options.items():
                    options.setdefault(name, param)
        return found, options

    def decorate(outer_fn: Callable) -> Callable:
        signature = inspect.signature(outer_fn)
        _, options = discover(outer_fn, {}, set(), set())
        params = list(signature.parameters.values())
        existing = set(signature.parameters)
        bubbled = [options[name] for name in sorted(options) if name not in existing]
        kwargs_index = next((i for i, p in enumerate(params) if p.kind == inspect.Parameter.VAR_KEYWORD), len(params))
        params[kwargs_index:kwargs_index] = bubbled
        outer_fn.__bubble_kwargs_signature__ = signature
        outer_fn.__signature__ = signature.replace(parameters=params)
        return outer_fn

    return decorate

# Can't move this to StructMap because we don't want literal='all' behaviour in there.
@alias_kwargs(
    (('dl', 'disk_landmark', 'disk_landmarks', 'disk_landmark_id'), 'disk_landmark_ids'),
    (('l', 'landmark', 'landmarks', 'landmark_id'), 'landmark_ids'),
)
def landmarks_to_list(
    landmark_ids: LandmarkID | LandmarkList | List[LandmarkID | LandmarkList] | Literal['all'],
    disk_landmark_ids: DiskLandmarkID | List[DiskLandmarkID] | None = None,
    struct_map: StructMap | None = None,
    **kwargs,
    ) -> List[LandmarkID]:
    landmark_ids = arg_to_list(landmark_ids, str, **kwargs)
    if struct_map is not None:
        landmark_ids = struct_map.expand_list(landmark_ids, disk_ids=disk_landmark_ids)
    return list(sorted(set(landmark_ids)))

# Can't move this to StructMap because we don't want literal='all' behaviour in there.
@alias_kwargs(
    (('dr', 'disk_region', 'disk_regions', 'disk_region_id'), 'disk_region_ids'),
    (('r', 'region', 'regions', 'region_ids'), 'region_ids'),
)
def regions_to_list(
    region_ids: RegionID | RegionList | List[RegionID | RegionList] | Literal['all'],
    disk_region_ids: DiskRegionID | List[DiskRegionID] | None = None,
    sort_regions: bool = True,
    struct_map: StructMap | None = None,
    **kwargs,
    ) -> List[RegionID]:
    region_ids = arg_to_list(region_ids, str, **kwargs)
    if struct_map is not None:
        region_ids = struct_map.expand_list(region_ids, disk_ids=disk_region_ids, sort=sort_regions)
    if isinstance(region_ids, str):
        return region_ids   # Allow for literal mappings, e.g, { 'all': 'all' }.
    region_ids = list(dict.fromkeys(region_ids))    # Remove duplicates without sorting.
    if sort_regions:
        region_ids = list(sorted(region_ids))
    return region_ids

def resolve_filepath(filepath: FilePath) -> FilePath:
    datasets_options = ['d', 'dataset', 'datasets']
    for d in datasets_options:
        if filepath.startswith(f"{d}:"):
            filepath = os.path.join(config.dirs.datasets, filepath[len(d) + 1:])
            return filepath
    files_options = ['f', 'file', 'files']
    for f in files_options:
        if filepath.startswith(f"{f}:"):
            filepath = os.path.join(config.dirs.files, filepath[len(f) + 1:])
            return filepath
    return filepath

def resolve_id(
    id: ID | int,
    all_ids: List[ID] | Callable[[], List[ID]],
    allow_range: bool = True,
    ) -> str | List[str]:
    if not isinstance(id, int) and not id.startswith('i:'):
        return id

    # Parse 'i:<idx>' or Python slice notation 'i:<start>:<stop>[:<step>]'.
    spec = str(id) if isinstance(id, int) else id[2:]
    try:
        args = [int(a) if a else None for a in spec.split(':')]
        if len(args) > 3 or (len(args) == 1 and args[0] is None):
            raise ValueError
    except ValueError:
        raise ValueError(f"Invalid index expression '{id}'. Expected 'i:<idx>' or 'i:<start>:<stop>[:<step>]'.")

    ids = all_ids() if callable(all_ids) else all_ids
    if len(args) == 1:
        if not -len(ids) <= args[0] < len(ids):
            raise ValueError(f"Index ({args[0]}) was outside the list (len={len(ids)}).")
        return ids[args[0]]
    if not allow_range:
        raise ValueError(f"Index expression '{id}' selects multiple IDs, expected a single ID.")

    return ids[slice(*args)]
