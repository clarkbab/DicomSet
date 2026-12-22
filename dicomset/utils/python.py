from dicomset.utils._aliases import alias_kwargs
from collections.abc import Sequence as CSequence
import functools
import keyword
import sys
from types import FunctionType
from typing import Any, Callable, Dict, List, Literal, Protocol, Tuple, TypeVar, Union, cast, get_args, get_origin, overload

from .logging import logger

class _MethodAliases:
    def __init__(self, method: FunctionType | property, aliases: Tuple[str, ...]) -> None:
        self.method = method
        self.aliases = aliases

    def __get__(self, instance: object | None, owner: type | None = None) -> Any:
        return self.method.__get__(instance, owner)

    def __set_name__(self, owner: type, name: str) -> None:
        for alias in self.aliases:
            if alias == name or hasattr(owner, alias):
                raise ValueError(f"Method alias '{alias}' already exists on '{owner.__name__}'.")
        if isinstance(self.method, property):
            self.method.__set_name__(owner, name)
        for alias in self.aliases:
            setattr(owner, alias, self.method)
        setattr(owner, name, self.method)

_Method = TypeVar('_Method', bound=Callable[..., Any])


class _AliasDecorator(Protocol):
    @overload
    def __call__(self, method: _Method) -> _Method: ...

    @overload
    def __call__(self, method: property) -> property: ...


def alias_method(*aliases: str) -> _AliasDecorator:
    """Register instance-method or property aliases when the class is created.

    Place this outside other decorators, including @property. Aliases share the
    decorated function or property, like class-body assignments. They do not
    follow subsequent overrides of the original name.
    Existing attributes, including inherited ones, cannot be overwritten.
    """
    if not aliases:
        raise ValueError('At least one method alias is required.')
    for alias in aliases:
        if not isinstance(alias, str) or not alias.isidentifier() or keyword.iskeyword(alias):
            raise ValueError(f"Invalid method alias: {alias!r}.")
        if alias.startswith('__') and not alias.endswith('__'):
            raise ValueError('Method aliases cannot use name-mangled private names.')
    if len(set(aliases)) != len(aliases):
        raise ValueError('Method aliases must be unique.')

    def decorator(method: FunctionType | property) -> _MethodAliases:
        if not isinstance(method, (FunctionType, property)):
            raise TypeError('alias_method supports instance methods and properties only.')
        return _MethodAliases(method, aliases)

    return cast(_AliasDecorator, decorator)

def call_private_method(obj, method_name, *args, **kwargs):
    if method_name.startswith('__'):
        method_name = f'_{obj.__class__.__name__}{method_name}'
    return getattr(obj, method_name)(*args, **kwargs)

def call_private_method(obj, method_name, *args, **kwargs):
    if method_name.startswith('__'):
        method_name = f'_{obj.__class__.__name__}{method_name}'
    return getattr(obj, method_name)(*args, **kwargs)

def deep_merge(
    d: Dict[str, Any],
    default: Dict[str, Any],
    ) -> Dict[str, Any]:
    all_keys = list(set(d.keys()).union(set(default.keys())))
    merged = {}
    for k in all_keys:
        if k in d and k in default:
            if isinstance(default[k], dict):
                assert isinstance(d[k], dict)
                merged[k] = deep_merge(d[k], default[k])
            elif isinstance(default[k], (bool, int, float, str)):
                merged[k] = d[k] if k in d else default[k]
            else:
                raise ValueError(f"Unrecognised type for default key '{k}'.")
        elif k in d:
            merged[k] = d[k]
        else:
            merged[k] = default[k]
            
    return merged

def ensure_loaded(*pairs) -> Callable:
    # Accepts either ensure_loaded(attr, method) or ensure_loaded((attr, method), (attr, method), ...)
    if len(pairs) == 2 and isinstance(pairs[0], str):
        pairs = (pairs,)
    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            for attr, method in pairs:
                if not has_private_attr(self, attr):
                    call_private_method(self, method)
            return fn(self, *args, **kwargs)
        return wrapper
    return decorator

# E.g: a = [1, 2, [3, 4], [5, [6, 7]], 8, 9]
def filter_lists(
    *lists: List[Any],
    key: Callable,
    ) -> List[List[Any]]:
    n_lists = len(lists)
    n_elements = len(lists[0])
    for l in lists:
        if len(l) != n_elements:
            raise ValueError('All lists must have the same length.')
    lists = tuple(map(list, zip(*[i for i in list(zip(*lists)) if key(i)])))
    if len(lists) == 0:
        lists = ([],) * n_lists
    return lists

def flatten_list(
    l: List[Any | List[Any]],
    ) -> List[Any]:
    return [i for sublist in l for i in (flatten_list(sublist) if isinstance(sublist, list) else [sublist])]

def get_private_attr(obj, attr_name, *args):
    if attr_name.startswith('__'):
        attr_name = f"_{obj.__class__.__name__}{attr_name}"
    return getattr(obj, attr_name, *args)

def has_private_attr(obj, attr_name):
    if attr_name.startswith('__'):
        attr_name = f"_{obj.__class__.__name__}{attr_name}"
    return hasattr(obj, attr_name)

def is_generic(t: Any) -> bool:
    return get_origin(t) is not None

def is_windows() -> bool:
    return 'win' in sys.platform

def isinstance_generic(
    a: Any,
    t: Any,
    ) -> bool:
    # Checks if 'a' is of type 't' for generic (e.g. List[], Dict[]) and
    # non-generic types.
    if t is None:
        return a is None
    if not is_generic(t):
        return isinstance(a, t)
    
    # Check main type - e.g. 'list' for List[str], or 'union' for Union[str, int].
    main_type = get_origin(t)

    if main_type is Literal:
        # Check for literal matches.
        literals = get_args(t)
        for l in literals:
            if a == l:
                return True
        return False
    
    if main_type is Union:
        # Check for any matching subtype.
        subtypes = get_args(t)
        for s in subtypes:
            if isinstance_generic(a, s):
                return True
        return False
    
    # If not a Union main type, then main type must match.
    if not isinstance(a, main_type):
        return False
    
    if main_type in (list, CSequence):
        # For iterable main types (one subtype only - e.g. List[str] or List[int]),
        # check that all elements in 'a' match the required subtype.
        subtype = get_args(t)[0]
        for ai in a:
            if not isinstance_generic(ai, subtype):
                return False
    elif main_type in (dict,):
        # For dict main types (key/value subtypes - e.g. Dict[str, int]),
        # check that all keys/values in 'a' match the required subtypes.
        k_subtype, v_subtype = get_args(t)
        for k, v in a.items():
            if not isinstance_generic(k, k_subtype) or not isinstance(v, v_subtype):
                return False
            
    return True

def set_private_attr(obj, attr_name, value):
    if attr_name.startswith('__'):
        attr_name = f"_{obj.__class__.__name__}{attr_name}"
    setattr(obj, attr_name, value)

def sort_lists(
    *lists: List[List[Any]],
    key: Callable[[List[Any]], int],
    ) -> List[List[Any]]:
    n_lists = len(lists)
    n_elements = len(lists[0])
    for l in lists:
        if len(l) != n_elements:
            raise ValueError('All lists must have the same length.')
    lists = tuple(map(list, zip(*sorted(zip(*lists), key=key))))
    if len(lists) == 0:
        lists = ([],) * n_lists
    return lists

def unzip(zipped):
    return tuple(map(tuple, zip(*zipped)))

@alias_kwargs(
    ('g', 'gte'),
)
def version(
    gte: str | None = None,
    ) -> Tuple[int, int, int] | bool:
    info = sys.version_info
    if gte is not None:
        res = [int(x) for x in gte.split('.')]
        if len(res) == 1:
            gte_major, gte_minor, gte_micro = res[0], -1, -1
        elif len(res) == 2:
            gte_major, gte_minor, gte_micro = res[0], res[1], -1
        elif len(res) == 3:
            gte_major, gte_minor, gte_micro = res[0], res[1], res[2]
        if info.major > gte_major or (info.major == gte_major and info.minor > gte_minor) or (info.major == gte_major and info.minor == gte_minor and info.micro >= gte_micro):
            return True
        else:
            return False
    version = (info.major, info.minor, info.micro)
    return version

@alias_kwargs(
    ('m', 'message'),
)
def with_makeitso(
    makeitso: bool,
    f: Callable,
    message: str | None = None,
    ) -> None:
    if makeitso:
        f()
        if message is not None:
            logger.info(message)
    else:
        if message is not None:
            logger.info(f"Would run: {message}")

def wrap_quotes(s: str) -> str:
    return f"'{s}'"
