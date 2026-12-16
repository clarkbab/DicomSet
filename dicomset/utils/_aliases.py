from functools import wraps
from typing import Callable, Tuple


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
