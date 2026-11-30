"""Check optional dependencies are installed without importing them."""

from __future__ import annotations

import importlib.util


def require(modules: tuple[str, ...], message: str) -> None:
    """Raise `ImportError(message)` naming the first of `modules` not installed.

    Only finds each module, so the caller's own imports may stay lazy; a found
    but broken install fails at its first use instead.
    """
    for name in modules:
        try:
            found = importlib.util.find_spec(name) is not None
        except ModuleNotFoundError as error:  # a dotted name's parent is missing
            raise ImportError(message, name=name) from error
        if not found:
            raise ImportError(message, name=name)
