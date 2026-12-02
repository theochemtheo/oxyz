"""Check optional dependencies are installed, or defer importing a module."""

from __future__ import annotations

import importlib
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


class Deferred:
    """A module imported at its first attribute access.

    Stands in for the module in a lazily evaluated type alias, so defining the
    alias imports nothing and expanding it imports the module.
    """

    __slots__ = ("_name",)

    def __init__(self, name: str) -> None:
        self._name = name

    def __getattr__(self, attribute: str) -> object:
        return getattr(importlib.import_module(self._name), attribute)
