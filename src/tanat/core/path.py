#!/usr/bin/env python3
"""
Path resolution utilities
"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from ..store.base.ephemeral import ephemeral_store_dir
from .context import get_workspace


def resolve_path(path_or_name: str | Path) -> Path:
    """
    Resolve a path or workspace name to an absolute Path object.
    """
    if not isinstance(path_or_name, (str, Path)):
        raise TypeError(f"Expected a string or Path, got {type(path_or_name).__name__}")

    if isinstance(path_or_name, Path) or "/" in path_or_name or "\\" in path_or_name:
        return Path(path_or_name).expanduser().resolve()

    return get_workspace().get_store_path(path_or_name)


@contextmanager
def store_location(store_name: str | None, kind: str) -> Iterator[str]:
    """Yields where to build a store: store_name, or an ephemeral dir kept alive for the block."""
    if store_name:
        yield store_name
    else:
        tmp = ephemeral_store_dir(kind, get_workspace().tmp_dir)
        yield tmp.name
