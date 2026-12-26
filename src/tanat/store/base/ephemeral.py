#!/usr/bin/env python3
"""
Ephemeral store directories, deleted once no store object opened on them is alive.

A store created without a name is built in a :class:`tempfile.TemporaryDirectory`
handle. The handle is registered here by resolved path. Every store object
opened on that path (pool, view, reopened sub-store) keeps a strong reference
to the handle, so the directory is removed only when the last of them is
garbage-collected, or at interpreter exit.
"""

from __future__ import annotations

import tempfile
import weakref
from pathlib import Path

# Resolved store path -> live handle. Entries vanish with their handle.
_HANDLES: weakref.WeakValueDictionary = weakref.WeakValueDictionary()


def new_ephemeral_store(kind: str, parent: Path) -> tempfile.TemporaryDirectory:
    """Creates an ephemeral store directory under *parent* and registers it.

    The caller keeps the returned handle alive until the store is built and
    opened. The directory is named ``_quick_<kind>_<random>``.

    Args:
        kind: Short label for the store kind (e.g. ``"event"``).
        parent: Directory that will hold the store. Created if missing.

    Returns:
        The handle. Its ``name`` attribute is the store directory path.

    Examples::

        tmp = new_ephemeral_store("event", ws.tmp_dir)
        store_path = builder.build(tmp.name, exist_ok=True)
    """
    parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.TemporaryDirectory(
        prefix=f"_quick_{kind}_",
        dir=parent,
        ignore_cleanup_errors=True,
    )
    _HANDLES[_key(handle.name)] = handle
    return handle


def lookup_ephemeral_store(root_path: Path) -> tempfile.TemporaryDirectory | None:
    """Returns the live handle registered for *root_path*, or ``None``.

    Args:
        root_path: Store directory to look up.
    """
    return _HANDLES.get(_key(root_path))


def _key(path: str | Path) -> str:
    """Normalises *path* so that equal directories give equal keys."""
    return str(Path(path).resolve())
