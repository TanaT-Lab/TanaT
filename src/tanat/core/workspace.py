#!/usr/bin/env python3
"""
Workspace class.
"""

from pathlib import Path
import atexit
import shutil
import weakref
from uuid import uuid4

from . import registry as _registry
from ..store.factory import StoreFactory

# Name of the workspace subdirectory holding ephemeral (quick-build) stores.
# It is not a store: ``list_stores()`` skips it.
TMP_DIRNAME = "tmp"


class Workspace:
    """Workspace class to manage directory for data storage."""

    def __init__(self, root_path: str):
        self.root = Path(root_path).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def tmp_dir(self) -> Path:
        """Directory holding ephemeral stores (``<root>/tmp``)."""
        return self.root / TMP_DIRNAME

    def get_store_path(self, store_name: str) -> Path:
        """Returns the full path for a given store name."""
        return self.root / store_name

    def new_ephemeral_store_path(self, kind: str) -> Path:
        """Returns a fresh, unused ephemeral store path under ``<root>/tmp/``.

        Args:
            kind: Short label for the store kind (e.g. ``"event"``), used in
                the generated directory name ``_quick_<kind>_<hex8>``.
        """
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        return self.tmp_dir / f"_quick_{kind}_{uuid4().hex[:8]}"

    def list_stores(self) -> list[str]:
        """Lists all store names in the workspace (``tmp`` excluded)."""
        return [
            p.name
            for p in self.root.iterdir()
            if p.is_dir() and p.name != TMP_DIRNAME
        ]

    def clear(self):
        """Clears the workspace by removing all files and directories."""
        for path in self.root.iterdir():
            if path.is_file() or path.is_symlink():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)

    def clear_tmp(self):
        """
        Remove all virtual (tmp) contexts from every store.

        Use this to reclaim disk space after crashes or interrupted
        sessions that left orphan virtual contexts behind.

        Also removes ``<root>/tmp/`` (ephemeral stores left behind by a crash).

        .. warning::
            Only call when **no** Pool is actively using virtual features.
        """
        for store_name in self.list_stores():
            tmp_dir = self.get_store_path(store_name) / "tmp"
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
        if self.tmp_dir.exists():
            shutil.rmtree(self.tmp_dir)

    def __getitem__(self, store_name: str):
        """Allows access to stores via workspace[store_name]."""
        store_path = self.get_store_path(store_name)
        manifest = StoreFactory.load_core(StoreFactory.get_core_path(store_path))
        container_type = manifest.get("container", "sequence")
        return _registry.build_pool(container_type, store_path)

    def __repr__(self):
        n_stores = len(self.list_stores())
        return (
            f"TanaT Workspace\n"
            f"∟ Root: {self.root}\n"
            f"∟ Content: {n_stores} stores detected"
        )


def new_ephemeral_store(kind: str) -> Path:
    """Returns a fresh ephemeral store path in the active workspace's ``tmp/``.

    Used by the quick-build shortcuts when no ``store_name`` is given.
    """
    # Local import: ``context`` imports this module at load time.
    from .context import get_workspace

    return get_workspace().new_ephemeral_store_path(kind)


def remove_store_on_collect(owner, store_path: Path) -> None:
    """Deletes *store_path* once *owner* (a pool) and its store are no longer used.

    The finalizer is registered on the pool's store object, not on the pool:
    views derived from the pool (``subset``, ``copy``, ...) share that store
    object, so the directory outlives the pool while such a view is alive.
    Uses ``weakref.finalize`` (not ``__del__``), as in the pool classes.
    """
    # Register the interpreter-exit marker *after* weakref's own ``_exitfunc``
    # (registered on the first ``weakref.finalize`` call, i.e. while the pool
    # was constructed): atexit runs in LIFO order, so this handler runs first
    # and the finalizers that follow see ``_EXITING`` already set.
    _register_exit_marker()
    weakref.finalize(
        owner._store,  # pylint: disable=protected-access
        _remove_store_dir,
        str(store_path),
        weakref.ref(owner),
    )


def _remove_store_dir(store_path: str, owner_ref: weakref.ref) -> None:
    """Removes *store_path* unless its owner pool is still alive.

    The store object outlives the pool when a derived view (``subset``,
    ``copy``, ``save(destination=...)`` redirect) still references it; the
    owner-aliveness check keeps the directory in all those cases, trading a
    possible leftover in ``<root>/tmp/`` (reclaimed by :meth:`Workspace.clear_tmp`)
    for never deleting a store that is still in use.  At interpreter exit the
    directory is always removed, since every remaining pool is being torn down.
    """
    if _EXITING or owner_ref() is None:
        shutil.rmtree(store_path, ignore_errors=True)


_EXITING = False
_EXIT_MARKER_REGISTERED = False


def _mark_exiting() -> None:
    global _EXITING  # pylint: disable=global-statement
    _EXITING = True


def _register_exit_marker() -> None:
    """Registers the interpreter-exit marker exactly once (see call site)."""
    global _EXIT_MARKER_REGISTERED  # pylint: disable=global-statement
    if not _EXIT_MARKER_REGISTERED:
        _EXIT_MARKER_REGISTERED = True
        atexit.register(_mark_exiting)
