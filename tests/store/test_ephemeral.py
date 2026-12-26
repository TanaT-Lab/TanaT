#!/usr/bin/env python3
"""
Tests: ephemeral store directories and their lifetime through store objects.
"""

from __future__ import annotations

import gc
from pathlib import Path

import polars as pl

from tanat.sequence.type.event.pool import EventSequencePool
from tanat.store.base.ephemeral import lookup_ephemeral_store, new_ephemeral_store
from tanat.store.sequence.store import SequenceStore


def _build_event_store(path: str) -> None:
    """Writes a small event store at *path*."""
    df = pl.DataFrame(
        {
            "id": [1, 1, 2],
            "t": ["2020-01-01", "2020-02-01", "2020-03-01"],
            "v": [1, 2, 3],
        }
    ).with_columns(pl.col("t").str.to_date())
    (
        EventSequencePool.builder()
        .add_dataframe(df, id_column="id", time_column="t", features=["v"])
        .build(path, exist_ok=True)
    )


class TestNewEphemeralStore:
    """new_ephemeral_store() creates a named, registered directory."""

    def test_directory_is_under_parent_with_prefix(self, tmp_path: Path) -> None:
        """The store directory sits directly under *parent* as ``_quick_<kind>_*``."""
        parent = tmp_path / "tmp"
        handle = new_ephemeral_store("event", parent)
        path = Path(handle.name)
        assert path.parent == parent
        assert path.name.startswith("_quick_event_")
        assert path.is_dir()

    def test_parent_is_created(self, tmp_path: Path) -> None:
        """A missing parent directory is created."""
        parent = tmp_path / "a" / "b"
        new_ephemeral_store("state", parent)
        assert parent.is_dir()

    def test_names_are_unique(self, tmp_path: Path) -> None:
        """Successive calls never return the same directory."""
        handles = [new_ephemeral_store("state", tmp_path) for _ in range(20)]
        assert len({h.name for h in handles}) == 20


class TestLookup:
    """lookup_ephemeral_store() finds the live handle by resolved path."""

    def test_returns_registered_handle(self, tmp_path: Path) -> None:
        """The handle is found through its path, also when given as a relative path."""
        handle = new_ephemeral_store("event", tmp_path)
        assert lookup_ephemeral_store(Path(handle.name)) is handle
        assert lookup_ephemeral_store(Path(handle.name) / "..") is None

    def test_unknown_path_gives_none(self, tmp_path: Path) -> None:
        """A path that was not created as ephemeral is not registered."""
        assert lookup_ephemeral_store(tmp_path / "persistent") is None

    def test_entry_vanishes_with_handle(self, tmp_path: Path) -> None:
        """Once the handle is collected, the path is no longer registered."""
        handle = new_ephemeral_store("event", tmp_path)
        name = handle.name
        handle.cleanup()
        del handle
        gc.collect()
        assert lookup_ephemeral_store(Path(name)) is None


class TestStoreLifetime:
    """The directory lives as long as a store object opened on it."""

    def test_store_object_keeps_directory_alive(self, tmp_path: Path) -> None:
        """A store opened by path holds the handle until it is collected."""
        handle = new_ephemeral_store("event", tmp_path)
        store_path = Path(handle.name)
        _build_event_store(handle.name)

        store = SequenceStore(root_path=store_path)
        assert store._ephemeral is handle  # pylint: disable=protected-access

        del handle
        gc.collect()
        assert store_path.is_dir()
        assert len(store.main_index.collect()) == 2

        del store
        gc.collect()
        assert not store_path.exists()

    def test_persistent_store_has_no_handle(self, tmp_path: Path) -> None:
        """A store outside any ephemeral directory holds no handle."""
        store_path = tmp_path / "persistent"
        _build_event_store(str(store_path))

        store = SequenceStore(root_path=store_path)
        assert store._ephemeral is None  # pylint: disable=protected-access
        del store
        gc.collect()
        assert store_path.is_dir()
