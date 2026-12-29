#!/usr/bin/env python3
"""
Tests: Workspace ephemeral storage (``<root>/tmp``) and store listing.
"""

from __future__ import annotations

import gc
from pathlib import Path

import pytest

from tanat import get_workspace, set_workspace
from tanat.core import context
from tanat.core.path import store_location
from tanat.core.workspace import Workspace


@pytest.fixture()
def ws(tmp_path: Path):
    """Activate a fresh workspace in *tmp_path*; restore the previous one after."""
    previous = context._active_ws  # pylint: disable=protected-access
    set_workspace(str(tmp_path / "ws"))
    try:
        yield get_workspace()
    finally:
        context.set_active_ws_instance(previous)


def _make_store(ws: Workspace, name: str) -> Path:
    """Create a directory that looks like a store under the workspace root."""
    path = ws.get_store_path(name)
    path.mkdir(parents=True)
    return path


class TestListStores:
    """list_stores() reports stores and never the ``tmp`` directory."""

    def test_tmp_is_not_listed(self, ws: Workspace) -> None:
        """``tmp`` is skipped even when it exists."""
        _make_store(ws, "my_store")
        ws.tmp_dir.mkdir()
        assert ws.tmp_dir.is_dir()
        assert ws.list_stores() == ["my_store"]

    def test_empty_workspace_lists_nothing(self, ws: Workspace) -> None:
        """A workspace without stores lists nothing."""
        assert ws.list_stores() == []


class TestClearTmp:
    """clear_tmp() removes ``<root>/tmp`` and per-store ``tmp`` directories."""

    def test_removes_root_tmp(self, ws: Workspace) -> None:
        """Leftover ephemeral stores under ``<root>/tmp`` are removed."""
        leftover = ws.tmp_dir / "_quick_event_leftover"
        leftover.mkdir(parents=True)
        (leftover / "data.bin").write_text("x")

        ws.clear_tmp()

        assert not ws.tmp_dir.exists()

    def test_removes_per_store_tmp(self, ws: Workspace) -> None:
        """Per-store ``tmp`` directories are still removed, stores are kept."""
        store = _make_store(ws, "my_store")
        (store / "tmp").mkdir()
        (store / "tmp" / "virtual.bin").write_text("x")

        ws.clear_tmp()

        assert not (store / "tmp").exists()
        assert store.is_dir()
        assert ws.list_stores() == ["my_store"]

    def test_no_tmp_is_a_noop(self, ws: Workspace) -> None:
        """clear_tmp() on a workspace without ``tmp`` does not fail."""
        _make_store(ws, "my_store")
        ws.clear_tmp()
        assert ws.list_stores() == ["my_store"]


class TestStoreLocation:
    """store_location() yields the given name, or an ephemeral dir for the block."""

    def test_named_yields_name_and_creates_nothing(self, ws: Workspace) -> None:
        """A store name is yielded as is; no directory is created."""
        with store_location("my_store", "event") as location:
            assert location == "my_store"
        assert not ws.tmp_dir.exists()

    def test_unnamed_is_alive_inside_and_removed_after(self, ws: Workspace) -> None:
        """Without a name, a dir under ``<root>/tmp`` exists in the block, then goes."""
        with store_location(None, "event") as location:
            path = Path(location)
            assert path.parent == ws.tmp_dir
            assert path.is_dir()
        gc.collect()
        assert not path.exists()
