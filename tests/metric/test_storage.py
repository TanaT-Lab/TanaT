#!/usr/bin/env python3
"""
Tests: StorageOptions, compute_metric_config, open_or_create_matrix, save_matrix_metadata.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
from syrupy.assertion import SnapshotAssertion

from tanat.metric._storage import (
    StorageOptions,
    compute_metric_config,
    open_or_create_matrix,
    save_matrix_metadata,
    save_progress,
)
from tanat.metric.sequence import LinearPairwiseSequenceMetric
from tanat.metric.trajectory import AggregationTrajectoryMetric

# ---------------------------------------------------------------------------
# StorageOptions
# ---------------------------------------------------------------------------


class TestStorageOptions:
    """Construction and defaults."""

    def test_default_values(self) -> None:
        """Defaults: store_path=None, chunk_size=500, resume=True, dtype=float32."""
        opts = StorageOptions(store_path="./out")
        assert opts.store_path == "./out"
        assert opts.chunk_size == 500
        assert opts.resume is True
        assert opts.dtype == "float32"

    def test_store_path_accepts_path_object(self) -> None:
        """store_path accepts a Path in addition to str."""
        opts = StorageOptions(store_path=Path("./out"))
        assert opts.store_path == Path("./out")


# ---------------------------------------------------------------------------
# compute_metric_config
# ---------------------------------------------------------------------------


class TestComputeMetricConfig:
    """Config dict for cache invalidation."""

    def test_excludes_storage(self) -> None:
        """Changing storage does not change the config."""
        lp1 = LinearPairwiseSequenceMetric(store_path="./a")
        lp2 = LinearPairwiseSequenceMetric(store_path="./b")
        assert compute_metric_config(lp1) == compute_metric_config(lp2)

    def test_includes_metric_params(self) -> None:
        """Changing agg_fun changes the config."""
        lp1 = LinearPairwiseSequenceMetric(agg_fun="mean")
        lp2 = LinearPairwiseSequenceMetric(agg_fun="sum")
        assert compute_metric_config(lp1) != compute_metric_config(lp2)

    def test_json_round_trip(self) -> None:
        """Config survives a JSON serialization round-trip."""
        config = compute_metric_config(LinearPairwiseSequenceMetric())
        assert json.loads(json.dumps(config)) == config

    def test_config_snapshot(self, snapshot: SnapshotAssertion) -> None:
        """Config structure matches snapshot (regression guard)."""
        lp = LinearPairwiseSequenceMetric(agg_fun="sum", padding_penalty=0.5)
        assert compute_metric_config(lp) == snapshot


# ---------------------------------------------------------------------------
# open_or_create_matrix
# ---------------------------------------------------------------------------


class TestOpenOrCreateMatrix:
    """Memmap creation, resume, and invalidation logic."""

    _IDS = ["seq-0", "seq-1", "seq-2"]
    _CONFIG = {"type": "linearpairwise", "settings": {"agg_fun": "mean"}}

    def test_creates_fresh_matrix(self, tmp_path) -> None:
        """New directory → NaN-filled memmap + metadata.json."""
        storage = StorageOptions(store_path=str(tmp_path), chunk_size=10)
        mm, is_resuming, completed, is_complete = open_or_create_matrix(
            storage, 3, self._IDS, self._CONFIG
        )
        assert mm.shape == (3, 3)
        assert not is_resuming
        assert completed == 0
        assert not is_complete
        assert np.all(np.isnan(mm))
        assert (tmp_path / "metadata.json").exists()

    def test_reopens_existing(self, tmp_path) -> None:
        """Existing valid matrix with same config → reopen, is_resuming=True."""
        storage = StorageOptions(store_path=str(tmp_path))
        mm1, _, _, _ = open_or_create_matrix(storage, 3, self._IDS, self._CONFIG)
        mm1[0, 1] = 0.42
        mm1.flush()
        save_progress(storage, completed_chunks=1, status="computing")

        mm2, is_resuming, completed, is_complete = open_or_create_matrix(
            storage, 3, self._IDS, self._CONFIG
        )
        assert is_resuming
        assert completed == 1
        assert not is_complete
        assert mm2[0, 1] == pytest.approx(0.42)  # preserved

    def test_config_mismatch_wipes(self, tmp_path) -> None:
        """Different metric_config → delete and recreate."""
        storage = StorageOptions(store_path=str(tmp_path))
        mm1, _, _, _ = open_or_create_matrix(storage, 3, self._IDS, self._CONFIG)
        mm1[0, 1] = 0.42
        mm1.flush()
        save_progress(storage, completed_chunks=1)

        other_config = {**self._CONFIG, "settings": {"agg_fun": "sum"}}
        mm2, is_resuming, completed, is_complete = open_or_create_matrix(
            storage, 3, self._IDS, other_config
        )
        assert not is_resuming
        assert completed == 0
        assert not is_complete
        assert np.all(np.isnan(mm2))

    def test_resume_false_wipes(self, tmp_path) -> None:
        """resume=False → always delete and recreate."""
        storage = StorageOptions(store_path=str(tmp_path), resume=False)
        mm1, _, _, _ = open_or_create_matrix(storage, 3, self._IDS, self._CONFIG)
        mm1[0, 1] = 0.42
        mm1.flush()
        save_progress(storage, completed_chunks=1)

        mm2, is_resuming, completed, is_complete = open_or_create_matrix(
            storage, 3, self._IDS, self._CONFIG
        )
        assert not is_resuming
        assert completed == 0
        assert not is_complete
        assert np.all(np.isnan(mm2))

    def _store_matrix(self, storage: StorageOptions) -> None:
        """Write a matrix and progress for ``_IDS`` so that files exist on disk."""
        mm, _, _, _ = open_or_create_matrix(storage, 3, self._IDS, self._CONFIG)
        mm[0, 1] = 0.42
        mm.flush()
        save_progress(storage, completed_chunks=1)

    @staticmethod
    def _snapshot_files(path: Path) -> dict[str, bytes]:
        """Return the raw bytes of the three storage files."""
        return {
            name: (path / name).read_bytes()
            for name in ("matrix.dat", "metadata.json", "progress.json")
        }

    def test_ids_mismatch_raises(self, tmp_path) -> None:
        """Stored ids [a, b, c] with resume=True and ids [a, b] → ValueError, files untouched."""
        storage = StorageOptions(store_path=str(tmp_path))
        self._store_matrix(storage)
        before = self._snapshot_files(tmp_path)

        with pytest.raises(ValueError, match=re.escape(str(tmp_path))):
            open_or_create_matrix(storage, 2, self._IDS[:2], self._CONFIG)

        assert self._snapshot_files(tmp_path) == before

    def test_ids_order_mismatch_raises(self, tmp_path) -> None:
        """Same ids in another order with resume=True → ValueError (order-sensitive)."""
        storage = StorageOptions(store_path=str(tmp_path))
        self._store_matrix(storage)
        before = self._snapshot_files(tmp_path)

        reordered = list(reversed(self._IDS))
        with pytest.raises(ValueError):
            open_or_create_matrix(storage, 3, reordered, self._CONFIG)

        assert self._snapshot_files(tmp_path) == before

    def test_shape_mismatch_raises(self, tmp_path) -> None:
        """Stored shape differs from n with the same ids and resume=True → ValueError."""
        storage = StorageOptions(store_path=str(tmp_path))
        self._store_matrix(storage)
        meta_path = tmp_path / "metadata.json"
        meta = json.loads(meta_path.read_text())
        meta["shape"] = [5, 5]
        meta_path.write_text(json.dumps(meta))
        before = self._snapshot_files(tmp_path)

        with pytest.raises(ValueError, match=re.escape(str(tmp_path))):
            open_or_create_matrix(storage, 3, self._IDS, self._CONFIG)

        assert self._snapshot_files(tmp_path) == before

    def test_ids_mismatch_resume_false_recreates(self, tmp_path) -> None:
        """Ids differ with resume=False → fresh matrix for the new ids, no error."""
        storage = StorageOptions(store_path=str(tmp_path), resume=False)
        self._store_matrix(storage)

        new_ids = ["a", "b", "c"]
        mm, is_resuming, completed, is_complete = open_or_create_matrix(
            storage, 3, new_ids, self._CONFIG
        )
        assert not is_resuming
        assert completed == 0
        assert not is_complete
        assert np.all(np.isnan(mm))
        assert json.loads((tmp_path / "metadata.json").read_text())["ids"] == new_ids

    def test_ids_mismatch_then_resume_false_overwrites_on_resume_true(
        self, tmp_path
    ) -> None:
        """After an explicit resume=False overwrite, the new ids resume normally."""
        self._store_matrix(StorageOptions(store_path=str(tmp_path)))
        new_ids = ["a", "b", "c"]
        open_or_create_matrix(
            StorageOptions(store_path=str(tmp_path), resume=False),
            3,
            new_ids,
            self._CONFIG,
        )
        _, is_resuming, _, _ = open_or_create_matrix(
            StorageOptions(store_path=str(tmp_path)), 3, new_ids, self._CONFIG
        )
        assert is_resuming

    def test_accepts_path_object(self, tmp_path) -> None:
        """store_path as Path object works (resolve_path handles it)."""
        storage = StorageOptions(store_path=tmp_path / "sub")
        mm, is_resuming, completed, is_complete = open_or_create_matrix(
            storage, 3, self._IDS, self._CONFIG
        )
        assert mm.shape == (3, 3)
        assert not is_resuming
        assert not is_complete
        assert (tmp_path / "sub" / "metadata.json").exists()

    def test_corrupted_metadata_creates_fresh(self, tmp_path) -> None:
        """Corrupted metadata.json (invalid JSON) -> fresh matrix."""
        storage = StorageOptions(store_path=str(tmp_path))
        (tmp_path / "metadata.json").write_text("{invalid json")

        mm, is_resuming, completed, is_complete = open_or_create_matrix(
            storage, 3, self._IDS, self._CONFIG
        )
        assert not is_resuming
        assert completed == 0
        assert not is_complete
        assert np.all(np.isnan(mm))

    def test_is_complete_when_status_complete(self, tmp_path) -> None:
        """status='complete' in progress.json → is_complete=True."""
        storage = StorageOptions(store_path=str(tmp_path))
        mm1, _, _, _ = open_or_create_matrix(storage, 3, self._IDS, self._CONFIG)
        mm1.flush()
        save_progress(storage, completed_chunks=3, status="complete")

        mm2, is_resuming, completed, is_complete = open_or_create_matrix(
            storage, 3, self._IDS, self._CONFIG
        )
        assert is_resuming
        assert completed == 3
        assert is_complete


# ---------------------------------------------------------------------------
# save_matrix_metadata
# ---------------------------------------------------------------------------


class TestSaveMatrixMetadata:
    """Metadata persistence (written once)."""

    def test_metadata_snapshot(self, tmp_path, snapshot: SnapshotAssertion) -> None:
        """metadata.json structure matches snapshot."""
        storage = StorageOptions(store_path=str(tmp_path), chunk_size=100)
        ids = ["a", "b"]
        config = {"type": "linearpairwise", "settings": {"agg_fun": "mean"}}
        save_matrix_metadata(storage, ids, config)

        meta = json.loads((tmp_path / "metadata.json").read_text())
        meta.pop("ids", None)
        assert meta == snapshot


# ---------------------------------------------------------------------------
# save_progress
# ---------------------------------------------------------------------------


class TestSaveProgress:
    """Progress persistence (written per chunk, ~200 bytes)."""

    def test_progress_written(self, tmp_path) -> None:
        """progress.json contains completed_chunks and status."""
        storage = StorageOptions(store_path=str(tmp_path))
        save_progress(storage, completed_chunks=2, status="computing")
        prog = json.loads((tmp_path / "progress.json").read_text())
        assert prog["completed_chunks"] == 2
        assert prog["status"] == "computing"

    def test_progress_complete(self, tmp_path) -> None:
        """Final save sets status to complete."""
        storage = StorageOptions(store_path=str(tmp_path))
        save_progress(storage, completed_chunks=3, status="complete")
        prog = json.loads((tmp_path / "progress.json").read_text())
        assert prog["status"] == "complete"


# ---------------------------------------------------------------------------
# End-to-end: compute_matrix on a store_path shared by two pools
# ---------------------------------------------------------------------------


class TestStoreIdentityEndToEnd:
    """Reusing a store_path for a pool with different ids must not wipe the first matrix."""

    def test_trajectory_metric_raises_on_subset(
        self, small_traj_pool, tmp_path
    ) -> None:
        """compute_matrix(pool) then compute_matrix(subset) with resume=True → ValueError."""
        metric = AggregationTrajectoryMetric(
            sequence_metrics={"events": "linearpairwise"}
        )
        ids = list(small_traj_pool.unique_ids)
        metric.compute_matrix(small_traj_pool, store_path=str(tmp_path))
        before = (tmp_path / "matrix.dat").read_bytes()

        sub = small_traj_pool.subset(ids[:5])
        with pytest.raises(ValueError, match=re.escape(str(tmp_path))):
            metric.compute_matrix(sub, store_path=str(tmp_path))

        assert (tmp_path / "matrix.dat").read_bytes() == before

    def test_sequence_metric_raises_on_subset(self, cat_pool, tmp_path) -> None:
        """Sequence metric: compute_matrix(pool) then compute_matrix(subset) → ValueError."""
        metric = LinearPairwiseSequenceMetric()
        ids = list(cat_pool.unique_ids)
        metric.compute_matrix(cat_pool, store_path=str(tmp_path))
        before = (tmp_path / "matrix.dat").read_bytes()

        sub = cat_pool.subset(ids[:5])
        with pytest.raises(ValueError, match=re.escape(str(tmp_path))):
            metric.compute_matrix(sub, store_path=str(tmp_path))

        assert (tmp_path / "matrix.dat").read_bytes() == before
