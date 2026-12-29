#!/usr/bin/env python3
"""
Tests: AggregationTrajectoryMetric
"""

from __future__ import annotations
import json

import numpy as np
import polars as pl
import pytest
from syrupy.assertion import SnapshotAssertion

from tanat.metric.sequence import SequenceMetric, LinearPairwiseSequenceMetric
from tanat.metric.trajectory import (
    TrajectoryMetric,
    AggregationTrajectoryMetric,
)
from tanat.metric.matrix import DistanceMatrix


def _permute_static_rows(monkeypatch, pool, permute) -> None:
    """Make ``pool.static_data`` return its polars rows permuted by *permute*.

    The store always hands static rows back in ``unique_ids`` order, so the
    realignment in ``_static_positions`` would otherwise see the identity.
    Only the pool instance is patched; scalar calls read each trajectory's
    own static data and keep the true values.
    """
    real_static_data = pool.static_data

    def static_data(features=None, fmt="pandas", use_arrow=True):
        frame = real_static_data(features=features, fmt="polars", use_arrow=use_arrow)
        if frame is None:
            return None
        frame = permute(frame)
        return frame if fmt == "polars" else frame.to_pandas()

    monkeypatch.setattr(pool, "static_data", static_data)


def _reverse(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.reverse()


def _rotate(frame: pl.DataFrame, k: int) -> pl.DataFrame:
    return pl.concat([frame[k:], frame[:k]])


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestValidation:
    """Type-checking of pool and trajectory arguments."""

    def test_compute_matrix_rejects_non_traj_pool(self) -> None:
        """compute_matrix raises TypeError for non-TrajectoryPool."""
        agg = AggregationTrajectoryMetric()
        with pytest.raises(TypeError, match="TrajectoryPool"):
            agg.compute_matrix("not a pool")

    def test_call_rejects_non_trajectory(self, traj_pair) -> None:
        """__call__ raises TypeError if an argument is not a Trajectory."""
        agg = AggregationTrajectoryMetric()
        traj_a, _ = traj_pair
        with pytest.raises(TypeError, match="traj_b"):
            agg(traj_a, "not a trajectory")

        # bis repetita
        _, traj_b = traj_pair
        with pytest.raises(TypeError, match="traj_a"):
            agg("not a trajectory", traj_b)

    def test_no_settings_error(self, traj_pair) -> None:
        """no sequence metrics leads to an error."""
        agg = AggregationTrajectoryMetric()
        traj_a, traj_b = traj_pair
        with pytest.raises(ValueError, match="Undefined"):
            agg(traj_a, traj_b)


class TestSinglePair:
    """Single-pair distance."""

    def test_no_common_aliases_raises(self, disjoint_alias_traj_pool) -> None:
        """Trajectories with no shared alias raise ValueError.

        In ``disjoint_alias_traj_pool``: ID 1 lives only in ``'events'``,
        ID 11 only in ``'intervals'`` → empty intersection → :exc:`ValueError`.
        """
        agg = AggregationTrajectoryMetric(
            sequence_metrics={
                "events": "linearpairwise",
            }
        )
        with pytest.raises(ValueError, match="no common sequence aliases"):
            agg(disjoint_alias_traj_pool[1], disjoint_alias_traj_pool[11])

    def test_sum_with_weights_is_weighted_sum(self, traj_pair, sequence_metric) -> None:
        """agg_fun='sum' + weights produces a weighted sum (np.dot), not a weighted mean."""
        traj_a, traj_b = traj_pair
        aliases = sorted(set(traj_a) & set(traj_b))

        if len(aliases) < 2:
            pytest.skip("Need at least 2 common aliases")

        w = {a: float(i + 1) for i, a in enumerate(aliases)}
        seq_metrics = {a: sequence_metric for a in aliases}
        agg = AggregationTrajectoryMetric(
            sequence_metrics=seq_metrics,
            agg_fun="sum",
            weights=w,
        )

        # Compute expected weighted sum manually
        per_alias = [sequence_metric(traj_a[a], traj_b[a]) for a in aliases]
        weights_list = [w.get(a, 1.0) for a in aliases]
        expected = float(np.dot(per_alias, weights_list))

        assert agg(traj_a, traj_b) == pytest.approx(expected, abs=1e-5)

    def test_empty_trajectories(self, empty_traj_pool, sequence_metric) -> None:
        """Two trajectories with all empty sequences → nan or 0."""
        agg = AggregationTrajectoryMetric(sequence_metrics={"events": sequence_metric})
        ids = empty_traj_pool.unique_ids
        d = agg(empty_traj_pool[ids[0]], empty_traj_pool[ids[1]])
        assert d == 0.0 or np.isnan(d)


# ---------------------------------------------------------------------------
# Compute matrix
# ---------------------------------------------------------------------------


class TestComputeMatrix:
    """Full pairwise matrix."""

    def test_returns_distance_matrix(self, small_traj_pool, sequence_metric) -> None:
        """compute_matrix() returns a DistanceMatrix instance."""
        agg = AggregationTrajectoryMetric(sequence_metrics={"events": sequence_metric})
        dm = agg.compute_matrix(small_traj_pool)
        assert isinstance(dm, DistanceMatrix)

    def test_returns_distance_matrix_from_two(
        self, small_traj_pool, sequence_metric
    ) -> None:
        """compute_matrix() returns a DistanceMatrix instance."""
        agg = AggregationTrajectoryMetric(
            sequence_metrics={"events": sequence_metric, "intervals": sequence_metric}
        )
        dm = agg.compute_matrix(small_traj_pool)
        assert isinstance(dm, DistanceMatrix)

    def test_shape_and_ids_match(self, small_traj_pool, sequence_metric) -> None:
        """Returned matrix is (n × n) and ids match pool.unique_ids."""
        agg = AggregationTrajectoryMetric(sequence_metrics={"events": sequence_metric})
        dm = agg.compute_matrix(small_traj_pool)
        n = len(small_traj_pool)
        assert dm.shape == (n, n)
        assert dm.ids == small_traj_pool.unique_ids

    def test_single_trajectory_pool(self, small_traj_pool, sequence_metric) -> None:
        """Pool with 1 trajectory → 1×1 matrix with a zero."""
        sub = small_traj_pool.subset(small_traj_pool.unique_ids[:1])
        agg = AggregationTrajectoryMetric(sequence_metrics={"events": sequence_metric})
        dm = agg.compute_matrix(sub)
        assert dm.shape == (1, 1)

    def test_consistency_single_pair_vs_matrix(
        self, small_traj_pool, sequence_metric
    ) -> None:
        """dm[i,j] must equal agg(traj_i, traj_j) for a few pairs."""
        agg = AggregationTrajectoryMetric(sequence_metrics={"events": sequence_metric})
        ids = small_traj_pool.unique_ids[:4]
        sub = small_traj_pool.subset(ids)
        dm = agg.compute_matrix(sub)
        arr = dm.to_numpy()

        for i, id_i in enumerate(ids):
            for j, id_j in enumerate(ids):
                if i == j:
                    continue
                expected = agg(sub[id_i], sub[id_j])
                assert arr[i, j] == pytest.approx(expected, abs=1e-5), (
                    f"Mismatch at ({i},{j}): matrix={arr[i, j]:.4f}, direct={expected:.4f}"
                )

    def test_matrix_values_snapshot(
        self, small_traj_pool, sequence_metric, snapshot: SnapshotAssertion
    ) -> None:
        """Full distance matrix matches snapshot (regression guard)."""
        agg = AggregationTrajectoryMetric(sequence_metrics={"events": sequence_metric})
        dm = agg.compute_matrix(small_traj_pool)
        assert snapshot == dm.to_frame("polars").with_columns(pl.exclude("id").round(4))

    def test_compute_matrix_nan_on_disjoint_aliases(
        self, disjoint_alias_traj_pool, sequence_metric
    ) -> None:
        """compute_matrix inserts nan for pairs with no common alias.

        In ``disjoint_alias_traj_pool``: ID 1 is events-only, ID 11 is
        intervals-only → the cell ``(id1, id11)`` must be ``nan`` (not a
        ``ValueError``).  ID 1 and ID 6 share ``"events"`` → finite.
        """
        agg = AggregationTrajectoryMetric(
            sequence_metrics={
                "events": sequence_metric,
                "states": sequence_metric,
                "intervals": sequence_metric,
            }
        )
        dm = agg.compute_matrix(disjoint_alias_traj_pool)
        arr = dm.to_numpy()
        ids = list(dm.ids)

        idx_1 = ids.index(1)
        idx_11 = ids.index(11)
        idx_6 = ids.index(6)

        assert np.isnan(arr[idx_1, idx_11]), (
            "Expected nan for ID 1 vs 11 (no common alias)"
        )
        assert np.isnan(arr[idx_11, idx_1]), (
            "Expected nan for ID 11 vs 1 (no common alias)"
        )
        assert not np.isnan(arr[idx_1, idx_6]), (
            "ID 1 and 6 share 'events': should be finite"
        )

    def test_mixed_matrix_snapshot(
        self, mixed_traj_pool, sequence_metric, snapshot: SnapshotAssertion
    ) -> None:
        """Distance matrix on a mixed pool (empty + non-empty trajectories) matches snapshot."""
        agg = AggregationTrajectoryMetric(sequence_metrics={"events": sequence_metric})
        dm = agg.compute_matrix(mixed_traj_pool)
        assert snapshot == dm.to_frame("polars").with_columns(pl.exclude("id").round(4))


# ---------------------------------------------------------------------------
# Registry resolution
# ---------------------------------------------------------------------------


class TestRegistryResolution:
    """String → SequenceMetric auto-resolution via Pydantic + Registrable."""

    def test_string_sequence_metrics_resolved(self) -> None:
        """sequence_metrics={'events': 'linearpairwise'} → resolved per alias."""
        agg = AggregationTrajectoryMetric(sequence_metrics={"events": "linearpairwise"})
        assert isinstance(agg.settings.sequence_metrics["events"], SequenceMetric)

    def test_get_registered(self) -> None:
        """TrajectoryMetric.get_registered('aggregation') → AggregationTrajectoryMetric."""
        cls = TrajectoryMetric.get_registered("aggregation")
        assert cls is AggregationTrajectoryMetric


# ---------------------------------------------------------------------------
# Config round-trip
# ---------------------------------------------------------------------------


class TestConfigRoundtrip:
    """Serialization round-trips and registry dispatch."""

    def test_to_config_type(self) -> None:
        """to_config() sets type='aggregation'."""
        agg = AggregationTrajectoryMetric()
        assert agg.to_config()["type"] == "aggregation"

    def test_from_config_roundtrip(self) -> None:
        """Settings survive a to_config / from_config round-trip."""
        agg = AggregationTrajectoryMetric(
            sequence_metrics={"events": "linearpairwise"}, agg_fun="sum"
        )
        config = agg.to_config()
        agg2 = AggregationTrajectoryMetric.from_config(config)
        assert agg2.settings.agg_fun == "sum"
        print(agg2.settings.sequence_metrics)
        assert (
            agg2.settings.sequence_metrics["events"].get_registration_name()
            == "linearpairwise"
        )

    def test_from_config_via_base_registry(self) -> None:
        """TrajectoryMetric.from_config dispatches to AggregationTrajectoryMetric."""
        config = {"type": "aggregation"}
        agg = TrajectoryMetric.from_config(config)
        assert isinstance(agg, AggregationTrajectoryMetric)

    def test_to_config_snapshot(self, snapshot: SnapshotAssertion) -> None:
        """Config dict matches snapshot (regression guard for serialization format)."""
        agg = AggregationTrajectoryMetric(agg_fun="sum")
        assert agg.to_config() == snapshot


# ---------------------------------------------------------------------------
# Memmap + chunks + resume
# ---------------------------------------------------------------------------


class TestMemmapChunked:
    """End-to-end memmap/chunked computation and resume logic."""

    def test_memmap_matches_inmemory(self, small_traj_pool, tmp_path) -> None:
        """Memmap result matches in-memory result exactly."""
        agg_mem = AggregationTrajectoryMetric(
            sequence_metrics={"events": "linearpairwise"}
        )
        agg_disk = AggregationTrajectoryMetric(
            sequence_metrics={"events": "linearpairwise"},
            store_path=str(tmp_path),
            chunk_size=3,
        )
        dm_mem = agg_mem.compute_matrix(small_traj_pool)
        dm_disk = agg_disk.compute_matrix(small_traj_pool)
        np.testing.assert_array_almost_equal(
            dm_mem.to_numpy(), dm_disk.to_numpy(), decimal=5
        )

    def test_is_memmap(self, small_traj_pool, tmp_path) -> None:
        """Result from disk path has is_memmap=True."""
        agg = AggregationTrajectoryMetric(
            sequence_metrics={"events": "linearpairwise"}, store_path=str(tmp_path)
        )
        dm = agg.compute_matrix(small_traj_pool)
        assert dm.is_memmap

    def test_resume_skips_computed_chunks(self, small_traj_pool, tmp_path) -> None:
        """Second call skips completed chunks and produces the same result."""
        agg = AggregationTrajectoryMetric(
            sequence_metrics={"events": "linearpairwise"},
            store_path=str(tmp_path),
            chunk_size=3,
        )
        dm1 = agg.compute_matrix(small_traj_pool)
        dm2 = agg.compute_matrix(small_traj_pool)  # all done → resume
        np.testing.assert_array_almost_equal(dm1.to_numpy(), dm2.to_numpy(), decimal=5)

    def test_resume_after_partial(self, small_traj_pool, tmp_path) -> None:
        """Decrement completed_chunks → resume recomputes the missing chunk."""
        agg = AggregationTrajectoryMetric(
            sequence_metrics={"events": "linearpairwise"},
            store_path=str(tmp_path),
            chunk_size=3,
        )
        dm1 = agg.compute_matrix(small_traj_pool)
        expected = dm1.to_numpy().copy()

        prog_path = tmp_path / "progress.json"
        prog = json.loads(prog_path.read_text())
        if prog["completed_chunks"] > 0:
            prog["completed_chunks"] -= 1
            prog["status"] = "computing"
            prog_path.write_text(json.dumps(prog))

        dm2 = agg.compute_matrix(small_traj_pool)
        np.testing.assert_array_almost_equal(dm2.to_numpy(), expected, decimal=5)

    def test_settings_change_forces_recompute(self, small_traj_pool, tmp_path) -> None:
        """Changing agg_fun wipes the old matrix and recomputes."""
        agg1 = AggregationTrajectoryMetric(
            sequence_metrics={
                "events": "linearpairwise",
                "intervals": "linearpairwise",
            },
            agg_fun="mean",
            store_path=str(tmp_path),
        )
        dm1 = agg1.compute_matrix(small_traj_pool)

        agg2 = AggregationTrajectoryMetric(
            sequence_metrics={
                "events": "linearpairwise",
                "intervals": "linearpairwise",
            },
            agg_fun="sum",
            store_path=str(tmp_path),
        )
        dm2 = agg2.compute_matrix(small_traj_pool)

        if np.any(dm1.to_numpy() > 0):
            assert not np.allclose(dm1.to_numpy(), dm2.to_numpy())

    def test_metadata_and_progress_written(self, small_traj_pool, tmp_path) -> None:
        """metadata.json and progress.json are present and well-formed."""
        agg = AggregationTrajectoryMetric(
            sequence_metrics={
                "events": "linearpairwise",
            },
            store_path=str(tmp_path),
        )
        agg.compute_matrix(small_traj_pool)

        meta = json.loads((tmp_path / "metadata.json").read_text())
        assert meta["shape"] == [len(small_traj_pool), len(small_traj_pool)]
        assert "metric_config" in meta

        prog = json.loads((tmp_path / "progress.json").read_text())
        assert prog["status"] == "complete"
        assert isinstance(prog["completed_chunks"], int)
        assert prog["completed_chunks"] > 0

    def test_single_trajectory_memmap(self, small_traj_pool, tmp_path) -> None:
        """Pool with 1 trajectory + memmap → 1×1 matrix with a zero, is_memmap=True."""
        sub = small_traj_pool.subset(small_traj_pool.unique_ids[:1])
        agg = AggregationTrajectoryMetric(
            sequence_metrics={
                "events": "linearpairwise",
                "intervals": "linearpairwise",
            },
            store_path=str(tmp_path),
            chunk_size=10,
        )
        dm = agg.compute_matrix(sub)
        assert dm.shape == (1, 1)
        assert dm.to_numpy()[0, 0] == 0.0
        assert dm.is_memmap

    def test_chunk_size_larger_than_pool(self, small_traj_pool, tmp_path) -> None:
        """chunk_size > n → single chunk, same result as in-memory."""
        agg_mem = AggregationTrajectoryMetric(
            sequence_metrics={
                "events": "linearpairwise",
                "intervals": "linearpairwise",
            }
        )
        agg_disk = AggregationTrajectoryMetric(
            sequence_metrics={
                "events": "linearpairwise",
                "intervals": "linearpairwise",
            },
            store_path=str(tmp_path),
            chunk_size=9999,
        )
        dm_mem = agg_mem.compute_matrix(small_traj_pool)
        dm_disk = agg_disk.compute_matrix(small_traj_pool)
        np.testing.assert_array_almost_equal(
            dm_mem.to_numpy(), dm_disk.to_numpy(), decimal=5
        )

    def test_callsite_store_path_override(self, small_traj_pool, tmp_path) -> None:
        """store_path kwarg on compute_matrix() overrides instance default (no storage)."""
        agg = AggregationTrajectoryMetric(
            sequence_metrics={
                "events": "linearpairwise",
                "intervals": "linearpairwise",
            }
        )  # no storage
        dm = agg.compute_matrix(small_traj_pool, store_path=str(tmp_path))
        assert dm.is_memmap
        assert (tmp_path / "metadata.json").exists()


class TestStaticMetricMatrix:
    """Static metric is part of compute_matrix, consistent with scalar calls."""

    @pytest.fixture
    def static_pool(self, small_traj_pool):
        """Six trajectories with a `score` static feature, one row each."""
        sub = small_traj_pool.subset(small_traj_pool.unique_ids[:6])
        ids = list(sub.unique_ids)
        sub.add_static_features(
            pl.DataFrame({"id": ids[::-1], "score": [float(i) for i in ids[::-1]]})
        )
        return sub

    @pytest.fixture
    def static_agg(self):
        return AggregationTrajectoryMetric(
            sequence_metrics={"events": "linearpairwise"},
            static_metric=lambda x, y: abs(float(x["score"]) - float(y["score"])),
            static_metric_weight=1.0,
        )

    def test_matrix_equals_scalar_calls(self, static_pool, static_agg) -> None:
        """compute_matrix[i, j] == metric(traj_i, traj_j) for every pair."""
        dm = static_agg.compute_matrix(static_pool)
        arr = dm.to_numpy()
        ids = list(dm.ids)
        expected = np.array(
            [
                [static_agg(static_pool[id_i], static_pool[id_j]) for id_j in ids]
                for id_i in ids
            ]
        )
        np.testing.assert_allclose(arr, expected, atol=1e-5, equal_nan=True)

    def test_matrix_realigns_rotated_static_rows(
        self, static_pool, static_agg, monkeypatch
    ) -> None:
        """Static rows served rotated out of ``unique_ids`` order are realigned:
        compute_matrix[i, j] still equals the scalar call for every pair.

        A rotation rather than a reversal: with ``score == id`` a reversal is
        an isometry of ``|score_i - score_j|`` and would not be detected."""
        _permute_static_rows(monkeypatch, static_pool, lambda f: _rotate(f, 2))
        ids = list(static_pool.unique_ids)
        served = static_pool.static_data(fmt="polars")[
            static_pool.settings.id_column
        ].to_list()
        assert served != ids
        arr = static_agg.compute_matrix(static_pool).to_numpy()
        expected = np.array(
            [
                [static_agg(static_pool[id_i], static_pool[id_j]) for id_j in ids]
                for id_i in ids
            ]
        )
        np.testing.assert_allclose(arr, expected, atol=1e-5, equal_nan=True)

    def test_static_contributes_to_matrix(self, static_pool, static_agg) -> None:
        """Adding the static metric changes the matrix compared to no static."""
        plain = AggregationTrajectoryMetric(
            sequence_metrics={"events": "linearpairwise"}
        )
        with_static = static_agg.compute_matrix(static_pool).to_numpy()
        without = plain.compute_matrix(static_pool).to_numpy()
        assert not np.allclose(with_static, without, equal_nan=True)

    def test_store_path_matches_in_memory(
        self, static_pool, static_agg, tmp_path
    ) -> None:
        """Stored matrix equals the in-memory one when static metric is used."""
        dm_mem = static_agg.compute_matrix(static_pool)
        dm_disk = static_agg.compute_matrix(static_pool, store_path=str(tmp_path))
        assert dm_disk.is_memmap
        np.testing.assert_allclose(
            dm_mem.to_numpy(), dm_disk.to_numpy(), atol=1e-5, equal_nan=True
        )

    def test_partial_static_matches_scalar(self, small_traj_pool) -> None:
        """IDs without a static value get the same static distance in the matrix
        as in a scalar call."""
        sub = small_traj_pool.subset(small_traj_pool.unique_ids[:6])
        ids = list(sub.unique_ids)
        sub.add_static_features(
            pl.DataFrame({"id": ids[:4], "score": [float(i) for i in ids[:4]]})
        )

        def cmp(x, y) -> float:
            if x["score"] is None or y["score"] is None:
                return 0.5
            return abs(float(x["score"]) - float(y["score"]))

        agg = AggregationTrajectoryMetric(
            sequence_metrics={"events": "linearpairwise"},
            static_metric=cmp,
        )
        arr = agg.compute_matrix(sub).to_numpy()
        expected = np.array(
            [[agg(sub[id_i], sub[id_j]) for id_j in ids] for id_i in ids]
        )
        np.testing.assert_allclose(arr, expected, atol=1e-5, equal_nan=True)


class TestStaticMetricCrossMatrix:
    """Static metric is part of compute_cross_matrix, consistent with scalar calls."""

    @pytest.fixture
    def static_agg(self):
        return AggregationTrajectoryMetric(
            sequence_metrics={"events": "linearpairwise"},
            static_metric=lambda x, y: abs(float(x["score"]) - float(y["score"])),
            static_metric_weight=1.0,
        )

    @pytest.fixture
    def pool_rows(self, small_traj_pool):
        """Five trajectories with a `score` static feature, one row each."""
        sub = small_traj_pool.subset(small_traj_pool.unique_ids[:5])
        ids = list(sub.unique_ids)
        sub.add_static_features(
            pl.DataFrame({"id": ids[::-1], "score": [float(i) for i in ids[::-1]]})
        )
        return sub

    @pytest.fixture
    def pool_cols(self, small_traj_pool):
        """Five trajectories, overlapping partly with rows, one static row each."""
        sub = small_traj_pool.subset(small_traj_pool.unique_ids[2:7])
        ids = list(sub.unique_ids)
        sub.add_static_features(
            pl.DataFrame({"id": ids, "score": [float(i) for i in ids]})
        )
        return sub

    def test_cross_matrix_equals_scalar_calls(
        self, pool_rows, pool_cols, static_agg
    ) -> None:
        """cross[i, j] == metric(pool_rows[id_i], pool_cols[id_j]) for every cell."""
        cross = np.asarray(static_agg.compute_cross_matrix(pool_rows, pool_cols))
        ids_r = list(pool_rows.unique_ids)
        ids_c = list(pool_cols.unique_ids)
        expected = np.array(
            [
                [static_agg(pool_rows[id_i], pool_cols[id_j]) for id_j in ids_c]
                for id_i in ids_r
            ]
        )
        assert cross.shape == (len(ids_r), len(ids_c))
        np.testing.assert_allclose(cross, expected, atol=1e-5, equal_nan=True)

    def test_cross_matrix_realigns_shuffled_static_rows(
        self, pool_rows, pool_cols, static_agg, monkeypatch
    ) -> None:
        """Static rows of both pools served out of ``unique_ids`` order (rows
        reversed, columns rotated) are realigned: every cross cell equals the
        scalar call."""
        _permute_static_rows(monkeypatch, pool_rows, _reverse)
        _permute_static_rows(monkeypatch, pool_cols, lambda f: _rotate(f, 2))
        ids_r = list(pool_rows.unique_ids)
        ids_c = list(pool_cols.unique_ids)
        served_r = pool_rows.static_data(fmt="polars")[
            pool_rows.settings.id_column
        ].to_list()
        served_c = pool_cols.static_data(fmt="polars")[
            pool_cols.settings.id_column
        ].to_list()
        assert served_r != ids_r
        assert served_c != ids_c
        cross = np.asarray(static_agg.compute_cross_matrix(pool_rows, pool_cols))
        expected = np.array(
            [
                [static_agg(pool_rows[id_i], pool_cols[id_j]) for id_j in ids_c]
                for id_i in ids_r
            ]
        )
        np.testing.assert_allclose(cross, expected, atol=1e-5, equal_nan=True)

    def test_cross_on_same_pool_equals_matrix(self, pool_rows, static_agg) -> None:
        """compute_cross_matrix(pool, pool) == compute_matrix(pool)."""
        cross = np.asarray(static_agg.compute_cross_matrix(pool_rows, pool_rows))
        matrix = static_agg.compute_matrix(pool_rows).to_numpy()
        np.testing.assert_allclose(cross, matrix, atol=1e-5, equal_nan=True)

    def test_cross_partial_static_matches_scalar(self, small_traj_pool) -> None:
        """IDs without a static value get the same static distance in the cross
        matrix as in a scalar call."""
        rows = small_traj_pool.subset(small_traj_pool.unique_ids[:5])
        ids_r = list(rows.unique_ids)
        rows.add_static_features(
            pl.DataFrame({"id": ids_r[:3], "score": [float(i) for i in ids_r[:3]]})
        )
        cols = small_traj_pool.subset(small_traj_pool.unique_ids[3:8])
        ids_c = list(cols.unique_ids)
        cols.add_static_features(
            pl.DataFrame({"id": ids_c[2:], "score": [float(i) for i in ids_c[2:]]})
        )

        def cmp(x, y) -> float:
            if x["score"] is None or y["score"] is None:
                return 0.5
            return abs(float(x["score"]) - float(y["score"]))

        agg = AggregationTrajectoryMetric(
            sequence_metrics={"events": "linearpairwise"},
            static_metric=cmp,
        )
        cross = np.asarray(agg.compute_cross_matrix(rows, cols))
        expected = np.array(
            [[agg(rows[id_i], cols[id_j]) for id_j in ids_c] for id_i in ids_r]
        )
        np.testing.assert_allclose(cross, expected, atol=1e-5, equal_nan=True)
