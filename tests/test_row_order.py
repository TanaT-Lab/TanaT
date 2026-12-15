#!/usr/bin/env python3
"""Tests: values stay on the right IDs after LEFT JOINs (issue #15).

Several code paths LEFT JOIN onto an ID frame and then rely on the row order
of the result (writing it back by position, or using ``shift``/``int_range``
over IDs). Polars does not keep the left order of a lazy join unless asked,
and with Polars 2 it reorders rows, which put values on the wrong IDs.

Static data is shuffled on purpose so that any lost alignment shows up.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import polars as pl
import pytest

from tanat import build_trajectories
from tanat.clustering import HierarchicalClusterer
from tanat.criterion import RankCriterion
from tanat.metric import EditSequenceMetric, HammingEntityMetric
from tanat.sequence import build_events

N_IDS = 60
LAST_SEEN_BASE = datetime(2030, 1, 1)


@pytest.fixture(scope="module")
def events_df() -> pl.DataFrame:
    """Events for N_IDS sequences, 2 to 7 events each, sorted by (pid, time)."""
    rng = np.random.default_rng(1)
    rows = []
    for pid in range(N_IDS):
        t = datetime(2020, 1, 1)
        for _ in range(rng.integers(2, 8)):
            t += timedelta(days=int(rng.integers(1, 30)))
            rows.append((pid, t, f"k{rng.integers(0, 3)}"))
    return pl.DataFrame(rows, schema=["pid", "time", "kind"], orient="row")


@pytest.fixture(scope="module")
def static_df() -> pl.DataFrame:
    """Static features derived from the ID, rows shuffled."""
    pids = pl.Series("pid", range(N_IDS), dtype=pl.Int64)
    return (
        pl.DataFrame({"pid": pids})
        .with_columns(
            (pl.col("pid") * 10).alias("code"),
            (pl.lit(LAST_SEEN_BASE) + pl.duration(days=pl.col("pid"))).alias(
                "last_seen"
            ),
        )
        .sample(fraction=1.0, shuffle=True, seed=0)
    )


@pytest.fixture
def event_pool(events_df: pl.DataFrame, static_df: pl.DataFrame):
    """Event pool with shuffled static data."""
    return build_events(
        events_df, id_column="pid", time_column="time", static_data=static_df
    )


# ---------------------------------------------------------------------------
# Build: static features are written by position
# ---------------------------------------------------------------------------


def test_sequence_build_static_on_right_ids(event_pool) -> None:
    """Each sequence gets its own static values, whatever the input row order."""
    sd = pl.DataFrame(event_pool.static_data())
    assert (sd["code"] == sd["pid"] * 10).all()


def test_trajectory_build_static_on_right_ids(
    events_df: pl.DataFrame, static_df: pl.DataFrame
) -> None:
    """Each trajectory gets its own static values, whatever the input row order."""
    traj = build_trajectories(
        {"ev": build_events(events_df, id_column="pid", time_column="time")},
        static_data=static_df.select("pid", "code"),
        id_column="pid",
    )
    sd = pl.DataFrame(traj.static_data())
    assert (sd["code"] == sd["pid"] * 10).all()


# ---------------------------------------------------------------------------
# add_static: cluster labels written by a clusterer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_subset", [False, True], ids=["full", "subset"])
def test_cluster_labels_on_right_ids(event_pool, use_subset: bool) -> None:
    """static_data() labels equal clusterer.clusters, on a pool and a subset view."""
    event_pool.cast_features({"kind": pl.Categorical}, is_static=False)
    pool = event_pool.subset(list(range(0, N_IDS, 2))) if use_subset else event_pool
    metric = EditSequenceMetric(
        entity_metric=HammingEntityMetric(entity_feature="kind")
    )
    clusterer = HierarchicalClusterer(
        metric=metric, n_clusters=3, cluster_column="cluster"
    )
    clusterer.fit(pool)

    expected = {i: c.id for c in clusterer.clusters for i in c.items}
    labels = pl.DataFrame(pool.static_data()).select("pid", "cluster")
    assert labels.height == len(expected)
    assert dict(labels.iter_rows()) == expected


# ---------------------------------------------------------------------------
# as_state(end_value=<static column>): shift-based end times
# ---------------------------------------------------------------------------


def test_as_state_end_from_static_column(event_pool, events_df: pl.DataFrame) -> None:
    """End = next start in the same sequence; last end = that sequence's static value."""
    states = (
        event_pool.as_state(end_value="last_seen")
        .temporal_data(fmt="polars")
        .sort("pid", "start")
    )
    expected = events_df.sort("pid", "time").select(
        "pid",
        pl.col("time").alias("start"),
        pl.col("time")
        .shift(-1)
        .over("pid")
        .fill_null(pl.lit(LAST_SEEN_BASE) + pl.duration(days=pl.col("pid")))
        .alias("end"),
    )
    got = states.select(
        "pid",
        pl.col("start").cast(pl.Datetime("us")),
        pl.col("end").cast(pl.Datetime("us")),
    )
    assert got.equals(
        expected.cast({"start": pl.Datetime("us"), "end": pl.Datetime("us")})
    )


# ---------------------------------------------------------------------------
# RankCriterion(relative=True): ranks from row order after the T0 join
# ---------------------------------------------------------------------------


def test_rank_relative_keeps_right_entity(event_pool, events_df: pl.DataFrame) -> None:
    """Default T0 is the first entity, so ranks=[1] keeps each sequence's 2nd event."""
    kept = (
        event_pool.filter_entities(RankCriterion(ranks=[1], relative=True))
        .temporal_data(fmt="polars")
        .select("pid", pl.col("time").cast(pl.Datetime("us")))
        .sort("pid")
    )
    expected = (
        events_df.sort("pid", "time")
        .group_by("pid", maintain_order=True)
        .agg(pl.col("time").get(1).cast(pl.Datetime("us")))
        .sort("pid")
    )
    assert kept.equals(expected)
