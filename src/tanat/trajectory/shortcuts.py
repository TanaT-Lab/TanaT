#!/usr/bin/env python3
"""
Quick-build helper for trajectory pools.
"""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING

import pandas as pd
import polars as pl

from ..core.workspace import new_ephemeral_store, remove_store_on_collect
from ..store.base.utils import infer_features, validate_required_columns
from .pool import TrajectoryPool

if TYPE_CHECKING:
    from ..sequence.base.pool import SequencePool


# ---------------------------------------------------------------------------
# Public function
# ---------------------------------------------------------------------------


def build_trajectories(
    pools: dict[str, SequencePool],
    *,
    static_data: pd.DataFrame | pl.DataFrame | pl.LazyFrame | None = None,
    id_column: str | None = None,
    store_name: str | None = None,
) -> TrajectoryPool:
    """Build a :class:`TrajectoryPool` from a dict of pre-built sequence pools.

    Args:
        pools: Mapping of ``{alias: SequencePool}``.  Each alias becomes the
            key used to access the sub-sequence inside a trajectory
            (e.g. ``traj["admissions"]``).
        static_data: Optional DataFrame or LazyFrame with per-trajectory
            static features.  When provided, ``id_column`` must also be set.
        id_column: Name of the id column in ``static_data``.  Required when
            ``static_data`` is not ``None``.  Ignored otherwise.
        store_name: Name for the on-disk store.  When ``None`` an ephemeral
            store is created under ``<workspace>/tmp/`` and deleted when the
            returned pool is garbage-collected.  The sub-pools are kept alive
            for as long as the returned pool, since the trajectory store reads
            their store directories by path.

    Returns:
        A ready-to-use :class:`TrajectoryPool`.

    Raises:
        ValueError: If ``static_data`` is provided without ``id_column``, or
            if ``id_column`` is absent from ``static_data``.

    Examples::

        tpool = build_trajectories(
            pools={"admissions": adm_pool, "procedures": proc_pool},
        )
        tpool[tpool.unique_ids[0]]["admissions"].temporal_data(fmt="polars")
    """
    if static_data is not None and id_column is None:
        raise ValueError(
            "``id_column`` must be provided when ``static_data`` is not None."
        )

    ephemeral = not store_name
    target = new_ephemeral_store("trajectory") if ephemeral else store_name

    builder = TrajectoryPool.builder()
    for alias, pool in pools.items():
        builder = builder.add(alias, pool)

    if static_data is not None:
        validate_required_columns(static_data, required={id_column})
        builder = builder.add_dataframe(
            static_data,
            id_column=id_column,
            features=infer_features(static_data, exclude={id_column}),
        )

    store_path = builder.build(target, exist_ok=True)
    if id_column is None:
        id_column = "id"  # Fallback default
    tpool = TrajectoryPool(store=store_path, id_column=id_column)
    # The trajectory store links each sub-pool's store by path, so a sub-pool
    # must not be collected (and its store deleted) while the trajectory pool
    # or a view derived from it is alive. Hold the sub-pools on the store,
    # which derived views share, and on the pool itself.
    sub_pools = tuple(pools.values())
    tpool._store._sub_pools = sub_pools  # pylint: disable=protected-access
    weakref.finalize(tpool, _release_sub_pools, sub_pools)
    if ephemeral:
        remove_store_on_collect(tpool, store_path)
    return tpool


def _release_sub_pools(sub_pools: tuple[SequencePool, ...]) -> None:
    """No-op finalizer: its argument keeps *sub_pools* alive until it runs."""
