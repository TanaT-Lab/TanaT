#!/usr/bin/env python3
"""Event sequence implementation."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

from ...base.sequence import Sequence
from ...base._describe import (
    _n_unique_entities_expr,
    _temporal_span_expr,
    _median_gap_expr,
    _gap_std_expr,
)
from .settings import EventSequenceSettings

if TYPE_CHECKING:
    from ....metadata.sequence import TimeIndexInfo
    from ....store.sequence.store import SequenceStore


class EventSequence(Sequence, register_name="event"):
    """A single event sequence (one timestamp per entity row)."""

    SETTINGS_CLASS = EventSequenceSettings

    def __init__(
        self,
        id_value,
        store: str | Path | SequenceStore,
        *,
        id_column: str = "id",
        time_column: str = "time",
        entity_features: list[str] | None = None,
        static_features: list[str] | None = None,
    ) -> None:
        """Create an event sequence for *id_value*.

        Args:
            id_value: Sequence identifier.
            store: Store path, name, or :class:`SequenceStore` instance.
            id_column: User-facing name for the sequence ID column.
            time_column: User-facing name for the event timestamp column.
            entity_features: Subset of entity feature names to expose.
                ``None`` → all available from the store.
            static_features: Static feature names to expose.
                ``None`` → all available.  ``[]`` → none.
        """
        _store = self._resolve_store(store)
        ef, sf = self._resolve_features(_store, entity_features, static_features)
        super().__init__(
            id_value,
            _store,
            EventSequenceSettings(
                id_column=id_column,
                time_column=time_column,
                entity_features=ef,
                static_features=sf,
            ),
        )

    @classmethod
    def _exprs_for_describe(
        cls, settings: EventSequenceSettings, time_index: TimeIndexInfo
    ) -> list[pl.Expr]:
        """Polars expressions for event-specific describe stats.

        Columns: ``length``, ``n_unique_entities``, ``temporal_span``,
        ``median_gap``, ``gap_std``.
        """
        return [
            pl.len().alias("length"),
            _n_unique_entities_expr(settings.entity_features),
            _temporal_span_expr(settings.get_time_columns()),
            _median_gap_expr(settings.time_column),
            _gap_std_expr(settings.time_column, time_index),
        ]
