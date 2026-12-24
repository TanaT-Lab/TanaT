#!/usr/bin/env python3
"""
Standard deviation utility

Polars 2 refuses ``.std()`` on a ``Duration`` column, while Polars 1 returned
a ``Duration``. Every standard deviation in TanaT goes through :func:`std`,
which gives the same answer on both versions for ``Duration`` columns.
"""

from __future__ import annotations

import polars as pl


def std(expr: pl.Expr, dtype: pl.DataType | type[pl.DataType]) -> pl.Expr:
    """
    Standard deviation (ddof=1) of ``expr``, valid for ``Duration`` values too.

    Args:
        expr: Expression to aggregate.
        dtype: Dtype of the values ``expr`` produces (e.g. ``pl.Duration("us")``
            for ``end - start`` on datetime columns). Only used to detect
            ``Duration``; the caller must not collect data to obtain it.

    Returns:
        For a ``Duration`` dtype, a ``Duration`` of the same unit, truncated to
        whole units, null for groups of fewer than two values. Otherwise
        exactly ``expr.std()``. Stays lazy.
    """
    is_duration = (
        issubclass(dtype, pl.Duration)
        if isinstance(dtype, type)
        else isinstance(dtype, pl.Duration)
    )
    if is_duration:
        return expr.to_physical().std().cast(pl.Int64).cast(dtype)
    return expr.std()
