#!/usr/bin/env python3
"""
Left join utility

Polars does not keep the left row order of a lazy join unless asked to, and
TanaT often reads a join result by position. Every left join in TanaT goes
through :func:`left_join`, which always sets ``maintain_order="left"``.
"""

from __future__ import annotations

from typing import Any, overload

import polars as pl

_OWNED_KEYWORDS = ("how", "maintain_order")


@overload
def left_join(
    left: pl.LazyFrame, right: pl.LazyFrame, **kwargs: Any
) -> pl.LazyFrame: ...


@overload
def left_join(
    left: pl.DataFrame, right: pl.DataFrame, **kwargs: Any
) -> pl.DataFrame: ...


def left_join(
    left: pl.LazyFrame | pl.DataFrame,
    right: pl.LazyFrame | pl.DataFrame,
    **kwargs: Any,
) -> pl.LazyFrame | pl.DataFrame:
    """
    Left join that keeps the row order of ``left``.

    Equivalent to ``left.join(right, how="left", maintain_order="left", **kwargs)``.
    ``how`` and ``maintain_order`` are owned by this function and cannot be
    passed; every other keyword (``on``, ``left_on``, ``right_on``, ``suffix``,
    ``coalesce``, ``validate``, ...) is forwarded unchanged.

    Raises
    ------
    TypeError
        If ``how`` or ``maintain_order`` is given.
    """
    for key in _OWNED_KEYWORDS:
        if key in kwargs:
            raise TypeError(
                f"left_join() does not accept '{key}': it always uses "
                "how='left' and maintain_order='left'"
            )
    return left.join(right, how="left", maintain_order="left", **kwargs)
