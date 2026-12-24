#!/usr/bin/env python3
"""Tests for ``tanat.core.stats.std``: Duration and numeric columns."""

from __future__ import annotations

import polars as pl
import pytest

from tanat.core.stats import std

# Group "ten": durations 0 s and 10 s -> sample std = sqrt(50) s
#   = 7.0710678118... s, truncated to whole units of each time unit.
# Group "one": a single row -> null (sample std needs two values).
# Group "gap": nulls are skipped, 3 s and 3 s -> std 0.
# Group "none": only nulls -> null.
EXPECTED_PHYSICAL = {
    "us": 7_071_067,
    "ms": 7_071,
    "ns": 7_071_067_811,
}


def _duration_frame(unit: str) -> pl.LazyFrame:
    seconds_to_unit = {"us": 1_000_000, "ms": 1_000, "ns": 1_000_000_000}
    scale = seconds_to_unit[unit]
    values = [0, 10, 5, None, None, 3, 3, None, None]
    physical = [None if v is None else v * scale for v in values]
    groups = ["ten", "ten", "one", "gap", "gap", "gap", "gap", "none", "none"]
    return pl.LazyFrame(
        {
            "g": groups,
            "d": pl.Series(physical, dtype=pl.Int64).cast(pl.Duration(unit)),
        }
    )


@pytest.mark.parametrize("unit", ["us", "ms", "ns"])
def test_duration_std_matches_known_values(unit: str) -> None:
    lf = _duration_frame(unit)
    out = (
        lf.group_by("g", maintain_order=True)
        .agg(std(pl.col("d"), pl.Duration(unit)).alias("s"))
        .collect()
    )

    assert out["s"].dtype == pl.Duration(unit)
    physical = dict(zip(out["g"].to_list(), out["s"].to_physical().to_list()))
    assert physical["ten"] == EXPECTED_PHYSICAL[unit]
    assert physical["one"] is None
    assert physical["gap"] == 0
    assert physical["none"] is None


def test_duration_std_accepts_unparametrized_dtype() -> None:
    lf = _duration_frame("us")
    out = (
        lf.group_by("g", maintain_order=True)
        .agg(std(pl.col("d"), pl.Duration).alias("s"))
        .collect()
    )
    assert out["s"].dtype == pl.Duration("us")
    assert out["s"].to_physical().to_list()[0] == EXPECTED_PHYSICAL["us"]


def test_duration_std_stays_lazy() -> None:
    lf = _duration_frame("ms")
    agg = lf.group_by("g").agg(std(pl.col("d"), pl.Duration("ms")).alias("s"))
    assert isinstance(agg, pl.LazyFrame)


def test_numeric_std_is_expr_std() -> None:
    lf = pl.LazyFrame({"g": [1, 1, 1, 2, 3], "x": [1.0, 2.0, 4.0, 5.0, None]})
    out = (
        lf.group_by("g", maintain_order=True)
        .agg(
            std(pl.col("x"), pl.Float64).alias("via_std"),
            pl.col("x").std().alias("native"),
        )
        .collect()
    )
    assert isinstance(lf.group_by("g").agg(std(pl.col("x"), pl.Float64)), pl.LazyFrame)
    assert out["via_std"].to_list() == out["native"].to_list()
    assert out["via_std"][0] == pytest.approx(1.5275252316519468)
    assert out["via_std"][2] is None


def test_numeric_integer_std_is_expr_std() -> None:
    lf = pl.LazyFrame({"g": [1, 1], "x": [0, 10]})
    out = (
        lf.group_by("g")
        .agg(std(pl.col("x"), pl.Int64).alias("s"))
        .collect()
    )
    assert out["s"][0] == pytest.approx(50**0.5)
