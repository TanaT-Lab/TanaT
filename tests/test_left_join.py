#!/usr/bin/env python3
"""Tests for ``tanat.core.join.left_join`` and the ban on raw left joins.

Every left join in ``src/tanat`` must go through ``left_join``, which keeps
the left row order. Polars does not keep it for lazy joins by default, and
TanaT reads join results by position.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from tanat.core.join import left_join

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src" / "tanat"
JOIN_FILE = SRC_ROOT / "core" / "join.py"

N = 5000


def _frames() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Left keys unsorted, half of them absent from right; right shuffled."""
    rng = np.random.default_rng(0)
    left_ids = rng.permutation(2 * N)[:N]  # values in [0, 2N): ~half missing
    left = pl.DataFrame({"id": left_ids, "x": np.arange(N)})
    right_ids = rng.permutation(N)  # covers [0, N), in a different order
    right = pl.DataFrame({"id": right_ids, "v": right_ids * 10})
    return left, right


def _expected_v(left: pl.DataFrame, right: pl.DataFrame) -> list[int | None]:
    lookup = dict(zip(right["id"].to_list(), right["v"].to_list()))
    return [lookup.get(i) for i in left["id"].to_list()]


def test_lazy_keeps_left_order_and_null_fills_in_place() -> None:
    left, right = _frames()
    result = left_join(left.lazy(), right.lazy(), on="id")

    assert isinstance(result, pl.LazyFrame)
    out = result.collect()
    assert out["id"].to_list() == left["id"].to_list()
    assert out["v"].to_list() == _expected_v(left, right)
    assert out["v"].null_count() > 0  # missing keys really were exercised


def test_eager_keeps_left_order_and_null_fills_in_place() -> None:
    left, right = _frames()
    out = left_join(left, right, on="id")

    assert isinstance(out, pl.DataFrame)
    assert out["id"].to_list() == left["id"].to_list()
    assert out["v"].to_list() == _expected_v(left, right)
    assert out["v"].null_count() > 0


def test_lazy_matches_direct_left_join_with_maintain_order() -> None:
    left, right = _frames()
    expected = left.lazy().join(
        right.lazy(), on="id", how="left", maintain_order="left"
    )
    assert (
        left_join(left.lazy(), right.lazy(), on="id")
        .collect()
        .equals(expected.collect())
    )


@pytest.mark.parametrize("keyword", ["how", "maintain_order"])
def test_owned_keywords_are_refused(keyword: str) -> None:
    left, right = _frames()
    value = "inner" if keyword == "how" else "none"
    with pytest.raises(TypeError, match=keyword):
        left_join(left, right, on="id", **{keyword: value})
    with pytest.raises(TypeError, match=keyword):
        left_join(left.lazy(), right.lazy(), on="id", **{keyword: value})


def test_other_keywords_are_forwarded() -> None:
    left = pl.DataFrame({"id": [2, 1, 3], "v": [20, 10, 30]})
    right = pl.DataFrame({"key": [1, 2], "v": [100, 200]})
    out = left_join(left, right, left_on="id", right_on="key", suffix="_r")
    assert out["id"].to_list() == [2, 1, 3]
    assert out["v_r"].to_list() == [200, 100, None]


def _find_raw_left_joins(source: str, filename: str) -> list[str]:
    """Return ``file:line`` for each ``<expr>.join(..., how="left")`` call."""
    offenders = []
    for node in ast.walk(ast.parse(source, filename=filename)):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "join"
        ):
            continue
        for kw in node.keywords:
            if (
                kw.arg == "how"
                and isinstance(kw.value, ast.Constant)
                and kw.value.value == "left"
            ):
                offenders.append(f"{filename}:{node.lineno}")
    return offenders


def test_guard_detects_raw_left_join() -> None:
    sample = 'df.join(other, on="id", how="left")\ndf.join(other, on="id")\n'
    assert _find_raw_left_joins(sample, "sample.py") == ["sample.py:1"]


def test_no_raw_left_join_in_src() -> None:
    offenders: list[str] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        if path == JOIN_FILE:
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        offenders += _find_raw_left_joins(path.read_text(), rel)
    assert (
        not offenders
    ), "raw left join(s), use tanat.core.join.left_join instead: " + ", ".join(
        offenders
    )
