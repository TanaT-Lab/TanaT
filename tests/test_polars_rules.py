#!/usr/bin/env python3
"""
AST rules on ``src/tanat``, one rule per Polars pitfall.

Every rule shares one walker over ``src/tanat/**/*.py``. A rule is a predicate
on ``ast.Call`` nodes plus the files allowed to make such calls (the utility
that wraps the pitfall). To add a rule, append a :class:`Rule` to ``RULES``.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src" / "tanat"


@dataclass(frozen=True)
class Rule:
    """A forbidden call pattern and the files allowed to contain it."""

    name: str
    predicate: Callable[[ast.Call], bool]
    allowed_files: frozenset[str]
    advice: str


def _is_raw_left_join(node: ast.Call) -> bool:
    """``<expr>.join(..., how="left")``."""
    if not (isinstance(node.func, ast.Attribute) and node.func.attr == "join"):
        return False
    return any(
        kw.arg == "how"
        and isinstance(kw.value, ast.Constant)
        and kw.value.value == "left"
        for kw in node.keywords
    )


def _is_std_call(node: ast.Call) -> bool:
    """``<expr>.std(...)``."""
    return isinstance(node.func, ast.Attribute) and node.func.attr == "std"


RULES = [
    Rule(
        name="left-join",
        predicate=_is_raw_left_join,
        allowed_files=frozenset({"src/tanat/core/join.py"}),
        advice="use tanat.core.join.left_join (keeps the left row order)",
    ),
    Rule(
        name="std",
        predicate=_is_std_call,
        allowed_files=frozenset({"src/tanat/core/stats.py"}),
        advice="use tanat.core.stats.std (Duration columns fail under polars 2)",
    ),
]


@lru_cache(maxsize=1)
def _src_trees() -> tuple[tuple[str, ast.AST], ...]:
    """Parse every ``src/tanat`` module once; keys are repo-relative paths."""
    return tuple(
        (
            path.relative_to(REPO_ROOT).as_posix(),
            ast.parse(path.read_text(), filename=str(path)),
        )
        for path in sorted(SRC_ROOT.rglob("*.py"))
    )


def _offenders(rule: Rule, trees: tuple[tuple[str, ast.AST], ...]) -> list[str]:
    """Return ``file:line`` for each call matching ``rule`` outside its allowed files."""
    found = []
    for rel, tree in trees:
        if rel in rule.allowed_files:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and rule.predicate(node):
                found.append(f"{rel}:{node.lineno}")
    return found


def _rule(name: str) -> Rule:
    return next(rule for rule in RULES if rule.name == name)


def test_left_join_rule_detects_raw_left_join() -> None:
    sample = ast.parse('df.join(other, on="id", how="left")\ndf.join(other, on="id")\n')
    rule = _rule("left-join")
    assert _offenders(rule, (("sample.py", sample),)) == ["sample.py:1"]


def test_std_rule_detects_std_call() -> None:
    sample = ast.parse('df.agg(pl.col("a").std())\ndf.agg(pl.col("a").mean())\n')
    rule = _rule("std")
    assert _offenders(rule, (("sample.py", sample),)) == ["sample.py:1"]


def test_std_rule_allows_the_utility_file() -> None:
    sample = ast.parse('x.std()\n')
    rule = _rule("std")
    assert _offenders(rule, (("src/tanat/core/stats.py", sample),)) == []


@pytest.mark.parametrize("rule", RULES, ids=[rule.name for rule in RULES])
def test_src_follows_rule(rule: Rule) -> None:
    offenders = _offenders(rule, _src_trees())
    assert not offenders, f"{rule.advice}; offending call(s): " + ", ".join(offenders)
