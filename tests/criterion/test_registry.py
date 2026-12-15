#!/usr/bin/env python3
"""Tests: Criterion registry.

Every concrete criterion is registered by name so it can be built from config.
"""

from __future__ import annotations

import pytest

from tanat.criterion import (
    Criterion,
    EntityCriterion,
    LengthCriterion,
    PatternCriterion,
    RankCriterion,
    StaticCriterion,
    TimeCriterion,
)

EXPECTED = {
    "entity": EntityCriterion,
    "length": LengthCriterion,
    "pattern": PatternCriterion,
    "rank": RankCriterion,
    "static": StaticCriterion,
    "time": TimeCriterion,
}


@pytest.mark.parametrize("name, cls", EXPECTED.items())
def test_get_registered(name: str, cls: type) -> None:
    """Each criterion is retrievable by its registration name."""
    assert Criterion.get_registered(name) is cls
    assert cls.get_registration_name() == name


def test_list_registered() -> None:
    """All six criteria are listed."""
    assert set(EXPECTED) <= set(Criterion.list_registered())
