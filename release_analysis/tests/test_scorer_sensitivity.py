"""Scorer sensitivity is a retained range, never a selected average."""

from __future__ import annotations

import pytest

from routing_oracle_audit.errors import InputValidationError
from routing_oracle_audit.scorer_sensitivity import scorer_metric_range


def test_scorer_range_retains_order_and_reports_only_range() -> None:
    summary = scorer_metric_range(
        [
            ("audited", {"premium": 0.04}),
            ("legacy", {"premium": 0.02}),
        ],
        "premium",
    )
    assert summary.channel_values == (("audited", 0.04), ("legacy", 0.02))
    assert summary.as_result_dict() == {
        "metric_id": "premium",
        "minimum": 0.02,
        "maximum": 0.04,
        "width": 0.02,
    }
    assert not hasattr(summary, "average")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.1, 1.1, True])
def test_scorer_range_rejects_invalid_metric_values(bad: object) -> None:
    with pytest.raises(InputValidationError):
        scorer_metric_range([("a", {"x": 0.2}), ("b", {"x": bad})], "x")


def test_scorer_range_requires_every_retained_channel_metric() -> None:
    with pytest.raises(InputValidationError) as caught:
        scorer_metric_range([("a", {"x": 0.2}), ("b", {})], "x")
    assert caught.value.error_code == "SCORER_METRIC_MISSING"


def test_scorer_range_rejects_duplicate_channel_identity() -> None:
    with pytest.raises(InputValidationError):
        scorer_metric_range([("a", {"x": 0.2}), ("a", {"x": 0.3})], "x")
