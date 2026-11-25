"""Descriptive ranges across retained scorer channels.

This module never averages scorer channels and never chooses a channel by the
observed metric. The display channel remains an external contract decision.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .errors import InputValidationError


@dataclass(frozen=True, slots=True)
class ScorerMetricRange:
    """A descriptive range retaining the ordered channel-specific values."""

    metric_id: str
    channel_values: tuple[tuple[str, float], ...]
    minimum: float
    maximum: float
    width: float

    def as_result_dict(self) -> dict[str, float | str]:
        return {
            "metric_id": self.metric_id,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "width": self.width,
        }


def scorer_metric_range(
    ordered_channel_metrics: Sequence[tuple[str, Mapping[str, object]]],
    metric_id: str,
) -> ScorerMetricRange:
    """Return min/max/width without constructing a cross-channel average."""

    if not isinstance(metric_id, str) or not metric_id:
        raise InputValidationError(
            "SCORER_METRIC_ID_INVALID",
            "metric_id must be a nonempty string.",
        )
    if (
        isinstance(ordered_channel_metrics, (str, bytes))
        or not isinstance(ordered_channel_metrics, Sequence)
        or len(ordered_channel_metrics) < 2
    ):
        raise InputValidationError(
            "SCORER_CHANNEL_SET_INVALID",
            "At least two ordered scorer-channel metric records are required.",
        )

    channel_values: list[tuple[str, float]] = []
    seen: set[str] = set()
    for entry in ordered_channel_metrics:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise InputValidationError(
                "SCORER_CHANNEL_RECORD_INVALID",
                "Each scorer entry must be a (channel_id, metrics) tuple.",
            )
        channel_id, metrics = entry
        if not isinstance(channel_id, str) or not channel_id or channel_id in seen:
            raise InputValidationError(
                "SCORER_CHANNEL_ID_INVALID",
                "Scorer channel IDs must be unique nonempty strings.",
            )
        if not isinstance(metrics, Mapping) or metric_id not in metrics:
            raise InputValidationError(
                "SCORER_METRIC_MISSING",
                "A retained scorer channel lacks the requested metric.",
            )
        raw_value = metrics[metric_id]
        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
            raise InputValidationError(
                "SCORER_METRIC_VALUE_INVALID",
                "Scorer metrics must be finite numeric probabilities.",
            )
        numeric = float(raw_value)
        if not np.isfinite(numeric) or numeric < 0.0 or numeric > 1.0:
            raise InputValidationError(
                "SCORER_METRIC_VALUE_INVALID",
                "Scorer metrics must be finite numeric probabilities.",
            )
        seen.add(channel_id)
        channel_values.append((channel_id, numeric))

    values = [value for _, value in channel_values]
    minimum = min(values)
    maximum = max(values)
    return ScorerMetricRange(
        metric_id=metric_id,
        channel_values=tuple(channel_values),
        minimum=minimum,
        maximum=maximum,
        width=maximum - minimum,
    )

