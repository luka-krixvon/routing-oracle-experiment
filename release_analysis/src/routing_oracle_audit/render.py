"""Deterministic table and SVG rendering from canonical scientific records."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from html import escape as xml_escape
from statistics import median
from typing import Any

import numpy as np

from .errors import ScientificInvariantError


def _finite_probability(value: object, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ScientificInvariantError(
            "RENDER_METRIC_INVALID",
            f"Rendering field {field} is not a numeric probability.",
        )
    result = float(value)
    if not np.isfinite(result) or result < 0.0 or result > 1.0:
        raise ScientificInvariantError(
            "RENDER_METRIC_INVALID",
            f"Rendering field {field} is not a numeric probability.",
        )
    return result


def _tex(value: object) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(character, character) for character in text)


def render_core_metrics_tex(scientific_results: Mapping[str, Any]) -> str:
    """Render one full-pool row per benchmark and retained scorer channel."""

    lines = [
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Benchmark & Scorer & $\widehat{R}$ & $\widehat{U}^{\perp}$ & $\widehat{\Delta}^{\perp}$ \\",
        r"\midrule",
    ]
    for benchmark in scientific_results.get("benchmark_results", []):
        benchmark_id = _tex(benchmark["benchmark_id"])
        for scorer in benchmark["scorer_results"]:
            metrics = scorer["full_pool"]
            ceiling = _finite_probability(
                metrics["single_commit_ceiling_plugin_mean"], field="ceiling"
            )
            union = _finite_probability(
                metrics["product_union_plugin_mean"], field="product_union"
            )
            premium = _finite_probability(
                metrics["absolute_product_premium_plugin_mean"], field="premium"
            )
            lines.append(
                f"{benchmark_id} & {_tex(scorer['channel_id'])} & "
                f"{ceiling:.4f} & {union:.4f} & {premium:.4f} \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    return "\n".join(lines)


def render_scorer_sensitivity_tex(scientific_results: Mapping[str, Any]) -> str:
    """Render the complete retained scorer range for every benchmark."""

    lines = [
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Benchmark & Minimum & Maximum & Range width \\",
        r"\midrule",
    ]
    for benchmark in scientific_results.get("benchmark_results", []):
        scorer_range = benchmark["scorer_range"]
        minimum = _finite_probability(scorer_range["minimum"], field="minimum")
        maximum = _finite_probability(scorer_range["maximum"], field="maximum")
        width = _finite_probability(scorer_range["width"], field="width")
        lines.append(
            f"{_tex(benchmark['benchmark_id'])} & {minimum:.4f} & "
            f"{maximum:.4f} & {width:.4f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    return "\n".join(lines)


def _svg_document(width: int, height: int, body: Sequence[str]) -> str:
    header = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}" role="img">'
    )
    style = (
        "<style>text{font-family:DejaVu Sans,Arial,sans-serif;fill:#111827}"
        ".title{font-size:18px;font-weight:700}.label{font-size:12px}"
        ".value{font-size:11px}.axis{stroke:#9ca3af;stroke-width:1}"
        ".bar{fill:#2563eb}.line{fill:none;stroke:#2563eb;stroke-width:2}"
        ".point{fill:#1d4ed8}</style>"
    )
    return "\n".join([header, style, *body, "</svg>", ""])


def render_core_metrics_svg(scientific_results: Mapping[str, Any]) -> str:
    """Render absolute full-pool premiums as deterministic horizontal bars."""

    rows: list[tuple[str, float]] = []
    for benchmark in scientific_results.get("benchmark_results", []):
        for scorer in benchmark["scorer_results"]:
            value = _finite_probability(
                scorer["full_pool"]["absolute_product_premium_plugin_mean"],
                field="absolute_product_premium_plugin_mean",
            )
            rows.append((f"{benchmark['benchmark_id']} / {scorer['channel_id']}", value))
    if not rows:
        raise ScientificInvariantError(
            "RENDER_INPUT_EMPTY",
            "Core metric rendering requires at least one scorer row.",
        )

    width = 960
    margin_left = 285
    margin_right = 90
    top = 58
    row_height = 30
    height = top + len(rows) * row_height + 45
    plot_width = width - margin_left - margin_right
    scale_max = max(max(value for _, value in rows), 0.01)
    body = [
        '<text class="title" x="24" y="30">Empirical product-coupling premium</text>',
        f'<line class="axis" x1="{margin_left}" y1="{top - 12}" '
        f'x2="{margin_left}" y2="{height - 30}"/>',
    ]
    for index, (label, value) in enumerate(rows):
        y = top + index * row_height
        bar_width = plot_width * value / scale_max
        body.append(
            f'<text class="label" x="{margin_left - 10}" y="{y + 13}" '
            f'text-anchor="end">{xml_escape(label)}</text>'
        )
        body.append(
            f'<rect class="bar" x="{margin_left}" y="{y}" '
            f'width="{bar_width:.6f}" height="18"/>'
        )
        body.append(
            f'<text class="value" x="{margin_left + bar_width + 6:.6f}" '
            f'y="{y + 13}">{value:.4f}</text>'
        )
    body.append(
        f'<text class="label" x="{margin_left + plot_width / 2:.6f}" '
        f'y="{height - 10}" text-anchor="middle">absolute probability points</text>'
    )
    return _svg_document(width, height, body)


def render_finite_k_svg(
    finite_k_records: Sequence[Mapping[str, Any]],
    display_channels: Mapping[str, str],
) -> str:
    """Render median frozen-permutation sensitivity for display channels.

    The median is descriptive. Every replicate remains in the canonical JSONL
    and no band or confidence language is added to the figure.
    """

    grouped: dict[tuple[str, int], list[float]] = defaultdict(list)
    for record in finite_k_records:
        benchmark_id = str(record["benchmark_id"])
        if record["channel_id"] != display_channels.get(benchmark_id):
            continue
        k = int(record["k"])
        value = _finite_probability(
            record["absolute_product_premium_plugin_mean"],
            field="finite_k_premium",
        )
        grouped[(benchmark_id, k)].append(value)
    if not grouped:
        raise ScientificInvariantError(
            "RENDER_INPUT_EMPTY",
            "Finite-k rendering requires display-channel records.",
        )

    benchmarks = [
        benchmark
        for benchmark in ("gsm8k", "math500", "gpqa_diamond")
        if any(key[0] == benchmark for key in grouped)
    ]
    k_values = sorted({key[1] for key in grouped})
    width, height = 960, 480
    left, right, top, bottom = 80, 40, 55, 70
    plot_width = width - left - right
    plot_height = height - top - bottom
    medians = {
        key: float(median(values))
        for key, values in grouped.items()
    }
    scale_max = max(max(medians.values()), 0.01)
    colors = {"gsm8k": "#2563eb", "math500": "#dc2626", "gpqa_diamond": "#059669"}
    body = [
        '<text class="title" x="24" y="30">Frozen finite-k estimator sensitivity</text>',
        f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}"/>',
        f'<line class="axis" x1="{left}" y1="{top + plot_height}" x2="{left + plot_width}" y2="{top + plot_height}"/>',
    ]
    for index, k in enumerate(k_values):
        x = left + (plot_width * index / max(1, len(k_values) - 1))
        body.append(
            f'<text class="label" x="{x:.6f}" y="{top + plot_height + 24}" '
            f'text-anchor="middle">{k}</text>'
        )
    for benchmark_index, benchmark in enumerate(benchmarks):
        points: list[tuple[float, float]] = []
        for index, k in enumerate(k_values):
            key = (benchmark, k)
            if key not in medians:
                continue
            x = left + (plot_width * index / max(1, len(k_values) - 1))
            y = top + plot_height * (1.0 - medians[key] / scale_max)
            points.append((x, y))
        point_text = " ".join(f"{x:.6f},{y:.6f}" for x, y in points)
        color = colors[benchmark]
        body.append(
            f'<polyline points="{point_text}" fill="none" stroke="{color}" stroke-width="2"/>'
        )
        for x, y in points:
            body.append(f'<circle cx="{x:.6f}" cy="{y:.6f}" r="3" fill="{color}"/>')
        legend_y = top + benchmark_index * 20
        body.append(
            f'<text class="label" x="{width - 190}" y="{legend_y + 12}" '
            f'fill="{color}">{xml_escape(benchmark)}</text>'
        )
    body.append(
        f'<text class="label" x="{left + plot_width / 2:.6f}" y="{height - 18}" '
        'text-anchor="middle">archived draws used (k)</text>'
    )
    return _svg_document(width, height, body)
