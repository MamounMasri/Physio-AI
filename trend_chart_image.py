"""
Server-side trend line chart as PNG for PDF reports (matplotlib).
Uses the same ``patient_trend_series`` payload as Chart.js.
"""

from __future__ import annotations

import base64
import io
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ACCENT = "#2D6A63"
TEXT_SEC = "#5C635F"
BORDER = "#E4E4E0"


def trend_series_chart_png(series: dict[str, Any]) -> bytes | None:
    """Return PNG bytes for a trend series, or None if not chartable."""
    points = series.get("points") or []
    if len(points) < 2:
        return None

    labels = [p.get("label") or p.get("date") or "" for p in points]
    values = [p["value"] for p in points]
    linked = [bool(p.get("linked")) for p in points]
    metric = series.get("metric") or {}
    unit = metric.get("unit") or ""
    y_label = metric.get("label") or "Progress"
    reference = series.get("reference")

    fig, ax = plt.subplots(figsize=(6.5, 2.8), dpi=120)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.plot(
        labels,
        values,
        color=ACCENT,
        linewidth=2,
        marker="o",
        markersize=0,
        zorder=2,
    )

    for i, (x, y, is_linked) in enumerate(zip(labels, values, linked)):
        if is_linked:
            ax.plot(x, y, marker="o", markersize=8, color=ACCENT, zorder=3)
        else:
            ax.plot(
                x,
                y,
                marker="o",
                markersize=7,
                markerfacecolor="white",
                markeredgecolor=ACCENT,
                markeredgewidth=2,
                zorder=3,
            )

    if reference and reference.get("value") is not None:
        ref_val = reference["value"]
        ref_label = reference.get("label") or "Reference"
        ax.axhline(
            ref_val,
            color=TEXT_SEC,
            linestyle=(0, (6, 4)),
            linewidth=1.5,
            label=ref_label,
            zorder=1,
        )
        ax.legend(loc="upper right", fontsize=8, frameon=False)

    ax.set_ylabel(f"{y_label}{f' ({unit})' if unit else ''}", fontsize=9, color=TEXT_SEC)
    ax.tick_params(axis="both", labelsize=8, colors=TEXT_SEC)
    ax.grid(True, color=BORDER, linewidth=0.8, alpha=0.9)
    for spine in ax.spines.values():
        spine.set_color(BORDER)
    plt.xticks(rotation=35, ha="right")
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def trend_series_chart_data_uri(series: dict[str, Any]) -> str | None:
    png = trend_series_chart_png(series)
    if png is None:
        return None
    encoded = base64.b64encode(png).decode("ascii")
    return f"data:image/png;base64,{encoded}"
