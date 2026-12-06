"""Generate pure-Python SVG evaluation visualizations for HealthTrack AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape


def _svg_header(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="24" y="34" font-family="system-ui, sans-serif" font-size="18" '
        f'font-weight="700" fill="#0f172a">{escape(title)}</text>',
    ]


def write_model_comparison_svg(comparison: dict[str, Any], out_path: Path) -> None:
    """Render grouped bar chart of 4-fold dev CV partial macro F1 with +/- 1 SD bars."""
    width, height = 760, 380
    lines = _svg_header(
        width,
        height,
        "Development CV Partial-Symptom Macro F1 (4-Fold Mean +/- SD)",
    )
    models = ["BernoulliNB", "LogisticRegression", "RandomForest"]
    margin_left, margin_top = 80, 70
    chart_w, chart_h = 620, 230
    base_y = margin_top + chart_h

    # Grid lines 0.0 to 1.0.
    for step in range(0, 6):
        val = step * 0.2
        y = base_y - val * chart_h
        lines.append(
            f'<line x1="{margin_left}" y1="{y:.1f}" x2="{margin_left + chart_w}" '
            f'y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{margin_left - 10}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-family="system-ui, sans-serif" font-size="11" fill="#475569">{val:.1f}</text>'
        )

    group_w = chart_w / len(models)
    bar_w = 56
    for idx, name in enumerate(models):
        cx = margin_left + (idx + 0.5) * group_w
        no_aug = comparison["no_augmentation"][name]["cv_partial"]["mean"]["macro_f1"]
        no_sd = comparison["no_augmentation"][name]["cv_partial"]["std"]["macro_f1"]
        aug = comparison["with_augmentation"][name]["cv_partial"]["mean"]["macro_f1"]
        aug_sd = comparison["with_augmentation"][name]["cv_partial"]["std"]["macro_f1"]

        for offset, val, sd, color in (
            (-bar_w - 6, no_aug, no_sd, "#94a3b8"),
            (6, aug, aug_sd, "#0284c7"),
        ):
            bx = cx + offset
            bh = val * chart_h
            by = base_y - bh
            lines.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" '
                f'rx="4" fill="{color}"/>'
            )
            err_top = max(margin_top, base_y - min(1.0, val + sd) * chart_h)
            err_bot = min(base_y, base_y - max(0.0, val - sd) * chart_h)
            ex = bx + bar_w / 2
            lines.append(
                f'<line x1="{ex:.1f}" y1="{err_top:.1f}" x2="{ex:.1f}" y2="{err_bot:.1f}" '
                f'stroke="#0f172a" stroke-width="1.5"/>'
            )
            lines.append(
                f'<text x="{ex:.1f}" y="{by - 8:.1f}" text-anchor="middle" '
                f'font-family="system-ui, sans-serif" font-size="11" font-weight="600" '
                f'fill="#0f172a">{val:.3f}</text>'
            )

        lines.append(
            f'<text x="{cx:.1f}" y="{base_y + 22}" text-anchor="middle" '
            f'font-family="system-ui, sans-serif" font-size="12" font-weight="600" '
            f'fill="#0f172a">{escape(name)}</text>'
        )

    # Legend
    lines.append(
        '<rect x="460" y="22" width="14" height="14" rx="2" fill="#94a3b8"/>'
        '<text x="480" y="33" font-family="system-ui, sans-serif" font-size="12" '
        'fill="#334155">No Augmentation</text>'
        '<rect x="600" y="22" width="14" height="14" rx="2" fill="#0284c7"/>'
        '<text x="620" y="33" font-family="system-ui, sans-serif" font-size="12" '
        'fill="#334155">2-8 Aug</text>'
    )
    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_calibration_reliability_svg(
    reliability: dict[str, Any],
    uncal_brier: float,
    cal_brier: float,
    out_path: Path,
) -> None:
    """Render top-class confidence reliability diagram from dev CV calibration comparison."""
    width, height = 640, 440
    lines = _svg_header(
        width,
        height,
        "Dev CV Partial-Symptom Calibration Reliability Curve",
    )
    left, top, size = 80, 70, 300
    bottom = top + size

    # Axes & diagonal reference line
    lines.append(
        f'<rect x="{left}" y="{top}" width="{size}" height="{size}" '
        f'fill="#f8fafc" stroke="#cbd5e1"/>'
    )
    lines.append(
        f'<line x1="{left}" y1="{bottom}" x2="{left + size}" y2="{top}" '
        f'stroke="#94a3b8" stroke-dasharray="5,5" stroke-width="1.5"/>'
    )
    for step in range(0, 6):
        v = step * 0.2
        px = left + v * size
        py = bottom - v * size
        lines.append(
            f'<text x="{px:.1f}" y="{bottom + 18}" text-anchor="middle" '
            f'font-family="system-ui, sans-serif" font-size="11" fill="#475569">{v:.1f}</text>'
        )
        lines.append(
            f'<text x="{left - 8}" y="{py + 4:.1f}" text-anchor="end" '
            f'font-family="system-ui, sans-serif" font-size="11" fill="#475569">{v:.1f}</text>'
        )

    for key, color in (("uncalibrated", "#f97316"), ("calibrated_sigmoid", "#0284c7")):
        bins = reliability[key]
        pts: list[str] = []
        for b in bins:
            if b["count"] == 0:
                continue
            x = left + float(b["mean_confidence"]) * size
            y = bottom - float(b["empirical_accuracy"]) * size
            pts.append(f"{x:.1f},{y:.1f}")
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')
        if len(pts) >= 2:
            lines.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2.5" '
                f'points="{" ".join(pts)}"/>'
            )

    lines.append(
        f'<text x="{left + size / 2:.1f}" y="{bottom + 40}" text-anchor="middle" '
        f'font-family="system-ui, sans-serif" font-size="12" fill="#334155">'
        f"Mean Predicted Top-Class Confidence</text>"
    )
    lines.append(
        f'<text x="410" y="130" font-family="system-ui, sans-serif" font-size="12" '
        f'font-weight="600" fill="#f97316">Uncalibrated (Brier={uncal_brier:.4f})</text>'
    )
    lines.append(
        f'<text x="410" y="155" font-family="system-ui, sans-serif" font-size="12" '
        f'font-weight="600" fill="#0284c7">Sigmoid Cal (Brier={cal_brier:.4f})</text>'
    )
    lines.append(
        '<text x="410" y="185" font-family="system-ui, sans-serif" font-size="11" '
        'fill="#64748b">Dashed = perfect calibration</text>'
    )
    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_per_class_summary_svg(
    per_class: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Render per-class F1 horizontal bar summary for held-out partial evaluation."""
    row_h = 18
    top = 64
    width = 760
    height = top + len(per_class) * row_h + 30
    lines = _svg_header(
        width,
        height,
        "Held-Out Partial-Symptom Per-Class F1 Score (10 Repeats)",
    )
    bar_x = 290
    bar_max_w = 340

    for idx, row in enumerate(per_class):
        y = top + idx * row_h
        f1_val = float(row["f1"])
        support = int(row["support"])
        color = "#0284c7" if f1_val >= 0.85 else ("#f59e0b" if f1_val >= 0.6 else "#ef4444")
        lines.append(
            f'<text x="{bar_x - 10}" y="{y + 12}" text-anchor="end" '
            f'font-family="system-ui, sans-serif" font-size="11" fill="#0f172a">'
            f"{escape(str(row['class']))}</text>"
        )
        lines.append(
            f'<rect x="{bar_x}" y="{y + 2}" width="{bar_max_w}" height="12" rx="2" fill="#f1f5f9"/>'
        )
        lines.append(
            f'<rect x="{bar_x}" y="{y + 2}" width="{f1_val * bar_max_w:.1f}" height="12" '
            f'rx="2" fill="{color}"/>'
        )
        lines.append(
            f'<text x="{bar_x + bar_max_w + 10}" y="{y + 12}" '
            f'font-family="system-ui, sans-serif" font-size="10" fill="#334155">'
            f"F1={f1_val:.2f} (n={support})</text>"
        )
    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_confusion_matrix_svg(
    matrix: list[list[int]],
    classes: list[str],
    out_path: Path,
) -> None:
    """Render 41x41 confusion matrix heatmap for held-out partial-symptom predictions."""
    n = len(classes)
    cell = 13
    margin_left, margin_top = 180, 80
    width = margin_left + n * cell + 30
    height = margin_top + n * cell + 30
    max_val = max((v for row in matrix for v in row), default=1) or 1

    lines = _svg_header(
        width,
        height,
        "Held-Out Partial-Symptom Confusion Matrix (41 Classes, 10 Repeats)",
    )
    for r in range(n):
        y = margin_top + r * cell
        lines.append(
            f'<text x="{margin_left - 6}" y="{y + 10}" text-anchor="end" '
            f'font-family="system-ui, sans-serif" font-size="8" fill="#334155">'
            f"{escape(classes[r][:26])}</text>"
        )
        for c in range(n):
            x = margin_left + c * cell
            val = matrix[r][c]
            if val == 0:
                fill = "#f8fafc"
            else:
                intensity = min(1.0, val / max_val)
                if r == c:
                    # Blue diagonal
                    shade = int(220 - intensity * 165)
                    fill = f"rgb({shade}, {min(255, shade + 20)}, 240)"
                else:
                    # Orange/red off-diagonal error
                    shade = int(235 - intensity * 150)
                    fill = f"rgb(245, {shade}, {shade})"
            lines.append(
                f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" '
                f'fill="{fill}" stroke="#e2e8f0" stroke-width="0.4">'
                f"<title>{escape(classes[r])} -> {escape(classes[c])}: {val}</title></rect>"
            )
    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
