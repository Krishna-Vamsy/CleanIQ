from io import BytesIO
from datetime import datetime
import pandas as pd
from xml.sax.saxutils import escape
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.graphics.shapes import Drawing, Rect, String


def _safe(value) -> str:
    return escape("" if value is None else str(value))


def _table(data, widths=None) -> Table:
    table = Table(data, colWidths=widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#102A43")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return table


def _ranking_chart(ranking: pd.DataFrame | None):
    if ranking is None:
        return None
    plot_data = ranking.dropna(subset=["mean_score"]).head(8).copy()
    if plot_data.empty:
        return None

    width, height = 500, 220
    drawing = Drawing(width, height)
    values = plot_data["mean_score"].astype(float).tolist()
    names = plot_data["pipeline"].astype(str).tolist()
    finite = [value for value in values if pd.notna(value)]
    max_value = max(max(finite, default=1.0), 0.000001)

    drawing.add(String(10, height - 18, "Pipeline cross-validation ranking", fontSize=10, fontName="Helvetica-Bold", fillColor=colors.HexColor("#102A43")))
    row_height = 24
    for i, (name, value) in enumerate(zip(names, values)):
        y = height - 45 - i * row_height
        label = name if len(name) <= 34 else name[:31] + "..."
        drawing.add(String(8, y + 4, label, fontSize=7, fillColor=colors.HexColor("#334155")))
        bar_x = 220
        bar_width = max(2, 250 * (value / max_value))
        drawing.add(Rect(bar_x, y, bar_width, 12, fillColor=colors.HexColor("#0B7F86"), strokeColor=None))
        drawing.add(String(bar_x + bar_width + 5, y + 2, f"{value:.4f}", fontSize=7, fillColor=colors.HexColor("#334155")))
    return drawing


def generate_pdf_report(title: str, overview: dict, quality: dict, recommendations: list[str],
                        ranking: pd.DataFrame | None = None,
                        model_results: pd.DataFrame | None = None,
                        before_after: dict | None = None) -> bytes:
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=18 * mm, leftMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm)
    styles = getSampleStyleSheet()
    story = [
        Paragraph(_safe(title), styles["Title"]),
        Paragraph(datetime.now().strftime("%d %B %Y, %H:%M:%S"), styles["Normal"]),
        Spacer(1, 10),
        Paragraph("1. Dataset Overview", styles["Heading2"]),
    ]

    overview_rows = [["Item", "Value"]]
    for key, value in overview.items():
        overview_rows.append([_safe(key), _safe(value)])
    story.append(_table(overview_rows, [120, 330]))

    story.append(Spacer(1, 10))
    story.append(Paragraph("2. Before-and-After Statistics", styles["Heading2"]))
    before_after = before_after or {}
    comparison_rows = [["Statistic", "Before", "After"]]
    comparison_rows.append(["Rows", _safe(before_after.get("before_rows", "-")), _safe(before_after.get("after_rows", "-"))])
    comparison_rows.append(["Columns", _safe(before_after.get("before_columns", "-")), _safe(before_after.get("after_columns", "-"))])
    comparison_rows.append(["Missing values", _safe(before_after.get("before_missing", "-")), _safe(before_after.get("after_missing", "-"))])
    comparison_rows.append(["Duplicate rows", _safe(before_after.get("before_duplicates", "-")), _safe(before_after.get("after_duplicates", "-"))])
    story.append(_table(comparison_rows, [220, 115, 115]))

    story.append(Spacer(1, 10))
    story.append(Paragraph("3. Identified Data Quality Issues", styles["Heading2"]))
    quality_rows = [["Measure", "Result"]]
    quality_rows.extend([
        ["Data quality score", f"{quality.get('quality_score', '-')} / 100"],
        ["Missing values", f"{quality.get('missing_pct', '-')}%"],
        ["Duplicate rows", _safe(quality.get("duplicate_count", "-"))],
        ["IQR outlier rows", _safe(quality.get("outlier_count", "-"))],
        ["Constant columns", _safe(", ".join(map(str, quality.get("constant_columns", []))) or "None")],
        ["Infinite values", _safe(quality.get("infinite_count", "-"))],
    ])
    story.append(_table(quality_rows, [220, 230]))

    story.append(PageBreak())
    story.append(Paragraph("4. Cleaning Strategies Evaluated", styles["Heading2"]))
    if ranking is not None and not ranking.empty:
        ranking_table = [["Pipeline", "Mean score", "Std. deviation", "Status"]]
        for _, row in ranking.head(12).iterrows():
            mean = row.get("mean_score")
            std = row.get("std_score")
            ranking_table.append([
                _safe(row.get("pipeline", "-")),
                _safe(f"{float(mean):.4f}" if pd.notna(mean) else "Not available"),
                _safe(f"{float(std):.4f}" if pd.notna(std) else "-"),
                _safe(row.get("status", "-")),
            ])
        story.append(_table(ranking_table, [225, 75, 80, 70]))
        story.append(Spacer(1, 12))
        chart = _ranking_chart(ranking)
        if chart:
            story.append(Paragraph("Visualisation: Cross-validation pipeline ranking", styles["Heading3"]))
            story.append(chart)
    else:
        story.append(Paragraph("No pipeline ranking is available. Run optimisation before generating the final report.", styles["BodyText"]))

    story.append(Spacer(1, 10))
    story.append(Paragraph("5. Final Model Performance", styles["Heading2"]))
    if model_results is not None and not model_results.empty:
        model_table = [[_safe(column) for column in model_results.columns]]
        for _, row in model_results.iterrows():
            values = []
            for value in row.tolist():
                values.append(_safe(f"{float(value):.4f}" if isinstance(value, (int, float)) and not isinstance(value, bool) else value))
            model_table.append(values)
        story.append(_table(model_table))
    else:
        story.append(Paragraph("Held-out test model comparison has not been run yet.", styles["BodyText"]))

    story.append(Spacer(1, 10))
    story.append(Paragraph("6. Recommendations", styles["Heading2"]))
    for index, recommendation in enumerate(recommendations, start=1):
        story.append(Paragraph(f"{index}. {_safe(recommendation)}", styles["BodyText"]))
        story.append(Spacer(1, 3))

    story.append(Spacer(1, 10))
    story.append(Paragraph("7. Limitations", styles["Heading2"]))
    limitations = (
        "The quality score is descriptive and is not a universal measure of dataset suitability. "
        "Pipeline selection is based on training-set cross-validation; held-out test results must be interpreted on the single available sample. "
        "Results depend on the dataset, random seed, feature exclusions, split and candidate configurations. "
        "No causal improvement is claimed and the experiment does not establish external validity."
    )
    story.append(Paragraph(limitations, styles["BodyText"]))

    doc.build(story)
    return buffer.getvalue()
