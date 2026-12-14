from io import BytesIO
from datetime import datetime
import pandas as pd
from xml.sax.saxutils import escape
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle


_TABLE_HEADER_STYLE = ParagraphStyle(
    "ReportTableHeader",
    fontName="Helvetica-Bold",
    fontSize=8,
    leading=9,
    textColor=colors.white,
)
_TABLE_CELL_STYLE = ParagraphStyle(
    "ReportTableCell",
    fontName="Helvetica",
    fontSize=8,
    leading=9,
    textColor=colors.black,
    splitLongWords=1,
)


def _safe(value) -> str:
    return escape("" if value is None else str(value))


def _table(data, widths=None) -> Table:
    wrapped_data = [
        [
            cell if isinstance(cell, Paragraph) else Paragraph(str(cell), _TABLE_HEADER_STYLE if row_index == 0 else _TABLE_CELL_STYLE)
            for cell in row
        ]
        for row_index, row in enumerate(data)
    ]
    table = Table(wrapped_data, colWidths=widths, repeatRows=1, splitByRow=1, splitInRow=1)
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


def _model_result_tables(model_results: pd.DataFrame, available_width: float) -> list[Table]:
    columns = list(model_results.columns)
    if not columns:
        return []
    if len(columns) > 5:
        repeated_columns = list(range(min(2, len(columns))))
        metric_columns = list(range(len(repeated_columns), len(columns)))
        column_groups = [
            repeated_columns + metric_columns[start:start + 3]
            for start in range(0, len(metric_columns), 3)
        ]
    else:
        column_groups = [list(range(len(columns)))]

    tables = []
    for column_group in column_groups:
        headers = [_safe(str(columns[index]).replace("_", " ")) for index in column_group]
        rows = [headers]
        for _, row in model_results.iterrows():
            values = []
            for index in column_group:
                value = row.iloc[index]
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    value = f"{float(value):.4f}"
                values.append(_safe(value))
            rows.append(values)
        widths = [available_width / len(column_group)] * len(column_group)
        tables.append(_table(rows, widths))
    return tables


def _draw_page_footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
    canvas.setLineWidth(0.5)
    canvas.line(doc.leftMargin, 13 * mm, A4[0] - doc.rightMargin, 13 * mm)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.setFont("Helvetica", 8)
    canvas.drawString(doc.leftMargin, 8 * mm, "CleanIQ | Analysis report")
    canvas.drawRightString(A4[0] - doc.rightMargin, 8 * mm, f"Page {doc.page}")
    canvas.restoreState()


def generate_pdf_report(title: str, overview: dict, quality: dict, recommendations: list[str],
                        ranking: pd.DataFrame | None = None,
                        model_results: pd.DataFrame | None = None,
                        before_after: dict | None = None) -> bytes:
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=18 * mm, leftMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=19 * mm)
    styles = getSampleStyleSheet()
    section_style = ParagraphStyle(
        "ReportSection",
        parent=styles["Heading2"],
        fontSize=13,
        leading=16,
        textColor=colors.HexColor("#102A43"),
        spaceBefore=8,
        spaceAfter=5,
        keepWithNext=True,
    )
    recommendation_style = ParagraphStyle(
        "ReportRecommendation",
        parent=styles["BodyText"],
        leftIndent=12,
        firstLineIndent=-12,
        spaceAfter=4,
    )
    story = [
        Paragraph(_safe(title), styles["Title"]),
        Paragraph(datetime.now().strftime("%d %B %Y, %H:%M:%S"), styles["Normal"]),
        Spacer(1, 8),
        Paragraph("1. Dataset Overview", section_style),
    ]

    overview_rows = [["Item", "Value"]]
    for key, value in overview.items():
        overview_rows.append([_safe(key), _safe(value)])
    story.append(_table(overview_rows, [doc.width * 0.30, doc.width * 0.70]))

    story.append(Paragraph("2. Before-and-After Statistics", section_style))
    before_after = before_after or {}
    comparison_rows = [["Statistic", "Before", "After"]]
    comparison_rows.append(["Rows", _safe(before_after.get("before_rows", "-")), _safe(before_after.get("after_rows", "-"))])
    comparison_rows.append(["Columns", _safe(before_after.get("before_columns", "-")), _safe(before_after.get("after_columns", "-"))])
    comparison_rows.append(["Missing values", _safe(before_after.get("before_missing", "-")), _safe(before_after.get("after_missing", "-"))])
    comparison_rows.append(["Duplicate rows", _safe(before_after.get("before_duplicates", "-")), _safe(before_after.get("after_duplicates", "-"))])
    comparison_rows.append(["Data quality score", _safe(before_after.get("before_quality_score", "-")),
                            _safe(before_after.get("after_quality_score", "-"))])
    comparability = before_after.get("quality_scores_comparable")
    comparability_text = (
        "Yes" if comparability is True
        else "No / schema changed" if comparability is False
        else "Not assessed"
    )
    comparison_rows.append([
        "Quality scores comparable",
        "—",
        comparability_text,
    ])
    story.append(_table(comparison_rows, [doc.width * 0.46, doc.width * 0.27, doc.width * 0.27]))

    story.append(Paragraph("3. Identified Data Quality Issues", section_style))
    quality_rows = [["Measure", "Result"]]
    quality_rows.extend([
        ["Data quality score", f"{quality.get('quality_score', '-')} / 100"],
        ["Missing values", f"{quality.get('missing_pct', '-')}%"],
        ["Duplicate rows", _safe(quality.get("duplicate_count", "-"))],
        ["IQR outlier rows", _safe(quality.get("outlier_count", "-"))],
        ["Constant columns", _safe(", ".join(map(str, quality.get("constant_columns", []))) or "None")],
        ["Infinite values", _safe(quality.get("infinite_count", "-"))],
    ])
    story.append(_table(quality_rows, [doc.width * 0.46, doc.width * 0.54]))

    story.append(Paragraph("4. Cleaning Strategies Evaluated", section_style))
    if ranking is not None and not ranking.empty:
        ranking_table = [["Pipeline", "Mean score", "Std. deviation", "Seconds", "Status / reason"]]
        for _, row in ranking.head(12).iterrows():
            mean = row.get("mean_score")
            std = row.get("std_score")
            ranking_table.append([
                _safe(row.get("pipeline", "-")),
                _safe(f"{float(mean):.4f}" if pd.notna(mean) else "Not available"),
                _safe(f"{float(std):.4f}" if pd.notna(std) else "-"),
                _safe(f"{float(row.get('elapsed_seconds')):.2f}" if pd.notna(row.get("elapsed_seconds")) else "-"),
                _safe(
                    f"{row.get('status', '-')}: {row.get('reason')}"
                    if pd.notna(row.get("reason")) else row.get("status", "-")
                ),
            ])
        story.append(_table(ranking_table, [
            doc.width * 0.32, doc.width * 0.14, doc.width * 0.14,
            doc.width * 0.10, doc.width * 0.30,
        ]))
    else:
        story.append(Paragraph("No pipeline ranking is available.", styles["BodyText"]))

    story.append(Paragraph("5. Final Model Performance", section_style))
    if model_results is not None and not model_results.empty:
        story.extend(_model_result_tables(model_results, doc.width))
    else:
        story.append(Paragraph("Held-out test model comparison has not been run yet.", styles["BodyText"]))

    story.append(Paragraph("6. Recommendations", section_style))
    for index, recommendation in enumerate(recommendations, start=1):
        story.append(Paragraph(f"{index}. {_safe(recommendation)}", recommendation_style))

    story.append(Paragraph("7. Limitations", section_style))
    limitations = (
        "The data-quality score is descriptive and is not a measure of predictive performance. "
        "Candidate pipelines bundle multiple preprocessing steps, so score differences do not isolate the effect of one treatment. "
        "Cross-validation uses training folds; any held-out result describes one reserved split, not external validation. "
        "The findings are specific to this dataset, random seed, feature exclusions, split and candidate configurations. "
        "They do not establish causality or performance on new populations."
    )
    story.append(Paragraph(limitations, styles["BodyText"]))

    doc.build(story, onFirstPage=_draw_page_footer, onLaterPages=_draw_page_footer)
    return buffer.getvalue()
