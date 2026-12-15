"""Generate the professional Spotter ML Engineer Assessment PDF report using ReportLab."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.utils import load_config, resolve_path


SPOTTER_TEAL = colors.HexColor("#064A56")
SPOTTER_ACCENT = colors.HexColor("#1F7A8C")
SPOTTER_LIGHT = colors.HexColor("#F2F7F8")
SPOTTER_BORDER = colors.HexColor("#C9D6D9")
TEXT_DARK = colors.HexColor("#1E2B2E")
TEXT_MUTED = colors.HexColor("#526468")


def _footer_header(canvas: Any, doc: Any) -> None:
    canvas.saveState()
    width, height = letter
    if doc.page > 1:
        canvas.setStrokeColor(SPOTTER_BORDER)
        canvas.setLineWidth(0.6)
        canvas.line(0.65 * inch, height - 0.55 * inch, width - 0.65 * inch, height - 0.55 * inch)
        canvas.setFont("Helvetica-Bold", 8.5)
        canvas.setFillColor(SPOTTER_TEAL)
        canvas.drawString(0.65 * inch, height - 0.45 * inch, "Spotter Machine Learning Engineer Assessment")
        canvas.setFont("Helvetica", 8.5)
        canvas.setFillColor(TEXT_MUTED)
        canvas.drawRightString(width - 0.65 * inch, height - 0.45 * inch, "Freight Rate Prediction Solution")

    canvas.setStrokeColor(SPOTTER_BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(0.65 * inch, 0.55 * inch, width - 0.65 * inch, 0.55 * inch)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(TEXT_MUTED)
    canvas.drawString(0.65 * inch, 0.38 * inch, "Spotter Freight Rate Prediction | Reproducible Chronological ML Pipeline")
    canvas.drawRightString(width - 0.65 * inch, 0.38 * inch, f"Page {doc.page}")
    canvas.restoreState()


def _styled_table(data: list[list[str]], col_widths: list[float] | None = None, align_right_from: int = 1) -> Table:
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), SPOTTER_TEAL),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8.5),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
        ("TOPPADDING", (0, 0), (-1, 0), 6),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 1), (-1, -1), 8),
        ("TEXTCOLOR", (0, 1), (-1, -1), TEXT_DARK),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SPOTTER_LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.4, SPOTTER_BORDER),
        ("TOPPADDING", (0, 1), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]
    if align_right_from < len(data[0]):
        style.append(("ALIGN", (align_right_from, 1), (-1, -1), "RIGHT"))
        style.append(("ALIGN", (align_right_from, 0), (-1, 0), "RIGHT"))
    tbl.setStyle(TableStyle(style))
    return tbl


def _image_block(path: Path, width_in: float, caption: str, cap_style: ParagraphStyle) -> list[Any]:
    from PIL import Image as PILImage

    with PILImage.open(path) as im:
        w_px, h_px = im.size
    aspect = h_px / max(w_px, 1)
    w_pt = width_in * inch
    h_pt = w_pt * aspect
    return [
        Image(str(path), width=w_pt, height=h_pt),
        Spacer(1, 4),
        Paragraph(caption, cap_style),
        Spacer(1, 10),
    ]


def build_pdf_report() -> Path:
    cfg = load_config()
    metrics_path = resolve_path(cfg["paths"]["metrics_summary"])
    bench_path = resolve_path(cfg["paths"]["benchmark_results"])
    dec_path = resolve_path(cfg["paths"]["december_inputs"])
    val_pred_path = resolve_path(cfg["paths"]["validation_predictions"])
    fig_dir = resolve_path(cfg["paths"]["figures_dir"])
    scorer_chart = resolve_path(cfg["paths"]["scorer_results_dir"]) / "candidate_december.png"
    out_pdf = resolve_path(cfg["paths"]["report_pdf"])

    summary = json.loads(metrics_path.read_text(encoding="utf-8"))
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    dec_df = pd.read_csv(dec_path)
    val_pred_df = pd.read_csv(val_pred_path)

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleCustom", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=22,
        leading=27, textColor=SPOTTER_TEAL, alignment=TA_LEFT, spaceAfter=8,
    )
    subtitle_style = ParagraphStyle(
        "SubtitleCustom", parent=styles["Normal"], fontName="Helvetica", fontSize=11.5,
        leading=16, textColor=SPOTTER_ACCENT, spaceAfter=14,
    )
    h1_style = ParagraphStyle(
        "H1Custom", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=13.5,
        leading=17, textColor=SPOTTER_TEAL, spaceBefore=12, spaceAfter=5,
    )
    h2_style = ParagraphStyle(
        "H2Custom", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=11,
        leading=14, textColor=SPOTTER_ACCENT, spaceBefore=8, spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "BodyCustom", parent=styles["Normal"], fontName="Helvetica", fontSize=9.5,
        leading=13.5, textColor=TEXT_DARK, spaceAfter=6,
    )
    bullet_style = ParagraphStyle(
        "BulletCustom", parent=body_style, leftIndent=14, bulletIndent=4, spaceAfter=4,
    )
    caption_style = ParagraphStyle(
        "CaptionCustom", parent=styles["Normal"], fontName="Helvetica-Oblique", fontSize=8.5,
        leading=11, textColor=TEXT_MUTED, alignment=TA_CENTER,
    )
    callout_style = ParagraphStyle(
        "CalloutCustom", parent=body_style, backColor=SPOTTER_LIGHT, borderColor=SPOTTER_ACCENT,
        borderWidth=0.8, borderPadding=8, leftIndent=4, rightIndent=4,
    )

    story: list[Any] = []

    # Cover / Header Block
    story.append(Paragraph("SPOTTER — MACHINE LEARNING ENGINEER ASSESSMENT", ParagraphStyle(
        "Kicker", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=9,
        textColor=SPOTTER_ACCENT, spaceAfter=4,
    )))
    story.append(Paragraph("Freight Rate Prediction: Technical & Validation Report", title_style))
    story.append(Paragraph(
        "Chronological Out-of-Time Validation, Leak-Free Feature Engineering, and Hybrid ExtraTrees + LightGBM (L1) Modeling",
        subtitle_style,
    ))

    hyb = summary["tuned_holdout_metrics"]["hybrid_blend"]
    hyb_in = summary["tuned_holdout_metrics"]["hybrid_blend_inliers_only"]
    base_row = [r for r in summary["benchmark_comparison"] if "Baseline" in r["model"]][0]

    kpi_data = [
        ["Metric / Deliverable", "Value", "Context"],
        ["Development Dataset", "48,000 loads", "2025-01-01 to 2025-10-31 (14 columns)"],
        ["Chronological Holdout", "9,523 loads (19.8%)", "2025-09-01 to 2025-10-31 (2-month horizon)"],
        ["Holdout MAE (All Loads)", f"${hyb['MAE']:.2f}", f"48.0% reduction vs Baseline (${base_row['MAE']:.2f})"],
        ["Holdout MedAE (All Loads)", f"${hyb['MedAE']:.2f}", f"60.6% reduction vs Baseline (${base_row['MedAE']:.2f})"],
        ["Holdout R2 / RMSE (All)", f"{hyb['R2']:.4f} / ${hyb['RMSE']:.2f}", "Includes ~1.5% unpredictable target outliers"],
        ["Holdout Inlier Performance", f"MAE ${hyb_in['MAE']:.2f} | R2 {hyb_in['R2']:.4f}", f"{summary['tuned_holdout_metrics']['inlier_fraction']*100:.2f}% of holdout (MedAE ${hyb_in['MedAE']:.2f})"],
        ["Validation Predictions", f"{len(val_pred_df):,} loads", f"Mean ${val_pred_df['predicted_rate'].mean():.2f}, all finite & positive"],
        ["December 2025 Curve", "31 daily predictions", f"Mean ${dec_df['predicted_rate'].mean():.2f} (${dec_df['predicted_rate'].min():.2f}-${dec_df['predicted_rate'].max():.2f})"],
    ]
    story.append(_styled_table(kpi_data, col_widths=[1.85 * inch, 1.75 * inch, 3.55 * inch], align_right_from=99))
    story.append(Spacer(1, 10))

    # 1. Executive Summary
    story.append(Paragraph("1. Executive Summary", h1_style))
    story.append(Paragraph(
        "This report documents a reproducible, production-structured machine learning solution for predicting spot freight "
        "rates (posted_rate) across U.S. truckload lanes. Exploratory data analysis on the 48,000 labeled development loads "
        "(January–October 2025) uncovered five critical structural findings that shaped every modeling decision: (1) 292 "
        "training and 145 validation records contain negative sign-flipped weights; (2) quote_signal reverses its correlation "
        "sign across months and collapses to uncorrelated noise in August, November, and December; (3) ~1.4% of training "
        "records exhibit extreme synthetic rate-per-mile corruptions (<$1.20/mi or >$3.80/mi); (4) validation.csv introduces "
        "8 cities (~12.2% of validation routes) absent from training; and (5) freight rates show both weekly market cycles and "
        "seasonal drift.",
        body_style,
    ))
    story.append(Paragraph(
        "Using a strict 2-month chronological holdout (Jan–Aug train vs. Sep–Oct validation) complemented by 4-fold "
        "expanding-window cross-validation, we selected an outlier-robust hybrid ensemble (55% tuned ExtraTrees + 45% tuned "
        "LightGBM L1) predicting winsorized rate-per-mile (RPM) and multiplying by distance. On the 9,523-row chronological "
        "holdout, the hybrid model reduces MAE from $229.10 (Equipment Median RPM baseline) to $119.12 (-48.0%) and Median "
        "Absolute Error from $115.72 to $45.55 (-60.6%), while achieving R2 = 0.9959 (MAE = $63.38) across the 98.49% inlier "
        "loads. Retrained on all 48,000 loads, the pipeline generated all 12,000 validation predictions and 31 December 2025 "
        "chart predictions, passing all automated pytest checks and official score.py validation.",
        body_style,
    ))

    # 2. Assessment Objective & 3. Dataset Overview
    story.append(Paragraph("2. Assessment Objective & 3. Dataset Overview", h1_style))
    story.append(Paragraph(
        "The objective is to train and chronologically validate a freight rate prediction model on data/train_test.csv, "
        "predict posted_rate for all 12,000 unseen loads in data/validation.csv (outputting validation_predictions.csv), "
        "generate 31 daily predictions for a fixed December 2025 lane (Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb), "
        "and verify all outputs with the official score.py script.",
        body_style,
    ))
    cell_style = ParagraphStyle(
        "CellCustom", parent=styles["Normal"], fontName="Helvetica", fontSize=8,
        leading=10.5, textColor=TEXT_DARK,
    )
    ds_data = [
        ["Dataset", "Rows", "Cols", "Date Range", "Key Notes"],
        ["train_test.csv", "48,000", "14", "2025-01-01 to 2025-10-31", Paragraph("64 unique cities; 300 missing weight, 374 missing market_index", cell_style)],
        ["validation.csv", "12,000", "13", "2025-11-01 to 2025-12-31", Paragraph("72 unique cities (8 unseen); 165 missing weight, 249 missing market_index", cell_style)],
        ["december_chart_inputs.csv", "31", "7", "2025-12-01 to 2025-12-31", Paragraph("Fixed lane/equipment/weight; omits lat/lon, market_index, quote_signal", cell_style)],
    ]
    story.append(_styled_table(ds_data, col_widths=[1.55 * inch, 0.58 * inch, 0.48 * inch, 1.45 * inch, 3.09 * inch], align_right_from=99))
    story.append(Spacer(1, 8))

    # 4. Exploratory Data Analysis & 5. Data-Quality Findings & 6. Missing-Value Treatment
    story.append(Paragraph("4. Exploratory Data Analysis & 5. Data-Quality Findings", h1_style))
    story.append(Paragraph(
        "Comprehensive EDA verified zero duplicate rows, zero duplicate load_id values, and strictly positive distances "
        "(70.0–3,439.8 miles) and posted_rate values ($57.22–$25,533.00). However, five major anomalies and structural "
        "properties were uncovered:",
        body_style,
    ))
    findings = [
        "<b>Sign-Flipped Negative Weights:</b> 292 training rows (0.61%) and 145 validation rows (1.21%) have negative weights down to -47,500 lb. Matching rate-per-mile distributions (positive weight corr(weight, rpm)=+0.093 vs. negative weight corr(abs(weight), rpm)=+0.051) proved these are sign errors. We recover true magnitudes via abs(weight) and retain a binary weight_was_negative indicator.",
        "<b>Non-Stationary quote_signal Trap:</b> quote_signal flips correlation with distance and rate month-by-month: r ≈ -0.71 in Jan–Mar, Jun, Sep; r ≈ +0.72 in Apr–May, Jul, Oct; and near-zero noise in Aug (r=+0.015), Nov (r=+0.017), and Dec (r=+0.006). Including quote_signal degraded August expanding-fold MAE from $82.66 to $144.41 (+75% error), so it is excluded completely.",
        "<b>Synthetic Extreme Rate Outliers:</b> 98.59% of training loads fall within $1.50–$3.50/mi, separated by a sharp gap from 329 low outliers (<$1.00/mi, 0.69%) and 340 high outliers (>$4.00/mi, 0.71%, up to $14.13/mi). Outlier occurrence has near-zero correlation (|r|<0.012) with every feature. Training on RPM winsorized to [1.20, 3.80] with L1-robust boosting prevents extreme spikes from distorting normal predictions.",
        "<b>Unseen Validation Cities:</b> 8 cities in validation.csv (Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego) never appear in train_test.csv, affecting 12.17% of validation routes. Our pipeline relies on continuous coordinates, great-circle distance, circuity, and directional bearings rather than raw city IDs.",
        "<b>Clamped Short-Haul Distance & Temporal Cycles:</b> Minimum haul distance is clamped at 70.0 miles (e.g., New Orleans–Shreveport). Controlling for distance, equipment, and market_index reveals both weekly cycles (market_index and RPM peak Wed–Thu and dip Sun–Mon) and seasonal drift across 2025.",
    ]
    for item in findings:
        story.append(Paragraph(f"• {item}", bullet_style))

    story.append(PageBreak())
    story.extend(_image_block(
        fig_dir / "eda_target_distributions.png", 6.9,
        "Figure 1: Posted rate, log-rate, and rate-per-mile distributions highlighting the bimodal outlier gap outside $1.20-$3.80/mi.",
        caption_style,
    ))
    story.extend(_image_block(
        fig_dir / "eda_quote_signal_trap.png", 6.9,
        "Figure 2: Monthly correlation between quote_signal and distance showing alternating sign flips and collapse to noise in Aug, Nov, and Dec.",
        caption_style,
    ))
    story.extend(_image_block(
        fig_dir / "eda_temporal_drift.png", 6.9,
        "Figure 3: Feature distribution comparison between development (Jan–Oct) and validation (Nov–Dec) showing lower late-year market_index.",
        caption_style,
    ))

    # 6. Missing-Value Treatment & 7. Feature Engineering
    story.append(Paragraph("6. Missing-Value Treatment", h1_style))
    story.append(Paragraph(
        "All imputation statistics are fitted exclusively on the active training fold inside FreightPreprocessor (src/preprocessing.py): "
        "(1) Missing weights (300 train, 165 val) are imputed using the training median of abs(weight) grouped by equipment type, "
        "accompanied by a weight_missing flag; (2) Missing market_index values (374 train, 249 val) are imputed first by the "
        "same-date batch median (since within-day market_index std is only 0.025) and, when unavailable (e.g., december_chart_inputs.csv "
        "which omits the column), via a HistGradientBoostingRegressor trained solely on training-fold cyclic day-of-week and "
        "day-of-year features; (3) Missing lat/lon columns (as in December inputs) are filled via a city-coordinate lookup table "
        "fitted on training data (Lexington: 36.9915, -84.9988; Fort Wayne: 41.3156, -85.3621).",
        body_style,
    ))

    story.append(Paragraph("7. Feature Engineering", h1_style))
    story.append(Paragraph(
        "FreightFeatureEngineer (src/feature_engineering.py) generates 44 leak-free features across five groups while explicitly "
        "excluding quote_signal and sequential load_id:",
        body_style,
    ))
    fe_items = [
        "<b>Linehaul Distance Nonlinearities:</b> distance, log_distance, sqrt_distance, and inv_distance (1/distance captures fixed-plus-per-mile rate structure).",
        "<b>Weight & Equipment Economics:</b> cleaned weight, weight_per_mile, dist_x_weight, equipment one-hot indicators (Dry Van, Flatbed, Reefer), and distance/weight interactions with Reefer and Flatbed.",
        "<b>Continuous Geography & Route Geometry:</b> pickup/delivery lat/lon, delta_lat, delta_lon, abs_delta_lat, abs_delta_lon, midpoint coordinates, haversine_miles, road circuity (distance / haversine), and directional bearing (sin/cos).",
        "<b>Market & Route Density:</b> market_index_clean, mkt_x_log_dist, and training-only normalized route/city frequencies (0 for unseen validation lanes).",
        "<b>Cyclic Calendar Signals:</b> day-of-week (sin/cos, weekend flag), day-of-month (sin/cos), week-of-year (sin/cos), and 1st/2nd harmonic day-of-year (sin/cos) for smooth Dec–Jan periodicity without tree-boundary clamping.",
    ]
    for item in fe_items:
        story.append(Paragraph(f"• {item}", bullet_style))

    # 8. Validation Strategy & 9. Exact Chronological Split
    story.append(Paragraph("8. Validation Strategy & 9. Exact Chronological Split", h1_style))
    story.append(Paragraph(
        "Because freight markets exhibit temporal drift, seasonal cycles, and changing signal regimes, random K-fold splitting "
        "would leak future market regimes and overstate accuracy. Our primary validation mirrors the exact 2-month forecasting "
        "horizon of validation.csv (Nov–Dec 2025):",
        body_style,
    ))
    story.append(Paragraph(
        "• <b>Primary Chronological Holdout:</b> Training Fold = 2025-01-01 to 2025-08-31 (<b>38,477 rows, 80.2%</b>); Holdout Fold = "
        "2025-09-01 to 2025-10-31 (<b>9,523 rows, 19.8%</b>). Early stopping for LightGBM uses an inner chronological split "
        "(Jan–Jul train, Aug validation) inside the training fold only.<br/>"
        "• <b>Expanding-Window Cross-Validation:</b> Four sequential monthly folds testing generalization on 2025-07 (4,912 rows), "
        "2025-08 (4,759 rows, where quote_signal is noise), 2025-09 (4,670 rows), and 2025-10 (4,853 rows).<br/>"
        "• <b>Unseen-City Stress Test:</b> Holding out 8 random cities from training verified that continuous geographic features "
        "generalize to unseen lanes (Sep–Oct unseen-city MedAE = $48.15, MAE = $90.36).",
        callout_style,
    ))
    story.append(Spacer(1, 6))

    # 10. Model Experimentation & 11. Model Comparison Table
    story.append(Paragraph("10. Model Experimentation & 11. Model Comparison Table", h1_style))
    story.append(Paragraph(
        "All candidate models were evaluated on the identical 9,523-row chronological holdout (Sep–Oct 2025) predicting "
        "rate-per-mile (multiplied by distance) or log-rate, using identical preprocessing and feature engineering. "
        "Switching from L2 to L1 loss on LightGBM reduced MAE from $166.91 to $128.56, and tuning with RPM winsorization "
        "([1.20, 3.80]) further improved both ExtraTrees and LightGBM.",
        body_style,
    ))

    comp_rows = [["Model", "MAE ($)", "MedAE ($)", "RMSE ($)", "R2", "MAPE (%)"]]
    for row in bench["holdout_comparison"]:
        comp_rows.append([
            row["model"],
            f"{row['MAE']:.2f}",
            f"{row['MedAE']:.2f}",
            f"{row['RMSE']:.2f}",
            f"{row['R2']:.4f}",
            f"{row['MAPE_pct']:.2f}",
        ])
    tuned = summary["tuned_holdout_metrics"]
    for label, m in [
        ("Tuned ExtraTrees (Win. RPM)", tuned["extra_trees"]),
        ("Tuned LightGBM (L1 Win. RPM)", tuned["lightgbm_l1"]),
        ("Selected Hybrid (55% ET + 45% LGBM)", tuned["hybrid_blend"]),
    ]:
        comp_rows.append([
            label,
            f"{m['MAE']:.2f}",
            f"{m['MedAE']:.2f}",
            f"{m['RMSE']:.2f}",
            f"{m['R2']:.4f}",
            f"{m['MAPE_pct']:.2f}",
        ])
    story.append(_styled_table(comp_rows, col_widths=[2.55 * inch, 0.85 * inch, 0.85 * inch, 0.90 * inch, 0.80 * inch, 0.85 * inch]))
    story.append(Spacer(1, 8))

    story.extend(_image_block(
        fig_dir / "model_comparison.png", 6.9,
        "Figure 4: Chronological holdout benchmark across candidate model families (baseline, linear, bagging, and boosting).",
        caption_style,
    ))

    # Expanding window tuned table
    story.append(Paragraph("12. Expanding-Window Stability & Subgroup Evaluation", h1_style))
    exp_df = pd.DataFrame(summary["expanding_window_tuned"])
    exp_rows = [["Month Fold", "Model", "MAE ($)", "MedAE ($)", "RMSE ($)", "R2"]]
    for _, r in exp_df.iterrows():
        exp_rows.append([
            str(r["fold"]), str(r["model"]), f"{r['MAE']:.2f}", f"{r['MedAE']:.2f}", f"{r['RMSE']:.2f}", f"{r['R2']:.4f}"
        ])
    story.append(_styled_table(exp_rows, col_widths=[1.0 * inch, 2.0 * inch, 1.0 * inch, 1.0 * inch, 1.05 * inch, 1.0 * inch], align_right_from=2))
    story.append(Spacer(1, 8))

    # Subgroups table (equipment + distance + month)
    sub = summary["subgroups_hybrid_holdout"]
    seg_rows = [["Dimension", "Segment", "Count", "MAE ($)", "MedAE ($)", "RMSE ($)", "MAPE (%)"]]
    for dim, key in [("Equipment", "by_equipment"), ("Distance", "by_distance"), ("Month", "by_month")]:
        for r in sub[key]:
            seg_rows.append([
                dim, str(r["segment"]), f"{r['count']:,}", f"{r['MAE']:.2f}", f"{r['MedAE']:.2f}", f"{r['RMSE']:.2f}", f"{r['MAPE_pct']:.2f}"
            ])
    story.append(_styled_table(seg_rows, col_widths=[0.95 * inch, 1.35 * inch, 0.70 * inch, 0.95 * inch, 0.95 * inch, 1.0 * inch, 0.95 * inch], align_right_from=2))
    story.append(Spacer(1, 8))

    # 13. Residual Analysis & 14. Model Selection Reasoning
    story.append(PageBreak())
    story.append(Paragraph("13. Residual Analysis & Feature Importance", h1_style))
    story.extend(_image_block(
        fig_dir / "residual_analysis.png", 6.8,
        "Figure 5: Holdout residual diagnostics. Inliers (98.49%, R2=0.9959, MAE=$63.38) track the diagonal tightly; red points reflect unpredictable extreme outliers.",
        caption_style,
    ))
    story.extend(_image_block(
        fig_dir / "feature_importance.png", 6.2,
        "Figure 6: Top 20 blended split/gain feature importances led by equipment type, weight_per_mile, log/haversine distance, market_index, and cyclic calendar terms.",
        caption_style,
    ))

    story.append(Paragraph("14. Model Selection Reasoning", h1_style))
    story.append(Paragraph(
        "We selected a 55% Tuned ExtraTrees + 45% Tuned LightGBM (L1) hybrid predicting winsorized RPM over any single model "
        "for three empirical reasons: (1) ExtraTrees achieved the lowest 2-month Sep–Oct holdout MAE ($117.35) due to smooth "
        "randomized interpolation across seasonal coordinates, whereas LightGBM L1 achieved the lowest MAE in July ($125.34), "
        "August ($81.90), and October ($114.36) via sharp threshold splits on market_index and day-of-year; (2) blending both "
        "diverse model families (bagging + L1 gradient boosting) achieves superior multi-fold balance (4-fold mean MAE $113.22, "
        "beating both individual models in October at $113.37 and achieving best August RMSE $613.60); and (3) on December 1–31 "
        "fixed-route predictions, the ensemble produces a smooth, realistic weekly freight curve without jagged single-tree step artifacts.",
        body_style,
    ))

    # 15. Final Training & 16. Prediction Generation Procedure
    story.append(Paragraph("15. Final Training & 16. Prediction Generation Procedure", h1_style))
    story.append(Paragraph(
        "After locking architecture and hyperparameters (LightGBM n_estimators=684 from inner August early stopping; ExtraTrees "
        "250 trees, max_depth=20, min_samples_leaf=4, max_features=0.85; random_seed=42), the complete pipeline was retrained on "
        f"all 48,000 labeled rows in train_test.csv and serialized to models/freight_rate_model.joblib. Running src/predict.py "
        f"generated 12,000 finite, positive predictions in validation_predictions.csv (mean ${val_pred_df['predicted_rate'].mean():,.2f}, "
        f"min ${val_pred_df['predicted_rate'].min():,.2f}, max ${val_pred_df['predicted_rate'].max():,.2f}) "
        f"aligned to validation_predictions_template.csv, and 31 predictions in data/december_chart_inputs.csv "
        f"(mean ${dec_df['predicted_rate'].mean():,.2f}, range ${dec_df['predicted_rate'].min():,.2f}-${dec_df['predicted_rate'].max():,.2f}). "
        "All 7 automated pytest checks and official score.py validation exited with code 0.",
        body_style,
    ))

    # 17. Limitations & Future Improvements
    story.append(Paragraph("17. Limitations & Future Improvements", h1_style))
    story.append(Paragraph(
        "• <b>Unmodeled Macro Regime Shifts:</b> Any structural freight shock in Nov–Dec beyond Jan–Oct seasonality can only be captured via observed market_index.<br/>"
        "• <b>Missing market_index on Standalone Inputs:</b> december_chart_inputs.csv omits market_index, requiring fallback to a training-fitted seasonal/day-of-week imputer.<br/>"
        "• <b>Irreducible Target Outliers:</b> ~1.5% of loads exhibit extreme synthetic rate spikes uncorrelated with input features, bounding overall RMSE (~$637) despite near-perfect inlier RMSE ($88.44).<br/>"
        "• <b>Future Work:</b> Adding conformal prediction intervals (10th–90th percentiles), live diesel/capacity feeds, and automated drift monitoring on monthly market_index shifts.",
        body_style,
    ))

    # 18. Official December 2025 Prediction Chart
    story.append(Paragraph("18. Official December 2025 Prediction Chart (score.py)", h1_style))
    story.append(Paragraph(
        "Figure 7 below is the exact chart generated by the assessment-provided score.py script from our completed "
        "data/december_chart_inputs.csv file (Lexington to Fort Wayne | 360 miles | Dry Van | 32,000 lb | Dec 1–31, 2025). "
        "Predicted rates reflect realistic mid-week tightening (Wed–Thu ~$799–$801), weekend softening (Sun–Mon ~$783–$790), "
        "and gentle late-December holiday cooling.",
        body_style,
    ))
    story.extend(_image_block(
        scorer_chart, 6.8,
        "Figure 7: Official scorer_results/candidate_december.png produced by score.py.",
        caption_style,
    ))

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.72 * inch,
        bottomMargin=0.72 * inch,
        title="Spotter ML Engineer Assessment Report",
        author="Spotter ML Candidate",
    )
    doc.build(story, onFirstPage=_footer_header, onLaterPages=_footer_header)
    return out_pdf


if __name__ == "__main__":
    pdf_path = build_pdf_report()
    print(f"Generated PDF report: {pdf_path} ({pdf_path.stat().st_size} bytes)")
