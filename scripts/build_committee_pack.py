"""Build the IFRS-9 ECL Committee Pack PDF and Executive One-Pager.

Reads cleaned parquet data and the figures produced by notebooks 01-06,
assembles a multi-page stakeholder-style PDF using matplotlib's PdfPages
(no external PDF dependency).

Run from project root:
    python scripts/build_committee_pack.py

Outputs:
    reports/ecl_committee_pack.pdf
    reports/exec_summary_onepager.pdf
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

PROC = ROOT / "data" / "processed"
FIG = ROOT / "reports" / "figures"
OUT = ROOT / "reports"

PAGE_W, PAGE_H = 8.5, 11.0   # US letter, inches

# Colours
INK = "#264653"
TEAL = "#2a9d8f"
RED = "#e63946"
GREY = "#666666"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def new_page() -> plt.Figure:
    fig = plt.figure(figsize=(PAGE_W, PAGE_H))
    fig.patch.set_facecolor("white")
    return fig


def add_header(fig: plt.Figure, title: str, subtitle: str | None = None):
    fig.text(0.075, 0.945, title, fontsize=22, fontweight="bold", color=INK)
    if subtitle:
        fig.text(0.075, 0.918, subtitle, fontsize=10, color=GREY, style="italic")
    fig.add_artist(plt.Line2D([0.075, 0.925], [0.905, 0.905],
                              color=INK, linewidth=0.7,
                              transform=fig.transFigure))


def add_footer(fig: plt.Figure, page_num: int, total_pages: int):
    fig.text(0.5, 0.04,
             f"IFRS-9 ECL Committee Pack  —  page {page_num} of {total_pages}",
             ha="center", fontsize=8, color=GREY)


def add_section_header(fig: plt.Figure, y: float, text: str):
    fig.text(0.075, y, text, fontsize=13, fontweight="bold", color=TEAL)
    fig.add_artist(plt.Line2D([0.075, 0.925], [y - 0.012, y - 0.012],
                              color=TEAL, linewidth=0.4, alpha=0.7,
                              transform=fig.transFigure))


def add_paragraph(fig: plt.Figure, x: float, y: float, w: float, text: str,
                  fontsize: int = 9, color: str = "black"):
    fig.text(x, y, text, fontsize=fontsize, color=color, ha="left", va="top",
             wrap=True, transform=fig.transFigure)


def add_image(fig: plt.Figure, name: str, left: float, bottom: float,
              width: float, height: float):
    img = mpimg.imread(str(FIG / name))
    ax = fig.add_axes([left, bottom, width, height])
    ax.imshow(img)
    ax.axis("off")


def add_table(fig: plt.Figure, df: pd.DataFrame, left: float, bottom: float,
              width: float, height: float, col_widths: list[float] | None = None):
    ax = fig.add_axes([left, bottom, width, height])
    ax.axis("off")
    df_str = df.astype(object).where(df.notna(), "")
    table = ax.table(
        cellText=df_str.values.tolist(),
        colLabels=df_str.columns.tolist(),
        cellLoc="center", loc="upper left",
        colWidths=col_widths,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.35)
    # Style header row
    for j in range(len(df_str.columns)):
        cell = table[0, j]
        cell.set_facecolor(INK)
        cell.set_text_props(color="white", fontweight="bold")
    # Zebra-stripe body
    for i in range(1, len(df_str) + 1):
        for j in range(len(df_str.columns)):
            cell = table[i, j]
            cell.set_facecolor("#f5f5f5" if i % 2 == 0 else "white")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_context() -> dict:
    static = pd.read_parquet(PROC / "loan_static.parquet")
    snaps = pd.read_parquet(PROC / "quarterly_ecl_snapshots.parquet")
    macro = pd.read_parquet(PROC / "macro_monthly.parquet")
    period_rows = pd.read_parquet(PROC / "loan_period.parquet").shape[0]

    portfolio = (
        static.groupby("vintage", observed=True).agg(
            loans=("LOAN_ID", "count"),
            orig_upb_bn=("ORIG_UPB", lambda s: round(s.sum() / 1e9, 2)),
            avg_fico=("CSCORE_B", lambda s: int(round(s.mean()))),
            avg_oltv=("OLTV", lambda s: round(s.mean(), 1)),
            avg_rate=("ORIG_RATE", lambda s: round(s.mean(), 2)),
        ).reset_index()
    )
    portfolio.columns = ["Vintage", "Loans", "Orig UPB ($B)",
                         "Avg FICO", "Avg OLTV", "Avg Rate (%)"]

    q = (
        snaps.groupby("as_of", observed=True).agg(
            loans=("LOAN_ID", "count"),
            ead_bn=("ead_now", lambda s: round(s.sum() / 1e9, 2)),
            ecl_base_m=("ecl_base", lambda s: round(s.sum() / 1e6, 2)),
            ecl_weighted_m=("ecl_weighted", lambda s: round(s.sum() / 1e6, 2)),
            ecl_downside_m=("ecl_downside", lambda s: round(s.sum() / 1e6, 2)),
        ).reset_index()
    )
    q["as_of"] = q["as_of"].dt.strftime("%Y-%m")
    q["cov_bps"] = (q["ecl_weighted_m"] / q["ead_bn"] * 10).round(1)
    q.columns = ["As-of", "Loans", "EAD ($B)", "ECL base ($M)",
                 "ECL wtd ($M)", "ECL down ($M)", "Coverage (bps)"]

    return {
        "portfolio":    portfolio,
        "quarterly":    q,
        "n_loans":      int(static.shape[0]),
        "n_months":     int(period_rows),
        "macro_start":  macro["period"].min().strftime("%Y-%m"),
        "macro_end":    macro["period"].max().strftime("%Y-%m"),
    }


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_cover(pdf: PdfPages, ctx: dict):
    fig = new_page()
    fig.text(0.5, 0.62, "IFRS-9 ECL", ha="center",
             fontsize=44, fontweight="bold", color=INK)
    fig.text(0.5, 0.555, "Committee Pack", ha="center",
             fontsize=28, color=INK)
    fig.add_artist(plt.Line2D([0.25, 0.75], [0.52, 0.52],
                              color=TEAL, linewidth=1.5,
                              transform=fig.transFigure))
    fig.text(0.5, 0.475,
             "Quarterly results · Driver attribution · Impact assessments · PCL budget",
             ha="center", fontsize=11, color=GREY, style="italic")
    fig.text(0.5, 0.32,
             f"Coverage:  2019-Q4  →  2022-Q4 reporting dates",
             ha="center", fontsize=10, color="black")
    fig.text(0.5, 0.295,
             f"Portfolio:  {ctx['n_loans']:,} loans  /  {ctx['n_months']:,} loan-months",
             ha="center", fontsize=10, color="black")
    fig.text(0.5, 0.27,
             f"Macro overlay:  FRED ({ctx['macro_start']}  →  {ctx['macro_end']})",
             ha="center", fontsize=10, color="black")
    fig.text(0.5, 0.10, "Credit Risk Analytics",
             ha="center", fontsize=9, color=GREY)
    pdf.savefig(fig, bbox_inches=None)
    plt.close(fig)


def page_exec_summary(pdf: PdfPages, ctx: dict, page_num: int, total: int):
    fig = new_page()
    add_header(fig, "Executive Summary")
    add_paragraph(fig, 0.075, 0.875, 0.85,
        "At 2022-12 portfolio-weighted ECL stands at $7.5M against $3.9B EAD "
        "(19 bps coverage), down from a 2020-12 peak of $56.3M driven by Stage 3 "
        "unwind (COVID forbearance defaults curing and resolving through 2021–22).",
        fontsize=10)

    add_section_header(fig, 0.79, "Headline drivers across the reporting period")
    add_paragraph(fig, 0.075, 0.77, 0.85,
        "•  2019 → 2020   +$45.7M    COVID Default Migration into Stage 3 (2,101 loans)\n"
        "•  2020 → 2021   -$35.5M    Stage 2 cure to Stage 1 (1,859 loans) + S3 runoff\n"
        "•  2021 → 2022   -$13.2M    Continued cure and orderly resolution\n"
        "All three QoQ attributions close to $0.00 (audit-bar exact).",
        fontsize=10)

    add_section_header(fig, 0.62, "Impact assessments  —  anchored at 2019-12")
    impacts = pd.DataFrame([
        ["PD recalibration (train → 2022-01)",  "-$0.11M", "-1.1%"],
        ["Macro reweighting (50% downside)",    "+$1.02M", "+9.7%"],
        ["SICR threshold 2.0× → 1.06×",         "+$2.03M", "+19.2%"],
    ], columns=["Lever", "ΔECL ($M)", "ΔECL (%)"])
    add_table(fig, impacts, left=0.075, bottom=0.46, width=0.85, height=0.14,
              col_widths=[0.55, 0.225, 0.225])

    add_section_header(fig, 0.40, "PCL Budget vs Actual")
    add_paragraph(fig, 0.075, 0.385, 0.85,
        "All three quarters breach the ±30% appetite band on the naïve 5%-growth "
        "budget — including the favourable side in 2021 and 2022.  A static-growth "
        "budget cannot anticipate a COVID-scale macro shock; the operational fix "
        "is a macro-conditional projection driven by the FLI committee outlook.",
        fontsize=10)

    add_section_header(fig, 0.29, "Controls")
    add_paragraph(fig, 0.075, 0.275, 0.85,
        "•  Stage partition complete at every reporting date\n"
        "•  Per-loan to portfolio ECL reconciliation exact ($0.00)\n"
        "•  Scenario weights closure (base + up + down = 1.000)\n"
        "•  Aggregate downside ≥ base ≥ upside holds at every date\n"
        "•  QoQ attribution closes to exactly zero at every transition",
        fontsize=10)

    add_footer(fig, page_num, total)
    pdf.savefig(fig); plt.close(fig)


def page_portfolio(pdf: PdfPages, ctx: dict, page_num: int, total: int):
    fig = new_page()
    add_header(fig, "Portfolio Overview", "Fannie Mae Single-Family Loan Performance, four vintages")
    add_paragraph(fig, 0.075, 0.875, 0.85,
        "US residential mortgages across four vintages spanning three macro regimes:\n"
        "  •  2006Q4 / 2007Q1   pre-GFC peak (stressed)\n"
        "  •  2018Q1            mid-cycle baseline (lives through COVID)\n"
        "  •  2023Q1            post-pandemic, high-rate regime\n"
        "Sample is a deterministic 15% loan-level subset of full Fannie Mae files; "
        "engine handles full scale.",
        fontsize=10)

    add_section_header(fig, 0.72, "Origination snapshot")
    add_table(fig, ctx["portfolio"], left=0.075, bottom=0.55, width=0.85, height=0.15)

    add_section_header(fig, 0.49, "Origination characteristics by vintage")
    add_image(fig, "origination_by_vintage.png",
              left=0.10, bottom=0.10, width=0.80, height=0.36)

    add_footer(fig, page_num, total)
    pdf.savefig(fig); plt.close(fig)


def page_macro(pdf: PdfPages, ctx: dict, page_num: int, total: int):
    fig = new_page()
    add_header(fig, "Macro Overlay", "FRED monthly series with regime annotations")
    add_paragraph(fig, 0.075, 0.875, 0.85,
        "Unemployment (UNRATE), Case-Shiller National HPI (CSUSHPISA), 30-year FRM "
        "rate (MORTGAGE30US).  Shaded windows mark the three macro regimes the "
        "portfolio lives through: GFC recession (2008–09), COVID shock (2020-Q2), "
        "and the 2022–23 rate-hike cycle.",
        fontsize=10)
    add_image(fig, "macro_timeline.png",
              left=0.08, bottom=0.12, width=0.84, height=0.70)
    add_footer(fig, page_num, total)
    pdf.savefig(fig); plt.close(fig)


def page_results(pdf: PdfPages, ctx: dict, page_num: int, total: int):
    fig = new_page()
    add_header(fig, "Quarterly ECL Results",
               "Scenario-weighted (50/25/25 base/up/down) with corridor")

    add_section_header(fig, 0.875, "Reporting-date results")
    add_table(fig, ctx["quarterly"], left=0.05, bottom=0.71, width=0.90, height=0.15)

    add_section_header(fig, 0.64, "ECL trajectory")
    add_image(fig, "ecl_quarterly_trajectory.png",
              left=0.08, bottom=0.30, width=0.84, height=0.31)

    add_section_header(fig, 0.26, "Stage composition")
    add_image(fig, "stage_composition.png",
              left=0.10, bottom=0.07, width=0.80, height=0.18)

    add_footer(fig, page_num, total)
    pdf.savefig(fig); plt.close(fig)


def page_attribution(pdf: PdfPages, ctx: dict, page_num: int, total: int):
    fig = new_page()
    add_header(fig, "Driver Attribution",
               "Quarter-over-quarter ECL decomposition — closes to $0.00")
    add_paragraph(fig, 0.075, 0.880, 0.85,
        "Five named drivers: Runoff · New originations · Default migration · "
        "Stage migration · Macro & remeasurement.  Sum equals total ECL movement "
        "to within rounding (the audit control).",
        fontsize=10)
    add_image(fig, "attribution_waterfalls.png",
              left=0.07, bottom=0.08, width=0.86, height=0.78)
    add_footer(fig, page_num, total)
    pdf.savefig(fig); plt.close(fig)


def page_attribution_segments(pdf: PdfPages, ctx: dict, page_num: int, total: int):
    fig = new_page()
    add_header(fig, "Attribution Cross-Segment", "Which vintage drove the COVID-year Stage-3 spike?")
    add_paragraph(fig, 0.075, 0.880, 0.85,
        "The Default-Migration contribution to the 2019→2020 movement split by "
        "origination vintage.  2018Q1 dominates in absolute contribution because "
        "it was the largest active book at the starting cutoff — most 2006/2007 "
        "loans had run off in the preceding 13 years.  Per-loan default rates "
        "tell a different story (older vintages run hotter); both views matter.",
        fontsize=10)
    add_image(fig, "attribution_default_by_vintage.png",
              left=0.07, bottom=0.20, width=0.86, height=0.58)
    add_footer(fig, page_num, total)
    pdf.savefig(fig); plt.close(fig)


def page_impacts(pdf: PdfPages, ctx: dict, page_num: int, total: int):
    fig = new_page()
    add_header(fig, "Impact Assessments", "Three independent levers, anchored at 2019-12")
    add_paragraph(fig, 0.075, 0.880, 0.85,
        "PD recalibration on extended training window · macro scenario "
        "reweighting toward downside · SICR threshold tightening.  All toggled "
        "independently so each ΔECL is cleanly attributable.",
        fontsize=10)
    add_image(fig, "impact_assessments.png",
              left=0.08, bottom=0.40, width=0.84, height=0.42)
    add_section_header(fig, 0.34, "Reading the chart")
    add_paragraph(fig, 0.075, 0.325, 0.85,
        "•  Macro reweighting moves the largest dollar amount (+$1.0M) because\n"
        "   the downside scenario is materially more punitive than base.\n"
        "•  SICR tightening produces the largest percentage impact (+19.2%) — it\n"
        "   mechanically shifts loans from a 12-month to a lifetime ECL horizon.\n"
        "•  PD recalibration is the smallest because the coefficients shift modestly\n"
        "   between training windows.",
        fontsize=10)
    add_footer(fig, page_num, total)
    pdf.savefig(fig); plt.close(fig)


def page_pcl(pdf: PdfPages, ctx: dict, page_num: int, total: int):
    fig = new_page()
    add_header(fig, "PCL Budget & Risk Appetite",
               "Naïve 5%-growth budget with ±30% appetite band")
    add_paragraph(fig, 0.075, 0.880, 0.85,
        "Quarterly PCL (period change in scenario-weighted ECL) against a 5%-growth "
        "budget anchored at the prior quarter's actual ECL.  All three quarters breach "
        "the band — COVID was well outside what a static-growth budget anticipates.  "
        "The operational fix is a macro-conditional budget driven by the FLI "
        "committee's scenario outlook (the engine already supports this via the "
        "base-scenario macro path).",
        fontsize=10)
    add_image(fig, "pcl_budget_actual.png",
              left=0.05, bottom=0.07, width=0.90, height=0.74)
    add_footer(fig, page_num, total)
    pdf.savefig(fig); plt.close(fig)


def page_controls(pdf: PdfPages, ctx: dict, page_num: int, total: int):
    fig = new_page()
    add_header(fig, "Controls & Sign-offs")
    add_section_header(fig, 0.88, "Engine controls (all pass at every reporting date)")
    add_paragraph(fig, 0.075, 0.86, 0.85,
        "✓  Stage partition complete — every loan in exactly one of Stages 1/2/3\n"
        "✓  Per-loan to portfolio reconciliation exact to $0.00\n"
        "✓  Scenario weights closure  base + upside + downside  =  1.000\n"
        "✓  Magnitude order  downside ≥ base ≥ upside  at the aggregate level\n"
        "✓  QoQ attribution closure  Σ components  =  total ΔECL  exactly",
        fontsize=10)

    add_section_header(fig, 0.66, "Inputs validated at ingest")
    add_paragraph(fig, 0.075, 0.64, 0.85,
        "•  Fannie Mae loan-month panel — 113-column schema verified row-count\n"
        "   consistent across vintages; LOAN_ID hash sample (15%) deterministic\n"
        "   and reproducible.\n"
        "•  FRED macro series — three monthly series with derived HPI YoY;\n"
        "   12-month leading-edge NaN tolerated by design.\n"
        "•  Loan static / period split with vintage cohort labels intact.",
        fontsize=10)

    add_section_header(fig, 0.45, "Process improvement opportunities")
    add_paragraph(fig, 0.075, 0.43, 0.85,
        "1.  Wire the base-scenario macro path into the PCL budget so the budget\n"
        "    becomes macro-conditional (eliminates COVID-style breach surprise).\n"
        "2.  Replace the static lifetime-horizon cap (120 months) with per-loan\n"
        "    remaining-life from REM_MONTHS so lifetime ECL is exact, not capped.\n"
        "3.  Add Model & Parameter Change as the 6th attribution component\n"
        "    once recalibration cycles begin landing.\n"
        "4.  Split Macro & Remeasure into PD / LGD / EAD sub-effects via an\n"
        "    intermediate-engine-run decomposition (already feasible).",
        fontsize=10)

    add_section_header(fig, 0.17, "Reported by")
    add_paragraph(fig, 0.075, 0.15, 0.85,
        "Credit Risk Analytics — IFRS-9 Reporting team.\n"
        "Engine implementation in  src/ecl_engine/  ·  Reproducible end-to-end "
        "via  scripts/build_committee_pack.py.",
        fontsize=9, color=GREY)
    add_footer(fig, page_num, total)
    pdf.savefig(fig); plt.close(fig)


def page_appendix_pd(pdf: PdfPages, ctx: dict, page_num: int, total: int):
    fig = new_page()
    add_header(fig, "Appendix — PD Model Diagnostics")
    add_paragraph(fig, 0.075, 0.880, 0.85,
        "Two PD model variants: the full model (with DPD; near-perfect AUC, used "
        "for monthly hazard in Stages 2 & 3) and the performing-only model "
        "(DPD = 0 rows, no DPD feature, AUC ~0.70, the right economic signal for "
        "Stage 1 12-month PD).  Calibration uses decile bins on the out-of-time "
        "test set.",
        fontsize=10)
    add_image(fig, "pd_roc_and_calibration.png",
              left=0.06, bottom=0.30, width=0.88, height=0.52)
    add_footer(fig, page_num, total)
    pdf.savefig(fig); plt.close(fig)


def page_appendix_lgd_ead(pdf: PdfPages, ctx: dict, page_num: int, total: int):
    fig = new_page()
    add_header(fig, "Appendix — LGD & EAD Diagnostics")
    add_section_header(fig, 0.880, "LGD sensitivity to HPI")
    add_image(fig, "lgd_hpi_sensitivity.png",
              left=0.10, bottom=0.50, width=0.80, height=0.35)
    add_paragraph(fig, 0.075, 0.47, 0.85,
        "10% floor binds at mild-shock regions; LGD rises sharply for HPI "
        "drops > 20%, reaching 30–50% for 40%+ HPI declines on higher-OLTV books.",
        fontsize=9, color=GREY)

    add_section_header(fig, 0.40, "EAD sanity  —  reported vs scheduled UPB")
    add_image(fig, "ead_vs_current_upb.png",
              left=0.22, bottom=0.10, width=0.56, height=0.27)
    add_paragraph(fig, 0.075, 0.07, 0.85,
        "Reported CURRENT_UPB tracks the closed-form scheduled balance with "
        "median deviation under ±0.2% for loans past age 6 months. "
        "Validates the scheduled-balance fallback for the first-6-months "
        "Fannie Mae UPB-activation lag.",
        fontsize=9, color=GREY)
    add_footer(fig, page_num, total)
    pdf.savefig(fig); plt.close(fig)


# ---------------------------------------------------------------------------
# Top-level builders
# ---------------------------------------------------------------------------
def build_committee_pack():
    ctx = load_context()
    out_path = OUT / "ecl_committee_pack.pdf"
    pages = [
        page_cover, page_exec_summary, page_portfolio, page_macro,
        page_results, page_attribution, page_attribution_segments,
        page_impacts, page_pcl, page_controls,
        page_appendix_pd, page_appendix_lgd_ead,
    ]
    total = len(pages) - 1  # cover is not counted

    with PdfPages(out_path) as pdf:
        page_cover(pdf, ctx)
        for i, page_fn in enumerate(pages[1:], start=1):
            page_fn(pdf, ctx, page_num=i, total=total)

    print(f"Wrote {out_path}")


def build_onepager():
    ctx = load_context()
    out_path = OUT / "exec_summary_onepager.pdf"
    with PdfPages(out_path) as pdf:
        fig = new_page()
        add_header(fig, "IFRS-9 ECL — Executive One-Pager",
                   "2019-Q4 through 2022-Q4")
        add_paragraph(fig, 0.075, 0.88, 0.85,
            "Headline.  Portfolio ECL at 2022-12 = $7.5M on $3.9B EAD (19 bps "
            "coverage).  Peak was 2020-12 at $56.3M on the COVID Stage-3 spike, "
            "now fully unwound through Stage-2 cure and orderly resolution.",
            fontsize=10)
        add_table(fig, ctx["quarterly"], left=0.05, bottom=0.65, width=0.90, height=0.16)

        add_image(fig, "ecl_quarterly_trajectory.png",
                  left=0.07, bottom=0.30, width=0.86, height=0.31)

        add_section_header(fig, 0.26, "QoQ drivers  (closure exact at $0.00 every transition)")
        add_paragraph(fig, 0.075, 0.245, 0.85,
            "•  2019 → 2020   +$45.7M    Default Migration into Stage 3 (COVID)\n"
            "•  2020 → 2021   -$35.5M    Stage 2 cure to Stage 1 (recovery)\n"
            "•  2021 → 2022   -$13.2M    Continued cure and runoff",
            fontsize=10)

        add_section_header(fig, 0.14, "Sensitivity")
        add_paragraph(fig, 0.075, 0.125, 0.85,
            "25 → 50% downside reweighting  →  +9.7% ECL.   "
            "SICR 2.0× → 1.06×  →  +19.2% ECL.   "
            "PD recalibration  →  -1.1% ECL.",
            fontsize=10)
        add_paragraph(fig, 0.075, 0.06, 0.85,
            "Controls all pass.  Engine in  src/ecl_engine/  ·  Reproducible via "
            "scripts/build_committee_pack.py.",
            fontsize=8, color=GREY)
        pdf.savefig(fig); plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    build_committee_pack()
    build_onepager()
