"""Fannie Mae loan performance + FRED macro ingestion.

Reads the four quarterly Fannie Mae Single-Family Loan Performance combined
files (pipe-delimited, 113 columns, no header) and pulls the macro overlay
from FRED.  Produces three canonical parquet artefacts under data/processed/:

    macro_monthly.parquet   One row per month: UNRATE, CSUSHPISA, MORTGAGE30US, HPI YoY
    loan_static.parquet     One row per loan: origination characteristics + vintage
    loan_period.parquet     One row per (loan_id, period): time-varying state + flags

Run as a module from the project root:
    python -m ecl_engine.data_ingest                       # full build
    python -m ecl_engine.data_ingest --vintages 2007Q1     # one vintage
    python -m ecl_engine.data_ingest --limit-rows 500000   # dry-run on 500k rows/file

Notes
-----
Fannie Mae file quirks observed:
  * CURRENT_UPB is reported as 0.00 for the first ~6 months of a loan's life
    (UPB activates after the pool securitization step).  Downstream EAD logic
    imputes via scheduled amortization when CURRENT_UPB == 0 and LOAN_AGE > 0.
  * DLQ_STATUS may be 'XX' for unknown / not-reported months; coerced to NaN.
  * ZB_CODE = '01' means prepaid/matured; codes 02/03/09/15 indicate
    distressed exits and are treated as default events alongside 90+ DPD.
"""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Fannie Mae file layout (combined Acquisition + Performance, 113 columns)
# ---------------------------------------------------------------------------
# Positions 0-52 are the documented loan/performance fields we care about
# for IFRS-9 ECL.  Positions 53-112 are net-loss / cost / recovery columns
# (modification cost, foreclosure expenses, MI recoveries, etc.) that the
# ECL build does not consume; we name them generically so usecols-by-name
# works cleanly.
FNM_COLUMNS: list[str] = [
    "POOL_ID", "LOAN_ID", "ACT_PERIOD", "CHANNEL", "SELLER", "SERVICER",
    "MASTER_SERVICER", "ORIG_RATE", "CURR_RATE", "ORIG_UPB", "ISSUANCE_UPB",
    "CURRENT_UPB", "ORIG_TERM", "ORIG_DATE", "FIRST_PAY", "LOAN_AGE",
    "REM_MONTHS", "ADJ_REM_MONTHS", "MATR_DT", "OLTV", "OCLTV", "NUM_BO",
    "DTI", "CSCORE_B", "CSCORE_C", "FIRST_FLAG", "PURPOSE", "PROP",
    "NO_UNITS", "OCC_STAT", "STATE", "MSA", "ZIP3", "MI_PCT", "PRODUCT",
    "PPMT_FLG", "IO", "FIRST_PAY_IO", "MNTHS_TO_AMTZ_IO", "DLQ_STATUS",
    "PMT_HISTORY", "MOD_FLAG", "MI_CANCEL_FLAG", "ZB_CODE", "ZB_DTE",
    "LAST_UPB", "RPRCH_DTE", "CURR_SCHD_PRNCPL", "TOT_SCHD_PRNCPL",
    "UNSCHD_PRNCPL_CURR", "LAST_PAID_INSTALLMENT_DATE", "FORECLOSURE_DATE",
    "DISPOSITION_DATE",
] + [f"_unused_{i:03d}" for i in range(53, 113)]

assert len(FNM_COLUMNS) == 113, f"FNM_COLUMNS has {len(FNM_COLUMNS)}, expected 113"

# Columns we read (everything else is dropped at parse time to save memory)
KEEP_COLS: list[str] = [
    "LOAN_ID", "ACT_PERIOD", "CHANNEL",
    "ORIG_RATE", "CURR_RATE", "ORIG_UPB", "CURRENT_UPB",
    "ORIG_TERM", "ORIG_DATE", "LOAN_AGE", "REM_MONTHS",
    "OLTV", "OCLTV", "NUM_BO", "DTI", "CSCORE_B", "FIRST_FLAG",
    "PURPOSE", "PROP", "OCC_STAT", "STATE",
    "DLQ_STATUS", "MOD_FLAG",
    "ZB_CODE", "ZB_DTE", "LAST_UPB",
    "FORECLOSURE_DATE", "DISPOSITION_DATE",
]

# Per-column dtypes (Int* are nullable integer dtypes)
DTYPES: dict[str, str] = {
    "LOAN_ID": "int64",
    "ACT_PERIOD": "string",
    "CHANNEL": "category",
    "ORIG_RATE": "float32",
    "CURR_RATE": "float32",
    "ORIG_UPB": "float32",
    "CURRENT_UPB": "float32",
    "ORIG_TERM": "Int16",
    "ORIG_DATE": "string",
    "LOAN_AGE": "Int16",
    "REM_MONTHS": "Int16",
    "OLTV": "Int8",
    "OCLTV": "Int8",
    "NUM_BO": "Int8",
    "DTI": "Int8",
    "CSCORE_B": "Int16",
    "FIRST_FLAG": "category",
    "PURPOSE": "category",
    "PROP": "category",
    "OCC_STAT": "category",
    "STATE": "category",
    "DLQ_STATUS": "string",
    "MOD_FLAG": "category",
    "ZB_CODE": "string",
    "ZB_DTE": "string",
    "LAST_UPB": "float32",
    "FORECLOSURE_DATE": "string",
    "DISPOSITION_DATE": "string",
}

# Static fields (don't vary month-to-month) — origination characteristics.
STATIC_FIELDS: list[str] = [
    "LOAN_ID", "vintage", "CHANNEL", "ORIG_RATE", "ORIG_UPB", "ORIG_TERM",
    "ORIG_DATE", "OLTV", "OCLTV", "NUM_BO", "DTI", "CSCORE_B",
    "FIRST_FLAG", "PURPOSE", "PROP", "OCC_STAT", "STATE",
]

# Time-varying fields kept in the loan-period panel.
PERIOD_FIELDS: list[str] = [
    "LOAN_ID", "vintage", "ACT_PERIOD", "CURR_RATE", "CURRENT_UPB",
    "LOAN_AGE", "REM_MONTHS", "DLQ_STATUS", "DPD", "MOD_FLAG",
    "ZB_CODE", "ZB_DTE", "LAST_UPB",
    "FORECLOSURE_DATE", "DISPOSITION_DATE",
    "default_event", "prepaid_event", "is_active",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _mmyyyy_to_date(s: pd.Series) -> pd.Series:
    """Convert MMYYYY strings (e.g. '112006') to month-start datetimes."""
    return pd.to_datetime(s, format="%m%Y", errors="coerce")


def _parse_dpd(s: pd.Series) -> pd.Series:
    """DLQ_STATUS -> integer DPD bucket. 'XX' / unknown -> NaN."""
    return pd.to_numeric(s, errors="coerce").astype("Int16")


# Distressed-exit Zero Balance codes (treated as default events).
DEFAULT_ZB_CODES = {"02", "03", "09", "15"}


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------
def load_fannie_mae_file(
    path: Path,
    vintage: str,
    chunksize: int = 1_000_000,
    limit_rows: int | None = None,
    sample_frac: float | None = None,
) -> pd.DataFrame:
    """Stream a single Fannie Mae quarterly file and return a tidy DataFrame.

    Parameters
    ----------
    path : Path to the raw pipe-delimited file (e.g. data/raw/2007Q1.csv).
    vintage : Label for the cohort (e.g. "2007Q1").  Added as a column.
    chunksize : Rows per pandas read chunk.
    limit_rows : If set, stop after roughly this many rows (dry-run aid).
    sample_frac : If set (0 < frac <= 1), keep a deterministic loan-level
        sample using a hash of LOAN_ID.  Every monthly row for a kept loan
        is retained, so the sampled panel is internally consistent.
    """
    logging.info("Loading %s as vintage=%s (chunksize=%d, sample_frac=%s)",
                 path.name, vintage, chunksize, sample_frac)
    if sample_frac is not None and not (0 < sample_frac <= 1):
        raise ValueError(f"sample_frac must be in (0, 1], got {sample_frac}")
    keep_mod = int(round(sample_frac * 10_000)) if sample_frac is not None else None

    reader = pd.read_csv(
        path,
        sep="|",
        header=None,
        names=FNM_COLUMNS,
        usecols=KEEP_COLS,
        dtype=DTYPES,
        na_values=["", "NA"],
        chunksize=chunksize,
        low_memory=False,
        engine="c",
    )

    chunks: list[pd.DataFrame] = []
    n_rows = 0
    n_rows_kept = 0
    for i, chunk in enumerate(reader):
        n_rows += len(chunk)
        if keep_mod is not None:
            mask = (chunk["LOAN_ID"].astype("int64") % 10_000) < keep_mod
            chunk = chunk[mask]
        chunks.append(chunk)
        n_rows_kept += len(chunk)
        if i % 5 == 0:
            logging.info("  %s chunk %d read=%s kept=%s", vintage, i,
                         f"{n_rows:,}", f"{n_rows_kept:,}")
        if limit_rows is not None and n_rows >= limit_rows:
            logging.info("  hit --limit-rows=%s, stopping early", limit_rows)
            break

    df = pd.concat(chunks, ignore_index=True)
    del chunks

    # MMYYYY → datetime
    for c in ("ACT_PERIOD", "ORIG_DATE", "ZB_DTE",
              "FORECLOSURE_DATE", "DISPOSITION_DATE"):
        df[c] = _mmyyyy_to_date(df[c])

    # DPD bucket
    df["DPD"] = _parse_dpd(df["DLQ_STATUS"])

    # Derived event flags.  Use .isin() and .fillna() so NaN ZB_CODE
    # (active months, vast majority of rows) maps to 0, not <NA>.
    is_distressed_exit = df["ZB_CODE"].isin(DEFAULT_ZB_CODES)
    is_dpd_default = (df["DPD"].fillna(0) >= 3)
    df["default_event"] = (is_dpd_default | is_distressed_exit).astype("Int8")
    df["prepaid_event"] = df["ZB_CODE"].isin(["01"]).astype("Int8")
    # is_active: no terminating ZB code recorded yet
    df["is_active"] = df["ZB_CODE"].isna().astype("Int8")

    df["vintage"] = vintage
    df["vintage"] = df["vintage"].astype("category")

    logging.info("  %s loaded: %s rows, %s unique loans",
                 vintage, f"{len(df):,}", f"{df['LOAN_ID'].nunique():,}")
    return df


def build_static_and_period(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the long Fannie Mae panel into static and period frames.

    Static  : one row per loan, taking the earliest reporting period as the
              origination snapshot (origination fields are invariant; the
              first row is the safest choice).
    Period  : full loan-month panel, time-varying fields plus derived flags.
    """
    df_sorted = df.sort_values(["LOAN_ID", "ACT_PERIOD"], kind="mergesort")

    static_src_cols = [
        "LOAN_ID", "vintage", "CHANNEL", "ORIG_RATE", "ORIG_UPB", "ORIG_TERM",
        "ORIG_DATE", "OLTV", "OCLTV", "NUM_BO", "DTI", "CSCORE_B",
        "FIRST_FLAG", "PURPOSE", "PROP", "OCC_STAT", "STATE",
    ]
    static = (
        df_sorted[static_src_cols]
        .drop_duplicates("LOAN_ID", keep="first")
        .reset_index(drop=True)
    )

    period_src_cols = [c for c in PERIOD_FIELDS if c in df_sorted.columns]
    period = df_sorted[period_src_cols].reset_index(drop=True)

    return static, period


# ---------------------------------------------------------------------------
# FRED macro
# ---------------------------------------------------------------------------
FRED_SERIES: dict[str, str] = {
    "unemployment_rate":  "UNRATE",        # Civilian unemployment rate (%)
    "hpi_case_shiller":   "CSUSHPISA",     # S&P/Case-Shiller US National HPI, SA
    "mortgage_rate_30y":  "MORTGAGE30US",  # 30-yr FRM rate (weekly), %
}


def pull_fred(api_key: str, start: str = "2000-01-01", end: str | None = None) -> pd.DataFrame:
    """Pull the macro series and return a monthly panel with derived HPI YoY."""
    from fredapi import Fred
    fred = Fred(api_key=api_key)

    frames: dict[str, pd.Series] = {}
    for nice_name, series_id in FRED_SERIES.items():
        logging.info("  FRED: %s (%s)", nice_name, series_id)
        s = fred.get_series(series_id, observation_start=start, observation_end=end)
        s.index = pd.to_datetime(s.index)
        frames[nice_name] = s

    macro = pd.concat(frames, axis=1)
    # Resample to month-start: mortgage rate is weekly, others already monthly
    macro = macro.resample("MS").last().ffill()
    macro["hpi_yoy"] = macro["hpi_case_shiller"].pct_change(12) * 100

    macro = macro.reset_index().rename(columns={"index": "period"})
    return macro


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def run_pipeline(
    raw_dir: Path,
    out_dir: Path,
    vintages: Iterable[str],
    fred_api_key: str,
    limit_rows: int | None = None,
    skip_fred: bool = False,
    sample_frac: float | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # FRED first (small, fast — fails fast if API key is bad)
    if not skip_fred:
        logging.info("Pulling FRED macro series...")
        macro = pull_fred(fred_api_key)
        macro_path = out_dir / "macro_monthly.parquet"
        macro.to_parquet(macro_path, index=False)
        logging.info("Wrote %s (%d rows)", macro_path.name, len(macro))

    static_parts: list[pd.DataFrame] = []
    period_parts: list[pd.DataFrame] = []

    for vintage in vintages:
        path = raw_dir / f"{vintage}.csv"
        if not path.exists():
            logging.warning("Missing %s — skipping", path)
            continue

        df = load_fannie_mae_file(
            path, vintage, limit_rows=limit_rows, sample_frac=sample_frac,
        )
        static, period = build_static_and_period(df)

        # Write per-vintage parquet (defensive against later combined-write OOM)
        static.to_parquet(out_dir / f"loan_static_{vintage}.parquet", index=False)
        period.to_parquet(out_dir / f"loan_period_{vintage}.parquet", index=False)
        logging.info("%s: wrote %s loans, %s loan-months",
                     vintage, f"{len(static):,}", f"{len(period):,}")

        static_parts.append(static)
        period_parts.append(period)
        del df

    if static_parts:
        static_all = pd.concat(static_parts, ignore_index=True)
        static_all.to_parquet(out_dir / "loan_static.parquet", index=False)
        logging.info("Combined loan_static.parquet: %s loans", f"{len(static_all):,}")
        del static_all, static_parts

    if period_parts:
        period_all = pd.concat(period_parts, ignore_index=True)
        period_all.to_parquet(out_dir / "loan_period.parquet", index=False)
        logging.info("Combined loan_period.parquet: %s loan-months",
                     f"{len(period_all):,}")
        del period_all, period_parts

    logging.info("Pipeline complete.")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw-dir", default="data/raw", type=Path)
    ap.add_argument("--out-dir", default="data/processed", type=Path)
    ap.add_argument(
        "--vintages", nargs="*",
        default=["2006Q4", "2007Q1", "2018Q1", "2023Q1"],
        help="Vintage labels matching <vintage>.csv filenames in raw-dir",
    )
    ap.add_argument(
        "--limit-rows", type=int, default=None,
        help="Stop after roughly N rows per file (dry-run aid; default: full).",
    )
    ap.add_argument(
        "--skip-fred", action="store_true",
        help="Skip the FRED pull (useful if FRED is rate-limited or down).",
    )
    ap.add_argument(
        "--sample-frac", type=float, default=None,
        help="Loan-level deterministic sample (0,1].  e.g. 0.15 keeps ~15%% "
             "of loans (and all their monthly rows). Default: keep all.",
    )
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    api_key = os.environ.get("FRED_API_KEY", "")
    if not api_key and not args.skip_fred:
        raise SystemExit(
            "FRED_API_KEY env var is not set. "
            "Set it or re-run with --skip-fred."
        )

    run_pipeline(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        vintages=args.vintages,
        fred_api_key=api_key,
        limit_rows=args.limit_rows,
        skip_fred=args.skip_fred,
        sample_frac=args.sample_frac,
    )


if __name__ == "__main__":
    main()
