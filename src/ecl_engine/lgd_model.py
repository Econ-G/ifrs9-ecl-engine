"""LGD: collateral-based with HPI sensitivity and downturn floor.

Property value at default (V_t) is implied from the origination LTV and
HPI growth since origination:

    V_0 = ORIG_UPB / (OLTV / 100)
    V_t = V_0 * HPI(t) / HPI(0)

Net recovery on disposition assumes a foreclosure-cost haircut (legal,
maintenance, time-discount, brokerage) applied to V_t:

    Recovery_t = V_t * (1 - foreclosure_haircut)

LGD is then:

    LGD = clip(1 - Recovery_t / EAD,  lgd_floor,  1.0)

The floor (Basel-style minimum LGD for residential mortgage) prevents
unrealistic zero/negative LGD when HPI growth overshoots the loan balance.
Downturn flavour comes from the haircut, which is calibrated conservatively.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# Default parameters — overrideable per call.
FORECLOSURE_HAIRCUT_DEFAULT: float = 0.25  # 25% combined cost & time-discount
LGD_FLOOR_DEFAULT: float = 0.10            # Basel-style floor for resi mortgage


def predict_lgd(
    orig_upb: pd.Series | np.ndarray,
    oltv: pd.Series | np.ndarray,
    hpi_at_orig: pd.Series | np.ndarray,
    hpi_current: pd.Series | np.ndarray,
    ead: pd.Series | np.ndarray,
    foreclosure_haircut: float = FORECLOSURE_HAIRCUT_DEFAULT,
    lgd_floor: float = LGD_FLOOR_DEFAULT,
) -> np.ndarray:
    """Predict LGD per loan-month (or per loan).

    All inputs are vector-aligned; output is a numpy float array in [floor, 1].
    """
    orig_upb = np.asarray(orig_upb, dtype=float)
    oltv = np.asarray(oltv, dtype=float)
    hpi_at_orig = np.asarray(hpi_at_orig, dtype=float)
    hpi_current = np.asarray(hpi_current, dtype=float)
    ead = np.asarray(ead, dtype=float)

    # V_0 from OLTV; guard divide-by-zero
    v0 = np.where(oltv > 0, orig_upb / (oltv / 100.0), np.nan)
    v_t = v0 * hpi_current / hpi_at_orig
    recovery = v_t * (1.0 - foreclosure_haircut)

    with np.errstate(divide="ignore", invalid="ignore"):
        raw_lgd = 1.0 - np.where(ead > 0, recovery / ead, 0.0)
    return np.clip(raw_lgd, lgd_floor, 1.0)


def attach_hpi_at_orig(
    static: pd.DataFrame,
    macro: pd.DataFrame,
) -> pd.DataFrame:
    """Return `static` with an `hpi_at_orig` column appended."""
    hpi_orig = macro[["period", "hpi_case_shiller"]].rename(
        columns={"hpi_case_shiller": "hpi_at_orig"}
    )
    return static.merge(
        hpi_orig, left_on="ORIG_DATE", right_on="period", how="left"
    ).drop(columns=["period"])
