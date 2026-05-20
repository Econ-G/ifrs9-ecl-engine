"""IFRS-9 stage assignment.

    Stage 1 — performing, no significant increase in credit risk (SICR).
              ECL horizon = 12 months.
    Stage 2 — SICR triggered.  Lifetime ECL.
              Triggers (any one is sufficient):
                  (a) 30+ DPD backstop (DLQ_STATUS >= 1)
                  (b) lifetime PD has increased materially vs origination
                      (lifetime_pd_now / lifetime_pd_orig > sicr_pd_multiple)
    Stage 3 — defaulted: 90+ DPD or a distressed Zero Balance code.
              ECL = LGD * EAD (default already realised; horizon is 0 for the
              forward PD component).

The PD-based SICR test is the standard IFRS-9 quantitative trigger; we use
a multiplicative threshold (2x) rather than a basis-point delta because PDs
range over orders of magnitude.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


STAGE_1 = 1
STAGE_2 = 2
STAGE_3 = 3

DEFAULT_SICR_PD_MULTIPLE: float = 2.0


def assign_stage(
    dpd: pd.Series,
    default_event: pd.Series,
    lifetime_pd_now: pd.Series,
    lifetime_pd_orig: pd.Series,
    sicr_pd_multiple: float = DEFAULT_SICR_PD_MULTIPLE,
) -> pd.Series:
    """Return integer stage (1/2/3) per loan.

    Inputs are all aligned Series of the same length.
        dpd                — current days-past-due bucket (0, 1, 2, ...)
        default_event      — 1 if current month is a default event
        lifetime_pd_now    — current lifetime PD estimate
        lifetime_pd_orig   — lifetime PD as of origination
    """
    dpd_safe = pd.to_numeric(dpd, errors="coerce").fillna(0)
    is_default = (default_event.fillna(0).astype(int) == 1) | (dpd_safe >= 3)
    pd_ratio = lifetime_pd_now / lifetime_pd_orig.replace(0, np.nan)
    is_sicr = (dpd_safe >= 1) | (pd_ratio.fillna(1) >= sicr_pd_multiple)

    stage = pd.Series(STAGE_1, index=dpd.index, dtype="int8")
    stage = stage.mask(is_sicr, STAGE_2)
    stage = stage.mask(is_default, STAGE_3)
    return stage
