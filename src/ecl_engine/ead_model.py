"""EAD: scheduled amortization with optional prepayment adjustment.

For an active loan-month, EAD is taken as the larger of:
    (a) the reported CURRENT_UPB (when > 0), and
    (b) the analytically scheduled remaining balance.

(a) handles the vast majority of months once the loan is past Fannie Mae's
~6-month UPB-activation lag.  (b) handles the first 6 months where
CURRENT_UPB is reported as zero, and is also a sanity check on (a).

Optional prepayment adjustment subtracts an expected-prepayment haircut
from the EAD (refinements left as a parameterised input — by default we
return the raw scheduled / reported UPB).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def scheduled_balance(
    orig_upb: float | np.ndarray,
    annual_rate_pct: float | np.ndarray,
    orig_term_months: int | np.ndarray,
    loan_age_months: int | np.ndarray,
) -> np.ndarray:
    """Remaining principal of a fixed-rate fully-amortising mortgage.

    Closed-form: B(t) = P * ((1+r)^N - (1+r)^t) / ((1+r)^N - 1)
        P = orig_upb, r = monthly rate, N = orig_term, t = loan_age
    """
    p = np.asarray(orig_upb, dtype=float)
    r = np.asarray(annual_rate_pct, dtype=float) / 100.0 / 12.0
    n = np.asarray(orig_term_months, dtype=float)
    t = np.clip(np.asarray(loan_age_months, dtype=float), 0, None)

    # Guard r==0 (free-money loans aren't real but keep the math clean)
    with np.errstate(invalid="ignore", divide="ignore"):
        bal = np.where(
            r > 0,
            p * (np.power(1 + r, n) - np.power(1 + r, t))
              / (np.power(1 + r, n) - 1.0),
            p * np.maximum(0, n - t) / n,
        )
    return np.clip(bal, 0, None)


def predict_ead(
    current_upb: pd.Series | np.ndarray,
    orig_upb: pd.Series | np.ndarray,
    orig_rate: pd.Series | np.ndarray,
    orig_term: pd.Series | np.ndarray,
    loan_age: pd.Series | np.ndarray,
    prepayment_haircut: float = 0.0,
) -> np.ndarray:
    """Vectorised EAD per loan-month.

    EAD = current_upb if > 0, else scheduled_balance.
    Final EAD = EAD * (1 - prepayment_haircut).
    """
    current_upb = np.asarray(current_upb, dtype=float)
    sched = scheduled_balance(orig_upb, orig_rate, orig_term, loan_age)
    base = np.where(current_upb > 0, current_upb, sched)
    return base * (1.0 - prepayment_haircut)
