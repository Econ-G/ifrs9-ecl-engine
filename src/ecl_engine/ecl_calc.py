"""ECL aggregation.

For each loan in a reporting snapshot we project monthly hazard, LGD, and
EAD over the relevant horizon (12 months for Stage 1; remaining-life capped
at `LIFETIME_HORIZON_CAP` months for Stage 2; zero for Stage 3) under a
named macro scenario, then sum discounted expected loss:

    ECL = sum_{t=1}^{H}  marginal_pd(t)  *  LGD(t)  *  EAD(t)  *  DF(t)

with marginal_pd(t) = P(default in month t | survived to t-1)
                    = monthly_hazard(t) * prod_{s<t}(1 - monthly_hazard(s))

Cross-scenario blending is a probability-weighted average of per-scenario
ECLs, with weights from `scenarios.SCENARIOS`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .pd_model import PDModel
from .lgd_model import predict_lgd
from .ead_model import scheduled_balance
from .scenarios import Scenario, SCENARIOS, project_macro_path
from .staging import assign_stage, STAGE_1, STAGE_2, STAGE_3


STAGE1_HORIZON: int = 12
LIFETIME_HORIZON_CAP: int = 120  # 10 years; beyond this default risk is immaterial
DISCOUNT_RATE_ANNUAL: float = 0.04


def _df_factors(horizon: int, annual_rate: float) -> np.ndarray:
    """Monthly discount factors over `horizon`."""
    r_m = (1 + annual_rate) ** (1 / 12) - 1
    return 1.0 / np.power(1 + r_m, np.arange(1, horizon + 1))


def build_snapshot(
    period: pd.DataFrame,
    static: pd.DataFrame,
    as_of: pd.Timestamp,
) -> pd.DataFrame:
    """Pick one row per loan: its latest reporting row on or before `as_of`,
    filtered to loans still active (no terminating ZB code yet)."""
    p = period.loc[period["ACT_PERIOD"] <= as_of]
    p = p.sort_values(["LOAN_ID", "ACT_PERIOD"], kind="mergesort")
    snap = p.drop_duplicates("LOAN_ID", keep="last")
    snap = snap.loc[snap["is_active"] == 1].copy()
    # Drop period-side vintage so the static merge owns it cleanly
    if "vintage" in snap.columns:
        snap = snap.drop(columns=["vintage"])
    snap = snap.merge(
        static[["LOAN_ID", "ORIG_RATE", "ORIG_UPB", "ORIG_TERM", "ORIG_DATE",
                "OLTV", "CSCORE_B", "vintage"]],
        on="LOAN_ID", how="left",
    )
    snap["as_of"] = as_of
    return snap


def _lifetime_pd_at_origination(
    snap: pd.DataFrame,
    macro: pd.DataFrame,
    pd_model: PDModel,
) -> np.ndarray:
    """Lifetime PD anchor: what the loan's lifetime PD looked like at the
    moment it was originated, using macro *as observed at that origination
    month*.  Used as the SICR-comparison denominator — comparing this to
    the current lifetime PD captures deterioration in macro state, ageing,
    and current LTV vs OLTV.

    `snap` is expected to already carry `unemployment_at_orig` and
    `hpi_yoy_at_orig` columns (added in `compute_ecl`)."""
    n = len(snap)
    h = LIFETIME_HORIZON_CAP
    feats = np.column_stack([
        snap["CSCORE_B"].astype(float).fillna(snap["CSCORE_B"].mean()),
        snap["OLTV"].astype(float).fillna(70),     # original LTV at origination
        np.zeros(n),                                # loan_age = 0 at orig
        np.zeros(n),                                # DPD = 0 (placeholder; ignored)
        snap["unemployment_at_orig"].astype(float).fillna(
            macro["unemployment_rate"].mean()).values,
        snap["hpi_yoy_at_orig"].astype(float).fillna(
            macro["hpi_yoy"].mean()).values,
    ])
    if "DPD" not in pd_model.features:
        # performing-only model — drop DPD column
        feats = feats[:, [0, 1, 2, 4, 5]]
    p_month = pd_model.estimator.predict_proba(feats)[:, 1]
    # crude: 1 - (1-p)^h
    return 1.0 - np.power(1.0 - p_month, h)


def _ecl_one_scenario(
    snap: pd.DataFrame,
    macro_path: pd.DataFrame,
    pd_model: PDModel,
    horizon: int,
    discount_rate: float = DISCOUNT_RATE_ANNUAL,
    foreclosure_haircut: float = 0.25,
    lgd_floor: float = 0.10,
) -> np.ndarray:
    """ECL per loan over `horizon` months under one macro path.  Vectorised
    over loans; loops over the H time steps (H is small)."""
    n = len(snap)
    df_factors = _df_factors(horizon, discount_rate)

    # Per-loan invariants
    orig_upb = snap["ORIG_UPB"].to_numpy(float)
    orig_rate = snap["ORIG_RATE"].to_numpy(float)
    orig_term = snap["ORIG_TERM"].to_numpy(float)
    loan_age0 = snap["LOAN_AGE"].astype(float).to_numpy()
    oltv = snap["OLTV"].to_numpy(float)
    hpi_at_orig = snap["hpi_at_orig"].to_numpy(float)
    fico = snap["CSCORE_B"].astype(float).fillna(snap["CSCORE_B"].mean()).to_numpy()

    feature_means = pd_model.feature_means
    use_dpd = "DPD" in pd_model.features

    survival = np.ones(n)
    ecl = np.zeros(n)
    for t in range(horizon):
        age_t = loan_age0 + t + 1
        ead_t = scheduled_balance(orig_upb, orig_rate, orig_term, age_t)
        # current LTV at t
        current_ltv_t = oltv * (ead_t / orig_upb) * (hpi_at_orig / macro_path["hpi_case_shiller"].iat[t])

        cols = {
            "CSCORE_B": fico,
            "current_ltv": current_ltv_t,
            "LOAN_AGE": age_t,
            "unemployment_rate": np.full(n, macro_path["unemployment_rate"].iat[t]),
            "hpi_yoy": np.full(n, macro_path["hpi_yoy"].iat[t]),
        }
        if use_dpd:
            cols["DPD"] = np.zeros(n)  # forward path assumes loan stays current

        X = np.column_stack([cols[f] for f in pd_model.features])
        # NaN-guard
        col_means = np.array([feature_means[f] for f in pd_model.features])
        nan_mask = np.isnan(X)
        if nan_mask.any():
            X = np.where(nan_mask, np.broadcast_to(col_means, X.shape), X)

        p_month = pd_model.estimator.predict_proba(X)[:, 1]
        marginal_default = survival * p_month
        survival = survival * (1 - p_month)

        lgd_t = predict_lgd(
            orig_upb=orig_upb, oltv=oltv,
            hpi_at_orig=hpi_at_orig,
            hpi_current=np.full(n, macro_path["hpi_case_shiller"].iat[t]),
            ead=ead_t,
            foreclosure_haircut=foreclosure_haircut,
            lgd_floor=lgd_floor,
        )
        ecl += marginal_default * lgd_t * ead_t * df_factors[t]
    return ecl


def compute_ecl(
    snap: pd.DataFrame,
    macro: pd.DataFrame,
    pd_model: PDModel,
    scenarios: dict[str, Scenario] = SCENARIOS,
    discount_rate: float = DISCOUNT_RATE_ANNUAL,
    foreclosure_haircut: float = 0.25,
    lgd_floor: float = 0.10,
    sicr_pd_multiple: float = 2.0,
) -> pd.DataFrame:
    """Compute scenario-weighted ECL per loan in `snap`.  Returns a copy of
    `snap` with columns appended:
        stage, ecl_base, ecl_upside, ecl_downside, ecl_weighted,
        lifetime_pd_orig, lifetime_pd_now, ead_now, lgd_now
    """
    snap = snap.copy()

    # Attach macro state at each loan's origination month: HPI for LGD,
    # unemployment + HPI YoY for the SICR-anchor lifetime PD calculation.
    macro_at_orig = macro[["period", "hpi_case_shiller",
                           "unemployment_rate", "hpi_yoy"]].rename(
        columns={"hpi_case_shiller": "hpi_at_orig",
                 "unemployment_rate": "unemployment_at_orig",
                 "hpi_yoy": "hpi_yoy_at_orig"}
    )
    snap = snap.merge(macro_at_orig, left_on="ORIG_DATE", right_on="period",
                      how="left").drop(columns=["period"])

    # Lifetime PDs (at origination and now) for SICR test
    snap["lifetime_pd_orig"] = _lifetime_pd_at_origination(snap, macro, pd_model)

    # Use current-state PD on horizon=12 as a proxy for "lifetime PD now"
    # (cheap; we just need a comparable number for the SICR ratio test)
    today = macro.iloc[-1]
    feats = {
        "CSCORE_B": snap["CSCORE_B"].astype(float).fillna(snap["CSCORE_B"].mean()),
        "current_ltv": snap["OLTV"].astype(float),
        "LOAN_AGE": snap["LOAN_AGE"].astype(float),
        "unemployment_rate": np.full(len(snap), today["unemployment_rate"]),
        "hpi_yoy": np.full(len(snap), today["hpi_yoy"]),
    }
    # SICR PD-ratio test should be DPD-agnostic: the 30+ DPD backstop in
    # `assign_stage` separately handles current-arrears loans, so the
    # lifetime-PD-ratio dimension should isolate macro/aging deterioration.
    if "DPD" in pd_model.features:
        feats["DPD"] = np.zeros(len(snap))
    X_now = np.column_stack([feats[f] for f in pd_model.features])
    col_means = np.array([pd_model.feature_means[f] for f in pd_model.features])
    X_now = np.where(np.isnan(X_now), np.broadcast_to(col_means, X_now.shape), X_now)
    p_now = pd_model.estimator.predict_proba(X_now)[:, 1]
    snap["lifetime_pd_now"] = 1.0 - np.power(1.0 - p_now, LIFETIME_HORIZON_CAP)

    # Stage assignment
    snap["stage"] = assign_stage(
        dpd=snap["DPD"], default_event=snap["default_event"],
        lifetime_pd_now=snap["lifetime_pd_now"],
        lifetime_pd_orig=snap["lifetime_pd_orig"],
        sicr_pd_multiple=sicr_pd_multiple,
    ).values

    # Macro paths for the longest horizon needed (= LIFETIME_HORIZON_CAP)
    today_dict = today.to_dict()
    h = LIFETIME_HORIZON_CAP
    paths = {name: project_macro_path(today_dict, sc, h)
             for name, sc in scenarios.items()}

    # Stage 1 ECL: horizon = STAGE1_HORIZON
    # Stage 2 ECL: horizon = LIFETIME_HORIZON_CAP
    # Stage 3 ECL: LGD * EAD (default already realised)

    ead_now = scheduled_balance(snap["ORIG_UPB"].to_numpy(float),
                                snap["ORIG_RATE"].to_numpy(float),
                                snap["ORIG_TERM"].to_numpy(float),
                                snap["LOAN_AGE"].astype(float).to_numpy())
    ead_now = np.where(snap["CURRENT_UPB"].fillna(0).to_numpy(float) > 0,
                       snap["CURRENT_UPB"].fillna(0).to_numpy(float), ead_now)
    snap["ead_now"] = ead_now

    lgd_now = predict_lgd(
        orig_upb=snap["ORIG_UPB"].to_numpy(float),
        oltv=snap["OLTV"].to_numpy(float),
        hpi_at_orig=snap["hpi_at_orig"].to_numpy(float),
        hpi_current=np.full(len(snap), today["hpi_case_shiller"]),
        ead=ead_now,
        foreclosure_haircut=foreclosure_haircut,
        lgd_floor=lgd_floor,
    )
    snap["lgd_now"] = lgd_now

    is_s1 = (snap["stage"] == STAGE_1).to_numpy()
    is_s2 = (snap["stage"] == STAGE_2).to_numpy()
    is_s3 = (snap["stage"] == STAGE_3).to_numpy()

    orig_upb_arr = snap["ORIG_UPB"].to_numpy(float)
    oltv_arr = snap["OLTV"].to_numpy(float)
    hpi_at_orig_arr = snap["hpi_at_orig"].to_numpy(float)

    for name, path in paths.items():
        sc = scenarios[name]
        ecl_col = f"ecl_{name}"
        ecl_loan = np.zeros(len(snap))
        # Stage 1: 12m forward
        if is_s1.any():
            sub = snap.loc[is_s1]
            ecl_loan[is_s1] = _ecl_one_scenario(
                sub, path.iloc[:STAGE1_HORIZON], pd_model,
                horizon=STAGE1_HORIZON,
                discount_rate=discount_rate,
                foreclosure_haircut=foreclosure_haircut,
                lgd_floor=lgd_floor,
            )
        # Stage 2: lifetime (capped)
        if is_s2.any():
            sub = snap.loc[is_s2]
            ecl_loan[is_s2] = _ecl_one_scenario(
                sub, path, pd_model,
                horizon=h,
                discount_rate=discount_rate,
                foreclosure_haircut=foreclosure_haircut,
                lgd_floor=lgd_floor,
            )
        # Stage 3: LGD * EAD with scenario-specific HPI applied to recovery
        if is_s3.any():
            hpi_end = today["hpi_case_shiller"] * sc.hpi_cum_growth
            lgd_s3 = predict_lgd(
                orig_upb=orig_upb_arr[is_s3], oltv=oltv_arr[is_s3],
                hpi_at_orig=hpi_at_orig_arr[is_s3],
                hpi_current=np.full(is_s3.sum(), hpi_end),
                ead=ead_now[is_s3],
                foreclosure_haircut=foreclosure_haircut,
                lgd_floor=lgd_floor,
            )
            ecl_loan[is_s3] = lgd_s3 * ead_now[is_s3]
        snap[ecl_col] = ecl_loan

    weights = {name: sc.weight for name, sc in scenarios.items()}
    snap["ecl_weighted"] = sum(
        snap[f"ecl_{name}"] * w for name, w in weights.items()
    )
    return snap
