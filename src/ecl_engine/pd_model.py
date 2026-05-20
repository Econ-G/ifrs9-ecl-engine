"""PD model: monthly conditional logistic + 12-month and lifetime aggregation.

Modelling choice (kept deliberately simple, defensible to a model-validation
audience):

    P(default in next month | loan active, not yet defaulted)
        = logit^{-1}( beta . features )

Features:
    FICO at origination (static, captures borrower risk)
    current LTV (HPI-adjusted, captures collateral coverage)
    LOAN_AGE  (seasoning — peak default rate ~24-48 months in)
    unemployment rate (macro PIT)
    HPI YoY  (macro PIT)
    DPD bucket (single most predictive feature once loan starts deteriorating)

12-month PD is the survival-product over the next 12 monthly hazards.
Lifetime PD is the survival-product over the remaining contractual months.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


PD_FEATURES: list[str] = [
    "CSCORE_B",
    "current_ltv",
    "LOAN_AGE",
    "DPD",
    "unemployment_rate",
    "hpi_yoy",
]


@dataclass
class PDModel:
    estimator: LogisticRegression
    features: list[str]
    feature_means: pd.Series  # for imputation at scoring time
    train_auc: float
    test_auc: float
    base_rate_train: float
    base_rate_test: float


def compute_current_ltv(
    period: pd.DataFrame,
    static: pd.DataFrame,
    macro: pd.DataFrame,
) -> pd.Series:
    """Return a Series aligned to `period` rows with current LTV (%).

    current_LTV = OLTV * (CURRENT_UPB / ORIG_UPB) * (HPI_origination / HPI_current)

    When CURRENT_UPB is zero (Fannie Mae's first-6-months reporting quirk),
    treat the UPB ratio as 1.0 (no amortization yet).
    """
    orig_hpi = (
        static[["LOAN_ID", "ORIG_DATE"]]
        .merge(
            macro[["period", "hpi_case_shiller"]].rename(
                columns={"hpi_case_shiller": "hpi_at_orig"}
            ),
            left_on="ORIG_DATE", right_on="period", how="left",
        )[["LOAN_ID", "hpi_at_orig"]]
    )
    df = (
        period[["LOAN_ID", "ACT_PERIOD", "CURRENT_UPB"]]
        .merge(static[["LOAN_ID", "OLTV", "ORIG_UPB"]], on="LOAN_ID", how="left")
        .merge(orig_hpi, on="LOAN_ID", how="left")
        .merge(
            macro[["period", "hpi_case_shiller"]],
            left_on="ACT_PERIOD", right_on="period", how="left",
        )
    )
    upb_ratio = np.where(
        df["CURRENT_UPB"].fillna(0) > 0,
        df["CURRENT_UPB"] / df["ORIG_UPB"],
        1.0,
    )
    return pd.Series(
        df["OLTV"] * upb_ratio * df["hpi_at_orig"] / df["hpi_case_shiller"],
        index=period.index,
        name="current_ltv",
    )


def build_pd_dataset(
    static: pd.DataFrame,
    period: pd.DataFrame,
    macro: pd.DataFrame,
) -> pd.DataFrame:
    """Construct the loan-month training table for the monthly PD model.

    One row per active, not-yet-defaulted loan-month.
    Target = `default_next_month` (default_event in the *next* reporting period).
    """
    p = period.sort_values(["LOAN_ID", "ACT_PERIOD"], kind="mergesort").copy()
    p["default_next_month"] = (
        p.groupby("LOAN_ID", observed=True)["default_event"].shift(-1)
    )

    # Keep rows that are eligible to default next month
    mask = (
        (p["is_active"] == 1)
        & (p["default_event"] == 0)
        & p["default_next_month"].notna()
    )
    df = p.loc[mask].copy()
    df["default_next_month"] = df["default_next_month"].astype("int8")

    # Current LTV (needs static + macro)
    df["current_ltv"] = compute_current_ltv(df, static, macro).values

    # Borrower FICO from static
    df = df.merge(
        static[["LOAN_ID", "CSCORE_B", "vintage"]],
        on="LOAN_ID", how="left", suffixes=("", "_static"),
    )

    # Macro features for the current reporting month
    df = df.merge(
        macro[["period", "unemployment_rate", "hpi_yoy"]],
        left_on="ACT_PERIOD", right_on="period", how="left",
    ).drop(columns=["period"])

    # DPD has nullable Int — convert to float so sklearn is happy
    df["DPD"] = df["DPD"].astype("Float32").fillna(0)

    keep_cols = [
        "LOAN_ID", "vintage", "ACT_PERIOD", "LOAN_AGE",
        "CSCORE_B", "current_ltv", "DPD",
        "unemployment_rate", "hpi_yoy",
        "default_next_month",
    ]
    return df[keep_cols]


def fit_pd_model(
    df: pd.DataFrame,
    features: list[str] = PD_FEATURES,
    train_until: str = "2017-12-31",
    max_train_rows: int = 1_500_000,
    random_state: int = 42,
) -> PDModel:
    """Fit the monthly PD logistic. Out-of-time split.

    Train: rows with ACT_PERIOD <= train_until
    Test : rows with ACT_PERIOD >  train_until
    """
    train_mask = df["ACT_PERIOD"] <= pd.Timestamp(train_until)
    train = df.loc[train_mask].dropna(subset=features + ["default_next_month"])
    test = df.loc[~train_mask].dropna(subset=features + ["default_next_month"])

    if len(train) > max_train_rows:
        train = train.sample(n=max_train_rows, random_state=random_state)

    X_train = train[features].astype(float).values
    y_train = train["default_next_month"].astype(int).values
    X_test = test[features].astype(float).values
    y_test = test["default_next_month"].astype(int).values

    feature_means = pd.Series(X_train.mean(axis=0), index=features)

    clf = LogisticRegression(
        solver="lbfgs", max_iter=500, C=1.0,
        class_weight=None, n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    train_auc = roc_auc_score(y_train, clf.predict_proba(X_train)[:, 1])
    test_auc = roc_auc_score(y_test, clf.predict_proba(X_test)[:, 1])

    return PDModel(
        estimator=clf,
        features=list(features),
        feature_means=feature_means,
        train_auc=train_auc,
        test_auc=test_auc,
        base_rate_train=float(y_train.mean()),
        base_rate_test=float(y_test.mean()),
    )


def predict_monthly_pd(
    model: PDModel,
    df: pd.DataFrame,
) -> np.ndarray:
    """Monthly hazard P(default in next month) for each row of df."""
    X = df[model.features].astype(float)
    X = X.fillna(model.feature_means).values
    return model.estimator.predict_proba(X)[:, 1]


def aggregate_to_horizon(monthly_pd: np.ndarray, horizon_months: int) -> float:
    """1 - product over `horizon_months` of (1 - p_t).  monthly_pd must be a 1-D array."""
    p = np.clip(monthly_pd[:horizon_months], 0, 1)
    return float(1.0 - np.prod(1.0 - p))
