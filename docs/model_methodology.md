# IFRS-9 ECL Model Methodology

Audience: Model Validation, Internal Audit, External Audit. Intended as a
self-contained reference for the calculation engine in `src/ecl_engine/` and
the modelling choices behind it.

---

## 1. Scope

| | |
|---|---|
| Portfolio | US residential mortgages — Fannie Mae Single-Family Loan Performance |
| Vintages | 2006Q4, 2007Q1 (pre-GFC), 2018Q1 (mid-cycle), 2023Q1 (post-pandemic, high-rate) |
| Sample | Deterministic 15% loan-level subset via `LOAN_ID` modular hash |
| Macro overlay | FRED — `UNRATE`, `CSUSHPISA`, `MORTGAGE30US` |
| Reporting dates | 2019-12, 2020-12, 2021-12, 2022-12 |
| ECL horizon | 12 months (Stage 1), lifetime capped at 120 months (Stage 2), zero (Stage 3) |
| Discount rate | 4% p.a. (effective interest rate proxy) |
| Scenario weights | 50% base, 25% upside, 25% downside |

Geographic framing: US data is used as a proxy for Canadian methodology
since loan-level Canadian mortgage data is not public. The methodology
transfers directly to NBC's domestic book with BoC overnight rate, CREA HPI,
and StatsCan unemployment as the substitute FRED series.

---

## 2. Stage assignment

Per IFRS-9, every active loan at a reporting date sits in exactly one of:

- **Stage 1** — performing, no significant increase in credit risk (SICR).
  ECL = sum of discounted expected loss over the next 12 months.
- **Stage 2** — SICR triggered. ECL = sum of discounted expected loss over
  the remaining contractual life (capped at 120 months for tractability;
  see §6).
- **Stage 3** — defaulted. ECL = LGD × EAD on the current snapshot;
  default has already been realised.

The decision logic in `src/ecl_engine/staging.py` is:

```
Stage 3 if (DPD ≥ 90 days) OR (Zero Balance Code indicates a distressed exit)
Stage 2 if (DPD ≥ 30 days)        — 30+ DPD regulatory backstop, or
       if (lifetime_PD_now / lifetime_PD_orig) ≥ sicr_pd_multiple
Stage 1 otherwise
```

`sicr_pd_multiple` defaults to 2.0× per the IFRS-9 industry-standard
threshold. The SICR PD-ratio test is computed using a **DPD-agnostic**
feature vector (DPD set to zero in both numerator and denominator) so
that the ratio dimension captures pure macro / aging / collateral
deterioration. Current-arrears loans are picked up separately by the
30+ DPD backstop.

The lifetime-PD anchor uses macro observed at the loan's origination
month (not current macro), so the ratio measures within-loan
deterioration rather than cross-sectional differences.

---

## 3. PD model

Per-loan-month conditional default probability:

```
logit P(default in next month | active, not yet defaulted)
    = β₀
    + β₁ · FICO_at_origination
    + β₂ · current_LTV
    + β₃ · LOAN_AGE
    + β₄ · DPD
    + β₅ · unemployment_rate
    + β₆ · HPI_YoY
```

Fitted with `sklearn.linear_model.LogisticRegression` (L2, lbfgs solver,
default C=1.0). The training set is the loan-month panel filtered to
rows where the loan is currently active and not yet defaulted, with the
target shifted -1 (next month's default event). Out-of-time split at
2020-01-01; the model is trained on data up to that date and validated
on 2020-onward.

### Two model variants

| Variant | Features | Use case | Test AUC |
|---|---|---|---|
| Full | All six | Monthly hazard for Stages 2 & 3 (DPD-driven) | ~0.987 |
| Performing-only | All except DPD; fit on DPD=0 rows | Stage 1 12-month PD, sign-consistent coefficients | ~0.70 |

The full model's near-perfect AUC is a feature, not a bug — once a loan
is 30+ DPD, next-month default is mechanically predictable. The
performing-only model is the credible economic signal for Stage 1.

### Aggregation to multi-month horizons

Lifetime PD over H months is the survival product:

```
PD_lifetime(H) = 1 - prod_{t=1..H} (1 - p_t)
```

with `p_t` the monthly hazard at month `t`, conditioned on the
scenario macro path projected through `scenarios.project_macro_path`.

---

## 4. LGD model

Collateral-based, downturn-flavoured:

```
V_0   = ORIG_UPB / (OLTV / 100)
V_t   = V_0 · HPI(t) / HPI(0)
LGD_t = clip( 1 - V_t · (1 - h_f) / EAD_t, lgd_floor, 1.0 )
```

with `h_f = 0.25` (foreclosure-cost haircut: legal, maintenance, time-
discount, brokerage combined) and `lgd_floor = 0.10` (Basel-style
minimum LGD for residential mortgage).

Sensitivity:

| Cumulative HPI shock since origination | LGD (representative loan) |
|---|---|
| +20% | 10% (floor) |
| 0%   | 10% (floor) |
| -20% | ~20% |
| -30% | ~30% |
| -40% | ~40–50% |

Stage 3 LGD is computed per scenario (apply scenario-specific HPI path
to recovery), so the downside scenario produces materially higher
Stage-3 ECL than base.

---

## 5. EAD model

Two-track:

```
EAD = max(CURRENT_UPB, scheduled_balance(orig_upb, orig_rate, orig_term, age))
```

Scheduled balance closed-form:

```
B(t) = P · ((1+r)^N - (1+r)^t) / ((1+r)^N - 1)
```

with `r = annual_rate / 12`. The fallback handles Fannie Mae's
first-6-months UPB-activation reporting lag (CURRENT_UPB reported as 0
during this window).

Diagnostics: reported CURRENT_UPB tracks the scheduled balance with
median deviation under ±0.2% for loans past age 6 months, confirming
the fallback is sound.

---

## 6. Lifetime horizon cap

Stage 2 lifetime ECL is computed over `min(REM_MONTHS, 120)` months.
The 120-month cap is a tractability simplification — for a 30-year
mortgage, monthly default hazard decays sharply after year 5, so
beyond year 10 the additional ECL contribution is immaterial (typically
< 5% of true lifetime). Replacing the cap with per-loan `REM_MONTHS` is
the obvious extension and requires only a single line change in
`ecl_calc.compute_ecl`.

---

## 7. Scenarios

Three macro paths over a 120-month horizon, glide linearly to an
end-state over 24 months and then hold flat:

| Scenario | Weight | Unemployment Δ | HPI cum. growth | 30y rate Δ |
|---|---|---|---|---|
| Base     | 0.50 | +0pp  | ×1.00 | +0pp |
| Upside   | 0.25 | -1pp  | ×1.10 | +0pp |
| Downside | 0.25 | +5pp  | ×0.85 | -1pp |

Downside is calibrated to 2008-style stress. Final reported ECL is the
probability-weighted average across the three.

---

## 8. Attribution

QoQ ECL movement decomposed into five named drivers (closes to $0.00
exactly at every transition):

1. **Runoff** — loans absent at curr that were present at prev. Contribution = -ECL_{prev}.
2. **New originations** — loans absent at prev. Contribution = +ECL_{curr}.
3. **Default migration** — loans whose stage moved into Stage 3.
   Contribution = (ECL_{curr} - ECL_{prev}).
4. **Stage migration** — loans moving between Stages 1 and 2 (excluding S3).
5. **Macro & remeasure** — same-stage loans, residual ΔECL.

A finer split of (5) into PD / LGD / EAD sub-effects is feasible via
intermediate engine runs that hold one component fixed at a time, but
adds complexity without changing the headline narrative.

---

## 9. PCL budget

PCL_q = ECL_q - ECL_{q-1}, with positive values representing P&L expense
(provision build) and negative values representing release.

Budget for quarter q (placeholder): ECL_{q-1} × 5% annualised growth.
Appetite band: ±30% of budget. Both quarters that breach in this run
are commented in `notebooks/06_pcl_budget.ipynb`; the operational
replacement for the static-growth budget is a macro-conditional
projection driven by the FLI committee's scenario outlook (already
supported by the engine via the base-scenario macro path).

---

## 10. Known simplifications

| # | Simplification | Mitigation |
|---|---|---|
| 1 | Lifetime horizon capped at 120 months | Captures > 95% of true lifetime ECL; one-line fix to use REM_MONTHS |
| 2 | EAD ignores prepayment hazard (placeholder argument exists) | Prepayment-rate model is the natural extension |
| 3 | LGD uses formulaic recovery (no realised loss data) | Adequate as a downturn proxy; could be re-anchored to Fannie Mae net-loss columns |
| 4 | Single-portfolio (mortgages only) | Methodology generalises directly to cards / corporate by retraining PD on the relevant book |
| 5 | PD model uses 6 features only | Adding co-borrower FICO, MI%, geography fixed effects are straightforward extensions |
| 6 | OLTV used as `current_ltv` in lifetime-PD-now calculation | Could be replaced with HPI-adjusted current LTV at a small computational cost |
