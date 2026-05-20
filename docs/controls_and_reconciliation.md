# Controls, Reconciliation & Process Improvement

Audience: IT, Process Owners, Internal Audit. Documents the validation
controls baked into the engine, the reconciliation evidence at each
reporting date, and a prioritised list of process-improvement
opportunities for the ECL calculation engine.

---

## 1. Input controls (`data_ingest.py`)

Run at ingest time, before any modelling:

| Check | Implementation | What it catches |
|---|---|---|
| File row-count integrity | `awk -F'\|' '{print NF}'` shows 113 columns at every row | Schema drift between Fannie Mae releases |
| Loan-ID uniqueness in `static` | `drop_duplicates(LOAN_ID, keep="first")` after sort | Duplicate origination records |
| Date parseability | `pd.to_datetime(format="%m%Y", errors="coerce")` | MMYYYY parsing failures (silent NaN, not a crash) |
| DPD coercion | `pd.to_numeric(DLQ_STATUS, errors="coerce").astype("Int16")` | 'XX' values, unexpected non-numeric content |
| FRED API health | The puller raises if `FRED_API_KEY` is missing or the response is empty | Stale or revoked API key |

Deterministic sampling via `LOAN_ID % 10_000 < int(sample_frac × 10_000)` is
reproducible across runs and OS — auditable.

---

## 2. Output controls (`compute_ecl` + notebook 03)

Hard checks executed at every quarterly run:

1. **Stage partition completeness.** Every active loan in exactly one of
   `{1, 2, 3}`; no nulls; no overlap. ✓ at every reporting date.

2. **Per-loan to portfolio reconciliation.**
   `Σ_loans(ecl_weighted) = w_base · Σ(ecl_base) + w_up · Σ(ecl_upside)
                          + w_down · Σ(ecl_downside)`
   to within $1.00 (in practice exact to $0.00). ✓ at every reporting date.

3. **Scenario weights closure.** `Σ weights = 1.000 ± 1e-9`. ✓.

4. **Aggregate magnitude order.** `Σ ecl_downside ≥ Σ ecl_base ≥ Σ ecl_upside`
   at every reporting date. ✓.

5. **QoQ attribution closure.** `Σ component contributions = ECL_curr - ECL_prev`
   to within $1.00 (exact to $0.00). ✓ at every transition.

The notebook `03_ecl_run_and_controls.ipynb` ends with an `assert
all_pass`. Any future ingest change or methodology refactor that breaks
a control will fail the notebook and block sign-off.

---

## 3. Reconciliation evidence

Reproduced from a clean end-to-end run:

| Reporting date | Loans | EAD ($B) | ECL weighted ($M) | Recon residual |
|---|---|---|---|---|
| 2019-12-01 | 64,126 | 13.26 | 10.57 | $0.00 |
| 2020-12-01 | 44,356 | 8.10  | 56.28 | $0.00 |
| 2021-12-01 | 29,228 | 4.81  | 20.77 | $0.00 |
| 2022-12-01 | 24,778 | 3.91  | 7.54  | $0.00 |

QoQ attribution residuals:

| Transition | Total ΔECL ($M) | Σ Components ($M) | Closure |
|---|---|---|---|
| 2019-12 → 2020-12 | +45.70 | +45.70 | $0.00 |
| 2020-12 → 2021-12 | -35.51 | -35.51 | $0.00 |
| 2021-12 → 2022-12 | -13.23 | -13.23 | $0.00 |

---

## 4. Process improvement opportunities

Prioritised by expected impact × effort:

### High value, low effort
1. **Wire base-scenario macro into the PCL budget.** Current placeholder is
   5%-growth; replace with the engine's base-scenario projection from prior
   quarter to make the budget macro-conditional. One function call + a
   table reformat.

2. **Replace 120-month lifetime cap with per-loan REM_MONTHS.** Single-line
   change in `compute_ecl`; eliminates the < 5% bias from the cap.

3. **Add a 6th attribution driver: Model & Parameter Change.** Reserved for
   periods where a model recalibration or methodology change lands; default
   contribution is zero in periods without one. Keeps the schedule audit-
   ready when changes start landing.

### Medium value, medium effort
4. **Split Macro & Remeasure into PD / LGD / EAD sub-effects.** Run the
   engine with intermediate parameter combinations (e.g. fix LGD and EAD,
   apply new PD only) and decompose the residual. Approximately doubles
   notebook 04 runtime but produces a finer waterfall.

5. **Vectorise `_lifetime_pd_at_origination` end-to-end.** Currently a
   single sklearn call; check if the per-row feature assembly can be
   precomputed once at module import. Likely a small win.

6. **Cache the macro-at-origination join.** The same per-loan merge is
   repeated whenever `compute_ecl` is called on the same snapshot;
   memoising via a hash of `(snapshot_id, macro_md5)` would cut repeated
   runs from ~0.5 s to ~0.1 s.

### High value, high effort
7. **Per-loan remaining-life macro path.** Today the engine uses one
   macro path for all loans. A real bank computes a per-loan path that
   reflects projected geographic and product-specific variation.
   Requires a state-and-product overlay on the FRED series.

8. **Persistence layer.** Write each quarterly snapshot + macro projection
   to a versioned parquet directory (`processed/runs/<run_id>/`). Allows
   re-running attribution against a frozen base without recomputing.
   Useful when challenging an attribution result months later.

### Operational hygiene
9. **CI for the controls notebook.** Add a GitHub Action that runs
   `notebooks/03_ecl_run_and_controls.ipynb` on every PR and fails on
   `AssertionError`. Cheap; catches engine regressions immediately.

10. **Documented run-id propagation.** Each reportable run should carry
    a hash of `(engine version, data snapshot id, macro pull id, scenario
    set id)`. Stamp every output PDF, parquet, and figure with the run-id
    so an audit trail can reconstruct exactly which engine state produced
    which committee pack.

---

## 5. Sign-off trail

A real quarterly process would close with sign-offs:

| Role | Sign-off action |
|---|---|
| Model owner | Confirms model coefficients and scenarios used match the approved methodology |
| Reporting owner | Confirms input data passed all ingest controls |
| Validation | Confirms QoQ attribution closure and stage-partition controls hold |
| Finance | Confirms PCL movement reconciles to general ledger (out of scope here) |
| Internal Audit | Reviews evidence pack; samples loans for re-calculation |
| External Audit | Independent re-perform on a sample; reviews methodology document |

For this portfolio project the relevant artefacts are all reproducible
from the engine repo; an auditor would re-execute the notebooks against
the published parquet data and verify identical figures.
