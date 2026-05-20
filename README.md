# IFRS-9 ECL Engine & Stakeholder Pack

End-to-end IFRS-9 Expected Credit Loss calculation engine and quarter-end stakeholder pack, built on a real public US residential mortgage book (Fannie Mae Single-Family Loan Performance Data) with FRED macro overlays.

Produced as a portfolio piece for credit risk analyst roles. Mirrors the workflow a Senior Analyst on a bank's IFRS-9 reporting team produces each quarter: calculation, attribution, impact assessment, PCL budgeting, and a committee-ready PDF.

## What's in here

| Deliverable | Path | Audience |
|---|---|---|
| Reusable Python ECL engine | `src/ecl_engine/` | Technical (Risk Models, IT, Model Validation) |
| EDA & portfolio overview | `notebooks/01_data_and_eda.ipynb` | Technical |
| PD / LGD / EAD model build | `notebooks/02_model_build.ipynb` | Technical |
| Quarterly ECL runs + reconciliation | `notebooks/03_ecl_run_and_controls.ipynb` | Technical / Audit |
| **QoQ driver attribution (headline)** | `notebooks/04_attribution.ipynb` | Technical + Stakeholders |
| Impact assessments (recalibration / scenario / model change) | `notebooks/05_impact_assessments.ipynb` | Stakeholders |
| PCL budget & risk appetite monitoring | `notebooks/06_pcl_budget.ipynb` | Finance / Senior Management |
| **ECL Committee Pack (PDF)** | `reports/ecl_committee_pack.pdf` | Non-technical / External Audit / Regulators |
| Exec one-pager | `reports/exec_summary_onepager.pdf` | Senior Management |
| Methodology write-up | `docs/model_methodology.md` | Model Validation / Audit |
| Controls & process-improvement memo | `docs/controls_and_reconciliation.md` | IT / Process Owners |

## Methodology in one paragraph

Loan-level monthly Fannie Mae performance data (origination + servicing) is joined to FRED macro series (unemployment, Case-Shiller HPI, 30-year mortgage rate). A logistic PD model estimates 12-month default probability using FICO, current LTV, days-past-due, seasoning, and macro variables; lifetime PD is built via a discrete-time survival approach with macro overlays for three scenarios (base / upside / downside, weighted 50/25/25). LGD is collateral-based with HPI sensitivity. EAD follows scheduled amortisation adjusted for prepayment hazard. Stage assignment uses 30+ DPD and a lifetime-PD-vs-origination SICR threshold; defaulted loans (90+ DPD or otherwise) go to Stage 3. ECL aggregates per-loan to portfolio. Quarter-over-quarter attribution decomposes ECL movement into new originations, payoffs/defaults, stage migration, PD recalibration, macro update, and model change components — with a closure check.

## Geographic framing

Loan-level Canadian mortgage data is not publicly available, so Fannie Mae (US) data serves as a proxy. The IFRS-9 methodology transfers directly to a Canadian book; the macro variables (BoC overnight rate, CREA HPI, StatsCan unemployment) substitute cleanly for FRED's US series. This framing is intentional and a talking point — not a limitation.

## Reproducing

```bash
# 1. Set up environment
pip install -r requirements.txt

# 2. Set FRED API key (free, from https://fred.stlouisfed.org/docs/api/api_key.html)
export FRED_API_KEY=your_key_here

# 3. Place the Fannie Mae quarterly files under data/raw/
#    Vintages used: 2006Q4 / 2007Q1 / 2018Q1 / 2023Q1
#    (Download from https://datadynamics.fanniemae.com/data-dynamics/#/downloadLoanData/Single-Family)

# 4. Run the pipeline (15% sample keeps processed artefacts under ~100 MB)
export PYTHONPATH=src
python -m ecl_engine.data_ingest --sample-frac 0.15
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
python scripts/build_committee_pack.py
```

Final outputs land in:
- `reports/ecl_committee_pack.pdf` — 12-page stakeholder PDF
- `reports/exec_summary_onepager.pdf` — single-page executive summary
- `reports/figures/*.png` — twelve embedded figures

## What this project demonstrates (mapped to JD)

1. **In-depth analysis & drivers of ECL movements** — `notebooks/04_attribution.ipynb`
2. **Materials for stakeholders / External Audit / regulators** — `reports/ecl_committee_pack.pdf`
3. **Impact assessment (recalibration, scenario, model update)** — `notebooks/05_impact_assessments.ipynb`
4. **Process improvement on the calc engine** — `docs/controls_and_reconciliation.md` + modular `src/ecl_engine/`
5. **PCL budget & risk appetite monitoring** — `notebooks/06_pcl_budget.ipynb`

## Future work (intentionally out of scope)

- Multi-portfolio extension (cards, corporate)
- Streamlit interactive dashboard
- GenAI-assisted commentary generation
- Full IRB RWA tie-out
