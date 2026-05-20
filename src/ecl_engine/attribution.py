"""Quarter-over-quarter ECL attribution waterfall.

Given two reporting-date snapshots (each a per-loan frame from `compute_ecl`),
decompose the total ECL movement into named driver components.  The sum of
component contributions equals the total movement to within rounding —
closure to zero is the standard control check that the schedule must pass.

Driver components (cleanest, smallest set that closes):

    1. Runoff               loans active at t-1, absent at t
                            contribution = -ecl_weighted_{t-1}
    2. New originations     loans active at t, absent at t-1
                            contribution = +ecl_weighted_{t}
    3. Default migration    loans whose stage moved into Stage 3
                            contribution = ecl_weighted_{t} - ecl_weighted_{t-1}
    4. Stage migration      loans moving between Stages 1 and 2 (excluding S3)
                            contribution = ecl_weighted_{t} - ecl_weighted_{t-1}
    5. Macro & remeasure    loans in the same stage at both dates
                            contribution = ecl_weighted_{t} - ecl_weighted_{t-1}

For an interview-grade chart the five categories tell the whole story.
A finer split of (5) into PD / LGD / EAD effects is feasible (run the
engine with intermediate parameter combinations) but adds complexity
without changing the headline narrative.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


COMPONENT_ORDER: list[str] = [
    "Runoff",
    "New originations",
    "Default migration",
    "Stage migration",
    "Macro & remeasure",
]


@dataclass(frozen=True)
class AttributionResult:
    components: pd.DataFrame   # one row per component: name, value, n_loans
    ecl_start: float
    ecl_end: float
    closure_residual: float    # ecl_end - ecl_start - sum(components) — should be ~0


def attribute_movement(
    snap_prev: pd.DataFrame,
    snap_curr: pd.DataFrame,
    ecl_col: str = "ecl_weighted",
    stage_col: str = "stage",
) -> AttributionResult:
    """Build a 5-component QoQ ECL attribution table.

    Both inputs must contain at least columns: LOAN_ID, {ecl_col}, {stage_col}.
    """
    p = snap_prev[["LOAN_ID", stage_col, ecl_col]].rename(
        columns={stage_col: "stage_prev", ecl_col: "ecl_prev"}
    )
    c = snap_curr[["LOAN_ID", stage_col, ecl_col]].rename(
        columns={stage_col: "stage_curr", ecl_col: "ecl_curr"}
    )
    j = p.merge(c, on="LOAN_ID", how="outer", indicator=True)

    # Bucket assignment
    runoff = j["_merge"] == "left_only"
    new_orig = j["_merge"] == "right_only"
    common = j["_merge"] == "both"
    default_mig = common & (j["stage_curr"] == 3) & (j["stage_prev"] != 3)
    stage_mig = common & ~default_mig & (j["stage_prev"] != j["stage_curr"])
    same_stage = common & (j["stage_prev"] == j["stage_curr"])

    rows = []
    rows.append(("Runoff",
                 -j.loc[runoff, "ecl_prev"].fillna(0).sum(),
                 int(runoff.sum())))
    rows.append(("New originations",
                 j.loc[new_orig, "ecl_curr"].fillna(0).sum(),
                 int(new_orig.sum())))
    rows.append(("Default migration",
                 (j.loc[default_mig, "ecl_curr"].fillna(0)
                  - j.loc[default_mig, "ecl_prev"].fillna(0)).sum(),
                 int(default_mig.sum())))
    rows.append(("Stage migration",
                 (j.loc[stage_mig, "ecl_curr"].fillna(0)
                  - j.loc[stage_mig, "ecl_prev"].fillna(0)).sum(),
                 int(stage_mig.sum())))
    rows.append(("Macro & remeasure",
                 (j.loc[same_stage, "ecl_curr"].fillna(0)
                  - j.loc[same_stage, "ecl_prev"].fillna(0)).sum(),
                 int(same_stage.sum())))

    components = pd.DataFrame(rows, columns=["component", "value", "n_loans"])
    components["component"] = pd.Categorical(
        components["component"], categories=COMPONENT_ORDER, ordered=True
    )
    components = components.sort_values("component").reset_index(drop=True)

    ecl_start = float(snap_prev[ecl_col].sum())
    ecl_end = float(snap_curr[ecl_col].sum())
    closure = ecl_end - ecl_start - components["value"].sum()

    return AttributionResult(
        components=components,
        ecl_start=ecl_start,
        ecl_end=ecl_end,
        closure_residual=float(closure),
    )


def waterfall_table(result: AttributionResult, scale: float = 1e6) -> pd.DataFrame:
    """Pretty table for printing: start, components, residual, end (all in $M)."""
    rows = [("ECL start", result.ecl_start / scale, np.nan)]
    for _, r in result.components.iterrows():
        rows.append((r["component"], r["value"] / scale, r["n_loans"]))
    rows.append(("Closure residual", result.closure_residual / scale, np.nan))
    rows.append(("ECL end", result.ecl_end / scale, np.nan))
    return pd.DataFrame(rows, columns=["component", "value_$M", "n_loans"])
