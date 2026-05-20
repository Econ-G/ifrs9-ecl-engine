"""Macro scenarios: base / upside / downside paths and probability weighting.

For each reporting date the engine projects three macro paths over the ECL
horizon and computes scenario-conditional ECL.  Final reported ECL is the
probability-weighted average:

    ECL = w_base * ECL_base + w_up * ECL_up + w_down * ECL_down

Paths are simple linear glides from the current observed macro state to a
named end-state, calibrated to historical analogues:

    base     — current state held flat
    upside   — unemployment -1pp, HPI +5%/yr, mortgage rate flat
    downside — 2008-style: unemployment +5pp, HPI -15% over 24m, rate -1pp
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Scenario:
    name: str
    weight: float
    # End-state shifts (absolute deltas from "today") to glide to over `glide_months`
    unemployment_delta_pp: float
    hpi_cum_growth: float        # cumulative HPI multiplier over glide_months (1.0 = flat)
    mortgage_rate_delta_pp: float
    glide_months: int = 24


SCENARIOS: dict[str, Scenario] = {
    "base":     Scenario("base",     weight=0.50,
                        unemployment_delta_pp=0.0,
                        hpi_cum_growth=1.00,
                        mortgage_rate_delta_pp=0.0),
    "upside":   Scenario("upside",   weight=0.25,
                        unemployment_delta_pp=-1.0,
                        hpi_cum_growth=1.10,
                        mortgage_rate_delta_pp=0.0),
    "downside": Scenario("downside", weight=0.25,
                        unemployment_delta_pp=+5.0,
                        hpi_cum_growth=0.85,
                        mortgage_rate_delta_pp=-1.0),
}


def project_macro_path(
    macro_today: dict,
    scenario: Scenario,
    horizon_months: int,
) -> pd.DataFrame:
    """Return a horizon_months-long DataFrame with projected macro variables.

    macro_today must have keys: unemployment_rate, hpi_case_shiller,
    mortgage_rate_30y, hpi_yoy.  The HPI YoY is recomputed along the path.
    """
    n = horizon_months
    glide = min(scenario.glide_months, n)
    u_t  = float(macro_today["unemployment_rate"])
    h_t  = float(macro_today["hpi_case_shiller"])
    m_t  = float(macro_today["mortgage_rate_30y"])

    u_path = np.concatenate([
        np.linspace(u_t, u_t + scenario.unemployment_delta_pp, glide),
        np.full(n - glide, u_t + scenario.unemployment_delta_pp),
    ])
    h_path = np.concatenate([
        np.linspace(h_t, h_t * scenario.hpi_cum_growth, glide),
        np.full(n - glide, h_t * scenario.hpi_cum_growth),
    ])
    m_path = np.concatenate([
        np.linspace(m_t, m_t + scenario.mortgage_rate_delta_pp, glide),
        np.full(n - glide, m_t + scenario.mortgage_rate_delta_pp),
    ])

    df = pd.DataFrame({
        "h_offset": np.arange(1, n + 1),         # months forward
        "unemployment_rate": u_path,
        "hpi_case_shiller": h_path,
        "mortgage_rate_30y": m_path,
    })
    # YoY pct change re-computed against today's HPI for the first 12 months,
    # then against the path lagged 12 months thereafter.
    base_hpi = np.concatenate([np.full(12, h_t), h_path[:-12]]) if n > 12 else np.full(n, h_t)
    df["hpi_yoy"] = (df["hpi_case_shiller"].values / base_hpi - 1.0) * 100
    return df


def snapshot_macro(macro: pd.DataFrame, as_of: pd.Timestamp) -> dict:
    """Pick the macro row closest to but not after `as_of`."""
    row = macro.loc[macro["period"] <= as_of].iloc[-1]
    return row.to_dict()
