"""Quantify independent event support and decide interaction/IV gates."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage13"
OUT = ROOT / "results/13_opec_shocks"


def main():
    event = pd.read_csv(DATA / "matched_event_panel.csv", parse_dates=["event_date"])
    future = pd.read_csv(
        DATA / "forward_volatility.csv", parse_dates=["event_date", "outcome_last_date"]
    )
    q = future.merge(event, on=["oil", "event_date"], validate="many_to_one")
    records = []
    precision = []
    for (oil, h), part in q.groupby(["oil", "horizon"]):
        primary = part.dropna(subset=["pre_20_vol_pct", "prior_vix"]).sort_values(
            "event_date"
        )
        ovx = primary.dropna(subset=["prior_ovx"])
        regime = primary.loc[primary.event_date.ge("2016-01-01")].dropna(
            subset=["prior_high_state_prob"]
        )
        overlaps = int(
            (primary.event_date.shift(-1) <= primary.outcome_last_date).sum()
        )
        for label, d in (
            ("primary", primary),
            ("post2007_ovx", ovx),
            ("post2015_regime", regime),
        ):
            supply = int(d.supply_instrument.ne(0).sum())
            info = int(d.information_instrument.ne(0).sum())
            cols = [
                "supply_instrument",
                "information_instrument",
                "pre_20_vol_pct",
                "prior_vix",
            ]
            if label == "post2007_ovx":
                cols.append("prior_ovx")
            X = d[cols].to_numpy(float)
            rank = (
                int(np.linalg.matrix_rank(np.c_[np.ones(len(d)), X])) if len(d) else 0
            )
            records.append(
                dict(
                    oil=oil,
                    horizon=h,
                    sample=label,
                    n=len(d),
                    supply_events=supply,
                    information_events=info,
                    high_prob_gt_0_8=int(d.prior_high_state_prob.gt(0.8).sum()),
                    low_prob_lt_0_2=int(d.prior_high_state_prob.lt(0.2).sum()),
                    rank=rank,
                    parameters_for_two_component=len(cols) + 1,
                    consecutive_outcome_overlap_pairs=overlaps
                    if label == "primary"
                    else np.nan,
                    two_component_feasible=bool(
                        len(d) >= 40
                        and min(supply, info) >= 15
                        and rank == len(cols) + 1
                    ),
                    interaction_gate=bool(
                        label == "post2015_regime"
                        and len(d) >= 60
                        and min(supply, info) >= 20
                    ),
                )
            )
            if len(d) > len(cols) + 3 and rank == len(cols) + 1:
                y = d.log_rv.to_numpy(float)
                design = np.c_[np.ones(len(d)), X]
                residual = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
                noise = np.sqrt(np.sum(residual**2) / (len(d) - design.shape[1]))
                for j, name in enumerate(cols[:2]):
                    other = np.delete(design, j + 1, axis=1)
                    independent = (
                        X[:, j] - other @ np.linalg.lstsq(other, X[:, j], rcond=None)[0]
                    )
                    se_approx = noise / np.sqrt(np.sum(independent**2))
                    nonzero_sd = d.loc[d[name].ne(0), name].std(ddof=1)
                    precision.append(
                        dict(
                            oil=oil,
                            horizon=h,
                            sample=label,
                            instrument=name,
                            n=len(d),
                            nonzero_n=int(d[name].ne(0).sum()),
                            residual_sd_log_rv=noise,
                            approximate_se_native_units=se_approx,
                            mde_80pct_power_native_units=2.8 * se_approx,
                            nonzero_instrument_sd=nonzero_sd,
                            mde_for_one_nonzero_sd_log_rv=2.8 * se_approx * nonzero_sd,
                        )
                    )
    table = pd.DataFrame(records)
    table.to_csv(OUT / "sample_feasibility.csv", index=False)
    pd.DataFrame(precision).to_csv(OUT / "precision_assessment.csv", index=False)
    # The combined PC equals the sum of the two exclusive instruments exactly.
    daily = pd.read_csv(DATA / "published_daily_events.csv")
    delta = (
        daily.combined_surprise - daily.supply_instrument - daily.information_instrument
    )
    assessment = dict(
        question="Can the two external instruments separately identify structural volatility effects via this workbook?",
        raw_futures_PC_available=True,
        endogenous_candidate="PC_Kaenzig, an event-day futures-surprise principal component",
        exact_additive_first_stage_max_error=float(abs(delta).max()),
        reason="The combined futures PC is algebraically the sum of the two disjoint instruments. Regressing PC on both gives a tautological perfect first stage, not independent instrument-strength evidence. The workbook does not supply separate structural shock realizations or the paper's VAR residual system. A one-endogenous-variable IV regression cannot identify two structural volatility effects.",
        status="No defensible distinct-shock IV local projection estimated; reduced-form event regressions retained",
    )
    (OUT / "iv_feasibility.json").write_text(
        json.dumps(assessment, indent=2), encoding="utf-8"
    )
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
