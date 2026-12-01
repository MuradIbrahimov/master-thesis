"""Machine-readable Stage 13 run configuration, limits and file inventory."""

from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import statsmodels

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage13"
OUT = ROOT / "results/13_opec_shocks"
REQUIRED = (
    "source_inventory.csv",
    "shock_data_dictionary.csv",
    "event_coverage.csv",
    "shock_summary_statistics.csv",
    "sample_feasibility.csv",
    "local_projection_estimates.csv",
    "coefficient_contrasts.csv",
    "pre_event_regime_probabilities.csv",
    "benchmark_comparisons.csv",
    "robustness_results.csv",
    "influence_diagnostics.csv",
    "verification_results.csv",
)


def main():
    missing = [name for name in REQUIRED if not (OUT / name).exists()]
    if missing:
        raise FileNotFoundError(missing)
    for name in (
        "matched_event_panel.csv",
        "forward_volatility.csv",
        "OPECshocks_shared_Jun25.xlsx",
        "OPECshocks_shared_Jun23.xlsx",
    ):
        if not (DATA / name).exists():
            raise FileNotFoundError(name)
    event = pd.read_csv(DATA / "matched_event_panel.csv")
    feasible = pd.read_csv(OUT / "sample_feasibility.csv")
    checks = pd.read_csv(OUT / "verification_results.csv")
    source = json.loads((OUT / "source_semantics.json").read_text(encoding="utf-8"))
    cfg = dict(
        status="completed_reduced_form; structural_IV_and_interactions_gated",
        source=dict(
            repo="https://github.com/riccardo-degasperi/OPEC-surprises",
            paper="https://www.bancaditalia.it/pubblicazioni/temi-discussione/2026/2026-1516/index.html?com.dotmarketing.htmlpage.language=1",
            primary_release="Jun25",
            comparison_release="Jun23",
            daily_events=source["daily_rows"],
            monthly_rows=source["monthly_rows"],
            monthly_zero_rows=source["monthly_zero_rows"],
            overlap_classification_flips=source[
                "overlap_component_classification_flips"
            ],
        ),
        sample=dict(
            published_2000_onward=114,
            exact_matched={
                oil: int(q.mapped_market_date.notna().sum())
                for oil, q in event.groupby("oil")
            },
            primary_horizon_counts=feasible.loc[feasible["sample"].eq("primary")][
                ["oil", "horizon", "n", "supply_events", "information_events"]
            ].to_dict("records"),
            post2015_exact_counts=feasible.loc[
                feasible["sample"].eq("post2015_regime")
            ][["oil", "horizon", "n"]].to_dict("records"),
        ),
        design=dict(
            mapping="exact positive-return date, no silent shift; first-later-session sensitivity separately labelled",
            outcome="mean squared percentage log returns across next 1,5,10 observed oil-return dates",
            log_epsilon_squared_pct_points=0.01,
            primary_regression="event-level reduced-form OLS of log RV on two published instruments, pre-20 realized volatility and prior VIX",
            control_timing="pre-event oil returns; VIX/OVX last quote at least two calendar days old, maximum age seven",
            instrument_scaling="publisher native PC units; component-specific nonzero SD effects supplementary",
            hc3="small-sample t confidence intervals; circular three-event block bootstrap 1500 draws",
            benchmarks="A controls, B combined PC, C two components; D adds prior filtered state on post2015 exact-date subset; all in-sample",
            regime="Brent M1 filtered path with parameters fitted through 2015; only post2015 event use; interaction gate requires >=60 events and >=20 each component",
            regime_interactions_estimated=False,
            iv_estimated=False,
            interpretation="OLS coefficients are conditional associations, not structural impulse responses or forecasts",
        ),
        limitations=[
            "The published daily sheet contains only announcement events; zeros in one instrument are opposite-component assignments, not non-events",
            "One event was reclassified across Jun23/Jun25 releases; overlapping numerical values also differ",
            "Announcement timestamps unavailable; exact same-date market close order not verified; contemporaneous return is descriptive only",
            "28 Brent and 30 WTI post-2000 events lack exact valid-return dates; first-later-session mapping is a separate sensitivity",
            "Only 37 Brent and 36 WTI exact-date post2015 events are eligible for prior-state interactions, so the two-interaction model was not estimated",
            "Combined futures PC equals the sum of the two disjoint instruments; an IV first stage using it and both instruments would be tautological and cannot identify two structural volatility effects",
            "Only one pair of exact-date announcement outcomes overlaps at horizons five and ten; sparse-event HC3 and event-block bootstrap both retained",
            "Early Brent observation gaps and WTI April 2020 negative price handling follow the existing processed returns",
            "Post-2007 OVX, 2020 exclusion, next-session mapping and Jun23 comparisons are labelled sensitivity results",
        ],
        software=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            pandas=pd.__version__,
            scipy=scipy.__version__,
            statsmodels=statsmodels.__version__,
        ),
        random=dict(
            bootstrap_seed=130013, bootstrap_reps=1500, bootstrap_block_events=3
        ),
        verification=dict(
            passed=int(checks.status.eq("PASS").sum()),
            failed=int(checks.status.eq("FAIL").sum()),
        ),
        reproduction_order=[
            f"python code/stage13/{x}.py"
            for x in (
                "acquire",
                "inspect_source",
                "build_panel",
                "feasibility",
                "estimate",
                "regime",
                "robustness",
                "plot",
                "verify",
                "finalize",
            )
        ],
        files=dict(
            data=sorted(
                str(p.relative_to(ROOT)).replace("\\", "/")
                for p in DATA.iterdir()
                if p.is_file()
            ),
            results=sorted(
                str(p.relative_to(ROOT)).replace("\\", "/")
                for p in OUT.iterdir()
                if p.is_file()
            ),
        ),
    )
    (OUT / "run_metadata.json").write_text(
        json.dumps(cfg, indent=2, default=str), encoding="utf-8"
    )
    print(cfg["status"], cfg["verification"], flush=True)


if __name__ == "__main__":
    main()
