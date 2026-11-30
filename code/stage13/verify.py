"""Independent Stage 13 numerical checks; failures remain visible in CSV."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage13"
OUT = ROOT / "results/13_opec_shocks"
checks = []


def record(name, condition, detail=""):
    checks.append(
        dict(
            check=name, status="PASS" if bool(condition) else "FAIL", detail=str(detail)
        )
    )


def oil_returns(oil):
    if oil == "brent":
        q = pd.read_csv(ROOT / "data/processed/01_brent_max.csv", parse_dates=["date"])
        return q[["date", "brent_return_pct"]].rename(
            columns={"brent_return_pct": "return_pct"}
        )
    q = pd.read_csv(
        ROOT / "data/processed/01_wti_price_return_audit.csv", parse_dates=["date"]
    )
    return q.loc[q.return_valid.eq(True), ["date", "wti_return_pct"]].rename(
        columns={"wti_return_pct": "return_pct"}
    )


def main():
    inventory = pd.read_csv(OUT / "source_inventory.csv")
    for row in inventory.itertuples():
        blob = (DATA / row.source_file).read_bytes()
        record(
            f"publisher file hash {row.source_file}",
            hashlib.sha256(blob).hexdigest() == row.sha256 and len(blob) == row.bytes,
        )
    daily = pd.read_excel(
        DATA / "OPECshocks_shared_Jun25.xlsx",
        sheet_name="daily",
        parse_dates=["AnnouncementDate"],
    )
    month = pd.read_excel(DATA / "OPECshocks_shared_Jun25.xlsx", sheet_name="monthly")
    events = pd.read_csv(
        DATA / "published_daily_events.csv", parse_dates=["event_date"]
    )
    record(
        "daily rows unique announcement dates",
        len(daily) == 163 and daily.AnnouncementDate.is_unique,
    )
    record(
        "monthly sheet has genuine zero months",
        int((month[["sp500_neg", "sp500_pos"]] == 0).all(axis=1).sum()) == 351,
    )
    record(
        "daily components exclusive and additive",
        np.allclose(daily.PC_Kaenzig, daily.sp500_neg + daily.sp500_pos, atol=1e-12)
        and (
            (daily.sp500_neg.ne(0).astype(int) + daily.sp500_pos.ne(0).astype(int)) == 1
        ).all(),
    )
    record(
        "daily source preserved",
        len(events) == len(daily)
        and np.array_equal(
            events.event_date.to_numpy(), daily.AnnouncementDate.to_numpy()
        )
        and np.allclose(events.supply_instrument, daily.sp500_neg),
    )
    panel = pd.read_csv(
        DATA / "matched_event_panel.csv",
        parse_dates=[
            "event_date",
            "mapped_market_date",
            "pre_20_source_last_date",
            "pre_event_state_source_date",
            "vix_source_date",
            "ovx_source_date",
        ],
    )
    forward = pd.read_csv(
        DATA / "forward_volatility.csv",
        parse_dates=[
            "event_date",
            "mapped_market_date",
            "outcome_first_date",
            "outcome_last_date",
        ],
    )
    record(
        "unique oil-event identifiers",
        not panel.duplicated(["oil", "event_date"]).any(),
    )
    record(
        "exact-date mapping has no silent shift",
        panel.loc[panel.mapped_market_date.notna(), "event_date"]
        .eq(panel.loc[panel.mapped_market_date.notna(), "mapped_market_date"])
        .all(),
    )
    record(
        "unmatched events lack primary outcomes",
        not forward.set_index(["oil", "event_date"])
        .index.isin(
            panel.loc[panel.mapped_market_date.isna()]
            .set_index(["oil", "event_date"])
            .index
        )
        .any(),
    )
    record(
        "control and state dates precede events",
        panel.pre_20_source_last_date.dropna()
        .lt(panel.loc[panel.pre_20_source_last_date.notna(), "event_date"])
        .all()
        and panel.pre_event_state_source_date.dropna()
        .lt(panel.loc[panel.pre_event_state_source_date.notna(), "event_date"])
        .all()
        and panel.loc[panel.vix_source_date.notna(), "vix_source_date"]
        .le(
            panel.loc[panel.vix_source_date.notna(), "event_date"]
            - pd.Timedelta(days=2)
        )
        .all()
        and panel.loc[panel.ovx_source_date.notna(), "ovx_source_date"]
        .le(
            panel.loc[panel.ovx_source_date.notna(), "event_date"]
            - pd.Timedelta(days=2)
        )
        .all(),
    )
    for oil in ("brent", "wti"):
        returns = (
            oil_returns(oil)
            .dropna(subset=["return_pct"])
            .sort_values("date")
            .reset_index(drop=True)
        )
        returns = returns.loc[returns.date.le("2026-10-26")].reset_index(drop=True)
        positions = {date: i for i, date in enumerate(returns.date)}
        q = panel.loc[panel.oil.eq(oil)]
        mapped = q.event_date.isin(returns.date)
        record(
            f"{oil} exact match coverage",
            (q.mapped_market_date.notna().to_numpy() == mapped.to_numpy()).all(),
            int(mapped.sum()),
        )
        main = q.loc[q.mapped_market_date.notna()]
        max_return_error = 0.0
        max_control_error = 0.0
        for row in main.itertuples():
            idx = positions[row.event_date]
            max_return_error = max(
                max_return_error,
                abs(returns.return_pct.iloc[idx] - row.event_return_pct),
            )
            before = returns.iloc[idx - 20 : idx]
            if len(before) == 20:
                max_control_error = max(
                    max_control_error,
                    abs(
                        np.sqrt(np.mean(before.return_pct.to_numpy(float) ** 2))
                        - row.pre_20_vol_pct
                    ),
                )
        record(
            f"{oil} event return and pre-event control reconstruction",
            max_return_error < 1e-8 and max_control_error < 1e-8,
            f"return={max_return_error:.3g}; control={max_control_error:.3g}",
        )
        f = forward.loc[forward.oil.eq(oil)]
        max_rv_error = 0.0
        max_log_error = 0.0
        timing = True
        for row in f.itertuples():
            idx = positions[row.event_date]
            window = returns.iloc[idx + 1 : idx + 1 + row.horizon]
            rv = float(np.mean(window.return_pct.to_numpy(float) ** 2))
            max_rv_error = max(max_rv_error, abs(rv - row.rv_pct2))
            max_log_error = max(max_log_error, abs(np.log(rv + 0.01) - row.log_rv))
            timing &= bool(
                window.date.iloc[0] == row.outcome_first_date
                and window.date.iloc[-1] == row.outcome_last_date
                and row.outcome_first_date > row.event_date
            )
        record(
            f"{oil} future RV/log RV and window timing",
            timing and max_rv_error < 1e-8 and max_log_error < 1e-8,
            f"rv={max_rv_error:.3g}; log={max_log_error:.3g}",
        )
    wti = pd.read_csv(
        ROOT / "data/processed/01_wti_price_return_audit.csv", parse_dates=["date"]
    ).set_index("date")
    record(
        "WTI April 2020 invalid/valid sequence",
        list(
            wti.loc[
                pd.to_datetime(["2020-04-20", "2020-04-21", "2020-04-22"]),
                "return_valid",
            ]
        )
        == [False, False, True],
    )
    state = pd.read_csv(
        ROOT / "data/stage12/filtered_regime_probabilities.csv", parse_dates=["date"]
    )
    state = state.loc[state.oil.eq("brent") & state.parameter_period.eq("validation")]
    probs = panel.loc[panel.prior_high_state_prob.notna()]
    state_lookup = state.set_index("date").filtered_high
    record(
        "M1 probability from prior filtered observation only",
        probs.event_date.ge("2016-01-01").all()
        and probs.pre_event_state_source_date.lt(probs.event_date).all()
        and np.max(
            abs(
                probs.prior_high_state_prob.to_numpy(float)
                - state_lookup.loc[probs.pre_event_state_source_date].to_numpy(float)
            )
        )
        < 1e-9,
    )
    fitpanel = forward.merge(panel, on=["oil", "event_date"], validate="many_to_one")
    estimates = pd.read_csv(OUT / "local_projection_estimates.csv")
    contrasts = pd.read_csv(OUT / "coefficient_contrasts.csv")
    reps = pd.read_csv(OUT / "bootstrap_replications.csv")
    for oil in ("brent", "wti"):
        for horizon in (1, 5, 10):
            q = (
                fitpanel.loc[fitpanel.oil.eq(oil) & fitpanel.horizon.eq(horizon)]
                .dropna(subset=["pre_20_vol_pct", "prior_vix"])
                .sort_values("event_date")
            )
            names = [
                "const",
                "pre_20_vol_pct",
                "prior_vix",
                "supply_instrument",
                "information_instrument",
            ]
            x = np.c_[np.ones(len(q)), q[names[1:]].to_numpy(float)]
            y = q.log_rv.to_numpy(float)
            beta = np.linalg.solve(x.T @ x, x.T @ y)
            resid = y - x @ beta
            inverse = np.linalg.inv(x.T @ x)
            leverage = np.sum((x @ inverse) * x, axis=1)
            meat = x.T @ ((resid / (1 - leverage))[:, None] ** 2 * x)
            se = np.sqrt(np.diag(inverse @ meat @ inverse))
            critical = t.ppf(0.975, len(q) - x.shape[1])
            e = estimates.loc[
                estimates.oil.eq(oil) & estimates.horizon.eq(horizon)
            ].set_index("term")
            ok = True
            for j, name in enumerate(names):
                row = e.loc[name]
                ok &= (
                    abs(beta[j] - row.estimate) < 1e-8
                    and abs(se[j] - row.se_hc3) < 1e-8
                    and abs(beta[j] - critical * se[j] - row.ci95_low) < 1e-8
                    and abs(beta[j] + critical * se[j] - row.ci95_high) < 1e-8
                )
            record(f"OLS HC3 coefficient and CI {oil} h{horizon}", ok)
            c = contrasts.loc[
                contrasts.oil.eq(oil)
                & contrasts.horizon.eq(horizon)
                & contrasts.contrast.eq("native_beta_supply_minus_information")
            ].iloc[0]
            v = np.zeros(5)
            v[3] = 1
            v[4] = -1
            cse = np.sqrt(v @ (inverse @ meat @ inverse) @ v)
            record(
                f"component contrast covariance {oil} h{horizon}",
                abs(v @ beta - c.estimate) < 1e-8
                and abs(cse - c.se_hc3) < 1e-8
                and abs(v @ beta - critical * cse - c.ci95_low) < 1e-8,
            )
            boot = reps.loc[reps.oil.eq(oil) & reps.horizon.eq(horizon)]
            blo, bhi = np.quantile(boot.supply_coefficient, [0.025, 0.975])
            record(
                f"saved bootstrap CI arithmetic {oil} h{horizon}",
                len(boot) == 1500
                and abs(blo - e.loc["supply_instrument", "bootstrap_ci95_low"]) < 1e-8
                and abs(bhi - e.loc["supply_instrument", "bootstrap_ci95_high"]) < 1e-8,
            )
            # Fresh seeded first draw cross-check, independent of the fit module.
            rng = np.random.default_rng(
                np.random.SeedSequence(
                    [130013, (0 if oil == "brent" else 1) * 100 + horizon]
                )
            )
            starts = rng.integers(0, len(q), size=(1500, math.ceil(len(q) / 3)))
            selected = ((starts[0, :, None] + np.arange(3)) % len(q)).ravel()[: len(q)]
            first = np.linalg.lstsq(x[selected], y[selected], rcond=None)[0]
            record(
                f"fresh seeded bootstrap draw {oil} h{horizon}",
                abs(first[3] - boot.supply_coefficient.iloc[0]) < 1e-8
                and abs(first[4] - boot.information_coefficient.iloc[0]) < 1e-8,
            )
    feasible = pd.read_csv(OUT / "sample_feasibility.csv")
    record(
        "regime interactions gated by sparse exact dates",
        not feasible.interaction_gate.any()
        and feasible.loc[feasible["sample"].eq("post2015_regime"), "n"].max() == 37,
    )
    record(
        "external-IV first stage algebraically tautological",
        np.max(
            abs(
                events.combined_surprise
                - events.supply_instrument
                - events.information_instrument
            )
        )
        < 1e-12,
    )
    result = pd.DataFrame(checks)
    result.to_csv(OUT / "verification_results.csv", index=False)
    print(result.status.value_counts().to_dict(), flush=True)
    if result.status.eq("FAIL").any():
        raise AssertionError(
            result.loc[result.status.eq("FAIL")].to_string(index=False)
        )


if __name__ == "__main__":
    main()
