"""Bounded Stage 11B delay, feature-definition, start-date and placebo checks."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from evaluate import losses
from train_forecast import BASE, GENERAL, MARKET, SPECS, build_panel, forecast

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/11b"
DATA = ROOT / "data/stage11b"


def selected(oil):
    cv = pd.read_csv(OUT / "hyperparameter_selection.csv")
    return {
        name: float(
            cv.loc[cv.oil.eq(oil) & cv.model.eq(name) & cv.fold_year.eq("combined")]
            .sort_values(["brier", "C"])
            .C.iloc[0]
        )
        for name in SPECS
    }


def scores(frame, case):
    out = []
    for (oil, split, model), block in frame.groupby(["oil", "split", "model"]):
        y = block.stress_5obs.to_numpy(int)
        p = block.probability.to_numpy(float)
        b, l = losses(y, p)
        out.append(
            dict(
                case=case,
                oil=oil,
                split=split,
                model=model,
                n=len(y),
                events=int(y.sum()),
                brier=float(b.mean()),
                log_loss=float(l.mean()),
            )
        )
    return out


def main():
    rows, placebo, all_predictions = [], [], []
    original = pd.read_csv(OUT / "model_predictions.csv", parse_dates=["forecast_date"])
    for oil in ("brent", "wti"):
        C = selected(oil)
        # One additional full calendar day beyond the primary news-availability proxy.
        delayed = build_panel(oil, news_extra_delay=1)
        fit, _ = forecast(
            delayed.loc[delayed.eligible].copy(), oil, C, "news_delay_plus_one"
        )
        rows += scores(fit, "news_delay_plus_one")
        all_predictions.append(fit)

        panel = pd.read_csv(
            DATA / f"{oil}_model_panel.csv",
            parse_dates=[
                "forecast_date",
                "forecast_cutoff_utc",
                "target_window_end_utc",
                "latest_news_timestamp_used_utc",
                "news_available_assumed_utc",
            ],
        )
        panel = panel.loc[panel.eligible].copy().sort_values("forecast_date")
        # Same dates, training only from 2016; fixed primary threshold and C choices.
        shorter = panel.loc[panel.forecast_date.ge("2016-01-01")].copy()
        short_pred, _ = forecast(shorter, oil, C, "training_start_2016")
        rows += scores(short_pred, "training_start_2016")
        all_predictions.append(short_pred)

        # Counts and normalized rate/surprise have the same B0/B1 and dates.
        variants = {
            "news_counts": {
                "B1": BASE + MARKET,
                "N1_count": BASE
                + MARKET
                + (
                    "conflict_count_sampled",
                    "threat_count_sampled",
                    "general_conflict_tone",
                ),
                "N2_count": BASE + MARKET + ("oil_supply_candidate_count_sampled",),
            },
            "news_normalized_surprise": {
                "B1": BASE + MARKET,
                "N1_rate": BASE
                + MARKET
                + (
                    "conflict_per_1000_sampled_events",
                    "conflict_surprise",
                    "general_conflict_tone",
                ),
                "N2_surprise": BASE + MARKET + ("oil_supply_candidate_surprise",),
            },
        }
        for case, specs in variants.items():
            cs = {"B1": C["B1"]}
            cs.update(
                {
                    name: C["N1"] if name.startswith("N1") else C["N2"]
                    for name in specs
                    if name != "B1"
                }
            )
            pred, _ = forecast(panel, oil, cs, case, specs)
            rows += scores(pred, case)
            all_predictions.append(pred)

        # Temporal placebo: use the same news features from 250 retained
        # observations earlier. This is past-only but intentionally misaligned.
        shifted = panel.copy()
        for col in GENERAL:
            shifted[col] = panel[col].shift(250)
        for col in (
            "news_day",
            "latest_news_timestamp_used_utc",
            "news_available_assumed_utc",
        ):
            shifted[col] = panel[col].shift(250)
        shifted = shifted.iloc[250:].copy()
        assert (
            pd.to_datetime(shifted.latest_news_timestamp_used_utc, utc=True)
            < pd.to_datetime(shifted.forecast_cutoff_utc, utc=True)
        ).all()
        specs = {"B1": BASE + MARKET, "N1_placebo": BASE + MARKET + GENERAL}
        pred, _ = forecast(
            shifted,
            oil,
            {"B1": C["B1"], "N1_placebo": C["N1"]},
            "news_lag_250_placebo",
            specs,
        )
        placebo += scores(pred, "news_lag_250_placebo")
        all_predictions.append(pred)

        # Preset calendar episodes from unchanged primary predictions.
        base = original.loc[original.oil.eq(oil)].copy()
        for event, mask in (
            ("2020", base.forecast_date.dt.year.eq(2020)),
            ("2022", base.forecast_date.dt.year.eq(2022)),
            ("other_years", ~base.forecast_date.dt.year.isin((2020, 2022))),
        ):
            rows += scores(base.loc[mask], event)
    pd.DataFrame(rows).to_csv(
        OUT / "robustness_results.csv", index=False, float_format="%.12g"
    )
    pd.DataFrame(placebo).to_csv(
        OUT / "placebo_results.csv", index=False, float_format="%.12g"
    )
    pd.concat(all_predictions, ignore_index=True).to_csv(
        OUT / "robustness_predictions.csv", index=False, float_format="%.12g"
    )
    print("Saved", len(rows), "robustness rows and", len(placebo), "placebo rows")


if __name__ == "__main__":
    main()
