"""Construct embargoed forward oil-stress labels from existing return ledgers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage11b"
OUT = ROOT / "results/11b"
OUT.mkdir(parents=True, exist_ok=True)
TRAIN_LABEL_END = pd.Timestamp("2019-12-19")
THRESHOLD_END = pd.Timestamp("2017-12-19")
HORIZON = 5


def load_oil(oil):
    if oil == "brent":
        d = pd.read_csv(
            ROOT / "data/processed/01_brent_max.csv",
            parse_dates=["date", "previous_observed_date"],
        )
        d = d.rename(columns={"brent_return_pct": "return_pct"})
    else:
        d = pd.read_csv(
            ROOT / "data/processed/01_wti_price_return_audit.csv",
            parse_dates=["date", "previous_observed_date"],
        )
        d = d.loc[d.return_valid.eq(True)].rename(
            columns={"wti_return_pct": "return_pct"}
        )
    d = d.loc[d.date.le("2026-10-26")].sort_values("date").reset_index(drop=True)
    assert d.date.is_unique and d.date.is_monotonic_increasing
    assert d.return_pct.notna().all() and np.isfinite(d.return_pct).all()
    return d


def one(oil):
    d = load_oil(oil)
    rows = []
    for i in range(len(d) - HORIZON + 1):
        first = d.iloc[i]
        if first.date < pd.Timestamp("2015-02-20"):
            continue
        target = d.iloc[i : i + HORIZON]
        prev = first.previous_observed_date
        cutoff = prev - pd.Timedelta(days=1)
        # A full calendar day separates the forecast cutoff and the first
        # target price's previous-observed reference date.
        assert cutoff < prev <= first.date
        rows.append(
            dict(
                oil=oil,
                forecast_date=first.date,
                forecast_cutoff_utc=cutoff.strftime("%Y-%m-%dT00:00:00Z"),
                target_window_start_utc=prev.strftime("%Y-%m-%dT00:00:00Z"),
                target_window_end_utc=(
                    target.date.iloc[-1] + pd.Timedelta(days=1)
                ).strftime("%Y-%m-%dT00:00:00Z"),
                previous_observed_price_date=prev,
                target_first_return_date=first.date,
                target_last_return_date=target.date.iloc[-1],
                future_mean_squared_return_pct2=float(
                    np.mean(np.square(target.return_pct))
                ),
                first_abs_return_pct=abs(float(first.return_pct)),
                first_return_pct=float(first.return_pct),
            )
        )
    out = pd.DataFrame(rows)
    threshold_basis = out.loc[out.target_last_return_date.le(THRESHOLD_END)]
    assert len(threshold_basis) > 500
    threshold = float(threshold_basis.future_mean_squared_return_pct2.quantile(0.90))
    abs_threshold = float(threshold_basis.first_abs_return_pct.quantile(0.95))
    out["stress_threshold_pct2"] = threshold
    out["large_abs_threshold_pct"] = abs_threshold
    out["stress_5obs"] = out.future_mean_squared_return_pct2.gt(threshold).astype(int)
    out["large_next_return"] = out.first_abs_return_pct.gt(abs_threshold).astype(int)
    out["split"] = np.select(
        [
            out.target_last_return_date.le(TRAIN_LABEL_END),
            out.forecast_date.ge("2020-01-01")
            & out.target_last_return_date.le("2022-12-31"),
            out.forecast_date.ge("2023-01-01"),
        ],
        ["train", "validation", "later"],
        default="embargo",
    )
    assert (
        pd.to_datetime(out.forecast_cutoff_utc, utc=True)
        < pd.to_datetime(out.target_window_start_utc, utc=True)
    ).all()
    assert out.forecast_date.is_unique
    out.to_csv(DATA / f"{oil}_stress_targets.csv", index=False, float_format="%.12g")
    return dict(
        oil=oil,
        threshold_basis_n=len(threshold_basis),
        threshold_basis_last_date=str(
            threshold_basis.target_last_return_date.max().date()
        ),
        stress_threshold_pct2=threshold,
        large_abs_threshold_pct=abs_threshold,
        split_counts={k: int(v) for k, v in out.split.value_counts().items()},
    )


def main():
    values = [one(oil) for oil in ("brent", "wti")]
    (OUT / "target_thresholds.json").write_text(
        json.dumps(values, indent=2), encoding="utf-8"
    )
    print(values)


if __name__ == "__main__":
    main()
