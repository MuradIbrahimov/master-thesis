"""Replay Stage 12 and compute rolling Stage 18 connectedness on matched intervals."""

import sys

import numpy as np
import pandas as pd

from analyze import (
    FOUR,
    MARKETS,
    ROOT,
    LOCAL,
    PERIODS,
    market_inputs,
    match,
    write,
)

sys.path.insert(0, str(ROOT / "code/stage12"))
from connectedness import gfevd, summarize, run_variant


def estimate(sample, window, proxy):
    y = sample.to_numpy(float)
    y = np.abs(y) if proxy == "absolute" else y**2
    matrices = []
    diagnostics = []
    for end in range(window - 1, len(y)):
        lo = end - window + 1
        day = sample.index[end]
        row = dict(
            date=day,
            window_start=sample.index[lo],
            window=window,
            horizon=10,
            proxy=proxy,
            n_markets=y.shape[1],
            residual_df=window - y.shape[1] - 2,
            minimum_equation_observations_per_coefficient=(window - 1)
            / (y.shape[1] + 1),
        )
        try:
            theta, rho, condition, positive = gfevd(y[lo : end + 1])
        except ValueError as exc:
            diagnostics.append(dict(**row, stable=False, detail=str(exc)))
            continue
        total, received, sent, net, _ = summarize(theta)
        row.update(
            stable=True,
            tci=total,
            spectral_radius=rho,
            condition=condition,
            min_cov_eigenvalue=positive,
            max_row_error=np.abs(theta.sum(axis=1) - 1).max(),
        )
        for i, asset in enumerate(sample):
            row[f"from_{asset}"] = received[i]
            row[f"to_{asset}"] = sent[i]
            row[f"net_{asset}"] = net[i]
        diagnostics.append(row)
        matrices.append((day, theta))
    times = pd.DataFrame(diagnostics)
    dates = pd.DatetimeIndex([date for date, _ in matrices])
    values = np.stack([theta for _, theta in matrices])
    return times, dates, values


def masks(dates, paths):
    for period, (first, last) in PERIODS.items():
        subset = (dates >= first) & (dates <= last)
        yield (
            dict(period=period, regime_model="none", threshold=np.nan, state="all"),
            subset,
        )
        for model in ("M5-t", "MG5-T"):
            probs = (
                paths.loc[paths.benchmark.eq("Brent") & paths.model.eq(model)]
                .set_index("date")
                .filtered_high
            )
            pr = probs.reindex(dates)
            for threshold in (0.5, 0.8):
                low = pr.lt(0.5) if threshold == 0.5 else pr.le(1 - threshold)
                high = pr.ge(threshold)
                for state, group in (("low", low), ("high", high)):
                    yield (
                        dict(
                            period=period,
                            regime_model=model,
                            threshold=threshold,
                            state=state,
                        ),
                        subset & group.to_numpy(),
                    )


def stage12_replay():
    frame = pd.read_csv(
        ROOT / "data/stage12/common_market_returns.csv", parse_dates=["date"]
    )
    actual, _, failures = run_variant(frame, 252, 10, "absolute")
    archive = pd.read_csv(
        ROOT / "results/12_connectedness/rolling_connectedness.csv",
        parse_dates=["date"],
    )
    columns = ["tci", "brent_net", "wti_net", "gas_net", "xle_net", "oil_to_xle"]
    error = np.max(np.abs(actual[columns].to_numpy() - archive[columns].to_numpy()))
    valid = actual.date.equals(archive.date) and failures.empty and error < 1e-7
    if not valid:
        raise ValueError(f"Stage 12 reproduction failed. Max difference {error:.3g}")
    write(
        pd.DataFrame(
            [
                dict(
                    n_returns=len(frame),
                    n_windows=len(actual),
                    failed=len(failures),
                    max_archive_difference=error,
                    mean_tci=actual.tci.mean(),
                )
            ]
        ),
        "stage12_reproduction",
    )
    return (
        actual[
            [
                "date",
                "window_start",
                "window_n",
                "horizon",
                "proxy",
                "tci",
                "spectral_radius",
                "max_row_sum_error",
            ]
        ]
        .rename(columns={"window_n": "window", "max_row_sum_error": "max_row_error"})
        .assign(stable=True, universe="Stage 12 replay")
    )


def main():
    returns, start, *_ = market_inputs()
    paths = pd.read_csv(LOCAL / "regime_paths.csv", parse_dates=["date"])
    six = match(returns, start, MARKETS)
    four = match(returns, start, FOUR)
    universes = {"four": four, "six": six, "four on six dates": six[list(FOUR)]}
    series = [stage12_replay()]
    matrix_rows, summary = [], []
    for name, sample in universes.items():
        settings = (
            ((252, "absolute"),)
            if name == "four on six dates"
            else (
                (252, "absolute"),
                (126, "absolute"),
                (500, "absolute"),
                (252, "squared"),
            )
        )
        for window, proxy in settings:
            times, dates, matrices = estimate(sample, window, proxy)
            series.append(times.assign(universe=name))
            for info, selected in masks(dates, paths):
                if not selected.any():
                    continue
                theta = matrices[selected].mean(axis=0)
                tci, received, sent, net, _ = summarize(theta)
                label = dict(
                    **info,
                    universe=name,
                    proxy=proxy,
                    window=window,
                    horizon=10,
                    matched_returns=len(sample),
                    n_windows=int(selected.sum()),
                    first_window_end=dates[selected].min(),
                    last_window_end=dates[selected].max(),
                )
                for i, asset in enumerate(sample):
                    summary.append(
                        dict(
                            **label,
                            market=asset,
                            total_spillover_pct=tci,
                            received=received[i],
                            transmitted=sent[i],
                            net=net[i],
                        )
                    )
                    for j, shock in enumerate(sample):
                        matrix_rows.append(
                            dict(
                                **label,
                                receiver=asset,
                                shock=shock,
                                contribution_pct=100 * theta[i, j],
                            )
                        )
            print(
                f"{name}, {proxy}, {window}: {times.stable.sum()}/{len(times)} stable",
                flush=True,
            )
    write(pd.concat(series, ignore_index=True), "spillover_timeseries")
    write(pd.DataFrame(matrix_rows), "spillover_matrices")
    write(pd.DataFrame(summary), "spillover_directional")


if __name__ == "__main__":
    main()
