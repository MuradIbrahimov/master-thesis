"""Reproduce the connectedness inputs and align them to native oil forecast origins."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/stage20"
LOCAL = ROOT / "data/stage20"
BASELINE = "a902241f3db000fcb5c318eee0005b9b3d4e9513"
OILS = ("Brent", "WTI")
SEED = 200126
FRESH = 10
WINDOW = 252
HORIZON = 10
FIELDS = dict(zip(
    ("Brent", "WTI", "Henry Hub", "Heating oil", "XLE", "SPY"),
    ("brent", "wti", "henry_hub", "heating_oil_spot", "xle_adjusted_close", "spy_nav_total"),
))

sys.path[:0] = [str(ROOT / "code/stage19"), str(ROOT / "code/stage18")]
from analyze import FOUR, MARKETS, market_inputs, match
from spillovers import estimate
from design import END, PARTS, histories, save_json


def save(frame, name, local=False):
    dest = (LOCAL if local else OUT) / f"{name}.csv"
    temp = dest.with_suffix(".tmp")
    frame.to_csv(temp, index=False, date_format="%Y-%m-%d", float_format="%.16g", lineterminator="\n")
    temp.replace(dest)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8").strip()


def snapshot():
    receipt = LOCAL / "prework.json"
    if receipt.exists():
        return
    head = git("rev-parse", "HEAD")
    if head != BASELINE or git("branch", "--show-current") != "publication-cleanup":
        raise ValueError(f"Unexpected Stage 20 baseline {head}")
    prior = json.loads((ROOT / "data/stage19/prework.json").read_bytes())["files"]
    names = set(prior) | set(git("ls-files", "-co", "--exclude-standard").splitlines())
    for folder in ("data/stage17", "data/stage18", "data/stage19", "data/stage12"):
        names.update(
            p.relative_to(ROOT).as_posix()
            for p in (ROOT / folder).rglob("*")
            if p.is_file()
        )
    hashes = {}
    for name in sorted(names):
        if name in {".gitignore", "REPRODUCIBILITY.md"} or name.startswith(("code/stage20/", "results/stage20/")):
            continue
        path = ROOT / name
        if path.is_file():
            with path.open("rb") as stream:
                hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    save_json(receipt, {"commit": head, "files": hashes})
    print(f"Recorded {len(hashes):,} pre-existing files at {head}", flush=True)


def variants(returns, starts):
    six = match(returns, starts, MARKETS)
    four = match(returns, starts, FOUR)
    return {
        "six": (six, WINDOW, "absolute"),
        "four": (four, WINDOW, "absolute"),
        "four_matched": (six[list(FOUR)], WINDOW, "absolute"),
        **{
            f"without_{oil.lower()}": (six.drop(columns=oil), WINDOW, "absolute")
            for oil in OILS
        },
        "squared": (six, WINDOW, "squared"),
        "short126": (six, 126, "absolute"),
        "long500": (six, 500, "absolute"),
    }


def quote_availability(native):
    keep = native.loc[native.variable.isin(FIELDS.values())]
    return keep.pivot(index="observation_date", columns="variable", values="available_date").rename(
        columns={column: asset for asset, column in FIELDS.items()}
    )


def window_availability(sample, starts, availability, window):
    assets = list(sample)
    dates = availability[assets].reindex(sample.index)
    earlier = pd.DataFrame(
        {a: availability[a].reindex(starts.loc[sample.index, a]).to_numpy() for a in assets},
        index=sample.index,
    )
    at = pd.concat([dates, earlier], axis=1)
    if at.isna().any().any():
        missing = at.index[at.isna().any(axis=1)]
        raise ValueError(f"Missing availability for {len(missing)} common return intervals")
    last = at.max(axis=1)
    ordinal = (last - pd.Timestamp("1970-01-01")).dt.days
    return pd.to_datetime(ordinal.rolling(window).max(), unit="D")


def generate(returns, starts, native):
    availability = quote_availability(native)
    archived = pd.read_csv(ROOT / "results/stage18/spillover_timeseries.csv", parse_dates=["date"])
    stages = {"six": "six", "four": "four", "four_matched": "four on six dates", "squared": "six", "short126": "six", "long500": "six"}
    series, checks = [], []
    for label, (sample, window, proxy) in variants(returns, starts).items():
        times, dates, matrix = estimate(sample, window, proxy)
        times["variant"] = label
        times["window_start_origin"] = times.window_start.map(starts[sample.columns[0]])
        times["available"] = times.date.map(window_availability(sample, starts, availability, window))
        if label in stages:
            ref = archived.loc[archived.universe.eq(stages[label]) & archived.window.eq(window) & archived.proxy.eq(proxy)].reset_index(drop=True)
            valid = times.stable
            keys = ["tci", "spectral_radius", *[f"{tag}_{oil}" for oil in OILS for tag in ("from", "to", "net")]]
            error = np.abs(times.loc[valid, keys].to_numpy() - ref.loc[ref.stable, keys].to_numpy()).max()
            if error > 1e-8 or not times.date.equals(ref.date) or not valid.equals(ref.stable):
                raise ValueError(f"Stage 18 rolling replay mismatch for {label} ({error})")
            times.loc[valid, keys] = ref.loc[valid, keys]
            checks.append(dict(variant=label, windows=len(times), stable=int(valid.sum()), replay_max_error=error))
        else:
            checks.append(dict(variant=label, windows=len(times), stable=len(dates), replay_max_error=np.nan))
        if label == "six":
            assets = list(sample)
            for oil in OILS:
                row = assets.index(oil)
                equity, = [assets.index("XLE")]
                energy = [assets.index(a) for a in (*OILS, "Henry Hub", "Heating oil") if a != oil]
                times[f"xle_{oil}"] = times.date.map(pd.Series(100 / len(assets) * matrix[:, row, equity], index=dates))
                times[f"commodities_{oil}"] = times.date.map(pd.Series(100 / len(assets) * matrix[:, row, energy].sum(axis=1), index=dates))
            np.savez_compressed(LOCAL / "six_fevd.npz", theta=matrix, dates=dates.to_numpy(), markets=np.asarray(assets))
        series.append(times)
    return pd.concat(series, ignore_index=True), pd.DataFrame(checks)


def align(origins, windows, delay=0):
    """Use only information available on a date strictly before the origin."""
    eligible = windows.loc[windows.stable].sort_values(["available", "date"]).copy()
    eligible["eligible_on"] = (eligible.available + pd.to_timedelta(delay, unit="D")).astype(origins.dtype)
    latest = pd.merge_asof(
        pd.DataFrame({"origin": origins}), eligible, left_on="origin", right_on="eligible_on",
        allow_exact_matches=False,
    )
    latest["age_days"] = (latest.origin - latest.date).dt.days
    keep = latest.age_days.le(FRESH)
    return latest, keep


def base_panels(rolling):
    native = histories()
    panels = []
    names = (
        ("six", "s", 0), ("six", "lag", 1), ("four", "four", 0),
        ("four_matched", "four_matched", 0), ("squared", "squared", 0),
        ("short126", "short126", 0), ("long500", "long500", 0),
    )
    for oil, full in native.items():
        frame = full[["date", "origin", "native_row", "split", "y", "vix", "ovx", "gpr", "production", "inventory_first", "vix_ref", "vix_avail", "ovx_ref", "ovx_avail", "gpr_ref", "gpr_avail", "production_ref", "production_avail"]].copy()
        trailing = frame[["date", "y"]].copy()
        trailing["own"] = trailing.y.pow(2).rolling(22).mean().pow(0.5)
        matched = pd.merge_asof(frame[["origin"]], trailing, left_on="origin", right_on="date", allow_exact_matches=False)
        frame["own"] = matched.own
        frame["own_end"] = matched.date
        for variant, name, delay in (*names, (f"without_{oil.lower()}", "external", 0)):
            matched, keep = align(frame.origin, rolling.loc[rolling.variant.eq(variant)], delay)
            by_metric = {name: "tci"}
            if name == "s":
                by_metric.update(
                    received=f"from_{oil}", transmitted=f"to_{oil}", net=f"net_{oil}",
                    received_xle=f"xle_{oil}", received_commodities=f"commodities_{oil}",
                )
            frame = frame.assign(**{tag: matched[field].where(keep) for tag, field in by_metric.items()})
            frame = frame.assign(**{
                f"{name}_{field}": matched[field].where(keep)
                for field in ("date", "window_start", "window_start_origin", "available", "eligible_on", "age_days", "spectral_radius", "max_row_error")
            })
        panels.append(frame.loc[frame.date.le(END)].assign(market=oil))
    return pd.concat(panels, ignore_index=True)


def preliminary(panel):
    legacy = pd.read_csv(ROOT / "data/stage18/regime_paths.csv", parse_dates=["date"])
    rows = []
    for oil, frame in panel.groupby("market"):
        frame = frame.set_index("date").copy()
        old = legacy.loc[legacy.benchmark.eq(oil) & legacy.model.eq("M5-t")].set_index("date")
        for target in ("predicted_high", "filtered_high"):
            frame[target] = old[target]
        for h in (1, 5, 10):
            future = frame.y.shift(1 - h).where(frame.split.eq(frame.split.shift(1 - h)))
            frame[f"abs_{h}"] = future.abs()
            frame[f"sq_{h}"] = future.pow(2)
        for split, group in frame.groupby("split"):
            for factor in ("s", "received", "four_matched", "external"):
                for target in ("vix", "ovx", "gpr", "own", "predicted_high", "filtered_high", *[f"{key}_{h}" for h in (1, 5, 10) for key in ("abs", "sq")]):
                    pair = group[[factor, target]].dropna().to_numpy(float)
                    if len(pair) < 3 or np.any(pair.std(axis=0) == 0):
                        continue
                    rows.append(dict(market=oil, split=split, predictor=factor, target=target, n=len(pair),
                                     pearson=np.corrcoef(pair.T)[0, 1],
                                     spearman=np.corrcoef(rankdata(pair, axis=0).T)[0, 1]))
    return pd.DataFrame(rows)


def main():
    LOCAL.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    snapshot()
    save_json(OUT / "design.json", {
        "baseline": BASELINE,
        "primary_tests": [[oil, kind, "T", "ovx", "VO", "VOS"] for oil in OILS for kind in ("MS", "MG")],
        "lr_simulation": "conditional on observed predictor paths; not joint-system calibrated",
        "pilot": 49, "primary_valid_target": 199,
        "extension": "999 if Wilson Monte Carlo interval includes provisional Holm step and estimate is within 0.012",
        "maximum_failed_effect_refit_attempts": 80,
        "forecast_bootstrap_draws": 4000, "block_lengths": [5, 10, 20, 60, 126, 252],
        "availability": "maximum Stage 17 availability date of both quotes of every included return, strictly before origin",
        "freshness_calendar_days_since_window_end": FRESH,
        "leave_target_out": "re-estimated five-market VAR on six-market interval calendar",
        "own_volatility": "22 native returns RMS through a quote end strictly earlier than origin",
        "sample_splits": list(PARTS), "seed": SEED,
    })
    returns, starts, _, _, native = market_inputs()
    rolling, checks = generate(returns, starts, native)
    save(rolling, "connectedness_windows", True)
    save(checks, "window_reproduction")
    panel = base_panels(rolling)
    save(panel, "connectedness_predictors", True)
    save(preliminary(panel), "predictor_correlations")
    print(checks.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
