"""Stage 22 designs and in-memory views of approved historical data."""

import hashlib
import json
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/stage22"
LOCAL = ROOT / "data/stage22"
BASELINE = "19e7fe358ceaba86a6a6f36de6426565ea462c7e"
MARKETS = ("Brent", "WTI", "XLE")
ASSETS = (*MARKETS, "XLE NAV")
HORIZONS = (1, 5, 20)
SEEDS = (22017, 22031, 22047, 22063, 22079)
LENGTHS = (5, 20, 60)
PARTS = ("training", "validation", "later")
FOLD_YEARS = (2013, 2014, 2015)
FLOOR = 1e-8
F0 = ("own1", "own5", "own20", "own60", "lag_return")
F1 = (*F0, "vix", "ovx", "gpr")
F3 = ("tci", "received", "cross_vol")
ECON = {
    "F2-production": "production",
    "F2-inventory": "inventory",
    "F2-spread": "spread",
}

sys.path.insert(0, str(ROOT / "code/stage21"))
from features import align, native, observations, source, views
from integrity import P, sha256
from prepare_panels import aligned_series, price_features, save as stage17_save, split
from fit_models import Layout, arrays, fit_point
from summarize import predict

SOURCES = (
    "data/raw/DCOILBRENTEU.csv",
    "data/raw/DCOILWTICO.csv",
    "data/stage17/processed/observations.csv",
    "data/stage17/processed/ml_targets.csv",
    "data/stage17/processed/ml_predictors.csv",
    "data/stage17/processed/wti_contracts.csv",
    "data/stage20/connectedness_windows.csv",
    "data/stage21/chronological_oil_features.csv",
    "data/stage21/application_paths.csv",
    "results/stage17/processed_checksums.csv",
    "results/stage20/verification.csv",
    "results/stage21/audit_ledger.csv",
    "results/stage21/application_verification.csv",
)


def save(frame, name, local=False):
    dest = (LOCAL if local else OUT) / f"{name}.csv"
    stage17_save(frame, dest)


def seed(*parts):
    return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:4], "little")


def read(name, local=False, **kwargs):
    return pd.read_csv(
        (LOCAL if local else OUT) / f"{name}.csv", low_memory=False, **kwargs
    )


def jwrite(name, value, local=False):
    path = (LOCAL if local else OUT) / f"{name}.json"
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


@lru_cache(maxsize=1)
def source_hashes():
    return {name: sha256(ROOT / name) for name in SOURCES}


def check_inputs():
    receipt = json.loads((LOCAL / "prework.json").read_bytes())
    assert receipt["commit"] == BASELINE
    available = (
        pd.read_csv(ROOT / "results/stage17/processed_checksums.csv")
        .set_index("dataset")
        .sha256
    )
    prior = json.loads((ROOT / "data/stage21/application_inputs.json").read_bytes())
    for name, digest in source_hashes().items():
        assert receipt["files"][name] == digest, name
        if name.startswith("data/stage17/processed/"):
            assert available.loc[Path(name).name] == digest, name
        if name in prior:
            assert prior[name] == digest, name
    checks = pd.read_csv(ROOT / "results/stage21/application_verification.csv")
    assert len(checks) == 8 and checks.status.eq("pass").all()
    ledger = pd.read_csv(ROOT / "results/stage21/audit_ledger.csv")
    unresolved = ledger.loc[
        ledger.group.eq("experiment") & ledger.status.eq("PARTIALLY VERIFIED")
    ]
    assert len(unresolved) == 10
    save(
        unresolved[["stage", "identifier", "experiment", "status", "evidence"]].assign(
            stage22_dependency="None of the unresolved analyses, vintage claims or simulation runs supply Stage 22 inputs",
            deferred_to="Stage 24",
        ),
        "prior_audit_followup",
    )
    save(
        pd.DataFrame(
            [
                dict(path=name, sha256=digest, baseline=BASELINE)
                for name, digest in source_hashes().items()
            ]
        ),
        "input_provenance",
    )


def preservation():
    hashes = json.loads((LOCAL / "prework.json").read_bytes())["files"]
    exempt = {".gitignore", "REPRODUCIBILITY.md", "requirements.txt"}
    for name in hashes.keys() - exempt:
        assert sha256(ROOT / name) == hashes[name], name
    changed = subprocess.check_output(
        ["git", "diff", "--name-only", BASELINE], cwd=ROOT, text=True
    ).splitlines()
    assert all(
        p.startswith(("code/stage22/", "results/stage22/")) or p in exempt
        for p in changed
    )
    return len(hashes.keys() - exempt)


@lru_cache(maxsize=None)
def native_quotes(asset):
    if asset.startswith("XLE"):
        return native(asset)
    prices = pd.read_csv(
        ROOT / f"data/raw/{'DCOILBRENTEU' if asset == 'Brent' else 'DCOILWTICO'}.csv",
        index_col="observation_date",
        parse_dates=["observation_date"],
    )
    quotes = price_features(prices.iloc[:, 0].dropna())
    quotes = quotes.loc["2000-01-01":"2026-10-26"]
    quotes.index = quotes.index.rename("date")
    quotes["available"] = source(asset.lower()).available_date.reindex(quotes.index)
    return quotes


def periods(dates):
    return (
        pd.Series(split(dates))
        .replace({"train": "training", "later_evaluation": "later"})
        .to_numpy()
    )


@lru_cache(maxsize=1)
def oil_features():
    return pd.read_csv(
        ROOT / "data/stage21/chronological_oil_features.csv",
        parse_dates=["date", "origin", "available", "parameter_fit_end"],
    )


@lru_cache(maxsize=1)
def windows():
    return pd.read_csv(
        ROOT / "data/stage20/connectedness_windows.csv",
        parse_dates=["date", "available", "window_start"],
        low_memory=False,
    )


def connection(asset, origin):
    ledgers = windows()
    full = ledgers.loc[ledgers.variant.eq("six") & ledgers.stable].copy()
    full = full.rename(columns={"date": "window_end", f"from_{asset}": "received"})
    fields = ["window_end", "tci"] + (["received"] if "received" in full else [])
    dated = align(origin, "available", full, fields, 10)
    dated.loc[(origin - dated.window_end).dt.days.gt(10), fields] = np.nan
    result = dated[fields + ["available"]].rename(
        columns={"available": "conn_available"}
    )
    if asset in ("Brent", "WTI"):
        external = ledgers.loc[
            ledgers.variant.eq("without_" + asset.lower()) & ledgers.stable
        ].rename(
            columns={
                "date": "external_date",
                "tci": "external",
                "available": "external_available",
            }
        )
        paired = align(
            origin, "external_available", external, ["external_date", "external"], 10
        )
        paired.loc[(origin - paired.external_date).dt.days.gt(10), "external"] = np.nan
        result = result.join(
            paired[["external", "external_date", "external_available"]]
        )
    return result


def news(anchors, variable, field="value", freshness=7):
    data = (
        observations()
        .loc[lambda t: t.variable.eq(variable)]
        .set_index("observation_date")
    )
    dated = aligned_series(pd.DatetimeIndex(anchors), variable, data, freshness)
    col = f"{variable}_{field}"
    return pd.DataFrame(
        {
            "value": dated[col].to_numpy(),
            "available": dated[f"{variable}_available_date"].to_numpy(),
            "reference": dated[f"{variable}_source_date"].to_numpy(),
        },
        index=anchors.index,
    )


def term_spread(anchors):
    futures = pd.read_csv(P / "wti_contracts.csv", parse_dates=["date"])
    futures["available"] = futures.date.map(source("wti_front").available_date)
    result = align(
        anchors, "available", futures, ["date", "term_spread_c2_minus_c1"], 7
    )
    expired = anchors.gt(pd.Timestamp("2024-04-05"))
    result.loc[expired, "term_spread_c2_minus_c1"] = np.nan
    return result


def add_common(frame, asset):
    for abbreviation, var, feature, fresh in (
        ("gpr", "gpr_original", "value", 7),
        ("production", "us_crude", "yoy_pct", 120),
        ("inventory", "us_crude_stocks_first_print", "change", 28),
    ):
        latest = news(frame.origin, var, feature, fresh)
        frame[abbreviation] = latest.value / (
            1000 if abbreviation == "inventory" else 1
        )
        frame[f"{abbreviation}_available"] = latest.available
        frame[f"{abbreviation}_ref"] = latest.reference
    spread = term_spread(frame.origin)
    frame["spread"] = spread.term_spread_c2_minus_c1
    frame["spread_available"] = spread.available
    oil = "WTI" if asset != "WTI" else "Brent"
    risk = pd.read_csv(
        P / "ml_predictors.csv",
        usecols=["date", f"{oil.lower()}_vol_20_pct", f"{oil.lower()}_available_date"],
        parse_dates=["date", f"{oil.lower()}_available_date"],
    )
    risk = risk.drop_duplicates(f"{oil.lower()}_available_date").rename(
        columns={
            f"{oil.lower()}_vol_20_pct": "cross_vol",
            f"{oil.lower()}_available_date": "cross_available",
        }
    )
    cross = align(frame.origin, "cross_available", risk, ["cross_vol"], 7)
    frame[["cross_vol", "cross_available"]] = cross[["cross_vol", "cross_available"]]
    return frame


def oil_view(asset):
    prices = native_quotes(asset)
    bar = prices.loc[prices.return_pct.notna() & prices.previous_date.notna()]
    frame = pd.DataFrame(
        dict(
            date=bar.index,
            origin=pd.to_datetime(bar.previous_date).to_numpy(),
            y=bar.return_pct.to_numpy(),
        )
    )
    frame["native_row"] = prices.index.get_indexer(frame.date)
    frame["split"] = periods(frame.date)
    variance = prices.return_pct**2
    for n in (1, 5, 20, 60):
        frame[f"own{n}"] = frame.origin.map(variance.rolling(n).mean())
    frame["ewma"] = frame.origin.map(
        variance.ewm(alpha=0.06, adjust=False, min_periods=20, ignore_na=False).mean()
    )
    targets = pd.read_csv(
        P / "ml_targets.csv",
        parse_dates=["date", *[f"target_end_{h}" for h in HORIZONS]],
    )
    target = targets.loc[targets.market.eq(asset.lower())].set_index("date")
    for h in HORIZONS:
        frame[f"target_{h}"] = frame.origin.map(target[f"mean_sq_next_{h}"])
        frame[f"end_{h}"] = frame.origin.map(target[f"target_end_{h}"])
    for field in ("vix", "ovx"):
        rr = (
            source(field)
            .reset_index()
            .rename(columns={"available_date": f"{field}_available"})
        )
        paired = align(frame.origin, f"{field}_available", rr, ["value"], 7)
        frame[field], frame[f"{field}_available"] = (
            paired.value,
            paired[f"{field}_available"],
        )
    series = oil_features().loc[lambda t: t.market.eq(asset)]
    paired = align(
        frame.origin,
        "available",
        series,
        ["origin", "date", "second_moment", "state_prior", "parameter_fit_end"],
        10,
    )
    for c in (
        "origin",
        "date",
        "second_moment",
        "state_prior",
        "parameter_fit_end",
        "available",
    ):
        frame[f"{asset}_{c}"] = paired[c]
    return frame.join(connection(asset, frame.origin))


@lru_cache(maxsize=None)
def base_view(asset):
    if asset.startswith("XLE"):
        full = windows()
        spill = full.loc[
            full.variant.eq("six") & full.stable,
            ["available", "date", "tci", "from_XLE"],
        ].rename(columns={"from_XLE": "received"})
        frame = views(asset, oil_features(), spill.assign(external=np.nan))
        frame = frame.drop(columns=["external"])
    else:
        frame = oil_view(asset)
    frame["lag_return"] = frame.origin.map(native_quotes(asset).return_pct)
    return add_common(frame, asset)


def segment(frame):
    return (
        (frame.native_row.diff().ne(1) | frame.origin.ne(frame.date.shift()))
        .cumsum()
        .astype(int)
    )


def chronological_garch(asset):
    base = base_view(asset)[["date", "origin", "native_row", "y", "split"]].copy()
    base["segment"] = segment(base)
    layout = Layout("GARCH", (), True)
    parts = []
    for year in range(2010, 2017):
        first = min(year, 2016)
        training = base.loc[base.date.dt.year.lt(first)]
        y, x, cuts, scale = arrays(training, ())
        fit = fit_point(layout, y, x, cuts, seed("garch-feature", asset, year), grid=4)
        assert fit["best"] is not None, (asset, year)
        target = base.loc[base.date.dt.year.le(year)] if year <= 2015 else base
        path, *_ = predict(layout, target, np.asarray(fit["best"]["theta"]), scale)
        holdout = path.loc[
            path.date.dt.year.eq(year) if year <= 2015 else path.date.dt.year.ge(2016),
            ["date", "origin", "second_moment"],
        ]
        parts.append(
            holdout.assign(parameter_fit_end=training.date.max(), fit_n=len(training))
        )
    output = pd.concat(parts, ignore_index=True)
    output["market"] = asset
    # This forecast conditions on the target market's previous own close.
    output["available"] = output.origin
    return output


@lru_cache(maxsize=None)
def panel(asset):
    frame = base_view(asset).copy()
    features = read(
        "chronological_garch",
        True,
        parse_dates=["date", "origin", "available", "parameter_fit_end"],
    )
    g = features.loc[features.market.eq(asset)].set_index("date").reindex(frame.date)
    frame["garch_feature"] = g.second_moment.to_numpy()
    frame["garch_feature_cutoff"] = g.parameter_fit_end.to_numpy()
    frame["garch_feature_available"] = g.available.to_numpy()
    return frame


def specs(asset):
    oil = "WTI" if asset.startswith("XLE") else asset
    f4 = (*F1, "garch_feature", f"{oil}_second_moment")
    paths = dict(F0=F0, F1=F1, F4=f4, F5=(*f4, f"{oil}_state_prior"))
    for key, name in ECON.items():
        paths[key] = (*F1, name)
    paths["F3"] = (*F1, *F3, *(("external",) if asset in ("Brent", "WTI") else ()))
    paths["F6-prod"] = (*paths["F5"], "production")
    paths["F6-tci"] = (*paths["F5"], "tci")
    if asset.startswith("XLE"):
        paths["F4-Brent"] = (*F1, "garch_feature", "Brent_second_moment")
        paths["F5-Brent"] = (*paths["F4-Brent"], "Brent_state_prior")
    return paths


def group_names(asset, profile):
    if profile == "history":
        return ("F0",)
    if profile == "extended":
        return (
            "F0",
            "F1",
            "F4",
            "F5",
            *(("F4-Brent", "F5-Brent") if asset.startswith("XLE") else ()),
        )
    if profile == "combined":
        return ("F5", "F6-prod", "F6-tci")
    if profile == "recent":
        return ("F4", "F5")
    return ("F1", profile)


def context(frame, asset, profile):
    active = group_names(asset, profile)
    columns = sorted(set(k for group in active for k in specs(asset)[group]))
    subset = frame.loc[frame[columns].notna().all(axis=1)].reset_index(drop=True).copy()
    subset["segment"] = segment(subset)
    subset["run_length"] = subset.groupby("segment").cumcount() + 1
    return subset


def folds(frame, h, start=FOLD_YEARS):
    for year in start:
        boundary = pd.Timestamp(f"{year}-01-01")
        through = pd.Timestamp(f"{year}-12-31")
        train = frame[f"end_{h}"].lt(boundary) & frame.split.eq("training")
        # Purge labels through the next fold boundary. Held-out labels also end inside their fold.
        holdout = frame.origin.ge(boundary) & frame[f"end_{h}"].le(through)
        yield year, train.to_numpy(), holdout.to_numpy()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    LOCAL.mkdir(parents=True, exist_ok=True)
    check_inputs()
    jwrite(
        "design",
        dict(
            baseline=BASELINE,
            markets=MARKETS,
            horizons=HORIZONS,
            seeds=SEEDS,
            sequence_lengths=LENGTHS,
            folds=FOLD_YEARS,
            floor=FLOOR,
            primary="Holm across validation XGBoost/RNN/LSTM versus matched t-GARCH and F5 versus F4 on each primary market and horizon",
            final="Through 2015, frozen; later period historically examined",
            multistep="Exact state-weighted moment recursion; freeze TVTP inputs at the forecast origin",
        ),
    )
    destination = LOCAL / "chronological_garch.csv"
    if not destination.exists():
        save(
            pd.concat([chronological_garch(a) for a in ASSETS], ignore_index=True),
            "chronological_garch",
            True,
        )
    print(
        "Approved Stage 22 sources and chronological GARCH features ready.", flush=True
    )


if __name__ == "__main__":
    main()
