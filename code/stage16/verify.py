"""Audit the saved Stage 16 inputs, forecasts and inference independently."""

import hashlib
import importlib.metadata
import json
import math
import platform

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import binomtest

from bootstrap import BASE_SEED, CAP, PILOT_N, STARTS, TARGET
from boundary_sensitivity import LOOSER_CAP
from estimate import (
    BASE_STARTS,
    BOUND_TOL,
    KKT_TOL,
    MARKETS,
    OPTIONS,
    OUT,
    PREDICTORS,
    ROOT,
    SEED,
    WINDOWS,
    existing,
    fit,
    sample,
)
from model import EPS, PERSISTENCE_CAP, TERMS, limits, simulate
from recovery import SEED as RECOVERY_SEED
from validate import fixture, reference, report, write

COUNTS = {"Brent": (3699, 999, 1712), "WTI": (3633, 1000, 1703)}
EVENTS = {
    "original": None,
    "exclude_apr20_22": ("2020-04-20", "2020-04-22"),
    "exclude_mar_may": ("2020-03-01", "2020-05-31"),
    "exclude_2020": ("2020-01-01", "2020-12-31"),
}
METRICS = {
    "qlike": "qlike",
    "mse": "squared_error",
    "mae": "absolute_error",
    "log_score": "negative_log_score",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def execute():
    checks = []

    def check(label, condition):
        report(checks, label, int(not condition), 0)

    def numeric(label, observed, tolerance=1e-8):
        report(checks, label, float(observed), tolerance)

    data_sources = [
        ROOT / "notebooks/01_data_preparation.ipynb",
        ROOT / "data/raw/data_gpr_daily_recent.xls",
        ROOT / "data/raw/VIXCLS.csv",
    ]
    for raw, processed, _, __ in MARKETS.values():
        data_sources.extend(
            [ROOT / "data/raw" / f"{raw}.csv", ROOT / "data/processed" / processed]
        )
    stage15 = ROOT / "results/stage15"
    tables = ROOT / "results/tables"
    data_sources += [
        stage15 / n
        for n in (
            "conditional_predictive_paths.csv",
            "conditional_diagnostics.csv",
            "garch_control_fit.csv",
            "forecast_sensitivity.csv",
            "transition_effect_stability.csv",
            "monte_carlo_estimation_summary.csv",
            "run_metadata.json",
        )
    ]
    data_sources += [
        tables / n
        for n in (
            "05_forecasts.csv",
            "05_fitted_parameters.csv",
            "05_performance.csv",
            "05_paired_block_bootstrap.csv",
            "06_wti_forecasts.csv",
            "06_brent_wti_model_comparison.csv",
        )
    ]
    data_sources += [
        ROOT / n
        for n in (
            "results/14_simulation/bias_rmse_400.csv",
            "results/14_simulation/coverage_400.csv",
            "results/14c_heavy_tail/simulation_estimator_comparison.csv",
            "results/14c_heavy_tail/gaussian_vs_student_t.csv",
        )
    ]
    original = json.loads((stage15 / "run_metadata.json").read_text())["source_sha256"]
    for source in data_sources:
        relative = source.relative_to(ROOT).as_posix()
        if relative in original:
            check(
                f"SHA-256 agrees with Stage 15 {relative}",
                sha(source) == original[relative],
            )
    gpr_raw = pd.read_excel(
        ROOT / "data/raw/data_gpr_daily_recent.xls", sheet_name="Sheet1", engine="xlrd"
    )
    gpr_day = pd.to_datetime(gpr_raw.DAY.astype(str), format="%Y%m%d")
    gpr = pd.Series(gpr_raw.GPRD.to_numpy(), index=gpr_day)
    vix_raw = pd.read_csv(
        ROOT / "data/raw/VIXCLS.csv", parse_dates=["observation_date"]
    ).dropna()
    vix = vix_raw.set_index("observation_date").VIXCLS.sort_index()
    check(
        "GPR workbook date fields match and are unique",
        gpr_day.equals(pd.to_datetime(gpr_raw.date)) and gpr.index.is_unique,
    )
    path = pd.read_csv(
        OUT / "forecast_paths.csv",
        parse_dates=[
            "date",
            "return_information_through",
            "vix_reference_date",
            "gpr_reference_date",
        ],
    )
    bench = pd.read_csv(OUT / "benchmark_forecast_paths.csv", parse_dates=["date"])
    fits = pd.read_csv(OUT / "model_fits.csv")
    check(
        "All 36 planned empirical model fits are accounted for",
        len(fits) == 36 and not fits.duplicated(["market", "window", "model"]).any(),
    )
    score = pd.read_csv(OUT / "forecast_and_residual_diagnostics.csv")
    trims = pd.read_csv(OUT / "test_sensitivity.csv")
    effects = pd.read_csv(OUT / "transition_effects.csv")
    recovery = pd.read_csv(OUT / "known_parameter_recovery.csv")
    reported_scales = pd.read_csv(OUT / "training_scaling.csv")
    check(
        "All six recovery exercises have valid fits and independently verified simulated paths",
        len(recovery) == 6
        and recovery.status.eq("valid_density_fit").all()
        and recovery.true_path_error.lt(2e-9).all(),
    )
    x_fixed = np.ones((6000, 1))
    known = fixture(False)
    sample_fixed, states_fixed = simulate(x_fixed, known, False, RECOVERY_SEED)
    repeated, repeated_states = simulate(x_fixed, known, False, RECOVERY_SEED)
    check(
        "Fixed seed reproduces the simulated observations and hidden states exactly",
        np.array_equal(sample_fixed, repeated)
        and np.array_equal(states_fixed, repeated_states),
    )
    replay_fit = fit(
        sample_fixed,
        x_fixed,
        "MG0",
        False,
        RECOVERY_SEED + 3,
        [("true_start", known)],
        n_starts=4,
    )
    numeric(
        "Fixed-seed recovery optimizer replays the recorded optimum",
        abs(
            replay_fit["best"]["llf"]
            - recovery.query('family == "G" and replicate == 0').fit_training_ll.iloc[0]
        ),
        2e-7,
    )
    for name in ("standard", "tvtp"):
        gate = pd.read_csv(OUT / f"validation_{name}.csv")
        check(f"{name} numerical gate fully passed", gate.status.eq("PASS").all())
    for market, (series, _, _, _) in MARKETS.items():
        data, primary, _ = sample(market, "primary")
        check(
            f"{market} sample counts and dates",
            tuple(data.split.value_counts().reindex(["train", "validation", "test"]))
            == COUNTS[market]
            and data.date.is_unique
            and data.date.is_monotonic_increasing
            and data.date.max() == pd.Timestamp("2026-10-26")
            and data.loc[data.split.eq("train"), "date"]
            .dt.year.between(2000, 2015)
            .all()
            and data.loc[data.split.eq("validation"), "date"]
            .dt.year.between(2016, 2019)
            .all(),
        )
        raw = (
            pd.read_csv(
                ROOT / "data/raw" / f"{series}.csv", parse_dates=["observation_date"]
            )
            .set_index("observation_date")[series]
            .dropna()
        )
        current, previous = raw.loc[data.date], raw.loc[data.date].index
        prev_idx = raw.index.get_indexer(previous) - 1
        prev_price = raw.iloc[prev_idx]
        ycol = f"{market.lower()}_return_pct"
        check(
            f"{market} all original returns use consecutive raw observed positive endpoints",
            current.gt(0).all()
            and prev_price.gt(0).all()
            and np.array_equal(prev_price.index, data.previous_observed_date)
            and np.allclose(
                100 * np.log(current.to_numpy() / prev_price.to_numpy()),
                data[ycol],
                atol=6e-8,
                rtol=0,
            ),
        )
        check(
            f"{market} actual quote-to-quote gaps preserved",
            np.array_equal(
                (data.date - data.previous_observed_date).dt.days,
                data.observation_gap_calendar_days,
            ),
        )
        if market == "WTI":
            apr = raw.loc["2020-04-17":"2020-04-22"]
            check(
                "WTI negative quote and missing dates preserved",
                apr.to_list() == [18.31, -36.98, 8.91, 13.64]
                and not data.date.between("2020-04-20", "2020-04-21").any()
                and np.isclose(
                    data.loc[data.date.eq("2020-04-22"), ycol].iloc[0],
                    100 * np.log(13.64 / 8.91),
                ),
            )
        vix_location = vix.index.searchsorted(data.date, side="left") - 1
        check(
            f"{market} both predictors equal lagged raw source values",
            np.array_equal(vix.index[vix_location], data.vix_lag_source_date)
            and np.allclose(
                vix.iloc[vix_location], data.vix_lag1_observation, rtol=0, atol=1e-8
            )
            and np.allclose(
                gpr.loc[data.date - pd.Timedelta(days=1)],
                data.gpr_lag1_calendar_day,
                rtol=0,
                atol=7e-7,
            ),
        )
        for window in WINDOWS:
            first, last = WINDOWS[window]
            fit_frame = data.loc[data.date.dt.year.between(first, last)]
            subset = path.query("market == @market and window == @window")
            ref_scale = reported_scales.query(
                "market == @market and window == @window"
            ).set_index("predictor")
            mu = {p: fit_frame[col].mean() for p, col in PREDICTORS.items()}
            sd = {p: fit_frame[col].std(ddof=0) for p, col in PREDICTORS.items()}
            check(
                f"{market} {window} predictor scaling recomputed from training only",
                ref_scale.n.eq(len(fit_frame)).all()
                and all(
                    np.isclose(ref_scale.at[p, "mean"], mu[p])
                    and np.isclose(ref_scale.at[p, "sd"], sd[p])
                    for p in PREDICTORS
                ),
            )
            for model, part in subset.groupby("model"):
                spec, family = model.split("-")
                student = family == "T"
                r = existing(market, window, spec, family)
                theta = np.array(r["best"]["theta"])
                raw_input = data.set_index("date").loc[part.date]
                x = np.c_[
                    np.ones(len(part)),
                    *[
                        (raw_input[PREDICTORS[p]].to_numpy() - mu[p]) / sd[p]
                        for p in TERMS[spec]
                    ],
                ]
                k = x.shape[1]
                y = raw_input[ycol].to_numpy()
                rep = reference(y, x, theta, student)
                key = f"{market} {window} {model}"
                check(
                    key + " valid fit constraints and training input fingerprint",
                    np.all(theta >= limits(k, student)[:, 0] - 1e-10)
                    and np.all(theta <= limits(k, student)[:, 1] + 1e-10)
                    and hashlib.sha256(
                        y[: len(fit_frame)].tobytes() + x[: len(fit_frame)].tobytes()
                    ).hexdigest()
                    == r["input_fingerprint"],
                )
                check(
                    key
                    + " selected fit has the highest accepted likelihood and passes stored numerical checks",
                    r["best"]["valid"]
                    and r["best"]["optimizer_success"]
                    and r["best"]["projected_grad"] <= KKT_TOL
                    and r["best"]["llf"]
                    == max(a["llf"] for a in r["attempts"] if a["valid"]),
                )
                numeric(
                    key
                    + " independently replayed variances, filtering, likelihood and mixture PIT",
                    np.max(
                        np.abs(
                            rep
                            - part[
                                [
                                    "predicted_high",
                                    "filtered_high",
                                    "state_low_variance",
                                    "state_high_variance",
                                    "log_predictive_density",
                                    "low_to_high",
                                    "high_to_high",
                                    "pit",
                                ]
                            ].to_numpy()
                        )
                    ),
                    2e-6,
                )
                state_mu = theta[[2 * k, 2 * k + 4]]
                weights = np.c_[1 - rep[:, 0], rep[:, 0]]
                moment = (weights * (rep[:, 2:4] + state_mu**2)).sum(axis=1)
                conditional_mean = weights @ state_mu
                numeric(
                    key + " second moments, conditional variance and score formulas",
                    max(
                        np.max(np.abs(part.predicted_second_moment_pct2 - moment)),
                        np.max(
                            np.abs(
                                part.predicted_variance_pct2
                                - (moment - conditional_mean**2)
                            )
                        ),
                        np.max(np.abs(part.qlike - (np.log(moment) + y**2 / moment))),
                    ),
                    2e-6,
                )
                evaluated = part.loc[~part.period.eq("training")]
                eval_label = "test" if window == "through2019" else "validation"
                check(
                    key
                    + " matched dates and strictly prior predictor and return dates",
                    np.array_equal(
                        evaluated.date, data.loc[data.split.eq(eval_label), "date"]
                    )
                    and (evaluated.return_information_through < evaluated.date).all()
                    and (evaluated.vix_reference_date < evaluated.date).all()
                    and (evaluated.gpr_reference_date < evaluated.date).all(),
                )
                numeric(
                    key + " stored training log likelihood",
                    abs(rep[: len(fit_frame), 4].sum() - r["best"]["llf"]),
                    2e-6,
                )
                p = effects.query(
                    'market == @market and window == @window and model == @model and reference == "own_training"'
                )
                for row in p.itertuples():
                    basis = np.ones((2, k))
                    for j, pred in enumerate(TERMS[spec], start=1):
                        values = (
                            fit_frame[PREDICTORS[pred]].quantile([0.1, 0.9]).to_numpy()
                            if pred == row.predictor
                            else fit_frame[PREDICTORS[pred]].median()
                        )
                        basis[:, j] = (values - mu[pred]) / sd[pred]
                    origin = 0 if row.direction == "entry" else 1
                    probability = expit(basis @ theta[origin * k : (origin + 1) * k])
                    if row.direction == "exit":
                        probability = 1 - probability
                    numeric(
                        key + f" {row.predictor} {row.direction} scenario",
                        abs(row.contrast_pp - 100 * (probability[1] - probability[0])),
                        1e-8,
                    )
            if (subset.period == "validation").any():
                evaluated = subset.query('period == "validation"')
                combined = (
                    pd.concat(
                        [
                            evaluated,
                            bench.query('market == @market and period == "validation"'),
                        ]
                    )
                    if window == "primary"
                    else evaluated
                )
                metrics = score.query(
                    'market == @market and window == @window and scenario == "validation"'
                ).set_index("model")
                check(
                    f"{market} {window} validation scores reaggregate",
                    all(
                        len(group) == metrics.at[name, "n"]
                        and all(
                            np.isclose(group[col].mean(), metrics.at[name, metric])
                            for metric, col in METRICS.items()
                        )
                        for name, group in combined.groupby("model")
                    ),
                )
        test = pd.concat(
            [
                path.query(
                    'market == @market and window == "through2019" and period == "test"'
                ),
                bench.query('market == @market and period == "test"'),
            ]
        )
        for scenario, limits_date in EVENTS.items():
            observed = (
                test
                if limits_date is None
                else test.loc[~test.date.between(*limits_date)]
            )
            result = trims.query(
                "benchmark == @market and scenario == @scenario"
            ).set_index("model")
            check(
                f"{market} {scenario} exact dates and test losses",
                all(
                    len(group) == result.at[name, "n"]
                    and np.array_equal(group.date, observed.date.drop_duplicates())
                    and all(
                        np.isclose(group[col].mean(), result.at[name, metric])
                        for metric, col in METRICS.items()
                    )
                    for name, group in observed.groupby("model")
                ),
            )

    pairs = pd.read_csv(OUT / "validation_paired_losses.csv")
    for (market, window), group in pairs.groupby(["market", "window"]):
        q = path.query(
            'market == @market and window == @window and period == "validation"'
        )
        q = (
            pd.concat([q, bench.query('market == @market and period == "validation"')])
            if window == "primary"
            else q
        )
        wide = q.pivot(index="date", columns="model", values=list(METRICS.values()))

        def discrepancies(batch, block):
            rng = np.random.default_rng(SEED + block)
            n = len(wide)
            indices = (
                rng.integers(0, n - block + 1, (4000, math.ceil(n / block)))[:, :, None]
                + np.arange(block)
            ).reshape(4000, -1)[:, :n]
            for row in batch.itertuples():
                col = METRICS[row.metric]
                d = (wide[col][row.left] - wide[col][row.right]).to_numpy()
                mean = d.mean()
                a, b = 2 * mean - np.quantile(d[indices].mean(axis=1), [0.975, 0.025])
                yield max(
                    abs(mean - row.left_minus_right),
                    abs(a - row.basic95_low),
                    abs(b - row.basic95_high),
                )

        numeric(
            f"{market} {window} independent direct paired bootstrap 5, 10, 20",
            max(max(discrepancies(g, n)) for n, g in group.groupby("block")),
            1e-7,
        )
    br = OUT / "bootstrap_main_summary.csv"
    if br.exists():
        summaries = pd.read_csv(br)
        draws = pd.read_csv(OUT / "bootstrap_main_draws.csv")
        for item in summaries.itertuples():
            part = draws.loc[
                draws.market.eq(item.market) & draws.family.eq(item.family)
            ]
            selected = part.loc[part.used_for_main]
            check(
                f"{item.market} {item.family} bootstrap attempt/valid/failed counts",
                len(part) == item.attempted
                and part.valid.sum() == item.valid
                and (~part.valid).sum() == item.failures,
            )
            valid = part.loc[part.valid]
            numeric(
                f"{item.market} {item.family} per-draw nested LR values",
                np.max(
                    np.abs(
                        valid.lr
                        - np.maximum(0, 2 * (valid.alternative_ll - valid.null_ll))
                    )
                ),
                3e-7,
            )
            if item.status == "complete_conditional":
                exceed = selected.lr.ge(item.observed_lr).sum()
                wilson = binomtest(int(exceed), TARGET).proportion_ci(method="wilson")
                check(
                    f"{item.market} {item.family} selected deterministic bootstrap draws and inference",
                    len(selected) == TARGET
                    and np.array_equal(
                        selected.replicate, valid.replicate.iloc[:TARGET]
                    )
                    and exceed == item.exceedances
                    and np.isclose((1 + exceed) / (1 + TARGET), item.add_one_p)
                    and np.isclose(wilson.low, item.simulation95_low)
                    and np.isclose(wilson.high, item.simulation95_high),
                )
            else:
                report(
                    checks,
                    f"{item.market} {item.family} substantive bootstrap incomplete",
                    None,
                    0,
                    required=False,
                )
    else:
        report(
            checks,
            "Substantive MG4 bootstrap currently unavailable",
            None,
            0,
            required=False,
        )
    eb = OUT / "bootstrap_effects_summary.csv"
    if eb.exists():
        bs = pd.read_csv(eb)
        bd = pd.read_csv(OUT / "bootstrap_effects_draws.csv")
        for (market, family), items in bs.groupby(["market", "family"]):
            part = bd.query("market == @market and family == @family")
            selected = part.loc[part.used_for_main]
            points = (
                effects.query(
                    'market == @market and family == @family and spec == "MG5" and '
                    'window == "primary"'
                )
                .set_index(["predictor", "direction"])
                .contrast_pp
            )
            if items.status.eq("complete_conditional").all():
                check(
                    f"{market} {family} fitted-alternative bootstrap percentiles and counts",
                    len(selected) == TARGET
                    and len(part) == items.attempted.iloc[0]
                    and sum(part.valid) == items.valid.iloc[0]
                    and np.array_equal(
                        selected.replicate,
                        part.loc[part.valid, "replicate"].iloc[:TARGET],
                    )
                    and all(
                        np.allclose(
                            selected[f"{r.predictor}_{r.direction}"].quantile(
                                [0.025, 0.975]
                            ),
                            [
                                r.conditional_percentile95_low,
                                r.conditional_percentile95_high,
                            ],
                        )
                        and np.isclose(r.point_pp, points.at[r.predictor, r.direction])
                        for r in items.itertuples()
                    ),
                )
            else:
                report(
                    checks,
                    f"{market} {family} fitted-alternative bootstrap intervals incomplete",
                    None,
                    0,
                    required=False,
                )
    previous = pd.read_csv(stage15 / "monte_carlo_estimation_summary.csv")
    old = pd.read_csv(ROOT / "results/14_simulation/bias_rmse_400.csv").set_index("dgp")
    t_old = pd.read_csv(
        ROOT / "results/14c_heavy_tail/simulation_estimator_comparison.csv"
    ).set_index("estimator")
    check(
        "Reused Monte Carlo context agrees with original Stage 14B and 14C tables",
        all(
            np.isclose(
                r.rmse_pp,
                old.at[r.design, "rmse_pp"]
                if r.stage == "14B"
                else t_old.at[r.estimator, "rmse_pp"],
            )
            for r in previous.itertuples()
        )
        and all(
            np.isclose(r.coverage, t_old.at[r.estimator, "coverage"])
            for r in previous.query('stage == "14C"').itertuples()
        ),
    )
    report(
        checks,
        "Historical GPR point-in-time publication and revisions",
        None,
        0,
        required=False,
    )
    report(
        checks,
        "Exact Wang et al. method and study replication",
        None,
        0,
        required=False,
    )
    write("verification", checks)
    if any(s["status"] == "FAIL" for s in checks):
        raise AssertionError([s for s in checks if s["status"] == "FAIL"])
    packages = ["numpy", "pandas", "scipy", "numba", "statsmodels", "arch", "xlrd"]
    r = pd.read_csv(OUT / "msgarch_reference.csv").iloc[0]
    metadata = dict(
        python=platform.python_version(),
        platform=platform.platform(),
        dependencies={p: importlib.metadata.version(p) for p in packages},
        external_reference=dict(R=r.r_version, MSGARCH=r.package),
        input_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in data_sources},
        code_sha256={
            p.name: sha(p)
            for p in sorted((ROOT / "code/stage16").glob("*"))
            if p.suffix in (".py", ".R")
        },
        configurations=dict(
            window_years=WINDOWS,
            estimation_seed=SEED,
            recovery_seed=RECOVERY_SEED,
            parametric_bootstrap_seed=BASE_SEED,
            pilot_per_case=PILOT_N,
            target_valid_per_case=TARGET,
            maximum_attempts_per_case=CAP,
            bootstrap_grid_starts=STARTS,
            base_grid_starts=BASE_STARTS,
            block_lengths=[5, 10, 20],
            block_draws=4000,
            probability_clip=EPS,
            optimizer="L-BFGS-B analytic score",
            optimizer_settings=OPTIONS,
            projected_gradient_limit=KKT_TOL,
            boundary_tolerance=BOUND_TOL,
            individual_persistence_cap=PERSISTENCE_CAP,
            sensitivity_persistence_cap=LOOSER_CAP,
            gaussian_bounds={
                s: limits(len(t) + 1, False).tolist() for s, t in TERMS.items()
            },
            student_t_df_bounds=[2.1, 202],
            covariance_thresholds=dict(min_eigenvalue=1e-6, max_condition=1e7),
        ),
        empirical_fit_counts=fits.status.value_counts().to_dict(),
        bootstrap_attempt_counts={
            stage: pd.read_csv(OUT / f"bootstrap_{stage}_draws.csv")
            .groupby(["market", "family"])
            .size()
            .rename("attempted")
            .reset_index()
            .to_dict("records")
            for stage in ("pilot", "main", "effects")
            if (OUT / f"bootstrap_{stage}_draws.csv").exists()
        },
        verification_counts=pd.DataFrame(checks).status.value_counts().to_dict(),
    )
    (OUT / "run_manifest.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(metadata["verification_counts"], flush=True)


if __name__ == "__main__":
    execute()
