"""Summaries for exploratory Stage 14B; never edits Stage 14 pilot files."""

from __future__ import annotations

import json
import math
import platform
import hashlib

import numpy as np
import pandas as pd
import scipy
import statsmodels

from simulate import ROOT, OUT, DGP_CODES, SEED, basis

PRIMARY = ("A", "B", "D", "E")
BOOT = 5000
TARGET = 400


def wilson(k, n):
    if n == 0:
        return (math.nan, math.nan)
    z = 1.959963984540054
    den = 1 + z * z / n
    center = (k / n + z * z / (2 * n)) / den
    half = z / den * math.sqrt((k / n) * (1 - k / n) / n + z * z / (4 * n * n))
    return center - half, center + half


def bootstrap_metric(error, cover, dgp):
    """Independent replication resampling inside each DGP, fixed stream."""
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 400, DGP_CODES[dgp]]))
    n = len(error)
    index = rng.integers(0, n, size=(BOOT, n))
    sampled_error = error[index]
    rmses = np.sqrt(np.mean(sampled_error**2, axis=1))
    if len(cover) == n:
        coverages = np.mean(cover[index], axis=1)
    else:
        cover_rng = np.random.default_rng(
            np.random.SeedSequence([SEED, 401, DGP_CODES[dgp]])
        )
        cover_index = cover_rng.integers(0, len(cover), size=(BOOT, len(cover)))
        coverages = np.mean(cover[cover_index], axis=1)
    return rmses, coverages


def load():
    pilot_outer = pd.read_csv(OUT / "monte_carlo_replications.csv")
    pilot_interval = pd.read_csv(OUT / "interval_replications.csv")
    rows = []
    boundary = []
    covariance = []
    parameters = []
    requested = list(PRIMARY)
    checkpoint_files = sorted((OUT / "checkpoints_400").glob("*.json"))
    extra = {path.name.split("_")[0] for path in checkpoint_files}
    if "B8" in extra:
        requested.append("B8")
    for dgp in requested:
        base = pilot_outer.loc[pilot_outer.dgp.eq(dgp)].sort_values("replication")
        ci = (
            pilot_interval.loc[pilot_interval.dgp.eq(dgp)].set_index("replication")
            if dgp in set(pilot_interval.dgp)
            else pd.DataFrame()
        )
        assert base.replication.tolist() == list(range(30)), dgp
        for original in base.itertuples():
            rep = int(original.replication)
            interval = ci.loc[rep] if len(ci) and rep in ci.index else None
            estimate = float(original.estimated_contrast_pp)
            true = float(original.true_contrast_pp)
            valid_interval = bool(interval is not None and interval.valid)
            rows.append(
                dict(
                    dgp=dgp,
                    replication=rep,
                    source="stage14_pilot_saved",
                    n=int(original.n),
                    return_seed_stream=f"SeedSequence([{SEED},{DGP_CODES[dgp]},{rep},11,0])",
                    optimizer_seed_stream=f"SeedSequence([{SEED},{DGP_CODES[dgp]},{rep},41,0])",
                    valid=bool(original.valid),
                    ll_m4=float(original.ll_m4),
                    ll_m5=float(original.ll_m5),
                    lr=float(original.lr),
                    chi2_p=float(original.chi2_p),
                    estimate_pp=estimate,
                    true_pp=true,
                    bias_pp=estimate - true,
                    squared_error_pp2=(estimate - true) ** 2,
                    fitted_p10=float(original.fitted_p10),
                    fitted_p90=float(original.fitted_p90),
                    se_pp=float(interval.se_pp) if valid_interval else None,
                    ci95_low=float(interval.ci95_low) if valid_interval else None,
                    ci95_high=float(interval.ci95_high) if valid_interval else None,
                    covers=bool(interval.covers) if valid_interval else None,
                    width_pp=float(interval.width_pp) if valid_interval else None,
                    interval_valid=valid_interval,
                    boundary_full_path=bool(original.boundary),
                    label_reordering=bool(original.label_reordering),
                    contamination_count=int(original.contamination_count),
                    runtime_seconds=float(original.runtime_seconds),
                    failed_starts=int(original.failed_starts),
                    total_starts=int(original.total_starts),
                    warning_count=None,
                    fit_error_count=None,
                )
            )
            for model in ("M4", "M5"):
                for origin in (0, 1):
                    boundary.append(
                        dict(
                            dgp=dgp,
                            replication=rep,
                            source="stage14_pilot_saved",
                            model=model,
                            economic_origin=origin,
                            near_boundary_full_path=bool(original.boundary),
                            diagnostics_status="pilot_detailed_coefficients_unavailable",
                        )
                    )
            covariance.append(
                dict(
                    dgp=dgp,
                    replication=rep,
                    source="stage14_pilot_saved",
                    model="M5",
                    covariance_status="pilot_matrix_not_saved",
                    delta_se_pp=float(interval.se_pp) if valid_interval else None,
                    ci95_low=float(interval.ci95_low) if valid_interval else None,
                    ci95_high=float(interval.ci95_high) if valid_interval else None,
                    interval_covers=bool(interval.covers) if valid_interval else None,
                    interval_width_pp=float(interval.width_pp)
                    if valid_interval
                    else None,
                    error="original pilot covariance matrix not retained; fit not restarted",
                )
            )
        for path in sorted((OUT / "checkpoints_400").glob(f"{dgp}_*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            row = payload["row"]
            assert row["dgp"] == dgp and int(row["replication"]) >= 30
            rows.append(row)
            source_params = payload.get("parameters")
            params_source = "checkpoint"
            if source_params is None:
                recovery = OUT / "recovered_params_400" / path.name
                if recovery.exists():
                    source_params = json.loads(recovery.read_text(encoding="utf-8"))[
                        "parameters"
                    ]
                    params_source = "diagnostic_replay_likelihood_matched"
            if source_params:
                for model, spec in source_params.items():
                    for name, value in zip(spec["names"], spec["values"]):
                        parameters.append(
                            dict(
                                dgp=dgp,
                                replication=int(row["replication"]),
                                model=model,
                                parameter=name,
                                estimate=value,
                                source=params_source,
                            )
                        )
            for item in payload["boundary"]:
                boundary.append(
                    dict(
                        dgp=dgp,
                        replication=int(row["replication"]),
                        source="stage14b_new",
                        near_boundary_full_path=bool(row["boundary_full_path"]),
                        **item,
                    )
                )
            covariance.append(
                dict(
                    dgp=dgp,
                    replication=int(row["replication"]),
                    source="stage14b_new",
                    **payload["covariance"],
                )
            )
    frame = (
        pd.DataFrame(rows).sort_values(["dgp", "replication"]).reset_index(drop=True)
    )
    assert not frame.duplicated(["dgp", "replication"]).any()
    return (
        frame,
        pd.DataFrame(boundary),
        pd.DataFrame(covariance),
        pd.DataFrame(parameters),
    )


def summarize():
    outer, boundary, cov, parameters = load()
    out = OUT
    _, columns, _, _, _, _, _ = basis()
    gq = np.quantile(columns["gpr"][0], [0.1, 0.5, 0.9])
    vq = np.quantile(columns["vix"][0], [0.1, 0.5, 0.9])
    for stem, values in (("gpr_z", gq), ("vix_z", vq)):
        for label, value in zip(("p10", "p50", "p90"), values):
            boundary[f"{stem}_{label}_reference"] = float(value)
    outer.to_csv(out / "outer_replications_400.csv", index=False, float_format="%.12g")
    boundary.to_csv(out / "boundary_diagnostics.csv", index=False, float_format="%.12g")
    cov.to_csv(out / "covariance_diagnostics.csv", index=False, float_format="%.12g")
    parameters.to_csv(
        out / "fitted_parameters_400.csv", index=False, float_format="%.12g"
    )
    boundary_summary = []
    covariance_summary = []
    for dgp, g in outer.groupby("dgp"):
        detail = boundary.loc[
            boundary.dgp.eq(dgp) & boundary.diagnostics_status.eq("available")
        ]
        by_rep = (
            detail.groupby("replication").agg(
                representative_near=("near_boundary_representative", "max"),
                observed_near=("near_boundary_observed", "max"),
            )
            if len(detail)
            else pd.DataFrame()
        )
        abs_coeff = (
            pd.concat(
                [
                    pd.to_numeric(
                        detail.get(c, pd.Series(dtype=float)), errors="coerce"
                    ).abs()
                    for c in (
                        "intercept_to_raw0",
                        "gpr_coefficient_to_raw0",
                        "vix_coefficient_to_raw0",
                    )
                ]
            )
            if len(detail)
            else pd.Series(dtype=float)
        )
        boundary_summary.append(
            dict(
                dgp=dgp,
                total_replications=len(g),
                detailed_replications=len(by_rep),
                pilot_detail_unavailable=int((g.source == "stage14_pilot_saved").sum()),
                full_path_near=int(g.boundary_full_path.astype(bool).sum()),
                representative_near=int(by_rep.representative_near.sum())
                if len(by_rep)
                else 0,
                observed_path_near=int(by_rep.observed_near.sum())
                if len(by_rep)
                else 0,
                coefficient_abs_gt10=int((abs_coeff > 10).sum()),
                minimum_observed_probability=float(
                    detail.min_observed_any_destination.min()
                )
                if len(detail)
                else math.nan,
            )
        )
        cg = cov.loc[cov.dgp.eq(dgp)]
        available = cg.loc[cg.covariance_status.astype(str).str.startswith("available")]
        cond = pd.to_numeric(available.covariance_condition, errors="coerce")
        covariance_summary.append(
            dict(
                dgp=dgp,
                total_replications=len(g),
                covariance_available=len(available),
                pilot_matrix_unavailable=int(
                    cg.covariance_status.eq("pilot_matrix_not_saved").sum()
                ),
                covariance_unavailable_or_failed=len(cg)
                - len(available)
                - int(cg.covariance_status.eq("pilot_matrix_not_saved").sum()),
                nonfinite=int(available.covariance_nonfinite.astype(bool).sum())
                if len(available)
                else 0,
                non_psd=int(available.covariance_non_psd.astype(bool).sum())
                if len(available)
                else 0,
                condition_median=float(cond.median()) if len(cond) else math.nan,
                condition_p95=float(cond.quantile(0.95)) if len(cond) else math.nan,
                condition_max=float(cond.max()) if len(cond) else math.nan,
                width_gt20pp=int(available.interval_extreme_gt20pp.astype(bool).sum())
                if len(available)
                else 0,
            )
        )
    pd.DataFrame(boundary_summary).to_csv(
        out / "boundary_summary_400.csv", index=False, float_format="%.12g"
    )
    pd.DataFrame(covariance_summary).to_csv(
        out / "covariance_summary_400.csv", index=False, float_format="%.12g"
    )
    bias_rows = []
    coverage_rows = []
    draws = {}
    for dgp, group in outer.groupby("dgp"):
        group = group.sort_values("replication")
        estimated = group.loc[group.valid.eq(True) & np.isfinite(group.estimate_pp)]
        ci = estimated.loc[estimated.interval_valid.eq(True)]
        n = len(estimated)
        nci = len(ci)
        error = (estimated.estimate_pp - estimated.true_pp).to_numpy(float)
        interval_error = (ci.estimate_pp - ci.true_pp).to_numpy(float)
        cover = ci.covers.astype(bool).to_numpy()
        true = float(estimated.true_pp.iloc[0]) if n else math.nan
        mean_bias = float(error.mean()) if n else math.nan
        mcse = float(error.std(ddof=1) / math.sqrt(n)) if n > 1 else math.nan
        rmse = float(np.sqrt(np.mean(error**2))) if n else math.nan
        # Compare DGPs on the same complete-case coverage set. In ordinary runs
        # n and nci coincide; both denominators remain explicit if they do not.
        rmse_ci = float(np.sqrt(np.mean(interval_error**2))) if nci else math.nan
        k = int(cover.sum())
        wlo, whi = wilson(k, nci)
        if nci:
            rdraw, cdraw = bootstrap_metric(error, cover, dgp)
            draws[dgp] = (rdraw, cdraw)
            rlo, rhi = np.quantile(rdraw, [0.025, 0.975])
        else:
            rlo = rhi = math.nan
        q = (
            estimated.estimate_pp.quantile(
                [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1]
            )
            if n
            else None
        )
        bias_rows.append(
            dict(
                dgp=dgp,
                attempted=len(group),
                estimated_valid=n,
                interval_valid=nci,
                true_contrast_pp=true,
                mean_estimate_pp=float(estimated.estimate_pp.mean()) if n else math.nan,
                mean_bias_pp=mean_bias,
                bias_mcse_pp=mcse,
                bias_normal95_low=mean_bias - 1.96 * mcse,
                bias_normal95_high=mean_bias + 1.96 * mcse,
                rmse_pp=rmse,
                rmse_complete_interval_sample_pp=rmse_ci,
                rmse_bootstrap95_low=rlo,
                rmse_bootstrap95_high=rhi,
                estimate_min=float(q.loc[0]) if n else math.nan,
                estimate_p01=float(q.loc[0.01]) if n else math.nan,
                estimate_p05=float(q.loc[0.05]) if n else math.nan,
                estimate_p25=float(q.loc[0.25]) if n else math.nan,
                estimate_median=float(q.loc[0.5]) if n else math.nan,
                estimate_p75=float(q.loc[0.75]) if n else math.nan,
                estimate_p95=float(q.loc[0.95]) if n else math.nan,
                estimate_p99=float(q.loc[0.99]) if n else math.nan,
                estimate_max=float(q.loc[1]) if n else math.nan,
            )
        )
        pilot_missing_interval = int(
            (
                group.source.eq("stage14_pilot_saved")
                & ~group.interval_valid.astype(bool)
            ).sum()
        )
        attempted_interval_failures = len(group) - nci - pilot_missing_interval
        coverage_rows.append(
            dict(
                dgp=dgp,
                attempted=len(group),
                estimated_valid=n,
                interval_valid=nci,
                interval_not_computed_in_pilot=pilot_missing_interval,
                interval_failed_attempted=attempted_interval_failures,
                covers=k,
                coverage=k / nci if nci else math.nan,
                wilson95_low=wlo,
                wilson95_high=whi,
                mean_width_pp=float(ci.width_pp.mean()) if nci else math.nan,
                median_width_pp=float(ci.width_pp.median()) if nci else math.nan,
                interval_excludes_true=(nci - k) / nci if nci else math.nan,
                unavailable_as_noncover=k / len(group),
                unavailable_as_cover=(k + len(group) - nci) / len(group),
                outer_invalid=int((~group.valid.astype(bool)).sum()),
                failed_optimizer_starts=int(group.failed_starts.sum()),
                total_optimizer_starts=int(group.total_starts.sum()),
                full_path_near_boundary=int(
                    group.boundary_full_path.astype(bool).sum()
                ),
                label_reorderings=int(group.label_reordering.astype(bool).sum()),
            )
        )
    pd.DataFrame(bias_rows).to_csv(
        out / "bias_rmse_400.csv", index=False, float_format="%.12g"
    )
    pd.DataFrame(coverage_rows).to_csv(
        out / "coverage_400.csv", index=False, float_format="%.12g"
    )
    comparisons = []
    for target in ("B", "E"):
        if target not in draws or "A" not in draws:
            continue
        tr, tc = draws[target]
        ar, ac = draws["A"]
        delta_rmse = tr - ar
        delta_coverage = tc - ac
        a = next(r for r in bias_rows if r["dgp"] == "A")
        b = next(r for r in bias_rows if r["dgp"] == target)
        ca = next(r for r in coverage_rows if r["dgp"] == "A")
        cb = next(r for r in coverage_rows if r["dgp"] == target)
        comparisons.append(
            dict(
                comparison=f"{target}-A",
                simulation_structure="independent resampling within each DGP",
                n_a=ca["interval_valid"],
                n_target=cb["interval_valid"],
                rmse_difference_pp=b["rmse_complete_interval_sample_pp"]
                - a["rmse_complete_interval_sample_pp"],
                rmse_difference_bootstrap95_low=float(np.quantile(delta_rmse, 0.025)),
                rmse_difference_bootstrap95_high=float(np.quantile(delta_rmse, 0.975)),
                coverage_difference=cb["coverage"] - ca["coverage"],
                coverage_difference_bootstrap95_low=float(
                    np.quantile(delta_coverage, 0.025)
                ),
                coverage_difference_bootstrap95_high=float(
                    np.quantile(delta_coverage, 0.975)
                ),
                resamples=BOOT,
            )
        )
    pd.DataFrame(comparisons).to_csv(
        out / "dgp_comparisons.csv", index=False, float_format="%.12g"
    )
    metadata = dict(
        status="complete"
        if all(len(outer.loc[outer.dgp.eq(d)]) == TARGET for d in PRIMARY)
        else "partial",
        exploratory_after_stage14_pilot_inspection=True,
        pilot_preserved="Stage 14 outer/interval/bootstrap ledgers unchanged; first 30 per DGP imported",
        random_stream_base=SEED,
        replication_resamples=BOOT,
        primary_target_per_dgp=TARGET,
        completed_counts=outer.groupby("dgp").size().to_dict(),
        checkpoint_count=len(list((OUT / "checkpoints_400").glob("*.json"))),
        early_checkpoint_parameter_replays=len(
            list((OUT / "recovered_params_400").glob("*.json"))
        ),
        parameter_replay_rule="diagnostic-only replay; saved M4/M5 likelihoods and contrast matched, original checkpoint unchanged",
        nested_bootstrap_400="not run; Stage 14 pilot ledgers preserved",
        bootstrap_49_extension_B_C=(
            "see bootstrap_extension_results.csv; separate from 400-replication coverage"
            if (out / "bootstrap_extension_results.csv").exists()
            else "not completed"
        ),
        b8_interval_denominator=(
            int(outer.loc[outer.dgp.eq("B8") & outer.interval_valid.eq(True)].shape[0])
            if "B8" in set(outer.dgp)
            else None
        ),
        detailed_pilot_covariance_boundary="not retained in pilot; marked unavailable, no re-fit",
        boundary_threshold_probability=0.001,
        extreme_delta_interval_width_threshold_pp=20.0,
        versions=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            pandas=pd.__version__,
            scipy=scipy.__version__,
            statsmodels=statsmodels.__version__,
        ),
    )
    inputs = (
        "data/processed/01_brent_complete_case.csv",
        "results/14_simulation/simulation_design.json",
        "results/14_simulation/monte_carlo_replications.csv",
        "results/14_simulation/interval_replications.csv",
        "code/stage10_statistical_strengthening.py",
        "code/stage14/simulate.py",
        "code/stage14/extend400.py",
    )
    metadata["input_sha256"] = {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in inputs
    }
    (out / "run_metadata_400.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    summarize()
