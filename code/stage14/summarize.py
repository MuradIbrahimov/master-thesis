"""Summarize only completed Stage 14 calculations; no imputed p-values."""

from __future__ import annotations

import json
import math
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import statsmodels

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/14_simulation"


def save(rows, name):
    if rows:
        pd.DataFrame(rows).to_csv(OUT / name, index=False, float_format="%.12g")


def wilson(k, n):
    if n == 0:
        return math.nan, math.nan
    z = 1.959963984540054
    den = 1 + z * z / n
    center = (k / n + z * z / (2 * n)) / den
    half = z / den * math.sqrt((k / n) * (1 - k / n) / n + z * z / (4 * n * n))
    return center - half, center + half


def summarize():
    outer = pd.read_csv(OUT / "monte_carlo_replications.csv")
    assert not outer.duplicated(["dgp", "replication"]).any()
    inner_path = OUT / "bootstrap_test_results.csv"
    inner = pd.read_csv(inner_path) if inner_path.exists() else pd.DataFrame()
    if len(inner):
        assert not inner.duplicated(["dgp", "replication", "inner"]).any()
    design = json.loads((OUT / "simulation_design.json").read_text(encoding="utf-8"))
    target = design["inner_pipeline_target"]
    decisions = []
    for (dgp, rep), x in inner.groupby(["dgp", "replication"]):
        valid = x.loc[x.valid.eq(True)].sort_values("inner")
        if len(valid) < target:
            continue
        valid = valid.head(target)
        observed = outer.loc[outer.dgp.eq(dgp) & outer.replication.eq(rep)]
        assert len(observed) == 1
        observed_lr = float(observed.lr.iloc[0])
        exceed = int((valid.lr >= observed_lr).sum())
        decisions.append(
            dict(
                dgp=dgp,
                replication=int(rep),
                outer_lr=observed_lr,
                inner_attempted=len(x),
                inner_valid=len(valid),
                inner_invalid=len(x) - len(valid),
                exceedances=exceed,
                bootstrap_p=(exceed + 1) / (len(valid) + 1),
                reject_bootstrap=(exceed + 1) / (len(valid) + 1) <= 0.05,
            )
        )
    save(decisions, "bootstrap_decisions.csv")
    dec = pd.DataFrame(decisions)
    runtime = []
    rates = []
    bias = []
    power = []
    miss = []
    for dgp, group in outer.groupby("dgp"):
        group = group.sort_values("replication")
        good = group.loc[group.valid.eq(True)]
        n = len(good)
        chi_k = int((good.chi2_p <= 0.05).sum())
        chi_low, chi_high = wilson(chi_k, n)
        specific = dec.loc[dec.dgp.eq(dgp)] if len(dec) else pd.DataFrame()
        bn = len(specific)
        bk = int(specific.reject_bootstrap.sum()) if bn else 0
        blo, bhi = wilson(bk, bn)
        rates.append(
            dict(
                dgp=dgp,
                outer_attempted=len(group),
                outer_valid=n,
                outer_invalid=len(group) - n,
                bootstrap_complete=bn,
                bootstrap_rejections=bk,
                bootstrap_rejection_rate=bk / bn if bn else math.nan,
                bootstrap_wilson95_low=blo,
                bootstrap_wilson95_high=bhi,
                chi2_rejections=chi_k,
                chi2_rejection_rate=chi_k / n if n else math.nan,
                chi2_wilson95_low=chi_low,
                chi2_wilson95_high=chi_high,
                mean_lr=float(good.lr.mean()) if n else math.nan,
                median_lr=float(good.lr.median()) if n else math.nan,
                mean_bootstrap_p=float(specific.bootstrap_p.mean()) if bn else math.nan,
                boundary_rate=float(group.boundary.mean()),
                reordering_rate=float(group.label_reordering.mean()),
                failed_start_rate=float(
                    group.failed_starts.sum() / group.total_starts.sum()
                ),
            )
        )
        inner_g = inner.loc[inner.dgp.eq(dgp)] if len(inner) else pd.DataFrame()
        mean_inner = float(inner_g.runtime_seconds.mean()) if len(inner_g) else math.nan
        projected = (
            ((group.runtime_seconds.mean() + 199 * mean_inner) * 400 / 3600)
            if len(inner_g)
            else math.nan
        )
        runtime.append(
            dict(
                dgp=dgp,
                outer_completed=len(group),
                mean_outer_seconds=float(group.runtime_seconds.mean()),
                total_outer_worker_seconds=float(group.runtime_seconds.sum()),
                inner_attempted=len(inner_g),
                mean_inner_seconds=mean_inner,
                projected_400x199_worker_hours=projected,
                ideal_projected_wall_hours_at_12_workers=projected / 12
                if len(inner_g)
                else math.nan,
            )
        )
        if dgp in ("A", "B", "B8", "D", "E"):
            err = good.estimated_contrast_pp - good.true_contrast_pp
            bias.append(
                dict(
                    dgp=dgp,
                    n=len(err),
                    true_contrast_pp=float(good.true_contrast_pp.iloc[0]),
                    mean_estimate_pp=float(good.estimated_contrast_pp.mean()),
                    bias_pp=float(err.mean()),
                    rmse_pp=float(np.sqrt(np.mean(err**2))),
                )
            )
        if dgp == "D":
            power.append(
                dict(
                    dgp=dgp,
                    bootstrap_power_pilot=bk / bn if bn else math.nan,
                    bootstrap_complete=bn,
                    chi2_reference_rejection_rate=chi_k / n,
                    filtered_state_accuracy_mean=float(
                        good.filtered_state_accuracy.mean()
                    ),
                    predictive_state_brier_mean=float(
                        good.predictive_state_brier.mean()
                    ),
                )
            )
        if dgp in ("B", "B8", "C", "E"):
            miss.append(
                dict(
                    dgp=dgp,
                    meaning="misspecified Markov fit"
                    if dgp == "C"
                    else "Gaussian emission misspecification",
                    bootstrap_rejection_rate_pilot=bk / bn if bn else math.nan,
                    bootstrap_complete=bn,
                    chi2_reference_rate=chi_k / n,
                    mean_lr=float(good.lr.mean()),
                    outer_valid=n,
                )
            )
    save(rates, "rejection_rates.csv")
    save(runtime, "pilot_runtime.csv")
    save(bias, "transition_effect_bias.csv")
    save(power, "power_results.csv")
    save(miss, "misspecification_results.csv")
    if {"B", "B8"}.issubset(set(outer.dgp)):
        b = outer.loc[outer.dgp.eq("B") & outer.valid.eq(True)]
        b8 = outer.loc[outer.dgp.eq("B8") & outer.valid.eq(True)]
        save(
            [
                dict(
                    sensitivity="Student-t df 5 versus 8",
                    dgp="B",
                    outer_valid=len(b),
                    mean_lr=float(b.lr.mean()),
                    chi2_reference_rejection_rate=float((b.chi2_p <= 0.05).mean()),
                ),
                dict(
                    sensitivity="Student-t df 5 versus 8",
                    dgp="B8",
                    outer_valid=len(b8),
                    mean_lr=float(b8.lr.mean()),
                    chi2_reference_rejection_rate=float((b8.chi2_p <= 0.05).mean()),
                ),
            ],
            "sensitivity_results.csv",
        )
    coverage_path = OUT / "confidence_interval_coverage.csv"
    metadata = dict(
        status="computational pilot only; no final 400x199 design completed",
        versions=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            pandas=pd.__version__,
            scipy=scipy.__version__,
            statsmodels=statsmodels.__version__,
        ),
        outer_attempted=len(outer),
        outer_valid=int(outer.valid.sum()),
        outer_failed_starts=int(outer.failed_starts.sum()),
        outer_total_starts=int(outer.total_starts.sum()),
        inner_attempted=len(inner),
        inner_valid=int(inner.valid.sum()) if len(inner) else 0,
        inner_failed_starts=int(inner.failed_starts.sum()) if len(inner) else 0,
        inner_total_starts=int(inner.total_starts.sum()) if len(inner) else 0,
        bootstrap_complete_outer=len(decisions),
        original_stage10_lr=8.81296758564,
        original_stage10_valid=2000,
        original_stage10_exceedances=45,
        original_stage10_add_one_p=46 / 2001,
        stage09_effect_bootstrap="separate archived experiment; not used for the Stage 14 LR test",
        confidence_interval_coverage="pilot delta-method intervals only"
        if coverage_path.exists()
        else "not yet calculated",
    )
    codes = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "B8": 6}
    seeds = []
    for row in outer.itertuples():
        stem = f"14112026,{codes[row.dgp]},{int(row.replication)}"
        token = int(
            np.random.SeedSequence(
                [14112026, codes[row.dgp], int(row.replication), 21, 0]
            ).generate_state(1)[0]
        )
        seeds.append(
            dict(
                dgp=row.dgp,
                replication=int(row.replication),
                inner="",
                replication_seed_token=token,
                return_seed_stream=f"SeedSequence([{stem},11,0])",
                optimizer_seed_stream=f"SeedSequence([{stem},41,0])",
            )
        )
    for row in inner.itertuples():
        seeds.append(
            dict(
                dgp=row.dgp,
                replication=int(row.replication),
                inner=int(row.inner),
                replication_seed_token="",
                return_seed_stream=row.return_seed_stream,
                optimizer_seed_stream=row.optimizer_seed_stream,
            )
        )
    save(seeds, "seed_ledger.csv")
    (OUT / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    summarize()
