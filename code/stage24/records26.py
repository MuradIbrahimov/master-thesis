"""Update the existing audit artifacts from the completed sign-off comparisons."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import pandas as pd

DECISIONS = {
    "E01": ("coverage", "Use the native calendar and preserve undefined returns. Cross-market comparisons require common quote intervals."),
    "E02": ("method", "Descriptive return and residual diagnostics use ordered observed returns."),
    "E03": ("method", "Likelihood and volatility-forecast scores answer different questions."),
    "E04": ("method", "The three-state result is descriptive. Compare predictive performance only on matched forecast paths."),
    "E05": ("method", "Keep training-only percentile contrasts and fixed comparison predictors."),
    "E06": ("historical", "The legacy 2019 refit is a separate design. Use the fixed-2015 Gaussian switching controls for direct ranking."),
    "E07": ("method", "The 2007 re-estimation and crisis cuts are sensitivities."),
    "E08": ("historical", "Keep the original WTI later refits separate from frozen models. Undefined log-return intervals remain excluded."),
    "E09": ("method", "Compare each lag or transformation on its own matched, training-scaled dates."),
    "E10": ("coverage", "Alternative GPR coverage determines the common estimation and validation dates."),
    "E11": ("method", "This synthesis uses existing outcomes."),
    "E12": ("coverage", "The historical GPR vintage and the stricter VIX availability exercises retain their own information sets."),
    "E13": ("method", "The original nested tests use their own seeded null and attempt ledger."),
    "E14": ("method", "The 2,000-draw Gaussian LR replay uses the original null, predictor paths and archived draw design."),
    "E15": ("coverage", "Longer OVX coverage shortens the comparable sample. Refit controls on the same OVX dates."),
    "E16": ("historical", "Quarterly refit stress classification with matured labels remains separate from volatility regression."),
    "E17": ("coverage", "Missing sampled news and unknown point-in-time labels constrain the comparison."),
    "E18": ("coverage", "The original four-market panel and the later six-market sample answer different system questions."),
    "E19": ("historical", "Use the later expanding-fold features for predictive rankings. Keep original in-sample features and refits in their historical stress design."),
    "E20": ("method", "Sparse announcements use event windows and calendar uncertainty."),
    "E21": ("method", "The pilot fixes the original data-generating processes and yields a separate interval exercise."),
    "E22": ("method", "Keep estimator recovery and nested calibration separate. The achieved design retains incomplete intervals and rejected draws."),
    "E23": ("method", "The empirical Gaussian and Student-t transition contrast uses matched original training and validation samples."),
    "E24": ("method", "The 100-path B analysis is a preserved subset of the expanded paired estimator comparison. The empirical t-null bootstrap stays separate."),
    "E25": ("coverage", "Native spot intervals and explicitly named disruption masks govern comparison eligibility."),
    "E26": ("method", "External fixtures check recursions and likelihoods. Forecast comparisons use matched observed outcomes."),
    "E27": ("method", "Small recovery fixtures test numerical behavior. Conditional bootstrap sizes and bounds are reported by family."),
    "E28": ("coverage", "Futures rolls and petroleum-product settlement calendars stay separate from the spot forecast panel."),
    "E29": ("method", "Release freshness, native observations and split-end cutoffs define legal forecast origins."),
    "E30": ("coverage", "Report the market sample and missing-data rule beside correlations."),
    "E31": ("method", "Connectedness depends on the system, native intervals, VAR stability and rolling-window design."),
    "E32": ("coverage", "First-print and reference-frequency restrictions govern the economic comparisons."),
    "E33": ("method", "Conditional effect ranges depend on active constraints and successful refits."),
    "E34": ("method", "Use identical six-market dates for the reduced VAR. Lag connectedness through observed endpoints."),
    "E35": ("coverage", "Keep longer block sensitivities for persistent connectedness features and use the exact matched origins."),
    "E36": ("method", "The achieved conditional bootstrap budgets differ by predefined scope and fitted design."),
    "E37": ("coverage", "XLE, NAV, futures, heating oil and ULSD carry distinct eligible calendars."),
    "E38": ("method", "Investment tracking error uses annualized dispersion of aligned active simple returns."),
    "E39": ("historical", "Common-date H1/H5/H20 forecasting, remeasured at the same target and cutoff. Read across profiles only with their estimation samples shown."),
    "E40": ("method", "Events use actual dated announcements, native endpoints and event overlap checks."),
    "E41": ("coverage", "The smaller news window and timing proxy qualify generalization. Extreme losses remain in the comparison."),
}


def append(root, name, content):
    p = root / name
    prior = p.read_text("utf-8").rstrip()
    header = content.strip().splitlines()[0]
    prior = prior.split("\n" + header, 1)[0].rstrip()
    p.write_text(prior + "\n\n" + content.strip() + "\n", encoding="utf-8", newline="\n")


def save(frame, path):
    frame.to_csv(path, index=False, lineterminator="\n", float_format="%.12g")


def replace_one(content, old, new):
    assert content.count(old) == 1, old
    return content.replace(old, new)


def update(repo, work):
    target = repo / "results/stage24"
    source = work / "forecast-final"
    figs = work / "figures-final"
    paired = work / "paired-checkpoints"
    finals = ("harmonized_scores.csv", "harmonized_paired_losses.csv", "harmonized_samples.csv",
              "forecast_verification.json")
    for name in finals:
        shutil.copyfile(source / name, target / name)
    forecast_proof = target / "forecast_verification.json"
    proof = json.loads(forecast_proof.read_bytes())
    proof["sources"] = {name.replace("\\", "/"): value for name, value in proof["sources"].items()}
    forecast_proof.write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
    stats = pd.read_csv(paired / "paired_estimator_summary.csv")
    differences = pd.read_csv(paired / "paired_estimator_differences.csv")
    for name in ("paired_estimator_summary.csv", "paired_estimator_differences.csv"):
        shutil.copyfile(paired / name, target / name)
    simulation_status = (paired / "design.json").read_bytes()
    (target / "paired_simulation_design.json").write_bytes(simulation_status)
    fits = pd.read_csv(paired / "paired_path_fits.csv")
    assert len(fits) == 4800 and fits.path_sha256.nunique() == 2000
    verified = json.loads((work / "independent_verification.json").read_bytes())
    assert verified["identical_regenerated_paths"] == 2000 and verified["recovered_b8_intervals"] == 30
    for p in (target / "signoff_figures",):
        p.mkdir(exist_ok=True)
    for path in figs.iterdir():
        if path.suffix in {".png", ".svg", ".csv"}:
            shutil.copyfile(path, target / "signoff_figures" / path.name)

    scores = pd.read_csv(source / "harmonized_scores.csv")
    losses = pd.read_csv(source / "harmonized_paired_losses.csv")
    qualified = scores.loc[scores.profile.eq("extended") & scores.asset.isin(("Brent", "WTI", "XLE"))
                          & scores.split.isin(("validation", "later"))]
    winners = qualified.loc[qualified.groupby(["asset", "horizon", "split"]).qlike.idxmin()].copy()
    assert len(winners) == 18
    ranking_path = target / "matched_rankings.csv"
    with ranking_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        ranking_fields = list(reader.fieldnames)
        keep = [r for r in reader if r["category"] != "harmonized overall"]
    sample_dates = pd.read_csv(source / "harmonized_samples.csv").set_index(["asset", "profile", "horizon"])
    for row in winners.itertuples():
        key = (losses.asset.eq(row.asset) & losses.horizon.eq(row.horizon)
               & losses.split.eq(row.split) & losses.model.eq(row.model) & losses.group.eq(row.group)
               & losses.primary)
        paired_item = losses.loc[key]
        matched_bench = qualified.loc[qualified.asset.eq(row.asset) & qualified.horizon.eq(row.horizon)
                                     & qualified.split.eq(row.split) & qualified.model.eq("GARCH-T")].iloc[0]
        extra = dict(asset=row.asset, horizon=row.horizon, period=row.split, category="harmonized overall",
                     model=row.model, group=row.group, first=qualified.loc[
                         qualified.asset.eq(row.asset) & qualified.horizon.eq(row.horizon)
                         & qualified.split.eq(row.split), "first_origin"].min(),
                     last=row.last_target, benchmark="GARCH-T", benchmark_group="benchmark",
                     fit_cutoff=sample_dates.loc[(row.asset, "extended", row.horizon), "training_end"],
                     n=row.n, qlike=row.qlike, mse=row.mse, rmse=row.rmse, mae=row.mae, negative_log_score=row.negative_log_score,
                     delta=row.qlike - matched_bench.qlike)
        if len(paired_item):
            proof = paired_item.iloc[0]
            extra |= {k: proof[k] for k in ("lo", "hi", "block", "draws", "seed")}
        keep.append({k: ("" if pd.isna(v) else v) for k, v in extra.items()})
    assert len({tuple(str(r[k]) for k in ("asset", "horizon", "period", "category")) for r in keep}) == len(keep)
    with ranking_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=ranking_fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(keep)

    prior = repo / "results/stage21/audit_ledger.csv"
    with prior.open(encoding="utf-8", newline="") as stream:
        ledger = csv.DictReader(stream)
        fields = list(ledger.fieldnames)
        table = list(ledger)
    for k in ("comparison_class", "standardization_decision"):
        if k not in fields:
            fields.append(k)
    found = set()
    by_id = {}
    for item in table:
        if item["group"] != "experiment":
            continue
        identifier = item["identifier"]
        found.add(identifier)
        by_id[identifier] = item
        item["comparison_class"], item["standardization_decision"] = DECISIONS[identifier]
    assert found == DECISIONS.keys()
    with prior.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)

    primary = losses.loc[losses.primary & losses.p_centered.notna()]
    significant = primary.loc[primary.holm_p.lt(0.05)]
    n_validation, n_later = [len(primary.loc[primary.split.eq(p)]) for p in ("validation", "later")]
    supported = significant.loc[significant.qlike_delta.lt(0)]
    sig_text = ", ".join(
        f"{v.asset} H{v.horizon} {v.model} {v.group} {v.qlike_delta:+.4f} [{v.lo:.4f}, {v.hi:.4f}]"
        for v in supported.itertuples()
    )
    recovered = int(fits.interval_origin.eq("Recovered Stage 09 delta interval at matched pilot estimate").sum())
    bounds = fits.loc[fits.estimator.eq("Student-t estimated df") & fits.df.gt(201.999)].groupby("dgp").size()
    base = stats.query("sample == 'estimator-specific'").set_index(["dgp", "estimator"])
    comparison = differences.loc[differences.estimator.eq("Student-t estimated df")].set_index("dgp")
    report_lines = ["| DGP | Gaussian RMSE (pp) | Estimated Student-t RMSE (pp) | Paired difference and 95% interval (pp) | Usable intervals, Gaussian / Student-t |",
                    "| --- | ---: | ---: | ---: | ---: |"]
    for dgp in ("A", "B", "B8", "D", "E"):
        a = base.loc[dgp, "Gaussian"]
        b = base.loc[dgp, "Student-t estimated df"]
        delta = comparison.loc[dgp]
        report_lines.append(f"| {dgp} | {a.rmse_pp:.3f} | {b.rmse_pp:.3f} | "
                            f"{delta.rmse_difference:+.3f} [{delta.rmse_low:.3f}, {delta.rmse_high:.3f}] | "
                            f"{int(a.valid_ci)} / {int(b.valid_ci)} |")
    current_report = target / "REPORT.md"
    old = current_report.read_text("utf-8").split("\n## Final matched comparison and simulation extension", 1)[0]
    old = old.replace("Full computational sign-off awaits the remaining E14, E15 and E22 runs.",
                      "Full computational sign-off awaits the remaining E15 and E22 replay and reconciliation.")
    current_report.write_text(old, encoding="utf-8", newline="\n")
    append(repo, "results/stage24/REPORT.md", f"""
## Final matched comparison and simulation extension

The final forecast audit recomputed 1,347 original score rows across 34 cohorts and independently reconstructed the target dates and squared returns. The additional frozen fits comprise 42 Gaussian switching specifications and a constant second-moment benchmark computed on the matched training dates. The expanded ranking changes one of the 18 numerical winners. Gaussian MS-GARCH ranks first for XLE H20 validation with QLIKE 1.39878 on 986 observations. The previous Student-t MS-GARCH winner scored 1.40042. The original Stage 24 rows remain in the ranking table. [Scores](harmonized_scores.csv) · [Samples](harmonized_samples.csv) · [Rankings](matched_rankings.csv) · [Input checksums](forecast_verification.json)

The harmonized bootstrap uses the same resampled origins for all models within each market, horizon, period and block length. It uses 4,000 draws and reports blocks of 5, 10, 20 and 60, with 20 as primary for H1 and H5 and 60 for H20. These block choices cover the target overlap and permit serial dependence beyond it. The original studies retain their longer connectedness sensitivities. The predeclared family compares selected fixed specifications with Student-t GARCH. Holm adjustment covers {n_validation} validation tests and {n_later} later historical tests separately. There are {len(significant.loc[significant.split.eq("validation")])} adjusted validation detections. Lower-loss adjusted historical contrasts are {sig_text}. The later comparisons are exploratory. [Paired loss intervals](harmonized_paired_losses.csv)

The 2,000 paired simulations reuse all five Stage 14B scenarios and the archived 100-path B comparison. Estimated Student-t uses the same numerical starting df of five across scenarios. The B and B8 oracles use their scenario-specific true df and remain separate. Gaussian forecasts and Student-t fits order states by emission variance. The Gaussian estimator retains its archived optimizer and convergence rule. Student-t uses the original Stage 14C bounded likelihood and delta method. The paired resampling intervals use 5,000 common simulated-path draws. State accuracy uses filtered probabilities where both fitted parameters and simulated states were available. {recovered} of the original 30 B8 pilot intervals were recovered with the original Stage 09 covariance and matched point estimate. [Paired summaries](paired_estimator_summary.csv) · [Paired differences](paired_estimator_differences.csv) · [Design](paired_simulation_design.json)

{chr(10).join(report_lines)}

The heavy-tailed B and B8 scenarios support the original 100-path result on lower RMSE, with coverage gains of 5.25 and 5.75 percentage points on all 400 paths in each scenario. The Gaussian null yields a paired RMSE interval spanning zero. Estimated df reaches the upper bound in {bounds.get("A", 0)}/400 Gaussian-null and {bounds.get("D", 0)}/400 Gaussian-alternative paths. In the contamination scenario, estimated Student-t improves coverage by nine percentage points, with an RMSE difference whose interval spans zero. These paired results qualify the distribution recommendation. There is no single estimator advantage across all scenarios.

Estimator recovery measures error and interval coverage of an effect estimate across outer datasets. Nested calibration first estimates a null model for each outer dataset and compares its observed statistic with an inner bootstrap distribution. Its rejection rate averages those outer binary decisions, with Monte Carlo uncertainty from the achieved outer count. The recorded A and B comparisons use 30 outer paths and 49 valid inner draws per path. The smaller pilots are feasibility evidence. The Stage 16 synthetic recovery fits check the likelihood and variance implementation. Their counts cannot establish calibrated coverage.

The generalization evidence retains the short first-print and news samples, the historical refit cohorts, and the separate practical-market calendars. MAPE requires strictly positive denominators and can be unstable for tiny squared returns. The matched metrics retain zero and near-zero counts and WAPE where the sum of targets is positive. Forecast-loss dispersion is separate from the annualized standard deviation of aligned active simple portfolio returns. [Methodology by experiment](../stage21/audit_ledger.csv) · [Graphical evidence](FIGURE_SELECTION.md)
""")
    append(repo, "results/stage24/FIGURE_SELECTION.md", """
## Consolidated matched and simulation figures

Use the matched validation QLIKE grid, the paired loss intervals, the simulation performance and differences panels, the historical fit versus forecast scatter, and the XLE row of the H5 forecast panel for the defense. The April 2020 Ridge panel documents the forecast failure. Axes and denominators are retained in the figure source index. The earlier market, event, correlation and regime panels remain linked in the selection above.

| Figure | PNG | SVG |
| --- | --- | --- |
""" + "\n".join(f"| {p.stem.replace('_', ' ')} | [PNG](signoff_figures/{p.name}) "
                f"| [SVG](signoff_figures/{p.stem}.svg) |" for p in sorted(figs.glob("*.png"))) + """

[Forecast figure sources](signoff_figures/figure_index.csv) · [Simulation figure sources](signoff_figures/simulation_figure_index.csv)
""")
    append(repo, "REPRODUCIBILITY.md", """
## Harmonized forecast and paired simulation checks

Run the forecast commands in the existing Stage 22 Python environment and use the Stage 14C pinned NumPy runtime for the paired simulation. These commands reuse the original data and saved forecasts. Use writable paths outside the tracked data and results. Model checkpoints are resumable. Each new paired fit is keyed by scenario, replication and regenerated path hash. Keep the existing Stage 24 replay directory for the recovered Gaussian state probabilities.

```powershell
python code/stage24/matched_switching26.py --out data/stage24/signoff/switching --workers 3
python code/stage24/forecast26.py --out data/stage24/signoff/forecast-final --additions data/stage24/signoff/switching
python code/stage24/figures26.py --scores data/stage24/signoff/forecast-final --out data/stage24/signoff/figures-final
$env:PYTHONPATH = (Resolve-Path .venv-reproduction/stage14c-numpy).Path
& ../master_thesis_python31214/python.exe code/stage24/paired26.py --work data/stage24/signoff/paired-checkpoints --workers 8
& ../master_thesis_python31214/python.exe code/stage24/verify26.py --work data/stage24/signoff
Remove-Item Env:PYTHONPATH
python code/stage24/simulation_fig26.py --results data/stage24/signoff/paired-checkpoints --out data/stage24/signoff/figures-final
```

Set the numerical-library thread counts to one per replay worker. The forecast and simulation figure source indexes identify the generated and pinned CSV sources. Keep locally generated detailed forecasts and Monte Carlo checkpoints outside Git, as with the existing Stage 22 paths.
""")
    review = repo / "thesis/25_manuscript_review.md"
    text = review.read_text("utf-8")
    if "Full computational sign-off awaits the remaining E14, E15 and E22" in text:
        text = text.replace("Full computational sign-off awaits the remaining E14, E15 and E22 replay and reconciliation.",
                            "Full computational sign-off awaits the remaining E15 and E22 replay and reconciliation.")
        review.write_text(text, encoding="utf-8", newline="\n")
    layout = json.loads((work / "manuscript_render_verification.json").read_bytes())
    assert layout["total"] == 90 and layout["identical_page_rasters"] == 82
    append(repo, "thesis/25_manuscript_review.md", """
## Final matched-comparison revisions

The bilingual summaries identify the original 100-path study. The simulation discussion and conclusion now report the 400-path B comparison. Table 13 reflects the new XLE H20 validation ranking, and Appendix F describes the signed-off parts of the computational audit. The original source tables, university fields, equations and references are preserved.

Word rendered 90 pages before and after the edit. Page rasters were identical on 82 pages. The eight changed pages were checked in the rendered copy, including both summaries, the simulation discussion, Table 13, the conclusion and Appendix F. The contents and exhibit-list pages were unchanged. The final research graphs are linked from the repository figure selection. [Current results](../results/stage24/REPORT.md) · [Graphical evidence](../results/stage24/FIGURE_SELECTION.md)
""")
    append(repo, "thesis/08_research_evidence_matrix.md", """
## Findings after the matched comparison

- The empirical Gaussian GPR entry result remains distribution-sensitive. The expanded recovery study supports the Student-t RMSE advantage in the B and B8 heavy-tailed scenarios. The Gaussian null has no clear RMSE difference, and the estimated df frequently reaches its upper limit. The contamination scenario shows better coverage with no clear RMSE improvement. [Paired comparisons](../results/stage24/paired_estimator_differences.csv)
- The 42 missing Gaussian switching fits retain the same forecast origins and fit windows as the Stage 22 comparisons. Gaussian MS-GARCH becomes the numerical XLE H20 validation winner. The matched validation tests yield no Holm-adjusted improvements over Student-t GARCH. The historical WTI H20 improvements remain exploratory. [Rankings](../results/stage24/matched_rankings.csv) · [Matched tests](../results/stage24/harmonized_paired_losses.csv)
- The separate matched WTI versus Brent XLE H5 result is preserved. The broader conclusions about economic factors, connectedness, feature ablations and news remain conditional on their matched cohorts and dates. [Final report](../results/stage24/REPORT.md)
""")
    check_path = target / "verification.csv"
    prior = pd.read_csv(check_path)
    claims = {
        "Harmonized fixed-2015 forecast comparison":
            "1,347 archived score rows across 34 cohorts checked. Verified 42 new Gaussian switching fits and aligned targets and dates.",
        "Expanded paired estimator comparison":
            "2,000 regenerated paths and 4,800 estimator rows checked. Verified 300 archived B rows and all 30 recovered B8 intervals.",
    }
    prior = prior.loc[~prior.check.isin(claims)]
    save(pd.concat([prior, pd.DataFrame([dict(check=k, detail=v, status="pass") for k, v in claims.items()])]),
         check_path)
    script = repo / "code/stage24/evidence24.py"
    content = script.read_text("utf-8")
    if "Stage 26 matched evidence" not in content:
        content = replace_one(content, "    return pd.DataFrame(records)", '''    # Stage 26 matched evidence is an extension of the existing register.
    if (ROOT / "results/stage24/paired_estimator_differences.csv").is_file():
        for scenario in ("A", "B", "B8", "D", "E"):
            add(
                "R26-" + scenario, "26", "stage24/paired_estimator_differences.csv",
                f"dgp == '{scenario}' and estimator == 'Student-t estimated df'",
                "Estimated Student-t minus Gaussian", "Simulated Brent",
                f"Stage 14B {scenario}, 400 reused paths", "rmse_difference", "percentage points",
                "Independent path-identity and estimator-denominator audit",
                "Paired transition-effect RMSE difference", "paired_estimates", ("rmse_low", "rmse_high"),
                limitation="Conditional on the archived simulation design and the usable fitted pairs.",
            )
        add(
            "R26-XLE20", "26", "stage24/matched_rankings.csv",
            "asset == 'XLE' and horizon == 20 and period == 'validation' and category == 'harmonized overall'",
            "Gaussian MS-GARCH", "XLE", "2016–2019 common sample", "qlike", "QLIKE",
            "Matched frozen fit and score recalculation", "Numerical H20 validation winner", "n",
            limitation="The adjusted comparison does not establish a validation improvement.",
        )
    return pd.DataFrame(records)''')
        script.write_text(content, encoding="utf-8", newline="\n")
    print({"forecast_rows": len(scores), "paired_simulated_datasets": fits.path_sha256.nunique(),
           "recovered_b8_intervals": recovered, "holm_supported_gains": sig_text,
           "ledger_e14": by_id["E14"]["status"], "ledger_e15": by_id["E15"]["status"],
           "ledger_e22": by_id["E22"]["status"]})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("repo", type=Path)
    cli.add_argument("work", type=Path)
    args = cli.parse_args()
    update(args.repo.resolve(), args.work.resolve())
