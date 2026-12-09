"""Plot complete paired simulation results with the achieved inference denominators."""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figures26 import export

SCENARIOS = ("A", "B", "B8", "D", "E")
NAMES = ("Gaussian", "Student-t estimated df", "Student-t oracle")
COLORS = dict(zip(NAMES, ("#165a92", "#00816e", "#8f4798"), strict=True))


def point(ax, x, y, low, high, color):
    if np.isfinite(low) and np.isfinite(high):
        ax.vlines(x, low, high, color=color, lw=1.2)
    if np.isfinite(y):
        ax.scatter(x, y, color=color, s=22, zorder=3)


def main(repo, results, dest):
    sys.path.insert(0, str(repo / "code/stage14c"))
    from simulation_validation import wilson

    dest.mkdir(parents=True, exist_ok=True)
    paths = {name: results / f"paired_{name}.csv" for name in
             ("path_fits", "estimator_summary", "estimator_differences")}
    def source(key):
        return "data", paths[key].name, paths[key]

    fits = pd.read_csv(paths["path_fits"])
    summaries = pd.read_csv(paths["estimator_summary"]).query("sample == 'estimator-specific'")
    differences = pd.read_csv(paths["estimator_differences"])
    assert len(fits) == 4800 and summaries.attempted.eq(400).all()
    print("Rendering simulation performance", flush=True)
    book = []
    fig, grid = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    titles = ("RMSE (pp)", "Mean bias (pp)", "Coverage among usable intervals", "Mean interval width (pp)",
              "False-positive rate or power", "State classification accuracy")
    for ax, title in zip(grid.flat, titles, strict=True):
        ax.set_xticks(range(len(SCENARIOS)), SCENARIOS)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", alpha=0.25)
    for axis, ref in ((grid[0, 1], 0), (grid[0, 2], 0.95), (grid[1, 1], 0.05)):
        axis.axhline(ref, color="0.4", lw=1, ls="--")
    for row in summaries.itertuples():
        name, scenario = row.estimator, row.dgp
        x = SCENARIOS.index(scenario) + (NAMES.index(name) - 1) * 0.18
        color = COLORS[name]
        data = fits.loc[fits.dgp.eq(scenario) & fits.estimator.eq(name)]
        valid = data.dropna(subset=["low_pp", "high_pp"])
        width = valid.high_pp - valid.low_pp
        wse = width.std() / np.sqrt(len(width))
        acc = data.state_accuracy.dropna()
        ase = acc.std() / np.sqrt(len(acc)) if len(acc) else np.nan
        rejection = valid.reject_zero.mean()
        lo, hi = wilson(int(valid.reject_zero.sum()), len(valid)) if len(valid) else (np.nan, np.nan)
        plotted = (
            (row.rmse_pp, row.rmse_low, row.rmse_high),
            (row.bias_pp, row.bias_pp - 1.96 * row.bias_mcse_pp, row.bias_pp + 1.96 * row.bias_mcse_pp),
            (row.coverage, row.coverage_low, row.coverage_high),
            (width.mean(), width.mean() - 1.96 * wse, width.mean() + 1.96 * wse),
            (rejection, lo, hi),
            (acc.mean(), acc.mean() - 1.96 * ase, acc.mean() + 1.96 * ase),
        )
        for ax, (y, low, high) in zip(grid.flat, plotted, strict=True):
            point(ax, x, y, low, high, color)
    handles = [plt.Line2D([0], [0], color=COLORS[n], marker="o", linestyle="none", label=n) for n in NAMES]
    fig.legend(handles=handles, ncols=3, loc="outside lower center", frameon=False)
    fig.suptitle("Monte Carlo recovery on 400 shared paths per scenario", fontsize=15)
    export(fig, dest, "paired_simulation_performance",
           "Bands show simulation uncertainty. D is the power scenario. Oracle uses known df only in B and B8.",
           [source("path_fits"), source("estimator_summary")], book)

    print("Rendering simulation distributions", flush=True)
    fig, grid = plt.subplots(3, 5, figsize=(14, 8), layout="constrained", sharex="row")
    for j, scenario in enumerate(SCENARIOS):
        current = fits.loc[fits.dgp.eq(scenario)]
        true = current.true_pp.unique().item()
        grid[0, j].set_title(f"Scenario {scenario}  •  true {true:.2f} pp", loc="left")
        grid[0, j].axvline(true, color="0.3", ls="--", lw=1)
        grid[1, j].axvline(0, color="0.3", ls="--", lw=1)
        for i, estimator in enumerate(NAMES):
            values = current.loc[current.estimator.eq(estimator), "estimate_pp"].dropna()
            if len(values):
                box = grid[0, j].boxplot(values, positions=[i], orientation="horizontal",
                                       patch_artist=True, showfliers=True, widths=0.42)
                box["boxes"][0].set(facecolor=COLORS[estimator], alpha=0.45)
        pair = current.pivot(index="replication", columns="estimator", values="error_pp")
        paired = (pair[NAMES[1]] - pair[NAMES[0]]).dropna()
        if len(paired):
            grid[1, j].hist(paired, bins=28, color=COLORS[NAMES[1]], alpha=0.8)
        df = current.loc[current.estimator.eq(NAMES[1]), "df"].dropna()
        if len(df):
            grid[2, j].hist(df, bins=np.geomspace(2, 203, 30), color=COLORS[NAMES[1]], alpha=0.8)
            grid[2, j].set_xscale("log")
        for row in range(3):
            grid[row, j].grid(axis="x", alpha=0.2)
    grid[0, 0].set_ylabel("Estimator distributions")
    grid[1, 0].set_ylabel("Paired errors, t − Gaussian")
    grid[2, 0].set_ylabel("Estimated degrees of freedom")
    for ax in grid[0]:
        ax.set_xlabel("Estimated entry effect (pp)")
        ax.set_yticks(range(3), ["Gaussian", "Estimated t", "Oracle t"])
    for ax in grid[1]:
        ax.set_xlabel("Difference (pp)")
    for ax in grid[2]:
        ax.set_xlabel("Degrees of freedom")
    export(fig, dest, "paired_simulation_distributions", "Fitted effects, paired errors and estimated df by scenario",
           [source("path_fits")], book)

    print("Rendering paired differences and calibration", flush=True)
    fig, grid = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for axis, name in zip(grid[0], ("rmse", "bias", "coverage"), strict=True):
        axis.axhline(0, color="0.35", lw=1, ls="--")
        axis.set_xticks(range(len(SCENARIOS)), SCENARIOS)
        axis.set_title(f"Paired {name} difference", loc="left")
        for row in differences.to_dict("records"):
            x = SCENARIOS.index(row["dgp"]) + (NAMES.index(row["estimator"]) - 1) * 0.18
            point(axis, x, row[f"{name}_difference"], row[f"{name}_low"], row[f"{name}_high"],
                  COLORS[row["estimator"]])
    for axis, field in zip(grid[1], ("convergence_rate", "transition_boundary_rate", "parameter_bound_rate"), strict=True):
        axis.set_title(field.replace("_", " ").capitalize(), loc="left")
        axis.set_xticks(range(len(SCENARIOS)), SCENARIOS)
        for row in summaries.itertuples():
            rate = getattr(row, field)
            n = row.attempted if field == "convergence_rate" else row.valid_estimates
            if field == "transition_boundary_rate":
                n = fits.loc[fits.dgp.eq(row.dgp) & fits.estimator.eq(row.estimator), "transition_boundary"].count()
            if np.isfinite(rate) and n:
                lo, hi = wilson(round(rate * n), n)
                x = SCENARIOS.index(row.dgp) + (NAMES.index(row.estimator) - 1) * 0.18
                point(axis, x, rate, lo, hi, COLORS[row.estimator])
    fig.legend(handles=handles, ncols=3, loc="outside lower center", frameon=False)
    export(fig, dest, "paired_simulation_differences", "Paired 95% resampling intervals and fit diagnostics",
           [source("estimator_summary"), source("estimator_differences"), source("path_fits")], book)

    historical = repo / "results/14c_heavy_tail/simulation_estimator_comparison.csv"
    calibration = repo / "results/14c_heavy_tail/bootstrap_calibration.csv"
    early = pd.read_csv(historical).set_index("estimator")
    cal = pd.read_csv(calibration)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    tags = ("gaussian_m5", "t_estimated_df", "t_fixed_true_df5")
    for i, (name, tag) in enumerate(zip(NAMES, tags, strict=True)):
        this = summaries.loc[summaries.dgp.eq("B") & summaries.estimator.eq(name)].iloc[0]
        x = i + np.array([-0.16, 0.16])
        axes[0].plot(x, [early.loc[tag, "rmse_pp"], this.rmse_pp], marker="o", color=COLORS[name], label=name)
        axes[1].plot(x, [early.loc[tag, "coverage"], this.coverage], marker="o", color=COLORS[name])
    axes[0].set_title("Scenario B RMSE (pp)")
    axes[1].set_title("Scenario B interval coverage")
    axes[1].axhline(0.95, color="0.35", ls="--", lw=1)
    for axis in axes[:2]:
        axis.set_xticks(range(3), ["Gaussian", "Estimated t", "Oracle t"], rotation=20)
        axis.set_xlabel("Left point: original 100. Right point: all 400.")
    for i, row in enumerate(cal.itertuples()):
        point(axes[2], i, row.bootstrap_rate, row.wilson95_low, row.wilson95_high, COLORS[NAMES[0]])
    axes[2].axhline(0.05, color="0.35", ls="--", lw=1)
    axes[2].set_xticks(range(len(cal)), [f"{r.dgp}\nn={r.completed_outer}, B={r.inner_valid_per_test}" for r in cal.itertuples()])
    axes[2].set_title("Nested calibration rejection rate")
    export(fig, dest, "paired_simulation_history_and_calibration",
           "Original 100 B paths are a subset of the 400. The separate nested calibration resamples 49 times per test.",
           [source("estimator_summary"), ("historical", historical.relative_to(repo).as_posix(), historical),
            ("calibration", calibration.relative_to(repo).as_posix(), calibration)], book)
    pd.DataFrame(book).to_csv(dest / "simulation_figure_index.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    cli.add_argument("--results", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    main(args.repo.resolve(), args.results.resolve(), args.out.resolve())
