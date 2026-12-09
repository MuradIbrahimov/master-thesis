"""Publication figures from the harmonized score tables and pinned forecasts."""

import argparse
import hashlib
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MARKETS = ("Brent", "WTI", "XLE")
HORIZONS = (1, 5, 20)
COLORS = {"baseline": "#67737a", "garch": "#165a92", "switching": "#00816e",
          "ridge": "#8f4798", "tree": "#b65500", "neural": "#a03047"}
DISPLAY = {
    "Constant": ("Constant", "baseline"), "Historical": ("Historical", "baseline"),
    "EWMA": ("EWMA", "baseline"), "HAR": ("HAR", "baseline"),
    "HAR-X3-W": ("WTI HAR", "baseline"), "HAR-X3-B": ("Brent HAR", "baseline"),
    "GARCH-G": ("Gaussian GARCH", "garch"), "GARCH-T": ("Student-t GARCH", "garch"),
    "MS-T": ("Student-t Markov", "switching"), "MS-GARCH-T": ("Student-t MS-GARCH", "switching"),
    "MS-GARCH-VO-T": ("VIX/OVX MS-GARCH", "switching"),
    "Ridge": ("Ridge F1", "ridge"), "XGBoost": ("XGBoost F1", "tree"),
    "RNN": ("RNN F1", "neural"), "LSTM": ("LSTM F1", "neural"),
    "MS-G": ("Gaussian Markov", "switching"), "MS-GARCH-G": ("Gaussian MS-GARCH", "switching"),
    "MS-G-GPR": ("Gaussian Markov + GPR", "switching"), "MS-G-VIX": ("Gaussian Markov + VIX", "switching"),
    "MS-G-GPR-VIX": ("Gaussian Markov + GPR/VIX", "switching"),
    "MS-G-OVX": ("Gaussian Markov + OVX", "switching"),
}
SWITCHING = {name for name, (_, family) in DISPLAY.items() if family == "switching"} | {"GARCH-G", "GARCH-T"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "svg.fonttype": "none", "savefig.dpi": 300})


def colors(models):
    return [COLORS[DISPLAY[model][1]] for model in models]


def export(fig, output, stem, description, sources, provenance):
    for extension in ("png", "svg"):
        path = output / f"{stem}.{extension}"
        fig.savefig(path, bbox_inches="tight", facecolor="white")
        if extension == "svg":
            content = path.read_text("utf-8")
            path.write_text(re.sub(r"[ \t]+(?=\n)", "", content), encoding="utf-8", newline="\n")
    plt.close(fig)
    for role, name, path in sources:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        provenance.append(dict(figure=stem, description=description, source_role=role,
                               source=name, source_sha256=digest))


def rankings(scores, output, source, book, metric, split, switching=False):
    labels = {"qlike": "QLIKE", "rmse": "RMSE (%²)", "mae": "MAE (%²)"}
    fig, grid = plt.subplots(3, 3, figsize=(15, 11), layout="constrained")
    for i, asset in enumerate(MARKETS):
        for j, horizon in enumerate(HORIZONS):
            ax = grid[i, j]
            cut = scores.loc[scores.asset.eq(asset) & scores.horizon.eq(horizon)
                             & scores.split.eq(split)].sort_values(metric)
            ax.barh([DISPLAY[model][0] for model in cut.model], cut[metric], color=colors(cut.model))
            ax.invert_yaxis()
            ax.set_title(f"{asset} H{horizon}  •  {cut.n.iat[0]:,} paired observations", loc="left")
            ax.set_xlabel(labels[metric])
            ax.tick_params(axis="y", labelsize=7.8)
            ax.grid(axis="x", alpha=0.25)
    fig.suptitle(f"{labels[metric]} on matched {split} samples", fontsize=16)
    prefix = "switching_" if switching else ""
    export(fig, output, f"{prefix}{metric}_{split}", f"Models ranked by {metric} on identical {split} observations",
           [("data", source.name, source)], book)


def forest(intervals, output, source, book, split):
    fig, grid = plt.subplots(3, 3, figsize=(15, 11), layout="constrained")
    for i, asset in enumerate(MARKETS):
        for j, h in enumerate(HORIZONS):
            ax = grid[i, j]
            cut = intervals.loc[intervals.asset.eq(asset) & intervals.horizon.eq(h)
                                & intervals.split.eq(split) & intervals.primary].sort_values("qlike_delta")
            ax.axvline(0, color="0.35", lw=1, linestyle="--")
            for yi, row in enumerate(cut.itertuples()):
                color = colors([row.model])[0]
                if np.isfinite(row.lo) and np.isfinite(row.hi):
                    ax.hlines(yi, row.lo, row.hi, color=color, lw=1.5)
                ax.scatter(row.qlike_delta, yi, c=color, marker="D" if row.holm_p < 0.05 else "o", s=18)
            ax.set_yticks(range(len(cut)), [DISPLAY[m][0] for m in cut.model], fontsize=7.8)
            ax.invert_yaxis()
            ax.set_title(f"{asset} H{h}  •  block {int(cut.block.iat[0])}, n={cut.n.iat[0]:,}", loc="left")
            ax.set_xlabel("QLIKE difference from Student-t GARCH")
            ax.grid(axis="x", alpha=0.25)
    fig.suptitle(f"Paired forecast losses in {split}, 95% block-bootstrap intervals", fontsize=15)
    export(fig, output, f"paired_qlike_{split}",
           "Diamond marks Holm-adjusted p < 0.05 within the period. Negative differences favor the named model.",
           [("data", source.name, source)], book)


def h5_paths(data, output, source, book):
    fig, grid = plt.subplots(3, 2, figsize=(12, 8), layout="constrained", sharex=True)
    selection = ("Ridge", "XGBoost", "LSTM", "MS-GARCH-T")
    for i, asset in enumerate(MARKETS):
        subset = data.loc[data.asset.eq(asset) & data.split.eq("later")]
        reference = subset.loc[subset.model.eq("Ridge")].sort_values("date").set_index("date")
        observed = reference[["actual", "benchmark_prediction"]].resample("ME").mean()
        grid[i, 0].plot(observed.index, observed.actual, color="0.23", lw=0.9, label="Observed")
        grid[i, 0].plot(observed.index, observed.benchmark_prediction, color=COLORS["garch"], lw=1,
                        ls="--", label="Student-t GARCH")
        for m in selection:
            c = subset.loc[subset.model.eq(m)].sort_values("date").set_index("date")
            grid[i, 1].plot(c.index, c.qlike_delta.cumsum(), color=colors([m])[0], lw=1,
                            label=DISPLAY[m][0])
            if m == "Ridge":
                monthly = c.prediction.resample("ME").mean()
                grid[i, 0].plot(monthly.index, monthly, color=COLORS["ridge"], lw=1, label="Ridge F1")
        grid[i, 0].set_ylabel(f"{asset} (%²)")
        grid[i, 1].axhline(0, color="0.4", lw=0.8, ls="--")
        for axis in grid[i]:
            axis.grid(alpha=0.2)
    grid[0, 0].set_title("Monthly mean of observed and forecast H5 targets", loc="left")
    grid[0, 1].set_title("Cumulative QLIKE difference from Student-t GARCH", loc="left")
    grid[0, 0].legend(frameon=False, loc="upper right", fontsize=8)
    grid[0, 1].legend(frameon=False, fontsize=8, loc="best")
    export(fig, output, "h5_forecast_and_loss", "Time alignment and loss concentration in later evaluation",
           [("data", source.name, source)], book)


def ridge_failure(repo, output, book):
    paths = repo / "data/stage23/forecast_paths.csv"
    report = repo / "results/stage24/brent_ridge_extrapolation.csv"
    label = "F5 plus GPR variants and conflict"
    data = pd.read_csv(paths, parse_dates=["date"], low_memory=False)
    sample = data.loc[(data.asset == "Brent") & data.horizon.eq(5) & data.case.eq("news")
                      & data.model.eq("Ridge") & data.group.eq(label) & data.split.eq("later")].copy()
    sample["qlike"] = np.log(sample.prediction) + sample.actual / sample.prediction
    expected = pd.read_csv(report).set_index("group").loc[label]
    worst = sample.loc[sample.qlike.idxmax()]
    assert worst.date == pd.Timestamp(expected.worst_date)
    np.testing.assert_allclose(worst[["actual", "prediction", "qlike"]].to_numpy(float),
                               expected[["worst_actual", "worst_prediction", "worst_qlike"]].to_numpy(float),
                               rtol=2e-8)
    april = sample.loc[sample.date.between("2020-03-01", "2020-05-29")]
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, layout="constrained")
    axes[0].plot(april.date, april.actual, color="0.22", label="Observed target")
    axes[0].plot(april.date, april.prediction, color=COLORS["ridge"], label="Ridge forecast")
    axes[0].set_yscale("symlog", linthresh=0.001)
    axes[0].set_ylabel("H5 second moment (%²)")
    axes[0].legend(frameon=False)
    axes[1].plot(april.date, april.qlike, color=COLORS["ridge"])
    axes[1].set_yscale("symlog", linthresh=1)
    axes[1].set_ylabel("QLIKE per origin")
    axes[1].annotate(f"{worst.date:%d %b}: {worst.qlike:,.0f}", (worst.date, worst.qlike),
                     xytext=(12, -16), textcoords="offset points")
    for ax in axes:
        ax.axvline(worst.date, color="0.45", ls="--", lw=0.8)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Brent H5 Ridge extrapolation failure, April 2020", fontsize=14)
    export(fig, output, "brent_ridge_april_2020", "Targets, forecasts and QLIKE with the extreme loss retained",
           [("stored forecast", paths.relative_to(repo).as_posix(), paths),
            ("verified diagnostic", report.relative_to(repo).as_posix(), report)], book)


def fit_vs_forecast(repo, output, book):
    fig, grid = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    sources = []
    for axis, stage, block, description in zip(grid, (19, 20), (20, 60), ("Economic factors", "Connectedness"), strict=True):
        root = repo / f"results/stage{stage}"
        fitted, losses = root / "training_model_comparison.csv", root / "paired_loss_intervals.csv"
        training = pd.read_csv(fitted)[["market", "sample", "model", "ll", "n"]]
        data = pd.read_csv(losses).rename(columns={"restricted_model": "restricted", "extended_model": "extended",
                                                  "block_length": "block"})
        data = data.loc[data.split.eq("later") & data.metric.str.casefold().eq("qlike")
                        & data.block.eq(block) & data.draws.gt(0)]
        for label in ("restricted", "extended"):
            t = training.rename(columns={"model": label, "ll": f"ll_{label}", "n": f"n_{label}"})
            data = data.merge(t, on=["market", "sample", label], validate="many_to_one")
        data = data.loc[data.n_restricted.eq(data.n_extended) & ~data.restricted.eq(data.extended)]
        assert not data.empty
        data = data.assign(gain=1000 * (data.ll_extended - data.ll_restricted) / data.n_restricted)
        sidecar = output / f"fit_vs_forecast_stage{stage}.csv"
        data.to_csv(sidecar, index=False, lineterminator="\n", float_format="%.12g")
        axis.axhline(0, color="0.35", ls="--", lw=1)
        axis.axvline(0, color="0.35", ls=":", lw=0.8)
        for market, color in (("Brent", COLORS["garch"]), ("WTI", COLORS["switching"])):
            group = data.loc[data.market.eq(market)]
            axis.vlines(group.gain, group.ci_low, group.ci_high, color=color, alpha=0.25, lw=0.8)
            axis.scatter(group.gain, group.difference, color=color, alpha=0.7, s=12, label=market)
        axis.set(xlabel="Training log-likelihood gain per 1,000 observations",
                 ylabel="Later paired QLIKE change", title=f"{description}, block {block}")
        axis.legend(frameon=False)
        sources.extend((item.stem, item.relative_to(repo).as_posix(), item) for item in (fitted, losses))
        sources.append(("plotted comparisons", sidecar.name, sidecar))
    fig.suptitle("Training fit improvement and later forecast performance", fontsize=14)
    export(fig, output, "historical_fit_vs_forecast", "Restricted and expanded fits compared within recorded samples",
           sources, book)


def main(repo, scores, out):
    out.mkdir(parents=True, exist_ok=True)
    score_path = scores / "harmonized_scores.csv"
    interval_path = scores / "harmonized_paired_losses.csv"
    h5_path = scores / "h5_graph_paths.csv"
    frame = pd.read_csv(score_path)
    frame = frame.loc[frame.profile.eq("extended") & frame.asset.isin(MARKETS)
                      & frame.apply(lambda r: r.model in DISPLAY
                                    and r.group == ("F1" if r.model in {"Ridge", "XGBoost", "RNN", "LSTM"}
                                                    else "benchmark"), axis=1)]
    interval = pd.read_csv(interval_path)
    book = []
    principal = frame.loc[~frame.model.str.startswith(("MS-G-", "MS-GARCH-G")) & frame.model.ne("MS-G")]
    principal_intervals = interval.loc[interval.model.isin(principal.model.unique())]
    for split in ("validation", "later"):
        for metric in ("qlike", "rmse", "mae"):
            rankings(principal, out, score_path, book, metric, split)
        forest(principal_intervals, out, interval_path, book, split)
        rankings(frame.loc[frame.model.isin(SWITCHING)], out, score_path, book, "qlike", split, switching=True)
    h5_paths(pd.read_csv(h5_path, parse_dates=["date"]), out, h5_path, book)
    ridge_failure(repo, out, book)
    fit_vs_forecast(repo, out, book)
    pd.DataFrame(book).to_csv(out / "figure_index.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    cli.add_argument("--scores", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    main(args.repo.resolve(), args.scores.resolve(), args.out.resolve())
