"""Export focused Stage 22 charts from the recorded numerical tables."""

import re

from design22 import HORIZONS, MARKETS, OUT, ROOT, read, save, sha256
from learn import MODELS

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "svg.hashsalt": "Stage 22",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
    }
)
COLORS = {"validation": "#166079", "later": "#a74e2e"}
PALETTE = {
    "XGBoost": "#336995",
    "RNN": "#679253",
    "LSTM": "#a85042",
    "GARCH-T": "#32363c",
    "MS-T": "#787c88",
    "MS-GARCH-T": "#84749c",
    "HAR": "#a6814c",
}


def export(fig, gallery, name, title, source, table=None):
    if table is not None:
        save(table, source)
    fig.suptitle(title, x=0.065, y=0.98, ha="left", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0.022, 0.028, 0.99, 0.90))
    for extension in ("png", "svg"):
        path = OUT / "figures" / f"{name}.{extension}"
        fig.savefig(
            path, dpi=240, metadata={"Date": None} if extension == "svg" else None
        )
        if extension == "svg":
            raw = path.read_bytes().replace(b"\r\n", b"\n")
            path.write_bytes(re.sub(rb"[ \t]+(?=\n)", b"", raw))
        gallery.append(
            dict(
                figure=name,
                title=title,
                file=path.relative_to(ROOT).as_posix(),
                source=source + ".csv",
                sha256=sha256(path),
            )
        )
    plt.close(fig)


def difference_grid(table, gallery, effect):
    subset = table.loc[
        table.comparison.eq(effect)
        & table.block.eq(60)
        & table.profile.eq("extended")
        & table.asset.isin(MARKETS)
        & table.model.isin(MODELS)
    ].copy()
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.1), sharey=True)
    labels = [f"{h} obs · {m}" for h in HORIZONS for m in MODELS]
    for ax, asset in zip(axes, MARKETS):
        slice_ = subset.loc[subset.asset.eq(asset)]
        for i, (h, m) in enumerate((h, m) for h in HORIZONS for m in MODELS):
            for row in slice_.loc[
                slice_.horizon.eq(h) & slice_.model.eq(m)
            ].itertuples():
                y = i + (0.14 if row.period == "validation" else -0.14)
                ax.hlines(y, row.lo, row.hi, color=COLORS[row.period], lw=1.5)
                ax.scatter(row.qlike_delta, y, color=COLORS[row.period], s=20, zorder=3)
        ax.axvline(0, color="#7d8288", ls="--", lw=0.8)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(len(labels) - 0.6, -0.4)
        ax.set_title(asset, loc="left")
        ax.set_xlabel("QLIKE difference")
    title = (
        "Financial risk added to own-market history"
        if effect == "financial"
        else "Regime probability added to volatility features"
    )
    fig.text(
        0.10,
        0.017,
        "Blue shows validation. Rust shows later historical evaluation. Bars are 95% block-60 intervals.",
        fontsize=9,
    )
    export(
        fig,
        gallery,
        "02_financial_risk" if effect == "financial" else "03_regime_ablation",
        title,
        f"{effect}_figure",
        subset,
    )


def benchmarks(gallery, table):
    tags = ["GARCH-T", "MS-T", "MS-GARCH-T", "HAR", *MODELS]
    data = table.loc[
        table.profile.eq("extended")
        & table.asset.isin(MARKETS)
        & table.model.isin(tags)
        & table.group.isin(["F1", "benchmark"])
        & table.split.isin(COLORS)
    ].copy()
    keys = ["asset", "horizon", "split"]
    base = data.loc[data.model.eq("GARCH-T")].set_index(keys).qlike
    data["delta"] = data.qlike - data.set_index(keys).index.map(base)
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.8), sharex=True)
    for ax, (period, asset) in zip(
        axes.ravel(), ((p, a) for p in COLORS for a in MARKETS)
    ):
        group = data.loc[data.asset.eq(asset) & data.split.eq(period)]
        for model, x in group.groupby("model"):
            x = x.sort_values("horizon")
            ax.plot(
                x.horizon,
                x.delta,
                marker="o",
                ms=4,
                color=PALETTE[model],
                lw=1.15,
                label=model,
            )
        ax.axhline(0, color="#808080", ls=":", lw=0.8)
        ax.set_xticks(HORIZONS)
        ax.set_title(f"{asset} · {period}")
    fig.supxlabel("Forecast horizon (native observations)", fontsize=10, y=0.028)
    for axis in axes[:, 0]:
        axis.set_ylabel("QLIKE minus Student-t GARCH")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=len(tags),
        loc="upper center",
        bbox_to_anchor=(0.53, 0.925),
        frameon=False,
        fontsize=9,
    )
    export(
        fig,
        gallery,
        "01_benchmarks_horizons",
        "Matched learning and econometric performance across horizons",
        "benchmark_figure",
        data,
    )


def learning(gallery):
    f = read("learning_curves")
    data = f.loc[
        f.asset.eq("XLE")
        & f.profile.eq("extended")
        & f.horizon.eq(5)
        & f.selected
        & f.fold.eq(2015)
    ].copy()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, model in zip(axes, MODELS):
        z = data.loc[data.model.eq(model)]
        ax.plot(z.step, z.fit_qlike, color="#535b69", label="Fit fold")
        ax.plot(z.step, z.fold_qlike, color="#a74e2e", label="2015 holdout")
        ax.set_title(model, loc="left")
        ax.set_xlabel("Trees" if model == "XGBoost" else "Epoch")
        ax.set_ylabel("QLIKE")
        ax.legend(frameon=False, fontsize=8)
    export(
        fig,
        gallery,
        "04_training_learning_curves",
        "Training and chronological holdout learning curves for XLE",
        "learning_figure",
        data,
    )


def monthly(gallery):
    data = read("monthly_figure")
    f = data.loc[data.horizon.eq(5)].copy()
    f["date"] = mdates.datestr2num(f.month + "-15")
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    for ax, asset in zip(axes, MARKETS):
        rows = f.loc[f.asset.eq(asset)]
        own = rows.loc[rows.model.eq("GARCH-T")]
        ax.plot(own.date, own.actual, color="#b7a190", lw=1.2, label="Observed")
        for model, x in rows.groupby("model"):
            ax.plot(x.date, x.prediction, color=PALETTE[model], lw=1.05, label=model)
        ax.set_yscale("log")
        ax.set_title(asset, loc="left")
        ax.set_ylabel("Squared return (%²)")
        ax.axvline(mdates.datestr2num("2020-01-01"), lw=0.8, color="#888")
    axes[0].legend(frameon=False, ncol=3, fontsize=8, loc="upper right")
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    export(
        fig,
        gallery,
        "05_monthly_volatility",
        "Monthly means of five-observation targets and forecasts",
        "monthly_h5_plot",
        f.drop(columns="date"),
    )


def crisis(gallery):
    original = read("crisis_sensitivity")
    periods = ("2020", "2022", "later excluding 2020", "later non-crisis")
    table = original.loc[
        original.profile.eq("extended")
        & original.horizon.eq(5)
        & original.comparison.eq("regime")
        & original.block.eq(60)
        & original.asset.isin(MARKETS)
        & original.period.isin(periods)
        & original.model.isin(MODELS)
    ].copy()
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.3), sharey=True)
    for ax, asset in zip(axes, MARKETS):
        for row in table.loc[table.asset.eq(asset)].itertuples():
            idx = periods.index(row.period) + 0.16 * (MODELS.index(row.model) - 1)
            ax.hlines(idx, row.lo, row.hi, color=PALETTE[row.model], lw=1.35)
            ax.scatter(row.qlike_delta, idx, color=PALETTE[row.model], s=17)
        ax.set_yticks(range(len(periods)), periods)
        ax.set_ylim(len(periods) - 0.55, -0.45)
        ax.axvline(0, color="#777", lw=0.8, ls="--")
        ax.set_xlabel("Regime increment in QLIKE")
        ax.set_title(asset, loc="left")
    keys = [
        plt.Line2D([0], [0], marker="o", ls="none", color=PALETTE[m], label=m)
        for m in MODELS
    ]
    axes[-1].legend(handles=keys, loc="best", fontsize=8, frameon=False)
    export(
        fig,
        gallery,
        "06_crisis_regimes",
        "Five-observation regime increments during selected periods",
        "crisis_figure",
        table,
    )


def seeds(gallery, table):
    data = read("seed_stability")
    key = ["asset", "profile", "horizon", "model", "group", "split"]
    common = table.loc[
        table.profile.eq("extended")
        & table.group.eq("F5")
        & table.split.eq("later")
        & table.asset.isin(MARKETS)
    ]
    joined = data.merge(
        common[key + ["qlike"]].rename(columns={"qlike": "ensemble_qlike"}), on=key
    )
    joined["relative_qlike"] = joined.qlike - joined.ensemble_qlike
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.4), sharey=True)
    for ax, asset in zip(axes, MARKETS):
        own = joined.loc[joined.asset.eq(asset)]
        for item in own.itertuples():
            x = HORIZONS.index(item.horizon) + (0.12 if item.model == "LSTM" else -0.12)
            ax.scatter(
                x, item.relative_qlike, s=22, color=PALETTE[item.model], alpha=0.85
            )
        ax.set_xticks(range(len(HORIZONS)), HORIZONS)
        ax.axhline(0, color="#777", ls="--", lw=0.8)
        ax.set_title(asset, loc="left")
        ax.set_xlabel("Forecast horizon")
    axes[0].set_ylabel("Seed QLIKE minus ensemble")
    keys = [
        plt.Line2D([0], [0], marker="o", ls="none", color=PALETTE[m], label=m)
        for m in ("RNN", "LSTM")
    ]
    axes[-1].legend(handles=keys, frameon=False, fontsize=8)
    export(
        fig,
        gallery,
        "07_neural_seeds",
        "Initialisation sensitivity in later historical evaluation",
        "seed_figure",
        joined,
    )


def main():
    (OUT / "figures").mkdir(exist_ok=True)
    index = []
    all_scores = read("forecast_comparison")
    paired = read("paired_loss_intervals")
    benchmarks(index, all_scores)
    difference_grid(paired, index, "financial")
    difference_grid(paired, index, "regime")
    learning(index)
    monthly(index)
    crisis(index)
    seeds(index, all_scores)
    save(pd.DataFrame(index), "figure_index")


if __name__ == "__main__":
    main()
