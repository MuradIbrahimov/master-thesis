"""Render the Stage 18 thesis figures and register their numerical source tables."""

import hashlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from analyze import DATA, END, LOCAL, MARKETS, OUT, ROOT, market_inputs, write

FIGURES = OUT / "figures"
NAVY = "#23384b"
TEAL = "#007d83"
GOLD = "#c18322"
RUST = "#bd4c39"
SLATE = "#7a8793"
PERIOD_LABELS = {
    "training": "Training",
    "validation": "Validation",
    "later": "Later evaluation",
    "full": "Full available",
}
PALETTE = dict(zip(MARKETS, (NAVY, TEAL, GOLD, RUST, "#7063a1", SLATE)))
FIGURE_INDEX = []


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#a8b2bc",
            "text.color": NAVY,
            "axes.labelcolor": NAVY,
            "axes.titlecolor": NAVY,
            "xtick.color": NAVY,
            "ytick.color": NAVY,
            "grid.color": "#e6ebef",
            "axes.axisbelow": True,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "svg.fonttype": "none",
            "svg.hashsalt": "oil-stage18",
        }
    )


def csv(name, dates=(), local=False):
    return pd.read_csv(
        (LOCAL if local else OUT) / f"{name}.csv",
        low_memory=False,
        parse_dates=list(dates),
    )


def export(fig, name, title, note, tables):
    fig.suptitle(title, x=0.06, ha="left", fontsize=16, fontweight="bold", color=NAVY)
    fig.supxlabel(note, x=0.06, ha="left", fontsize=7.4, color="#4d6170")
    for extension in ("png", "svg"):
        target = FIGURES / f"{name}.{extension}"
        fig.savefig(
            target, dpi=300, metadata={"Date": None} if extension == "svg" else None
        )
        if extension == "svg":
            # Matplotlib writes a space at the end of each multiline path command.
            clean = "\n".join(
                line.rstrip()
                for line in target.read_text(encoding="utf-8").splitlines()
            )
            target.write_bytes((clean + "\n").encode("utf-8"))
        FIGURE_INDEX.append(
            dict(
                figure=name,
                file=target.relative_to(ROOT).as_posix(),
                title=title,
                sources=" | ".join(tables),
                sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
            )
        )
    plt.close(fig)


def time_axis(ax, start="2000-01-01", end=END, boundaries=True):
    ax.set_xlim(pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=5))
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    if boundaries:
        for edge in ("2016-01-01", "2020-01-01"):
            ax.axvline(pd.Timestamp(edge), color="#657889", lw=0.85, ls="--", zorder=1)
    ax.grid(axis="y", lw=0.7)


def heatmap(
    ax,
    source,
    order,
    column="correlation",
    keys=("left", "right"),
    spread=(-1, 1),
    title="",
):
    matrix = source.pivot(index=keys[0], columns=keys[1], values=column).reindex(
        index=order, columns=order
    )
    array = matrix.to_numpy()
    im = ax.imshow(
        array,
        vmin=spread[0],
        vmax=spread[1],
        cmap="RdBu_r" if spread[0] < 0 else "Blues",
    )
    ax.set_xticks(range(len(order)), order, rotation=42, ha="right")
    ax.set_yticks(range(len(order)), order)
    ax.tick_params(length=0, labelsize=8)
    ax.set_title(title, loc="left")
    for i, j in np.ndindex(array.shape):
        val = array[i, j]
        text = f"{val:.2f}" if spread[0] < 0 else f"{val:.1f}"
        scaled = abs(val) if spread[0] < 0 else val / spread[1]
        ax.text(
            j,
            i,
            text,
            ha="center",
            va="center",
            fontsize=8,
            color="white" if scaled > 0.68 else NAVY,
        )
    assert np.allclose(im.get_array(), array, equal_nan=True)
    return im


def matrix_figures():
    full = csv("correlation_full")
    period = csv("correlation_by_period")
    core = full.loc[full.panel.eq("market") & full.alignment.eq("all_exact_interval")]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8.0), layout="constrained")
    for i, method in enumerate(("pearson", "spearman")):
        for j, kind in enumerate(("signed", "absolute", "squared")):
            table = core.loc[core.method.eq(method) & core["transform"].eq(kind)]
            im = heatmap(
                axes[i, j],
                table,
                MARKETS,
                title=f"{method.title()} · {kind.title()} (N={table.n.iloc[0]:,})",
            )
            if j:
                axes[i, j].tick_params(labelleft=False)
    fig.colorbar(im, ax=axes, shrink=0.65, label="Correlation")
    export(
        fig,
        "01_market_heatmaps",
        "Market relationships on identical return intervals",
        "Sep 2004–Oct 2026 · Stage 17 EIA spot, XLE adjusted close and SPY issuer NAV total return.",
        ["results/stage18/correlation_full.csv"],
    )
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), layout="constrained")
    risk = full.loc[full.panel.eq("risk") & full.alignment.eq("all_exact_interval")]
    labels = ("Brent |r|", "WTI |r|", "XLE |r|", "GPR", "VIX", "OVX")
    for ax, method in zip(axes, ("pearson", "spearman")):
        table = risk.loc[risk.method.eq(method)]
        im = heatmap(
            ax, table, labels, title=f"{method.title()} (N={table.n.iloc[0]:,})"
        )
    fig.colorbar(im, ax=axes, shrink=0.72, label="Correlation")
    export(
        fig,
        "02_risk_heatmaps",
        "Absolute returns and risk indicators",
        f"{risk.start.iloc[0]} to {risk.end.iloc[0]} · Stage 17 spot, XLE, Caldara–Iacoviello GPR and Cboe indexes.",
        ["results/stage18/correlation_full.csv"],
    )
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, (label, heading) in zip(
        axes,
        [
            ("training", "Training · 2000–15"),
            ("validation", "Validation · 2016–19"),
            ("later", "Later · 2020–26"),
        ],
    ):
        table = period.loc[
            period.period.eq(label)
            & period.panel.eq("market")
            & period.alignment.eq("all_exact_interval")
            & period["transform"].eq("signed")
            & period.method.eq("pearson")
        ]
        im = heatmap(ax, table, MARKETS, title=f"{heading}\nN={table.n.iloc[0]:,}")
    fig.colorbar(im, ax=axes, shrink=0.72, label="Pearson correlation")
    export(
        fig,
        "03_period_heatmaps",
        "The same six markets across the research periods",
        "Training matches begin Sep 2004. Later evaluation ends Oct 26, 2026. · Stage 17 market inputs.",
        ["results/stage18/correlation_by_period.csv"],
    )


def rolling_figures():
    values = csv("rolling_correlations", ("date",))
    for name, pairs, dims, title in (
        (
            "04_rolling_oil_xle",
            [("Brent", "WTI"), ("Brent", "XLE"), ("WTI", "XLE")],
            (3, 1),
            "Rolling correlations between oil and XLE",
        ),
        (
            "04b_rolling_products_risk",
            [
                (oil, right)
                for right in ("Henry Hub", "Heating oil", "VIX", "OVX")
                for oil in ("Brent", "WTI")
            ],
            (4, 2),
            "Rolling oil correlations with products and risk indexes",
        ),
    ):
        fig, axes = plt.subplots(
            *dims,
            figsize=(11, 2.1 * dims[0] + 1.2),
            layout="constrained",
            sharex=True,
            squeeze=False,
        )
        for ax, (left, right) in zip(axes.flat, pairs):
            pair = values.loc[values.left.eq(left) & values.right.eq(right)]
            for window, color in ((60, SLATE), (126, GOLD), (252, TEAL)):
                series = pair.loc[pair.window.eq(window)]
                (line,) = ax.plot(
                    series.date,
                    series.correlation,
                    color=color,
                    lw=1.4 if window == 252 else 0.8,
                    label=f"{window} observations",
                )
                assert np.array_equal(line.get_ydata(), series.correlation)
            ax.axhline(0, color="#9aa7ad", lw=0.8)
            ax.set(ylim=(-1.05, 1.05), ylabel="Pearson r", title=f"{left} / {right}")
            time_axis(ax)
        axes.flat[0].legend(loc="lower left", ncol=3, fontsize=8)
        export(
            fig,
            name,
            title,
            "Trailing windows of matched returns. VIX and OVX use absolute oil returns against same-date index levels. · Stage 17.",
            ["results/stage18/rolling_correlations.csv"],
        )


def production_figures(returns, levels, paths):
    annual = pd.read_csv(DATA / "annual_crude_extraction_2000_2020.csv")
    volume = (
        annual.pivot(index="year", columns="series", values="million_barrels") / 1000
    )
    volume = volume.rename(
        columns={
            "world_crude": "World",
            "us_crude": "US",
            "opec_fixed_crude": "Fixed OPEC basket",
        }
    )
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), layout="constrained", sharex=True)
    axes[0].plot(volume.index, volume.World, c=NAVY, lw=2.2)
    axes[0].set(ylabel="Billion barrels", title="World crude extraction")
    for key, color in (("US", TEAL), ("Fixed OPEC basket", RUST)):
        axes[1].plot(volume.index, volume[key], c=color, lw=2, label=key)
    axes[1].set(
        ylabel="Billion barrels", xlabel="Year", title="US and fixed OPEC basket"
    )
    axes[1].legend()
    for ax in axes:
        ax.grid(axis="y")
    axes[-1].xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
    export(
        fig,
        "05_crude_extraction",
        "Crude-oil extraction, 2000–2020",
        "Crude and lease condensate. Eleven-country fixed basket as defined at the Oct 2026 STEO edition. · EIA/Stage 17.",
        ["data/stage17/processed/annual_crude_extraction_2000_2020.csv"],
    )
    brent = levels.Brent.groupby(levels.index.year).mean()
    p = paths.loc[paths.benchmark.eq("Brent") & paths.model.eq("M5-t")].copy()
    p["year"] = p.date.dt.year
    year = volume.join(
        (
            100 * volume[["US", "Fixed OPEC basket"]].div(volume.World, axis=0)
        ).add_suffix(" share")
    )
    year = year.join((100 * volume.pct_change()).add_suffix(" growth"))
    year = year.join(brent.rename("annual Brent USD/bbl")).join(
        p.groupby("year").filtered_high.mean().rename("mean M5-t high probability")
    )
    write(year.reset_index(), "annual_extraction_figure")
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), layout="constrained", sharex=True)
    axes[0].plot(year.index, year["US share"], c=TEAL, label="US")
    axes[0].plot(
        year.index, year["Fixed OPEC basket share"], c=RUST, label="Fixed OPEC basket"
    )
    axes[0].set(title="Share of world extraction", ylabel="% of world")
    axes[0].legend(ncol=2)
    for label, color in (("World", NAVY), ("US", TEAL), ("Fixed OPEC basket", RUST)):
        axes[1].plot(year.index, year[f"{label} growth"], c=color, label=label)
    axes[1].axhline(0, c=SLATE, lw=0.8)
    axes[1].set(title="Growth in annual barrels extracted", ylabel="Annual change (%)")
    axes[1].legend(ncol=3)
    axes[2].plot(
        year.index, year["annual Brent USD/bbl"], c=NAVY, label="Annual Brent mean"
    )
    twin = axes[2].twinx()
    for segment, label in (
        (year.loc[:2019], "2000–2015 fit"),
        (year.loc[2020:], "2000–2019 fit"),
    ):
        twin.plot(
            segment.index,
            segment["mean M5-t high probability"],
            c=GOLD,
            ls="--",
            marker="o",
            ms=3,
            label=label,
        )
    twin.set(ylabel="Mean high probability", ylim=(0, 1.02))
    twin.spines["right"].set_visible(True)
    axes[2].set(
        title="Price and regime context", ylabel="Brent (USD/barrel)", xlabel="Year"
    )
    axes[2].legend(loc="upper left", fontsize=8)
    twin.legend(loc="upper right", fontsize=8)
    for ax in axes:
        ax.axvline(2016, c=SLATE, ls=":", lw=0.8)
        ax.axvline(2020, c=SLATE, ls=":", lw=0.8)
        ax.grid(axis="y")
    axes[-1].xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
    export(
        fig,
        "06_production_shares_growth",
        "Production shares, growth and the oil-market context",
        "2000–2020 · EIA crude and Brent (Stage 17) with archived Brent M5-t filtered probabilities (Stage 15).",
        ["results/stage18/annual_extraction_figure.csv"],
    )


def regime_figures(returns, levels, paths, native):
    colors = {
        "M1": SLATE,
        "M5": TEAL,
        "M5-t": RUST,
        "MG0-T": "#8673a9",
        "MG4-T": GOLD,
        "MG5-T": NAVY,
    }
    for market in ("Brent", "WTI"):
        subset = paths.loc[paths.benchmark.eq(market)].copy()
        primary = subset.loc[subset.model.eq("M5-t")].set_index("date")
        chart = (
            levels[[market]]
            .join(returns[market].rename("return"), how="left")
            .join(primary[["filtered_high", "second_moment", "fit"]])
        )
        chart["realized_rms20"] = np.sqrt(
            chart["return"].dropna().pow(2).rolling(20).mean()
        )
        chart["predicted_rms20"] = np.sqrt(
            primary.groupby("fit", sort=False).second_moment.transform(
                lambda s: s.rolling(20).mean()
            )
        )
        write(chart, "regime_figure_" + market.lower(), local=True)
        fig, axes = plt.subplots(
            4, 1, figsize=(11, 9.5), layout="constrained", sharex=True
        )
        for ax in (axes[0], axes[1]):
            ax.fill_between(
                chart.index,
                0,
                1,
                where=chart.filtered_high.ge(0.5),
                transform=ax.get_xaxis_transform(),
                color=GOLD,
                alpha=0.27,
                label="M5-t high probability ≥ 0.5",
            )
        axes[0].plot(chart.index, chart[market], lw=0.95, c=NAVY)
        axes[0].set(ylabel="USD/barrel", title="Spot price and high-state shading")
        axes[0].legend(loc="upper left", fontsize=8)
        axes[1].plot(chart.index, chart["return"], lw=0.55, c=TEAL)
        axes[1].set(ylabel="Log return (%)", title="Daily quote returns")
        for model, group in subset.groupby("model", sort=False):
            for i, (_, segment) in enumerate(group.groupby("fit", sort=False)):
                axes[2].plot(
                    segment.date,
                    segment.filtered_high.rolling(20, min_periods=5).mean(),
                    c=colors[model],
                    alpha=0.87,
                    lw=0.9,
                    label=model if i == 0 else None,
                )
        axes[2].set(
            ylabel="Probability",
            ylim=(-0.02, 1.02),
            title="Filtered high-state probability · trailing mean of 20",
        )
        axes[2].legend(ncol=6, loc="upper left", fontsize=8)
        axes[3].plot(
            chart.index,
            chart.realized_rms20,
            c=NAVY,
            lw=1.1,
            label="Observed trailing RMS",
        )
        for i, (_, segment) in enumerate(
            chart.dropna(subset=["fit"]).groupby("fit", sort=False)
        ):
            axes[3].plot(
                segment.index,
                segment.predicted_rms20,
                c=RUST,
                lw=1.0,
                label="M5-t trailing RMS of predicted moments" if i == 0 else None,
            )
        axes[3].set(
            ylabel="Volatility (%)",
            title="Model and observed volatility proxies · trailing 20",
        )
        axes[3].legend(ncol=2, loc="upper left")
        for ax in axes:
            time_axis(ax)
        export(
            fig,
            f"07_{market.lower()}_regime",
            f"{market} prices, returns and archived volatility regimes",
            "Training fitted through 2015. Sequential validation through 2019. Later M1/M5/M5-t use a 2000–19 fit. · Stages 5/6, 15–17.",
            [
                f"data/stage18/regime_figure_{market.lower()}.csv",
                "data/stage18/regime_paths.csv",
            ],
        )
    indicators = native.loc[
        native.variable.isin(
            [
                "gpr_original",
                "vix",
                "ovx",
                "us_crude",
                "us_crude_stocks",
                "us_distillate_stocks",
            ]
        )
    ]
    risk = indicators.loc[
        indicators.variable.isin(["gpr_original", "vix", "ovx"])
    ].pivot(index="observation_date", columns="variable", values="value")
    monthly = risk.rank(pct=True).groupby(risk.index.to_period("M")).mean()
    for market in ("Brent", "WTI"):
        selected = paths.loc[
            paths.benchmark.eq(market) & paths.model.eq("M5-t")
        ].set_index("date")
        monthly[f"{market} probability"] = selected.filtered_high.groupby(
            selected.index.to_period("M")
        ).mean()
    for series, column in (
        ("us_crude", "mom_pct"),
        ("us_crude_stocks", "change"),
        ("us_distillate_stocks", "change"),
    ):
        values = indicators.loc[indicators.variable.eq(series)].set_index(
            "observation_date"
        )[column]
        monthly[series] = values.groupby(values.index.to_period("M")).mean() / (
            1 if series == "us_crude" else 1000
        )
    # October 2026 is incomplete. Use complete months for this descriptive figure.
    monthly = monthly.loc[monthly.index.end_time.normalize() <= END]
    monthly.index = monthly.index.to_timestamp(how="end").normalize().rename("date")
    write(monthly, "regime_context_figure")
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), layout="constrained", sharex=True)
    for name, color in (("gpr_original", GOLD), ("vix", TEAL), ("ovx", RUST)):
        axes[0].plot(
            monthly.index,
            monthly[name],
            c=color,
            lw=1,
            label={"gpr_original": "GPR", "vix": "VIX", "ovx": "OVX"}[name],
        )
    axes[0].set(
        title="Risk indicators · monthly means of sample percentile ranks",
        ylabel="Percentile rank",
        ylim=(0, 1),
    )
    axes[0].legend(ncol=3, loc="upper left")
    for market, color in (("Brent", RUST), ("WTI", NAVY)):
        for i, (first, last) in enumerate((("2000", "2019"), ("2020", "2026"))):
            segment = monthly.loc[first:last]
            axes[1].plot(
                segment.index,
                segment[f"{market} probability"],
                c=color,
                lw=1.2,
                label=market if i == 0 else None,
            )
    axes[1].set(
        title="M5-t high-state probabilities · monthly means",
        ylabel="Probability",
        ylim=(0, 1),
    )
    axes[1].legend(ncol=2, loc="upper left")
    axes[2].plot(
        monthly.index, monthly.us_crude, c=NAVY, lw=1.2, label="US crude production"
    )
    axes[2].set(
        title="Production and inventory changes · reference month",
        ylabel="Production growth (%)",
    )
    twin = axes[2].twinx()
    twin.spines["right"].set_visible(True)
    for name, color, label in (
        ("us_crude_stocks", TEAL, "Commercial crude stocks"),
        ("us_distillate_stocks", GOLD, "Distillate stocks"),
    ):
        twin.plot(
            monthly.index, monthly[name], c=color, lw=0.8, alpha=0.85, label=label
        )
    twin.set_ylabel("Mean weekly change (million bbl)")
    axes[2].legend(loc="upper left", fontsize=8)
    twin.legend(loc="upper right", fontsize=8)
    for ax in axes:
        time_axis(ax)
    export(
        fig,
        "07c_regime_context",
        "Risk, fundamentals and the Brent volatility regime",
        "Jan 2000–Sep 2026 · Stage 15 and Stage 17. Risk percentiles and reference-month production are descriptive.",
        ["results/stage18/regime_context_figure.csv"],
    )


def xle_figures(returns, starts, paths):
    regime = csv("correlation_by_regime")
    intervals = csv("statistical_uncertainty")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    for ax, oil in zip(axes, ("Brent", "WTI")):
        for i, model in enumerate(("M5-t", "MG5-T")):
            for j, threshold in enumerate((0.5, 0.8)):
                y = 3 * i + j
                label = f"{oil}/XLE {model} signed"
                interval = intervals.loc[
                    intervals.comparison.eq(label)
                    & intervals.block.eq(10)
                    & intervals.threshold.eq(threshold)
                ].iloc[0]
                sub = regime.loc[
                    regime.model.eq(model)
                    & regime.benchmark.eq(oil)
                    & regime.period.eq("full")
                    & regime.left.eq(oil)
                    & regime.right.eq("XLE")
                    & regime["transform"].eq("signed")
                    & regime.method.eq("pearson")
                    & regime.threshold.eq(threshold)
                ]
                a, b = (sub.loc[sub.state.eq(key)].iloc[0] for key in ("low", "high"))
                ax.hlines(
                    y,
                    interval.low_95,
                    interval.high_95,
                    lw=2,
                    colors=TEAL if j == 0 else GOLD,
                )
                ax.scatter(
                    interval.estimate, y, c=TEAL if j == 0 else GOLD, s=28, zorder=3
                )
                ax.text(
                    0.96,
                    y,
                    f"{int(a.n):,} low / {int(b.n):,} high",
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="bottom",
                    fontsize=7,
                )
            ax.set_yticks(
                [0, 1, 3, 4], ["M5-t · 0.5", "M5-t · 0.8", "MG5-T · 0.5", "MG5-T · 0.8"]
            )
        ax.axvline(0, c=SLATE, ls="--", lw=0.8)
        ax.set(
            xlim=(-0.48, 0.67),
            ylim=(4.5, -0.5),
            xlabel="Pearson r (high minus low)",
            title=f"{oil} / XLE",
        )
        ax.grid(axis="x")
    export(
        fig,
        "08_regime_correlations",
        "Oil and XLE in high- and low-volatility regimes",
        "2000–2026 for M5-t, 2000–2019 for MG5-T. Matched intervals. 95% block intervals, length 10. · Stages 15–17.",
        [
            "results/stage18/correlation_by_regime.csv",
            "results/stage18/statistical_uncertainty.csv",
        ],
    )
    monthly = (
        returns[["Brent", "WTI", "XLE"]]
        .pow(2)
        .groupby(returns.index.to_period("M"))
        .mean()
        .pow(0.5)
    )
    monthly = monthly.loc[monthly.index.end_time.normalize() <= END]
    monthly.index = monthly.index.to_timestamp(how="end").normalize().rename("date")
    write(monthly, "xle_volatility_figure")
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), layout="constrained")
    for item in monthly:
        axes[0].plot(
            monthly.index, monthly[item], color=PALETTE[item], label=item, lw=1.05
        )
    axes[0].set(
        title="Monthly volatility of native quote returns",
        ylabel="RMS daily return (%)",
    )
    axes[0].legend(ncol=3)
    time_axis(axes[0])
    rows = []
    bins = np.r_[float("-inf"), np.arange(-12, 13, 1.5), float("inf")]
    for i, oil in enumerate(("Brent", "WTI")):
        probability = (
            paths.loc[paths.benchmark.eq(oil) & paths.model.eq("M5-t")]
            .set_index("date")
            .filtered_high
        )
        audit = returns[["XLE", oil]].join(probability).dropna()
        # Descriptive distributions use the same return interval for XLE and oil.
        audit = audit.loc[
            starts[oil].reindex(audit.index).eq(starts.XLE.reindex(audit.index))
        ]
        for label, series in audit.groupby(
            np.where(audit.filtered_high.ge(0.5), "high", "low")
        ):
            counts = np.histogram(series.XLE, bins=bins)[0]
            rows.extend(
                dict(
                    market=oil,
                    state=label,
                    bin=i_bin,
                    left=left,
                    right=right,
                    pct=100 * count / len(series),
                    n=len(series),
                )
                for i_bin, (left, right, count) in enumerate(
                    zip(bins[:-1], bins[1:], counts)
                )
            )
            centers = np.where(
                np.isneginf(bins[:-1]),
                -12.75,
                np.where(np.isposinf(bins[1:]), 12.75, bins[:-1] + 0.75),
            )
            color = TEAL if label == "low" else RUST
            axes[1].plot(
                centers,
                100 * counts / len(series),
                c=color,
                ls="-" if i == 0 else "--",
                label=f"{oil} · {label}",
            )
    write(pd.DataFrame(rows), "xle_regime_distribution_figure")
    axes[1].set(
        title="XLE adjusted returns by M5-t state at matched intervals",
        xlabel="XLE log return (%)",
        ylabel="Share of observations (%)",
        xlim=(-13, 13),
    )
    axes[1].legend(ncol=4, fontsize=8)
    axes[1].grid(axis="y")
    export(
        fig,
        "09_xle_oil_volatility",
        "XLE volatility and the oil regimes",
        "2000–2026 · EIA spot and XLE adjusted closes (Stage 17), with archived M5-t states (Stage 15).",
        [
            "results/stage18/xle_volatility_figure.csv",
            "results/stage18/xle_regime_distribution_figure.csv",
        ],
    )


def futures_figure(products, returns):
    contracts = pd.read_csv(DATA / "wti_contracts.csv", parse_dates=["date"])
    chart = contracts.set_index("date")[
        ["term_spread_c2_minus_c1", "curve", "chained_log_pct"]
    ].join(products.wti_front_minus_spot_usd_bbl)
    chart = chart.join(returns.WTI.abs().rename("abs_WTI"))
    monthly = (
        chart[["term_spread_c2_minus_c1", "wti_front_minus_spot_usd_bbl", "abs_WTI"]]
        .groupby(chart.index.to_period("M"))
        .mean()
    )
    monthly = monthly.loc[monthly.index.end_time.normalize() <= chart.index.max()]
    monthly.index = monthly.index.to_timestamp(how="end").normalize().rename("date")
    write(monthly, "futures_monthly_figure")
    summary = csv("futures_relationships")
    by_period = summary.loc[
        summary.left.eq("WTI spot")
        & summary.right.eq("WTI nearby linked return")
        & summary.design.isin(["contango", "backwardation"])
        & summary.method.eq("pearson")
        & summary.period.isin(["training", "validation", "later"])
    ]
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.5), layout="constrained")
    for column, color, label in (
        ("term_spread_c2_minus_c1", TEAL, "Second minus front"),
        ("wti_front_minus_spot_usd_bbl", GOLD, "Front minus spot"),
    ):
        axes[0].plot(monthly.index, monthly[column], c=color, label=label, lw=1.15)
    axes[0].axhline(0, c=SLATE, lw=0.8)
    axes[0].set(title="Mean monthly curve spread and spot basis", ylabel="USD/barrel")
    axes[0].legend(ncol=2)
    time_axis(axes[0], end="2024-04-05")
    for offset, label, color in (
        (-0.16, "backwardation", TEAL),
        (0.16, "contango", RUST),
    ):
        view = (
            by_period.loc[by_period.design.eq(label)]
            .set_index("period")
            .reindex(["training", "validation", "later"])
        )
        bars = axes[1].bar(
            np.arange(3) + offset, view.correlation, width=0.3, color=color, label=label
        )
        for bar, count in zip(bars, view.n):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.018,
                f"{int(count):,}",
                ha="center",
                fontsize=7,
            )
    axes[1].set(
        ylim=(0, 1.2),
        ylabel="Pearson r",
        title="WTI spot and linked futures returns by curve state",
    )
    axes[1].set_xticks(range(3), ["Training", "Validation", "Later to Apr 2024"])
    axes[1].legend(ncol=2)
    axes[1].grid(axis="y")
    export(
        fig,
        "10_wti_futures",
        "WTI futures and the spot market",
        "Jan 2000–Apr 5, 2024 · EIA settlements and spot quotes. Labels show matched return counts.",
        [
            "results/stage18/futures_monthly_figure.csv",
            "results/stage18/futures_relationships.csv",
        ],
    )


def spillover_figures():
    times = csv("spillover_timeseries", ("date",))
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.0), layout="constrained", sharex=True)
    for name, color in (
        ("Stage 12 replay", SLATE),
        ("four", GOLD),
        ("four on six dates", TEAL),
        ("six", RUST),
    ):
        subset = times.loc[
            times.universe.eq(name) & times.proxy.eq("absolute") & times.window.eq(252)
        ]
        axes[0].plot(subset.date, subset.tci, c=color, lw=1.1, label=name)
    axes[0].set(
        title="Absolute returns · trailing 252 matched observations",
        ylabel="Total spillover (%)",
    )
    axes[0].legend(ncol=4, fontsize=8)
    for (proxy, window), color in (
        (("absolute", 126), SLATE),
        (("absolute", 252), NAVY),
        (("absolute", 500), TEAL),
        (("squared", 252), RUST),
    ):
        subset = times.loc[
            times.universe.eq("six") & times.proxy.eq(proxy) & times.window.eq(window)
        ]
        axes[1].plot(
            subset.date, subset.tci, c=color, lw=0.9, label=f"{proxy}, {window}"
        )
    axes[1].set(
        title="Six-market sensitivity to window and volatility proxy",
        ylabel="Total spillover (%)",
    )
    axes[1].legend(ncol=4, fontsize=8)
    for ax in axes:
        time_axis(ax)
    export(
        fig,
        "11_total_spillovers",
        "Rolling volatility spillovers",
        "VAR(1), 10-observation generalized FEVD. Row normalization and market direction follow Stage 12. · Stages 12 and 17.",
        ["results/stage18/spillover_timeseries.csv"],
    )
    data = csv("spillover_matrices")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), layout="constrained")
    for ax, period in zip(axes, ("training", "validation", "later")):
        table = data.loc[
            data.universe.eq("six")
            & data.proxy.eq("absolute")
            & data.window.eq(252)
            & data.period.eq(period)
            & data.regime_model.eq("none")
        ]
        im = heatmap(
            ax,
            table,
            MARKETS,
            column="contribution_pct",
            keys=("receiver", "shock"),
            spread=(0, 100),
            title=f"{PERIOD_LABELS[period]} (N={table.n_windows.iloc[0]:,})",
        )
        ax.set_xlabel("Shock market")
    axes[0].set_ylabel("Receiving market")
    fig.colorbar(im, ax=axes, shrink=0.75, label="Forecast error variance (%)")
    export(
        fig,
        "12_directional_spillovers",
        "Who contributes to each market’s forecast variance?",
        "Six matched markets · Absolute returns, window 252, 10-observation horizon. Matrices averaged by window end. · Stages 12 and 17.",
        ["results/stage18/spillover_matrices.csv"],
    )


def split_figure(returns, aligned):
    from analyze import period_slice

    rows = []
    for period in ("training", "validation", "later"):
        for oil in ("Brent", "WTI", "XLE"):
            s = period_slice(returns[[oil]], period)[oil].dropna()
            rows.append(
                dict(
                    period=period,
                    variable=oil,
                    measure="return",
                    p01=s.quantile(0.01),
                    p05=s.quantile(0.05),
                    median=s.median(),
                    p95=s.quantile(0.95),
                    p99=s.quantile(0.99),
                    std=s.std(),
                    mean_abs=s.abs().mean(),
                    n=len(s),
                    extreme_abs=s.abs().max() if oil != "XLE" else np.nan,
                )
            )
        for column, label in (
            ("gpr_original_value", "GPR"),
            ("vix_value", "VIX"),
            ("ovx_value", "OVX"),
            ("us_crude_mom_pct", "US production growth"),
            ("us_crude_stocks_change", "US stock change"),
        ):
            scores = aligned[column].rank(pct=True)
            s = period_slice(scores.to_frame(), period)[column].dropna()
            rows.append(
                dict(
                    period=period,
                    variable=label,
                    measure="predictor rank",
                    p05=s.quantile(0.05),
                    median=s.median(),
                    p95=s.quantile(0.95),
                    n=len(s),
                )
            )
    design = pd.DataFrame(rows)
    write(design, "split_comparison_figure")
    forecast = csv("forecast_comparison")
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), layout="constrained")
    mapping = {"training": TEAL, "validation": GOLD, "later": RUST}
    for panel, items, measure in (
        (axes[0, 0], ("Brent", "WTI", "XLE"), "return"),
        (
            axes[0, 1],
            ("GPR", "VIX", "OVX", "US production growth", "US stock change"),
            "predictor rank",
        ),
    ):
        for i, item in enumerate(items):
            subgroup = design.loc[design.variable.eq(item) & design.measure.eq(measure)]
            for j, (period, color) in enumerate(mapping.items()):
                row = subgroup.loc[subgroup.period.eq(period)].iloc[0]
                y = i + (j - 1) * 0.19
                panel.hlines(
                    y,
                    row.p05,
                    row.p95,
                    color=color,
                    lw=2,
                    label=PERIOD_LABELS[period] if i == 0 else None,
                )
                panel.scatter(row["median"], y, color=color, s=15, zorder=3)
                if measure == "return":
                    panel.scatter(
                        [row.p01, row.p99], [y, y], marker="|", color=color, s=30
                    )
        panel.set_yticks(range(len(items)), items)
        panel.set_ylim(len(items) - 0.55, -0.5)
        panel.grid(axis="x")
    axes[0, 0].set(
        title="Return distributions",
        xlabel="Log return (%) · 1st, 5th, median, 95th, 99th",
    )
    axes[0, 0].legend(
        ncol=3, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.08)
    )
    axes[0, 1].set(
        title="Predictors available on each model date",
        xlabel="Overall percentile rank · 5th, median, 95th",
        xlim=(0, 1.02),
    )
    for market, color in (("Brent", NAVY), ("WTI", RUST)):
        at = (
            forecast.loc[forecast.model.eq("M5-t") & forecast.benchmark.eq(market)]
            .set_index("period")
            .reindex(mapping)
        )
        for column, ls, label in (
            ("mean_probability", "-", "High-state occupancy"),
            ("mean_high_persistence", "--", "High-state persistence"),
        ):
            for j, (first, last) in enumerate(((0, 2), (2, 3))):
                axes[1, 0].plot(
                    range(first, last),
                    at[column].iloc[first:last],
                    c=color,
                    ls=ls,
                    marker="o",
                    ms=5,
                    label=f"{market} · {label}" if j == 0 else None,
                )
    axes[1, 0].set(
        ylim=(0, 1.02),
        ylabel="Mean probability",
        title="M5-t regime occupancy and transition persistence",
    )
    axes[1, 0].legend(fontsize=7.7, ncol=2, loc="center left")
    handles = []
    for market, color in (("Brent", NAVY), ("WTI", RUST)):
        for model, style in (("M1", ":"), ("M5-t", "-"), ("MG5-T", "--")):
            at = (
                forecast.loc[forecast.model.eq(model) & forecast.benchmark.eq(market)]
                .set_index("period")
                .reindex(mapping)
            )
            values = at.matched_six_qlike.fillna(at.mean_qlike)
            line = axes[1, 1].plot(
                range(2),
                values.iloc[:2],
                c=color,
                ls=style,
                marker="o",
                ms=4,
                label=f"{market} · {model}",
            )
            if pd.notna(values.iloc[2]):
                axes[1, 1].plot(
                    2,
                    values.iloc[2],
                    c=color,
                    marker="o" if model == "M5-t" else "x",
                    ms=5,
                )
            handles.extend(line)
    axes[1, 1].legend(handles=handles, ncol=2, fontsize=7.3)
    axes[1, 1].set(
        title="Fitted and sequential forecast performance",
        ylabel="Mean QLIKE (lower is better)",
    )
    for i, item in enumerate(("Brent", "WTI", "XLE")):
        view = design.loc[design.variable.eq(item)].set_index("period").reindex(mapping)
        positions = np.arange(3) + (i - 1) * 0.19
        axes[2, 0].bar(
            positions, view.mean_abs, width=0.18, color=PALETTE[item], label=item
        )
        if item != "XLE":
            axes[2, 1].bar(
                positions, view.extreme_abs, width=0.18, color=PALETTE[item], label=item
            )
    axes[2, 0].set(title="Mean absolute return", ylabel="Percent log return")
    axes[2, 1].set(title="Largest absolute oil return", ylabel="Percent log return")
    for ax in axes[2]:
        ax.legend(ncol=3, fontsize=8)
    for ax in axes[1:].flat:
        ax.set_xticks(range(3), [PERIOD_LABELS[key] for key in mapping])
        ax.grid(axis="y")
    export(
        fig,
        "13_split_comparison",
        "Training, validation and later evaluation",
        "2000–2026 · Training scores are fitted. Later scores use separate 2000–19 fits and cover M1 and M5-t. · Stages 5/6 and 15–17.",
        [
            "results/stage18/split_comparison_figure.csv",
            "results/stage18/forecast_comparison.csv",
        ],
    )


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    style()
    returns, start, levels, products, native = market_inputs()
    paths = csv("regime_paths", ("date",), local=True)
    matrix_figures()
    rolling_figures()
    production_figures(returns, levels, paths)
    regime_figures(returns, levels, paths, native)
    xle_figures(returns, start, paths)
    futures_figure(products, returns)
    spillover_figures()
    aligned = pd.read_csv(
        DATA / "ml_predictors.csv", parse_dates=["date"], low_memory=False
    ).set_index("date")
    split_figure(returns, aligned)
    write(pd.DataFrame(FIGURE_INDEX), "figure_index")
    print(f"Exported {len(FIGURE_INDEX) // 2} figures in PNG and SVG", flush=True)


if __name__ == "__main__":
    main()
