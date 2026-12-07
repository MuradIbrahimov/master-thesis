"""Render new aggregate event and forecast evidence as paired PNG and SVG files."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np
import pandas as pd

from events23 import ASSETS, EIA, OPEC
from inputs23 import OUT, ROOT, save, sha256

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 120,
        "savefig.dpi": 180,
        "svg.hashsalt": "stage23",
    }
)
COLORS = ("#225782", "#a95021", "#277965")
PERIODS = ("training", "validation", "later")


def coverage():
    source = "event_coverage.csv"
    data = pd.read_csv(OUT / source).query("asset == 'Brent'")
    label = {
        EIA: "EIA WPSR",
        OPEC: "OPEC",
        "US CPI release calendar": "US CPI calendar",
        "US employment release calendar": "US employment calendar",
        "US GDP advance": "US advance GDP",
        "FOMC statement": "FOMC statements",
    }
    plot = data.pivot(index="event", columns="period", values="recorded").fillna(0)
    fig, ax = plt.subplots(figsize=(8, 4))
    left = np.zeros(len(plot))
    for name, color in zip(PERIODS, COLORS):
        count = plot[name].to_numpy()
        ax.barh(
            [label[x] for x in plot.index],
            count,
            left=left,
            label=name.title(),
            color=color,
        )
        left += count
    ax.set(
        xlabel="Distinct archived event dates",
        title="Economic announcement archive coverage",
    )
    ax.legend(frameon=False, loc="lower right")
    return fig, source


def inventory():
    source = "inventory_groups.csv"
    d = pd.read_csv(OUT / source)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), sharey=True)
    for ax, period in zip(axes, ("all", "excluding 2020")):
        selected = d.loc[d.period.eq(period) & d.sign.isin(["-1", "1"])]
        for idx, (asset, color) in enumerate(zip(ASSETS, COLORS)):
            for sign, shift, shape in (("-1", -0.13, "o"), ("1", 0.13, "s")):
                row = selected.query("asset == @asset and sign == @sign").iloc[0]
                ax.plot(
                    [idx + shift - 0.065, idx + shift + 0.065],
                    [row.pre, row.post],
                    color=color,
                    marker=shape,
                    lw=1.5,
                    mfc="white",
                )
        ax.set_xticks(range(len(ASSETS)), ASSETS)
        ax.set_title("All first prints" if period == "all" else "Excluding 2020")
        ax.set_xlabel("Within each group, before to after")
    axes[0].set_ylabel("Mean squared return over 5 observations (%²)")
    axes[1].plot([], [], "ko", mfc="white", label="Withdrawal")
    axes[1].plot([], [], "ks", mfc="white", label="Build")
    axes[1].legend(frameon=False)
    fig.suptitle("Published inventory changes and adjacent volatility windows")
    return fig, source


def event_windows():
    source = "event_windows.csv"
    selected = pd.read_csv(OUT / source).query(
        "asset in ['Brent','WTI'] and horizon in [1,5,20]"
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, asset in zip(axes, ASSETS[:2]):
        for family, color in zip((EIA, OPEC, "US GDP advance"), COLORS):
            d = selected.query("asset == @asset and event == @family").sort_values(
                "horizon"
            )
            ax.plot(range(3), d.post - d.pre, marker="o", color=color, label=family)
        ax.axhline(0, color="#666666", lw=0.8)
        ax.set_xticks(range(3), [1, 5, 20])
        ax.set(xlabel="Native return observations per window", title=asset)
    axes[0].set_ylabel("Post minus pre mean squared return (%²)")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Volatility before and after selected announcements")
    return fig, source


def regimes():
    source = "preceding_regimes.csv"
    d = pd.read_csv(OUT / source).query("state == 'prior' and threshold == 0.5")
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 4), sharey=True)
    for ax, family in zip(axes, (EIA, OPEC)):
        for idx, asset in enumerate(ASSETS):
            for high, shift, color in (
                (False, -0.16, COLORS[0]),
                (True, 0.16, COLORS[1]),
            ):
                group = d.query(
                    "asset == @asset and event == @family and high == @high"
                )
                if group.empty:
                    continue
                row = group.iloc[0]
                ax.bar(idx + shift, row.post, width=0.28, color=color)
                ax.annotate(
                    f"{row.n:d}",
                    (idx + shift, row.post),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                )
        ax.margins(y=0.12)
        ax.set_xticks(range(3), ASSETS)
        ax.set_title("EIA releases" if family == EIA else "OPEC announcements")
    axes[0].set_ylabel("Post-event 5-observation mean squared return (%²)")
    axes[1].bar([], [], color=COLORS[0], label="Prior high-state probability < 0.5")
    axes[1].bar([], [], color=COLORS[1], label="Prior high-state probability ≥ 0.5")
    axes[1].legend(frameon=False, loc="upper right", fontsize=8)
    fig.suptitle("Announcement volatility by preceding regime and event count")
    return fig, source


def opec():
    source = "event_regressions.csv"
    data = pd.read_csv(OUT / source).query("case == 'OPEC plus VIX and OVX'")
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4), sharey=True)
    for ax, (term, label) in zip(
        axes,
        (
            ("supply_instrument", "Supply news"),
            ("information_instrument", "Informational shock"),
        ),
    ):
        rows = (
            data.query("term == @term")
            .set_index("asset")
            .reindex(ASSETS)
            .dropna(subset="coefficient")
        )
        ax.errorbar(
            rows.coefficient,
            list(rows.index),
            xerr=[rows.coefficient - rows.lo, rows.hi - rows.coefficient],
            fmt="o",
            color=COLORS[0],
            capsize=3,
        )
        ax.axvline(0, color="#666666", lw=0.8)
        ax.set(xlabel="Log variance coefficient", title=label)
    fig.suptitle(
        "OPEC instruments with prior volatility, regime probability, VIX and OVX"
    )
    return fig, source


def forecast():
    source = "paired_forecasts.csv"
    raw = pd.read_csv(OUT / source)
    data = raw.query(
        "horizon == 5 and period in ['validation', 'later'] and base != 'GARCH-T'"
    )
    names = {
        "inventory": "F5 plus first print",
        "release": "F5 plus release pulse",
        "news": "F5 plus GPR variants and conflict",
    }
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharey=True)
    for row, period in zip(axes, ("validation", "later")):
        for ax, (case, model_group) in zip(row, names.items()):
            d = data.query(
                "case == @case and extended == @model_group and period == @period"
            )
            for idx, model in enumerate(("Ridge", "XGBoost")):
                group = (
                    d.query("model == @model")
                    .set_index("asset")
                    .reindex(ASSETS)
                    .dropna(subset="delta")
                )
                points = [
                    ASSETS.index(asset) + (-0.12 if idx == 0 else 0.12)
                    for asset in group.index
                ]
                ax.errorbar(
                    group.delta,
                    points,
                    xerr=[group.delta - group.lo, group.hi - group.delta],
                    fmt="o",
                    color=COLORS[idx],
                    capsize=3,
                    label=model,
                )
            ax.axvline(0, color="#666666", lw=0.8)
            ax.set_yticks(range(3), ASSETS)
            ax.set_title(f"{case.title()} · {period}")
            ax.set_xlabel("Change in QLIKE")
            ax.xaxis.set_major_locator(MaxNLocator(4))
            if case == "news" and period == "later":
                ax.set_xscale("symlog", linthresh=0.01)
                ax.set_xticks([-100, -1, -0.01, 0, 0.01, 1, 100])
                ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
                ax.set_xlabel("Change in QLIKE (symmetric log scale)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Incremental five-observation volatility forecasts")
    return fig, source


def news():
    source = "news_volatility.csv"
    d = pd.read_csv(OUT / source).query(
        "case == 'news' and horizon == 5 and period != 'training'"
    )
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True)
    for ax, period in zip(axes, ("validation", "later")):
        for above, shift, color in ((False, -0.16, COLORS[0]), (True, 0.16, COLORS[1])):
            group = (
                d.query("period == @period and above_training_median == @above")
                .set_index("asset")
                .reindex(ASSETS)
            )
            ax.bar(
                np.arange(3) + shift,
                group.mean_target,
                width=0.28,
                color=color,
                label="At or above median" if above else "Below median",
            )
        ax.set_xticks(range(3), ASSETS)
        ax.set_title(period.title())
    axes[0].set_ylabel("Forward 5-observation mean squared return (%²)")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Subsequent volatility by corrected sampled conflict intensity")
    return fig, source


def main():
    directory = OUT / "figures"
    directory.mkdir(exist_ok=True)
    rows = []
    for i, plot in enumerate(
        (coverage, event_windows, inventory, regimes, opec, news, forecast), 1
    ):
        figure, source = plot()
        figure.tight_layout()
        name = f"{i:02d}_{plot.__name__}"
        for ext in ("png", "svg"):
            path = directory / f"{name}.{ext}"
            figure.savefig(path, metadata={"Date": None} if ext == "svg" else None)
            if ext == "svg":
                path.write_bytes(
                    b"\n".join(line.rstrip() for line in path.read_bytes().splitlines())
                    + b"\n"
                )
            rows.append(
                dict(
                    figure=name,
                    file=path.relative_to(ROOT).as_posix(),
                    source=source,
                    sha256=sha256(path),
                )
            )
        plt.close(figure)
    save(pd.DataFrame(rows), "figure_index")


if __name__ == "__main__":
    main()
