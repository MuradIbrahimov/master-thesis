"""Export practical application comparisons and their numerical figure sources."""

import hashlib
import re

from integrity import OUT, ROOT, read, save

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "svg.hashsalt": "Stage 21",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
    }
)
COLORS = {"validation": "#18647a", "later": "#a34b2c"}


def export(fig, index, name, title, source, table):
    save(table, source)
    fig.suptitle(title, x=0.07, y=0.98, ha="left", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0.026, 0.026, 0.99, 0.9))
    for extension in ("png", "svg"):
        dest = OUT / "figures" / f"{name}.{extension}"
        fig.savefig(
            dest, dpi=250, metadata={"Date": None} if extension == "svg" else None
        )
        if extension == "svg":
            content = dest.read_bytes().replace(b"\r\n", b"\n")
            dest.write_bytes(re.sub(rb"[ \t]+(?=\n)", b"", content))
        index.append(
            dict(
                figure=name,
                title=title,
                file=dest.relative_to(ROOT).as_posix(),
                source=source + ".csv",
                sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
            )
        )
    plt.close(fig)


def paired_axes(ax, data, comparisons, labels, xlabel="QLIKE difference"):
    for j, (a, b) in enumerate(comparisons):
        pair = data.loc[data.base.eq(a) & data.extended.eq(b)]
        for row in pair.itertuples():
            y = j + (0.13 if row.period == "validation" else -0.13)
            ax.hlines(y, row.lo, row.hi, color=COLORS[row.period], lw=1.65)
            ax.scatter(row.qlike_delta, y, color=COLORS[row.period], s=22, zorder=3)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlim(auto=True)
    ax.set_ylim(len(labels) - 0.58, -0.43)
    ax.axvline(0, color="#7b7b7b", lw=0.8, ls="--")
    ax.set_xlabel(xlabel)


def xle_figures(index, scores, paired):
    models = [
        "constant",
        "trailing20",
        "EWMA",
        "GARCH-t",
        "MS-C",
        "MG-C",
        "X0",
        "X1",
        "X3-B",
        "X3-W",
    ]
    selected = scores.loc[
        scores.asset.eq("XLE")
        & scores["case"].eq("oil")
        & scores.horizon.eq(1)
        & scores.split.isin(COLORS)
        & scores.model.isin(models)
    ].copy()
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 5.1), sharey=True)
    for ax, (period, color) in zip(axes, COLORS.items()):
        group = selected.loc[selected.split.eq(period)].set_index("model").loc[models]
        ax.scatter(group.qlike, range(len(group)), color=color, s=28)
        ax.set_yticks(range(len(group)), group.index)
        ax.set_title(period.capitalize(), loc="left")
        ax.set_xlabel("Mean QLIKE")
        ax.grid(axis="x", alpha=0.18)
    axes[0].invert_yaxis()
    export(
        fig,
        index,
        "01_xle_benchmarks",
        "One-observation XLE volatility forecast benchmarks",
        "xle_benchmarks_figure",
        selected,
    )

    tests = [
        ("X1", "X2-B"),
        ("X1", "X2-W"),
        ("X2-B", "X3-B"),
        ("X2-W", "X3-W"),
        ("X3-B", "X3-W"),
    ]
    labels = [
        "Brent volatility",
        "WTI volatility",
        "Brent regime probability",
        "WTI regime probability",
        "WTI versus Brent",
    ]
    selected = paired.loc[
        paired.asset.eq("XLE")
        & paired["case"].eq("oil")
        & paired[["base", "extended"]].apply(tuple, axis=1).isin(tests)
    ].copy()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
    for ax, h in zip(axes, (1, 5, 20)):
        paired_axes(ax, selected.loc[selected.horizon.eq(h)], tests, labels)
        ax.set_title(f"{h} observation" + ("s" if h != 1 else ""), loc="left")
    fig.text(
        0.13,
        0.018,
        "Blue shows validation. Rust shows later historical evaluation. Bars are 95% block intervals.",
        fontsize=9,
    )
    export(
        fig,
        index,
        "02_xle_oil_features",
        "The incremental forecasting contribution of oil information",
        "xle_oil_features_figure",
        selected,
    )

    tests = [("X1", x) for x in ("tci", "received", "external")]
    selected = paired.loc[paired.asset.eq("XLE") & paired["case"].eq("spill")].copy()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    paired_axes(
        ax,
        selected,
        tests,
        ["Six-market total", "Received by XLE", "Five markets excluding XLE"],
    )
    fig.text(
        0.14,
        0.025,
        "Blue shows validation. Rust shows later historical evaluation.",
        fontsize=9,
    )
    export(
        fig,
        index,
        "03_xle_connectedness",
        "Connectedness additions to the XLE VIX/OVX benchmark",
        "xle_connectedness_figure",
        selected,
    )


def product_figures(index, paired):
    assets = ("WTI futures", "Heating oil", "ULSD")
    tests = [
        ("X1", "X2-B"),
        ("X1", "X2-W"),
        ("X2-B", "X3-B"),
        ("X2-W", "X3-W"),
        ("X3-W", "X3-W+spread"),
    ]
    labels = [
        "Brent volatility",
        "WTI volatility",
        "Brent regime probability",
        "WTI regime probability",
        "WTI futures spread",
    ]
    select = paired.loc[
        paired.asset.isin(assets)
        & paired.horizon.eq(1)
        & paired[["base", "extended"]].apply(tuple, axis=1).isin(tests)
    ].copy()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), sharey=True)
    for ax, asset in zip(axes, assets):
        paired_axes(ax, select.loc[select.asset.eq(asset)], tests, labels)
        ax.set_title(asset, loc="left")
    fig.text(
        0.14,
        0.019,
        "Blue shows validation. Rust shows later historical evaluation. Blank rows indicate an unestimated comparison.",
        fontsize=9,
    )
    export(
        fig,
        index,
        "04_futures_and_products",
        "Oil information in futures and petroleum-product forecasts",
        "futures_products_figure",
        select,
    )


def tracking_and_allocation(index):
    tracking = read("tracking_error", OUT)
    select = tracking.loc[tracking.split.isin(COLORS)].copy()
    labels = [
        "XLE adjusted price vs XLE NAV",
        "XOP NAV vs XLE NAV",
        "XLE NAV vs SPY NAV",
    ]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for i, (period, color) in enumerate(COLORS.items()):
        risk = select.loc[select.split.eq(period)].set_index("comparison").loc[labels]
        ax.barh(
            np.arange(len(risk)) + (i - 0.5) * 0.28,
            risk.annualized_tracking_error_pct,
            height=0.25,
            color=color,
            label=period.capitalize(),
        )
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("Annualized standard deviation of active returns (%)")
    ax.legend(loc="upper right", frameon=False)
    export(
        fig,
        index,
        "05_tracking_error",
        "Same-interval investment return dispersion",
        "tracking_error_figure",
        select,
    )
    allocation = read("illustrative_allocation", OUT)
    select = allocation.loc[allocation.cost_bps.eq(5)].copy()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    for ax, (metric, label) in zip(
        axes,
        (
            ("annualized_volatility_pct", "Annualized volatility (%)"),
            ("annualized_return_pct", "Annualized return (%)"),
        ),
    ):
        for i, (period, color) in enumerate(COLORS.items()):
            group = select.loc[select.period.eq(period)]
            y = np.arange(len(group))
            ax.barh(
                y + (i - 0.5) * 0.28,
                group[metric],
                color=color,
                height=0.25,
                label=period.capitalize(),
            )
            ax.set_yticks(y, group.rule)
        ax.set_xlabel(label)
        ax.grid(axis="x", alpha=0.16)
    axes[0].invert_yaxis()
    axes[-1].legend(frameon=False, loc="lower right")
    export(
        fig,
        index,
        "06_xle_allocation",
        "Illustrative XLE exposure and risk at five basis points",
        "illustrative_allocation_figure",
        select,
    )


def main():
    (OUT / "figures").mkdir(exist_ok=True)
    index = []
    scores = read("application_scores", OUT)
    raw = read("application_paired", OUT)
    paired = raw.loc[raw.block.eq(20) & raw.period.isin(COLORS)]
    xle_figures(index, scores, paired)
    product_figures(index, paired)
    tracking_and_allocation(index)
    save(pd.DataFrame(index), "figure_index")


if __name__ == "__main__":
    main()
