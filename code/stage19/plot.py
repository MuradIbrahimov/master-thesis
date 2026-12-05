"""Publication figures from Stage 19 forecast and transition tables."""

import hashlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from design import DATA, END, LOCAL, MARKETS, OUT, ROOT, save_csv

FIG = OUT / "figures"
NAVY = "#25394e"
TEAL = "#007d83"
GOLD = "#b97c22"
RUST = "#b8493a"
SLATE = "#687d90"
GRAY = "#dfe6ea"
FACTORS = ("first_print", "revised_inventory", "production", "futures")
LABEL = {
    "first_print": "First-print stocks",
    "revised_inventory": "Revised stocks",
    "production": "US crude YoY",
    "futures": "WTI spread",
}
VARIABLE = {
    "first_print": "inventory_first",
    "revised_inventory": "inventory_revised",
    "production": "production",
    "futures": "term",
}
KINDS = ("MS", "MG")
INDEX = []


def data(name, dates=(), local=False):
    return pd.read_csv(
        (LOCAL if local else OUT) / f"{name}.csv",
        parse_dates=list(dates),
        low_memory=False,
    )


def save(fig, key, title, note, sources):
    fig.suptitle(title, fontsize=15, fontweight="bold", x=0.06, ha="left")
    fig.supxlabel(note, fontsize=7.6, x=0.06, ha="left", color=SLATE)
    for ext in ("png", "svg"):
        path = FIG / f"{key}.{ext}"
        fig.savefig(path, dpi=300, metadata={"Date": None} if ext == "svg" else None)
        if ext == "svg":
            clean = "\n".join(
                line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()
            )
            path.write_bytes((clean + "\n").encode())
        INDEX.append(
            {
                "figure": key,
                "file": path.relative_to(ROOT).as_posix(),
                "sources": " | ".join(sources),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    plt.close(fig)


def time(ax):
    ax.set_xlim(pd.Timestamp("2000-01-01"), END)
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for date in ("2016-01-01", "2020-01-01"):
        ax.axvline(pd.Timestamp(date), ls="--", color=SLATE, alpha=0.7, lw=0.8)
    ax.grid(axis="y")


def input_context(paths):
    n = pd.read_csv(
        DATA / "observations.csv",
        low_memory=False,
        parse_dates=["observation_date", "available_date"],
    )
    c = pd.read_csv(DATA / "wti_contracts.csv", parse_dates=["date"])
    lineage = []
    fig, axes = plt.subplots(3, 2, figsize=(12, 8), layout="constrained", sharex=True)
    spec = (
        (
            "first_print",
            "us_crude_stocks_first_print",
            "change",
            1000,
            "Million barrels",
            TEAL,
        ),
        ("production", "us_crude", "yoy_pct", 1, "Year-over-year growth (%)", GOLD),
        (
            "futures",
            "wti_futures",
            "term_spread_c2_minus_c1",
            1,
            "Second minus front (USD/bbl)",
            RUST,
        ),
    )
    for j, (key, variable, field, scale, unit, color) in enumerate(spec):
        ax, bx = axes[j]
        if key == "futures":
            dates = c.date
            values = c[field]
        else:
            native = n.loc[
                n.variable.eq(variable) & n[field].notna() & n.available_date.le(END)
            ]
            dates = native.available_date
            values = native[field] / scale
        input_month = (
            pd.Series(values.to_numpy(), index=dates)
            .groupby(dates.dt.to_period("M").to_numpy())
            .mean()
        )
        input_month = input_month.reindex(
            pd.period_range(input_month.index.min(), input_month.index.max(), freq="M")
        )
        if key == "futures":
            input_month = input_month.loc[
                input_month.index.end_time.normalize() <= dates.max()
            ]
        index = input_month.index.to_timestamp(how="end").normalize()
        ax.plot(index, input_month.to_numpy(), c=color, label=LABEL[key], lw=1.5)
        ax.axhline(0, c=SLATE, lw=0.7)
        ax.set(title=LABEL[key], ylabel=unit)
        lineage.append(
            pd.DataFrame(
                dict(
                    date=index,
                    sample=key,
                    market="input",
                    measure="input",
                    value=input_month.to_numpy(),
                )
            )
        )
        probability_lines = []
        vol = ax.twinx()
        vol.spines["right"].set_visible(True)
        for market, shade in (("Brent", NAVY), ("WTI", RUST)):
            path = paths.loc[
                paths.market.eq(market)
                & paths["sample"].eq(key)
                & paths.model.eq("MG-VF-T")
            ]
            # Group over fitted dates only. Separate runs when release coverage breaks.
            for i, (_, group) in enumerate(path.groupby("segment")):
                daily = group.set_index("date").sort_index()
                monthly = daily.groupby(daily.index.to_period("M")).agg(
                    p=("state_filtered", "mean"), rms=("actual", "mean")
                )
                if monthly.empty:
                    continue
                days = monthly.index.to_timestamp(how="end").normalize()
                vol.plot(
                    days,
                    monthly.rms.pow(0.5),
                    c=shade,
                    lw=0.95,
                    ls="--",
                    alpha=0.72,
                    label=market if i == 0 else None,
                )
                (line,) = bx.plot(
                    days, monthly.p, c=shade, lw=1.2, label=market if i == 0 else None
                )
                if i == 0:
                    probability_lines.append(line)
                for field in ("p", "rms"):
                    lineage.append(
                        pd.DataFrame(
                            dict(
                                date=days,
                                sample=key,
                                market=market,
                                measure=field,
                                value=monthly[field].to_numpy()
                                if field == "p"
                                else monthly[field].pow(0.5).to_numpy(),
                            )
                        )
                    )
        vol.set_ylabel("Observed RMS return (%)")
        if probability_lines:
            bx.legend(handles=probability_lines, ncol=2, fontsize=8, loc="lower right")
        bx.set(
            ylim=(0, 1.02),
            ylabel="High-state probability",
            title="Student-t MS-GARCH filtered probability",
        )
        for a in (ax, bx):
            time(a)
    save_csv(pd.concat(lineage, ignore_index=True), "context_figure")
    save(
        fig,
        "01_fundamentals_and_regimes",
        "Fundamentals, crude-oil volatility and filtered regimes",
        "Jan 2000–Oct 2026 · Monthly display. Dashed blue/red curves show Brent/WTI RMS returns. Vertical lines mark 2016 and 2020.",
        ["results/stage19/context_figure.csv"],
    )


def transition(contrast):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.0), layout="constrained", sharey=True)
    for i, market in enumerate(MARKETS):
        for j, kind in enumerate(KINDS):
            ax = axes[i, j]
            for k, case in enumerate(FACTORS):
                for transition_index, key in enumerate(("entry", "persistence")):
                    s = contrast.loc[
                        contrast.market.eq(market)
                        & contrast.kind.eq(kind)
                        & contrast["sample"].eq(case)
                        & contrast.tag.eq("VF")
                        & contrast.factor.eq(VARIABLE[case])
                        & contrast.contrast.eq(key)
                    ]
                    for family, color, offset in (
                        ("G", GOLD, -0.13),
                        ("T", TEAL, 0.13),
                    ):
                        row = s.loc[s.family.eq(family)].iloc[0]
                        y = 2 * k + transition_index + offset
                        bound = np.isfinite([row.ci_low, row.ci_high]).all()
                        if bound:
                            ax.hlines(y, row.ci_low, row.ci_high, colors=color, lw=1.75)
                        point = ax.scatter(
                            row.contrast_pp,
                            y,
                            facecolors=color if bound else "none",
                            edgecolors=color,
                            s=24,
                            label={"G": "Gaussian", "T": "Student-t"}[family]
                            if k == transition_index == 0
                            else None,
                            zorder=3,
                        )
                        assert np.isclose(point.get_offsets()[0, 0], row.contrast_pp)
            ax.axvline(0, c=SLATE, lw=0.9, ls="--")
            ax.set(
                title=f"{market} · {'fixed variance' if kind == 'MS' else 'MS-GARCH'}",
                xlabel="90th minus 10th percentile (pp)",
            )
            ax.set_yticks(
                range(8),
                [
                    f"{LABEL[case]} · {transition}"
                    for case in FACTORS
                    for transition in ("Entry", "Persistence")
                ],
            )
            ax.set_ylim(7.5, -0.5)
            ax.grid(axis="x")
    axes[0, 0].legend(ncol=2, fontsize=8)
    save(
        fig,
        "02_transition_contrasts",
        "Economic-factor transition contrasts by density",
        "Matched training through 2015. Other predictors at training medians. Filled markers have 95% intervals. Hollow markers show point estimates.",
        ["results/stage19/transition_contrasts.csv"],
    )


def risk_controls():
    risk = data("gpr_vix_robustness")
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained", sharey=True)
    for i, market in enumerate(MARKETS):
        for j, factor in enumerate(("gpr", "vix")):
            ax = axes[i, j]
            view = risk.loc[
                risk.market.eq(market)
                & risk.factor.eq(factor)
                & risk.family.eq("T")
                & risk.kind.eq("MS")
                & risk.before.eq("MS-GV-T")
                & risk.after.eq("MS-GVF-T")
            ]
            for k, case in enumerate(FACTORS):
                for g, contrast in enumerate(("entry", "persistence")):
                    sub = view.loc[
                        view["sample"].eq(case) & view.contrast.eq(contrast)
                    ].iloc[0]
                    y = 2 * k + g
                    ax.plot(
                        [sub.before_pp, sub.after_pp],
                        [y, y],
                        color=SLATE,
                        alpha=0.6,
                        lw=1.3,
                    )
                    for tag, color, delta in (
                        ("before", GOLD, -0.13),
                        ("after", TEAL, 0.13),
                    ):
                        low, high = sub[f"{tag}_low"], sub[f"{tag}_high"]
                        if np.isfinite(low):
                            ax.hlines(y + delta, low, high, colors=color, lw=1.4)
                        ax.scatter(
                            sub[f"{tag}_pp"],
                            y + delta,
                            c=color,
                            s=24,
                            label=tag.title() if k == g == 0 else None,
                        )
            ax.axvline(0, c=SLATE, lw=0.8, ls="--")
            ax.set(
                title=f"{market} · {factor.upper()}", xlabel="Transition contrast (pp)"
            )
            ax.set_yticks(
                range(8),
                [
                    f"{LABEL[case]} · {kind}"
                    for case in FACTORS
                    for kind in ("Entry", "Persistence")
                ],
            )
            ax.set_ylim(7.5, -0.5)
            ax.grid(axis="x")
    axes[0, 0].legend(ncol=2)
    save(
        fig,
        "03_gpr_vix_contrasts",
        "GPR and VIX associations before and after fundamentals",
        "Student-t fixed-variance Markov models. Scenario percentiles and dates are identical within each before/after comparison. Training through 2015.",
        ["results/stage19/gpr_vix_robustness.csv"],
    )


def forecast_figures(scores):
    loss = data("paired_loss_intervals")
    selected = loss.loc[
        loss.block.eq(20)
        & loss.metric.eq("qlike")
        & loss["sample"].isin(FACTORS)
        & loss.extended.isin(["MS-VF-T", "MG-VF-T"])
        & loss.restricted.isin(["MS-V-T", "MG-V-T"])
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), layout="constrained", sharey=True)
    for i, market in enumerate(MARKETS):
        for j, split in enumerate(("validation", "later")):
            ax = axes[i, j]
            for k, case in enumerate(FACTORS):
                for kind, color, offset in (("MS", GOLD, -0.13), ("MG", TEAL, 0.13)):
                    row = selected.loc[
                        selected.market.eq(market)
                        & selected["sample"].eq(case)
                        & selected.split.eq(split)
                        & selected.extended.eq(f"{kind}-VF-T")
                    ].iloc[0]
                    ax.hlines(k + offset, row.ci_low, row.ci_high, colors=color, lw=1.8)
                    ax.scatter(
                        row.difference,
                        k + offset,
                        c=color,
                        s=25,
                        label=kind if k == 0 else None,
                    )
            ax.axvline(0, c=SLATE, ls="--", lw=0.8)
            ax.set(
                title=f"{market} · {split.title()}",
                xlabel="QLIKE difference · extended minus restricted",
            )
            ax.set_yticks(range(4), [LABEL[f] for f in FACTORS])
            ax.set_ylim(3.55, -0.55)
            ax.grid(axis="x")
    axes[0, 0].legend(ncol=2)
    save(
        fig,
        "04_paired_forecasts",
        "Incremental forecast value on the same return intervals",
        "Student-t sequential forecasts. Intervals use 4,000 moving-block draws, block length 20. Negative differences favor the economic model.",
        ["results/stage19/paired_loss_intervals.csv"],
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    model_names = (
        "CV-G",
        "GARCH-G",
        "GARCH-T",
        "MS-V-T",
        "MS-VF-T",
        "MG-V-T",
        "MG-VF-T",
    )
    colors = (SLATE, SLATE, SLATE, GOLD, GOLD, TEAL, TEAL)
    for market, row_axes in zip(MARKETS, axes):
        for case, ax in zip(("first_print", "futures"), row_axes):
            for ix, (model, color) in enumerate(zip(model_names, colors)):
                subset = (
                    scores.loc[
                        scores.market.eq(market)
                        & scores["sample"].eq(case)
                        & scores.model.eq(model)
                    ]
                    .set_index("split")
                    .reindex(["training", "validation", "later"])
                )
                ax.plot(
                    range(3),
                    subset.qlike,
                    c=color,
                    marker=("s", "x", "^", "o", "o", "D", "D")[ix],
                    ls="-" if model.endswith("VF-T") else "--",
                    label=model,
                    lw=1.2,
                )
            ax.set_xticks(range(3), ["Training", "Validation", "Later"])
            ax.set(title=f"{market} · {LABEL[case]}", ylabel="Mean QLIKE")
            ax.grid(axis="y")
    axes[0, 0].legend(ncol=2, fontsize=7)
    save(
        fig,
        "05_period_benchmarks",
        "Matched benchmark performance across research periods",
        "Training is fitted. Validation and later are sequential with frozen training parameters. First-print later dates are concentrated in 2020.",
        ["results/stage19/forecast_comparison.csv"],
    )


def crisis_and_inventory():
    crisis = data("crisis_sensitivity")
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6), layout="constrained", sharey=True)
    order = (
        "financial_crisis",
        "covid_2020",
        "energy_crisis_2022",
        "later_excluding_2020",
    )
    episode_labels = ("2008–09 (fitted)", "2020", "2022", "Later excluding 2020")
    for i, market in enumerate(MARKETS):
        for j, kind in enumerate(KINDS):
            ax = axes[i, j]
            for k, case in enumerate(FACTORS):
                view = (
                    crisis.loc[
                        crisis.market.eq(market)
                        & crisis["sample"].eq(case)
                        & crisis.extended.eq(f"{kind}-VF-T")
                        & crisis.episode.isin(order)
                    ]
                    .set_index("episode")
                    .reindex(order)
                )
                ax.scatter(
                    view.qlike_difference,
                    np.arange(len(order)) + (k - 1.5) * 0.11,
                    s=25,
                    c=(TEAL, NAVY, GOLD, RUST)[k],
                    label=LABEL[case],
                )
            ax.axvline(0, c=SLATE, ls="--", lw=0.8)
            ax.set(
                title=f"{market} · {kind}",
                xlabel="QLIKE difference · extended minus restricted",
            )
            ax.set_yticks(range(len(order)), episode_labels)
            ax.set_ylim(len(order) - 0.45, -0.5)
            ax.grid(axis="x")
    axes[0, 0].legend(ncol=2, fontsize=7.6)
    save(
        fig,
        "06_crisis_sensitivity",
        "Forecast performance during historical disruptions",
        "Student-t sequential models after 2015. The financial-crisis results describe fitted returns. Missing markets or episodes have no point.",
        ["results/stage19/crisis_sensitivity.csv"],
    )
    n = pd.read_csv(
        DATA / "observations.csv",
        parse_dates=["observation_date", "available_date"],
        low_memory=False,
    )
    cols = ["observation_date", "available_date", "change"]
    first = n.loc[n.variable.eq("us_crude_stocks_first_print"), cols].set_index(
        "observation_date"
    )
    revised = n.loc[n.variable.eq("us_crude_stocks"), cols].set_index(
        "observation_date"
    )
    matched = first.join(
        revised, how="inner", lsuffix="_first", rsuffix="_revised"
    ).dropna(subset=["change_first", "change_revised"])
    matched = matched.loc[
        matched.available_date_first.le(END) & matched.available_date_revised.le(END)
    ]
    matched[["change_first", "change_revised"]] /= 1000
    save_csv(matched.reset_index(), "inventory_vintage_figure")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
    ax = axes[0]
    ax.scatter(matched.change_first, matched.change_revised, c=TEAL, s=19, alpha=0.55)
    limit = np.max(np.abs(matched[["change_first", "change_revised"]].to_numpy()))
    ax.plot([-limit, limit], [-limit, limit], c=SLATE, lw=1, ls="--")
    ax.set(
        title=f"Same reference releases (N={len(matched):,})",
        xlabel="First-print change (million bbl)",
        ylabel="Revised change (million bbl)",
    )
    loss = data("paired_loss_intervals")
    ax = axes[1]
    pool = loss.loc[
        loss.extended.isin(["MS-VF-T", "MG-VF-T"])
        & loss["sample"].isin(["vintage_matched_first", "vintage_matched_revised"])
        & loss.split.eq("validation")
        & loss.metric.eq("qlike")
        & loss.block.isna()
    ]
    for i, (market, kind) in enumerate([(m, k) for m in MARKETS for k in KINDS]):
        for key, color, offset in (
            ("vintage_matched_first", TEAL, -0.15),
            ("vintage_matched_revised", GOLD, 0.15),
        ):
            row = pool.loc[
                pool.market.eq(market)
                & pool["sample"].eq(key)
                & pool.extended.eq(f"{kind}-VF-T")
            ].iloc[0]
            ax.scatter(
                row.difference,
                i + offset,
                c=color,
                s=27,
                label="First print"
                if i == 0 and offset < 0
                else ("Revised" if i == 0 else None),
            )
    ax.axvline(0, c=SLATE, ls="--", lw=0.8)
    ax.set(
        title="Matched validation performance",
        xlabel="QLIKE difference · extended minus restricted",
    )
    ax.set_yticks(range(4), ["Brent MS", "Brent MG", "WTI MS", "WTI MG"])
    ax.set_ylim(3.55, -0.55)
    ax.legend(ncol=2, fontsize=8)
    ax.grid(axis="x")
    save(
        fig,
        "07_inventory_vintages",
        "First-print and revised commercial crude inventories",
        "US commercial stocks excluding SPR. Revised-value forecasts are retrospective. Validation compares identical target dates.",
        [
            "results/stage19/inventory_vintage_figure.csv",
            "results/stage19/paired_loss_intervals.csv",
        ],
    )


def native_frequency():
    f = data("frequency_loss_intervals")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained", sharey=True)
    seq = (
        ("first_print", "validation"),
        ("first_print", "covid_2020"),
        ("revised_inventory", "validation"),
        ("production", "validation"),
        ("production", "later"),
    )
    for ax, market in zip(axes, MARKETS):
        for i, (name, split) in enumerate(seq):
            block = 3 if name == "production" else 4
            for kind, color, off in (("MS", GOLD, -0.13), ("MG", TEAL, 0.13)):
                selected = f.loc[
                    f.market.eq(market)
                    & f["sample"].eq(name)
                    & f.split.eq(split)
                    & f.block.eq(block)
                    & f.extended.eq(f"{kind}-VF-T")
                ]
                if selected.empty:
                    continue
                row = selected.iloc[0]
                ax.hlines(i + off, row.ci_low, row.ci_high, colors=color, lw=1.6)
                ax.scatter(
                    row.difference,
                    i + off,
                    c=color,
                    s=24,
                    label=kind if i == 0 else None,
                )
        ax.axvline(0, c=SLATE, ls="--", lw=0.8)
        ax.set(title=market, xlabel="QLIKE difference · extended minus restricted")
        ax.set_yticks(
            range(len(seq)), [f"{LABEL[n]} · {s.replace('_', ' ')}" for n, s in seq]
        )
        ax.set_ylim(len(seq) - 0.55, -0.5)
        ax.grid(axis="x")
    axes[0].legend(ncol=2)
    save(
        fig,
        "08_native_frequency",
        "Inventory and production forecasts at their release frequency",
        "One complete week or month per release. Each period forecast averages sequential daily one-step forecasts. 95% block intervals.",
        ["results/stage19/frequency_loss_intervals.csv"],
    )


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "text.color": NAVY,
            "axes.labelcolor": NAVY,
            "axes.titlecolor": NAVY,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.axisbelow": True,
            "grid.color": GRAY,
            "axes.edgecolor": "#9faebb",
            "svg.fonttype": "none",
            "svg.hashsalt": "stage19",
        }
    )
    needed = [
        "date",
        "segment",
        "state_filtered",
        "actual",
        "market",
        "sample",
        "model",
    ]
    forecasts = pd.concat(
        [
            pd.read_csv(
                LOCAL / f"{period}_forecasts.csv", usecols=needed, parse_dates=["date"]
            )
            for period in ("training", "validation", "later")
        ],
        ignore_index=True,
    )
    input_context(forecasts)
    transition(data("transition_contrasts"))
    risk_controls()
    forecast_figures(data("forecast_comparison"))
    crisis_and_inventory()
    native_frequency()
    save_csv(pd.DataFrame(INDEX), "figure_index")
    print(f"{len(INDEX) // 2} figures exported in PNG and SVG", flush=True)


if __name__ == "__main__":
    main()
