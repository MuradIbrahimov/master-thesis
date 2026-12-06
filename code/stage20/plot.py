"""Export the eight Stage 20 figures and their numerical sources."""

import hashlib
import re

from prepare import LOCAL, OUT, ROOT, save

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
    "axes.spines.right": False, "svg.hashsalt": "Stage 20", "axes.titleweight": "bold",
})
COLORS = {"Brent": "#165a72", "WTI": "#ae5132", "MS": "#165a72", "MG": "#ae5132"}


def read(name, local=False, **kwargs):
    return pd.read_csv((LOCAL if local else OUT) / f"{name}.csv", **kwargs)


def time_axis(ax):
    ax.axvspan(pd.Timestamp("2016-01-01"), pd.Timestamp("2020-01-01"), color="#497da1", alpha=0.11, zorder=-5)
    ax.axvline(pd.Timestamp("2020-01-01"), color="#666666", lw=0.7, ls="--")
    ax.xaxis.set_major_locator(mdates.YearLocator(3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def export(fig, rows, key, title, source, derived=None):
    if derived is not None:
        save(derived, source.removesuffix(".csv"))
    fig.suptitle(title, x=0.08, ha="left", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0.03, 0.02, 0.99, 0.92))
    for extension in ("png", "svg"):
        path = OUT / "figures" / f"{key}.{extension}"
        fig.savefig(path, dpi=250, metadata={"Date": None} if extension == "svg" else None)
        if extension == "svg":
            content = path.read_bytes().replace(b"\r\n", b"\n")
            path.write_bytes(re.sub(rb"[ \t]+(?=\n)", b"", content))
        rows.append(dict(figure=key, title=title, file=path.relative_to(ROOT).as_posix(), source=source,
                         sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    plt.close(fig)


def cycle(rows):
    panel = read("connectedness_predictors", True, parse_dates=["date", "origin"])
    monthly = (
        panel.assign(month=panel.date.dt.to_period("M").dt.to_timestamp("M"), squared=panel.y**2)
        .groupby(["market", "month"], as_index=False)
        .agg(s=("s", "mean"), external=("external", "mean"), received=("received", "mean"),
             trailing_square=("squared", "mean"), xle=("received_xle", "mean"),
             commodities=("received_commodities", "mean"), n=("s", "count"))
        .query("n > 0")
    )
    monthly["rms"] = np.sqrt(monthly.pop("trailing_square"))
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True)
    for oil, group in monthly.groupby("market"):
        axes[0].plot(group.month, group.s, label=oil, color=COLORS[oil], lw=1.2)
        axes[1].plot(group.month, group.rms, color=COLORS[oil], lw=1.2)
    axes[0].set_ylabel("Six-market TCI (%)")
    axes[1].set_ylabel("Monthly RMS return (%)")
    axes[0].legend(frameon=False, loc="upper right", ncol=2)
    for ax in axes:
        time_axis(ax)
    axes[-1].set_xlabel("Return month · shaded 2016–19 validation · dashed 2020 evaluation start")
    export(fig, rows, "01_connectedness_oil_volatility", "Connectedness and oil volatility",
           "monthly_connectedness_figure.csv", monthly)

    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True)
    for ax, (oil, group) in zip(axes, monthly.groupby("market")):
        for field, label, color in (("received", "All other markets", COLORS[oil]),
                                     ("commodities", "Other energy commodities", "#696780"),
                                     ("xle", "XLE", "#47866a")):
            ax.plot(group.month, group[field], label=label, color=color, lw=1.2)
        ax.set_title(oil, loc="left")
        ax.set_ylabel("Received share (%)")
        time_axis(ax)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, 1.24), frameon=False, ncol=3, fontsize=8)
    axes[-1].set_xlabel("Return month · shaded 2016–19 validation · dashed 2020 evaluation start")
    export(fig, rows, "02_directional_received", "Directional spillovers received by each oil market",
           "monthly_connectedness_figure.csv")

    fig, axes = plt.subplots(2, 1, figsize=(10, 5.8), sharex=True)
    for ax, (oil, group) in zip(axes, monthly.groupby("market")):
        ax.plot(group.month, group.s, label="Six markets", color=COLORS[oil], lw=1.3)
        ax.plot(group.month, group.external, label=f"Five markets excluding {oil}", color="#60558b", lw=1.15)
        ax.set_title(oil, loc="left")
        ax.set_ylabel("Total index (%)")
        ax.legend(loc="upper right", frameon=False, ncol=2)
        time_axis(ax)
    axes[-1].set_xlabel("Return month · shaded 2016–19 validation · dashed 2020 evaluation start")
    export(fig, rows, "07_leave_target_out", "Full-system and leave-target-out connectedness",
           "monthly_connectedness_figure.csv")


def regimes(rows):
    chunks = pd.read_csv(LOCAL / "forecasts.csv", chunksize=120000,
                         usecols=["date", "market", "split", "sample", "family", "tag", "kind", "state_prior", "state_filtered"])
    selected = []
    for group in chunks:
        selected.append(group.loc[group["sample"].eq("ovx") & group.family.eq("T") & group.tag.eq("VOS")])
    path = pd.concat(selected, ignore_index=True)
    path["month"] = pd.to_datetime(path.date).dt.to_period("M").dt.to_timestamp("M")
    path = path.groupby(["market", "kind", "month", "split"], as_index=False)[["state_prior", "state_filtered"]].mean()
    connectedness = read("monthly_connectedness_figure", parse_dates=["month"])
    path = path.merge(connectedness[["market", "month", "s"]], on=["market", "month"], validate="many_to_one")
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.9), sharex=True)
    for ax, (oil, group) in zip(axes, path.groupby("market")):
        for kind, by_model in group.groupby("kind"):
            ax.plot(by_model.month, by_model.state_prior, label=f"{kind} predicted high state", color=COLORS[kind])
        secondary = ax.twinx()
        secondary.plot(group.loc[group.kind.eq("MS"), "month"], group.loc[group.kind.eq("MS"), "s"],
                       color="#777777", lw=0.85, ls=":", label="Six-market total")
        secondary.set_ylabel("Total index (%)")
        secondary.spines["right"].set_visible(True)
        ax.set_ylim(-0.02, 1.02)
        time_axis(ax)
        ax.set_ylabel("Probability")
        ax.set_title(oil, loc="left")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0.12, 1.22), frameon=False, ncol=2, fontsize=8)
    axes[1].set_xlabel("Return month · shaded 2016–19 validation · dashed 2020 evaluation start")
    export(fig, rows, "03_regime_paths", "Predicted high-volatility probabilities and connectedness",
           "monthly_regime_figure.csv", path)


def contrasts(rows):
    source = read("transition_contrasts")
    source = source.loc[source["sample"].eq("ovx") & source.tag.eq("VOS") & source.family.eq("T")
                        & source.factor.eq("s") & source.contrast.isin(["entry", "persistence"])]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (contrast, group) in zip(axes, source.groupby("contrast")):
        for i, row in enumerate(group.itertuples()):
            ax.plot(row.change_pp, i, marker="o" if np.isfinite(row.ci_low) else "x", color=COLORS[row.market])
            if np.isfinite(row.ci_low):
                ax.hlines(i, row.ci_low, row.ci_high, color=COLORS[row.market])
        ax.set_yticks(range(len(group)), group.market + " " + group.kind)
        ax.axvline(0, color="#777777", lw=0.7)
        ax.set_xlabel("Probability change (percentage points)")
        ax.set_title(contrast.capitalize())
    fig.text(0.08, 0.017, "Training 10th to 90th percentile. An × marks an unavailable interval.", fontsize=9)
    export(fig, rows, "04_transition_contrasts", "Transition response to six-market connectedness",
           "transition_figure.csv", source)


def comparisons(rows):
    intervals = read("paired_loss_intervals")
    primary = intervals.loc[
        intervals["sample"].eq("ovx") & intervals.metric.eq("QLIKE") & intervals.block_length.eq(20)
        & intervals.restricted_model.str.endswith("-VO-T") & intervals.extended_model.str.endswith("-VOS-T")
    ].copy()
    primary["model_family"] = primary.extended_model.str.split("-").str[1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (split, group) in zip(axes, primary.groupby("split", sort=False)):
        for i, row in enumerate(group.itertuples()):
            ax.hlines(i, row.ci_low, row.ci_high, color=COLORS[row.market])
            ax.plot(row.difference, i, "o", color=COLORS[row.market])
        ax.set_yticks(range(len(group)), group.market + " " + group.model_family)
        ax.axvline(0, color="#777777", lw=0.7)
        ax.set_title(split.capitalize())
        ax.set_xlabel("QLIKE difference (extended − baseline)")
    export(fig, rows, "05_matched_vix_ovx", "Forecast effect of adding total connectedness",
           "principal_forecast_figure.csv", primary)

    crisis = read("crisis_sensitivity")
    crisis = crisis.loc[crisis["sample"].eq("ovx") & crisis.restricted_model.str.endswith("-VO-T")
                       & crisis.extended_model.str.endswith("-VOS-T")
                       & (crisis.period.ne("non-crisis") | crisis.split.eq("later"))].copy()
    crisis["model_family"] = crisis.extended_model.str.split("-").str[1]
    order = ("2008–09", "2020", "2022", "non-crisis", "later excluding 2020")
    labels = ("2008–09 fitted", "2020", "2022", "Later non-crisis", "Later without 2020")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, (oil, group) in zip(axes, crisis.groupby("market")):
        for kind, by_model in group.groupby("model_family"):
            y = np.array([order.index(name) for name in by_model.period]) + (0.13 if kind == "MS" else -0.13)
            ax.hlines(y, by_model.ci_low, by_model.ci_high, color=COLORS[kind])
            ax.plot(by_model.qlike_delta, y, "o", label=kind, color=COLORS[kind])
        ax.axvline(0, color="#777777", lw=0.7)
        ax.set_yticks(range(len(order)), labels)
        ax.set_title(oil)
        ax.set_xlabel("QLIKE difference")
    axes[-1].legend(frameon=False)
    export(fig, rows, "06_crisis_forecasts", "Total connectedness during crises and other periods",
           "crisis_figure.csv", crisis)

    state = read("state_agreement").query("split == 'validation'").copy()
    state = state.loc[
        (state["sample"].eq("ovx") & state.restricted_model.str.endswith("-VO-T") & state.extended_model.str.endswith("-VOS-T"))
        | (state["sample"].eq("start2010 vs ovx") & state.extended_model.str.endswith("-VOS-T"))
    ]
    state["model_family"] = state.extended_model.str.split("-").str[1]
    state["comparison"] = state["sample"].map({"ovx": "Add connectedness", "start2010 vs ovx": "Start training in 2010"})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (oil, group) in zip(axes, state.groupby("market")):
        labels = group.comparison + " · " + group.model_family
        y = np.arange(len(group))
        ax.barh(y+0.14, 100*group.direct, height=0.26, color="#165a72", label="Reference labels")
        ax.barh(y-0.14, 100*group.aligned, height=0.26, color="#b5763c", label="Best label alignment")
        ax.set_yticks(y, labels)
        ax.set_xlim(0, 100)
        ax.set_title(oil)
        ax.set_xlabel("Validation classification agreement (%)")
    axes[-1].legend(loc="upper right", bbox_to_anchor=(1, 1.23), frameon=False, fontsize=8)
    export(fig, rows, "08_regime_stability", "Regime classification stability across models",
           "state_agreement_figure.csv", state)


if __name__ == "__main__":
    (OUT / "figures").mkdir(exist_ok=True)
    index = []
    cycle(index)
    regimes(index)
    contrasts(index)
    comparisons(index)
    save(pd.DataFrame(index).sort_values(["figure", "file"]), "figure_index")
