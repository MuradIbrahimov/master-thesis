"""Render and verify thesis figures using only the archived Stage 15/16 CSVs."""

from functools import lru_cache
import hashlib
from pathlib import Path
import platform
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd
from PIL import Image
import scipy
from scipy.stats import norm, t

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/figures/stage16"
S15 = ROOT / "results/stage15"
S16 = ROOT / "results/stage16"
MARKETS = ("Brent", "WTI")
DPI = 600
SOURCE = {
    "paths": S16 / "forecast_paths.csv",
    "benchmarks": S16 / "benchmark_forecast_paths.csv",
    "scores": S16 / "forecast_and_residual_diagnostics.csv",
    "pairs": S16 / "validation_paired_losses.csv",
    "parameters": S16 / "model_parameters.csv",
    "tails": S16 / "tail_calibration.csv",
    "crisis": S16 / "test_sensitivity.csv",
    "effects": S16 / "bootstrap_effects_summary.csv",
    "draws": S16 / "bootstrap_effects_draws.csv",
    "points": S16 / "transition_effects.csv",
    "stage15_paths": S15 / "conditional_predictive_paths.csv",
    "stage15_diagnostics": S15 / "conditional_diagnostics.csv",
    "stage15_crisis": S15 / "forecast_sensitivity.csv",
}
LOSSES = {
    "qlike": "qlike",
    "log_score": "negative_log_score",
    "mae": "absolute_error",
    "mse": "squared_error",
}
LOSS_NAMES = {
    "qlike": "QLIKE",
    "log_score": "Negative log score",
    "mae": "MAE",
    "mse": "MSE",
}
MODELS = (
    "B1",
    "B1-t",
    "M1",
    "M3",
    "M4",
    "M4-t",
    "M5",
    "M5-t",
    "MG0-G",
    "MG0-T",
    "MG4-G",
    "MG4-T",
    "MG5-G",
    "MG5-T",
)
FAMILY = ("G", "T")
COLORS = {
    "G": "#155783",
    "T": "#b34a26",
    "GARCH": "#4c6281",
    "Markov": "#725784",
    "MS-GARCH": "#167760",
}
INK = "#232832"
MUTED = "#576170"
GRID = "#dfe4e9"
PAIRS = (
    ("MG0-G", "B1"),
    ("MG0-T", "B1-t"),
    ("MG4-G", "M4"),
    ("MG5-G", "M5"),
    ("MG4-T", "M4-t"),
    ("MG5-T", "M5-t"),
    ("MG0-T", "MG0-G"),
    ("MG4-T", "MG4-G"),
    ("MG5-T", "MG5-G"),
    ("MG4-G", "MG0-G"),
    ("MG4-T", "MG0-T"),
    ("MG5-G", "MG4-G"),
    ("MG5-T", "MG4-T"),
    ("MG5-G", "B1"),
    ("MG5-T", "B1-t"),
)
SCENARIOS = {
    "original": None,
    "exclude_apr20_22": ("2020-04-20", "2020-04-22"),
    "exclude_mar_may": ("2020-03-01", "2020-05-31"),
    "exclude_2020": ("2020-01-01", "2020-12-31"),
}
CRISIS_MODELS = ("B1", "B1-t", "M4", "M4-t", "MG0-T", "MG4-T", "MG5-G", "MG5-T")
CRISIS_STYLE = (
    ("#536782", "o", (0, (2, 1))),
    ("#536782", "s", (0, (2, 1))),
    ("#795891", "^", (0, (4, 2))),
    ("#795891", "v", (0, (4, 2))),
    ("#397a64", "P", "-"),
    ("#1c8e9a", "D", "-"),
    (COLORS["G"], "o", "-"),
    (COLORS["T"], "s", "-"),
)


@lru_cache(maxsize=None)
def csv(key):
    return pd.read_csv(SOURCE[key], float_precision="round_trip")


@lru_cache(maxsize=None)
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Ledger:
    def __init__(self):
        self.rows = []

    def numeric(self, figure, series, sources, actual, expected, rule, atol=1e-9):
        a, b = np.asarray(actual), np.asarray(expected)
        same_shape = a.shape == b.shape
        is_numeric = a.dtype.kind in "fiu" and b.dtype.kind in "fiu"
        error = None
        if same_shape and is_numeric and a.size:
            error = float(np.max(np.abs(a - b)))
            ok = bool(np.isfinite(error) and error <= atol)
        else:
            ok = same_shape and np.array_equal(a, b)
        self.record(
            figure,
            series,
            sources,
            a.size,
            rule,
            ok,
            error,
            atol if is_numeric else None,
        )

    def record(
        self, figure, series, sources, count, rule, ok, error=None, tolerance=None
    ):
        paths = [SOURCE[key] for key in sources]
        self.rows.append(
            dict(
                figure=figure,
                series=series,
                status="PASS" if ok else "FAIL",
                values_checked=count,
                check=rule,
                max_abs_error=error,
                tolerance=tolerance,
                source_files=" | ".join(p.relative_to(ROOT).as_posix() for p in paths),
                source_sha256=" | ".join(digest(p) for p in paths),
            )
        )
        if not ok:
            raise ValueError(
                f"{figure} / {series} failed {rule}: error={error}, tolerance={tolerance}"
            )


def line(ax, ledger, figure, key, sources, x, y, **style):
    (artist,) = ax.plot(x, y, **style)
    if np.asarray(x).dtype.kind == "M":
        artist_x = artist.get_xdata(orig=False)
        expected_x = mdates.date2num(x)
    else:
        artist_x = artist.get_xdata(orig=True)
        expected_x = x
    ledger.numeric(
        figure,
        key,
        sources,
        np.c_[artist_x, artist.get_ydata()],
        np.c_[expected_x, y],
        "Line coordinates vs selected or reconstructed CSV values",
        1e-12,
    )
    return artist


def dots(ax, ledger, figure, key, sources, x, y, **style):
    artist = ax.scatter(x, y, **style)
    ledger.numeric(
        figure,
        key,
        sources,
        artist.get_offsets(),
        np.c_[x, y],
        "Point positions vs selected CSV values",
        1e-12,
    )


def bars(ax, ledger, figure, key, sources, y, low, high, **style):
    artist = ax.hlines(y, low, high, **style)
    expected = np.stack([np.c_[low, y], np.c_[high, y]], axis=1)
    ledger.numeric(
        figure,
        key,
        sources,
        artist.get_segments(),
        expected,
        "Horizontal segment endpoints vs archived limits",
        1e-12,
    )


def configure():
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#a9b2be",
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.65,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "svg.fonttype": "none",
            "svg.hashsalt": "thesis-stage16-figures",
            "path.simplify": False,
            "savefig.facecolor": "white",
        }
    )


def grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, linewidth=0.65)
    ax.tick_params(length=3, width=0.65, pad=4)


def legend(fig, handles, columns, y=0.99):
    fig.legend(
        handles=handles,
        ncol=columns,
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        handlelength=2.2,
        columnspacing=1.45,
    )


def regime_handles():
    return [
        Line2D(
            [],
            [],
            color=COLORS[f],
            linestyle="-" if f == "G" else "--",
            linewidth=1.45,
            label="Gaussian" if f == "G" else "Student-t",
        )
        for f in FAMILY
    ]


def export(fig, figure, ledger):
    png, svg = (OUT / f"{figure}.{ext}" for ext in ("png", "svg"))
    fig.savefig(
        png, dpi=DPI, metadata={"Software": f"Matplotlib {matplotlib.__version__}"}
    )
    fig.savefig(svg, metadata={"Date": None, "Creator": "code/stage16/plot_figures.py"})
    # SVG path data keeps the newline as a token separator.
    svg_text = svg.read_text(encoding="utf-8")
    svg.write_text(
        "".join(row.rstrip() + "\n" for row in svg_text.splitlines()),
        encoding="utf-8",
        newline="\n",
    )
    with Image.open(png) as im:
        expected = np.round(np.asarray(fig.get_size_inches()) * DPI)
        ledger.numeric(
            figure,
            "PNG dimensions",
            (),
            np.asarray(im.size),
            expected,
            "Canvas size at 600 dpi",
            1,
        )
        ledger.numeric(
            figure,
            "PNG resolution",
            (),
            im.info["dpi"],
            [DPI, DPI],
            "Embedded DPI",
            0.02,
        )
        manuscript = OUT / "docs_ready"
        manuscript.mkdir(exist_ok=True)
        im.convert("RGB").resize(
            (im.width // 2, im.height // 2), Image.Resampling.LANCZOS
        ).save(manuscript / png.name, dpi=(DPI // 2, DPI // 2), optimize=True)
    root = ET.parse(svg).getroot()
    ledger.record(
        figure,
        "SVG export",
        (),
        1,
        "Valid SVG with a viewBox and editable text",
        root.tag.endswith("}svg")
        and "viewBox" in root.attrib
        and any(n.tag.endswith("}text") for n in root.iter()),
    )
    plt.close(fig)


@lru_cache(maxsize=None)
def daily(market, period):
    window = "primary" if period == "validation" else "through2019"
    new = csv("paths").query(
        "market == @market and window == @window and period == @period"
    )
    standard = csv("benchmarks").query("market == @market and period == @period")
    combined = pd.concat([new, standard], ignore_index=True).sort_values(
        ["model", "date"]
    )
    wide = combined.pivot(index="date", columns="model", values="observed_return_pct")
    if wide.isna().any().any() or not np.allclose(
        wide.to_numpy(), wide.iloc[:, :1].to_numpy(), atol=1e-8, rtol=0
    ):
        raise ValueError(
            f"Nonidentical evaluation dates or targets in {market} {period}"
        )
    return combined


def volatility(ledger):
    name = "01_volatility_and_filtered_regimes"
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 5.8), sharex=True, sharey="row")
    fig.subplots_adjust(
        left=0.095, right=0.98, bottom=0.12, top=0.86, wspace=0.11, hspace=0.19
    )
    for j, market in enumerate(MARKETS):
        axes[0, j].set_title(market, loc="left", pad=8)
        for a in axes[:, j]:
            a.axvspan(
                pd.Timestamp("2020-01-01"),
                pd.Timestamp("2020-12-31"),
                color="#e9edf2",
                zorder=0,
            )
            a.axvline(pd.Timestamp("2020-01-01"), color="#8b97a6", lw=0.65)
            grid(a, "y")
        for f in FAMILY:
            model = f"MG5-{f}"
            for period in ("validation", "test"):
                path = daily(market, period).query("model == @model")
                dates = pd.to_datetime(path.date).to_numpy()
                volatility_pct = np.sqrt(path.predicted_variance_pct2.to_numpy())
                ledger.numeric(
                    name,
                    f"{market} {model} {period} variance identity",
                    ("paths",),
                    path.predicted_variance_pct2,
                    path.predicted_second_moment_pct2 - path.predicted_mean_pct**2,
                    "Mixture conditional variance equals second moment minus squared mean",
                    2e-8,
                )
                ledger.record(
                    name,
                    f"{market} {model} {period} range",
                    ("paths",),
                    len(path),
                    "Strict date order and filtered probability in [0,1]",
                    path.date.is_monotonic_increasing
                    and path.date.is_unique
                    and path.filtered_high.between(0, 1).all(),
                )
                style = dict(
                    color=COLORS[f],
                    alpha=0.82 if f == "G" else 0.92,
                    lw=0.85 if f == "G" else 0.8,
                    linestyle="-" if f == "G" else "--",
                )
                sections = [slice(None)]
                if market == "WTI" and period == "test":
                    split = np.searchsorted(dates, np.datetime64("2020-04-20"))
                    ledger.numeric(
                        name,
                        f"{model} adjacent plotted WTI dates around nonpositive price",
                        ("paths",),
                        dates[split - 1 : split + 1],
                        np.array(["2020-04-17", "2020-04-22"], dtype="datetime64[ns]"),
                        "Break the line across the two undefined WTI return dates",
                    )
                    sections = [slice(0, split), slice(split, None)]
                for k, span in enumerate(sections, start=1):
                    key = f"{market} {model} {period} segment {k}"
                    line(
                        axes[0, j],
                        ledger,
                        name,
                        f"{key} SD",
                        ("paths",),
                        dates[span],
                        volatility_pct[span],
                        **style,
                    )
                    line(
                        axes[1, j],
                        ledger,
                        name,
                        f"{key} filtered high",
                        ("paths",),
                        dates[span],
                        path.filtered_high.to_numpy()[span],
                        **style,
                    )
        axes[1, j].set_ylim(-0.025, 1.025)
        axes[1, j].set_yticks([0, 0.25, 0.50, 0.75, 1])
        axes[1, j].yaxis.set_major_formatter(PercentFormatter(xmax=1))
        axes[1, j].xaxis.set_major_locator(mdates.YearLocator(2))
        axes[1, j].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        axes[1, j].set_xlim(pd.Timestamp("2015-11-01"), pd.Timestamp("2026-12-01"))
    axes[0, 0].set_ylabel("Conditional volatility (%)")
    axes[1, 0].set_ylabel("Filtered high-state probability")
    axes[0, 0].set_ylim(bottom=0)
    legend(fig, regime_handles(), 2, 0.97)
    export(fig, name, ledger)


def family_of(name):
    if name.startswith("MG"):
        return "MS-GARCH"
    if name.startswith("M"):
        return "Markov"
    return "GARCH"


def validation(ledger):
    name = "02_validation_forecast_scores"
    fig, axes = plt.subplots(2, 4, figsize=(12.8, 7.2), sharey=True)
    fig.subplots_adjust(
        left=0.14, right=0.983, bottom=0.068, top=0.88, wspace=0.35, hspace=0.26
    )
    for i, market in enumerate(MARKETS):
        totals = (
            csv("scores")
            .query(
                "market == @market and window == 'primary' and period == 'validation'"
            )
            .set_index("model")
            .loc[list(MODELS)]
        )
        group = daily(market, "validation").groupby("model")
        ledger.numeric(
            name,
            f"{market} sample sizes",
            ("scores", "paths", "benchmarks"),
            totals.n,
            group.size().loc[list(MODELS)],
            "Archived summary count vs matched daily forecasts",
        )
        for j, (metric, column) in enumerate(LOSSES.items()):
            ax = axes[i, j]
            values = totals[metric].to_numpy()
            ledger.numeric(
                name,
                f"{market} {metric} mean",
                ("scores", "paths", "benchmarks"),
                values,
                group[column].mean().loc[list(MODELS)],
                "Archived mean score vs daily CSV mean",
                1e-8,
            )
            for group_name, marker in (
                ("GARCH", "s"),
                ("Markov", "o"),
                ("MS-GARCH", "D"),
            ):
                yy = np.flatnonzero([family_of(m) == group_name for m in MODELS])
                dots(
                    ax,
                    ledger,
                    name,
                    f"{market} {metric} {group_name}",
                    ("scores",),
                    values[yy],
                    yy,
                    color=COLORS[group_name],
                    marker=marker,
                    s=25,
                    edgecolors="none",
                    zorder=3,
                )
            ax.set_yticks(range(len(MODELS)), MODELS)
            if j == 0:
                ax.set_ylabel(
                    f"{market}  ·  n = {totals.n.iloc[0]:,}", weight="bold", labelpad=14
                )
            grid(ax)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.set_ylim(len(MODELS) - 0.5, -0.5)
            ax.set_title(LOSS_NAMES[metric], loc="left", pad=8)
            for boundary in (1.5, 7.5):
                ax.axhline(boundary, color=GRID, lw=0.65)
    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker=m,
            label=label,
            color=COLORS[label],
            markersize=5.5,
        )
        for label, m in (("GARCH", "s"), ("Markov", "o"), ("MS-GARCH", "D"))
    ]
    legend(fig, handles, 3, 0.97)
    export(fig, name, ledger)


def paired(ledger):
    name = "03_paired_validation_loss_differences"
    fig, axes = plt.subplots(2, 4, figsize=(13, 8.1), sharey=True)
    fig.subplots_adjust(
        left=0.20, right=0.982, bottom=0.07, top=0.89, wspace=0.31, hspace=0.22
    )
    labels = [f"{a} − {b}" for a, b in PAIRS]
    pair_index = pd.MultiIndex.from_tuples(PAIRS)
    for i, market in enumerate(MARKETS):
        score = csv("pairs").query(
            "market == @market and window == 'primary' and block == 10"
        )
        by_date = daily(market, "validation").pivot(
            index="date", columns="model", values=list(LOSSES.values())
        )
        n = len(by_date)
        rng = np.random.default_rng(161129 + 10)
        starts = rng.integers(0, n - 10 + 1, (4000, int(np.ceil(n / 10))))
        index = (starts[:, :, None] + np.arange(10)).reshape(4000, -1)[:, :n]
        for j, (metric, column) in enumerate(LOSSES.items()):
            ax = axes[i, j]
            rows = (
                score.query("metric == @metric")
                .set_index(["left", "right"])
                .loc[pair_index]
            )
            replay = []
            for left, right in PAIRS:
                differences = (
                    by_date[column][left] - by_date[column][right]
                ).to_numpy()
                point = differences.mean()
                bounds = 2 * point - np.quantile(
                    differences[index].mean(axis=1), [0.975, 0.025]
                )
                replay.append([point, *bounds])
            values = rows[
                ["left_minus_right", "basic95_low", "basic95_high"]
            ].to_numpy()
            ledger.numeric(
                name,
                f"{market} {metric} bootstrap replay",
                ("pairs", "paths", "benchmarks"),
                values,
                replay,
                "All means and 95% limits vs 4,000 independently indexed 10-observation block draws",
                2e-8,
            )
            ledger.record(
                name,
                f"{market} {metric} draws and sample",
                ("pairs",),
                len(rows),
                "Paired sample sizes and bootstrap draw counts match",
                rows.n.eq(n).all() and rows.draws.eq(4000).all(),
            )
            y = np.arange(len(PAIRS))
            ax.axvline(0, color="#657283", linewidth=1, linestyle=(0, (3, 2)))
            bars(
                ax,
                ledger,
                name,
                f"{market} {metric} intervals",
                ("pairs",),
                y,
                values[:, 1],
                values[:, 2],
                color="#748da1",
                lw=1.1,
                zorder=2,
            )
            dots(
                ax,
                ledger,
                name,
                f"{market} {metric} differences",
                ("pairs",),
                values[:, 0],
                y,
                color=COLORS["G"],
                s=19,
                edgecolors="none",
                zorder=3,
            )
            ax.set_title(LOSS_NAMES[metric], loc="left", pad=8)
            ax.set_yticks(y, labels)
            ax.set_ylim(len(PAIRS) - 0.5, -0.5)
            if j == 0:
                ax.set_ylabel(f"{market}  ·  n = {n:,}", weight="bold", labelpad=13)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            grid(ax)
    fig.text(
        0.5,
        0.963,
        "Mean loss difference (left model minus right model) and 95% moving-block interval",
        ha="center",
        color=MUTED,
    )
    export(fig, name, ledger)


def cdf_deviation(pit):
    u = np.sort(np.asarray(pit))
    n = len(u)
    x = np.r_[0.0, np.repeat(u, 2), 1.0]
    y = np.r_[
        0.0, np.column_stack((np.arange(n), np.arange(1, n + 1))).ravel() / n, 1.0
    ]
    return x, y - x


def mixture(ledger, figure, market, model, x):
    path = daily(market, "validation").query("model == @model")
    parameters = csv("parameters").query(
        "market == @market and model == @model and window == 'primary'"
    )
    p = parameters.set_index("parameter").estimate
    mu = p.loc[["low_mean", "high_mean"]].to_numpy()
    v = path[["state_low_variance", "state_high_variance"]].to_numpy()
    w = path.predicted_high.to_numpy()
    weight = np.c_[1 - w, w]
    mean = weight @ mu
    sd = np.sqrt(np.sum(weight * (v + mu**2), axis=1) - mean**2)
    centers = (mu - mean[:, None]) / sd[:, None]
    scale = np.sqrt(v) / sd[:, None]
    if model.endswith("-T"):
        nu = 2 + np.exp(p["log_df_minus_2"])
        dist = t(nu, loc=centers, scale=scale * np.sqrt((nu - 2) / nu))
    else:
        dist = norm(loc=centers, scale=scale)
    actual_z = (path.observed_return_pct.to_numpy() - mean) / sd
    pit = np.sum(weight * dist.cdf(actual_z[:, None]), axis=1)
    lpdf = np.log(np.sum(weight * dist.pdf(actual_z[:, None]), axis=1) / sd)
    ledger.numeric(
        figure,
        f"{market} {model} reconstructed mixture",
        ("paths", "parameters"),
        np.c_[pit, lpdf],
        path[["pit", "log_predictive_density"]],
        "All standardized date-level mixture distributions reproduce archived PIT and log density",
        1e-8,
    )
    return np.sum(weight * dist.pdf(x[:, None, None]), axis=2).mean(axis=1)


def distribution(ledger):
    name = "04_conditional_distributions_and_pit"
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 7.2))
    fig.subplots_adjust(
        left=0.10, right=0.98, bottom=0.08, top=0.86, wspace=0.34, hspace=0.47
    )
    x_density = np.linspace(-6, 6, 481)
    tail_labels = ["Lower 1%", "Upper 1%", "Lower 5%", "Upper 5%"]
    keys = [
        (tail, threshold) for threshold in (0.01, 0.05) for tail in ("lower", "upper")
    ]
    for i, market in enumerate(MARKETS):
        ax_d, ax_p, ax_t = axes[i]
        ax_d.set_ylabel(f"{market}\nPredictive density", weight="bold")
        ax_d.set_yscale("log")
        ax_d.set_xlim(-6, 6)
        ax_d.set_xlabel("Standardized return")
        ax_p.set_xlabel("PIT threshold")
        ax_p.set_ylabel("Empirical CDF − uniform")
        ax_p.axhline(0, color=MUTED, lw=0.65)
        ax_p.set_xlim(0, 1)
        ax_p.set_ylim(-0.06, 0.06)
        tail_y = np.arange(4)
        ax_t.set_yticks(tail_y, tail_labels)
        ax_t.set_ylim(3.5, -0.5)
        ax_t.set_xlim(0, 0.073)
        ax_t.set_xlabel("Exceedance rate")
        ax_t.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        for f in FAMILY:
            model = f"MG5-{f}"
            family_name = "Gaussian" if f == "G" else "Student-t"
            style = dict(color=COLORS[f], lw=1.35, ls="-" if f == "G" else "--")
            density = mixture(ledger, name, market, model, x_density)
            line(
                ax_d,
                ledger,
                name,
                f"{market} {model} density",
                ("paths", "parameters"),
                x_density,
                density,
                **style,
            )
            existing = csv("stage15_paths").query(
                "benchmark == @market and spec == 'M5' and family == @family_name and period == 'validation' and fit_window.str.startswith('archive')"
            )
            old = csv("stage15_diagnostics").query(
                "benchmark == @market and spec == 'M5' and family == @family_name and period == 'validation' and fit_window.str.startswith('archive')"
            )
            current = daily(market, "validation").query("model == @model")
            diag = csv("scores").query(
                "market == @market and model == @model and window == 'primary' and period == 'validation'"
            )
            ledger.numeric(
                name,
                f"{market} {model} PIT dates",
                ("paths", "stage15_paths"),
                current.date,
                existing.date,
                "Same validation dates for Stage 15 and Stage 16 PIT",
            )
            for p, summary, src, a in (
                (existing, old, ("stage15_paths", "stage15_diagnostics"), 0.40),
                (current, diag, ("paths", "scores"), 1.0),
            ):
                xx, yy = cdf_deviation(p.pit)
                ledger.numeric(
                    name,
                    f"{market} {family_name} PIT distance {src[0]}",
                    src,
                    [max(abs(yy))],
                    summary.pit_ks_stat,
                    "Empirical PIT deviation reproduces archived KS distance",
                )
                line(
                    ax_p,
                    ledger,
                    name,
                    f"{market} {family_name} PIT {src[0]}",
                    src,
                    xx,
                    yy,
                    **style,
                    alpha=a,
                )
            tails = (
                csv("tails")
                .query(
                    "market == @market and model == @model and window == 'primary' and period == 'validation'"
                )
                .set_index(["tail", "alpha_each"])
            )
            rows = tails.loc[keys]
            n = len(current)
            if f == "G":
                ledger.numeric(
                    name,
                    f"{market} nominal tail thresholds",
                    ("tails",),
                    rows.nominal,
                    [0.01, 0.01, 0.05, 0.05],
                    "Per-tail nominal thresholds",
                )
                dots(
                    ax_t,
                    ledger,
                    name,
                    f"{market} nominal tail rates",
                    ("tails",),
                    rows.nominal,
                    tail_y,
                    marker="|",
                    s=160,
                    linewidths=1.1,
                    color="#6b7480",
                    zorder=2,
                )
            count = [
                (
                    (current.pit < alpha)
                    if tail == "lower"
                    else (current.pit > 1 - alpha)
                ).sum()
                for tail, alpha in keys
            ]
            ledger.numeric(
                name,
                f"{market} {model} tail calibration",
                ("paths", "tails"),
                np.c_[rows["count"], rows.rate],
                np.c_[count, np.asarray(count) / n],
                "Per-tail counts and rates vs archived predictive PIT",
            )
            offset = -0.11 if f == "G" else 0.11
            dots(
                ax_t,
                ledger,
                name,
                f"{market} {model} exceedance rates",
                ("tails",),
                rows.rate,
                tail_y + offset,
                color=COLORS[f],
                marker="o" if f == "G" else "s",
                s=29,
                zorder=3,
            )
        for ax, title in zip(
            axes[i],
            (
                "Average predictive density",
                "PIT calibration",
                "Predictive tail calibration",
            ),
        ):
            ax.set_title(title, loc="left", pad=8)
            grid(ax, "y" if ax is ax_d else "x")
    legend(
        fig,
        regime_handles()
        + [
            Line2D([], [], color=MUTED, label="Stage 16 MG5"),
            Line2D([], [], color=MUTED, alpha=0.4, label="Stage 15 M5 (PIT only)"),
            Line2D(
                [],
                [],
                linestyle="none",
                marker="|",
                markersize=9,
                color=MUTED,
                label="Nominal tail rate",
            ),
        ],
        5,
        0.97,
    )
    export(fig, name, ledger)


def crisis(ledger):
    name = "05_crisis_forecast_sensitivity"
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.8))
    fig.subplots_adjust(
        left=0.082, right=0.98, bottom=0.12, top=0.83, wspace=0.33, hspace=0.32
    )
    legend_handles = []
    for i, market in enumerate(MARKETS):
        current = csv("crisis").query(
            "benchmark == @market and panel == 'through2019' and date_scope == 'within_market'"
        )
        secondary = csv("stage15_crisis").query(
            "benchmark == @market and panel == 'original' and date_scope == 'within_market'"
        )
        sizes = []
        path = daily(market, "test")
        for scenario, limits in SCENARIOS.items():
            raw = path if limits is None else path.loc[~path.date.between(*limits)]
            groups = raw.groupby("model")
            reduced = current.query("scenario == @scenario").set_index("model")
            sizes.append(groups.date.nunique().iloc[0])
            sizes_csv = reduced.n
            ledger.numeric(
                name,
                f"{market} {scenario} sample sizes",
                ("crisis", "paths", "benchmarks"),
                sizes_csv,
                groups.size().reindex(sizes_csv.index),
                "Daily dates retained by archived scoring exclusion",
            )
            for metric, column in LOSSES.items():
                ledger.numeric(
                    name,
                    f"{market} {scenario} {metric} means",
                    ("crisis", "paths", "benchmarks"),
                    reduced[metric],
                    groups[column].mean().reindex(reduced.index),
                    "Score-only masks verified against daily forecast CSVs",
                    2e-8,
                )
            legacy = secondary.query("scenario == @scenario").set_index("model")
            reused = legacy.index.intersection(reduced.index)
            ledger.numeric(
                name,
                f"{market} {scenario} reused original scores",
                ("crisis", "stage15_crisis"),
                reduced.loc[reused, list(LOSSES)],
                legacy.loc[reused, list(LOSSES)],
                "Overlapping original comparator scores agree at Stage 15 CSV precision",
                1e-7,
            )
        for j, metric in enumerate(LOSSES):
            ax = axes[i, j]
            for model, (color, marker, pattern) in zip(CRISIS_MODELS, CRISIS_STYLE):
                row = (
                    current.query("model == @model")
                    .set_index("scenario")
                    .loc[list(SCENARIOS)]
                )
                artist = line(
                    ax,
                    ledger,
                    name,
                    f"{market} {model} {metric}",
                    ("crisis",),
                    np.arange(4),
                    row[metric],
                    color=color,
                    marker=marker,
                    ms=4.1,
                    lw=1.04,
                    ls=pattern,
                    label=model,
                )
                if i == j == 0:
                    legend_handles.append(artist)
            ax.set_title(LOSS_NAMES[metric], loc="left", pad=8)
            ax.set_xticks(
                range(4),
                [
                    f"{label}\n{n:,}"
                    for label, n in zip(
                        ("Full", "No Apr.", "No Mar.–May", "No 2020"), sizes
                    )
                ],
            )
            ax.tick_params(axis="x", labelsize=7.1)
            if j == 0:
                ax.set_ylabel(market, weight="bold")
            if metric == "mse":
                ax.set_yscale("log")
            else:
                ax.yaxis.set_major_locator(MaxNLocator(5))
            grid(ax, "y")
    legend(fig, legend_handles, 4, 0.981)
    fig.text(
        0.5,
        0.022,
        "Scoring exclusions and retained forecast counts",
        ha="center",
        color=MUTED,
    )
    export(fig, name, ledger)


def effects(ledger):
    name = "06_transition_effects_and_bootstrap_ranges"
    fig, axes = plt.subplots(2, 2, figsize=(10.7, 5.65), sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.21, right=0.98, bottom=0.13, top=0.86, wspace=0.13, hspace=0.34
    )
    directions = ("entry", "persistence", "exit")
    entries = csv("effects")
    draws = csv("draws")
    points = csv("points")
    for i, market in enumerate(MARKETS):
        for j, predictor in enumerate(("gpr", "vix")):
            ax = axes[i, j]
            ax.set_title(f"{market}  ·  {predictor.upper()}", loc="left", pad=7)
            ax.axvline(0, color="#667383", lw=0.9, ls=(0, (3, 2)))
            for f in FAMILY:
                rows = (
                    entries.query(
                        "market == @market and predictor == @predictor and family == @f"
                    )
                    .set_index("direction")
                    .loc[list(directions)]
                )
                retained = draws.loc[
                    draws.market.eq(market)
                    & draws.family.eq(f)
                    & draws.used_for_main
                    & draws.valid
                ]
                values = retained[[f"{predictor}_{d}" for d in directions]]
                limits = rows[
                    ["conditional_percentile95_low", "conditional_percentile95_high"]
                ].to_numpy()
                ledger.numeric(
                    name,
                    f"{market} {predictor} {f} percentiles",
                    ("effects", "draws"),
                    limits,
                    values.quantile([0.025, 0.975]).to_numpy().T,
                    "2.5th and 97.5th percentiles of retained fitted-MG5 draws",
                )
                ledger.record(
                    name,
                    f"{market} {predictor} {f} retained draws",
                    ("effects", "draws"),
                    len(values),
                    "199 valid draws and a completed bootstrap",
                    len(values) == 199
                    and rows.used.eq(len(values)).all()
                    and rows.status.eq("complete_conditional").all(),
                )
                ref = points.query(
                    "market == @market and predictor == @predictor and family == @f and spec == 'MG5' and window == 'primary' and reference == 'own_training'"
                )
                ledger.numeric(
                    name,
                    f"{market} {predictor} {f} estimates",
                    ("effects", "points"),
                    rows.point_pp,
                    ref.set_index("direction").loc[list(directions)].contrast_pp,
                    "Reported points vs fitted transition contrasts",
                )
                y = np.arange(3) + (-0.12 if f == "G" else 0.12)
                bars(
                    ax,
                    ledger,
                    name,
                    f"{market} {predictor} {f} ranges",
                    ("effects",),
                    y,
                    limits[:, 0],
                    limits[:, 1],
                    color=COLORS[f],
                    lw=1.5,
                )
                dots(
                    ax,
                    ledger,
                    name,
                    f"{market} {predictor} {f} points",
                    ("effects",),
                    rows.point_pp,
                    y,
                    color=COLORS[f],
                    marker="o" if f == "G" else "s",
                    s=35,
                    edgecolors="white",
                    linewidths=0.5,
                    zorder=3,
                )
            ax.set_yticks(range(3), ("Low → high", "High → high", "High → low"))
            ax.set_ylim(2.5, -0.5)
            ax.set_xlim(-101, 101)
            ax.set_xticks([-100, -50, 0, 50, 100])
            grid(ax)
    handles = [
        Line2D([], [], color=COLORS[f], marker=m, label=label, lw=1.3)
        for f, m, label in (("G", "o", "Gaussian"), ("T", "s", "Student-t"))
    ]
    legend(fig, handles, 2, 0.975)
    fig.text(
        0.59, 0.025, "Change in transition probability (percentage points)", ha="center"
    )
    export(fig, name, ledger)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    configure()
    ledger = Ledger()
    try:
        for build in (volatility, validation, paired, distribution, crisis, effects):
            build(ledger)
            print(f"Rendered {build.__name__}", flush=True)
    finally:
        pd.DataFrame(ledger.rows).to_csv(
            OUT / "verification.csv", index=False, float_format="%.13g"
        )
    print(
        f"{len(ledger.rows)} checks passed. Python {platform.python_version()}, Matplotlib {matplotlib.__version__}, "
        f"NumPy {np.__version__}, pandas {pd.__version__}, SciPy {scipy.__version__}.",
        flush=True,
    )


if __name__ == "__main__":
    main()
