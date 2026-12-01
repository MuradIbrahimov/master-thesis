"""Independent numerical checks for the Stage 14C Student-t experiment."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import expit
from scipy.stats import norm, t as student_t
from statsmodels.tools.numdiff import approx_hess

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/stage14"))
from simulate import basis, generate  # noqa: E402
from oil_models import samples  # noqa: E402
from student_t_markov import design, likelihood  # noqa: E402

OUT = ROOT / "results/14c_heavy_tail"
checks = []


def record(name, okay, observed, expected, tolerance=""):
    checks.append(
        dict(
            check=name,
            status="PASS" if okay else "FAIL",
            observed=observed,
            expected=expected,
            tolerance=tolerance,
        )
    )


def theta_from(benchmark, model):
    frame = pd.read_csv(OUT / "student_t_model_parameters.csv")
    group = frame.loc[frame.benchmark.eq(benchmark) & frame.model.eq(model)]
    return group.loc[~group.parameter.eq("df"), "estimate"].to_numpy(float)


def independent_forward(y, x, theta, nu):
    """Separate SciPy-density implementation, origin-row transition logits."""
    k = x.shape[1]
    n = len(y)
    mu = theta[2 * k : 2 * k + 2]
    v0 = math.exp(theta[2 * k + 2])
    var = np.array([v0, v0 * math.exp(theta[2 * k + 3])])
    logits = np.column_stack((x @ theta[:k], x @ theta[k : 2 * k]))
    trans = expit(logits)
    emissions = np.column_stack(
        [
            norm.logpdf(y, loc=mu[j], scale=math.sqrt(var[j]))
            if not np.isfinite(nu)
            else student_t.logpdf(
                (y - mu[j]) / math.sqrt(var[j]) * math.sqrt(nu / (nu - 2)), df=nu
            )
            + 0.5 * math.log(nu / (nu - 2))
            - 0.5 * math.log(var[j])
            for j in range(2)
        ]
    )
    q = np.empty(n)
    logscore = np.empty(n)
    filtered = trans[0, 0] / (trans[0, 0] + 1 - trans[0, 1])
    for t in range(n):
        if t:
            filtered = (1 - filtered) * trans[t, 0] + filtered * trans[t, 1]
        filtered = min(1 - 1e-15, max(1e-300, filtered))
        q[t] = filtered
        a = math.log1p(-filtered) + emissions[t, 0]
        b = math.log(filtered) + emissions[t, 1]
        logscore[t] = np.logaddexp(a, b)
        filtered = math.exp(b - logscore[t])
    return q, logscore, var, mu


def analytic_gradient(theta, x, model, kind):
    k = x.shape[1]
    g = np.zeros(len(theta))
    if kind == "gpr_entry":
        g10, g90 = np.quantile(x[:, 1], [0.1, 0.9])
        v = float(np.median(x[:, -1]))
        a = expit(theta[0] + theta[1] * g10 + theta[2] * v)
        b = expit(theta[0] + theta[1] * g90 + theta[2] * v)
        g[:3] = 100 * (
            b * (1 - b) * np.array([1.0, g90, v])
            - a * (1 - a) * np.array([1.0, g10, v])
        )
        return 100 * (b - a), g
    v10, v90 = np.quantile(x[:, -1], [0.1, 0.9])
    gm = float(np.median(x[:, 1])) if model == "M5" else 0.0
    start = k
    scenario10 = np.array([1.0, gm, v10]) if model == "M5" else np.array([1.0, v10])
    scenario90 = np.array([1.0, gm, v90]) if model == "M5" else np.array([1.0, v90])
    a = expit(theta[start : start + k] @ scenario10)
    b = expit(theta[start : start + k] @ scenario90)
    g[start : start + k] = 100 * (b * (1 - b) * scenario90 - a * (1 - a) * scenario10)
    return 100 * (b - a), g


def verify():
    for nu in (5.0, 7.0, 100.0):
        scale = math.sqrt((nu - 2) / nu)
        variance = quad(
            lambda z: z * z * student_t.pdf(z / scale, nu) / scale, -np.inf, np.inf
        )[0]
        record(
            f"standardized t variance nu={nu}",
            abs(variance - 1) < 1e-8,
            variance,
            1,
            1e-8,
        )
    fits = pd.read_csv(OUT / "gaussian_vs_student_t.csv")
    paths = pd.read_csv(OUT / "validation_forecast_paths.csv", parse_dates=["date"])
    predicted = pd.read_csv(OUT / "predictive_diagnostics.csv")
    gpr = pd.read_csv(OUT / "gpr_transition_contrasts.csv")
    vix = pd.read_csv(OUT / "vix_transition_contrasts.csv")
    for benchmark in ("Brent", "WTI"):
        train, val, response, scale, ztrain, zval = samples(benchmark)
        y = np.r_[train[response].to_numpy(float), val[response].to_numpy(float)]
        for model in ("M4", "M5"):
            x = design(
                np.r_[ztrain["gpr"], zval["gpr"]],
                np.r_[ztrain["vix"], zval["vix"]],
                model,
            )
            for suffix in ("", "-t"):
                label = model + suffix
                fitted = fits.loc[
                    fits.benchmark.eq(benchmark) & fits.model.eq(label)
                ].iloc[0]
                theta = theta_from(benchmark, label)
                nu = float(fitted.df) if suffix else math.inf
                q, logs, var, mu = independent_forward(y, x, theta, nu)
                n = len(train)
                record(
                    f"{benchmark} {label} independent training LL",
                    abs(float(logs[:n].sum()) - fitted.llf) < 1e-5,
                    float(logs[:n].sum()),
                    fitted.llf,
                    1e-5,
                )
                direct_ll = likelihood(
                    y[:n],
                    x[:n],
                    theta,
                    nu_fixed=nu if suffix else None,
                    gaussian=not suffix,
                )[0]
                record(
                    f"{benchmark} {label} forward implementation",
                    abs(direct_ll - logs[:n].sum()) < 1e-5,
                    direct_ll,
                    float(logs[:n].sum()),
                    1e-5,
                )
                record(
                    f"{benchmark} {label} ordered variances",
                    bool(var[0] < var[1]),
                    var.tolist(),
                    "low < high",
                )
                transition = expit(
                    np.column_stack(
                        (
                            x @ theta[: x.shape[1]],
                            x @ theta[x.shape[1] : 2 * x.shape[1]],
                        )
                    )
                )
                record(
                    f"{benchmark} {label} transition bounds",
                    bool(
                        np.isfinite(transition).all()
                        and np.all((transition > 0) & (transition < 1))
                    ),
                    float(transition.min()),
                    "(0,1)",
                )
                if suffix:
                    record(
                        f"{benchmark} {label} df constraint",
                        bool(2 < nu <= 202),
                        nu,
                        "2 < nu <= 202",
                    )
                p = paths.loc[
                    paths.benchmark.eq(benchmark) & paths.model.eq(label)
                ].sort_values("date")
                assert len(p) == len(val)
                second = (1 - q[n:]) * (var[0] + mu[0] ** 2) + q[n:] * (
                    var[1] + mu[1] ** 2
                )
                mean = (1 - q[n:]) * mu[0] + q[n:] * mu[1]
                qlike = np.log(second) + y[n:] ** 2 / second
                overall = predicted.loc[
                    predicted.benchmark.eq(benchmark) & predicted.model.eq(label)
                ].iloc[0]
                ok = (
                    np.max(np.abs(q[n:] - p.predicted_high_probability.to_numpy(float)))
                    < 1e-8
                    and np.max(
                        np.abs(logs[n:] - p.log_predictive_density.to_numpy(float))
                    )
                    < 1e-8
                    and np.max(
                        np.abs(second - p.predicted_second_moment_pct2.to_numpy(float))
                    )
                    < 1e-8
                    and np.max(
                        np.abs(
                            second - mean**2 - p.predicted_variance_pct2.to_numpy(float)
                        )
                    )
                    < 1e-8
                    and abs(qlike.mean() - overall.qlike) < 1e-8
                    and abs(-logs[n:].mean() - overall.negative_log_score) < 1e-8
                    and np.array_equal(val.date.to_numpy(), p.date.to_numpy())
                )
                record(
                    f"{benchmark} {label} independent validation path and scores",
                    ok,
                    len(p),
                    len(val),
                    1e-8,
                )
                # A changed target return cannot change that date's predictive state probability.
                changed = y.copy()
                changed[n] += 77.0
                qchanged, *_ = independent_forward(changed, x, theta, nu)
                record(
                    f"{benchmark} {label} no target-return leakage",
                    abs(qchanged[n] - q[n]) < 1e-12,
                    qchanged[n],
                    q[n],
                    1e-12,
                )
                if suffix:
                    train_x = x[:n]
                    train_y = y[:n]
                    fun = lambda p: (
                        -independent_forward(train_y, train_x, p, 2 + math.exp(p[-1]))[
                            1
                        ].sum()
                    )
                    H = approx_hess(theta, fun, epsilon=1e-4)
                    eig = np.linalg.eigvalsh(H)
                    record(
                        f"{benchmark} {label} Hessian positive",
                        bool(np.min(eig) > 0),
                        float(np.min(eig)),
                        ">0",
                    )
                    cov = np.linalg.inv(H) if np.min(eig) > 0 else None
                    if cov is not None:
                        kinds = [("vix_persistence", vix)]
                        if model == "M5":
                            kinds.append(("gpr_entry", gpr))
                        for kind, table in kinds:
                            saved = table.loc[
                                table.benchmark.eq(benchmark) & table.model.eq(label)
                            ].iloc[0]
                            effect, gradient = analytic_gradient(
                                theta, train_x, model, kind
                            )
                            se = math.sqrt(float(gradient @ cov @ gradient))
                            record(
                                f"{benchmark} {label} {kind} analytic delta",
                                abs(effect - saved.effect_pp) < 1e-8
                                and abs(se - saved.se_pp) < 0.05
                                and abs(
                                    saved.low_pp
                                    - (saved.effect_pp - 1.96 * saved.se_pp)
                                )
                                < 1e-8
                                and abs(
                                    saved.high_pp
                                    - (saved.effect_pp + 1.96 * saved.se_pp)
                                )
                                < 1e-8,
                                f"{effect},{se}",
                                f"{saved.effect_pp},{saved.se_pp}",
                                "SE 0.05 pp",
                            )
    # Gaussian limit evaluated on the identical fixed training path.
    for benchmark in ("Brent", "WTI"):
        train, _, response, _, z, _ = samples(benchmark)
        x = design(z["gpr"], z["vix"], "M5")
        theta = theta_from(benchmark, "M5")
        gaussian = likelihood(train[response], x, theta, gaussian=True)[0]
        large = likelihood(train[response], x, theta, nu_fixed=1e7)[0]
        record(
            f"{benchmark} Student-t Gaussian limit",
            abs(large - gaussian) / len(train) < 1e-6,
            abs(large - gaussian) / len(train),
            0,
            1e-6,
        )
    # All simulated fitted contrasts, interval decisions and aggregate summaries.
    sim = pd.read_csv(OUT / "student_t_estimator_validation.csv")
    summ = pd.read_csv(OUT / "simulation_estimator_comparison.csv").set_index(
        "estimator"
    )
    _, cols, fits0, _, p4, p5, garch = basis()
    for rep in range(100):
        data = json.loads(
            (OUT / "simulation_checkpoints" / f"B_{rep:03d}.json").read_text(
                encoding="utf-8"
            )
        )
        y, *_ = generate("B", rep, fits0, p4, p5, garch)
        x = design(cols["gpr"][0], cols["vix"][0], "M5")
        for row in data:
            theta = np.array(row["theta"], dtype=float)
            effect, gradient = analytic_gradient(theta, x, "M5", "gpr_entry")
            saved = sim.loc[
                sim.replication.eq(rep) & sim.estimator.eq(row["estimator"])
            ].iloc[0]
            good = (
                abs(effect - saved.effect_pp) < 1e-8
                and abs(saved.ci95_low - (saved.effect_pp - 1.96 * saved.se_pp)) < 1e-8
                and abs(saved.ci95_high - (saved.effect_pp + 1.96 * saved.se_pp)) < 1e-8
                and bool(saved.coverage) == bool(saved.ci95_low <= 0 <= saved.ci95_high)
            )
            if rep in (0, 50, 99):
                ll = independent_forward(y, x, theta, float(row["nu"]))[1].sum()
                good &= abs(ll - row["llf"]) < 1e-5
                fun = lambda p: (
                    -independent_forward(
                        y,
                        x,
                        p,
                        float(row["nu"])
                        if row["estimator"] == "t_fixed_true_df5"
                        else 2 + math.exp(p[-1]),
                    )[1].sum()
                )
                H = approx_hess(theta, fun, epsilon=1e-4)
                eig = np.linalg.eigvalsh(H)
                if eig.min() > 0:
                    independent_se = math.sqrt(
                        float(gradient @ np.linalg.inv(H) @ gradient)
                    )
                    good &= abs(independent_se - row["se_pp"]) < 0.05
                else:
                    good = False
            record(
                f"simulation B/{rep}/{row['estimator']}",
                good,
                effect,
                saved.effect_pp,
                "1e-8 effect",
            )
    for label in ("gaussian_m5", "t_fixed_true_df5", "t_estimated_df"):
        g = sim.loc[sim.estimator.eq(label)]
        rmse = float(np.sqrt(np.mean(g.effect_pp.to_numpy(float) ** 2)))
        coverage = float(g.coverage.astype(bool).mean())
        record(
            f"{label} 100-simulation RMSE/coverage",
            len(g) == 100
            and abs(rmse - summ.loc[label, "rmse_pp"]) < 1e-8
            and abs(coverage - summ.loc[label, "coverage"]) < 1e-8,
            f"{rmse},{coverage}",
            f"{summ.loc[label, 'rmse_pp']},{summ.loc[label, 'coverage']}",
            1e-8,
        )
    # Original 30-test B bootstrap arithmetic and separate 99-draw t-null experiment.
    original = pd.read_csv(
        ROOT / "results/14_simulation/monte_carlo_replications.csv"
    ).set_index(["dgp", "replication"])
    pilot = pd.read_csv(ROOT / "results/14_simulation/bootstrap_test_results.csv")
    bsummary = pd.read_csv(OUT / "bootstrap_calibration.csv").set_index("dgp")
    for dgp in ("A", "B"):
        rejects = 0
        for rep in range(30):
            if dgp == "A" or rep == 0:
                draw = pilot.loc[pilot.dgp.eq(dgp) & pilot.replication.eq(rep)]
            else:
                checkpoint = (
                    ROOT / "results/14_simulation/bootstrap_extension_checkpoints"
                )
                draw = pd.DataFrame(
                    [
                        json.loads(p.read_text(encoding="utf-8"))
                        for p in sorted(checkpoint.glob(f"B_{rep:02d}_*.json"))
                    ]
                )
            assert len(draw) == 49 and draw.valid.astype(bool).all()
            lr = float(original.loc[(dgp, rep), "lr"])
            p = (1 + int((draw.lr >= lr).sum())) / 50
            rejects += int(p <= 0.05)
        record(
            f"{dgp} 30-test bootstrap rejections",
            rejects == int(bsummary.loc[dgp, "bootstrap_rejections"]),
            rejects,
            int(bsummary.loc[dgp, "bootstrap_rejections"]),
        )
    chi = pd.read_csv(OUT / "chi_square_comparison.csv")
    full_outer = pd.read_csv(ROOT / "results/14_simulation/outer_replications_400.csv")
    for row in chi.itertuples():
        source = (
            original.loc[row.dgp].reset_index()
            if row.scope == "same_30_outer"
            else full_outer.loc[full_outer.dgp.eq(row.dgp)]
        )
        count = int((source.chi2_p.astype(float) < 0.05).sum())
        record(
            f"{row.dgp} {row.scope} chi-square count",
            count == row.chi_square_rejections and len(source) == row.n,
            count,
            row.chi_square_rejections,
        )
    tnull = pd.read_csv(OUT / "student_t_null_bootstrap_draws.csv")
    tsummary = pd.read_csv(OUT / "student_t_null_bootstrap_summary.csv").set_index(
        "benchmark"
    )
    nested = pd.read_csv(OUT / "gpr_nested_model_comparison.csv")
    for benchmark in ("Brent", "WTI"):
        group = tnull.loc[tnull.benchmark.eq(benchmark)]
        observed = float(
            nested.loc[
                nested.benchmark.eq(benchmark) & nested.family.eq("Student-t"), "lr"
            ].iloc[0]
        )
        exceed = int((group.lr >= observed).sum())
        p = (exceed + 1) / (len(group) + 1)
        ok = (
            len(group) == 99
            and group.valid.astype(bool).all()
            and np.max(np.abs(group.lr - 2 * (group.ll_m5 - group.ll_m4))) < 3e-8
            and exceed == int(tsummary.loc[benchmark, "exceedances"])
            and abs(p - tsummary.loc[benchmark, "add_one_p"]) < 1e-12
        )
        record(
            f"{benchmark} Student-t-null bootstrap arithmetic",
            ok,
            f"{len(group)},{exceed},{p}",
            f"99,{tsummary.loc[benchmark, 'exceedances']},{tsummary.loc[benchmark, 'add_one_p']}",
        )
    frame = pd.DataFrame(checks)
    frame.to_csv(OUT / "verification_results.csv", index=False)
    print(frame.status.value_counts().to_dict())
    return not frame.status.eq("FAIL").any()


if __name__ == "__main__":
    raise SystemExit(0 if verify() else 1)
