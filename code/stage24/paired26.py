"""Extend Stage 14C with the original 2,000 Stage 14B paths and resumable fits."""

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

SCENARIOS = ("A", "B", "B8", "D", "E")
ORACLE_DF = {"B": 5.0, "B8": 8.0}
BOOTSTRAP_DRAWS = 5000


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(repo):
    global sim, model, base, columns, design, start, true_d, gaussian, repo_root
    repo_root = repo
    sys.path[:0] = [str(repo / "code/stage14c"), str(repo / "code/stage14")]
    import simulate as sim
    import student_t_markov as model

    base = sim.basis()
    _, columns, fits, _, _, _, _ = base
    design = model.design(columns["gpr"][0], columns["vix"][0], "M5")
    start = model.from_statsmodels(fits["M5"], "M5")
    true_d = sim.transition_contrast(fits["M5"]["result"], columns)[0]
    with (repo / "results/14_simulation/outer_replications_400.csv").open(newline="", encoding="utf-8") as file:
        gaussian = {(row["dgp"], int(row["replication"])): row for row in csv.DictReader(file)}
    assert set(gaussian) == {(dgp, rep) for dgp in SCENARIOS for rep in range(400)}


def number(value):
    if value is None or value == "":
        return None
    parsed = float(value)
    return parsed if math.isfinite(parsed) else None


def archived_json(archive, member):
    with zipfile.ZipFile(repo_root / "archives" / archive) as source:
        return json.loads(source.read(member))


def gaussian_result(dgp, rep, row, returns, states):
    fit = None
    boundary = None
    converged = number(row["ll_m5"]) is not None
    if rep >= 30:
        checkpoint = (repo_root.parent / "master_thesis_stage24_reproduction"
                      / "extension/results/14_simulation/checkpoints_400" / f"{dgp}_{rep:04d}.json")
        if checkpoint.is_file():
            saved = json.loads(checkpoint.read_bytes())
            replayed_ll, archived_ll = number(saved["row"]["ll_m5"]), number(row["ll_m5"])
            if replayed_ll is None or archived_ll is None:
                assert replayed_ll is archived_ll
            else:
                np.testing.assert_allclose(replayed_ll, archived_ll, atol=1e-5, rtol=0)
            fit = saved["parameters"].get("M5")
    accuracy = None
    df = None
    if fit is not None:
        theta = model.from_statsmodels(
            {"params": fit["values"], "model": SimpleNamespace(param_names=fit["names"])}, "M5"
        )
        observed = model.contrast(theta, design, "M5")
        np.testing.assert_allclose(observed, float(row["estimate_pp"]), atol=1e-8)
        _, _, filtered, _ = model.likelihood(returns, design, theta, gaussian=True, keep=True)
        accuracy = float(np.mean((filtered >= 0.5) == states))
        path_p = model.expit(design @ theta[:6].reshape(2, 3).T)
        boundary = bool(np.min(np.minimum(path_p, 1 - path_p)) < 0.001)
    result = dict(estimator="Gaussian", converged=converged,
                estimate_pp=number(row["estimate_pp"]), low_pp=number(row["ci95_low"]),
                high_pp=number(row["ci95_high"]), df=df, state_accuracy=accuracy,
                transition_boundary=boundary, parameter_bound=None,
                archived_pair_boundary=row["boundary_full_path"] == "True",
                interval_origin="archived Gaussian delta method", origin="Stage 14/14B archive",
                lr_pair_valid=row["valid"] == "True")
    if dgp == "B8" and rep < 30 and result["low_pp"] is None:
        from intervals import one as reproduce_interval

        interval = reproduce_interval((dgp, rep))
        if interval["valid"] and abs(interval["estimate_pp"] - result["estimate_pp"]) <= 1e-5:
            result.update(low_pp=interval["ci95_low"], high_pp=interval["ci95_high"],
                          interval_origin="Recovered Stage 09 delta interval at matched pilot estimate")
        else:
            result["interval_origin"] = interval.get("error", "Recovered fit did not match archived contrast")
    return result


def student_result(label, item, returns, states, fixed_df=None, *, archived=False):
    row = dict(estimator=label, converged=bool(item["valid"]), estimate_pp=None,
               low_pp=None, high_pp=None, df=None, transition_boundary=None, parameter_bound=None,
               state_accuracy=None, interval_origin="Stage 14C delta method",
               origin="archived Stage 14C" if archived else "fresh",
               starts=item["attempts"])
    if not item["valid"]:
        return row
    theta = np.asarray(item["theta"])
    point = model.contrast(theta, design, "M5")
    limits = np.asarray(model.bounds(3, fixed_df is None))
    near = bool(np.any(np.isclose(theta[:, None], limits, atol=1e-5, rtol=0)))
    if archived:
        np.testing.assert_allclose(point, point if item["effect_pp"] is None else item["effect_pp"], atol=1e-8)
        low, high = item["ci95_low"], item["ci95_high"]
        replayed, _, filtered, _ = model.likelihood(returns, design, theta, nu_fixed=fixed_df, keep=True)
        np.testing.assert_allclose(replayed, item["llf"], atol=1e-8, rtol=1e-10)
    else:
        interval = model.delta(theta, item["covariance"], design, "M5", "gpr_entry") if item["covariance_valid"] else {}
        low, high = interval.get("low_pp"), interval.get("high_pp")
        filtered = item["filtered_high"]
    row.update(estimate_pp=point, low_pp=number(low), high_pp=number(high), df=item["nu"],
               transition_boundary=item["min_transition_probability"] < 0.001, parameter_bound=near,
               state_accuracy=float(np.mean((filtered >= 0.5) == states)))
    return row


def fit_task(key):
    dgp, rep = key
    _, _, fits, _, p4, p5, garch = base
    y, states, _, _, contamination = sim.generate(dgp, rep, fits, p4, p5, garch)
    original = gaussian[key]
    assert len(y) == int(original["n"]) and len(contamination) == int(original["contamination_count"])
    assert original["return_seed_stream"] == f"SeedSequence([{sim.SEED},{sim.DGP_CODES[dgp]},{rep},11,0])"
    true_pp = true_d if dgp == "D" else 0.0
    np.testing.assert_allclose(float(original["true_pp"]), true_pp, atol=1e-8)
    rows = [gaussian_result(dgp, rep, original, y, states)]
    labels = ("Student-t estimated df", "Student-t oracle")
    if dgp == "B" and rep < 100:
        old = archived_json("stage14c-simulation.zip", f"results/14c_heavy_tail/simulation_checkpoints/B_{rep:03d}.json")
        lookup = {item["estimator"]: item for item in old}
        rows.append(student_result(labels[0], lookup["t_estimated_df"], y, states, archived=True))
        rows.append(student_result(labels[1], lookup["t_fixed_true_df5"], y, states, 5.0, archived=True))
    else:
        # A fixed df=5 start across every scenario matches the Stage 14C protocol.
        # The B8 oracle uses df=8 and is independent of the estimated-df start.
        fixed_seed = sim.SEED + rep + 14000
        initial = model.fit(y, design, "M5", start, df=5.0, starts=2, seed=fixed_seed,
                            compute_covariance=dgp == "B")
        estimated = model.fit(y, design, "M5", initial["theta"] if initial["valid"] else start,
                              df="estimated", starts=2, seed=sim.SEED + rep + 15000)
        rows.append(student_result(labels[0], estimated, y, states))
        if dgp in ORACLE_DF:
            df = ORACLE_DF[dgp]
            oracle = initial if dgp == "B" else model.fit(
                y, design, "M5", start, df=df, starts=2, seed=fixed_seed
            )
            rows.append(student_result(labels[1], oracle, y, states, df))
    checksum = hashlib.sha256()
    for array in (y.astype("<f8"), design.astype("<f8"), states.astype("i1")):
        checksum.update(array.tobytes())
    return dict(dgp=dgp, replication=rep, true_pp=true_pp, n=len(y),
                return_seed_stream=original["return_seed_stream"], path_sha256=checksum.hexdigest(),
                optimizer_seeds=[sim.SEED + rep + 14000, sim.SEED + rep + 15000], fits=rows)


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return number(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def atomic(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(clean(value), allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def run(repo, work, workers):
    work.mkdir(parents=True, exist_ok=True)
    manifest = work / "design.json"
    inputs = ("code/stage14/simulate.py", "code/stage14c/student_t_markov.py",
              "archives/stage14-outer.zip", "archives/stage14c-simulation.zip",
              "results/14_simulation/outer_replications_400.csv",
              "results/14_simulation/simulation_design_400.json")
    design = dict(scope=SCENARIOS, replications_each=400, numpy=np.__version__,
                  runner=digest(Path(__file__)), inputs={name: digest(repo / name) for name in inputs})
    design["scope"] = list(SCENARIOS)
    if manifest.exists():
        if json.loads(manifest.read_bytes()) != design:
            raise RuntimeError("Checkpoint provenance differs from the requested design.")
    else:
        atomic(manifest, design)
    planned = {(dgp, rep): work / f"{dgp}_{rep:04d}.json"
               for rep in range(400) for dgp in SCENARIOS}
    pending = {key: path for key, path in planned.items() if not path.is_file()}
    print(f"{len(planned) - len(pending)}/2000 saved, {len(pending)} to process", flush=True)
    if pending:
        with ProcessPoolExecutor(workers, initializer=load, initargs=(repo,)) as pool:
            jobs = {pool.submit(fit_task, key): path for key, path in pending.items()}
            for idx, future in enumerate(as_completed(jobs), start=1):
                atomic(jobs[future], future.result())
                if idx % 10 == 0 or idx == len(pending):
                    print(f"{len(planned) - len(pending) + idx}/2000 saved", flush=True)
    summarize(work)


def estimate_stats(dgp, group, rng):
    estimates = group.dropna(subset=["estimate_pp"])
    ci = estimates.dropna(subset=["low_pp", "high_pp"])
    error = estimates.error_pp.to_numpy()
    n = len(error)
    if n:
        drawn = error[rng.integers(0, n, size=(BOOTSTRAP_DRAWS, n))]
        limits = np.quantile(np.sqrt(np.mean(drawn ** 2, axis=1)), [0.025, 0.975])
    else:
        limits = [math.nan, math.nan]
    coverage = ci.covered.mean()
    if len(ci):
        from simulation_validation import wilson
        ci_limits = wilson(int(ci.covered.sum()), len(ci))
    else:
        ci_limits = [math.nan, math.nan]
    return dict(attempted=len(group), valid_estimates=n, valid_ci=len(ci),
                unavailable_ci=n - len(ci), convergence_rate=group.converged.mean(),
                bias_pp=estimates.error_pp.mean(), absolute_bias_pp=abs(estimates.error_pp.mean()),
                mae_pp=estimates.error_pp.abs().mean(),
                rmse_pp=np.sqrt((estimates.error_pp ** 2).mean()), rmse_low=limits[0], rmse_high=limits[1],
                median_error_pp=estimates.error_pp.median(), sd_error_pp=estimates.error_pp.std(),
                bias_mcse_pp=estimates.error_pp.std() / np.sqrt(n) if n else math.nan,
                coverage=coverage, coverage_low=ci_limits[0], coverage_high=ci_limits[1],
                mean_ci_width_pp=(ci.high_pp - ci.low_pp).mean(),
                false_positive_rate=ci.reject_zero.mean() if dgp != "D" else math.nan,
                power=ci.reject_zero.mean() if dgp == "D" else math.nan,
                transition_boundary_rate=estimates.transition_boundary.mean(),
                parameter_bound_rate=estimates.parameter_bound.mean(),
                mean_state_accuracy=estimates.state_accuracy.mean(),
                state_accuracy_n=estimates.state_accuracy.count(), median_df=estimates.df.median())


def summarize(work):
    checkpoints = sorted(work.glob("*.json"))
    paths = [json.loads(p.read_bytes()) for p in checkpoints if p.name != "design.json"]
    if len(paths) != 2000:
        raise RuntimeError(f"Only {len(paths)}/2000 simulated paths have checkpoints.")
    assert {(p["dgp"], p["replication"]) for p in paths} == {(d, r) for d in SCENARIOS for r in range(400)}
    frame = pd.DataFrame([{**{k: p[k] for k in ("dgp", "replication", "path_sha256", "true_pp", "n")},
                           **{k: v for k, v in fit.items() if k != "starts"}}
                          for p in paths for fit in p["fits"]])
    assert len(frame) == 4800
    for field in ("estimate_pp", "low_pp", "high_pp", "df"):
        frame[field] = pd.to_numeric(frame[field])
    frame["error_pp"] = frame.estimate_pp - frame.true_pp
    frame["covered"] = (frame.low_pp <= frame.true_pp) & (frame.high_pp >= frame.true_pp)
    frame["reject_zero"] = (frame.low_pp > 0) | (frame.high_pp < 0)
    rng = np.random.default_rng(14112026)
    summaries = []
    pairs = []
    for (dgp, estimator), group in frame.groupby(["dgp", "estimator"]):
        summaries.append(dict(dgp=dgp, estimator=estimator, sample="estimator-specific",
                              **estimate_stats(dgp, group, rng)))
        if estimator == "Gaussian":
            continue
        base = frame.loc[(frame.dgp == dgp) & (frame.estimator == "Gaussian")]
        matched = base.merge(group, on=["replication", "path_sha256"], validate="one_to_one", suffixes=("_g", "_t"))
        projected = matched.dropna(subset=["error_pp_g", "error_pp_t"])
        intervals = matched.dropna(subset=["low_pp_g", "low_pp_t", "high_pp_g", "high_pp_t"])
        for side in (base, group):
            common = side.loc[side.replication.isin(projected.replication)].copy()
            common.loc[~common.replication.isin(intervals.replication), ["low_pp", "high_pp"]] = np.nan
            summaries.append(dict(dgp=dgp, estimator=side.estimator.iloc[0], sample=f"paired vs {estimator}",
                                  **estimate_stats(dgp, common, rng)))
        a = projected.error_pp_g.to_numpy()
        b = projected.error_pp_t.to_numpy()
        ci = intervals.covered_t.astype(int).to_numpy() - intervals.covered_g.astype(int).to_numpy()
        row = dict(dgp=dgp, estimator=estimator, paired_estimates=len(a), paired_intervals=len(ci))
        if len(a):
            ids = rng.integers(0, len(a), size=(BOOTSTRAP_DRAWS, len(a)))
            for field, difference, draws in (
                ("bias", np.mean(b - a), np.mean(b[ids] - a[ids], axis=1)),
                ("rmse", np.sqrt(np.mean(b**2)) - np.sqrt(np.mean(a**2)),
                 np.sqrt(np.mean(b[ids]**2, axis=1)) - np.sqrt(np.mean(a[ids]**2, axis=1))),
            ):
                row[field + "_difference"] = difference
                row[field + "_low"], row[field + "_high"] = np.quantile(draws, (0.025, 0.975))
        if len(ci):
            row["coverage_difference"] = np.mean(ci)
            ids = rng.integers(0, len(ci), size=(BOOTSTRAP_DRAWS, len(ci)))
            row["coverage_low"], row["coverage_high"] = np.quantile(ci[ids].mean(axis=1), (0.025, 0.975))
        pairs.append(row)
    frame.to_csv(work / "paired_path_fits.csv", index=False)
    pd.DataFrame(summaries).to_csv(work / "paired_estimator_summary.csv", index=False)
    pd.DataFrame(pairs).to_csv(work / "paired_estimator_differences.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify-archived-path", action="store_true")
    options = parser.parse_args()
    repo = options.repo.resolve()
    sys.path.insert(0, str(repo / "code/stage14c"))
    if options.verify_archived_path:
        load(repo)
        for rep in (0, 30, 99):
            result = fit_task(("B", rep))
            print(json.dumps({key: value for key, value in result.items() if key != "fits"}))
    else:
        run(repo, options.work.resolve(), options.workers)


if __name__ == "__main__":
    main()
