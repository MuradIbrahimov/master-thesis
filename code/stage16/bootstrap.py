"""Conditional MG4-null bootstrap with deterministic resumable draws by case."""

import argparse
import concurrent.futures
import math
import os
import time

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import binomtest

from estimate import (
    FAMILIES,
    MARKETS,
    OUT,
    design,
    existing,
    fit,
    gate_passed,
    sample,
    save_checkpoint,
)
from model import expand, simulate
from validate import write

BASE_SEED = 166001
TARGET = 199
CAP = 249
PILOT_N = 4
STARTS = 4
WORKERS = 8
CONTEXT = {}


def setup():
    for market in MARKETS:
        _, train, scale = sample(market, "primary")
        x4 = design(train, scale, "MG4")
        x5 = design(train, scale, "MG5")
        for family, student in FAMILIES.items():
            a, b = (
                existing(market, "primary", name, family)["best"]
                for name in ("MG4", "MG5")
            )
            if a and b and b["llf"] >= a["llf"] - 1e-6:
                CONTEXT[market, family] = (
                    x4,
                    x5,
                    np.array(a["theta"]),
                    np.array(b["theta"]),
                    student,
                    max(0.0, 2 * (b["llf"] - a["llf"])),
                )


def path_for(market, family, stage, index):
    return OUT / "bootstrap_checkpoints" / stage / f"{market}_{family}_{index:03d}.json"


def effect_vector(theta, x):
    results = {}
    for col, name in [(1, "vix"), (2, "gpr")]:
        scenarios = np.tile(np.median(x, axis=0), (2, 1))
        scenarios[:, col] = np.quantile(x[:, col], [0.1, 0.9])
        probs = expit(scenarios @ theta[:6].reshape(2, 3).T)
        entry, persistence = 100 * (probs[1] - probs[0])
        for label, value in [
            ("entry", entry),
            ("persistence", persistence),
            ("exit", -persistence),
        ]:
            results[f"{name}_{label}"] = float(value)
    return results


def record_starts(result):
    return [
        {k: v for k, v in r.items() if k not in ("initial", "theta")}
        for r in result["attempts"]
    ]


def draw(job):
    market, family, stage, index = job
    path = path_for(*job)
    if path.exists():
        return pd.read_json(path, typ="series").to_dict()
    x4, x5, null, alternative, student, _ = CONTEXT[market, family]
    case = 10 * list(MARKETS).index(market) + list(FAMILIES).index(family)
    stage_code = {"pilot": 1, "main": 2, "effects": 3}[stage]
    seed = [BASE_SEED, case, stage_code, index]
    if stage == "effects":
        start = time.perf_counter()
        y, _ = simulate(x5, alternative, student, seed + [1])
        result = fit(
            y,
            x5,
            "MG5",
            student,
            seed + [3],
            [("fitted_MG5", alternative)],
            n_starts=STARTS,
        )
        winner = result["best"]
        row = dict(
            market=market,
            family=family,
            stage=stage,
            replicate=index,
            valid=winner is not None,
            elapsed_seconds=time.perf_counter() - start,
            simulation_seed=seed + [1],
            optimizer_seed=seed + [3],
            alternative_attempts=record_starts(result),
        )
        if winner:
            theta = np.array(winner["theta"])
            ratio = np.sqrt(np.exp(theta[11] - theta[7]))
            row.update(
                **effect_vector(theta, x5),
                ll=winner["llf"],
                boundary=winner["boundary"],
                high_filtered=winner["high_filtered"],
                crossing_fraction=winner["crossing_fraction"],
                reference_sd_ratio=ratio,
            )
        save_checkpoint(path, row)
        return row
    y, _ = simulate(x4, null, student, seed + [1])
    start = time.perf_counter()
    a = fit(
        y, x4, "MG4", student, seed + [2], [("null_parameters", null)], n_starts=STARTS
    )
    initial = [("empirical_alternative", alternative)]
    if a["best"]:
        initial.insert(
            0,
            (
                "embedded_simulated_null",
                expand(np.array(a["best"]["theta"]), "MG4", "MG5"),
            ),
        )
    b = fit(y, x5, "MG5", student, seed + [3], initial, n_starts=STARTS)
    a_ll = a["best"]["llf"] if a["best"] else None
    b_ll = b["best"]["llf"] if b["best"] else None
    lr = 2 * (b_ll - a_ll) if a_ll is not None and b_ll is not None else None
    row = dict(
        market=market,
        family=family,
        stage=stage,
        replicate=index,
        valid=lr is not None and lr >= -1e-5,
        lr=max(lr, 0.0) if lr is not None and lr >= -1e-5 else lr,
        null_ll=a_ll,
        alternative_ll=b_ll,
        elapsed_seconds=time.perf_counter() - start,
        simulation_seed=seed + [1],
        null_optimizer_seed=seed + [2],
        alternative_optimizer_seed=seed + [3],
        null_attempts=record_starts(a),
        alternative_attempts=record_starts(b),
    )
    save_checkpoint(path, row)
    return row


def summarize(stage):
    import json

    rows, demarcation, starts = [], [], []
    for name in sorted((OUT / "bootstrap_checkpoints" / stage).glob("*.json")):
        row = json.loads(name.read_text(encoding="utf-8"))
        key = {k: row[k] for k in ("market", "family", "replicate")}
        for model, name in [("MG4", "null_attempts"), ("MG5", "alternative_attempts")]:
            starts.extend(dict(**key, spec=model, **a) for a in row.pop(name, []))
        rows.append(row)
    if not rows:
        return
    frame = pd.DataFrame(rows).sort_values(["market", "family", "replicate"])
    frame["used_for_main"] = False
    for case, part in frame.groupby(["market", "family"]):
        observed = CONTEXT[case][-1]
        valid = part.loc[part.valid].iloc[:TARGET]
        if stage == "effects":
            _, x5, _, theta, _, _ = CONTEXT[case]
            if len(valid) >= TARGET:
                frame.loc[valid.index, "used_for_main"] = True
            for label, point in effect_vector(theta, x5).items():
                low = high = bound_share = ambiguous_share = np.nan
                if len(valid) >= TARGET:
                    low, high = valid[label].quantile([0.025, 0.975])
                    bound_share = valid.boundary.fillna("").ne("").mean()
                    ambiguous_share = (
                        (valid.reference_sd_ratio < 1.15)
                        | (valid.high_filtered < 0.05)
                        | (valid.high_filtered > 0.95)
                    ).mean()
                variable, direction = label.split("_")
                demarcation.append(
                    dict(
                        market=case[0],
                        family=case[1],
                        predictor=variable,
                        direction=direction,
                        point_pp=point,
                        conditional_percentile95_low=low,
                        conditional_percentile95_high=high,
                        attempted=len(part),
                        valid=sum(part.valid),
                        used=len(valid) if len(valid) >= TARGET else 0,
                        fitted_bound_share=bound_share,
                        ambiguous_label_share=ambiguous_share,
                        status="complete_conditional"
                        if len(valid) >= TARGET
                        else "incomplete_no_interval",
                    )
                )
            continue
        summary = dict(
            market=case[0],
            family=case[1],
            attempted=len(part),
            valid=sum(part.valid),
            failures=(~part.valid).sum(),
            median_seconds=part.elapsed_seconds.median(),
            max_seconds=part.elapsed_seconds.max(),
            observed_lr=observed,
        )
        if stage == "main" and len(valid) >= TARGET:
            frame.loc[valid.index, "used_for_main"] = True
            exceed = (valid.lr >= observed).sum()
            rate = (1 + exceed) / (1 + len(valid))
            interval = binomtest(int(exceed), len(valid)).proportion_ci(method="wilson")
            summary.update(
                status="complete_conditional",
                n_used=len(valid),
                exceedances=exceed,
                add_one_p=rate,
                empirical_mcse=math.sqrt(rate * (1 - rate) / len(valid)),
                simulation95_low=interval.low,
                simulation95_high=interval.high,
            )
        else:
            summary.update(
                status="pilot_timing_only"
                if stage == "pilot"
                else "incomplete_no_pvalue",
                n_used=0,
                exceedances=None,
                add_one_p=None,
            )
        demarcation.append(summary)
    write(f"bootstrap_{stage}_draws", frame)
    write(f"bootstrap_{stage}_summary", demarcation)
    write(f"bootstrap_{stage}_starts", starts)


def execute(stage, workers):
    gate_passed("standard")
    gate_passed("tvtp")
    setup()
    cases = list(CONTEXT)
    if not cases:
        raise RuntimeError("No observed nested pair passes fit validity")
    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, initializer=setup
    ) as pool:
        if stage == "pilot":
            list(
                pool.map(
                    draw,
                    [(m, f, stage, i) for i in range(PILOT_N) for m, f in cases],
                    chunksize=1,
                )
            )
        else:
            from json import loads

            for first in range(0, CAP, 16):
                pending = [
                    (m, f)
                    for m, f in cases
                    if sum(
                        loads(p.read_text(encoding="utf-8"))["valid"]
                        for p in (OUT / "bootstrap_checkpoints" / stage).glob(
                            f"{m}_{f}_*.json"
                        )
                        if int(p.stem[-3:]) < first
                    )
                    < TARGET
                ]
                if not pending:
                    break
                tasks = [
                    (m, f, stage, i)
                    for i in range(first, min(first + 16, CAP))
                    for m, f in pending
                ]
                list(pool.map(draw, tasks, chunksize=1))
                summarize(stage)
                print(
                    f"Bootstrap attempted through {min(first + 16, CAP)} for {len(pending)} cases "
                    f"({time.perf_counter() - t0:.1f} seconds)",
                    flush=True,
                )
    summarize(stage)
    print(
        f"{stage} bootstrap finished in {time.perf_counter() - t0:.1f} seconds",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["pilot", "main", "effects"])
    ap.add_argument("--workers", type=int, default=min(WORKERS, os.cpu_count() or 1))
    arg = ap.parse_args()
    execute(arg.stage, arg.workers)
