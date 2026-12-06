"""Conditional fixed-path likelihood resampling and bounded effect refits."""

import argparse
import concurrent.futures
import hashlib
import json
from functools import lru_cache
from pathlib import Path

from fit import BY_CASE, PRIMARY, Layout, arrays, embed, fetch, fit_point, job_path, sample
from prepare import LOCAL, OILS, SEED, save
from summarize import covariance, diag, predict

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests

PILOT = 49
TARGET = 199
EFFECT_CAP = 80
METHOD = "conditional on observed predictors; no joint-system calibration"


@lru_cache(maxsize=None)
def context(key):
    oil, kind, test = key
    case = "external_ovx" if test == "external" else "ovx"
    tag = "VOE" if test == "external" else "VOS"
    restricted, extended = ("VO", tag)
    if test == "effect":
        restricted = extended
    rows = json.loads(job_path(oil, kind, "T").read_bytes())
    items = {r["tag"]: r for r in rows if r["sample"] == case}
    r0, r1 = (fetch(items[name]) for name in (restricted, extended))
    a, b = (Layout(kind, tuple(items[name]["terms"]), True) for name in (restricted, extended))
    frame = sample(oil, BY_CASE[case])
    train = frame.loc[frame.split.eq("training")]
    y, x, cuts, _ = arrays(train, a.terms, r0["scaling"])
    _, z, _, _ = arrays(train, b.terms, r1["scaling"])
    null, alternative = (np.array(r["best"]["theta"]) for r in (r0, r1))
    observed = 2 * (r1["best"]["ll"] - r0["best"]["ll"])
    if observed < -0.002:
        raise ValueError(f"Incremental fit is below the embedded null for {key}")
    scene = np.tile(np.median(z, axis=0), (2, 1))
    scene[:, -1] = np.quantile(z[:, -1], [0.1, 0.9])
    fingerprint = hashlib.sha256(
        (r0["fingerprint"] + r1["fingerprint"] + test).encode() + Path(__file__).read_bytes()
    ).hexdigest()
    return a, b, y, x, z, cuts, null, alternative, max(0, observed), scene, fingerprint


def training_identification(layout, train, fit):
    theta = np.asarray(fit["best"]["theta"])
    y, x, cuts, _ = arrays(train, layout.terms, fit["scaling"])
    path, _, reference, df = predict(layout, train, theta, fit["scaling"])
    state = diag(path, reference)
    weak = (
        min(state["hard_low"], state["hard_high"]) < 0.02 * len(train)
        or state["hard_switches"] < 8
        or reference[1] / reference[0] < 1.1
    )
    cov, low, condition = covariance(layout, y, x, cuts, theta, fit["best"]["boundary"])
    return (None if weak else cov), low, condition, weak, state, df


def seed_for(key, index):
    oil, kind, test = key
    return [SEED, OILS.index(oil), int(kind == "MG"), ("total", "external", "effect").index(test), index]


def draw(task):
    key, index = task
    oil, kind, test = key
    a, b, _, x, z, cuts, null, alternative, _, scene, fingerprint = context(key)
    seed = seed_for(key, index)
    simulated = a.simulate(x, null, cuts, seed + [11])
    first = fit_point(a, simulated, x, cuts, seed + [12], (("observed_null", null),), 1, True)
    p = first["best"]
    row = dict(market=oil, kind=kind, test=test, draw=index, fingerprint=fingerprint,
               seed="-".join(map(str, seed)), valid=False, start_count_null=len(first["attempts"]),
               ll_null=p["ll"] if p else np.nan, null_best_boundary=p["boundary"] if p else "",
               null_records=json.dumps([{k: v for k, v in r.items() if k != "theta"} for r in first["attempts"]]))
    if test == "effect":
        if not p:
            return {**row, "reason": "effect refit failed"}
        coeff = np.asarray(p["theta"])
        _, _, raw = a.likelihood(simulated, x, coeff, cuts, True)
        hard = raw[:, 1] >= 0.5
        ref_var = a.expanded(coeff)[[2 * a.k + 1, 2 * a.k + 5]]
        if min(hard.sum(), (~hard).sum()) < 0.02 * len(hard) or np.diff(ref_var)[0] < np.log(1.1):
            return {**row, "reason": "refitted states weak"}
        change = 100 * np.diff(expit(scene @ coeff[: 2 * a.k].reshape(2, a.k).T), axis=0)[0]
        return {**row, "valid": True, "entry": change[0], "persistence": change[1], "reason": ""}
    warm = [("observed_extended", alternative)]
    if p:
        warm.insert(0, ("embedded_simulated_null", embed(np.asarray(p["theta"]), a, b)))
    second = fit_point(b, simulated, z, cuts, seed + [13], warm, 1, True)
    q = second["best"]
    row.update(
        start_count_alt=len(second["attempts"]), ll_alt=q["ll"] if q else np.nan,
        alt_best_boundary=q["boundary"] if q else "",
        alt_records=json.dumps([{k: v for k, v in r.items() if k != "theta"} for r in second["attempts"]]),
    )
    if p and q and q["ll"] >= p["ll"] - 0.001:
        return {**row, "valid": True, "lr": max(0, 2 * (q["ll"] - p["ll"])), "reason": ""}
    return {**row, "reason": "restricted refit failed" if not p else "extended refit failed" if not q else "extended below embedded restricted fit"}


def history(key):
    path = LOCAL / f"resample_{'_'.join(key)}.csv"
    if path.exists():
        old = pd.read_csv(path, keep_default_na=False)
        if old.fingerprint.eq(context(key)[-1]).all():
            return old.to_dict("records")
    return []


def accumulate(pool, targets, caches):
    while True:
        tasks = []
        size = len(targets)
        for key, target in targets.items():
            rows = caches[key]
            remaining = target - sum(r["valid"] for r in rows)
            cap = EFFECT_CAP if key[-1] == "effect" else target * 2 + 50
            if remaining > 0 and len(rows) < cap:
                batch = min(max(8, 64 // size), remaining + 3, cap - len(rows))
                tasks.extend((key, idx) for idx in range(len(rows), len(rows) + batch))
        if not tasks:
            return
        touched = set()
        for row in pool.map(draw, tasks, chunksize=1):
            key = row["market"], row["kind"], row["test"]
            caches[key].append(row)
            touched.add(key)
        for key in sorted(touched):
            cache = caches[key]
            save(pd.DataFrame(cache), f"resample_{'_'.join(key)}", True)
            print(*key, f"{sum(r['valid'] for r in cache)}/{targets[key]} valid across {len(cache)} attempts", flush=True)


def prefix(rows, target):
    used = []
    valid = []
    for row in rows:
        used.append(row)
        if row["valid"]:
            valid.append(row)
            if len(valid) == target:
                break
    return used, valid


def lr_summary(key, rows, target, stage):
    used, valid = prefix(rows, target)
    n = len(valid)
    observed = context(key)[-3]
    k = sum(float(r["lr"]) >= observed - 1e-10 for r in valid)
    ci = binomtest(k, n).proportion_ci(method="wilson") if n else None
    return dict(market=key[0], kind=key[1], test=key[2], stage=stage, assumption=METHOD,
                observed_lr=observed, attempted=len(used), failed=len(used) - n,
                valid=n, target=target, total_attempted=len(rows), exceedances=k,
                p_conditional=(1 + k) / (1 + n) if n >= PILOT else np.nan,
                mc_low=ci.low if ci else np.nan, mc_high=ci.high if ci else np.nan)


def lr_run(pool):
    main = [(*key, "total") for key in PRIMARY]
    external = [(oil, "MS", "external") for oil in OILS]
    caches = {key: history(key) for key in (*main, *external)}
    accumulate(pool, {key: PILOT for key in caches}, caches)
    pilots = [lr_summary(key, caches[key], PILOT, "pilot") for key in caches]
    save(pd.DataFrame(pilots), "bootstrap_summary")
    targets = {key: TARGET for key in main}
    accumulate(pool, targets, caches)
    estimates = sorted(
        (lr_summary(key, caches[key], TARGET, "primary") for key in main),
        key=lambda r: r["p_conditional"],
    )
    for rank, row in enumerate(estimates):
        threshold = 0.05 / (len(main) - rank)
        if row["mc_low"] <= threshold <= row["mc_high"] and abs(row["p_conditional"] - threshold) <= 0.012:
            targets[row["market"], row["kind"], "total"] = 999
    accumulate(pool, targets, caches)
    final = [lr_summary(key, caches[key], targets[key], "primary") for key in main]
    adjusted = multipletests([r["p_conditional"] for r in final], method="holm")[1]
    for row, p in zip(final, adjusted):
        row["holm_conditional"] = p
    save(pd.DataFrame(pilots + final), "bootstrap_summary")
    details = []
    for key, rows in caches.items():
        cutoff = len(prefix(rows, targets.get(key, PILOT))[0])
        for i, row in enumerate(rows):
            details.append({**{k: v for k, v in row.items() if not k.endswith("_records")},
                            "included_final": i < cutoff})
    save(pd.DataFrame(details), "bootstrap_draws")


def effect_run(pool):
    selected = []
    for oil, kind in PRIMARY:
        cases = json.loads(job_path(oil, kind, "T").read_bytes())
        item = next(row for row in cases if row["sample"] == "ovx" and row["tag"] == "VOS")
        train = sample(oil, BY_CASE["ovx"]).query("split == 'training'")
        layout = Layout(kind, tuple(item["terms"]), True)
        if training_identification(layout, train, fetch(item))[0] is None:
            selected.append((oil, kind, "effect"))
    targets = {key: PILOT for key in selected}
    caches = {key: history(key) for key in selected}
    if targets:
        accumulate(pool, targets, caches)
    rows = []
    for key, records in caches.items():
        used, valid = prefix(records, PILOT)
        for contrast in ("entry", "persistence"):
            low, high = np.quantile([float(r[contrast]) for r in valid], [0.025, 0.975]) if len(valid) >= PILOT else (np.nan, np.nan)
            rows.append(dict(market=key[0], kind=key[1], contrast=contrast, ci_low=low,
                             ci_high=high, valid=len(valid), attempts=len(used), failed=len(used)-len(valid),
                             total_attempted=len(records), cap=EFFECT_CAP, assumption=METHOD))
    save(pd.DataFrame(rows, columns=["market", "kind", "contrast", "ci_low", "ci_high", "valid", "attempts", "failed", "total_attempted", "cap", "assumption"]), "bootstrap_effects")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("lr", "effects", "both"))
    parser.add_argument("--workers", type=int, default=14)
    args = parser.parse_args()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.phase in ("lr", "both"):
            lr_run(pool)
        if args.phase in ("effects", "both"):
            effect_run(pool)
