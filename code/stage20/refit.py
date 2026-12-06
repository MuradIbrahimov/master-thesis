"""Revisit the MS-GARCH pilot with the empirical optimizer and curvature polish."""

import argparse
import concurrent.futures
import hashlib
from pathlib import Path

from inference import METHOD, PILOT, TARGET, context, prefix, seed_for
from fit import embed, fit_point
from prepare import LOCAL, OILS, OUT, save

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests


def recovery_stamp(key):
    return hashlib.sha256(context(key)[-1].encode() + Path(__file__).read_bytes()).hexdigest()


def recovery_draw(task):
    key, index = task
    a, b, _, x, z, cuts, null, alternative, _, _, _ = context(key)
    seed = seed_for(key, index)
    simulated = a.simulate(x, null, cuts, seed + [11])
    r0 = fit_point(a, simulated, x, cuts, seed + [12], (("observed_null", null),), 2)
    p = r0["best"]
    warm = [("observed_extended", alternative)]
    if p:
        warm.insert(0, ("embedded_simulated_null", embed(np.asarray(p["theta"]), a, b)))
    r1 = fit_point(b, simulated, z, cuts, seed + [13], warm, 2)
    q = r1["best"]
    valid = bool(p and q and q["ll"] >= p["ll"] - 0.001)
    return dict(market=key[0], kind="MG", test="total", draw=index,
                seed="-".join(map(str, seed)), fingerprint=recovery_stamp(key),
                valid=valid, lr=max(0, 2*(q["ll"]-p["ll"])) if valid else np.nan,
                ll_null=p["ll"] if p else np.nan, ll_alt=q["ll"] if q else np.nan,
                start_count_null=len(r0["attempts"]), start_count_alt=len(r1["attempts"]),
                null_status=" | ".join(attempt["status"] for attempt in r0["attempts"]),
                alt_status=" | ".join(attempt["status"] for attempt in r1["attempts"]),
                reason="" if valid else "restricted refit failed" if not p else "extended refit failed" if not q else "extended below embedded restricted fit")


def accumulate(pool, caches, targets, caps):
    while True:
        jobs = []
        for key, target in targets.items():
            rows = caches[key]
            remaining = target - sum(r["valid"] for r in rows)
            if remaining > 0 and len(rows) < caps[key]:
                n = min(16, remaining + 3, caps[key] - len(rows))
                jobs.extend((key, index) for index in range(len(rows), len(rows) + n))
        if not jobs:
            break
        touched = set()
        for row in pool.map(recovery_draw, jobs, chunksize=1):
            key = row["market"], "MG", "total"
            caches[key].append(row)
            touched.add(key)
        for key in sorted(touched):
            rows = caches[key]
            save(pd.DataFrame(rows), f"recovery_{key[0]}", True)
            print(*key, f"{sum(r['valid'] for r in rows)}/{targets[key]} recovery draws ({len(rows)} attempted)", flush=True)


def report(key, rows, target, phase):
    attempted, valid = prefix(rows, target)
    n = len(valid)
    observed = context(key)[-3]
    k = sum(float(r["lr"]) >= observed - 1e-10 for r in valid)
    ci = binomtest(k, n).proportion_ci(method="wilson") if n else None
    reliable = n >= target and n/len(attempted) >= 0.8
    return dict(market=key[0], kind="MG", test="total", stage=phase, assumption=METHOD,
                observed_lr=observed, attempted=len(attempted), failed=len(attempted)-n, valid=n,
                target=target, total_attempted=len(rows), exceedances=k,
                p_conditional=(1+k)/(1+n) if reliable else np.nan,
                mc_low=ci.low if ci and reliable else np.nan, mc_high=ci.high if ci and reliable else np.nan,
                refit="full optimizer recovery", usable=reliable)


def main(workers):
    keys = [(oil, "MG", "total") for oil in OILS]
    caches = {}
    for key in keys:
        path = LOCAL / f"recovery_{key[0]}.csv"
        old = pd.read_csv(path, keep_default_na=False) if path.exists() else None
        caches[key] = old.to_dict("records") if old is not None and old.fingerprint.eq(recovery_stamp(key)).all() else []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        accumulate(pool, caches, {k: PILOT for k in keys}, {k: 70 for k in keys})
        pilots = [report(key, caches[key], PILOT, "pilot") for key in keys]
        targets = {key: TARGET for key, row in zip(keys, pilots) if row["usable"]}
        accumulate(pool, caches, targets, {key: 260 for key in targets})
        base = pd.read_csv(OUT / "bootstrap_summary.csv")
        ms = base.loc[base.kind.eq("MS") & base.stage.eq("primary")]
        candidates = [report(key, caches[key], targets.get(key, PILOT), "primary") for key in keys]
        ranked = sorted([*ms.to_dict("records"), *candidates], key=lambda r: r["p_conditional"] if np.isfinite(r["p_conditional"]) else 1)
        for rank, row in enumerate(ranked):
            cutoff = 0.05/(4-rank)
            if row["kind"] == "MG" and row["usable"] and row["mc_low"] <= cutoff <= row["mc_high"] and abs(row["p_conditional"]-cutoff) <= 0.012:
                targets[row["market"], "MG", "total"] = 999
        accumulate(pool, caches, {k: n for k, n in targets.items() if n == 999}, {k: 1260 for k in targets})
    final = [report(key, caches[key], targets.get(key, PILOT), "primary") for key in keys]
    valid = [(key, row) for key, row in zip(keys, final) if row["usable"]]
    official = pd.concat([ms, pd.DataFrame(final)], ignore_index=True)
    official["holm_conditional_upper"] = multipletests(official.p_conditional.fillna(1), method="holm")[1]
    official.loc[official.p_conditional.isna(), "holm_conditional_upper"] = np.nan
    detail = []
    for key, rows in caches.items():
        cutoff = len(prefix(rows, targets.get(key, PILOT))[0])
        detail.extend({**row, "included_final": index < cutoff} for index, row in enumerate(rows))
    save(pd.DataFrame(pilots+final), "bootstrap_recovery")
    save(pd.DataFrame(detail), "bootstrap_recovery_draws")
    save(official.drop(columns=["holm_conditional"], errors="ignore"), "primary_conditional_tests")
    print(f"{len(valid)} MS-GARCH conditional tests recovered", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=14)
    main(parser.parse_args().workers)
