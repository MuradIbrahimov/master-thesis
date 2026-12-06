"""Replay the bounded effect simulations with the full MS-GARCH optimizer."""

import argparse
import concurrent.futures
import hashlib
from pathlib import Path

from inference import EFFECT_CAP, METHOD, PILOT, context, prefix, seed_for
from fit import fit_point
from prepare import LOCAL, OILS, save

import numpy as np
import pandas as pd
from scipy.special import expit


def stamp(key):
    return hashlib.sha256(context(key)[-1].encode() + Path(__file__).read_bytes()).hexdigest()


def effect_draw(task):
    key, index = task
    layout, _, _, x, _, cuts, theta, _, _, scene, _ = context(key)
    seed = seed_for(key, index)
    y = layout.simulate(x, theta, cuts, seed + [11])
    fit = fit_point(layout, y, x, cuts, seed + [12], (("observed_extension", theta),), 2)
    best = fit["best"]
    row = dict(market=key[0], kind=key[1], draw=index, fingerprint=stamp(key), valid=False,
               seed="-".join(map(str, seed)), reason="no valid refit", n_starts=len(fit["attempts"]),
               best_boundary=best["boundary"] if best else "",
               optimizer=" | ".join(r["status"] for r in fit["attempts"]))
    if best is None:
        return row
    coefficient = np.asarray(best["theta"])
    _, _, raw = layout.likelihood(y, x, coefficient, cuts, True)
    hard = raw[:, 1] >= 0.5
    log_variance = layout.expanded(coefficient)[[2 * layout.k + 1, 2 * layout.k + 5]]
    changes = np.count_nonzero(hard[1:] != hard[:-1])
    changes -= np.count_nonzero(hard[cuts[1:-1]] != hard[cuts[1:-1]-1])
    if min(hard.sum(), (~hard).sum()) < 0.02 * len(hard) or np.diff(log_variance)[0] < np.log(1.1) or changes < 8:
        return {**row, "reason": "refitted states weak"}
    entry, persistence = 100 * np.diff(expit(scene @ coefficient[: 2 * layout.k].reshape(2, layout.k).T), axis=0)[0]
    return {**row, "valid": True, "entry": entry, "persistence": persistence, "reason": ""}


def main(workers):
    keys = [(oil, "MG", "effect") for oil in OILS]
    jobs = []
    records = {}
    for key in keys:
        path = LOCAL / f"full_effect_draws_{key[0]}.csv"
        previous = pd.read_csv(path, keep_default_na=False) if path.exists() else None
        if previous is not None and previous.fingerprint.eq(stamp(key)).all():
            records[key] = previous.to_dict("records")
        else:
            records[key] = []
            jobs.extend((key, index) for index in range(EFFECT_CAP))
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(effect_draw, jobs, chunksize=1):
            records[row["market"], "MG", "effect"].append(row)
    summary, ledgers = [], []
    for key, ledger in records.items():
        save(pd.DataFrame(ledger), f"full_effect_draws_{key[0]}", True)
        used, valid = prefix(ledger, PILOT)
        for contrast in ("entry", "persistence"):
            low, high = np.quantile([float(r[contrast]) for r in valid], [0.025, 0.975]) if len(valid) >= PILOT else (np.nan, np.nan)
            summary.append(dict(market=key[0], kind=key[1], contrast=contrast, ci_low=low, ci_high=high,
                                attempts=len(used), failed=len(used)-len(valid), valid=len(valid),
                                total_attempted=len(ledger), cap=EFFECT_CAP, assumption=METHOD))
        ledgers.extend({**row, "included": i < len(used)} for i, row in enumerate(ledger))
    save(pd.DataFrame(summary), "effect_recovery")
    save(pd.DataFrame(ledgers), "effect_recovery_draws")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=14)
    main(parser.parse_args().workers)
