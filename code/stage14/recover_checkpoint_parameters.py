"""Diagnostic replay for early Stage 14B checkpoints missing parameter vectors.

This does not change a completed checkpoint or any Stage 14 pilot output.
Saved likelihood and contrast must match before recovered parameters are kept.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from extend400 import (
    OUT,
    CHECKPOINTS,
    init_worker,
    old,
    generate,
    rng_for,
    transition_contrast,
    json_safe,
)

RECOVERED = OUT / "recovered_params_400"
RECOVERED.mkdir(parents=True, exist_ok=True)


def one(task):
    dgp, rep = task
    from extend400 import _BASIS as worker_basis

    _, columns, fits, _, p4, p5, garch = worker_basis
    source = json.loads(
        (CHECKPOINTS / f"{dgp}_{rep:04d}.json").read_text(encoding="utf-8")
    )
    y, _, _, _, _ = generate(dgp, rep, fits, p4, p5, garch)
    rng = rng_for(dgp, rep, 41)
    m4 = fits["M4"]["params"]
    jitter = np.r_[
        rng.normal(0, 0.08, 4), rng.normal(0, 0.08, 2), rng.normal(0, 0.15, 2)
    ]
    r4, _ = old._refit_sim("M4", y, columns, [m4, m4 + jitter], rep, dgp)
    r5, _ = old._refit_sim(
        "M5",
        y,
        columns,
        [old._embedded_null(fits["M4"]), fits["M5"]["params"]],
        rep,
        dgp,
    )
    if r4 is None or r5 is None:
        raise RuntimeError(f"diagnostic replay fit failed {dgp}/{rep}")
    record = source["row"]
    if abs(float(r4.llf) - record["ll_m4"]) > 1e-5:
        raise ValueError(f"M4 likelihood mismatch {dgp}/{rep}")
    if abs(float(r5.llf) - record["ll_m5"]) > 1e-5:
        raise ValueError(f"M5 likelihood mismatch {dgp}/{rep}")
    effect = transition_contrast(r5, columns)[0]
    if abs(effect - record["estimate_pp"]) > 1e-5:
        raise ValueError(f"effect mismatch {dgp}/{rep}")
    params = {
        model: dict(
            names=list(result.model.param_names),
            values=np.asarray(result.params).tolist(),
        )
        for model, result in (("M4", r4), ("M5", r5))
    }
    return dict(
        dgp=dgp,
        replication=rep,
        source_checkpoint=f"{dgp}_{rep:04d}.json",
        replay_ll_m4=float(r4.llf),
        replay_ll_m5=float(r5.llf),
        replay_effect_pp=effect,
        parameters=params,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    tasks = []
    for path in sorted(CHECKPOINTS.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "parameters" in payload:
            continue
        dgp, rep = payload["row"]["dgp"], int(payload["row"]["replication"])
        if not (RECOVERED / f"{dgp}_{rep:04d}.json").exists():
            tasks.append((dgp, rep))
    print(f"diagnostic replays needed={len(tasks)}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as pool:
        for item in pool.map(one, tasks):
            path = RECOVERED / f"{item['dgp']}_{item['replication']:04d}.json"
            temp = path.with_suffix(".json.tmp")
            temp.write_text(
                json.dumps(json_safe(item), allow_nan=False) + "\n", encoding="utf-8"
            )
            os.replace(temp, path)
            print(f"recovered {item['dgp']}/{item['replication']}", flush=True)


if __name__ == "__main__":
    main()
