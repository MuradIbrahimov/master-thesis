"""Optional Stage 14B B/C bootstrap extension; preserve original pilot ledgers.

The original B/C replication zero has 49 valid draws in the Stage 14 pilot.
This script checkpoints each additional draw separately and never edits a pilot
file. Its fixed settings are the Stage 14 49-draw M4-null bootstrap settings.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from simulate import OUT
from bootstrap import fitted_outer_null, one_inner

CHECKPOINTS = OUT / "bootstrap_extension_checkpoints"
PARAMS = OUT / "bootstrap_extension_outer_params"
DGPS = ("B", "C")
OUTER_TARGET = 30
INNER_TARGET = 49


def draw_path(dgp, rep, inner):
    return CHECKPOINTS / f"{dgp}_{rep:02d}_{inner:03d}.json"


def outer_path(dgp, rep):
    return PARAMS / f"{dgp}_{rep:02d}.json"


def atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    def safe(value):
        if isinstance(value, dict):
            return {str(k): safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [safe(v) for v in value]
        if isinstance(value, np.ndarray):
            return [safe(v) for v in value.tolist()]
        if isinstance(value, (np.bool_,)):
            return bool(value)
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (float, np.floating)):
            return float(value) if math.isfinite(value) else None
        return value

    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(safe(payload), allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def get_outer_params(dgp, rep, observed_ll):
    path = outer_path(dgp, rep)
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        assert abs(float(data["ll_m4"]) - observed_ll) < 1e-5
        return np.asarray(data["params_m4"], dtype=float)
    params, ll, attempts = fitted_outer_null(dgp, rep)
    assert abs(ll - observed_ll) < 1e-5, (dgp, rep, ll, observed_ll)
    atomic_json(
        path,
        {
            "dgp": dgp,
            "replication": rep,
            "ll_m4": ll,
            "params_m4": params.tolist(),
            "attempts": attempts,
        },
    )
    return params


def run(workers: int, dgps: tuple[str, ...] = DGPS) -> None:
    original = pd.read_csv(OUT / "monte_carlo_replications.csv")
    original_draws = pd.read_csv(OUT / "bootstrap_test_results.csv")
    assert not original.duplicated(["dgp", "replication"]).any()
    for dgp in dgps:
        prior = original_draws.loc[
            original_draws.dgp.eq(dgp) & original_draws.replication.eq(0)
        ]
        assert len(prior) == 49 and bool(prior.valid.all())
    tasks = []
    for dgp in dgps:
        for rep in range(1, OUTER_TARGET):
            record = original.loc[
                original.dgp.eq(dgp) & original.replication.eq(rep)
            ].iloc[0]
            assert bool(record.valid)
            missing = [
                inner
                for inner in range(INNER_TARGET)
                if not draw_path(dgp, rep, inner).exists()
            ]
            if not missing:
                continue
            params = get_outer_params(dgp, rep, float(record.ll_m4))
            tasks.extend((dgp, rep, inner, params) for inner in missing)
    print(f"missing inner draws={len(tasks)}", flush=True)

    def execute(batch):
        if not batch:
            return
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, (result, task) in enumerate(
                zip(pool.map(one_inner, batch), batch), start=1
            ):
                dgp, rep, inner, _ = task
                assert (
                    result["dgp"] == dgp
                    and result["replication"] == rep
                    and result["inner"] == inner
                )
                atomic_json(draw_path(dgp, rep, inner), result)
                if i % 49 == 0 or i == len(batch):
                    print(f"saved {i}/{len(batch)} new inner draws", flush=True)

    execute(tasks)
    # The target is 49 *valid* draws per outer replication. Retain invalid
    # attempts and continue at unused inner IDs with the same seed map.
    for retry_round in range(5):
        extra = []
        for dgp in dgps:
            for rep in range(1, OUTER_TARGET):
                paths = sorted(CHECKPOINTS.glob(f"{dgp}_{rep:02d}_*.json"))
                records = [
                    json.loads(path.read_text(encoding="utf-8")) for path in paths
                ]
                valid = sum(bool(record["valid"]) for record in records)
                if valid >= INNER_TARGET:
                    continue
                if len(records) < INNER_TARGET:
                    continue
                next_id = max(record["inner"] for record in records) + 1
                params = np.asarray(
                    json.loads(outer_path(dgp, rep).read_text(encoding="utf-8"))[
                        "params_m4"
                    ]
                )
                extra.extend(
                    (dgp, rep, inner, params)
                    for inner in range(next_id, next_id + INNER_TARGET - valid)
                )
        if not extra:
            break
        print(
            f"valid-draw shortfall: {len(extra)} additional seeded attempts", flush=True
        )
        execute(extra)
    summarize()


def summarize():
    outer = pd.read_csv(OUT / "monte_carlo_replications.csv")
    pilot = pd.read_csv(OUT / "bootstrap_test_results.csv")
    decisions = []
    draws = []
    for dgp in DGPS:
        for rep in range(OUTER_TARGET):
            if rep == 0:
                group = pilot.loc[pilot.dgp.eq(dgp) & pilot.replication.eq(rep)].copy()
                source = "stage14_pilot_saved"
            else:
                paths = sorted(CHECKPOINTS.glob(f"{dgp}_{rep:02d}_*.json"))
                group = pd.DataFrame(
                    [json.loads(p.read_text(encoding="utf-8")) for p in paths]
                )
                source = "stage14b_extension"
            if len(group):
                group["source"] = source
                draws.append(group)
            valid = group.loc[group.valid.eq(True)] if len(group) else group
            observed = float(
                outer.loc[outer.dgp.eq(dgp) & outer.replication.eq(rep), "lr"].iloc[0]
            )
            k = int((valid.lr >= observed).sum()) if len(valid) else 0
            completed = len(valid) >= INNER_TARGET
            p = (k + 1) / (INNER_TARGET + 1) if completed else math.nan
            decisions.append(
                dict(
                    dgp=dgp,
                    replication=rep,
                    source=source,
                    outer_lr=observed,
                    inner_attempted=len(group),
                    inner_valid=len(valid),
                    inner_invalid=len(group) - len(valid),
                    exceedances=k,
                    bootstrap_p=p,
                    reject_bootstrap=bool(p < 0.05) if completed else None,
                    completed=completed,
                )
            )
    all_draws = pd.concat(draws, ignore_index=True).sort_values(
        ["dgp", "replication", "inner"]
    )
    all_draws.to_csv(
        OUT / "bootstrap_extension_draws.csv", index=False, float_format="%.12g"
    )
    decision = pd.DataFrame(decisions)
    decision.to_csv(
        OUT / "bootstrap_extension_results.csv", index=False, float_format="%.12g"
    )
    for dgp, group in decision.groupby("dgp"):
        complete = group.loc[group.completed.eq(True)]
        reject = (
            int(complete.reject_bootstrap.astype(bool).sum()) if len(complete) else 0
        )
        print(
            f"{dgp}: {len(complete)}/{OUTER_TARGET} complete outer tests; {reject} bootstrap rejections",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--dgps", choices=["B", "C", "B,C"], default="B,C")
    args = parser.parse_args()
    run(args.workers, tuple(args.dgps.split(",")))


if __name__ == "__main__":
    main()
