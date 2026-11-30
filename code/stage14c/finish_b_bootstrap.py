"""Resume only missing B/29 inner draws and summarize 30 completed B tests."""

from __future__ import annotations

import json
import argparse
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/stage14"))
from bootstrap import one_inner  # noqa: E402
from bootstrap_extension400 import CHECKPOINTS, PARAMS, draw_path, atomic_json  # noqa: E402
from simulate import OUT  # noqa: E402

DEST = ROOT / "results/14c_heavy_tail"
TARGET = 49


def wilson(k, n):
    z = 1.959963984540054
    center = (k / n + z * z / (2 * n)) / (1 + z * z / n)
    half = (
        z / (1 + z * z / n) * math.sqrt((k / n) * (1 - k / n) / n + z * z / (4 * n * n))
    )
    return center - half, center + half


def finish(workers=13):
    params = np.asarray(
        json.loads((PARAMS / "B_29.json").read_text(encoding="utf-8"))["params_m4"],
        dtype=float,
    )
    existing = sorted(CHECKPOINTS.glob("B_29_*.json"))
    missing = [i for i in range(TARGET) if not draw_path("B", 29, i).exists()]
    print(f"B/29 saved={len(existing)} missing={missing}", flush=True)
    if missing:
        tasks = [("B", 29, i, params) for i in missing]
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            for result, task in zip(pool.map(one_inner, tasks), tasks):
                _, rep, inner, _ = task
                assert (
                    result["dgp"] == "B"
                    and result["replication"] == rep
                    and result["inner"] == inner
                )
                target = draw_path("B", rep, inner)
                if target.exists():
                    raise RuntimeError(f"checkpoint appeared during resume: {target}")
                atomic_json(target, result)
                print(f"saved B/{rep}/{inner}: valid={result['valid']}", flush=True)
    # Preserve invalid draws and continue at unused IDs only if needed.
    for _ in range(5):
        saved = [
            json.loads(p.read_text(encoding="utf-8"))
            for p in CHECKPOINTS.glob("B_29_*.json")
        ]
        valid = sum(bool(x["valid"]) for x in saved)
        if valid >= TARGET:
            break
        next_id = max(int(x["inner"]) for x in saved) + 1
        extra = [("B", 29, i, params) for i in range(next_id, next_id + TARGET - valid)]
        with ProcessPoolExecutor(max_workers=min(workers, len(extra))) as pool:
            for result, task in zip(pool.map(one_inner, extra), extra):
                atomic_json(draw_path("B", 29, int(task[2])), result)
    summarize()


def summarize():
    DEST.mkdir(parents=True, exist_ok=True)
    pilot = pd.read_csv(OUT / "bootstrap_test_results.csv")
    original = pd.read_csv(OUT / "monte_carlo_replications.csv").set_index(
        ["dgp", "replication"]
    )
    rows = []
    checks = []
    for rep in range(30):
        if rep == 0:
            draws = pilot.loc[pilot.dgp.eq("B") & pilot.replication.eq(0)].copy()
        else:
            draws = pd.DataFrame(
                [
                    json.loads(p.read_text(encoding="utf-8"))
                    for p in sorted(CHECKPOINTS.glob(f"B_{rep:02d}_*.json"))
                ]
            )
        assert not draws.inner.duplicated().any(), rep
        good = draws.loc[draws.valid.eq(True)]
        assert len(good) >= TARGET, (rep, len(good))
        observed = float(original.loc[("B", rep), "lr"])
        exceed = int((good.lr >= observed).sum())
        p = (exceed + 1) / (len(good) + 1)
        rows.append(
            dict(
                dgp="B",
                replication=rep,
                outer_lr=observed,
                inner_attempted=len(draws),
                inner_valid=len(good),
                exceedances=exceed,
                bootstrap_p=p,
                reject_5pct=bool(p <= 0.05),
            )
        )
        checks.append(
            dict(
                check=f"B/{rep} complete and coherent",
                status="PASS",
                value=f"{len(good)} valid, {exceed} exceed, p={p}",
            )
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(DEST / "b_bootstrap_30_tests.csv", index=False, float_format="%.12g")
    old_a = pd.read_csv(OUT / "bootstrap_decisions.csv")
    a = old_a.loc[old_a.dgp.eq("A")]
    assert len(a) == 30 and a.inner_valid.eq(49).all()
    results = []
    for dgp, decision in (
        ("A", a.reject_bootstrap.astype(bool)),
        ("B", frame.reject_5pct),
    ):
        n = len(decision)
        k = int(decision.sum())
        lo, hi = wilson(k, n)
        results.append(
            dict(
                dgp=dgp,
                completed_outer=n,
                bootstrap_rejections=k,
                bootstrap_rate=k / n,
                wilson95_low=lo,
                wilson95_high=hi,
                inner_valid_per_test=49,
            )
        )
    pd.DataFrame(results).to_csv(
        DEST / "bootstrap_calibration.csv", index=False, float_format="%.12g"
    )
    chi = []
    full = pd.read_csv(OUT / "outer_replications_400.csv")
    for dgp in ("A", "B"):
        for scope, values in (
            ("same_30_outer", original.loc[dgp].iloc[:30]),
            ("extended_400_outer", full.loc[full.dgp.eq(dgp)]),
        ):
            n = len(values)
            k = int((values.chi2_p.astype(float) < 0.05).sum())
            lo, hi = wilson(k, n)
            chi.append(
                dict(
                    dgp=dgp,
                    scope=scope,
                    n=n,
                    chi_square_rejections=k,
                    rejection_rate=k / n,
                    wilson95_low=lo,
                    wilson95_high=hi,
                    convention="asymptotic chi-square df=2; not bootstrap inference",
                )
            )
    pd.DataFrame(chi).to_csv(
        DEST / "chi_square_comparison.csv", index=False, float_format="%.12g"
    )
    pd.DataFrame(checks).to_csv(DEST / "bootstrap_verification.csv", index=False)
    print(pd.DataFrame(results).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=13)
    finish(parser.parse_args().workers)
