"""Conditional LR and selected effect bootstraps for the prespecified Stage 19 comparisons."""

import argparse
import concurrent.futures
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests

from design import CASES, LOCAL, LR_CASES, MARKETS, OUT, SEED, frame_for, save_csv
from fit_models import (
    DATA_BY_MARKET,
    Layout,
    arrays,
    embed,
    fit_point,
    fit_record,
    initialize,
    read_job,
)

PILOT = 49
TARGET = 199
EFFECT_TARGET = 99
CONTEXT = {}


def load_context(key):
    if key in CONTEXT:
        return CONTEXT[key]
    market, case_name, kind = key
    case = next(c for c in CASES if c.name == case_name)
    frame = frame_for(DATA_BY_MARKET[market], case)
    train = frame.loc[frame.split.eq("training")]
    phase = "fixed" if kind == "MS" else "garch"
    job = read_job(market, case_name, "T", phase)
    required = {r["tag"]: r for r in job["models"] if r["kind"] == kind}
    r0, r1 = (fit_record(required[tag]) for tag in ("V", "VF"))
    a, b = (Layout(kind, tuple(required[tag]["terms"]), True) for tag in ("V", "VF"))
    y, x, cut, _ = arrays(train, a.terms, r0["scaling"])
    _, z, _, _ = arrays(train, b.terms, r1["scaling"])
    null, alternative = np.array(r0["best"]["theta"]), np.array(r1["best"]["theta"])
    observed = 2 * (r1["best"]["ll"] - r0["best"]["ll"])
    if observed < -0.002:
        raise ValueError(f"Unresolved observed nesting for {key}")
    digest = hashlib.sha256()
    digest.update((r0["fingerprint"] + r1["fingerprint"]).encode())
    digest.update(Path(__file__).read_bytes())
    context = dict(
        a=a,
        b=b,
        x=x,
        z=z,
        cut=cut,
        null=null,
        alternative=alternative,
        observed=max(0, observed),
        id=digest.hexdigest(),
        n=len(y),
    )
    CONTEXT[key] = context
    return context


def draw(job):
    key, _, index = job
    c = load_context(key)
    market, case, kind = key
    number = 100 * MARKETS.index(market) + 10 * LR_CASES.index(case) + (kind == "MG")
    seed = [SEED, number, 1, index]
    a, b, x, z, cut = (c[name] for name in ("a", "b", "x", "z", "cut"))
    row = dict(
        market=market,
        sample=case,
        kind=kind,
        family="T",
        draw=index,
        seed="-".join(map(str, seed)),
        fingerprint=c["id"],
        valid=False,
    )
    y = a.simulate(x, c["null"], cut, seed + [11])
    fit0 = fit_point(a, y, x, cut, seed + [12], (("working_null", c["null"]),), 2, True)
    p = fit0["best"]
    warm = [("working_alternative", c["alternative"])]
    if p:
        warm.insert(0, ("embedded_simulated_null", embed(np.asarray(p["theta"]), a, b)))
    fit1 = fit_point(b, y, z, cut, seed + [13], warm, 2, True)
    q = fit1["best"]
    row.update(
        attempts_null=len(fit0["attempts"]),
        attempts_alt=len(fit1["attempts"]),
        ll_null=p["ll"] if p else None,
        ll_alt=q["ll"] if q else None,
    )
    if p and q and q["ll"] >= p["ll"] - 0.001:
        row.update(valid=True, lr=max(0, 2 * (q["ll"] - p["ll"])), reason="")
    else:
        row["reason"] = (
            "restricted failed"
            if not p
            else ("extended failed" if not q else "nested fit fell below restricted")
        )
    return row


def accumulate(pool, key, mode, target):
    recorded = f"bootstrap_{mode}_{'_'.join(key)}"
    path = LOCAL / f"{recorded}.csv"
    context = load_context(key)
    rows = (
        pd.read_csv(path, keep_default_na=False).to_dict("records")
        if path.exists()
        else []
    )
    if any(row["fingerprint"] != context["id"] for row in rows):
        rows = []
    cap = 2 * target + 50
    while sum(row["valid"] for row in rows) < target and len(rows) < cap:
        need = target - sum(row["valid"] for row in rows)
        batch = min(48, max(8, need + 4), cap - len(rows))
        first = len(rows)
        jobs = [(key, mode, index) for index in range(first, first + batch)]
        rows.extend(pool.map(draw, jobs, chunksize=2))
        save_csv(pd.DataFrame(rows), recorded, local=True)
        if mode == "lr":
            print(
                *key,
                mode,
                f"{sum(row['valid'] for row in rows)}/{target} valid",
                flush=True,
            )
    return pd.DataFrame(rows)


def counted(rows, n):
    valid = rows["valid"].astype(bool).to_numpy()
    idx = np.flatnonzero(valid)
    end = idx[n - 1] + 1 if len(idx) >= n else len(rows)
    evaluated = rows.iloc[:end]
    return evaluated, evaluated.loc[evaluated.valid.astype(bool)]


def lr_summary(key, rows, target, stage):
    observed = load_context(key)["observed"]
    evaluated, valid = counted(rows, target)
    n = len(valid)
    exceed = np.asarray(valid.lr, dtype=float) >= observed - 1e-10
    k = int(exceed.sum())
    ci = binomtest(k, n).proportion_ci(method="wilson") if n else None
    return dict(
        market=key[0],
        sample=key[1],
        kind=key[2],
        family="T",
        stage=stage,
        target=target,
        attempted=len(evaluated),
        total_attempted=len(rows),
        beyond_target=len(rows) - len(evaluated),
        valid=n,
        failed=len(evaluated) - n,
        observed_lr=observed,
        exceedances=k,
        p_value=(1 + k) / (1 + n) if n else np.nan,
        mc_low=ci.low if ci else np.nan,
        mc_high=ci.high if ci else np.nan,
        mc_se=np.sqrt((k / n) * (1 - k / n) / n) if n else np.nan,
    )


def lr_runs(pool):
    keys = [(m, c, "MS") for m in MARKETS for c in LR_CASES]
    histories = {key: accumulate(pool, key, "lr", TARGET) for key in keys}
    estimates = [
        lr_summary(key, frames, TARGET, "primary") for key, frames in histories.items()
    ]
    ranked = sorted(estimates, key=lambda row: row["p_value"])
    targets = {key: TARGET for key in keys}
    for rank, row in enumerate(ranked):
        threshold = 0.05 / (len(keys) - rank)
        if (
            row["mc_low"] <= threshold <= row["mc_high"]
            and abs(row["p_value"] - threshold) <= 0.012
        ):
            key = (row["market"], row["sample"], row["kind"])
            histories[key] = accumulate(pool, key, "lr", 999)
            targets[key] = 999
    main = [
        lr_summary(key, rows, targets[key], "primary")
        for key, rows in histories.items()
    ]
    p = multipletests([item["p_value"] for item in main], method="holm")[1]
    for row, value in zip(main, p):
        row["holm_p"] = value
    pilots = [lr_summary(key, rows, PILOT, "pilot") for key, rows in histories.items()]
    save_csv(pd.DataFrame(pilots + main), "bootstrap_summary")
    save_csv(
        pd.concat(
            [
                rows.assign(
                    included_primary=rows.index < len(counted(rows, targets[key])[0])
                )
                for key, rows in histories.items()
            ],
            ignore_index=True,
        ),
        "bootstrap_draws",
    )


EFFECTS = {}


def effect_context(key):
    if key in EFFECTS:
        return EFFECTS[key]
    market, case_name, kind, family, tag = key
    case = next(c for c in CASES if c.name == case_name)
    phase = "fixed" if kind == "MS" else "garch"
    job = read_job(market, case_name, family, phase)
    model = next(
        row for row in job["models"] if row["kind"] == kind and row["tag"] == tag
    )
    fit = fit_record(model)
    layout = Layout(kind, tuple(model["terms"]), family == "T")
    frame = frame_for(DATA_BY_MARKET[market], case)
    train = frame.loc[frame.split.eq("training")]
    _, x, cuts, _ = arrays(train, layout.terms, fit["scaling"])
    theta = np.asarray(fit["best"]["theta"])
    version = hashlib.sha256(
        (fit["fingerprint"] + "|boundary-v2|99|2starts").encode()
    ).hexdigest()
    EFFECTS[key] = layout, x, cuts, theta, version
    return EFFECTS[key]


def boundary_draw(job):
    key, index = job
    layout, x, cuts, theta, version = effect_context(key)
    identity = int.from_bytes(
        hashlib.sha256("|".join(key).encode()).digest()[:4], "little"
    )
    seed = [SEED, identity, 394, index]
    y = layout.simulate(x, theta, cuts, seed + [11])
    fit = fit_point(
        layout, y, x, cuts, seed + [22], (("working_model", theta),), 1, True
    )
    best = fit["best"]
    row = dict(
        draw=index,
        valid=best is not None,
        fingerprint=version,
        attempts=len(fit["attempts"]),
        seed="-".join(map(str, seed)),
    )
    if best is not None:
        row["boundary"] = bool(best["boundary"])
        best_theta = np.asarray(best["theta"])
        for j, factor in enumerate(layout.terms, 1):
            values = np.tile(np.median(x, axis=0), (2, 1))
            values[:, j] = np.quantile(x[:, j], [0.1, 0.9])
            p = expit(values @ best_theta[: 2 * layout.k].reshape(2, layout.k).T)
            entry, persistence = 100 * (p[1] - p[0])
            row[f"{factor}_entry"] = entry
            row[f"{factor}_persistence"] = persistence
    return row


def effect_runs(pool):
    diagnostics = pd.read_csv(OUT / "training_model_comparison.csv")
    mask = diagnostics["sample"].isin(
        ["first_print", "revised_inventory", "production", "futures"]
    )
    mask &= diagnostics.kind.isin(["MS", "MG"]) & diagnostics.tag.isin(
        ["V", "GV", "VF", "GVF"]
    )
    mask &= ~diagnostics.covariance_usable
    rows = []
    for key in diagnostics.loc[
        mask, ["market", "sample", "kind", "family", "tag"]
    ].itertuples(index=False, name=None):
        layout, _, _, _, version = effect_context(key)
        name = f"effects_boundary_{'_'.join(key)}"
        path = LOCAL / f"{name}.csv"
        previous = (
            pd.read_csv(path, keep_default_na=False).to_dict("records")
            if path.exists()
            else []
        )
        if any(row["fingerprint"] != version for row in previous):
            previous = []
        while (
            sum(row["valid"] for row in previous) < EFFECT_TARGET
            and len(previous) < 200
        ):
            start = len(previous)
            size = min(
                100,
                max(12, EFFECT_TARGET - sum(row["valid"] for row in previous) + 4),
                200 - start,
            )
            previous.extend(
                pool.map(
                    boundary_draw,
                    [(key, index) for index in range(start, start + size)],
                    chunksize=2,
                )
            )
            save_csv(pd.DataFrame(previous), name, local=True)
        evaluated, valid = counted(pd.DataFrame(previous), EFFECT_TARGET)
        for factor in layout.terms:
            for contrast in ("entry", "persistence"):
                n = len(valid)
                low, high = (
                    np.quantile(
                        pd.to_numeric(valid[f"{factor}_{contrast}"]), [0.025, 0.975]
                    )
                    if n >= 49
                    else [np.nan, np.nan]
                )
                rows.append(
                    dict(
                        zip(("market", "sample", "kind", "family", "tag"), key),
                        factor=factor,
                        contrast=contrast,
                        attempted=len(evaluated),
                        total_attempted=len(previous),
                        n=n,
                        low=low,
                        high=high,
                        fit_boundaries=int(
                            valid.boundary.astype(str).str.lower().eq("true").sum()
                        )
                        if n
                        else 0,
                    )
                )
        print(
            *key, f"{len(valid)}/{EFFECT_TARGET} conditional effect refits", flush=True
        )
        save_csv(pd.DataFrame(rows), "bootstrap_effects")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["lr", "effect"])
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    initialize()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers, initializer=initialize
    ) as pool:
        (lr_runs if args.mode == "lr" else effect_runs)(pool)


if __name__ == "__main__":
    main()
