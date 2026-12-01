"""Read-only arithmetic and seed verification for the Stage 14B B/C pilot extension."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from simulate import OUT, SEED, DGP_CODES

TARGET = 49


def wilson(k, n):
    z = 1.959963984540054
    center = (k / n + z * z / (2 * n)) / (1 + z * z / n)
    half = (
        z / (1 + z * z / n) * math.sqrt((k / n) * (1 - k / n) / n + z * z / (4 * n * n))
    )
    return center - half, center + half


def verify():
    outer = pd.read_csv(OUT / "monte_carlo_replications.csv").set_index(
        ["dgp", "replication"]
    )
    old = pd.read_csv(OUT / "bootstrap_test_results.csv")
    draws = pd.read_csv(OUT / "bootstrap_extension_draws.csv")
    decisions = pd.read_csv(OUT / "bootstrap_extension_results.csv")
    checks = []
    summary = []

    def put(name, okay, observed, expected):
        checks.append(
            dict(
                check=name,
                status="PASS" if okay else "FAIL",
                observed=observed,
                expected=expected,
            )
        )

    put(
        "unique draw keys",
        not draws.duplicated(["dgp", "replication", "inner"]).any(),
        len(draws),
        len(draws.drop_duplicates(["dgp", "replication", "inner"])),
    )
    put(
        "only B/C and replications 0..29",
        set(draws.dgp) == {"B", "C"}
        and set(decisions.dgp) == {"B", "C"}
        and all(
            set(draws.loc[draws.dgp.eq(d), "replication"]) == set(range(30))
            for d in ("B", "C")
        ),
        sorted(draws.dgp.unique()),
        ["B", "C"],
    )
    expected_seed = True
    lr_identity = True
    for row in draws.itertuples():
        prefix = f"SeedSequence([{SEED},{DGP_CODES[row.dgp]},{int(row.replication)}"
        expected_seed &= (
            row.return_seed_stream == prefix + f",31,{int(row.inner)}])"
            and row.optimizer_seed_stream == prefix + f",41,{int(row.inner) + 1}])"
        )
        if bool(row.valid):
            lr_identity &= abs(row.lr - 2 * (row.ll_m5 - row.ll_m4)) < 1e-8
    put("separate deterministic random streams", expected_seed, len(draws), len(draws))
    put("inner LR identity", lr_identity, len(draws), len(draws))
    old_pilot = old.loc[old.dgp.isin(["B", "C"]) & old.replication.eq(0)].set_index(
        ["dgp", "replication", "inner"]
    )
    new_pilot = draws.loc[
        draws.dgp.isin(["B", "C"]) & draws.replication.eq(0)
    ].set_index(["dgp", "replication", "inner"])
    pilot_match = (
        len(old_pilot) == len(new_pilot) == 98
        and old_pilot.index.equals(new_pilot.index)
        and np.allclose(old_pilot.lr, new_pilot.lr, atol=1e-9)
    )
    put("original pilot draws unchanged", pilot_match, len(new_pilot), len(old_pilot))
    for dgp in ("B", "C"):
        drows = decisions.loc[decisions.dgp.eq(dgp)].sort_values("replication")
        put(
            f"{dgp} 30 outer tests",
            drows.replication.tolist() == list(range(30)),
            len(drows),
            30,
        )
        rejects = 0
        complete = 0
        for decision in drows.itertuples():
            rep = int(decision.replication)
            group = draws.loc[
                draws.dgp.eq(dgp) & draws.replication.eq(rep)
            ].sort_values("inner")
            good = group.loc[group.valid.eq(True)]
            observed = float(outer.loc[(dgp, rep), "lr"])
            k = int((good.lr >= observed).sum())
            valid = len(good)
            done = valid >= TARGET
            p = (k + 1) / (TARGET + 1) if done else math.nan
            okay = (
                len(group) == int(decision.inner_attempted)
                and valid == int(decision.inner_valid)
                and k == int(decision.exceedances)
                and abs(observed - decision.outer_lr) < 1e-8
                and bool(decision.completed) == done
                and (
                    not done
                    or (
                        abs(p - decision.bootstrap_p) < 1e-12
                        and bool(decision.reject_bootstrap) == (p < 0.05)
                    )
                )
            )
            put(f"{dgp}/{rep} bootstrap decision", okay, valid, TARGET)
            complete += int(done)
            rejects += int(done and p < 0.05)
        if complete:
            lo, hi = wilson(rejects, complete)
            summary.append(
                dict(
                    dgp=dgp,
                    outer_complete=complete,
                    outer_target=30,
                    inner_valid_target=TARGET,
                    rejections=rejects,
                    rejection_frequency=rejects / complete,
                    wilson95_low=lo,
                    wilson95_high=hi,
                )
            )
    pd.DataFrame(checks).to_csv(
        OUT / "bootstrap_extension_verification.csv", index=False
    )
    pd.DataFrame(summary).to_csv(
        OUT / "bootstrap_extension_summary.csv", index=False, float_format="%.12g"
    )
    print(
        json.dumps(
            {
                "checks": pd.DataFrame(checks).status.value_counts().to_dict(),
                "summary": summary,
            },
            indent=2,
        )
    )
    return not any(check["status"] == "FAIL" for check in checks)


if __name__ == "__main__":
    raise SystemExit(0 if verify() else 1)
