"""Aggregate saved Stage 11A bootstrap optimizer attempts without rerunning fits."""

from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/stage11a_ovx"


def main():
    by_rep = []
    summary = []
    for path in sorted(OUT.glob("11a_*_lr_bootstrap_fit_attempts.csv")):
        att = pd.read_csv(path)
        if att.empty:
            continue
        for (oil, pair, rep, model), g in att.groupby(
            ["oil", "pair", "replication", "model"]
        ):
            valid = g.loc[g.valid]
            by_rep.append(
                dict(
                    oil=oil,
                    pair=pair,
                    replication=rep,
                    model=model,
                    attempted_starts=len(g),
                    valid_starts=len(valid),
                    failed_starts=int((~g.valid).sum()),
                    warning_starts=int(g.warnings.fillna("").ne("").sum()),
                    error_starts=int(g.error.fillna("").ne("").sum()),
                    successful_ll_spread=float(valid.llf.max() - valid.llf.min())
                    if len(valid) > 1
                    else np.nan,
                    runtime_seconds=float(g.runtime_seconds.sum()),
                )
            )
        group = pd.DataFrame(
            [
                x
                for x in by_rep
                if x["oil"] == att.oil.iloc[0] and x["pair"] == att.pair.iloc[0]
            ]
        )
        summary.append(
            dict(
                oil=att.oil.iloc[0],
                pair=att.pair.iloc[0],
                replications=group.replication.nunique(),
                attempted_starts=len(att),
                valid_starts=int(att.valid.sum()),
                failed_starts=int((~att.valid).sum()),
                warning_starts=int(att.warnings.fillna("").ne("").sum()),
                error_starts=int(att.error.fillna("").ne("").sum()),
                maximum_successful_ll_spread=float(group.successful_ll_spread.max()),
                median_successful_ll_spread=float(group.successful_ll_spread.median()),
                summed_fit_runtime_seconds=float(att.runtime_seconds.sum()),
                optimizer_iteration_count_status="not exposed by saved statsmodels mle_retvals",
            )
        )
    pd.DataFrame(by_rep).to_csv(
        OUT / "11a_bootstrap_optimizer_by_replication.csv",
        index=False,
        float_format="%.12g",
    )
    pd.DataFrame(summary).to_csv(
        OUT / "11a_bootstrap_optimizer_summary.csv", index=False, float_format="%.12g"
    )
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
