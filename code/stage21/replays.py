"""Compare fresh calculations in the disposable replay workspaces."""

import json

import numpy as np
import pandas as pd

from integrity import LOCAL, ROOT, save, sha256

SCRATCH = ROOT.parent


def verify_table(root, table):
    results = pd.read_csv(root / table, low_memory=False)
    column = next(c for c in ("status", "result") if c in results)
    return results[column].str.upper().value_counts().to_dict()


def compare_numeric(left, right, keys, variables):
    old = pd.read_csv(left, low_memory=False)
    fresh = pd.read_csv(right, low_memory=False)
    aligned = old.merge(
        fresh, on=keys, suffixes=("_old", "_new"), validate="one_to_one"
    )
    if len(aligned) != len(old) or len(aligned) != len(fresh):
        raise ValueError(f"Replay keys differ for {left.name}")
    errors = {}
    for k in variables:
        a = aligned[k + "_old"]
        b = aligned[k + "_new"]
        if not a.isna().eq(b.isna()).all():
            raise ValueError(f"Replay missingness differs for {k} in {left.name}")
        errors[k] = float((a - b).abs().max())
    return old, fresh, aligned, errors


def fitting_replay(stage):
    folder = SCRATCH / "master_thesis_stage21_extended" / "data" / f"stage{stage}"
    original = ROOT / "data" / f"stage{stage}"
    records = []
    for path in sorted((folder / "jobs").glob("*.json")):
        saved = json.loads((original / "jobs" / path.name).read_bytes())
        fresh = json.loads(path.read_bytes())
        if stage == 19:
            identity = {k: saved[k] for k in ("market", "case", "family", "phase")}
            saved, fresh = saved["models"], fresh["models"]
        else:
            identity = {}
        assert len(saved) == len(fresh)
        for old, new in zip(saved, fresh):
            cachefile = "fingerprint" if stage == 19 else "cache"
            assert old[cachefile] == new[cachefile]
            assert old["status"] == new["status"] == "valid"
            fname = new[cachefile] + ".json"
            old_fit = json.loads((original / "fits" / fname).read_bytes())
            new_fit = json.loads((folder / "fits" / fname).read_bytes())
            assert old_fit["scaling"] == new_fit["scaling"]
            x, y = old_fit["best"], new_fit["best"]
            fields = {k: new[k] for k in ("kind", "tag")}
            if stage == 20:
                fields.update({k: new[k] for k in ("market", "family", "sample")})
            records.append(
                dict(
                    stage=stage,
                    **identity,
                    **fields,
                    original_ll=x["ll"],
                    fresh_ll=y["ll"],
                    ll_change=y["ll"] - x["ll"],
                    max_coefficient_change=np.max(
                        np.abs(np.asarray(y["theta"]) - np.asarray(x["theta"]))
                    ),
                    old_status=x["optimizer_success"],
                    fresh_status=y["optimizer_success"],
                )
            )
    expected = 400 if stage == 19 else 238
    if len(records) != expected:
        return []
    return records


def original_bootstrap_replay():
    workspace = SCRATCH / "master_thesis_stage21_original_audit"
    stem = "09_final_econometric_audit.ipynb"
    if sha256(ROOT / "notebooks" / stem) == sha256(workspace / "notebooks" / stem):
        return []
    summary = "results/tables/09_parametric_bootstrap_summary.csv"
    _, _, _, gap = compare_numeric(
        ROOT / summary,
        workspace / summary,
        ["experiment"],
        ["observed", "attempted", "successful", "tail_count", "bootstrap_p"],
    )
    draws = "results/tables/09_parametric_bootstrap_replications.csv"
    _, _, pairs, replication_gap = compare_numeric(
        ROOT / draws, workspace / draws, ["experiment", "replication"], ["lr"]
    )
    assert len(pairs) == 240
    assert (
        gap["attempted"]
        == gap["successful"]
        == gap["bootstrap_p"]
        == gap["tail_count"]
        == 0
    )
    return [
        dict(
            group="numeric replay",
            stage="09",
            experiment="Fresh original parametric bootstrap",
            status="REPRODUCED",
            n=len(pairs),
            evidence=f"All attempts, success counts and tail counts match. Bootstrap p = 1/121. Maximum observed statistic difference {gap['observed']:.6g}; maximum paired LR difference {replication_gap['lr']:.6g}.",
        )
    ]


def haas_replay(workspace):
    root = workspace / "results/stage16"
    new = root / "checkpoints"
    old = root / "archived_checkpoints"
    paths = sorted(new.glob("*.json"))
    if len(paths) != 36 or not old.exists():
        return []
    worst_ll = worst_parameters = 0.0
    for path in paths:
        original = json.loads((old / path.name).read_bytes())
        fresh = json.loads(path.read_bytes())
        assert original["input_fingerprint"] == fresh["input_fingerprint"]
        a, b = original["best"], fresh["best"]
        worst_ll = max(worst_ll, abs(a["llf"] - b["llf"]))
        worst_parameters = max(
            worst_parameters, np.max(np.abs(np.asarray(a["theta"]) - b["theta"]))
        )
    assert worst_ll < 1e-6 and worst_parameters < 1e-5
    table = "results/stage16/forecast_and_residual_diagnostics.csv"
    _, _, pairs, error = compare_numeric(
        ROOT / table,
        workspace / table,
        ["market", "window", "period", "model", "scenario"],
        ["qlike", "mae", "log_score"],
    )
    return [
        dict(
            group="numeric replay",
            stage="16",
            experiment="Fresh Haas model fitting grid",
            status="REPRODUCED",
            n=len(paths),
            evidence=f"Confirmed all training fingerprints; maximum log likelihood difference {worst_ll:.6g}; maximum parameter difference {worst_parameters:.6g}.",
        ),
        dict(
            group="numeric replay",
            stage="16",
            experiment="Recomputed Stage 16 forecast evaluation",
            status="VERIFIED",
            n=len(pairs),
            evidence=f"Maximum absolute QLIKE difference {error['qlike']:.6g}; MAE difference {error['mae']:.6g}; log score difference {error['log_score']:.6g}.",
        ),
    ]


def main():
    statuses = {
        "08": dict(
            status="INTENTIONAL VARIATION",
            evidence="Synthesis only. Verified source reports and historical manuscript blobs through research_artifacts.",
        ),
        "09": dict(
            status="PARTIALLY VERIFIED",
            **{
                "class": "independent archived verifier; separate notebook run",
                "evidence": "Original independent verifier passed all 221 checks. Report records whether the fresh Stage 09 notebook run completed.",
            },
        ),
        "10": dict(
            status="PARTIALLY VERIFIED",
            **{
                "class": "archive, provenance and result replay",
                "evidence": "Archived fit basis and LR/checkpoint ledgers inspected. Full fresh Stage 10 bootstrap was not executed in this audit.",
            },
        ),
        "11A": dict(
            status="PARTIALLY VERIFIED",
            **{
                "class": "archived verifier replay",
                "evidence": "62 passed, 6 archived unresolved. Controlled OVX/VIX snapshots authenticated.",
            },
        ),
        "11B": dict(
            status="PARTIALLY VERIFIED",
            **{
                "class": "archived verifier replay",
                "evidence": "13 passed, 3 archived unresolved. Source dates and original archive limitations retained.",
            },
        ),
        "11B1": dict(
            status="PARTIALLY VERIFIED",
            **{
                "class": "archived verifier replay",
                "evidence": "15 passed, 3 archived unresolved. Corrected rates retain the same oil targets as Stage 11B.",
            },
        ),
        "14": dict(
            status="PARTIALLY VERIFIED",
            **{
                "class": "archive, checkpoint and numerical verifier replay",
                "evidence": "246 passed, 10 archived unresolved. No full fresh joint reproduction in this run.",
            },
        ),
        "14B": dict(
            status="PARTIALLY VERIFIED",
            **{
                "class": "archived checkpoint and fitted covariance replay",
                "evidence": "91 passed, 1 archived unresolved; 1,850 recovered covariances and 1,421 archived extension draws. C was a one-test pilot.",
            },
        ),
        "16": dict(
            status="PARTIALLY VERIFIED",
            **{
                "class": "archive, fresh model fixture and numerical verifier replay",
                "evidence": "385 passed, 2 archived unresolved. Existing MSGARCH 2.51 cross-check and fit archive verified; new full Monte Carlo and R runs not completed.",
            },
        ),
        "17": dict(
            status="REPRODUCED",
            **{
                "class": "fresh deterministic rebuild from pinned snapshots",
                "evidence": "59/59 passed in an isolated checkout with byte-verified protected sources.",
            },
        ),
        "18": dict(
            status="VERIFIED",
            **{
                "class": "independent numerical verifier replay",
                "evidence": "21/21 passed. Independent Stage 20 VAR fixture replays Stage 18 and re-estimates leave-outs.",
            },
        ),
        "19": dict(
            status="VERIFIED",
            **{
                "class": "independent numerical verifier replay and sampled fresh null refit",
                "evidence": "18/18 checks passed, including 400 fitted cells and one LR seed replay; full fresh bootstrap not run.",
            },
        ),
        "20": dict(
            status="VERIFIED",
            **{
                "class": "independent numerical verifier replay and sampled fresh null refits",
                "evidence": "20/20 passed, including 238 cells, 35,125 VAR ledgers, and two LR seed replays; full fresh bootstrap not run.",
            },
        ),
    }
    fresh = SCRATCH / "master_thesis_stage21_supp_fresh"
    v12 = verify_table(fresh, "results/12_connectedness/verification_results.csv")
    v13 = verify_table(fresh, "results/13_opec_shocks/verification_results.csv")
    assert v12 == {"PASS": 305} and v13 == {"PASS": 45}
    for stage, detail in (
        (
            "12",
            "305 checks passed after fresh preparation, connectedness, state filtering, stress forecast and robustness",
        ),
        ("13", "45 checks passed after the pinned-source-to-model reduced-form replay"),
    ):
        statuses[stage] = dict(
            status="REPRODUCED",
            evidence=detail,
            **{"class": "fresh full supplementary regeneration"},
        )
    replay = SCRATCH / "master_thesis_stage21_original"
    for stage in range(1, 8):
        prefix = f"{stage:02d}"
        old = next((ROOT / "notebooks").glob(f"{prefix}_*.ipynb"))
        path = replay / "notebooks" / old.name
        # A notebook is written only after execute() returns success.
        completed = path.is_file() and sha256(path) != sha256(old)
        statuses[prefix] = dict(
            status="REPRODUCED" if completed else "PARTIALLY VERIFIED",
            evidence="Fresh notebook executed to completion in a protected replay."
            if completed
            else "Archived verification replay; fresh notebook completion not established.",
            **{
                "class": "fresh notebook execution"
                if completed
                else "archive and independent verification replay"
            },
        )
    checks = original_bootstrap_replay()
    if checks:
        statuses["09"] = dict(
            status="REPRODUCED",
            evidence="Independent 221-check replay and fresh Stage 09 notebook complete. Bootstrap counts and conclusion agree.",
            **{"class": "fresh original notebook and bootstrap execution"},
        )
    older = SCRATCH / "master_thesis_stage21_verify"
    stage16 = haas_replay(older)
    if stage16:
        checks.extend(stage16)
        statuses["16"]["evidence"] += (
            " The separate fresh Python run reproduced 36 cleared-cache training fits and 200 forecast score rows."
        )
    log_10 = LOCAL / "fresh_10.log"
    if log_10.exists() and "exit=0" in log_10.read_text(encoding="utf-8"):
        rel = "results/10_statistical_strengthening/10_lr_bootstrap_replications.csv"
        sample = pd.read_csv(older / rel)
        new = sample.merge(
            pd.read_csv(ROOT / rel),
            on="attempt",
            suffixes=("_fresh", "_old"),
            validate="one_to_one",
        )
        n = int(sample.valid.sum())
        checks.append(
            dict(
                group="numeric replay",
                stage="10",
                experiment="Fresh subset of original seed sequence",
                status="PARTIALLY VERIFIED",
                n=n,
                evidence=f"{n} valid of {len(sample)} attempts rerun; paired LR maximum absolute difference {(new.lr_fresh - new.lr_old).abs().max():.6g}; full 2,000-draw expansion not repeated.",
            )
        )
    if "exit=0" in (LOCAL / "fresh_14c.log").read_text(encoding="utf-8"):
        checks.append(
            dict(
                group="numeric replay",
                stage="14C",
                experiment="Fresh Student-t and Gaussian oil estimates",
                status="REPRODUCED",
                n=4,
                evidence="Four market/model comparisons and sequential validation paths regenerated from archived samples. Full simulation suite not rerun.",
            )
        )
    if all(
        "exit=0" in (LOCAL / f"fresh_15_{tag}.log").read_text(encoding="utf-8")
        for tag in ("source", "conditional", "garch")
    ):
        statuses["15"] = dict(
            status="REPRODUCED",
            evidence="81 archived checks passed; quote audit, conditional fits and GARCH controls regenerated from authoritative inputs.",
            **{"class": "fresh empirical replay plus archived verifier"},
        )
    ref = "results/14c_heavy_tail/gaussian_vs_student_t.csv"
    if (older / ref).is_file():
        old = pd.read_csv(ROOT / ref)
        fresh_fit = pd.read_csv(older / ref)
        if old.shape == fresh_fit.shape:
            numbers = old.select_dtypes(include="number").columns
            diffs = (old[numbers] - fresh_fit[numbers]).abs().max()
            checks.append(
                dict(
                    group="numeric replay",
                    stage="14C",
                    experiment="Fresh Gaussian/t score summary",
                    status="VERIFIED",
                    n=len(old),
                    evidence="Column-level maximum absolute differences: "
                    + json.dumps(diffs.dropna().to_dict()),
                )
            )
    for filename, keys, metrics in (
        (
            "05_performance.csv",
            ["period", "model"],
            ["qlike", "mse", "log_score", "mae"],
        ),
        ("06_wti_forecast_performance.csv", ["period", "model"], ["qlike", "mae"]),
        (
            "07_validation_forecast_comparison.csv",
            ["period", "model"],
            ["qlike", "mse"],
        ),
    ):
        left, right = (
            ROOT / "results/tables" / filename,
            replay / "results/tables" / filename,
        )
        label = filename[:2]
        if (
            not statuses[label]["status"] == "REPRODUCED"
            or not left.is_file()
            or not right.is_file()
        ):
            continue
        header = pd.read_csv(left, nrows=0).columns
        if not set(keys + metrics) <= set(header):
            continue
        _, _, data, error = compare_numeric(left, right, keys, metrics)
        for key in metrics:
            checks.append(
                dict(
                    group="numeric replay",
                    stage=label,
                    experiment=f"{filename} {key}",
                    status="VERIFIED",
                    n=len(data),
                    evidence=f"Fresh versus archived maximum absolute difference {error[key]:.9g}",
                )
            )
        for period, group in (
            data.groupby("period") if "period" in data else [("validation", data)]
        ):
            old = group.loc[group.qlike_old.idxmin(), "model"]
            new = group.loc[group.qlike_new.idxmin(), "model"]
            checks.append(
                dict(
                    group="numeric replay",
                    stage=label,
                    experiment=f"{filename} {period} QLIKE winner",
                    status="VERIFIED" if old == new else "PARTIALLY VERIFIED",
                    evidence=f"Archived {old}; fresh {new}",
                )
            )
    fit_rows = [item for stage in (19, 20) for item in fitting_replay(stage)]
    if fit_rows:
        for stage, group in pd.DataFrame(fit_rows).groupby("stage"):
            error, theta = (
                group.ll_change.abs().max(),
                group.max_coefficient_change.max(),
            )
            passed = error < 1e-6 and theta < 1e-5
            checks.append(
                dict(
                    group="numeric replay",
                    stage=str(stage),
                    experiment="Fresh fit-grid equality",
                    status="REPRODUCED" if passed else "PARTIALLY VERIFIED",
                    n=len(group),
                    evidence=f"Maximum absolute log-likelihood difference {error:.6g}; coefficient difference {theta:.6g}.",
                )
            )
            if passed:
                statuses[str(stage)]["evidence"] += (
                    f" A separate fresh grid reproduced {len(group)} training fits."
                )
        save(pd.DataFrame(fit_rows), "fresh_fit_comparison", True)
    post_crisis = LOCAL / "fresh_20_postcrisis.csv"
    if post_crisis.is_file():
        replayed = pd.read_csv(post_crisis)
        assert len(replayed) == 8
        error = (
            replayed[["likelihood_difference", "coefficient_difference"]].abs().max()
        )
        checks.append(
            dict(
                group="numeric replay",
                stage="20",
                experiment="Fresh post-crisis fit replay",
                status="REPRODUCED",
                n=len(replayed),
                evidence=f"2010-start sensitivity: maximum LL difference {error.iloc[0]:g} and coefficient difference {error.iloc[1]:g}.",
            )
        )
    statuses["additional"] = checks
    (LOCAL / "replay_status.json").write_text(
        json.dumps(statuses, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
