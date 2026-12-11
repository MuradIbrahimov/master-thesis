"""Verify path identity, score denominators, and published sign-off source hashes."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(repo, work):
    sys.path.insert(0, str(repo / "code/stage14"))
    from simulate import basis, generate

    folders = work / "paired-checkpoints"
    forecasts = work / "forecast-final"
    state = pd.read_csv(folders / "paired_path_fits.csv")
    assert len(state) == 4800 and state.path_sha256.nunique() == 2000
    inputs = json.loads((repo / "data/stage24/baseline.json").read_bytes())["authorized"]
    for name, old in inputs.items():
        assert sha(repo.parent / "master_thesis_authorized_evidence" / name) == old, name
    _, cols, fits, _, p4, p5, garch = basis()
    predictors = np.column_stack((np.ones(len(p4)), cols["gpr"][0], cols["vix"][0]))
    for row in state.drop_duplicates("path_sha256").itertuples():
        y, states, *_ = generate(row.dgp, row.replication, fits, p4, p5, garch)
        expected = hashlib.sha256(y.astype("<f8").tobytes() + predictors.astype("<f8").tobytes()
                                  + states.astype("i1").tobytes()).hexdigest()
        assert row.path_sha256 == expected, (row.dgp, row.replication)
    stats = pd.read_csv(folders / "paired_estimator_summary.csv").query("sample == 'estimator-specific'")
    for row in stats.itertuples():
        group = state.loc[state.dgp.eq(row.dgp) & state.estimator.eq(row.estimator)]
        valid = group.loc[group.low_pp.notna() & group.high_pp.notna()]
        assert len(group) == int(row.attempted) == 400
        assert group.estimate_pp.count() == row.valid_estimates and len(valid) == row.valid_ci
        assert len(valid) and valid.covered.mean() == row.coverage
        np.testing.assert_allclose(np.sqrt((group.error_pp**2).mean()), row.rmse_pp, atol=1e-12)
    pairs = pd.read_csv(folders / "paired_estimator_differences.csv")
    for row in pairs.itertuples():
        group = state.loc[state.dgp.eq(row.dgp)]
        err = group.pivot(index="replication", columns="estimator", values="error_pp")
        match = err[["Gaussian", row.estimator]].dropna()
        effect = np.sqrt((match**2).mean())
        assert len(match) == row.paired_estimates
        np.testing.assert_allclose(effect[row.estimator] - effect["Gaussian"], row.rmse_difference, atol=1e-12)
    old = pd.read_csv(repo / "results/14c_heavy_tail/student_t_estimator_validation.csv")
    historical = state.loc[state.dgp.eq("B") & state.replication.lt(100)].copy()
    historical["estimator"] = historical.estimator.map({"Gaussian": "gaussian_m5",
        "Student-t estimated df": "t_estimated_df", "Student-t oracle": "t_fixed_true_df5"})
    pair = old.merge(historical, on=["estimator", "replication"], validate="one_to_one")
    assert len(pair) == 300
    np.testing.assert_allclose(pair.effect_pp, pair.estimate_pp, atol=1e-7, equal_nan=True)
    recovered = state.loc[state.interval_origin.str.startswith("Recovered Stage 09", na=False)]
    assert len(recovered) == 30 and recovered.dgp.eq("B8").all()
    assert set(recovered.replication) == set(range(30))
    assert recovered.estimator.eq("Gaussian").all()
    assert recovered[["low_pp", "high_pp"]].notna().all().all()
    assert (recovered.low_pp <= recovered.estimate_pp).all()
    assert (recovered.high_pp >= recovered.estimate_pp).all()
    assert recovered.covered.sum() == 27
    old_b8 = pd.read_csv(repo / "results/14_simulation/outer_replications_400.csv").query(
        "dgp == 'B8' and replication < 30"
    )
    recovered = recovered.merge(old_b8, on="replication", validate="one_to_one")
    np.testing.assert_allclose(recovered.estimate_pp_x, recovered.estimate_pp_y, atol=1e-8, rtol=0)

    published = repo / "results/stage24"
    compared = (
        (folders, "paired_estimator_summary.csv"),
        (folders, "paired_estimator_differences.csv"),
        (forecasts, "harmonized_scores.csv"),
        (forecasts, "harmonized_samples.csv"),
        (forecasts, "harmonized_paired_losses.csv"),
    )
    for directory, name in compared:
        pd.testing.assert_frame_equal(
            pd.read_csv(directory / name), pd.read_csv(published / name),
            check_exact=False, atol=1e-8, rtol=2e-8,
        )
    verification = json.loads((forecasts / "forecast_verification.json").read_bytes())
    for name, old_hash in verification["sources"].items():
        path = work / name if name.startswith("switching/") else repo / name
        assert sha(path) == old_hash, name
    loss = pd.read_csv(forecasts / "harmonized_paired_losses.csv")
    primary = loss.loc[loss.primary]
    assert primary.groupby("split").size().to_dict() == {"later": 156, "validation": 156}
    for _, family in primary.groupby("split"):
        p = family.p_centered.to_numpy()
        # Standard Holm step-down adjustment, checked against the library's implementation.
        order = np.argsort(p)
        adjusted = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
        np.testing.assert_allclose(adjusted, family.holm_p.to_numpy()[order], atol=1e-10)
        np.testing.assert_allclose(adjusted, multipletests(p, method="holm")[1][order], atol=1e-10)
    scores = pd.read_csv(forecasts / "harmonized_scores.csv").query(
        "profile == 'extended' and asset in ['Brent','WTI','XLE'] and split in ['validation','later']"
    )
    keys = ["asset", "horizon", "split"]
    winners = scores.loc[scores.groupby(keys).qlike.idxmin()].set_index(keys).sort_index()
    rankings = pd.read_csv(published / "matched_rankings.csv").query(
        "category == 'harmonized overall'"
    ).rename(columns={"period": "split"}).set_index(keys).sort_index()
    assert len(winners) == len(rankings) == 18
    pd.testing.assert_frame_equal(
        winners[["model", "group", "n", "qlike"]], rankings[["model", "group", "n", "qlike"]],
        check_dtype=False, check_exact=False, atol=1e-8, rtol=2e-8,
    )
    proof = dict(authorized_checksums=len(inputs), identical_regenerated_paths=2000, paired_fit_rows=len(state),
                 archived_b_rows=len(pair), recovered_b8_intervals=len(recovered), recovered_b8_covering=27,
                 checked_forecast_source_hashes=len(verification["sources"]), published_tables_matched=len(compared),
                 matched_rankings=len(rankings), holm_tests=len(primary))
    (work / "independent_verification.json").write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(proof), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    cli.add_argument("--work", type=Path, required=True)
    opts = cli.parse_args()
    verify(opts.repo.resolve(), opts.work.resolve())
