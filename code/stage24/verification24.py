"""Verify fresh results, compare partial runs, and extend the existing experiment ledger."""

import argparse
import csv
import hashlib
import json
import subprocess
from collections import Counter
import sys
import zipfile

import numpy as np
import pandas as pd

from baseline24 import BASELINE, OUT, ROOT, capture, preserved, sha256
from replay24 import RUNS, state_variance_reference
from scorecards24 import save

sys.path.insert(0, str(ROOT / "code/stage23"))
import verify22
import verify23
from benchmarks import exact_horizon
from fit_models import haas
from evidence24 import register

CHECKS = []


def row(check, detail, status="pass"):
    CHECKS.append(dict(check=check, detail=detail, status=status))
    print(f"{status}: {check}: {detail}", flush=True)


def data(path):
    return pd.read_csv(path, low_memory=False)


def compared(work, name, keys, columns=None, partial=False, atol=1e-8, rtol=2e-8):
    old = data(ROOT / name).set_index(keys).sort_index()
    fresh = data(work / name).set_index(keys).sort_index()
    columns = columns or list(fresh.columns)
    if partial:
        assert fresh.index.difference(old.index).empty, name
        old = old.loc[fresh.index]
    assert len(fresh) > 0 and fresh.index.is_unique and fresh.index.equals(old.index), (
        name
    )
    maximum = 0.0
    for field in columns:
        a, b = old[field], fresh[field]
        if pd.api.types.is_numeric_dtype(a) and not pd.api.types.is_bool_dtype(a):
            np.testing.assert_allclose(
                a.to_numpy(float),
                b.to_numpy(float),
                atol=atol,
                rtol=rtol,
                err_msg=f"{name}: {field}",
            )
            changes = (a - b).abs().replace([np.inf], np.nan).dropna()
            if len(changes):
                maximum = max(maximum, changes.max())
        else:
            pd.testing.assert_series_equal(
                a.fillna(""), b.fillna(""), check_dtype=False
            )
    return len(fresh), maximum


def gdelt():
    work = RUNS / "gdelt"
    specs = (
        (
            "secondary_predictions.csv",
            ["oil", "model", "split", "forecast_date"],
            [
                "probability",
                "one_observation_large_abs_return",
                "fit_n",
                "fit_max_label_end",
            ],
        ),
        ("secondary_performance.csv", ["oil", "model", "split"], None),
        (
            "secondary_paired_comparisons.csv",
            ["oil", "split", "metric", "block_length"],
            None,
        ),
        ("conditional_sensitivity.csv", ["oil", "split", "condition"], None),
        ("baseline_matched_comparison.csv", ["oil", "split", "model"], None),
        ("full_vs_sampled_measurement.csv", ["month", "day"], None),
    )
    counts = [
        compared(work, "results/11b1/" + name, keys, columns)
        for name, keys, columns in specs
    ]
    row(
        "GDELT secondary forecasting and measurement",
        f"{counts[0][0]:,} one-observation probabilities, {counts[3][0]} conditional rows, "
        f"{counts[4][0]} legacy comparisons and {counts[5][0]} representative-month dates",
    )
    return "Secondary one-observation refits, conditional scoring, original comparison on shared dates and four-month measurement reproduced."


def heavy_tail():
    work = RUNS / "heavy_tail"
    base = "results/14c_heavy_tail/"
    specs = (
        (
            "gaussian_vs_student_t.csv",
            ["benchmark", "model"],
            ["llf", "df", "state0_sd_pct", "state1_sd_pct", "filtered_high_occupancy"],
        ),
        ("gpr_transition_contrasts.csv", ["benchmark", "model"], None),
        ("vix_transition_contrasts.csv", ["benchmark", "model"], None),
        ("predictive_diagnostics.csv", ["benchmark", "model"], None),
        ("validation_forecast_paths.csv", ["benchmark", "model", "date"], None),
        (
            "gpr_nested_model_comparison.csv",
            ["benchmark", "family"],
            ["lr", "training_n"],
        ),
    )
    results = [
        compared(work, base + name, keys, columns, atol=5e-6)
        for name, keys, columns in specs
    ]
    row(
        "Stage 14C empirical heavy-tail comparison",
        f"{results[0][0]} likelihood/occupancy rows and {results[4][0]:,} matched daily predictions, including the Brent GPR contrast",
    )
    spec = "simulation_estimator_comparison.csv"
    n, err = compared(work, base + spec, ["estimator"], atol=8e-6)
    nd, gap = compared(
        work,
        base + "student_t_null_bootstrap_draws.csv",
        ["benchmark", "draw"],
        ["valid", "lr", "return_seed", "optimizer_seed_base"],
        atol=1e-5,
    )
    compared(
        work, base + "student_t_null_bootstrap_summary.csv", ["benchmark"], atol=1e-6
    )
    row(
        "Stage 14C Student-t recovery and null bootstrap",
        f"{n} paired summary rows, {nd} fresh null draws, maximum LR change {gap:.3g}; Gaussian comparator reused",
    )
    return "Stage 24 reran 100 paired Student-t fits in each of two estimator forms and all 198 null-bootstrap draws. Matched Gaussian comparator remains the authenticated Stage 14B result."


def msgarch():
    work = RUNS / "haas"
    base = "results/stage16/"
    val = data(work / base / "validation_standard.csv")
    tvtp = data(work / base / "validation_tvtp.csv")
    assert val.status.eq("PASS").all() and tvtp.status.eq("PASS").all()
    ref = data(work / base / "msgarch_reference.csv")
    assert ref.package.astype(str).eq("2.51").all() and ref.r_version.eq("4.6.2").all()
    fixture = data(work / base / "msgarch_fixture.csv")
    variance = data(state_variance_reference(work))
    worst = 0.0
    for family, sample in fixture.groupby("family"):
        student = family == "std"
        theta = np.r_[
            np.log(0.07 / 0.93),
            np.log(0.82 / 0.18),
            0.0,
            np.log(3),
            0.94,
            0.06 / 0.94,
            0.0,
            np.log(3),
            0.80,
            0.28 / 0.80,
            [np.log(5)] if student else [],
        ]
        y = sample.return_pct.to_numpy()[1:]
        path = haas.evaluate(y, np.ones((len(y), 1)), theta, student, keep=True)[2]
        ext = variance.loc[
            variance.family.eq(family), ["low_variance", "high_variance"]
        ].to_numpy()[1:]
        np.testing.assert_allclose(ext, path[:, 2:4], atol=2e-9, rtol=0)
        worst = max(worst, np.max(np.abs(ext - path[:, 2:4])))
    n, _ = compared(
        work, base + "known_parameter_recovery.csv", ["family", "replicate"], atol=1e-5
    )
    b, _ = compared(
        work, base + "persistence_cap_sensitivity.csv", ["market", "family"], atol=1e-5
    )
    row(
        "External MSGARCH and Haas mathematics",
        f"R 4.6.2 and MSGARCH 2.51 reproduced six external likelihood/transition/state checks. "
        f"Two state-specific variance paths per family matched to {worst:.3g}. "
        f"{len(val) + len(tvtp)} fixture checks, {n} recovery fits and {b} boundary fits",
    )
    return f"Fresh R 4.6.2/MSGARCH 2.51 restricted reference, independent TVTP checks, {n} recovery and {b} cap-sensitivity fits reproduced."


def stage10():
    work = RUNS / "expanded"
    path = "results/10_statistical_strengthening/10_lr_bootstrap_replications.csv"
    result = data(work / path)
    assert result.attempt.tolist() == list(range(len(result)))
    original = data(ROOT / path)
    common = result.loc[result.attempt.isin(original.attempt)]
    joined = common.merge(original, on="attempt", suffixes=("_fresh", "_old"))
    np.testing.assert_array_equal(joined.valid_fresh, joined.valid_old)
    np.testing.assert_array_equal(joined.seed_stream_fresh, joined.seed_stream_old)
    np.testing.assert_allclose(result.lr, 2 * (result.ll_m5 - result.ll_m4), atol=1e-6)
    np.testing.assert_array_equal(result.exceeds_observed, result.lr.ge(8.81296758564))
    original_summary = data(
        ROOT / "results/10_statistical_strengthening/10_lr_bootstrap_summary.csv"
    ).iloc[0]
    assert original.valid.sum() == original_summary.valid == 2000
    assert original.exceeds_observed.sum() == original_summary.exceedances == 45
    maximum = (joined.lr_fresh - joined.lr_old).abs().max()
    assert maximum < 1e-5
    # Report paired optimization differences separately from simulation design.
    summary = data(
        work / "results/10_statistical_strengthening/10_lr_bootstrap_summary.csv"
    ).iloc[0]
    assert int(summary.valid) == result.valid.sum()
    assert int(summary.exceedances) == int(
        result.loc[result.valid, "lr"].ge(summary.observed_lr).sum()
    )
    np.testing.assert_allclose(
        summary.add_one_p, (1 + summary.exceedances) / (1 + summary.valid)
    )
    valid = int(summary.valid)
    if valid == 2000:
        assert len(joined) == len(original)
        assert int(summary.exceedances) == int(original_summary.exceedances)
    text = (
        f"{valid:,}/2,000 valid from {len(result):,} attempts; "
        f"{int(summary.exceedances)} exceedances and running p={summary.add_one_p:.6f}; "
        f"maximum matched LR change {maximum:.4g}"
    )
    row(
        "Stage 10 expanded Gaussian LR", text, "pass" if valid >= 2000 else "incomplete"
    )
    return valid, text


def ovx():
    work = RUNS / "ovx"
    base = "results/stage11a_ovx/"
    parts = []
    for oil in ("brent", "wti"):
        sample = f"{base}11a_{oil}_matched_sample.csv"
        fresh = data(work / sample)
        old = data(ROOT / sample)
        pd.testing.assert_frame_equal(fresh, old, rtol=2e-8, atol=1e-8)
        nested_path = f"{base}11a_{oil}_nested_lr.csv"
        if (work / "main.complete").exists():
            n, d = compared(
                work, nested_path, ["oil", "case", "hypothesis"], ["n", "lr"], atol=2e-4
            )
            parts.append(
                f"{oil} {len(fresh)} rebuilt rows, {n} likelihood comparisons, max LR change {d:.3g}"
            )
        else:
            parts.append(f"{oil} {len(fresh)} rebuilt rows")
    full = (work / "robustness.complete").exists()
    if full:
        robust = f"{base}11a_robustness_validation_performance.csv"
        a, b = data(ROOT / robust), data(work / robust)
        assert set(a.columns) == set(b.columns) and len(a) == len(b)
        for file in (
            "11a_brent_performance.csv",
            "11a_wti_performance.csv",
            "11a_robustness_validation_performance.csv",
        ):
            a, b = [data(root / base / file) for root in (ROOT, work)]
            for c in ("qlike", "mean_qlike"):
                if c in a:
                    np.testing.assert_allclose(a[c], b[c], atol=5e-4, rtol=1e-5)
                    parts.append(f"{len(a)} scored {file} cells")
    boot = RUNS / "ovx_bootstrap"
    matched_complete = []
    for oil, key in (("brent", "H6"), ("brent", "H7"), ("wti", "H6"), ("wti", "H7")):
        name = f"{base}11a_{oil}_{key}_lr_bootstrap_replications.csv"
        previous = data(ROOT / name)
        expected = data(ROOT / name.replace("replications", "summary")).iloc[0]
        assert int(previous.valid.sum()) == int(expected.valid)
        assert int(previous.exceeded.sum()) == int(expected.exceedances)
        np.testing.assert_allclose(
            (1 + expected.exceedances) / (1 + expected.valid), expected.add_one_p
        )
        n = 0
        if (boot / name).exists():
            n, error = compared(
                boot,
                name,
                ["oil", "pair", "replication"],
                ["valid", "lr", "seed_components", "exceeded"],
                partial=True,
                atol=2e-6,
            )
            fresh = data(boot / name)
            actual = data(boot / name.replace("replications", "summary")).iloc[0]
            assert len(fresh) == actual.attempted
            assert fresh.valid.sum() == actual.valid
            assert actual.failed == actual.attempted - actual.valid
            np.testing.assert_array_equal(
                fresh.exceeded, fresh.valid & fresh.lr.ge(actual.observed_lr)
            )
            assert fresh.exceeded.sum() == actual.exceedances
            np.testing.assert_allclose(
                actual.add_one_p, (1 + actual.exceedances) / (1 + actual.valid)
            )
            parts.append(
                f"{oil} {key} {n:,}/{len(previous):,} fresh bootstrap draws, max LR change {error:.3g}"
            )
        matched_complete.append(n == len(previous) and (boot / f"{oil}-{key}.complete").exists())
        if matched_complete[-1]:
            np.testing.assert_allclose(
                actual[["observed_lr", "add_one_p"]].to_numpy(float),
                expected[["observed_lr", "add_one_p"]].to_numpy(float),
                atol=2e-6,
                rtol=0,
            )
    boot_done = all(matched_complete)
    row(
        "OVX conditional bootstrap archive",
        "Four original seed and add-one-p ledgers checked; full fresh draws tracked by fit pair",
        "pass" if boot_done else "incomplete",
    )
    result = "; ".join(parts)
    row(
        "OVX pinned samples and econometric fits",
        result,
        "pass" if full else "incomplete",
    )
    return result, full, boot_done


def simulation():
    source = "results/14_simulation"
    ext = RUNS / "extension" / source
    nested = RUNS / "nested" / source
    name = f"{source}/monte_carlo_replications.csv"
    cols = ["n", "valid", "lr", "estimated_contrast_pp", "true_contrast_pp"]
    n, err = compared(
        RUNS / "pilot", name, ["dgp", "replication"], cols, partial=True, atol=5e-5
    )
    interval_path = f"{source}/interval_replications.csv"
    ci, interval_error = (0, 0.0)
    if (RUNS / "pilot" / interval_path).exists():
        ci, interval_error = compared(
            RUNS / "pilot",
            interval_path,
            ["dgp", "replication"],
            [
                "valid",
                "estimate_pp",
                "true_pp",
                "se_pp",
                "ci95_low",
                "ci95_high",
                "covers",
                "width_pp",
            ],
            partial=True,
            atol=1e-5,
        )
    r = tuple((ext / "checkpoints_400").glob("*.json"))
    archived = data(ROOT / source / "outer_replications_400.csv").set_index(
        ["dgp", "replication"]
    )
    numeric = ["lr", "estimate_pp", "se_pp", "ci95_low", "ci95_high"]
    greatest = dict.fromkeys(numeric, 0.0)
    for file in r:
        result = json.loads(file.read_bytes())["row"]
        old = archived.loc[result["dgp"], result["replication"]]
        for field in (
            "return_seed_stream",
            "optimizer_seed_stream",
            "valid",
            "interval_valid",
            "covers",
        ):
            if pd.isna(result[field]):
                assert pd.isna(old[field]), (file.name, field)
            else:
                assert result[field] == old[field], (file.name, field)
        for field in numeric:
            if pd.isna(result[field]):
                assert pd.isna(old[field]), (file.name, field)
                continue
            error = abs(result[field] - old[field])
            assert error < 1e-5, (file.name, field, error)
            greatest[field] = max(greatest[field], error)
    cover = data(ROOT / source / "coverage_400.csv")
    np.testing.assert_allclose(cover.coverage, cover.covers / cover.interval_valid)
    counted = (
        len(data(nested / "bootstrap_test_results.csv"))
        if (nested / "bootstrap_test_results.csv").exists()
        else 0
    )
    original_inner_error = 0.0
    if counted:
        fresh_inner = data(nested / "bootstrap_test_results.csv")
        _, original_inner_error = compared(
            RUNS / "nested",
            f"{source}/bootstrap_test_results.csv",
            ["dgp", "replication", "inner"],
            ["return_seed_stream", "optimizer_seed_stream", "valid", "lr"],
            partial=True,
            atol=1e-5,
        )
    checkpoints = sorted((nested / "bootstrap_extension_checkpoints").glob("B_*.json"))
    max_inner_error = 0.0
    with zipfile.ZipFile(ROOT / "archives/stage14-bootstrap.zip") as archive:
        for path in checkpoints:
            saved = json.loads(
                archive.read(f"{source}/bootstrap_extension_checkpoints/{path.name}")
            )
            fresh = json.loads(path.read_bytes())
            for key in (
                "dgp",
                "replication",
                "inner",
                "return_seed_stream",
                "optimizer_seed_stream",
                "valid",
            ):
                assert fresh[key] == saved[key], (path.name, key)
            if fresh["valid"]:
                error = abs(saved["lr"] - fresh["lr"])
                assert error < 1e-5, (path.name, error)
                max_inner_error = max(max_inner_error, error)
    extension = len(checkpoints)
    extension_done = len(r) == 1850 and (RUNS / "extension" / "summary.complete").exists()
    if extension_done:
        for summary in ("bias_rmse_400", "coverage_400"):
            compared(RUNS / "extension", f"{source}/{summary}.csv", ["dgp"], atol=1e-5)
    b_results = "results/14c_heavy_tail/b_bootstrap_30_tests.csv"
    b_done = extension == 1421 and (RUNS / "nested" / "B-finish.complete").exists()
    if b_done:
        compared(RUNS / "nested", b_results, ["dgp", "replication"], atol=1e-5)
    original_done = counted == 1715 and (RUNS / "nested" / "A-pilot.complete").exists()
    if original_done:
        decisions = data(ROOT / source / "bootstrap_decisions.csv")
        outer_fit = data(RUNS / "nested" / name).set_index(["dgp", "replication"])
        for case in decisions.itertuples():
            idx = (case.dgp, case.replication)
            draws = fresh_inner.loc[
                fresh_inner.dgp.eq(case.dgp) & fresh_inner.replication.eq(case.replication)
            ]
            valid = draws.loc[draws.valid].sort_values("inner").head(49)
            observed = outer_fit.loc[idx, "lr"]
            np.testing.assert_allclose(observed, case.outer_lr, atol=1e-5, rtol=0)
            exceedances = valid.lr.ge(observed).sum()
            p_value = (1 + exceedances) / (1 + len(valid))
            assert len(draws) == case.inner_attempted and len(valid) == case.inner_valid
            assert len(draws) - len(valid) == case.inner_invalid
            assert exceedances == case.exceedances and (p_value <= 0.05) == case.reject_bootstrap
            np.testing.assert_allclose(p_value, case.bootstrap_p, atol=1e-12, rtol=0)
    complete = extension_done and b_done and original_done
    first = (
        f"{n}/180 outer fits and {ci}/120 interval attempts, maximum pilot LR/contrast change {err:.3g}, "
        f"maximum interval-ledger change {interval_error:.3g}"
    )
    effect_error = max(greatest[field] for field in numeric[1:])
    second = (
        f"{len(r):,}/1,850 additional outer checkpoints, maximum paired LR delta "
        f"{greatest['lr']:.3g}, maximum effect and interval delta {effect_error:.3g} pp"
    )
    third = (
        f"{counted:,}/1,715 original nested attempts and {extension:,}/1,421 Stage 14B/14C "
        f"B continuation attempts with maximum LR change {max(original_inner_error, max_inner_error):.3g}"
    )
    row(
        "Stage 14 simulator and outer pilot",
        first,
        "pass" if (n, ci) == (180, 120) else "incomplete",
    )
    row(
        "Stage 14B expanded simulation and original nested tests",
        second + "; " + third,
        "pass" if complete else "incomplete",
    )
    return first, second, third, (n, ci), complete


def haas_bootstrap():
    work = RUNS / "haas" / "results/stage16"
    count = [
        len(list((work / "bootstrap_checkpoints" / part).glob("*.json")))
        for part in ("pilot", "main", "effects")
    ]
    differences = []
    with zipfile.ZipFile(ROOT / "archives/stage16-bootstrap.zip") as archive:
        members = set(archive.namelist())
        for part in ("pilot", "main", "effects"):
            for path in (work / "bootstrap_checkpoints" / part).glob("*.json"):
                key = "results/stage16/" + path.relative_to(work).as_posix()
                assert key in members, key
                old = json.loads(archive.read(key))
                fresh = json.loads(path.read_bytes())
                for field in (
                    "market",
                    "family",
                    "stage",
                    "replicate",
                    "valid",
                    "simulation_seed",
                ):
                    assert old[field] == fresh[field], (key, field)
                for field in ("lr", "ll", "gpr_entry", "gpr_persistence"):
                    if old.get(field) is not None:
                        differences.append(abs(old[field] - fresh[field]))
                assert old.get("boundary") == fresh.get("boundary"), key
    assert max(differences, default=0) < 1e-5
    take = "/".join(str(v) for v in count)
    complete = count == [16, 832, 832] and all(
        (RUNS / "haas" / f"{name}.complete").exists()
        for name in ("pilot", "main", "effects")
    )
    if complete:
        for name in ("main", "effects"):
            compared(
                RUNS / "haas",
                f"results/stage16/bootstrap_{name}_summary.csv",
                ["market", "family"]
                if name == "main"
                else ["market", "family", "predictor", "direction"],
                columns=(
                    [
                        "attempted",
                        "valid",
                        "failures",
                        "observed_lr",
                        "status",
                        "n_used",
                        "exceedances",
                        "add_one_p",
                        "empirical_mcse",
                        "simulation95_low",
                        "simulation95_high",
                    ]
                    if name == "main"
                    else None
                ),
                atol=1e-5,
            )
    row(
        "Stage 16 bootstrap retained and rejected attempts",
        f"Fresh pilot/main/effects checkpoints {take}, archived total 1,680. Matched seeds and statuses; maximum point difference {max(differences, default=0):.3g}",
        "pass" if complete else "incomplete",
    )
    return complete, take


def multiple_horizons():
    summary = verify22.verify_moments()
    p = np.array([0.75, 0.25])
    q = np.array([[0.90, 0.10], [0.35, 0.65]])
    means = np.array([-0.8, 1.4])
    v = np.array([0.8, 5.0])
    h = 20
    # In the zero-dynamics limit the exact moment is a matrix-power average.
    expected = (
        sum(p @ np.linalg.matrix_power(q, j) @ (v + means**2) for j in range(h)) / h
    )
    predicted = exact_horizon(
        means, v, np.zeros(2), np.zeros(2), p[1:], v[None, :], q[None, :, 1], h
    )[0]
    np.testing.assert_allclose(expected, predicted, atol=1e-12, rtol=0)
    row(
        "Joint multistep state/variance forecasts and mean contribution",
        summary + f"; analytical zero-dynamics H20 gives {predicted:.10g}",
    )


def examine_inputs_and_hac():
    from integrity import new_inputs
    from events23 import EIA, OFFSET, event_view
    from statsmodels.stats.sandwich_covariance import S_hac_simple

    checks = new_inputs()
    event = (
        event_view("Brent")
        .loc[lambda t: t.event.eq(EIA)]
        .dropna(subset=["pre_5", "post_5"])
    )
    difference = np.log(event.post_5 + OFFSET) - np.log(event.pre_5 + OFFSET)
    residual = pd.Series(
        difference.to_numpy() - difference.mean(), index=event.event_date
    )
    daily = residual.reindex(
        pd.date_range(residual.index.min(), residual.index.max()), fill_value=0
    )
    estimate = np.sqrt(
        S_hac_simple(daily.to_numpy()[:, None], nlags=35)[0, 0]
        / (len(event) * (len(event) - 1))
    )
    published = (
        data(ROOT / "results/stage23/event_regressions.csv")
        .query("asset == 'Brent' and horizon == 5 and case == 'occurrence paired'")
        .iloc[0]
    )
    np.testing.assert_allclose(
        [estimate, difference.mean()], [published.se, published.coefficient]
    )
    row(
        "Authoritative native prices, futures, inventory and event HAC",
        f"{len(checks)} Stage 21 reconciliation rows replayed; independently reproduced the Brent H5 35-day HAC standard error",
    )


def connectedness():
    code = """
import sys
sys.path.insert(0, "code/stage20")
import audit
from pandas.testing import assert_frame_equal

def compare(frame, name):
    assert name == "feedback_diagnostics"
    archived = audit.read(name, parse_dates=["window_end"])
    assert_frame_equal(frame, archived, check_dtype=False, check_exact=False, rtol=1e-8, atol=1e-8)

audit.save = compare
windows, checks = audit.rolling_audit()
for title, passed, detail in [*checks, *audit.timing_audit(windows)]:
    assert passed, title
    print(detail)
"""
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        check=True,
        capture_output=True,
        encoding="utf-8",
    )
    row(
        "Rolling VAR, generalized FEVD, origin timing and direction",
        "; ".join(completed.stdout.strip().splitlines()),
    )


def archives():
    finished = subprocess.run(
        [sys.executable, "tools/research_artifacts.py", "verify"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        encoding="utf-8",
    )
    lines = finished.stdout.splitlines()
    report = [line for line in lines if "artifacts verified" in line]
    assert len(report) == 2, lines
    row("Archive and retained artifact authentication", "; ".join(report))


def ledger(evidence):
    source = ROOT / "results/stage21/audit_ledger.csv"
    with source.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        table = list(reader)
    found = set()
    for item in table:
        identifier = item["identifier"]
        if identifier in evidence:
            item["status"], item["evidence"], item["replay_class"] = evidence[
                identifier
            ]
            found.add(identifier)
    assert found == evidence.keys()
    experiments = [item for item in table if item["group"] == "experiment"]
    added = (
        (
            "21",
            "E37",
            "Chronological oil features and practical market forecasts",
            "data/stage21/chronological_oil_features.csv | data/stage21/application_paths.csv",
            "code/stage21/features.py | code/stage21/applications.py",
            "results/stage21/application_verification.csv",
            "Native squared returns H1/H5/H20; frozen final fits; training oil features from prior annual folds.",
            "Stage 21 eight-check replay and Stage 22?24 cohort verification.",
        ),
        (
            "21",
            "E38",
            "Tracking error and illustrative allocation",
            "data/stage17/processed/observations.csv | data/stage21/application_paths.csv",
            "code/stage21/applications.py | code/stage21/verify_applications.py",
            "results/stage21/tracking_error.csv",
            "Native exact intervals and active simple returns; prior forecast determines later executed weights.",
            "Stage 21 application checks replayed; allocation and tracking conclusions trace to original tables.",
        ),
        (
            "22",
            "E39",
            "Matched econometric, Ridge, XGBoost, RNN and LSTM forecasts",
            "data/stage17/processed/ml_targets.csv | data/stage22/chronological_garch.csv | data/stage22/jobs",
            "code/stage22/experiment.py | code/stage22/learn.py",
            "results/stage22/verification.csv",
            "Origin-aligned H1/H5/H20 targets; final parameters through 2015; purged fit-only screens.",
            "Stage 24 recomputed all 4,766,591 forecast rows' score aggregates and repeated selected fits, timing and multistep checks.",
        ),
        (
            "23",
            "E40",
            "Announcement windows and preceding-regime association",
            "data/stage17/processed/economic_announcements.csv | data/stage13/published_daily_events.csv",
            "code/stage23/events23.py | code/stage23/transitions23.py",
            "results/stage23/verification.csv",
            "Original first prints and published instruments; strict pre- and post-announcement endpoints.",
            "Stage 24 rechecked 5,088 native asset-event rows and independently recalculated the Brent calendar HAC fixture.",
        ),
        (
            "23",
            "E41",
            "Incremental news and economic announcement forecasts",
            "data/stage23/forecast_paths.csv | data/stage11b1/corrected_news_features.csv",
            "code/stage23/forecasts23.py | code/stage24/scorecards24.py",
            "results/stage23/verification.csv",
            "No future announcement schedule; news timing proxy; frozen fit-only scaling.",
            "Stage 24 verified 625,772 forecasts and re-estimated the Brent H5 news and comparison Ridge fits.",
        ),
    )
    existing = {v["identifier"] for v in table}
    for stage, identifier, label, paths, code, artifact, timing, note in added:
        if identifier in existing:
            continue
        item = dict(
            group="experiment",
            stage=stage,
            identifier=identifier,
            experiment=label,
            status="VERIFIED",
            paths=paths,
            source_code=code,
            data_version=BASELINE,
            timing_and_missing=timing,
            sample_evidence=artifact,
            evidence=note,
            replay_class="Stage 24 chronology, score and evidence verification",
        )
        table.append(item)
        experiments.append(item)
    assert len(experiments) == 41
    with source.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    return dict(Counter(item["status"] for item in experiments))


def stage22_records():
    import experiment

    manifest = data(ROOT / "results/stage22/input_provenance.csv")
    registered = dict(zip(manifest.path, manifest.sha256))
    ledger_path = "results/stage21/audit_ledger.csv"
    historical = subprocess.check_output(
        ["git", "show", f"8512b218de9fd010b3f9f7f34af50b559c979255:{ledger_path}"],
        cwd=ROOT,
    )
    candidates = (historical, historical.replace(b"\n", b"\r\n"))
    assert registered[ledger_path] in {
        hashlib.sha256(blob).hexdigest() for blob in candidates
    }
    for path, digest in registered.items():
        if path != ledger_path:
            assert sha256(ROOT / path) == digest, path
    old = experiment.source_hashes
    experiment.source_hashes = lambda: registered
    try:
        return verify22.verify_all_runs()
    finally:
        experiment.source_hashes = old


def fixed_evidence():
    before = capture()
    row(
        "Research baseline and authorized inputs",
        f"{BASELINE}; {len(before['files']):,} prior hashes recorded, {preserved():,} preserved files, seven authorized snapshots",
    )
    d = gdelt()
    t = heavy_tail()
    r = msgarch()
    multiple_horizons()
    examine_inputs_and_hac()
    connectedness()
    archives()
    row("Canonical targets and origin cutoffs", verify22.verify_panels())
    row(
        "Chronological mode, model refit and preprocessing",
        verify22.verify_reproducibility(),
    )
    row(
        "Stored forecasts and independently recomputed QLIKE and other losses",
        stage22_records(),
    )
    row("Bootstrap, Holm and original numeric evidence", verify22.verify_bootstrap())
    events = verify23.verify_events()
    paths = verify23.verify_forecasts()
    verify23.verify_bootstrap(paths)
    row(
        "Economic releases, native intervals and crisis forecasts",
        f"{events:,} event rows, {len(paths):,} Stage 23 paths, {verify23.data_perturbations():,} earlier origins unaffected",
    )
    row(
        "Prior PNG/SVG checks and resolved forecast extrapolation",
        verify22.verify_figures()
        + f"; {verify23.verify_figures()} Stage 23 figure files validated",
    )
    return {
        "E17": (
            "REPRODUCED",
            d
            + " Stage 23 principal reproduction retained. Coverage and labels remain data limitations.",
            "Stage 23 principal replay; Stage 24 fresh secondary fits and arithmetic",
        ),
        "E23": (
            "REPRODUCED",
            "Stage 24 reran all eight Gaussian/Student-t cells, contrasts, occupancies, LR statistics and forecast paths.",
            "Stage 24 fresh Student-t estimation and pinned Gaussian path reconstruction",
        ),
        "E24": (
            "REPRODUCED",
            t,
            "Stage 24 fresh Student-t simulations and bootstrap; Gaussian comparator replayed from archive",
        ),
        "E26": (
            "REPRODUCED",
            r + " Stage 21 reproduced 36 empirical fits.",
            "Stage 24 fresh R and recovery; Stage 21 fresh empirical estimation",
        ),
    }


def active_evidence():
    valid, note = stage10()
    ovx_note, ovx_full, ovx_conditional_done = ovx()
    first, second, third, pilot_counts, extension_complete = simulation()
    full, count = haas_bootstrap()
    return {
        "E14": (
            "REPRODUCED" if valid >= 2000 else "PARTIALLY VERIFIED",
            note,
            "Stage 24 fresh bootstrap, preserved checkpoints",
        ),
        "E15": (
            "REPRODUCED" if ovx_full and ovx_conditional_done else "PARTIALLY VERIFIED",
            ovx_note + ". Publication-vintage caveats remain.",
            "Stage 24 reconstruction, estimation and conditional bootstrap",
        ),
        "E21": (
            "REPRODUCED" if pilot_counts == (180, 120) else "PARTIALLY VERIFIED",
            first + ". " + third,
            "Stage 24 fresh simulator and interval/outer replay",
        ),
        "E22": (
            "REPRODUCED" if extension_complete else "PARTIALLY VERIFIED",
            second + ". " + third,
            "Stage 24 fresh simulation and bootstrap with archived design",
        ),
        "E27": (
            "REPRODUCED" if full else "PARTIALLY VERIFIED",
            f"Fresh pilot/main/effects attempts {count}. Recovery and cap sensitivity were reproduced under E26.",
            "Stage 24 boundary refit and bootstrap replay",
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Update the checkpoint counts after a full verification",
    )
    args = parser.parse_args()
    prior = (
        {}
        if not args.refresh
        else {
            item["check"]: item
            for item in data(OUT / "verification.csv").to_dict("records")
        }
    )
    evidence = {} if args.refresh else fixed_evidence()
    evidence.update(active_evidence())
    registered = register()
    pd.testing.assert_frame_equal(
        registered,
        data(OUT / "evidence_register.csv"),
        check_dtype=False,
        check_exact=False,
        rtol=2e-10,
    )
    row(
        "Evidence register and claim mappings",
        f"{len(registered)} exact source-row selections",
    )
    counts = ledger(evidence)
    row("Experiment ledger updated", str(counts))
    prior.update({item["check"]: item for item in CHECKS})
    save(pd.DataFrame(prior.values()), "verification")


if __name__ == "__main__":
    main()
