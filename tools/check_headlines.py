"""Verify headline values and recorded check counts in the archived ledgers."""

import argparse
from collections import Counter
from decimal import Decimal
from pathlib import Path

from research_artifacts import ROOT, rows


def report(root: Path) -> None:
    results = root / "results"
    heavy_tail = results / "14c_heavy_tail"
    stage16 = results / "stage16"

    def select(path: Path, **fields: str) -> dict[str, str]:
        matches = [
            row for row in rows(path) if all(row[k] == v for k, v in fields.items())
        ]
        if len(matches) != 1:
            raise ValueError(
                f"{path.name}: expected one row for {fields}, got {len(matches)}"
            )
        return matches[0]

    def compare(name: str, actual: str, expected: str) -> None:
        target = Decimal(expected)
        if Decimal(actual).quantize(target) != target:
            raise ValueError(f"{name}: {actual} does not round to {expected}")
        print(f"{name} = {actual}")

    contrasts = heavy_tail / "gpr_transition_contrasts.csv"
    for model, expected in (("M5", "3.566"), ("M5-t", "-0.711")):
        value = select(contrasts, benchmark="Brent", model=model)
        compare(f"Brent {model} GPR entry effect (pp)", value["effect_pp"], expected)

    gaussian = select(
        results / "10_statistical_strengthening/10_lr_bootstrap_comparison.csv",
        experiment="new_stage10",
    )
    student = select(
        heavy_tail / "student_t_null_bootstrap_summary.csv", benchmark="Brent"
    )
    compare("Expanded Gaussian add-one p", gaussian["add_one_p"], "0.0230")
    compare("Student-t add-one p", student["add_one_p"], "0.470")

    for estimator, rmse, coverage in (
        ("gaussian_m5", "2.587", "0.82"),
        ("t_estimated_df", "1.689", "0.94"),
    ):
        row = select(
            heavy_tail / "simulation_estimator_comparison.csv", estimator=estimator
        )
        compare(f"{estimator} RMSE (pp)", row["rmse_pp"], rmse)
        compare(f"{estimator} interval coverage", row["coverage"], coverage)

    scores = rows(stage16 / "forecast_and_residual_diagnostics.csv")
    for market, expected in (("Brent", "2.4395"), ("WTI", "2.4686")):
        best = min(
            (
                row
                for row in scores
                if (row["market"], row["window"], row["period"])
                == (market, "primary", "validation")
            ),
            key=lambda row: Decimal(row["qlike"]),
        )
        compare(
            f"{market} best validation QLIKE ({best['model']})", best["qlike"], expected
        )
    mae = select(
        stage16 / "validation_paired_losses.csv",
        market="Brent",
        window="primary",
        left="MG0-T",
        right="B1-t",
        metric="mae",
        block="10",
    )
    compare("Brent MG0-T minus B1-t validation MAE", mae["left_minus_right"], "-0.1901")

    fits = rows(stage16 / "model_fits.csv")
    fit_keys = {(row["market"], row["window"], row["model"]) for row in fits}
    if (
        len(fits) != 36
        or len(fit_keys) != 36
        or any(row["status"] != "valid_density_fit" for row in fits)
    ):
        raise ValueError("Expected 36 unique, valid MS-GARCH empirical fits")
    print("36 unique MS-GARCH empirical fits")

    for ledger, expected in (
        (heavy_tail / "verification_results.csv", {"PASS": 278}),
        (stage16 / "verification.csv", {"PASS": 385, "UNRESOLVED": 2}),
        (results / "figures/stage16/verification.csv", {"PASS": 314}),
    ):
        counts = Counter(row["status"] for row in rows(ledger))
        if counts != expected:
            raise ValueError(
                f"{ledger.relative_to(root)}: expected {expected}, found {dict(counts)}"
            )
        print(f"{ledger.relative_to(root)} {dict(counts)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    report(parser.parse_args().root.resolve())
