"""Reproduce thesis analyses in a disposable or explicitly selected work directory."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from check_headlines import report
from build_artifact_manifest import BASELINE, CHECKPOINTS
from research_artifacts import (
    MANIFEST,
    ROOT,
    controlled_inputs,
    rows,
    sha256,
    verify_or_restore,
)

SIMULATION_RESTART = {
    "bootstrap_extension_outer_params",
    "recovered_params_400",
    "monte_carlo_replications.csv",
    "optimizer_diagnostics.csv",
    "interval_replications.csv",
    "bootstrap_test_results.csv",
}
SUPPLEMENTARY = {
    "11a_ovx": (
        "analysis:prepare",
        "analysis:main",
        "analysis:robustness",
        "diagnostics",
        "build_report",
        "verify",
    ),
    "11b": (
        "build_targets",
        "build_features",
        "train_forecast",
        "evaluate",
        "robustness",
        "verify",
    ),
    "11b1": (
        "build_corrected_features",
        "train",
        "evaluate",
        "secondary",
        "conditional",
        "verify",
    ),
    "12": (
        "prepare_data",
        "connectedness",
        "regimes",
        "regime_connectedness",
        "build_forecast_panel",
        "forecast",
        "evaluate",
        "robustness",
        "finalize",
        "verify",
    ),
    "13": (
        "inspect_source",
        "build_panel",
        "estimate",
        "robustness",
        "regime",
        "feasibility",
        "plot",
        "finalize",
        "verify",
    ),
}
MODES = (
    "smoke",
    "verify",
    "figures",
    "tables",
    "original",
    "original-audit",
    "estimate",
    "monte-carlo",
    "full",
    "supplementary",
    "supplementary-verify",
)


def prepare(work: Path, mode: str, inputs: Path | None) -> None:
    if work.exists() and any(work.iterdir()):
        raise ValueError(f"Use an empty reproduction directory: {work}")
    work.mkdir(parents=True, exist_ok=True)
    supplemental = mode.startswith("supplementary")
    simulation = mode in {"monte-carlo", "full"}
    estimation = mode in {"estimate", "full"}
    manifest = rows(MANIFEST)
    excluded = {
        entry["path"]
        for entry in manifest
        if entry["storage"] not in {"tree", "notebook", "git-history"}
    }
    checkpoint_dirs = {prefix.rstrip("/") for prefix in CHECKPOINTS.values()}
    tracked = None
    if (ROOT / ".git").exists():
        tracked = set(
            subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
            .decode("utf-8")
            .split("\0")
        )

    def ignore(directory: str, names: list[str]) -> set[str]:
        relative = Path(directory).relative_to(ROOT)
        name = relative.as_posix()
        skipped = {
            item
            for item in names
            if item == "__pycache__" or item.endswith((".tmp", ".log"))
        }
        skipped |= {item for item in names if (relative / item).as_posix() in excluded}
        skipped |= {
            item for item in names if (relative / item).as_posix() in checkpoint_dirs
        }
        if tracked is not None:
            skipped.update(
                item
                for item in names
                if (relative / item).as_posix() not in tracked
                and not (Path(directory) / item).is_dir()
            )
        if not supplemental and name == "data":
            skipped.update({"stage11b", "stage11b1", "stage12", "stage13"})
        if not supplemental and name == "results":
            skipped.update(
                {"11b", "11b1", "12_connectedness", "13_opec_shocks", "stage11a_ovx"}
            )
            if mode in {"verify", "original", "estimate", "monte-carlo", "full"}:
                skipped.discard("stage11a_ovx")
        if simulation and name == "results/14_simulation":
            skipped.update(SIMULATION_RESTART)
        if simulation and name == "results/10_statistical_strengthening":
            skipped.update(
                {"10_lr_bootstrap_replications.csv", "10_lr_bootstrap_fit_attempts.csv"}
            )
        if simulation and name == "data/stage14":
            skipped.add("contamination_events.csv")
        if (simulation or estimation) and name == "results":
            skipped.add("stage16")
        return skipped

    for folder in ("code", "data", "notebooks", "reports", "results"):
        shutil.copytree(ROOT / folder, work / folder, ignore=ignore)
    # Keep historical checkers' byte-level source digests portable across checkouts.
    for entry in manifest:
        target = work / entry["path"]
        if (
            entry["storage"] != "tree"
            or not entry["checkout_sha256"]
            or not target.is_file()
        ):
            continue
        if sha256(target) == entry["checkout_sha256"]:
            raw = target.read_bytes()
            normalized = raw.replace(b"\r\n", b"\n")
            if len(raw) < int(entry["bytes"]):
                normalized = normalized.replace(b"\n", b"\r\n")
            target.write_bytes(normalized)
            if sha256(target) != entry["sha256"]:
                raise ValueError(
                    f"Cannot restore archived text bytes for {entry['path']}"
                )
    if inputs:
        controlled_inputs(inputs, work)
    if not inputs:
        controlled_inputs(ROOT, work)


def run(work: Path, script: str, *args: str) -> None:
    env = os.environ.copy()
    for key in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        env.setdefault(key, "1")
    env["MPLBACKEND"] = "Agg"
    env["PYTHONUTF8"] = "1"
    print(f"Running {script} {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, script, *args], cwd=work, env=env, check=True)


def execute_notebooks(work: Path, pattern: str) -> None:
    # Notebook cells resolve relative paths from the repository root.
    from nbclient import NotebookClient
    import nbformat

    for path in sorted((work / "notebooks").glob(pattern)):
        print(f"Executing {path.name}", flush=True)
        notebook = nbformat.read(path, as_version=4)
        NotebookClient(
            notebook,
            kernel_name="python3",
            timeout=3600,
            resources={"metadata": {"path": str(work)}},
        ).execute()
        nbformat.write(notebook, path)


def estimate(work: Path, rscript: str) -> None:
    for script in (
        "stage14c/oil_models",
        "stage15/audit_forecasts",
        "stage15/conditional",
        "stage15/garch_control",
    ):
        run(work, f"code/{script}.py")
    run(work, "code/stage16/validate.py", "--stage", "standard", "--rscript", rscript)
    run(work, "code/stage16/estimate.py", "standard")
    run(work, "code/stage16/compare.py", "--standard")
    run(work, "code/stage16/validate.py", "--stage", "tvtp")
    for group in ("tvtp", "robustness", "refine"):
        run(work, "code/stage16/estimate.py", group)
    for script in ("compare", "recovery", "boundary_sensitivity"):
        run(work, f"code/stage16/{script}.py")


def monte_carlo(work: Path, workers: str) -> None:
    parallel = ("--workers", workers)
    run(work, "code/stage14/simulate.py", "outer", "--dgps", "A,B,B8,C,D,E", *parallel)
    run(work, "code/stage14/intervals.py", *parallel)
    run(
        work,
        "code/stage14/bootstrap.py",
        "--dgps",
        "A",
        "--outer-limit",
        "30",
        *parallel,
    )
    run(work, "code/stage14/bootstrap.py", "--dgps", "B,B8,C,D,E", *parallel)
    run(work, "code/stage14/summarize.py")
    run(work, "code/stage14/extend400.py", "--dgps", "A,B,B8,D,E", *parallel)
    run(work, "code/stage14/summarize400.py")
    run(work, "code/stage14/bootstrap_extension400.py", "--dgps", "B", *parallel)
    run(work, "code/stage14c/finish_b_bootstrap.py", *parallel)
    run(work, "code/stage14c/simulation_validation.py", "--target", "100", *parallel)
    run(work, "code/stage14c/t_null_bootstrap.py", "--draws", "99", *parallel)
    for stage in ("pilot", "main", "effects"):
        run(work, "code/stage16/bootstrap.py", stage, *parallel)


def verify(work: Path, workers: str) -> None:
    verify_or_restore(restore=True, destination_root=work)
    for script in (
        "independent_econometric_verification",
        "stage14/verify",
        "stage14/partial_bootstrap_manifest400",
        "stage14c/verify",
        "stage16/verify",
        "stage15/verify",
        "stage16/plot_figures",
    ):
        run(work, f"code/{script}.py")
    run(work, "code/stage14/verify400.py", "--workers", workers)
    report(work)


def supplementary(work: Path, stages: list[str], regenerate: bool) -> None:
    if "11b" in stages:
        # Stage 11B checks for changes to pre-existing files with git diff.
        subprocess.run(["git", "init", "-q"], cwd=work, check=True)
        subprocess.run(
            [
                "git",
                "-c",
                "core.autocrlf=false",
                "add",
                "--",
                "code",
                "notebooks",
                "data/raw",
                "data/processed",
                "results/tables",
            ],
            cwd=work,
            check=True,
        )
    failures = []
    for stage in stages:
        scripts = SUPPLEMENTARY[stage] if regenerate else ("verify",)
        try:
            for script in scripts:
                script, _, subcommand = script.partition(":")
                options = (subcommand,) if subcommand else ()
                if stage == "11a_ovx" and script == "verify":
                    original_code = work / "archival-source"
                    for entry in rows(
                        ROOT / "results/stage11a_ovx/11a_original_input_hashes.csv"
                    ):
                        path = entry["path"]
                        if path.startswith("code/"):
                            target = original_code / path
                            target.parent.mkdir(parents=True, exist_ok=True)
                            target.write_bytes(
                                subprocess.check_output(
                                    ["git", "show", f"{BASELINE}:{path}"],
                                    cwd=ROOT,
                                )
                            )
                    options = ("--original-code-root", str(original_code))
                run(work, f"code/stage{stage}/{script}.py", *options)
        except subprocess.CalledProcessError:
            failures.append(stage)
    if failures:
        raise RuntimeError(f"Supplementary commands failed for {', '.join(failures)}")


def execute(work: Path, args: argparse.Namespace) -> None:
    mode = args.mode
    if mode == "verify":
        verify_or_restore()
        report(ROOT)
    prepare(work, mode, args.inputs)
    if mode in {
        "verify",
        "original",
        "original-audit",
        "estimate",
        "monte-carlo",
        "full",
    }:
        required = work / "data/raw/VIXCLS.csv"
        if not required.is_file():
            raise FileNotFoundError(
                "data/raw/VIXCLS.csv is required. See DATA_AVAILABILITY.md and --inputs."
            )
    if mode == "smoke":
        run(work, "code/stage16/validate.py", "--stage", "tvtp")
        run(work, "code/stage14c/smoke.py")
    elif mode == "verify":
        verify(work, str(args.workers))
    elif mode == "figures":
        run(work, "code/stage16/plot_figures.py")
    elif mode == "tables":
        verify_or_restore(restore=True, groups=("stage16-fits",), destination_root=work)
        run(work, "code/stage16/compare.py")
    elif mode == "original":
        execute_notebooks(work, "0[1-7]_*.ipynb")
    elif mode == "original-audit":
        execute_notebooks(work, "09_*.ipynb")
    elif mode in {"estimate", "monte-carlo", "full"}:
        estimate(work, args.rscript)
        if mode in {"monte-carlo", "full"}:
            run(
                work,
                "code/stage10_statistical_strengthening.py",
                "bootstrap_parallel",
                "--target",
                "2000",
                "--workers",
                str(args.workers),
            )
            monte_carlo(work, str(args.workers))
        if mode == "full":
            for script in (
                "stage14c/verify",
                "stage14c/record_run",
                "stage16/verify",
                "stage16/plot_figures",
            ):
                run(work, f"code/{script}.py")
    else:
        supplementary(work, args.stage or list(SUPPLEMENTARY), mode == "supplementary")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument(
        "--workspace", type=Path, help="Empty work directory for generated files"
    )
    parser.add_argument(
        "--inputs", type=Path, help="Directory holding authorized snapshots"
    )
    parser.add_argument("--rscript", help="Path to Rscript with MSGARCH 2.51")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--stage", choices=list(SUPPLEMENTARY), action="append")
    args = parser.parse_args()
    if args.workers < 1 or (os.name == "nt" and args.workers > 61):
        parser.error("Choose a positive worker count supported by ProcessPoolExecutor")
    if args.mode in {"estimate", "monte-carlo", "full"}:
        rscript = shutil.which(args.rscript or "Rscript")
        if not rscript:
            parser.error(
                "This mode requires Rscript with MSGARCH 2.51, supplied via --rscript or PATH"
            )
        args.rscript = str(Path(rscript).resolve())
    if (
        args.mode not in {"smoke", "verify", "supplementary-verify"}
        and not args.workspace
    ):
        parser.error("Choose an empty --workspace for generated outputs")
    if args.inputs and not args.inputs.is_dir():
        parser.error("--inputs must point to a local directory")
    if args.workspace:
        if args.workspace.resolve().is_relative_to(ROOT):
            parser.error("Choose a work directory outside the research checkout")
        execute(args.workspace.resolve(), args)
    else:
        with tempfile.TemporaryDirectory(prefix="oil-thesis-") as directory:
            execute(Path(directory), args)


if __name__ == "__main__":
    main()
