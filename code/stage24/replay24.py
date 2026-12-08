"""Run prior estimators in isolated, resumable work directories using pinned inputs."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


from baseline24 import AUTHORIZED, ROOT, capture, git, sha256
from research_artifacts import controlled_inputs, verify_or_restore

PY31214 = Path(
    os.environ.get(
        "THESIS_REPLAY_PYTHON", ROOT.parent / "master_thesis_python31214/python.exe"
    )
)
R_HOME = Path(
    os.environ.get("THESIS_MSGARCH_R_HOME", ROOT / ".venv-reproduction/r-conda")
)
RSCRIPT = R_HOME / "Scripts/Rscript.exe"
RUNS = Path(
    os.environ.get(
        "THESIS_REPLAY_WORKSPACE", ROOT.parent / "master_thesis_stage24_reproduction"
    )
).resolve()


def copy(work, path, source=ROOT):
    target = work / path
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / path, target)


def empty_start(work, mode, fresh, extras=()):
    if (work / ".prepared").exists():
        return
    roots = (
        "code",
        "data/raw",
        "data/processed",
        "notebooks",
        "reports/stage11a_ovx",
        "results/tables",
        "results/10_statistical_strengthening",
        "results/14_simulation",
        "results/14c_heavy_tail",
        "results/stage15",
    )
    if mode == "supplementary":
        roots += ("results/stage11a_ovx",)
    if mode == "tables":
        roots += ("results/stage16",)
    omitted = set(fresh)
    for path in git("ls-files", "--", *roots).splitlines():
        if path not in omitted and not path.startswith("code/stage24/"):
            copy(work, path)
    controlled_inputs(AUTHORIZED, work)
    for path in fresh:
        file = work / path
        if file.is_file():
            file.unlink()
    for path in extras:
        copy(work, path)
    (work / ".prepared").touch()


def scripts(work, commands, python=sys.executable, extra_env=None):
    env = os.environ | {
        key: "1"
        for key in (
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMBA_NUM_THREADS",
        )
    }
    env.update(MPLBACKEND="Agg", PYTHONUTF8="1")
    env.update(extra_env or {})
    for label, script, *args in commands:
        marker = work / f"{label}.complete"
        if marker.exists():
            continue
        log = work / f"{label}.log"
        print(f"{work.name}: executing {script} {' '.join(map(str, args))}", flush=True)
        with log.open("ab") as trace:
            trace.write(("\n" + str([script, *args]) + "\n").encode())
            subprocess.run(
                [str(python), script, *map(str, args)],
                cwd=work,
                env=env,
                stdout=trace,
                stderr=subprocess.STDOUT,
                check=True,
            )
        marker.touch()
        print(f"{work.name}: completed {label}", flush=True)


def expanded(work, workers):
    empty_start(
        work,
        "estimate",
        (
            "results/10_statistical_strengthening/10_lr_bootstrap_replications.csv",
            "results/10_statistical_strengthening/10_lr_bootstrap_fit_attempts.csv",
        ),
    )
    scripts(
        work,
        [
            (
                "draws",
                "code/stage10_statistical_strengthening.py",
                "bootstrap_parallel",
                "--target",
                2000,
                "--workers",
                workers,
            )
        ],
        python=PY31214,
    )


def ovx(work, workers):
    empty_start(work, "supplementary", ())
    assert (
        sha256(work / "results/stage11a_ovx/11a_ovx_fred_download.csv")
        == capture()["authorized"]["results/stage11a_ovx/11a_ovx_fred_download.csv"]
    )
    if not (work / ".git").exists():
        subprocess.run(["git", "init", "-q", str(work)], check=True)
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=Replay",
                "-c",
                "user.email=replay@localhost",
                "commit",
                "-q",
                "--allow-empty",
                "-m",
                "Isolated Stage 11A reconstruction",
            ],
            cwd=work,
            check=True,
        )
    steps = [
        ("prepare", "code/stage11a_ovx/analysis.py", "prepare"),
        ("main", "code/stage11a_ovx/analysis.py", "main"),
        ("robustness", "code/stage11a_ovx/analysis.py", "robustness"),
        ("diagnostics", "code/stage11a_ovx/diagnostics.py"),
        ("bootstrap-diagnostics", "code/stage11a_ovx/bootstrap_diagnostics.py"),
    ]
    scripts(work, steps, python=PY31214)


def ovx_bootstrap(work, workers):
    if not (RUNS / "ovx" / "prepare.complete").exists():
        raise RuntimeError("Run the pinned OVX reconstruction first.")
    folder = "results/stage11a_ovx"
    if not (work / ".prepared").exists():
        copy(work, "code/stage10_statistical_strengthening.py")
        for path in (ROOT / "code/stage11a_ovx").glob("*.py"):
            copy(work, path.relative_to(ROOT))
        for path in (ROOT / "code").glob("*.py"):
            copy(work, path.relative_to(ROOT))
        for oil in ("brent", "wti"):
            for name in ("matched_sample", "scaling", "parameters", "nested_lr"):
                copy(
                    work,
                    f"{folder}/11a_{oil}_{name}.csv",
                    RUNS / "ovx" if name == "matched_sample" else ROOT,
                )
        (work / ".prepared").touch()
    for oil in ("brent", "wti"):
        file = f"{folder}/11a_{oil}_model_fit.csv"
        if not (work / file).exists():
            copy(work, file)
    commands = [
        (
            f"{oil}-{pair}",
            "code/stage11a_ovx/bootstrap.py",
            oil,
            pair,
            "--target",
            target,
            "--workers",
            workers,
            "--batch",
            batch,
        )
        for oil, pair, target, batch in (
            ("brent", "H6", 2000, 20),
            ("brent", "H7", 2052, 36),
            ("wti", "H6", 2060, 20),
            ("wti", "H7", 2020, 20),
        )
    ]
    scripts(work, commands, python=PY31214)


def gdelt(work, workers):
    if not (work / ".prepared").exists():
        files = [
            *[
                p.relative_to(ROOT)
                for stage in ("stage11b", "stage11b1")
                for p in (ROOT / "code" / stage).glob("*.py")
            ],
            *[p.relative_to(ROOT) for p in (ROOT / "data/stage11b1").glob("*.csv")],
            "results/11b/model_predictions.csv",
            "results/11b1/model_predictions.csv",
            "results/11b1/historical_source_coverage.csv",
            "results/11b1/listed_missing_retry.csv",
            "data/stage11b1/representative_month_manifest.csv",
        ]
        for path in files:
            copy(work, path)
        for directory in ("full_months", "complement_archive"):
            for path in (ROOT / "data/stage11b1" / directory).glob("*"):
                if path.is_file():
                    copy(work, path.relative_to(ROOT))
        (work / ".prepared").touch()
    scripts(
        work,
        [
            (name, f"code/stage11b1/{name}.py")
            for name in (
                "secondary",
                "conditional",
                "compare_baseline",
                "compare_measurement",
            )
        ],
    )


def pilot(work, workers):
    folder = "results/14_simulation"
    empty_start(
        work,
        "monte-carlo",
        tuple(
            f"{folder}/{name}"
            for name in (
                "monte_carlo_replications.csv",
                "optimizer_diagnostics.csv",
                "interval_replications.csv",
            )
        ),
    )
    scripts(
        work,
        [
            ("validation", "code/stage14/simulate.py", "validate"),
            (
                "outer",
                "code/stage14/simulate.py",
                "outer",
                "--dgps",
                "A,B,B8,C,D,E",
                "--workers",
                workers,
            ),
            (
                "intervals",
                "code/stage14/intervals.py",
                "--dgps",
                "A,B,D,E",
                "--workers",
                workers,
            ),
        ],
        python=PY31214,
    )


def extension(work, workers):
    folder = "results/14_simulation"
    empty_start(
        work,
        "estimate",
        (),
        tuple(
            f"{folder}/{name}"
            for name in (
                "monte_carlo_replications.csv",
                "interval_replications.csv",
                "bootstrap_test_results.csv",
            )
        ),
    )
    scripts(
        work,
        [
            (
                "outer",
                "code/stage14/extend400.py",
                "--dgps",
                "A,B,B8,D,E",
                "--workers",
                workers,
            ),
            ("summary", "code/stage14/summarize400.py"),
        ],
        python=PY31214,
    )


def nested(work, workers):
    folder = "results/14_simulation"
    empty_start(
        work,
        "estimate",
        (f"{folder}/bootstrap_test_results.csv",),
        (f"{folder}/monte_carlo_replications.csv",),
    )
    scripts(
        work,
        [
            (
                "passed-pilot",
                "code/stage14/bootstrap.py",
                "--dgps",
                "B,B8,C,D,E",
                "--workers",
                workers,
            ),
            (
                "B-extension",
                "code/stage14/bootstrap_extension400.py",
                "--dgps",
                "B",
                "--workers",
                workers,
            ),
            ("B-finish", "code/stage14c/finish_b_bootstrap.py", "--workers", workers),
            (
                "A-pilot",
                "code/stage14/bootstrap.py",
                "--dgps",
                "A",
                "--outer-limit",
                30,
                "--workers",
                workers,
            ),
        ],
        python=PY31214,
    )


def heavy_tail(work, workers):
    empty_start(
        work, "estimate", (), ("results/14_simulation/outer_replications_400.csv",)
    )
    env = {
        "PYTHONPATH": os.environ.get(
            "THESIS_STAGE14C_NUMPY", str(ROOT / ".venv-reproduction/stage14c-numpy")
        )
    }
    scripts(
        work,
        [
            ("empirical", "code/stage14c/oil_models.py"),
            (
                "estimator-simulation",
                "code/stage14c/simulation_validation.py",
                "--target",
                100,
                "--workers",
                workers,
            ),
            (
                "null-bootstrap",
                "code/stage14c/t_null_bootstrap.py",
                "--draws",
                99,
                "--workers",
                workers,
            ),
        ],
        python=PY31214,
        extra_env=env,
    )


def r_environment():
    return os.environ | {
        "PATH": str(R_HOME / "Library/bin") + os.pathsep + os.environ["PATH"],
        "R_LIBS_USER": str(R_HOME / "lib/R/library"),
    }


def state_variance_reference(work):
    output = work / "variance_reference.csv"
    if not output.is_file():
        subprocess.run(
            [
                str(RSCRIPT),
                str(ROOT / "code/stage24/reference_variance.R"),
                str(work / "results/stage16/msgarch_fixture.csv"),
                str(output),
            ],
            check=True,
            env=r_environment(),
        )
    return output


def haas(work, workers):
    empty_start(work, "tables", ())
    if not (work / "fits-restored.complete").exists():
        verify_or_restore(restore=True, groups=("stage16-fits",), destination_root=work)
        (work / "fits-restored.complete").touch()
    assert RSCRIPT.is_file()
    env = {
        "PATH": str(R_HOME / "Library/bin") + os.pathsep + os.environ["PATH"],
        "R_LIBS_USER": str(R_HOME / "lib/R/library"),
    }
    scripts(
        work,
        [
            (
                "standard",
                "code/stage16/validate.py",
                "--stage",
                "standard",
                "--rscript",
                RSCRIPT,
            ),
            ("tvtp", "code/stage16/validate.py", "--stage", "tvtp"),
            ("recovery", "code/stage16/recovery.py"),
            ("boundary", "code/stage16/boundary_sensitivity.py"),
            *[
                (part, "code/stage16/bootstrap.py", part, "--workers", workers)
                for part in ("pilot", "main", "effects")
            ],
        ],
        python=PY31214,
        extra_env=env,
    )


def main():
    choices = dict(
        expanded=expanded,
        ovx=ovx,
        ovx_bootstrap=ovx_bootstrap,
        gdelt=gdelt,
        pilot=pilot,
        extension=extension,
        nested=nested,
        heavy_tail=heavy_tail,
        haas=haas,
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("family", choices=choices)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    capture()
    work = RUNS / args.family
    work.mkdir(parents=True, exist_ok=True)
    choices[args.family](work, args.workers)


if __name__ == "__main__":
    main()
