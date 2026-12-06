"""Fit the focused Stage 20 grid using the Stage 19 optimizer and Stage 16 model."""

import argparse
import concurrent.futures
import hashlib
import json
import os
from dataclasses import dataclass
from functools import lru_cache

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

from prepare import LOCAL, OILS, ROOT, SEED, save_json
from fit_models import Layout, arrays, code_fingerprint, embed, fit_point

V = ("vix",)
VO = (*V, "ovx")
GV = (*V, "gpr")
BOTH = ("MS", "MG")


@dataclass(frozen=True)
class Case:
    name: str
    predictors: tuple
    specs: tuple
    kinds: tuple = BOTH
    families: tuple = ("T",)
    year: int = 2000
    benchmark: bool = False


CASES = (
    Case("total", (*GV, "s"),
         (("C", ()), ("V", V), ("GV", GV), ("VS", (*V, "s")), ("GVS", (*GV, "s"))),
         families=("T", "G"), benchmark=True),
    Case("ovx", (*VO, "s"), (("C", ()), ("V", V), ("VO", VO), ("VOS", (*VO, "s"))),
         families=("T", "G"), benchmark=True),
    Case("directional", (*V, "s", "received"),
         (("V", V), ("VS", (*V, "s")), ("VR", (*V, "received")), ("VSR", (*V, "s", "received")))),
    Case("directional_ovx", (*VO, "s", "received"),
         (("VO", VO), ("VOS", (*VO, "s")), ("VOR", (*VO, "received")), ("VOSR", (*VO, "s", "received")))),
    Case("external", (*V, "s", "external"),
         (("V", V), ("VS", (*V, "s")), ("VE", (*V, "external")))),
    Case("external_ovx", (*VO, "s", "external"),
         (("VO", VO), ("VOS", (*VO, "s")), ("VOE", (*VO, "external")))),
    Case("four", (*V, "four"), (("V", V), ("V4", (*V, "four")))),
    Case("four_matched", (*V, "s", "four_matched"),
         (("V", V), ("VS", (*V, "s")), ("V4", (*V, "four_matched")))),
    Case("four_ovx", (*VO, "s", "four_matched"),
         (("VO", VO), ("VOS", (*VO, "s")), ("VO4", (*VO, "four_matched")))),
    Case("own", (*VO, "own", "s", "received", "external"),
         (("VOT", (*VO, "own")), ("VOTS", (*VO, "own", "s")),
          ("VOTR", (*VO, "own", "received")), ("VOTE", (*VO, "own", "external")))),
    Case("production", (*VO, "production", "s"),
         (("VO", VO), ("VOP", (*VO, "production")), ("VOS", (*VO, "s")),
          ("VOPS", (*VO, "production", "s")))),
    Case("start2008", (*VO, "s"), (("VO", VO), ("VOS", (*VO, "s"))), year=2008),
    *(
        Case(name, (*V, "s", name), (("V", V), ("VS", (*V, "s")), ("VA", (*V, name))),
             kinds=("MS",) if name != "lag" else BOTH)
        for name in ("lag", "squared", "short126", "long500")
    ),
)
BY_CASE = {case.name: case for case in CASES}
PRIMARY = tuple((oil, kind) for oil in OILS for kind in BOTH)


def model_id(kind, tag, family):
    return f"S20-{kind}-{tag}-{family}"


@lru_cache(maxsize=1)
def panels():
    frame = pd.read_csv(LOCAL / "connectedness_predictors.csv", parse_dates=["date", "origin"], float_precision="round_trip")
    return {oil: group.reset_index(drop=True) for oil, group in frame.groupby("market")}


def sample(oil, case):
    base = panels()[oil]
    keep = base[list(case.predictors)].notna().all(axis=1) & base.date.dt.year.ge(case.year)
    frame = base.loc[keep].copy()
    frame["segment"] = (frame.native_row.diff().ne(1) | frame.origin.ne(frame.date.shift())).cumsum()
    return frame.reset_index(drop=True)


@lru_cache(maxsize=1)
def engine_stamp():
    sources = (
        "code/stage20/prepare.py", "code/stage20/fit.py", "code/stage18/spillovers.py",
        "code/stage18/analyze.py", "code/stage12/connectedness.py",
    )
    return {
        "source": {relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() for relative in sources},
        "engines": code_fingerprint(),
        "seed": SEED,
    }


def fingerprint(layout, train, y, x, cuts, scale):
    """Include values, native dates, transitions, breaks and all optimizer settings."""
    digest = hashlib.sha256(json.dumps(
        [engine_stamp(), layout.kind, layout.terms, layout.student, scale, "four starts plus nested seeds"],
        sort_keys=True,
    ).encode())
    for data in (train.date.astype("int64").to_numpy(), train.origin.astype("int64").to_numpy(), y, x, cuts):
        digest.update(np.asarray(data.shape, dtype=np.int64).tobytes())
        digest.update(data.tobytes())
    return digest.hexdigest()


def job_path(oil, kind, family):
    return LOCAL / "jobs" / f"{oil}_{kind}_{family}.json"


def fetch(item):
    return json.loads((LOCAL / "fits" / f"{item['cache']}.json").read_bytes())


def fit_job(key):
    oil, kind, family = key
    output = []
    for case in CASES:
        benchmark = kind == "GARCH"
        if family not in case.families or (not benchmark and kind not in case.kinds) or (benchmark and not case.benchmark):
            continue
        frame = sample(oil, case)
        train = frame.loc[frame.split.eq("training")]
        previous = []
        specifications = (("GARCH", ()),) if benchmark else case.specs
        for tag, terms in specifications:
            row = dict(market=oil, sample=case.name, kind=kind, tag=tag, family=family,
                       model=model_id(kind, tag, family), terms=terms, train_n=len(train), status="infeasible")
            output.append(row)
            if len(train) < 150 or any(train[t].std(ddof=0) < 1e-12 for t in terms):
                continue
            layout = Layout(kind, terms, family == "T")
            y, x, cuts, scaling = arrays(train, terms)
            cache = fingerprint(layout, train, y, x, cuts, scaling)
            path = LOCAL / "fits" / f"{cache}.json"
            warm = [
                (f"embedded_{old_tag}", embed(np.asarray(old_best["theta"]), old, layout))
                for old_tag, old, old_best in previous
                if set(old.terms) < set(layout.terms)
            ]
            minimum = max(
                (old_best["ll"] for _, old, old_best in previous if set(old.terms) < set(layout.terms)),
                default=-np.inf,
            )
            result = json.loads(path.read_bytes()) if path.exists() else None
            if result is None or (
                result["best"] is not None and result["best"]["ll"] < minimum - 0.0005
            ):
                fit = fit_point(layout, y, x, cuts, [SEED, int(cache[:8], 16)], warm, 4)
                result = dict(fingerprint=cache, scaling=scaling, parents=[name for name, _ in warm], **fit)
                save_json(path, result)
            best = result["best"]
            status = "valid" if best else "no converged solution"
            if best:
                previous.append((tag, layout, best))
                if best["ll"] < minimum - 0.001:
                    status = "unresolved nesting"
            row.update(status=status, cache=cache)
        print(oil, kind, family, case.name, [row["status"] for row in output[-len(specifications):]], flush=True)
    save_json(job_path(*key), output)
    return len(output)


def items():
    return [row for oil in OILS for kind in (*BOTH, "GARCH") for family in ("T", "G")
            for row in json.loads(job_path(oil, kind, family).read_bytes())]


def run(workers):
    for folder in ("fits", "jobs"):
        (LOCAL / folder).mkdir(exist_ok=True)
    tasks = [(oil, kind, family) for kind in ("MG", "MS", "GARCH") for family in ("T", "G") for oil in OILS]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        print(f"{sum(pool.map(fit_job, tasks))} fitted model cells", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    run(parser.parse_args().workers)
