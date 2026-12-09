"""Fit the missing Gaussian switching controls on the original Stage 22 dates."""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = {
    "MS-G": ("MS", ()),
    "MS-GARCH-G": ("MG", ()),
    "MS-G-GPR": ("MS", ("gpr",)),
    "MS-G-VIX": ("MS", ("vix",)),
    "MS-G-GPR-VIX": ("MS", ("gpr", "vix")),
    "MS-G-OVX": ("MS", ("ovx",)),
}


def atomic_json(path, data):
    scratch = path.with_suffix(".json.tmp")
    scratch.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(scratch, path)


def fit_cohort(repo, work, asset, h):
    sys.path.insert(0, str(repo / "code/stage22"))
    from benchmarks import exact_horizon
    from design22 import arrays, context, fit_point, Layout, panel, seed, sha256
    from experiment import data_dates, masks
    from fit_models import embed, haas
    from summarize import predict

    original = repo / f"data/stage22/jobs/{asset}_extended_{h}/paths.csv"
    original_hash = sha256(original)
    sample = pd.read_csv(original, usecols=["date", "origin", "target_end", "model", "actual"],
                         parse_dates=["date", "origin", "target_end"]).loc[lambda f: f.model.eq("GARCH-T")]
    frame = context(panel(asset), asset, "extended")
    train_mask, selected = masks(frame, h, year=2000)
    train = frame.loc[train_mask]
    dated = data_dates(frame, h, selected)
    pd.testing.assert_frame_equal(sample.drop(columns="model").reset_index(drop=True),
                                  dated[list(sample.columns.drop("model"))].reset_index(drop=True))
    path = work / f"{asset}_extended_{h}"
    path.mkdir(parents=True, exist_ok=True)
    for tag, (kind, terms) in MODELS.items():
        if terms and asset == "XLE":
            continue
        meta = path / f"{tag}.json"
        result = path / f"{tag}.csv"
        if meta.is_file():
            saved = json.loads(meta.read_bytes())
            assert saved["source_sha256"] == original_hash
            if saved["status"] == "valid":
                assert sha256(result) == saved["output_sha256"]
            continue
        layout = Layout(kind, terms, False)
        y, x, cuts, scale = arrays(train, terms)
        warm = []
        if terms:
            baseline = json.loads((path / "MS-G.json").read_bytes())
            if baseline["status"] == "valid":
                warm = [("constant", embed(np.asarray(baseline["theta"]), Layout("MS", (), False), layout))]
        random = seed("stage26", asset, "extended", h, tag)
        out = fit_point(layout, y, x, cuts, random, warm, grid=5)
        best = out["best"]
        details = dict(model=tag, asset=asset, horizon=h, n_train=len(train), source_sha256=original_hash,
                       first_training_date=train.date.min().isoformat(),
                       last_training_target=train[f"end_{h}"].max().isoformat(),
                       seed=random, terms=list(terms), scaling={key: list(v) for key, v in scale.items()},
                       n_attempts=len(out["attempts"]), n_valid_starts=sum(a["valid"] for a in out["attempts"]))
        if best is None:
            atomic_json(meta, dict(**details, status="no valid fit"))
            print(f"{asset} H{h} {tag}: no valid fit", flush=True)
            continue
        theta = np.asarray(best["theta"])
        state_frame, *_ = predict(layout, frame, theta, scale)
        evaluation = state_frame.loc[selected]
        mu, _, omega, alpha, beta = haas.unpack(layout.expanded(theta), layout.k)
        setup = dict(mu=mu, omega=omega, alpha=alpha, beta=beta,
                     probability=evaluation.state_prior.to_numpy(),
                     variance=evaluation[["variance_low", "variance_high"]].to_numpy(),
                     transitions=evaluation[["low_to_high", "high_to_high"]].to_numpy())
        np.testing.assert_allclose(exact_horizon(**setup, h=1), evaluation.second_moment, atol=1e-9, rtol=1e-11)
        values = exact_horizon(**setup, h=h)
        assert np.isfinite(values).all() and (values > 0).all()
        dated.assign(model=tag, group="benchmark", initialization="primary", prediction=values,
                     nls=evaluation.nls.to_numpy() if h == 1 else np.nan, asset=asset,
                     profile="extended", horizon=h, fit_cutoff=train[f"end_{h}"].max(),
                     output_type=np.where(dated.split.eq("training"), "fitted", "forecast")
                     ).to_csv(result, index=False, lineterminator="\n", float_format="%.15g")
        atomic_json(meta, dict(**details, status="valid", likelihood=best["ll"], theta=theta.tolist(),
                               boundary=best["boundary"], output_sha256=sha256(result)))
        print(f"{asset} H{h} {tag}: {len(values)} forecasts", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=3)
    opts = cli.parse_args()
    with ProcessPoolExecutor(opts.workers) as pool:
        jobs = [pool.submit(fit_cohort, opts.repo.resolve(), opts.out.resolve(), asset, h)
                for asset in ("Brent", "WTI", "XLE") for h in (1, 5, 20)]
        for job in as_completed(jobs):
            job.result()
