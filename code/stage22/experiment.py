"""Chronological tuning, frozen fits and matched forecast groups."""

import argparse
import concurrent.futures
import json

from learn import CONFIGS, MODELS, fingerprint, run, save_fitted, versions
from benchmarks import matched, qlike
from design22 import (
    FLOOR,
    HORIZONS,
    LOCAL,
    MARKETS,
    OUT,
    SEEDS,
    context,
    folds,
    group_names,
    jwrite,
    panel,
    seed,
    sha256,
    source_hashes,
    specs,
)

import numpy as np
import pandas as pd


def masks(frame, horizon, length=60, year=2000):
    eligible = (
        frame[f"target_{horizon}"].notna()
        & frame.run_length.ge(length)
        & frame.ewma.notna()
    )
    dates = frame.date.dt.year.ge(year)
    train = eligible & frame.split.eq("training") & dates
    evaluate = eligible & dates
    return train.to_numpy(), evaluate.to_numpy()


def tune(frame, columns, train, h, tag, primary, asset, profile):
    candidates = []
    curves = []
    years = (2009, 2012, 2015) if profile == "history" else (2013, 2014, 2015)
    structure = list(folds(frame, h, years))
    for index, config in enumerate(CONFIGS[tag]):
        trial = []
        epochs = []
        for year, fit, held in structure:
            fit = fit & train
            held = held & train
            key = dict(
                asset=asset,
                profile=profile,
                horizon=h,
                group=primary,
                model=tag,
                candidate=index,
                fold=year,
                n_fit=int(fit.sum()),
                n_held=int(held.sum()),
                configuration=json.dumps(config, sort_keys=True),
            )
            if fit.sum() < 200 or held.sum() < 45:
                row = dict(**key, status="insufficient chronology")
            else:
                try:
                    pred, _, meta, curve = run(
                        tag, config, frame, columns, fit, held, h, tuning=True
                    )
                    loss = qlike(frame.loc[held, f"target_{h}"].to_numpy(), pred)
                    trial.append(loss)
                    epochs.append(meta["steps"])
                    row = dict(
                        **key,
                        status="valid",
                        qlike=loss,
                        steps=meta["steps"],
                        seconds=meta["seconds"],
                    )
                    curves.extend(
                        dict(
                            **{k: v for k, v in key.items() if k != "configuration"},
                            step=i,
                            fit_qlike=a,
                            fold_qlike=b,
                        )
                        for i, a, b in curve
                    )
                except (ValueError, RuntimeError) as error:
                    row = dict(**key, status=f"failed: {error}")
            candidates.append(row)
        if len(trial) == len(structure):
            yield (float(np.mean(trial)), index, int(np.median(epochs))), None, None
    yield None, candidates, curves


def tune_profile(frame, train, h, asset, profile, columns):
    selected, records, curves = {}, [], []
    primary = "F0" if profile == "history" else "F1"
    for kind in MODELS:
        work = list(
            tune(frame, columns[primary], train, h, kind, primary, asset, profile)
        )
        viable = [key for key, _, _ in work if key is not None]
        if not viable:
            statuses = work[-1][1]
            raise RuntimeError(
                f"No valid tuning candidate {asset} {profile} {h} {kind}: {statuses}"
            )
        loss, chosen, epochs = min(viable)
        selected[kind] = dict(candidate=chosen, steps=epochs, fold_qlike=loss)
        records.extend(
            dict(**row, selected=row["candidate"] == chosen) for row in work[-1][1]
        )
        curves.extend(
            dict(**row, selected=row["candidate"] == chosen) for row in work[-1][2]
        )
    return selected, records, curves


def data_path(asset, profile, h):
    return LOCAL / "jobs" / f"{asset.replace(' ', '_')}_{profile}_{h}"


def experiment_id(frame, asset, profile, h, train, eligible):
    sets = specs(asset)
    groups = group_names(asset, profile)
    columns = tuple(sorted({term for key in groups for term in sets[key]}))
    identity = dict(
        **versions(),
        inputs=source_hashes(),
        garch_feature_sha256=sha256(LOCAL / "chronological_garch.csv"),
    )
    return fingerprint(
        frame, columns, train, eligible, h, profile, CONFIGS, SEEDS, identity
    )


def data_dates(frame, h, mask):
    rows = frame.loc[
        mask,
        ["date", "origin", "native_row", "segment", "split", f"end_{h}", f"target_{h}"],
    ].copy()
    return rows.rename(
        columns={f"end_{h}": "target_end", f"target_{h}": "actual"}
    ).reset_index(drop=True)


def combined_screen(frame, asset, h, train, selected, columns):
    trials = []
    config = CONFIGS["XGBoost"][selected["XGBoost"]["candidate"]]
    for year, fit, held in folds(frame, h):
        fit = fit & train
        held = held & train
        losses = {}
        for group in ("F5", "F6-prod", "F6-tci"):
            prediction, _, information, _ = run(
                "XGBoost", config, frame, columns[group], fit, held, h
            )
            losses[group] = qlike(frame.loc[held, f"target_{h}"], prediction)
            trials.append(
                dict(
                    asset=asset,
                    profile="combined",
                    horizon=h,
                    model="XGBoost",
                    group=group,
                    fold=year,
                    status="valid",
                    qlike=losses[group],
                    n_fit=int(fit.sum()),
                    n_held=int(held.sum()),
                    seconds=information["seconds"],
                )
            )
    estimates = pd.DataFrame(trials).groupby("group").qlike.mean()
    candidate = estimates.loc[["F6-prod", "F6-tci"]].idxmin()
    group = candidate if estimates[candidate] < estimates["F5"] - 0.002 else None
    return group, [
        dict(**row, candidate=row["group"], selected=row["group"] == group)
        for row in trials
    ]


def timespan(frame, mask, h):
    data = frame.loc[mask]
    return dict(
        n=len(data),
        first_origin=data.origin.min(),
        last_origin=data.origin.max(),
        first_target=data.date.min(),
        last_target=data[f"end_{h}"].max(),
        segments=data.segment.nunique(),
    )


def one(job):
    asset, profile, h = job
    frame = context(panel(asset), asset, profile)
    start = 2012 if profile == "recent" else 2000
    train, eligible = masks(frame, h, year=start)
    groups = group_names(asset, profile)
    columns = specs(asset)
    path = data_path(asset, profile, h)
    path.mkdir(parents=True, exist_ok=True)
    identity = experiment_id(frame, asset, profile, h, train, eligible)
    meta = path / "run.json"
    if (
        meta.exists()
        and json.loads(meta.read_bytes())["fingerprint"] == identity
        and (path / "paths.csv").exists()
    ):
        return f"{asset} {profile} {h} already verified for this fingerprint"
    if profile in ("extended", "history"):
        config, trials, curves = tune_profile(frame, train, h, asset, profile, columns)
    else:
        main = json.loads((data_path(asset, "extended", h) / "run.json").read_bytes())
        config, trials, curves = main["selected"], [], []
    if profile == "combined":
        chosen, trials = combined_screen(frame, asset, h, train, config, columns)
        groups = ("F5", chosen) if chosen else ("F5",)
    if profile == "recent":
        groups = ("F4", "F5")
    started = dict(asset=asset, profile=profile, horizon=h)
    stamps = []
    for split in ("training", "validation", "later"):
        stamps.append(
            dict(
                **started,
                split=split,
                **timespan(frame, eligible & frame.split.eq(split), h),
            )
        )
    folds_rows = []
    if profile in ("extended", "history"):
        for label, learn, hold in folds(
            frame, h, (2009, 2012, 2015) if profile == "history" else (2013, 2014, 2015)
        ):
            for kind, sel in (("fit", learn & train), ("holdout", hold & train)):
                folds_rows.append(
                    dict(**started, fold=label, role=kind, **timespan(frame, sel, h))
                )
    dated = data_dates(frame, h, eligible)
    outputs = []
    final = []
    econ = []
    importance = []
    if profile in ("extended", "history"):
        benchmarks, specifications = matched(
            asset, profile, h, frame, train, eligible, columns
        )
        for tag, (values, nls) in benchmarks.items():
            outputs.append(
                dated.assign(
                    model=tag,
                    group="benchmark",
                    initialization="primary",
                    prediction=values,
                    nls=nls if nls is not None else np.nan,
                )
            )
        econ = [dict(**started, **row) for row in specifications]
    for group in groups:
        kinds = (
            (*MODELS, "Ridge") if profile in ("extended", "history") else ("XGBoost",)
        )
        if asset == "XLE" and profile == "extended" and h == 5 and group == "F1":
            kinds = (*kinds, "XGBoost-log")
        for kind in kinds:
            use = "XGBoost" if kind == "XGBoost-log" else kind
            selection = config.get(use, {})
            settings = CONFIGS[use][selection["candidate"]] if selection else {}
            epochs = selection.get("steps")
            seeds = SEEDS if kind in {"RNN", "LSTM"} else SEEDS[:1]
            figures = []
            for initialization in seeds:
                values, model, item, _ = run(
                    kind,
                    settings,
                    frame,
                    columns[group],
                    train,
                    eligible,
                    h,
                    initialization,
                    epochs=epochs,
                )
                tag = f"{kind}_{group}_{initialization}"
                save_fitted(
                    path.name, tag, model, item.copy(), identity, columns[group]
                )
                figures.append(values)
                if len(seeds) > 1:
                    outputs.append(
                        dated.assign(
                            model=kind,
                            group=group,
                            initialization=str(initialization),
                            prediction=values,
                            nls=np.nan,
                        )
                    )
                final.append(
                    dict(
                        **started,
                        group=group,
                        model=kind,
                        seed=initialization,
                        fit_cutoff=frame.loc[train, f"end_{h}"].max(),
                        n_train=int(train.sum()),
                        status="valid",
                        steps=item["steps"],
                        model_size=item["size"],
                        fit_seconds=item["seconds"],
                        target_scale=item["scale"],
                        correction=item["correction"],
                        at_floor=int(np.sum(values <= FLOOR)),
                        configuration=json.dumps(settings, sort_keys=True),
                        features=" | ".join(columns[group]),
                        fingerprint=identity,
                    )
                )
                if kind == "XGBoost" and profile == "extended":
                    gain = model.get_score(importance_type="total_gain")
                    weight = model.get_score(importance_type="weight")
                    importance.extend(
                        dict(
                            **started,
                            group=group,
                            feature=col,
                            total_gain=gain.get(f"f{i}", 0),
                            split_count=weight.get(f"f{i}", 0),
                        )
                        for i, col in enumerate(columns[group])
                    )
                    if group in ("F1", "F5"):
                        from learn import design
                        import xgboost as xgb

                        matrix, *_ = design(frame, columns[group], train)
                        rows = np.flatnonzero(eligible & frame.split.eq("validation"))
                        actual = frame.loc[rows, f"target_{h}"].to_numpy()
                        initial_score = qlike(
                            actual, values[dated.split.eq("validation")]
                        )
                        # Permute intact 20-observation blocks within each validation segment.
                        keep = [
                            i
                            for i, c in enumerate(columns[group])
                            if c in ("vix", "ovx", "gpr") or c.endswith("state_prior")
                        ]
                        for i in keep:
                            shifts = []
                            for replicate in range(8):
                                edited = matrix[rows].copy()
                                rng = np.random.default_rng(
                                    seed("importance", asset, h, group, i, replicate)
                                )
                                for span in np.split(
                                    np.arange(len(rows)),
                                    np.flatnonzero(np.diff(rows) != 1) + 1,
                                ):
                                    full = len(span) // 20
                                    if full >= 2:
                                        blocks = span[: full * 20].reshape(full, 20)
                                        edited[blocks.flatten(), i] = matrix[
                                            rows[
                                                blocks[rng.permutation(full)].flatten()
                                            ],
                                            i,
                                        ]
                                predictions = np.maximum(
                                    np.exp(
                                        model.predict(
                                            xgb.DMatrix(edited, nthread=1),
                                            output_margin=True,
                                        ).astype(float)
                                    )
                                    * item["scale"],
                                    FLOOR,
                                )
                                shifts.append(
                                    qlike(actual, predictions) - initial_score
                                )
                            for record in importance[-len(columns[group]) :]:
                                if record["feature"] == columns[group][i]:
                                    record["validation_block20_delta"] = float(
                                        np.mean(shifts)
                                    )
                                    record["validation_replicates"] = len(shifts)
            values = np.mean(figures, axis=0)
            outputs.append(
                dated.assign(
                    model=kind,
                    group=group,
                    initialization="primary",
                    prediction=values,
                    nls=np.nan,
                )
            )
    result = pd.concat(outputs, ignore_index=True)
    result["asset"], result["profile"], result["horizon"] = asset, profile, h
    result["output_type"] = np.where(
        result.split.eq("training"), "fitted", "sequential"
    )
    result["fit_cutoff"] = frame.loc[train, f"end_{h}"].max()
    result.to_csv(
        path / "paths.csv", index=False, lineterminator="\n", float_format="%.16g"
    )
    for name, rows in (
        ("tuning", trials),
        ("curves", curves),
        ("folds", folds_rows),
        ("final", final),
        ("coverage", stamps),
        ("econometric", econ),
        ("importance", importance),
    ):
        if rows:
            pd.DataFrame(rows).to_csv(
                path / f"{name}.csv",
                index=False,
                lineterminator="\n",
                float_format="%.12g",
            )
    (path / "run.tmp").write_text(
        json.dumps(dict(fingerprint=identity, selected=config), indent=2),
        encoding="utf-8",
    )
    (path / "run.tmp").replace(meta)
    return f"{asset} {profile} H={h} observations {int(train.sum())}/{int(eligible.sum())}; {len(final)} fitted learning configurations"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["main", "secondary"])
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.phase == "main":
        jobs = [
            (asset, profile, h)
            for asset in MARKETS
            for profile in ("extended", "history")
            for h in HORIZONS
        ]
        jobs += [("XLE NAV", "extended", h) for h in (1, 5)]
    else:
        jobs = [
            (asset, profile, 5)
            for asset in MARKETS
            for profile in ("F2-production", "F3", "combined")
        ]
        jobs += [
            (asset, profile, 1)
            for asset in ("Brent", "WTI")
            for profile in ("F2-inventory", "F2-spread")
        ]
        jobs.append(("XLE", "recent", 5))
    OUT.mkdir(exist_ok=True, parents=True)
    jwrite("environment", versions())
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(one, job): job for job in jobs}
        for future in concurrent.futures.as_completed(futures):
            print(future.result(), flush=True)


if __name__ == "__main__":
    main()
