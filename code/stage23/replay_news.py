"""Replay the archived GDELT measurement and quarterly stress forecasts offline."""

import importlib.util
import shutil
import tempfile

import numpy as np
import pandas as pd

from inputs23 import LOCAL, ROOT, save, sha256
from integrity import AUTHORIZED


def module(stage, file, name):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / f"code/{stage}/{file}.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run():
    rows = []
    with tempfile.TemporaryDirectory(dir=LOCAL) as scratch:
        from pathlib import Path

        scratch = Path(scratch)
        data, output = scratch / "data", scratch / "out"
        data.mkdir()
        output.mkdir()
        training_root = scratch / "training"
        manifest = pd.read_csv(ROOT / "docs/baseline-artifacts.csv").set_index("path")
        for file in (
            "data/raw/VIXCLS.csv",
            "results/stage11a_ovx/11a_ovx_fred_download.csv",
            "data/processed/01_brent_max.csv",
            "data/processed/01_wti_price_return_audit.csv",
        ):
            installed = ROOT / file
            if manifest.loc[file, "storage"] == "controlled-input":
                installed = AUTHORIZED / file
                assert sha256(installed) == manifest.loc[file, "sha256"], file
            destination = training_root / file
            destination.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(installed, destination)
        original = module("stage11b", "build_features", "original_features")
        original.DATA, original.OUT = data, output
        original.main()
        corrected = module(
            "stage11b1", "build_corrected_features", "corrected_features"
        )
        corrected.DATA, corrected.OUT = data, output
        corrected.main()
        for stage, short, feature in (
            ("stage11b", "11b", "daily_news_features"),
            ("stage11b1", "11b1", "corrected_news_features"),
        ):
            previous = ROOT / f"data/{stage}"
            new = pd.read_csv(data / f"{feature}.csv")
            old = pd.read_csv(previous / f"{feature}.csv")
            pd.testing.assert_frame_equal(
                new, old, rtol=2e-10, atol=1e-10, check_dtype=False
            )
            if short == "11b1":
                # Independently check the rate construction from the rebuilt counts.
                good = new.complete_eight_window_day
                np.testing.assert_array_equal(good, new.windows_ok.eq(8))
                daily = (
                    new.conflict_count_sampled.div(new.all_events_sampled)
                    .mul(1000)
                    .where(good)
                )
                np.testing.assert_allclose(daily, new.conflict_rate_1d, atol=1e-8)
                for i in np.flatnonzero(new.threat_rate_7d.notna()):
                    seven = new.iloc[i - 6 : i + 1]
                    assert len(seven) == 7 and seven.complete_eight_window_day.all()
                    np.testing.assert_allclose(
                        new.threat_rate_7d.iat[i],
                        1000
                        * seven.threat_count_sampled.sum()
                        / seven.all_events_sampled.sum(),
                        atol=1e-8,
                    )
            for oil in ("brent", "wti"):
                shutil.copyfile(
                    previous / f"{oil}_stress_targets.csv",
                    data / f"{oil}_stress_targets.csv",
                )
            if short == "11b":
                train = module(stage, "train_forecast", "original_train")
                train.ROOT = training_root
            else:
                train = module(stage, "train", "corrected_train")
                train.base.ROOT = training_root
                # The inherited trainer records the complement archive size via this path.
                shutil.copytree(
                    previous / "complement_archive",
                    data / "complement_archive",
                    ignore=shutil.ignore_patterns("*.gz"),
                )
            train.DATA, train.OUT = data, output
            train.main()
            compare(output, new, stage, short, feature, rows)
    save(classification_metrics(pd.DataFrame(rows)), "gdelt_replay")


def compare(output, features, stage, short, feature, rows):
    reference = ROOT / f"results/{short}"
    keys = ["oil", "case", "split", "model", "forecast_date"]
    rebuild, old = [
        pd.read_csv(path / "model_predictions.csv")
        .sort_values(keys)
        .reset_index(drop=True)
        for path in (output, reference)
    ]
    pd.testing.assert_frame_equal(rebuild[keys], old[keys])
    np.testing.assert_array_equal(rebuild.stress_5obs, old.stress_5obs)
    maximum = (rebuild.probability - old.probability).abs().max()
    # Optimizer convergence tolerances allow tiny cross-environment variations.
    assert maximum < 2e-5, maximum
    for (oil, split, model), group in rebuild.groupby(["oil", "split", "model"]):
        pr = group.probability.clip(1e-12, 1 - 1e-12)
        y = group.stress_5obs
        original = old.loc[group.index]
        po = original.probability.clip(1e-12, 1 - 1e-12)
        rows.append(
            dict(
                stage=short,
                oil=oil,
                split=split,
                model=model,
                n=len(group),
                daily_feature_rows=len(features),
                feature_sha256=sha256(ROOT / f"data/{stage}/{feature}.csv"),
                max_probability_error=(pr - po).abs().max(),
                brier=((pr - y) ** 2).mean(),
                original_brier=((po - y) ** 2).mean(),
                log_loss=-(y * np.log(pr) + (1 - y) * np.log1p(-pr)).mean(),
                original_log_loss=-(y * np.log(po) + (1 - y) * np.log1p(-po)).mean(),
            )
        )
    print(
        f"{stage}: {len(features)} features, {len(rebuild)} forecasts, maximum probability difference {maximum:.3g}",
        flush=True,
    )


def classification_metrics(replayed):
    """Use archived score functions on predictions already verified by the replay."""
    legacy = module("stage11b", "evaluate", "legacy_evaluate")
    rows = []
    for stage in ("11b", "11b1"):
        archived = pd.read_csv(ROOT / f"results/{stage}/model_predictions.csv")
        for (oil, split, model), group in archived.groupby(["oil", "split", "model"]):
            roc, pr, ap = legacy.discrimination(group.stress_5obs, group.probability)
            intercept, slope, status = legacy.calibration(
                group.stress_5obs, group.probability
            )
            rows.append(
                dict(
                    stage=stage,
                    oil=oil,
                    split=split,
                    model=model,
                    roc_auc=roc,
                    pr_auc=pr,
                    average_precision=ap,
                    calibration_intercept=intercept,
                    calibration_slope=slope,
                    calibration_status=status,
                )
            )
    return replayed.merge(
        pd.DataFrame(rows), on=["stage", "oil", "split", "model"], validate="one_to_one"
    )


if __name__ == "__main__":
    run()
