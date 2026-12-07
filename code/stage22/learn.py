"""Fit positive-output point forecasts on reproducible chronological folds."""

import os

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[variable] = "1"

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import xgboost as xgb
from scipy.optimize import minimize
from torch import nn
from torch.nn import functional as F

from benchmarks import qlike
from design22 import FLOOR, LOCAL, SEEDS

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
MODELS = ("XGBoost", "RNN", "LSTM")
CONFIGS = {
    "XGBoost": (
        dict(
            depth=2,
            eta=0.045,
            trees=100,
            child=8,
            subsample=0.95,
            columns=1.0,
            penalty=4.0,
        ),
        dict(
            depth=3,
            eta=0.035,
            trees=150,
            child=12,
            subsample=0.80,
            columns=0.85,
            penalty=8.0,
        ),
        dict(
            depth=2,
            eta=0.09,
            trees=55,
            child=4,
            subsample=0.85,
            columns=0.75,
            penalty=2.0,
        ),
        dict(
            depth=1,
            eta=0.04,
            trees=125,
            child=12,
            subsample=1.0,
            columns=0.95,
            penalty=10.0,
        ),
    ),
    "RNN": (
        dict(length=5, width=12, eta=0.004, dropout=0.05, penalty=0.001),
        dict(length=20, width=16, eta=0.003, dropout=0.10, penalty=0.003),
        dict(length=60, width=12, eta=0.003, dropout=0.10, penalty=0.005),
        dict(length=20, width=24, eta=0.002, dropout=0.18, penalty=0.006),
    ),
    "LSTM": (
        dict(length=5, width=6, eta=0.004, dropout=0.05, penalty=0.001),
        dict(length=20, width=8, eta=0.003, dropout=0.10, penalty=0.003),
        dict(length=60, width=6, eta=0.003, dropout=0.10, penalty=0.005),
        dict(length=20, width=12, eta=0.002, dropout=0.18, penalty=0.006),
    ),
}
EPOCHS = 22
PATIENCE = 5


class Recurrent(nn.Module):
    def __init__(self, kind, n, config):
        super().__init__()
        core = nn.RNN if kind == "RNN" else nn.LSTM
        self.encoder = core(n, config["width"], batch_first=True)
        self.dropout = nn.Dropout(config["dropout"])
        self.out = nn.Linear(config["width"], 1)
        nn.init.constant_(self.out.bias, 0.54)

    def forward(self, x):
        values, _ = self.encoder(x)
        return F.softplus(self.out(self.dropout(values[:, -1]))[:, 0]) + FLOOR


def design(frame, columns, train):
    values = np.arcsinh(frame[list(columns)].to_numpy(float))
    center = values[train].mean(axis=0)
    scale = values[train].std(axis=0)
    scale = np.where(scale > 1e-10, scale, 1)
    return (values - center) / scale, center, scale


def select(values, mask, length=1):
    endpoints = np.flatnonzero(mask)
    if length == 1:
        return values[endpoints]
    return np.ascontiguousarray(
        values[endpoints[:, None] - np.arange(length - 1, -1, -1)[None, :]]
    )


def positive(value):
    value = np.asarray(value, dtype=float)
    if not np.isfinite(value).all() or np.any(value < 0):
        raise ValueError("Nonfinite or negative second moment")
    return np.maximum(value, FLOOR)


def network(kind, config, x, y, test, scale, start, epochs=None, valid=None):
    torch.manual_seed(start)
    net = Recurrent(kind, x.shape[-1], config)
    opt = torch.optim.AdamW(
        net.parameters(), lr=config["eta"], weight_decay=config["penalty"]
    )
    inputs = torch.from_numpy(x.astype(np.float32))
    targets = torch.tensor(y / scale, dtype=torch.float32)
    eval_inputs = torch.tensor(test, dtype=torch.float32)
    curves = []
    best = None
    best_index = 0
    for i in range(1, (epochs or EPOCHS) + 1):
        net.train()
        for xb, yb in zip(inputs.split(128), targets.split(128)):
            opt.zero_grad()
            estimate = net(xb)
            loss = (torch.log(estimate) + yb / estimate).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 8.0)
            opt.step()
        if valid is not None:
            net.eval()
            with torch.no_grad():
                pred = positive(net(eval_inputs).numpy().astype(float) * scale)
                training_loss = qlike(
                    y, positive(net(inputs).numpy().astype(float) * scale)
                )
            score = qlike(valid, pred)
            curves.append((i, training_loss, score))
            if best is None or score < best[0] - 1e-7:
                best_index = i
                best = (
                    score,
                    pred,
                    {k: v.detach().clone() for k, v in net.state_dict().items()},
                )
            elif i - best_index >= PATIENCE:
                break
    net.eval()
    if best is not None:
        net.load_state_dict(best[2])
    else:
        with torch.no_grad():
            pred = positive(net(eval_inputs).numpy().astype(float) * scale)
    return best[1] if best else pred, net, best_index or epochs, curves


def tree(config, x, y, test, scale, start, valid=None, log_target=False):
    label = np.log(np.maximum(y, FLOOR)) if log_target else y / scale
    train = xgb.DMatrix(x, label=label, nthread=1)
    dest = xgb.DMatrix(test, nthread=1)
    params = dict(
        max_depth=config["depth"],
        eta=config["eta"],
        min_child_weight=config["child"],
        subsample=config["subsample"],
        colsample_bytree=config["columns"],
        reg_lambda=config["penalty"],
        max_delta_step=0.7,
        tree_method="hist",
        base_score=0,
        seed=start,
        nthread=1,
        max_bin=128,
    )

    def direct(margin, data):
        contribution = data.get_label() * np.exp(-margin.astype(float))
        return 1 - contribution, np.maximum(contribution, 1e-6)

    estimator = xgb.train(
        params,
        train,
        num_boost_round=config["trees"],
        obj=None if log_target else direct,
    )
    correction = 1.0
    if log_target:
        correction = float(
            np.exp(label - estimator.predict(train, output_margin=True)).mean()
        )
        raw = (
            np.exp(estimator.predict(dest, output_margin=True).astype(float))
            * correction
        )
    else:
        raw = np.exp(estimator.predict(dest, output_margin=True).astype(float)) * scale
    curves = []
    if valid is not None and not log_target:
        for num in range(10, config["trees"] + 1, 10):
            in_sample = (
                np.exp(
                    estimator.predict(
                        train, output_margin=True, iteration_range=(0, num)
                    ).astype(float)
                )
                * scale
            )
            held_out = (
                np.exp(
                    estimator.predict(
                        dest, output_margin=True, iteration_range=(0, num)
                    ).astype(float)
                )
                * scale
            )
            curves.append(
                (num, qlike(y, positive(in_sample)), qlike(valid, positive(held_out)))
            )
    return positive(raw), estimator, config["trees"], curves, correction


def linear(x, y, test, scale):
    x = np.c_[np.ones(len(x)), x]
    test = np.c_[np.ones(len(test)), test]

    def objective(coef):
        eta = x @ coef
        ratio = (y / scale) * np.exp(-eta)
        return float(np.mean(eta + ratio) + 0.02 * np.sum(coef[1:] ** 2)), x.T @ (
            1 - ratio
        ) / len(y) + 0.04 * np.r_[0, coef[1:]]

    fit = minimize(
        objective,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 300},
    )
    if not fit.success:
        raise ValueError(f"Ridge fit did not converge: {fit.message}")
    return positive(np.exp(test @ fit.x) * scale), fit.x


def run(
    kind,
    config,
    frame,
    group,
    train,
    held,
    h,
    start=SEEDS[0],
    epochs=None,
    tuning=False,
):
    t0 = time.perf_counter()
    values, center, std = design(frame, group, train)
    target = frame[f"target_{h}"].to_numpy(float)
    y = target[train]
    scale = max(float(np.mean(y)), FLOOR)
    length = config.get("length", 1)
    x = select(values, train, length)
    test = select(values, held, length)
    valid = target[held] if tuning else None
    correction = 1.0
    if kind in {"RNN", "LSTM"}:
        prediction, fitted, steps, curve = network(
            kind, config, x, y, test, scale, start, epochs, valid
        )
        size = sum(p.numel() for p in fitted.parameters())
    elif kind.startswith("XGBoost"):
        prediction, fitted, steps, curve, correction = tree(
            config, x, y, test, scale, start, valid, kind == "XGBoost-log"
        )
        size = int(fitted.trees_to_dataframe().Feature.eq("Leaf").sum())
    else:
        prediction, fitted = linear(x, y, test, scale)
        steps, curve, size = 1, [], len(fitted)
    return (
        prediction,
        fitted,
        dict(
            steps=steps,
            size=size,
            seconds=time.perf_counter() - t0,
            scale=scale,
            center=center.tolist(),
            std=std.tolist(),
            correction=correction,
        ),
        curve,
    )


def fingerprint(frame, columns, train, held, h, kind, config, seeds, versions):
    digest = hashlib.sha256(
        json.dumps([columns, h, kind, config, seeds, versions], sort_keys=True).encode()
    )
    digest.update(
        frame[["date", "origin", f"end_{h}", f"target_{h}", "native_row", *columns]]
        .to_csv(index=False)
        .encode()
    )
    digest.update(train.tobytes())
    digest.update(held.tobytes())
    return digest.hexdigest()


def save_fitted(directory, tag, model, details, fingerprint, columns):
    path = LOCAL / "models" / directory
    path.mkdir(parents=True, exist_ok=True)
    if isinstance(model, nn.Module):
        torch.save(model.state_dict(), path / (tag + ".pt"))
    elif isinstance(model, xgb.Booster):
        model.save_model(path / (tag + ".ubj"))
    else:
        details["coefficients"] = model.tolist()
    (path / (tag + ".json")).write_text(
        json.dumps(
            dict(**details, fingerprint=fingerprint, columns=list(columns)), indent=2
        ),
        encoding="utf-8",
    )


def versions():
    import platform
    import scipy
    import pandas

    return dict(
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pandas.__version__,
        scipy=scipy.__version__,
        torch=torch.__version__,
        xgboost=xgb.__version__,
        cpu=os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
        device="CPU, one thread per model, torch deterministic algorithms, chronological batches",
        code={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(__file__).parent.glob("*.py"))
            if p.name in {"learn.py", "design22.py", "benchmarks.py", "experiment.py"}
        },
    )
