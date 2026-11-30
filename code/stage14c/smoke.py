"""Stage 14C estimator smoke check; writes no established result."""

import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/stage14"))
from simulate import basis, generate
from student_t_markov import design, from_statsmodels, likelihood, fit

_, columns, fits, _, p4, p5, garch = basis()
v = columns["vix"][0]
g = columns["gpr"][0]
for model in ("M4", "M5"):
    x = design(g, v, model)
    start = from_statsmodels(fits[model], model)
    ll, *_ = likelihood(np.asarray(fits[model]["model"].endog), x, start, gaussian=True)
    if not np.isclose(ll, fits[model]["result"].llf, rtol=0, atol=1e-8):
        raise AssertionError(f"{model} Gaussian fixture differs from statsmodels")
    print(
        model,
        "Gaussian library",
        fits[model]["result"].llf,
        "custom",
        ll,
        "difference",
        ll - fits[model]["result"].llf,
        flush=True,
    )
    llarge, *_ = likelihood(
        np.asarray(fits[model]["model"].endog), x, start, nu_fixed=1000.0
    )
    print(model, "large df difference", llarge - ll, flush=True)
y, *_ = generate("B", 0, fits, p4, p5, garch)
x = design(g, v, "M5")
tic = time.perf_counter()
result = fit(
    y, x, "M5", from_statsmodels(fits["M5"], "M5"), df=5.0, starts=2, maxiter=200
)
if not result["valid"]:
    raise RuntimeError(f"Fixed-df fixture failed: {result['attempts']}")
print(
    "fixed df fit",
    time.perf_counter() - tic,
    result["valid"],
    result.get("llf"),
    result.get("nu"),
    result.get("attempts"),
    flush=True,
)
