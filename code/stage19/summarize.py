"""Transition contrasts, matched forecasts and mixed-frequency scorecards."""

import hashlib

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import chi2, kstest, norm, t

from design import (
    CASES,
    END,
    MARKETS,
    OUT,
    PARTS,
    SEED,
    frame_for,
    histories,
    save_csv,
    source_meta,
)
from fit_models import Layout, arrays, embed, fit_record, haas, index_file, read_job

DRAWS = 4000
MARKOV = ("MS", "MG")
CONTRASTS = ("entry", "persistence", "stay_low", "exit")


def label(market, case, family, kind, tag):
    name = f"{kind}-{tag}-{family}" if kind in MARKOV else f"{kind}-{family}"
    return dict(
        market=market, sample=case.name, family=family, kind=kind, tag=tag, model=name
    )


def covariance(layout, y, x, cuts, theta, boundary):
    h = 2e-5 * np.maximum(np.abs(theta), 1)
    g = []
    for i, step in enumerate(h):
        e = np.zeros(len(theta))
        e[i] = step
        low = np.maximum(theta - e, layout.bound[:, 0])
        high = np.minimum(theta + e, layout.bound[:, 1])
        g.append(
            (
                layout.likelihood(y, x, low, cuts)[1]
                - layout.likelihood(y, x, high, cuts)[1]
            )
            / (high[i] - low[i])
        )
    hess = np.asarray(g)
    hess = (hess + hess.T) / 2
    if not np.isfinite(hess).all():
        return None, np.nan, np.inf
    eigen = np.linalg.eigvalsh(hess)
    condition = np.linalg.cond(hess)
    valid = not boundary and eigen[0] > 1e-7 and condition < 1e7
    return np.linalg.inv(hess) if valid else None, float(eigen[0]), float(condition)


def predict(layout, frame, theta, scaler):
    y, x, cut, _ = arrays(frame, layout.terms, scaler)
    ll, _, raw = layout.likelihood(y, x, theta, cut, True)
    means, reference, *_ = haas.unpack(layout.expanded(theta), layout.k)
    q = np.column_stack([1 - raw[:, 0], raw[:, 0]])
    h = raw[:, 2:4]
    m = q @ means
    moment = (q * (h + means**2)).sum(axis=1)
    conditional = moment - m * m
    nu = 2 + np.exp(theta[-1]) if layout.student else np.inf
    cdf = (
        t.cdf(y[:, None], nu, loc=means, scale=np.sqrt(h * (nu - 2) / nu))
        if layout.student
        else norm.cdf(y[:, None], loc=means, scale=np.sqrt(h))
    )
    path = pd.DataFrame(
        dict(
            date=frame.date,
            origin=frame.origin,
            split=frame.split,
            segment=frame.segment,
            state_prior=raw[:, 0],
            state_filtered=raw[:, 1],
            variance_low=h[:, 0],
            variance_high=h[:, 1],
            low_to_high=raw[:, 5],
            high_to_high=raw[:, 6],
            mean=m,
            conditional_variance=conditional,
            second_moment=moment,
            y=y,
            actual=y**2,
            nls=-raw[:, 4],
            pit=(q * cdf).sum(axis=1),
        )
    )
    path["qlike"] = np.log(moment) + path.actual / moment
    path["squared_error"] = (path.actual - moment) ** 2
    path["absolute_error"] = (path.actual - moment).abs()
    return path, ll, reference, nu


def effects(layout, train, x, theta, cov, meta, bootstrap_effects):
    rows = []
    for j, factor in enumerate(layout.terms, 1):
        scene = np.tile(np.median(x, axis=0), (2, 1))
        scene[:, j] = np.quantile(x[:, j], [0.1, 0.9])
        target = scene @ theta[: 2 * layout.k].reshape(2, layout.k).T
        p = expit(target)
        near = np.max(np.abs(x[:, None, 1:] - scene[None, :, 1:]), axis=2)
        neighborhoods = (near <= 0.5).sum(axis=0)
        min_gap = near.min(axis=0)
        if cov is not None:
            method = "delta, bounded to probability scale"
        else:
            method = "unavailable: boundary, Hessian or state separation"
        for k, change in enumerate(CONTRASTS):
            origin = k % 2
            sign = 1 if k < 2 else -1
            g = np.zeros(len(theta))
            g[origin * layout.k : (origin + 1) * layout.k] = (
                100
                * sign
                * (
                    p[1, origin] * (1 - p[1, origin]) * scene[1]
                    - p[0, origin] * (1 - p[0, origin]) * scene[0]
                )
            )
            effect = 100 * sign * (p[1, origin] - p[0, origin])
            interval = (-np.inf, np.inf)
            low = high = np.nan
            err = np.nan
            chosen = method
            if cov is not None:
                err = np.sqrt(max(0, g @ cov @ g))
                low, high = (
                    max(-100, effect - 1.959964 * err),
                    min(100, effect + 1.959964 * err),
                )
            if (
                cov is None
                and (
                    meta["market"],
                    meta["sample"],
                    meta["kind"],
                    meta["family"],
                    meta["tag"],
                    factor,
                )
                in bootstrap_effects
            ):
                boot = bootstrap_effects[
                    (
                        meta["market"],
                        meta["sample"],
                        meta["kind"],
                        meta["family"],
                        meta["tag"],
                        factor,
                    )
                ]
                interval = boot[CONTRASTS[origin]]
                low, high = interval if sign == 1 else (-interval[1], -interval[0])
                chosen = "conditional parametric percentile"
            raw_p = 100 * p[:, origin] if sign == 1 else 100 * (1 - p[:, origin])
            left, right = np.quantile(train[factor], [0.1, 0.9])
            rows.append(
                dict(
                    **meta,
                    factor=factor,
                    units=source_meta(factor)[-1],
                    contrast=change,
                    input_p10=left,
                    input_p90=right,
                    from_probability_pct=raw_p[0],
                    to_probability_pct=raw_p[1],
                    contrast_pp=effect,
                    se=err,
                    ci_low=low,
                    ci_high=high,
                    uncertainty=chosen,
                    support_p10=int(neighborhoods[0]),
                    support_p90=int(neighborhoods[1]),
                    joint_max_sd_nearest_p10=min_gap[0],
                    joint_max_sd_nearest_p90=min_gap[1],
                    sparse_joint_support=bool(np.min(neighborhoods) < 10),
                )
            )
    return rows


def diag(path, reference):
    pr = path.state_filtered
    states = pr >= 0.5
    with_previous = path.segment.eq(path.segment.shift())
    changes = states.ne(states.shift()) & with_previous
    return dict(
        n=len(path),
        segments=path.segment.nunique(),
        filtered_high_mean=pr.mean(),
        hard_high=int(states.sum()),
        hard_low=int((~states).sum()),
        hard_switches=int(changes.sum()),
        mean_low_to_high=path.low_to_high.mean(),
        mean_high_to_high=path.high_to_high.mean(),
        reference_sd_low=np.sqrt(reference[0]),
        reference_sd_high=np.sqrt(reference[1]),
        mean_conditional_sd_low=np.sqrt(path.variance_low).mean(),
        mean_conditional_sd_high=np.sqrt(path.variance_high).mean(),
        paths_cross_fraction=(path.variance_low > path.variance_high).mean(),
    )


def summarize_scores(frame):
    n = len(frame)
    if not n:
        return dict(n=0)
    return dict(
        n=n,
        first=frame.date.min(),
        last=frame.date.max(),
        qlike=frame.qlike.mean(),
        nls=frame.nls.mean(),
        mse=frame.squared_error.mean(),
        rmse=np.sqrt(frame.squared_error.mean()),
        mae=frame.absolute_error.mean(),
        mean_prediction=frame.second_moment.mean(),
        mean_actual=frame.actual.mean(),
        pit_mean=frame.pit.mean(),
        pit_variance=frame.pit.var(ddof=0),
        pit_ks_stat=kstest(frame.pit, "uniform").statistic,
        pit_below_01=(frame.pit < 0.01).mean(),
        pit_above_99=(frame.pit > 0.99).mean(),
    )


def contrasts_to_compare(one, two):
    if one.family != two.family:
        return (
            one.family == "G"
            and two.family == "T"
            and one.kind == two.kind
            and one.tag == two.tag
        )
    if one.kind == two.kind and one.kind in MARKOV:
        return (one.tag, two.tag) in {
            ("V", "VF"),
            ("GV", "GVF"),
            ("VF", "GVF"),
            ("C", "F"),
            ("VO", "VOF"),
            ("GVO", "GVOF"),
            ("VOF", "GVOF"),
            ("V", "GV"),
        }
    if one.kind == "MS" and two.kind == "MG":
        return one.tag == two.tag and one.tag in {"V", "VF", "GV", "GVF"}
    return (
        one.kind in {"CV", "GARCH"} and two.kind in MARKOV and two.tag in {"VF", "GVF"}
    )


def loss_bootstrap(changes, segments, length, seed, n_draws=DRAWS):
    """Sample consecutive blocks within each eligible return segment, keeping its length."""
    rng = np.random.default_rng(seed)
    sums = np.zeros(n_draws)
    for segment in pd.unique(segments):
        e = np.asarray(changes)[segments == segment]
        n = len(e)
        b = min(n, length)
        full, tail = divmod(n, b)
        cumulative = np.r_[0, np.cumsum(e)]
        choices = rng.integers(0, n - b + 1, size=(n_draws, full + bool(tail)))
        starts = choices[:, :full]
        sums += (cumulative[starts + b] - cumulative[starts]).sum(axis=1)
        if tail:
            starts = choices[:, -1]
            sums += cumulative[starts + tail] - cumulative[starts]
    return np.quantile(sums / len(changes), [0.025, 0.975])


def interval_seed(*items):
    return int.from_bytes(
        hashlib.sha256(json_seed(SEED, *items)).digest()[:4], "little"
    )


def json_seed(*items):
    return "|".join(map(str, items)).encode()


def eligible_frequency(frame, base, factor, freq):
    releases = (
        frame[["origin", f"{factor}_ref", f"{factor}_avail"]]
        .drop_duplicates(f"{factor}_ref")
        .copy()
    )
    releases["target"] = releases.origin.dt.to_period(freq) + 1
    releases = releases.drop_duplicates("target", keep="last")
    native = base[["date", "origin", "split"]].copy()
    native["target"] = native.date.dt.to_period(freq)
    dates = set(frame.date)
    allowed = []
    for row in releases.itertuples(index=False, name=None):
        _, ref, availability, target = row
        group = native.loc[native.target.eq(target)]
        if (
            len(group) >= (3 if freq == "W-FRI" else 12)
            and target.end_time.normalize() <= END
            and group.date.isin(dates).all()
            and group.split.nunique() == 1
            and group.origin.ge(availability).all()
        ):
            allowed.append(
                dict(
                    ref=ref,
                    available=availability,
                    target_period=str(target),
                    start=group.date.min(),
                    date=target.end_time.normalize(),
                    last=group.date.max(),
                    split=group.split.iat[0],
                    daily_n=len(group),
                )
            )
    return pd.DataFrame(allowed)


def aggregate_frequency(path, targets):
    rows = []
    for target in targets.itertuples(index=False):
        daily = path.loc[path.date.between(target.start, target.last)]
        if len(daily) != target.daily_n:
            raise ValueError("Incomplete matched period forecast")
        mean = daily.second_moment.mean()
        actual = daily.actual.mean()
        rows.append(
            dict(
                **target._asdict(),
                prediction=mean,
                actual=actual,
                qlike=np.log(mean) + actual / mean,
                error2=(mean - actual) ** 2,
                error_abs=abs(mean - actual),
            )
        )
    return pd.DataFrame(rows)


def frequency_analysis(case, market, frame, base, paths, metadata):
    results, details, comparisons = [], [], []
    for factor in case.factors:
        _, _, native, _, _ = source_meta(factor)
        if (
            native not in {"W", "M"}
            or case.group not in {"primary", "joint"}
            or case.ovx
        ):
            continue
        freq = "W-FRI" if native == "W" else "M"
        periods = eligible_frequency(frame, base, factor, freq)
        if periods.empty:
            continue
        aggregate = {
            name: aggregate_frequency(path, periods) for name, path in paths.items()
        }
        for name, path in aggregate.items():
            details.append(
                path.assign(
                    market=market,
                    sample=case.name,
                    factor=factor,
                    model=name,
                    frequency=freq,
                )
            )
            for split in (*PARTS, "covid_2020"):
                natural = (
                    path.loc[path.date.dt.year.eq(2020)]
                    if split == "covid_2020"
                    else path.loc[path.split.eq(split)]
                )
                if natural.empty:
                    continue
                results.append(
                    dict(
                        market=market,
                        sample=case.name,
                        factor=factor,
                        model=name,
                        frequency=freq,
                        split=split,
                        outcomes=len(natural),
                        first=natural.date.min(),
                        last=natural.date.max(),
                        qlike=natural.qlike.mean(),
                        mse=natural.error2.mean(),
                        rmse=np.sqrt(natural.error2.mean()),
                        mae=natural.error_abs.mean(),
                    )
                )
        for kind in MARKOV:
            first = f"{kind}-V-T"
            second = f"{kind}-VF-T"
            if first not in aggregate or second not in aggregate:
                continue
            left, right = aggregate[first], aggregate[second]
            for split in ("validation", "later", "covid_2020"):
                mask = (
                    left.date.dt.year.eq(2020)
                    if split == "covid_2020"
                    else left.split.eq(split)
                )
                sub = left.loc[mask]
                difference = right.loc[mask, "qlike"].to_numpy() - sub.qlike.to_numpy()
                if len(difference) < 6:
                    continue
                ordered = pd.PeriodIndex(sub.target_period, freq=freq).asi8
                runs = np.r_[True, np.diff(ordered) != 1].cumsum()
                for block in (4, 8) if freq == "W-FRI" else (3, 6):
                    seed = interval_seed(
                        market, case.name, factor, second, split, block
                    )
                    low, high = loss_bootstrap(difference, runs, block, seed)
                    comparisons.append(
                        dict(
                            market=market,
                            sample=case.name,
                            factor=factor,
                            frequency=freq,
                            restricted=first,
                            extended=second,
                            split=split,
                            n=len(difference),
                            block=block,
                            seed=seed,
                            draws=DRAWS,
                            metric="qlike",
                            difference=difference.mean(),
                            ci_low=low,
                            ci_high=high,
                        )
                    )
    return results, details, comparisons


def aggregate_tables():
    data = histories()
    tables = {
        key: []
        for key in (
            "model_specifications",
            "optimization_diagnostics",
            "parameter_estimates",
            "training_model_comparison",
            "training_scaling",
            "transition_contrasts",
            "nested_tests",
            "forecast_comparison",
            "paired_loss_intervals",
            "crisis_sensitivity",
            "regime_stability",
            "frequency_aligned_evaluation",
            "frequency_loss_intervals",
            "window_agreement",
        )
    }
    forecast_chunks = []
    frequency_chunks = []
    effects_file = OUT / "bootstrap_effects.csv"
    boot = {}
    if effects_file.exists():
        for row in pd.read_csv(effects_file).itertuples(index=False):
            key = (
                row.market,
                row.sample,
                row.kind,
                row.family,
                getattr(row, "tag", "VF"),
                row.factor,
            )
            if row.n >= 49 and np.isfinite([row.low, row.high]).all():
                boot.setdefault(key, {})[row.contrast] = (row.low, row.high)
    for market in MARKETS:
        prior_windows = {}
        for case in CASES:
            frame = frame_for(data[market], case)
            train = frame.loc[frame.split.eq("training")]
            paths = {}
            labels = {}
            fits = {}
            for family in ("G", "T"):
                for phase in ("fixed", "garch"):
                    if not index_file(market, case.name, family, phase).exists():
                        continue
                    job = read_job(market, case.name, family, phase)
                    for item in job["models"]:
                        kind, tag, terms = (
                            item["kind"],
                            item["tag"],
                            tuple(item["terms"]),
                        )
                        meta = label(market, case, family, kind, tag)
                        tables["model_specifications"].append(
                            dict(
                                **meta,
                                terms=" + ".join(terms),
                                status=item["status"],
                                start_year=case.start_year,
                                sample_group=case.group,
                                train_n=len(train),
                                cache=item.get("fingerprint"),
                            )
                        )
                        fit = fit_record(item)
                        if fit is None:
                            continue
                        for row in fit["attempts"]:
                            tables["optimization_diagnostics"].append(
                                dict(
                                    **meta,
                                    **{k: v for k, v in row.items() if k != "theta"},
                                )
                            )
                        if fit["best"] is None:
                            continue
                        layout = Layout(kind, terms, family == "T")
                        theta = np.asarray(fit["best"]["theta"])
                        name = meta["model"]
                        scale = fit["scaling"]
                        y, x, cut, _ = arrays(train, terms, scale)
                        fits[name] = (layout, theta, fit["best"]["ll"], x, cut)
                        for factor, (mu, sd) in scale.items():
                            tables["training_scaling"].append(
                                dict(
                                    **meta, factor=factor, mean=mu, sd=sd, n=len(train)
                                )
                            )
                        cov, min_eig, cond = covariance(
                            layout, y, x, cut, theta, fit["best"]["boundary"]
                        )
                        path, _, reference, nu = predict(layout, frame, theta, scale)
                        diag_train = diag(
                            path.loc[path.split.eq("training")], reference
                        )
                        weak_state = (
                            (
                                min(diag_train["hard_low"], diag_train["hard_high"])
                                < 0.02 * len(train)
                                or diag_train["hard_switches"] < 8
                                or reference[1] / reference[0] < 1.1
                            )
                            if kind in MARKOV
                            else False
                        )
                        if weak_state:
                            cov = None
                        for i, (parameter, value) in enumerate(
                            zip(layout.labels, theta)
                        ):
                            se = (
                                np.sqrt(max(0, cov[i, i]))
                                if cov is not None
                                else np.nan
                            )
                            tables["parameter_estimates"].append(
                                dict(**meta, parameter=parameter, estimate=value, se=se)
                            )
                        ll = fit["best"]["ll"]
                        d = len(theta)
                        tables["training_model_comparison"].append(
                            dict(
                                **meta,
                                ll=ll,
                                parameters=d,
                                aic=2 * d - 2 * ll,
                                bic=np.log(len(train)) * d - 2 * ll,
                                df=nu if np.isfinite(nu) else np.nan,
                                optimizer_success=fit["best"]["optimizer_success"],
                                tried=len(fit["attempts"]),
                                valid_starts=sum(r["valid"] for r in fit["attempts"]),
                                projected_gradient=fit["best"]["projected_gradient"],
                                boundary=fit["best"]["boundary"],
                                hessian_min_eigenvalue=min_eig,
                                hessian_condition=cond,
                                weak_state=weak_state,
                                covariance_usable=cov is not None,
                                **diag_train,
                            )
                        )
                        if kind in MARKOV:
                            tables["transition_contrasts"].extend(
                                effects(layout, train, x, theta, cov, meta, boot)
                            )
                        for part in PARTS:
                            subset = path.loc[path.split.eq(part)]
                            tables["forecast_comparison"].append(
                                dict(**meta, split=part, **summarize_scores(subset))
                            )
                            if not subset.empty and kind in MARKOV:
                                tables["regime_stability"].append(
                                    dict(**meta, split=part, **diag(subset, reference))
                                )
                        labels[name] = meta
                        paths[name] = path
                        forecast_chunks.append(path.assign(**meta))
                        if (
                            (
                                case.group == "primary"
                                or case.vintage_pair
                                or case.start_year != 2000
                            )
                            and tag == "VF"
                            and family == "T"
                        ):
                            prior_windows[(case.name, name)] = path
            names = list(paths)
            for name in names:
                for other in names:
                    if name == other:
                        continue
                    first, second = (pd.Series(labels[n]) for n in (name, other))
                    r, s = paths[name], paths[other]
                    a, b = fits[name], fits[other]
                    if (
                        a[0].kind == b[0].kind
                        and a[0].student == b[0].student
                        and set(a[0].terms) < set(b[0].terms)
                    ):
                        y = train.y.to_numpy()
                        embedded = embed(a[1], a[0], b[0])
                        rec = b[0].likelihood(y, b[3], embedded, b[4])[0] - a[2]
                        v = 2 * (b[2] - a[2])
                        df = len(b[1]) - len(a[1])
                        tables["nested_tests"].append(
                            dict(
                                market=market,
                                sample=case.name,
                                restricted=name,
                                extended=other,
                                n=len(train),
                                lr=v,
                                added_parameters=df,
                                nominal_chi2_p=chi2.sf(max(0, v), df),
                                zero_slope_error=rec,
                                interpretation="nominal reference; empirical calibration only for prespecified bootstrap tests",
                            )
                        )
                    if not contrasts_to_compare(first, second):
                        continue
                    if not r[["date", "origin", "y"]].equals(
                        s[["date", "origin", "y"]]
                    ):
                        raise ValueError(
                            f"Unmatched forecast comparison {name}/{other}"
                        )
                    for part in ("validation", "later"):
                        ok = r.split.eq(part)
                        if not ok.any():
                            continue
                        for metric in ("qlike", "nls"):
                            differences = (
                                s.loc[ok, metric].to_numpy()
                                - r.loc[ok, metric].to_numpy()
                            )
                            tables["paired_loss_intervals"].append(
                                dict(
                                    market=market,
                                    sample=case.name,
                                    restricted=name,
                                    extended=other,
                                    split=part,
                                    metric=metric,
                                    n=len(differences),
                                    block=np.nan,
                                    draws=0,
                                    difference=differences.mean(),
                                )
                            )
                            applied = (
                                first.kind in MARKOV
                                and first.kind == second.kind
                                and first.family == second.family
                                and (first.tag, second.tag)
                                in {("V", "VF"), ("GV", "GVF"), ("VO", "VOF")}
                                and (
                                    case.group == "primary"
                                    or (case.ovx and first.family == "T")
                                )
                            )
                            applied |= (
                                case.group == "primary"
                                and first.family == second.family == "T"
                                and second.tag == "VF"
                                and (
                                    first.kind == "GARCH"
                                    or (
                                        first.kind == "MS"
                                        and second.kind == "MG"
                                        and first.tag == "VF"
                                    )
                                )
                            )
                            if not applied:
                                continue
                            segments = r.loc[ok, "segment"].to_numpy()
                            for block in (5, 10, 20, 60):
                                if len(differences) < 2 * block:
                                    continue
                                seed = interval_seed(
                                    market, case.name, name, other, part, metric, block
                                )
                                low, high = loss_bootstrap(
                                    differences, segments, block, seed
                                )
                                tables["paired_loss_intervals"].append(
                                    dict(
                                        market=market,
                                        sample=case.name,
                                        restricted=name,
                                        extended=other,
                                        split=part,
                                        metric=metric,
                                        n=len(differences),
                                        block=block,
                                        draws=DRAWS,
                                        seed=seed,
                                        difference=differences.mean(),
                                        ci_low=low,
                                        ci_high=high,
                                    )
                                )
                    if (
                        case.group != "primary"
                        or first.tag != "V"
                        or second.tag != "VF"
                        or first.kind != second.kind
                    ):
                        continue
                    year = r.date.dt.year
                    crises = {
                        "financial_crisis": year.between(2008, 2009),
                        "covid_2020": year.eq(2020),
                        "energy_crisis_2022": year.eq(2022),
                        "non_crisis": ~(
                            year.between(2008, 2009) | year.isin([2020, 2022])
                        ),
                        "later_excluding_2020": year.ge(2021),
                    }
                    for name_c, chosen in crises.items():
                        for part in PARTS:
                            mask = chosen & r.split.eq(part)
                            if mask.any():
                                tables["crisis_sensitivity"].append(
                                    dict(
                                        market=market,
                                        sample=case.name,
                                        restricted=name,
                                        extended=other,
                                        split=part,
                                        episode=name_c,
                                        n=mask.sum(),
                                        qlike_difference=(
                                            s.loc[mask, "qlike"] - r.loc[mask, "qlike"]
                                        ).mean(),
                                        nls_difference=(
                                            s.loc[mask, "nls"] - r.loc[mask, "nls"]
                                        ).mean(),
                                    )
                                )
            a, b, c = frequency_analysis(
                case, market, frame, data[market], paths, labels
            )
            tables["frequency_aligned_evaluation"].extend(a)
            frequency_chunks.extend(b)
            tables["frequency_loss_intervals"].extend(c)
            print(market, case.name, len(paths), flush=True)
        for kind in MARKOV:
            model = f"{kind}-VF-T"
            first = prior_windows[("vintage_matched_first", model)]
            revised = prior_windows[("vintage_matched_revised", model)]
            if not first[["date", "origin", "y", "segment"]].equals(
                revised[["date", "origin", "y", "segment"]]
            ):
                raise ValueError(
                    f"{market} vintage comparison uses different return intervals"
                )
            for part in ("validation", "later"):
                mask = first.split.eq(part)
                segments = first.loc[mask, "segment"].to_numpy()
                for metric in ("qlike", "nls"):
                    diff = (
                        revised.loc[mask, metric] - first.loc[mask, metric]
                    ).to_numpy()
                    for block in (5, 10, 20, 60):
                        seed = interval_seed(
                            market, "vintage", model, part, metric, block
                        )
                        low, high = loss_bootstrap(diff, segments, block, seed)
                        tables["paired_loss_intervals"].append(
                            dict(
                                market=market,
                                sample="vintage_matched_difference",
                                restricted=f"first-print {model}",
                                extended=f"revised {model}",
                                split=part,
                                metric=metric,
                                n=len(diff),
                                block=block,
                                draws=DRAWS,
                                seed=seed,
                                difference=diff.mean(),
                                ci_low=low,
                                ci_high=high,
                            )
                        )
        for (case_name, model), second in prior_windows.items():
            first_name = case_name.removesuffix("_start2007")
            if first_name == case_name:
                continue
            first = prior_windows.get((first_name, model))
            if first is None:
                continue
            aligned = first.loc[first.split.ne("training")].merge(
                second, on="date", suffixes=("_base", "_short")
            )
            for part in ("validation", "later"):
                g = aligned.loc[aligned.split_base.eq(part)]
                tables["window_agreement"].append(
                    dict(
                        market=market,
                        sample=first_name,
                        model=model,
                        split=part,
                        n=len(g),
                        filtered_high_correlation=g.state_filtered_base.corr(
                            g.state_filtered_short
                        ),
                        hard_classification_agreement=g.state_filtered_base.ge(0.5)
                        .eq(g.state_filtered_short.ge(0.5))
                        .mean(),
                        qlike_shift=(g.qlike_short - g.qlike_base).mean(),
                    )
                )
    for key, rows in tables.items():
        save_csv(pd.DataFrame(rows), key)
    full = pd.concat(forecast_chunks, ignore_index=True)
    for part in PARTS:
        save_csv(full.loc[full.split.eq(part)], f"{part}_forecasts", local=True)
    save_csv(
        pd.concat(frequency_chunks, ignore_index=True), "frequency_paths", local=True
    )
    contrasts = pd.DataFrame(tables["transition_contrasts"])
    compare = []
    for _, group in contrasts.loc[contrasts.factor.isin(["vix", "gpr"])].groupby(
        ["market", "sample", "kind", "family", "factor", "contrast"]
    ):
        for base, alt in (("V", "VF"), ("GV", "GVF"), ("VO", "VOF"), ("GVO", "GVOF")):
            old = group.loc[group.tag.eq(base)]
            new = group.loc[group.tag.eq(alt)]
            if old.empty or new.empty:
                continue
            p, q = old.iloc[0], new.iloc[0]
            key = dict(
                market=p.market,
                sample=p["sample"],
                kind=p.kind,
                family=p.family,
                factor=p.factor,
                contrast=p.contrast,
                before=p.model,
                after=q.model,
            )
            compare.append(
                dict(
                    **key,
                    before_pp=p.contrast_pp,
                    before_low=p.ci_low,
                    before_high=p.ci_high,
                    after_pp=q.contrast_pp,
                    after_low=q.ci_low,
                    after_high=q.ci_high,
                    shift_pp=q.contrast_pp - p.contrast_pp,
                )
            )
    save_csv(pd.DataFrame(compare), "gpr_vix_robustness")


if __name__ == "__main__":
    aggregate_tables()
