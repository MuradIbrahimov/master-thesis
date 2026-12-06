"""Replay sequential forecasts and publish matched comparisons and diagnostics."""

import hashlib
from itertools import combinations

from fit import BOTH, CASES, Layout, arrays, embed, fetch, items, model_id, panels, sample
from inference import training_identification
from prepare import LOCAL, OILS, OUT, SEED, save
from summarize import covariance, diag, loss_bootstrap, predict, summarize_scores
from training_window import POST_CRISIS, build as build_post_crisis

import numpy as np
import pandas as pd
from scipy.special import expit

BLOCKS = (5, 10, 20, 60, 126, 252)
CRISES = ("2008–09", "2020", "2022", "non-crisis", "later excluding 2020")
PAIRS = {
    "total": (("C", "VS"), ("V", "GV"), ("V", "VS"), ("GV", "GVS"), ("VS", "GVS"), ("GV", "VS"), ("GARCH", "VS")),
    "ovx": (("V", "VO"), ("VO", "VOS"), ("C", "VOS"), ("GARCH", "VOS")),
    "directional": (("V", "VR"), ("VS", "VR"), ("VS", "VSR"), ("VR", "VSR")),
    "directional_ovx": (("VO", "VOR"), ("VOS", "VOR"), ("VOS", "VOSR"), ("VOR", "VOSR")),
    "external": (("V", "VE"), ("VS", "VE")),
    "external_ovx": (("VO", "VOE"), ("VOS", "VOE")),
    "four": (("V", "V4"),),
    "four_matched": (("V", "V4"), ("V", "VS"), ("VS", "V4")),
    "four_ovx": (("VO", "VO4"), ("VOS", "VO4")),
    "own": (("VOT", "VOTS"), ("VOT", "VOTR"), ("VOT", "VOTE")),
    "production": (("VO", "VOP"), ("VO", "VOS"), ("VOP", "VOS"), ("VOP", "VOPS"), ("VOS", "VOPS")),
    "start2010": (("VO", "VOS"),),
    **{name: (("V", "VA"), ("V", "VS"), ("VS", "VA")) for name in ("lag", "squared", "short126", "long500")},
}
EVALUATED = tuple(case for case in CASES if case.name != "start2008") + (POST_CRISIS,)


def random_seed(*values):
    return int.from_bytes(hashlib.sha256(repr((SEED, *values)).encode()).digest()[:4], "little")


def model_row(item):
    return {key: item[key] for key in ("market", "sample", "kind", "tag", "family", "model")}


def transition_rows(layout, train, fit, cov, meta, effect_boot):
    theta = np.asarray(fit["best"]["theta"])
    _, x, _, _ = arrays(train, layout.terms, fit["scaling"])
    logits = theta[: 2 * layout.k].reshape(2, layout.k)
    centers = np.median(x, axis=0)
    for j, factor in enumerate(layout.terms, start=1):
        scene = np.tile(centers, (2, 1))
        scene[:, j] = np.quantile(x[:, j], [0.1, 0.9])
        probability = expit(scene @ logits.T)
        near = np.max(np.abs(x[:, None, 1:] - scene[None, :, 1:]), axis=2)
        support = (near <= 0.5).sum(axis=0)
        p10, p90 = np.quantile(train[factor], [0.1, 0.9])
        unit = {"vix": "index points", "ovx": "index points", "gpr": "index points", "production": "YoY %",
                "own": "daily return RMS in %"}.get(factor, "system variance share, %")
        for state, (name, complement) in enumerate((("entry", "stay_low"), ("persistence", "exit"))):
            p = probability[:, state]
            diff = 100 * (p[1] - p[0])
            low = high = np.nan
            method = "unavailable"
            if cov is not None:
                gradient = np.zeros(len(theta))
                gradient[state * layout.k : (state + 1) * layout.k] = 100 * np.diff((p * (1 - p))[:, None] * scene, axis=0)[0]
                radius = 1.959964 * np.sqrt(max(0, gradient @ cov @ gradient))
                low, high = max(-100, diff - radius), min(100, diff + radius)
                method = "observed-information delta"
            elif meta["sample"] == "ovx" and meta["tag"] == "VOS" and meta["family"] == "T" and factor == "s":
                low, high = effect_boot.get((meta["market"], meta["kind"], name), (np.nan, np.nan))
                if np.isfinite(low):
                    method = "conditional parametric percentile"
            common = dict(**meta, factor=factor, unit=unit, input_p10=p10, input_p90=p90,
                          support_p10=support[0], support_p90=support[1], sparse_joint_support=min(support) < 10,
                          nearest_joint_p10=near[:, 0].min(), nearest_joint_p90=near[:, 1].min(),
                          interval_method=method, boundary=fit["best"]["boundary"],
                          relevant_slope_at_bound=f"{'low' if state == 0 else 'high'}_logit_to_high_{factor}" in fit["best"]["boundary"].split(" | "))
            yield dict(**common, contrast=name, p10_probability=100*p[0], p90_probability=100*p[1],
                       change_pp=diff, ci_low=low, ci_high=high)
            yield dict(**common, contrast=complement, p10_probability=100*(1-p[0]), p90_probability=100*(1-p[1]),
                       change_pp=-diff, ci_low=-high, ci_high=-low)


def paired_path(left, right):
    keys = ["date", "origin", "segment", "y"]
    if not left[keys].equals(right[keys]):
        raise ValueError("Comparison does not have identical targets, origins, returns and segment resets")
    return left.assign(dq=right.qlike-left.qlike, dn=right.nls-left.nls,
                       dmse=right.squared_error-left.squared_error, dmae=right.absolute_error-left.absolute_error)


def retained_segments(frame):
    return (frame.segment.ne(frame.segment.shift()) | frame.origin.ne(frame.date.shift())).cumsum().to_numpy()


def intervals(frame, meta):
    segments = retained_segments(frame)
    sizes = np.unique(segments, return_counts=True)[1]
    for metric, diff in (("QLIKE", frame.dq), ("negative_log_score", frame.dn)):
        for length in BLOCKS:
            eligible = int(sizes[sizes >= length].sum())
            valid = length <= 60 or eligible >= 2 * length
            low, high = loss_bootstrap(diff.to_numpy(), segments, length,
                                       random_seed(*meta.values(), metric, length)) if valid else (np.nan, np.nan)
            yield dict(**meta, metric=metric, block_length=length, n=len(frame),
                       difference=diff.mean(), ci_low=low, ci_high=high, draws=(4000 if valid else 0),
                       n_segments=len(sizes), eligible_full_block_rows=eligible,
                       longest_segment=sizes.max(), approximate_full_blocks=eligible/length)


def crisis_rows(path, meta):
    year = path.date.dt.year
    fin = year.between(2008, 2009)
    masks = (fin, year.eq(2020), year.eq(2022), ~(fin | year.isin([2020, 2022])),
             year.ge(2021))
    for label, mask in zip(CRISES, masks):
        frame = path.loc[mask]
        for split, group in frame.groupby("split"):
            seg = retained_segments(group)
            a, b = loss_bootstrap(group.dq.to_numpy(), seg, 20, random_seed(*meta.values(), label, split)) if len(group) >= 40 else (np.nan, np.nan)
            yield dict(**meta, period=label, split=split, sample_use="fitted" if split == "training" else "sequential",
                       n=len(group), first=group.date.min(), last=group.date.max(),
                       qlike_delta=group.dq.mean(), ci_low=a, ci_high=b, nls_delta=group.dn.mean(),
                       mse_delta=group.dmse.mean(), mae_delta=group.dmae.mean())


def agreement(one, two, meta):
    pair = one.merge(two, on=["date", "origin", "split"], suffixes=("_a", "_b"), validate="one_to_one")
    for split, group in pair.groupby("split"):
        a = group.state_filtered_a.ge(0.5)
        b = group.state_filtered_b.ge(0.5)
        same = a.eq(b).mean()
        yield dict(**meta, split=split, n=len(group), direct=same, aligned=max(same, 1 - same),
                   optimal_alignment="swap second" if same < 0.5 else "identity",
                   filtered_correlation=group.state_filtered_a.corr(group.state_filtered_b),
                   ref_label_high_share_base=a.mean(), ref_label_high_share_extended=b.mean())


def selections(case, known):
    for family in case.families:
        for kind in case.kinds:
            for left, right in PAIRS[case.name]:
                a = model_id("GARCH" if left == "GARCH" else kind, left, family)
                b = model_id(kind, right, family)
                if a in known and b in known:
                    yield a, b
    for tag in ("VS", "VOS"):
        for kind in BOTH:
            a, b = model_id(kind, tag, "G"), model_id(kind, tag, "T")
            if a in known and b in known:
                yield a, b
        a, b = (model_id(kind, tag, "T") for kind in BOTH)
        if a in known and b in known:
            yield a, b


def availability_tables():
    coverage, timing = [], []
    for oil, base in panels().items():
        for split, group in base.groupby("split"):
            for name in ("s", "received", "four", "four_matched", "external", "lag", "squared", "short126", "long500"):
                tag = "s" if name == "received" else name
                used = group.loc[group[name].notna()]
                timing.append(dict(market=oil, split=split, predictor=name, native_targets=len(group), eligible=len(used),
                                   distinct_windows=used[f"{tag}_date"].nunique(),
                                   first_target=used.date.min(), last_target=used.date.max(),
                                   youngest_days=used[f"{tag}_age_days"].min(), oldest_days=used[f"{tag}_age_days"].max(),
                                   first_window_end=used[f"{tag}_date"].min(), last_window_end=used[f"{tag}_date"].max()))
        for case in EVALUATED:
            for split, group in sample(oil, case).groupby("split"):
                coverage.append(dict(market=oil, sample=case.name, split=split, n=len(group),
                                     first=group.date.min(), last=group.date.max(), first_origin=group.origin.min(),
                                     last_origin=group.origin.max(), segments=group.segment.nunique(),
                                     longest_segment=group.segment.value_counts().max(),
                                     required_predictors=" + ".join(case.predictors)))
    save(pd.DataFrame(coverage), "sample_coverage")
    save(pd.DataFrame(timing), "predictor_availability")


def main():
    availability_tables()
    all_items = [row for row in items() if row["sample"] != "start2008"] + build_post_crisis()
    effect_boot = {}
    source = OUT / "effect_recovery.csv"
    if source.exists():
        effect_boot = {(r.market, r.kind, r.contrast): (r.ci_low, r.ci_high) for r in pd.read_csv(source).itertuples()}
    tables = {name: [] for name in (
        "model_specifications", "training_model_comparison", "optimization_diagnostics", "parameter_estimates",
        "training_scaling", "transition_contrasts", "forecast_comparison", "nested_tests",
        "paired_loss_intervals", "crisis_sensitivity", "regime_stability", "state_agreement",
    )}
    dest = LOCAL / "forecasts.csv"
    temporary = dest.with_suffix(".tmp")
    selected_paths = {}
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        header = True
        for oil in OILS:
            for case in EVALUATED:
                frame = sample(oil, case)
                train = frame.loc[frame.split.eq("training")]
                paths, models, tags = {}, {}, {}
                for item in all_items:
                    if item["market"] != oil or item["sample"] != case.name:
                        continue
                    meta = model_row(item)
                    tables["model_specifications"].append({**item, "terms": " + ".join(item["terms"]), "training_start_year": case.year})
                    if item["status"] != "valid":
                        continue
                    fit = fetch(item)
                    terms = tuple(item["terms"])
                    layout = Layout(item["kind"], terms, item["family"] == "T")
                    best = fit["best"]
                    theta = np.asarray(best["theta"])
                    y, x, cuts, _ = arrays(train, terms, fit["scaling"])
                    path, _, reference, df = predict(layout, frame, theta, fit["scaling"])
                    if item["kind"] in BOTH:
                        cov, eigen, condition, weak, state, _ = training_identification(layout, train, fit)
                    else:
                        cov, eigen, condition = covariance(layout, y, x, cuts, theta, best["boundary"])
                        weak, state = False, {}
                    name = item["model"]
                    models[name] = (layout, theta, best["ll"], x, cuts)
                    paths[name], tags[name] = path, meta
                    alternative = [
                        r for r in fit["attempts"] if r["valid"] and r["ll"] >= best["ll"] - 2
                    ]
                    dispersion = np.ptp(np.array([r["theta"] for r in alternative]), axis=0) if alternative else np.zeros(len(theta))
                    ll = best["ll"]
                    k = len(theta)
                    tables["training_model_comparison"].append(dict(
                        **meta, ll=ll, parameters=k, aic=2*k-2*ll, bic=np.log(len(train))*k-2*ll, df=(df if np.isfinite(df) else np.nan),
                        projected_gradient=best["projected_gradient"], raw_score_inf_per_observation=best["score_inf_per_observation"],
                        converged=best["optimizer_success"], valid_starts=sum(r["valid"] for r in fit["attempts"]),
                        tried=len(fit["attempts"]), boundary=best["boundary"], hessian_min_eigenvalue=eigen,
                        hessian_condition=condition, covariance_usable=cov is not None, weak_states=weak,
                        near_optimal_starts=len(alternative), max_near_optimal_parameter_range=dispersion.max(), **state,
                    ))
                    for row in fit["attempts"]:
                        tables["optimization_diagnostics"].append(dict(**meta, **{k: v for k, v in row.items() if k != "theta"}))
                    for index, (parameter, value) in enumerate(zip(layout.labels, theta)):
                        tables["parameter_estimates"].append(dict(
                            **meta, parameter=parameter, estimate=value, near_optimal_range=dispersion[index],
                            se=np.sqrt(max(0, cov[index, index])) if cov is not None else np.nan,
                            at_bound=parameter in best["boundary"].split(" | "),
                        ))
                    for factor, (mean, sd) in fit["scaling"].items():
                        tables["training_scaling"].append(dict(**meta, predictor=factor, mean=mean, scale=sd, n=len(train)))
                    if item["kind"] in BOTH:
                        for row in transition_rows(layout, train, fit, cov, meta, effect_boot):
                            tables["transition_contrasts"].append(dict(**row, weak_states=weak,
                                                                     variance_crossing_fraction=state["paths_cross_fraction"]))
                    for split, subset in path.groupby("split"):
                        tables["forecast_comparison"].append(dict(**meta, split=split, **summarize_scores(subset)))
                        if item["kind"] in BOTH:
                            tables["regime_stability"].append(dict(**meta, split=split, **diag(subset, reference)))
                    path.assign(**meta, output_type=np.where(path.split.eq("training"), "fitted", "sequential"),
                                parameter_fit_end=train.date.max()).to_csv(
                        stream, header=header, index=False, lineterminator="\n", date_format="%Y-%m-%d", float_format="%.16g")
                    header = False
                    if case.name in {"ovx", "start2010"} and item["family"] == "T" and item["tag"] in {"VO", "VOS"}:
                        selected_paths[(oil, case.name, name)] = path
                for a_name, b_name in selections(case, paths):
                    one, two = paths[a_name], paths[b_name]
                    pair = paired_path(one, two)
                    key = dict(market=oil, sample=case.name, restricted_model=a_name, extended_model=b_name)
                    for split in ("validation", "later"):
                        group = pair.loc[pair.split.eq(split)]
                        if len(group):
                            tables["paired_loss_intervals"].extend(intervals(group, dict(**key, split=split)))
                    if case.name in {"total", "ovx", "own", "directional_ovx", "external_ovx", "production"}:
                        tables["crisis_sensitivity"].extend(crisis_rows(pair, key))
                    if tags[a_name]["kind"] in BOTH and tags[b_name]["kind"] in BOTH:
                        tables["state_agreement"].extend(agreement(one, two, key))
                for a_name, b_name in combinations(models, 2):
                    a, b = models[a_name], models[b_name]
                    if a[0].kind != b[0].kind or a[0].student != b[0].student:
                        continue
                    if set(b[0].terms) < set(a[0].terms):
                        a_name, b_name, a, b = b_name, a_name, b, a
                    if not set(a[0].terms) < set(b[0].terms):
                        continue
                    embedded = embed(a[1], a[0], b[0])
                    error = b[0].likelihood(train.y.to_numpy(), b[3], embedded, b[4])[0]-a[2]
                    k0, k1 = len(a[1]), len(b[1])
                    tables["nested_tests"].append(dict(
                        market=oil, sample=case.name, kind=a[0].kind, family="T" if a[0].student else "G",
                        restricted_model=a_name, extended_model=b_name, n=len(train),
                        ll_restricted=a[2], ll_extended=b[2], lr=2*(b[2]-a[2]), added_parameters=k1-k0,
                        aic_restricted=2*k0-2*a[2], aic_extended=2*k1-2*b[2],
                        bic_restricted=np.log(len(train))*k0-2*a[2], bic_extended=np.log(len(train))*k1-2*b[2],
                        restricted_embedding_error=error,
                    ))
                print(oil, case.name, len(paths), "forecast paths", flush=True)
    temporary.replace(dest)
    for oil in OILS:
        for kind in BOTH:
            for tag in ("VO", "VOS"):
                name = model_id(kind, tag, "T")
                one, two = (selected_paths[oil, case, name] for case in ("ovx", "start2010"))
                tables["state_agreement"].extend(agreement(
                    one, two, dict(market=oil, sample="start2010 vs ovx", restricted_model=name, extended_model=name)))
    for name, output in tables.items():
        save(pd.DataFrame(output), name)


if __name__ == "__main__":
    main()
