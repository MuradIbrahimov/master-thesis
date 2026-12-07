"""Reconcile the archived and expanded data at the original quote intervals."""

import csv
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/stage21"
LOCAL = ROOT / "data/stage21"
P = ROOT / "data/stage17/processed"
HEAD = "94ad9899410498cf852e31eac6e0f204c9d8cfe2"
AUTHORIZED = ROOT.parent / "master_thesis_authorized_evidence"
META = {".gitignore", "REPRODUCIBILITY.md"}

sys.path.insert(0, str(ROOT / "tools"))
from research_artifacts import ARCHIVES, MANIFEST, rows, sha256


def save(frame, name, local=False):
    dest = (LOCAL if local else OUT) / f"{name}.csv"
    temp = dest.with_suffix(".tmp")
    frame.to_csv(
        temp,
        index=False,
        lineterminator="\n",
        float_format="%.12g",
        date_format="%Y-%m-%d",
    )
    temp.replace(dest)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True, encoding="utf-8"
    ).strip()


def receipt():
    path = LOCAL / "prework.json"
    if path.exists():
        return json.loads(path.read_bytes())
    tracked = set(git("ls-tree", "-r", "--name-only", HEAD).splitlines())
    for folder in (
        "data",
        "code",
        "results",
        "archives",
        "thesis",
        "notebooks",
        "reports",
    ):
        tracked.update(
            p.relative_to(ROOT).as_posix()
            for p in (ROOT / folder).rglob("*")
            if p.is_file()
            and not p.is_relative_to(LOCAL)
            and "__pycache__" not in p.parts
            and p.suffix not in {".pyc", ".nbi", ".nbc", ".tmp"}
        )
    tracked = {
        name
        for name in tracked
        if not name.startswith(("code/stage21/", "results/stage21/"))
    }
    files = {
        name: {"sha256": sha256(ROOT / name), "bytes": (ROOT / name).stat().st_size}
        for name in sorted(tracked)
        if (ROOT / name).is_file()
    }
    snapshot = dict(
        commit=HEAD, status=git("status", "--short", "--branch"), files=files
    )
    path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    return snapshot


def baseline():
    snap = receipt()
    assert snap["commit"] == HEAD
    for name in git("diff", "--name-only", HEAD).splitlines():
        assert name in META or name.startswith(("code/stage21/", "results/stage21/")), (
            name
        )
    for name, info in snap["files"].items():
        if name not in META:
            assert sha256(ROOT / name) == info["sha256"], name
    authorized = []
    for row in rows(MANIFEST):
        if row["storage"] == "controlled-input":
            path = AUTHORIZED / row["path"]
            if not path.is_file():
                authorized.append(
                    f"{row['path']} absent from local authorized evidence"
                )
            else:
                assert sha256(path) == row["sha256"], row["path"]
    return len(snap["files"]) - len(META), authorized


def exact_duplicates():
    snapshot = receipt()["files"]
    groups = defaultdict(list)

    def dataset(path):
        return (
            re.search(r"\.(csv(?:\.gz)?|xls[x]?|parquet|tsv|rds|feather)$", path, re.I)
            is not None
        )

    for name, meta in snapshot.items():
        if name.startswith(("data/", "results/")) and dataset(name):
            groups[meta["sha256"]].append(name)
    for row in rows(MANIFEST):
        if row["storage"].startswith("archives/") and dataset(row["path"]):
            entry = row["storage"] + "!" + row["path"]
            groups[row["sha256"]].append(entry)
        if (
            row["storage"] == "controlled-input"
            and (AUTHORIZED / row["path"]).is_file()
            and dataset(row["path"])
        ):
            groups[row["sha256"]].append("authorized-evidence/" + row["path"])
    result = []
    for key, names in sorted(groups.items()):
        if len(names) < 2:
            continue
        canonical = sorted(
            names,
            key=lambda x: (
                x.startswith("data/stage17/"),
                not x.startswith("authorized-evidence/"),
                len(x),
                x,
            ),
        )[0]
        result.append(
            dict(
                group="duplicate",
                stage="cross-stage",
                experiment="exact dataset bytes",
                status="INTENTIONAL VARIATION",
                paths=" | ".join(sorted(names)),
                sha256=key,
                n=len(names),
                evidence=f"Identical payloads. Storage reference {canonical}. Preserve path-based historical dependencies.",
            )
        )
    return result


def compare(name, main, other, columns, tolerance=1e-7):
    assert main.index.is_unique and other.index.is_unique, name
    dates = main.index.intersection(other.index)
    max_error = 0.0
    mismatches = 0
    for column in columns:
        x, y = main.loc[dates, column], other.loc[dates, column]
        a = x.notna() & y.notna()
        if pd.api.types.is_numeric_dtype(x):
            error = (x[a] - y[a]).abs()
            max_error = max(max_error, error.max() if len(error) else 0)
            mismatches += error.gt(tolerance).sum()
        else:
            mismatches += x[a].ne(y[a]).sum()
        mismatches += x.isna().ne(y.isna()).sum()
    return dict(
        group="reconciliation",
        stage="cross-stage",
        experiment=name,
        status="VERIFIED" if mismatches == 0 else "PARTIALLY VERIFIED",
        n=len(dates),
        evidence=f"{len(columns)} columns, {mismatches} mismatching cells, max numerical difference {max_error:.6g}, tolerance {tolerance:g}; exclusive dates {len(main) - len(dates)}/{len(other) - len(dates)}",
    )


def read(name, folder=P, **kwargs):
    return pd.read_csv(folder / f"{name}.csv", low_memory=False, **kwargs)


def close(a, b, tol=1e-7):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0, equal_nan=True)


def new_inputs():
    records = []
    source = read("observations", parse_dates=["observation_date", "available_date"])
    native = {k: g.set_index("observation_date") for k, g in source.groupby("variable")}
    products = read("futures_products", parse_dates=["date"]).set_index("date")
    invest = read("energy_investment", parse_dates=["date"]).set_index("date")
    for oil, symbol in (("brent", "DCOILBRENTEU"), ("wti", "DCOILWTICO")):
        raw = (
            read(symbol, ROOT / "data/raw", parse_dates=["observation_date"])
            .set_index("observation_date")[symbol]
            .dropna()
        )
        prices = native[oil].value.dropna()
        close(prices, raw.loc[prices.index], 1e-10)
        prior = raw.shift()
        safe = raw.gt(0) & prior.gt(0)
        expected = 100 * np.log(raw.where(safe) / prior.where(safe))
        use = products.loc[prices.index]
        close(use[f"{oil}_return_pct"], expected.loc[prices.index])
        origins = raw.index.to_series().shift()
        assert (
            pd.to_datetime(use[f"{oil}_previous_date"])
            .eq(origins.loc[prices.index])
            .all()
        )
        name = "01_brent_max" if oil == "brent" else "01_wti_robustness"
        heritage = read(
            name,
            ROOT / "data/processed",
            parse_dates=["date", "previous_observed_date"],
        ).set_index("date")
        cross = products[[f"{oil}_return_pct"]].copy()
        cross["previous_observed_date"] = pd.to_datetime(
            products[f"{oil}_previous_date"]
        )
        records.append(
            compare(
                f"{oil} archived model input versus Stage 17",
                heritage,
                cross,
                [f"{oil}_return_pct", "previous_observed_date"],
            )
        )
        assert records[-1]["status"] == "VERIFIED"
    full = read("01_brent_max", ROOT / "data/processed").set_index("date")
    matched = read("01_brent_complete_case", ROOT / "data/processed").set_index("date")
    records.append(
        compare(
            "Brent archived maximum versus complete case", full, matched, list(matched)
        )
    )
    assert records[-1]["status"] == "VERIFIED" and len(matched) < len(full)
    common = read(
        "common_market_returns", ROOT / "data/stage12", parse_dates=["date"]
    ).set_index("date")
    for old, key, tab in (
        ("brent", "brent", products),
        ("wti", "wti", products),
        ("gas", "henry_hub", products),
        ("xle", "xle_adjusted_close", invest),
    ):
        key_gap = f"{key}_previous_date"
        origin = pd.to_datetime(common[f"{old}_previous_date"])
        observed = tab.loc[common.index]
        assert pd.to_datetime(observed[key_gap]).eq(origin).all(), key
        close(common[f"{old}_return_pct"], observed[f"{key}_return_pct"], 1e-8)
    archive_exact = (
        common[[f"{name}_previous_date" for name in ("brent", "wti", "gas", "xle")]]
        .nunique(axis=1)
        .eq(1)
    )
    records.append(
        dict(
            group="reconciliation",
            stage="12/18",
            experiment="Stage 12 versus Stage 18 calendar",
            status="INTENTIONAL VARIATION",
            n=len(common),
            evidence=f"All four Stage 12 return and date pairs reconcile. {int(archive_exact.sum())} dates also match every interval start and yield Stage 18's stricter sample.",
        )
    )
    # The first column holds spot endpoints. Use the canonical contract table for the futures endpoints.
    with (P / "futures_products.csv").open(encoding="utf-8", newline="") as stream:
        duplicate = [
            name for name, n in Counter(next(csv.reader(stream))).items() if n > 1
        ]
    with (P / "extended_combined.csv").open(encoding="utf-8", newline="") as stream:
        assert [
            name for name, n in Counter(next(csv.reader(stream))).items() if n > 1
        ] == duplicate
    contracts = read("wti_contracts", parse_dates=["date"]).set_index("date")
    collision = products[["wti_previous_date", "wti_previous_date.1"]].dropna()
    cdates = products.index.intersection(contracts.index)
    assert pd.to_datetime(products.loc[cdates, "wti_previous_date.1"]).equals(
        pd.to_datetime(contracts.loc[cdates, "previous_date"]).rename(
            "wti_previous_date.1"
        )
    )
    close(
        products.loc[cdates, "wti_chained_log_pct"],
        contracts.loc[cdates, "chained_log_pct"],
    )
    negative = pd.Timestamp("2020-04-20")
    assert (
        contracts.loc[negative, "front"] == -37.63
        and products.loc[negative, "wti_level"] == -36.98
    )
    assert contracts.loc["2020-04-20":"2020-04-21", "chained_log_pct"].isna().all()
    assert products.loc["2020-04-20":"2020-04-21", "wti_return_pct"].isna().all()
    assert contracts.index.max() == pd.Timestamp("2024-04-05")
    records.append(
        dict(
            group="reconciliation",
            stage="17",
            experiment="WTI spot versus futures header collision",
            status="CORRECTED",
            paths="data/stage17/processed/futures_products.csv | data/stage17/processed/extended_combined.csv | data/stage17/processed/wti_contracts.csv",
            n=int(collision.iloc[:, 0].ne(collision.iloc[:, 1]).sum()),
            evidence=f"Duplicate header {duplicate}; {len(cdates)} contract rows reconciled. Use the Stage 17 standalone contract file for correct futures origins. Stage 18 uses this file; Stage 19/20 intentionally use the first header for spot origins.",
        )
    )
    for key, panel in (
        ("xle_adjusted_close", invest),
        ("xle_nav_total", invest),
        ("xop_nav_total", invest),
        ("spy_nav_total", invest),
        ("heating_oil_spot", products),
        ("diesel_spot", products),
    ):
        values = native[key].value.dropna()
        dated = panel.loc[panel[f"{key}_level"].notna()]
        close(dated[f"{key}_level"], values.loc[dated.index], 1e-8)
        prior = values.shift()
        returns = 100 * np.log(values.where(values.gt(0)) / prior.where(prior.gt(0)))
        observed = dated.index.intersection(returns.dropna().index)
        close(dated.loc[observed, f"{key}_return_pct"], returns.loc[observed])
        assert (
            pd.to_datetime(dated.loc[observed, f"{key}_previous_date"])
            .eq(values.index.to_series().shift().loc[observed])
            .all()
        )
        records.append(
            dict(
                group="reconciliation",
                stage="17",
                experiment=f"{key} native versus joined calendar",
                status="INTENTIONAL VARIATION",
                n=len(values.index.difference(panel.index)),
                evidence=f"{len(observed)} identical native intervals on the oil spine. Series outside the spine are available in observations.csv; no return was recomputed across an oil-calendar gap.",
            )
        )
    targets = read("ml_targets", parse_dates=["date"])
    assert set(targets.market) == {"brent", "wti"}
    for oil in targets.market.unique():
        t = targets.loc[targets.market.eq(oil)].reset_index(drop=True)
        y = products.loc[t.date, f"{oil}_return_pct"].to_numpy()
        for horizon in (1, 5, 10, 20):
            expected = np.full(len(t), np.nan)
            for i in range(len(t) - horizon):
                if t.split.iloc[i] == t.split.iloc[i + horizon]:
                    expected[i] = np.mean(y[i + 1 : i + horizon + 1] ** 2)
            close(t[f"mean_sq_next_{horizon}"], expected, 3e-7)
            end = pd.to_datetime(t[f"target_end_{horizon}"])
            assert end.notna().eq(pd.Series(np.isfinite(expected))).all()
            assert end.dropna().gt(t.loc[end.notna(), "date"]).all()
    records.append(
        dict(
            group="reconciliation",
            stage="17",
            experiment="Archived next 1/5/10/20 targets and runtime cutoff",
            status="VERIFIED",
            n=len(targets),
            evidence="All eight series/horizon target sequences and split embargoes replayed. The existing target file only covers Brent and WTI.",
        )
    )
    return records


def trace_inputs():
    """Index source expressions, including direct reads outside shared loaders."""
    identifiers = re.compile(
        r"(read_csv|read_excel|read_json|read_parquet|np\.load|load_workbook|\.read_bytes|\.read_text|glob\()"
    )
    name = re.compile(r"\.(csv|csv\.gz|xls|xlsx|json|zip|npz|parquet)\b")
    rows = []
    files = receipt()["files"]
    paths = sorted([*ROOT.glob("code/**/*.py"), *ROOT.glob("notebooks/*.ipynb")])
    for path in paths:
        relative = path.relative_to(ROOT).as_posix()
        if (
            relative.startswith("code/stage21/")
            or path.name == "plot_brent_gpr_figures.py"
        ):
            continue
        cells = (
            [path.read_text(encoding="utf-8")]
            if path.suffix == ".py"
            else [
                "".join(c["source"])
                for c in json.loads(path.read_bytes())["cells"]
                if c["cell_type"] == "code"
            ]
        )
        for cell, body in enumerate(cells, start=1):
            lines = body.splitlines()
            for idx, line in enumerate(lines):
                if identifiers.search(line):
                    fragment = " ".join(
                        x.strip() for x in lines[max(0, idx - 1) : idx + 4]
                    ).strip()
                    rows.append(
                        dict(
                            file=relative,
                            code_cell=cell,
                            line=idx + 1,
                            source_expression=fragment,
                            explicit_file_extension=bool(name.search(fragment)),
                            code_sha256=files.get(relative, {}).get("sha256"),
                        )
                    )
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    LOCAL.mkdir(parents=True, exist_ok=True)
    count, missing = baseline()
    audit = exact_duplicates() + new_inputs()
    save(pd.DataFrame(audit), "input_checks", True)
    references = trace_inputs()
    save(pd.DataFrame(references), "source_read_trace", True)
    print(
        f"{count:,} prior files preserved; {len(references):,} source reads; {len(exact_duplicates())} exact duplicate groups"
    )
    for row in audit:
        if row["group"] == "reconciliation":
            print(row["experiment"], row["evidence"], flush=True)
    print("Controlled input gaps:", missing, flush=True)
    print("Prior archive bundles:", len(rows(ARCHIVES)), flush=True)


if __name__ == "__main__":
    main()
