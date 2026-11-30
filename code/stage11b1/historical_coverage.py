"""Audit every expected timestamp in the eight-window historical design."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage11b1"
OLD = ROOT / "data/stage11b/sampled_archive"
NEW = DATA / "complement_archive"
OUT = ROOT / "results/11b1"


def main():
    old = []
    new = []
    for year in range(2015, 2027):
        x = pd.read_csv(
            OLD / f"{year}_file_manifest.csv", dtype={"file_timestamp_utc": str}
        )
        old.append(
            x[["file_timestamp_utc", "status"]].rename(
                columns={"file_timestamp_utc": "timestamp_utc"}
            )
        )
        y = pd.read_csv(NEW / f"{year}_file_ledger.csv", dtype={"timestamp_utc": str})
        new.append(y[["timestamp_utc", "status"]])
    old = pd.concat(old, ignore_index=True)
    new = pd.concat(new, ignore_index=True)
    listed = pd.read_csv(DATA / "complement_manifest.csv", dtype={"timestamp_utc": str})
    days = pd.date_range("2015-02-19", "2026-10-26", freq="D")
    expected = pd.DataFrame(
        {
            "timestamp_utc": [
                f"{day:%Y%m%d}{hour:02d}0000"
                for day in days
                for hour in range(0, 24, 3)
            ]
        }
    )
    expected["design"] = (
        expected.timestamp_utc.str[8:10]
        .astype(int)
        .mod(6)
        .eq(0)
        .map({True: "archived_four", False: "complement_four"})
    )
    four = expected.loc[expected.design.eq("archived_four")].merge(
        old, on="timestamp_utc", how="left", validate="one_to_one"
    )
    extra = (
        expected.loc[expected.design.eq("complement_four")]
        .merge(
            listed[["timestamp_utc"]],
            on="timestamp_utc",
            how="left",
            indicator=True,
            validate="one_to_one",
        )
        .drop(columns="_merge")
    )
    extra = extra.merge(new, on="timestamp_utc", how="left", validate="one_to_one")
    combined = pd.concat([four, extra], ignore_index=True).sort_values("timestamp_utc")
    combined["status"] = combined.status.fillna("not_in_manifest")
    combined["day"] = combined.timestamp_utc.str[:8]
    assert len(combined) == len(days) * 8 and combined.timestamp_utc.is_unique
    combined.to_csv(OUT / "historical_source_coverage.csv", index=False)
    print(combined.groupby(["design", "status"]).size().to_string())


if __name__ == "__main__":
    main()
