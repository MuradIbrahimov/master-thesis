"""Acquire underlying EIA Henry Hub observations and Yahoo XLE adjusted closes."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage12"
OUT = ROOT / "results/12_connectedness"
DATA.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
GAS_URL = "https://www.eia.gov/dnav/ng/hist_xls/RNGWHHDd.xls"
XLE_URL = (
    "https://query1.finance.yahoo.com/v8/finance/chart/XLE?period1=946684800"
    "&period2=1793059200&interval=1d&events=div%2Csplits&includeAdjustedClose=true"
)


def download(url, path):
    if not path.exists():
        request = urllib.request.Request(
            url, headers={"User-Agent": "Mozilla/5.0 Stage12-Thesis/1.0"}
        )
        with urllib.request.urlopen(request, timeout=40) as response:
            path.write_bytes(response.read())
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    gas_raw = DATA / "RNGWHHDd.xls"
    xle_raw = DATA / "XLE_yahoo_chart.json"
    gas_hash = download(GAS_URL, gas_raw)
    xle_hash = download(XLE_URL, xle_raw)
    gas = pd.read_excel(gas_raw, sheet_name="Data 1", header=2)
    gas = gas.rename(
        columns={gas.columns[0]: "date", gas.columns[1]: "henry_hub_usd_per_mmbtu"}
    )
    gas.date = pd.to_datetime(gas.date, errors="raise")
    gas.henry_hub_usd_per_mmbtu = pd.to_numeric(
        gas.henry_hub_usd_per_mmbtu, errors="coerce"
    )
    assert gas.date.is_unique and gas.date.is_monotonic_increasing
    gas.to_csv(DATA / "henry_hub_eia_prices.csv", index=False)
    chart = json.loads(xle_raw.read_text(encoding="utf-8"))["chart"]
    assert chart["error"] is None and len(chart["result"]) == 1
    data = chart["result"][0]
    timestamps = pd.to_datetime(data["timestamp"], unit="s", utc=True).tz_convert(
        "America/New_York"
    )
    close = data["indicators"]["quote"][0]["close"]
    adjusted = data["indicators"]["adjclose"][0]["adjclose"]
    xle = pd.DataFrame(
        {
            "date": timestamps.tz_localize(None).normalize(),
            "xle_close_usd_split_adjusted": close,
            "xle_adjclose_usd_total_return_basis": adjusted,
        }
    )
    xle = xle.dropna(subset=["xle_adjclose_usd_total_return_basis"]).sort_values("date")
    assert xle.date.is_unique and xle.date.is_monotonic_increasing
    assert (xle.xle_adjclose_usd_total_return_basis > 0).all()
    xle.to_csv(DATA / "xle_adjusted_prices.csv", index=False)
    events = data.get("events", {})
    metadata = dict(
        gas_source="EIA RNGWHHDd.xls, underlying source named by FRED DHHNGSP",
        fred_series="https://fred.stlouisfed.org/series/DHHNGSP",
        fred_csv_attempt="Direct FRED CSV and text endpoints timed out; official underlying EIA XLS used",
        gas_url=GAS_URL,
        xle_url=XLE_URL,
        xle_field="indicators.adjclose[0].adjclose",
        xle_adjustment="Yahoo Adj Close: split/dividend-adjusted according to its historical-price page",
        xle_exchange_timezone="America/New_York",
        gas_sha256=gas_hash,
        xle_sha256=xle_hash,
        gas_rows=len(gas),
        gas_start=str(gas.date.min().date()),
        gas_end=str(gas.date.max().date()),
        xle_rows=len(xle),
        xle_start=str(xle.date.min().date()),
        xle_end=str(xle.date.max().date()),
        xle_split_event_count=len(events.get("splits", {})),
        xle_dividend_event_count=len(events.get("dividends", {})),
        raw_snapshot_file_mtime_utc={
            "gas": datetime.fromtimestamp(
                gas_raw.stat().st_mtime, timezone.utc
            ).isoformat(),
            "xle": datetime.fromtimestamp(
                xle_raw.stat().st_mtime, timezone.utc
            ).isoformat(),
        },
        processed_utc=datetime.now(timezone.utc).isoformat(),
    )
    (OUT / "source_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(metadata)


if __name__ == "__main__":
    main()
