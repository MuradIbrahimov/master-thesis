"""Download Stage 17 source snapshots and record their hashes without updating old data."""

import argparse
import csv
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode, urljoin
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo
from datetime import datetime

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage17"
RAW = DATA / "raw"
RESULTS = ROOT / "results/stage17"
START = date(2000, 1, 1)
CUTOFF = date(2026, 10, 26)
EIA = "https://www.eia.gov"
EIA_TERMS = EIA + "/about/copyrights_reuse.php"
FRED = "https://fred.stlouisfed.org"
ALFRED = "https://alfred.stlouisfed.org"
SSGA = "https://www.ssga.com/us/en/intermediary/etfs"
ICE = "https://status.ice.com/products/219/Brent-Crude-Futures/expiry"
WPSR = EIA + "/petroleum/supply/weekly/archive/"
PSM = EIA + "/petroleum/supply/monthly/archive/"

# name, identifier, frequency, canonical unit, provider description
EIA_SERIES = [
    (
        "us_crude",
        "MCRFPUS2",
        "M",
        "kb/d",
        "US field production of crude oil including lease condensate",
    ),
    (
        "us_petroleum_demand",
        "MTTUPUS2",
        "M",
        "kb/d",
        "US total petroleum products supplied, domestic consumption proxy",
    ),
    (
        "us_refinery_utilization",
        "WPULEUS3",
        "W",
        "% capacity",
        "US refinery percent utilization of operable capacity",
    ),
    (
        "us_crude_stocks",
        "WCESTUS1",
        "W",
        "kbbl",
        "US ending commercial crude-oil stocks excluding SPR",
    ),
    (
        "us_distillate_stocks",
        "WDISTUS1",
        "W",
        "kbbl",
        "US ending distillate fuel-oil stocks, all sulfur grades",
    ),
    (
        "us_ulsd_output",
        "MD0RP_NUS_2",
        "M",
        "kb/d",
        "US refinery and blender net production of distillate fuel oil, 0 to 15 ppm sulfur",
    ),
    (
        "diesel_spot",
        "EER_EPD2DXL0_PF4_Y35NY_DPG",
        "D",
        "USD/gal",
        "New York Harbor ULSD No. 2 diesel spot price",
    ),
    (
        "heating_oil_spot",
        "EER_EPD2F_PF4_Y35NY_DPG",
        "D",
        "USD/gal",
        "New York Harbor No. 2 heating oil spot price",
    ),
    (
        "gasoline_spot",
        "EER_EPMRU_PF4_Y35NY_DPG",
        "D",
        "USD/gal",
        "New York Harbor regular reformulated gasoline spot price",
    ),
    ("wti_front", "RCLC1", "D", "USD/bbl", "NYMEX WTI contract 1 settlement"),
    ("wti_second", "RCLC2", "D", "USD/bbl", "NYMEX WTI contract 2 settlement"),
    (
        "distillate_front",
        "EER_EPD2F_PE1_Y35NY_DPG",
        "D",
        "USD/gal",
        "NYMEX New York Harbor heating oil, later ULSD, contract 1 settlement",
    ),
    (
        "distillate_second",
        "EER_EPD2F_PE2_Y35NY_DPG",
        "D",
        "USD/gal",
        "NYMEX New York Harbor heating oil, later ULSD, contract 2 settlement",
    ),
    (
        "rbob_front",
        "EER_EPMRR_PE1_Y35NY_DPG",
        "D",
        "USD/gal",
        "NYMEX NY Harbor RBOB contract 1 settlement",
    ),
    (
        "rbob_second",
        "EER_EPMRR_PE2_Y35NY_DPG",
        "D",
        "USD/gal",
        "NYMEX NY Harbor RBOB contract 2 settlement",
    ),
    ("gas_front", "RNGC1", "D", "USD/MMBtu", "NYMEX Henry Hub contract 1 settlement"),
    ("gas_second", "RNGC2", "D", "USD/MMBtu", "NYMEX Henry Hub contract 2 settlement"),
]
FRED_SERIES = [
    (
        "usd_broad",
        "DTWEXBGS",
        "D",
        "index 2006-01=100",
        "Fed nominal broad trade-weighted US dollar index",
    ),
    (
        "usd_broad_legacy",
        "DTWEXB",
        "D",
        "index 1997-01=100",
        "Fed discontinued goods-only broad dollar index, separate methodology",
    ),
    ("effr", "DFF", "D", "%", "Effective federal funds rate"),
    (
        "fed_target_upper",
        "DFEDTARU",
        "D",
        "%",
        "FOMC federal funds target range upper limit",
    ),
    (
        "fed_target_lower",
        "DFEDTARL",
        "D",
        "%",
        "FOMC federal funds target range lower limit",
    ),
    (
        "fed_target_pre2008",
        "DFEDTAR",
        "D",
        "%",
        "FOMC federal funds point target before transition to range",
    ),
    ("treasury_2y", "DGS2", "D", "%", "US two-year constant-maturity Treasury yield"),
    ("treasury_10y", "DGS10", "D", "%", "US ten-year constant-maturity Treasury yield"),
    (
        "us_cpi",
        "CPIAUCSL",
        "M",
        "index 1982–84=100",
        "BLS CPI for all urban consumers, all items, seasonally adjusted",
    ),
    (
        "us_indpro",
        "INDPRO",
        "M",
        "index 2017=100",
        "Fed total industrial production, seasonally adjusted",
    ),
    (
        "us_nonfarm",
        "PAYEMS",
        "M",
        "thousands of jobs",
        "BLS total nonfarm payroll employment, seasonally adjusted",
    ),
    (
        "us_unemployment",
        "UNRATE",
        "M",
        "%",
        "BLS civilian unemployment rate, seasonally adjusted",
    ),
    (
        "china_cli",
        "CHNLOLITONOSTSAM",
        "M",
        "long-term average=100",
        "OECD China amplitude-adjusted composite leading indicator",
    ),
    (
        "vix",
        "VIXCLS",
        "D",
        "index points",
        "Cboe 30-day S&P 500 implied volatility index close",
    ),
    (
        "ovx",
        "OVXCLS",
        "D",
        "index points",
        "Cboe 30-day USO implied volatility index close",
    ),
]


def eia_url(identifier, frequency):
    category = "ng" if identifier.startswith("RNG") else "pet"
    return f"{EIA}/dnav/{category}/hist_xls/{identifier}{frequency.lower()}.xls"


def fred_url(identifier):
    return f"{FRED}/graph/fredgraph.csv?id={identifier}&cosd=1998-01-01&coed=2026-10-26"


def product_api_url(identifier, section, start, end):
    query = urlencode(
        {
            "api_key": "DEMO_KEY",
            "frequency": "daily",
            "data[0]": "value",
            "facets[series][]": identifier,
            "start": start,
            "end": end,
            "sort[0][column]": "period",
            "sort[0][direction]": "asc",
            "length": 5000,
        }
    )
    return f"https://api.eia.gov/v2/petroleum/pri/{section}/data/?{query}"


BASE = {
    f"{name}.xls": eia_url(identifier, frequency)
    for name, identifier, frequency, _, _ in EIA_SERIES
    if not name.startswith(("distillate_", "rbob_", "gasoline_spot"))
}
for name, identifier, _, _, _ in EIA_SERIES:
    if name.startswith(("distillate_", "rbob_", "gasoline_spot")):
        section = "spt" if name.endswith("_spot") else "fut"
        for number, (start, end) in enumerate(
            (("1999-01-01", "2012-12-31"), ("2013-01-01", str(CUTOFF)))
        ):
            BASE[f"{name}_{number}.json"] = product_api_url(
                identifier, section, start, end
            )
BASE.update(
    {
        f"{name}.csv": fred_url(identifier)
        for name, identifier, _, _, _ in FRED_SERIES
        if name not in {"vix", "ovx"}
    }
)
BASE.update(
    {
        "international_monthly.csv": EIA
        + "/international/data/csv/petroleum_monthly.csv",
        "international_annual.csv": EIA
        + "/international/data/csv/petroleum_annual.csv",
        "steo_oct26.xlsx": EIA + "/outlooks/steo/archives/oct26_base.xlsx",
        "wpsr_index.html": WPSR,
        "psm_index.html": PSM,
        "psm_current.html": EIA + "/petroleum/supply/monthly/",
        "brent_expiries.html": ICE,
        "gdp_vintages.xlsx": "https://apps.bea.gov/national/xls/gdp-gdi-vintage-history.xlsx",
        "cpi_release_dates.txt": ALFRED + "/release/downloaddates?rid=10&ff=txt",
        "employment_release_dates.txt": ALFRED + "/release/downloaddates?rid=50&ff=txt",
        "indpro_release_dates.txt": ALFRED + "/release/downloaddates?rid=13&ff=txt",
        "fomc_calendar.html": "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
        "baker_rigs.html": "https://rigcount.bakerhughes.com/na-rig-count",
    }
)
for ticker in ("xle", "xop", "spy"):
    BASE[f"{ticker}_nav.xlsx"] = (
        f"{SSGA}/library-content/products/fund-data/etfs/us/navhist-us-en-{ticker}.xlsx"
    )
    BASE[f"{ticker}_distributions.json"] = (
        "https://www.ssga.com/bin/v1/ssmp/fund/dividend-distribution"
        f"?country=us&language=en&role=intermediary&product=etfs&ticker={ticker.upper()}"
    )
for year in range(2000, 2021):
    BASE[f"fomc_{year}.html"] = (
        f"https://www.federalreserve.gov/monetarypolicy/fomchistorical{year}.htm"
    )


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download(job):
    name, urls = job
    path = RAW / name
    errors = []
    for url in urls:
        for attempt in range(2):
            try:
                request = Request(url)
                with urlopen(request, timeout=30) as response:
                    payload = response.read()
                suffix = path.suffix
                valid_signature = {
                    ".xls": payload.startswith(b"\xd0\xcf\x11\xe0"),
                    ".xlsx": payload.startswith(b"PK"),
                    ".csv": b"," in payload.splitlines()[0]
                    and not payload.lstrip().startswith(b"<"),
                    ".json": payload.lstrip().startswith((b"[", b"{")),
                }.get(suffix, bool(payload))
                if not valid_signature:
                    raise ValueError(f"Invalid content for {suffix}")
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(path.suffix + ".tmp")
                temporary.write_bytes(payload)
                temporary.replace(path)
                return name, {
                    "url": url,
                    "download_date": datetime.now(ZoneInfo("Europe/Vilnius"))
                    .date()
                    .isoformat(),
                    "bytes": len(payload),
                    "sha256": sha(path),
                    "status": "collected",
                }
            except (OSError, ValueError, IndexError) as error:
                errors.append(f"{url}: {error}")
                if isinstance(error, HTTPError) and error.code not in {
                    429,
                    500,
                    502,
                    503,
                    504,
                }:
                    break
                if attempt == 0:
                    time.sleep(0.75)
    return name, {"url": urls[0], "status": "unavailable", "attempts": errors}


def archive_jobs():
    weekly = (RAW / "wpsr_index.html").read_text(encoding="utf-8", errors="replace")
    dates = sorted(
        set(re.findall(r'href="([^"\s]+/wpsr_(20\d\d_\d\d_\d\d)\.php)"', weekly))
    )
    for relative, date_code in dates:
        if date.fromisoformat(date_code.replace("_", "-")) <= CUTOFF:
            base = urljoin(WPSR, relative).rsplit("/", 1)[0]
            folders = (
                ("download", "csv") if date_code[:4] >= "2020" else ("csv", "download")
            )
            yield (
                f"weekly/{date_code}.csv",
                tuple(f"{base}/{folder}/table1.csv" for folder in folders),
            )
    monthly = (RAW / "psm_index.html").read_text(encoding="utf-8", errors="replace")
    links = sorted(
        set(re.findall(r'href="([^"\s]+/psm_(20\d\d_\d\d)\.(?:php|html))"', monthly))
    )
    known = {issue for _, issue in links}
    for year, months in ((2025, range(1, 13)), (2026, range(1, 11))):
        for month in months:
            issue = f"{year}_{month:02d}"
            if issue not in known:
                links.append((f"{PSM}{year}/{issue}/psm_{issue}.php", issue))
    for relative, issue in links:
        yield f"monthly/{issue}.html", (urljoin(PSM, relative),)


def collect(jobs, ledger, workers, retry):
    todo = []
    for name, urls in jobs:
        item = ledger.get(name, {})
        if item.get("status") == "collected":
            if sha(RAW / name) != item["sha256"]:
                raise ValueError(f"Snapshot was changed: {name}")
        elif not item or retry:
            todo.append((name, urls))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, (name, item) in enumerate(pool.map(download, todo), 1):
            ledger[name] = item
            if index % 20 == 0 or index == len(todo):
                save_ledger(ledger)
                print(f"Sources recorded: {index}/{len(todo)}", flush=True)


def save_ledger(ledger):
    path = RAW / "manifest.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--base-only", action="store_true")
    parser.add_argument("--retry-unavailable", action="store_true")
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RAW / "manifest.json"
    ledger = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    collect(
        ((name, (url,)) for name, url in BASE.items()),
        ledger,
        args.workers,
        args.retry_unavailable,
    )
    if not args.base_only:
        collect(archive_jobs(), ledger, args.workers, args.retry_unavailable)
    with (RESULTS / "source_failures_local.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["file", "attempts"])
        writer.writerows(
            (name, " | ".join(item["attempts"]))
            for name, item in ledger.items()
            if item["status"] == "unavailable"
        )


if __name__ == "__main__":
    main()
