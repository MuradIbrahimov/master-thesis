# Stage 17 Data expansion and verification

The six new daily panels retain **6,787 Brent or WTI quote dates** from January 4, 2000 through October 26, 2026. They preserve 2000–2015 for training, 2016–2019 for validation, and 2020–October 26, 2026 for previously examined historical evaluation. The original Stage 1 panels are referenced in place. [Series inventory](data_inventory.csv) · [Coverage by panel and split](sample_coverage.csv) · [Missing values](missing_data_summary.csv)

## Sources and coverage

| Series | Observed coverage in the study window |
|---|---|
| World crude and fixed-basket OPEC crude, both including lease condensate | Jan 2000–Aug 2026, 320 months each |
| US crude including lease condensate and US petroleum products supplied | Jan 2000–Sep 2026, 321 months each |
| Commercial crude stocks excluding SPR, distillate stocks and refinery utilization | Jan 7, 2000–Oct 23, 2026, 1,399 weeks each |
| World petroleum and other liquids consumption | 2000–2025 annual, plus Jan 2022–Sep 2026 monthly in the October 2026 STEO edition |
| US refinery and blender net output of 0–15 ppm distillate | Jan 2004–Sep 2026 |
| WTI, Henry Hub and heating oil/ULSD futures, nearby and second settlements | Jan 4, 2000–Apr 5, 2024, with source gaps |
| RBOB futures, nearby and second settlements | Oct 3, 2005–Apr 5, 2024 |
| No. 2 heating oil, Henry Hub and ULSD spot | From Jan 5, 2000, Jan 10, 2000, and Jun 14, 2006 respectively through Oct 26, 2026 |
| XLE adjusted close, XLE and SPY issuer NAV, XOP issuer NAV | XLE adjusted close since Jan 3, 2000. XLE and SPY NAV since Dec 1, 2003. XOP usable NAV since Jun 20, 2006. All through Oct 26, 2026 |
| VIX, OVX and OECD China leading indicator | VIX Jan 3, 2000–Oct 26, 2026. OVX May 10, 2007–Oct 26, 2026. China Jan 2000–Jan 2024 |

The pinned inputs supply Brent, WTI, Henry Hub, XLE adjusted closes, VIX, OVX, four GPR variants, corrected sampled GDELT conflict and threat rates, and the Stage 13 OPEC shock instruments. New FRED downloads add broad-dollar indexes, the effective federal funds rate and policy targets, Treasury yields, CPI, industrial production, payrolls and unemployment. The issuer NAV indexes use each fund’s own trading dates, reinvest cash on ex-dates, and account for the XLE and XOP splits. The XOP inception-day zero is retained in the issuer data and excluded from return calculations. [XLE split](https://www.ssga.com/library-content/products/fund-docs/etfs/us/tax-documents/us-tax-form-state-street-energy-select-sector-spdr-etf-2025.pdf) · [XOP reverse split](https://www.ssga.com/library-content/products/fund-docs/etfs/us/tax-documents/J942-SPDR-SP-Oil-Gas-Exploration-and-Production-ETF-2020-Form-8937.pdf)

The local production extract, `data/stage17/processed/annual_crude_extraction_2000_2020.csv`, covers each year from 2000 to 2020. Multiplying the monthly average daily rates by calendar days gives 24.287 billion barrels of world crude in 2000 and 27.770 billion in 2020. The US totals are 2.131 and 4.154 billion barrels. The fixed OPEC basket totals are 8.712 and 8.415 billion barrels. It uses the eleven countries in the October 2026 STEO definition throughout. The published STEO OPEC crude and spare-capacity estimates are separate snapshots. [EIA international series](https://www.eia.gov/international/data/) · [STEO editions](https://www.eia.gov/outlooks/steo/outlook.php)

## Timing and futures

Economic predictors carry the latest eligible release forward with freshness limits. Verified archive dates enter the panel the next New York calendar day. Where a date could not be tied to the observation, the proxy starts 14 days after a weekly EIA reference date, 76 days after a US petroleum month, 150 days after an international petroleum month, or 65 days after a macro month. Annual consumption uses a 370-day proxy. These lags limit release-date look-ahead. Revised observations and reconstructed GPR still carry vintage risk. Daily futures and equity observations enter on the next calendar day. Spot quotes and some financial releases use two weekdays as a posting proxy. The ML panel records source and availability dates and stores all four future targets separately. [Timing ledger](information_timing.csv) · [EIA publication notes](https://www.eia.gov/petroleum/supply/annual/volume1/pdf/psmnotes.pdf)

The WPSR archive supplies 771 release dates with 459 numeric initial inventory values, and BEA supplies 96 advance GDP growth releases. The event file also includes CPI and employment calendar dates, 46 Fed statements, and 114 OPEC event days. It preserves the EIA prior-week value reported in the same issue. Individually verified release times and pre-release consensus are unavailable in the assembled records. The corresponding fields are blank. [Availability assessment](availability_gaps.csv) · [WPSR archive](https://www.eia.gov/petroleum/supply/weekly/archive/) · [BEA GDP archive](https://www.bea.gov/data/gdp/gross-domestic-product)

EIA contract ranks identify delivery months using its expiry rules and observed settlement calendars. The inferred roll joins the new front quote to the preceding second quote of that delivery month. The panel retains within-contract and chained changes, raw settlements, term spreads and curve direction. These are quote-based measures before costs or position sizing. The May 2020 WTI contract settled at **−$37.63** on April 20. Both adjacent log returns are blank, and the dollar moves remain. ULSD replaces the heating-oil specification from May 2013 delivery. Spot product spreads convert the gallon price using 42 gallons per barrel. [EIA expiry rules](https://www.eia.gov/dnav/pet/TblDefs/pet_pri_fut_tbldef2.asp) · [CME May 2020 expiry](https://www.cmegroup.com/notices/clearing/2020/03/Chadv20-098.pdf) · [ULSD specification](https://www.eia.gov/TODAYinENERGY/detail.php?id=11211)

## Stage 18 samples

| Matched profile | Training | Validation | Later evaluation | Total |
|---|---:|---:|---:|---:|
| Original Brent | 3,750 | 1,020 | 1,725 | 6,495 |
| Original WTI | 3,633 | 1,000 | 1,703 | 6,336 |
| Oil, gas and WTI futures curve with heating-oil spot | 2,375 | 987 | 1,044 | 4,406 |
| Oil and XLE adjusted close | 3,379 | 995 | 1,673 | 6,047 |
| Oil, gas and XLE with matching return interval endpoints | 2,161 | 959 | 1,592 | 4,712 |
| Extended oil, gas, XLE and core fundamentals | 2,471 | 994 | 1,670 | 5,135 |

Start Stage 18 with pairwise coverage on the native spot, product and XLE returns. Use the matched intervals for connectedness comparisons and compare changes with levels for persistent fundamentals.

## Verification and availability

All 59 checks passed. The verifier reproduced 16 processed CSVs byte for byte, checked 515 downloaded snapshots, recalculated 51,108 forward targets, and confirmed 1,012 existing workspace files byte for byte against the prework receipt at Git baseline **f4aa0e9bc540b044c30909532de5a9a0a1d1c7cb**. The receipt covers the earlier datasets, code, notebooks, results, figures and manuscript. [Verification ledger](verification.csv) · [Quality review](data_quality_checks.csv) · [Processed checksums](processed_checksums.csv)

Historical Brent settlements, long-run daily futures volume and open interest, and USO, BNO and OIH adjusted histories remain acquisition gaps. EIA discontinued the public NYMEX series after April 5, 2024. The retrieved ICE expiry listing covers prospective contracts from the acquisition date. ClaimReview can surface individual fact-checked claims. No representative labelled historical oil-market misinformation dataset was verified. GDELT data can support thematic news analysis. [Availability assessment](availability_gaps.csv) · [EIA futures table](https://www.eia.gov/dnav/pet/pet_pri_fut_s1_d.htm) · [ICE Brent](https://www.ice.com/products/219/Brent-Crude-FuturesProduct) · [GDELT data](https://www.gdeltproject.org/data.html) · [Fact Check Explorer](https://newsinitiative.withgoogle.com/resources/trainings/fact-check-explorer/)

Keep raw snapshots and processed panels in the local review copy. EIA allows attributed reuse of its own materials. Cboe, Yahoo, exchange, issuer and OECD series have separate rights. [EIA reuse](https://www.eia.gov/about/copyrights_reuse.php) · [Repository data rights](../../LICENSING.md) · [Reproduction commands](../../REPRODUCIBILITY.md#stage-17-data-preparation)
