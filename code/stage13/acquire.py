"""Download and inventory the researchers' two published OPEC workbooks."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage13"
OUT = ROOT / "results/13_opec_shocks"
BASE = "https://raw.githubusercontent.com/riccardo-degasperi/OPEC-surprises/main/"
FILES = ("OPECshocks_shared_Jun25.xlsx", "OPECshocks_shared_Jun23.xlsx", "README.md")


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    inventory = []
    sheets = []
    columns = []
    for name in FILES:
        path = DATA / name
        if not path.exists():
            request = urllib.request.Request(
                BASE + name, headers={"User-Agent": "Stage13 thesis numerical audit"}
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                path.write_bytes(response.read())
        content = path.read_bytes()
        inventory.append(
            dict(
                source_file=name,
                url=BASE + name,
                bytes=len(content),
                sha256=hashlib.sha256(content).hexdigest(),
            )
        )
        if path.suffix == ".xlsx":
            book = pd.ExcelFile(path)
            for sheet in book.sheet_names:
                d = pd.read_excel(path, sheet_name=sheet, header=None)
                sheets.append(
                    dict(
                        source_file=name,
                        sheet=sheet,
                        rows=d.shape[0],
                        columns=d.shape[1],
                        nonempty_cells=int(d.notna().sum().sum()),
                        first_rows=json.dumps(
                            d.head(5).fillna("").astype(str).values.tolist()
                        ),
                    )
                )
                for index in range(d.shape[1]):
                    values = d.iloc[:, index]
                    columns.append(
                        dict(
                            source_file=name,
                            sheet=sheet,
                            column_index=index,
                            first_nonempty_values=json.dumps(
                                values.dropna().head(6).astype(str).tolist()
                            ),
                            nonmissing=int(values.notna().sum()),
                        )
                    )
    pd.DataFrame(inventory).to_csv(OUT / "source_inventory.csv", index=False)
    pd.DataFrame(sheets).to_csv(OUT / "workbook_sheets.csv", index=False)
    pd.DataFrame(columns).to_csv(OUT / "workbook_raw_columns.csv", index=False)
    print(
        pd.DataFrame(sheets)[["source_file", "sheet", "rows", "columns"]].to_string(
            index=False
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
