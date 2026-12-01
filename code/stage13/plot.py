"""Dependency-free SVG of primary event-level coefficients and HC3 intervals."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/13_opec_shocks"


def main():
    d = pd.read_csv(OUT / "local_projection_estimates.csv")
    d = d.loc[d.term.isin(("supply_instrument", "information_instrument"))]
    width, height = 900, 420
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="450" y="25" text-anchor="middle" font-family="Arial" font-size="17">Reduced-form OPEC instrument coefficients (HC3 95% intervals)</text>',
    ]
    top, bottom = 65, 330
    y = lambda value: bottom - (value + 0.65) / 1.3 * (bottom - top)
    for panel, oil in enumerate(("brent", "wti")):
        left = 80 + panel * 430
        right = left + 350
        parts.append(
            f'<text x="{(left + right) / 2}" y="53" text-anchor="middle" font-family="Arial" font-size="14">{oil.capitalize()}</text>'
        )
        for tick in (-0.6, -0.3, 0, 0.3, 0.6):
            yy = y(tick)
            parts.append(
                f'<line x1="{left}" y1="{yy:.1f}" x2="{right}" y2="{yy:.1f}" stroke="{("#777" if tick == 0 else "#ddd")}" stroke-width="{(1.5 if tick == 0 else 0.7)}"/>'
            )
            if panel == 0:
                parts.append(
                    f'<text x="{left - 9}" y="{yy + 4:.1f}" text-anchor="end" font-family="Arial" font-size="11">{tick:+.1f}</text>'
                )
        for horizon in (1, 5, 10):
            xx = left + 45 + ((horizon - 1) / 9) * 260
            parts.append(
                f'<text x="{xx:.1f}" y="350" text-anchor="middle" font-family="Arial" font-size="12">{horizon}</text>'
            )
            for term, offset, color in (
                ("supply_instrument", -9, "#165a8a"),
                ("information_instrument", 9, "#b44a40"),
            ):
                row = d.loc[
                    d.oil.eq(oil) & d.horizon.eq(horizon) & d.term.eq(term)
                ].iloc[0]
                x = xx + offset
                lo = y(row.ci95_low)
                hi = y(row.ci95_high)
                mid = y(row.estimate)
                parts.append(
                    f'<line x1="{x:.1f}" y1="{lo:.1f}" x2="{x:.1f}" y2="{hi:.1f}" stroke="{color}" stroke-width="2"/>'
                )
                for yy in (lo, hi):
                    parts.append(
                        f'<line x1="{x - 4:.1f}" y1="{yy:.1f}" x2="{x + 4:.1f}" y2="{yy:.1f}" stroke="{color}" stroke-width="2"/>'
                    )
                parts.append(
                    f'<circle cx="{x:.1f}" cy="{mid:.1f}" r="4" fill="{color}"/>'
                )
    parts.extend(
        [
            '<text x="450" y="378" text-anchor="middle" font-family="Arial" font-size="12">Future trading observations</text>',
            '<text x="450" y="399" text-anchor="middle" font-family="Arial" font-size="11">Blue: supply-news instrument · Red: information instrument · Log RV per native PC unit</text>',
            "</svg>",
        ]
    )
    (OUT / "13_primary_coefficients.svg").write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    main()
