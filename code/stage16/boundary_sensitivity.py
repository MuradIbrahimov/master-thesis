"""Profile sensitivity to the per-state GARCH persistence ceiling."""

import numpy as np

from bootstrap import effect_vector
from estimate import FAMILIES, MARKETS, SEED, design, existing, fit, sample
from model import PERSISTENCE_CAP, expand
from validate import write

LOOSER_CAP = 0.9999


def execute():
    rows, starts = [], []
    for j, market in enumerate(MARKETS):
        _, train, scale = sample(market, "primary")
        y = train[f"{market.lower()}_return_pct"].to_numpy()
        x = design(train, scale, "MG5")
        for f, (family, student) in enumerate(FAMILIES.items()):
            a = existing(market, "primary", "MG5", family)
            b = existing(market, "primary", "MG4", family)
            if not a["best"] or not b["best"]:
                rows.append(
                    dict(market=market, family=family, status="primary_model_failed")
                )
                continue
            reference = np.array(a["best"]["theta"])
            competitors = [
                ("primary_MG5", reference),
                ("embedded_MG4", expand(np.array(b["best"]["theta"]), "MG4", "MG5")),
            ]
            seed = SEED + 72000 + 10 * j + f
            result = fit(
                y,
                x,
                "MG5",
                student,
                seed,
                competitors,
                n_starts=4,
                persistence_cap=LOOSER_CAP,
            )
            key = dict(
                market=market,
                family=family,
                original_cap=PERSISTENCE_CAP,
                sensitivity_cap=LOOSER_CAP,
                seed=seed,
            )
            starts.extend(dict(**key, **attempt) for attempt in result["attempts"])
            winner = result["best"]
            if winner:
                theta = np.array(winner["theta"])
                direction = {
                    f"primary_{k}": v for k, v in effect_vector(reference, x).items()
                }
                direction.update(effect_vector(theta, x))
                rows.append(
                    dict(
                        **key,
                        status="valid_density_fit",
                        delta_ll=winner["llf"] - a["best"]["llf"],
                        high_filtered=winner["high_filtered"],
                        crossing_fraction=winner["crossing_fraction"],
                        low_persistence=theta[8],
                        high_persistence=theta[12],
                        boundary=winner["boundary"],
                        valid_starts=result["valid_count"],
                        **direction,
                    )
                )
            else:
                rows.append(dict(**key, status="no_valid_optimum"))
    write("persistence_cap_sensitivity", rows)
    write("persistence_cap_starts", starts)


if __name__ == "__main__":
    execute()
