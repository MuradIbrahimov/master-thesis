"""Fit the post-crisis training-window sensitivity with the same estimation engine."""

import hashlib
import json
from pathlib import Path

import numpy as np

from fit import BOTH, VO, Case, Layout, arrays, embed, fingerprint, fit_point, model_id, sample
from prepare import LOCAL, OILS, SEED, save_json

POST_CRISIS = Case("start2010", (*VO, "s"), (("VO", VO), ("VOS", (*VO, "s"))), year=2010)


def build():
    rows = []
    stamp = Path(__file__).read_bytes()
    for market in OILS:
        train = sample(market, POST_CRISIS).query("split == 'training'")
        for kind in BOTH:
            previous = None
            for tag, terms in POST_CRISIS.specs:
                layout = Layout(kind, terms, True)
                y, x, cuts, scale = arrays(train, terms)
                base = fingerprint(layout, train, y, x, cuts, scale)
                key = hashlib.sha256(base.encode() + stamp).hexdigest()
                path = LOCAL / "fits" / f"{key}.json"
                if path.exists():
                    fit = json.loads(path.read_bytes())
                else:
                    warm = [("embedded_VO", embed(previous[1], previous[0], layout))] if previous else []
                    fit = fit_point(layout, y, x, cuts, [SEED, int(key[:8], 16)], warm, 4)
                    fit = dict(fingerprint=key, scaling=scale, parents=[name for name, _ in warm], **fit)
                    save_json(path, fit)
                best = fit["best"]
                if best is None:
                    raise ValueError(f"No valid post-crisis fit for {market} {kind} {tag}")
                rows.append(dict(market=market, sample=POST_CRISIS.name, kind=kind, tag=tag, family="T",
                                 terms=terms, train_n=len(train), status="valid", cache=key,
                                 model=model_id(kind, tag, "T")))
                previous = layout, np.asarray(best["theta"])
    return rows
