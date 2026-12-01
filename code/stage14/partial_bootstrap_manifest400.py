"""Inventory saved B/C bootstrap checkpoints without calculating partial tests."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import defaultdict

from simulate import OUT, SEED, DGP_CODES

CHECKPOINTS = OUT / "bootstrap_extension_checkpoints"
PARAMETERS = OUT / "bootstrap_extension_outer_params"
TARGET = 49


def inspect():
    files = sorted(CHECKPOINTS.glob("*.json"))
    manifest = []
    counts = defaultdict(lambda: defaultdict(int))
    keys = set()
    problems = []
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        dgp = data["dgp"]
        rep = int(data["replication"])
        inner = int(data["inner"])
        key = (dgp, rep, inner)
        if key in keys:
            problems.append(f"duplicate {key}")
        keys.add(key)
        if (
            not re.fullmatch(r"[BC]_[0-9]{2}_[0-9]{3}\.json", path.name)
            or path.name != f"{dgp}_{rep:02d}_{inner:03d}.json"
        ):
            problems.append(f"name mismatch {path.name}")
        prefix = f"SeedSequence([{SEED},{DGP_CODES[dgp]},{rep}"
        if (
            data["return_seed_stream"] != prefix + f",31,{inner}])"
            or data["optimizer_seed_stream"] != prefix + f",41,{inner + 1}])"
        ):
            problems.append(f"seed mismatch {path.name}")
        counts[dgp][rep] += int(bool(data["valid"]))
        manifest.append(
            dict(
                path=str(path.relative_to(OUT)).replace("\\", "/"),
                dgp=dgp,
                replication=rep,
                inner=inner,
                valid=bool(data["valid"]),
                bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
    progress = {
        dgp: dict(
            new_draws=sum(1 for item in manifest if item["dgp"] == dgp),
            complete_new_outer=sum(counts[dgp][rep] >= TARGET for rep in range(1, 30)),
            incomplete_new_outer=sum(
                0 < counts[dgp][rep] < TARGET for rep in range(1, 30)
            ),
            unstarted_new_outer=sum(counts[dgp][rep] == 0 for rep in range(1, 30)),
            valid_draws=sum(counts[dgp].values()),
            pilot_complete_outer=1,
        )
        for dgp in ("B", "C")
    }
    payload = dict(
        status="incomplete; job stopped at user request; no new jobs launched",
        intended_new_draws=2 * 29 * TARGET,
        saved_new_draws=len(manifest),
        saved_outer_parameter_files=len(list(PARAMETERS.glob("*.json"))),
        original_pilot_draws=98,
        progress=progress,
        partial_tests_excluded_from_rejection_rates=True,
        checkpoint_verification="PASS" if not problems else "FAIL",
        problems=problems,
    )
    with (OUT / "bootstrap_extension_checkpoint_manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "path",
                "dgp",
                "replication",
                "inner",
                "valid",
                "bytes",
                "sha256",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest)
    (OUT / "bootstrap_extension_progress_400.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))
    return not problems


if __name__ == "__main__":
    raise SystemExit(0 if inspect() else 1)
