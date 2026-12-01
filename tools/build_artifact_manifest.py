"""Rebuild the publication manifest and archives from an untouched baseline."""

import argparse
import csv
import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from research_artifacts import ARCHIVES, MANIFEST, ROOT, sha256

BASELINE = "73fac0e3bbb8e0417d6cafad888d315b72ca53d3"
CHECKPOINTS = {
    "stage14-outer": "results/14_simulation/checkpoints_400/",
    "stage14-bootstrap": "results/14_simulation/bootstrap_extension_checkpoints/",
    "stage14c-bootstrap": "results/14c_heavy_tail/bootstrap_checkpoints/",
    "stage14c-simulation": "results/14c_heavy_tail/simulation_checkpoints/",
    "stage16-bootstrap": "results/stage16/bootstrap_checkpoints/",
    "stage16-fits": "results/stage16/checkpoints/",
}
HISTORICAL = (
    "results/14_simulation/pre_resume_",
    "results/stage11a_ovx/11a_fit_attempts_in_progress.csv",
)
CONTROLLED_INPUTS = {
    "data/raw/VIXCLS.csv",
    "data/stage12/XLE_yahoo_chart.json",
    "data/stage12/xle_adjusted_prices.csv",
    "data/stage12/xle_price_return_audit.csv",
    "data/stage13/OPECshocks_shared_Jun23.xlsx",
    "data/stage13/OPECshocks_shared_Jun25.xlsx",
    "results/stage11a_ovx/11a_ovx_fred_download.csv",
}
BASELINE_ONLY = {"results/14_simulation/pilot_memory_snapshot.csv"}


def git(source: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(source), *args])


def zip_name(group: str) -> str:
    return f"archives/{group}.zip"


def storage(path: str) -> str:
    if path in CONTROLLED_INPUTS:
        return "controlled-input"
    if path in BASELINE_ONLY:
        return "archival-ref"
    if path.startswith("notebooks/") and path.endswith(".ipynb"):
        return "notebook"
    if path.startswith("results/") and path.endswith(".md"):
        return "git-history"
    for group, prefix in CHECKPOINTS.items():
        if path.startswith(prefix):
            return zip_name(group)
    if path.startswith(HISTORICAL):
        return zip_name("superseded-run-snapshots")
    return "tree"


def write_csv(path: Path, entries: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(entries[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(entries)


def capture(source: Path) -> list[dict]:
    if git(source, "rev-parse", "HEAD").decode().strip() != BASELINE:
        raise ValueError(f"Expected baseline {BASELINE}")
    files = git(source, "ls-tree", "-rlz", BASELINE).decode("utf-8").split("\0")
    lfs = set(git(source, "lfs", "ls-files", "-n").decode("utf-8").splitlines())
    catalog = []
    inventory = Counter()
    sizes = Counter()
    for row in filter(None, files):
        attributes, path = row.split("\t", 1)
        _, _, git_blob, git_size = attributes.split()
        top = path.split("/")[0]
        inventory[top] += 1
        sizes[top] += int(git_size)
        if top not in {"data", "results", "notebooks"}:
            continue
        target = source / path
        digest = sha256(target)
        size = target.stat().st_size
        lf_digest = ""
        if path in lfs:
            pointer = git(source, "show", f"{BASELINE}:{path}").decode("ascii")
            lfs_digest = re.search(r"oid sha256:([a-f0-9]+)", pointer)[1]
            lfs_size = int(re.search(r"size (\d+)", pointer)[1])
            if (digest, size) != (lfs_digest, lfs_size):
                raise ValueError(f"Fetch and verify Git LFS content first: {path}")
        elif size != int(git_size):
            raw = target.read_bytes()
            normalized = raw.replace(b"\r\n", b"\n")
            blob = hashlib.sha1(
                f"blob {len(normalized)}\0".encode() + normalized
            ).hexdigest()
            if blob != git_blob:
                raise ValueError(f"Working artifact differs from Git: {path}")
            lf_digest = hashlib.sha256(normalized).hexdigest()
        else:
            raw = target.read_bytes()
            blob = hashlib.sha1(f"blob {size}\0".encode() + raw).hexdigest()
            if blob != git_blob:
                raise ValueError(f"Working artifact differs from Git: {path}")
            # A fresh Windows checkout can translate LF-only Git text.
            if b"\x00" not in raw and b"\n" in raw and b"\r\n" not in raw:
                lf_digest = hashlib.sha256(raw.replace(b"\n", b"\r\n")).hexdigest()
        catalog.append(
            dict(
                path=path,
                storage=storage(path),
                bytes=size,
                sha256=digest,
                checkout_sha256=lf_digest,
                git_blob=git_blob,
                git_bytes=git_size,
            )
        )
    summary = dict(
        commit=BASELINE,
        tracked_files=sum(inventory.values()),
        git_blob_bytes=sum(sizes.values()),
        files_by_root=dict(sorted(inventory.items())),
        git_bytes_by_root=dict(sorted(sizes.items())),
    )
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    (MANIFEST.parent / "baseline-tree.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return catalog


def build_archives(source: Path, entries: list[dict]) -> None:
    archives = []
    for group in (*CHECKPOINTS, "superseded-run-snapshots"):
        name = zip_name(group)
        members = [entry for entry in entries if entry["storage"] == name]
        if not members:
            raise ValueError(f"No baseline archive members for {group}")
        path = ROOT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(path, "w") as archive:
            for entry in members:
                info = ZipInfo(entry["path"], date_time=(1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                raw = (source / entry["path"]).read_bytes()
                if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                    raise ValueError(f"Source changed while archiving {entry['path']}")
                archive.writestr(info, raw, compress_type=ZIP_DEFLATED, compresslevel=9)
        archives.append(
            dict(
                group=group,
                archive=name,
                members=len(members),
                original_bytes=sum(entry["bytes"] for entry in members),
                archive_bytes=path.stat().st_size,
                sha256=sha256(path),
            )
        )
    write_csv(ARCHIVES, archives)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--with-archives", action="store_true")
    args = parser.parse_args()
    entries = capture(args.baseline.resolve())
    write_csv(MANIFEST, entries)
    if args.with_archives:
        build_archives(args.baseline.resolve(), entries)
