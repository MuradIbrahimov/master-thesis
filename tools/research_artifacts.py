"""Verify the baseline manifest and restore lossless research archives."""

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs" / "baseline-artifacts.csv"
ARCHIVES = ROOT / "docs" / "archives.csv"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def checked_archive(archive: str, expected: str) -> Path:
    path = ROOT / archive
    if sha256(path) != expected:
        raise ValueError(f"Archive SHA-256 mismatch: {archive}")
    return path


def verify_file(path: Path, entry: dict[str, str]) -> None:
    verify_digest(sha256(path), entry)


def verify_digest(digest: str, entry: dict[str, str]) -> None:
    if digest not in {entry["sha256"], entry["checkout_sha256"]}:
        raise ValueError(f"Baseline SHA-256 mismatch: {entry['path']}")


def notebook_evidence(raw: bytes) -> dict:
    notebook = json.loads(raw)
    notebook["cells"] = [
        cell for cell in notebook["cells"] if cell["cell_type"] != "markdown"
    ]
    for cell in notebook["cells"]:
        metadata = cell["metadata"]
        if "jupyter" in metadata:
            metadata["jupyter"].pop("outputs_hidden", None)
            if not metadata["jupyter"]:
                del metadata["jupyter"]
    return notebook


def verify_historical_entries(entries: list[dict[str, str]]) -> None:
    for entry in entries:
        if entry["storage"] not in {"git-history", "notebook"}:
            continue
        try:
            original = subprocess.check_output(
                ["git", "cat-file", "blob", entry["git_blob"]],
                cwd=ROOT,
                stderr=subprocess.PIPE,
            )
        except subprocess.CalledProcessError as error:
            raise ValueError(
                f"Missing original Git blob for {entry['path']}. "
                "Fetch the repository history before running full verification."
            ) from error
        verify_digest(hashlib.sha256(original).hexdigest(), entry)
        if entry["storage"] == "notebook":
            current = (ROOT / entry["path"]).read_bytes()
            if notebook_evidence(current) != notebook_evidence(original):
                raise ValueError(
                    f"Notebook execution or outputs changed: {entry['path']}"
                )


def verify_or_restore(
    restore: bool = False,
    groups: tuple[str, ...] = (),
    destination_root: Path = ROOT,
) -> None:
    entries = rows(MANIFEST)
    archive_rows = rows(ARCHIVES)
    known_groups = {entry["group"] for entry in archive_rows}
    if unknown := set(groups) - known_groups:
        raise ValueError(f"Unknown archive groups: {', '.join(sorted(unknown))}")
    selected = [
        entry for entry in archive_rows if not groups or entry["group"] in groups
    ]
    member_count = 0
    for archive in selected:
        members = {
            entry["path"]: entry
            for entry in entries
            if entry["storage"] == archive["archive"]
        }
        source = checked_archive(archive["archive"], archive["sha256"])
        with ZipFile(source) as bundle:
            if sorted(bundle.namelist()) != sorted(members):
                raise ValueError(f"Incomplete or unexpected members: {source.name}")
            for name, entry in members.items():
                relative = PurePosixPath(name)
                if (
                    relative.is_absolute()
                    or ".." in relative.parts
                    or ":" in name
                    or "\\" in name
                ):
                    raise ValueError(f"Invalid archive member: {name}")
                with bundle.open(name) as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if digest != entry["sha256"] or bundle.getinfo(name).file_size != int(
                    entry["bytes"]
                ):
                    raise ValueError(f"Archive member differs from baseline: {name}")
                if restore:
                    destination = destination_root / relative
                    if not destination.resolve().is_relative_to(destination_root):
                        raise ValueError(f"Restore path escapes repository: {name}")
                    if destination.exists():
                        verify_file(destination, entry)
                        continue
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.NamedTemporaryFile(
                        dir=destination.parent, delete=False
                    ) as output:
                        temporary = Path(output.name)
                        output.write(bundle.read(name))
                    try:
                        temporary.replace(destination)
                    finally:
                        temporary.unlink(missing_ok=True)
        member_count += len(members)
        print(f"{archive['group']}: {len(members)} members verified")

    if not restore and not groups:
        tracked = [entry for entry in entries if entry["storage"] == "tree"]
        for entry in tracked:
            verify_file(ROOT / entry["path"], entry)
        verify_historical_entries(entries)
        print(f"{len(tracked)} retained artifacts verified")
        print("Historical documents and notebook execution records verified")
    print(f"{member_count} archived artifacts verified")


def controlled_inputs(source: Path, destination: Path) -> None:
    """Provision independently authorized baseline inputs with checksum checks."""
    for entry in rows(MANIFEST):
        if entry["storage"] != "controlled-input":
            continue
        path = source / entry["path"]
        if not path.is_file():
            continue
        if sha256(path) != entry["sha256"]:
            raise ValueError(
                f"Controlled input differs from archived bytes: {entry['path']}"
            )
        target = destination / entry["path"]
        if target.exists():
            if sha256(target) != entry["sha256"]:
                raise ValueError(f"Existing controlled input differs: {entry['path']}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        print(f"Provisioned {entry['path']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "restore", "provision"))
    parser.add_argument(
        "groups", nargs="*", help="Archive groups from docs/archives.csv"
    )
    parser.add_argument(
        "--source", type=Path, help="Local authorized baseline input directory"
    )
    args = parser.parse_args()
    if args.action == "provision":
        if not args.source or args.groups:
            parser.error("provision requires --source and accepts no archive groups")
        controlled_inputs(args.source.resolve(), ROOT)
    else:
        if args.source:
            parser.error("--source applies to provision")
        verify_or_restore(args.action == "restore", tuple(args.groups))
