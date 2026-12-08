"""Capture and verify the Stage 24 research baseline before isolated execution."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT / "data/stage24"
OUT = ROOT / "results/stage24"
BASELINE = "fdeed2a2ce3449e8c25dff40872be4e8ed45b548"
AUTHORIZED = ROOT.parent / "master_thesis_authorized_evidence"
ALLOWED = {
    ".gitignore",
    ".github/workflows/research-ci.yml",
    "README.md",
    "REPRODUCIBILITY.md",
    "results/stage21/audit_ledger.csv",
    "thesis/08_research_evidence_matrix.md",
}
sys.path.insert(0, str(ROOT / "tools"))
from research_artifacts import rows, sha256


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, encoding="utf-8").strip()


def capture():
    LOCAL.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    receipt = LOCAL / "baseline.json"
    if receipt.exists():
        return json.loads(receipt.read_bytes())
    commit = git("rev-parse", "HEAD")
    assert commit == BASELINE
    status = git("status", "--short", "--branch")
    names = set(git("ls-files").splitlines())
    for directory in (
        "archives",
        "code",
        "data",
        "notebooks",
        "reports",
        "results",
        "thesis",
    ):
        names.update(
            p.relative_to(ROOT).as_posix()
            for p in (ROOT / directory).rglob("*")
            if p.is_file()
            and "__pycache__" not in p.parts
            and p.suffix not in {".tmp", ".pyc", ".nbi", ".nbc"}
        )
    approved = {
        row["path"]: row["sha256"]
        for row in rows(ROOT / "docs/baseline-artifacts.csv")
        if row["storage"] == "controlled-input"
    }
    for path, digest in approved.items():
        assert sha256(AUTHORIZED / path) == digest, path
    files = {
        path: sha256(ROOT / path)
        for path in sorted(names)
        if not path.startswith(("code/stage24/", "data/stage24/", "results/stage24/"))
        and (ROOT / path).is_file()
    }
    for item in rows(ROOT / "results/stage17/processed_checksums.csv"):
        assert files["data/stage17/processed/" + item["dataset"]] == item["sha256"]
    for item in rows(ROOT / "results/stage23/input_provenance.csv"):
        path = item["path"]
        if path != "results/stage21/audit_ledger.csv":
            assert approved.get(path, files.get(path)) == item["sha256"], path
    payload = dict(commit=commit, status=status, files=files, authorized=approved)
    receipt.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Captured {len(files):,} files and {len(approved)} controlled snapshot digests",
        flush=True,
    )
    return payload


def preserved():
    payload = capture()
    observed = payload["files"]
    for path in observed.keys() - ALLOWED:
        assert sha256(ROOT / path) == observed[path], path
    for path, digest in payload["authorized"].items():
        assert sha256(AUTHORIZED / path) == digest, path
    assert all(
        path in ALLOWED or path.startswith(("code/stage24/", "results/stage24/"))
        for path in git("diff", "--name-only", BASELINE).splitlines()
    )
    return len(observed.keys() - ALLOWED)


if __name__ == "__main__":
    capture()
