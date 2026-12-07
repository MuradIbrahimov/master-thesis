"""Verify Stage 23 against the preceding checkout and replay prior checks in memory."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT / "data/stage23"
OUT = ROOT / "results/stage23"
BASELINE = "8512b218de9fd010b3f9f7f34af50b559c979255"
ALLOWED = {".gitignore", "REPRODUCIBILITY.md", "results/stage21/audit_ledger.csv"}
sys.path.insert(0, str(ROOT / "code/stage22"))
from design22 import sha256, stage17_save


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def save(frame, name, local=False):
    stage17_save(frame, (LOCAL if local else OUT) / f"{name}.csv")


def capture():
    LOCAL.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    path = LOCAL / "prework.json"
    if path.exists():
        return
    assert git("rev-parse", "HEAD") == BASELINE
    files = set(git("ls-files").splitlines())
    for directory in (
        "archives",
        "code",
        "data",
        "notebooks",
        "reports",
        "results",
        "thesis",
    ):
        files.update(
            p.relative_to(ROOT).as_posix()
            for p in (ROOT / directory).rglob("*")
            if p.is_file()
            and "__pycache__" not in p.parts
            and p.suffix not in {".tmp", ".pyc", ".nbi", ".nbc"}
        )
    hashes = {
        file: sha256(ROOT / file)
        for file in sorted(files)
        if (ROOT / file).is_file()
        and not file.startswith(("code/stage23/", "data/stage23/", "results/stage23/"))
    }
    path.write_text(
        json.dumps(
            dict(
                commit=BASELINE,
                status=git("status", "--short", "--branch"),
                files=hashes,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Recorded {len(hashes):,} baseline hashes", flush=True)


def preservation():
    values = json.loads((LOCAL / "prework.json").read_bytes())
    assert values["commit"] == BASELINE
    hashes = values["files"]
    for file in hashes.keys() - ALLOWED:
        assert sha256(ROOT / file) == hashes[file], file
    changes = git("diff", "--name-only", BASELINE).splitlines()
    assert all(
        f in ALLOWED or f.startswith(("code/stage23/", "results/stage23/"))
        for f in changes
    )
    return len(hashes.keys() - ALLOWED)


def replay():
    from types import SimpleNamespace

    import design22
    import integrity
    import verify_applications
    import verify22

    replay_rows = []
    stage21_git = integrity.git
    stage21_hash = integrity.sha256
    stage22_hash = design22.sha256
    stage22_subprocess = design22.subprocess
    req = subprocess.check_output(
        ["git", "show", "19e7fe358ceaba86a6a6f36de6426565ea462c7e:requirements.txt"],
        cwd=ROOT,
    )
    old_digest = integrity.receipt()["files"]["requirements.txt"]["sha256"]
    assert old_digest in {
        hashlib.sha256(req).hexdigest(),
        hashlib.sha256(req.replace(b"\n", b"\r\n")).hexdigest(),
    }

    def earlier_requirements(path):
        return old_digest if path == ROOT / "requirements.txt" else stage21_hash(path)

    def before_stage22(*args):
        if args[:2] == ("diff", "--name-only"):
            return stage21_git(*args, "19e7fe358ceaba86a6a6f36de6426565ea462c7e")
        return stage21_git(*args)

    ledger = "results/stage21/audit_ledger.csv"
    old_ledger = subprocess.check_output(
        ["git", "show", f"{BASELINE}:{ledger}"], cwd=ROOT
    )
    old_ledger_hash = json.loads((LOCAL / "prework.json").read_bytes())["files"][ledger]
    assert old_ledger_hash in {
        hashlib.sha256(old_ledger).hexdigest(),
        hashlib.sha256(old_ledger.replace(b"\n", b"\r\n")).hexdigest(),
    }

    def earlier_ledger(path):
        return old_ledger_hash if path == ROOT / ledger else stage22_hash(path)

    def stage22_diff(args, **kwargs):
        assert args == ["git", "diff", "--name-only", design22.BASELINE]
        return stage22_subprocess.check_output([*args, BASELINE], **kwargs)

    for module, pattern in (
        (verify_applications, "application_verification"),
        (verify22, "verification"),
    ):
        canonical = pd.read_csv(module.OUT / f"{pattern}.csv")
        original = module.save

        def compare(frame, name, original=original, canonical=canonical):
            assert name == pattern
            pd.testing.assert_frame_equal(frame, canonical)

        module.save = compare
        if module is verify_applications:
            integrity.git = before_stage22
            integrity.sha256 = earlier_requirements
        else:
            design22.sha256 = earlier_ledger
            design22.subprocess = SimpleNamespace(check_output=stage22_diff)
            design22.source_hashes.cache_clear()
        try:
            module.main()
        finally:
            module.save = original
            integrity.git = stage21_git
            integrity.sha256 = stage21_hash
            design22.sha256 = stage22_hash
            design22.subprocess = stage22_subprocess
            design22.source_hashes.cache_clear()
        print(f"Replayed {module.__name__}: {len(canonical)} checks", flush=True)
        replay_rows.append(
            dict(procedure=module.__name__, checks=len(canonical), status="pass")
        )
    save(pd.DataFrame(replay_rows), "prior_verification_replay")


if __name__ == "__main__":
    capture()
    replay()
