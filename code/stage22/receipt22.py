"""Capture prior Git and local research bytes before generating Stage 22 results."""

import json

from design22 import BASELINE, LOCAL, ROOT, preservation, sha256
from integrity import git


def main():
    LOCAL.mkdir(parents=True, exist_ok=True)
    dest = LOCAL / "prework.json"
    if not dest.exists():
        tracked = set(git("ls-tree", "-r", "--name-only", BASELINE).splitlines())
        changed = git("diff", "--name-only", BASELINE).splitlines()
        allowed = {".gitignore", "REPRODUCIBILITY.md", "requirements.txt"}
        assert all(
            name in allowed or name.startswith(("code/stage22/", "results/stage22/"))
            for name in changed
        )
        for folder in (
            "code",
            "data",
            "results",
            "archives",
            "thesis",
            "notebooks",
            "reports",
        ):
            tracked.update(
                path.relative_to(ROOT).as_posix()
                for path in (ROOT / folder).rglob("*")
                if path.is_file()
                and "__pycache__" not in path.parts
                and path.suffix not in {".tmp", ".pyc", ".nbi", ".nbc"}
            )
        files = {
            name: sha256(ROOT / name)
            for name in sorted(tracked)
            if (ROOT / name).is_file()
            and not name.startswith(
                ("code/stage22/", "data/stage22/", "results/stage22/")
            )
        }
        dest.write_text(
            json.dumps(
                {
                    "commit": BASELINE,
                    "checkout": git("rev-parse", "HEAD"),
                    "status": git("status", "--short", "--branch"),
                    "files": files,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    print(f"{preservation():,} baseline files verified", flush=True)


if __name__ == "__main__":
    main()
