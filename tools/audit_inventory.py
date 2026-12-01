"""Inventory the baseline code and notebooks without executing research code."""

import argparse
import ast
import csv
import json
import re
import subprocess
from pathlib import Path

LOCAL_PATH = re.compile(
    r"(?i)(?:[a-z]:[\\/](?:users|documents and settings)[\\/]|/home/|/Users/)"
)
CREDENTIALS = re.compile(
    r"(?i)(?:gh[pousr]_[a-z0-9]{20,}|github_pat_[a-z0-9_]{20,}|"
    r"sk-(?:proj-)?[a-z0-9_-]{20,}|AKIA[A-Z0-9]{16}|"
    r"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----|"
    r"(?:api_key|access_token|secret_key|password)\s*[:=]\s*['\"][^'\"]{12,}['\"])"
)


def describe_python(code: str, file: str) -> tuple[str, str, str]:
    tree = ast.parse(code, filename=file)
    imports = set()
    definitions = []
    paths = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(name.name for name in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.add("." * node.level + (node.module or ""))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            definitions.append((node.lineno, node.name))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            value = node.value
            if (
                "\n" not in value
                and len(value) < 160
                and re.search(
                    r"(?:\.(?:csv|xlsx?|json|png|svg|zip|ipynb|R)$|checkpoints|results/|data/)",
                    value,
                )
            ):
                if not LOCAL_PATH.search(value) and not CREDENTIALS.search(value):
                    paths.add(value)
    return (
        " | ".join(sorted(imports)),
        " | ".join(name for _, name in sorted(definitions)),
        " | ".join(sorted(paths)),
    )


def audit(root: Path, destination: Path) -> None:
    files = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z"])
    code_inventory = []
    privacy_counts = []
    for file in filter(None, files.decode("utf-8").split("\0")):
        path = root / file
        if path.suffix.lower() not in {
            ".py",
            ".r",
            ".ipynb",
            ".csv",
            ".md",
            ".txt",
            ".json",
            ".yml",
            ".yaml",
            ".toml",
            ".svg",
            ".cff",
        }:
            continue
        private_matches = 0
        secret_matches = 0
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                # Notebook sources and JSON metadata can escape backslashes.
                unescaped = line.replace("\\\\", "\\")
                if not file.endswith("masterfilelist.txt"):
                    private_matches += len(LOCAL_PATH.findall(unescaped))
                    secret_matches += len(CREDENTIALS.findall(unescaped))
        if private_matches or secret_matches:
            privacy_counts.append((file, private_matches, secret_matches))
        if path.suffix.lower() not in {".py", ".r", ".ipynb", ".yml", ".yaml", ".toml"}:
            continue
        source = path.read_text(encoding="utf-8-sig")
        status = "parsed"
        imports = definitions = paths = ""
        if path.suffix == ".py":
            imports, definitions, paths = describe_python(source, file)
        elif path.suffix == ".ipynb":
            cells = json.loads(source)["cells"]
            python = "\n\n".join(
                "".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"
            )
            try:
                imports, definitions, paths = describe_python(python, file)
            except SyntaxError:
                status = "notebook syntax needs IPython"
        elif path.suffix.lower() == ".r":
            imports = " | ".join(
                sorted(set(re.findall(r"(?:library|require)\((\w+)\)", source)))
            )
            status = "R imports scanned"
        else:
            status = "configuration inventoried"
        code_inventory.append((file, status, imports, definitions, paths))

    destination.mkdir(parents=True, exist_ok=True)
    for filename, header, entries in (
        (
            "dependency-inventory.csv",
            ("path", "status", "imports", "definitions", "path_literals"),
            code_inventory,
        ),
        (
            "privacy-scan.csv",
            ("path", "local_path_pattern_matches", "credential_pattern_matches"),
            privacy_counts,
        ),
    ):
        with (destination / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(entries)
    print(f"{len(code_inventory)} source and configuration files inventoried")
    print(f"{len(privacy_counts)} files flagged for manual privacy review")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    audit(args.baseline.resolve(), args.destination.resolve())
