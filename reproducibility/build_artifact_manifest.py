#!/usr/bin/env python3

from pathlib import Path
import csv
import hashlib

ROOT = Path(__file__).resolve().parents[1]

SEARCH_ROOTS = [
    ROOT / "r1",
    ROOT / "results" / "r1",
    ROOT / "reproducibility",
]

EXCLUDE_NAMES = {
    "artifact_manifest.csv",
}

EXCLUDE_PARTS = {
    "__pycache__",
    ".pytest_cache",
}

EXTENSIONS = {
    ".py",
    ".json",
    ".jsonl",
    ".csv",
    ".md",
    ".txt",
    ".toml",
    ".yaml",
    ".yml",
}


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(
                1024 * 1024
            ),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


files = []

for base in SEARCH_ROOTS:

    if not base.exists():
        continue

    for path in base.rglob("*"):

        if not path.is_file():
            continue

        if path.name in EXCLUDE_NAMES:
            continue

        if any(
            part in EXCLUDE_PARTS
            for part in path.parts
        ):
            continue

        if path.suffix.lower() \
                not in EXTENSIONS:
            continue

        files.append(path)


files = sorted(
    set(files)
)

out = (
    ROOT
    / "reproducibility"
    / "artifact_manifest.csv"
)

with out.open(
    "w",
    newline="",
    encoding="utf-8",
) as f:

    writer = csv.writer(f)

    writer.writerow(
        [
            "path",
            "bytes",
            "sha256",
        ]
    )

    for path in files:

        writer.writerow(
            [
                path.relative_to(ROOT),
                path.stat().st_size,
                sha256(path),
            ]
        )


print(
    f"Wrote {len(files)} "
    f"artifacts to {out}"
)
