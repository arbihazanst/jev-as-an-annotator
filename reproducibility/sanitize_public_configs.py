#!/usr/bin/env python3

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# These fields are operational details, not needed to reproduce
# the scientific analyses.
REMOVE_KEYS = {
    "api_key",
    "apikey",
    "token",
    "password",
    "secret",
    "credential_source",

    "visible_models",

    "host",
    "hostname",
    "server",
    "server_ip",
    "remote_host",

    "ssh",
    "ssh_host",
    "ssh_user",
    "ssh_port",
    "tunnel",
    "proxyjump",
    "proxycommand",
    "identityfile",

    "base_url",
    "ollama_base_url",
    "server_url",
    "endpoint_url",
}


def sanitize(value, removed, prefix=""):

    if isinstance(value, dict):

        clean = {}

        for key, item in value.items():

            normalized = str(key).lower()

            full_key = (
                f"{prefix}.{key}"
                if prefix
                else str(key)
            )

            if normalized in REMOVE_KEYS:
                removed.append(full_key)
                continue

            clean[key] = sanitize(
                item,
                removed,
                full_key,
            )

        return clean

    if isinstance(value, list):
        return [
            sanitize(
                item,
                removed,
                prefix,
            )
            for item in value
        ]

    return value


targets = sorted(
    ROOT.glob(
        "results/r1/**/run_config.json"
    )
)

if not targets:
    print(
        "No results/r1/**/run_config.json "
        "files found."
    )

for path in targets:

    try:
        data = json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )
    except Exception as exc:
        print(
            f"SKIP {path.relative_to(ROOT)}: "
            f"{exc}"
        )
        continue

    removed = []

    clean = sanitize(
        data,
        removed,
    )

    if removed:

        path.write_text(
            json.dumps(
                clean,
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

        print(
            f"SANITIZED "
            f"{path.relative_to(ROOT)}"
        )

        for key in removed:
            print(
                f"    removed: {key}"
            )

    else:
        print(
            f"OK        "
            f"{path.relative_to(ROOT)}"
        )
