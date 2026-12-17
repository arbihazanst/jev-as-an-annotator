#!/usr/bin/env python3

from __future__ import annotations

import ipaddress
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]

TEXT_EXTENSIONS = {
    ".py",
    ".md",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".txt",
    ".sh",
    ".bash",
    ".zsh",
    ".example",
}

MAX_FILE_SIZE = 5 * 1024 * 1024


PATTERNS = [
    (
        "API key",
        re.compile(
            rb'\bsk-(?:or-v1-)?'
            rb'[A-Za-z0-9_-]{20,}'
        ),
    ),
    (
        "Bearer token",
        re.compile(
            rb'(?i)\bBearer\s+'
            rb'[A-Za-z0-9._~+/=-]{20,}'
        ),
    ),
    (
        "Private key",
        re.compile(
            rb'-----BEGIN '
            rb'(?:RSA |OPENSSH |EC |DSA )?'
            rb'PRIVATE KEY-----'
        ),
    ),
    (
        "Password assignment",
        re.compile(
            rb'(?im)\b'
            rb'(?:password|passwd)'
            rb'\s*[:=]\s*'
            rb'[^\s#]{6,}'
        ),
    ),
    (
        "SSH IdentityFile",
        re.compile(
            rb'(?im)^\s*IdentityFile\s+\S+'
        ),
    ),
    (
        "SSH ProxyJump",
        re.compile(
            rb'(?im)^\s*ProxyJump\s+\S+'
        ),
    ),
    (
        "SSH ProxyCommand",
        re.compile(
            rb'(?im)^\s*ProxyCommand\s+\S+'
        ),
    ),
    (
        "SSH connection details",
        re.compile(
            rb'(?i)\bssh\b'
            rb'[^\n]{0,300}'
            rb'[A-Za-z0-9_.-]+@'
            rb'[A-Za-z0-9_.-]+'
        ),
    ),
    (
        "Private model inventory",
        re.compile(
            rb'["\']visible_models["\']'
            rb'\s*:'
        ),
    ),
]


IP_RE = re.compile(
    rb'(?<![\d.])'
    rb'(?:\d{1,3}\.){3}'
    rb'\d{1,3}'
    rb'(?![\d.])'
)


SECRET_FILENAME_RE = re.compile(
    r'(?i)(^|/)'
    r'(?:\.env|id_rsa|id_ed25519|'
    r'authorized_keys|known_hosts)'
    r'(?:$|[./])'
)


def tracked_files():

    proc = subprocess.run(
        [
            "git",
            "-C",
            str(ROOT),
            "ls-files",
            "-z",
        ],
        stdout=subprocess.PIPE,
        check=True,
    )

    return [
        item.decode(
            "utf-8",
            errors="replace",
        )
        for item in proc.stdout.split(
            b"\0"
        )
        if item
    ]


def is_public_ip(raw):

    try:
        addr = ipaddress.ip_address(
            raw.decode("ascii")
        )
    except Exception:
        return False

    return not (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_unspecified
        or addr.is_reserved
    )


findings = []

for rel in tracked_files():

    # The auditor contains security keywords in its own detection rules.
    # Do not scan the auditor against itself.
    if rel == "reproducibility/security_audit.py":
        continue

    # .env.example is deliberately allowed.
    if (
        SECRET_FILENAME_RE.search(rel)
        and rel != ".env.example"
    ):
        findings.append(
            (
                rel,
                ["Secret-like filename tracked"],
            )
        )
        continue

    path = ROOT / rel

    if not path.is_file():
        continue

    suffix = path.suffix.lower()

    if suffix not in TEXT_EXTENSIONS:
        continue

    try:
        if path.stat().st_size > MAX_FILE_SIZE:
            continue

        data = path.read_bytes()

    except Exception:
        continue

    issues = set()

    for label, pattern in PATTERNS:

        if pattern.search(data):
            issues.add(label)

    for candidate in IP_RE.findall(
        data
    ):
        if is_public_ip(candidate):
            issues.add(
                "Public IP address"
            )

    if issues:
        findings.append(
            (
                rel,
                sorted(issues),
            )
        )


if findings:

    print(
        "SECURITY AUDIT FAILED\n"
    )

    for path, issues in findings:

        print(path)

        for issue in issues:
            print(
                f"    [!] {issue}"
            )

    print()
    print(
        "No secret values were printed."
    )

    sys.exit(1)


print(
    "SECURITY AUDIT PASSED"
)

print(
    "No tracked API keys, passwords, "
    "private keys, public IPs, SSH routing, "
    "or serialized private model inventories "
    "were detected."
)
