#!/usr/bin/env python3
"""
Verify bundled reproducibility JSONs (or a full local archive) against
Supplementary Table S6 (`SHA256_MANIFEST_49.json`).

Usage:
    python reproducibility_artifacts/verify_sha256_manifest.py --check-bundled
    python reproducibility_artifacts/verify_sha256_manifest.py --archive-root /path/to/archive --s4-work-root /path/to/s4_work
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST_PATH = HERE / "SHA256_MANIFEST_49.json"


def sha256_file(path: Path) -> tuple[int, str]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            h.update(chunk)
    return total, h.hexdigest().upper()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify SHA-256 digests and byte sizes against SHA256_MANIFEST_49.json."
    )
    parser.add_argument(
        "--check-bundled",
        action="store_true",
        help="Verify all compact JSONs bundled inside reproducibility_artifacts/.",
    )
    parser.add_argument(
        "--archive-root",
        type=str,
        default=os.environ.get("SLPM_ARCHIVE_ROOT", ""),
        help="Optional full archive root for Panel A (items 1-30) and Panel B fallback.",
    )
    parser.add_argument(
        "--s4-work-root",
        type=str,
        default=os.environ.get("SLPM_WORK_ROOT", ""),
        help="Optional Sprint 4 work root for Panel B (items 31-49) if stored separately.",
    )
    args = parser.parse_args()

    if not args.check_bundled and not args.archive_root:
        args.check_bundled = True

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    items = manifest["files"]

    checked = 0
    passed = 0
    failures: list[str] = []

    for item in items:
        rel = item["archive_relative_path"]
        exp_bytes = int(item["bytes"])
        exp_sha = str(item["sha256"]).upper()

        target: Path | None = None
        if args.check_bundled:
            if not item.get("bundled_in_repo"):
                continue
            target = HERE / rel
        else:
            arch_root = Path(args.archive_root)
            cand = arch_root / rel
            if not cand.exists() and rel.startswith("advisor_revision_s4/work/") and args.s4_work_root:
                sub_rel = rel[len("advisor_revision_s4/work/") :]
                cand = Path(args.s4_work_root) / sub_rel
            target = cand

        checked += 1
        if target is None or not target.exists():
            failures.append(f"MISSING: {rel} (looked at {target})")
            continue

        actual_bytes, actual_sha = sha256_file(target)
        if actual_bytes != exp_bytes or actual_sha != exp_sha:
            failures.append(
                f"MISMATCH: {rel} | expected ({exp_bytes} B, {exp_sha}) "
                f"got ({actual_bytes} B, {actual_sha})"
            )
            continue

        passed += 1

    mode = "bundled" if args.check_bundled else "full-archive"
    print(f"[SHA256-VERIFY:{mode}] checked={checked} passed={passed} failed={len(failures)}")
    if failures:
        for msg in failures:
            print(f"  ERROR: {msg}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
