#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Joey Stanford
"""Promote or extract release notes from CHANGELOG.md.

Usage:
  release_changelog.py promote --version X.Y.Z --previous-tag vP.Q.R \
      [--date YYYY-MM-DD] [--file CHANGELOG.md]
  release_changelog.py extract --version X.Y.Z [--file CHANGELOG.md]
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
import sys
from pathlib import Path


def find_section(text: str, heading: str) -> tuple[int, int, str]:
    """Return (start, end, section_text) for a `## [heading]` section."""
    pattern = re.compile(rf"^## \[{re.escape(heading)}\][^\n]*\n", re.MULTILINE)
    match = pattern.search(text)
    if not match:
        raise SystemExit(f"CHANGELOG.md has no section for [{heading}]")
    start = match.start()
    next_heading = re.search(r"^## \[", text[match.end() :], re.MULTILINE)
    end = match.end() + next_heading.start() if next_heading else len(text)
    return start, end, text[start:end]


def promote(args: argparse.Namespace) -> None:
    path = Path(args.file)
    text = path.read_text()
    start, end, section = find_section(text, "Unreleased")
    body = section.split("\n", 1)[1].strip("\n")
    if not body.strip():
        raise SystemExit("CHANGELOG.md [Unreleased] has no release notes")

    header = f"## [{args.version}] - {args.date}\n\n"
    replacement = f"## [Unreleased]\n\n{header}{body}\n\n"
    text = text[:start] + replacement + text[end:]

    # Update the Unreleased comparison link and add the new release link.
    compare_base = "https://github.com/rinchen/rcn/compare"
    old_unreleased = re.compile(
        rf"^\[Unreleased\]: {re.escape(compare_base)}/[^\n]+$", re.MULTILINE
    )
    new_links = (
        f"[Unreleased]: {compare_base}/v{args.version}...HEAD\n"
        f"[{args.version}]: {compare_base}/{args.previous_tag}...v{args.version}"
    )
    if old_unreleased.search(text):
        text = old_unreleased.sub(new_links, text, count=1)
    else:
        text = text.rstrip() + "\n\n" + new_links + "\n"

    path.write_text(text)
    print(f"Promoted [Unreleased] to [{args.version}] in {path}")


def extract(args: argparse.Namespace) -> None:
    path = Path(args.file)
    text = path.read_text()
    _, _, section = find_section(text, args.version)
    body = section.split("\n", 1)[1].strip()
    if not body:
        raise SystemExit(f"CHANGELOG.md section [{args.version}] is empty")
    sys.stdout.write(body + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("promote", help="promote [Unreleased] to a release section")
    p.add_argument("--version", required=True)
    p.add_argument("--previous-tag", required=True)
    p.add_argument("--date", default=dt.date.today().isoformat())
    p.add_argument("--file", default="CHANGELOG.md")
    p.set_defaults(func=promote)

    e = sub.add_parser("extract", help="extract release notes for a version")
    e.add_argument("--version", required=True)
    e.add_argument("--file", default="CHANGELOG.md")
    e.set_defaults(func=extract)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
