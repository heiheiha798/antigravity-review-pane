#!/usr/bin/env python3
"""Release notes extractor, version validator, and GitHub Release helper for Antigravity Review Pane."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path
from typing import Sequence

ROOT_DIR = Path(__file__).resolve().parent.parent
SEMVER_TAG_RE = re.compile(
    r"^v(?P<major>\d+)\.(?P<minor>\d+)\.(?P<patch>\d+)(?:-(?P<pre>[0-9A-Za-z.-]+))?$"
)
SECTION_HEADER_RE = re.compile(
    r"^##\s+\[(?P<ver>[^\]]+)\](?:\s*-\s*(?P<date>\d{4}-\d{2}-\d{2}))?\s*$"
)
REQUIRED_SUBSECTIONS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("New Features", re.compile(r"^###\s+.*new\s+features\b", re.IGNORECASE | re.MULTILINE)),
    (
        "Major Infrastructure Changes",
        re.compile(r"^###\s+.*major\s+infra(?:structure)?\s+changes\b", re.IGNORECASE | re.MULTILINE),
    ),
)

SCAFFOLD_TEMPLATE = """## [{version}] - {today}

### New Features
- **Feature Name**: Summary of user-visible changes.

### Major Infrastructure Changes
- **Infra Change**: Backend, protocol, or performance improvements.

### Verification
- Build, Sidecar server smoke test, and UI verification summary.

### Breaking / Compatibility Notes
- None.
"""


def parse_semver_tag(tag: str) -> str:
    m = SEMVER_TAG_RE.match(tag.strip())
    if not m:
        raise ValueError(f"Invalid release tag {tag!r}; expected 'vX.Y.Z' (e.g. 'v0.0.1').")
    ver = f"{m.group('major')}.{m.group('minor')}.{m.group('patch')}"
    if m.group("pre"):
        ver += f"-{m.group('pre')}"
    return ver


def check_version_parity(expected_ver: str) -> None:
    mismatches: list[str] = []

    plugin_json = json.loads((ROOT_DIR / "plugin.json").read_text(encoding="utf-8"))
    if plugin_json.get("version") != expected_ver:
        mismatches.append(f"plugin.json={plugin_json.get('version')!r}")

    ui_pkg = json.loads((ROOT_DIR / "ui" / "package.json").read_text(encoding="utf-8"))
    if ui_pkg.get("version") != expected_ver:
        mismatches.append(f"ui/package.json={ui_pkg.get('version')!r}")

    init_text = (ROOT_DIR / "server" / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r'__version__\s*=\s*"([^"]+)"', init_text)
    srv_ver = m.group(1) if m else None
    if srv_ver != expected_ver:
        mismatches.append(f"server/__init__.py={srv_ver!r}")

    if mismatches:
        raise ValueError(
            f"Version mismatch for v{expected_ver}: {', '.join(mismatches)}"
        )


def extract_changelog_section(changelog_text: str, tag: str) -> str:
    target_ver = parse_semver_tag(tag)
    aliases = {target_ver, f"v{target_ver}"}
    lines = changelog_text.splitlines()
    start_idx: int | None = None
    end_idx = len(lines)

    for idx, line in enumerate(lines):
        m = SECTION_HEADER_RE.match(line.strip())
        if not m:
            continue
        ver = m.group("ver").strip()
        if start_idx is None:
            if ver in aliases:
                start_idx = idx + 1
        else:
            end_idx = idx
            break

    if start_idx is None:
        raise ValueError(
            f"Section '## [{target_ver}]' not found in CHANGELOG.md. "
            f"Run `python3 scripts/create_release.py --scaffold {tag}`."
        )

    body = "\n".join(lines[start_idx:end_idx]).strip()
    if not body:
        raise ValueError(f"Section '## [{target_ver}]' in CHANGELOG.md is empty.")

    missing = [lbl for lbl, pat in REQUIRED_SUBSECTIONS if not pat.search(body)]
    if missing:
        raise ValueError(
            f"Release {tag} is missing required CHANGELOG subsection(s): {', '.join(missing)}"
        )
    return f"{body}\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render/publish GitHub Release from CHANGELOG.md")
    parser.add_argument("--tag", help="Release tag (e.g. v0.0.1)")
    parser.add_argument("--scaffold", metavar="TAG", help="Print a CHANGELOG template for TAG")
    parser.add_argument("--changelog", default=str(ROOT_DIR / "CHANGELOG.md"))
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--out-notes", help="Write rendered Markdown notes to path")
    parser.add_argument("--check-versions", action="store_true", help="Verify plugin/ui/server versions match tag")
    parser.add_argument("--publish", action="store_true", help="Create or update GitHub Release via gh CLI")
    args = parser.parse_args(argv)

    if args.scaffold:
        ver = parse_semver_tag(args.scaffold)
        print(SCAFFOLD_TEMPLATE.format(version=ver, today=date.today().isoformat()))
        return 0

    if not args.tag:
        parser.error("--tag is required unless --scaffold is provided")

    ver = parse_semver_tag(args.tag)
    if args.check_versions:
        check_version_parity(ver)

    changelog_text = Path(args.changelog).read_text(encoding="utf-8")
    notes = extract_changelog_section(changelog_text, args.tag)

    if args.out_notes:
        Path(args.out_notes).write_text(notes, encoding="utf-8")
    elif args.render_only or not args.publish:
        print(notes)

    if args.publish:
        with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as tmp:
            tmp.write(notes)
            notes_path = tmp.name
        view = subprocess.run(["gh", "release", "view", args.tag], capture_output=True)
        if view.returncode == 0:
            subprocess.run(
                ["gh", "release", "edit", args.tag, "--title", f"Review Pane {args.tag}", "--notes-file", notes_path],
                check=True,
            )
        else:
            subprocess.run(
                ["gh", "release", "create", args.tag, "--title", f"Review Pane {args.tag}", "--notes-file", notes_path],
                check=True,
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
