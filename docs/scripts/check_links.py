#!/usr/bin/env python3
"""Check relative Markdown links, heading anchors, and text hygiene in docs.

Usage:
  python3 docs/scripts/check_links.py [ROOT]

Scans README.md, F6_NPU.md, HANDOFF.md, and docs/**/*.md by default. External
links (http/https/mailto) are ignored. Relative file links are resolved from
the containing document; fragment-only and cross-file .md links are checked
against GitHub-style heading slugs.

It also scans those Markdown files and this checker for non-ASCII characters
and disallowed control characters, so invisible, bidirectional, or mixed
Unicode punctuation cannot slip back into the documentation.
"""

from __future__ import annotations

import os
import re
import sys
import unicodedata
from pathlib import Path
from urllib.parse import unquote

DEFAULT_FILES = ("README.md", "F6_NPU.md", "HANDOFF.md")
FENCE_RE = re.compile(r"^\s*(```|~~~)")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
LINK_RE = re.compile(r"(?<!!)\[[^\]]*\]\(([^)]+)\)")
IMAGE_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")


def slugify(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"[^\w\s-]", "", text)
    text = text.replace(" ", "-")
    return text


def anchors_for(path: Path) -> set[str]:
    anchors: set[str] = set()
    counts: dict[str, int] = {}
    in_fence = False
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        match = HEADING_RE.match(line)
        if not match:
            continue
        base = slugify(match.group(2))
        index = counts.get(base, 0)
        counts[base] = index + 1
        anchors.add(base if index == 0 else f"{base}-{index}")
    return anchors


def doc_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for name in DEFAULT_FILES:
        path = root / name
        if path.is_file():
            files.append(path)
    docs = root / "docs"
    if docs.is_dir():
        files.extend(sorted(docs.rglob("*.md")))
    return files


def check_unicode(root: Path, files: list[Path]) -> list[str]:
    errors: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        try:
            display = path.resolve().relative_to(root.resolve())
        except ValueError:
            display = path
        for lineno, line in enumerate(text.split("\n"), start=1):
            for col, ch in enumerate(line, start=1):
                code = ord(ch)
                if (
                    code > 0x7E
                    or (code < 0x20 and ch not in ("\n", "\t"))
                    or code == 0x7F
                ):
                    name = unicodedata.name(ch, "UNKNOWN")
                    errors.append(
                        f"{display}:{lineno}:{col}: forbidden character "
                        f"U+{code:04X} ({name})"
                    )
    return errors


def parse_target(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith("<") and ">" in raw:
        return raw[1 : raw.index(">")]
    # Strip an optional Markdown title: [text](path "title")
    return raw.split()[0] if raw else raw


def check(root: Path) -> list[str]:
    errors: list[str] = []
    files = doc_files(root)
    cache: dict[Path, set[str]] = {}
    checked_links = 0
    checked_anchors = 0

    for source in files:
        in_fence = False
        for lineno, line in enumerate(
            source.read_text(encoding="utf-8", errors="replace").splitlines(), start=1
        ):
            if FENCE_RE.match(line):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            targets = [m.group(1) for m in LINK_RE.finditer(line)]
            targets.extend(m.group(1) for m in IMAGE_RE.finditer(line))
            for raw_target in targets:
                target = parse_target(raw_target)
                if not target:
                    continue
                if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target):
                    continue
                if target.startswith("//"):
                    continue
                checked_links += 1
                path_part, _, fragment = target.partition("#")
                path_part = unquote(path_part)
                fragment = unquote(fragment)
                if not path_part:
                    target_path = source
                else:
                    target_path = (source.parent / path_part).resolve()
                try:
                    target_path.relative_to(root.resolve())
                except ValueError:
                    errors.append(
                        f"{source.relative_to(root)}:{lineno}: link escapes repository: {target}"
                    )
                    continue
                if not target_path.exists():
                    errors.append(
                        f"{source.relative_to(root)}:{lineno}: missing target: {target}"
                    )
                    continue
                if fragment and target_path.is_file() and target_path.suffix.lower() == ".md":
                    anchors = cache.get(target_path)
                    if anchors is None:
                        anchors = anchors_for(target_path)
                        cache[target_path] = anchors
                    checked_anchors += 1
                    if fragment not in anchors:
                        errors.append(
                            f"{source.relative_to(root)}:{lineno}: missing anchor "
                            f"#{fragment} in {target_path.relative_to(root)}"
                        )
    print(
        f"Checked {len(files)} Markdown files, {checked_links} relative links, "
        f"{checked_anchors} anchors."
    )
    return errors


def main() -> int:
    root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
    link_errors = check(root)
    markdown_files = doc_files(root)
    unicode_targets = markdown_files + [Path(__file__).resolve()]
    unicode_errors = check_unicode(root, unicode_targets)
    print(
        f"Unicode scan: {len(markdown_files)} Markdown files + "
        f"docs/scripts/check_links.py: "
        + (
            "OK (ASCII only; no control or bidi characters)."
            if not unicode_errors
            else f"FAIL ({len(unicode_errors)} forbidden character(s))."
        )
    )
    if link_errors:
        print(f"FAIL: {len(link_errors)} broken link/anchor(s):", file=sys.stderr)
        for error in link_errors:
            print(f"  {error}", file=sys.stderr)
    if unicode_errors:
        print(
            f"FAIL: {len(unicode_errors)} forbidden Unicode/control character(s):",
            file=sys.stderr,
        )
        for error in unicode_errors:
            print(f"  {error}", file=sys.stderr)
    if link_errors or unicode_errors:
        return 1
    print("OK: all relative links and anchors resolve.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
