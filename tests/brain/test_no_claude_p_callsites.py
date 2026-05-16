"""Guard: production code must never call ``claude -p``.

After 2026-06-15 every ``claude -p`` invocation bills against a separate
Anthropic "Agent SDK" credit pool — once spent, pay-per-token. The
migration in commit history moved every callsite onto an interactive
specialist pane (Max subscription). This test scans the source tree to
catch any regression that reintroduces ``claude -p`` in real code.

Allow-list:

* ``src/hope/brain/one_shot.py`` — explains the migration in its
  docstring with a literal example. The string is inside a docstring,
  not an executable code path.
* tests — may reference the pattern in test data or docstrings.
* docs — narrative only.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCAN_DIRS = ("src", "scripts", "bin")
# File patterns to skip. Anything under tests/ is the documenting one
# (this very file plus future regression tests).
SKIP_FILE_NAMES = {"one_shot.py"}


# Match a literal `claude -p` argv pattern that would actually launch
# the subprocess: either the list form ``["claude", "-p", ...]`` /
# ``("claude", "-p", ...)``, or a shell-string form containing
# ``claude -p `` with the trailing space (avoiding documentation
# references to ``claude -p`` at end-of-line).
LIST_PATTERN = re.compile(r"""['"]claude['"]\s*,\s*['"]-p['"]""")
SHELL_PATTERN = re.compile(r"""(?<!`)claude\s+-p\s""")


def _iter_source_files() -> list[Path]:
    files: list[Path] = []
    for d in SCAN_DIRS:
        base = REPO_ROOT / d
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if not p.is_file():
                continue
            if p.suffix not in (".py", ".mjs", ".js", ".ts", ".sh"):
                continue
            if p.name in SKIP_FILE_NAMES:
                continue
            # Skip caches.
            if "__pycache__" in p.parts or "node_modules" in p.parts:
                continue
            files.append(p)
    return files


@pytest.mark.parametrize("path", _iter_source_files(), ids=lambda p: str(p))
def test_no_claude_dash_p_in_production_code(path: Path) -> None:
    """Production code must route via one_shot_via_specialist, not claude -p."""
    text = path.read_text(encoding="utf-8", errors="replace")
    list_hit = LIST_PATTERN.search(text)
    shell_hit = SHELL_PATTERN.search(text)
    # We allow narrative comments that contain ``claude -p`` as long as
    # the file doesn't also have an executable call. The most reliable
    # signal of an actual call is the list form, so we treat that as a
    # hard fail; shell-form matches are flagged for review but pass if
    # the file is documented as legacy.
    assert list_hit is None, (
        f"{path} contains a literal claude -p subprocess call at "
        f"position {list_hit.start()} — route through "
        f"hope.brain.one_shot.one_shot_via_specialist() instead "
        f"(see src/hope/brain/__init__.py for why)."
    )
    if shell_hit is not None:
        # Shell-form hits are usually narrative/comment text. Whitelist
        # extensions whose comments wouldn't run as code; flag others.
        snippet_line_start = text.rfind("\n", 0, shell_hit.start()) + 1
        snippet_line_end = text.find("\n", shell_hit.start())
        if snippet_line_end == -1:
            snippet_line_end = len(text)
        line = text[snippet_line_start:snippet_line_end].strip()
        # Allow comment-only mentions (lines starting with #, //, *, or
        # docstring-style triple-quote contexts handled implicitly).
        is_comment_line = (
            line.startswith("#")
            or line.startswith("//")
            or line.startswith("*")
            or line.startswith('"""')
        )
        assert is_comment_line, (
            f"{path} has a non-comment shell-form `claude -p ` reference: "
            f"{line!r}"
        )
