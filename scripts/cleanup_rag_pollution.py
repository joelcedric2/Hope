"""Delete verify-script pollution and Standing-by post-stores from the RAG.

Targets:

* ``source LIKE 'hope-verify%'`` — every row the verify script wrote.
* ``source LIKE 'recipe:%'`` rows whose content carries one of the verify
  fingerprints (``verify-recipe-…``, ``verify the loop``, the canned
  ``2:30pm`` recipe).
* ``voice-turn:%`` rows whose Hope-side is ``Standing by`` — the Claude
  Code idle marker, never a real reply.

Also rewrites ``~/.hope/learning/promoted_recipes.json`` so the ledger
no longer pins the deleted recipe turn-ids (otherwise promote_recipes
would refuse to re-promote a genuinely good future turn that happens to
share the id).

Goes through ``backend.delete()`` so both the SQLite/FTS and FAISS sides
are evicted together. Dry-run by default; pass ``--apply`` to commit.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from hope.memory import get_rag


def _candidate_ids(db_path: Path) -> tuple[list[str], list[str]]:
    """Return (pollution_ids, standing_by_ids) found in the RAG sqlite."""
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()
    pollution = [
        row[0]
        for row in cur.execute(
            """
            SELECT id FROM documents WHERE
                source LIKE 'hope-verify%'
                OR (
                    source LIKE 'recipe:%' AND (
                        content LIKE '%verify-recipe-%'
                        OR content LIKE '%verify the loop%'
                        OR content LIKE 'Q: what time is it%'
                    )
                )
                OR content LIKE '%opal-cardamom-%'
            """
        )
    ]
    standing_by = [
        row[0]
        for row in cur.execute(
            """
            SELECT id FROM documents
            WHERE content LIKE '%Hope: Standing by%'
               OR content LIKE 'Hope: Standing by%'
            """
        )
    ]
    con.close()
    return pollution, standing_by


def _scrub_ledger(deleted: set[str]) -> int:
    """Remove deleted recipe-source turn-ids from the promotion ledger."""
    ledger_path = Path.home() / ".hope" / "learning" / "promoted_recipes.json"
    if not ledger_path.exists():
        return 0
    try:
        data = json.loads(ledger_path.read_text())
    except (json.JSONDecodeError, OSError):
        return 0
    ids = data.get("promoted") if isinstance(data, dict) else data
    if not isinstance(ids, list):
        return 0
    # The deleted IDs are full UUIDs prefixed with `recipe:`; the ledger
    # stores bare turn_ids. Strip the prefix when matching.
    deleted_turn_ids = {d.split(":", 1)[1] for d in deleted if d.startswith("recipe:")}
    keep = [i for i in ids if i not in deleted_turn_ids]
    removed = len(ids) - len(keep)
    if removed:
        ledger_path.write_text(
            json.dumps({"promoted": keep}, indent=2, ensure_ascii=False)
        )
    return removed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true",
                    help="delete for real (default: dry run)")
    args = ap.parse_args()

    rag = get_rag()
    backend = rag.backend
    db_path = Path.home() / ".hope" / "rag" / "memory.db"

    pollution, standing_by = _candidate_ids(db_path)
    print(f"verify pollution candidates: {len(pollution)}")
    print(f"Standing-by post-stores:     {len(standing_by)}")
    all_ids = pollution + standing_by
    if not all_ids:
        print("nothing to do.")
        return 0

    if not args.apply:
        print("dry run — re-run with --apply to delete.")
        return 0

    # NB: backend.delete may return False for an unknown id; that's fine
    # (e.g. when FAISS already evicted it on shutdown).
    deleted: set[str] = set()
    for doc_id in all_ids:
        try:
            ok = backend.delete(doc_id)
        except Exception as e:
            print(f"  WARN: delete({doc_id}) raised {e!r}")
            continue
        if ok:
            deleted.add(doc_id)
    print(f"deleted {len(deleted)} of {len(all_ids)} rows")

    removed = _scrub_ledger(deleted)
    print(f"ledger entries removed:      {removed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
