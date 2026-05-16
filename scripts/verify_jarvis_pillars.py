"""Live verification that the four Jarvis-grade pillars actually fire.

Pillar A — ack pipeline reads the fixed code (status-line guard live).
Pillar B — dashboard bridge broadcasts orb-state events with brain_state.
Pillar C — RAG memory pre-fetch and post-store actually work against the
           same singleton the daemon is using.
Pillar D — promote_recipes() lifts a high-scoring turn into a recipe row
           that the next similar turn can retrieve.

Read-only or test-namespaced writes only. Never invokes TTS / Hope's
voice loop, so it's safe to run with the user at their machine.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import sys
import time
import uuid


def _h(msg: str) -> None:
    print(f"\n=== {msg} ===", flush=True)


def _ok(msg: str) -> None:
    print(f"  [OK] {msg}", flush=True)


def _fail(msg: str) -> None:
    print(f"  [FAIL] {msg}", flush=True)


def pillar_a_status_line_guard() -> bool:
    """Confirm the live brain_session module has the U+2722–U+273F guard."""
    _h("A. Status-line guard live")
    from hope.voice import brain_session as bs

    glyphs = getattr(bs, "_SPINNER_GLYPHS", None)
    if glyphs is None:
        _fail("_SPINNER_GLYPHS missing from brain_session")
        return False
    has_skedaddle = "✳" in glyphs  # ✳
    has_token_re = getattr(bs, "_RE_TOKEN_READOUT", None) is not None
    if not has_skedaddle:
        _fail("U+2733 (✳ Skedaddling) glyph not in _SPINNER_GLYPHS")
        return False
    _ok("U+2733 ✳ in _SPINNER_GLYPHS")
    if not has_token_re:
        _fail("_RE_TOKEN_READOUT not defined — glyph-independent guard missing")
        return False
    sample = "✳ Skedaddling… (4s · ↑ 125 tokens · thought for 1s)"
    if not bs._RE_TOKEN_READOUT.search(sample):
        _fail(f"_RE_TOKEN_READOUT does not match {sample!r}")
        return False
    _ok("_RE_TOKEN_READOUT matches the canonical bug-string")
    return True


def pillar_b_dashboard_bridge() -> bool:
    """Open the dashboard WS, prove state_snapshot has brain_state + listening_paused."""
    _h("B. Dashboard bridge publishes orb-state")
    port = 8765
    try:
        sock = socket.create_connection(("127.0.0.1", port), timeout=3.0)
    except OSError as e:
        _fail(f"could not connect to dashboard bridge on {port}: {e}")
        return False
    try:
        key = base64.b64encode(os.urandom(16)).decode()
        req = (
            "GET / HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        sock.sendall(req.encode())
        sock.settimeout(3.0)
        # Read until \r\n\r\n
        data = b""
        deadline = time.monotonic() + 3.0
        while b"\r\n\r\n" not in data and time.monotonic() < deadline:
            chunk = sock.recv(4096)
            if not chunk:
                break
            data += chunk
        if b"101 Switching" not in data:
            _fail(f"no WS upgrade — got {data[:120]!r}")
            return False
        _ok("WS upgrade accepted")

        # Read the first text frame.
        deadline = time.monotonic() + 3.0
        frames: list[dict] = []
        buf = data.split(b"\r\n\r\n", 1)[1] if b"\r\n\r\n" in data else b""
        while len(frames) < 1 and time.monotonic() < deadline:
            while len(buf) < 2:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                buf += chunk
            if len(buf) < 2:
                break
            b0, b1 = buf[0], buf[1]
            opcode = b0 & 0x0F
            length = b1 & 0x7F
            i = 2
            if length == 126:
                while len(buf) < i + 2:
                    buf += sock.recv(4096)
                length = int.from_bytes(buf[i:i + 2], "big")
                i += 2
            elif length == 127:
                while len(buf) < i + 8:
                    buf += sock.recv(4096)
                length = int.from_bytes(buf[i:i + 8], "big")
                i += 8
            while len(buf) < i + length:
                buf += sock.recv(4096)
            payload = buf[i:i + length]
            buf = buf[i + length:]
            if opcode == 0x1:
                try:
                    frames.append(json.loads(payload.decode()))
                except Exception:
                    pass

        if not frames:
            _fail("no text frame within 3s of handshake (state_snapshot expected)")
            return False
        # The bridge sends "hello" first, then "state_snapshot". Find the
        # snapshot — read more frames if we only got hello so far.
        snap_frame = None
        for f in frames:
            if f.get("type") == "state_snapshot":
                snap_frame = f
                break
        if snap_frame is None:
            # Read up to 3 more frames waiting for snapshot.
            deadline2 = time.monotonic() + 3.0
            while snap_frame is None and time.monotonic() < deadline2:
                while len(buf) < 2:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    buf += chunk
                if len(buf) < 2:
                    break
                b0, b1 = buf[0], buf[1]
                opcode = b0 & 0x0F
                length = b1 & 0x7F
                i = 2
                if length == 126:
                    while len(buf) < i + 2:
                        buf += sock.recv(4096)
                    length = int.from_bytes(buf[i:i + 2], "big")
                    i += 2
                elif length == 127:
                    while len(buf) < i + 8:
                        buf += sock.recv(4096)
                    length = int.from_bytes(buf[i:i + 8], "big")
                    i += 8
                while len(buf) < i + length:
                    buf += sock.recv(4096)
                payload = buf[i:i + length]
                buf = buf[i + length:]
                if opcode == 0x1:
                    try:
                        f2 = json.loads(payload.decode())
                    except Exception:
                        continue
                    frames.append(f2)
                    if f2.get("type") == "state_snapshot":
                        snap_frame = f2
                        break
        if snap_frame is None:
            types = [f.get("type") for f in frames]
            _fail(f"no state_snapshot frame; saw types={types}")
            return False
        snap = snap_frame.get("data") or {}
        for required in ("brain_state", "listening_paused"):
            if required not in snap:
                _fail(f"state_snapshot missing {required!r}: {snap}")
                return False
        _ok(f"state_snapshot present: brain_state={snap['brain_state']!r} "
            f"listening_paused={snap['listening_paused']}")
        return True
    finally:
        sock.close()


def pillar_c_memory_roundtrip() -> bool:
    """Prove RAG store + retrieve work against the live singleton."""
    _h("C. RAG memory round-trip")
    from hope.memory import get_rag

    rag = get_rag()
    backend = rag.backend
    marker = f"hope-verify-{uuid.uuid4().hex[:8]}"
    # Use a unique, non-recurring fingerprint so we don't tie with prior
    # verify runs that left near-identical rows behind.
    fingerprint = f"opal-cardamom-{marker}"
    # Fingerprint at the front so it survives _fetch_memory_context's
    # 140-char per-snippet truncation budget.
    doc = (
        f"{fingerprint} — opal cardamom heuristic: when the user "
        f"mentions opal-cardamom, Hope surfaces this exact sentence."
    )
    doc_id = backend.store(
        doc, source="hope-verify", metadata={"kind": "verify"}
    )
    _ok(f"stored doc_id={doc_id!r}")
    # Give async embedders a beat (BGE async queue).
    time.sleep(2.0)
    results = backend.retrieve("opal cardamom heuristic", top_k=5)
    hit = any(fingerprint in (getattr(r, "content", "") or "") for r in results)
    if not hit:
        _fail(f"newly-stored fingerprint not retrievable; got {len(results)} results")
        for r in results[:3]:
            print(f"    - {getattr(r, 'content', '')[:80]!r}", flush=True)
        return False
    _ok(f"fingerprint retrieved successfully from {len(results)} results")

    # Also exercise the daemon's helper shape by replicating its signature.
    from hope.daemon import core as daemon_core
    # We can't instantiate HopeDaemon cleanly (would clash with the live one)
    # but we can prove the unbound method works by binding a stub self.
    class _Stub:
        _rag = rag
    ctx = daemon_core.HopeDaemon._fetch_memory_context(_Stub(), "opal cardamom heuristic")
    if not ctx:
        _fail("_fetch_memory_context returned empty — pre-fetch dead")
        return False
    if fingerprint not in ctx:
        _fail(f"_fetch_memory_context missed the fingerprint; got: {ctx[:240]!r}")
        return False
    _ok(f"_fetch_memory_context returned: {ctx[:140]!r}…")
    return True


def pillar_d_recipe_promotion() -> bool:
    """Insert a synthetic high-scoring turn and confirm promote_recipes lifts it."""
    _h("D. Recipe promotion")
    from hope.learning.voice_learning_loop import (
        promote_recipes,
        _load_promoted_ledger,
    )
    from hope.traces.voice_trace import VoiceTraceStore, VoiceTurn  # noqa: F401

    marker = f"verify-recipe-{uuid.uuid4().hex[:8]}"
    turn = VoiceTurn(
        user_transcript=f"What's the fastest way to verify the loop? {marker}",
        brain_reply_full=(
            "Run scripts/verify_jarvis_pillars.py — it round-trips the RAG, "
            "checks the WS, and promotes a synthetic recipe."
        ),
        brain_reply_head="Run the verify script.",
        score=0.92,
        score_reason="verify-stub",
    )
    turn.ended_at = turn.started_at + 1.0
    turn.duration_seconds = 1.0

    pre_ledger = _load_promoted_ledger()
    if turn.turn_id in pre_ledger:
        _fail(f"turn_id {turn.turn_id} already in ledger — re-run with fresh id")
        return False

    promoted = promote_recipes([turn])
    if turn.turn_id not in promoted:
        _fail(f"turn was not promoted (got {promoted!r})")
        return False
    _ok(f"promoted turn_id={turn.turn_id}")

    # Confirm the recipe lands in RAG. Try a few queries — semantic
    # search, the literal Q text, and the unique marker — because the
    # async embedder side may lag the keyword side and we want to prove
    # AT LEAST ONE retrieval surface works.
    from hope.memory import get_rag
    time.sleep(2.0)
    rag = get_rag()
    for query in (
        "fastest way to verify the loop",
        f"verify the loop {marker}",
        marker,
    ):
        hits = rag.backend.retrieve(query, top_k=10)
        found = any(marker in (getattr(r, "content", "") or "") for r in hits)
        print(f"    query={query!r} -> {len(hits)} hits, found={found}",
              flush=True)
        if found:
            _ok(f"recipe is retrievable via query={query!r}")
            return True
    _fail("recipe not retrievable via any tested query")
    return False


def main() -> int:
    results = {
        "A. ack pipeline (status-line guard)": pillar_a_status_line_guard(),
        "B. orb state broadcast":               pillar_b_dashboard_bridge(),
        "C. memory pre-fetch + post-store":     pillar_c_memory_roundtrip(),
        "D. recipe promotion":                  pillar_d_recipe_promotion(),
    }
    print("\n=== Summary ===", flush=True)
    for name, ok in results.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}", flush=True)
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
