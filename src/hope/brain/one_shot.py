"""One-shot brain call via an ephemeral specialist pane.

Replaces every ``claude -p`` callsite in Hope. The legacy pattern was::

    out = subprocess.run(["claude", "-p", prompt], ...).stdout

That works today but after Anthropic's June 15 2026 billing change moves
``claude -p`` onto a separate, finite "Agent SDK credit" pool — once
spent, it bills per token. Interactive ``claude`` stays on the Max
subscription. ``spawn_specialist()`` already runs interactive
``claude --dangerously-skip-permissions`` in a sibling tmux pane, so the
fix is just "spawn → send prompt → wait for reply on ``to:hope`` →
kill". This module wraps that loop.

Reply transport — protocol contract with specialists
----------------------------------------------------

The specialist is given a one-shot system prompt that tells it to emit
its **final answer** via ``hope-send to:hope <answer>`` and then exit.
The bus delivers that message back here; we read the ``body`` field of
the envelope, kill the pane, and return.

The system-prompt template is in :data:`ONE_SHOT_SYSTEM_PROMPT`. Callers
can override it via the ``system_prompt`` keyword if a task needs a
different framing — e.g. "respond with strict JSON only".

Failure modes — never raises
----------------------------

* Orchestrator unavailable / not started → ``None``.
* spawn_specialist returns ``""`` (queued at capacity) → ``None``.
* Timeout waiting for ``to:hope`` reply → ``None``, pane killed.
* Specialist exits without sending → ``None``, pane killed.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Optional

from hope.core.events import EventBus, EventType

logger = logging.getLogger(__name__)


ONE_SHOT_SYSTEM_PROMPT = """\
You are a one-shot worker for Hope. You will receive a single TASK as
your first user message. Do the work, then emit your FINAL ANSWER by
running this command exactly once:

    hope-send to:hope "<your answer>"

Rules:
- Emit exactly one `hope-send` call. The text inside the quotes IS the
  answer Hope will receive — no preamble, no "here's the answer:".
- If the task asks for strict JSON, emit only the JSON inside the
  quotes — no markdown fences, no commentary.
- If the task asks for code, emit only the code.
- Be terse and precise. No exploration, no follow-up questions.
- After sending, you may exit. Hope will kill the pane.
- Do NOT speak as Hope. You are an ephemeral worker, not the principal.
"""


DEFAULT_TIMEOUT_SEC = 240.0


def one_shot_via_specialist(
    orchestrator: Any,
    prompt: str,
    *,
    role: str = "researcher",
    system_prompt: Optional[str] = None,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    context: Optional[dict] = None,
) -> Optional[str]:
    """Send *prompt* to an ephemeral specialist and return its reply.

    Returns the raw body of the specialist's ``to:hope`` message, or
    ``None`` on any failure. Always kills the spawned pane before
    returning.

    The function is synchronous and blocks for up to *timeout_sec* on the
    reply. Callers running on the daemon's main thread should dispatch
    to a worker — the live voice loop must never block on this.
    """
    if not prompt:
        return None
    if orchestrator is None:
        logger.warning("one_shot: orchestrator is None — cannot dispatch")
        return None
    bus = getattr(orchestrator, "_bus", None)
    if not isinstance(bus, EventBus):
        logger.warning("one_shot: orchestrator has no EventBus")
        return None

    # Holder pattern: callback writes the first matching reply into the
    # list; the wait loop reads it after `done` fires. Using a list (not
    # a closure-bound variable) sidesteps Python 3.x nonlocal rebinding.
    reply_holder: list[str] = []
    done = threading.Event()

    # We need the pane_id before subscribing, but spawn_specialist returns
    # the pane_id synchronously. Use a mutable box so the callback can
    # read whichever value is set, even if the subscribe registers before
    # spawn (it shouldn't, but be defensive).
    pane_id_box: dict[str, Optional[str]] = {"id": None}

    def _on_message(event: Any) -> None:
        if done.is_set():
            return
        data = event.data or {}
        topic = data.get("topic")
        if topic not in ("to:hope", "to:hope-main"):
            return
        sender = data.get("from")
        target_id = pane_id_box["id"]
        if target_id is not None and sender != target_id:
            return
        # Use body first (orchestrator's envelope shape), fall back to
        # alternative keys in case the message routed via a different
        # publisher.
        body = (
            data.get("body")
            or data.get("content")
            or data.get("text")
            or ""
        )
        body = str(body).strip()
        if not body:
            return
        reply_holder.append(body)
        done.set()

    bus.subscribe(EventType.PANE_MESSAGE, _on_message)
    started_at = time.monotonic()
    spawned_pane_id: Optional[str] = None
    try:
        try:
            spawned_pane_id = orchestrator.spawn_specialist(
                role=role,
                task=prompt,
                context=context or {},
                system_prompt=system_prompt or ONE_SHOT_SYSTEM_PROMPT,
            )
        except Exception:
            logger.exception("one_shot: spawn_specialist raised")
            return None
        if not spawned_pane_id:
            # At capacity — request was queued. We don't wait for capacity
            # because the queue policy could mean a several-minute wait;
            # callers can retry.
            logger.warning(
                "one_shot: spawn queued at capacity (role=%s) — bailing",
                role,
            )
            return None
        pane_id_box["id"] = spawned_pane_id
        if done.wait(timeout=timeout_sec):
            elapsed = time.monotonic() - started_at
            logger.info(
                "one_shot: got reply pane=%s role=%s elapsed=%.1fs len=%d",
                spawned_pane_id, role, elapsed, len(reply_holder[0]),
            )
            return reply_holder[0]
        logger.warning(
            "one_shot: timeout after %.1fs (pane=%s role=%s)",
            timeout_sec, spawned_pane_id, role,
        )
        return None
    finally:
        try:
            bus.unsubscribe(EventType.PANE_MESSAGE, _on_message)
        except Exception:
            logger.debug("one_shot: unsubscribe failed", exc_info=True)
        if spawned_pane_id:
            try:
                orchestrator.kill_specialist(spawned_pane_id)
            except Exception:
                logger.debug(
                    "one_shot: kill_specialist failed pane=%s",
                    spawned_pane_id, exc_info=True,
                )


__all__ = ["one_shot_via_specialist", "ONE_SHOT_SYSTEM_PROMPT", "DEFAULT_TIMEOUT_SEC"]
