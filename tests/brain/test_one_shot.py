"""Behaviour test for hope.brain.one_shot.

`one_shot_via_specialist` is the migration target for every `claude -p`
callsite. Verify it:

1. Spawns a specialist with the right role + task + one-shot system prompt.
2. Returns the first ``to:hope`` body that comes back from THAT pane.
3. Ignores messages from OTHER panes.
4. Kills the pane in the finally — even on timeout or exception.
5. Returns ``None`` on timeout / no-orchestrator / spawn-queued.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Optional

import pytest

from hope.brain.one_shot import (
    ONE_SHOT_SYSTEM_PROMPT,
    one_shot_via_specialist,
)
from hope.core.events import EventBus, EventType


class _StubOrchestrator:
    """Tiny orchestrator double — records spawn/kill, exposes an EventBus."""

    def __init__(self, *, pane_id: Optional[str] = "pane-test-001",
                 raise_on_spawn: bool = False):
        self._bus = EventBus()
        self.pane_id_to_return = pane_id
        self.spawn_calls: list[dict[str, Any]] = []
        self.kill_calls: list[str] = []
        self._raise_on_spawn = raise_on_spawn

    def spawn_specialist(self, role: str, task: str,
                         context: Optional[dict] = None,
                         system_prompt: Optional[str] = None,
                         **_: Any) -> str:
        if self._raise_on_spawn:
            raise RuntimeError("spawn boom")
        self.spawn_calls.append(
            {"role": role, "task": task, "context": context,
             "system_prompt": system_prompt}
        )
        return self.pane_id_to_return or ""

    def kill_specialist(self, pane_id: str) -> None:
        self.kill_calls.append(pane_id)


def _publish_reply(bus: EventBus, *, from_pane: str, body: str,
                   topic: str = "to:hope", delay: float = 0.05) -> None:
    """Asynchronously publish a PANE_MESSAGE after a tiny delay.

    Waits for at least one subscriber to be registered on PANE_MESSAGE
    before publishing — otherwise the publish lands before the subject
    under test has finished subscribing and the message is lost. This
    guards against race conditions under heavy parallel test load.
    """

    def _go():
        # Spin (cheap) until a subscriber appears or we time out.
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            subs = bus._subscribers.get(EventType.PANE_MESSAGE, [])
            if subs:
                break
            time.sleep(0.005)
        time.sleep(delay)
        bus.publish(
            EventType.PANE_MESSAGE,
            {"from": from_pane, "topic": topic, "body": body},
        )

    threading.Thread(target=_go, daemon=True).start()


def test_returns_reply_body_from_specialist():
    orch = _StubOrchestrator(pane_id="pane-A")
    _publish_reply(orch._bus, from_pane="pane-A", body="42")
    reply = one_shot_via_specialist(
        orch, "what is 6 times 7?", timeout_sec=2.0,
    )
    assert reply == "42"
    assert len(orch.spawn_calls) == 1
    call = orch.spawn_calls[0]
    assert call["task"] == "what is 6 times 7?"
    assert call["system_prompt"] == ONE_SHOT_SYSTEM_PROMPT
    # Pane MUST be killed before return.
    assert orch.kill_calls == ["pane-A"]


def test_passes_custom_role_and_system_prompt():
    orch = _StubOrchestrator(pane_id="pane-B")
    _publish_reply(orch._bus, from_pane="pane-B",
                   body='{"commitments": []}')
    custom_sys = "Return strict JSON only."
    reply = one_shot_via_specialist(
        orch, "consolidate these memories: …",
        role="consolidator",
        system_prompt=custom_sys,
        timeout_sec=2.0,
    )
    assert reply == '{"commitments": []}'
    call = orch.spawn_calls[0]
    assert call["role"] == "consolidator"
    assert call["system_prompt"] == custom_sys


def test_ignores_messages_from_other_panes():
    orch = _StubOrchestrator(pane_id="pane-target")
    # Noise from a different pane should NOT satisfy the wait.
    _publish_reply(orch._bus, from_pane="pane-other",
                   body="not for us", delay=0.05)
    # Real reply from our pane comes shortly after.
    _publish_reply(orch._bus, from_pane="pane-target",
                   body="this is the real answer", delay=0.20)
    reply = one_shot_via_specialist(
        orch, "test", timeout_sec=3.0,
    )
    assert reply == "this is the real answer"


def test_ignores_wrong_topic():
    orch = _StubOrchestrator(pane_id="pane-C")
    _publish_reply(orch._bus, from_pane="pane-C",
                   body="should be ignored", topic="broadcast", delay=0.05)
    _publish_reply(orch._bus, from_pane="pane-C",
                   body="real answer", topic="to:hope", delay=0.20)
    reply = one_shot_via_specialist(orch, "test", timeout_sec=3.0)
    assert reply == "real answer"


def test_returns_none_on_timeout_and_still_kills_pane():
    orch = _StubOrchestrator(pane_id="pane-D")
    # Don't publish any reply — should time out.
    reply = one_shot_via_specialist(orch, "test", timeout_sec=0.5)
    assert reply is None
    assert orch.kill_calls == ["pane-D"]


def test_returns_none_when_orchestrator_is_none():
    assert one_shot_via_specialist(None, "test", timeout_sec=0.5) is None


def test_returns_none_when_spawn_raises_and_no_pane_to_kill():
    orch = _StubOrchestrator(raise_on_spawn=True)
    reply = one_shot_via_specialist(orch, "test", timeout_sec=0.5)
    assert reply is None
    assert orch.kill_calls == []  # nothing was spawned


def test_returns_none_when_spawn_queued_at_capacity():
    # spawn_specialist returns "" when queued — orchestrator behaviour.
    orch = _StubOrchestrator(pane_id="")
    reply = one_shot_via_specialist(orch, "test", timeout_sec=0.5)
    assert reply is None
    assert orch.kill_calls == []


def test_empty_prompt_short_circuits():
    orch = _StubOrchestrator(pane_id="pane-E")
    reply = one_shot_via_specialist(orch, "", timeout_sec=0.5)
    assert reply is None
    # Nothing should be spawned or killed.
    assert orch.spawn_calls == []
    assert orch.kill_calls == []


def test_to_hope_main_topic_is_accepted():
    """Both `to:hope` and `to:hope-main` count as reply topics."""
    orch = _StubOrchestrator(pane_id="pane-F")
    _publish_reply(orch._bus, from_pane="pane-F",
                   body="hello", topic="to:hope-main", delay=0.05)
    reply = one_shot_via_specialist(orch, "test", timeout_sec=2.0)
    assert reply == "hello"
