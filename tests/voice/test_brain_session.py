"""Tests for hope.voice.brain_session — the Python port of cortexOS's BrainSession."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from typing import List, Optional

import pytest

from hope.voice.brain_session import (
    BrainSession,
    has_ready_prompt,
    looks_like_dead_pane,
    strip_ansi,
    strip_formatting_for_tts,
)

# ---------------------------------------------------------------------------
# Fakes — a minimal orchestrator stub with registry + tmux runner recording.
# ---------------------------------------------------------------------------


@dataclass
class _FakeEntry:
    tmux_target: str = "hope:hope.0"


class _FakeRegistry:
    def __init__(self, pane_id: str = "hope-abcd") -> None:
        self._entries = {pane_id: _FakeEntry()}

    def get(self, pane_id: str) -> Optional[_FakeEntry]:
        return self._entries.get(pane_id)


class FakeOrchestrator:
    """Stand-in for TmuxOrchestrator that records tmux calls and hands back
    pre-scripted capture_pane outputs.
    """

    def __init__(
        self,
        pane_id: str = "hope-abcd",
        pane_outputs: Optional[List[str]] = None,
        brain_alive: bool = True,
    ) -> None:
        self.registry = _FakeRegistry(pane_id)
        self._pane_outputs = list(pane_outputs or [])
        self.tmux_calls: List[List[str]] = []
        self.capture_calls: int = 0
        self._brain_alive = brain_alive

    def capture_pane(self, pane_id: str, lines: int = 200) -> str:
        self.capture_calls += 1
        if not self._pane_outputs:
            return ""
        if len(self._pane_outputs) == 1:
            out = self._pane_outputs[0]
        else:
            out = self._pane_outputs.pop(0)
        return self._substitute_stamped(out)

    def _substitute_stamped(self, output: str) -> str:
        """Replace the ``__STAMPED__`` placeholder with the most recent
        literal send-keys payload (minus the trailing CR if any). Lets
        tests describe pane content that references the live stamp the
        session generated, without hard-coding wall-clock values.
        """
        if "__STAMPED__" not in output:
            return output
        for cmd in reversed(self.tmux_calls):
            if "send-keys" in cmd and "-l" in cmd and isinstance(cmd[-1], str):
                payload = cmd[-1].rstrip("\r")
                return output.replace("__STAMPED__", payload)
        return output

    def is_brain_pane_alive(self, pane_id: str) -> bool:
        return self._brain_alive

    def _tmux(self, cmd, *, check: bool = True, **kwargs):
        self.tmux_calls.append(cmd)

        class _CP:
            stdout = ""
            returncode = 0

        return _CP()


# ---------------------------------------------------------------------------
# has_ready_prompt
# ---------------------------------------------------------------------------


def test_has_ready_prompt_true_when_prompt_visible():
    assert has_ready_prompt("hello\n\n❯ ") is True


def test_has_ready_prompt_false_on_esc_to_interrupt():
    # Claude renders ❯ in chrome even while thinking — the interrupt hint
    # must override.
    assert has_ready_prompt("❯ Working...\n(esc to interrupt)") is False


def test_has_ready_prompt_false_on_thinking():
    assert has_ready_prompt("❯\nThinking...") is False


def test_has_ready_prompt_false_on_empty():
    assert has_ready_prompt("") is False
    assert has_ready_prompt("   \n\n") is False


def test_has_ready_prompt_only_checks_last_six_nonempty_lines():
    # "esc to interrupt" earlier in history doesn't disqualify a current
    # ready prompt.
    old = "\n".join(["esc to interrupt"] + ["filler"] * 10 + ["❯ "])
    assert has_ready_prompt(old) is True


def test_has_ready_prompt_false_on_eight_spoked_asterisk_spinner():
    # ✳ U+2733 is the spinner glyph Claude Code 2.x uses for
    # "Skedaddling…" / "Ruminating…". Before the fix this codepoint
    # was missing from _SPINNER_GLYPHS, so has_ready_prompt returned
    # True mid-turn and the status text got scraped + spoken.
    pane = (
        "> [2026-05-13 14:02:20 -0500] How are you doing today?\n"
        "✳ Skedaddling… (4s · ↑ 125 tokens · thought for 1s)\n"
        "─" * 40 + "\n"
        "❯ \n"
        "─" * 40 + "\n"
    )
    assert has_ready_prompt(pane) is False


def test_has_ready_prompt_false_on_ruminating_spinner():
    pane = (
        "> [stamp] question\n"
        "✳ Ruminating… (3s · ↑ 129 tokens · thinking with xhigh effort)\n"
        "❯ \n"
    )
    assert has_ready_prompt(pane) is False


def test_has_ready_prompt_false_on_wrap_continuation_bare_middot():
    # Real-world capture: the spinner glyph wrapped onto the previous
    # visual line and the next line starts with a bare middle dot
    # carrying the stats readout. The parenthetical signature ("9s · ↓
    # 163 tokens …") must still register as thinking, regardless of the
    # missing leading glyph — otherwise has_ready_prompt fires too early
    # and the readout gets scraped + spoken aloud.
    pane = (
        "> [stamp] question\n"
        "· Marinating… (9s · ↓ 163 tokens · thought for 5s)\n"
        "❯ \n"
    )
    assert has_ready_prompt(pane) is False


# ---------------------------------------------------------------------------
# looks_like_dead_pane — detects the "Claude CLI exited" failure mode
# ---------------------------------------------------------------------------


def test_looks_like_dead_pane_true_on_zsh_prompt_tail():
    pane = (
        "Resume this session with:\n"
        "claude --resume 29045ecf-0e78-41b2-819b-41f5c32479f6\n"
        "joelc@Cedrics-MacBook-Air Hope %\n"
    )
    assert looks_like_dead_pane(pane) is True


def test_looks_like_dead_pane_true_on_bash_prompt():
    pane = "some output\nuser@box:~$\n"
    assert looks_like_dead_pane(pane) is True


def test_looks_like_dead_pane_false_when_claude_chrome_present():
    # A live Claude pane has ❯ in the tail even when idle.
    pane = "old shell prompt joelc@host %\n\n\n❯ \n"
    assert looks_like_dead_pane(pane) is False


def test_looks_like_dead_pane_false_on_empty():
    assert looks_like_dead_pane("") is False
    assert looks_like_dead_pane("   \n\n  ") is False


def test_looks_like_dead_pane_ignores_dollar_amounts_mid_line():
    # A line like "$3.2 billion" must not register as a shell prompt;
    # the sigil has to be at end-of-line after whitespace.
    pane = "they spent $3.2 billion on it\n❯ "
    assert looks_like_dead_pane(pane) is False


# ---------------------------------------------------------------------------
# strip_ansi
# ---------------------------------------------------------------------------


def test_strip_ansi_removes_csi_color_codes():
    colored = "\x1b[31mred text\x1b[0m plain"
    assert strip_ansi(colored) == "red text plain"


def test_strip_ansi_removes_osc8_hyperlinks():
    linked = "pre\x1b]8;;http://example.com\x1b\\label\x1b]8;;\x1b\\post"
    cleaned = strip_ansi(linked)
    assert "example.com" not in cleaned
    assert "label" in cleaned


def test_strip_ansi_leaves_plain_text_untouched():
    assert strip_ansi("hello world") == "hello world"


# ---------------------------------------------------------------------------
# strip_formatting_for_tts
# ---------------------------------------------------------------------------


def test_strip_formatting_removes_thinking_blocks():
    text = "before<thinking>secret plan</thinking>after"
    assert "secret plan" not in strip_formatting_for_tts(text)
    assert "before" in strip_formatting_for_tts(text)
    assert "after" in strip_formatting_for_tts(text)


def test_strip_formatting_removes_code_fences():
    text = "Here is code:\n```python\nprint('x')\n```\ndone"
    cleaned = strip_formatting_for_tts(text)
    assert "print" not in cleaned
    assert "done" in cleaned


def test_strip_formatting_strips_markdown_headers():
    text = "# Big Header\nbody text"
    cleaned = strip_formatting_for_tts(text)
    assert cleaned.startswith("Big Header")


def test_strip_formatting_removes_inline_code():
    text = "call `foo()` now"
    assert "foo" not in strip_formatting_for_tts(text)


def test_strip_formatting_unwraps_bold_italic():
    assert strip_formatting_for_tts("**bold** word") == "bold word"


def test_strip_formatting_collapses_triple_newlines():
    assert strip_formatting_for_tts("a\n\n\n\nb") == "a\n\nb"


# ---------------------------------------------------------------------------
# _extract_response — the load-bearing algorithm
# ---------------------------------------------------------------------------


def test_extract_response_happy_path():
    pane = (
        "> prior turn\n"
        "prior reply\n"
        "❯ what is two plus two\n"
        "⏺ Four.\n"
        "❯ "
    )
    got = BrainSession._extract_response(pane, "what is two plus two")
    assert got == "Four."


def test_extract_response_filters_tool_invocations():
    pane = (
        "❯ read the file\n"
        "⏺ Read(foo.py)\n"
        "  ⎿  Read 42 lines\n"
        "⏺ Here is what I found.\n"
        "─────────────────────\n"
        "? for shortcuts\n"
        "❯ "
    )
    got = BrainSession._extract_response(pane, "read the file")
    assert got == "Here is what I found."


def test_extract_response_returns_empty_when_message_missing():
    pane = "❯ some unrelated content\n❯ "
    assert BrainSession._extract_response(pane, "brand new message") == ""


def test_extract_response_strips_esc_to_interrupt_line():
    pane = (
        "❯ hello\n"
        "⏺ Hi there.\n"
        "(esc to interrupt)\n"
        "❯ "
    )
    got = BrainSession._extract_response(pane, "hello")
    assert got == "Hi there."


def test_extract_response_strips_live_status_spinner():
    # The pane has a real ⏺ reply AND a status spinner Claude Code rendered
    # while finishing a follow-up tool call. The spinner has U+2026 + a
    # parenthetical "(4s · ↑ ... tokens · ...)" — exactly the leak that
    # was being read aloud. The spinner must be filtered out.
    pane = (
        "❯ play eminem\n"
        "⏺ Playing Eminem — Without Me on YouTube.\n"
        "✳ Skedaddling… (4s · ↑ 125 tokens · thought for 1s)\n"
        "❯ "
    )
    got = BrainSession._extract_response(pane, "play eminem")
    assert "Skedaddling" not in got
    assert "tokens" not in got
    assert "Without Me" in got


def test_extract_response_strips_running_stop_hook_variant():
    # Variant where the parenthetical starts with text instead of "Ns":
    # "(running stop hook · 4s · ↓ 118 tokens · thinking with xhigh effort)"
    # AND wraps onto two lines. Both lines must be filtered.
    pane = (
        "❯ math question\n"
        "⏺ Eight — multiplication first, then add.\n"
        "· Metamorphosing… (running stop hook · 4s · ↓ 118 tokens ·\n"
        "thinking with xhigh effort)\n"
        "❯ "
    )
    got = BrainSession._extract_response(pane, "math question")
    assert "tokens" not in got
    assert "Metamorphosing" not in got
    assert "thinking with xhigh effort" not in got
    assert "Eight" in got


def test_extract_response_strips_wrap_continuation_status_line():
    # The bug Joel hit: leading glyph wrapped onto previous visual line,
    # leaving a bare "·" continuation that carries the token readout.
    # The substring filter on _RE_TOKEN_READOUT must kill it regardless
    # of leading glyph.
    pane = (
        "❯ do the thing\n"
        "⏺ Done.\n"
        "· Marinating… (9s · ↓ 163 tokens · thought for 5s)\n"
        "❯ "
    )
    got = BrainSession._extract_response(pane, "do the thing")
    assert "Marinating" not in got
    assert "tokens" not in got
    assert "163" not in got
    assert got == "Done."


def test_extract_response_strips_history_pr_footer_hint():
    # The "and PRs" fragment of Claude Code's footer hint sometimes
    # wraps onto its own line in the capture; it should never be spoken.
    pane = (
        "❯ what now\n"
        "⏺ Done.\n"
        "and PRs\n"
        "❯ "
    )
    got = BrainSession._extract_response(pane, "what now")
    assert got == "Done."


def test_extract_response_returns_empty_when_no_agent_bullet():
    # Race: the brain hasn't started replying yet but a stale ❯ from the
    # previous turn is still in the pane, AND the just-typed user message
    # word-wrapped onto a second line below the matched-prefix line.
    # Without the ⏺ guard the wrap continuation gets returned as if it
    # were the agent reply.
    pane = (
        "❯ tell me a long story about how you spent your weekend at\n"
        "the cabin near the lake\n"
        "❯ "
    )
    got = BrainSession._extract_response(
        pane, "tell me a long story about how you spent your weekend at"
    )
    assert got == ""


def test_extract_response_joins_multiple_prose_lines():
    pane = (
        "❯ tell me a story\n"
        "⏺ Once upon a time\n"
        "⏺ there was a robot.\n"
        "❯ "
    )
    got = BrainSession._extract_response(pane, "tell me a story")
    assert got == "Once upon a time\nthere was a robot."


# ---------------------------------------------------------------------------
# send() — full polling loop
# ---------------------------------------------------------------------------


def _stamp(message: str) -> str:
    """Mirror BrainSession.send's timestamp-prefix logic for fixtures."""
    import time
    return f"[{time.strftime('%Y-%m-%d %H:%M:%S %z', time.localtime())}] {message}"


def _pane_after_reply(message: str, reply: str) -> str:
    """Render a pane fixture as if Hope had sent ``message`` (with the
    timestamp prefix that production now adds) and the brain replied.
    """
    return f"❯ {_stamp(message)}\n⏺ {reply}\n❯ "


def test_send_returns_reply_when_pane_becomes_ready():
    # Poll 1: still thinking. Poll 2: done.
    outputs = [
        "❯ hi\n(esc to interrupt)\n",
        _pane_after_reply("hi", "Hello there."),
    ]
    orch = FakeOrchestrator(pane_outputs=outputs)
    session = BrainSession(
        orch,
        "hope-abcd",
        poll_interval_sec=0.01,
        send_timeout_sec=2.0,
    )
    reply = session.send("hi")
    assert reply == "Hello there."
    # send-keys -l was dispatched with the atomic CR-appended payload.
    # Now a SINGLE tmux call carries text + submit; the previous "Enter"
    # follow-up call only fires in the stuck-input recovery path.
    sent_cmds = [c for c in orch.tmux_calls if "send-keys" in c]
    happy_path_submit = [
        c for c in sent_cmds
        if "-l" in c and isinstance(c[-1], str) and c[-1].endswith("hi\r")
    ]
    assert happy_path_submit, f"expected one literal send ending in 'hi\\r', got {sent_cmds!r}"
    # No standalone "Enter" call on the happy path — that's the bug
    # the atomic submit closes.
    assert not any(c[-1] == "Enter" for c in sent_cmds)


def test_send_retries_enter_when_message_stuck_in_input_box():
    # The bug Joel hit on "Open Instagram and message Bright": the text
    # arrived in Claude's input box (line starts with ``❯`` + the
    # stamp/message) but the submit signal didn't take, so the message
    # sat there for the full 480 s send_timeout. With the recovery, the
    # daemon detects the stuck shape after ~1 s and fires an extra Enter.
    # In the stuck state, the message is the LAST ❯ line — no empty
    # input box has appeared yet. This is exactly what we saw for the
    # "Open Instagram" turn that hung for 480 s. The ``__STAMPED__``
    # placeholder is substituted by FakeOrchestrator with the actual
    # literal payload the session built, so the message_prefix lookup
    # inside _message_still_in_input_box finds the line.
    stuck_pane = (
        "────\n"
        "❯ __STAMPED__\n"
        "(esc to interrupt)\n"
    )
    happy_pane = _pane_after_reply("open instagram", "Opening it now.")
    # Many polls of stuck shape, then a successful reply. With
    # poll_interval_sec=0.01 retries fire at 0.5s (~50 polls) and 1.5s
    # (~150 polls). We seed plenty more stuck polls than that.
    outputs = [stuck_pane] * 150 + [happy_pane]
    orch = FakeOrchestrator(pane_outputs=outputs)
    session = BrainSession(
        orch,
        "hope-abcd",
        poll_interval_sec=0.01,
        send_timeout_sec=5.0,
    )
    reply = session.send("open instagram")
    assert reply == "Opening it now."
    # Recovery fires at 0.5 s AND 1.5 s so we expect 1 or 2 Enter calls
    # depending on whether the pane is still stuck at the 1.5 s mark.
    enter_calls = [c for c in orch.tmux_calls if c[-1] == "Enter"]
    assert 1 <= len(enter_calls) <= 2, (
        f"expected 1-2 stuck-input retries, got {len(enter_calls)}: "
        f"{orch.tmux_calls!r}"
    )


def test_message_still_in_input_box_helper_matches_only_input_lines():
    # Stuck: nothing below the message line — no spinner, no ⏺, no
    # later ❯ input box. Claude never accepted the keystroke.
    pane_stuck = (
        "────\n"
        "❯ [2026-stamp] open instagram\n"
        "────\n"
    )
    assert BrainSession._message_still_in_input_box(
        pane_stuck, "[2026-stamp] open instagram"
    ) is True
    # Submitted: Claude is producing prose (⏺ line below the message).
    pane_submitted = (
        "❯ [2026-stamp] open instagram\n"
        "⏺ Doing it now.\n"
        "✻ Worked for 4s\n"
        "❯ \n"
    )
    assert BrainSession._message_still_in_input_box(
        pane_submitted, "[2026-stamp] open instagram"
    ) is False
    # Mid-redraw race: Claude HAS accepted the keystroke (spinner
    # below the message) but the new empty ❯ input box hasn't been
    # drawn yet. The previous implementation would false-positive
    # here and fire a redundant Enter on every healthy turn — the
    # spinner check makes that race a no-op.
    pane_thinking = (
        "❯ [2026-stamp] open instagram\n"
        "✶ Stewing… (3s · ↑ 200 tokens · …)\n"
    )
    assert BrainSession._message_still_in_input_box(
        pane_thinking, "[2026-stamp] open instagram"
    ) is False
    # Completion marker — Claude just finished, redraw of input box
    # pending. Also not stuck.
    pane_just_done = (
        "❯ [2026-stamp] open instagram\n"
        "✻ Worked for 4s\n"
    )
    assert BrainSession._message_still_in_input_box(
        pane_just_done, "[2026-stamp] open instagram"
    ) is False


def test_send_times_out_when_no_ready_prompt_appears():
    # Always thinking — never finishes.
    orch = FakeOrchestrator(
        pane_outputs=["❯ foo\n(esc to interrupt)\n"]
    )
    session = BrainSession(
        orch,
        "hope-abcd",
        poll_interval_sec=0.01,
        send_timeout_sec=0.05,
    )
    reply = session.send("foo")
    assert reply == BrainSession._TIMEOUT_REPLY


def test_send_bails_fast_when_pane_dropped_to_shell():
    # Reproduces the "stuck thinking" bug: Claude CLI exited and the pane
    # foreground process is now a shell. The orchestrator's
    # is_brain_pane_alive query (backed by tmux's pane_current_command)
    # returns False, so send() must bail in seconds, not at the full
    # send_timeout_sec.
    orch = FakeOrchestrator(
        # Anything in capture_pane is irrelevant — we now consult the
        # orchestrator's foreground-cmd query, not the text.
        pane_outputs=["unused"],
        brain_alive=False,
    )
    session = BrainSession(
        orch,
        "hope-abcd",
        poll_interval_sec=0.001,
        send_timeout_sec=60.0,  # would otherwise hang forever in a test
    )
    start = time.monotonic()
    reply = session.send("hello")
    elapsed = time.monotonic() - start
    assert reply == BrainSession._TIMEOUT_REPLY
    # Should bail well under one second — confirms the dead-pane streak
    # logic short-circuited rather than waiting on send_timeout_sec.
    assert elapsed < 5.0, f"dead-pane bail took {elapsed:.2f}s, expected <5s"


def test_send_returns_empty_when_pane_id_unknown():
    orch = FakeOrchestrator(pane_id="hope-abcd")
    session = BrainSession(orch, "does-not-exist", poll_interval_sec=0.01)
    assert session.send("hi") == ""


def test_send_empty_message_is_noop():
    orch = FakeOrchestrator()
    session = BrainSession(orch, "hope-abcd")
    assert session.send("") == ""
    # No tmux dispatch at all.
    assert orch.tmux_calls == []


def test_send_cleans_ansi_and_formatting_from_reply():
    raw_reply = "\x1b[32mHello **world**\x1b[0m"
    pane = _pane_after_reply("ping", raw_reply)
    orch = FakeOrchestrator(pane_outputs=[pane])
    session = BrainSession(
        orch,
        "hope-abcd",
        poll_interval_sec=0.01,
        send_timeout_sec=1.0,
    )
    reply = session.send("ping")
    # strip_ansi removes color; strip_formatting_for_tts unwraps **bold**.
    assert reply == "Hello world"


# ---------------------------------------------------------------------------
# Live integration — only when HOPE_LIVE_BRAIN=1 and claude+tmux are present.
# ---------------------------------------------------------------------------


def _live_enabled() -> bool:
    if os.environ.get("HOPE_LIVE_BRAIN") != "1":
        return False
    if shutil.which("tmux") is None or shutil.which("claude") is None:
        return False
    return True


@pytest.mark.skipif(
    not _live_enabled(),
    reason="set HOPE_LIVE_BRAIN=1 and install tmux+claude to run live test",
)
def test_send_live_against_real_claude(tmp_path):
    """End-to-end: spawn a real hope-main pane, send a prompt, assert a reply."""
    from hope.agents.tmux_orchestrator import TmuxOrchestrator
    from hope.core.config import OrchestratorConfig

    cfg = OrchestratorConfig(
        tmux_session_name=f"hope-live-test-{os.getpid()}",
        panes_dir=str(tmp_path / "panes"),
        bus_socket_path=str(tmp_path / "bus.sock"),
    )
    orch = TmuxOrchestrator(config=cfg, db_path=str(tmp_path / "agents.db"))
    try:
        pane_id = orch.start()
        assert pane_id
        # Let Claude finish booting.
        deadline = time.monotonic() + 45.0
        while time.monotonic() < deadline:
            cap = orch.capture_pane(pane_id)
            if "❯" in cap and "esc to interrupt" not in cap:
                break
            time.sleep(0.5)

        session = BrainSession(orch, pane_id, send_timeout_sec=45.0)
        reply = session.send("say hello in 5 words or fewer")
        assert reply.strip(), f"empty reply; pane dump: {orch.capture_pane(pane_id)!r}"
        assert "hello" in reply.lower() or "hi" in reply.lower()
    finally:
        # Best-effort teardown.
        try:
            subprocess.run(
                ["tmux", "kill-session", "-t", cfg.tmux_session_name],
                check=False,
                capture_output=True,
            )
        except Exception:
            pass
        try:
            orch.shutdown()
        except Exception:
            pass
        try:
            orch.close()
        except Exception:
            pass
