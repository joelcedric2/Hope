"""Tmux-backed Claude Code session I/O — direct port of cortexOS's BrainSession.

The daemon ships every voice transcript into the ``hope-main`` tmux pane.
Historically it was fire-and-forget — Hope never spoke back. This module
closes that gap by polling ``tmux capture-pane`` after the send, detecting
the Claude CLI's ready prompt (``❯``), and extracting the reply text
between the sent message and the prompt marker. The cleaned string is
what the daemon hands off to TTS.

Algorithms mirror
``/Users/joelc/Documents/Github/cortexOS/src/voice/brain-session.ts``
line-for-line so bug fixes stay portable across both projects.
"""

from __future__ import annotations

import logging
import re
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover — type only
    from hope.agents.tmux_orchestrator import TmuxOrchestrator

logger = logging.getLogger(__name__)


# ANSI CSI (colors/cursor/erase), OSC-8 hyperlinks, OSC-07 (CWD report),
# and VT100 charset select. Identical set to the TS implementation.
_RE_ANSI_CSI = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")
_RE_ANSI_OSC8 = re.compile(r"\x1b\]8;;[^\x1b]*\x1b\\")
_RE_ANSI_OSC07 = re.compile(r"\x1b\][^\x07]*\x07")
_RE_ANSI_CHARSET = re.compile(r"\x1b[()][AB012]")

_RE_THINKING = re.compile(r"<thinking>.*?</thinking>", re.IGNORECASE | re.DOTALL)
_RE_TOOL_USE = re.compile(r"<tool_use>.*?</tool_use>", re.IGNORECASE | re.DOTALL)
_RE_RESULT = re.compile(r"<result>.*?</result>", re.IGNORECASE | re.DOTALL)
_RE_CODE_FENCE = re.compile(r"```.*?```", re.DOTALL)
_RE_INLINE_CODE = re.compile(r"`[^`]+`")
_RE_HEADER = re.compile(r"^#{1,6}\s+", re.MULTILINE)
_RE_BOLD_ITALIC = re.compile(r"\*{1,3}([^*]+)\*{1,3}")
_RE_TRIPLE_NEWLINE = re.compile(r"\n{3,}")

_RE_SEPARATOR = re.compile(r"^[─━\-=]{5,}$")

# Shell prompt at end-of-line: "joelc@host Hope %", "user@box:~$", "root#".
# Used by ``looks_like_dead_pane`` to detect that Claude CLI exited and the
# pane dropped back to zsh/bash. We require both (a) the trailing sigil and
# (b) a prompt-y anchor on the same line (``@``/``~``/``/``) so we don't
# misread prose like "$3.2 billion" as a shell prompt.
_RE_SHELL_SIGIL_TAIL = re.compile(r"[%$#]\s*$")
_RE_SHELL_PROMPT_ANCHOR = re.compile(r"[@~/]")

# Claude Code completion markers: "✻ Crunched for 3s",
# "✻ Worked for 6m 6s", "✻ Cooked for 4s", "✻ Baked for 2s",
# "✻ Churned for 12s", etc. These appear AFTER the brain finishes
# and are part of the chrome, not the response.
_RE_COMPLETION_MARKER = re.compile(
    r"^[\u2733\u2738\u2722-\u2730\u2732\u2734-\u2737\u2739-\u273F\u272F]\s+"
    r"[A-Z]\w+\s+for\s+\d+(?:[smh]|m|min|s)?\s*\d*\s*[smh]?\s*$"
)

# Claude Code session-rating options row: ``1: Bad    2: Fine   3: Good   0: Dismiss``
_RE_SESSION_RATING_OPTS = re.compile(
    r"^\s*\d\s*:\s*(?:Bad|Fine|Good|Dismiss)(?:\s+\d\s*:\s*(?:Bad|Fine|Good|Dismiss))+\s*$"
)

# Live status-spinner line emitted while a turn is in flight, e.g.
#   "✳ Skedaddling… (4s · ↑ 125 tokens · thought for 1s)"
#   "✳ Ruminating… (3s · ↑ 129 tokens · thinking with xhigh effort)"
#   "· Marinating… (9s · ↓ 163 tokens · thought for 5s)"   ← wrap-continuation
# Anchoring on the leading glyph is fragile because Claude Code rotates
# through several dingbat-asterisks AND because line-wrap in narrow panes
# can drop the leading glyph onto the prior visual line, leaving the body
# starting with a bare "·". The unmistakable signal is the parenthetical
# stats readout itself — "(<int>s\s*[·•]\s*… tokens …)" — which appears
# on EVERY in-flight status line and NEVER in real assistant prose.
# We split it into two patterns so callers can pick the right strictness:
#   * _RE_TOKEN_READOUT — substring match, used to FILTER lines from
#     ``_extract_response`` (kills the whole line wherever this signature
#     shows up).
#   * _RE_STATUS_SPINNER — whole-line match against the typical shape,
#     used for tighter cases like "stop has_ready_prompt from firing".
# The unambiguous signature is "<digits> tokens" — Claude Code's status
# readout always reports the count this way, and no plausible assistant
# prose says "163 tokens" without the user explicitly asking about
# tokenization. We require digits + the literal word so a user prompt
# like "how many tokens did that cost" doesn't trip the filter on its
# own (Hope's reply still might, but that's a niche tradeoff worth the
# robustness against the common leak).
_RE_TOKEN_READOUT = re.compile(r"\d+\s*tokens?\b", re.IGNORECASE)

# Wrap continuation of the stats parenthetical — when the readout wraps,
# the closing chunk lands on its own line ("thinking with xhigh effort)"
# / "with high effort)"). Strip it so a wrap doesn't leave dangling
# chrome in TTS even when the digit-bearing line was already filtered.
_RE_READOUT_WRAP_TAIL = re.compile(
    r"^\s*(?:thinking|reasoning)\b[^)]*\)\s*$",
    re.IGNORECASE,
)

# Whole-line status spinner shape — kept for callers that want a tighter
# match than the substring filter (currently unused but documented as the
# structural variant for future use).
_RE_STATUS_SPINNER = re.compile(
    r".*\(.*?\d+\s*tokens?\b.*?\)"
)

# Claude Code 2.x footer hint that mentions "and PRs" — sometimes wraps
# onto its own line in the capture and would otherwise be spoken as if
# it were prose. The full hint is "↑ for history and PRs"; we match the
# trailing fragment because the leading arrow often lands on the prior line.
_RE_HISTORY_PR_HINT = re.compile(r"^(and PRs|for history( and PRs)?)\s*$")


def strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences from terminal output.

    Mirrors the 4-regex chain in the TS port — CSI (colors/moves/erase),
    OSC-8 hyperlinks, OSC-07 CWD reports, and VT100 charset select.
    """
    text = _RE_ANSI_CSI.sub("", text)
    text = _RE_ANSI_OSC8.sub("", text)
    text = _RE_ANSI_OSC07.sub("", text)
    text = _RE_ANSI_CHARSET.sub("", text)
    return text


def strip_formatting_for_tts(text: str) -> str:
    """Strip Claude Code formatting artifacts that shouldn't be spoken.

    Matches the TS implementation: thinking/tool_use/result blocks,
    fenced and inline code, markdown headers, bold/italic markers, and
    collapsed triple newlines.
    """
    cleaned = text
    cleaned = _RE_THINKING.sub("", cleaned)
    cleaned = _RE_TOOL_USE.sub("", cleaned)
    cleaned = _RE_RESULT.sub("", cleaned)
    cleaned = _RE_CODE_FENCE.sub("", cleaned)
    cleaned = _RE_INLINE_CODE.sub("", cleaned)
    cleaned = _RE_HEADER.sub("", cleaned)
    cleaned = _RE_BOLD_ITALIC.sub(r"\1", cleaned)
    cleaned = _RE_TRIPLE_NEWLINE.sub("\n\n", cleaned)
    return cleaned.strip()


# Spinner glyphs Claude Code 2.x cycles through while a turn is in flight.
# All variants observed in the wild — claude rotates these for the
# "thinking" indicator ("✽ Crunching…", "✻ Cooking…", "✳ Skedaddling…",
# "✳ Ruminating…", "✢ Transfiguring…").
# Note ✻ overloads — present participle ("✻ Cooking…") is the spinner;
# past tense ("✻ Cooked for 3s") is a completion marker that lacks U+2026.
# That is why _is_thinking_line REQUIRES BOTH the glyph AND U+2026.
#
# The frozenset is derived from the same Unicode range the completion-
# marker regex uses (U+2722–U+273F, the dingbat asterisks block), so the
# two stay in sync. Previously this list was hand-curated and missed
# U+2733 (✳), which made Hope speak Claude's live status text aloud —
# "Skedaddling… 4s · ↑ 125 tokens · thought for 1s" — every turn.
_SPINNER_GLYPHS = frozenset(chr(cp) for cp in range(0x2722, 0x2740))
# The persistent status bar at the bottom of the pane carries the
# model label ("Opus 4.7 …") that uses U+2026 even when the brain is
# idle. Strip the trailing N lines before scanning for live spinners.
_STATUS_BAR_TAIL_LINES = 3


def _is_thinking_line(line: str) -> bool:
    """A line is a live spinner iff it (a) ends with U+2026 after
    rstrip, OR (b) carries U+2026 immediately after a present-
    participle verb that lives in the spinner-text vocabulary
    ("Perambulating…(running stop hook ...)").

    Past-tense markers like "✻ Crunched for 3s" have a glyph but
    no U+2026 — they are completion markers, not spinners.
    """
    stripped = line.strip()
    if not stripped:
        return False
    # Parenthetical readout signature ("(9s \u00b7 \u2193 163 tokens \u00b7 ...)") \u2014
    # glyph-independent, so it catches wrap-continuation lines that
    # start with a bare middle-dot after the spinner glyph wrapped onto
    # the previous visual line. This is the dominant in-flight signal in
    # Claude Code 2.x and survives glyph rotations and pane-width changes.
    if _RE_TOKEN_READOUT.search(stripped):
        return True
    # Classic spinner shape: dingbat-asterisk glyph + U+2026.
    if stripped[0] not in _SPINNER_GLYPHS:
        return False
    return "\u2026" in stripped


def looks_like_dead_pane(output: str) -> bool:
    """True iff the pane shows a shell prompt with NO Claude CLI visible.

    Detects the failure mode where the brain pane's Claude CLI session
    has exited (manual /quit, OAuth re-auth required, crash) and the pane
    has dropped back to the user's zsh/bash prompt. Without this check
    the daemon polls for ❯ for the full 8-minute timeout while the user
    sits looking at a stuck "Thinking…" orb — the dead-pane signal lets
    us bail in seconds and trigger a re-launch instead.

    Signal: no ``❯`` anywhere in the last 30 non-empty lines AND the
    final line ends with a shell prompt sigil (``%``/``$``/``#``).
    """
    lines = [ln for ln in output.split("\n") if ln.strip()]
    if not lines:
        return False
    tail = "\n".join(lines[-30:])
    if "❯" in tail:
        return False
    last = lines[-1].rstrip()
    if not _RE_SHELL_SIGIL_TAIL.search(last):
        return False
    return bool(_RE_SHELL_PROMPT_ANCHOR.search(last))


def has_ready_prompt(output: str) -> bool:
    """Return True iff the last 6 non-empty lines indicate Claude is idle.

    Claude Code renders ❯ in the UI chrome even while thinking, so a
    naive ``"❯" in output`` check would race. We require ❯ AND the
    absence of the "esc to interrupt" / "Ionizing" / "Thinking" hints
    that only appear while a turn is in flight.
    """
    lines = [line for line in output.split("\n") if line.strip()]
    if not lines:
        return False
    tail = "\n".join(lines[-6:])
    if "esc to interrupt" in tail:
        return False
    if "Ionizing" in tail or "Thinking" in tail:
        return False
    # Strip the persistent status bar — its model label
    # ("Opus 4.7 …") contains U+2026 even when claude is idle.
    # Real spinners only live in the conversation area, so scan the
    # body separately. A thinking line has BOTH a spinner glyph and
    # U+2026 (e.g. "✽ Crunching…"); a completion marker like
    # "✻ Crunched for 3s" has the glyph but no U+2026.
    if len(lines) > _STATUS_BAR_TAIL_LINES:
        body_lines = lines[:-_STATUS_BAR_TAIL_LINES]
    else:
        body_lines = lines
    for line in body_lines:
        if _is_thinking_line(line):
            return False
    # Subagent activity row: "(53s · … · thought for 1s) subagent".
    if " subagent" in tail and "·" in tail and "\u2026" in tail:
        return False
    return "❯" in tail


class BrainSession:
    """Sends a prompt to the hope-main tmux pane and extracts Claude's reply.

    Direct port of cortexOS's BrainSession — polls ``capture-pane`` for
    the ready prompt, then scrapes the text between the sent message
    marker and the prompt marker. Designed to be a throwaway per-send
    object OR cached on the daemon; both shapes are safe because the
    object holds no mutable state beyond construction args.
    """

    # 100 ms keeps end-of-turn detection near the floor of human-perceptible
    # delay (~80 ms) without flooring tmux capture-pane. The TS port runs
    # 500 ms; we diverge intentionally because the daemon is the one piece
    # of the pipeline that ALWAYS runs on the same box as the user. With
    # 100 ms polling, the natural "spinner gone → prompt back" window in
    # Claude Code 2.x already gives us streaming-like behaviour for free —
    # the brain's prose is captured within a beat of being final, so a
    # separate streaming path isn't worth its complexity.
    POLL_INTERVAL_SEC = 0.1
    # Multi-step actions (Chrome navigation + osascript + screenshot
    # verification) regularly run 5+ minutes. The old 60s ceiling caused
    # the daemon to silently bail with an empty reply while the brain
    # was still finishing — user got no audible confirmation even though
    # the work completed in the pane. Bumped to 8 min; tasks legitimately
    # longer than that should announce progress and resume separately.
    SEND_TIMEOUT_SEC = 480.0
    _CAPTURE_LINES = 200
    # Empty on timeout — the daemon checks for an empty reply and skips
    # TTS. Previously we spoke "I took too long on that. Try again."
    # which itself re-entered the mic and perpetuated the problem.
    _TIMEOUT_REPLY = ""
    # Number of consecutive polls a dead-shell signature must persist
    # before we conclude Claude exited. A single poll can land in a
    # transient state (pane mid-redraw, scrollback briefly cleared)
    # right after send-keys, so we require a few in a row. With the
    # 100 ms poll interval this means ~0.5 s of confirmed shell prompt
    # before we bail — three orders of magnitude faster than the
    # 480 s ceiling, and short enough that the user just hears Hope
    # surface the recovery message instead of staring at a stuck orb.
    _DEAD_PANE_CONFIRM_POLLS = 5

    def __init__(
        self,
        orchestrator: "TmuxOrchestrator",
        pane_id: str,
        *,
        poll_interval_sec: float = POLL_INTERVAL_SEC,
        send_timeout_sec: float = SEND_TIMEOUT_SEC,
    ) -> None:
        self._orchestrator = orchestrator
        self._pane_id = pane_id
        self._poll_interval_sec = poll_interval_sec
        self._send_timeout_sec = send_timeout_sec

    @property
    def pane_id(self) -> str:
        return self._pane_id

    def send(self, message: str) -> str:
        """Send *message* to the pane and return the cleaned reply.

        Algorithm:
          1. Look up the pane's tmux target via the orchestrator registry.
          2. ``send-keys -l`` the message, then ``Enter``.
          3. Every :attr:`POLL_INTERVAL_SEC`, capture the pane, strip
             ANSI, and if ``has_ready_prompt`` AND the message prefix is
             visible, attempt extraction.
          4. First non-empty extraction wins; timeout → friendly string.

        Never raises — wraps unexpected errors into a user-facing reply
        so a broken tmux pipe can never silence Hope.
        """
        if not message:
            return ""

        try:
            entry = self._orchestrator.registry.get(self._pane_id)
            if entry is None:
                logger.warning(
                    "BrainSession.send: no registry entry for pane_id=%r",
                    self._pane_id,
                )
                return ""
            target = entry.tmux_target

            # Prepend an absolute + ISO local timestamp so the brain
            # always knows when the user spoke (LLMs have no clock).
            # Format: "[2026-05-09 13:14:08 -0500] <message>".
            stamp = time.strftime("%Y-%m-%d %H:%M:%S %z", time.localtime())
            stamped = f"[{stamp}] {message}"
            # Atomic submit: append a literal CR (\r, byte 0x0D) to the
            # payload so the text + the submit signal arrive as one
            # contiguous byte stream on the pane's stdin. Splitting
            # ``send-keys -l -- text`` and ``send-keys Enter`` across
            # two tmux calls produced a reproducible failure mode where
            # the message sat in Claude Code's input box (with the
            # ``❯ [stamp] …`` prefix) for the full 480 s send_timeout —
            # the Enter call apparently landed during a pane repaint,
            # or while Claude was in a transient state that swallowed
            # the keysym. With one call there's no inter-call gap and
            # nothing for a repaint to race against. The trailing ``\r``
            # is exactly what tmux's ``Enter`` key-name resolves to, so
            # behaviour for happy-path turns is identical.
            submit_payload = stamped + "\r"
            r1 = self._orchestrator._tmux(
                ["tmux", "send-keys", "-t", target, "-l", "--", submit_payload],
                check=False,
            )
            # Compat shim — older readers expect both r1 and r2.
            r2 = r1
            logger.info(
                "BrainSession.send: dispatched to pane=%s target=%s "
                "rc=%s text=%r",
                self._pane_id,
                target,
                r1.returncode,
                message[:80],
            )
            if r1.returncode != 0:
                logger.warning(
                    "BrainSession.send: tmux send-keys non-zero — "
                    "stderr=%r",
                    (r1.stderr or "")[:200],
                )

            deadline = time.monotonic() + self._send_timeout_sec
            response = ""
            poll_count = 0
            dead_pane_streak = 0
            # Recovery: if after ~200 ms the message is still showing in
            # Claude's input box (line starts with ``❯`` and contains
            # the message_needle), the atomic-CR submit didn't take —
            # press Enter once more via a dedicated send-keys call. One
            # retry is the cap; if a second submit doesn't budge it the
            # pane is in a state worth letting the normal timeout flag.
            # 200 ms (was 1 s) is still comfortably past the pane-repaint
            # window — Claude Code's input echo lands in <100 ms even on
            # a busy machine — and shaves the perceived "stuck thinking"
            # delay on every turn where the submit needs a retry.
            INPUT_RETRY_AFTER_SEC = 0.2
            input_retry_fired = False
            # Match against a stable substring of the actual sent text
            # (which now starts with the timestamp prefix) so the
            # response-extraction needle still anchors correctly.
            message_prefix = stamped[:40] if len(stamped) >= 40 else stamped
            # Heartbeat cadence is poll-rate dependent — log every ~10 s.
            heartbeat_every = max(1, int(round(10.0 / self._poll_interval_sec)))

            while time.monotonic() < deadline:
                time.sleep(self._poll_interval_sec)
                raw = self._orchestrator.capture_pane(
                    self._pane_id, lines=self._CAPTURE_LINES
                )
                cleaned = strip_ansi(raw)
                poll_count += 1

                # Stuck-input recovery. After ~1 s the message should
                # have left the input box and be visible in scrollback.
                # If it's still in the input box (``❯ [stamp] …``), the
                # submit didn't fire — force one more Enter.
                if (
                    not input_retry_fired
                    and poll_count * self._poll_interval_sec >= INPUT_RETRY_AFTER_SEC
                    and self._message_still_in_input_box(cleaned, message_prefix)
                ):
                    logger.warning(
                        "BrainSession.send: message still in input box after "
                        "%.1fs — re-sending Enter to pane=%s",
                        poll_count * self._poll_interval_sec, self._pane_id,
                    )
                    try:
                        self._orchestrator._tmux(
                            ["tmux", "send-keys", "-t", target, "Enter"],
                            check=False,
                        )
                    except Exception:
                        logger.debug(
                            "stuck-input recovery: tmux send-keys raised",
                            exc_info=True,
                        )
                    input_retry_fired = True

                # Heartbeat so logs show the loop is alive while Claude thinks.
                if poll_count % heartbeat_every == 0:
                    elapsed = int(
                        self._send_timeout_sec
                        - (deadline - time.monotonic())
                    )
                    logger.info(
                        "BrainSession: waiting for response... (%ds)", elapsed
                    )

                # Dead-pane short-circuit. If the Claude CLI exited (the
                # most common cause of "stuck thinking"), the pane drops
                # to a zsh/bash prompt — polling for ❯ would otherwise
                # waste the entire 8-minute timeout. We ask the
                # orchestrator (which queries tmux's pane_current_command
                # directly) rather than guessing from the pane's text
                # content, since a stale ❯ in scrollback can survive long
                # after Claude died. Confirm across a few polls so a
                # transient mid-redraw doesn't trip the bail.
                if hasattr(self._orchestrator, "is_brain_pane_alive") and \
                        not self._orchestrator.is_brain_pane_alive(self._pane_id):
                    dead_pane_streak += 1
                    if dead_pane_streak >= self._DEAD_PANE_CONFIRM_POLLS:
                        logger.warning(
                            "BrainSession.send: brain pane %s foreground is "
                            "a shell — Claude CLI exited. Bailing after "
                            "%d confirmed dead-pane polls.",
                            self._pane_id, dead_pane_streak,
                        )
                        return self._TIMEOUT_REPLY
                else:
                    dead_pane_streak = 0

                if has_ready_prompt(cleaned) and message_prefix in cleaned:
                    response = self._extract_response(cleaned, stamped)
                    if response:
                        break

            if not response:
                logger.warning(
                    "BrainSession.send: timeout after %.1fs pane=%s",
                    self._send_timeout_sec,
                    self._pane_id,
                )
                return self._TIMEOUT_REPLY

            return strip_formatting_for_tts(response)
        except Exception as exc:  # pragma: no cover — defensive
            logger.exception("BrainSession.send failed: %s", exc)
            return "Something went wrong processing that. Try again."

    @staticmethod
    def _message_still_in_input_box(pane_output: str, message_prefix: str) -> bool:
        """True iff the message is currently sitting in Claude's input
        box rather than having moved to the scrollback.

        Claude Code 2.x renders ``❯`` on BOTH the live input box AND
        on every submitted message that's now in scrollback, so "starts
        with ❯" alone can't distinguish the two states.

        The robust signal: after the message line, has ANY "Claude
        accepted the submit" marker appeared? Those markers are:

        * A later ``❯`` line that DOESN'T carry the message_prefix
          (the new empty input box), OR
        * A spinner line (``_is_thinking_line``), OR
        * A completion marker (``_RE_COMPLETION_MARKER``), OR
        * Any ``⏺`` line (Claude is producing a reply).

        If none of those appear after the message line, the submit
        didn't take.

        Anchoring on these markers instead of "last ❯ line" prevents
        the recovery from misfiring during the brief window right
        after submit where Claude has accepted the keystroke but
        hasn't redrawn the input box yet — previously this race made
        the retry fire on every healthy turn.
        """
        if not message_prefix:
            return False
        lines = pane_output.split("\n")
        msg_idx = -1
        for i in range(len(lines) - 1, -1, -1):
            if message_prefix in lines[i]:
                msg_idx = i
                break
        if msg_idx == -1:
            return False
        for line in lines[msg_idx + 1:]:
            stripped = line.strip()
            if not stripped:
                continue
            # New empty input box (the live ❯ after the message scrolled up).
            if stripped.startswith("❯") and message_prefix not in line:
                return False
            # Claude is actively thinking — the keystroke was accepted.
            if _is_thinking_line(line):
                return False
            # Claude finished thinking (e.g. "✻ Worked for 3s").
            if _RE_COMPLETION_MARKER.match(stripped):
                return False
            # Claude is emitting prose (the ⏺ bullet at the start of a reply).
            if stripped.startswith("⏺"):
                return False
        return True

    @staticmethod
    def _extract_response(pane_output: str, sent_message: str) -> str:
        """Pull the assistant text out of the pane scrollback.

        Strategy (identical to the TS implementation):
          * Scan backward for the last line containing the first 50 chars
            of the sent message.
          * Scan backward for the last prompt line (``❯``, or a line that
            is/ends with ``>``) above that.
          * Slice lines between them (exclusive of both), drop Claude
            Code chrome (tool calls, separators, shortcut hints), and
            strip the leading ``⏺`` bullet from response lines.
        """
        lines = pane_output.split("\n")

        message_needle = sent_message[:50]
        message_line_index = -1
        for i in range(len(lines) - 1, -1, -1):
            if message_needle in lines[i]:
                message_line_index = i
                break

        if message_line_index == -1:
            return ""

        prompt_line_index = len(lines) - 1
        for i in range(len(lines) - 1, message_line_index, -1):
            trimmed = lines[i].strip()
            if "❯" in trimmed or trimmed == ">" or trimmed.endswith(">"):
                prompt_line_index = i
                break

        response_lines = lines[message_line_index + 1 : prompt_line_index]

        # A real agent turn always emits at least one ⏺-prefixed line.
        # Without this guard, when the brain hasn't started replying yet
        # AND the pane already shows a stale "❯" from the previous turn,
        # any wrap-continuation of the user message that lands below the
        # match line gets returned as if it were the agent reply.
        # Tightening the poll interval to 100 ms made this race far more
        # frequent, so we now require a positive signal from the agent
        # before considering the slice valid.
        if not any(rl.lstrip().startswith("⏺") for rl in response_lines):
            return ""

        kept: list[str] = []
        for raw_line in response_lines:
            line = raw_line.strip()
            if not line:
                # Preserve paragraph breaks so the daemon's bottom-up
                # last-paragraph scan in ``_truncate_for_speech`` can
                # find Claude's final answer instead of the "Let me
                # check…" / "Found it…" preamble that Claude Code 2.x
                # emits between tool calls.
                if kept and kept[-1] != "":
                    kept.append("")
                continue
            # ⏺ Bash(...) / ⏺ Read(...) — tool invocation headers.
            if line.startswith("⏺") and "(" in line:
                continue
            # ⎿ ...  — tool output rendering.
            if line.startswith("⎿"):
                continue
            if _RE_SEPARATOR.match(line):
                continue
            # Completion markers like "✻ Worked for 4s" — Claude
            # Code chrome printed AFTER the actual response, not
            # response prose.
            if _RE_COMPLETION_MARKER.match(line):
                continue
            # Live status spinner ("✳ Skedaddling… (4s · ↑ 125 tokens …)").
            # Two-tier filter so glyph rotations AND wrap continuations
            # both get caught:
            #   1. _RE_STATUS_SPINNER — whole-line shape, broad glyph
            #      tolerance.
            #   2. _RE_TOKEN_READOUT — substring match on the
            #      "(<Ns> · … tokens …)" parenthetical, which kills any
            #      wrap-continuation that lost its leading glyph (e.g.
            #      a bare "· Marinating… (9s · ↓ 163 tokens …)").
            if _RE_TOKEN_READOUT.search(line):
                continue
            # Wrap continuation tail ("thinking with xhigh effort)" or
            # "with high effort)") — Claude Code's stats parenthetical
            # often wraps in narrow panes and the closing fragment lands
            # on its own line after the digit-bearing line is already gone.
            if _RE_READOUT_WRAP_TAIL.match(line):
                continue
            if _RE_STATUS_SPINNER.search(line):
                continue
            # Footer hint fragments ("and PRs", "for history and PRs") —
            # part of Claude Code's persistent help text, never response.
            if _RE_HISTORY_PR_HINT.match(line):
                continue
            if line.startswith("?") and "shortcut" in line:
                continue
            if "esc to interrupt" in line:
                continue
            if line == "⏺":
                continue
            # Claude Code session-rating prompt — periodically pops in
            # the pane and ends up being read aloud as "Black circle,
            # how is Claude doing this session" if not stripped. The
            # block looks like:
            #   ● How is Claude doing this session? (optional)
            #   1: Bad    2: Fine   3: Good   0: Dismiss
            # Note ● (U+25CF) is distinct from ⏺ (U+23FA) which prefixes
            # real agent prose.
            if line.startswith("●"):
                continue
            if "How is Claude doing this session" in line:
                continue
            if _RE_SESSION_RATING_OPTS.match(line):
                continue
            # Strip the leading ⏺ that Claude Code prefixes onto prose.
            if line.startswith("⏺"):
                line = line[1:].strip()
            # After stripping the bullet, drop lines whose entire content
            # is just punctuation/ellipsis — those are Claude Code's
            # "still thinking / continuing" placeholder, not the agent's
            # actual response. Without this, a `⏺ …` placeholder painted
            # before the real reply finishes lands as the extracted
            # response and the daemon speaks silence.
            if line and all(ch in "…·•∙⋅⸱.⌬ \t" for ch in line):
                continue
            kept.append(line)

        # Trim trailing paragraph break so split('\n\n') doesn't yield
        # an empty final chunk that fools the last-paragraph scan.
        while kept and kept[-1] == "":
            kept.pop()

        # If nothing real survived the chrome filters, return empty so the
        # poll loop keeps waiting for the agent's actual reply rather than
        # accepting a placeholder. The empty return triggers another
        # capture cycle in the caller (send() polls until non-empty OR
        # timeout).
        if not kept or all(not k.strip() for k in kept):
            return ""

        return "\n".join(kept)


__all__ = [
    "BrainSession",
    "has_ready_prompt",
    "looks_like_dead_pane",
    "strip_ansi",
    "strip_formatting_for_tts",
]
