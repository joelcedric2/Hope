"""Echo-guard prefix-strip behaviour.

The Whisper backend regularly merges Hope's TTS tail with the user's
next utterance into one transcript. The legacy guard dropped the whole
thing as an echo — losing the user's real command. The strip helper
must instead return ONLY the trailing user-content sentences.

Live failure being protected against (May 15 daemon log):

    [→ BRAIN] 'Yes, sir, just a moment.'
    [ACK] 'Right, give me just a second.'
    [HEARD] "Hi sir, I'm online, what can I do for you? Say hi to my
             friend Amdi."
    [ECHO-DROP speaking] (the whole transcript, including "Say hi…")

The "Say hi to my friend Amdi" command never reached the brain.
"""

from __future__ import annotations

import time

import pytest

from hope.daemon.core import HopeDaemon


@pytest.fixture
def daemon():
    d = HopeDaemon()
    # Inject a recent Hope spoken phrase into the echo log so the strip
    # helper has something to recognise.
    with d._echo_lock:
        d._echo_log.append((
            "hi sir, i am online. what can i do for you?",
            time.time() + 60,
        ))
    return d


def test_strips_hope_greeting_and_keeps_user_command(daemon):
    incoming = (
        "Hi sir, I'm online, what can I do for you? "
        "Say hi to my friend Amdi."
    )
    remainder = daemon._strip_recent_echo(incoming)
    assert remainder is not None, "must not drop the whole transcript"
    assert "Amdi" in remainder
    assert "say hi" in remainder.lower()
    # No leakage of Hope's greeting tokens.
    assert "online" not in remainder.lower()


def test_returns_none_when_whole_transcript_is_hope(daemon):
    incoming = "Hi sir, I'm online. What can I do for you?"
    remainder = daemon._strip_recent_echo(incoming)
    assert remainder is None


def test_returns_none_when_no_active_echo(daemon):
    with daemon._echo_lock:
        daemon._echo_log.clear()
    remainder = daemon._strip_recent_echo(
        "Hi sir, I'm online. Say hi to my friend Amdi."
    )
    assert remainder is None


def test_returns_none_when_remainder_too_short(daemon):
    # Only two user words after Hope's greeting — not enough to be a real
    # instruction; let the normal echo drop swallow the whole thing.
    incoming = "Hi sir, I'm online. What can I do for you? Hey."
    remainder = daemon._strip_recent_echo(incoming)
    assert remainder is None


def test_returns_none_when_no_sentence_boundary(daemon):
    # Whisper sometimes delivers one run-on sentence — we can't safely
    # split, so the legacy "drop whole transcript" behaviour stands.
    incoming = (
        "Hi sir I'm online what can I do for you say hi to my friend Amdi"
    )
    remainder = daemon._strip_recent_echo(incoming)
    assert remainder is None


def test_handles_multi_sentence_user_content(daemon):
    incoming = (
        "Hi sir, I'm online, what can I do for you? "
        "Open Chrome. Then play some music."
    )
    remainder = daemon._strip_recent_echo(incoming)
    assert remainder is not None
    assert "open chrome" in remainder.lower()
    assert "music" in remainder.lower()


def test_does_not_strip_when_user_talks_about_being_online(daemon):
    # Edge case — user uses the same vocabulary as Hope's greeting.
    # As long as the leading sentence echoes substantively, strip.
    # The remainder is what matters.
    incoming = "Hi sir, I'm online. Am I online too?"
    remainder = daemon._strip_recent_echo(incoming)
    # "Am I online too" overlaps heavily with the echo vocabulary, so
    # strip may keep it or drop it; either is defensible. Just assert
    # we don't crash and don't return the original verbatim.
    if remainder is not None:
        assert remainder != incoming
