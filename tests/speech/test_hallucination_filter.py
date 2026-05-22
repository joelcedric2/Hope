"""Filter for whisper's classic silence-hallucinations.

Without this filter:

* A 1.18-second block of silence comes out as "Thank you." and gets
  spoken-back-at by Hope ("Anytime.") — observed live in the daemon
  log at 2026-05-22 18:00.
* A 1-second sigh comes out as "We're..." → dispatched to the brain
  → 8-minute timeout because Claude has nothing actionable to do
  with two words.

Both turns burn an ack, an LLM call, and orb state.
"""

from __future__ import annotations

import pytest

from hope.speech.whisper_cpp import _is_likely_hallucination


@pytest.mark.parametrize("text,dur", [
    ("Thank you.", 1.18),
    ("thank you", 1.0),
    ("Thanks for watching.", 1.5),
    ("Thanks for watching the video.", 2.0),
    ("you", 0.8),
    ("Hmm", 0.5),
    ("Okay.", 0.9),
    ("Bye bye.", 1.0),
])
def test_known_hallucinations_dropped_on_short_segments(text, dur):
    assert _is_likely_hallucination(text, dur) is True


@pytest.mark.parametrize("text,dur", [
    ("Thank you for the help with my code.", 3.5),   # real utterance, longer
    ("Hope, thanks for watching that video with me.", 4.2),
    ("you know what I mean", 2.7),
])
def test_known_phrases_allowed_on_normal_length_segments(text, dur):
    """If the phrase appears in a real-length utterance, trust it —
    we'd rather take a few false-positive turns than censor real
    requests."""
    assert _is_likely_hallucination(text, dur) is False


@pytest.mark.parametrize("text,dur", [
    ("We're...", 1.0),
    ("I...", 0.6),
    ("And...", 1.2),
    ("So..", 0.8),
])
def test_open_fragment_stubs_dropped(text, dur):
    assert _is_likely_hallucination(text, dur) is True


@pytest.mark.parametrize("text,dur", [
    ("Open Instagram and message Bright.", 3.0),
    ("Wake up, Hope.", 1.8),
    ("Hey Hope, what time is it?", 2.2),
    ("Play some music on YouTube.", 2.5),
])
def test_real_commands_pass_through(text, dur):
    assert _is_likely_hallucination(text, dur) is False


def test_punctuation_does_not_break_match():
    assert _is_likely_hallucination("THANK YOU!", 1.0) is True
    assert _is_likely_hallucination("Thank you?", 1.0) is True
    assert _is_likely_hallucination("thank you.", 1.0) is True


def test_long_silence_hallucination_still_dropped_if_under_threshold():
    """2.5s is the cutoff — a 2.4s "Thank you" still gets dropped."""
    assert _is_likely_hallucination("Thank you.", 2.4) is True
    assert _is_likely_hallucination("Thank you.", 2.6) is False
