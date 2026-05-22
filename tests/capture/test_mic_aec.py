"""Tests for the AEC mic-capture path.

These cover the parts of :mod:`hope.capture.mic_aec` that don't need
an actual AVAudioEngine instance:

* The 48→16 kHz decimation maths emits the right number of frames.
* The carryover queue stitches partial blocks correctly.
* The ``build_capture`` factory routes by config flag and falls back
  cleanly when AVFoundation isn't importable.

The live-engine path is covered by ``scripts/test_aec_capture.py`` —
that's an end-to-end probe that needs the speaker + mic loop and
can't run unattended in CI.
"""

from __future__ import annotations

import sys
import queue

import numpy as np
import pytest

from hope.capture.mic import FRAME_SAMPLES, MicFrame, SAMPLE_RATE_HZ
from hope.capture.mic_aec import AECMicCapture, build_capture


def _make_block(duration_ms: int, freq_hz: float = 440.0) -> np.ndarray:
    """48 kHz float32 sinusoid of given duration."""
    n = int(48_000 * duration_ms / 1000)
    t = np.arange(n) / 48_000.0
    return (0.5 * np.sin(2 * np.pi * freq_hz * t)).astype(np.float32)


def test_decimation_emits_full_32ms_frames():
    """A 96 ms block (~4608 source samples → 1536 at 16 kHz)
    yields exactly 3 32-ms frames."""
    cap = AECMicCapture()
    block = _make_block(96)
    cap._handle_float32_block(block)
    frames = []
    while True:
        try:
            frames.append(cap.queue.get_nowait())
        except queue.Empty:
            break
    assert len(frames) == 3, f"expected 3 frames, got {len(frames)}"
    for f in frames:
        assert isinstance(f, MicFrame)
        # FRAME_SAMPLES int16 = 2 bytes each.
        assert len(f.pcm) == FRAME_SAMPLES * 2


def test_carryover_stitches_partial_blocks():
    """Two half-frame blocks should still yield exactly one frame."""
    cap = AECMicCapture()
    # 16 ms each: ~768 source samples → 256 at 16 kHz. Two of them =
    # 512 = FRAME_SAMPLES exactly.
    cap._handle_float32_block(_make_block(16))
    # After block 1 we should have 0 emitted frames and ≤256 in carry.
    assert cap.queue.empty()
    cap._handle_float32_block(_make_block(16))
    # Now one full frame should be available.
    f = cap.queue.get_nowait()
    assert isinstance(f, MicFrame)
    assert len(f.pcm) == FRAME_SAMPLES * 2
    # No more.
    assert cap.queue.empty()


def test_silence_block_does_not_clip():
    """A block of zeros stays zeros after int16 conversion (no overflow)."""
    cap = AECMicCapture()
    cap._handle_float32_block(np.zeros(4800, dtype=np.float32))  # 100 ms
    frames = []
    while True:
        try:
            frames.append(cap.queue.get_nowait())
        except queue.Empty:
            break
    assert frames, "expected at least one frame from a 100ms block"
    for f in frames:
        arr = np.frombuffer(f.pcm, dtype=np.int16)
        assert np.all(arr == 0)


def test_listener_fan_out_receives_frame():
    cap = AECMicCapture()
    received = []
    cap.subscribe(received.append)
    cap._handle_float32_block(_make_block(32))  # exactly one frame's worth
    assert len(received) == 1
    cap.unsubscribe(received.append)
    cap._handle_float32_block(_make_block(32))
    # No new delivery after unsubscribe.
    assert len(received) == 1


def test_queue_drops_oldest_under_pressure():
    cap = AECMicCapture(frame_queue=queue.Queue(maxsize=2))
    # 192 ms → 6 frames; queue can only hold 2, so the older 4 must be dropped.
    cap._handle_float32_block(_make_block(192))
    drained = []
    try:
        while True:
            drained.append(cap.queue.get_nowait())
    except queue.Empty:
        pass
    assert len(drained) == 2  # queue capacity respected, no overflow


def test_build_capture_falls_back_when_avfoundation_missing(monkeypatch):
    """Simulate a non-Darwin / missing-PyObjC machine — the factory
    should warn and return a raw MicCapture instead of crashing."""
    # Block the AVFoundation import for the duration of this test.
    monkeypatch.setitem(sys.modules, "AVFoundation", None)
    # ``None`` makes ``import AVFoundation`` raise ImportError — exactly
    # the failure mode build_capture must absorb.
    from hope.capture.mic import MicCapture

    cap = build_capture(aec="voice_processing")
    assert isinstance(cap, MicCapture)
    assert not isinstance(cap, AECMicCapture)


def test_build_capture_returns_raw_when_aec_disabled():
    from hope.capture.mic import MicCapture

    cap = build_capture(aec="none")
    assert isinstance(cap, MicCapture)
    assert not isinstance(cap, AECMicCapture)


def test_build_capture_returns_aec_when_enabled():
    pytest.importorskip("AVFoundation")
    cap = build_capture(aec="voice_processing")
    assert isinstance(cap, AECMicCapture)


def test_aec_capture_running_flag_starts_false():
    cap = AECMicCapture()
    assert cap.is_running is False
