"""Standalone proof: AVAudioEngine + VoiceProcessingIO actually suppresses
Hope's own TTS in the captured mic stream.

What this script does:

1. Generate a 1 s 1 kHz tone, save to /tmp/aec_probe.wav.
2. Capture 6 s of mic audio TWO WAYS:
     A. Raw `sounddevice.RawInputStream` — what `MicCapture` does today.
     B. `AVAudioEngine` with `voiceProcessingEnabled=true` on the input
        node — the proposed AEC path.
3. During seconds 1.0–5.0 of each capture, play `aec_probe.wav` through
   `afplay`. The tone goes out the speakers at default volume.
4. Compute RMS of the captured signal in the tone window vs the silent
   pre-roll. The tone should be HEARD by the raw capture (high RMS
   during tone window) and SUPPRESSED by the AEC capture (RMS not much
   higher than pre-roll).
5. Print a "suppression dB" number — the ratio of (raw tone RMS / AEC
   tone RMS), expressed in dB. ≥ 20 dB means AEC is doing real work.

This script DOES NOT modify any production code. It's safe to run with
the daemon up — it captures from the same default mic but doesn't
interfere. You'll hear a 1 kHz beep during the test; that's the probe.

Usage::

    .venv/bin/python scripts/test_aec_capture.py
"""

from __future__ import annotations

import math
import struct
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path
from typing import List

import numpy as np


PROBE_PATH = Path("/tmp/aec_probe.wav")
SAMPLE_RATE = 48000
TONE_FREQ_HZ = 1000.0
TONE_DURATION_S = 4.0
PRE_ROLL_S = 1.0
POST_ROLL_S = 1.0
TOTAL_S = PRE_ROLL_S + TONE_DURATION_S + POST_ROLL_S


def _generate_tone() -> Path:
    """Write a mono 16-bit 1 kHz tone WAV to disk, return its path."""
    n = int(TONE_DURATION_S * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    # 0.5 amplitude — loud enough to be obviously audible across the
    # room, not so loud the mic clips.
    samples = (0.5 * np.sin(2 * math.pi * TONE_FREQ_HZ * t)).astype(np.float32)
    pcm16 = (samples * 32767).astype(np.int16).tobytes()
    with wave.open(str(PROBE_PATH), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm16)
    return PROBE_PATH


def _play_probe_async(start_at: float) -> threading.Thread:
    """Spawn afplay at *start_at* (monotonic seconds offset) in a thread."""
    def _go():
        delay = start_at - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        subprocess.run(
            ["afplay", str(PROBE_PATH)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    t = threading.Thread(target=_go, daemon=True)
    t.start()
    return t


# ---------------------------------------------------------------------------
# Path A — raw sounddevice (today's MicCapture)
# ---------------------------------------------------------------------------


def capture_raw() -> np.ndarray:
    import sounddevice as sd

    # 16 kHz mono int16 — same shape MicCapture uses.
    target_sr = 16000
    samples_total = int(TOTAL_S * target_sr)
    print(f"[raw] capturing {TOTAL_S:.1f}s @ {target_sr} Hz mono int16…")
    t0 = time.monotonic()
    play_thread = _play_probe_async(start_at=t0 + PRE_ROLL_S)
    rec = sd.rec(samples_total, samplerate=target_sr, channels=1,
                 dtype="int16", blocking=True)
    play_thread.join()
    return rec.flatten().astype(np.float32) / 32768.0


# ---------------------------------------------------------------------------
# Path B — AVAudioEngine with VoiceProcessingIO
# ---------------------------------------------------------------------------


def capture_aec() -> np.ndarray:
    import AVFoundation
    import objc

    eng = AVFoundation.AVAudioEngine.alloc().init()
    input_node = eng.inputNode()
    # Enable voice processing on the input node BEFORE starting the
    # engine. macOS will install the VPIO unit and use the system
    # output as the AEC reference signal.
    ok, err = input_node.setVoiceProcessingEnabled_error_(True, None)
    if not ok:
        raise RuntimeError(f"setVoiceProcessingEnabled failed: {err}")

    raw_fmt = input_node.inputFormatForBus_(0)
    sr_in = float(raw_fmt.sampleRate())
    ch_in = int(raw_fmt.channelCount())
    print(f"[aec] input bus format (post-VPIO): {sr_in:.0f} Hz, {ch_in} ch, "
          f"voiceProcessingEnabled={input_node.isVoiceProcessingEnabled()}")

    # Force the tap to deliver mono float32 — VPIO will downmix internally.
    # Without this, on systems where the output is 7.1-surround (TV/HDMI)
    # we get 7-channel buffers and have to downmix in Python.
    tap_fmt = AVFoundation.AVAudioFormat.alloc().initWithCommonFormat_sampleRate_channels_interleaved_(
        AVFoundation.AVAudioPCMFormatFloat32,  # 1 (Float32 non-interleaved)
        sr_in,
        1,
        False,
    )
    print(f"[aec] tap format: {tap_fmt.sampleRate():.0f} Hz, "
          f"{tap_fmt.channelCount()} ch")

    captured: List[np.ndarray] = []
    capture_lock = threading.Lock()

    # AVAudioNodeTapBlock: void (^)(AVAudioPCMBuffer *, AVAudioTime *).
    # PyObjC delivers the buffer's `floatChannelData()` as a tuple of
    # `objc.varlist` (one per channel). Slicing a varlist yields a Python
    # list of floats; numpy converts that to an array.
    def _tap(buffer, when):
        n_frames = int(buffer.frameLength())
        if n_frames == 0:
            return
        chans = buffer.floatChannelData()
        if not chans:
            return
        try:
            samples = np.asarray(chans[0][:n_frames], dtype=np.float32)
        except Exception:
            return
        with capture_lock:
            captured.append(samples)

    input_node.installTapOnBus_bufferSize_format_block_(
        0, 4096, tap_fmt, _tap,
    )

    started_ok, err = eng.startAndReturnError_(None)
    if not started_ok:
        raise RuntimeError(f"engine.start failed: {err}")
    print(f"[aec] engine running, recording {TOTAL_S:.1f}s…")

    t0 = time.monotonic()
    play_thread = _play_probe_async(start_at=t0 + PRE_ROLL_S)
    time.sleep(TOTAL_S)
    play_thread.join()

    eng.stop()
    input_node.removeTapOnBus_(0)

    with capture_lock:
        if not captured:
            raise RuntimeError("[aec] no audio captured")
        full = np.concatenate(captured).astype(np.float32)
    print(f"[aec] captured {len(full)} frames @ {sr_in:.0f} Hz "
          f"= {len(full) / sr_in:.2f}s")

    # Resample to 16 kHz for fair comparison with the raw path. Cheap
    # decimation (every 3rd sample) — fine for an RMS measurement.
    if abs(sr_in - 48000.0) < 1.0:
        full = full[::3]
    return full


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))


def db(ratio: float) -> float:
    if ratio <= 1e-12:
        return float("-inf")
    return 20.0 * math.log10(ratio)


def analyse(label: str, samples: np.ndarray) -> dict:
    sr = 16000  # both paths normalised to 16 kHz
    pre = samples[: int(PRE_ROLL_S * sr)]
    tone = samples[int(PRE_ROLL_S * sr): int((PRE_ROLL_S + TONE_DURATION_S) * sr)]
    pre_rms = rms(pre)
    tone_rms = rms(tone)
    print(f"[{label}] pre-roll RMS: {pre_rms:.4f}   "
          f"tone-window RMS: {tone_rms:.4f}   "
          f"ratio: {tone_rms / max(pre_rms, 1e-9):.1f}x "
          f"({db(tone_rms / max(pre_rms, 1e-9)):.1f} dB above floor)")
    return {"pre": pre_rms, "tone": tone_rms}


def main() -> int:
    print("=== AEC suppression probe ===\n")
    _generate_tone()
    print(f"probe tone written to {PROBE_PATH} "
          f"({TONE_FREQ_HZ:.0f} Hz, {TONE_DURATION_S:.1f}s)\n")

    print("--- Path A: raw sounddevice ---")
    raw = capture_raw()
    a = analyse("raw", raw)
    print()

    # Brief pause so the speaker stops ringing before path B.
    time.sleep(0.5)

    print("--- Path B: AVAudioEngine + VPIO ---")
    aec = capture_aec()
    b = analyse("aec", aec)
    print()

    # The headline number: how much quieter is the tone in the AEC
    # capture vs the raw capture, controlling for floor noise.
    raw_rise = a["tone"] - a["pre"]
    aec_rise = b["tone"] - b["pre"]
    if raw_rise <= 0:
        print("[result] raw capture didn't actually pick up the tone "
              "above its noise floor — afplay might be too quiet, or the "
              "mic isn't pointing at the speaker. Bump system volume "
              "and re-run.")
        return 2
    suppression_db = db(raw_rise / max(aec_rise, 1e-9))
    print(f"[result] raw-vs-AEC tone-rise ratio: "
          f"{raw_rise / max(aec_rise, 1e-9):.1f}x = {suppression_db:.1f} dB "
          "of suppression")
    if suppression_db >= 20.0:
        print("[result] PASS — VPIO suppresses the system-output tone "
              "by ≥20 dB. Safe to wire into MicCapture.")
        return 0
    if suppression_db >= 10.0:
        print("[result] MARGINAL — some suppression but not telecom-grade. "
              "Worth investigating: maybe AGC needs disabling, maybe the "
              "test tone is leaking via desk vibration not the speaker, "
              "maybe Voice Isolation isn't picked.")
        return 1
    print("[result] FAIL — VPIO didn't meaningfully suppress the tone. "
          "Don't ship this path. Investigate before proceeding.")
    return 3


if __name__ == "__main__":
    sys.exit(main())
