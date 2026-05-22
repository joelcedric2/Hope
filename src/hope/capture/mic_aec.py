"""AVAudioEngine + VoiceProcessingIO microphone capture.

A drop-in replacement for :class:`hope.capture.mic.MicCapture` that uses
macOS's Voice Processing audio unit to subtract Hope's own TTS from the
captured stream at the sample level. The legacy capture is raw PortAudio
— it hears every word Hope speaks come back through the mic and we
spent an entire conversation patching the daemon's transcript-level
echo guard around that. AEC at the OS layer makes the whole category
of bugs go away.

What the audio unit does for us:

* **Acoustic echo cancellation.** macOS uses the system audio output as
  a reference signal and subtracts it from the mic capture in real time.
  Verified locally at ≈40 dB suppression of a 1 kHz tone played through
  the speakers (see ``scripts/test_aec_capture.py``).
* **Voice isolation + AGC.** Apple's voice-processing pipeline also
  bandlimits to speech frequencies and applies automatic gain control,
  so whispered "hey Hope" and shouted "HEY HOPE" both reach silero-VAD
  at a comparable level.
* **Per-app system selector.** Sonoma exposes a Control Center toggle
  letting the user pick Standard / Voice Isolation / Wide Spectrum
  per-app for free, on top of VPIO's defaults.

Contract — identical to :class:`MicCapture`. Same ``MicFrame`` queue
items (32 ms / 512 int16 samples at 16 kHz mono), same
``start`` / ``stop`` / ``is_running`` / ``queue`` / ``subscribe`` /
``unsubscribe`` API. Callers (whisper backend, wake monitor) don't know
which capture path is live.

Format plumbing — VPIO's native input format is 48 kHz Float32 (the
exact channel count depends on the active output device — laptop
speakers report 1 ch, a multichannel HDMI sink reports 7). We install
the tap with an explicit mono Float32 ``AVAudioFormat``; the engine
downmixes for us. The tap callback then decimates 48→16 kHz (every
third sample — adequate for a speech signal that's already band-limited
by VPIO) and converts to int16 before chunking into 512-sample frames.

Lifecycle — start the engine once, capture forever. ``stop`` removes
the tap and stops the engine. Re-entrant safe.

Failure mode — if AVFoundation isn't importable (non-Darwin, missing
PyObjC) ``start`` raises :class:`ImportError`. Callers should catch and
fall back to the raw :class:`MicCapture`. The helper
:func:`build_capture` does that automatically.
"""

from __future__ import annotations

import logging
import queue
import struct
import threading
from typing import Callable, List, Optional

import numpy as np

from hope.capture.mic import (
    CHANNELS,
    DTYPE,
    FRAME_SAMPLES,
    SAMPLE_RATE_HZ,
    MicFrame,
)

logger = logging.getLogger(__name__)


_VPIO_NATIVE_SR = 48000  # AVAudioEngine VPIO native sample rate
_DECIMATION = _VPIO_NATIVE_SR // SAMPLE_RATE_HZ  # 48000 / 16000 == 3
assert _VPIO_NATIVE_SR % SAMPLE_RATE_HZ == 0, "decimation must be integer"


# Lazy import. AVFoundation is Darwin-only and pulls in a chunk of
# PyObjC; we don't want a daemon running with aec=none to pay that cost.
def _load_avfoundation():
    """Return the AVFoundation module, or raise ImportError on failure."""
    try:
        import AVFoundation  # noqa: F401
        import objc  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "AVFoundation + PyObjC are required for aec=voice_processing. "
            "Install with: .venv/bin/pip install pyobjc-core "
            "pyobjc-framework-AVFoundation"
        ) from exc
    return AVFoundation


class AECMicCapture:
    """AVAudioEngine + VoiceProcessingIO drop-in for :class:`MicCapture`.

    Same queue contract: 32 ms int16 mono frames at 16 kHz. The
    ``device`` parameter is accepted for API parity but ignored — VPIO
    binds to the system default input.
    """

    def __init__(
        self,
        device: Optional[str | int] = None,
        *,
        frame_queue: Optional["queue.Queue[MicFrame]"] = None,
    ) -> None:
        # Device is accepted for API symmetry but VPIO follows the
        # system default input. Log so anyone passing an explicit device
        # knows it's being ignored.
        if device is not None:
            logger.info(
                "AECMicCapture: 'device=%r' ignored — VPIO uses system "
                "default input. Change input in System Settings → Sound.",
                device,
            )
        self._queue: queue.Queue[MicFrame] = frame_queue or queue.Queue(maxsize=256)
        self._lock = threading.Lock()
        self._running = False
        self._frame_listeners: List[Callable[[MicFrame], None]] = []
        # Engine state — populated by start().
        self._engine = None
        self._input_node = None
        self._tap_fmt = None  # AVAudioFormat we asked the tap for
        # Resample/chunking carryovers — VPIO buffer sizes vary (4096
        # frames per tap is what we ask for, but the engine occasionally
        # delivers less). We bridge the gap by holding leftover int16
        # samples between callbacks until we have a full FRAME_SAMPLES.
        self._carry: np.ndarray = np.empty(0, dtype=np.int16)
        self._carry_lock = threading.Lock()
        # Decimation phase — we keep every Nth sample, so we have to
        # remember where the kept-sample index landed across callbacks
        # so chunks stay aligned at the source rate.
        self._decim_offset = 0

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> None:
        """Boot AVAudioEngine with VPIO on the input node. Idempotent."""
        with self._lock:
            if self._running:
                return
            AVFoundation = _load_avfoundation()

            engine = AVFoundation.AVAudioEngine.alloc().init()
            input_node = engine.inputNode()
            # Enable voice processing BEFORE starting. The engine swaps
            # the input AU to VPIO and uses the system output as the
            # reference signal for AEC.
            ok, err = input_node.setVoiceProcessingEnabled_error_(True, None)
            if not ok:
                raise RuntimeError(
                    f"setVoiceProcessingEnabled failed: {err}"
                )
            # Minimise ducking of other audio. macOS's default voice-
            # processing mode pushes media playback (afplay / Kokoro TTS,
            # YouTube in Safari, anything else) down ~12 dB to leave
            # headroom for a human on a call. Hope IS the audio you want
            # to hear, not the silenced background — so we set the
            # ducking level to Min and disable the "advanced ducking"
            # heuristic that lowers level when a voice is detected in
            # the input. AEC itself stays fully active.
            try:
                cfg = AVFoundation.AVAudioVoiceProcessingOtherAudioDuckingConfiguration(
                    enableAdvancedDucking=False,
                    duckingLevel=AVFoundation.AVAudioVoiceProcessingOtherAudioDuckingLevelMin,
                )
                input_node.setVoiceProcessingOtherAudioDuckingConfiguration_(cfg)
                logger.info(
                    "AECMicCapture: set VPIO ducking to Min/no-advanced "
                    "(otherwise Kokoro TTS plays ~12 dB lower than YouTube)"
                )
            except Exception:
                # Older macOS (pre-Sonoma) doesn't expose this API; fine
                # to skip, the cost is just reduced playback volume.
                logger.debug(
                    "VPIO ducking-config API not available — daemon will "
                    "play TTS at slightly reduced level", exc_info=True,
                )
            # AGC on input is desirable (whispered vs shouted wake words
            # normalize). Leave it on by default.
            try:
                input_node.setVoiceProcessingAGCEnabled_(True)
            except Exception:
                pass

            # Ask the tap for mono Float32 at VPIO's native rate. The
            # engine performs any downmix/conversion to that format.
            tap_fmt = (
                AVFoundation.AVAudioFormat.alloc()
                .initWithCommonFormat_sampleRate_channels_interleaved_(
                    AVFoundation.AVAudioPCMFormatFloat32,
                    float(_VPIO_NATIVE_SR),
                    1,
                    False,
                )
            )

            # PyObjC delivers floatChannelData() as a tuple of
            # objc.varlist; slicing returns a Python list/buffer we can
            # feed straight to numpy. The callback runs on the
            # AVAudioEngine render thread — KEEP IT FAST. Anything that
            # blocks here will stutter audio and trip
            # `kAUVoiceIOErr_HostTimeOverflow`.
            def _tap(buffer, when) -> None:
                try:
                    n = int(buffer.frameLength())
                except Exception:
                    return
                if n <= 0:
                    return
                chans = buffer.floatChannelData()
                if not chans:
                    return
                try:
                    samples = np.asarray(chans[0][:n], dtype=np.float32)
                except Exception:
                    return
                self._handle_float32_block(samples)

            input_node.installTapOnBus_bufferSize_format_block_(
                0, 4096, tap_fmt, _tap,
            )
            ok, err = engine.startAndReturnError_(None)
            if not ok:
                # Tap is installed but engine refused — tear down so a
                # retry isn't poisoned.
                try:
                    input_node.removeTapOnBus_(0)
                except Exception:
                    pass
                raise RuntimeError(f"engine.startAndReturnError_ failed: {err}")

            self._engine = engine
            self._input_node = input_node
            self._tap_fmt = tap_fmt
            self._running = True
            logger.info(
                "AECMicCapture started — VPIO active "
                "(native fmt: %s)",
                input_node.inputFormatForBus_(0),
            )

    def stop(self) -> None:
        """Tear the engine down. Idempotent."""
        with self._lock:
            if not self._running:
                return
            engine = self._engine
            input_node = self._input_node
            self._engine = None
            self._input_node = None
            self._tap_fmt = None
            self._running = False
        # Drop the tap first so no callbacks fire while engine.stop runs.
        if input_node is not None:
            try:
                input_node.removeTapOnBus_(0)
            except Exception as exc:
                logger.debug("removeTapOnBus_ raised: %s", exc)
        if engine is not None:
            try:
                engine.stop()
            except Exception as exc:
                logger.debug("engine.stop raised: %s", exc)
        # Reset carry so a subsequent start() doesn't replay stale audio.
        with self._carry_lock:
            self._carry = np.empty(0, dtype=np.int16)
            self._decim_offset = 0
        logger.info("AECMicCapture stopped.")

    # -- accessors ----------------------------------------------------------

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def queue(self) -> "queue.Queue[MicFrame]":
        return self._queue

    # -- frame fan-out ------------------------------------------------------

    def subscribe(self, callback: Callable[[MicFrame], None]) -> None:
        with self._lock:
            if callback not in self._frame_listeners:
                self._frame_listeners.append(callback)

    def unsubscribe(self, callback: Callable[[MicFrame], None]) -> None:
        with self._lock:
            try:
                self._frame_listeners.remove(callback)
            except ValueError:
                pass

    @staticmethod
    def list_devices() -> List[dict]:
        # API parity. AVAudioEngine reads the system default input;
        # device enumeration is handled in System Settings, not here.
        return []

    # -- internals ----------------------------------------------------------

    def _handle_float32_block(self, samples: np.ndarray) -> None:
        """Tap callback body — decimate 48→16 kHz, convert to int16,
        emit complete ``MicFrame`` chunks. Runs on the audio render
        thread; do not block.
        """
        # Decimation with phase carried across calls. ``_decim_offset``
        # is the index of the first sample we should keep in this block.
        if samples.size == 0:
            return
        start = self._decim_offset
        if start >= samples.size:
            # Whole block falls before our next keep-index — just shift
            # the offset and bail.
            self._decim_offset = start - samples.size
            return
        kept = samples[start::_DECIMATION]
        # Advance the offset so the NEXT block continues the same
        # decimation grid.
        last_kept_in_block = start + (kept.size - 1) * _DECIMATION
        next_kept_in_block = last_kept_in_block + _DECIMATION
        self._decim_offset = next_kept_in_block - samples.size
        if self._decim_offset < 0:
            # Numerical guard — should not happen with N=3.
            self._decim_offset = 0

        # Convert float32 (-1..1) → int16 with clipping.
        i16 = np.clip(kept * 32767.0, -32768.0, 32767.0).astype(np.int16)

        # Chunk into FRAME_SAMPLES windows. Anything left over carries
        # to the next callback.
        with self._carry_lock:
            buf = np.concatenate([self._carry, i16]) if self._carry.size else i16
            n_frames = buf.size // FRAME_SAMPLES
            if n_frames == 0:
                self._carry = buf
                return
            payload = buf[: n_frames * FRAME_SAMPLES]
            self._carry = buf[n_frames * FRAME_SAMPLES:]
        # Emit each chunk.
        import time as _time
        for i in range(n_frames):
            chunk = payload[i * FRAME_SAMPLES : (i + 1) * FRAME_SAMPLES]
            frame = MicFrame(pcm=chunk.tobytes(), timestamp=_time.monotonic())
            try:
                self._queue.put_nowait(frame)
            except queue.Full:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._queue.put_nowait(frame)
                except queue.Full:
                    pass
            for listener in list(self._frame_listeners):
                try:
                    listener(frame)
                except Exception as exc:  # pragma: no cover — defensive
                    logger.warning("mic frame listener raised: %s", exc)


def build_capture(
    *,
    aec: str,
    device: Optional[str | int] = None,
    frame_queue: Optional["queue.Queue[MicFrame]"] = None,
):
    """Factory: returns either :class:`AECMicCapture` or
    :class:`MicCapture` based on the config flag.

    Falls back to raw :class:`MicCapture` (with a WARNING) when AEC is
    requested but AVFoundation isn't importable — so a misconfigured
    Linux box or a Mac missing PyObjC still boots.
    """
    from hope.capture.mic import MicCapture

    if aec == "voice_processing":
        try:
            _load_avfoundation()
            logger.info("Mic capture: aec=voice_processing (AVAudioEngine + VPIO)")
            return AECMicCapture(device=device, frame_queue=frame_queue)
        except ImportError as exc:
            logger.warning(
                "aec=voice_processing requested but unavailable (%s) — "
                "falling back to raw MicCapture",
                exc,
            )
    elif aec not in ("none", "", None):
        logger.warning(
            "unknown aec=%r — falling back to raw MicCapture", aec,
        )
    return MicCapture(device=device, frame_queue=frame_queue)


__all__ = ["AECMicCapture", "build_capture"]
