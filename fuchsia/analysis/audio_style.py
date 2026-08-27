"""Audio conditioning: what you play steers what Fuchsia plays.

Runs on the analysis thread. Snapshots the rolling capture, decimates to
16 kHz, embeds with MusicCoCa, and hands the embedding to StyleEngine, which
blends it with the text/scene style rather than replacing it -- the design
intent is "follows your vibe without chasing every note" (DESIGN §4.5).

Silence gating matters more than it looks: without it, the pauses between
phrases drag the style toward "silence" and the model slowly dies away.
"""

from __future__ import annotations

import threading
import time


class AudioConditioner:
    def __init__(self, backend, capture, style_engine, *,
                 interval_seconds: float = 4.0, window_seconds: float = 10.0,
                 blend_weight: float = 0.35, silence_rms_db: float = -50.0,
                 enabled: bool = True):
        self.backend = backend
        self.capture = capture
        self.style = style_engine
        self.interval = interval_seconds
        self.window = window_seconds
        self.silence_rms_db = silence_rms_db
        self.enabled = enabled
        self.style.audio_blend = blend_weight

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._trigger = threading.Event()
        # metrics
        self.encodes = 0
        self.skipped_silent = 0
        self.last_rms_db = -999.0
        self.last_encode_ms = 0.0
        self.last_error: str | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="fuchsia-analysis",
                                        daemon=True)
        self._thread.start()

    def trigger(self) -> None:
        """Footswitch / pad: encode now rather than at the next interval."""
        self._trigger.set()

    def stop(self) -> None:
        self._stop.set()
        self._trigger.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def encode_once(self) -> bool:
        """Returns True if the style was updated."""
        pcm = self.capture.snapshot(self.window)
        if pcm.size == 0:
            return False
        self.last_rms_db = self.capture.rms_db(pcm)
        if self.last_rms_db < self.silence_rms_db:
            # Hold the previous embedding rather than drifting toward silence.
            self.skipped_silent += 1
            return False
        mono16 = self.capture.to_mono_16k(pcm)
        t0 = time.perf_counter()
        try:
            emb = self.backend.encode_audio_style(mono16, sr=16000)
        except Exception as exc:                     # noqa: BLE001
            self.last_error = f"{type(exc).__name__}: {exc}"
            return False
        self.last_encode_ms = (time.perf_counter() - t0) * 1000
        self.style.set_audio_embedding(emb)
        self.encodes += 1
        return True

    def _run(self) -> None:
        while not self._stop.is_set():
            fired = self._trigger.wait(timeout=self.interval)
            self._trigger.clear()
            if self._stop.is_set():
                return
            if self.enabled:
                self.encode_once()

    def metrics(self) -> dict:
        return {
            "encodes": self.encodes,
            "skipped_silent": self.skipped_silent,
            "input_rms_db": round(self.last_rms_db, 1),
            "encode_ms": round(self.last_encode_ms, 1),
            "blend": round(self.style.audio_blend, 3),
            "error": self.last_error,
        }
