"""Fuchsia daemon: wires backend -> loop -> ring -> audio out, plus control.

Thread inventory (DESIGN §3.2):
  T-audio     audio callback     memcpy only
  T-generate  GeneratorLoop      model + codec, blocks on the ring
  T-control   MIDI + OSC         mutates the ControlBus
  T-analysis  input conditioning Phase 4, optional
"""

from __future__ import annotations

import gc
import os
import threading
import time
from pathlib import Path

import yaml

from .analysis.audio_style import AudioConditioner
from .analysis.capture import RollingCapture
from .control.notes import NoteState
from .control.params import ParamMap, load_mappings
from .control.scenes import Scene, SceneTable
from .control.style import StyleEngine
from .engine.backend import FRAME_SECONDS, SAMPLE_RATE, BackendConfig, MagentaBackend
from .engine.loop import GeneratorLoop
from .engine.ring import RingBuffer
from .engine.state import ControlBus
from .io.audio_out import ClockedNullOut, JackOut, PipeOut, SoundDeviceOut
from .io.midi import MidiInput, MidiOutput
from .io.osc_server import OscControl


def load_config(path="configs/rig.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text())


class Fuchsia:
    def __init__(self, cfg: dict, cfg_dir: str = "configs"):
        self.cfg = cfg
        self.cfg_dir = Path(cfg_dir)
        self.bus = ControlBus()
        self.backend = None
        self.ring = None
        self.out = None
        self.loop = None
        self.capture = None
        self.style = None
        self.scenes = None
        self.notes = None
        self.params = None
        self.osc = None
        self.analysis = None
        self.midi_in: list[MidiInput] = []
        self.midi_out = None
        self._control_thread = None
        self._stop = threading.Event()
        self.warnings: list[str] = []

    # -- setup ------------------------------------------------------------

    def check_rt_limits(self) -> None:
        """rtprio/memlock are what stand between us and a paged-out audio
        thread. Warn loudly with the fix rather than failing silently."""
        import resource
        try:
            rtprio = resource.getrlimit(resource.RLIMIT_RTPRIO)[0]
        except (AttributeError, ValueError):
            rtprio = 0
        memlock = resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
        if rtprio < 70:
            self.warnings.append(
                f"RLIMIT_RTPRIO={rtprio} (<70): the audio thread cannot get "
                "real-time priority. Add to /etc/security/limits.d/99-audio.conf:\n"
                "    @audio - rtprio 95\n    @audio - memlock unlimited\n"
                "then add yourself to the 'audio' group and re-login.")
        if memlock != resource.RLIM_INFINITY and memlock < (1 << 30):
            self.warnings.append(
                f"RLIMIT_MEMLOCK={memlock} bytes: audio buffers may be paged out.")

    def build(self) -> None:
        e, a, c = self.cfg["engine"], self.cfg["audio"], self.cfg["control"]
        self.check_rt_limits()

        self.backend = MagentaBackend(BackendConfig(
            model_id=e["model"], dtype=e.get("dtype", "bfloat16"),
            step_mode=e.get("step_mode", "cudagraph"),
            compile_steps=e.get("compile_steps", False),
            aoti_dir=e.get("aoti_dir"), seed=e.get("seed", 0),
            top_k=e.get("top_k", 40),
        ))
        self.backend.load(
            watchdog_s=float(os.environ.get("FUCHSIA_LOAD_WATCHDOG", 120)))

        chunk_frames = e["frames_per_call"]
        chunk_samples = int(chunk_frames * FRAME_SECONDS * SAMPLE_RATE)
        self.ring = RingBuffer(chunk_samples * e.get("ring_capacity_chunks", 10),
                               channels=a.get("channels", 2))

        self.style = StyleEngine(self.backend,
                                 fade_seconds=c.get("scene_fade_seconds", 1.5))
        self.style.set_target(c.get("default_style", "ambient"), immediate=True)

        self.notes = NoteState(timeout_s=c.get("held_note_timeout_s", 8.0))

        scenes_path = self.cfg_dir / "scenes.yaml"
        if scenes_path.exists():
            raw = yaml.safe_load(scenes_path.read_text())["scenes"]
            lp = {}
            lp_path = self.cfg_dir / "launchpad.yaml"
            if lp_path.exists():
                lp = yaml.safe_load(lp_path.read_text()) or {}
            self.scenes = SceneTable([Scene(**s) for s in raw],
                                     row=lp.get("scene_row", 0),
                                     model=lp.get("model", "pro_mk3"))

        self.loop = GeneratorLoop(
            self.backend, self.ring, self.bus, frames_per_call=chunk_frames,
            style_resolver=lambda snap: self.style.tokens(),
            limit_output=e.get("limit_output", True),
            silence_timeout_s=e.get("silence_timeout_s", 6.0),
        )
        self.loop.style_engine = self.style      # lets the loop skip re-tokenising

        backend = a.get("backend", "sounddevice")
        if backend == "jack":
            self.out = JackOut(self.ring, channels=a.get("channels", 2),
                               fade_frames=a.get("fade_frames", 256))
        elif backend == "pipe":
            self.out = PipeOut(self.ring, samplerate=a.get("sample_rate", 48000),
                               blocksize=a.get("block_frames", 1024),
                               channels=a.get("channels", 2),
                               fade_frames=a.get("fade_frames", 256))
        elif backend == "null":
            self.out = ClockedNullOut(self.ring, samplerate=a.get("sample_rate", 48000),
                                      blocksize=a.get("block_frames", 256),
                                      channels=a.get("channels", 2),
                                      fade_frames=a.get("fade_frames", 256))
        else:
            self.out = SoundDeviceOut(
                self.ring, samplerate=a.get("sample_rate", 48000),
                blocksize=a.get("block_frames", 256),
                channels=a.get("channels", 2), device=a.get("device"),
                fade_frames=a.get("fade_frames", 256))
        self.out.prebuffer_frames = chunk_samples * e.get("prebuffer_chunks", 3)

        an = self.cfg.get("analysis") or {}
        if an.get("enabled"):
            self.capture = RollingCapture(
                seconds=an.get("window_seconds", 10.0),
                sample_rate=a.get("sample_rate", 48000),
                channels=a.get("channels", 2))
            # Both JACK and sounddevice can feed the capture buffer; the pipe
            # and null backends cannot, and say so rather than failing quietly.
            if isinstance(self.out, (JackOut, SoundDeviceOut)):
                self.out.capture = self.capture
            self.analysis = AudioConditioner(
                self.backend, self.capture, self.style,
                interval_seconds=an.get("interval_seconds", 4.0),
                window_seconds=an.get("window_seconds", 10.0),
                blend_weight=an.get("blend_weight", 0.35),
                silence_rms_db=an.get("silence_rms_db", -50.0))
            if not isinstance(self.out, (JackOut, SoundDeviceOut)):
                self.warnings.append(
                    f"analysis enabled but the '{backend}' backend has no audio "
                    "input; use --backend jack or --backend sounddevice, or push "
                    "audio in yourself with Fuchsia.feed_input()")

    # -- MIDI -------------------------------------------------------------

    def attach_midi(self, virtual: bool = False) -> None:
        for fname, kind in (("lumi.yaml", "keys"), ("launchpad.yaml", "grid")):
            p = self.cfg_dir / fname
            if not p.exists():
                continue
            mc = yaml.safe_load(p.read_text())
            vname = f"fuchsia-{kind}" if virtual else None
            mi = MidiInput(mc["device_match"], self._on_midi, virtual_name=vname)
            if mi.open():
                self.midi_in.append(mi)
                if kind == "grid":
                    self.params = ParamMap(load_mappings(mc), self.bus,
                                          style_engine=self.style)
                    mo = MidiOutput(mc["device_match"],
                                    virtual_name=f"{vname}-out" if vname else None)
                    if mo.open() and self.scenes is not None:
                        self.midi_out = mo
                        self.scenes.midi_out = mo
                        if mc.get("programmer_mode") and not virtual:
                            self.scenes.enter_programmer_mode()
            else:
                self.warnings.append(f"no MIDI device matched /{mc['device_match']}/")

    def _on_midi(self, ev) -> None:
        """Runs on the MIDI thread. Only touches the control bus."""
        if ev.kind == "note_on":
            if self.scenes is not None:
                idx = self.scenes.note_to_index(ev.data1)
                if idx is not None:
                    self.scenes.press(idx)
                    return
            self.notes.note_on(ev.data1, ev.data2)
            self.bus.update(notes=self.notes.held)
        elif ev.kind == "note_off":
            if self.scenes is not None and self.scenes.note_to_index(ev.data1) is not None:
                return
            self.notes.note_off(ev.data1)
            self.bus.update(notes=self.notes.held)
        elif ev.kind == "cc" and self.params is not None:
            self.params.handle_cc(ev.data1, ev.data2)

    # -- run --------------------------------------------------------------

    def start(self) -> None:
        self.osc = OscControl(self.bus, self.style, self.scenes, self,
                              port=self.cfg["control"].get("osc_port", 9000))
        self.osc.start()

        self.loop.start()                     # captures the CUDA graph
        # Prebuffer before opening the output so the first sound is clean.
        target = self.out.prebuffer_frames
        deadline = time.perf_counter() + 60
        while self.ring.available < target and time.perf_counter() < deadline:
            time.sleep(0.02)

        gc.collect()
        gc.freeze()                           # long-lived graph out of GC scope
        self.out.start()
        if isinstance(self.out, JackOut):
            self.out.connect_playback()
            if self.capture is not None:
                self.out.connect_capture()

        if self.analysis is not None:
            self.analysis.start()

        self._control_thread = threading.Thread(target=self._control_tick,
                                                name="fuchsia-control", daemon=True)
        self._control_thread.start()

    def _control_tick(self) -> None:
        """Chunk-rate housekeeping: smoothing, scene application, note expiry."""
        period = self.loop.frames_per_call * FRAME_SECONDS
        while not self._stop.is_set():
            if self.params is not None:
                self.params.tick()
            if self.scenes is not None:
                s = self.scenes.apply_pending()
                if s is not None:
                    self.style.set_target(s.prompt)
            if self.notes.expire():
                self.bus.update(notes=self.notes.held)
            time.sleep(period)

    def feed_input(self, block) -> None:
        """Push instrument audio in from outside the audio callback.

        Used when the output backend has no input port -- a file player, or a
        test harness standing in for the guitar that is not plugged in.
        """
        if self.capture is not None:
            self.capture.push(block)

    def metrics(self) -> dict:
        m = self.loop.metrics()
        m.update({
            "xruns": self.out.xruns,
            "out_underruns": self.out.underruns,
            "callbacks": self.out.callbacks,
            "scene": self.scenes.current.name if self.scenes else None,
            "morphing": self.style.morphing,
            "held_notes": self.notes.held,
        })
        if self.analysis is not None:
            m["analysis"] = self.analysis.metrics()
        return m

    def set_prebuffer_chunks(self, chunks: int) -> None:
        cs = int(self.loop.frames_per_call * FRAME_SECONDS * SAMPLE_RATE)
        self.out.prebuffer_frames = max(0, chunks) * cs

    def stop(self) -> None:
        self._stop.set()
        if self.analysis is not None:
            self.analysis.stop()
        if self.out is not None:
            self.out.stop()
        if self.loop is not None:
            self.loop.stop()
        if self.osc is not None:
            self.osc.stop()
        if self.scenes is not None and self.midi_out is not None:
            self.scenes.leave_programmer_mode()
        for mi in self.midi_in:
            mi.close()
        if self.midi_out is not None:
            self.midi_out.close()
        gc.unfreeze()
