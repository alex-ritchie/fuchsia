"""Audio output. Two backends, one contract.

The contract (DESIGN §3.2): the callback pulls `nframes` from the ring buffer
and does nothing else. No allocation, no locks, no logging, no exceptions. Any
shortfall is faded rather than clicked. Everything clever happens upstream.

`SoundDeviceOut` is the bring-up and fallback path.
`JackOut` is what makes Fuchsia a citizen of the rig.
"""

from __future__ import annotations

import numpy as np

from ..engine.fade import FadeTable
from ..engine.ring import RingBuffer


class _OutputBase:
    def __init__(self, ring: RingBuffer, channels: int = 2,
                 fade_frames: int = 256) -> None:
        self.ring = ring
        self.channels = channels
        self._fade = FadeTable(fade_frames)
        # Counters instead of logs -- the callback must never format a string.
        self.xruns = 0
        self.underruns = 0
        self.callbacks = 0
        self._starved = False        # in a faded-out state, waiting to refill
        self.prebuffer_frames = 0    # set by the engine; 0 disables gating
        # Optional tap for verification: a preallocated array the callback
        # memcpies into. Preallocated precisely so recording does not change
        # the real-time behaviour it is meant to be observing.
        self._rec = None
        self._rec_w = 0

    def record(self, seconds: float, samplerate: int = 48000) -> None:
        """Capture the next `seconds` of output for offline inspection."""
        self._rec = np.zeros((int(seconds * samplerate), self.channels),
                             dtype=np.float32)
        self._rec_w = 0

    def recorded(self) -> np.ndarray:
        if self._rec is None:
            return np.zeros((0, self.channels), dtype=np.float32)
        return self._rec[:self._rec_w]

    def _tap(self, out: np.ndarray) -> None:
        if self._rec is None:
            return
        n = min(len(out), len(self._rec) - self._rec_w)
        if n > 0:
            self._rec[self._rec_w:self._rec_w + n] = out[:n]
            self._rec_w += n

    def _fill(self, out: np.ndarray) -> None:
        """The entire real-time path. Called from the audio thread."""
        self.callbacks += 1

        # Gate on prebuffer: after a starve, stay silent until we have a
        # cushion again, then fade back in. Prevents stutter-on-the-edge.
        if self._starved:
            if self.ring.available < self.prebuffer_frames:
                out[:] = 0.0
                self._tap(out)
                return
            self._starved = False
            got = self.ring.read_into(out)
            if got:
                self._fade.fade_in(out)
            if got < len(out):
                self._fade.fade_out(out, got)
                self._starved = True
                self.underruns += 1
            self._tap(out)
            return

        got = self.ring.read_into(out)
        if got == len(out):
            self._tap(out)
            return
        # Shortfall: ramp what we have down to silence rather than cutting.
        self.underruns += 1
        self._starved = True
        self._fade.fade_out(out, got)
        self._tap(out)


class SoundDeviceOut(_OutputBase):
    """PortAudio/PipeWire output. Used for bring-up and as the JACK fallback."""

    def __init__(self, ring, samplerate=48000, blocksize=256, channels=2,
                 device=None, fade_frames=256, in_device=None):
        super().__init__(ring, channels, fade_frames)
        self.samplerate = samplerate
        self.blocksize = blocksize
        self.device = device
        self.in_device = in_device
        self.capture = None          # set by the daemon when analysis is on
        self._stream = None

    def start(self) -> None:
        """Duplex when a capture sink is attached, output-only otherwise.

        A plain OutputStream has no input, which silently disables audio
        conditioning -- the daemon would run happily and simply never hear the
        guitar. If `capture` is set we open a full-duplex Stream instead so the
        interface's inputs reach the analysis path.
        """
        import sounddevice as sd

        if self.capture is None:
            def cb(outdata, frames, time_info, status):
                if status:
                    self.xruns += 1
                self._fill(outdata)

            self._stream = sd.OutputStream(
                samplerate=self.samplerate, blocksize=self.blocksize,
                channels=self.channels, dtype="float32", callback=cb,
                device=self.device, latency="low",
            )
        else:
            def duplex_cb(indata, outdata, frames, time_info, status):
                if status:
                    self.xruns += 1
                self._fill(outdata)
                self.capture.push(indata)      # preallocated ring, memcpy only

            device = self.device
            if self.in_device is not None:
                device = (self.in_device, self.device)
            self._stream = sd.Stream(
                samplerate=self.samplerate, blocksize=self.blocksize,
                channels=self.channels, dtype="float32", callback=duplex_cb,
                device=device, latency="low",
            )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop(); self._stream.close()
            self._stream = None


class JackOut(_OutputBase):
    """Native JACK client -- Fuchsia appears in the graph like hardware.

    JACK hands us non-interleaved per-port buffers, so we keep one scratch
    array (preallocated) and copy out of it per channel.
    """

    def __init__(self, ring, name="fuchsia", channels=2, fade_frames=256,
                 with_input=True):
        super().__init__(ring, channels, fade_frames)
        self.name = name
        self.with_input = with_input
        self.client = None
        self.in_ports = []
        self.out_ports = []
        self._scratch = None
        self.samplerate = None
        self.blocksize = None
        self.capture = None          # optional analysis.capture sink

    def start(self) -> None:
        import jack

        try:
            self.client = jack.Client(self.name, no_start_server=True)
        except jack.JackOpenError as exc:
            # This is the first thing a musician hits on a fresh box, and
            # JACK's own message ("server_failed") says nothing actionable.
            raise RuntimeError(
                "Could not connect to a JACK server.\n"
                "  * PipeWire users: install the JACK shim and run under it --\n"
                "      sudo apt install pipewire-jack && pw-jack python -m fuchsia\n"
                "  * Or start JACK2 directly at 48 kHz:\n"
                "      jackd -d alsa -r 48000 -p 256\n"
                "  * Or use a non-JACK output for now:\n"
                "      python -m fuchsia --backend pipe\n"
                f"(underlying error: {exc})"
            ) from exc
        for i in range(self.channels):
            self.out_ports.append(
                self.client.outports.register(f"out_{'LR'[i] if i < 2 else i}"))
        if self.with_input:
            for i in range(self.channels):
                self.in_ports.append(
                    self.client.inports.register(f"in_{'LR'[i] if i < 2 else i}"))

        self.samplerate = self.client.samplerate
        self.blocksize = self.client.blocksize
        if self.samplerate != 48000:
            raise RuntimeError(
                f"JACK graph is at {self.samplerate} Hz; Fuchsia needs 48000 "
                "(the codec emits 48 kHz and we refuse to resample in the "
                "audio path). Restart the server at 48 kHz."
            )
        # Oversized once, up front: JACK can hand us a smaller nframes than the
        # nominal blocksize, and allocating inside the callback to cope with
        # that is exactly the kind of thing that turns into an xrun later.
        self._scratch = np.zeros((max(self.blocksize, 8192), self.channels),
                                 dtype=np.float32)

        @self.client.set_process_callback
        def process(nframes):
            if nframes > len(self._scratch):
                # Never allocate here; emit silence and record the fact.
                for port in self.out_ports:
                    port.get_array()[:] = 0.0
                self.xruns += 1
                return
            buf = self._scratch[:nframes]
            self._fill(buf)
            for ch, port in enumerate(self.out_ports):
                port.get_array()[:] = buf[:, ch]
            if self.capture is not None and self.in_ports:
                self.capture.push_jack(self.in_ports)

        @self.client.set_xrun_callback
        def xrun(delay):
            self.xruns += 1

        self.client.activate()

    def connect_playback(self) -> None:
        """Best-effort auto-connect to the system playback ports."""
        try:
            import jack
            targets = self.client.get_ports(is_physical=True, is_input=True,
                                            is_audio=True)
            for port, target in zip(self.out_ports, targets):
                self.client.connect(port, target)
        except Exception:
            pass       # a rig may want manual patching; never fatal

    def connect_capture(self) -> None:
        """Best-effort auto-connect from the physical capture ports.

        Without this the input ports exist but carry nothing, and audio
        conditioning silently never fires -- the same failure mode as an
        output-only sounddevice stream.
        """
        if not self.in_ports:
            return
        try:
            sources = self.client.get_ports(is_physical=True, is_output=True,
                                            is_audio=True)
            for source, port in zip(sources, self.in_ports):
                self.client.connect(source, port)
        except Exception:
            pass       # manual patching is a legitimate choice; never fatal

    def stop(self) -> None:
        if self.client is not None:
            try:
                self.client.deactivate()
            finally:
                self.client.close()
                self.client = None


class PipeOut(_OutputBase):
    """Output through a PipeWire/ALSA CLI player over a pipe.

    Why this exists: PortAudio is not installed on every box (and installing it
    needs root), but `pw-cat`/`aplay` ship with the desktop. The player drains
    at exactly the sample rate, so the pipe's backpressure *is* an accurate
    real-time clock -- which makes this usable for the soak test as well as for
    hearing the thing.

    Caveat, stated plainly: this is not a callback-driven low-latency path.
    Buffering is the player's, latency is higher than JACK, and it cannot
    report xruns. `JackOut` remains the real rig path.
    """

    def __init__(self, ring, samplerate=48000, blocksize=1024, channels=2,
                 fade_frames=256, player=None):
        super().__init__(ring, channels, fade_frames)
        self.samplerate = samplerate
        self.blocksize = blocksize
        self.player = player
        self._proc = None
        self._thread = None
        self._stop = None
        self._scratch = None

    def _command(self) -> list[str]:
        import shutil
        if self.player:
            return self.player
        if shutil.which("pw-cat"):
            return ["pw-cat", "-p", "--format", "f32", "--rate",
                    str(self.samplerate), "--channels", str(self.channels),
                    "--latency", f"{self.blocksize}", "-"]
        if shutil.which("aplay"):
            return ["aplay", "-q", "-f", "FLOAT_LE", "-r", str(self.samplerate),
                    "-c", str(self.channels), "-t", "raw", "-"]
        raise RuntimeError("no pw-cat or aplay found for PipeOut")

    def start(self) -> None:
        import subprocess, threading

        self._proc = subprocess.Popen(
            self._command(), stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self._scratch = np.zeros((self.blocksize, self.channels), dtype=np.float32)
        self._stop = threading.Event()

        def pump():
            while not self._stop.is_set():
                self._fill(self._scratch)
                try:
                    self._proc.stdin.write(self._scratch.tobytes())
                except (BrokenPipeError, ValueError):
                    return

        self._thread = threading.Thread(target=pump, name="fuchsia-pipeout",
                                        daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._stop is not None:
            self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
        if self._proc is not None:
            try:
                self._proc.stdin.close()
            except Exception:
                pass
            try:
                self._proc.wait(timeout=3)
            except Exception:
                self._proc.kill()
            self._proc = None


class ClockedNullOut(_OutputBase):
    """Consumer that pulls at exact wall-clock rate and discards the audio.

    Exercises the identical `_fill()` path -- ring reads, underrun detection,
    fades, prebuffer gating -- with precise timing and no audio device at all.
    This is what makes the soak test meaningful on a machine with no interface.
    """

    def __init__(self, ring, samplerate=48000, blocksize=256, channels=2,
                 fade_frames=256):
        super().__init__(ring, channels, fade_frames)
        self.samplerate = samplerate
        self.blocksize = blocksize
        self._thread = None
        self._stop = None
        self._scratch = None
        self.late_blocks = 0          # blocks we failed to deliver on time

    def start(self) -> None:
        import threading, time as _t

        self._scratch = np.zeros((self.blocksize, self.channels), dtype=np.float32)
        self._stop = threading.Event()
        period = self.blocksize / self.samplerate

        def pump():
            next_t = _t.perf_counter()
            while not self._stop.is_set():
                now = _t.perf_counter()
                if now < next_t:
                    _t.sleep(next_t - now)
                elif now - next_t > period:
                    self.late_blocks += 1     # our own scheduling slipped
                self._fill(self._scratch)
                next_t += period

        self._thread = threading.Thread(target=pump, name="fuchsia-nullout",
                                        daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._stop is not None:
            self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
