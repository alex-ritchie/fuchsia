"""OSC control bus.

Deliberately thin: it maps addresses onto ControlBus mutations and nothing
else. Keeping the engine behind OSC is what lets any surface drive it later --
terminal, web console, a Pi knob box, a DAW, a phone -- without the engine
knowing they exist (DESIGN §9.1).
"""

from __future__ import annotations

import threading


class OscControl:
    def __init__(self, bus, style_engine=None, scenes=None, engine=None,
                 port: int = 9000, host: str = "127.0.0.1"):
        self.bus = bus
        self.style = style_engine
        self.scenes = scenes
        self.engine = engine
        self.port = port
        self.host = host
        self._server = None
        self._thread: threading.Thread | None = None
        self.last_metrics: dict = {}

    def build_dispatcher(self):
        from pythonosc.dispatcher import Dispatcher
        d = Dispatcher()
        d.map("/style", self._style)
        d.map("/scene", self._scene)
        d.map("/temperature", lambda a, v: self.bus.set_param("temperature", float(v)))
        d.map("/style_strength", lambda a, v: self.bus.set_param("style_strength", float(v)))
        d.map("/drums", lambda a, v: self.bus.update(drums=bool(float(v))))
        d.map("/audio/blend", self._audio_blend)
        d.map("/audio/enable", self._audio_enable)
        d.map("/notes/panic", lambda a, *x: self.bus.all_notes_off())
        d.map("/panic", lambda a, *x: self.bus.panic())
        d.map("/prebuffer", self._prebuffer)
        d.map("/metrics", self._metrics)
        d.set_default_handler(lambda a, *x: None)
        return d

    # -- handlers ---------------------------------------------------------

    def _style(self, addr, text, *rest):
        if self.style is not None:
            self.style.set_target(str(text))
        self.bus.update(style=str(text))

    def _scene(self, addr, index, *rest):
        if self.scenes is not None:
            self.scenes.press(int(index))
        self.bus.update(scene=int(index))

    def _audio_blend(self, addr, v, *rest):
        if self.style is not None:
            self.style.audio_blend = max(0.0, min(1.0, float(v)))

    def _audio_enable(self, addr, v, *rest):
        if self.engine is not None and getattr(self.engine, "analysis", None):
            self.engine.analysis.enabled = bool(float(v))

    def _prebuffer(self, addr, chunks, *rest):
        if self.engine is not None:
            self.engine.set_prebuffer_chunks(int(chunks))

    def _metrics(self, addr, *args):
        if self.engine is not None:
            self.last_metrics = self.engine.metrics()

    # -- lifecycle --------------------------------------------------------

    def start(self) -> None:
        from pythonosc.osc_server import ThreadingOSCUDPServer
        self._server = ThreadingOSCUDPServer(
            (self.host, self.port), self.build_dispatcher())
        self._thread = threading.Thread(target=self._server.serve_forever,
                                        name="fuchsia-osc", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server = None
