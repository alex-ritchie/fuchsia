"""CC -> parameter mapping with clamping and smoothing.

A fader sweep must not produce a step discontinuity in sampling temperature,
so every continuous target is one-pole smoothed at the chunk rate. Targets are
declared in YAML, not code, so a different controller is a config change.

`top_k` is deliberately not mappable: it is fixed at CUDA-graph capture time
(DESIGN §6.2b) and a live change would force a re-capture mid-performance.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

UNMAPPABLE = {"top_k"}          # fixed at graph capture


@dataclass
class CCMapping:
    cc: int
    target: str
    lo: float = 0.0
    hi: float = 1.0
    curve: str = "linear"        # linear | toggle | exp
    smooth_ms: float = 150.0


class ParamSmoother:
    """One-pole smoother toward a target, evaluated on demand.

    Snaps to the target once inside `epsilon`. A pure one-pole approaches
    asymptotically and never arrives, so without the snap it would keep
    emitting minutely different values forever -- which downstream reads as
    "the parameter changed" on every chunk and defeats change detection.
    """

    EPSILON = 1e-4          # matches ControlBus.set_param's no-op threshold

    def __init__(self, value: float, tau_ms: float):
        self.value = value
        self.target = value
        self.tau = max(1.0, tau_ms) / 1000.0
        self._t = time.perf_counter()

    def set(self, target: float) -> None:
        self.tick()
        self.target = target

    def tick(self) -> float:
        now = time.perf_counter()
        dt = now - self._t
        self._t = now
        if self.tau <= 0 or abs(self.target - self.value) < self.EPSILON:
            self.value = self.target        # snap: settled, stop emitting churn
        else:
            a = 1.0 - math.exp(-dt / self.tau)
            self.value += (self.target - self.value) * a
        return self.value


class ParamMap:
    def __init__(self, mappings: list[CCMapping], bus, style_engine=None):
        self.bus = bus
        # audio_blend lives on the StyleEngine, not in the sampling params, so
        # the map needs a direct reference rather than routing it through the bus.
        self.style_engine = style_engine
        self.by_cc = {m.cc: m for m in mappings if m.target not in UNMAPPABLE}
        self.rejected = [m.target for m in mappings if m.target in UNMAPPABLE]
        self.smoothers: dict[str, ParamSmoother] = {}
        snap = bus.snapshot()
        for m in self.by_cc.values():
            init = getattr(snap.params, m.target, m.lo)
            if isinstance(init, bool):
                init = float(init)
            self.smoothers[m.target] = ParamSmoother(float(init), m.smooth_ms)

    @staticmethod
    def scale(value: int, m: CCMapping) -> float:
        x = max(0, min(127, value)) / 127.0
        if m.curve == "toggle":
            return 1.0 if x >= 0.5 else 0.0
        if m.curve == "exp":
            x = x * x
        return m.lo + x * (m.hi - m.lo)

    def handle_cc(self, cc: int, value: int) -> str | None:
        """Returns the target name if the CC was mapped."""
        m = self.by_cc.get(cc)
        if m is None:
            return None
        v = self.scale(value, m)
        if m.curve == "toggle":
            self._apply(m.target, v >= 0.5)
        else:
            self.smoothers[m.target].set(v)
        return m.target

    def tick(self) -> None:
        """Called once per chunk: push smoothed values into the control bus."""
        for target, sm in self.smoothers.items():
            self._apply(target, sm.tick())

    def _apply(self, target: str, value) -> None:
        if target == "drums":
            self.bus.update(drums=bool(value))
        elif target == "audio_blend":
            if self.style_engine is not None:
                self.style_engine.audio_blend = max(0.0, min(1.0, float(value)))
        else:
            self.bus.set_param(target, value)


def load_mappings(cfg: dict) -> list[CCMapping]:
    out = []
    for cc, spec in (cfg.get("cc_map") or {}).items():
        rng = spec.get("range", [0.0, 1.0])
        out.append(CCMapping(
            cc=int(cc), target=spec["target"], lo=float(rng[0]), hi=float(rng[1]),
            curve=spec.get("curve", "linear"),
            smooth_ms=float(spec.get("smooth_ms", 150.0)),
        ))
    return out
