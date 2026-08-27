"""Model backend: everything that knows about MagentaRT2 lives behind here.

Two step modes, selected by config (DESIGN §6.3):

  * "generate" -- the plain `model.generate(frames=N, state=...)` call. Simple,
    correct, works everywhere. Used for benchmarking baselines and as a
    fallback.
  * "cudagraph" -- `make_cudagraph_streamer()`, which captures one whole frame
    (temporal + 12-codebook depth + in-graph sampler) as a single CUDA graph
    replay over static KV buffers. Upstream reports ~4-5x. This is the mode
    that makes the *base* model viable in real time, so it is the default.

The CUDA-graph path fixes `top_k` at capture time (DESIGN §6.2b); the control
plane must therefore treat top_k as a scene-level setting, never a live fader.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FRAME_SECONDS = 0.04          # config: frame_samples 1920 @ 48000 Hz
SAMPLE_RATE = 48000


@dataclass
class BackendConfig:
    model_id: str = "magenta-community/magenta-realtime-2"   # base: the target
    dtype: str = "bfloat16"
    device: str = "cuda"
    step_mode: str = "cudagraph"        # cudagraph | generate
    compile_steps: bool = False         # torch.compile the per-frame step
    aoti_dir: str | None = None         # load/export AOTI graphs here
    seed: int = 0
    top_k: int = 40                     # fixed at capture time in cudagraph mode
    # The port defaults to the `magenta-torch/...` org, which 307-redirects to
    # `magenta-community/...`. The redirect cannot be followed offline, and the
    # cache is keyed by the resolved name -- so pin the resolved one explicitly.
    musiccoca_repo: str = "magenta-community/magenta-rt-musiccoca-torch"
    warm_audio_encoder: bool = True


class MagentaBackend:
    """Owns the model, the streaming state, and the decode state."""

    def __init__(self, cfg: BackendConfig) -> None:
        self.cfg = cfg
        self.model = None
        self._streamer = None           # CudaGraphStreamer, cudagraph mode
        self._decode_state = None       # stateful streaming codec decode
        self._gen_state = None          # opaque state dict, generate mode
        self._style_cache: dict[str, object] = {}
        self.load_seconds = 0.0
        self.audio_encoder_error: str | None = None

    # -- lifecycle --------------------------------------------------------

    def load(self, watchdog_s: float = 120.0) -> None:
        """Load the model, with a hard deadline.

        transformers' weight loading deadlocks intermittently on this stack
        (every thread parked in futex_do_wait, 0% CPU, no timeout of its own).
        It is upstream, not ours, and a fresh process succeeds -- so we bound
        it and abort loudly rather than hang. A daemon that hangs before a set
        is worse than one that exits telling you to run it again.
        """
        import faulthandler
        import torch
        from transformers import AutoModel

        if watchdog_s:
            # Separate thread: dumps every stack, then kills the process, so a
            # retry wrapper sees the failure at once and the cause is on record.
            faulthandler.dump_traceback_later(watchdog_s, exit=True)

        t0 = time.perf_counter()
        dtype = getattr(torch, self.cfg.dtype)
        self.model = (
            AutoModel.from_pretrained(
                self.cfg.model_id, trust_remote_code=True, dtype=dtype
            )
            .to(self.cfg.device)
            .eval()
        )
        self.model.load_processor(repo_id=self.cfg.musiccoca_repo)
        if self.cfg.warm_audio_encoder:
            # The audio encoder (music_encoder.pt + mel_params.npz) is fetched
            # lazily on first *audio* embed. Doing that mid-performance means a
            # download or a stall on the first footswitch hit, so force it now.
            try:
                import numpy as _np
                self.model.processor.embed(
                    (_np.zeros(16000, dtype=_np.float32), 16000))
            except Exception as exc:      # noqa: BLE001
                self.audio_encoder_error = f"{type(exc).__name__}: {exc}"

        if self.cfg.aoti_dir and Path(self.cfg.aoti_dir).exists():
            self.model.load_aoti(self.cfg.aoti_dir)
        elif self.cfg.compile_steps:
            self.model.compile_steps()

        if watchdog_s:
            faulthandler.cancel_dump_traceback_later()
        self.load_seconds = time.perf_counter() - t0

    def export_aoti(self, out_dir: str) -> None:
        """AOTI graphs are GPU-arch specific; the published ones are sm_120
        Blackwell and will not load on sm_86. We export our own."""
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        self.model.export_aoti(out_dir)

    @property
    def param_count(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    # -- style ------------------------------------------------------------

    def embed(self, text_or_audio):
        """Text or audio -> [768] MusicCoCa embedding.

        Blending happens in *embedding* space (DESIGN §4.4), so this is the
        primitive the crossfader and the audio-conditioning blend both use.
        Text embeddings are cached: encoding is pure and scene prompts repeat
        constantly.
        """
        with self._no_grad():
            if isinstance(text_or_audio, str):
                hit = self._style_cache.get(text_or_audio)
                if hit is None:
                    hit = self.model.processor.embed(text_or_audio)
                    self._style_cache[text_or_audio] = hit
                return hit
            return self.model.processor.embed(text_or_audio)

    def tokenize(self, embedding, pca_coeffs=None) -> list[int]:
        """[768] embedding -> the 12 RVQ style tokens the model conditions on."""
        with self._no_grad():
            return self.model.processor.tokenize(embedding, pca_coeffs).tolist()

    def encode_style(self, text: str) -> list[int]:
        """Convenience: text -> 12 style tokens."""
        return self.tokenize(self.embed(text))

    def encode_audio_style(self, pcm: np.ndarray, sr: int = SAMPLE_RATE):
        """Audio -> [768] embedding.

        MusicCoCa expects **16 kHz** audio, not the 48 kHz the codec emits, so
        the caller must resample. We pass (samples, sr) and let the processor
        handle it, but analysis.capture downsamples first to keep the encode
        cheap on the analysis thread.
        """
        return self.model.processor.embed((pcm, sr))

    def blend(self, prompts: list, weights: list[float] | None = None) -> list[int]:
        """Weighted-mean blend of several text/audio prompts -> 12 style tokens.

        This is the port's own `processor.layer()`: mean in 768-d embedding
        space, then quantise. Exactly the blend formula in DESIGN §4.4, so we
        use theirs rather than reimplementing it.
        """
        return self.model.processor.layer(prompts, weights)

    # -- streaming --------------------------------------------------------

    def _no_grad(self):
        import torch
        return torch.no_grad()

    def start_stream(self, style, notes=None, drums=None, temperature=1.3) -> None:
        """Begin (or restart) a stream. In cudagraph mode this performs the
        one-time graph capture, which is the expensive part of startup."""
        self.reset()
        if self.cfg.step_mode == "cudagraph":
          with self._no_grad():
            self._streamer = self.model.make_cudagraph_streamer(
                style=style, notes=notes, drums=drums,
                temperature=temperature, top_k=self.cfg.top_k,
                seed=self.cfg.seed,
            )
            self._decode_state = self.model.init_decode_state()

    def set_style(self, style, notes=None, drums=None) -> None:
        """Live style/note steering. No graph re-capture."""
        if self.cfg.step_mode != "cudagraph" or self._streamer is None:
            return
        with self._no_grad():
            source = self._encode_source(style, notes, drums)
            self._streamer.set_source(source)

    def set_temperature(self, t: float) -> None:
        if self.cfg.step_mode == "cudagraph" and self._streamer is not None:
            self._streamer.set_temperature(float(t))

    def _encode_source(self, style, notes, drums):
        m = self.model
        cond = m._resolve_conditioning(style, notes, drums, None, None, None)
        return m.depthformer.encode(cond).to(m._dt)

    def generate(self, frames: int, style=None, notes=None,
                 drums=None, temperature=None, flush: bool = False) -> np.ndarray:
        """Produce `frames` * 40 ms of float32 [n, 2] audio at 48 kHz.

        The no_grad is load-bearing on the cudagraph path: `model.generate()`
        carries its own `@torch.no_grad`, but stepping the CudaGraphStreamer
        and calling `decode_stream` directly does not, so the decoded tensor
        arrives requiring grad and `.numpy()` refuses it. It also keeps the
        autograd graph from being built for audio we will never backprop.
        """
        import torch

        with torch.no_grad():
            return self._generate_inner(frames, style, notes, drums,
                                        temperature, flush)

    def _generate_inner(self, frames, style, notes, drums, temperature, flush):
        import torch

        if self.cfg.step_mode == "cudagraph":
            if self._streamer is None:
                self.start_stream(style, notes, drums,
                                  temperature if temperature else 1.3)
            if temperature is not None:
                self.set_temperature(temperature)
            toks = [self._streamer.step() for _ in range(frames)]
            audio = self.model.decode_stream(
                torch.cat(toks, dim=1), self._decode_state
            )
            wav = audio[0].detach().float().cpu().numpy()
            return np.ascontiguousarray(wav, dtype=np.float32)

        # plain generate path -- state threaded across calls
        out, self._gen_state = self.model.generate(
            style=style, notes=notes, drums=drums, frames=frames,
            temperature=temperature, top_k=self.cfg.top_k,
            state=self._gen_state, seed=self.cfg.seed, flush=flush,
        )
        return np.ascontiguousarray(out, dtype=np.float32)

    def soft_reset(self, style, notes=None, drums=None) -> bool:
        """Panic without losing the CUDA graph.

        A full reset re-captures the graph, which measured ~2.9 s of silence --
        far too long to hit mid-set. `set_source(..., flush=True)` overwrites
        every cross-KV slot for an immediate conditioning change, and a fresh
        decode state clears the codec, so the only cost left is refilling the
        prebuffer. Falls back to a hard reset if there is no live streamer.
        """
        if self.cfg.step_mode != "cudagraph" or self._streamer is None:
            return False
        with self._no_grad():
            source = self._encode_source(style, notes, drums)
            self._streamer.set_source(source, flush=True)
            self._decode_state = self.model.init_decode_state()
        return True

    def reset(self) -> None:
        """Hard reset: drop the streamer and all streaming state (re-captures
        the graph on next start_stream -- expensive, ~3 s). Model stays loaded."""
        if self._streamer is not None:
            try:
                self._streamer.close()
            except Exception:
                pass
            self._streamer = None
        self._gen_state = None
        self._decode_state = None
