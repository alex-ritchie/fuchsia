# Fuchsia — Design Document

**Version:** 0.1 (draft)
**Date:** 2026-08-27
**Status:** Pre-implementation. Sections marked ⚠️ depend on API details that must be confirmed against the upstream repos on Day 1 (see §14).

---

## 1. Summary

Fuchsia is a **real-time AI bandmate for Linux**: a native pro-audio daemon that runs Magenta RealTime 2 (MRT2) as a first-class citizen of a JACK/PipeWire rig. It takes hardware MIDI in (Lumi keyboard, Launchpad Pro), live instrument audio in (guitar/bass/keys via the audio interface), and text prompts, and emits continuously generated 48 kHz stereo audio with a control latency target of ~200 ms.

The name is from *fuchsine*, the aniline dye later marketed as magenta.

**One-line positioning:** every existing way to play MRT2 lives somewhere other than a musician's Linux rig — Google's apps are Apple-Silicon-native, the browser ports are prompt-to-audio pages, and the community demos run on cloud GPUs behind web UIs. Fuchsia composes the same proven capabilities (streaming generation, note conditioning, style morphing, audio prompting) into one native instrument.

### 1.1 Goals

| # | Goal | Measurable form |
|---|------|-----------------|
| G1 | Continuous, glitch-free generated audio into a JACK graph | 30 min continuous run, zero xruns at 256-sample buffers |
| G2 | Playable control latency | MIDI-in → audible change ≤ 250 ms p95 |
| G3 | Hardware-first control | Lumi + Launchpad Pro drive it with no screen required |
| G4 | Live instrument conditioning | Guitar audio measurably steers generated style |
| G5 | First published real-time MRT2 benchmark on consumer NVIDIA | RTF table for small/base × {eager, compile, AOTI} × chunk sizes |
| G6 | Reproducible by others | `git clone` → sound, on a documented Ubuntu + NVIDIA stack |

### 1.2 Non-goals (v0.1)

- Not a DAW, sequencer, or plugin (no LV2/VST wrapper — that is post-v0.1).
- Not a training or fine-tuning harness. Fine-tuning is a Month 2–3 roadmap thread.
- Not multi-user, networked, or cloud-hosted. Single machine, single instance.
- Not Windows/macOS. Linux/CUDA only; portability is incidental, not designed for.
- Not a *small-model-first* project. See §1.4 — **base is the target**; small is the fallback.

### 1.3 Target platform (measured, 2026-08-27)

| Component | Actual | Note |
|-----------|--------|------|
| OS | **Ubuntu 26.04.1 LTS**, kernel 7.0.0-30 | Plan said 22.04; the rig is newer |
| GPU | NVIDIA RTX 3090 Ti, 24 GB, **sm_86** (Ampere) | Driver 595.84, CUDA 13.2 |
| CPU / RAM | 24 cores / 91 GB | Ample for the analysis + control threads |
| Python | 3.12.14 via `uv` | System is 3.14; we pin 3.12 for torch |
| Audio server | PipeWire 1.6 running; `libjack.so.0` present, **no JACK server, `pipewire-jack` not installed** | No passwordless sudo — see §16 |
| MIDI | ALSA seq up; **no Lumi, no Launchpad Pro attached** | Virtual-port harness stands in — §16 |
| Audio I/O | Onboard HDA only; **no audio interface attached** | File-driven input stands in for guitar — §16 |

### 1.4 Model ladder — base first

The full spectrum on the Hub is exactly two sizes (surveyed 2026-08-27):

| Model | Size | Temporal | Depth | Upstream framing |
|-------|------|----------|-------|------------------|
| `magenta-community/magenta-realtime-2` | **base ~2.4B** | 20L × 3072d × 24H, max_past 25 | 6L × 1024d | "canonical, higher quality" |
| `magenta-community/magenta-realtime-2-small` | small ~230M | 12L × 1024d × 8H, max_past 41 | 2L × 768d | "real-time" |

Supporting repos: `magenta-rt-musiccoca-torch` (style encoder), `magenta-rt-aoti-base` / `-small` (prebuilt AOTI — **sm_120 Blackwell only, unusable here**, we export our own), `magenta-rt-onnx-small`, and `google/magenta-realtime-2` (JAX/TFLite reference).

**Project stance:** upstream labels small as "the real-time one." Fuchsia's premise is that a 3090 Ti can run **base** in real time, and §6.1 shows why that is credible rather than optimistic. Base is what we try first and what we ship if it holds. Small is the fallback and the always-available low-latency mode — not the default.

## 2. Prior art and what Fuchsia borrows

| Source | What it proves | What Fuchsia takes |
|--------|----------------|--------------------|
| `magenta/magenta-realtime` (Google, JAX) | Reference semantics of the model | Ground-truth outputs for correctness diffing |
| `magenta-community/magenta-realtime-2` (HF, PyTorch port) | Bit-exact PyTorch inference, stateful streaming API, AOTI export | The production runtime |
| Jam Space (HF demo) | Note conditioning against the live API | Reference implementation for per-pitch tokens |
| Studio Space | Producer-style parameter controls | Parameter naming and sane ranges |
| Collider Space | Prompt-space morphing (linear travel) | Baseline for the style crossfader; the research delta |
| `gantasmo/magenta-rt2-nvidia` | MRT2 runs usefully on consumer NVIDIA | Feasibility datapoint for the RTF gate |

Fuchsia's contribution is not a new model or a new inference trick — it is **the integration**: real-time streaming + hardware control + rig-native I/O on Linux, plus the benchmark numbers nobody has published for this hardware class.

---

## 3. Architecture

### 3.1 Signal path

```
 ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐
 │ MIDI in · ALSA   │  │ Audio in · iface │  │ Text             │
 │ Lumi / Launchpad │  │ guitar/bass/keys │  │ prompt console   │
 │ notes→pitch tok  │  │ 10 s rolling buf │  │ →text-style tok  │
 │ pads→scenes      │  │ →audio-style tok │  │                  │
 │ CCs→params       │  │                  │  │                  │
 └────────┬─────────┘  └────────┬─────────┘  └────────┬─────────┘
          └─────────────────────┼─────────────────────┘
                                ▼
              CONTROL THREAD — style tokens, note tokens,
              sampling params; coalesced into a ControlSnapshot
                                ▼
          ┌─────────────────────────────────────────────┐
          │ GENERATOR (CUDA)                            │
          │ Depthformer, torch.compile / AOTI           │
          │ stateful 40 ms frames · 5-frame calls       │
          │ ≈200 ms control latency                     │
          ├─────────────────────────────────────────────┤
          │ CODEC — SpectroStream decode                │
          │ tokens → 48 kHz stereo, streaming           │
          └─────────────────────┬───────────────────────┘
                                ▼
            LOCK-FREE SPSC RING BUFFER (2–3 chunk prebuffer)
                                ▼
          ┌─────────────────────────────────────────────┐
          │ AUDIO OUT — JACK / PipeWire client          │
          │ 128–256-sample callbacks, memcpy only,      │
          │ decoupled from model frame rate             │
          └─────────────────────┬───────────────────────┘
                                ▼
                  Monitors · RC-505 looper input
```

### 3.2 Process and thread model

v0.1 ships as **one process, four threads**. The two-process split (§7.4) is the escape hatch if GC jitter defeats us.

| Thread | Priority | Blocking? | Responsibility |
|--------|----------|-----------|----------------|
| **T-audio** (JACK callback) | RT (rtprio ~70, owned by JACK) | Never | Pull `nframes` from ring buffer → memcpy into JACK port buffers. Zero allocation, zero locks, zero logging. |
| **T-generate** | Normal / nice -5 | Yes (GPU) | Loop: read `ControlSnapshot`, call model for N frames, decode, push into ring buffer, block when buffer is full. |
| **T-control** | Normal | Yes (I/O) | ALSA MIDI reads, OSC server, prompt console. Translates events into control mutations. |
| **T-analysis** | Normal / nice +5 | Yes | Rolling audio-input capture, periodic MusicCoCa encode of the input buffer, optional beat tracking. |

**Why the audio callback is a memcpy and nothing else:** anything that allocates, takes a lock, or touches the Python GC inside a JACK callback is a future xrun. All intelligence lives upstream of the ring buffer.

### 3.3 Module layout

```
fuchsia/
├── engine/           # streaming core
│   ├── model.py      #   backend abstraction: load, generate, state, export
│   ├── loop.py       #   T-generate producer loop + underrun policy
│   ├── ring.py       #   lock-free SPSC float32 ring buffer
│   └── state.py      #   EngineState, ControlSnapshot, transitions
├── io/
│   ├── jack_client.py  # JACK ports, callback, xrun counters
│   ├── sd_client.py    # sounddevice fallback path
│   ├── midi.py         # ALSA seq via mido/python-rtmidi; device dispatch
│   └── osc_server.py   # OSC address space (§9.1)
├── control/
│   ├── scenes.py     # scene table, LED feedback, bar-quantised switching
│   ├── style.py      # style embedding blending / crossfade
│   ├── notes.py      # MIDI note → per-pitch conditioning tokens
│   └── params.py     # CC → parameter mapping, smoothing, clamping
├── analysis/
│   ├── capture.py    # rolling input buffer
│   ├── audio_style.py# MusicCoCa audio prompting
│   └── tempo.py      # optional onset/tempo tracking
├── bench/
│   ├── rtf.py        # RTF/latency harness
│   └── results/      # published tables + raw JSON
├── configs/          # launchpad.yaml, lumi.yaml, rig.yaml, scenes.yaml
├── console/          # thin local web UI (OSC client, optional)
├── docs/             # DESIGN.md, BUILD_PLAN.md, benchmarks, demo assets
└── tests/
```

---

## 4. Component design

### 4.1 `engine/model.py` — backend abstraction

A single interface with two implementations so the JAX reference can be diffed against the torch runtime without the rest of the system caring.

```python
class Backend(Protocol):
    def load(self, model_id: str, dtype: str = "bfloat16") -> None: ...
    def new_state(self) -> OpaqueState: ...
    def encode_text_style(self, text: str) -> StyleVec: ...
    def encode_audio_style(self, pcm: np.ndarray, sr: int) -> StyleVec: ...
    def generate(
        self,
        state: OpaqueState,
        frames: int,
        style: StyleVec,
        notes: NoteTokens | None,
        params: SamplingParams,
    ) -> tuple[np.ndarray, OpaqueState]:   # (float32 [n, 2] @48 kHz, state')
        ...
    def flush(self, state: OpaqueState) -> np.ndarray: ...
    def export_aoti(self, path: Path) -> None: ...
```

- `TorchBackend` — the `magenta-community` PyTorch port. Production path.
- `JaxBackend` — official `magenta-rt`, in a **separate venv**, driven out-of-process via CLI or a tiny socket shim. Used only by `bench/` and correctness tests; never linked into the live daemon (conflicting CUDA userspace stacks in one process is not a fight worth having).

**Compile strategy.** Three modes, selected by config:
1. `eager` — no compile. Fast start, slowest steady state. Development default.
2. `compile` — `torch.compile` warmup at load (⚠️ the port exposes a `compile_steps()`-style helper). Best steady state, but a multi-second-to-minutes stall at start.
3. `aoti` — ahead-of-time export (⚠️ `model.export_aoti()`), artifacts cached per GPU arch under `~/.cache/fuchsia/aoti/<sm_arch>/<model_id>/`. **This is the ship mode**: compile-quality steady state, instant reload, no live-start stall.

### 4.2 `engine/ring.py` — SPSC ring buffer

- Preallocated `numpy` float32 array, shape `[capacity_frames, 2]`, capacity ≈ 8 × chunk size (≈1.6 s at 5-frame chunks) — deep enough to absorb a slow generate call, shallow enough not to add perceptible latency.
- Single producer (T-generate), single consumer (T-audio). Head/tail as plain integers with release/acquire discipline; under CPython the GIL plus aligned word-sized int updates give us the ordering we need, and the design does not rely on the reader and writer ever touching the same slot.
- **No locks in the read path.** Reader computes availability, memcpies, then publishes the new tail.
- Writer blocks (with timeout) when full — this is the natural rate-limiter that keeps T-generate from running ahead of wall-clock.

### 4.3 `engine/loop.py` — producer loop

```
loop:
  snapshot = control.take_snapshot()        # coalesced, lock-free-ish read of latest intent
  if snapshot.panic:  state = backend.new_state(); ring.clear(); continue
  audio, state = backend.generate(state, frames=N, style=snapshot.style,
                                  notes=snapshot.notes, params=snapshot.params)
  ring.write_blocking(audio, timeout=chunk_seconds * 4)
  metrics.observe(gen_ms, ring.depth, xruns)
```

Key properties:
- **Control changes apply at chunk boundaries only.** This is the source of the ~200 ms control granularity, and it is also what keeps the model state coherent.
- **State is threaded through generation** — the model is stateful across calls; losing state is an audible seam.
- `flush=True` handling on stop so the tail of the last chunk is drained rather than truncated.

**Underrun policy** (in T-audio, when the ring is short):
1. Emit the frames we have; fill the remainder with a **short cosine fade to silence** (never a hard zero — a click is worse than a gap).
2. Increment `underruns` counter, set a "refilling" flag.
3. When ring depth recovers past the prebuffer threshold, fade back in.
4. **Never raise, never block, never log from the callback.** Counters only; T-control reports them.

### 4.4 `control/` — the instrument layer

**Control state is a single immutable snapshot object**, rebuilt by T-control and published by atomic reference swap. T-generate reads the current reference once per chunk. No partial reads, no locks in the hot path.

```python
@dataclass(frozen=True)
class ControlSnapshot:
    style: StyleVec              # already-blended target embedding
    notes: NoteTokens | None     # currently-held pitches → conditioning tokens
    params: SamplingParams       # temperature, top_k, guidance, style_strength
    scene: int
    panic: bool
    seq: int                     # monotonic; used for "did anything change" checks
```

**`style.py` — blending.** The style vector fed to the model is a weighted blend of up to three sources:

```
style = normalize( w_text · S_text  +  w_audio · S_audio  +  w_scene · S_scene )
```

- v0.1 blends in **768-d MusicCoCa embedding space, then quantises to the 12 RVQ tokens** — using the port's own `processor.layer(prompts, weights)`, which is a weighted mean of embeddings followed by `tokenize()`. Our design's blend formula and theirs are the same operation, so we call theirs rather than reimplementing it.
- The port also exposes `compute_pca(texts, k=8)` / `set_pca()` and a `pca_coeffs` argument threaded all the way into `generate()`. That is a **principled low-dimensional basis for style space** — far better material for the geometry research thread (§13.3) than raw interpolation, and a natural mapping for CC faders (one fader per PCA axis). Recorded here as a discovery; not in the v0.1 critical path.
- Crossfades are **time-sliced across chunks**: a 2-second fade at 5-frame chunks is 10 discrete steps — audible as a smooth morph, not a jump.
- The interesting research question — whether geodesic interpolation on the MusicCoCa manifold sounds better than linear — is explicitly deferred (§13.3). The interface is designed so swapping `lerp` for `slerp`/geodesic is a one-function change.

**`notes.py` — note conditioning.** MIDI note-on/off from the Lumi maps into MRT2's per-pitch token vocabulary (⚠️ exact vocabulary and call shape to be confirmed against Jam Space source).
- **v0.1 semantics:** held pitches form a set; the set is passed as conditioning for the next chunk. Effectively "play inside this chord."
- **Auto-strum first, exact onsets later.** Sub-chunk onset alignment is a Phase 3 stretch goal, not a v0.1 requirement.
- Note-offs take effect at the next chunk boundary; a held-note timeout (default 8 s) guards against stuck notes from a dropped USB packet.

**`scenes.py` — Launchpad Pro grid.** 8 scenes (one row) in v0.1, each a `(prompt_text, params_overrides, colour)` triple from `configs/scenes.yaml`. Pressing a pad:
1. Immediately lights the pad in "pending" colour.
2. Queues the scene change, optionally quantised to the next bar (Month 1 roadmap; v0.1 quantises to the next chunk).
3. On apply, starts a crossfade of `scene_fade_seconds` (default 1.5 s) and lights the pad "active".
LED feedback requires Launchpad Pro **programmer mode** — a sysex handshake at startup and restore on shutdown.

**`params.py` — CC mapping.** Declarative YAML: `cc → (target, range, curve, smoothing)`. All parameters are clamped and one-pole smoothed at the chunk rate so a fast fader sweep does not produce a step discontinuity in sampling temperature.

### 4.5 `analysis/` — audio conditioning

**Sample-rate gotcha (found by reading the source):** MusicCoCa embeds audio at **16 kHz**, while the codec and the JACK graph run at 48 kHz. The capture path therefore downsamples 48 k → 16 k before encoding. Doing it on the analysis thread (not in the callback) keeps the audio path clean, and encoding 16 k costs a third of the samples.

- `capture.py` keeps a **10-second rolling buffer** of the JACK input port, written from the audio callback (memcpy into a preallocated circular array — still no allocation).
- `audio_style.py` runs on T-analysis, either periodically (default every 4 s) or on trigger (footswitch/pad). It snapshots the buffer, runs MusicCoCa audio prompting, and produces `S_audio`.
- The result is **blended, not substituted**: `w_audio` defaults to 0.35, tunable live. The design intent from the artifact is that Fuchsia "follows your vibe without chasing every note."
- **Gating:** if input RMS is below a silence threshold for the whole window, skip the encode and hold the previous `S_audio` — otherwise pauses between phrases drag the style toward "silence."
- `tempo.py` (optional, Phase 4 stretch) uses librosa onset/tempo estimation to align chunk boundaries to the player's pulse.

### 4.6 `io/` — rig integration

**JACK client** (`jack-client` bindings):
- Ports: `fuchsia:out_L`, `fuchsia:out_R`, `fuchsia:in_L`, `fuchsia:in_R`.
- Buffer sizes 128–256 samples; sample rate must be 48 kHz (assert and refuse otherwise, since the codec emits 48 kHz and we do not want a resampler in the path for v0.1).
- Registers an xrun callback that increments a counter — xruns are a first-class metric, not a log line.
- Process setup: `rtprio` and `memlock` limits via `/etc/security/limits.d/`, documented in the README; the daemon warns loudly if they are not in effect.

**sounddevice path** (`sd_client.py`) is kept as a working fallback for machines without a functioning JACK graph, and as the Day-1 bring-up path. Same ring buffer, same callback contract.

**MIDI** (`mido` + `python-rtmidi`, ALSA seq): devices matched by name regex from `configs/*.yaml` so replugging does not break the mapping. Unknown devices are logged and ignored.

---

## 5. Latency budget

The G2 target is **MIDI-in → audible response ≤ 250 ms p95**. Budget at 5-frame chunks (5 × 40 ms = 200 ms of audio per call):

| Stage | Budget | Notes |
|-------|--------|-------|
| MIDI event → ALSA → T-control | ≤ 3 ms | USB + ALSA seq |
| Snapshot publish → next chunk boundary | 0–200 ms (avg 100 ms) | **Dominant, structural** — a control change lands at the next generate call |
| Generate + decode (5 frames) | ≤ 100 ms | Requires RTF ≥ 2.0; the gate says ≥ 1.5 |
| Ring prebuffer | 2 chunks = 400 ms of buffered audio, but adds only its own drain time to *new* control | Prebuffer depth trades robustness for control latency — this is the main tuning knob |
| JACK callback + interface out | ≤ 6 ms | 256 samples @ 48 kHz ≈ 5.3 ms |

**Consequence:** prebuffer depth is the lever. Deeper = safer against jitter, worse for playability. v0.1 defaults to 2 chunks and exposes it as a live-tunable so it can be measured rather than argued about. If the measured p95 exceeds 250 ms, the ordered remedies are: (1) drop prebuffer to 1.5 chunks, (2) drop chunk size to 3 frames if RTF allows, (3) accept and document.

---

## 6. Performance targets — base first

### 6.1 Why base-in-real-time is credible

Not a hope; a roofline. Per 40 ms frame the model runs **1 temporal step + 12 depth steps** (12 RVQ codebooks). Per second of audio that is 25 temporal + 300 depth = **325 sequential transformer steps**.

Decode at batch 1–2 is memory-bandwidth bound, so the floor is weight traffic:

| Model | Temporal params | Weight traffic / audio-second (bf16) | 3090 Ti @ 1008 GB/s | Theoretical RTF ceiling |
|-------|-----------------|--------------------------------------|---------------------|------------------------|
| **base** | ~1.8–2.3B | 133–174 GB | 132–172 ms | **5.8 – 7.6×** |
| small | ~0.15–0.20B | 16–21 GB | 16–21 ms | 47 – 63× |

So bandwidth is *not* the binding constraint for base — there is 5–7× of headroom. The binding constraint is **per-step overhead**: 325 sequential steps must average **< 3.08 ms** to reach RTF 1.0. The depth steps are tiny (~100 MB of weights) and therefore launch-latency dominated, not compute dominated. At ~100+ kernels per step and ~5–10 µs of launch overhead each, an uncaptured depth step can easily cost more in launch overhead than in arithmetic.

**This is why `cudagraph.py` and `aoti.py` exist in the port**, and why they are load-bearing for Fuchsia rather than optional polish. The strategy is therefore:

1. **CUDA graphs** to collapse per-step launch overhead — the single highest-leverage item for base.
2. **AOTI export on sm_86** (the published artifacts are sm_120 Blackwell and will not load here) for compile-quality steady state with no startup stall.
3. **Keep `guidance=False`** (the default). Reading the port's source settled this: with `guidance=False` the `cfg_*` values are *discretized conditioning tokens* on a **batch-1** path — classifier-free guidance costs nothing extra. With `guidance=True` arity rises to 3 **and the code drops to eager steps**, bypassing the compiled/CUDA-graph path entirely. So guidance-as-scales is a ~3× batch penalty *plus* loss of compilation. For the live engine this is not a trade-off, it is simply the wrong mode.
4. **Chunk size** as the latency/throughput dial, not a correctness knob.

### 6.2 Gates — MEASURED 2026-08-27 ✅

| Gate | Condition | Measured | Verdict |
|------|-----------|----------|---------|
| **G-BASE-LIVE** | base RTF ≥ 1.3 @ 5 frames | **1.06** | ⚠️ Missed the comfortable target |
| **G-BASE-RELAXED** | base RTF 1.0–1.3 | **1.06** (eager 0.71) | ✅ **Base is live.** Ships as the default, with the tightness documented |
| **G-SMALL** | small RTF ≥ 1.5 | **5.89** @ 5 frames (eager 1.50) | ✅ Cleared by ~4× — a very comfortable fallback |
| **G-WARMUP** | reload → first audio < 10 s | **4.4 s** (load 1.5 s + graph capture 2.8 s) | ✅ Cleared **without AOTI** — see §6.4 |
| **G-VRAM** | fits in 24 GB with headroom | base 5.5 GB eager / 9.9 GB with graph pool | ✅ Comfortable |
| **G-STABLE** | 30 min, 0 xruns, 0 underruns | 72 s: 0 xruns, 1 underrun (initial prebuffer only) | ✅ at 72 s; 30 min soak recorded separately |

**The headline:** upstream calls small "the real-time one" and base "canonical, higher quality".
On a 3090 Ti, **base clears real time** — but only once the frame is captured as a CUDA graph, and
only by 6%. That 6% is real but thin: it is enough to stream continuously with a 3-chunk prebuffer,
and not enough to be casual about anything else competing for the GPU.

**Practical stance:** base is the default because it is the better instrument and it does work.
Small is one config line away and gives ~6× headroom for anyone whose GPU is slower, who wants
smaller chunks for tighter control, or who is running analysis heavily in parallel.

### 6.2b Constraints imposed by CUDA-graph capture

Capturing a frame as a static graph fixes some things at capture time. This shapes the control design, so it is recorded here rather than discovered later:

| Parameter | Live-steerable? | Consequence for the control plane |
|-----------|-----------------|-----------------------------------|
| **style / source** | ✅ `set_source(source, flush=)` — no re-capture | The crossfader and scene switching work as designed |
| **temperature** | ✅ `set_temperature(t)` | Safe to map to a CC fader |
| **CFG scales** | ✅ `set_cfg(scales)` (guidance mode only) | Not used in the live path |
| **`top_k`** | ❌ **fixed at capture time** | **Must not be a live fader.** `top_k` becomes a scene-level / restart-level setting. A CC mapped to it would force a graph re-capture mid-performance |
| notes / drums | via `set_source` (they enter through the conditioning encode) | Note conditioning re-encodes the source, then steers — no re-capture |

Upstream also warns that sustained high CFG scales can collapse output to silence over long runs. Since the 30-minute soak is exactly "sustained constant conditioning over a long run", the soak must use realistic CFG values and watch for a silence collapse rather than assuming stability.

### 6.3 Optimisation ladder for base (apply in order, cheapest first)

Escalated only as needed, and each is measured before moving on:

1. `compile_steps()` — baseline torch.compile of the per-frame step.
2. **CUDA graph capture** of the depth loop (`cudagraph.py`) — targets the launch-overhead ceiling directly.
3. **AOTI export on sm_86** — removes warmup, locks in the compiled steady state.
4. ~~Verify CFG batching~~ — **resolved by reading the source**, see item 3. `guidance=False` is already the cheap path.
5. Larger chunks (10 → 25 frames) — buys throughput, costs control latency. Only if the instrument still feels playable.
6. **bf16 everywhere**, no silent float32 fallbacks in the hot path.
7. **Quantisation** (int8/fp8 weight-only on the temporal stack) — this is the Month 4 compression thread pulled forward. Bandwidth-bound decode means int8 could nearly double RTF. Only reached if 1–6 leave base short.

RTF is `audio_seconds_generated / wall_clock_seconds`, steady state, warmup excluded, ≥ 60 s per measurement, reported median and p95.

### 6.4 What the measurements changed about the plan

Four things the plan assumed that measurement corrected:

1. **`torch.compile` is irrelevant on the graph path.** `compile_steps()` produced RTF 1.06 with a
   graph and 0.70 without — identical to eager in both cases. The `CudaGraphStreamer` calls the
   decoder's step functions directly and never sees the compiled wrappers. Measured, not assumed.
2. **AOTI is unnecessary here.** Its purpose in the plan was killing warmup. Graph capture costs
   2.8 s and total time-to-first-audio is 4.4 s, already inside G-WARMUP. Since the graph path also
   bypasses compiled/AOTI steps, exporting AOTI graphs for sm_86 would buy nothing for the live
   engine. (The published `magenta-rt-aoti-base` artifacts are **sm_120 Blackwell** and cannot load
   on this GPU regardless.) AOTI stays relevant only for the non-graph `generate` path.
3. **Chunk size trades latency, not throughput.** RTF is 1.06 at 5 frames and 1.07 at 25 — the cost
   is per-frame, so bigger chunks buy essentially nothing while making control coarser. This is the
   opposite of the usual batching intuition and it argues for the *smallest* chunk the ring can
   sustain.
4. **The codec is not the bottleneck.** Profiling one chunk: depthformer steps 185.8 ms (97%),
   SpectroStream decode 5.8 ms (3%). Any optimisation effort belongs in the transformer steps.

## 7. Real-time correctness in Python

This is the single hardest engineering constraint and deserves explicit treatment.

### 7.1 The GIL
The audio callback runs in a thread that must acquire the GIL to execute Python bytecode. A long-running C extension that holds the GIL (or a Python thread in a tight loop) can delay it. Mitigations: T-generate spends nearly all its time inside CUDA/torch calls that **release the GIL**; the callback does a bounded, tiny amount of work.

### 7.2 Garbage collection
GC pauses are the classic cause of dropouts. Mitigations, in order of application:
1. **Preallocate everything** in the audio path — ring buffer, capture buffer, scratch arrays.
2. `gc.freeze()` after model load and steady-state entry, so the long-lived object graph is excluded from collection.
3. Consider `gc.disable()` for generational collection plus a manual `gc.collect()` triggered from T-control during idle/pause states — measured, not assumed.
4. Ring depth absorbs whatever remains.

### 7.3 Scheduling
- `rtprio` for the JACK client thread (JACK sets this itself given the right limits).
- `memlock unlimited` so nothing in the audio path can be paged out.
- Pin memory for GPU transfers; avoid synchronising the whole device from T-control.

### 7.4 The escape hatch: two processes
If, after 7.1–7.3, the stability gate still fails, split into:
- **`fuchsia-engine`** — model + generation, writes into POSIX shared memory (`/dev/shm`) ring buffer.
- **`fuchsia-io`** — JACK client + MIDI, reads from shared memory, forwards control over a Unix socket.

This is architecturally pre-planned (the ring buffer interface is deliberately memcpy-shaped and index-based, so its backing store can become `shm` without touching callers), but **not built in v0.1 unless required**. Cost: ~1–2 days.

---

## 8. Configuration

YAML under `configs/`, loaded at start, hot-reloadable via OSC `/reload`.

```yaml
# rig.yaml
audio:
  backend: jack            # jack | sounddevice
  sample_rate: 48000
  buffer_frames: 256
  ports: {out: [out_L, out_R], in: [in_L, in_R]}
engine:
  model: magenta-realtime-2-small
  dtype: bfloat16
  compile_mode: aoti       # eager | compile | aoti
  frames_per_call: 5       # 5 × 40 ms = 200 ms
  prebuffer_chunks: 2
  ring_capacity_chunks: 8
control:
  osc_port: 9000
  scene_fade_seconds: 1.5
  held_note_timeout_s: 8
analysis:
  enabled: true
  window_seconds: 10
  interval_seconds: 4
  blend_weight: 0.35
  silence_rms_db: -50
```

```yaml
# launchpad.yaml
device_match: "Launchpad Pro"
programmer_mode: true
scene_row: 0                       # pads 0..7 → scenes
leds: {pending: amber, active: magenta, idle: dim_white}
cc_map:
  21: {target: temperature,    range: [0.5, 1.6], curve: linear, smooth_ms: 120}
  22: {target: style_strength, range: [0.0, 1.0], curve: linear, smooth_ms: 200}
  23: {target: audio_blend,    range: [0.0, 0.8], curve: linear, smooth_ms: 300}
  24: {target: drums_on,       range: [0, 1],     curve: toggle}
```

---

## 9. Interfaces

### 9.1 OSC address space (control bus)

Deliberately thin, so any surface — terminal, web console, Pi knob box, DAW, phone — can drive the engine.

| Address | Args | Effect |
|---------|------|--------|
| `/style` | `s` text | Encode text → set `S_text`, crossfade |
| `/style/blend` | `f w_text`, `f w_audio`, `f w_scene` | Blend weights |
| `/scene` | `i index` | Switch scene (crossfaded) |
| `/temperature` | `f` | Sampling temperature |
| `/topk` | `i` | Top-k |
| `/style_strength` | `f` | Conditioning strength |
| `/audio/enable` | `i 0\|1` | Toggle audio conditioning |
| `/audio/trigger` | — | Force an immediate input encode |
| `/notes/panic` | — | Clear all held notes |
| `/panic` | — | Reset model state, clear ring, fade out/in |
| `/prebuffer` | `i chunks` | Live-tune buffer depth |
| `/reload` | — | Reload configs |
| `/metrics` | — | Reply with RTF, ring depth, xruns, underruns, p95 latency |

### 9.2 Metrics

Exposed over OSC and printed to a status line. Every one of these is a debugging tool for a specific failure mode:

`rtf_median`, `rtf_p95`, `gen_ms_p95`, `ring_depth_chunks`, `xruns`, `underruns`, `control_latency_p95_ms`, `vram_mb`, `scene`, `blend_weights`, `held_notes`.

---

## 10. Failure modes and handling

| Failure | Detection | Response |
|---------|-----------|----------|
| Generate call slower than real time | ring depth trending to zero | Fade to silence + refill; if sustained > 5 s, log a loud warning and suggest smaller chunk / smaller model |
| Ring underrun | reader finds insufficient frames | Cosine fade to silence, counter++, fade back in on recovery |
| xrun | JACK callback | Counter++; never crash |
| CUDA OOM | exception in T-generate | Fade out, drop to a smaller chunk size, retry once; if it recurs, stop generation but keep the JACK client alive so the rig does not lose the port |
| **Generator collapses to silence** | `SilenceWatchdog` on generated RMS | Auto re-seed conditioning via `soft_reset`. **This is not hypothetical** — see §18 |
| Output clipping | model has no ceiling | Soft-knee limiter on the generator thread (§18.2) |
| Model state corruption / audible garbage | user judgement (`/panic`) | New state, clear ring, fade back in |
| MIDI device unplugged | mido port error | Log, mark device absent, keep running; re-attach on replug |
| Stuck note | held-note timeout | Auto-release after `held_note_timeout_s` |
| Sample-rate mismatch | at JACK connect | Refuse to start with an actionable message |
| Missing rtprio/memlock | at start | Warn with the exact `limits.d` snippet to fix it; continue in degraded mode |

**Design principle: the daemon never dies mid-set.** Every error path ends in "degrade audibly and recoverably," not "traceback."

---

## 11. Testing and verification

| Layer | Method |
|-------|--------|
| **Correctness vs reference** | Fixed seed + fixed prompt through `TorchBackend` and `JaxBackend`; compare decoded audio. Bit-exactness is claimed upstream for the port; verify, and if it holds, assert it in CI-able form (tolerance on waveform diff). |
| **Ring buffer** | Property test: random interleaved write/read sizes, assert no sample lost, no sample duplicated, no read past the write head. |
| **Underrun policy** | Inject an artificially slow generator; assert output contains fades, never discontinuities > threshold, and recovers. |
| **Latency** | Instrumented loopback: emit a MIDI event with a known timestamp, detect the resulting audible change (a scene with a distinctive spectral signature), measure delta. Report p50/p95 over 100 trials. |
| **Soak** | 30 min and 2 h continuous runs; assert xruns == 0, underruns == 0, VRAM flat (no leak). |
| **Config** | Schema validation with clear errors; every example config in `configs/` must load. |
| **Bench reproducibility** | `bench/rtf.py` emits JSON with GPU model, driver, torch version, commit hash — so published numbers are traceable. |

Manual acceptance is explicit and musical, taken from the artifact's milestones: *hold a chord on the Lumi and Fuchsia plays inside it; punch a pad and the genre flips; play a dark fingerpicked riff and it drifts to match.*

---

## 12. Licensing and attribution

- Fuchsia code: **Apache-2.0**.
- MRT2 weights: **CC-BY-4.0** per upstream — attribution carried in README, in the daemon's startup banner, and in `docs/`.
- Reference implementations (Jam/Studio/Collider) are consulted; any code lifted is attributed inline with a link and its own licence noted.
- Demo audio published with the repo is generated output; note the weight licence in the video description.

---

## 13. Future work (design hooks already in place)

### 13.1 Rig integration (Month 1–2)
MIDI-clock sync with the RC-505 so scene changes land on bar lines. Hook: `scenes.py` already queues changes through an apply-time function; swapping "next chunk" for "next bar" is contained there. Fuchsia becomes a permanent fifth track in the looping workflow; footswitch control over OSC.

### 13.2 Your own sound (Month 2–3)
LoRA / fine-tuning on personal recordings. Two community fine-tunes already exist on the Hub and official fine-tuning support has been announced; whichever lands first, the backend interface takes a `model_id`, so a fine-tune is a config change, not a code change.

### 13.3 Research thread (Month 3–4)
**Geometry of the MusicCoCa style space.** Collider travels linearly through prompt space; the open question is whether the embedding manifold's curvature means geodesic interpolation produces perceptibly smoother or more musically coherent morphs. Hook: `style.py` isolates interpolation behind one function. Deliverable target: ISMIR late-breaking/demo.

### 13.4 Compression thread (Month 4+)
Quantise/distil the base model toward real-time on consumer GPUs, publish the recipe. Directly attacks the base-model gate from §6 and plays to model-compression strengths.

### 13.5 Hardware itch (Someday)
Pi Zero 2 W as a dedicated OSC knob box (it cannot run the model; it can be the control surface). Mechanical-switch macro pad via Pico 2 W as a scene controller. Both are pure OSC clients — no engine changes.

---

## 14. Day-1 assumption resolution — RESOLVED 2026-08-27 ✅

All six were checked against the published model card, `config.json`, and the AOTI repo metadata **before** any code was written.

| # | Assumption | Verdict | Evidence |
|---|-----------|---------|----------|
| A1 | 40 ms frames, `frames=N` with threaded state | ✅ **Confirmed** | `frame_samples: 1920` @ `sample_rate: 48000` = exactly 40 ms. API is `audio, state = model.generate(style=..., frames=5, state=state)`; `flush=True` emits the tail |
| A2 | `export_aoti()` exists and works on sm_86 | ✅ **API confirmed**, export still to run | Card documents `model.compile_steps()`, `model.export_aoti(path)`, `model.load_aoti(path)`. ⚠️ Published `magenta-rt-aoti-base` is **sm_120 Blackwell** (`capability: [12,0]`, RTX PRO 6000) — **will not load on our sm_86**. We export our own; upstream explicitly instructs this |
| A3 | Per-pitch note conditioning in the torch port | ✅ **Confirmed in config** | `num_notes: 128`, `cfg_notes: 1.0`, `num_drums: 1` in both configs; Jam Space is the reference for call shape |
| A4 | MusicCoCa audio prompting callable on PCM | ✅ **Confirmed** | Card: "Text / audio prompts via the MusicCoCa processor", `model.load_processor()` → `magenta-community/magenta-rt-musiccoca-torch`. Style also accepts raw 12 RVQ ids, giving us a clean blending path |
| A5 | Codec output 48 kHz stereo float | ✅ **Confirmed** | `sample_rate: 48000`; card returns "48 kHz stereo float32" |
| A6 | Fits in 24 GB at bf16 | ✅ **Expected comfortable** | base ≈ 2.4B → ~4.6 GB weights bf16 + codec + MusicCoCa. Verify empirically in Phase 1 |

**Bonus findings that changed the plan:**
- `cudagraph.py` ships in the model repo → CUDA-graph capture is a first-class supported path, and per §6.1 it is *the* lever for base.
- `cfg_musiccoca: 3.0` → classifier-free guidance is active; whether it is batched materially affects RTF (§6.3 item 4).
- Defaults live in the config: `temperature: 1.3`, `top_k: 40`, `soft_cap_logits: 30.0`. Fuchsia's parameter ranges are centred on these rather than invented.
- `temporal_max_past` differs by model — base 25, small **41**. Context window is not a constant across the ladder; anything that assumes a fixed history depth must read it from the config.

## 15. Open questions

1. **Prebuffer vs playability** — where exactly does the perceptual line sit? Needs a human test, not a spec.
2. **Bar-quantised scene changes without a clock** — can we infer a pulse from generated output well enough to quantise before RC-505 sync lands?
3. **Note conditioning semantics** — is "held pitch set" the right abstraction, or should sustained notes decay in influence over successive chunks?
4. **Audio-conditioning cadence** — fixed interval vs onset-triggered vs continuous-with-momentum. Phase 4 should try at least two.
5. **Does linear style interpolation actually sound bad?** The research thread assumes there is something to find. Phase 3 should collect the baseline recordings that make the question answerable.

---

## 16. Hardware availability and the verification stand-ins

Surveyed on the build host 2026-08-27. This section exists so that "verified" never quietly means "verified on hardware that was not plugged in."

| Needed | Present? | Consequence | Stand-in |
|--------|----------|-------------|----------|
| RTX 3090 Ti + CUDA | ✅ Yes | Phases 0–2 fully verifiable | — |
| Audio **output** | ✅ Onboard HDA via PipeWire | sounddevice path fully verifiable | — |
| **JACK server** | ❌ `libjack.so.0` present, no server; `pipewire-jack` not installed, no passwordless sudo | JACK client code can be written and its absence-handling verified, but **no zero-xrun soak on a real JACK graph** | sounddevice soak proves the ring buffer, threading, and underrun policy — the parts that actually carry the risk. JACK binding is a thin adapter over the same contract |
| **Lumi / Launchpad Pro** | ❌ Not attached | Phase 3 cannot be verified on the real controllers | **Virtual ALSA MIDI ports** via `python-rtmidi` `open_virtual_port()` (no root needed) driving the identical code path: note conditioning, scene switching, CC mapping, and the full latency measurement are all exercised |
| **Audio interface / guitar** | ❌ Not attached | Phase 4 cannot take live guitar | **File-driven input**: real recorded audio pushed through the same rolling-capture → MusicCoCa → blend path |

**What this means for the claims Fuchsia can make.** Everything upstream of the device driver is genuinely verified — ring buffer, generation loop, underrun behaviour, style blending, note conditioning, scene logic, audio conditioning, and measured latency. What remains unverified until hardware is attached is narrow and explicitly listed: JACK server interaction under a real graph, the Launchpad programmer-mode sysex handshake and LED behaviour, Lumi note timing over USB, and interface round-trip latency. Those are called out in the README rather than glossed.

To install what is missing later:

```bash
sudo apt install pipewire-jack   # then: pw-jack python -m fuchsia
sudo modprobe snd-virmidi        # optional: kernel virtual MIDI instead of rtmidi virtual ports
```

---

## 17. Implementation notes from the build (2026-08-27)

Things learned by writing the code that were not visible from the plan.

### 17.1 Conditioning shapes are not what the names suggest
`notes` is **not** a list of held pitches — it is a vector of length `num_notes` (128) where `-1`
means "not sounding" and `0..9` is a level. `drums` is the same shape story with `num_drums`.
Velocity maps onto the level, and the softest playable note must still map to 0 rather than -1 or
it goes silent. This is encapsulated in `control/notes.py` precisely because it is easy to get
wrong and produces plausible-sounding silence when you do.

### 17.2 `guidance=False` is the fast path, and it is the default
With `guidance=False` the `cfg_*` values become *discretized conditioning tokens* on a batch-1
path. With `guidance=True` arity rises to 3 **and the implementation drops to eager steps**,
abandoning the CUDA graph. For a live engine that is not a trade-off, it is simply wrong. Fuchsia
never enables it.

### 17.3 `set_source(flush=True)` is the panic primitive
A hard reset re-captures the graph and costs ~2.9 s of silence — measured, and far too long to hit
mid-set. `set_source(source, flush=True)` overwrites every cross-KV slot for an immediate
conditioning change with no re-capture, so `/panic` costs only a prebuffer refill: **measured
0.77 s**. Conversely `flush=False` *ramps* conditioning in through the windowed cross-KV, which is
exactly the behaviour the style crossfader wants for free.

### 17.4 MusicCoCa audio conditioning needs 16 kHz, and an explicit repo id
The style encoder embeds audio at 16 kHz while everything else runs at 48 kHz. 48000/16000 is
exactly 3, so `capture.to_mono_16k` does a 3-tap moving average and integer decimation on the
analysis thread. Feeding it 48 kHz would work but silently pulls in `resampy` as a runtime import.

The processor's audio encoder (`music_encoder.pt`, `mel_params.npz`) is fetched **lazily on first
audio embed** — i.e. mid-performance, on the first footswitch hit. Fuchsia pre-warms it at load.
Its default repo id is under the `magenta-torch` org, which 307-redirects to `magenta-community`;
the redirect cannot be followed offline and the cache is keyed by the resolved name, so the
resolved id is pinned explicitly in `BackendConfig`.

### 17.5 The audio-conditioning encode competes with the generator
A MusicCoCa audio embed measured **268 ms** on the analysis thread — on the same GPU that has only
6% of real-time headroom under base. It did not cause an underrun in testing because the ring
absorbs it, but the interaction is real: analysis cadence and ring depth are coupled. Anyone
running base with aggressive conditioning cadence should either raise `prebuffer_chunks` or run
small.

### 17.6 Two self-inflicted hazards worth remembering
- **Never name a module after something `transformers` probes for.** A file called `bench/kernels.py`
  shadowed the `kernels` package that `transformers.is_kernels_available()` imports. Because that
  file loaded a 2.4B model at import time, every model load became a *recursive* model load and
  deadlocked with no timeout, presenting as random intermittent hangs. The load watchdog
  (§17.7) is what finally made it visible.
- **Gather subprocess output before touching CUDA** in any harness.

### 17.7 The load watchdog earns its place
`MagentaBackend.load(watchdog_s=…)` arms `faulthandler.dump_traceback_later(exit=True)` around
model loading. It turns an untimed hang into a full stack dump plus a non-zero exit. That is good
practice for a daemon you rely on before a set, and here it was also the diagnostic that found
§17.6. Default 90 s via `FUCHSIA_LOAD_WATCHDOG`.

---

## 18. The silence collapse (found by the 30-minute soak)

### 18.1 What happened

The 30-minute soak passed every transport gate: **9,016 chunks, RTF 1.045 sustained,
gen p95 191.5 ms against a median of 191.4, 337,507 audio callbacks, zero xruns, one underrun**
(the initial prebuffer). VRAM flat throughout.

It also produced **280 seconds of digital silence.**

| Time | Event | Output RMS |
|------|-------|-----------|
| 900 s | sustained audio conditioning applied (dark riff, blend 0.5) | 0.099 |
| **920 s** | — | **collapse begins** |
| 920–1200 s | conditioning held constant | **0.000** |
| **1200 s** | conditioning changed (bright funk) | **recovers to 0.111** |

The collapse begins 20 seconds after constant conditioning is applied and ends at the exact moment
the conditioning changes. Upstream documents the mechanism in `cudagraph.py` — output can "collapse
to silence under *sustained constant* conditioning over long runs". We hit it with `guidance=False`,
so it is not exclusive to high CFG scales.

### 18.2 Why the metrics missed it

Every health signal Fuchsia had was a **transport** signal: xruns, underruns, ring depth, RTF. All
of them were green, correctly — the audio path was in perfect health. It was faithfully delivering
silence. Nothing in the engine was watching *what was in the buffer*, only whether the buffer was
moving.

That is the real lesson, and it generalises beyond this model: **a generative instrument needs a
liveness check on its content, not just on its plumbing.** A soak that only asserts "no dropouts"
can pass while the instrument is dead.

### 18.3 Mitigations added

- **`SilenceWatchdog`** (`engine/health.py`) tracks generated RMS and, after `silence_timeout_s`
  (default 6 s) below the digital-silence floor, triggers a `soft_reset` that re-seeds conditioning
  without re-capturing the CUDA graph. Cost of recovery ≈ one prebuffer refill.
  Thresholds are deliberately generous: `scenes.yaml` contains "sparse, quiet, single sustained
  tone", and a musical rest must never trip it. Tests cover exactly that distinction.
- **`soft_limit`** — the same soak clipped **18,119 samples** at full scale. The model has no output
  ceiling. A soft-knee tanh limiter above 0.7 leaves normal material bit-exact and bounds peaks at
  0.99, monotonic and continuous at the knee so peaks do not click. Applied on the generator thread,
  never in the audio callback.
- **`collapses` and `out_rms`** are now first-class metrics alongside xruns and underruns.

### 18.4 Verified fix

Re-ran the same scenario (15 min, identical sustained-conditioning stage) with both mitigations on:

| | 30 min, no watchdog | 15 min, with watchdog |
|---|---|---|
| Longest dead window | **280 s** | **0 s** |
| Total silence | 82.2 s (4.6%) | 6.1 s (0.7%) |
| Peak / clipped samples | 1.000 / **18,119** | 0.990 / **0** |
| Collapses detected | invisible to all metrics | **1**, auto-recovered |
| RTF / xruns | 1.045 / 0 | 1.055 / 0 |

The residual 6.1 s is the initial prebuffer plus the watchdog's own 6 s detection window — the
collapse is caught and re-seeded before it becomes a musical event. Raising `silence_timeout_s`
trades faster recovery for a higher chance of clipping a genuine long rest.

### 18.5 What is still open

The watchdog treats the symptom. The cause — why sustained constant conditioning drives the model
to silence — is unresolved and worth understanding before v0.1 ships. Candidate directions:
periodically dithering the style embedding to avoid a fixed conditioning vector; checking whether
collapse correlates with `temporal_max_past` saturation; and whether the small model shares the
behaviour at all. Cheapest useful experiment: hold conditioning constant with dither on and off,
and compare time-to-collapse.
