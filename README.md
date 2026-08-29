# Fuchsia

A real-time AI bandmate for Linux: **Magenta RealTime 2 running as a native pro-audio client** —
hardware MIDI in, live instrument audio in, low-latency audio out. Named for *fuchsine*, the dye
that became magenta.

Every existing way to play MRT2 lives somewhere other than a musician's Linux rig: Google's apps
are Apple-Silicon-native, the browser ports are prompt-to-audio pages, and the community demos run
on cloud GPUs behind web UIs. Fuchsia composes the same proven capabilities — streaming generation,
note conditioning, style morphing, audio prompting — into one native instrument.

**Status:** v0.1 in progress. Phases 0–4 of the [build plan](docs/BUILD_PLAN.md) are implemented
and verified; see [what is and isn't verified](#what-is-verified) before believing anything below.

---

## Headline result: the *base* model runs above real time on a 3090 Ti

Upstream labels the 2.4B **base** model "canonical, higher quality" and the 230M **small** model
"real-time". On an RTX 3090 Ti, base clears real time once the per-frame step is captured as a
CUDA graph — and small clears it by nearly 6×.

| Model | Mode | Chunk | Audio/call | RTF | Call median | Call p95 | VRAM peak |
|---|---|---|---|---|---|---|---|
| magenta-realtime-2 | cudagraph | 5 | 200 ms | **1.06** | 189 ms | 190 ms | 9.9 GB |
| magenta-realtime-2 | cudagraph | 25 | 1000 ms | **1.07** | 939 ms | 939 ms | 9.8 GB |
| magenta-realtime-2 | eager | 5 | 200 ms | 0.71 | 283 ms | 287 ms | 5.5 GB |
| magenta-realtime-2 | eager | 25 | 1000 ms | 0.73 | 1369 ms | 1374 ms | 5.6 GB |
| magenta-realtime-2-small | cudagraph | 5 | 200 ms | **5.89** | 34 ms | 34 ms | 17.3 GB |
| magenta-realtime-2-small | cudagraph | 25 | 1000 ms | **6.20** | 161 ms | 162 ms | 17.0 GB |
| magenta-realtime-2-small | eager | 5 | 200 ms | **1.50** | 133 ms | 136 ms | 1.1 GB |
| magenta-realtime-2-small | eager | 25 | 1000 ms | **1.62** | 617 ms | 628 ms | 1.2 GB |

Host: NVIDIA GeForce RTX 3090 Ti (sm_86), driver 595.84, torch 2.13.0+cu132, Ubuntu 26.04.1 LTS, bf16.

**Bold RTF = faster than real time.** RTF is `audio_seconds / wall_clock_seconds`, steady state,
warmup excluded, ≥10 s per measurement. Raw JSON with full provenance in [`bench/results/`](bench/results/).

### Why base needed CUDA graphs

Per 40 ms frame the model runs **1 temporal step + 12 depth steps** (12 RVQ codebooks) — so
**325 sequential transformer steps per second of audio**, each of which must average under 3.08 ms
to reach RTF 1.0. Measured on this GPU:

| | base | small |
|---|---|---|
| Weight traffic per audio-second (bf16) | 133–174 GB | 16–21 GB |
| Bandwidth-bound RTF ceiling @ 954 GB/s measured | 5.8–7.6× | 47–63× |
| Actual RTF, eager | 0.71 | 1.50 |
| Actual RTF, CUDA graph | **1.06** | **5.89** |

Bandwidth was never the binding constraint for base — there is 5–7× of headroom. The constraint is
**per-step launch overhead**, which is exactly what a captured graph removes. `torch.compile`
(`compile_steps()`) made no measurable difference here, because the graph path bypasses the
compiled step entirely.

Base is still leaving ~4× on the table against its own roofline (37.8 ms/frame measured vs ~8.9 ms
from the measured GEMV shapes). Closing that gap is the compression/optimisation thread, not a v0.1
blocker.

---

## Quick start

```bash
git clone <this repo> && cd fuchsia
uv venv --python 3.12 .venv && . .venv/bin/activate
uv pip install -e . --torch-backend=auto
uv pip install sounddevice JACK-Client        # optional: needs libportaudio2 / libjack

. ./.env.sh                                    # important -- see below
python -m fuchsia --backend pipe               # audible via pw-cat/aplay
python -m fuchsia --backend jack               # the real rig path (48 kHz JACK server)
python -m fuchsia --model magenta-community/magenta-realtime-2-small --frames 3
```

Control it while it runs:

```bash
oscsend localhost 9000 /style s "drum and bass, deep sub"
oscsend localhost 9000 /scene i 2
oscsend localhost 9000 /temperature f 1.1
oscsend localhost 9000 /panic
```

### `.env.sh` is not optional

`HF_HUB_DISABLE_XET=1` — with Xet enabled, model loading intermittently blocks forever on a unix
socket with no timeout. Everything is cached locally, so Xet buys nothing and costs reliability.

### Using your controllers and interface

**MIDI in** works out of the box: devices are matched by name regex from
`configs/lumi.yaml` and `configs/launchpad.yaml`, so replugging is safe and an absent controller is
a logged warning rather than a crash.

**Audio in** needs a backend that has one — `jack` or `sounddevice`. The `pipe` and `null` backends
are output-only and will say so. Turn conditioning on in `configs/rig.yaml`:

```yaml
analysis:
  enabled: true
  blend_weight: 0.35     # how far it follows you; 0 = ignore, 1 = chase
```

On JACK, Fuchsia registers `fuchsia:in_L/in_R` and best-effort auto-connects the physical capture
ports; patch them yourself if you want a specific input. On sounddevice it opens a duplex stream —
set `audio.in_device` if your interface is not the default.

### Before trusting the Launchpad mapping, run the monitor

The Launchpad code is the **least verified** part of Fuchsia — it was written without the hardware
to test against (see [what is NOT verified](#what-is-not-verified)). Generations differ in
programmer-mode sysex and in what each button sends, so check yours:

```bash
python -m fuchsia.midimon --programmer pro_mk3    # then press pads
```

It prints every message with its grid position, and tells you when you have hit a round button
above the grid rather than a pad. Then set `model` and `scene_row` in `configs/launchpad.yaml` to
match. `model` accepts `pro_mk3` (2020), `pro_mk1` (2015), `x`, or `none` to skip the sysex
entirely and use whatever layout the device is already in.

### Real-time limits

```
# /etc/security/limits.d/99-audio.conf
@audio - rtprio 95
@audio - memlock unlimited
```
Then `usermod -aG audio $USER` and re-login. Fuchsia warns at startup if these are not in effect
rather than failing mysteriously later.

---

## Architecture

```
MIDI in (ALSA)      Audio in (interface)      Text prompt
Lumi / Launchpad    guitar/bass/keys          console/OSC
  notes→128-vec       10 s rolling buffer       →MusicCoCa
  pads→scenes         →48k→16k→MusicCoCa
  CCs→params
        └──────────────────┼──────────────────────┘
                           ▼
        CONTROL THREAD — immutable ControlSnapshot, published
        by one atomic rebinding; read once per chunk
                           ▼
        GENERATOR (CUDA) — CudaGraphStreamer, one graph replay
        per 40 ms frame · SpectroStream streaming decode
                           ▼
        LOCK-FREE SPSC RING BUFFER (prebuffer 3 chunks)
                           ▼
        AUDIO OUT — JACK / PipeWire, callback does memcpy only
```

Four threads: audio callback (memcpy only, never allocates or locks), generator (blocks on the
ring, which is the rate limiter), control (MIDI + OSC), analysis (input conditioning).
Full rationale in [docs/DESIGN.md](docs/DESIGN.md).

---

## What is verified

Measured on the build host: RTX 3090 Ti (sm_86), Ubuntu 26.04, driver 595.84, torch 2.13.0+cu132.

| Claim | Evidence |
|---|---|
| Base runs above real time | RTF 1.04–1.07, table above, raw JSON in `bench/results/` |
| Small runs at ~6× real time | RTF 5.89–6.20 |
| 72 s continuous generation, no dropouts | 361 chunks, 0 xruns, 1 underrun (the initial prebuffer), 0 silent stages — `docs/verification/integration/` |
| 30 min continuous generation | 9,016 chunks, RTF 1.045, gen p95 191.5 ms vs median 191.4, 337,507 callbacks, **0 xruns**, 1 underrun, VRAM flat — `docs/verification/soak30/` |
| …but the soak also found a real defect | **280 s of digital silence** under sustained conditioning, invisible to every transport metric. See [DESIGN §18](docs/DESIGN.md) |
| Silence watchdog + limiter fix it | Same scenario re-run: longest dead window **280 s → 0 s**, clipped samples **18,119 → 0**, 1 collapse caught and auto-recovered — `docs/verification/soak15_watchdog/` |
| Scene change, chord conditioning, audio conditioning all change the output | per-stage RMS + spectral centroid in `integration.json` |
| Audio conditioning encodes real input | 6 encodes, 268 ms each, on the analysis thread |
| `/panic` recovers without re-capturing the graph | silent gap 2.87 s → **0.77 s** |
| Ring buffer loses/duplicates nothing under concurrency | 200k-frame threaded property test |
| MIDI → control bus latency | 0.26 ms median, 0.27 ms p95 (virtual ALSA ports) |
| 56 unit/integration tests | `pytest tests/ -q` |

### What is NOT verified

No Lumi, no Launchpad Pro, no audio interface and no JACK server were attached to the build host,
so these remain open (see [DESIGN §16](docs/DESIGN.md)):

- JACK client behaviour under a real 48 kHz graph, and xrun counts on real hardware
- The Launchpad Pro programmer-mode sysex handshake and physical LED response
- Lumi note timing over USB
- End-to-end acoustic latency (MIDI → speaker), which needs a real output device
- A 30-minute soak on real audio hardware
- The *root cause* of the silence collapse (DESIGN §18.4) — a watchdog now recovers from it, but why it happens is unresolved

Stand-ins used instead: virtual ALSA MIDI ports (`python-rtmidi`, no root needed), synthesised
guitar-like input, and a wall-clock-accurate null output that exercises the identical callback path.

---

## Unfamiliar terms?

[docs/GLOSSARY.md](docs/GLOSSARY.md) explains everything this project leans on — the Linux audio
stack (ALSA / PipeWire / JACK / PortAudio), real-time audio concepts (xrun, ring buffer, prebuffer,
rtprio), the GPU side (RTF, CUDA graph, AOTI, bf16, roofline), what's inside the model
(Depthformer, SpectroStream, MusicCoCa, RVQ), MIDI and OSC, and Fuchsia's own vocabulary — each in
terms of this project rather than in the abstract.

## Layout

```
fuchsia/
├── engine/     ring buffer, generation loop, backend, control state, fades
├── io/         audio out (JACK/sounddevice/pipe/null), ALSA MIDI, OSC
├── control/    scenes, style blending, note conditioning, CC mapping
├── analysis/   rolling capture, MusicCoCa audio conditioning
configs/        rig.yaml, scenes.yaml, launchpad.yaml, lumi.yaml
bench/          RTF harness, roofline, profiling, integration (see bench/README.md)
docs/           DESIGN.md, BUILD_PLAN.md, GLOSSARY.md, verification artifacts
tests/          56 tests
```

## Licence and attribution

Fuchsia code is **Apache-2.0**. Model weights are **CC-BY-4.0** and belong to Google —
see [`google/magenta-realtime-2`](https://huggingface.co/google/magenta-realtime-2).
The PyTorch port is [`magenta-community/magenta-realtime-2`](https://huggingface.co/magenta-community/magenta-realtime-2)
(Apache-2.0), after [magenta-realtime](https://github.com/magenta/magenta-realtime).
Reference apps consulted: [Jam](https://huggingface.co/spaces/magenta-community/magenta-rt-jam),
[Studio](https://huggingface.co/spaces/magenta-community/magenta-rt-studio),
[Collider](https://huggingface.co/spaces/magenta-community/magenta-rt-collider).
