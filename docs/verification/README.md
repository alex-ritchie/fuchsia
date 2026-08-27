# Verification artifacts

What was actually run, on what, with what result. Anything not listed here is not verified.

**Host:** RTX 3090 Ti (sm_86, 24 GB) · Ubuntu 26.04.1 · driver 595.84 · CUDA 13.2 ·
torch 2.13.0+cu132 · transformers 5.16.1 · Python 3.12.14 · bf16 throughout.

## Contents

| Path | What it shows |
|---|---|
| `p0-first-clips/base.wav` | Phase 0: first sound from the 2.4B base model |
| `integration/integration.wav` | Phase 2–4: 72 s continuous run through the daemon |
| `integration/integration.json` | Per-stage RMS + spectral centroid, full metrics, event timeline |
| `integration.log` | Full stdout of that run, including startup warnings |
| `soak30/` | 30-minute stability run |
| `../../bench/results/` | RTF sweeps with provenance (`TABLE.md` is the rendered summary) |

## How to reproduce

```bash
. .venv/bin/activate && . ./.env.sh
bench/run.sh bench/rtf.py --modes eager cudagraph --chunks 5 25     # the table
bench/run.sh bench/integration.py --backend null --seconds 72       # phases 2-4
pytest tests/ -q                                                    # 59 tests
```

## Reading `integration.json`

`stages[]` gives RMS and spectral centroid per 1/6 of the run. The point is not the absolute
numbers — the model is stochastic — but that each control action *changes* them, and that no stage
is silent. `metrics.analysis.encodes > 0` is what proves audio conditioning actually ran; an early
run had `encodes: 0` with everything else looking fine, which is exactly the kind of silent failure
this file exists to catch.

## Stand-ins, and what they do not cover

No Lumi, no Launchpad Pro, no audio interface and no JACK server were attached. Substitutions:

| Real thing | Stand-in | Not covered |
|---|---|---|
| Audio interface | `ClockedNullOut` — pulls at exact wall-clock rate through the identical `_fill()` path | Driver behaviour, real xruns, acoustic latency |
| JACK server | Error-path test only | Port registration, 48 kHz negotiation, graph xruns |
| Lumi / Launchpad | Virtual ALSA ports via `python-rtmidi` | USB timing, sysex handshake, physical LEDs |
| Guitar | Synthesised dark/bright material | Real instrument spectra, player dynamics |

The stand-ins exercise everything above the device driver: ring buffer, generation loop, underrun
policy, style blending, note conditioning, scene logic, audio conditioning, and latency. They say
nothing about the drivers themselves.
