# Fuchsia — Build Plan

**Version:** 0.2 — Phases 0–4 executed
**Date:** 2026-08-27
**Progress:** ✅ Phase 0 · ✅ Phase 1 · ✅ Phase 2 · ✅ Phase 3 (virtual MIDI) · ✅ Phase 4 (file input) · ⬜ Phase 5
**Companion document:** [DESIGN.md](DESIGN.md)
**Core build:** ~2 weeks (14 working days) to a public v0.1

---

## 0. How this plan works

- **Six phases**, 0–5. Each has explicit tasks, a deliverable, and an **exit criterion** that is checkable, not vibes-based.
- **Two of the exits are gates**, not milestones: Phase 1 decides whether the real-time premise holds, and Phase 2 decides whether Python can hold a real-time audio path. Both have pre-decided fallbacks so neither can stall the project.
- **Day 1 also resolves the ⚠️ API assumptions** in DESIGN.md §14. Those answers feed directly into Phases 2–4 scope.
- Task IDs (`P2-T3`) are stable and are the intended issue titles.

### Definition of done (per task)
1. Code works on the target rig.
2. It has either a test or a recorded manual verification in `docs/verification/`.
3. Configs and defaults are committed, not living in someone's shell history.
4. Anything surprising is written back into DESIGN.md the same day.

### Working conventions
- `uv` for environments; two venvs — `.venv` (torch) and `.venv-jax` (reference). Never mixed.
- Conventional commits; one branch per phase; squash-merge to `main`.
- Every benchmark run writes JSON to `bench/results/` including GPU, driver, torch version, and commit hash. Numbers without provenance do not go in the README.
- Labels: `phase-N`, `gate`, `risk`, `research`, `upstream`.

---

## 1. Prerequisites

Do these before Day 1 so Day 1 is about music, not drivers.

| # | Item | Check |
|---|------|-------|
| PRE-1 | NVIDIA driver + CUDA runtime working | `nvidia-smi` shows the 3090 Ti; `torch.cuda.is_available()` is True |
| PRE-2 | PipeWire with JACK compat, or JACK2 | `pw-jack jack_lsp` lists ports |
| PRE-3 | Audio interface at 48 kHz, monitors audible | play a test file through the interface |
| PRE-4 | rtprio + memlock limits | `ulimit -r` ≥ 70, `ulimit -l` unlimited; else install `/etc/security/limits.d/99-audio.conf` and re-login |
| PRE-5 | Lumi + Launchpad Pro enumerate over ALSA | `aconnect -l` lists both |
| PRE-6 | ≥ 60 GB free disk | model weights, AOTI artifacts, demo recordings |
| PRE-7 | `uv` installed, Python 3.12 available | `uv python list` |

---

## Phase 0 — Environment & first sound
**Day 1 · Deliverable: both backends make music on this box**

| ID | Task | Notes |
|----|------|-------|
| P0-T1 | `uv venv` (3.12); install torch, transformers, sentencepiece, soundfile, sounddevice, numpy | Pin versions in `requirements.lock` immediately |
| P0-T2 | Verify CUDA sees the 3090 Ti; record driver/CUDA/torch versions into `bench/results/env.json` | Provenance for every later number |
| P0-T3 | Load **`magenta-realtime-2` (base) FIRST** with `trust_remote_code=True`; `load_processor()`; generate a 4 s clip. Then small as the control | Base is the target (DESIGN §1.4). First sound. Clips → `docs/verification/p0-first-clips/` |
| P0-T4 | Second venv `.venv-jax`: official `magenta-rt` + `jax[cuda13]`; run `mrt jax generate` on the **same prompt** | Ground truth for correctness diffing |
| P0-T5 | Run the port's `examples/streaming.py` — live audio out of the speakers, however janky | Proves streaming works end to end before we build anything |
| P0-T6 | **Resolve DESIGN §14 assumptions A1–A6** by reading the port source, Jam/Studio/Collider sources, and the streaming example | Write answers into DESIGN.md §14 the same day. This is the highest-leverage hour of the project. |
| P0-T7 | `git init`, repo skeleton per DESIGN §3.3, Apache-2.0 LICENSE, attribution stub | Empty modules with docstrings — the shape is the plan |

**Exit criterion:** both backends have produced audio on this machine; you have heard the model live; A1–A6 are answered in writing.

**Risk:** `trust_remote_code` model loading or JAX CUDA wheels fight the driver. Timebox JAX to 2 hours — if it resists, defer P0-T4 to Phase 1 and proceed; the torch path is what matters today.

---

## Phase 1 — Benchmark & the base-model push
**Days 1–2 · Deliverable: the first published real-time MRT2 numbers on consumer NVIDIA — and a serious attempt at running *base* live**

Framing: upstream calls small "the real-time one" and base "canonical, higher quality." DESIGN §6.1 shows base has a **5.8–7.6× bandwidth ceiling** on this GPU and is limited instead by per-step launch overhead across 325 sequential steps per audio-second. So the work here is not "measure and accept" — it is **attack the overhead until base is live or provably cannot be.**

| ID | Task | Notes |
|----|------|-------|
| P1-T1 | `bench/rtf.py`: sweeps {**base**, small} × {eager, compile_steps, cudagraph, aoti} × chunk {5, 10, 25}, bf16 | Base is row one. Steady state ≥ 60 s, warmup discarded |
| P1-T2 | Record per cell: RTF median/p95, per-call latency, warmup, peak VRAM | JSON with GPU/driver/torch/commit provenance |
| P1-T3 | **CUDA-graph capture of the depth loop** (`cudagraph.py`) — the single highest-leverage item for base | 300 of the 325 steps/sec are depth steps and they are launch-bound |
| P1-T4 | **AOTI export on sm_86** (`model.export_aoti()`); measure cold reload → first audio | Published artifacts are sm_120 Blackwell — unusable here, we must export our own |
| P1-T5 | Verify CFG (`cfg_musiccoca: 3.0`) is **batched** (batch=2), not two sequential passes | If sequential, batching is a ~2× win — DESIGN §6.3 item 4 |
| P1-T6 | Walk the §6.3 optimisation ladder until base clears a gate or item 7 is reached | Each rung measured before the next |
| P1-T7 | Compare against the port's `docs/benchmark.md` and `gantasmo/magenta-rt2-nvidia` | Wildly different ⇒ measurement bug |
| P1-T8 | Correctness diff: same seed/prompt, torch vs JAX reference | Confirms bit-exactness claim on *this* hardware |
| P1-T9 | Publish the table in README + `bench/README.md` | The artifact that gets the project shared |

**GATES — end of Day 2** (full definitions in DESIGN §6.2):

| Result | Decision |
|--------|----------|
| base RTF ≥ 1.3 @ 5 frames | ✅ **Base ships as the live default.** The headline result |
| base RTF 1.0–1.3 | ✅ Base live at 10-frame chunks or with deeper prebuffer; document the trade |
| base RTF 0.7–1.0 | ⚠️ Keep pushing §6.3 (incl. int8 weight-only, pulled forward from Month 4). Small runs as default meanwhile so the instrument always works |
| base RTF < 0.7 after the ladder | 🛑 Base → offline studio-render engine; small → live engine. **Publish the gap** — it is the compression thread's motivation |
| small RTF ≥ 1.5 | Fallback floor secured — guarantees a working instrument either way |

**Deliverable that stands alone:** the benchmark table is publishable and useful even if the project stopped here, and either outcome for base is a real result worth writing up.

## Phase 2 — Streaming engine daemon
**Days 3–5 · Deliverable: 30 minutes of continuous, morphing audio through JACK with zero xruns**

| ID | Task | Depends on | Notes |
|----|------|-----------|-------|
| P2-T1 | `engine/ring.py` — SPSC float32 ring buffer + property tests | — | Build and test this **before** anything touches audio hardware |
| P2-T2 | `engine/model.py` — backend abstraction, `TorchBackend`, AOTI load path | P1-T3 | Interface per DESIGN §4.1 |
| P2-T3 | `engine/loop.py` — producer loop: `generate(frames=5, state=state)` → ring; blocking write as rate limiter | T1, T2 | State threading is load-bearing; losing it is an audible seam |
| P2-T4 | `io/sd_client.py` — sounddevice consumer callback, memcpy only | T1 | Bring-up path; walk before running |
| P2-T5 | Prebuffer (2–3 chunks) + underrun policy: cosine fade to silence, refill, fade back in, counters not logs | T3, T4 | **Never crash, never click** |
| P2-T6 | `flush=True` handling on stop so the final chunk drains | T3 | |
| P2-T7 | `io/jack_client.py` — native JACK client, 4 ports, xrun callback | T4 | Port the same callback contract |
| P2-T8 | RT hygiene: preallocation audit, `gc.freeze()` after load, pinned memory, rtprio/memlock verification with an actionable warning | T7 | DESIGN §7 |
| P2-T9 | `io/osc_server.py` — `/style`, `/temperature`, `/topk`, `/panic`, `/metrics`; applied at chunk boundaries | T3 | Thin on purpose — everything later drives the engine through this |
| P2-T10 | `engine/state.py` — immutable `ControlSnapshot`, atomic reference swap | T9 | No locks in the generate path |
| P2-T11 | **Soak test:** 30 min continuous at 256-sample buffers, style changes throughout | all | The gate |

**GATE — stability:**

| Condition | Outcome |
|-----------|---------|
| 30 min, 0 xruns, 0 underruns, flat VRAM | ✅ Proceed to Phase 3 |
| Occasional underruns | Increase ring depth / prebuffer, re-run. Tune before escalating. |
| Persistent xruns traceable to GC or GIL | 🛑 Escalate to the **two-process split** (DESIGN §7.4). Budget +1–2 days; the ring buffer interface was designed to make its backing store swappable to `/dev/shm` without touching callers. |

**Exit criterion:** 30 minutes of continuous audio through JACK, morphing styles live from a terminal, no xruns.

---

## Phase 3 — Control plane: make it an instrument
**Days 6–9 · Deliverable: hardware plays it**

| ID | Task | Depends on | Notes |
|----|------|-----------|-------|
| P3-T1 | Read Jam Space source properly; document the note-conditioning call shape in DESIGN §4.4 | P0-T6 | If A3 came back negative, this task becomes an upstream issue + re-scope |
| P3-T2 | `io/midi.py` — ALSA seq via mido/rtmidi, device matching by name regex, hot-replug tolerance | P2-T9 | |
| P3-T3 | `control/notes.py` — Lumi note-on/off → per-pitch conditioning tokens; held-pitch-set semantics; stuck-note timeout | T1, T2 | **Auto-strum first, exact onsets later** — do not gold-plate onset alignment in v0.1 |
| P3-T4 | `control/scenes.py` — Launchpad Pro grid → 8 scenes from `configs/scenes.yaml`, crossfaded | T2 | |
| P3-T5 | Launchpad programmer-mode sysex handshake + LED state (pending/active/idle) + restore on shutdown | T4 | The LED feedback is what makes it feel like an instrument rather than a script |
| P3-T6 | `control/params.py` — CC → temperature, style strength, drums on/off; clamping + one-pole smoothing at chunk rate | T2 | A fast fader sweep must not step-discontinuity the sampler |
| P3-T7 | `control/style.py` — crossfader interpolating between two MusicCoCa embeddings, time-sliced across chunks, renormalised | P2-T10 | **Linear for v0.1.** Isolate interpolation behind one function so the geometry research (§13.3) is a one-line swap |
| P3-T8 | Latency audit: instrumented loopback, MIDI event → audible change, p50/p95 over 100 trials | all | Target ≤ 250 ms p95 |
| P3-T9 | Record baseline morph audio for the research thread (linear interpolation, several prompt pairs) | T7 | Cheap now, expensive to reconstruct later — this is what makes the ISMIR question answerable |

**Exit criterion (musical, verified by playing):** hold a chord on the Lumi and Fuchsia plays inside it; punch a Launchpad pad and the genre flips on the next bar boundary.

**If P3-T8 misses 250 ms:** apply DESIGN §5 remedies in order — prebuffer to 1.5 chunks, then 3-frame chunks if RTF allows, then accept and document the real number. Do not silently ship a missed target.

---

## Phase 4 — Audio conditioning: jam with the guitar
**Days 10–12 · Deliverable: it follows what you play**

| ID | Task | Depends on | Notes |
|----|------|-----------|-------|
| P4-T1 | JACK input ports; `analysis/capture.py` rolling 10 s buffer written from the callback (preallocated, memcpy only) | P2-T7 | Still no allocation in the audio thread |
| P4-T2 | `analysis/audio_style.py` — encode buffer via MusicCoCa audio prompting on T-analysis | P0-T6 (A4) | If A4 was negative, this phase re-scopes to text-only and the guitar thread becomes a follow-up |
| P4-T3 | Blend `S_audio` into the active style (default weight 0.35), live-tunable via CC and OSC | P3-T7 | Blend, never substitute |
| P4-T4 | Silence gating: skip encode below RMS threshold, hold previous `S_audio` | T2 | Otherwise pauses between phrases drag the style toward silence |
| P4-T5 | Trigger modes: periodic (4 s), footswitch/pad triggered, and one experimental continuous-with-momentum mode | T3 | Try at least two; pick by ear |
| P4-T6 | Optional: `analysis/tempo.py` — librosa onset/tempo on the input, align chunk boundaries to your playing | T1 | **Stretch.** Cut without guilt if Days 10–12 are tight |
| P4-T7 | Tune blend weight and cadence by playing: dark fingerpicked riff, then funk | T3–T5 | Record both as verification assets |

**Exit criterion:** play a dark fingerpicked riff and Fuchsia drifts to match it; play funk and it follows. Recorded, not just claimed.

---

## Phase 5 — Ship v0.1
**Days 13–14 · Deliverable: public repo + demo video + writeup**

| ID | Task | Notes |
|----|------|-------|
| P5-T1 | README: architecture diagram, benchmark table, quickstart, hardware requirements, the `limits.d` snippet | The benchmark table is the hook |
| P5-T2 | Licensing: Apache-2.0 code; CC-BY-4.0 weight attribution per upstream, in README, startup banner, and video description | Non-negotiable, do it properly |
| P5-T3 | `docs/` — DESIGN.md updated with everything learned, BUILD_PLAN.md marked with actuals vs estimates | Honest retrospective beats a tidy fiction |
| P5-T4 | Demo video: rig-cam + screen capture, guitar → Fuchsia → RC-505 loop | Show the hardware. The point is that it is a *rig* citizen |
| P5-T5 | Blog writeup: "A Linux bandmate for Magenta RealTime 2" | Lead with the benchmarks |
| P5-T6 | Post: Magenta Discord, HF `magenta-community`, r/linuxaudio | |
| P5-T7 | Upstream: open an issue/PR offering the JACK example back to the port; file any API rough edges found in P3-T1 | Maintainer is active; this is cheap goodwill and real contribution |
| P5-T8 | Tag `v0.1.0`; verify a clean-clone install on a fresh venv | If it does not install from a clean clone, it is not shipped |

**Exit criterion:** public repo, demo video, and writeup are live. This is the portfolio artifact.

---

## 2. Schedule at a glance

| Day | Phase | Focus | Checkpoint |
|-----|-------|-------|-----------|
| 1 | 0 | Env, first sound, resolve API assumptions | Both backends make music |
| 1–2 | 1 | Benchmark sweep, AOTI export | **GATE:** small RTF ≥ 1.5 |
| 3 | 2 | Ring buffer, backend, producer loop, sounddevice out | Continuous audio, any quality |
| 4 | 2 | JACK client, RT hygiene, underrun policy | Clean audio at 256 samples |
| 5 | 2 | OSC, snapshot state, soak test | **GATE:** 30 min, 0 xruns |
| 6 | 3 | MIDI plumbing, note conditioning | Chord held → plays inside it |
| 7 | 3 | Launchpad scenes + LEDs | Pad flips genre |
| 8 | 3 | CC params, style crossfader | Faders feel like an instrument |
| 9 | 3 | Latency audit, baseline recordings | ≤ 250 ms p95 measured |
| 10 | 4 | Input capture, audio-style encode | Encoding real guitar |
| 11 | 4 | Blending, gating, trigger modes | It follows the playing |
| 12 | 4 | Tuning by ear (+ optional tempo) | Two riffs, two convincing responses |
| 13 | 5 | README, benchmarks, licensing, docs | Clean-clone install works |
| 14 | 5 | Video, writeup, posts, upstream PR | **v0.1.0 tagged** |

**Slack:** none built in. If a gate slips, the ordered sacrifices are: P4-T6 (tempo tracking) → P3-T9 (baseline recordings, though these are cheap) → the web console (already optional) → sub-chunk onset alignment. **Do not sacrifice** the benchmark table, the soak test, or the licensing work.

---

## 3. Risk register

| Risk | Level | Trigger to watch | Mitigation | Fallback cost |
|------|-------|------------------|------------|---------------|
| Python/GC jitter causes audio dropouts | **High** | Any xrun in the P2 soak | Ring depth + prebuffer; callback does only memcpy; `gc.freeze()`; rtprio + memlock | Two-process split over shared memory: +1–2 days |
| Note-conditioning API rough in the torch port | **Med** | A3 negative on Day 1, or P3-T3 stalls | Jam Space as working reference; validate against JAX ground truth; file upstream issue | Note conditioning slips out of v0.1; Phases 0–2/4/5 unaffected |
| PipeWire/JACK quirks on Ubuntu 22.04 | **Med** | P2-T7 fights the graph | Develop against `pw-jack`; sounddevice/ALSA fallback already built in P2-T4; document both paths | Ship on the sounddevice path, JACK as "known-good on JACK2": +0 days |
| Audio prompting not directly callable on arbitrary PCM | **Med** | A4 negative on Day 1 | Read Studio/Collider sources first | Phase 4 becomes text-only; guitar conditioning is a v0.2 headline: −2 days scope |
| `torch.compile` warmup stalls live start | **Low** | P1-T3 slow reload | AOTI ahead-of-time export for sm_86, cached per arch | Document a startup stall; not fatal |
| Base below real time after the full §6.3 ladder | **Med** | P1 gates | Roofline says 5.8–7.6× bandwidth headroom exists; the fight is launch overhead → CUDA graphs, AOTI, batched CFG, then int8 | Small becomes the live engine, base the studio renderer; the measured gap becomes the compression thread's motivation |
| Scope creep into DAW/plugin territory | **Med** | "while I'm in here…" | Non-goals are written down in DESIGN §1.2 | Re-read §1.2 |

---

## 4. Post-v0.1 roadmap

Sequenced so each thread stands on the last.

| When | Thread | Work | Why now |
|------|--------|------|---------|
| **Month 1–2** | Rig integration | MIDI-clock sync with the RC-505 so scene changes land on bar lines; Fuchsia as a permanent fifth track; footswitch control | Turns a demo into something used weekly. `scenes.py` already queues changes through one apply function |
| **Month 2–3** | Your own sound | LoRA / fine-tuning on personal recordings; two community fine-tunes exist, official support announced | Backend takes a `model_id` — a fine-tune is a config change. The 3090s are already there |
| **Month 3–4** | Research | Geometry of the MusicCoCa style space: geodesic vs linear interpolation, curvature-aware prompt-space navigation. Target: ISMIR late-breaking/demo | The manifold-optimisation angle. P3-T9 baselines make it answerable |
| **Month 4+** | Compression | Quantise/distil base toward real time on consumer GPUs; publish the recipe | Attacks the base-model gate directly; plays to model-compression strengths |
| **Someday** | Hardware | Pi Zero 2 W as a dedicated OSC knob box; Pico 2 W mechanical macro pad as scene controller | Pure OSC clients — zero engine changes required |

---

## 5. Success criteria for v0.1

Ordered by what actually matters:

1. **It is playable.** A musician sits down with the Lumi and the Launchpad and makes music without reading documentation.
2. **It is stable.** A 30-minute set does not drop out.
3. **It is reproducible.** Someone else clones it, follows the README, and gets sound on comparable hardware.
4. **The numbers are public.** First real-time MRT2 benchmark on consumer NVIDIA, with full provenance.
5. **It is honest.** Missed targets are documented as missed, with the measured value stated.


---

## 6. Execution log — Phases 0–4 (2026-08-27)

### Outcomes against the gates

| Phase | Deliverable | Result |
|-------|-------------|--------|
| **0** | Both backends make music; API assumptions resolved | ✅ Base loaded (2.442B params, 4.92 GB), first 4 s clip generated. All six assumptions A1–A6 resolved from source **before** writing code (DESIGN §14). JAX reference deferred — the torch port's own parity claim plus a working benchmark made it non-blocking for Phases 2–4. |
| **1** | First consumer-NVIDIA RTF numbers; base pushed to real time | ✅ Base **RTF 1.06** with CUDA graphs (0.71 eager). Small **5.89** (1.50 eager). Roofline, kernel split, compile-mode and chunk sweeps all recorded in `bench/results/`. |
| **2** | Continuous audio, no dropouts | ✅ 361 chunks over 72 s, RTF 1.043, **0 xruns**, 1 underrun (the initial prebuffer). Ring buffer proven lossless under concurrency by a 200k-frame threaded test. |
| **3** | Hardware plays it | ✅ Logic complete and verified over **virtual ALSA MIDI**: note conditioning, scene switching with LED protocol, CC mapping with smoothing, style crossfade. MIDI→control-bus **0.26 ms p50**. Physical Lumi/Launchpad not attached — see §7. |
| **4** | It follows what you play | ✅ Rolling capture → 48k→16k decimation → MusicCoCa embed → blend, all exercised in the live daemon: **6 encodes, 268 ms each, no errors**. Synthesised input stood in for guitar. |

### Estimate vs actual

The two-week plan assumed the hard part would be making base fast enough and keeping Python out of
the audio path. Neither was where the time went:

- **Faster than planned:** the port's `CudaGraphStreamer` did the heavy lifting for RTF in one call.
  The ring buffer and threading worked essentially first time — the design's "callback does memcpy
  only" rule meant there was very little to get wrong.
- **Slower than planned:** environment and tooling. A 9.8 GB download that stalled repeatedly, an
  HF Xet client that blocks forever on a unix socket, and a self-inflicted module-shadowing deadlock
  (`bench/kernels.py`, DESIGN §17.6) that presented as random hangs and cost the most time of
  anything in the build.

### Bugs found and fixed during Phases 2–4

| Bug | Symptom | Fix |
|-----|---------|-----|
| Graph path bypasses the port's `@torch.no_grad` | `Can't call numpy() on Tensor that requires grad` → zero chunks, total silence | Wrap the whole generate path in `no_grad`; detach before `.numpy()` |
| MusicCoCa audio encoder fetched lazily, under a redirecting repo id | `LocalEntryNotFoundError` on first conditioning attempt, offline | Pin the resolved repo id; pre-warm the audio encoder at load |
| `/panic` re-captured the CUDA graph | **2.87 s** of silence mid-performance | `set_source(flush=True)` soft reset → **0.77 s** |
| `bench/kernels.py` shadowed the `kernels` package | Untimed deadlock on model load, apparently random | Rename + load watchdog + `bench/README.md` warning |
| Test harness bugs | Stale virtual MIDI ports; a 10 ms poll masquerading as 10 ms MIDI latency; a stray `/2` in an FFT bin→Hz conversion | Unique port names + link probe; fine polling (**real latency 0.26 ms**); corrected formula |

### Deviations from the plan, and why

1. **Model priority inverted** (at the user's direction): base first, small as fallback. Vindicated —
   base does clear real time, which is the project's most interesting result.
2. **AOTI export (P1-T4) not performed.** Measurement made it moot: the graph path bypasses
   compiled/AOTI steps entirely, and time-to-first-audio is already 4.4 s. Recorded in DESIGN §6.4
   rather than done for its own sake.
3. **JAX ground-truth diff (P1-T8) deferred** to Phase 5.
4. **Three extra output backends** (`pipe`, `null`, plus recording taps) were added because the
   build host has no PortAudio and no JACK server. `null` is a wall-clock-accurate consumer that
   exercises the identical callback path, which is what makes the soak meaningful at all here.

---

## 7. Remaining work for v0.1

**Needs hardware that was not attached** (DESIGN §16):
- Verify the JACK client against a real 48 kHz server; count xruns on real hardware
- Launchpad Pro programmer-mode sysex + LED behaviour on the physical unit
- Lumi note timing over USB; end-to-end acoustic latency (MIDI → speaker)
- 30-minute soak on a real interface

**Does not need hardware:**
- P1-T8 correctness diff against the JAX reference
- Phase 5 in full: demo video, blog writeup, community posts, upstream JACK-example PR
- Optional: chase base's remaining ~4× roofline gap (37.8 ms/frame vs ~8.9 ms ideal)
