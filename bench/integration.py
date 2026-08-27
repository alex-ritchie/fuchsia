"""Phases 2-4 end to end, on the real model.

Runs the daemon, then drives it the way a player would: scene changes over
OSC, held chords over virtual MIDI, and instrument audio fed into the
conditioning path. Records the output and reports whether each stage actually
changed the sound.

Stand-ins used here, stated plainly (DESIGN §16):
  * output    -> ClockedNullOut / PipeOut, because no interface is attached
  * MIDI      -> virtual ALSA ports, because no Lumi/Launchpad is attached
  * guitar    -> synthesised material, because nothing is plugged in
"""
from __future__ import annotations

import argparse, json, time, pathlib
import numpy as np

from fuchsia.daemon import Fuchsia, load_config

SR = 48000


def synth(kind: str, secs: float) -> np.ndarray:
    """Two inputs with clearly different spectral character."""
    t = np.arange(int(secs * SR)) / SR
    if kind == "dark":              # low fingerpicked-ish arpeggio
        f = [82.4, 110.0, 146.8, 110.0]
        x = sum(0.25 * np.sin(2 * np.pi * fr * t + i)
                * (0.5 + 0.5 * np.sin(2 * np.pi * 1.5 * t))
                for i, fr in enumerate(f))
    else:                           # bright funk-ish comp
        f = [440.0, 587.3, 880.0, 1174.7]
        x = sum(0.18 * np.sin(2 * np.pi * fr * t)
                * (np.sin(2 * np.pi * 4 * t) > 0)
                for fr in f)
    x = (x / max(np.abs(x).max(), 1e-6) * 0.4).astype(np.float32)
    return np.stack([x, x], axis=1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/rig.yaml")
    ap.add_argument("--model", default=None)
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--backend", default="null")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--out", default="docs/verification/integration")
    a = ap.parse_args()

    cfg = load_config(a.config)
    cfg["audio"]["backend"] = a.backend
    cfg["analysis"]["enabled"] = True
    if a.model:  cfg["engine"]["model"] = a.model
    if a.frames: cfg["engine"]["frames_per_call"] = a.frames

    f = Fuchsia(cfg)
    print(f"[build] {cfg['engine']['model']} step={cfg['engine']['step_mode']} "
          f"frames={cfg['engine']['frames_per_call']}", flush=True)
    f.build()
    for w in f.warnings:
        print(f"[warn] {w}", flush=True)
    f.attach_midi(virtual=True)
    for mi in f.midi_in:
        print(f"[midi] {mi.port_name}", flush=True)

    t_start = time.perf_counter()
    f.start()
    print(f"[start] first audio after {time.perf_counter()-t_start:.1f}s "
          f"(includes CUDA-graph capture)", flush=True)
    f.out.record(a.seconds + 5)

    events = []
    def mark(label):
        events.append((round(time.perf_counter() - t0, 2), label))
        print(f"  [{events[-1][0]:6.2f}s] {label}", flush=True)

    t0 = time.perf_counter()
    seg = a.seconds / 6.0

    # 1. baseline
    mark("baseline: default style")
    time.sleep(seg)

    # 2. scene change over OSC (Phase 3)
    f.scenes.press(2)                       # techno
    mark("scene -> techno (crossfade)")
    time.sleep(seg)

    # 3. held chord over virtual MIDI (Phase 3)
    for pitch in (48, 55, 63, 67):          # Cm-ish voicing
        f.notes.note_on(pitch, 100)
    f.bus.update(notes=f.notes.held)
    mark(f"chord held: {f.notes.held}")
    time.sleep(seg)

    # 4. audio conditioning, dark (Phase 4)
    f.style.audio_blend = 0.5
    for blk in np.array_split(synth("dark", 4.0), 750):
        f.feed_input(blk)
    f.analysis.trigger()
    mark("guitar in: dark riff, blend 0.5")
    time.sleep(seg)

    # 5. audio conditioning, bright
    for blk in np.array_split(synth("bright", 4.0), 750):
        f.feed_input(blk)
    f.analysis.trigger()
    mark("guitar in: bright funk")
    time.sleep(seg)

    # 6. release + panic recovery
    f.notes.all_off(); f.bus.update(notes=f.notes.held)
    f.bus.panic()
    mark("notes off + /panic (state reset)")
    time.sleep(seg)

    m = f.metrics()
    audio = f.out.recorded().copy()
    f.stop()

    outdir = pathlib.Path(a.out); outdir.mkdir(parents=True, exist_ok=True)
    try:
        import soundfile as sf
        sf.write(outdir / "integration.wav", audio, SR)
    except Exception as e:
        print(f"[warn] wav write failed: {e}")

    # Did the sound actually change at each stage?
    print("\n=== output analysis (per stage) ===")
    seg_n = int(seg * SR)
    stages = []
    for i, (_, label) in enumerate(events):
        s = audio[i * seg_n:(i + 1) * seg_n]
        if len(s) < SR // 2:
            continue
        rms = float(np.sqrt(np.mean(s ** 2)))
        spec = np.abs(np.fft.rfft(s[:, 0]))
        centroid = float((np.arange(len(spec)) * spec).sum() / max(spec.sum(), 1e-9))
        centroid_hz = centroid * (SR / 2) / len(spec)
        stages.append({"label": label, "rms": round(rms, 4),
                       "centroid_hz": round(centroid_hz, 1)})
        print(f"  {label:<38} rms={rms:.4f}  centroid={centroid_hz:7.1f} Hz")

    silent = sum(1 for s in stages if s["rms"] < 1e-4)
    print(f"\n=== metrics ===")
    print(json.dumps(m, indent=2, default=str))
    print(f"\nRTF {m['rtf']:.2f} | xruns {m['xruns']} | underruns {m['out_underruns']} "
          f"| write-stalls {m.get('write_stalls', 0)} | silent stages {silent}/{len(stages)}")
    (outdir / "integration.json").write_text(
        json.dumps({"metrics": m, "stages": stages, "events": events},
                   indent=2, default=str))
    print(f"[wrote] {outdir}/integration.wav + integration.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
