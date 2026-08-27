"""`python -m fuchsia` -- run the daemon with a live status line."""
from __future__ import annotations

import argparse, signal, sys, time

from .daemon import Fuchsia, load_config


def main() -> int:
    ap = argparse.ArgumentParser(prog="fuchsia")
    ap.add_argument("-c", "--config", default="configs/rig.yaml")
    ap.add_argument("--model", help="override engine.model")
    ap.add_argument("--frames", type=int, help="override engine.frames_per_call")
    ap.add_argument("--backend", choices=["sounddevice", "jack", "pipe", "null"])
    ap.add_argument("--virtual-midi", action="store_true",
                    help="open virtual ALSA MIDI ports when no controller is attached")
    ap.add_argument("--seconds", type=float, default=0.0, help="0 = run until Ctrl-C")
    a = ap.parse_args()

    cfg = load_config(a.config)
    if a.model:   cfg["engine"]["model"] = a.model
    if a.frames:  cfg["engine"]["frames_per_call"] = a.frames
    if a.backend: cfg["audio"]["backend"] = a.backend

    f = Fuchsia(cfg)
    print(f"[fuchsia] loading {cfg['engine']['model']} "
          f"({cfg['engine']['step_mode']}, {cfg['engine']['frames_per_call']} frames/call)")
    f.build()
    for w in f.warnings:
        print(f"[warn] {w}")
    print(f"[fuchsia] model loaded in {f.backend.load_seconds:.1f}s, "
          f"{f.backend.param_count/1e9:.2f}B params")

    f.attach_midi(virtual=a.virtual_midi)
    for mi in f.midi_in:
        print(f"[midi] {mi.port_name}")

    stop = {"v": False}
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("v", True))

    f.start()
    print(f"[fuchsia] running. OSC on {cfg['control'].get('osc_port', 9000)}. Ctrl-C to stop.")
    t0 = time.perf_counter()
    try:
        while not stop["v"]:
            time.sleep(1.0)
            m = f.metrics()
            el = time.perf_counter() - t0
            sys.stdout.write(
                f"\r[{el:6.0f}s] RTF {m['rtf']:.2f}  gen {m['gen_ms_median']:.0f}ms  "
                f"ring {m['ring_fill']*100:3.0f}%  xrun {m['xruns']}  "
                f"under {m['out_underruns']}  scene {m['scene']}   ")
            sys.stdout.flush()
            if a.seconds and el >= a.seconds:
                break
    finally:
        print("\n[fuchsia] stopping…")
        f.stop()
        m = f.metrics()
        print(f"[final] chunks={m['chunks']} RTF={m['rtf']:.2f} "
              f"xruns={m['xruns']} underruns={m['out_underruns']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
