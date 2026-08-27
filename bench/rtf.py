"""P1 — real-time factor harness.

Measures steady-state RTF across {model} x {step mode} x {chunk size}.
RTF = audio_seconds_generated / wall_clock_seconds, warmup excluded.

Every result carries provenance (GPU, driver, torch, commit) so published
numbers are traceable -- see BUILD_PLAN "Working conventions".
"""
from __future__ import annotations

import argparse, json, os, platform, subprocess, time, pathlib
import numpy as np
import torch
from transformers import AutoModel

FRAME_S = 0.04


def provenance() -> dict:
    """Gather shell facts BEFORE touching CUDA.

    Forking a subprocess after the CUDA context is initialised can deadlock
    the child (observed here: the harness hung indefinitely after printing
    this very dict). So every subprocess call happens first, and CUDA is
    queried only once forking is done.
    """
    def sh(c):
        try:
            return subprocess.run(c, shell=True, capture_output=True,
                                  text=True, timeout=20).stdout.strip()
        except Exception:
            return "?"

    driver = sh("nvidia-smi --query-gpu=driver_version --format=csv,noheader")
    os_name = sh(". /etc/os-release && echo $PRETTY_NAME")
    commit = sh("git rev-parse --short HEAD") or "uncommitted"

    return {                                   # CUDA touched only below here
        "gpu": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "driver": driver,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "os": os_name,
        "commit": commit,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def load(model_id, mode, aoti_dir=None):
    print(f"  [load] {model_id} ...", flush=True)
    m = AutoModel.from_pretrained(model_id, trust_remote_code=True,
                                  dtype=torch.bfloat16).to("cuda").eval()
    print("  [load] weights ok, processor ...", flush=True)
    m.load_processor()
    print("  [load] processor ok", flush=True)
    t0 = time.perf_counter()
    if mode == "compile":
        m.compile_steps()
    elif mode == "aoti":
        if not aoti_dir or not pathlib.Path(aoti_dir).exists():
            raise SystemExit(f"aoti dir missing: {aoti_dir} (run --export-aoti first)")
        m.load_aoti(aoti_dir)
    return m, time.perf_counter() - t0


def bench_generate(m, chunk, style, warmup_s, measure_s):
    """Baseline path: model.generate() with threaded state."""
    state = None
    # warmup
    t_end = time.perf_counter() + warmup_s
    while time.perf_counter() < t_end:
        _, state = m.generate(style=style, frames=chunk, state=state)
    # measure
    calls, frames, lat = 0, 0, []
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < measure_s:
        c0 = time.perf_counter()
        _, state = m.generate(style=style, frames=chunk, state=state)
        lat.append((time.perf_counter() - c0) * 1000)
        calls += 1; frames += chunk
    wall = time.perf_counter() - t0
    return frames, wall, lat


def bench_cudagraph(m, chunk, style, warmup_s, measure_s):
    """CUDA-graph path: one capture, then replay per frame."""
    t_cap = time.perf_counter()
    st = m.make_cudagraph_streamer(style=style, temperature=1.3, top_k=40, seed=0)
    dec = m.init_decode_state()
    capture_s = time.perf_counter() - t_cap

    def chunk_once():
        toks = [st.step() for _ in range(chunk)]
        return m.decode_stream(torch.cat(toks, dim=1), dec)

    t_end = time.perf_counter() + warmup_s
    while time.perf_counter() < t_end:
        chunk_once()
    calls, frames, lat = 0, 0, []
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < measure_s:
        c0 = time.perf_counter()
        chunk_once()
        lat.append((time.perf_counter() - c0) * 1000)
        calls += 1; frames += chunk
    wall = time.perf_counter() - t0
    try:
        st.close()
    except Exception:
        pass
    return frames, wall, lat, capture_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",
                    default=["magenta-community/magenta-realtime-2"])
    ap.add_argument("--modes", nargs="+", default=["eager", "cudagraph"])
    ap.add_argument("--chunks", nargs="+", type=int, default=[5, 10, 25])
    ap.add_argument("--warmup", type=float, default=6.0)
    ap.add_argument("--measure", type=float, default=25.0)
    ap.add_argument("--style", default="techno, driving, analog")
    ap.add_argument("--aoti-dir", default="aoti")
    ap.add_argument("--export-aoti", action="store_true")
    ap.add_argument("--out", default="bench/results/rtf.json")
    a = ap.parse_args()

    prov = provenance()
    print(json.dumps(prov, indent=2))
    rows = []

    for model_id in a.models:
        short = model_id.split("/")[-1]
        for mode in a.modes:
            # cudagraph composes with the *loaded* step impl; eager/compile/aoti
            # select that impl. "cudagraph" alone means eager steps + graph.
            load_mode = "eager" if mode == "cudagraph" else mode
            aoti_dir = f"{a.aoti_dir}/{short}"
            try:
                m, prep_s = load(model_id, load_mode, aoti_dir)
            except SystemExit as e:
                print(f"  !! {short}/{mode}: {e}"); continue

            if a.export_aoti and mode == "eager":
                pathlib.Path(aoti_dir).mkdir(parents=True, exist_ok=True)
                t0 = time.perf_counter()
                m.export_aoti(aoti_dir)
                print(f"  [aoti] exported {short} in {time.perf_counter()-t0:.0f}s -> {aoti_dir}")

            for chunk in a.chunks:
                torch.cuda.reset_peak_memory_stats()
                cap = 0.0
                try:
                    if mode == "cudagraph":
                        frames, wall, lat, cap = bench_cudagraph(
                            m, chunk, a.style, a.warmup, a.measure)
                    else:
                        frames, wall, lat = bench_generate(
                            m, chunk, a.style, a.warmup, a.measure)
                except Exception as e:
                    print(f"  !! {short}/{mode}/chunk{chunk}: {type(e).__name__}: {e}")
                    continue
                secs = frames * FRAME_S
                lat = np.array(lat)
                row = {
                    "model": short, "mode": mode, "chunk_frames": chunk,
                    "chunk_ms": chunk * FRAME_S * 1000,
                    "rtf_mean": secs / wall,
                    "rtf_p95_worst": (chunk * FRAME_S * 1000) / float(np.percentile(lat, 95)),
                    "call_ms_median": float(np.median(lat)),
                    "call_ms_p95": float(np.percentile(lat, 95)),
                    "prep_s": round(prep_s, 1), "capture_s": round(cap, 1),
                    "vram_peak_gb": torch.cuda.max_memory_allocated() / 1e9,
                    "calls": len(lat),
                }
                rows.append(row)
                flag = "OK " if row["rtf_mean"] >= 1.0 else "-- "
                print(f"  {flag}{short:<26} {mode:<10} chunk={chunk:<3} "
                      f"RTF={row['rtf_mean']:.2f}  call={row['call_ms_median']:.0f}ms "
                      f"(p95 {row['call_ms_p95']:.0f})  vram={row['vram_peak_gb']:.1f}GB")
            del m
            torch.cuda.empty_cache()

    out = pathlib.Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"provenance": prov, "results": rows}, indent=2))
    print(f"\n[wrote] {out}  ({len(rows)} rows)")


if __name__ == "__main__":
    main()
