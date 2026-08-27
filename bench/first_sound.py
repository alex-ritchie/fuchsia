"""P0-T3 — load a model and make the first sound. Base first."""
import argparse, time, pathlib, torch, soundfile as sf
from transformers import AutoModel

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="magenta-community/magenta-realtime-2")
ap.add_argument("--frames", type=int, default=100)      # 100 * 40ms = 4 s
ap.add_argument("--style", default="lo-fi hip hop, mellow, warm tape")
ap.add_argument("--out", default="docs/verification/p0-first-clips/base.wav")
a = ap.parse_args()

t0 = time.perf_counter()
model = AutoModel.from_pretrained(a.model, trust_remote_code=True,
                                  dtype=torch.bfloat16).to("cuda").eval()
t_load = time.perf_counter() - t0
print(f"[load] {a.model} in {t_load:.1f}s")
print(f"[params] {sum(p.numel() for p in model.parameters())/1e9:.3f}B")
print(f"[vram]  {torch.cuda.memory_allocated()/1e9:.2f} GB allocated")

t0 = time.perf_counter()
model.load_processor()
print(f"[processor] {time.perf_counter()-t0:.1f}s")

t0 = time.perf_counter()
audio, state = model.generate(style=a.style, frames=a.frames)
dt = time.perf_counter() - t0
secs = a.frames * 0.04
print(f"[gen] {a.frames} frames = {secs:.1f}s audio in {dt:.2f}s  -> RTF {secs/dt:.2f}")
print(f"[audio] shape={audio.shape} dtype={audio.dtype} "
      f"peak={abs(audio).max():.3f} rms={(audio**2).mean()**0.5:.4f}")
print(f"[vram]  peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB")

p = pathlib.Path(a.out); p.parent.mkdir(parents=True, exist_ok=True)
sf.write(p, audio, 48000)
print(f"[wrote] {p} ({p.stat().st_size/1e6:.1f} MB)")
