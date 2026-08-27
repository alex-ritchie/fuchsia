"""Does compile_steps() stack with the CUDA graph?

The graph removes launch overhead; torch.compile fuses the many small
elementwise ops (norms, RoPE, residuals) that a batch-1 decode is full of.
They attack different costs, so they should compose. Testing that.
"""
import time, sys, torch, numpy as np
from transformers import AutoModel

MODE = sys.argv[1] if len(sys.argv) > 1 else "compile_graph"
CHUNK = int(sys.argv[2]) if len(sys.argv) > 2 else 5

m = AutoModel.from_pretrained("magenta-community/magenta-realtime-2",
                              trust_remote_code=True, dtype=torch.bfloat16).to("cuda").eval()
m.load_processor()

t0 = time.perf_counter()
if MODE in ("compile", "compile_graph"):
    m.compile_steps()
prep = time.perf_counter() - t0

style = "techno, driving, analog"
if MODE in ("compile_graph", "graph"):
    t0 = time.perf_counter()
    st = m.make_cudagraph_streamer(style=style, temperature=1.3, top_k=40, seed=0)
    dec = m.init_decode_state()
    cap = time.perf_counter() - t0
    def chunk_once():
        toks = [st.step() for _ in range(CHUNK)]
        return m.decode_stream(torch.cat(toks, dim=1), dec)
else:
    cap = 0.0
    state = {"s": None}
    def chunk_once():
        a, state["s"] = m.generate(style=style, frames=CHUNK, state=state["s"])
        return a

t0 = time.perf_counter()
for _ in range(25):          # warmup (also triggers compile)
    chunk_once()
warm = time.perf_counter() - t0

lat = []
t0 = time.perf_counter()
n = 0
while time.perf_counter() - t0 < 20:
    c0 = time.perf_counter(); chunk_once(); lat.append((time.perf_counter()-c0)*1000); n += 1
wall = time.perf_counter() - t0
secs = n * CHUNK * 0.04
lat = np.array(lat)
print(f"MODE={MODE:<14} chunk={CHUNK:<3} prep={prep:5.1f}s capture={cap:5.1f}s warm={warm:5.1f}s")
print(f"   RTF={secs/wall:.2f}  call_median={np.median(lat):.1f}ms p95={np.percentile(lat,95):.1f}ms "
      f"per_frame={np.median(lat)/CHUNK:.1f}ms  vram={torch.cuda.max_memory_allocated()/1e9:.1f}GB")
