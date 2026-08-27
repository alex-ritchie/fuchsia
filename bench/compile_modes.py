"""Chunk shapes in streaming decode are FIXED (batch 1, seq 1). dynamic=True
forbids the specialisation that fuses a batch-1 decode. Try the alternatives.
"""
import time, sys, torch, numpy as np
from transformers import AutoModel
import torch._dynamo as dynamo
dynamo.config.cache_size_limit = 64

VARIANT = sys.argv[1]; CHUNK = 5
m = AutoModel.from_pretrained("magenta-community/magenta-realtime-2",
                              trust_remote_code=True, dtype=torch.bfloat16).to("cuda").eval()
m.load_processor()
style = "techno, driving, analog"

t0 = time.perf_counter()
if VARIANT == "dyn_true":       m.compile_steps(dynamic=True)
elif VARIANT == "dyn_false":    m.compile_steps(dynamic=False)
elif VARIANT == "dyn_false_ro": m.compile_steps(dynamic=False, mode="reduce-overhead")
elif VARIANT == "dyn_false_ma": m.compile_steps(dynamic=False, mode="max-autotune")
prep = time.perf_counter()-t0

state = {"s": None}
def once():
    a, state["s"] = m.generate(style=style, frames=CHUNK, state=state["s"])
    return a

t0=time.perf_counter()
for _ in range(30): once()
warm=time.perf_counter()-t0
lat=[]; t0=time.perf_counter(); n=0
while time.perf_counter()-t0 < 20:
    c0=time.perf_counter(); once(); lat.append((time.perf_counter()-c0)*1000); n+=1
wall=time.perf_counter()-t0; lat=np.array(lat)
print(f"RESULT {VARIANT:<14} prep={prep:5.1f}s warm={warm:6.1f}s "
      f"RTF={n*CHUNK*0.04/wall:.2f} per_frame={np.median(lat)/CHUNK:.1f}ms")
