"""Kernel-level breakdown of one frame. Where do the 37.8 ms go?

NOTE ON THE FILENAME: this file must NOT be called `kernels.py`. Scripts run
from this directory put it on sys.path, and `transformers.is_kernels_available()`
does `import_module("kernels")` -- which would import *this* file, which loads
a 2.4B model at import time, from inside a model load. That deadlocks every
thread in futex_do_wait with no timeout. Cost us an afternoon; don't rename it back.
"""
import torch, numpy as np
from transformers import AutoModel
from torch.profiler import profile, ProfilerActivity

m = AutoModel.from_pretrained("magenta-community/magenta-realtime-2",
                              trust_remote_code=True, dtype=torch.bfloat16).to("cuda").eval()
m.load_processor()
state = None
for _ in range(6):
    _, state = m.generate(style="techno", frames=1, state=state)

with profile(activities=[ProfilerActivity.CUDA], record_shapes=False) as prof:
    for _ in range(10):
        _, state = m.generate(style="techno", frames=1, state=state)
    torch.cuda.synchronize()

ka = prof.key_averages()
tot = sum(e.self_device_time_total for e in ka)
print(f"total CUDA self time / 10 frames = {tot/1000:.1f} ms  ({tot/1000/10:.2f} ms per frame)\n")
print(f"{'kernel':<58}{'self ms':>9}{'%':>7}{'calls':>8}{'us/call':>9}")
rows = sorted(ka, key=lambda e: -e.self_device_time_total)[:18]
for e in rows:
    if e.self_device_time_total <= 0: continue
    print(f"{e.key[:56]:<58}{e.self_device_time_total/1000:>9.1f}"
          f"{e.self_device_time_total/tot*100:>6.1f}%{e.count:>8}"
          f"{e.self_device_time_total/max(e.count,1):>9.1f}")
n_launch = sum(e.count for e in ka if e.self_device_time_total > 0)
print(f"\nkernel launches per frame: {n_launch/10:.0f}")
