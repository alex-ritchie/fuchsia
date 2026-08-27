"""Where does a chunk actually go? Depthformer steps vs codec decode.

The CUDA graph only captures the per-frame depthformer step. If the codec
decode is a large share, graphing the steps can never deliver its headline
speedup -- and the next lever is the codec, not the transformer.
"""
import time, torch, numpy as np
from transformers import AutoModel

m = AutoModel.from_pretrained("magenta-community/magenta-realtime-2",
                              trust_remote_code=True, dtype=torch.bfloat16).to("cuda").eval()
m.load_processor()
st = m.make_cudagraph_streamer(style="techno, driving, analog", temperature=1.3, top_k=40, seed=0)
dec = m.init_decode_state()

def sync(): torch.cuda.synchronize()

CHUNK = 5
for _ in range(20):                                  # warmup
    toks = [st.step() for _ in range(CHUNK)]
    m.decode_stream(torch.cat(toks, dim=1), dec)

step_ms, dec_ms = [], []
for _ in range(60):
    sync(); t0 = time.perf_counter()
    toks = [st.step() for _ in range(CHUNK)]
    sync(); t1 = time.perf_counter()
    m.decode_stream(torch.cat(toks, dim=1), dec)
    sync(); t2 = time.perf_counter()
    step_ms.append((t1-t0)*1000); dec_ms.append((t2-t1)*1000)

s, d = np.median(step_ms), np.median(dec_ms)
audio_ms = CHUNK*40
print(f"chunk={CHUNK} frames ({audio_ms} ms audio)")
print(f"  depthformer steps : {s:7.1f} ms  ({s/(s+d)*100:.0f}%)   per-frame {s/CHUNK:.1f} ms")
print(f"  codec decode      : {d:7.1f} ms  ({d/(s+d)*100:.0f}%)")
print(f"  total             : {s+d:7.1f} ms  -> RTF {audio_ms/(s+d):.2f}")
print(f"  RTF if decode were free: {audio_ms/s:.2f}")
print(f"  RTF if steps were free : {audio_ms/d:.2f}")
