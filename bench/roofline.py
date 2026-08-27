"""What bandwidth can this GPU actually reach, and where is the model losing it?"""
import time, torch, numpy as np
torch.cuda.init()

def bw(fn, bytes_moved, iters=200):
    for _ in range(20): fn()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    dt = (time.perf_counter()-t0)/iters
    return bytes_moved/dt/1e9, dt*1000

print("=== achievable bandwidth (batch-1 GEMV, the decode regime) ===")
for (M,K) in [(3072,3072),(8192,3072),(3072,8192),(1024,1024),(4096,1024)]:
    for dt_ in (torch.bfloat16,):
        W = torch.randn(M,K,device="cuda",dtype=dt_)
        x = torch.randn(1,K,device="cuda",dtype=dt_)
        g,ms = bw(lambda: torch.nn.functional.linear(x,W), W.numel()*2)
        print(f"  linear[{M:>5}x{K:<5}] b=1  {g:6.0f} GB/s  {ms:.3f} ms")
    W = torch.randn(M,K,device="cuda",dtype=torch.bfloat16)
    x = torch.randn(8,K,device="cuda",dtype=torch.bfloat16)
    g,ms = bw(lambda: torch.nn.functional.linear(x,W), W.numel()*2)
    print(f"  linear[{M:>5}x{K:<5}] b=8  {g:6.0f} GB/s  {ms:.3f} ms")

print("\n=== pure read bandwidth ===")
big = torch.empty(2_000_000_000//2, device="cuda", dtype=torch.bfloat16)
g,ms = bw(lambda: big.sum(), big.numel()*2, iters=50)
print(f"  sum over {big.numel()*2/1e9:.1f} GB: {g:.0f} GB/s")
