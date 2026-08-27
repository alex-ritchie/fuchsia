# Benchmarks

Run everything through `bench/run.sh` (bounded + retried), with `.env.sh` sourced.

```bash
. .venv/bin/activate && . ./.env.sh
bench/run.sh bench/rtf.py --modes eager cudagraph --chunks 5 25
```

## Gotchas paid for in blood

1. **Never name a file in this directory `kernels.py`.** `transformers.is_kernels_available()`
   calls `import_module("kernels")`; a script run from `bench/` puts this directory on
   `sys.path`, so that resolves to the local file. If that file loads a model at import
   time you get a recursive model load and a silent, timeout-free deadlock (every thread
   in `futex_do_wait`, 0% CPU). Same applies to `transformers.py`, `torch.py`, `datasets.py`.
2. **`HF_HUB_DISABLE_XET=1`** — see `.env.sh`. Xet can block forever on a unix socket.
3. **Gather subprocess/shell facts before touching CUDA** in any harness (see `rtf.py:provenance`).
4. The load watchdog (`FUCHSIA_LOAD_WATCHDOG`, default 90 s) turns a hang into a
   traceback plus a non-zero exit, which is what made gotcha #1 findable at all.
