<!-- generated from bench/results/*.json -->

| Model | Mode | Chunk | Audio/call | RTF | Call median | Call p95 | VRAM peak |
|---|---|---|---|---|---|---|---|
| magenta-realtime-2 | cudagraph | 5 | 200 ms | **1.06** | 189 ms | 190 ms | 9.9 GB |
| magenta-realtime-2 | cudagraph | 25 | 1000 ms | **1.07** | 939 ms | 939 ms | 9.8 GB |
| magenta-realtime-2 | eager | 5 | 200 ms | 0.71 | 283 ms | 287 ms | 5.5 GB |
| magenta-realtime-2 | eager | 25 | 1000 ms | 0.73 | 1369 ms | 1374 ms | 5.6 GB |
| magenta-realtime-2-small | cudagraph | 5 | 200 ms | **5.89** | 34 ms | 34 ms | 17.3 GB |
| magenta-realtime-2-small | cudagraph | 25 | 1000 ms | **6.20** | 161 ms | 162 ms | 17.0 GB |
| magenta-realtime-2-small | eager | 5 | 200 ms | **1.50** | 133 ms | 136 ms | 1.1 GB |
| magenta-realtime-2-small | eager | 25 | 1000 ms | **1.62** | 617 ms | 628 ms | 1.2 GB |

Host: NVIDIA GeForce RTX 3090 Ti (sm_86), driver 595.84, torch 2.13.0+cu132, Ubuntu 26.04.1 LTS, bf16.
