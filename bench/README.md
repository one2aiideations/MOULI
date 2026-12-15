# Benchmarks

`run.py` starts a server, asks it the same things through the OpenAI-style chat API, and prints load time,
prefill time, decode speed and peak memory. It works for `mouli-serve` and for llama.cpp's `llama-server`, so the
two are measured the same way. Stdlib Python only. See the header of `run.py` for exactly what is measured.

```
python3 bench/run.py --server mouli --bin target/release/mouli-serve --model MODEL.gguf --label MOULI
python3 bench/run.py --server llama --bin /path/to/llama-server       --model MODEL.gguf --label "llama.cpp"
```

## Results

Machine: Intel Core i5-8350U (4 cores, 8 threads, AVX2, no AVX-512), 10 GB RAM, no GPU used. Llama-3.2-1B-Instruct
Q4_K_M, 8 threads, context 4096, one conversation at a time, temperature 0, median of 3 runs,
2026-12-14. The prefill prompt is about 480 tokens (the two servers' chat templates differ by a few tokens).

| Server | Load | Prefill (about 480 tokens) | Decode | Peak memory |
|---|---|---|---|---|
| MOULI (`mouli-serve`), 2026-12-16: worker-thread pool, row blocks, branch-free scale conversion (1 run) | 0.7 s | 13.7 s | 9.9 tokens/s | 916 MiB |
| MOULI before that: one-pass input rounding (default), with the faster Q6_K path and read-ahead (2 runs) | 0.8 s | 15.9 s | 8.6 tokens/s | 911 MiB |
| MOULI before that (one run of 3 earlier: 7.6 tokens/s) | 0.8 s | 15.9 s | 7.6 tokens/s | 911 MiB |
| MOULI with `MOULI_EXACT=1` (two passes) | 1.3 s | 26.8 s | 6.6 tokens/s | 911 MiB |
| llama.cpp b12628 | 2.2 s | 8.5 s | 14.3 tokens/s | 1513 MiB |

Read it plainly: MOULI uses about 40% less memory and loads faster, and is about 1.6 times as slow at reading a
prompt and about 30% slower at generating. A model's speed is limited by how fast the machine reads memory;
`mouli-serve fit` estimates that ceiling (about 11 tokens/s at 55% efficiency on this machine at 20 GB/s). llama.cpp
sits at it. Closing the gap is the main engine work.

Add your own machine's row with a pull request: run the harness for both servers and paste the output, with the CPU
model, RAM, and the commit or version of each server.
