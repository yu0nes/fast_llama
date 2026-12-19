# `fast_llama` (`fast_llama.h`)

A fast, single-header C11 LLM inference engine (`fast_llama.h`) built on top of `nn.h`, designed to run **Qwen4-35B-A3B** (3-bit GGUF, `qwen4exp` architecture — 56.38B total parameters with MoE + Per-Layer Embeddings) on CPU with RAM-aware NVMe streaming, outperforming `llama.cpp` on both prefill and decode on a laptop Ryzen 7 5825U.

This repository is a fork of [`basic_nn`](https://github.com/yu0nes/basic_nn) (`nn.h`), keeping the full `nn.h` CPU compute foundation, test suite, and MNIST tooling alongside the new LLM engine.

---

## Highlights

- **Single-header stb-style C11 engine**: `#define nn_core`, `#define FAST_LLAMA_IMPLEMENTATION`, `#include "fast_llama.h"`.
- **Zero-copy GGUF v3 loader**: Memory-maps model weights directly with `mmap` and opens in ~`86 ms` with `~5.0 GiB` peak RSS (comfortably inside a 14 GiB RAM laptop for a 27.66 GiB model).
- **RAM-aware NVMe streaming**:
  - **Zero-page-cache-pollution PLE (`pread`)**: Reads the 16 × 72-byte `Q4_0` rows of the 11.52 GB `per_layer_token_embd` table via `pread()` instead of polluting the OS page cache, keeping RAM available for dense weights and hot MoE experts.
  - **Overlapped expert prefetching**: Issues `madvise(MADV_WILLNEED)` on the 8 selected routed experts immediately after the router, overlapping NVMe I/O with the RAM-hot shared expert (`shexp`).
  - **Dynamic atomic work-stealing (`nnPoolRunDynamic`)**: Steals MoE tiles across physical cores pinned by `nn.h` so cores don't stall on uneven page-fault latencies.
- **AVX2 + FMA + F16C quantized kernels**: Direct SIMD dot products for all 9 dtypes used in `Qwen4-35B-A3B-Q3_K_M.gguf` (`F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`), with quantize-once `Q8_0`/`Q8_K` input reuse across sibling projections.
- **Full `qwen4exp` architecture**:
  - 4-stream **Hyper-Connections** (`hc_mix` / `hc_combine`) and final HC head mixer.
  - **PLE** 2/3-gram 64-bit XOR hashing (EOS reset) + signed-sqrt sigmoid gate + dilated causal depthwise conv1d (`k=4, d=3`).
  - **30 Gated DeltaNet** linear-attention layers with AVX2-vectorized recurrence and **sigmoid-gated** RMSNorm.
  - **10 Qwen Sparse Attention (QSA)** layers (16Q/2KV GQA, Q/K RMSNorm, partial RoPE-64, FP16 KV cache, 4-token pooled-key indexer, sigmoid output gate).
  - **8-of-256 MoE** + sigmoid-gated shared expert.
  - Optional **MTP** speculative decoding (`blk.40`, `--mtp`).
- **Built-in Qwen4 byte-level BPE tokenizer**: Loads directly from GGUF (`tokens`, `merges`, special tokens) with exact token-ID parity against `llama.cpp`.
- **Interactive multi-turn chat & profiling**: Live streaming REPL (`-i`) preserving KV/DeltaNet/PLE state across turns, with per-response `Prompt` / `Generation` / `Total` timings and a `--bench` component breakdown.

---

## Benchmarks (`fast_llama.h` vs `llama.cpp`)

Measured on **AMD Ryzen 7 5825U** (8 physical Zen 3 cores, AVX2 + FMA + F16C, **14 GiB RAM**, CPU-only, no discrete GPU) running **`Qwen4-35B-A3B-Q3_K_M.gguf`** (`27.66 GiB`, `56.38B` total parameters, `8` threads).

- **`llama.cpp`**: commit `075e6c7`, built Release with `-DGGML_NATIVE=ON -DGGML_LLAMAFILE=ON`.
- **`fast_llama`**: built with `-march=native -mtune=native -O3 -fno-math-errno -fno-trapping-math`.

| Engine | Prefill (`pp5`) | Decode (`tg8` / `tg12`) | Load Time | Peak RSS |
|---|---:|---:|---:|---:|
| **`llama.cpp` (`075e6c7`, Native+LLAMAFILE)** | 4.74 tok/s | 2.56 tok/s | — | — |
| **`fast_llama` (initial v1)** | 1.25 tok/s | 3.05 tok/s | 85.9 ms | 4,648 MB |
| **`fast_llama` (current)** | **8.35 tok/s** (**1.76× faster**) | **7.49 tok/s** (**2.93× faster**) | **85.8 ms** | **5,147 MB** |

Component breakdown for `fast_llama` (`pp5` + `tg12`):
`ple=0.015s` · `shexp=0.089s` · `qsa=0.171s` · `lmhead=0.237s` · `hc=0.245s` · `moe=0.577s` · `gdn=0.715s`.

**Correctness parity**:
- Tokenizer IDs match `llama.cpp` identically on test prompts (`9419 1814 11 1092 369 220 17 10 17 30`).
- Greedy decoding (`--temp 0`) on `"Hello"` matches `llama.cpp` token-for-token (`, I'm trying to use the "Add to Cart"`).

---

## Requirements

- Linux x86_64 CPU with AVX2 + FMA + F16C
- GCC or Clang (tested with GCC 13.3)
- `libopenblas-dev` (`cblas.h` and `-lopenblas`)
- `libm` and `pthread`
- Model: [`Qwen4-35B-A3B-Q3_K_M.gguf`](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF) placed at `models/Qwen4-35B-A3B-Q3_K_M.gguf` (gitignored)
- Optional (for side-by-side comparison): `llama.cpp` cloned and built in `llama.cpp/build/bin/` (gitignored)
- Optional (for `gui` target): Raylib (`./include` and `./lib/libraylib.a`)

---

## Quick Start

### 1. Build `fast_llama`

```bash
make fast_llama
```

### 2. Chat interactively (side-by-side with `llama.cpp`)

```bash
# fast_llama interactive multi-turn chat (shows Prompt / Generation / Total time after each reply)
make chat-fast

# llama.cpp interactive chat (shows Prompt / Generation t/s after each reply)
make chat-llama
```

Inside `fast_llama` chat, use `/reset` to clear context or `/exit` (or `Ctrl-D`) to quit.

### 3. Single-shot, benchmarking & ablation

```bash
# Single-shot prompt
./fast_llama -m models/Qwen4-35B-A3B-Q3_K_M.gguf -p "The capital of France is" -n 24 -c 512 -t 8 --temp 0

# Detailed benchmark + component breakdown + Peak RSS
./fast_llama -m models/Qwen4-35B-A3B-Q3_K_M.gguf -p "The capital of France is" -n 12 -c 512 -t 8 --temp 0 --bench

# Ablate RAM/NVMe optimizations
./fast_llama -m models/Qwen4-35B-A3B-Q3_K_M.gguf -p "The capital of France is" -n 12 -c 512 -t 8 --temp 0 --no-ple-pread --no-prefetch --no-warm-dense --bench

# Run optional MTP speculative decoding (blk.40)
./fast_llama -m models/Qwen4-35B-A3B-Q3_K_M.gguf -p "The capital of France is" -n 24 -c 512 -t 8 --temp 0 --mtp --bench

# Full comparison script vs llama.cpp
./bench/compare_llama.sh

# Compare directly with llama-bench
./llama.cpp/build/bin/llama-bench -m models/Qwen4-35B-A3B-Q3_K_M.gguf -t 8 -ngl 0 -p 5 -n 8 -r 1
```

### 4. Tests (no 28 GB model required)

```bash
make test             # nn.h ASan + UBSan (FP32)
make test-double      # nn.h ASan + UBSan (FP64)
make test-fast-llama  # fast_llama.h ASan + UBSan (quant kernels, dynamic pool, PLE hash, RoPE)
```

---

## CLI Options (`fast_llama`)

| Flag | Description |
|---|---|
| `-m <path>` | GGUF model path (defaults to `models/Qwen4-35B-A3B-Q3_K_M.gguf` if present) |
| `-i`, `--interactive` | Interactive multi-turn chat mode |
| `-p <text>` | Prompt text (single-shot mode) |
| `--chat` | Wrap `-p` in Qwen4 chat template (or enter REPL if no `-p`) |
| `--think` | Enable `<think>` reasoning block in chat template (default: off) |
| `--tokens <list>` | Comma-separated token IDs (bypass tokenizer) |
| `--tokenize` | Print token IDs for `-p` and exit |
| `-n <N>` | Max generated tokens (default: `64` single-shot, `512` interactive) |
| `-c <ctx>` | Max context length (default: `4096`) |
| `-t <threads>` | Thread count (default: detected physical cores) |
| `--temp <f>` | Sampling temperature (default: `0.0` greedy) |
| `--top-k <k>` | Top-K sampling (default: `40`) |
| `--top-p <p>` | Top-P sampling (default: `0.95`) |
| `--seed <u64>` | RNG seed (default: `42`) |
| `--mtp` | Enable MTP speculative decoding (`blk.40`) |
| `--bench` | Print detailed timing, component breakdown, and Peak RSS |
| `--no-timings` | Suppress end-of-response timing footer |
| `--dump-logits <f>` | Dump top-20 `(token_id, logit)` pairs of the first decode step |
| `--no-ple-pread` | Use `mmap` instead of `pread()` for the PLE table |
| `--no-prefetch` | Disable `madvise(MADV_WILLNEED)` expert prefetching |
| `--no-warm-dense` | Disable `madvise(MADV_WILLNEED)` on dense weights at load |

### Sample Multi-Turn Chat Output

```text
fast_llama chat | model=models/Qwen4-35B-A3B-Q3_K_M.gguf | threads=8 | ctx=512 | load=81ms | temp=0.00
Commands: /reset to clear context, /exit (or Ctrl-D) to quit.

> What is the capital of France?
The capital of France is **Paris**.

It serves as the country's primary political, economic, and cultural center,
[ Prompt: 6.6 t/s (17 tok, 2.59s) | Generation: 6.6 t/s (24 tok, 3.65s) | Total: 6.24s ]

> What about Germany?
The capital of Germany is **Berlin**.

It is the country's largest city and serves as the seat of government,
[ Prompt: 7.8 t/s (15 tok, 1.94s) | Generation: 6.7 t/s (24 tok, 3.59s) | Total: 5.53s ]
```

---

## Project Structure

| File | Description |
|---|---|
| `fast_llama.h` | Single-header C11 LLM inference engine (`qwen4exp`, GGUF v3 loader, BPE tokenizer, AVX2+FMA quant kernels, RAM/NVMe streaming, MTP) |
| `fast_llama.c` | CLI driver with interactive multi-turn chat, single-shot generation, timings, and `--bench` profiler |
| `nn.h` | Single-header CPU neural network foundation (aligned arena, pinned thread pool, dynamic work-stealing `nnPoolRunDynamic`, AVX2+FMA vector ops, MLP engine) |
| `tests/test_fast_llama.c` | ASan/UBSan unit tests for `nn.h` Layer 1 additions, all 9 quantized kernels, PLE hashing, and partial RoPE |
| `bench/compare_llama.sh` | Reproducible head-to-head comparison script (`fast_llama` vs `llama.cpp`) |
| `tests/test_nn.c` | ASan/UBSan unit tests for `nn.h` |
| `bench/bench_nn.c` | `nn.h` throughput, GFLOPS, and thread-scaling benchmark suite |
| `bench/bench_pytorch.py` | Matching PyTorch benchmark script for `nn.h` |
| `mnist.h`, `mnist_trainer.c`, `mnist_tester.c`, `gui.c` | Bundled MNIST tooling & Raylib GUI from `nn.h` |
| `Makefile` | Build, test, benchmark, and chat targets (`fast_llama`, `chat-fast`, `chat-llama`, `test-fast-llama`, `compare-llama`) |

---

## Origin, Inspiration & AI Assistance

This project started as a fork of [`basic_nn`](https://github.com/yu0nes/basic_nn) (`nn.h`), originally inspired by [Tsoding's neural networks in C series](https://www.youtube.com/playlist?list=PLpM-Dvs8t0VZPZKggcql-MmjaBdZKeDMw). It was then evolved into `fast_llama` to push single-header C CPU inference on modern hybrid MoE models (`Qwen4-35B-A3B`).

AI assistance was used for parts of the repository, including the `fast_llama.h`/`fast_llama.c` implementation, AVX2+FMA optimizations, bug fixes, tests, benchmark scripts, and documentation.

---

## License

This project is licensed under the [MIT License](LICENSE).
