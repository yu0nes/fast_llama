# `fast_llama` (`fast_llama.h`)

A single-header C11 CPU inference engine (`fast_llama.h` on top of `nn.h`) for **Qwen4-35B-A3B** (3-bit GGUF, `qwen4exp` architecture — 56.38B total params, MoE + Per-Layer Embeddings) with RAM-aware NVMe streaming. Includes a standalone `web/` chat UI with a live toggle between `fast_llama` and `llama.cpp`.

Fork of [`basic_nn`](https://github.com/yu0nes/basic_nn) focused on LLM inference.

---

## Benchmarks (`fast_llama` vs `llama.cpp`)

**Hardware & model**: AMD Ryzen 7 5825U (8 physical Zen 3 cores, AVX2 + FMA + F16C, **14 GiB RAM**, CPU-only), `Qwen4-35B-A3B-Q3_K_M.gguf` (`27.66 GiB`, `8` threads).

- **`llama.cpp`**: commit `075e6c7`, Release (`-DGGML_NATIVE=ON -DGGML_LLAMAFILE=ON`).
- **`fast_llama`**: `-march=native -mtune=native -O3 -fno-math-errno -fno-trapping-math`.

| Engine | Prefill (`pp5`) | Decode (`tg8` / `tg12`) | Load Time | Peak RSS |
|---|---:|---:|---:|---:|
| **`llama.cpp` (`075e6c7`, Native+LLAMAFILE)** | 4.74 tok/s | 2.56 tok/s | — | — |
| **`fast_llama` (initial v1)** | 1.25 tok/s | 3.05 tok/s | 85.9 ms | 4,648 MB |
| **`fast_llama` (current)** | **16.88 tok/s** (**3.56× faster**) | **8.78 tok/s** (**3.43× faster**) | **98.8 ms** | **5,132 MB** |

Component breakdown (`pp5` + `tg12`): `ple=0.011s` · `shexp=0.069s` · `qsa=0.133s` · `hc=0.203s` · `lmhead=0.261s` · `moe=0.345s` · `gdn=0.570s`.

Server comparison (33-token chat prompt via `web/gateway.py`): `fast_server` **29.1 t/s** prefill / **7.9 t/s** decode / **0.5s** load vs `llama-server` **9.8 t/s** prefill / **5.7 t/s** decode / **6.0s** load.

**Correctness parity**:
- BPE token IDs match `llama.cpp` identically on test prompts (`9419 1814 11 1092 369 220 17 10 17 30`).
- Greedy decoding (`--temp 0`) on `"Hello"` matches `llama.cpp` token-for-token (`, I'm trying to use the "Add to Cart"`).

---

## Highlights

- **Single-header stb-style C11 engine**: `#define nn_core`, `#define FAST_LLAMA_IMPLEMENTATION`, `#include "fast_llama.h"`. Zero-copy `mmap` GGUF v3 loader (`~99 ms` open, `~5.1 GiB` peak RSS for a `27.66 GiB` model).
- **AVX2 + FMA + F16C quantized kernels**: Direct SIMD dot products for `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, with 4-row blocked GEMV, multi-RHS batched prefill (`FL_MAX_BATCH=32`), fused multi-projection barriers (`flMatMulMulti`), and quantize-once `Q8_0`/`Q8_K` input reuse.
- **RAM-aware NVMe streaming**: `pread()` lookups on the 11.52 GB PLE table (zero page-cache pollution), hot-expert `madvise(MADV_WILLNEED)` prefetching overlapped with the shared expert, ring-buffer conv states, and dynamic atomic work-stealing (`nnPoolRunDynamic`).
- **Full `qwen4exp` architecture**: 4-stream Hyper-Connections, PLE 2/3-gram hashing + dilated causal conv1d, 30 Gated DeltaNet layers, 10 QSA layers (16Q/2KV GQA, partial RoPE-64, FP16 KV cache, pooled-key indexer), 8-of-256 MoE + shared expert, and optional MTP speculative decoding (`blk.40` with `Q4_0` draft LM head & O(1) shadow-state rollback).
- **Tokenizer, CLI & Web UI**: Built-in Qwen4 byte-level BPE tokenizer, streaming multi-turn CLI (`-i`), and standalone OpenAI-compatible `web/` chat UI.

---

## Requirements

- Linux x86_64 CPU with AVX2 + FMA + F16C
- GCC or Clang (tested with GCC 13.3)
- `libopenblas-dev` (`cblas.h`, `-lopenblas`), `libm`, `pthread`
- Python 3 (stdlib only, for `web/gateway.py`)
- Model: [`Qwen4-35B-A3B-Q3_K_M.gguf`](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF) at `models/Qwen4-35B-A3B-Q3_K_M.gguf` (gitignored)
- Optional: `llama.cpp` built in `llama.cpp/build/bin/` for side-by-side comparison (gitignored)

---

## Quick Start

### Web Chat UI

```bash
make -C web                  # build web/fast_server
make -C web llama-server     # optional: build llama.cpp's server for the toggle
python3 web/gateway.py       # serve UI at http://127.0.0.1:8080
```

### CLI Build & Interactive Chat

```bash
make
make chat-fast               # fast_llama REPL (/reset to clear, /exit or Ctrl-D to quit)
make chat-llama              # llama.cpp REPL
```

### Single-Shot, Benchmarks & Tests

```bash
# Single-shot generation
./fast_llama -m models/Qwen4-35B-A3B-Q3_K_M.gguf -p "The capital of France is" -n 24 -c 512 -t 8 --temp 0

# Benchmark + component breakdown + Peak RSS
./fast_llama -m models/Qwen4-35B-A3B-Q3_K_M.gguf -p "The capital of France is" -n 12 -c 512 -t 8 --temp 0 --bench

# Optional MTP speculative decoding
./fast_llama -m models/Qwen4-35B-A3B-Q3_K_M.gguf -p "The capital of France is" -n 24 -c 512 -t 8 --temp 0 --mtp --bench

# Ablate RAM/NVMe optimizations
./fast_llama -m models/Qwen4-35B-A3B-Q3_K_M.gguf -p "The capital of France is" -n 12 -c 512 -t 8 --temp 0 --no-ple-pread --no-prefetch --no-warm-dense --bench

# Head-to-head comparison script vs llama.cpp
./bench/compare_llama.sh

# Unit tests (no 28 GB model required)
make test                    # nn.h ASan + UBSan (FP32)
make test-double             # nn.h ASan + UBSan (FP64)
make test-fast-llama         # fast_llama.h ASan + UBSan (quant kernels, pool, PLE hash, RoPE)
```

---

## Web Interface (`web/`)

Standalone UI that leaves `fast_llama.h`, `nn.h`, and `fast_llama.c` untouched (see [`web/README.md`](web/README.md) for details):

- **`web/fast_server.c`**: OpenAI-compatible HTTP server (`/health`, `/props`, `/v1/models`, `/v1/chat/completions`, `/abort`, `/reset`) with SSE streaming, `prompt_progress`, `timings`, full sampler controls, stop strings, and longest-common-prefix KV/recurrent-state snapshots.
- **`web/gateway.py`**: Stdlib-only proxy that serves the static UI and switches between `fast_llama` and `llama.cpp` one backend at a time (to stay within 14 GiB RAM).
- **`web/index.html`, `style.css`, `app.js`**: Vanilla HTML/CSS/JS chat UI (dark/light theme, conversation sidebar with search/export/import, native Qwen4 reasoning effort `off`/`low`/`high`/`xhigh`, thinking budget, add/edit/regenerate/fork history, live prefill bar, Generation & Engine settings drawers, and a Logs modal).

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

---

## Project Structure

| Path | Description |
|---|---|
| `fast_llama.h` | Single-header C11 LLM engine (`qwen4exp`, GGUF v3 loader, BPE tokenizer, AVX2+FMA kernels, NVMe streaming, MTP) |
| `fast_llama.c` | CLI driver for interactive chat, single-shot generation, and `--bench` profiling |
| `nn.h` | Single-header CPU compute foundation (aligned arena, pinned thread pool, `nnPoolRunDynamic`, AVX2+FMA ops) |
| `web/` | Standalone web chat UI (`fast_server.c`, `gateway.py`, `index.html`, `style.css`, `app.js`, `Makefile`, `README.md`) |
| `tests/test_fast_llama.c` | ASan/UBSan tests for quant kernels, dynamic pool, PLE hashing, and partial RoPE |
| `tests/test_nn.c` | ASan/UBSan tests for `nn.h` |
| `bench/compare_llama.sh` | Head-to-head comparison script (`fast_llama` vs `llama.cpp`) |
| `Makefile` | Build, test, benchmark, and chat targets |

---

## Origin & License

Forked from [`basic_nn`](https://github.com/yu0nes/basic_nn) (`nn.h`), originally inspired by [Tsoding's neural networks in C series](https://www.youtube.com/playlist?list=PLpM-Dvs8t0VZPZKggcql-MmjaBdZKeDMw). AI assistance was used for parts of the codebase, optimizations, tests, web UI, and docs.

Licensed under the [MIT License](LICENSE).
