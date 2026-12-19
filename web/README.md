# `web/` — Chat UI for `fast_llama` & `llama.cpp`

A standalone, zero-dependency web chat interface that lets you toggle between your `fast_llama.h` engine and `llama.cpp`, edit/add conversation history directly, tune all model & sampling settings, and switch Qwen4's native reasoning effort (`off` / `low` / `high` / `xhigh`).

Nothing in the main framework (`fast_llama.h`, `nn.h`, `fast_llama.c`) is modified.

## Quick Start

```bash
# 1. Build the OpenAI-compatible HTTP wrapper for fast_llama.h
make -C web

# (Optional) Build llama.cpp's server for the llama.cpp toggle
make -C web llama-server

# 2. Start the gateway + static UI
python3 web/gateway.py
```

Open **http://127.0.0.1:8080** in your browser.

## Architecture

- **`fast_server.c` (`web/fast_server`)**: Minimal OpenAI-compatible HTTP server wrapping the public `fast_llama.h` API.
  - Endpoints: `/health`, `/props`, `/v1/models`, `/v1/chat/completions` (SSE streaming + `prompt_progress` + `timings`), `/abort`, `/reset`.
  - Features: Qwen4 chat template with native `reasoning_effort` (`off`, `low`, `high`, `xhigh`), `reasoning_budget_tokens` (+ optional `reasoning_budget_message`), `reasoning_content` / `content` streaming split, full sampler (`temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty`, `repeat_last_n`, `presence_penalty`, `frequency_penalty`, `seed`), stop strings, and longest-common-prefix KV/recurrent-state snapshots.
- **`gateway.py`**: Stdlib-only Python server that serves the static UI (`index.html`, `style.css`, `app.js`), manages starting/stopping the two backends under `/api/*` (only one runs at a time to fit inside 14 GiB RAM), and proxies `/v1/*` with SSE streaming.
- **`index.html`, `style.css`, `app.js`**: Vanilla HTML/CSS/ES6 JS chat UI (dark/light theme, conversation sidebar with search/export/import, inline message editor, role-aware **Add to History**, regenerate, fork, live prefill progress bar, collapsible thinking accordion, per-message speed badges, Generation & Engine settings drawers, and a live Logs modal).

## Reasoning Effort (No Header Changes)

Qwen4's GGUF chat template supports `reasoning_effort` natively (`off`, `low`, `high`, `xhigh`) via:

```text
<|im_start|>system
Reasoning effort is set to <effort>.<|im_end|>
```

Both backends honor `reasoning_effort` and `reasoning_budget_tokens` out of the box:
- `fast_server.c` renders the exact Qwen4 template and forces `</think>` (with optional `reasoning_budget_message`) when the thinking budget is hit.
- `llama-server` runs with `--jinja --reasoning-format deepseek`, extracting `<think>...</think>` into `delta.reasoning_content` to match `fast_server`.
