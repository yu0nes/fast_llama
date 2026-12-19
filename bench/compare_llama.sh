#!/usr/bin/env bash
set -euo pipefail

MODEL="${1:-models/Qwen4-35B-A3B-Q3_K_M.gguf}"
THREADS="${THREADS:-8}"
CTX="${CTX:-4096}"
N_GEN="${N_GEN:-32}"
PROMPT="${PROMPT:-Explain in one short sentence what a neural network is.}"

LLAMA_COMP="llama.cpp/build/bin/llama-completion"
LLAMA_BENCH="llama.cpp/build/bin/llama-bench"
LLAMA_TOK="llama.cpp/build/bin/llama-tokenize"
FAST_LLAMA="./fast_llama"

if [[ ! -f "$MODEL" ]]; then
  echo "ERROR: Model not found at $MODEL"
  exit 1
fi
if [[ ! -x "$FAST_LLAMA" ]]; then
  make fast_llama
fi

echo "================================================================"
echo "  Head-to-Head Comparison: fast_llama.h vs llama.cpp"
echo "  Model:   $MODEL"
echo "  Threads: $THREADS | Context: $CTX | Gen: $N_GEN tokens"
echo "================================================================"

echo ""
echo "[1/4] Tokenizer check"
if [[ -x "$LLAMA_TOK" ]]; then
  echo "  llama.cpp:   $("$LLAMA_TOK" -m "$MODEL" -p "$PROMPT" --ids 2>/dev/null | tr '\n' ' ')"
fi
echo "  fast_llama:  $("$FAST_LLAMA" -m "$MODEL" --tokenize -p "$PROMPT")"

echo ""
echo "[2/4] fast_llama.h (default: ple_pread + expert prefetch + warm_dense)"
"$FAST_LLAMA" -m "$MODEL" -p "$PROMPT" -n "$N_GEN" -c "$CTX" -t "$THREADS" --temp 0 --bench

echo ""
echo "[3/4] fast_llama.h (ablation: --no-ple-pread --no-prefetch --no-warm-dense)"
"$FAST_LLAMA" -m "$MODEL" -p "$PROMPT" -n "$N_GEN" -c "$CTX" -t "$THREADS" --temp 0 --no-ple-pread --no-prefetch --no-warm-dense --bench

echo ""
echo "[4/4] llama.cpp benchmark (CPU, -t $THREADS, -ngl 0)"
if [[ -x "$LLAMA_BENCH" ]]; then
  "$LLAMA_BENCH" -m "$MODEL" -t "$THREADS" -ngl 0 -p 32 -n "$N_GEN" -r 1
fi

if [[ -x "$LLAMA_COMP" ]]; then
  echo ""
  echo "=== Standalone Greedy Output Check ==="
  echo "--- llama.cpp ---"
  "$LLAMA_COMP" -m "$MODEL" -p "$PROMPT" -n "$N_GEN" -c "$CTX" -t "$THREADS" -ngl 0 --temp 0 --no-display-prompt 2>/dev/null || true
  echo ""
  echo "--- fast_llama ---"
  "$FAST_LLAMA" -m "$MODEL" -p "$PROMPT" -n "$N_GEN" -c "$CTX" -t "$THREADS" --temp 0
fi

echo ""
echo "=== Copy-paste commands to test manually ==="
echo "  ./fast_llama -m $MODEL -p \"$PROMPT\" -n $N_GEN -t $THREADS --temp 0 --bench"
echo "  ./fast_llama -m $MODEL -p \"$PROMPT\" -n $N_GEN -t $THREADS --temp 0 --mtp --bench"
echo "  ./llama.cpp/build/bin/llama-completion -m $MODEL -p \"$PROMPT\" -n $N_GEN -t $THREADS -ngl 0 --temp 0"
echo "  ./llama.cpp/build/bin/llama-bench -m $MODEL -t $THREADS -ngl 0 -p 128 -n 32"
