#define nn_core
#define FAST_LLAMA_IMPLEMENTATION
#include "fast_llama.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void usage(const char *prog) {
  fprintf(stderr,
    "Usage: %s [-m <model.gguf>] [options]\n"
    "  -m <path>         GGUF model path (default: models/Qwen4-35B-A3B-Q3_K_M.gguf)\n"
    "  -i, --interactive Interactive multi-turn chat mode\n"
    "  -p <text>         Prompt text (single-shot mode)\n"
    "  --chat            Wrap prompt in Qwen4 chat template (or start REPL if no -p)\n"
    "  --think           Enable <think> reasoning block in chat template (default: off)\n"
    "  --tokens <list>   Comma-separated token IDs (bypass tokenizer)\n"
    "  --tokenize        Print token IDs for -p and exit\n"
    "  -n <N>            Tokens to generate (default: 64 single-shot, 512 interactive)\n"
    "  -c <ctx>          Max context length (default: 4096)\n"
    "  -t <threads>      Thread count (default: physical cores)\n"
    "  --temp <f>        Temperature (default: 0.0 greedy)\n"
    "  --top-k <k>       Top-K sampling (default: 40)\n"
    "  --top-p <p>       Top-P sampling (default: 0.95)\n"
    "  --seed <u64>      RNG seed (default: 42)\n"
    "  --mtp             Enable MTP speculative decoding (blk.40)\n"
    "  --bench           Print detailed timing & Peak RSS summary\n"
    "  --no-timings      Suppress end-of-response timing footer\n"
    "  --dump-logits <f> Dump top-20 (token_id, logit) of first decode step\n"
    "  --no-ple-pread    Use mmap instead of pread() for PLE table\n"
    "  --no-prefetch     Disable madvise(MADV_WILLNEED) expert prefetch\n"
    "  --no-warm-dense   Disable madvise(MADV_WILLNEED) on dense weights at load\n",
    prog);
}

static int parse_tokens_csv(const char *csv, int32_t *out, int max_n) {
  int n = 0;
  const char *p = csv;
  while (*p && n < max_n) {
    char *end = NULL;
    long v = strtol(p, &end, 10);
    if (end == p) break;
    out[n++] = (int32_t)v;
    p = end;
    while (*p == ',' || *p == ' ') p++;
  }
  return n;
}

static void dump_top_logits(const float *logits, uint32_t vocab, const char *path) {
  FILE *f = fopen(path, "w");
  if (!f) return;
  const int K = 20;
  int32_t ids[20];
  float vals[20];
  for (int i = 0; i < K; i++) { ids[i] = -1; vals[i] = -FLT_MAX; }
  for (uint32_t i = 0; i < vocab; i++) {
    float v = logits[i];
    if (v <= vals[K - 1]) continue;
    int j = K - 1;
    while (j > 0 && vals[j - 1] < v) {
      vals[j] = vals[j - 1]; ids[j] = ids[j - 1]; j--;
    }
    vals[j] = v; ids[j] = (int32_t)i;
  }
  for (int i = 0; i < K; i++) fprintf(f, "%d %.6f\n", ids[i], vals[i]);
  fclose(f);
}

static double peak_rss_mb(void) {
  struct rusage ru;
  if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
  return (double)ru.ru_maxrss / 1024.0;
}

static inline bool is_stop_tok(const flModel *m, int32_t tok) {
  return tok == m->hp.eos_token_id || tok == m->hp.ple_eos_token_id;
}

static void print_timings(int n_prompt, double prefill_s, int n_gen, double decode_s) {
  double pp_tps = prefill_s > 0.0 ? (double)n_prompt / prefill_s : 0.0;
  double tg_tps = decode_s > 0.0 ? (double)n_gen / decode_s : 0.0;
  double total_s = prefill_s + decode_s;
  printf("\n[ Prompt: %.1f t/s (%d tok, %.2fs) | Generation: %.1f t/s (%d tok, %.2fs) | Total: %.2fs ]\n",
         pp_tps, n_prompt, prefill_s, tg_tps, n_gen, decode_s, total_s);
  fflush(stdout);
}

int main(int argc, char **argv) {
  const char *model_path = NULL;
  const char *prompt = NULL;
  const char *tokens_csv = NULL;
  const char *dump_path = NULL;
  bool chat = false, interactive = false, think = false;
  bool tokenize_only = false, bench = false, enable_mtp = false;
  bool show_timings = true;
  bool use_ple_pread = true, prefetch_experts = true, warm_dense = true;
  bool fast_lmhead = true;
  bool n_gen_explicit = false;
  int n_gen = 64;
  uint32_t max_ctx = 4096;
  uint32_t n_threads = 0;
  flSampleParams sp = { .temp = 0.0f, .top_k = 40, .top_p = 0.95f, .seed = 42 };

  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) model_path = argv[++i];
    else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) prompt = argv[++i];
    else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) tokens_csv = argv[++i];
    else if (strcmp(argv[i], "--dump-logits") == 0 && i + 1 < argc) dump_path = argv[++i];
    else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) { n_gen = atoi(argv[++i]); n_gen_explicit = true; }
    else if (strcmp(argv[i], "-c") == 0 && i + 1 < argc) max_ctx = (uint32_t)atoi(argv[++i]);
    else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) n_threads = (uint32_t)atoi(argv[++i]);
    else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) sp.temp = (float)atof(argv[++i]);
    else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) sp.top_k = atoi(argv[++i]);
    else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) sp.top_p = (float)atof(argv[++i]);
    else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) sp.seed = strtoull(argv[++i], NULL, 10);
    else if (strcmp(argv[i], "-i") == 0 || strcmp(argv[i], "--interactive") == 0) interactive = true;
    else if (strcmp(argv[i], "--chat") == 0) chat = true;
    else if (strcmp(argv[i], "--think") == 0) think = true;
    else if (strcmp(argv[i], "--tokenize") == 0) tokenize_only = true;
    else if (strcmp(argv[i], "--bench") == 0) bench = true;
    else if (strcmp(argv[i], "--no-timings") == 0) show_timings = false;
    else if (strcmp(argv[i], "--mtp") == 0) enable_mtp = true;
    else if (strcmp(argv[i], "--no-ple-pread") == 0) use_ple_pread = false;
    else if (strcmp(argv[i], "--no-prefetch") == 0) prefetch_experts = false;
    else if (strcmp(argv[i], "--no-warm-dense") == 0) warm_dense = false;
    else if (strcmp(argv[i], "--exact-lmhead") == 0) fast_lmhead = false;
    else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) { usage(argv[0]); return 0; }
    else { fprintf(stderr, "Unknown option: %s\n", argv[i]); usage(argv[0]); return 1; }
  }

  if (!model_path) {
    const char *def_model = "models/Qwen4-35B-A3B-Q3_K_M.gguf";
    if (access(def_model, R_OK) == 0) model_path = def_model;
    else { usage(argv[0]); return 1; }
  }
  if (chat && !prompt && !tokens_csv && !tokenize_only) interactive = true;
  if (interactive && !n_gen_explicit) n_gen = 512;
  nnSeed(sp.seed);

  double t0, t1;
  flModel model;
  getT(&t0);
  if (!flModelLoad(&model, model_path, use_ple_pread, prefetch_experts, warm_dense)) {
    return 1;
  }
  model.fast_lmhead = fast_lmhead;
  getT(&t1);
  double load_ms = (t1 - t0) * 1000.0;

  if (tokenize_only) {
    int32_t prompt_ids[4096];
    const char *text = prompt ? prompt : "";
    int n_prompt = flTokenize(&model.tok, text, prompt_ids, 4096);
    for (int i = 0; i < n_prompt; i++) printf("%s%d", i ? " " : "", prompt_ids[i]);
    printf("\n");
    flModelFree(&model);
    return 0;
  }

  flContext ctx;
  if (!flCtxInit(&ctx, &model, max_ctx, n_threads, enable_mtp)) {
    flModelFree(&model);
    return 1;
  }
  ctx.stats.load_ms = load_ms;

  /* Interactive multi-turn chat REPL */
  if (interactive) {
    printf("fast_llama chat | model=%s | threads=%u | ctx=%u | load=%.0fms | temp=%.2f\n",
           model_path, ctx.n_threads, max_ctx, load_ms, sp.temp);
    printf("Commands: /reset to clear context, /exit (or Ctrl-D) to quit.\n");
    fflush(stdout);

    char line[4096];
    char turn_buf[8192];
    int32_t turn_ids[4096];
    char piece[256];
    int turn = 0;

    for (;;) {
      printf("\n> ");
      fflush(stdout);
      if (!fgets(line, sizeof(line), stdin)) { printf("\n"); break; }
      size_t len = strlen(line);
      while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
      if (len == 0) continue;
      if (strcmp(line, "/exit") == 0 || strcmp(line, "/quit") == 0) break;
      if (strcmp(line, "/reset") == 0) {
        flCtxReset(&ctx);
        turn = 0;
        printf("[Context reset]\n");
        continue;
      }

      const char *think_tag = think ? "<think>\n" : "<think></think>";
      if (turn == 0) {
        snprintf(turn_buf, sizeof(turn_buf),
                 "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s", line, think_tag);
      } else {
        snprintf(turn_buf, sizeof(turn_buf),
                 "\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s", line, think_tag);
      }
      int n_ids = flTokenize(&model.tok, turn_buf, turn_ids, 4096);
      if (n_ids <= 0) continue;

      double tp0, tp1, td0, td1;
      getT(&tp0);
      if (!flForward(&ctx, turn_ids, (uint32_t)n_ids)) {
        printf("\n[Context full — use /reset to start a new chat]\n");
        continue;
      }
      getT(&tp1);
      double prefill_s = tp1 - tp0;

      int32_t next_tok = flSample(ctx.logits, model.hp.n_vocab, &sp);
      int generated = 0;
      getT(&td0);
      while (generated < n_gen) {
        if (is_stop_tok(&model, next_tok)) {
          (void)flForward(&ctx, &next_tok, 1);
          break;
        }
        size_t pl = flDetokenize(&model.tok, next_tok, piece, sizeof(piece));
        if (pl > 0) { fwrite(piece, 1, pl, stdout); fflush(stdout); }
        generated++;
        if (generated >= n_gen) {
          int32_t eos_tok = model.hp.eos_token_id;
          (void)flForward(&ctx, &eos_tok, 1);
          break;
        }
        if (ctx.enable_mtp) {
          int32_t draft = flMtpDraft(&ctx, next_tok);
          int32_t out2[2] = {0, 0};
          int n_acc = flMtpStep(&ctx, next_tok, draft, &sp, out2);
          if (n_acc == 0) break;
          next_tok = out2[0];
          if (n_acc == 2 && generated < n_gen && !is_stop_tok(&model, draft)) {
            size_t pl2 = flDetokenize(&model.tok, draft, piece, sizeof(piece));
            if (pl2 > 0) { fwrite(piece, 1, pl2, stdout); fflush(stdout); }
            generated++;
            next_tok = out2[1];
          }
        } else {
          if (!flForward(&ctx, &next_tok, 1)) break;
          next_tok = flSample(ctx.logits, model.hp.n_vocab, &sp);
        }
      }
      getT(&td1);
      double decode_s = td1 - td0;
      if (show_timings) print_timings(n_ids, prefill_s, generated, decode_s);
      else { printf("\n"); fflush(stdout); }
      turn++;
    }

    flCtxFree(&ctx);
    flModelFree(&model);
    return 0;
  }

  /* Single-shot mode */
  int32_t prompt_ids[4096];
  int n_prompt = 0;
  if (tokens_csv) {
    n_prompt = parse_tokens_csv(tokens_csv, prompt_ids, 4096);
  } else if (prompt) {
    char *wrapped = NULL;
    const char *text = prompt;
    if (chat) {
      size_t sz = strlen(prompt) + 128;
      wrapped = (char *)malloc(sz);
      const char *think_tag = think ? "<think>\n" : "<think></think>";
      snprintf(wrapped, sz, "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s", prompt, think_tag);
      text = wrapped;
    }
    n_prompt = flTokenize(&model.tok, text, prompt_ids, 4096);
    free(wrapped);
  } else {
    prompt_ids[0] = model.hp.eos_token_id;
    n_prompt = 1;
  }

  /* Prefill */
  double tp0, tp1;
  getT(&tp0);
  if (!flForward(&ctx, prompt_ids, (uint32_t)n_prompt)) {
    flCtxFree(&ctx); flModelFree(&model); return 1;
  }
  getT(&tp1);
  ctx.stats.prefill_ms = (tp1 - tp0) * 1000.0;
  ctx.stats.prefill_tokens = (size_t)n_prompt;
  ctx.stats.ttft_ms = ctx.stats.prefill_ms;

  if (dump_path) dump_top_logits(ctx.logits, model.hp.n_vocab, dump_path);

  /* Decode loop */
  int32_t next_tok = flSample(ctx.logits, model.hp.n_vocab, &sp);
  char piece[256];
  int generated = 0;
  double td0, td1;
  getT(&td0);
  while (generated < n_gen) {
    if (is_stop_tok(&model, next_tok)) break;
    size_t pl = flDetokenize(&model.tok, next_tok, piece, sizeof(piece));
    if (pl > 0 && !bench) { fwrite(piece, 1, pl, stdout); fflush(stdout); }
    generated++;
    if (generated >= n_gen) break;

    if (ctx.enable_mtp) {
      int32_t draft = flMtpDraft(&ctx, next_tok);
      int32_t out2[2] = {0, 0};
      int n_acc = flMtpStep(&ctx, next_tok, draft, &sp, out2);
      if (n_acc == 0) break;
      next_tok = out2[0];
      if (n_acc == 2 && generated < n_gen && !is_stop_tok(&model, draft)) {
        size_t pl2 = flDetokenize(&model.tok, draft, piece, sizeof(piece));
        if (pl2 > 0 && !bench) { fwrite(piece, 1, pl2, stdout); fflush(stdout); }
        generated++;
        next_tok = out2[1];
      }
    } else {
      if (!flForward(&ctx, &next_tok, 1)) break;
      next_tok = flSample(ctx.logits, model.hp.n_vocab, &sp);
    }
  }
  getT(&td1);
  ctx.stats.decode_ms = (td1 - td0) * 1000.0;
  ctx.stats.decode_tokens = (size_t)generated;

  if (!bench) {
    if (show_timings) print_timings(n_prompt, ctx.stats.prefill_ms / 1000.0, generated, ctx.stats.decode_ms / 1000.0);
    else printf("\n");
  } else {
    double pp_tps = ctx.stats.prefill_ms > 0 ? (double)ctx.stats.prefill_tokens * 1000.0 / ctx.stats.prefill_ms : 0.0;
    double tg_tps = ctx.stats.decode_ms > 0 ? (double)ctx.stats.decode_tokens * 1000.0 / ctx.stats.decode_ms : 0.0;
    printf("=== fast_llama benchmark ===\n");
    printf("  model:          %s\n", model_path);
    printf("  threads:        %u\n", ctx.n_threads);
    printf("  ple_pread:      %s\n", ctx.use_ple_pread ? "on" : "off");
    printf("  prefetch:       %s\n", ctx.prefetch_experts ? "on" : "off");
    printf("  warm_dense:     %s\n", model.warm_dense ? "on" : "off");
    printf("  fast_lmhead:    %s\n", model.fast_lmhead ? "on" : "off");
    printf("  mtp:            %s\n", ctx.enable_mtp ? "on" : "off");
    printf("  load_ms:        %.1f ms\n", ctx.stats.load_ms);
    printf("  ttft_ms:        %.1f ms\n", ctx.stats.ttft_ms);
    printf("  prefill:        %zu tok in %.1f ms (%.2f tok/s)\n",
           ctx.stats.prefill_tokens, ctx.stats.prefill_ms, pp_tps);
    printf("  decode:         %zu tok in %.1f ms (%.2f tok/s)\n",
           ctx.stats.decode_tokens, ctx.stats.decode_ms, tg_tps);
    printf("  peak_rss_mb:    %.1f MB\n", peak_rss_mb());
    printf("  breakdown (s):  ple=%.3f hc=%.3f gdn=%.3f qsa=%.3f shexp=%.3f moe=%.3f lmhead=%.3f\n",
           ctx.stats.t_ple, ctx.stats.t_hc, ctx.stats.t_gdn, ctx.stats.t_qsa,
           ctx.stats.t_shexp, ctx.stats.t_moe, ctx.stats.t_lmhead);
    if (ctx.enable_mtp && ctx.stats.mtp_drafts > 0) {
      printf("  mtp_accept:     %zu/%zu (%.1f%%)\n",
             ctx.stats.mtp_accepts, ctx.stats.mtp_drafts,
             100.0 * (double)ctx.stats.mtp_accepts / (double)ctx.stats.mtp_drafts);
    }
  }

  flCtxFree(&ctx);
  flModelFree(&model);
  return 0;
}
