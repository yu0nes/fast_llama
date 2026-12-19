/*
 * fast_server.c — OpenAI-compatible HTTP server for fast_llama.h
 *
 * Lives in web/ and only *uses* the public fast_llama.h / nn.h API (plus reads
 * a few flContext fields to snapshot the recurrent state). Nothing in the main
 * framework is modified.
 *
 * Endpoints:
 *   GET  /health                 -> {"status":"ok"} once the model is loaded (503 while loading)
 *   GET  /props, /v1/models      -> model / runtime info
 *   POST /v1/chat/completions    -> OpenAI chat completions (stream or not), llama.cpp-style
 *                                   "timings" + "prompt_progress" extensions
 *   POST /abort                  -> abort the running generation
 *   POST /reset                  -> drop KV cache + snapshots
 *
 * Features implemented here (no header changes):
 *   - Qwen4 chat template incl. native "reasoning effort" (off / low / high / xhigh)
 *   - thinking budget (force </think> after N reasoning tokens)
 *   - reasoning_content / content split in the stream
 *   - full sampler: temperature, top_k, top_p, min_p, repeat/presence/frequency penalty, seed
 *   - stop strings
 *   - prompt cache: longest-common-prefix reuse + recurrent-state snapshots so
 *     regenerate / edit-last-message don't have to re-prefill the whole chat
 */
#define nn_core
#define FAST_LLAMA_IMPLEMENTATION
#include "../fast_llama.h"

#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#ifndef FL_MAX_BATCH
#define FL_MAX_BATCH 32
#endif

/* ========================================================================== */
/* Small utilities                                                            */
/* ========================================================================== */

static double now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

typedef struct { char *p; size_t n, cap; } Buf;

static void buf_reserve(Buf *b, size_t extra) {
  if (b->n + extra + 1 <= b->cap) return;
  size_t nc = b->cap ? b->cap * 2 : 256;
  while (nc < b->n + extra + 1) nc *= 2;
  b->p = (char *)realloc(b->p, nc);
  b->cap = nc;
}
static void buf_put(Buf *b, const char *s, size_t n) {
  buf_reserve(b, n);
  memcpy(b->p + b->n, s, n);
  b->n += n;
  b->p[b->n] = 0;
}
static void buf_puts(Buf *b, const char *s) { buf_put(b, s, strlen(s)); }
static void buf_printf(Buf *b, const char *fmt, ...) {
  va_list ap, ap2;
  va_start(ap, fmt);
  va_copy(ap2, ap);
  int n = vsnprintf(NULL, 0, fmt, ap);
  va_end(ap);
  buf_reserve(b, (size_t)n);
  vsnprintf(b->p + b->n, (size_t)n + 1, fmt, ap2);
  va_end(ap2);
  b->n += (size_t)n;
}
static void buf_free(Buf *b) { free(b->p); b->p = NULL; b->n = b->cap = 0; }
static void buf_clear(Buf *b) { b->n = 0; if (b->p) b->p[0] = 0; }

/* JSON string escape (input is assumed UTF-8; invalid bytes are replaced) */
static void buf_json_str(Buf *b, const char *s, size_t n) {
  buf_put(b, "\"", 1);
  for (size_t i = 0; i < n; i++) {
    unsigned char c = (unsigned char)s[i];
    switch (c) {
      case '"': buf_put(b, "\\\"", 2); break;
      case '\\': buf_put(b, "\\\\", 2); break;
      case '\n': buf_put(b, "\\n", 2); break;
      case '\r': buf_put(b, "\\r", 2); break;
      case '\t': buf_put(b, "\\t", 2); break;
      default:
        if (c < 0x20) buf_printf(b, "\\u%04x", c);
        else buf_put(b, (const char *)&c, 1);
    }
  }
  buf_put(b, "\"", 1);
}

/* ========================================================================== */
/* Minimal JSON parser                                                        */
/* ========================================================================== */

typedef enum { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } JType;
typedef struct J J;
struct J {
  JType t;
  double num;
  bool b;
  char *str; size_t slen;     /* J_STR */
  J **items; char **keys; size_t n; /* J_ARR / J_OBJ */
};

typedef struct { const char *s, *e; bool err; } JP;

static void jp_ws(JP *p) { while (p->s < p->e && (*p->s == ' ' || *p->s == '\n' || *p->s == '\r' || *p->s == '\t')) p->s++; }
static J *j_new(JType t) { J *j = (J *)calloc(1, sizeof(J)); j->t = t; return j; }

static void utf8_put(Buf *b, uint32_t cp) {
  char o[4];
  if (cp < 0x80) { o[0] = (char)cp; buf_put(b, o, 1); }
  else if (cp < 0x800) { o[0] = (char)(0xC0 | (cp >> 6)); o[1] = (char)(0x80 | (cp & 0x3F)); buf_put(b, o, 2); }
  else if (cp < 0x10000) { o[0] = (char)(0xE0 | (cp >> 12)); o[1] = (char)(0x80 | ((cp >> 6) & 0x3F)); o[2] = (char)(0x80 | (cp & 0x3F)); buf_put(b, o, 3); }
  else { o[0] = (char)(0xF0 | (cp >> 18)); o[1] = (char)(0x80 | ((cp >> 12) & 0x3F)); o[2] = (char)(0x80 | ((cp >> 6) & 0x3F)); o[3] = (char)(0x80 | (cp & 0x3F)); buf_put(b, o, 4); }
}

static int hexv(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

static bool jp_str_raw(JP *p, Buf *out) {
  if (p->s >= p->e || *p->s != '"') return false;
  p->s++;
  while (p->s < p->e && *p->s != '"') {
    char c = *p->s++;
    if (c != '\\') { buf_put(out, &c, 1); continue; }
    if (p->s >= p->e) return false;
    char esc = *p->s++;
    switch (esc) {
      case '"': buf_put(out, "\"", 1); break;
      case '\\': buf_put(out, "\\", 1); break;
      case '/': buf_put(out, "/", 1); break;
      case 'b': buf_put(out, "\b", 1); break;
      case 'f': buf_put(out, "\f", 1); break;
      case 'n': buf_put(out, "\n", 1); break;
      case 'r': buf_put(out, "\r", 1); break;
      case 't': buf_put(out, "\t", 1); break;
      case 'u': {
        if (p->e - p->s < 4) return false;
        uint32_t cp = 0;
        for (int i = 0; i < 4; i++) { int h = hexv(p->s[i]); if (h < 0) return false; cp = cp * 16 + (uint32_t)h; }
        p->s += 4;
        if (cp >= 0xD800 && cp <= 0xDBFF && p->e - p->s >= 6 && p->s[0] == '\\' && p->s[1] == 'u') {
          uint32_t lo = 0; bool ok = true;
          for (int i = 0; i < 4; i++) { int h = hexv(p->s[2 + i]); if (h < 0) { ok = false; break; } lo = lo * 16 + (uint32_t)h; }
          if (ok && lo >= 0xDC00 && lo <= 0xDFFF) { cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00); p->s += 6; }
        }
        utf8_put(out, cp);
        break;
      }
      default: return false;
    }
  }
  if (p->s >= p->e) return false;
  p->s++;
  return true;
}

static J *jp_val(JP *p, int depth) {
  jp_ws(p);
  if (p->s >= p->e || depth > 64) { p->err = true; return NULL; }
  char c = *p->s;
  if (c == '{') {
    p->s++;
    J *o = j_new(J_OBJ);
    size_t cap = 0;
    jp_ws(p);
    if (p->s < p->e && *p->s == '}') { p->s++; return o; }
    for (;;) {
      jp_ws(p);
      Buf k = {0};
      if (!jp_str_raw(p, &k)) { buf_free(&k); p->err = true; return o; }
      jp_ws(p);
      if (p->s >= p->e || *p->s != ':') { buf_free(&k); p->err = true; return o; }
      p->s++;
      J *v = jp_val(p, depth + 1);
      if (o->n == cap) { cap = cap ? cap * 2 : 8; o->items = (J **)realloc(o->items, cap * sizeof(J *)); o->keys = (char **)realloc(o->keys, cap * sizeof(char *)); }
      o->keys[o->n] = k.p ? k.p : strdup("");
      o->items[o->n++] = v;
      if (p->err) return o;
      jp_ws(p);
      if (p->s < p->e && *p->s == ',') { p->s++; continue; }
      if (p->s < p->e && *p->s == '}') { p->s++; return o; }
      p->err = true; return o;
    }
  }
  if (c == '[') {
    p->s++;
    J *a = j_new(J_ARR);
    size_t cap = 0;
    jp_ws(p);
    if (p->s < p->e && *p->s == ']') { p->s++; return a; }
    for (;;) {
      J *v = jp_val(p, depth + 1);
      if (a->n == cap) { cap = cap ? cap * 2 : 8; a->items = (J **)realloc(a->items, cap * sizeof(J *)); }
      a->items[a->n++] = v;
      if (p->err) return a;
      jp_ws(p);
      if (p->s < p->e && *p->s == ',') { p->s++; continue; }
      if (p->s < p->e && *p->s == ']') { p->s++; return a; }
      p->err = true; return a;
    }
  }
  if (c == '"') {
    Buf s = {0};
    if (!jp_str_raw(p, &s)) { buf_free(&s); p->err = true; return NULL; }
    J *j = j_new(J_STR);
    j->str = s.p ? s.p : strdup("");
    j->slen = s.n;
    return j;
  }
  if (p->e - p->s >= 4 && memcmp(p->s, "true", 4) == 0) { p->s += 4; J *j = j_new(J_BOOL); j->b = true; return j; }
  if (p->e - p->s >= 5 && memcmp(p->s, "false", 5) == 0) { p->s += 5; J *j = j_new(J_BOOL); j->b = false; return j; }
  if (p->e - p->s >= 4 && memcmp(p->s, "null", 4) == 0) { p->s += 4; return j_new(J_NULL); }
  if (c == '-' || (c >= '0' && c <= '9')) {
    char tmp[64]; size_t k = 0;
    while (p->s < p->e && k < 63 && strchr("+-0123456789.eE", *p->s)) tmp[k++] = *p->s++;
    tmp[k] = 0;
    J *j = j_new(J_NUM);
    j->num = strtod(tmp, NULL);
    return j;
  }
  p->err = true;
  return NULL;
}

static void j_free(J *j) {
  if (!j) return;
  if (j->t == J_STR) free(j->str);
  for (size_t i = 0; i < j->n; i++) { j_free(j->items[i]); if (j->keys) free(j->keys[i]); }
  free(j->items); free(j->keys);
  free(j);
}

static J *j_get(const J *o, const char *key) {
  if (!o || o->t != J_OBJ) return NULL;
  for (size_t i = 0; i < o->n; i++) if (strcmp(o->keys[i], key) == 0) return o->items[i];
  return NULL;
}
static double j_num(const J *o, const char *key, double def) {
  J *v = j_get(o, key);
  if (v && v->t == J_NUM) return v->num;
  return def;
}
static bool j_bool(const J *o, const char *key, bool def) {
  J *v = j_get(o, key);
  if (v && v->t == J_BOOL) return v->b;
  return def;
}
static const char *j_str(const J *o, const char *key) {
  J *v = j_get(o, key);
  return (v && v->t == J_STR) ? v->str : NULL;
}

/* Content may be a string or an array of {type:"text", text:"..."} parts */
static void j_content_text(const J *v, Buf *out) {
  if (!v) return;
  if (v->t == J_STR) { buf_put(out, v->str, v->slen); return; }
  if (v->t == J_ARR) {
    for (size_t i = 0; i < v->n; i++) {
      const J *it = v->items[i];
      if (it && it->t == J_STR) buf_put(out, it->str, it->slen);
      else if (it && it->t == J_OBJ) { const char *t = j_str(it, "text"); if (t) buf_puts(out, t); }
    }
  }
}

/* ========================================================================== */
/* Global server state                                                        */
/* ========================================================================== */

typedef struct {
  /* config */
  const char *model_path;
  const char *host;
  int port;
  uint32_t max_ctx;
  uint32_t n_threads;
  bool mtp, ple_pread, prefetch, warm_dense;
  int max_snapshots;

  /* engine */
  flModel model;
  flContext ctx;
  atomic_int ready;          /* 0 loading, 1 ready, -1 failed */
  double load_ms;

  /* prompt cache: tokens currently in ctx (positions [0, cache_n)) */
  int32_t *cache_tok;
  uint32_t cache_n;

  atomic_int abort_flag;
  atomic_int busy;
} Server;

static Server S;

/* ========================================================================== */
/* Recurrent-state snapshots                                                  */
/*                                                                            */
/* KV cache / indexer pools are strictly positional (entry i only depends on  */
/* tokens <= i), so to "rewind" the context to position p we only need to     */
/* restore the recurrent state (DeltaNet SSM + conv ring buffers, PLE conv    */
/* ring buffer, MTP residual) captured at p, then set ctx.pos = p.            */
/* ========================================================================== */

typedef struct {
  bool used;
  uint64_t lru;
  uint32_t n;            /* position = number of tokens */
  int32_t *tok;          /* [n] */
  float *ssm[FL_MAX_LAYERS];
  float *conv[FL_MAX_LAYERS];
  uint32_t conv_head[FL_MAX_LAYERS];
  float *ple_conv;
  uint32_t ple_conv_head;
  float *last_res_hc;
  float *logits;         /* logits after token n-1 */
} Snapshot;

#define MAX_SNAPSHOTS_HARD 16
static Snapshot g_snaps[MAX_SNAPSHOTS_HARD];
static uint64_t g_lru_clock = 1;

static size_t sz_ssm(void) { const flHparams *hp = &S.model.hp; return (size_t)hp->ssm_dt_rank * hp->ssm_d_state * hp->ssm_d_state * sizeof(float); }
static size_t sz_conv(void) {
  const flHparams *hp = &S.model.hp;
  size_t conv_ch = (size_t)hp->ssm_n_group * hp->ssm_d_state * 2 + hp->ssm_d_inner;
  size_t conv_hist = (size_t)(hp->ssm_d_conv > 1 ? hp->ssm_d_conv - 1 : 3);
  return conv_hist * conv_ch * sizeof(float);
}
static size_t sz_hc(void) { const flHparams *hp = &S.model.hp; return (size_t)hp->hc_mult * hp->n_embd * sizeof(float); }
static size_t sz_ple_conv(void) {
  const flHparams *hp = &S.model.hp;
  size_t ple_hist = (size_t)(hp->ple_conv_kernel > 1 ? hp->ple_conv_kernel - 1 : 3) * hp->ple_ngram_size;
  return ple_hist * sz_hc();
}

static void snap_free(Snapshot *s) {
  for (int i = 0; i < FL_MAX_LAYERS; i++) { free(s->ssm[i]); free(s->conv[i]); }
  free(s->tok); free(s->ple_conv); free(s->last_res_hc); free(s->logits);
  memset(s, 0, sizeof(*s));
}

static void snap_clear_all(void) {
  for (int i = 0; i < MAX_SNAPSHOTS_HARD; i++) if (g_snaps[i].used || g_snaps[i].logits) snap_free(&g_snaps[i]);
}

static void snap_save(void) {
  if (S.max_snapshots <= 0 || S.cache_n == 0) return;
  flContext *c = &S.ctx;
  const flHparams *hp = &S.model.hp;
  /* already have an identical snapshot? just bump it */
  for (int i = 0; i < S.max_snapshots; i++) {
    Snapshot *s = &g_snaps[i];
    if (s->used && s->n == S.cache_n && memcmp(s->tok, S.cache_tok, S.cache_n * sizeof(int32_t)) == 0) {
      s->lru = g_lru_clock++;
      return;
    }
  }
  int slot = -1;
  uint64_t best = UINT64_MAX;
  for (int i = 0; i < S.max_snapshots; i++) {
    if (!g_snaps[i].used) { slot = i; break; }
    if (g_snaps[i].lru < best) { best = g_snaps[i].lru; slot = i; }
  }
  Snapshot *s = &g_snaps[slot];
  if (!s->logits) {
    for (uint32_t il = 0; il < hp->n_layer; il++) {
      if (c->ssm_state[il]) s->ssm[il] = (float *)malloc(sz_ssm());
      if (c->conv_state[il]) s->conv[il] = (float *)malloc(sz_conv());
    }
    if (c->ple_conv_state) s->ple_conv = (float *)malloc(sz_ple_conv());
    if (c->last_res_hc) s->last_res_hc = (float *)malloc(sz_hc());
    s->logits = (float *)malloc((size_t)hp->n_vocab * sizeof(float));
  }
  for (uint32_t il = 0; il < hp->n_layer; il++) {
    if (c->ssm_state[il]) memcpy(s->ssm[il], c->ssm_state[il], sz_ssm());
    if (c->conv_state[il]) memcpy(s->conv[il], c->conv_state[il], sz_conv());
    s->conv_head[il] = c->conv_head[il];
  }
  if (c->ple_conv_state) memcpy(s->ple_conv, c->ple_conv_state, sz_ple_conv());
  s->ple_conv_head = c->ple_conv_head;
  if (c->last_res_hc) memcpy(s->last_res_hc, c->last_res_hc, sz_hc());
  memcpy(s->logits, c->logits, (size_t)hp->n_vocab * sizeof(float));
  s->tok = (int32_t *)realloc(s->tok, (S.cache_n + 1) * sizeof(int32_t));
  memcpy(s->tok, S.cache_tok, S.cache_n * sizeof(int32_t));
  s->n = S.cache_n;
  s->used = true;
  s->lru = g_lru_clock++;
}

static void snap_restore(Snapshot *s) {
  flContext *c = &S.ctx;
  const flHparams *hp = &S.model.hp;
  for (uint32_t il = 0; il < hp->n_layer; il++) {
    if (c->ssm_state[il]) memcpy(c->ssm_state[il], s->ssm[il], sz_ssm());
    if (c->conv_state[il]) memcpy(c->conv_state[il], s->conv[il], sz_conv());
    c->conv_head[il] = s->conv_head[il];
  }
  if (c->ple_conv_state) memcpy(c->ple_conv_state, s->ple_conv, sz_ple_conv());
  c->ple_conv_head = s->ple_conv_head;
  if (c->last_res_hc && s->last_res_hc) memcpy(c->last_res_hc, s->last_res_hc, sz_hc());
  memcpy(c->logits, s->logits, (size_t)hp->n_vocab * sizeof(float));
  c->pos = s->n;
  for (uint32_t i = s->n; i < c->max_ctx + 8; i++) c->prev_toks[i] = -1;
  memcpy(S.cache_tok, s->tok, s->n * sizeof(int32_t));
  S.cache_n = s->n;
  s->lru = g_lru_clock++;
}

static void cache_reset(void) {
  flCtxReset(&S.ctx);
  S.cache_n = 0;
}

/* ========================================================================== */
/* Sampler                                                                    */
/* ========================================================================== */

typedef struct {
  float temp;
  int top_k;
  float top_p;
  float min_p;
  float repeat_penalty;
  int repeat_last_n;
  float presence_penalty;
  float frequency_penalty;
  uint64_t seed;
} Sampler;

static uint64_t g_rng = 0x9E3779B97F4A7C15ull;
static inline uint64_t rng_next(void) {
  g_rng ^= g_rng >> 12; g_rng ^= g_rng << 25; g_rng ^= g_rng >> 27;
  return g_rng * 0x2545F4914F6CDD1Dull;
}
static inline double rng_u01(void) { return (double)(rng_next() >> 11) * (1.0 / 9007199254740992.0); }

static float *g_logits_tmp;
static int32_t *g_cand_id;
static float *g_cand_v;
#define CAND_MAX 2048

/* penalties over last N context tokens (llama.cpp semantics) */
static void apply_penalties(float *lg, uint32_t vocab, const Sampler *sp) {
  bool rep = sp->repeat_penalty != 1.0f && sp->repeat_penalty > 0.0f;
  bool pres = sp->presence_penalty != 0.0f, freq = sp->frequency_penalty != 0.0f;
  if (!rep && !pres && !freq) return;
  int n = sp->repeat_last_n < 0 ? (int)S.cache_n : sp->repeat_last_n;
  if (n > (int)S.cache_n) n = (int)S.cache_n;
  if (n <= 0) return;
  /* count occurrences with a tiny open-addressing map */
  int cap = 1; while (cap < n * 2) cap <<= 1;
  int32_t *keys = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
  int *cnt = (int *)calloc((size_t)cap, sizeof(int));
  for (int i = 0; i < cap; i++) keys[i] = -1;
  for (uint32_t i = S.cache_n - (uint32_t)n; i < S.cache_n; i++) {
    int32_t t = S.cache_tok[i];
    uint32_t h = ((uint32_t)t * 2654435761u) & (uint32_t)(cap - 1);
    while (keys[h] != -1 && keys[h] != t) h = (h + 1) & (uint32_t)(cap - 1);
    keys[h] = t; cnt[h]++;
  }
  for (int i = 0; i < cap; i++) {
    int32_t t = keys[i];
    if (t < 0 || (uint32_t)t >= vocab) continue;
    float v = lg[t];
    if (rep) v = v > 0 ? v / sp->repeat_penalty : v * sp->repeat_penalty;
    v -= (float)cnt[i] * sp->frequency_penalty + (cnt[i] > 0 ? sp->presence_penalty : 0.0f);
    lg[t] = v;
  }
  free(keys); free(cnt);
}

static int32_t sample_token(const float *logits, const Sampler *sp) {
  uint32_t vocab = S.model.hp.n_vocab;
  memcpy(g_logits_tmp, logits, vocab * sizeof(float));
  float *lg = g_logits_tmp;
  apply_penalties(lg, vocab, sp);

  if (sp->temp <= 0.0f) {
    int32_t best = 0; float bv = lg[0];
    for (uint32_t i = 1; i < vocab; i++) if (lg[i] > bv) { bv = lg[i]; best = (int32_t)i; }
    return best;
  }

  int k = sp->top_k > 0 ? sp->top_k : CAND_MAX;
  if (k > CAND_MAX) k = CAND_MAX;
  if ((uint32_t)k > vocab) k = (int)vocab;
  /* partial selection: maintain sorted top-k (k is small vs vocab) */
  int m = 0;
  for (uint32_t i = 0; i < vocab; i++) {
    float v = lg[i];
    if (m == k && v <= g_cand_v[k - 1]) continue;
    int j = (m < k) ? m++ : k - 1;
    while (j > 0 && g_cand_v[j - 1] < v) { g_cand_v[j] = g_cand_v[j - 1]; g_cand_id[j] = g_cand_id[j - 1]; j--; }
    g_cand_v[j] = v; g_cand_id[j] = (int32_t)i;
  }
  /* softmax with temperature */
  double inv_t = 1.0 / sp->temp, sum = 0.0;
  float mx = g_cand_v[0];
  static double pr[CAND_MAX];
  for (int i = 0; i < m; i++) { pr[i] = exp((double)(g_cand_v[i] - mx) * inv_t); sum += pr[i]; }
  for (int i = 0; i < m; i++) pr[i] /= sum;
  /* min_p */
  int cut = m;
  if (sp->min_p > 0.0f) {
    double thr = pr[0] * sp->min_p;
    for (int i = 1; i < cut; i++) if (pr[i] < thr) { cut = i; break; }
  }
  /* top_p */
  if (sp->top_p > 0.0f && sp->top_p < 1.0f) {
    double acc = 0.0;
    for (int i = 0; i < cut; i++) { acc += pr[i]; if (acc >= sp->top_p) { cut = i + 1; break; } }
  }
  double tot = 0.0;
  for (int i = 0; i < cut; i++) tot += pr[i];
  double r = rng_u01() * tot, acc = 0.0;
  for (int i = 0; i < cut; i++) { acc += pr[i]; if (acc >= r) return g_cand_id[i]; }
  return g_cand_id[cut - 1];
}

/* ========================================================================== */
/* HTTP helpers                                                               */
/* ========================================================================== */

static bool send_all(int fd, const char *p, size_t n) {
  while (n > 0) {
    ssize_t w = send(fd, p, n, MSG_NOSIGNAL);
    if (w < 0) { if (errno == EINTR) continue; return false; }
    p += w; n -= (size_t)w;
  }
  return true;
}

static const char *CORS =
  "Access-Control-Allow-Origin: *\r\n"
  "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
  "Access-Control-Allow-Headers: Content-Type, Authorization\r\n";

static void http_reply(int fd, int code, const char *ctype, const char *body, size_t n) {
  const char *msg = code == 200 ? "OK" : code == 400 ? "Bad Request" : code == 404 ? "Not Found" :
                    code == 503 ? "Service Unavailable" : code == 204 ? "No Content" : "Error";
  char hdr[512];
  int hl = snprintf(hdr, sizeof(hdr),
                    "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n%sConnection: close\r\n\r\n",
                    code, msg, ctype, n, CORS);
  send_all(fd, hdr, (size_t)hl);
  if (n) send_all(fd, body, n);
}

static void http_json(int fd, int code, const char *json) { http_reply(fd, code, "application/json", json, strlen(json)); }

static void http_error(int fd, int code, const char *msg) {
  Buf b = {0};
  buf_puts(&b, "{\"error\":{\"message\":");
  buf_json_str(&b, msg, strlen(msg));
  buf_printf(&b, ",\"code\":%d}}", code);
  http_json(fd, code, b.p);
  buf_free(&b);
}

/* ========================================================================== */
/* Chat template (Qwen4, mirrors the GGUF jinja template)                     */
/* ========================================================================== */

static void trim_view(const char **s, size_t *n) {
  while (*n > 0 && strchr(" \t\r\n", (*s)[0])) { (*s)++; (*n)--; }
  while (*n > 0 && strchr(" \t\r\n", (*s)[*n - 1])) (*n)--;
}

/*
 * Reply memory: the exact token ids we generated for recent assistant replies,
 * keyed by their (trimmed) reasoning + content text. When the client sends the
 * history back, matching assistant turns are re-emitted as those exact ids, so
 * the prompt shares a token-exact prefix with the KV cache (re-tokenizing text
 * would often differ slightly and force a re-prefill of the whole reply).
 */
typedef struct { bool used; uint64_t lru; char *reason, *content; int32_t *ids; uint32_t n; } Reply;
#define MAX_REPLIES 32
static Reply g_replies[MAX_REPLIES];
static int32_t g_think_end_id = -1;

static char *dup_trim(const char *s, size_t n) {
  trim_view(&s, &n);
  char *r = (char *)malloc(n + 1);
  memcpy(r, s, n); r[n] = 0;
  return r;
}

static void reply_store(const char *reason, size_t rn, const char *content, size_t cn, const int32_t *ids, uint32_t n) {
  if (n == 0) return;
  int slot = 0; uint64_t best = UINT64_MAX;
  for (int i = 0; i < MAX_REPLIES; i++) {
    if (!g_replies[i].used) { slot = i; break; }
    if (g_replies[i].lru < best) { best = g_replies[i].lru; slot = i; }
  }
  Reply *r = &g_replies[slot];
  free(r->reason); free(r->content); free(r->ids);
  r->reason = dup_trim(reason ? reason : "", rn);
  r->content = dup_trim(content ? content : "", cn);
  r->ids = (int32_t *)malloc(n * sizeof(int32_t));
  memcpy(r->ids, ids, n * sizeof(int32_t));
  r->n = n; r->used = true; r->lru = g_lru_clock++;
}

static Reply *reply_find(const char *reason, size_t rn, const char *content, size_t cn) {
  trim_view(&reason, &rn); trim_view(&content, &cn);
  for (int i = 0; i < MAX_REPLIES; i++) {
    Reply *r = &g_replies[i];
    if (!r->used || strlen(r->reason) != rn || strlen(r->content) != cn) continue;
    if (memcmp(r->reason, reason, rn) == 0 && memcmp(r->content, content, cn) == 0) { r->lru = g_lru_clock++; return r; }
  }
  return NULL;
}

static void reply_clear_all(void) {
  for (int i = 0; i < MAX_REPLIES; i++) { free(g_replies[i].reason); free(g_replies[i].content); free(g_replies[i].ids); }
  memset(g_replies, 0, sizeof(g_replies));
}

/* Token vector built segment by segment (segments always meet at special
 * tokens, so this is identical to tokenizing the whole rendered string). */
typedef struct { int32_t *ids; int n, cap; bool overflow; } TokVec;

static void tv_text(TokVec *tv, const char *s, size_t len) {
  if (len == 0 || tv->overflow) return;
  char *z = (char *)malloc(len + 1);
  memcpy(z, s, len); z[len] = 0;
  int room = tv->cap - tv->n;
  int k = room > 0 ? flTokenize(&S.model.tok, z, tv->ids + tv->n, room) : -1;
  free(z);
  if (k < 0 || k >= room) { tv->overflow = true; return; }
  tv->n += k;
}
static void tv_str(TokVec *tv, const char *s) { tv_text(tv, s, strlen(s)); }
static void tv_ids(TokVec *tv, const int32_t *ids, uint32_t n) {
  if (tv->overflow) return;
  if (tv->n + (int)n >= tv->cap) { tv->overflow = true; return; }
  memcpy(tv->ids + tv->n, ids, n * sizeof(int32_t));
  tv->n += (int)n;
}

/* returns false on bad input */
static bool render_prompt(const J *messages, const char *effort, bool preserve_thinking, TokVec *out, Buf *err, int *n_reused_replies) {
  bool off = strcmp(effort, "off") == 0;
  char sys[96];
  snprintf(sys, sizeof(sys), "<|im_start|>system\nReasoning effort is set to %s.<|im_end|>\n", effort);
  tv_str(out, sys);
  if (!messages || messages->t != J_ARR) { buf_puts(err, "messages must be an array"); return false; }
  int last_user = -1;
  for (size_t i = 0; i < messages->n; i++) {
    const char *r = j_str(messages->items[i], "role");
    if (r && strcmp(r, "user") == 0) last_user = (int)i;
  }
  Buf tmp = {0};
  for (size_t i = 0; i < messages->n; i++) {
    const J *m = messages->items[i];
    const char *role = j_str(m, "role");
    if (!role) { buf_puts(err, "message without role"); buf_free(&tmp); return false; }
    if (strcmp(role, "developer") == 0) role = "system";
    buf_clear(&tmp);
    j_content_text(j_get(m, "content"), &tmp);
    if (strcmp(role, "system") == 0 || strcmp(role, "user") == 0) {
      tv_str(out, strcmp(role, "system") == 0 ? "<|im_start|>system\n" : "<|im_start|>user\n");
      tv_text(out, tmp.p ? tmp.p : "", tmp.n);
      tv_str(out, "<|im_end|>\n");
    } else if (strcmp(role, "assistant") == 0) {
      const char *content = tmp.p ? tmp.p : ""; size_t cn = tmp.n;
      trim_view(&content, &cn);
      const char *reason = NULL; size_t rn = 0;
      if (preserve_thinking || (int)i >= last_user) {
        J *rv = j_get(m, "reasoning_content");
        if (!rv) rv = j_get(m, "reasoning");
        if (rv && rv->t == J_STR) { reason = rv->str; rn = rv->slen; trim_view(&reason, &rn); }
      }
      tv_str(out, "<|im_start|>assistant\n<think>");
      Reply *mem = reply_find(reason ? reason : "", rn, content, cn);
      if (mem) {
        /* exact ids we generated: [reasoning] </think> content  (or just content when generated with effort=off) */
        bool has_end = false;
        for (uint32_t k = 0; k < mem->n; k++) if (mem->ids[k] == g_think_end_id) { has_end = true; break; }
        if (!has_end) tv_str(out, "</think>");
        tv_ids(out, mem->ids, mem->n);
        if (n_reused_replies) (*n_reused_replies)++;
      } else {
        if (off && rn == 0) tv_str(out, "</think>");
        else { if (rn) tv_text(out, reason, rn); tv_str(out, "</think>"); }
        tv_text(out, content, cn);
      }
      tv_str(out, "<|im_end|>\n");
    } else if (strcmp(role, "tool") == 0) {
      tv_str(out, "<|im_start|>tool\n");
      tv_text(out, tmp.p ? tmp.p : "", tmp.n);
      tv_str(out, "\n<|im_end|>\n");
    } else {
      buf_printf(err, "unexpected role '%s'", role);
      buf_free(&tmp);
      return false;
    }
  }
  buf_free(&tmp);
  tv_str(out, "<|im_start|>assistant\n<think>");
  if (off) tv_str(out, "</think>");
  return true;
}

/* ========================================================================== */
/* Streaming output parser (reasoning / content split, stop strings, UTF-8)   */
/* ========================================================================== */

typedef struct {
  int fd;
  bool stream;
  bool client_gone;
  bool in_reasoning;
  Buf pending;            /* undecided bytes */
  Buf content, reasoning; /* totals (for non-stream reply) */
  char **stops; int n_stops;
  bool stopped_by_string;
  char id[48];
  long created;
} Out;

static const char *THINK_END = "</think>";

static void out_emit(Out *o, bool reasoning, const char *s, size_t n) {
  if (n == 0) return;
  buf_put(reasoning ? &o->reasoning : &o->content, s, n);
  if (!o->stream || o->client_gone) return;
  Buf b = {0};
  buf_printf(&b, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"fast_llama\","
                 "\"choices\":[{\"index\":0,\"delta\":{\"%s\":", o->id, o->created, reasoning ? "reasoning_content" : "content");
  buf_json_str(&b, s, n);
  buf_puts(&b, "},\"finish_reason\":null}]}\n\n");
  if (!send_all(o->fd, b.p, b.n)) o->client_gone = true;
  buf_free(&b);
}

/* length of the longest suffix of s[0..n) that is a proper prefix of pat */
static size_t partial_suffix(const char *s, size_t n, const char *pat) {
  size_t pl = strlen(pat);
  size_t maxk = pl - 1 < n ? pl - 1 : n;
  for (size_t k = maxk; k > 0; k--) if (memcmp(s + n - k, pat, k) == 0) return k;
  return 0;
}

/* number of trailing bytes that form an incomplete UTF-8 sequence */
static size_t utf8_incomplete_tail(const char *s, size_t n) {
  for (size_t k = 1; k <= 3 && k <= n; k++) {
    unsigned char c = (unsigned char)s[n - k];
    if ((c & 0xC0) == 0x80) continue;          /* continuation byte */
    size_t need = (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
    return need > k ? k : 0;
  }
  return 0;
}

/* Process pending buffer. Returns true if a stop string was hit. */
static bool out_process(Out *o, bool final) {
  for (;;) {
    char *p = o->pending.p ? o->pending.p : (char *)"";
    size_t n = o->pending.n;
    if (n == 0) return false;
    if (o->in_reasoning) {
      char *hit = memmem(p, n, THINK_END, strlen(THINK_END));
      if (hit) {
        size_t pre = (size_t)(hit - p);
        out_emit(o, true, p, pre);
        size_t rest = n - pre - strlen(THINK_END);
        memmove(p, hit + strlen(THINK_END), rest);
        o->pending.n = rest; p[rest] = 0;
        o->in_reasoning = false;
        continue;
      }
      size_t hold = final ? 0 : partial_suffix(p, n, THINK_END);
      size_t emit = n - hold;
      if (!final) emit -= utf8_incomplete_tail(p, emit);
      out_emit(o, true, p, emit);
      memmove(p, p + emit, n - emit);
      o->pending.n = n - emit; p[o->pending.n] = 0;
      return false;
    } else {
      /* stop strings */
      size_t best_pos = (size_t)-1;
      for (int i = 0; i < o->n_stops; i++) {
        size_t sl = strlen(o->stops[i]);
        if (!sl) continue;
        char *hit = memmem(p, n, o->stops[i], sl);
        if (hit && (size_t)(hit - p) < best_pos) best_pos = (size_t)(hit - p);
      }
      if (best_pos != (size_t)-1) {
        out_emit(o, false, p, best_pos);
        o->pending.n = 0;
        o->stopped_by_string = true;
        return true;
      }
      size_t hold = 0;
      if (!final) for (int i = 0; i < o->n_stops; i++) { size_t h = partial_suffix(p, n, o->stops[i]); if (h > hold) hold = h; }
      size_t emit = n - hold;
      if (!final) emit -= utf8_incomplete_tail(p, emit);
      out_emit(o, false, p, emit);
      memmove(p, p + emit, n - emit);
      o->pending.n = n - emit; p[o->pending.n] = 0;
      return false;
    }
  }
}

static void send_sse_raw(Out *o, const char *json) {
  if (!o->stream || o->client_gone) return;
  Buf b = {0};
  buf_printf(&b, "data: %s\n\n", json);
  if (!send_all(o->fd, b.p, b.n)) o->client_gone = true;
  buf_free(&b);
}

/* ========================================================================== */
/* Chat completion                                                            */
/* ========================================================================== */

static inline bool is_stop_tok(int32_t t) {
  return t == S.model.hp.eos_token_id || t == S.model.hp.ple_eos_token_id;
}

/* Forward tokens in chunks so we can report progress / honor abort. */
static bool prefill(const int32_t *toks, uint32_t n, Out *o, uint32_t total, uint32_t cached, double t0, bool progress) {
  uint32_t off = 0;
  while (off < n) {
    if (atomic_load(&S.abort_flag) || o->client_gone) return false;
    uint32_t chunk = n - off;
    if (chunk > FL_MAX_BATCH) chunk = FL_MAX_BATCH;
    if (!flForward(&S.ctx, toks + off, chunk)) return false;
    memcpy(S.cache_tok + S.cache_n, toks + off, chunk * sizeof(int32_t));
    S.cache_n += chunk;
    off += chunk;
    if (progress && o->stream) {
      char js[256];
      snprintf(js, sizeof(js),
               "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"choices\":[],\"prompt_progress\":"
               "{\"total\":%u,\"cache\":%u,\"processed\":%u,\"time_ms\":%.1f}}",
               o->id, total, cached, cached + off, now_ms() - t0);
      send_sse_raw(o, js);
    }
  }
  return true;
}

static void handle_chat(int fd, const char *body, size_t blen) {
  JP p = { body, body + blen, false };
  J *req = jp_val(&p, 0);
  if (!req || p.err || req->t != J_OBJ) { j_free(req); http_error(fd, 400, "invalid JSON body"); return; }

  /* ---- parameters ---- */
  bool stream = j_bool(req, "stream", false);
  int max_tokens = (int)j_num(req, "max_tokens", j_num(req, "max_completion_tokens", j_num(req, "n_predict", -1)));
  Sampler sp = {
    .temp = (float)j_num(req, "temperature", 0.8),
    .top_k = (int)j_num(req, "top_k", 40),
    .top_p = (float)j_num(req, "top_p", 0.95),
    .min_p = (float)j_num(req, "min_p", 0.05),
    .repeat_penalty = (float)j_num(req, "repeat_penalty", 1.0),
    .repeat_last_n = (int)j_num(req, "repeat_last_n", 64),
    .presence_penalty = (float)j_num(req, "presence_penalty", 0.0),
    .frequency_penalty = (float)j_num(req, "frequency_penalty", 0.0),
  };
  double seedv = j_num(req, "seed", -1);
  sp.seed = seedv < 0 ? ((uint64_t)time(NULL) ^ ((uint64_t)now_ms() << 20)) : (uint64_t)seedv;
  nnSeed(sp.seed);
  g_rng = sp.seed * 0x9E3779B97F4A7C15ull + 0x632BE59BD9B4E019ull;
  if (!g_rng) g_rng = 1;
  for (int i = 0; i < 4; i++) rng_next();

  const char *effort = j_str(req, "reasoning_effort");
  J *ctk = j_get(req, "chat_template_kwargs");
  if (!effort) effort = j_str(ctk, "reasoning_effort");
  J *et = j_get(ctk, "enable_thinking");
  if (!effort) effort = (et && et->t == J_BOOL && !et->b) ? "off" : "high";
  if (strcmp(effort, "none") == 0) effort = "off";
  if (strcmp(effort, "medium") == 0) effort = "high";
  if (strcmp(effort, "off") && strcmp(effort, "low") && strcmp(effort, "high") && strcmp(effort, "xhigh")) {
    j_free(req); http_error(fd, 400, "reasoning_effort must be one of off, low, high, xhigh"); return;
  }
  bool preserve = true;
  J *pt = j_get(ctk, "preserve_thinking");
  if (pt && pt->t == J_BOOL) preserve = pt->b;
  int budget = (int)j_num(req, "thinking_budget_tokens", j_num(req, "reasoning_budget_tokens", -1));
  bool progress = j_bool(req, "return_progress", false);
  const char *budget_msg = j_str(req, "reasoning_budget_message");

  /* stop strings */
  Out o = {0};
  o.fd = fd; o.stream = stream;
  o.created = (long)time(NULL);
  snprintf(o.id, sizeof(o.id), "chatcmpl-fl%lx%04x", (long)o.created, (unsigned)(rng_next() & 0xffff));
  J *stop = j_get(req, "stop");
  if (stop && stop->t == J_STR && stop->slen) { o.stops = (char **)malloc(sizeof(char *)); o.stops[o.n_stops++] = strdup(stop->str); }
  else if (stop && stop->t == J_ARR) {
    o.stops = (char **)malloc((stop->n + 1) * sizeof(char *));
    for (size_t i = 0; i < stop->n; i++) if (stop->items[i] && stop->items[i]->t == J_STR && stop->items[i]->slen) o.stops[o.n_stops++] = strdup(stop->items[i]->str);
  }

  /* ---- render & tokenize ---- */
  Buf err = {0};
  int cap = (int)S.max_ctx + 16;
  int32_t *toks = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
  TokVec tv = { .ids = toks, .n = 0, .cap = cap, .overflow = false };
  int n_mem = 0;
  if (!render_prompt(j_get(req, "messages"), effort, preserve, &tv, &err, &n_mem)) {
    http_error(fd, 400, err.p ? err.p : "bad messages");
    free(toks);
    goto done_nohdr;
  }
  int n = tv.n;
  if (tv.overflow || n <= 0 || (uint32_t)n + 1 >= S.max_ctx) {
    char m[200];
    if (tv.overflow) snprintf(m, sizeof(m), "prompt exceeds the context size (%u tokens) - start a new chat, delete messages or raise ctx", S.max_ctx);
    else snprintf(m, sizeof(m), "prompt is %d tokens, context size is %u - start a new chat or raise ctx", n, S.max_ctx);
    http_error(fd, 400, m);
    free(toks);
    goto done_nohdr;
  }

  if (stream) {
    char hdr[512];
    int hl = snprintf(hdr, sizeof(hdr),
                      "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n%s"
                      "Connection: close\r\nX-Accel-Buffering: no\r\n\r\n", CORS);
    if (!send_all(fd, hdr, (size_t)hl)) o.client_gone = true;
  }

  /* ---- prompt cache: reuse prefix / restore snapshot ---- */
  double t_start = now_ms();
  uint32_t lcp = 0;
  while (lcp < S.cache_n && lcp < (uint32_t)n && S.cache_tok[lcp] == toks[lcp]) lcp++;
  uint32_t reused = 0;
  bool have_logits = false;
  if (lcp == S.cache_n && S.cache_n > 0 && (uint32_t)n > S.cache_n) {
    reused = S.cache_n;                  /* pure append */
  } else {
    Snapshot *best = NULL;
    for (int i = 0; i < S.max_snapshots; i++) {
      Snapshot *s = &g_snaps[i];
      if (!s->used || s->n > (uint32_t)n) continue;
      if (memcmp(s->tok, toks, s->n * sizeof(int32_t)) != 0) continue;
      if (!best || s->n > best->n) best = s;
    }
    if (best) {
      snap_restore(best);
      reused = best->n;
      have_logits = best->n == (uint32_t)n;
    } else {
      cache_reset();
    }
  }
  fprintf(stderr, "[fast_server] prompt=%d tok, reused=%u (lcp=%u, exact replies=%d), effort=%s, budget=%d\n", n, reused, lcp, n_mem, effort, budget);

  bool ok = true;
  if (!have_logits) ok = prefill(toks + reused, (uint32_t)n - reused, &o, (uint32_t)n, reused, t_start, progress);
  double t_prompt_end = now_ms();
  const char *finish = "stop";
  int generated = 0, reasoning_tokens = 0;
  size_t mtp_d0 = S.ctx.stats.mtp_drafts, mtp_a0 = S.ctx.stats.mtp_accepts;

  if (!ok) {
    if (!atomic_load(&S.abort_flag) && !o.client_gone) {
      /* context error */
      cache_reset();
      finish = "error";
    } else finish = "abort";
    /* the prefix we did process is still valid in cache */
  } else {
    snap_save();
    uint32_t gen_start = S.cache_n;

    /* ---- decode ---- */
    o.in_reasoning = strcmp(effort, "off") != 0;
    int32_t think_end_ids[512];
    int n_think_end;
    {
      Buf forced = {0};
      if (budget_msg) buf_puts(&forced, budget_msg);
      buf_puts(&forced, THINK_END);
      n_think_end = flTokenize(&S.model.tok, forced.p, think_end_ids, 512);
      if (n_think_end < 0) n_think_end = flTokenize(&S.model.tok, THINK_END, think_end_ids, 512);
      buf_free(&forced);
    }
    flSampleParams fsp = { .temp = sp.temp, .top_k = sp.top_k, .top_p = sp.top_p, .seed = sp.seed };
    char piece[256];
    int32_t next = sample_token(S.ctx.logits, &sp);
    for (;;) {
      if (atomic_load(&S.abort_flag) || o.client_gone) { finish = "abort"; break; }
      if (is_stop_tok(next)) { finish = "stop"; break; }
      if (max_tokens >= 0 && generated >= max_tokens) { finish = "length"; break; }
      if (S.ctx.pos + 2 >= S.max_ctx) { finish = "length"; break; }

      /* thinking budget: force </think> */
      if (o.in_reasoning && budget >= 0 && reasoning_tokens >= budget && n_think_end > 0) {
        if (!flForward(&S.ctx, think_end_ids, (uint32_t)n_think_end)) { finish = "length"; break; }
        memcpy(S.cache_tok + S.cache_n, think_end_ids, (size_t)n_think_end * sizeof(int32_t));
        S.cache_n += (uint32_t)n_think_end;
        if (budget_msg) buf_puts(&o.pending, budget_msg);
        buf_puts(&o.pending, THINK_END);
        out_process(&o, false);
        generated += n_think_end;
        next = sample_token(S.ctx.logits, &sp);
        continue;
      }

      size_t pl = flDetokenize(&S.model.tok, next, piece, sizeof(piece));
      buf_put(&o.pending, piece, pl);
      generated++;
      if (o.in_reasoning) reasoning_tokens++;
      if (out_process(&o, false)) {
        /* stop string: still feed the token so the cache stays consistent */
        if (flForward(&S.ctx, &next, 1)) S.cache_tok[S.cache_n++] = next;
        finish = "stop";
        break;
      }

      if (S.ctx.enable_mtp) {
        int32_t draft = flMtpDraft(&S.ctx, next);
        int32_t out2[2] = {0, 0};
        uint32_t pos0 = S.ctx.pos;
        int n_acc = flMtpStep(&S.ctx, next, draft, &fsp, out2);
        if (n_acc == 0) { finish = "length"; break; }
        /* record what is now in the context */
        uint32_t added = S.ctx.pos - pos0;
        if (added >= 1) S.cache_tok[S.cache_n++] = next;
        if (added >= 2) S.cache_tok[S.cache_n++] = draft;
        if (n_acc == 2) {
          if (is_stop_tok(draft)) { finish = "stop"; break; }
          if (max_tokens >= 0 && generated >= max_tokens) { finish = "length"; break; }
          pl = flDetokenize(&S.model.tok, draft, piece, sizeof(piece));
          buf_put(&o.pending, piece, pl);
          generated++;
          if (o.in_reasoning) reasoning_tokens++;
          if (out_process(&o, false)) { finish = "stop"; break; }
          next = out2[1];
        } else {
          next = out2[0];
        }
      } else {
        if (!flForward(&S.ctx, &next, 1)) { finish = "length"; break; }
        S.cache_tok[S.cache_n++] = next;
        next = sample_token(S.ctx.logits, &sp);
      }
    }
    if (!o.stopped_by_string) out_process(&o, true);
    /* remember the exact ids of this reply (minus trailing stop tokens) */
    uint32_t gen_end = S.cache_n;
    while (gen_end > gen_start && is_stop_tok(S.cache_tok[gen_end - 1])) gen_end--;
    if (!o.stopped_by_string && gen_end > gen_start)
      reply_store(o.reasoning.p, o.reasoning.n, o.content.p, o.content.n, S.cache_tok + gen_start, gen_end - gen_start);
  }
  double t_end = now_ms();

  /* ---- final message ---- */
  double prompt_ms = t_prompt_end - t_start, gen_ms = t_end - t_prompt_end;
  uint32_t prompt_n = (uint32_t)n - reused;
  size_t drafts = S.ctx.stats.mtp_drafts - mtp_d0, accepts = S.ctx.stats.mtp_accepts - mtp_a0;
  Buf tm = {0};
  buf_printf(&tm, "{\"cache_n\":%u,\"prompt_n\":%u,\"prompt_ms\":%.2f,\"prompt_per_second\":%.3f,"
                  "\"predicted_n\":%d,\"predicted_ms\":%.2f,\"predicted_per_second\":%.3f,\"reasoning_n\":%d,"
                  "\"n_ctx\":%u,\"n_past\":%u",
             reused, prompt_n, prompt_ms, prompt_ms > 0 ? prompt_n * 1000.0 / prompt_ms : 0.0,
             generated, gen_ms, gen_ms > 0 ? generated * 1000.0 / gen_ms : 0.0, reasoning_tokens,
             S.max_ctx, S.cache_n);
  if (drafts) buf_printf(&tm, ",\"mtp_drafts\":%zu,\"mtp_accepts\":%zu", drafts, accepts);
  buf_puts(&tm, "}");

  if (strcmp(finish, "error") == 0 && !stream) {
    http_error(fd, 500, "context limit reached");
  } else if (stream) {
    Buf b = {0};
    buf_printf(&b, "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"fast_llama\","
                   "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
                   "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d},\"timings\":%s}",
               o.id, o.created, finish, n, generated, n + generated, tm.p);
    send_sse_raw(&o, b.p);
    send_sse_raw(&o, "[DONE]");
    buf_free(&b);
  } else {
    Buf b = {0};
    buf_printf(&b, "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":\"fast_llama\","
                   "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":", o.id, o.created);
    buf_json_str(&b, o.content.p ? o.content.p : "", o.content.n);
    if (o.reasoning.n) { buf_puts(&b, ",\"reasoning_content\":"); buf_json_str(&b, o.reasoning.p, o.reasoning.n); }
    buf_printf(&b, "},\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d},\"timings\":%s}",
               finish, n, generated, n + generated, tm.p);
    http_json(fd, 200, b.p);
    buf_free(&b);
  }
  fprintf(stderr, "[fast_server] done: finish=%s prompt %u tok %.0f ms | gen %d tok %.0f ms (%.2f t/s) | ctx %u/%u\n",
          finish, prompt_n, prompt_ms, generated, gen_ms, gen_ms > 0 ? generated * 1000.0 / gen_ms : 0.0, S.cache_n, S.max_ctx);
  buf_free(&tm);
  free(toks);

done_nohdr:
  buf_free(&err);
  buf_free(&o.pending); buf_free(&o.content); buf_free(&o.reasoning);
  for (int i = 0; i < o.n_stops; i++) free(o.stops[i]);
  free(o.stops);
  j_free(req);
}

/* ========================================================================== */
/* Connection handling: workers parse requests; the model runs only on the    */
/* main (engine) thread, one job at a time.                                   */
/* ========================================================================== */

typedef struct Job {
  int fd;
  char *body; size_t blen;
  bool done;
  struct Job *next;
} Job;

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_cv_job = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_cv_done = PTHREAD_COND_INITIALIZER;
static Job *g_q_head, *g_q_tail;
static atomic_int g_reset_req;

static void props_json(Buf *b) {
  const flHparams *hp = &S.model.hp;
  buf_puts(b, "{\"backend\":\"fast_llama\",\"model_path\":");
  buf_json_str(b, S.model_path, strlen(S.model_path));
  int r = atomic_load(&S.ready);
  buf_printf(b, ",\"ready\":%s,\"n_ctx\":%u,\"n_threads\":%u,\"mtp\":%s,\"ple_pread\":%s,\"prefetch\":%s,"
                "\"warm_dense\":%s,\"snapshots\":%d,\"load_ms\":%.1f,\"n_past\":%u",
             r == 1 ? "true" : "false", S.max_ctx, r == 1 ? S.ctx.n_threads : S.n_threads,
             r == 1 ? (S.ctx.enable_mtp ? "true" : "false") : (S.mtp ? "true" : "false"),
             S.ple_pread ? "true" : "false", S.prefetch ? "true" : "false", S.warm_dense ? "true" : "false",
             S.max_snapshots, S.load_ms, S.cache_n);
  if (r == 1) buf_printf(b, ",\"n_vocab\":%u,\"n_layer\":%u,\"n_embd\":%u", hp->n_vocab, hp->n_layer, hp->n_embd);
  buf_puts(b, "}");
}

static void *conn_thread(void *arg) {
  int fd = (int)(intptr_t)arg;
  int one = 1;
  setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  struct timeval tv = { .tv_sec = 30, .tv_usec = 0 };
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

  Buf req = {0};
  char tmp[8192];
  char *hend = NULL;
  while (!hend) {
    ssize_t r = recv(fd, tmp, sizeof(tmp), 0);
    if (r <= 0) goto out;
    buf_put(&req, tmp, (size_t)r);
    hend = strstr(req.p, "\r\n\r\n");
    if (req.n > (1u << 20) && !hend) goto out;
  }
  size_t hlen = (size_t)(hend - req.p) + 4;
  char method[16] = {0}, path[512] = {0};
  sscanf(req.p, "%15s %511s", method, path);
  char *q = strchr(path, '?'); if (q) *q = 0;
  size_t clen = 0;
  {
    char *h = req.p;
    while (h < hend) {
      char *eol = strstr(h, "\r\n");
      if (!eol) break;
      if (strncasecmp(h, "Content-Length:", 15) == 0) clen = (size_t)strtoull(h + 15, NULL, 10);
      h = eol + 2;
    }
  }
  if (clen > (64u << 20)) { http_error(fd, 400, "body too large"); goto out; }
  while (req.n < hlen + clen) {
    ssize_t r = recv(fd, tmp, sizeof(tmp), 0);
    if (r <= 0) goto out;
    buf_put(&req, tmp, (size_t)r);
  }
  const char *body = req.p + hlen;

  if (strcmp(method, "OPTIONS") == 0) { http_reply(fd, 204, "text/plain", "", 0); goto out; }
  if (strcmp(path, "/health") == 0) {
    int r = atomic_load(&S.ready);
    if (r == 1) http_json(fd, 200, "{\"status\":\"ok\"}");
    else if (r == 0) http_json(fd, 503, "{\"status\":\"loading model\"}");
    else http_json(fd, 500, "{\"status\":\"error\"}");
    goto out;
  }
  if (strcmp(path, "/props") == 0 || strcmp(path, "/v1/models") == 0 || strcmp(path, "/models") == 0) {
    Buf b = {0};
    if (strcmp(path, "/props") == 0) props_json(&b);
    else { buf_puts(&b, "{\"object\":\"list\",\"data\":[{\"id\":\"fast_llama\",\"object\":\"model\",\"owned_by\":\"local\",\"meta\":"); props_json(&b); buf_puts(&b, "}]}"); }
    http_json(fd, 200, b.p);
    buf_free(&b);
    goto out;
  }
  if (strcmp(path, "/abort") == 0 && strcmp(method, "POST") == 0) {
    if (atomic_load(&S.busy)) atomic_store(&S.abort_flag, 1);
    http_json(fd, 200, "{\"ok\":true}");
    goto out;
  }
  if (strcmp(path, "/reset") == 0 && strcmp(method, "POST") == 0) {
    atomic_store(&g_reset_req, 1);
    pthread_mutex_lock(&g_mu); pthread_cond_signal(&g_cv_job); pthread_mutex_unlock(&g_mu);
    http_json(fd, 200, "{\"ok\":true}");
    goto out;
  }
  if ((strcmp(path, "/v1/chat/completions") == 0 || strcmp(path, "/chat/completions") == 0) && strcmp(method, "POST") == 0) {
    if (atomic_load(&S.ready) != 1) { http_error(fd, 503, "model is still loading"); goto out; }
    struct timeval tv0 = { 0, 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv0, sizeof(tv0));
    Job job = { .fd = fd, .body = (char *)body, .blen = clen, .done = false, .next = NULL };
    pthread_mutex_lock(&g_mu);
    if (g_q_tail) g_q_tail->next = &job; else g_q_head = &job;
    g_q_tail = &job;
    pthread_cond_signal(&g_cv_job);
    while (!job.done) pthread_cond_wait(&g_cv_done, &g_mu);
    pthread_mutex_unlock(&g_mu);
    goto out;
  }
  http_error(fd, 404, "not found");

out:
  buf_free(&req);
  shutdown(fd, SHUT_WR);
  close(fd);
  return NULL;
}

static int g_listen_fd = -1;

static void *accept_thread(void *arg) {
  (void)arg;
  for (;;) {
    int fd = accept(g_listen_fd, NULL, NULL);
    if (fd < 0) { if (errno == EINTR) continue; perror("accept"); continue; }
    pthread_t th;
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
    if (pthread_create(&th, &at, conn_thread, (void *)(intptr_t)fd) != 0) close(fd);
    pthread_attr_destroy(&at);
  }
  return NULL;
}

static void usage(const char *prog) {
  fprintf(stderr,
    "Usage: %s [options]\n"
    "  -m <path>         GGUF model (default: models/Qwen4-35B-A3B-Q4_K_M.gguf)\n"
    "  --host <addr>     Bind address (default 127.0.0.1)\n"
    "  --port <n>        Port (default 8091)\n"
    "  -c <ctx>          Context size (default 4096)\n"
    "  -t <threads>      Threads (default: physical cores)\n"
    "  --mtp             Enable MTP speculative decoding\n"
    "  --snapshots <n>   Recurrent-state snapshots kept for regenerate/edit (default 3, 0 = off, max 16)\n"
    "  --no-ple-pread    Use mmap instead of pread() for PLE table\n"
    "  --no-prefetch     Disable expert prefetch\n"
    "  --no-warm-dense   Disable dense weight warmup\n", prog);
}

int main(int argc, char **argv) {
  S.model_path = "models/Qwen4-35B-A3B-Q4_K_M.gguf";
  S.host = "127.0.0.1";
  S.port = 8091;
  S.max_ctx = 4096;
  S.ple_pread = S.prefetch = S.warm_dense = true;
  S.max_snapshots = 3;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "-m") && i + 1 < argc) S.model_path = argv[++i];
    else if (!strcmp(argv[i], "--host") && i + 1 < argc) S.host = argv[++i];
    else if (!strcmp(argv[i], "--port") && i + 1 < argc) S.port = atoi(argv[++i]);
    else if (!strcmp(argv[i], "-c") && i + 1 < argc) S.max_ctx = (uint32_t)atoi(argv[++i]);
    else if (!strcmp(argv[i], "-t") && i + 1 < argc) S.n_threads = (uint32_t)atoi(argv[++i]);
    else if (!strcmp(argv[i], "--snapshots") && i + 1 < argc) S.max_snapshots = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--mtp")) S.mtp = true;
    else if (!strcmp(argv[i], "--no-ple-pread")) S.ple_pread = false;
    else if (!strcmp(argv[i], "--no-prefetch")) S.prefetch = false;
    else if (!strcmp(argv[i], "--no-warm-dense")) S.warm_dense = false;
    else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { usage(argv[0]); return 0; }
    else { fprintf(stderr, "Unknown option: %s\n", argv[i]); usage(argv[0]); return 1; }
  }
  if (S.max_snapshots < 0) S.max_snapshots = 0;
  if (S.max_snapshots > MAX_SNAPSHOTS_HARD) S.max_snapshots = MAX_SNAPSHOTS_HARD;
  signal(SIGPIPE, SIG_IGN);

  /* listen first so /health can report "loading" */
  g_listen_fd = socket(AF_INET, SOCK_STREAM, 0);
  int one = 1;
  setsockopt(g_listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  struct sockaddr_in addr = { .sin_family = AF_INET, .sin_port = htons((uint16_t)S.port) };
  if (inet_pton(AF_INET, S.host, &addr.sin_addr) != 1) { fprintf(stderr, "bad host %s\n", S.host); return 1; }
  if (bind(g_listen_fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) { perror("bind"); return 1; }
  if (listen(g_listen_fd, 64) < 0) { perror("listen"); return 1; }
  pthread_t at;
  pthread_create(&at, NULL, accept_thread, NULL);
  fprintf(stderr, "[fast_server] listening on http://%s:%d — loading %s\n", S.host, S.port, S.model_path);

  double t0 = now_ms();
  if (!flModelLoad(&S.model, S.model_path, S.ple_pread, S.prefetch, S.warm_dense)) {
    fprintf(stderr, "[fast_server] failed to load model\n");
    atomic_store(&S.ready, -1);
    sleep(2);
    return 1;
  }
  if (!flCtxInit(&S.ctx, &S.model, S.max_ctx, S.n_threads, S.mtp)) {
    fprintf(stderr, "[fast_server] failed to init context\n");
    atomic_store(&S.ready, -1);
    sleep(2);
    return 1;
  }
  S.load_ms = now_ms() - t0;
  S.cache_tok = (int32_t *)malloc(((size_t)S.max_ctx + 16) * sizeof(int32_t));
  g_logits_tmp = (float *)malloc((size_t)S.model.hp.n_vocab * sizeof(float));
  g_cand_id = (int32_t *)malloc(CAND_MAX * sizeof(int32_t));
  g_cand_v = (float *)malloc(CAND_MAX * sizeof(float));
  {
    int32_t te[8];
    if (flTokenize(&S.model.tok, "</think>", te, 8) == 1) g_think_end_id = te[0];
  }
  atomic_store(&S.ready, 1);
  fprintf(stderr, "[fast_server] ready: load=%.0f ms threads=%u ctx=%u mtp=%s snapshots=%d\n",
          S.load_ms, S.ctx.n_threads, S.max_ctx, S.ctx.enable_mtp ? "on" : "off", S.max_snapshots);

  /* engine loop */
  for (;;) {
    pthread_mutex_lock(&g_mu);
    while (!g_q_head && !atomic_load(&g_reset_req)) pthread_cond_wait(&g_cv_job, &g_mu);
    Job *job = g_q_head;
    if (job) { g_q_head = job->next; if (!g_q_head) g_q_tail = NULL; }
    pthread_mutex_unlock(&g_mu);

    if (atomic_exchange(&g_reset_req, 0)) {
      cache_reset();
      snap_clear_all();
      reply_clear_all();
      fprintf(stderr, "[fast_server] cache reset\n");
    }
    if (!job) continue;

    atomic_store(&S.abort_flag, 0);
    atomic_store(&S.busy, 1);
    handle_chat(job->fd, job->body, job->blen);
    atomic_store(&S.busy, 0);
    atomic_store(&S.abort_flag, 0);

    pthread_mutex_lock(&g_mu);
    job->done = true;
    pthread_cond_broadcast(&g_cv_done);
    pthread_mutex_unlock(&g_mu);
  }
  return 0;
}
