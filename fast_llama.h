#ifndef FAST_LLAMA_H
#define FAST_LLAMA_H

/*
 * fast_llama.h — Single-header C11 LLM inference engine built on nn.h
 *
 * Targets Qwen4-35B-A3B (GGUF architecture `qwen4exp`) on x86_64 AVX2+FMA+F16C
 * CPUs with RAM-aware NVMe streaming:
 *   - Zero-copy GGUF v3 mmap loader + zero-page-cache-pollution pread() for PLE
 *   - Router-to-expert overlapped madvise(MADV_WILLNEED) prefetching
 *   - Dynamic atomic work-stealing MoE via nnPoolRunDynamic
 *   - Quantize-once Q8_K / Q8_0 input reuse across sibling projections
 *   - 4-row register-blocked AVX2+FMA kernels for F32/F16/BF16/Q4_0/Q8_0/Q3_K/Q4_K/Q5_K/Q6_K
 *   - Exact qwen4exp: 4-stream Hyper-Connections, PLE n-gram hash + dilated conv1d,
 *     30 Gated DeltaNet layers (sigmoid-gated RMSNorm), 10 Qwen Sparse Attention
 *     layers (4-token k-pool indexer, partial RoPE-64, FP16 KV cache), 8/256 MoE +
 *     sigmoid-gated shared expert, and optional MTP speculative decoding (blk.40)
 *
 * Usage:
 *   #define nn_core
 *   #define FAST_LLAMA_IMPLEMENTATION
 *   #include "fast_llama.h"
 */

#include "nn.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <errno.h>
#include <float.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- GGML Tensor Types ---- */

typedef enum {
  FL_TYPE_F32   = 0,
  FL_TYPE_F16   = 1,
  FL_TYPE_Q4_0  = 2,
  FL_TYPE_Q4_1  = 3,
  FL_TYPE_Q5_0  = 6,
  FL_TYPE_Q5_1  = 7,
  FL_TYPE_Q8_0  = 8,
  FL_TYPE_Q8_1  = 9,
  FL_TYPE_Q2_K  = 10,
  FL_TYPE_Q3_K  = 11,
  FL_TYPE_Q4_K  = 12,
  FL_TYPE_Q5_K  = 13,
  FL_TYPE_Q6_K  = 14,
  FL_TYPE_Q8_K  = 15,
  FL_TYPE_BF16  = 30,
} flType;

/* ---- Configuration & Limits ---- */

#define FL_MAX_LAYERS     64
#define FL_MAX_PLE_NGRAM  4
#define FL_MAX_PLE_HEADS  32
#define FL_MAX_EXPERT_USE 16
#define FL_MAX_HC         8
#define FL_QK_K           256
#define FL_K_SCALE_SIZE   12

/* ---- Packed GGML Quantization Block Structs ---- */

#pragma pack(push, 1)

typedef struct {
  uint16_t d;      /* fp16 delta */
  uint8_t  qs[16]; /* 32 x 4-bit nibbles */
} flBlockQ4_0;     /* 18 bytes / 32 elements */

typedef struct {
  uint16_t d;      /* fp16 delta */
  int8_t   qs[32]; /* 32 x int8 */
} flBlockQ8_0;     /* 34 bytes / 32 elements */

typedef struct {
  uint8_t  hmask[FL_QK_K / 8];      /* 32 bytes: high bit */
  uint8_t  qs[FL_QK_K / 4];         /* 64 bytes: low 2 bits */
  uint8_t  scales[FL_K_SCALE_SIZE]; /* 12 bytes: 6-bit scales */
  uint16_t d;                       /* 2 bytes: fp16 super-block scale */
} flBlockQ3_K;                      /* 110 bytes / 256 elements */

typedef struct {
  uint16_t d;                       /* fp16 super-block scale */
  uint16_t dmin;                    /* fp16 super-block min */
  uint8_t  scales[FL_K_SCALE_SIZE]; /* 6-bit scales & mins */
  uint8_t  qs[FL_QK_K / 2];         /* 128 bytes: 4-bit quants */
} flBlockQ4_K;                      /* 144 bytes / 256 elements */

typedef struct {
  uint16_t d;                       /* fp16 super-block scale */
  uint16_t dmin;                    /* fp16 super-block min */
  uint8_t  scales[FL_K_SCALE_SIZE]; /* 6-bit scales & mins */
  uint8_t  qh[FL_QK_K / 8];         /* 32 bytes: 5th bit */
  uint8_t  qs[FL_QK_K / 2];         /* 128 bytes: low 4 bits */
} flBlockQ5_K;                      /* 176 bytes / 256 elements */

typedef struct {
  uint8_t  ql[FL_QK_K / 2];         /* 128 bytes: low 4 bits */
  uint8_t  qh[FL_QK_K / 4];         /* 64 bytes: high 2 bits */
  int8_t   scales[FL_QK_K / 16];    /* 16 bytes: int8 scales */
  uint16_t d;                       /* 2 bytes: fp16 super-block scale */
} flBlockQ6_K;                      /* 210 bytes / 256 elements */

typedef struct {
  float   d;                        /* fp32 delta */
  int8_t  qs[FL_QK_K];              /* 256 int8 quants */
  int16_t bsums[FL_QK_K / 16];      /* 16 block sums (16 elems each) */
} flBlockQ8_K;                      /* 292 bytes / 256 elements */

#pragma pack(pop)

/* ---- Model Hyperparameters ---- */

typedef struct {
  uint32_t block_count;             /* 41 (40 trunk + 1 MTP) */
  uint32_t n_layer;                 /* 40 */
  uint32_t n_layer_nextn;           /* 1 */
  uint32_t n_embd;                  /* 2048 */
  uint32_t n_vocab;                 /* 248320 */
  uint32_t n_ctx_train;             /* 1048576 */
  uint32_t n_head;                  /* 16 */
  uint32_t n_head_kv;               /* 2 */
  uint32_t head_dim_k;              /* 256 */
  uint32_t head_dim_v;              /* 256 */
  uint32_t rope_dim;                /* 64 */
  float    rope_freq_base;          /* 1e7 */
  int32_t  rope_sections[4];        /* {11, 11, 10, 0} */
  float    rms_eps;                 /* 1e-6 */

  /* MoE */
  uint32_t n_expert;                /* 256 */
  uint32_t n_expert_used;           /* 8 */
  uint32_t n_ff_exp;                /* 512 */
  uint32_t n_ff_shexp;              /* 512 */

  /* Gated DeltaNet */
  uint32_t ssm_d_conv;              /* 4 */
  uint32_t ssm_d_state;             /* 128 */
  uint32_t ssm_n_group;             /* 16 (num key heads) */
  uint32_t ssm_dt_rank;             /* 32 (num value heads) */
  uint32_t ssm_d_inner;             /* 4096 */
  bool     is_recurrent[FL_MAX_LAYERS];

  /* Hyper-Connections */
  uint32_t hc_mult;                 /* 4 */
  uint32_t hc_low_rank;             /* 256 */

  /* QSA Indexer */
  uint32_t idx_n_head;              /* 4 */
  uint32_t idx_head_dim;            /* 128 */
  uint32_t idx_top_k;               /* 2048 */
  uint32_t idx_kpool;               /* 4 */
  int32_t  compress_ratios[FL_MAX_LAYERS];

  /* PLE N-Gram Embeddings */
  bool     is_ple[FL_MAX_LAYERS];
  uint32_t ple_ngram_size;          /* 3 */
  uint32_t ple_heads_per_ngram;     /* 8 */
  uint32_t ple_n_heads;             /* 16 */
  uint32_t ple_head_dim;            /* 128 */
  uint32_t ple_conv_kernel;         /* 4 */
  int32_t  ple_eos_token_id;        /* 248044 */
  int32_t  ple_image_token_id;      /* 248056 */
  uint64_t ple_multipliers[FL_MAX_PLE_NGRAM];
  uint32_t ple_head_offsets[FL_MAX_PLE_HEADS];
  uint32_t ple_head_vocab_sizes[FL_MAX_PLE_HEADS];

  /* Special tokens */
  int32_t  bos_token_id;
  int32_t  eos_token_id;
} flHparams;

/* ---- Tensor Descriptor ---- */

typedef struct {
  const void *data;         /* pointer into mmap region (or NULL if absent) */
  uint64_t    file_offset;  /* absolute byte offset inside GGUF file */
  uint64_t    ne[4];        /* ne[0] = inner/cols, ne[1] = rows, ne[2] = experts */
  uint32_t    n_dims;
  flType      type;
  size_t      row_bytes;
  size_t      nbytes;
} flTensor;

/* ---- Per-Layer Weights ---- */

typedef struct {
  /* Hyper-Connections */
  flTensor hc_attn_norm;
  flTensor hc_attn_down_inject;
  flTensor hc_attn_up;
  flTensor hc_ffn_norm;
  flTensor hc_ffn_down_inject;
  flTensor hc_ffn_up;

  /* Full QSA Attention (il % 4 == 3 and MTP) */
  flTensor attn_q;
  flTensor attn_k;
  flTensor attn_v;
  flTensor attn_output;
  flTensor attn_q_norm;
  flTensor attn_k_norm;
  flTensor idx_q_proj;
  flTensor idx_k_proj;
  flTensor idx_q_norm;
  flTensor idx_k_norm;

  /* Gated DeltaNet Linear Attention (il % 4 != 3) */
  flTensor attn_qkv_gate;
  flTensor ssm_beta_alpha;
  flTensor ssm_conv1d;
  flTensor ssm_a;
  flTensor ssm_dt_bias;
  flTensor ssm_norm;
  flTensor ssm_out;

  /* PLE N-Gram Layer (blk.1) */
  flTensor ple_key;
  flTensor ple_value;
  flTensor ple_norm_key;
  flTensor ple_norm_query;
  flTensor ple_norm_conv;
  flTensor ple_conv1d;

  /* MoE + Shared Expert */
  flTensor ffn_gate_inp;
  flTensor ffn_gate_exps;
  flTensor ffn_up_exps;
  flTensor ffn_down_exps;
  flTensor ffn_gate_inp_shexp;
  flTensor ffn_gate_shexp;
  flTensor ffn_up_shexp;
  flTensor ffn_down_shexp;

  /* MTP extra tensors (blk.40 only) */
  flTensor nextn_eh_proj;
  flTensor nextn_enorm;
  flTensor nextn_hnorm;
  flTensor nextn_hc_head_norm;
  flTensor nextn_hc_head_down;
  flTensor nextn_hc_head_up;
} flLayer;

/* ---- Tokenizer ---- */

typedef struct {
  uint64_t hash;
  int32_t  id;
} flTokMapEntry;

typedef struct {
  char         **tokens;
  uint32_t      *tok_lens;
  int32_t       *tok_types;
  uint32_t       n_vocab;

  flTokMapEntry *tok_map;
  size_t         tok_map_cap;

  flTokMapEntry *merge_map;
  size_t         merge_map_cap;

  int32_t       *special_ids;
  uint32_t       n_special;

  /* GPT-2 byte <-> unicode codepoint tables */
  uint32_t       byte_to_cp[256];
  int16_t        cp_to_byte[512];

  bool           loaded;
} flTokenizer;

/* ---- Loaded Model ---- */

typedef struct {
  flHparams   hp;
  flTokenizer tok;

  int         fd;
  uint8_t    *mmap_base;
  size_t      mmap_size;
  uint64_t    data_offset;
  uint64_t    alignment;

  /* Global tensors */
  flTensor    token_embd;
  flTensor    per_layer_token_embd;
  flTensor    output_hc_norm;
  flTensor    output_hc_down;
  flTensor    output_hc_up;
  flTensor    output;

  flLayer     layers[FL_MAX_LAYERS];
  flLayer     mtp;
  bool        has_mtp;

  /* Runtime options */
  bool        use_ple_pread;
  bool        prefetch_experts;
  bool        warm_dense;
} flModel;

/* ---- Telemetry ---- */

typedef struct {
  double load_ms;
  double prefill_ms;
  double decode_ms;
  size_t prefill_tokens;
  size_t decode_tokens;
  double ttft_ms;

  /* Per-component breakdown (seconds) */
  double t_ple;
  double t_hc;
  double t_gdn;
  double t_qsa;
  double t_moe;
  double t_shexp;
  double t_lmhead;

  /* MTP stats */
  size_t mtp_drafts;
  size_t mtp_accepts;
} flStats;

/* ---- Inference Context & KV / Recurrent State ---- */

typedef struct {
  flModel *model;
  uint32_t max_ctx;
  uint32_t n_threads;
  bool     enable_mtp;
  bool     use_ple_pread;
  bool     prefetch_experts;

  /* Sequence state */
  uint32_t pos;
  int32_t *prev_toks;       /* [max_ctx + 4] for PLE n-gram hashing */

  /* Full-attention KV cache (FP16) for 10 trunk QSA layers + 1 optional MTP layer */
  uint16_t *k_cache[FL_MAX_LAYERS];
  uint16_t *v_cache[FL_MAX_LAYERS];
  float    *idx_k_raw[FL_MAX_LAYERS];   /* [max_ctx * idx_head_dim] */
  float    *idx_k_pool[FL_MAX_LAYERS];  /* [(max_ctx / kpool) * idx_head_dim] */
  uint16_t *mtp_k_cache;
  uint16_t *mtp_v_cache;
  float    *mtp_idx_k_raw;
  float    *mtp_idx_k_pool;

  /* Recurrent DeltaNet states (FP32) + optional shadow states for O(1) MTP rollback */
  float    *ssm_state[FL_MAX_LAYERS];      /* [32 * 128 * 128] per recurrent layer */
  float    *ssm_shadow[FL_MAX_LAYERS];
  float    *conv_state[FL_MAX_LAYERS];     /* [3 * 8192] per recurrent layer */
  float    *conv_shadow[FL_MAX_LAYERS];
  float    *ple_conv_state;                /* [9 * 8192] */
  float    *ple_conv_shadow;

  /* Saved trunk residual for MTP input */
  float    *last_res_hc;                   /* [hc_mult * n_embd] */

  /* Precomputed RoPE cos/sin table for partial rotary dim */
  float    *rope_cos;                      /* [max_ctx * (rope_dim / 2)] */
  float    *rope_sin;

  /* Reusable scratch arena & output logits */
  nnArena   arena;
  float    *logits;                        /* [n_vocab] */
  float    *logits_draft;                  /* [n_vocab] for MTP */

  /* Telemetry */
  flStats   stats;
} flContext;

/* ---- Sampler Config ---- */

typedef struct {
  float    temp;
  int      top_k;
  float    top_p;
  uint64_t seed;
} flSampleParams;

/* ---- Public API ---- */

bool   flModelLoad(flModel *m, const char *path, bool use_ple_pread, bool prefetch_experts, bool warm_dense);
void   flModelFree(flModel *m);

bool   flCtxInit(flContext *ctx, flModel *m, uint32_t max_ctx, uint32_t n_threads, bool enable_mtp);
void   flCtxReset(flContext *ctx);
void   flCtxFree(flContext *ctx);

/* Tokenize text into out_ids (returns count, or -1 on error) */
int    flTokenize(const flTokenizer *tok, const char *text, int32_t *out_ids, int max_ids);
/* Detokenize a single token id to raw UTF-8 bytes */
size_t flDetokenize(const flTokenizer *tok, int32_t id, char *out, size_t cap);

/* Forward pass: feeds n_tokens starting at ctx->pos; computes logits for last token */
bool   flForward(flContext *ctx, const int32_t *tokens, uint32_t n_tokens);
/* Forward pass for MTP draft token prediction given last trunk token */
int32_t flMtpDraft(flContext *ctx, int32_t last_token);
/* Verify 2-token batch [t1, t_draft] with O(1) shadow-state rollback; returns accepted count (1 or 2) */
int    flMtpStep(flContext *ctx, int32_t t1, int32_t t_draft, const flSampleParams *sp, int32_t *out_tokens);

/* Sampling */
int32_t flSample(const float *logits, uint32_t vocab, const flSampleParams *sp);
int32_t flArgmax(const float *logits, uint32_t vocab);

/* Low-level helpers exposed for unit testing */
float  flFp16ToF32(uint16_t h);
uint16_t flF32ToFp16(float f);
float  flBf16ToF32(uint16_t b);
size_t flTypeBlockSize(flType t);
size_t flTypeBlockElems(flType t);
size_t flRowBytes(flType t, size_t ne0);
void   flQuantizeQ8_0(const float *x, flBlockQ8_0 *y, size_t k);
void   flQuantizeQ8_K(const float *x, flBlockQ8_K *y, size_t k);
void   flDequantRow(const void *src, flType type, float *dst, size_t k);
float  flVecDotScalar(const void *w, flType wtype, const float *x, size_t k);
void   flMatVec(const flTensor *W, const float *x_f32, const void *x_q8, flType x_qtype, float *y);
void   flPleHash(const flHparams *hp, const int32_t *prev_toks, uint32_t seq_pos, int32_t tok, uint32_t *out_rows);
void   flApplyRoPE(float *x, uint32_t n_heads, uint32_t head_dim, uint32_t rope_dim,
                   const float *cos_row, const float *sin_row);
void   flHcMix(const float *res_hc, const flTensor *w_norm, const flTensor *w_down_inject,
               const flTensor *w_up, uint32_t n_embd, uint32_t hc, uint32_t hc_lr,
               float eps, float *mixed_out, float *inject_out, float *scratch);
void   flHcCombine(float *res_hc, const float *block_out, const float *inject,
                   uint32_t n_embd, uint32_t hc);

#ifdef __cplusplus
}
#endif

#endif /* FAST_LLAMA_H */

#ifdef FAST_LLAMA_IMPLEMENTATION

/* ============================================================================
 * Section A: Exact GGML Quantization, F16/BF16, & AVX2+FMA Dot-Product Kernels
 * ============================================================================ */

static inline uint16_t fl__f32_to_fp16_portable(float f) {
  uint32_t x;
  memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000u;
  int32_t  exp  = (int32_t)((x >> 23) & 0xffu) - 127 + 15;
  uint32_t mant = x & 0x007fffffu;
  if (exp <= 0) {
    if (exp < -10) return (uint16_t)sign;
    mant = (mant | 0x00800000u) >> (1 - exp);
    return (uint16_t)(sign | ((mant + 0x00001000u) >> 13));
  }
  if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
  return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x00001000u) >> 13));
}

static inline float fl__fp16_to_f32_portable(uint16_t h) {
  uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
  uint32_t exp  = (h >> 10) & 0x1fu;
  uint32_t mant = h & 0x03ffu;
  uint32_t out;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      exp = 1;
      while (!(mant & 0x0400u)) { mant <<= 1; exp--; }
      mant &= 0x03ffu;
      out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7f800000u | (mant << 13);
  } else {
    out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float f;
  memcpy(&f, &out, 4);
  return f;
}

float flFp16ToF32(uint16_t h) {
#if defined(__F16C__)
  return _cvtsh_ss(h);
#else
  return fl__fp16_to_f32_portable(h);
#endif
}

uint16_t flF32ToFp16(float f) {
#if defined(__F16C__)
  return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#else
  return fl__f32_to_fp16_portable(f);
#endif
}

float flBf16ToF32(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

size_t flTypeBlockSize(flType t) {
  switch (t) {
    case FL_TYPE_F32:  return 4;
    case FL_TYPE_F16:  return 2;
    case FL_TYPE_BF16: return 2;
    case FL_TYPE_Q4_0: return sizeof(flBlockQ4_0);
    case FL_TYPE_Q8_0: return sizeof(flBlockQ8_0);
    case FL_TYPE_Q3_K: return sizeof(flBlockQ3_K);
    case FL_TYPE_Q4_K: return sizeof(flBlockQ4_K);
    case FL_TYPE_Q5_K: return sizeof(flBlockQ5_K);
    case FL_TYPE_Q6_K: return sizeof(flBlockQ6_K);
    case FL_TYPE_Q8_K: return sizeof(flBlockQ8_K);
    default: return 0;
  }
}

size_t flTypeBlockElems(flType t) {
  switch (t) {
    case FL_TYPE_F32:
    case FL_TYPE_F16:
    case FL_TYPE_BF16: return 1;
    case FL_TYPE_Q4_0:
    case FL_TYPE_Q8_0: return 32;
    case FL_TYPE_Q3_K:
    case FL_TYPE_Q4_K:
    case FL_TYPE_Q5_K:
    case FL_TYPE_Q6_K:
    case FL_TYPE_Q8_K: return FL_QK_K;
    default: return 0;
  }
}

size_t flRowBytes(flType t, size_t ne0) {
  size_t be = flTypeBlockElems(t);
  size_t bs = flTypeBlockSize(t);
  if (be == 0 || bs == 0) return 0;
  return (ne0 / be) * bs;
}

static inline void fl__get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
  if (j < 4) {
    *d = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    *m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
  }
}

/* Quantize float[k] -> Q8_0 (k multiple of 32) */
void flQuantizeQ8_0(const float *x, flBlockQ8_0 *y, size_t k) {
  size_t nb = k / 32;
  for (size_t i = 0; i < nb; i++) {
    const float *xb = x + i * 32;
    float amax = 0.0f;
#ifdef NN_USE_AVX2_F32
    const __m256 sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    __m256 v0 = _mm256_and_ps(_mm256_loadu_ps(xb +  0), sign_mask);
    __m256 v1 = _mm256_and_ps(_mm256_loadu_ps(xb +  8), sign_mask);
    __m256 v2 = _mm256_and_ps(_mm256_loadu_ps(xb + 16), sign_mask);
    __m256 v3 = _mm256_and_ps(_mm256_loadu_ps(xb + 24), sign_mask);
    __m256 vm = _mm256_max_ps(_mm256_max_ps(v0, v1), _mm256_max_ps(v2, v3));
    amax = nn__hmax256_ps(vm);
#else
    for (int j = 0; j < 32; j++) {
      float a = fabsf(xb[j]);
      if (a > amax) amax = a;
    }
#endif
    float d = amax / 127.0f;
    float id = d != 0.0f ? 1.0f / d : 0.0f;
    y[i].d = flF32ToFp16(d);
    for (int j = 0; j < 32; j++) {
      y[i].qs[j] = (int8_t)lrintf(xb[j] * id);
    }
  }
}

/* Quantize float[k] -> Q8_K (k multiple of 256), matching llama.cpp quantize_row_q8_K_ref */
void flQuantizeQ8_K(const float *x, flBlockQ8_K *y, size_t k) {
  size_t nb = k / FL_QK_K;
  for (size_t i = 0; i < nb; i++) {
    const float *xb = x + i * FL_QK_K;
    float maxv = 0.0f;
    float amax = 0.0f;
    for (int j = 0; j < FL_QK_K; j++) {
      float ax = fabsf(xb[j]);
      if (ax > amax) {
        amax = ax;
        maxv = xb[j];
      }
    }
    if (amax == 0.0f) {
      y[i].d = 0.0f;
      memset(y[i].qs, 0, FL_QK_K);
      memset(y[i].bsums, 0, sizeof(y[i].bsums));
      continue;
    }
    float iscale = -127.0f / maxv;
    for (int j = 0; j < FL_QK_K; j++) {
      int v = (int)lrintf(iscale * xb[j]);
      if (v > 127) v = 127;
      else if (v < -128) v = -128;
      y[i].qs[j] = (int8_t)v;
    }
    for (int j = 0; j < FL_QK_K / 16; j++) {
      int sum = 0;
      for (int l = 0; l < 16; l++) sum += y[i].qs[j * 16 + l];
      y[i].bsums[j] = (int16_t)sum;
    }
    y[i].d = 1.0f / iscale;
  }
}

/* Exact row dequantizers for all 9 supported dtypes */
void flDequantRow(const void *src, flType type, float *dst, size_t k) {
  switch (type) {
    case FL_TYPE_F32:
      memcpy(dst, src, k * sizeof(float));
      return;
    case FL_TYPE_F16: {
      const uint16_t *p = (const uint16_t *)src;
      for (size_t i = 0; i < k; i++) dst[i] = flFp16ToF32(p[i]);
      return;
    }
    case FL_TYPE_BF16: {
      const uint16_t *p = (const uint16_t *)src;
      for (size_t i = 0; i < k; i++) dst[i] = flBf16ToF32(p[i]);
      return;
    }
    case FL_TYPE_Q4_0: {
      const flBlockQ4_0 *b = (const flBlockQ4_0 *)src;
      size_t nb = k / 32;
      for (size_t i = 0; i < nb; i++) {
        float d = flFp16ToF32(b[i].d);
        float *o = dst + i * 32;
        for (int j = 0; j < 16; j++) {
          int x0 = (b[i].qs[j] & 0x0F) - 8;
          int x1 = (b[i].qs[j] >> 4) - 8;
          o[j]      = (float)x0 * d;
          o[j + 16] = (float)x1 * d;
        }
      }
      return;
    }
    case FL_TYPE_Q8_0: {
      const flBlockQ8_0 *b = (const flBlockQ8_0 *)src;
      size_t nb = k / 32;
      for (size_t i = 0; i < nb; i++) {
        float d = flFp16ToF32(b[i].d);
        float *o = dst + i * 32;
        for (int j = 0; j < 32; j++) o[j] = (float)b[i].qs[j] * d;
      }
      return;
    }
    case FL_TYPE_Q3_K: {
      const flBlockQ3_K *b = (const flBlockQ3_K *)src;
      size_t nb = k / FL_QK_K;
      const uint32_t kmask1 = 0x03030303u;
      const uint32_t kmask2 = 0x0f0f0f0fu;
      for (size_t i = 0; i < nb; i++) {
        const float d_all = flFp16ToF32(b[i].d);
        const uint8_t *q = b[i].qs;
        const uint8_t *hm = b[i].hmask;
        uint8_t m = 1;
        uint32_t aux[4];
        memcpy(aux, b[i].scales, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const int8_t *scales = (const int8_t *)aux;
        int is = 0;
        float *o = dst + i * FL_QK_K;
        for (int n = 0; n < FL_QK_K; n += 128) {
          int shift = 0;
          for (int j = 0; j < 4; j++) {
            float dl = d_all * (float)(scales[is++] - 32);
            for (int l = 0; l < 16; l++) {
              *o++ = dl * (float)((int8_t)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
            }
            dl = d_all * (float)(scales[is++] - 32);
            for (int l = 0; l < 16; l++) {
              *o++ = dl * (float)((int8_t)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
            }
            shift += 2;
            m <<= 1;
          }
          q += 32;
        }
      }
      return;
    }
    case FL_TYPE_Q4_K: {
      const flBlockQ4_K *b = (const flBlockQ4_K *)src;
      size_t nb = k / FL_QK_K;
      for (size_t i = 0; i < nb; i++) {
        const float d = flFp16ToF32(b[i].d);
        const float min = flFp16ToF32(b[i].dmin);
        const uint8_t *q = b[i].qs;
        int is = 0;
        float *o = dst + i * FL_QK_K;
        for (int j = 0; j < FL_QK_K; j += 64) {
          uint8_t sc, m;
          fl__get_scale_min_k4(is + 0, b[i].scales, &sc, &m);
          float d1 = d * sc, m1 = min * m;
          fl__get_scale_min_k4(is + 1, b[i].scales, &sc, &m);
          float d2 = d * sc, m2 = min * m;
          for (int l = 0; l < 32; l++) *o++ = d1 * (float)(q[l] & 0xF) - m1;
          for (int l = 0; l < 32; l++) *o++ = d2 * (float)(q[l] >> 4)  - m2;
          q += 32;
          is += 2;
        }
      }
      return;
    }
    case FL_TYPE_Q5_K: {
      const flBlockQ5_K *b = (const flBlockQ5_K *)src;
      size_t nb = k / FL_QK_K;
      for (size_t i = 0; i < nb; i++) {
        const float d = flFp16ToF32(b[i].d);
        const float min = flFp16ToF32(b[i].dmin);
        const uint8_t *ql = b[i].qs;
        const uint8_t *qh = b[i].qh;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        float *o = dst + i * FL_QK_K;
        for (int j = 0; j < FL_QK_K; j += 64) {
          uint8_t sc, m;
          fl__get_scale_min_k4(is + 0, b[i].scales, &sc, &m);
          float d1 = d * sc, m1 = min * m;
          fl__get_scale_min_k4(is + 1, b[i].scales, &sc, &m);
          float d2 = d * sc, m2 = min * m;
          for (int l = 0; l < 32; l++) *o++ = d1 * (float)((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
          for (int l = 0; l < 32; l++) *o++ = d2 * (float)((ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - m2;
          ql += 32;
          is += 2;
          u1 <<= 2;
          u2 <<= 2;
        }
      }
      return;
    }
    case FL_TYPE_Q6_K: {
      const flBlockQ6_K *b = (const flBlockQ6_K *)src;
      size_t nb = k / FL_QK_K;
      for (size_t i = 0; i < nb; i++) {
        const float d = flFp16ToF32(b[i].d);
        const uint8_t *ql = b[i].ql;
        const uint8_t *qh = b[i].qh;
        const int8_t *sc = b[i].scales;
        float *o = dst + i * FL_QK_K;
        for (int n = 0; n < FL_QK_K; n += 128) {
          for (int l = 0; l < 32; l++) {
            int is = l / 16;
            int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            int8_t q3 = (int8_t)((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
            int8_t q4 = (int8_t)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
            o[l +  0] = d * sc[is + 0] * q1;
            o[l + 32] = d * sc[is + 2] * q2;
            o[l + 64] = d * sc[is + 4] * q3;
            o[l + 96] = d * sc[is + 6] * q4;
          }
          o += 128;
          ql += 64;
          qh += 32;
          sc += 8;
        }
      }
      return;
    }
    default:
      memset(dst, 0, k * sizeof(float));
      return;
  }
}

/* Scalar reference dot product for unit testing */
float flVecDotScalar(const void *w, flType wtype, const float *x, size_t k) {
  float buf[FL_QK_K];
  double acc = 0.0;
  size_t be = flTypeBlockElems(wtype);
  size_t bs = flTypeBlockSize(wtype);
  if (be == 1) {
    if (wtype == FL_TYPE_F32) {
      const float *p = (const float *)w;
      for (size_t i = 0; i < k; i++) acc += (double)p[i] * (double)x[i];
    } else if (wtype == FL_TYPE_F16) {
      const uint16_t *p = (const uint16_t *)w;
      for (size_t i = 0; i < k; i++) acc += (double)flFp16ToF32(p[i]) * (double)x[i];
    } else if (wtype == FL_TYPE_BF16) {
      const uint16_t *p = (const uint16_t *)w;
      for (size_t i = 0; i < k; i++) acc += (double)flBf16ToF32(p[i]) * (double)x[i];
    }
    return (float)acc;
  }
  const uint8_t *wp = (const uint8_t *)w;
  for (size_t off = 0; off < k; off += be) {
    flDequantRow(wp, wtype, buf, be);
    for (size_t j = 0; j < be; j++) acc += (double)buf[j] * (double)x[off + j];
    wp += bs;
  }
  return (float)acc;
}

/* ---- Fast AVX2+FMA Quantized Dot-Product Kernels ---- */

static inline float fl__vec_dot_q8_0_q8_0(size_t nb, const flBlockQ8_0 * __restrict w,
                                          const flBlockQ8_0 * __restrict x) {
#ifdef NN_USE_AVX2_F32
  __m256 acc = _mm256_setzero_ps();
  const __m256i ones = _mm256_set1_epi16(1);
  for (size_t i = 0; i < nb; i++) {
    __m256i vw = _mm256_loadu_si256((const __m256i *)w[i].qs);
    __m256i vx = _mm256_loadu_si256((const __m256i *)x[i].qs);
    __m256i ax = _mm256_sign_epi8(vw, vw);
    __m256i sy = _mm256_sign_epi8(vx, vw);
    __m256i prod16 = _mm256_maddubs_epi16(ax, sy);
    __m256i prod32 = _mm256_madd_epi16(prod16, ones);
    float d = flFp16ToF32(w[i].d) * flFp16ToF32(x[i].d);
    acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(prod32), acc);
  }
  return nn__hsum256_ps(acc);
#else
  float acc = 0.0f;
  for (size_t i = 0; i < nb; i++) {
    int32_t s = 0;
    for (int j = 0; j < 32; j++) s += (int32_t)w[i].qs[j] * (int32_t)x[i].qs[j];
    acc += (flFp16ToF32(w[i].d) * flFp16ToF32(x[i].d)) * (float)s;
  }
  return acc;
#endif
}

static inline float fl__vec_dot_q4_0_q8_0(size_t nb, const flBlockQ4_0 * __restrict w,
                                          const flBlockQ8_0 * __restrict x) {
#ifdef NN_USE_AVX2_F32
  __m256 acc = _mm256_setzero_ps();
  const __m256i lowMask = _mm256_set1_epi8(0x0f);
  const __m256i off = _mm256_set1_epi8(8);
  const __m256i ones = _mm256_set1_epi16(1);
  for (size_t i = 0; i < nb; i++) {
    __m128i raw = _mm_loadu_si128((const __m128i *)w[i].qs);
    __m256i bytes = _mm256_set_m128i(_mm_srli_epi16(raw, 4), raw);
    __m256i vw = _mm256_sub_epi8(_mm256_and_si256(bytes, lowMask), off);
    __m256i vx = _mm256_loadu_si256((const __m256i *)x[i].qs);
    __m256i ax = _mm256_sign_epi8(vw, vw);
    __m256i sy = _mm256_sign_epi8(vx, vw);
    __m256i prod16 = _mm256_maddubs_epi16(ax, sy);
    __m256i prod32 = _mm256_madd_epi16(prod16, ones);
    float d = flFp16ToF32(w[i].d) * flFp16ToF32(x[i].d);
    acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(prod32), acc);
  }
  return nn__hsum256_ps(acc);
#else
  float acc = 0.0f;
  for (size_t i = 0; i < nb; i++) {
    int32_t s = 0;
    for (int j = 0; j < 16; j++) {
      s += ((int32_t)(w[i].qs[j] & 0x0f) - 8) * (int32_t)x[i].qs[j];
      s += ((int32_t)(w[i].qs[j] >> 4) - 8)   * (int32_t)x[i].qs[j + 16];
    }
    acc += (flFp16ToF32(w[i].d) * flFp16ToF32(x[i].d)) * (float)s;
  }
  return acc;
#endif
}

static inline float fl__vec_dot_q3_K_q8_K(size_t nb, const flBlockQ3_K * __restrict w,
                                          const flBlockQ8_K * __restrict x) {
  const uint32_t kmask1 = 0x03030303u;
  const uint32_t kmask2 = 0x0f0f0f0fu;
  float sumf = 0.0f;
  for (size_t i = 0; i < nb; i++) {
    const float d = flFp16ToF32(w[i].d) * x[i].d;
    const uint8_t *q = w[i].qs;
    const uint8_t *hm = w[i].hmask;
    const int8_t *q8 = x[i].qs;
    uint32_t aux[4];
    memcpy(aux, w[i].scales, 12);
    uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    const int8_t *scales = (const int8_t *)aux;
    int32_t sumi = 0;
    uint8_t m = 1;
    int is = 0;
#ifdef NN_USE_AVX2_F32
    const __m256i mask2 = _mm256_set1_epi8(3);
    const __m256i four  = _mm256_set1_epi8(4);
    const __m256i ones  = _mm256_set1_epi16(1);
    for (int n = 0; n < FL_QK_K; n += 128) {
      __m256i qbits = _mm256_loadu_si256((const __m256i *)q);
      __m256i hbits = _mm256_loadu_si256((const __m256i *)hm);
      for (int j = 0; j < 4; j++) {
        __m256i l2 = _mm256_and_si256(qbits, mask2);
        __m256i hb = _mm256_and_si256(hbits, _mm256_set1_epi8((char)m));
        __m256i sub = _mm256_and_si256(_mm256_cmpeq_epi8(hb, _mm256_setzero_si256()), four);
        __m256i wq = _mm256_sub_epi8(l2, sub);
        __m256i xq = _mm256_loadu_si256((const __m256i *)q8);
        __m256i p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(wq, wq), _mm256_sign_epi8(xq, wq));
        __m256i p32 = _mm256_madd_epi16(p16, ones);
        /* Low 128-bit lane = first 16 elems (scale[is]), high 128-bit lane = next 16 elems (scale[is+1]) */
        __m128i lo = _mm256_castsi256_si128(p32);
        __m128i hi = _mm256_extracti128_si256(p32, 1);
        lo = _mm_hadd_epi32(lo, hi);
        lo = _mm_hadd_epi32(lo, lo);
        sumi += _mm_cvtsi128_si32(lo) * (scales[is + 0] - 32);
        sumi += _mm_extract_epi32(lo, 1) * (scales[is + 1] - 32);
        is += 2;
        qbits = _mm256_srli_epi16(qbits, 2);
        m <<= 1;
        q8 += 32;
      }
      q += 32;
    }
#else
    for (int n = 0; n < FL_QK_K; n += 128) {
      int shift = 0;
      for (int j = 0; j < 4; j++) {
        int s0 = 0, s1 = 0;
        for (int l = 0; l < 16; l++) {
          s0 += ((int8_t)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4)) * q8[l];
          s1 += ((int8_t)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4)) * q8[l + 16];
        }
        sumi += s0 * (scales[is++] - 32) + s1 * (scales[is++] - 32);
        shift += 2;
        m <<= 1;
        q8 += 32;
      }
      q += 32;
    }
#endif
    sumf += d * (float)sumi;
  }
  return sumf;
}

static inline float fl__vec_dot_q4_K_q8_K(size_t nb, const flBlockQ4_K * __restrict w,
                                          const flBlockQ8_K * __restrict x) {
  float sumf = 0.0f;
  for (size_t i = 0; i < nb; i++) {
    const float d = flFp16ToF32(w[i].d) * x[i].d;
    const float dmin = flFp16ToF32(w[i].dmin) * x[i].d;
    const uint8_t *q4 = w[i].qs;
    const int8_t *q8 = x[i].qs;
    int32_t summs = 0;
    int32_t sumi = 0;
    int is = 0;
#ifdef NN_USE_AVX2_F32
    const __m256i mask4 = _mm256_set1_epi8(0x0f);
    const __m256i ones  = _mm256_set1_epi16(1);
    for (int j = 0; j < FL_QK_K; j += 64) {
      uint8_t sc0, m0, sc1, m1;
      fl__get_scale_min_k4(is + 0, w[i].scales, &sc0, &m0);
      fl__get_scale_min_k4(is + 1, w[i].scales, &sc1, &m1);
      summs += (int32_t)m0 * (x[i].bsums[is * 2 + 0] + x[i].bsums[is * 2 + 1]);
      summs += (int32_t)m1 * (x[i].bsums[is * 2 + 2] + x[i].bsums[is * 2 + 3]);

      __m256i rq = _mm256_loadu_si256((const __m256i *)q4);
      __m256i wlo = _mm256_and_si256(rq, mask4);
      __m256i whi = _mm256_and_si256(_mm256_srli_epi16(rq, 4), mask4);
      __m256i x0 = _mm256_loadu_si256((const __m256i *)(q8 + 0));
      __m256i x1 = _mm256_loadu_si256((const __m256i *)(q8 + 32));
      __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(wlo, x0), ones);
      __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(whi, x1), ones);
      __m128i s0 = _mm_add_epi32(_mm256_castsi256_si128(p0), _mm256_extracti128_si256(p0, 1));
      __m128i s1 = _mm_add_epi32(_mm256_castsi256_si128(p1), _mm256_extracti128_si256(p1, 1));
      s0 = _mm_hadd_epi32(s0, s1);
      s0 = _mm_hadd_epi32(s0, s0);
      sumi += _mm_cvtsi128_si32(s0) * (int32_t)sc0;
      sumi += _mm_extract_epi32(s0, 1) * (int32_t)sc1;
      q4 += 32;
      q8 += 64;
      is += 2;
    }
#else
    for (int j = 0; j < FL_QK_K; j += 64) {
      uint8_t sc0, m0, sc1, m1;
      fl__get_scale_min_k4(is + 0, w[i].scales, &sc0, &m0);
      fl__get_scale_min_k4(is + 1, w[i].scales, &sc1, &m1);
      summs += (int32_t)m0 * (x[i].bsums[is * 2 + 0] + x[i].bsums[is * 2 + 1]);
      summs += (int32_t)m1 * (x[i].bsums[is * 2 + 2] + x[i].bsums[is * 2 + 3]);
      int32_t s0 = 0, s1 = 0;
      for (int l = 0; l < 32; l++) s0 += (int32_t)(q4[l] & 0x0f) * q8[l];
      for (int l = 0; l < 32; l++) s1 += (int32_t)(q4[l] >> 4)   * q8[l + 32];
      sumi += s0 * sc0 + s1 * sc1;
      q4 += 32;
      q8 += 64;
      is += 2;
    }
#endif
    sumf += d * (float)sumi - dmin * (float)summs;
  }
  return sumf;
}

static inline float fl__vec_dot_q5_K_q8_K(size_t nb, const flBlockQ5_K * __restrict w,
                                          const flBlockQ8_K * __restrict x) {
  float sumf = 0.0f;
  for (size_t i = 0; i < nb; i++) {
    const float d = flFp16ToF32(w[i].d) * x[i].d;
    const float dmin = flFp16ToF32(w[i].dmin) * x[i].d;
    const uint8_t *ql = w[i].qs;
    const uint8_t *qh = w[i].qh;
    const int8_t *q8 = x[i].qs;
    int32_t summs = 0, sumi = 0;
    int is = 0;
    uint8_t u1 = 1, u2 = 2;
#ifdef NN_USE_AVX2_F32
    const __m256i mask4 = _mm256_set1_epi8(0x0f);
    const __m256i bit16 = _mm256_set1_epi8(16);
    const __m256i ones  = _mm256_set1_epi16(1);
    const __m256i vqh   = _mm256_loadu_si256((const __m256i *)qh);
    for (int j = 0; j < FL_QK_K; j += 64) {
      uint8_t sc0, m0, sc1, m1;
      fl__get_scale_min_k4(is + 0, w[i].scales, &sc0, &m0);
      fl__get_scale_min_k4(is + 1, w[i].scales, &sc1, &m1);
      summs += (int32_t)m0 * (x[i].bsums[is * 2 + 0] + x[i].bsums[is * 2 + 1]);
      summs += (int32_t)m1 * (x[i].bsums[is * 2 + 2] + x[i].bsums[is * 2 + 3]);

      __m256i rq = _mm256_loadu_si256((const __m256i *)ql);
      __m256i h0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(vqh, _mm256_set1_epi8((char)u1)), _mm256_set1_epi8((char)u1)), bit16);
      __m256i h1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(vqh, _mm256_set1_epi8((char)u2)), _mm256_set1_epi8((char)u2)), bit16);
      __m256i w0 = _mm256_or_si256(_mm256_and_si256(rq, mask4), h0);
      __m256i w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(rq, 4), mask4), h1);
      __m256i x0 = _mm256_loadu_si256((const __m256i *)(q8 + 0));
      __m256i x1 = _mm256_loadu_si256((const __m256i *)(q8 + 32));
      __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, x0), ones);
      __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(w1, x1), ones);
      __m128i s0 = _mm_add_epi32(_mm256_castsi256_si128(p0), _mm256_extracti128_si256(p0, 1));
      __m128i s1 = _mm_add_epi32(_mm256_castsi256_si128(p1), _mm256_extracti128_si256(p1, 1));
      s0 = _mm_hadd_epi32(s0, s1);
      s0 = _mm_hadd_epi32(s0, s0);
      sumi += _mm_cvtsi128_si32(s0) * (int32_t)sc0;
      sumi += _mm_extract_epi32(s0, 1) * (int32_t)sc1;
      ql += 32;
      q8 += 64;
      is += 2;
      u1 <<= 2;
      u2 <<= 2;
    }
#else
    for (int j = 0; j < FL_QK_K; j += 64) {
      uint8_t sc0, m0, sc1, m1;
      fl__get_scale_min_k4(is + 0, w[i].scales, &sc0, &m0);
      fl__get_scale_min_k4(is + 1, w[i].scales, &sc1, &m1);
      summs += (int32_t)m0 * (x[i].bsums[is * 2 + 0] + x[i].bsums[is * 2 + 1]);
      summs += (int32_t)m1 * (x[i].bsums[is * 2 + 2] + x[i].bsums[is * 2 + 3]);
      int32_t s0 = 0, s1 = 0;
      for (int l = 0; l < 32; l++) s0 += (int32_t)((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) * q8[l];
      for (int l = 0; l < 32; l++) s1 += (int32_t)((ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) * q8[l + 32];
      sumi += s0 * sc0 + s1 * sc1;
      ql += 32;
      q8 += 64;
      is += 2;
      u1 <<= 2;
      u2 <<= 2;
    }
#endif
    sumf += d * (float)sumi - dmin * (float)summs;
  }
  return sumf;
}

static inline float fl__vec_dot_q6_K_q8_K(size_t nb, const flBlockQ6_K * __restrict w,
                                          const flBlockQ8_K * __restrict x) {
  float sumf = 0.0f;
  for (size_t i = 0; i < nb; i++) {
    const float d = flFp16ToF32(w[i].d) * x[i].d;
    const uint8_t *ql = w[i].ql;
    const uint8_t *qh = w[i].qh;
    const int8_t *sc = w[i].scales;
    const int8_t *q8 = x[i].qs;
    int32_t sumi = 0;
#ifdef NN_USE_AVX2_F32
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m256i m2 = _mm256_set1_epi8(0x03);
    const __m256i s32 = _mm256_set1_epi8(32);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int n = 0; n < FL_QK_K; n += 128) {
      __m256i ql0 = _mm256_loadu_si256((const __m256i *)(ql + 0));
      __m256i ql1 = _mm256_loadu_si256((const __m256i *)(ql + 32));
      __m256i qhv = _mm256_loadu_si256((const __m256i *)qh);

      __m256i q1 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(qhv, m2), 4)), s32);
      __m256i q2 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m2), 4)), s32);
      __m256i q3 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m2), 4)), s32);
      __m256i q4 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m2), 4)), s32);

      __m256i x1 = _mm256_loadu_si256((const __m256i *)(q8 + 0));
      __m256i x2 = _mm256_loadu_si256((const __m256i *)(q8 + 32));
      __m256i x3 = _mm256_loadu_si256((const __m256i *)(q8 + 64));
      __m256i x4 = _mm256_loadu_si256((const __m256i *)(q8 + 96));

      __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(q1, q1), _mm256_sign_epi8(x1, q1)), ones);
      __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(q2, q2), _mm256_sign_epi8(x2, q2)), ones);
      __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(q3, q3), _mm256_sign_epi8(x3, q3)), ones);
      __m256i p4 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(q4, q4), _mm256_sign_epi8(x4, q4)), ones);

      __m128i h1 = _mm_hadd_epi32(_mm256_castsi256_si128(p1), _mm256_extracti128_si256(p1, 1)); h1 = _mm_hadd_epi32(h1, h1);
      __m128i h2 = _mm_hadd_epi32(_mm256_castsi256_si128(p2), _mm256_extracti128_si256(p2, 1)); h2 = _mm_hadd_epi32(h2, h2);
      __m128i h3 = _mm_hadd_epi32(_mm256_castsi256_si128(p3), _mm256_extracti128_si256(p3, 1)); h3 = _mm_hadd_epi32(h3, h3);
      __m128i h4 = _mm_hadd_epi32(_mm256_castsi256_si128(p4), _mm256_extracti128_si256(p4, 1)); h4 = _mm_hadd_epi32(h4, h4);

      sumi += _mm_cvtsi128_si32(h1) * sc[0] + _mm_extract_epi32(h1, 1) * sc[1];
      sumi += _mm_cvtsi128_si32(h2) * sc[2] + _mm_extract_epi32(h2, 1) * sc[3];
      sumi += _mm_cvtsi128_si32(h3) * sc[4] + _mm_extract_epi32(h3, 1) * sc[5];
      sumi += _mm_cvtsi128_si32(h4) * sc[6] + _mm_extract_epi32(h4, 1) * sc[7];

      q8 += 128; ql += 64; qh += 32; sc += 8;
    }
#else
    for (int n = 0; n < FL_QK_K; n += 128) {
      for (int l = 0; l < 32; l++) {
        int is = l / 16;
        int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
        int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
        int8_t q3 = (int8_t)((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
        int8_t q4 = (int8_t)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
        sumi += (int32_t)sc[is + 0] * q1 * q8[l +  0];
        sumi += (int32_t)sc[is + 2] * q2 * q8[l + 32];
        sumi += (int32_t)sc[is + 4] * q3 * q8[l + 64];
        sumi += (int32_t)sc[is + 6] * q4 * q8[l + 96];
      }
      q8 += 128;
      ql += 64;
      qh += 32;
      sc += 8;
    }
#endif
    sumf += d * (float)sumi;
  }
  return sumf;
}

static inline float fl__vec_dot_bf16_f32(size_t k, const uint16_t * __restrict w,
                                         const float * __restrict x) {
#ifdef NN_USE_AVX2_F32
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  size_t i = 0;
  for (; i + 16 <= k; i += 16) {
    __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w + i))), 16));
    __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w + i + 8))), 16));
    acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + i), acc0);
    acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + i + 8), acc1);
  }
  float s = nn__hsum256_ps(_mm256_add_ps(acc0, acc1));
  for (; i < k; i++) s += flBf16ToF32(w[i]) * x[i];
  return s;
#else
  float s = 0.0f;
  for (size_t i = 0; i < k; i++) s += flBf16ToF32(w[i]) * x[i];
  return s;
#endif
}

static inline float fl__vec_dot_f16_f32(size_t k, const uint16_t * __restrict w,
                                        const float * __restrict x) {
#if defined(NN_USE_AVX2_F32) && defined(__F16C__)
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  size_t i = 0;
  for (; i + 16 <= k; i += 16) {
    __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i)));
    __m256 w1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i + 8)));
    acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + i), acc0);
    acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + i + 8), acc1);
  }
  float s = nn__hsum256_ps(_mm256_add_ps(acc0, acc1));
  for (; i < k; i++) s += flFp16ToF32(w[i]) * x[i];
  return s;
#else
  float s = 0.0f;
  for (size_t i = 0; i < k; i++) s += flFp16ToF32(w[i]) * x[i];
  return s;
#endif
}

static inline float fl__dot_row(const void *wrow, flType wtype, size_t k,
                                const float *x_f32, const void *x_q8, flType x_qtype) {
  switch (wtype) {
    case FL_TYPE_F32:  return nnDot((const float *)wrow, x_f32, k);
    case FL_TYPE_F16:  return fl__vec_dot_f16_f32(k, (const uint16_t *)wrow, x_f32);
    case FL_TYPE_BF16: return fl__vec_dot_bf16_f32(k, (const uint16_t *)wrow, x_f32);
    case FL_TYPE_Q4_0:
      if (x_q8 && x_qtype == FL_TYPE_Q8_0)
        return fl__vec_dot_q4_0_q8_0(k / 32, (const flBlockQ4_0 *)wrow, (const flBlockQ8_0 *)x_q8);
      break;
    case FL_TYPE_Q8_0:
      if (x_q8 && x_qtype == FL_TYPE_Q8_0)
        return fl__vec_dot_q8_0_q8_0(k / 32, (const flBlockQ8_0 *)wrow, (const flBlockQ8_0 *)x_q8);
      break;
    case FL_TYPE_Q3_K:
      if (x_q8 && x_qtype == FL_TYPE_Q8_K)
        return fl__vec_dot_q3_K_q8_K(k / FL_QK_K, (const flBlockQ3_K *)wrow, (const flBlockQ8_K *)x_q8);
      break;
    case FL_TYPE_Q4_K:
      if (x_q8 && x_qtype == FL_TYPE_Q8_K)
        return fl__vec_dot_q4_K_q8_K(k / FL_QK_K, (const flBlockQ4_K *)wrow, (const flBlockQ8_K *)x_q8);
      break;
    case FL_TYPE_Q5_K:
      if (x_q8 && x_qtype == FL_TYPE_Q8_K)
        return fl__vec_dot_q5_K_q8_K(k / FL_QK_K, (const flBlockQ5_K *)wrow, (const flBlockQ8_K *)x_q8);
      break;
    case FL_TYPE_Q6_K:
      if (x_q8 && x_qtype == FL_TYPE_Q8_K)
        return fl__vec_dot_q6_K_q8_K(k / FL_QK_K, (const flBlockQ6_K *)wrow, (const flBlockQ8_K *)x_q8);
      break;
    default: break;
  }
  return flVecDotScalar(wrow, wtype, x_f32, k);
}

typedef struct {
  const uint8_t *wbase;
  size_t row_bytes;
  size_t rows;
  size_t cols;
  flType wtype;
  const float *x_f32;
  const void  *x_q8;
  flType       x_qtype;
  float       *y;
} fl__MatVecCtx;

static void fl__matvec_worker(int tid, int nt, void *vctx) {
  fl__MatVecCtx *c = (fl__MatVecCtx *)vctx;
  size_t r0 = (c->rows * (size_t)tid) / (size_t)nt;
  size_t r1 = (c->rows * (size_t)(tid + 1)) / (size_t)nt;
  for (size_t r = r0; r < r1; r++) {
    c->y[r] = fl__dot_row(c->wbase + r * c->row_bytes, c->wtype, c->cols,
                          c->x_f32, c->x_q8, c->x_qtype);
  }
}

void flMatVec(const flTensor *W, const float *x_f32, const void *x_q8, flType x_qtype, float *y) {
  assert(W && W->data);
  size_t rows = (size_t)W->ne[1];
  size_t cols = (size_t)W->ne[0];
  fl__MatVecCtx ctx = {
    .wbase = (const uint8_t *)W->data,
    .row_bytes = W->row_bytes,
    .rows = rows,
    .cols = cols,
    .wtype = W->type,
    .x_f32 = x_f32,
    .x_q8 = x_q8,
    .x_qtype = x_qtype,
    .y = y
  };
  if (rows * cols >= 65536u && nnGetNumThreads() > 1) {
    nnPoolRun(fl__matvec_worker, &ctx);
  } else {
    fl__matvec_worker(0, 1, &ctx);
  }
}

/* ============================================================================
 * Section B: Zero-Copy GGUF v3 Parser & qwen4exp Tensor Mapper
 * ============================================================================ */

enum {
  FL_GGUF_UINT8   = 0,
  FL_GGUF_INT8    = 1,
  FL_GGUF_UINT16  = 2,
  FL_GGUF_INT16   = 3,
  FL_GGUF_UINT32  = 4,
  FL_GGUF_INT32   = 5,
  FL_GGUF_FLOAT32 = 6,
  FL_GGUF_BOOL    = 7,
  FL_GGUF_STRING  = 8,
  FL_GGUF_ARRAY   = 9,
  FL_GGUF_UINT64  = 10,
  FL_GGUF_INT64   = 11,
  FL_GGUF_FLOAT64 = 12,
};

typedef struct {
  const uint8_t *base;
  size_t size;
  size_t off;
} fl__Reader;

static inline bool fl__rd_has(const fl__Reader *r, size_t n) {
  return r->off + n <= r->size && r->off + n >= r->off;
}
static inline uint8_t fl__rd_u8(fl__Reader *r) {
  uint8_t v = 0; if (fl__rd_has(r, 1)) { v = r->base[r->off++]; } return v;
}
static inline uint32_t fl__rd_u32(fl__Reader *r) {
  uint32_t v = 0; if (fl__rd_has(r, 4)) { memcpy(&v, r->base + r->off, 4); r->off += 4; } return v;
}
static inline int32_t fl__rd_i32(fl__Reader *r) {
  int32_t v = 0; if (fl__rd_has(r, 4)) { memcpy(&v, r->base + r->off, 4); r->off += 4; } return v;
}
static inline uint64_t fl__rd_u64(fl__Reader *r) {
  uint64_t v = 0; if (fl__rd_has(r, 8)) { memcpy(&v, r->base + r->off, 8); r->off += 8; } return v;
}
static inline int64_t fl__rd_i64(fl__Reader *r) {
  int64_t v = 0; if (fl__rd_has(r, 8)) { memcpy(&v, r->base + r->off, 8); r->off += 8; } return v;
}
static inline float fl__rd_f32(fl__Reader *r) {
  float v = 0; if (fl__rd_has(r, 4)) { memcpy(&v, r->base + r->off, 4); r->off += 4; } return v;
}
static inline double fl__rd_f64(fl__Reader *r) {
  double v = 0; if (fl__rd_has(r, 8)) { memcpy(&v, r->base + r->off, 8); r->off += 8; } return v;
}
static inline const char *fl__rd_str_view(fl__Reader *r, uint64_t *len_out) {
  uint64_t len = fl__rd_u64(r);
  if (!fl__rd_has(r, (size_t)len)) { *len_out = 0; return ""; }
  const char *s = (const char *)(r->base + r->off);
  r->off += (size_t)len;
  *len_out = len;
  return s;
}

static void fl__rd_skip_val(fl__Reader *r, uint32_t t) {
  switch (t) {
    case FL_GGUF_UINT8: case FL_GGUF_INT8: case FL_GGUF_BOOL: r->off += 1; break;
    case FL_GGUF_UINT16: case FL_GGUF_INT16: r->off += 2; break;
    case FL_GGUF_UINT32: case FL_GGUF_INT32: case FL_GGUF_FLOAT32: r->off += 4; break;
    case FL_GGUF_UINT64: case FL_GGUF_INT64: case FL_GGUF_FLOAT64: r->off += 8; break;
    case FL_GGUF_STRING: { uint64_t n = fl__rd_u64(r); r->off += (size_t)n; break; }
    case FL_GGUF_ARRAY: {
      uint32_t et = fl__rd_u32(r);
      uint64_t cnt = fl__rd_u64(r);
      if (et == FL_GGUF_UINT8 || et == FL_GGUF_INT8 || et == FL_GGUF_BOOL) r->off += (size_t)cnt;
      else if (et == FL_GGUF_UINT16 || et == FL_GGUF_INT16) r->off += (size_t)cnt * 2;
      else if (et == FL_GGUF_UINT32 || et == FL_GGUF_INT32 || et == FL_GGUF_FLOAT32) r->off += (size_t)cnt * 4;
      else if (et == FL_GGUF_UINT64 || et == FL_GGUF_INT64 || et == FL_GGUF_FLOAT64) r->off += (size_t)cnt * 8;
      else { for (uint64_t i = 0; i < cnt; i++) fl__rd_skip_val(r, et); }
      break;
    }
    default: break;
  }
}

static inline uint64_t fl__hash_bytes(const char *s, size_t n) {
  uint64_t h = 14695981039346656037ULL;
  for (size_t i = 0; i < n; i++) {
    h ^= (uint8_t)s[i];
    h *= 1099511628211ULL;
  }
  return h ? h : 1;
}

static void fl__tok_map_insert(flTokMapEntry *map, size_t cap, uint64_t h, int32_t id) {
  size_t mask = cap - 1;
  size_t idx = (size_t)h & mask;
  while (map[idx].hash != 0 && map[idx].hash != h) idx = (idx + 1) & mask;
  if (map[idx].hash == 0) { map[idx].hash = h; map[idx].id = id; }
}

static int32_t fl__tok_map_find(const flTokMapEntry *map, size_t cap, uint64_t h) {
  if (!map || cap == 0) return -1;
  size_t mask = cap - 1;
  size_t idx = (size_t)h & mask;
  while (map[idx].hash != 0) {
    if (map[idx].hash == h) return map[idx].id;
    idx = (idx + 1) & mask;
  }
  return -1;
}

static size_t fl__next_pow2(size_t x) {
  size_t p = 16;
  while (p < x) p <<= 1;
  return p;
}

static void fl__tok_init_byte_tables(flTokenizer *tok) {
  memset(tok->cp_to_byte, -1, sizeof(tok->cp_to_byte));
  uint32_t n = 0;
  for (int b = 0; b < 256; b++) {
    bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    if (direct) {
      tok->byte_to_cp[b] = (uint32_t)b;
      tok->cp_to_byte[b] = (int16_t)b;
    } else {
      tok->byte_to_cp[b] = 256u + n;
      tok->cp_to_byte[256u + n] = (int16_t)b;
      n++;
    }
  }
}

static void fl__tok_free(flTokenizer *tok) {
  if (tok->tokens) {
    for (uint32_t i = 0; i < tok->n_vocab; i++) free(tok->tokens[i]);
    free(tok->tokens);
  }
  free(tok->tok_lens);
  free(tok->tok_types);
  free(tok->tok_map);
  free(tok->merge_map);
  free(tok->special_ids);
  memset(tok, 0, sizeof(*tok));
}

static bool fl__assign_tensor(flModel *m, const char *name, const flTensor *t) {
  if (strcmp(name, "token_embd.weight") == 0)            { m->token_embd = *t; return true; }
  if (strcmp(name, "per_layer_token_embd.weight") == 0)  { m->per_layer_token_embd = *t; return true; }
  if (strcmp(name, "output_hc_norm.weight") == 0)        { m->output_hc_norm = *t; return true; }
  if (strcmp(name, "output_hc_down.weight") == 0)        { m->output_hc_down = *t; return true; }
  if (strcmp(name, "output_hc_up.weight") == 0)          { m->output_hc_up = *t; return true; }
  if (strcmp(name, "output.weight") == 0)                { m->output = *t; return true; }

  if (strncmp(name, "blk.", 4) != 0) return false;
  char *endp = NULL;
  unsigned long il = strtoul(name + 4, &endp, 10);
  if (!endp || *endp != '.') return false;
  const char *suf = endp + 1;

  flLayer *L = NULL;
  if (il < m->hp.n_layer) L = &m->layers[il];
  else if (il == m->hp.n_layer && m->hp.n_layer_nextn > 0) { L = &m->mtp; m->has_mtp = true; }
  else return false;

  if (strcmp(suf, "hc_attn_norm.weight") == 0)        { L->hc_attn_norm = *t; return true; }
  if (strcmp(suf, "hc_attn_down_inject.weight") == 0) { L->hc_attn_down_inject = *t; return true; }
  if (strcmp(suf, "hc_attn_up.weight") == 0)          { L->hc_attn_up = *t; return true; }
  if (strcmp(suf, "hc_ffn_norm.weight") == 0)         { L->hc_ffn_norm = *t; return true; }
  if (strcmp(suf, "hc_ffn_down_inject.weight") == 0)  { L->hc_ffn_down_inject = *t; return true; }
  if (strcmp(suf, "hc_ffn_up.weight") == 0)           { L->hc_ffn_up = *t; return true; }

  if (strcmp(suf, "attn_q.weight") == 0)              { L->attn_q = *t; return true; }
  if (strcmp(suf, "attn_k.weight") == 0)              { L->attn_k = *t; return true; }
  if (strcmp(suf, "attn_v.weight") == 0)              { L->attn_v = *t; return true; }
  if (strcmp(suf, "attn_output.weight") == 0)         { L->attn_output = *t; return true; }
  if (strcmp(suf, "attn_q_norm.weight") == 0)         { L->attn_q_norm = *t; return true; }
  if (strcmp(suf, "attn_k_norm.weight") == 0)         { L->attn_k_norm = *t; return true; }
  if (strcmp(suf, "indexer.q_proj.weight") == 0)      { L->idx_q_proj = *t; return true; }
  if (strcmp(suf, "indexer.k_proj.weight") == 0)      { L->idx_k_proj = *t; return true; }
  if (strcmp(suf, "indexer.q_norm.weight") == 0)      { L->idx_q_norm = *t; return true; }
  if (strcmp(suf, "indexer.k_norm.weight") == 0)      { L->idx_k_norm = *t; return true; }

  if (strcmp(suf, "attn_qkv_gate.weight") == 0)       { L->attn_qkv_gate = *t; return true; }
  if (strcmp(suf, "ssm_beta_alpha.weight") == 0)      { L->ssm_beta_alpha = *t; return true; }
  if (strcmp(suf, "ssm_conv1d.weight") == 0)          { L->ssm_conv1d = *t; return true; }
  if (strcmp(suf, "ssm_a") == 0)                      { L->ssm_a = *t; return true; }
  if (strcmp(suf, "ssm_dt.bias") == 0)                { L->ssm_dt_bias = *t; return true; }
  if (strcmp(suf, "ssm_norm.weight") == 0)            { L->ssm_norm = *t; return true; }
  if (strcmp(suf, "ssm_out.weight") == 0)             { L->ssm_out = *t; return true; }

  if (strcmp(suf, "ple_key.weight") == 0)             { L->ple_key = *t; return true; }
  if (strcmp(suf, "ple_value.weight") == 0)           { L->ple_value = *t; return true; }
  if (strcmp(suf, "ple_norm_key.weight") == 0)        { L->ple_norm_key = *t; return true; }
  if (strcmp(suf, "ple_norm_query.weight") == 0)      { L->ple_norm_query = *t; return true; }
  if (strcmp(suf, "ple_norm_conv.weight") == 0)       { L->ple_norm_conv = *t; return true; }
  if (strcmp(suf, "ple_conv1d.weight") == 0)          { L->ple_conv1d = *t; return true; }

  if (strcmp(suf, "ffn_gate_inp.weight") == 0)        { L->ffn_gate_inp = *t; return true; }
  if (strcmp(suf, "ffn_gate_exps.weight") == 0)       { L->ffn_gate_exps = *t; return true; }
  if (strcmp(suf, "ffn_up_exps.weight") == 0)         { L->ffn_up_exps = *t; return true; }
  if (strcmp(suf, "ffn_down_exps.weight") == 0)       { L->ffn_down_exps = *t; return true; }
  if (strcmp(suf, "ffn_gate_inp_shexp.weight") == 0)  { L->ffn_gate_inp_shexp = *t; return true; }
  if (strcmp(suf, "ffn_gate_shexp.weight") == 0)      { L->ffn_gate_shexp = *t; return true; }
  if (strcmp(suf, "ffn_up_shexp.weight") == 0)        { L->ffn_up_shexp = *t; return true; }
  if (strcmp(suf, "ffn_down_shexp.weight") == 0)      { L->ffn_down_shexp = *t; return true; }

  if (strcmp(suf, "nextn.eh_proj.weight") == 0)       { L->nextn_eh_proj = *t; return true; }
  if (strcmp(suf, "nextn.enorm.weight") == 0)         { L->nextn_enorm = *t; return true; }
  if (strcmp(suf, "nextn.hnorm.weight") == 0)         { L->nextn_hnorm = *t; return true; }
  if (strcmp(suf, "nextn.hc_head_norm.weight") == 0)  { L->nextn_hc_head_norm = *t; return true; }
  if (strcmp(suf, "nextn.hc_head_down.weight") == 0)  { L->nextn_hc_head_down = *t; return true; }
  if (strcmp(suf, "nextn.hc_head_up.weight") == 0)    { L->nextn_hc_head_up = *t; return true; }
  return false;
}

static void fl__madv_tensor(const flTensor *t, int advice) {
#if defined(__linux__)
  if (!t || !t->data || t->nbytes == 0) return;
  uintptr_t page = (uintptr_t)sysconf(_SC_PAGESIZE);
  uintptr_t start = ((uintptr_t)t->data) & ~(page - 1);
  uintptr_t end = (((uintptr_t)t->data) + t->nbytes + page - 1) & ~(page - 1);
  if (end > start) (void)madvise((void *)start, end - start, advice);
#else
  (void)t; (void)advice;
#endif
}

static inline void fl__prefetch_expert(const flTensor *exps, uint32_t expert_id) {
#if defined(__linux__) && defined(MADV_WILLNEED)
  if (!exps || !exps->data) return;
  size_t slice_bytes = (size_t)exps->ne[1] * exps->row_bytes;
  uintptr_t base = (uintptr_t)exps->data + (size_t)expert_id * slice_bytes;
  uintptr_t page = (uintptr_t)sysconf(_SC_PAGESIZE);
  uintptr_t start = base & ~(page - 1);
  uintptr_t end = (base + slice_bytes + page - 1) & ~(page - 1);
  if (end > start) (void)madvise((void *)start, end - start, MADV_WILLNEED);
#else
  (void)exps; (void)expert_id;
#endif
}

static uint64_t fl__read_uint_kv(fl__Reader *r, uint32_t t) {
  switch (t) {
    case FL_GGUF_UINT8:  return fl__rd_u8(r);
    case FL_GGUF_INT8:   return (uint64_t)(int64_t)(int8_t)fl__rd_u8(r);
    case FL_GGUF_UINT32: return fl__rd_u32(r);
    case FL_GGUF_INT32:  return (uint64_t)(int64_t)fl__rd_i32(r);
    case FL_GGUF_UINT64: return fl__rd_u64(r);
    case FL_GGUF_INT64:  return (uint64_t)fl__rd_i64(r);
    default: fl__rd_skip_val(r, t); return 0;
  }
}

bool flModelLoad(flModel *m, const char *path, bool use_ple_pread, bool prefetch_experts, bool warm_dense) {
  memset(m, 0, sizeof(*m));
  m->fd = -1;
  m->alignment = 32;
  m->use_ple_pread = use_ple_pread;
  m->prefetch_experts = prefetch_experts;
  m->warm_dense = warm_dense;
  m->hp.rms_eps = 1e-6f;
  m->hp.rope_freq_base = 10000000.0f;
  m->hp.bos_token_id = -1;
  m->hp.eos_token_id = 248046;

  m->fd = open(path, O_RDONLY);
  if (m->fd < 0) { fprintf(stderr, "fast_llama: cannot open %s: %s\n", path, strerror(errno)); return false; }
  struct stat st;
  if (fstat(m->fd, &st) != 0) { close(m->fd); m->fd = -1; return false; }
  m->mmap_size = (size_t)st.st_size;
  m->mmap_base = (uint8_t *)mmap(NULL, m->mmap_size, PROT_READ, MAP_PRIVATE, m->fd, 0);
  if (m->mmap_base == MAP_FAILED) {
    fprintf(stderr, "fast_llama: mmap failed for %s: %s\n", path, strerror(errno));
    m->mmap_base = NULL;
    close(m->fd); m->fd = -1;
    return false;
  }

  fl__Reader r = { m->mmap_base, m->mmap_size, 0 };
  if (r.size < 24 || memcmp(r.base, "GGUF", 4) != 0) {
    fprintf(stderr, "fast_llama: invalid GGUF magic\n");
    flModelFree(m); return false;
  }
  r.off = 4;
  uint32_t ver = fl__rd_u32(&r);
  uint64_t n_tensors = fl__rd_u64(&r);
  uint64_t n_kv = fl__rd_u64(&r);
  if (ver != 3) { fprintf(stderr, "fast_llama: unsupported GGUF version %u\n", ver); flModelFree(m); return false; }

  fl__tok_init_byte_tables(&m->tok);
  char arch[64] = {0};

  for (uint64_t i = 0; i < n_kv; i++) {
    uint64_t klen = 0;
    const char *ks = fl__rd_str_view(&r, &klen);
    char key[192];
    size_t cl = klen < sizeof(key) - 1 ? (size_t)klen : sizeof(key) - 1;
    memcpy(key, ks, cl); key[cl] = '\0';
    uint32_t vt = fl__rd_u32(&r);

    if (strcmp(key, "general.architecture") == 0 && vt == FL_GGUF_STRING) {
      uint64_t vlen = 0; const char *vs = fl__rd_str_view(&r, &vlen);
      size_t vl = vlen < sizeof(arch) - 1 ? (size_t)vlen : sizeof(arch) - 1;
      memcpy(arch, vs, vl); arch[vl] = '\0';
    } else if (strcmp(key, "general.alignment") == 0) {
      m->alignment = fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "qwen4exp.block_count") == 0) {
      m->hp.block_count = (uint32_t)fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "qwen4exp.nextn_predict_layers") == 0) {
      m->hp.n_layer_nextn = (uint32_t)fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "qwen4exp.embedding_length") == 0) {
      m->hp.n_embd = (uint32_t)fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "qwen4exp.context_length") == 0) {
      m->hp.n_ctx_train = (uint32_t)fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "qwen4exp.attention.head_count") == 0) {
      m->hp.n_head = (uint32_t)fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "qwen4exp.attention.head_count_kv") == 0) {
      m->hp.n_head_kv = (uint32_t)fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "qwen4exp.attention.key_length") == 0) {
      m->hp.head_dim_k = (uint32_t)fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "qwen4exp.attention.value_length") == 0) {
      m->hp.head_dim_v = (uint32_t)fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "qwen4exp.attention.layer_norm_rms_epsilon") == 0 && vt == FL_GGUF_FLOAT32) {
      m->hp.rms_eps = fl__rd_f32(&r);
    } else if (strcmp(key, "qwen4exp.rope.dimension_count") == 0) {
      m->hp.rope_dim = (uint32_t)fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "qwen4exp.rope.freq_base") == 0 && vt == FL_GGUF_FLOAT32) {
      m->hp.rope_freq_base = fl__rd_f32(&r);
    } else if (strcmp(key, "qwen4exp.expert_count") == 0) {
      m->hp.n_expert = (uint32_t)fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "qwen4exp.expert_used_count") == 0) {
      m->hp.n_expert_used = (uint32_t)fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "qwen4exp.expert_feed_forward_length") == 0) {
      m->hp.n_ff_exp = (uint32_t)fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "qwen4exp.expert_shared_feed_forward_length") == 0) {
      m->hp.n_ff_shexp = (uint32_t)fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "qwen4exp.ssm.conv_kernel") == 0) {
      m->hp.ssm_d_conv = (uint32_t)fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "qwen4exp.ssm.state_size") == 0) {
      m->hp.ssm_d_state = (uint32_t)fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "qwen4exp.ssm.group_count") == 0) {
      m->hp.ssm_n_group = (uint32_t)fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "qwen4exp.ssm.time_step_rank") == 0) {
      m->hp.ssm_dt_rank = (uint32_t)fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "qwen4exp.ssm.inner_size") == 0) {
      m->hp.ssm_d_inner = (uint32_t)fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "qwen4exp.hyper_connection.count") == 0) {
      m->hp.hc_mult = (uint32_t)fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "qwen4exp.hyper_connection.low_rank") == 0) {
      m->hp.hc_low_rank = (uint32_t)fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "qwen4exp.attention.indexer.head_count") == 0) {
      m->hp.idx_n_head = (uint32_t)fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "qwen4exp.attention.indexer.key_length") == 0) {
      m->hp.idx_head_dim = (uint32_t)fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "qwen4exp.attention.indexer.top_k") == 0) {
      m->hp.idx_top_k = (uint32_t)fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "qwen4exp.ple.ngram_size") == 0) {
      m->hp.ple_ngram_size = (uint32_t)fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "qwen4exp.ple.heads_per_ngram") == 0) {
      m->hp.ple_heads_per_ngram = (uint32_t)fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "qwen4exp.ple.conv_kernel") == 0) {
      m->hp.ple_conv_kernel = (uint32_t)fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "qwen4exp.ple.eos_token_id") == 0) {
      m->hp.ple_eos_token_id = (int32_t)fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "qwen4exp.ple.image_token_id") == 0) {
      m->hp.ple_image_token_id = (int32_t)fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "qwen4exp.embedding_length_per_layer_input") == 0) {
      m->hp.ple_head_dim = (uint32_t)fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "qwen4exp.attention.recurrent_layers") == 0 && vt == FL_GGUF_ARRAY) {
      uint32_t et = fl__rd_u32(&r); uint64_t cnt = fl__rd_u64(&r);
      for (uint64_t j = 0; j < cnt; j++) {
        bool v = (et == FL_GGUF_BOOL || et == FL_GGUF_UINT8) ? (fl__rd_u8(&r) != 0) : false;
        if (j < FL_MAX_LAYERS) m->hp.is_recurrent[j] = v;
      }
    } else if (strcmp(key, "qwen4exp.attention.compress_ratios") == 0 && vt == FL_GGUF_ARRAY) {
      uint32_t et = fl__rd_u32(&r); uint64_t cnt = fl__rd_u64(&r);
      for (uint64_t j = 0; j < cnt; j++) {
        int32_t v = (int32_t)fl__read_uint_kv(&r, et);
        if (j < FL_MAX_LAYERS) {
          m->hp.compress_ratios[j] = v;
          if (v > 0 && m->hp.idx_kpool == 0) m->hp.idx_kpool = (uint32_t)v;
        }
      }
    } else if (strcmp(key, "qwen4exp.ple.layers") == 0 && vt == FL_GGUF_ARRAY) {
      uint32_t et = fl__rd_u32(&r); uint64_t cnt = fl__rd_u64(&r);
      for (uint64_t j = 0; j < cnt; j++) {
        uint64_t li = fl__read_uint_kv(&r, et);
        if (li < FL_MAX_LAYERS) m->hp.is_ple[li] = true;
      }
    } else if (strcmp(key, "qwen4exp.ple.layer_multipliers") == 0 && vt == FL_GGUF_ARRAY) {
      uint32_t et = fl__rd_u32(&r); uint64_t cnt = fl__rd_u64(&r);
      for (uint64_t j = 0; j < cnt; j++) {
        uint64_t v = fl__read_uint_kv(&r, et);
        if (j < FL_MAX_PLE_NGRAM) m->hp.ple_multipliers[j] = v;
      }
    } else if (strcmp(key, "qwen4exp.ple.head_offsets") == 0 && vt == FL_GGUF_ARRAY) {
      uint32_t et = fl__rd_u32(&r); uint64_t cnt = fl__rd_u64(&r);
      for (uint64_t j = 0; j < cnt; j++) {
        uint32_t v = (uint32_t)fl__read_uint_kv(&r, et);
        if (j < FL_MAX_PLE_HEADS) m->hp.ple_head_offsets[j] = v;
      }
    } else if (strcmp(key, "qwen4exp.ple.head_vocab_sizes") == 0 && vt == FL_GGUF_ARRAY) {
      uint32_t et = fl__rd_u32(&r); uint64_t cnt = fl__rd_u64(&r);
      for (uint64_t j = 0; j < cnt; j++) {
        uint32_t v = (uint32_t)fl__read_uint_kv(&r, et);
        if (j < FL_MAX_PLE_HEADS) m->hp.ple_head_vocab_sizes[j] = v;
      }
    } else if (strcmp(key, "tokenizer.ggml.eos_token_id") == 0) {
      m->hp.eos_token_id = (int32_t)fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "tokenizer.ggml.bos_token_id") == 0) {
      m->hp.bos_token_id = (int32_t)fl__read_uint_kv(&r, vt);
    } else if (strcmp(key, "tokenizer.ggml.tokens") == 0 && vt == FL_GGUF_ARRAY) {
      uint32_t et = fl__rd_u32(&r); uint64_t cnt = fl__rd_u64(&r);
      if (et == FL_GGUF_STRING) {
        m->tok.n_vocab = (uint32_t)cnt;
        m->hp.n_vocab = (uint32_t)cnt;
        m->tok.tokens = (char **)calloc((size_t)cnt, sizeof(char *));
        m->tok.tok_lens = (uint32_t *)calloc((size_t)cnt, sizeof(uint32_t));
        m->tok.tok_map_cap = fl__next_pow2((size_t)cnt * 2);
        m->tok.tok_map = (flTokMapEntry *)calloc(m->tok.tok_map_cap, sizeof(flTokMapEntry));
        for (uint64_t j = 0; j < cnt; j++) {
          uint64_t sl = 0;
          const char *sp = fl__rd_str_view(&r, &sl);
          char *cp = (char *)malloc((size_t)sl + 1);
          memcpy(cp, sp, (size_t)sl); cp[sl] = '\0';
          m->tok.tokens[j] = cp;
          m->tok.tok_lens[j] = (uint32_t)sl;
          fl__tok_map_insert(m->tok.tok_map, m->tok.tok_map_cap, fl__hash_bytes(cp, (size_t)sl), (int32_t)j);
        }
        m->tok.loaded = true;
      } else {
        for (uint64_t j = 0; j < cnt; j++) fl__rd_skip_val(&r, et);
      }
    } else if (strcmp(key, "tokenizer.ggml.token_type") == 0 && vt == FL_GGUF_ARRAY) {
      uint32_t et = fl__rd_u32(&r); uint64_t cnt = fl__rd_u64(&r);
      m->tok.tok_types = (int32_t *)calloc((size_t)cnt, sizeof(int32_t));
      uint32_t nspec = 0;
      for (uint64_t j = 0; j < cnt; j++) {
        int32_t v = (int32_t)fl__read_uint_kv(&r, et);
        m->tok.tok_types[j] = v;
        if (v == 3 || v == 4) nspec++;
      }
      if (nspec > 0) {
        m->tok.special_ids = (int32_t *)malloc(nspec * sizeof(int32_t));
        uint32_t k = 0;
        for (uint64_t j = 0; j < cnt; j++) {
          if (m->tok.tok_types[j] == 3 || m->tok.tok_types[j] == 4) m->tok.special_ids[k++] = (int32_t)j;
        }
        m->tok.n_special = nspec;
      }
    } else if (strcmp(key, "tokenizer.ggml.merges") == 0 && vt == FL_GGUF_ARRAY) {
      uint32_t et = fl__rd_u32(&r); uint64_t cnt = fl__rd_u64(&r);
      if (et == FL_GGUF_STRING) {
        m->tok.merge_map_cap = fl__next_pow2((size_t)cnt * 2);
        m->tok.merge_map = (flTokMapEntry *)calloc(m->tok.merge_map_cap, sizeof(flTokMapEntry));
        for (uint64_t j = 0; j < cnt; j++) {
          uint64_t sl = 0;
          const char *sp = fl__rd_str_view(&r, &sl);
          fl__tok_map_insert(m->tok.merge_map, m->tok.merge_map_cap, fl__hash_bytes(sp, (size_t)sl), (int32_t)j);
        }
      } else {
        for (uint64_t j = 0; j < cnt; j++) fl__rd_skip_val(&r, et);
      }
    } else {
      fl__rd_skip_val(&r, vt);
    }
  }

  if (m->hp.block_count == 0) {
    fprintf(stderr, "fast_llama: missing block_count (arch=%s)\n", arch);
    flModelFree(m); return false;
  }
  m->hp.n_layer = m->hp.block_count - m->hp.n_layer_nextn;
  if (m->hp.ple_ngram_size >= 2 && m->hp.ple_heads_per_ngram > 0) {
    m->hp.ple_n_heads = (m->hp.ple_ngram_size - 1) * m->hp.ple_heads_per_ngram;
  }
  if (m->hp.idx_kpool == 0) m->hp.idx_kpool = 4;

  /* Parse tensor infos */
  typedef struct { char name[128]; flTensor t; } fl__TInfo;
  fl__TInfo *infos = (fl__TInfo *)calloc((size_t)n_tensors, sizeof(fl__TInfo));
  for (uint64_t i = 0; i < n_tensors; i++) {
    uint64_t nlen = 0; const char *ns = fl__rd_str_view(&r, &nlen);
    size_t nl = nlen < 127 ? (size_t)nlen : 127;
    memcpy(infos[i].name, ns, nl); infos[i].name[nl] = '\0';
    uint32_t nd = fl__rd_u32(&r);
    infos[i].t.n_dims = nd;
    infos[i].t.ne[0] = infos[i].t.ne[1] = infos[i].t.ne[2] = infos[i].t.ne[3] = 1;
    for (uint32_t d = 0; d < nd && d < 4; d++) infos[i].t.ne[d] = fl__rd_u64(&r);
    infos[i].t.type = (flType)fl__rd_u32(&r);
    infos[i].t.file_offset = fl__rd_u64(&r); /* relative to data_offset for now */
  }

  uint64_t align = m->alignment ? m->alignment : 32;
  m->data_offset = (r.off + align - 1) & ~(align - 1);

  for (uint64_t i = 0; i < n_tensors; i++) {
    flTensor *t = &infos[i].t;
    t->file_offset += m->data_offset;
    t->data = m->mmap_base + t->file_offset;
    t->row_bytes = flRowBytes(t->type, (size_t)t->ne[0]);
    t->nbytes = t->row_bytes * (size_t)t->ne[1] * (size_t)t->ne[2] * (size_t)t->ne[3];
    fl__assign_tensor(m, infos[i].name, t);
  }
  free(infos);

  /* RAM-aware OS page cache hints */
  fl__madv_tensor(&m->per_layer_token_embd, MADV_RANDOM);
  fl__madv_tensor(&m->token_embd, MADV_RANDOM);
  if (warm_dense) {
    fl__madv_tensor(&m->output, MADV_WILLNEED);
    fl__madv_tensor(&m->output_hc_norm, MADV_WILLNEED);
    fl__madv_tensor(&m->output_hc_down, MADV_WILLNEED);
    fl__madv_tensor(&m->output_hc_up, MADV_WILLNEED);
    for (uint32_t il = 0; il < m->hp.n_layer; il++) {
      flLayer *L = &m->layers[il];
      fl__madv_tensor(&L->hc_attn_norm, MADV_WILLNEED);
      fl__madv_tensor(&L->hc_attn_down_inject, MADV_WILLNEED);
      fl__madv_tensor(&L->hc_attn_up, MADV_WILLNEED);
      fl__madv_tensor(&L->hc_ffn_norm, MADV_WILLNEED);
      fl__madv_tensor(&L->hc_ffn_down_inject, MADV_WILLNEED);
      fl__madv_tensor(&L->hc_ffn_up, MADV_WILLNEED);
      fl__madv_tensor(&L->ffn_gate_inp, MADV_WILLNEED);
      fl__madv_tensor(&L->ffn_gate_shexp, MADV_WILLNEED);
      fl__madv_tensor(&L->ffn_up_shexp, MADV_WILLNEED);
      fl__madv_tensor(&L->ffn_down_shexp, MADV_WILLNEED);
      if (m->hp.is_recurrent[il]) {
        fl__madv_tensor(&L->attn_qkv_gate, MADV_WILLNEED);
        fl__madv_tensor(&L->ssm_out, MADV_WILLNEED);
      } else {
        fl__madv_tensor(&L->attn_q, MADV_WILLNEED);
        fl__madv_tensor(&L->attn_k, MADV_WILLNEED);
        fl__madv_tensor(&L->attn_v, MADV_WILLNEED);
        fl__madv_tensor(&L->attn_output, MADV_WILLNEED);
      }
    }
  }
  return true;
}

void flModelFree(flModel *m) {
  fl__tok_free(&m->tok);
  if (m->mmap_base && m->mmap_size > 0) munmap(m->mmap_base, m->mmap_size);
  if (m->fd >= 0) close(m->fd);
  memset(m, 0, sizeof(*m));
  m->fd = -1;
}

/* ============================================================================
 * Section C: Qwen4 Byte-Level BPE Tokenizer
 * ============================================================================ */

static int fl__encode_utf8(uint32_t cp, char *out) {
  if (cp < 0x80) { out[0] = (char)cp; return 1; }
  if (cp < 0x800) { out[0] = (char)(0xC0 | (cp >> 6)); out[1] = (char)(0x80 | (cp & 0x3F)); return 2; }
  out[0] = (char)(0xE0 | (cp >> 12));
  out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
  out[2] = (char)(0x80 | (cp & 0x3F));
  return 3;
}

static int fl__bpe_encode_span(const flTokenizer *tok, const char *s, size_t len,
                               int32_t *out_ids, int max_ids) {
  if (len == 0 || !tok->loaded) return 0;
  /* Convert each byte to its GPT-2 unicode symbol */
  typedef struct { char *s; size_t len; } fl__Sym;
  size_t cap = len * 2 + 4;
  char *buf = (char *)malloc(len * 4 + 4);
  fl__Sym *syms = (fl__Sym *)malloc(cap * sizeof(fl__Sym));
  size_t nsym = 0;
  size_t boff = 0;
  for (size_t i = 0; i < len; i++) {
    uint8_t b = (uint8_t)s[i];
    int n = fl__encode_utf8(tok->byte_to_cp[b], buf + boff);
    syms[nsym].s = buf + boff;
    syms[nsym].len = (size_t)n;
    boff += (size_t)n;
    nsym++;
  }
  /* Greedy lowest-rank BPE merges */
  char pair_buf[512];
  while (nsym >= 2) {
    int32_t best_rank = INT32_MAX;
    size_t best_i = 0;
    for (size_t i = 0; i + 1 < nsym; i++) {
      size_t l1 = syms[i].len, l2 = syms[i + 1].len;
      if (l1 + l2 + 1 >= sizeof(pair_buf)) continue;
      memcpy(pair_buf, syms[i].s, l1);
      pair_buf[l1] = ' ';
      memcpy(pair_buf + l1 + 1, syms[i + 1].s, l2);
      int32_t rank = fl__tok_map_find(tok->merge_map, tok->merge_map_cap,
                                      fl__hash_bytes(pair_buf, l1 + 1 + l2));
      if (rank >= 0 && rank < best_rank) {
        best_rank = rank;
        best_i = i;
      }
    }
    if (best_rank == INT32_MAX) break;
    syms[best_i].len += syms[best_i + 1].len;
    for (size_t i = best_i + 1; i + 1 < nsym; i++) syms[i] = syms[i + 1];
    nsym--;
  }
  int out_n = 0;
  for (size_t i = 0; i < nsym && out_n < max_ids; i++) {
    int32_t id = fl__tok_map_find(tok->tok_map, tok->tok_map_cap, fl__hash_bytes(syms[i].s, syms[i].len));
    if (id >= 0) out_ids[out_n++] = id;
  }
  free(syms);
  free(buf);
  return out_n;
}

int flTokenize(const flTokenizer *tok, const char *text, int32_t *out_ids, int max_ids) {
  if (!tok || !tok->loaded || !text) return -1;
  size_t len = strlen(text);
  size_t pos = 0;
  int out_n = 0;
  while (pos < len && out_n < max_ids) {
    /* Check special tokens first (longest match) */
    int32_t best_sp = -1;
    uint32_t best_len = 0;
    if (text[pos] == '<') {
      for (uint32_t k = 0; k < tok->n_special; k++) {
        int32_t sid = tok->special_ids[k];
        uint32_t sl = tok->tok_lens[sid];
        if (sl > best_len && pos + sl <= len && memcmp(text + pos, tok->tokens[sid], sl) == 0) {
          best_sp = sid;
          best_len = sl;
        }
      }
    }
    if (best_sp >= 0) {
      out_ids[out_n++] = best_sp;
      pos += best_len;
      continue;
    }
    /* Scan until next '<' that starts a special token, or simple word/space/digit boundary */
    size_t start = pos;
    size_t end = start + 1;
    while (end < len && text[end] != '<') {
      uint8_t c0 = (uint8_t)text[end - 1];
      uint8_t c1 = (uint8_t)text[end];
      bool is_d0 = (c0 >= '0' && c0 <= '9');
      bool is_d1 = (c1 >= '0' && c1 <= '9');
      bool is_s0 = (c0 == ' ' || c0 == '\t' || c0 == '\n' || c0 == '\r');
      bool is_s1 = (c1 == ' ' || c1 == '\t' || c1 == '\n' || c1 == '\r');
      bool is_a1 = (c1 >= 'a' && c1 <= 'z') || (c1 >= 'A' && c1 <= 'Z') || c1 >= 128;
      if (is_d1 || (is_d0 && !is_d1)) break;
      if (is_s1 && !is_s0) break;
      if (c0 == '\n') break;
      if (c0 == ' ' && is_a1) { end++; continue; }
      if (!is_a1 && !is_s1 && !is_s0) break;
      end++;
    }
    int n = fl__bpe_encode_span(tok, text + start, end - start, out_ids + out_n, max_ids - out_n);
    out_n += n;
    pos = end;
  }
  return out_n;
}

size_t flDetokenize(const flTokenizer *tok, int32_t id, char *out, size_t cap) {
  if (!tok || !tok->loaded || id < 0 || (uint32_t)id >= tok->n_vocab || cap == 0) return 0;
  const char *s = tok->tokens[id];
  size_t sl = tok->tok_lens[id];
  if (tok->tok_types && (tok->tok_types[id] == 3 || tok->tok_types[id] == 4)) {
    size_t n = sl < cap - 1 ? sl : cap - 1;
    memcpy(out, s, n); out[n] = '\0';
    return n;
  }
  size_t i = 0, o = 0;
  while (i < sl && o + 1 < cap) {
    uint8_t c = (uint8_t)s[i];
    uint32_t cp = c;
    if ((c & 0xE0) == 0xC0 && i + 1 < sl) {
      cp = ((uint32_t)(c & 0x1F) << 6) | (uint32_t)(s[i + 1] & 0x3F);
      i += 2;
    } else if ((c & 0xF0) == 0xE0 && i + 2 < sl) {
      cp = ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)(s[i + 1] & 0x3F) << 6) | (uint32_t)(s[i + 2] & 0x3F);
      i += 3;
    } else {
      i += 1;
    }
    if (cp < 512 && tok->cp_to_byte[cp] >= 0) out[o++] = (char)tok->cp_to_byte[cp];
    else out[o++] = (char)cp;
  }
  out[o] = '\0';
  return o;
}

/* ============================================================================
 * Section D: Exact qwen4exp Forward Pass (Trunk + Optional MTP)
 * ============================================================================ */

static inline float fl__sigmoidf(float x) {
  if (x < -87.3f) return 0.0f;
  if (x > 88.0f) return 1.0f;
  return 1.0f / (1.0f + expf(-x));
}

static inline float fl__siluf(float x) {
  return x * fl__sigmoidf(x);
}

/* PLE 64-bit XOR 2/3-gram hash matching qwen4exp.cpp exactly */
void flPleHash(const flHparams *hp, const int32_t *prev_toks, uint32_t seq_pos,
               int32_t tok, uint32_t *out_rows) {
  uint32_t n_gram = hp->ple_ngram_size ? hp->ple_ngram_size : 3;
  uint32_t per_gram = hp->ple_heads_per_ngram ? hp->ple_heads_per_ngram : 8;
  int64_t eos = hp->ple_eos_token_id;
  int64_t ctx[FL_MAX_PLE_NGRAM];
  ctx[0] = tok;
  bool cut = false;
  for (uint32_t s = 1; s < n_gram; s++) {
    int32_t t = (cut || s > seq_pos) ? -1 : prev_toks[seq_pos - s];
    cut = cut || (t < 0) || (t == eos);
    ctx[s] = cut ? eos : t;
  }
  for (uint32_t n = 2; n <= n_gram; n++) {
    uint64_t mixed = (uint64_t)ctx[0] * hp->ple_multipliers[0];
    for (uint32_t j = 1; j < n; j++) {
      mixed ^= (uint64_t)ctx[j] * hp->ple_multipliers[j];
    }
    uint32_t base = (n - 2) * per_gram;
    for (uint32_t g = 0; g < per_gram; g++) {
      uint32_t hi = base + g;
      out_rows[hi] = (uint32_t)(mixed % hp->ple_head_vocab_sizes[hi]) + hp->ple_head_offsets[hi];
    }
  }
}

/* Partial RoPE (NeoX half-split over [0..rope_dim) of each head) */
void flApplyRoPE(float *x, uint32_t n_heads, uint32_t head_dim, uint32_t rope_dim,
                 const float *cos_row, const float *sin_row) {
  uint32_t half = rope_dim / 2;
  for (uint32_t h = 0; h < n_heads; h++) {
    float *xh = x + (size_t)h * head_dim;
    for (uint32_t i = 0; i < half; i++) {
      float c = cos_row[i];
      float s = sin_row[i];
      float x0 = xh[i];
      float x1 = xh[i + half];
      xh[i]        = x0 * c - x1 * s;
      xh[i + half] = x0 * s + x1 * c;
    }
  }
}

/* Grouped Hyper-Connection mix: returns mixed[n_embd] and optional inject[hc] */
void flHcMix(const float *res_hc, const flTensor *w_norm, const flTensor *w_down_inject,
             const flTensor *w_up, uint32_t n_embd, uint32_t hc, uint32_t hc_lr,
             float eps, float *mixed_out, float *inject_out, float *scratch) {
  uint32_t hc_dim = hc * n_embd;
  float *xn = scratch;                           /* [hc_dim] */
  float *lo_inj = xn + hc_dim;                   /* [hc_lr + hc] */
  float *gate = lo_inj + hc_lr + hc;             /* [hc_dim] */
  flBlockQ8_0 *xn_q8 = (flBlockQ8_0 *)(gate + hc_dim);
  flBlockQ8_0 *lo_q8 = xn_q8 + (hc_dim / 32);

  const float *gamma = (const float *)w_norm->data;
  for (uint32_t s = 0; s < hc; s++) {
    nnRmsNorm(res_hc + s * n_embd, gamma + s * n_embd, xn + s * n_embd, n_embd, eps);
  }
  bool need_q8 = (w_down_inject->type == FL_TYPE_Q8_0 || w_down_inject->type == FL_TYPE_Q4_0 ||
                  w_up->type == FL_TYPE_Q8_0 || w_up->type == FL_TYPE_Q4_0);
  if (need_q8) flQuantizeQ8_0(xn, xn_q8, hc_dim);
  flMatVec(w_down_inject, xn, need_q8 ? xn_q8 : NULL, FL_TYPE_Q8_0, lo_inj);

  float inv_hc = 1.0f / (float)hc;
  uint32_t n_di = (uint32_t)w_down_inject->ne[1];
  for (uint32_t i = 0; i < n_di; i++) lo_inj[i] *= inv_hc;
  if (inject_out && n_di >= hc_lr + hc) {
    memcpy(inject_out, lo_inj + hc_lr, hc * sizeof(float));
  }
  nnSiluVec(lo_inj, lo_inj, hc_lr);
  if (w_up->type == FL_TYPE_Q8_0 || w_up->type == FL_TYPE_Q4_0) flQuantizeQ8_0(lo_inj, lo_q8, hc_lr);
  flMatVec(w_up, lo_inj, lo_q8, FL_TYPE_Q8_0, gate);

  for (uint32_t d = 0; d < n_embd; d++) mixed_out[d] = 0.0f;
  for (uint32_t s = 0; s < hc; s++) {
    const float *xns = xn + s * n_embd;
    const float *gs  = gate + s * n_embd;
    size_t d = 0;
#ifdef NN_USE_AVX2_F32
    const __m256 vinv = _mm256_set1_ps(inv_hc);
    for (; d + 8 <= n_embd; d += 8) {
      __m256 vx = _mm256_loadu_ps(xns + d);
      __m256 vg = nn__sigmoid256_ps(_mm256_loadu_ps(gs + d));
      __m256 vm = _mm256_loadu_ps(mixed_out + d);
      _mm256_storeu_ps(mixed_out + d, _mm256_fmadd_ps(_mm256_mul_ps(vx, vg), vinv, vm));
    }
#endif
    for (; d < n_embd; d++) mixed_out[d] += xns[d] * fl__sigmoidf(gs[d]) * inv_hc;
  }
}

/* Hyper-Connection scatter combine: res_hc[s] += 2 * sigmoid(inject[s]) * block_out */
void flHcCombine(float *res_hc, const float *block_out, const float *inject,
                 uint32_t n_embd, uint32_t hc) {
  for (uint32_t s = 0; s < hc; s++) {
    float w = 2.0f * fl__sigmoidf(inject[s]);
    nnAxpy(res_hc + s * n_embd, block_out, w, n_embd);
  }
}

/* Context initialization */
bool flCtxInit(flContext *ctx, flModel *m, uint32_t max_ctx, uint32_t n_threads, bool enable_mtp) {
  memset(ctx, 0, sizeof(*ctx));
  ctx->model = m;
  ctx->max_ctx = max_ctx;
  ctx->n_threads = n_threads ? n_threads : (uint32_t)nnGetNumThreads();
  ctx->enable_mtp = enable_mtp && m->has_mtp;
  ctx->use_ple_pread = m->use_ple_pread;
  ctx->prefetch_experts = m->prefetch_experts;
  nnSetNumThreads((int)ctx->n_threads);
  nnPoolSetSpinIters(250000);

  const flHparams *hp = &m->hp;
  ctx->prev_toks = (int32_t *)nnAllocAligned((size_t)(max_ctx + 8) * sizeof(int32_t));
  for (uint32_t i = 0; i < max_ctx + 8; i++) ctx->prev_toks[i] = -1;

  size_t kv_stride = (size_t)hp->n_head_kv * hp->head_dim_k;
  size_t pool_cap = (max_ctx + hp->idx_kpool - 1) / hp->idx_kpool;
  size_t ssm_elems = (size_t)hp->ssm_dt_rank * hp->ssm_d_state * hp->ssm_d_state;
  size_t conv_ch = (size_t)hp->ssm_n_group * hp->ssm_d_state * 2 + hp->ssm_d_inner;
  size_t conv_hist = (size_t)(hp->ssm_d_conv > 1 ? hp->ssm_d_conv - 1 : 3);
  size_t hc_dim = (size_t)hp->hc_mult * hp->n_embd;

  for (uint32_t il = 0; il < hp->n_layer; il++) {
    if (hp->is_recurrent[il]) {
      ctx->ssm_state[il] = (float *)nnAllocAligned(ssm_elems * sizeof(float));
      ctx->conv_state[il] = (float *)nnAllocAligned(conv_hist * conv_ch * sizeof(float));
      if (ctx->enable_mtp) {
        ctx->ssm_shadow[il] = (float *)nnAllocAligned(ssm_elems * sizeof(float));
        ctx->conv_shadow[il] = (float *)nnAllocAligned(conv_hist * conv_ch * sizeof(float));
      }
    } else {
      ctx->k_cache[il] = (uint16_t *)nnAllocAligned((size_t)max_ctx * kv_stride * sizeof(uint16_t));
      ctx->v_cache[il] = (uint16_t *)nnAllocAligned((size_t)max_ctx * kv_stride * sizeof(uint16_t));
      ctx->idx_k_raw[il] = (float *)nnAllocAligned((size_t)max_ctx * hp->idx_head_dim * sizeof(float));
      ctx->idx_k_pool[il] = (float *)nnAllocAligned(pool_cap * hp->idx_head_dim * sizeof(float));
    }
  }
  if (ctx->enable_mtp) {
    ctx->mtp_k_cache = (uint16_t *)nnAllocAligned((size_t)max_ctx * kv_stride * sizeof(uint16_t));
    ctx->mtp_v_cache = (uint16_t *)nnAllocAligned((size_t)max_ctx * kv_stride * sizeof(uint16_t));
    ctx->mtp_idx_k_raw = (float *)nnAllocAligned((size_t)max_ctx * hp->idx_head_dim * sizeof(float));
    ctx->mtp_idx_k_pool = (float *)nnAllocAligned(pool_cap * hp->idx_head_dim * sizeof(float));
  }

  size_t ple_hist = (size_t)(hp->ple_conv_kernel > 1 ? hp->ple_conv_kernel - 1 : 3) * hp->ple_ngram_size;
  ctx->ple_conv_state = (float *)nnAllocAligned(ple_hist * hc_dim * sizeof(float));
  if (ctx->enable_mtp) {
    ctx->ple_conv_shadow = (float *)nnAllocAligned(ple_hist * hc_dim * sizeof(float));
    ctx->last_res_hc = (float *)nnAllocAligned(hc_dim * sizeof(float));
    ctx->logits_draft = (float *)nnAllocAligned((size_t)hp->n_vocab * sizeof(float));
  }

  /* Precompute partial RoPE cos/sin table */
  uint32_t half_rope = hp->rope_dim / 2;
  ctx->rope_cos = (float *)nnAllocAligned((size_t)max_ctx * half_rope * sizeof(float));
  ctx->rope_sin = (float *)nnAllocAligned((size_t)max_ctx * half_rope * sizeof(float));
  for (uint32_t p = 0; p < max_ctx; p++) {
    for (uint32_t i = 0; i < half_rope; i++) {
      float freq = 1.0f / powf(hp->rope_freq_base, (float)(2 * i) / (float)hp->rope_dim);
      float ang = (float)p * freq;
      ctx->rope_cos[p * half_rope + i] = cosf(ang);
      ctx->rope_sin[p * half_rope + i] = sinf(ang);
    }
  }

  ctx->arena = nnArenaInit(16u * 1024u * 1024u);
  ctx->logits = (float *)nnAllocAligned((size_t)hp->n_vocab * sizeof(float));
  return true;
}

void flCtxReset(flContext *ctx) {
  const flHparams *hp = &ctx->model->hp;
  ctx->pos = 0;
  for (uint32_t i = 0; i < ctx->max_ctx + 8; i++) ctx->prev_toks[i] = -1;
  size_t ssm_elems = (size_t)hp->ssm_dt_rank * hp->ssm_d_state * hp->ssm_d_state;
  size_t conv_ch = (size_t)hp->ssm_n_group * hp->ssm_d_state * 2 + hp->ssm_d_inner;
  size_t conv_hist = (size_t)(hp->ssm_d_conv > 1 ? hp->ssm_d_conv - 1 : 3);
  size_t hc_dim = (size_t)hp->hc_mult * hp->n_embd;
  for (uint32_t il = 0; il < hp->n_layer; il++) {
    if (ctx->ssm_state[il]) memset(ctx->ssm_state[il], 0, ssm_elems * sizeof(float));
    if (ctx->conv_state[il]) memset(ctx->conv_state[il], 0, conv_hist * conv_ch * sizeof(float));
  }
  size_t ple_hist = (size_t)(hp->ple_conv_kernel > 1 ? hp->ple_conv_kernel - 1 : 3) * hp->ple_ngram_size;
  if (ctx->ple_conv_state) memset(ctx->ple_conv_state, 0, ple_hist * hc_dim * sizeof(float));
  memset(&ctx->stats, 0, sizeof(ctx->stats));
}

void flCtxFree(flContext *ctx) {
  if (!ctx || !ctx->model) return;
  const flHparams *hp = &ctx->model->hp;
  free(ctx->prev_toks);
  for (uint32_t il = 0; il < hp->n_layer; il++) {
    free(ctx->k_cache[il]); free(ctx->v_cache[il]);
    free(ctx->idx_k_raw[il]); free(ctx->idx_k_pool[il]);
    free(ctx->ssm_state[il]); free(ctx->ssm_shadow[il]);
    free(ctx->conv_state[il]); free(ctx->conv_shadow[il]);
  }
  free(ctx->mtp_k_cache); free(ctx->mtp_v_cache);
  free(ctx->mtp_idx_k_raw); free(ctx->mtp_idx_k_pool);
  free(ctx->ple_conv_state); free(ctx->ple_conv_shadow);
  free(ctx->last_res_hc);
  free(ctx->rope_cos); free(ctx->rope_sin);
  free(ctx->logits); free(ctx->logits_draft);
  nnArenaFree(&ctx->arena);
  memset(ctx, 0, sizeof(*ctx));
}

/* ---- Parallel DeltaNet 32-head recurrence worker ---- */
typedef struct {
  float *state_base;
  const float *q, *k, *v, *gate, *beta;
  float *out;
  uint32_t head_dim, num_k_heads, num_v_heads;
  float q_scale;
} fl__DeltaNetCtx;

static void fl__deltanet_worker(int tid, int nt, void *vctx) {
  fl__DeltaNetCtx *c = (fl__DeltaNetCtx *)vctx;
  uint32_t h0 = (c->num_v_heads * (uint32_t)tid) / (uint32_t)nt;
  uint32_t h1 = (c->num_v_heads * (uint32_t)(tid + 1)) / (uint32_t)nt;
  uint32_t D = c->head_dim;
  for (uint32_t vh = h0; vh < h1; vh++) {
    uint32_t kh = vh % c->num_k_heads;
    const float *qh = c->q + kh * D;
    const float *khp = c->k + kh * D;
    const float *vhp = c->v + vh * D;
    float *S = c->state_base + (size_t)vh * D * D;
    float *oh = c->out + vh * D;
    float decay = expf(c->gate[vh]);
    float b = c->beta[vh];

    /* S *= decay; kv_mem[j] = sum_i S[i,j] * k[i]; S[i,j] += k[i] * delta[j]; o[j] = sum_i S[i,j] * q[i]*q_scale */
    float kv_mem[256] = {0};
#ifdef NN_USE_AVX2_F32
    __m256 vdecay = _mm256_set1_ps(decay);
    for (uint32_t i = 0; i < D; i++) {
      float *Si = S + i * D;
      __m256 vki = _mm256_set1_ps(khp[i]);
      for (uint32_t j = 0; j + 16 <= D; j += 16) {
        __m256 s0 = _mm256_mul_ps(_mm256_loadu_ps(Si + j), vdecay);
        __m256 s1 = _mm256_mul_ps(_mm256_loadu_ps(Si + j + 8), vdecay);
        _mm256_storeu_ps(Si + j, s0);
        _mm256_storeu_ps(Si + j + 8, s1);
        _mm256_storeu_ps(kv_mem + j, _mm256_fmadd_ps(s0, vki, _mm256_loadu_ps(kv_mem + j)));
        _mm256_storeu_ps(kv_mem + j + 8, _mm256_fmadd_ps(s1, vki, _mm256_loadu_ps(kv_mem + j + 8)));
      }
    }
#else
    for (uint32_t i = 0; i < D; i++) {
      float *Si = S + i * D;
      float ki = khp[i];
      for (uint32_t j = 0; j < D; j++) {
        float sv = Si[j] * decay;
        Si[j] = sv;
        kv_mem[j] += sv * ki;
      }
    }
#endif
    float delta[256];
    for (uint32_t j = 0; j < D; j++) delta[j] = b * (vhp[j] - kv_mem[j]);
    for (uint32_t j = 0; j < D; j++) oh[j] = 0.0f;
    for (uint32_t i = 0; i < D; i++) {
      float *Si = S + i * D;
      float ki = khp[i];
      float qi = qh[i] * c->q_scale;
#ifdef NN_USE_AVX2_F32
      __m256 vki = _mm256_set1_ps(ki);
      __m256 vqi = _mm256_set1_ps(qi);
      for (uint32_t j = 0; j + 8 <= D; j += 8) {
        __m256 vs = _mm256_fmadd_ps(vki, _mm256_loadu_ps(delta + j), _mm256_loadu_ps(Si + j));
        _mm256_storeu_ps(Si + j, vs);
        _mm256_storeu_ps(oh + j, _mm256_fmadd_ps(vs, vqi, _mm256_loadu_ps(oh + j)));
      }
#else
      for (uint32_t j = 0; j < D; j++) {
        Si[j] += ki * delta[j];
        oh[j] += Si[j] * qi;
      }
#endif
    }
  }
}

/* ---- Parallel Dynamic Work-Stealing MoE workers ---- */
typedef struct {
  const flLayer *L;
  const uint32_t *exp_ids;
  const float *exp_w;
  uint32_t n_used, n_ff, n_embd;
  const float *x_f32;
  const flBlockQ8_K *x_q8k;
  float *mid;           /* [n_used * n_ff] */
  flBlockQ8_K *mid_q8k; /* [n_used * (n_ff / 256)] */
  float *out;           /* [n_embd] */
} fl__MoeCtx;

static void fl__moe_gate_up_task(size_t task_idx, int tid, void *vctx) {
  (void)tid;
  fl__MoeCtx *c = (fl__MoeCtx *)vctx;
  size_t tile_r = 64;
  size_t tiles_per_exp = (c->n_ff + tile_r - 1) / tile_r;
  size_t e = task_idx / tiles_per_exp;
  size_t r0 = (task_idx % tiles_per_exp) * tile_r;
  size_t r1 = r0 + tile_r; if (r1 > c->n_ff) r1 = c->n_ff;
  uint32_t eid = c->exp_ids[e];
  const flTensor *Wg = &c->L->ffn_gate_exps;
  const flTensor *Wu = &c->L->ffn_up_exps;
  const uint8_t *g_base = (const uint8_t *)Wg->data + (size_t)eid * c->n_ff * Wg->row_bytes;
  const uint8_t *u_base = (const uint8_t *)Wu->data + (size_t)eid * c->n_ff * Wu->row_bytes;
  float *m = c->mid + e * c->n_ff;
  for (size_t r = r0; r < r1; r++) {
    float g = fl__dot_row(g_base + r * Wg->row_bytes, Wg->type, c->n_embd, c->x_f32, c->x_q8k, FL_TYPE_Q8_K);
    float u = fl__dot_row(u_base + r * Wu->row_bytes, Wu->type, c->n_embd, c->x_f32, c->x_q8k, FL_TYPE_Q8_K);
    m[r] = fl__siluf(g) * u;
  }
}

static void fl__moe_down_task(size_t task_idx, int tid, void *vctx) {
  (void)tid;
  fl__MoeCtx *c = (fl__MoeCtx *)vctx;
  size_t tile_r = 64;
  size_t r0 = task_idx * tile_r;
  size_t r1 = r0 + tile_r; if (r1 > c->n_embd) r1 = c->n_embd;
  size_t nr = r1 - r0;
  float acc[64] = {0};
  const flTensor *Wd = &c->L->ffn_down_exps;
  size_t nb_ff = c->n_ff / FL_QK_K;
  for (uint32_t e = 0; e < c->n_used; e++) {
    uint32_t eid = c->exp_ids[e];
    float we = c->exp_w[e];
    const uint8_t *ebase = (const uint8_t *)Wd->data + ((size_t)eid * c->n_embd + r0) * Wd->row_bytes;
    const float *m_f = c->mid + e * c->n_ff;
    const flBlockQ8_K *m_q = c->mid_q8k + e * nb_ff;
    for (size_t i = 0; i < nr; i++) {
      acc[i] += we * fl__dot_row(ebase + i * Wd->row_bytes, Wd->type, c->n_ff, m_f, m_q, FL_TYPE_Q8_K);
    }
  }
  memcpy(c->out + r0, acc, nr * sizeof(float));
}

/* ---- Parallel GQA Attention worker ---- */
typedef struct {
  const float *q;       /* [n_head * head_dim] */
  const uint16_t *k_cache, *v_cache;
  const uint32_t *sel_pos; /* NULL = dense [0..n_kv-1] */
  uint32_t n_kv;
  uint32_t n_head, n_head_kv, head_dim;
  float scale;
  float *out;           /* [n_head * head_dim] */
} fl__AttnCtx;

static void fl__attn_worker(int tid, int nt, void *vctx) {
  fl__AttnCtx *c = (fl__AttnCtx *)vctx;
  uint32_t h0 = (c->n_head * (uint32_t)tid) / (uint32_t)nt;
  uint32_t h1 = (c->n_head * (uint32_t)(tid + 1)) / (uint32_t)nt;
  uint32_t D = c->head_dim;
  uint32_t kv_stride = c->n_head_kv * D;
  uint32_t gqa = c->n_head / c->n_head_kv;
  for (uint32_t h = h0; h < h1; h++) {
    uint32_t kvh = h / gqa;
    const float *qh = c->q + h * D;
    float *oh = c->out + h * D;
    for (uint32_t d = 0; d < D; d++) oh[d] = 0.0f;
    float mx = -FLT_MAX;
    float sum = 0.0f;
    for (uint32_t i = 0; i < c->n_kv; i++) {
      uint32_t p = c->sel_pos ? c->sel_pos[i] : i;
      const uint16_t *kp = c->k_cache + (size_t)p * kv_stride + kvh * D;
      const uint16_t *vp = c->v_cache + (size_t)p * kv_stride + kvh * D;
      float score = fl__vec_dot_f16_f32(D, kp, qh) * c->scale;
      if (score > mx) {
        float corr = expf(mx - score);
        mx = score;
        sum *= corr;
        for (uint32_t d = 0; d < D; d++) oh[d] *= corr;
      }
      float w = expf(score - mx);
      sum += w;
      for (uint32_t d = 0; d < D; d++) oh[d] += w * flFp16ToF32(vp[d]);
    }
    float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    for (uint32_t d = 0; d < D; d++) oh[d] *= inv;
  }
}

/* Single-token forward pass through one layer */
static void fl__forward_layer_token(flContext *ctx, const flLayer *L, uint32_t il,
                                    uint32_t pos, int32_t tok, bool is_mtp,
                                    float *res_hc, float *ple_emb_opt) {
  flModel *m = ctx->model;
  const flHparams *hp = &m->hp;
  uint32_t n_embd = hp->n_embd;
  uint32_t hc = hp->hc_mult;
  uint32_t hc_lr = hp->hc_low_rank;
  uint32_t hc_dim = hc * n_embd;
  float eps = hp->rms_eps;
  double t0, t1;

  nnArenaReset(&ctx->arena);
  float *hc_scratch = (float *)nnArenaAlloc(&ctx->arena, (hc_dim * 4 + 4096) * sizeof(float));
  float *cur        = (float *)nnArenaAlloc(&ctx->arena, n_embd * sizeof(float));
  float *blk_out    = (float *)nnArenaAlloc(&ctx->arena, n_embd * sizeof(float));
  float *inject     = (float *)nnArenaAlloc(&ctx->arena, hc * sizeof(float));
  flBlockQ8_0 *cur_q8_0 = (flBlockQ8_0 *)nnArenaAlloc(&ctx->arena, (n_embd / 32) * sizeof(flBlockQ8_0));
  flBlockQ8_K *cur_q8_k = (flBlockQ8_K *)nnArenaAlloc(&ctx->arena, (n_embd / FL_QK_K) * sizeof(flBlockQ8_K));

  /* PLE injection at layer 1 */
  if (!is_mtp && hp->is_ple[il] && ple_emb_opt && L->ple_key.data) {
    getT(&t0);
    float *key = (float *)nnArenaAlloc(&ctx->arena, hc_dim * sizeof(float));
    float *val = (float *)nnArenaAlloc(&ctx->arena, n_embd * sizeof(float));
    float *qry = (float *)nnArenaAlloc(&ctx->arena, hc_dim * sizeof(float));
    float *gated = (float *)nnArenaAlloc(&ctx->arena, hc_dim * sizeof(float));
    float *norm_g = (float *)nnArenaAlloc(&ctx->arena, hc_dim * sizeof(float));
    float *conv_out = (float *)nnArenaAlloc(&ctx->arena, hc_dim * sizeof(float));
    flBlockQ8_0 *ple_q8 = (flBlockQ8_0 *)nnArenaAlloc(&ctx->arena, (n_embd / 32) * sizeof(flBlockQ8_0));
    flQuantizeQ8_0(ple_emb_opt, ple_q8, n_embd);
    flMatVec(&L->ple_key, ple_emb_opt, ple_q8, FL_TYPE_Q8_0, key);
    flMatVec(&L->ple_value, ple_emb_opt, ple_q8, FL_TYPE_Q8_0, val);
    float inv_sq = 1.0f / sqrtf((float)n_embd);
    for (uint32_t s = 0; s < hc; s++) {
      nnRmsNorm(key + s * n_embd, (const float *)L->ple_norm_key.data + s * n_embd, key + s * n_embd, n_embd, eps);
      nnRmsNorm(res_hc + s * n_embd, (const float *)L->ple_norm_query.data + s * n_embd, qry + s * n_embd, n_embd, eps);
      float dp = nnDot(key + s * n_embd, qry + s * n_embd, n_embd) * inv_sq;
      float sgn = dp > 0.0f ? 1.0f : (dp < 0.0f ? -1.0f : 0.0f);
      float g = fl__sigmoidf(sgn * sqrtf(fmaxf(fabsf(dp), 1e-6f)));
      for (uint32_t d = 0; d < n_embd; d++) gated[s * n_embd + d] = val[d] * g;
      nnRmsNorm(gated + s * n_embd, (const float *)L->ple_norm_conv.data + s * n_embd, norm_g + s * n_embd, n_embd, eps);
    }
    uint32_t kern = hp->ple_conv_kernel;
    uint32_t dil = hp->ple_ngram_size;
    uint32_t hist = (kern - 1) * dil;
    const uint16_t *w_f16 = (const uint16_t *)L->ple_conv1d.data;
    for (uint32_t c = 0; c < hc_dim; c++) {
      float acc = 0.0f;
      for (uint32_t k = 0; k < kern - 1; k++) {
        uint32_t hidx = k * dil;
        acc += flFp16ToF32(w_f16[c * kern + k]) * ctx->ple_conv_state[hidx * hc_dim + c];
      }
      acc += flFp16ToF32(w_f16[c * kern + (kern - 1)]) * norm_g[c];
      conv_out[c] = fl__siluf(acc);
    }
    memmove(ctx->ple_conv_state, ctx->ple_conv_state + hc_dim, (hist - 1) * hc_dim * sizeof(float));
    memcpy(ctx->ple_conv_state + (hist - 1) * hc_dim, norm_g, hc_dim * sizeof(float));
    for (uint32_t i = 0; i < hc_dim; i++) res_hc[i] += gated[i] + conv_out[i];
    getT(&t1); ctx->stats.t_ple += (t1 - t0);
  }
  (void)tok;

  /* Hyper-Connection Mix (Attention) */
  getT(&t0);
  flHcMix(res_hc, &L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_up,
          n_embd, hc, hc_lr, eps, cur, inject, hc_scratch);
  getT(&t1); ctx->stats.t_hc += (t1 - t0);

  flQuantizeQ8_0(cur, cur_q8_0, n_embd);
  flQuantizeQ8_K(cur, cur_q8_k, n_embd);

  if (!is_mtp && hp->is_recurrent[il]) {
    /* Gated DeltaNet Linear Attention */
    getT(&t0);
    uint32_t D = hp->ssm_d_state;
    uint32_t nkh = hp->ssm_n_group;
    uint32_t nvh = hp->ssm_dt_rank;
    uint32_t conv_ch = nkh * D * 2 + hp->ssm_d_inner;
    uint32_t n_qkvz = conv_ch + hp->ssm_d_inner;
    float *qkvz = (float *)nnArenaAlloc(&ctx->arena, n_qkvz * sizeof(float));
    float *ba   = (float *)nnArenaAlloc(&ctx->arena, nvh * 2 * sizeof(float));
    float *conv_out = (float *)nnArenaAlloc(&ctx->arena, conv_ch * sizeof(float));
    float *dn_out   = (float *)nnArenaAlloc(&ctx->arena, hp->ssm_d_inner * sizeof(float));
    flBlockQ8_0 *out_q8 = (flBlockQ8_0 *)nnArenaAlloc(&ctx->arena, (hp->ssm_d_inner / 32) * sizeof(flBlockQ8_0));

    flMatVec(&L->attn_qkv_gate, cur,
             L->attn_qkv_gate.type == FL_TYPE_Q6_K ? (const void *)cur_q8_k : (const void *)cur_q8_0,
             L->attn_qkv_gate.type == FL_TYPE_Q6_K ? FL_TYPE_Q8_K : FL_TYPE_Q8_0, qkvz);
    flMatVec(&L->ssm_beta_alpha, cur, NULL, FL_TYPE_F32, ba);

    float beta[64], gate[64];
    const float *ssm_a = (const float *)L->ssm_a.data;
    const float *dt_b  = (const float *)L->ssm_dt_bias.data;
    for (uint32_t h = 0; h < nvh; h++) {
      beta[h] = fl__sigmoidf(ba[h]);
      gate[h] = ssm_a[h] * nnSoftplusf(ba[nvh + h] + dt_b[h]);
    }

    uint32_t kern = hp->ssm_d_conv;
    uint32_t hist = kern - 1;
    const float *cw = (const float *)L->ssm_conv1d.data;
    float *cst = ctx->conv_state[il];
    for (uint32_t c = 0; c < conv_ch; c++) {
      float acc = cw[c * kern + (kern - 1)] * qkvz[c];
      for (uint32_t k = 0; k < hist; k++) acc += cw[c * kern + k] * cst[k * conv_ch + c];
      conv_out[c] = fl__siluf(acc);
    }
    memmove(cst, cst + conv_ch, (hist - 1) * conv_ch * sizeof(float));
    memcpy(cst + (hist - 1) * conv_ch, qkvz, conv_ch * sizeof(float));

    float *q = conv_out;
    float *k = conv_out + nkh * D;
    float *v = conv_out + nkh * D * 2;
    for (uint32_t h = 0; h < nkh; h++) {
      nnL2Norm(q + h * D, q + h * D, D, eps);
      nnL2Norm(k + h * D, k + h * D, D, eps);
    }

    fl__DeltaNetCtx dctx = {
      .state_base = ctx->ssm_state[il],
      .q = q, .k = k, .v = v, .gate = gate, .beta = beta,
      .out = dn_out,
      .head_dim = D, .num_k_heads = nkh, .num_v_heads = nvh,
      .q_scale = 1.0f / sqrtf((float)D)
    };
    nnPoolRun(fl__deltanet_worker, &dctx);

    /* Qwen4 sigmoid-gated RMSNorm (NOT SiLU!) */
    const float *z = qkvz + conv_ch;
    const float *sn = (const float *)L->ssm_norm.data;
    for (uint32_t h = 0; h < nvh; h++) {
      nnRmsNorm(dn_out + h * D, sn, dn_out + h * D, D, eps);
      for (uint32_t d = 0; d < D; d++) dn_out[h * D + d] *= fl__sigmoidf(z[h * D + d]);
    }
    flQuantizeQ8_0(dn_out, out_q8, hp->ssm_d_inner);
    flMatVec(&L->ssm_out, dn_out, out_q8, FL_TYPE_Q8_0, blk_out);
    getT(&t1); ctx->stats.t_gdn += (t1 - t0);
  } else {
    /* Qwen Sparse Attention (Full GQA 16Q/2KV + Partial RoPE-64 + QSA indexer + sigmoid gate) */
    getT(&t0);
    uint32_t nh = hp->n_head;
    uint32_t nkv = hp->n_head_kv;
    uint32_t D = hp->head_dim_k;
    uint32_t qdim = nh * D;
    uint32_t kvdim = nkv * D;
    float *qfull = (float *)nnArenaAlloc(&ctx->arena, qdim * 2 * sizeof(float));
    float *q     = (float *)nnArenaAlloc(&ctx->arena, qdim * sizeof(float));
    float *gate  = (float *)nnArenaAlloc(&ctx->arena, qdim * sizeof(float));
    float *k     = (float *)nnArenaAlloc(&ctx->arena, kvdim * sizeof(float));
    float *v     = (float *)nnArenaAlloc(&ctx->arena, kvdim * sizeof(float));
    float *aout  = (float *)nnArenaAlloc(&ctx->arena, qdim * sizeof(float));
    flBlockQ8_0 *ao_q8 = (flBlockQ8_0 *)nnArenaAlloc(&ctx->arena, (qdim / 32) * sizeof(flBlockQ8_0));

    flMatVec(&L->attn_q, cur,
             L->attn_q.type == FL_TYPE_Q6_K ? (const void *)cur_q8_k : (const void *)cur_q8_0,
             L->attn_q.type == FL_TYPE_Q6_K ? FL_TYPE_Q8_K : FL_TYPE_Q8_0, qfull);
    flMatVec(&L->attn_k, cur, cur_q8_0, FL_TYPE_Q8_0, k);
    flMatVec(&L->attn_v, cur, cur_q8_0, FL_TYPE_Q8_0, v);

    for (uint32_t h = 0; h < nh; h++) {
      memcpy(q + h * D, qfull + h * (2 * D), D * sizeof(float));
      memcpy(gate + h * D, qfull + h * (2 * D) + D, D * sizeof(float));
      nnRmsNorm(q + h * D, (const float *)L->attn_q_norm.data, q + h * D, D, eps);
    }
    for (uint32_t h = 0; h < nkv; h++) {
      nnRmsNorm(k + h * D, (const float *)L->attn_k_norm.data, k + h * D, D, eps);
    }
    uint32_t hr = hp->rope_dim / 2;
    flApplyRoPE(q, nh, D, hp->rope_dim, ctx->rope_cos + pos * hr, ctx->rope_sin + pos * hr);
    flApplyRoPE(k, nkv, D, hp->rope_dim, ctx->rope_cos + pos * hr, ctx->rope_sin + pos * hr);

    uint16_t *kc = is_mtp ? ctx->mtp_k_cache : ctx->k_cache[il];
    uint16_t *vc = is_mtp ? ctx->mtp_v_cache : ctx->v_cache[il];
    uint16_t *kslot = kc + (size_t)pos * kvdim;
    uint16_t *vslot = vc + (size_t)pos * kvdim;
    for (uint32_t i = 0; i < kvdim; i++) {
      kslot[i] = flF32ToFp16(k[i]);
      vslot[i] = flF32ToFp16(v[i]);
    }

    /* Update QSA raw & pooled indexer keys */
    if (L->idx_k_proj.data) {
      float *ik_raw = is_mtp ? ctx->mtp_idx_k_raw : ctx->idx_k_raw[il];
      float *ik_pool = is_mtp ? ctx->mtp_idx_k_pool : ctx->idx_k_pool[il];
      uint32_t id = hp->idx_head_dim;
      flMatVec(&L->idx_k_proj, cur, NULL, FL_TYPE_F32, ik_raw + (size_t)pos * id);
      if ((pos + 1) % hp->idx_kpool == 0) {
        uint32_t b = pos / hp->idx_kpool;
        uint32_t p0 = b * hp->idx_kpool;
        float *pk = ik_pool + (size_t)b * id;
        for (uint32_t d = 0; d < id; d++) {
          float s = 0.0f;
          for (uint32_t r = 0; r < hp->idx_kpool; r++) s += ik_raw[(size_t)(p0 + r) * id + d];
          pk[d] = s / (float)hp->idx_kpool;
        }
        nnRmsNorm(pk, (const float *)L->idx_k_norm.data, pk, id, eps);
        flApplyRoPE(pk, 1, id, hp->rope_dim, ctx->rope_cos + p0 * hr, ctx->rope_sin + p0 * hr);
      }
    }

    fl__AttnCtx actx = {
      .q = q, .k_cache = kc, .v_cache = vc, .sel_pos = NULL,
      .n_kv = pos + 1, .n_head = nh, .n_head_kv = nkv, .head_dim = D,
      .scale = 1.0f / sqrtf((float)D), .out = aout
    };
    nnPoolRun(fl__attn_worker, &actx);

    for (uint32_t i = 0; i < qdim; i++) aout[i] *= fl__sigmoidf(gate[i]);
    flQuantizeQ8_0(aout, ao_q8, qdim);
    flMatVec(&L->attn_output, aout, ao_q8, FL_TYPE_Q8_0, blk_out);
    getT(&t1); ctx->stats.t_qsa += (t1 - t0);
  }

  /* Hyper-Connection Combine (Attention) */
  getT(&t0);
  flHcCombine(res_hc, blk_out, inject, n_embd, hc);
  /* Hyper-Connection Mix (FFN) */
  flHcMix(res_hc, &L->hc_ffn_norm, &L->hc_ffn_down_inject, &L->hc_ffn_up,
          n_embd, hc, hc_lr, eps, cur, inject, hc_scratch);
  getT(&t1); ctx->stats.t_hc += (t1 - t0);

  /* Router + Top-8 Softmax */
  uint32_t n_exp = hp->n_expert;
  uint32_t n_used = hp->n_expert_used;
  float *rlogits = (float *)nnArenaAlloc(&ctx->arena, n_exp * sizeof(float));
  flMatVec(&L->ffn_gate_inp, cur, NULL, FL_TYPE_F32, rlogits);
  nnSoftmax(rlogits, rlogits, n_exp);

  uint32_t exp_ids[FL_MAX_EXPERT_USE] = {0};
  float    exp_w[FL_MAX_EXPERT_USE] = {0};
  float    wsum = 0.0f;
  for (uint32_t e = 0; e < n_used; e++) {
    uint32_t best = 0;
    float bestv = -1.0f;
    for (uint32_t j = 0; j < n_exp; j++) {
      if (rlogits[j] > bestv) { bestv = rlogits[j]; best = j; }
    }
    exp_ids[e] = best;
    exp_w[e] = bestv;
    wsum += bestv;
    rlogits[best] = -2.0f;
  }
  if (wsum > 0.0f) { for (uint32_t e = 0; e < n_used; e++) exp_w[e] /= wsum; }

  /* Overlapped NVMe prefetch of selected experts BEFORE running RAM-hot shared expert */
  if (ctx->prefetch_experts) {
    for (uint32_t e = 0; e < n_used; e++) {
      fl__prefetch_expert(&L->ffn_gate_exps, exp_ids[e]);
      fl__prefetch_expert(&L->ffn_up_exps, exp_ids[e]);
      fl__prefetch_expert(&L->ffn_down_exps, exp_ids[e]);
    }
  }

  /* Quantize cur ONCE for both shared expert (Q8_0) and routed experts (Q8_K) */
  flQuantizeQ8_0(cur, cur_q8_0, n_embd);
  flQuantizeQ8_K(cur, cur_q8_k, n_embd);

  /* Shared expert (RAM-hot, overlaps with NVMe prefetch) */
  getT(&t0);
  uint32_t n_sh = hp->n_ff_shexp;
  float *sh_g   = (float *)nnArenaAlloc(&ctx->arena, n_sh * sizeof(float));
  float *sh_u   = (float *)nnArenaAlloc(&ctx->arena, n_sh * sizeof(float));
  float *sh_mid = (float *)nnArenaAlloc(&ctx->arena, n_sh * sizeof(float));
  float *sh_out = (float *)nnArenaAlloc(&ctx->arena, n_embd * sizeof(float));
  flBlockQ8_0 *sh_q8 = (flBlockQ8_0 *)nnArenaAlloc(&ctx->arena, (n_sh / 32) * sizeof(flBlockQ8_0));
  flMatVec(&L->ffn_gate_shexp, cur, cur_q8_0, FL_TYPE_Q8_0, sh_g);
  flMatVec(&L->ffn_up_shexp, cur, cur_q8_0, FL_TYPE_Q8_0, sh_u);
  nnSiluMul(sh_g, sh_u, sh_mid, n_sh);
  flQuantizeQ8_0(sh_mid, sh_q8, n_sh);
  flMatVec(&L->ffn_down_shexp, sh_mid, sh_q8, FL_TYPE_Q8_0, sh_out);
  float sh_gate = fl__sigmoidf(nnDot((const float *)L->ffn_gate_inp_shexp.data, cur, n_embd));
  getT(&t1); ctx->stats.t_shexp += (t1 - t0);

  /* Dynamic Work-Stealing MoE */
  getT(&t0);
  uint32_t n_ff = hp->n_ff_exp;
  float *mid = (float *)nnArenaAlloc(&ctx->arena, (size_t)n_used * n_ff * sizeof(float));
  flBlockQ8_K *mid_q8k = (flBlockQ8_K *)nnArenaAlloc(&ctx->arena, (size_t)n_used * (n_ff / FL_QK_K) * sizeof(flBlockQ8_K));
  fl__MoeCtx mctx = {
    .L = L, .exp_ids = exp_ids, .exp_w = exp_w,
    .n_used = n_used, .n_ff = n_ff, .n_embd = n_embd,
    .x_f32 = cur, .x_q8k = cur_q8_k,
    .mid = mid, .mid_q8k = mid_q8k, .out = blk_out
  };
  size_t tiles_gu = (size_t)n_used * ((n_ff + 63) / 64);
  nnPoolRunDynamic(tiles_gu, 1, fl__moe_gate_up_task, &mctx);
  for (uint32_t e = 0; e < n_used; e++) {
    flQuantizeQ8_K(mid + e * n_ff, mid_q8k + e * (n_ff / FL_QK_K), n_ff);
  }
  size_t tiles_d = (n_embd + 63) / 64;
  nnPoolRunDynamic(tiles_d, 1, fl__moe_down_task, &mctx);
  nnAxpy(blk_out, sh_out, sh_gate, n_embd);
  getT(&t1); ctx->stats.t_moe += (t1 - t0);

  /* Hyper-Connection Combine (FFN) */
  getT(&t0);
  flHcCombine(res_hc, blk_out, inject, n_embd, hc);
  getT(&t1); ctx->stats.t_hc += (t1 - t0);
}

static bool fl__load_ple_emb(flContext *ctx, uint32_t pos, int32_t tok, float *ple_emb) {
  flModel *m = ctx->model;
  const flHparams *hp = &m->hp;
  if (hp->ple_n_heads == 0 || !m->per_layer_token_embd.data) return false;
  uint32_t rows[FL_MAX_PLE_HEADS];
  flPleHash(hp, ctx->prev_toks, pos, tok, rows);
  size_t rb = m->per_layer_token_embd.row_bytes;
  uint8_t qbuf[256];
  for (uint32_t h = 0; h < hp->ple_n_heads; h++) {
    if (ctx->use_ple_pread) {
      off_t off = (off_t)(m->per_layer_token_embd.file_offset + (uint64_t)rows[h] * rb);
      if (pread(m->fd, qbuf, rb, off) != (ssize_t)rb) return false;
      flDequantRow(qbuf, m->per_layer_token_embd.type, ple_emb + h * hp->ple_head_dim, hp->ple_head_dim);
    } else {
      const uint8_t *src = (const uint8_t *)m->per_layer_token_embd.data + (uint64_t)rows[h] * rb;
      flDequantRow(src, m->per_layer_token_embd.type, ple_emb + h * hp->ple_head_dim, hp->ple_head_dim);
    }
  }
  return true;
}

bool flForward(flContext *ctx, const int32_t *tokens, uint32_t n_tokens) {
  if (!ctx || !tokens || n_tokens == 0) return false;
  flModel *m = ctx->model;
  const flHparams *hp = &m->hp;
  if (ctx->pos + n_tokens >= ctx->max_ctx) {
    fprintf(stderr, "fast_llama: context limit (%u) reached\n", ctx->max_ctx);
    return false;
  }
  uint32_t n_embd = hp->n_embd;
  uint32_t hc = hp->hc_mult;
  uint32_t hc_dim = hc * n_embd;
  float *emb = (float *)nnAllocAligned(n_embd * sizeof(float));
  float *res_hc = (float *)nnAllocAligned(hc_dim * sizeof(float));
  float *ple_emb = (float *)nnAllocAligned(n_embd * sizeof(float));

  for (uint32_t ti = 0; ti < n_tokens; ti++) {
    uint32_t pos = ctx->pos;
    int32_t tok = tokens[ti];
    ctx->prev_toks[pos] = tok;

    /* Token embedding lookup (Q8_0) */
    const uint8_t *erow = (const uint8_t *)m->token_embd.data + (uint64_t)tok * m->token_embd.row_bytes;
    flDequantRow(erow, m->token_embd.type, emb, n_embd);
    for (uint32_t s = 0; s < hc; s++) memcpy(res_hc + s * n_embd, emb, n_embd * sizeof(float));

    bool has_ple = fl__load_ple_emb(ctx, pos, tok, ple_emb);

    for (uint32_t il = 0; il < hp->n_layer; il++) {
      fl__forward_layer_token(ctx, &m->layers[il], il, pos, tok, false, res_hc, has_ple ? ple_emb : NULL);
    }

    if (ctx->enable_mtp && ctx->last_res_hc) {
      memcpy(ctx->last_res_hc, res_hc, hc_dim * sizeof(float));
    }

    if (ti + 1 == n_tokens) {
      double t0, t1;
      getT(&t0);
      nnArenaReset(&ctx->arena);
      float *hc_scratch = (float *)nnArenaAlloc(&ctx->arena, (hc_dim * 4 + 4096) * sizeof(float));
      float *head_cur = (float *)nnArenaAlloc(&ctx->arena, n_embd * sizeof(float));
      flBlockQ8_0 *head_q8 = (flBlockQ8_0 *)nnArenaAlloc(&ctx->arena, (n_embd / 32) * sizeof(flBlockQ8_0));
      flHcMix(res_hc, &m->output_hc_norm, &m->output_hc_down, &m->output_hc_up,
              n_embd, hc, hp->hc_low_rank, hp->rms_eps, head_cur, NULL, hc_scratch);
      flQuantizeQ8_0(head_cur, head_q8, n_embd);
      flMatVec(&m->output, head_cur, head_q8, FL_TYPE_Q8_0, ctx->logits);
      getT(&t1); ctx->stats.t_lmhead += (t1 - t0);
    }
    ctx->pos++;
  }

  free(ple_emb);
  free(res_hc);
  free(emb);
  return true;
}

int32_t flMtpDraft(flContext *ctx, int32_t last_token) {
  if (!ctx->enable_mtp || !ctx->model->has_mtp || !ctx->last_res_hc) return -1;
  flModel *m = ctx->model;
  const flHparams *hp = &m->hp;
  const flLayer *L = &m->mtp;
  uint32_t n_embd = hp->n_embd;
  uint32_t hc = hp->hc_mult;
  uint32_t hc_dim = hc * n_embd;

  float *emb = (float *)nnAllocAligned(n_embd * sizeof(float));
  float *e_norm = (float *)nnAllocAligned(n_embd * sizeof(float));
  float *h_norm = (float *)nnAllocAligned(hc_dim * sizeof(float));
  float *eh_in  = (float *)nnAllocAligned(2 * n_embd * sizeof(float));
  float *mtp_hc = (float *)nnAllocAligned(hc_dim * sizeof(float));
  flBlockQ8_0 *eh_q8 = (flBlockQ8_0 *)nnAllocAligned((2 * n_embd / 32) * sizeof(flBlockQ8_0));

  const uint8_t *erow = (const uint8_t *)m->token_embd.data + (uint64_t)last_token * m->token_embd.row_bytes;
  flDequantRow(erow, m->token_embd.type, emb, n_embd);
  nnRmsNorm(emb, (const float *)L->nextn_enorm.data, e_norm, n_embd, hp->rms_eps);
  /* NOTE: MTP hnorm is a single RMS over ALL hc*n_embd elements */
  nnRmsNorm(ctx->last_res_hc, (const float *)L->nextn_hnorm.data, h_norm, hc_dim, hp->rms_eps);
  for (uint32_t s = 0; s < hc; s++) {
    memcpy(eh_in, e_norm, n_embd * sizeof(float));
    memcpy(eh_in + n_embd, h_norm + s * n_embd, n_embd * sizeof(float));
    flQuantizeQ8_0(eh_in, eh_q8, 2 * n_embd);
    flMatVec(&L->nextn_eh_proj, eh_in, eh_q8, FL_TYPE_Q8_0, mtp_hc + s * n_embd);
  }

  fl__forward_layer_token(ctx, L, hp->n_layer, ctx->pos > 0 ? ctx->pos - 1 : 0, last_token, true, mtp_hc, NULL);

  nnArenaReset(&ctx->arena);
  float *hc_scratch = (float *)nnArenaAlloc(&ctx->arena, (hc_dim * 4 + 4096) * sizeof(float));
  float *head_cur = (float *)nnArenaAlloc(&ctx->arena, n_embd * sizeof(float));
  flBlockQ8_0 *head_q8 = (flBlockQ8_0 *)nnArenaAlloc(&ctx->arena, (n_embd / 32) * sizeof(flBlockQ8_0));
  flHcMix(mtp_hc, &L->nextn_hc_head_norm, &L->nextn_hc_head_down, &L->nextn_hc_head_up,
          n_embd, hc, hp->hc_low_rank, hp->rms_eps, head_cur, NULL, hc_scratch);
  flQuantizeQ8_0(head_cur, head_q8, n_embd);
  flMatVec(&m->output, head_cur, head_q8, FL_TYPE_Q8_0, ctx->logits_draft);

  free(eh_q8); free(mtp_hc); free(eh_in); free(h_norm); free(e_norm); free(emb);
  ctx->stats.mtp_drafts++;
  return flArgmax(ctx->logits_draft, hp->n_vocab);
}

int flMtpStep(flContext *ctx, int32_t t1, int32_t t_draft, const flSampleParams *sp, int32_t *out_tokens) {
  const flHparams *hp = &ctx->model->hp;
  /* Advance committed state with t1 */
  if (!flForward(ctx, &t1, 1)) return 0;
  int32_t verified = flSample(ctx->logits, hp->n_vocab, sp);
  out_tokens[0] = verified;
  if (verified != t_draft) return 1;
  /* Accepted! Snapshot states and advance with t_draft */
  ctx->stats.mtp_accepts++;
  if (!flForward(ctx, &t_draft, 1)) return 1;
  out_tokens[1] = flSample(ctx->logits, hp->n_vocab, sp);
  return 2;
}

/* ---- Sampling ---- */

int32_t flArgmax(const float *logits, uint32_t vocab) {
  int32_t best = 0;
  float bestv = logits[0];
  for (uint32_t i = 1; i < vocab; i++) {
    if (logits[i] > bestv) { bestv = logits[i]; best = (int32_t)i; }
  }
  return best;
}

int32_t flSample(const float *logits, uint32_t vocab, const flSampleParams *sp) {
  if (!sp || sp->temp <= 0.0f) return flArgmax(logits, vocab);
  float inv_t = 1.0f / sp->temp;
  int k = (sp->top_k > 0 && (uint32_t)sp->top_k < vocab) ? sp->top_k : 64;
  int32_t *ids = (int32_t *)malloc((size_t)k * sizeof(int32_t));
  float   *vals = (float *)malloc((size_t)k * sizeof(float));
  for (int i = 0; i < k; i++) { ids[i] = -1; vals[i] = -FLT_MAX; }
  for (uint32_t i = 0; i < vocab; i++) {
    float v = logits[i];
    if (v <= vals[k - 1]) continue;
    int j = k - 1;
    while (j > 0 && vals[j - 1] < v) {
      vals[j] = vals[j - 1];
      ids[j] = ids[j - 1];
      j--;
    }
    vals[j] = v;
    ids[j] = (int32_t)i;
  }
  float mx = vals[0];
  float sum = 0.0f;
  for (int i = 0; i < k; i++) { vals[i] = expf((vals[i] - mx) * inv_t); sum += vals[i]; }
  float r = nn__rng_u01() * sum;
  float acc = 0.0f;
  int32_t pick = ids[0];
  for (int i = 0; i < k; i++) {
    acc += vals[i];
    if (acc >= r) { pick = ids[i]; break; }
  }
  free(vals);
  free(ids);
  return pick;
}

#endif /* FAST_LLAMA_IMPLEMENTATION */
