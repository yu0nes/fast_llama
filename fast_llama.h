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
  uint8_t  qh[4];  /* 32 x 5th bit */
  uint8_t  qs[16]; /* 32 x low 4-bit nibbles */
} flBlockQ5_0;     /* 22 bytes / 32 elements */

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
  bool        fast_lmhead;

  /* Owned load-time converted buffers (e.g. F32->F16 router/beta_alpha) */
  void      **owned_bufs;
  size_t      n_owned_bufs;
  size_t      cap_owned_bufs;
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
  float    *conv_state[FL_MAX_LAYERS];     /* [3 * 8192] per recurrent layer (ring buffer) */
  float    *conv_shadow[FL_MAX_LAYERS];
  uint32_t  conv_head[FL_MAX_LAYERS];
  uint32_t  conv_head_shadow[FL_MAX_LAYERS];
  float    *ple_conv_state;                /* [9 * 8192] (ring buffer) */
  float    *ple_conv_shadow;
  uint32_t  ple_conv_head;
  uint32_t  ple_conv_head_shadow;

  /* Saved trunk residual for MTP input */
  float    *last_res_hc;                   /* [hc_mult * n_embd] */
  float    *last_res_hc_t0;                /* [hc_mult * n_embd] saved after t0 in batched MTP */
  flTensor  mtp_output_q4;                 /* Optional Q4_0 draft LM head for fast lossless MTP */

  /* Hot-expert prefetch tracking to avoid redundant madvise syscalls */
  uint32_t  exp_last_used[FL_MAX_LAYERS][256];
  uint32_t  exp_step;

  /* Pre-allocated forward scratch buffers (zero malloc/free per call) */
  float    *tmp_emb;
  float    *tmp_res_hc;
  float    *tmp_ple_emb;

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
    case FL_TYPE_Q5_0: return sizeof(flBlockQ5_0);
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
    case FL_TYPE_Q5_0:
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
    __m256 x0 = _mm256_loadu_ps(xb +  0);
    __m256 x1 = _mm256_loadu_ps(xb +  8);
    __m256 x2 = _mm256_loadu_ps(xb + 16);
    __m256 x3 = _mm256_loadu_ps(xb + 24);
    __m256 vm = _mm256_max_ps(
      _mm256_max_ps(_mm256_and_ps(x0, sign_mask), _mm256_and_ps(x1, sign_mask)),
      _mm256_max_ps(_mm256_and_ps(x2, sign_mask), _mm256_and_ps(x3, sign_mask)));
    amax = nn__hmax256_ps(vm);
    float d = amax / 127.0f;
    float id = d != 0.0f ? 1.0f / d : 0.0f;
    y[i].d = flF32ToFp16(d);
    __m256 vid = _mm256_set1_ps(id);
    __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(x0, vid));
    __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(x1, vid));
    __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(x2, vid));
    __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(x3, vid));
    __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
    __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
    __m256i q   = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
    _mm256_storeu_si256((__m256i *)y[i].qs, q);
#else
    for (int j = 0; j < 32; j++) {
      float a = fabsf(xb[j]);
      if (a > amax) amax = a;
    }
    float d = amax / 127.0f;
    float id = d != 0.0f ? 1.0f / d : 0.0f;
    y[i].d = flF32ToFp16(d);
    for (int j = 0; j < 32; j++) {
      y[i].qs[j] = (int8_t)lrintf(xb[j] * id);
    }
#endif
  }
}

/* Quantize float[k] -> Q8_K (k multiple of 256), matching llama.cpp quantize_row_q8_K_ref */
void flQuantizeQ8_K(const float *x, flBlockQ8_K *y, size_t k) {
  size_t nb = k / FL_QK_K;
  for (size_t i = 0; i < nb; i++) {
    const float *xb = x + i * FL_QK_K;
#ifdef NN_USE_AVX2_F32
    const __m256 sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    __m256 vmx = _mm256_setzero_ps();
    for (int j = 0; j < FL_QK_K; j += 32) {
      __m256 a0 = _mm256_and_ps(_mm256_loadu_ps(xb + j +  0), sign_mask);
      __m256 a1 = _mm256_and_ps(_mm256_loadu_ps(xb + j +  8), sign_mask);
      __m256 a2 = _mm256_and_ps(_mm256_loadu_ps(xb + j + 16), sign_mask);
      __m256 a3 = _mm256_and_ps(_mm256_loadu_ps(xb + j + 24), sign_mask);
      vmx = _mm256_max_ps(vmx, _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3)));
    }
    float amax = nn__hmax256_ps(vmx);
    if (amax == 0.0f) {
      y[i].d = 0.0f;
      memset(y[i].qs, 0, FL_QK_K);
      memset(y[i].bsums, 0, sizeof(y[i].bsums));
      continue;
    }
    float maxv = amax;
    for (int j = 0; j < FL_QK_K; j++) {
      if (fabsf(xb[j]) == amax) { maxv = xb[j]; break; }
    }
    float iscale = -127.0f / maxv;
    __m256 viscale = _mm256_set1_ps(iscale);
    __m256i ones16 = _mm256_set1_epi16(1);
    for (int g = 0; g < FL_QK_K / 32; g++) {
      const float *xp = xb + g * 32;
      __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp +  0), viscale));
      __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp +  8), viscale));
      __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp + 16), viscale));
      __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp + 24), viscale));
      __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
      __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
      __m256i q   = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
      _mm256_storeu_si256((__m256i *)(y[i].qs + g * 32), q);
      /* Compute 2 x 16-element bsums from p01 and p23 */
      __m256i s01 = _mm256_madd_epi16(p01, ones16);
      __m256i s23 = _mm256_madd_epi16(p23, ones16);
      __m128i h0 = _mm_add_epi32(_mm256_castsi256_si128(s01), _mm256_extracti128_si256(s01, 1));
      __m128i h1 = _mm_add_epi32(_mm256_castsi256_si128(s23), _mm256_extracti128_si256(s23, 1));
      h0 = _mm_hadd_epi32(h0, h1);
      h0 = _mm_hadd_epi32(h0, h0);
      y[i].bsums[g * 2 + 0] = (int16_t)_mm_cvtsi128_si32(h0);
      y[i].bsums[g * 2 + 1] = (int16_t)_mm_extract_epi32(h0, 1);
    }
    y[i].d = 1.0f / iscale;
#else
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
#endif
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
    case FL_TYPE_Q5_0: {
      const flBlockQ5_0 *b = (const flBlockQ5_0 *)src;
      size_t nb = k / 32;
      for (size_t i = 0; i < nb; i++) {
        float d = flFp16ToF32(b[i].d);
        uint32_t qh;
        memcpy(&qh, b[i].qh, sizeof(qh));
        float *o = dst + i * 32;
        for (int j = 0; j < 16; j++) {
          uint8_t xh_0 = ((qh >> (j + 0)) << 4) & 0x10;
          uint8_t xh_1 = ((qh >> (j + 12))) & 0x10;
          int x0 = ((b[i].qs[j] & 0x0F) | xh_0) - 16;
          int x1 = ((b[i].qs[j] >> 4)   | xh_1) - 16;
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

static inline void fl__unpack_k4_scales_mins(const uint8_t *q, uint8_t sc[8], uint8_t m[8]) {
  sc[0] = q[0] & 63; m[0] = q[4] & 63;
  sc[1] = q[1] & 63; m[1] = q[5] & 63;
  sc[2] = q[2] & 63; m[2] = q[6] & 63;
  sc[3] = q[3] & 63; m[3] = q[7] & 63;
  sc[4] = (q[ 8] & 0xF) | ((q[0] >> 6) << 4);
  m[4]  = (q[ 8] >>  4) | ((q[4] >> 6) << 4);
  sc[5] = (q[ 9] & 0xF) | ((q[1] >> 6) << 4);
  m[5]  = (q[ 9] >>  4) | ((q[5] >> 6) << 4);
  sc[6] = (q[10] & 0xF) | ((q[2] >> 6) << 4);
  m[6]  = (q[10] >>  4) | ((q[6] >> 6) << 4);
  sc[7] = (q[11] & 0xF) | ((q[3] >> 6) << 4);
  m[7]  = (q[11] >>  4) | ((q[7] >> 6) << 4);
}

static inline float fl__vec_dot_q3_K_q8_K(size_t nb, const flBlockQ3_K * __restrict w,
                                          const flBlockQ8_K * __restrict x) {
  const uint32_t kmask1 = 0x03030303u;
  const uint32_t kmask2 = 0x0f0f0f0fu;
#ifdef NN_USE_AVX2_F32
  __m256 acc_f = _mm256_setzero_ps();
  const __m256i mask2 = _mm256_set1_epi8(3);
  const __m256i four  = _mm256_set1_epi8(4);
  const __m256i zero  = _mm256_setzero_si256();
  const __m256i sc_off = _mm256_set1_epi16(32);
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
    const uint8_t *scales = (const uint8_t *)aux;
    __m256i acc_i = _mm256_setzero_si256();
    uint8_t m = 1;
    int is = 0;
    for (int n = 0; n < FL_QK_K; n += 128) {
      __m256i qbits = _mm256_loadu_si256((const __m256i *)q);
      __m256i hbits = _mm256_loadu_si256((const __m256i *)hm);
      for (int j = 0; j < 4; j++) {
        __m256i l2 = _mm256_and_si256(qbits, mask2);
        __m256i hb = _mm256_and_si256(hbits, _mm256_set1_epi8((char)m));
        __m256i u_w = _mm256_or_si256(l2, _mm256_andnot_si256(_mm256_cmpeq_epi8(hb, zero), four));
        __m256i xq = _mm256_loadu_si256((const __m256i *)q8);
        __m256i p16 = _mm256_maddubs_epi16(u_w, xq);
        __m256i vsc = _mm256_set_m128i(
          _mm_set1_epi16((int16_t)(scales[is + 1] - 32)),
          _mm_set1_epi16((int16_t)(scales[is + 0] - 32)));
        acc_i = _mm256_add_epi32(acc_i, _mm256_madd_epi16(p16, vsc));
        is += 2;
        qbits = _mm256_srli_epi16(qbits, 2);
        m <<= 1;
        q8 += 32;
      }
      q += 32;
    }
    __m256i sc_16 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)aux)), sc_off);
    __m256i bsum_16 = _mm256_loadu_si256((const __m256i *)x[i].bsums);
    acc_i = _mm256_sub_epi32(acc_i, _mm256_slli_epi32(_mm256_madd_epi16(sc_16, bsum_16), 2));
    acc_f = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(acc_i), acc_f);
  }
  return nn__hsum256_ps(acc_f);
#else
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
    sumf += d * (float)sumi;
  }
  return sumf;
#endif
}

static inline float fl__vec_dot_q4_K_q8_K(size_t nb, const flBlockQ4_K * __restrict w,
                                          const flBlockQ8_K * __restrict x) {
#ifdef NN_USE_AVX2_F32
  __m256 acc_f = _mm256_setzero_ps();
  float sumf_min = 0.0f;
  const __m256i mask4 = _mm256_set1_epi8(0x0f);
  for (size_t i = 0; i < nb; i++) {
    const float xd = x[i].d;
    const float d = flFp16ToF32(w[i].d) * xd;
    const float dmin = flFp16ToF32(w[i].dmin) * xd;
    uint8_t sc[8], m[8];
    fl__unpack_k4_scales_mins(w[i].scales, sc, m);
    int32_t summs = 0;
    for (int j = 0; j < 8; j++) {
      summs += (int32_t)m[j] * (x[i].bsums[j * 2 + 0] + x[i].bsums[j * 2 + 1]);
    }
    sumf_min += dmin * (float)summs;
    const uint8_t *q4 = w[i].qs;
    const int8_t *q8 = x[i].qs;
    __m256i acc_i = _mm256_setzero_si256();
    for (int j = 0; j < 4; j++) {
      __m256i rq = _mm256_loadu_si256((const __m256i *)q4);
      __m256i wlo = _mm256_and_si256(rq, mask4);
      __m256i whi = _mm256_and_si256(_mm256_srli_epi16(rq, 4), mask4);
      __m256i x0 = _mm256_loadu_si256((const __m256i *)(q8 + 0));
      __m256i x1 = _mm256_loadu_si256((const __m256i *)(q8 + 32));
      __m256i p0 = _mm256_maddubs_epi16(wlo, x0);
      __m256i p1 = _mm256_maddubs_epi16(whi, x1);
      acc_i = _mm256_add_epi32(acc_i, _mm256_madd_epi16(p0, _mm256_set1_epi16((int16_t)sc[j * 2 + 0])));
      acc_i = _mm256_add_epi32(acc_i, _mm256_madd_epi16(p1, _mm256_set1_epi16((int16_t)sc[j * 2 + 1])));
      q4 += 32;
      q8 += 64;
    }
    acc_f = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(acc_i), acc_f);
  }
  return nn__hsum256_ps(acc_f) - sumf_min;
#else
  float sumf = 0.0f;
  for (size_t i = 0; i < nb; i++) {
    const float d = flFp16ToF32(w[i].d) * x[i].d;
    const float dmin = flFp16ToF32(w[i].dmin) * x[i].d;
    const uint8_t *q4 = w[i].qs;
    const int8_t *q8 = x[i].qs;
    int32_t summs = 0, sumi = 0;
    uint8_t sc[8], m[8];
    fl__unpack_k4_scales_mins(w[i].scales, sc, m);
    for (int j = 0; j < 4; j++) {
      int is = j * 2;
      summs += (int32_t)m[is + 0] * (x[i].bsums[is * 2 + 0] + x[i].bsums[is * 2 + 1]);
      summs += (int32_t)m[is + 1] * (x[i].bsums[is * 2 + 2] + x[i].bsums[is * 2 + 3]);
      int32_t s0 = 0, s1 = 0;
      for (int l = 0; l < 32; l++) s0 += (int32_t)(q4[l] & 0x0f) * q8[l];
      for (int l = 0; l < 32; l++) s1 += (int32_t)(q4[l] >> 4)   * q8[l + 32];
      sumi += s0 * sc[is + 0] + s1 * sc[is + 1];
      q4 += 32;
      q8 += 64;
    }
    sumf += d * (float)sumi - dmin * (float)summs;
  }
  return sumf;
#endif
}

static inline float fl__vec_dot_q5_K_q8_K(size_t nb, const flBlockQ5_K * __restrict w,
                                          const flBlockQ8_K * __restrict x) {
#ifdef NN_USE_AVX2_F32
  __m256 acc_f = _mm256_setzero_ps();
  float sumf_min = 0.0f;
  const __m256i mask4 = _mm256_set1_epi8(0x0f);
  const __m256i b1    = _mm256_set1_epi8(0x01);
  const __m256i b2    = _mm256_set1_epi8(0x02);
  for (size_t i = 0; i < nb; i++) {
    const float xd = x[i].d;
    const float d = flFp16ToF32(w[i].d) * xd;
    const float dmin = flFp16ToF32(w[i].dmin) * xd;
    uint8_t sc[8], m[8];
    fl__unpack_k4_scales_mins(w[i].scales, sc, m);
    int32_t summs = 0;
    for (int j = 0; j < 8; j++) {
      summs += (int32_t)m[j] * (x[i].bsums[j * 2 + 0] + x[i].bsums[j * 2 + 1]);
    }
    sumf_min += dmin * (float)summs;
    const uint8_t *ql = w[i].qs;
    const int8_t *q8 = x[i].qs;
    __m256i vqh = _mm256_loadu_si256((const __m256i *)w[i].qh);
    __m256i acc_i = _mm256_setzero_si256();
    for (int j = 0; j < 4; j++) {
      __m256i rq = _mm256_loadu_si256((const __m256i *)ql);
      __m256i h0 = _mm256_slli_epi16(_mm256_and_si256(vqh, b1), 4);
      __m256i h1 = _mm256_slli_epi16(_mm256_and_si256(vqh, b2), 3);
      __m256i w0 = _mm256_or_si256(_mm256_and_si256(rq, mask4), h0);
      __m256i w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(rq, 4), mask4), h1);
      __m256i x0 = _mm256_loadu_si256((const __m256i *)(q8 + 0));
      __m256i x1 = _mm256_loadu_si256((const __m256i *)(q8 + 32));
      __m256i p0 = _mm256_maddubs_epi16(w0, x0);
      __m256i p1 = _mm256_maddubs_epi16(w1, x1);
      acc_i = _mm256_add_epi32(acc_i, _mm256_madd_epi16(p0, _mm256_set1_epi16((int16_t)sc[j * 2 + 0])));
      acc_i = _mm256_add_epi32(acc_i, _mm256_madd_epi16(p1, _mm256_set1_epi16((int16_t)sc[j * 2 + 1])));
      vqh = _mm256_srli_epi16(vqh, 2);
      ql += 32;
      q8 += 64;
    }
    acc_f = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(acc_i), acc_f);
  }
  return nn__hsum256_ps(acc_f) - sumf_min;
#else
  float sumf = 0.0f;
  for (size_t i = 0; i < nb; i++) {
    const float d = flFp16ToF32(w[i].d) * x[i].d;
    const float dmin = flFp16ToF32(w[i].dmin) * x[i].d;
    const uint8_t *ql = w[i].qs;
    const uint8_t *qh = w[i].qh;
    const int8_t *q8 = x[i].qs;
    int32_t summs = 0, sumi = 0;
    uint8_t u1 = 1, u2 = 2;
    uint8_t sc[8], m[8];
    fl__unpack_k4_scales_mins(w[i].scales, sc, m);
    for (int j = 0; j < 4; j++) {
      int is = j * 2;
      summs += (int32_t)m[is + 0] * (x[i].bsums[is * 2 + 0] + x[i].bsums[is * 2 + 1]);
      summs += (int32_t)m[is + 1] * (x[i].bsums[is * 2 + 2] + x[i].bsums[is * 2 + 3]);
      int32_t s0 = 0, s1 = 0;
      for (int l = 0; l < 32; l++) s0 += (int32_t)((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) * q8[l];
      for (int l = 0; l < 32; l++) s1 += (int32_t)((ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) * q8[l + 32];
      sumi += s0 * sc[is + 0] + s1 * sc[is + 1];
      ql += 32;
      q8 += 64;
      u1 <<= 2;
      u2 <<= 2;
    }
    sumf += d * (float)sumi - dmin * (float)summs;
  }
  return sumf;
#endif
}

static inline float fl__vec_dot_q6_K_q8_K(size_t nb, const flBlockQ6_K * __restrict w,
                                          const flBlockQ8_K * __restrict x) {
#ifdef NN_USE_AVX2_F32
  __m256 acc_f = _mm256_setzero_ps();
  const __m256i m4 = _mm256_set1_epi8(0x0f);
  const __m256i m2 = _mm256_set1_epi8(0x03);
  for (size_t i = 0; i < nb; i++) {
    const float d = flFp16ToF32(w[i].d) * x[i].d;
    const uint8_t *ql = w[i].ql;
    const uint8_t *qh = w[i].qh;
    const int8_t *sc = w[i].scales;
    const int8_t *q8 = x[i].qs;
    __m256i acc_i = _mm256_setzero_si256();
    for (int n = 0; n < FL_QK_K; n += 128) {
      __m256i ql0 = _mm256_loadu_si256((const __m256i *)(ql + 0));
      __m256i ql1 = _mm256_loadu_si256((const __m256i *)(ql + 32));
      __m256i qhv = _mm256_loadu_si256((const __m256i *)qh);

      __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(qhv, m2), 4));
      __m256i q2 = _mm256_or_si256(_mm256_and_si256(ql1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m2), 4));
      __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m2), 4));
      __m256i q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m2), 4));

      __m256i p1 = _mm256_maddubs_epi16(q1, _mm256_loadu_si256((const __m256i *)(q8 +  0)));
      __m256i p2 = _mm256_maddubs_epi16(q2, _mm256_loadu_si256((const __m256i *)(q8 + 32)));
      __m256i p3 = _mm256_maddubs_epi16(q3, _mm256_loadu_si256((const __m256i *)(q8 + 64)));
      __m256i p4 = _mm256_maddubs_epi16(q4, _mm256_loadu_si256((const __m256i *)(q8 + 96)));

      acc_i = _mm256_add_epi32(acc_i, _mm256_madd_epi16(p1, _mm256_set_m128i(_mm_set1_epi16(sc[1]), _mm_set1_epi16(sc[0]))));
      acc_i = _mm256_add_epi32(acc_i, _mm256_madd_epi16(p2, _mm256_set_m128i(_mm_set1_epi16(sc[3]), _mm_set1_epi16(sc[2]))));
      acc_i = _mm256_add_epi32(acc_i, _mm256_madd_epi16(p3, _mm256_set_m128i(_mm_set1_epi16(sc[5]), _mm_set1_epi16(sc[4]))));
      acc_i = _mm256_add_epi32(acc_i, _mm256_madd_epi16(p4, _mm256_set_m128i(_mm_set1_epi16(sc[7]), _mm_set1_epi16(sc[6]))));

      q8 += 128; ql += 64; qh += 32; sc += 8;
    }
    __m256i sc_16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)w[i].scales));
    __m256i bsum_16 = _mm256_loadu_si256((const __m256i *)x[i].bsums);
    acc_i = _mm256_sub_epi32(acc_i, _mm256_slli_epi32(_mm256_madd_epi16(sc_16, bsum_16), 5));
    acc_f = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(acc_i), acc_f);
  }
  return nn__hsum256_ps(acc_f);
#else
  float sumf = 0.0f;
  for (size_t i = 0; i < nb; i++) {
    const float d = flFp16ToF32(w[i].d) * x[i].d;
    const uint8_t *ql = w[i].ql;
    const uint8_t *qh = w[i].qh;
    const int8_t *sc = w[i].scales;
    const int8_t *q8 = x[i].qs;
    int32_t sumi = 0;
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
      q8 += 128; ql += 64; qh += 32; sc += 8;
    }
    sumf += d * (float)sumi;
  }
  return sumf;
#endif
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

/* ---- Multi-Row Blocked & Multi-RHS AVX2+FMA GEMV / GEMM Kernels ---- */

static inline void fl__vec_dot_q8_0_q8_0_4rows(
    size_t nb, const uint8_t *wbase, size_t rb,
    const flBlockQ8_0 * __restrict x, const float * __restrict xd, float out[4]) {
#ifdef NN_USE_AVX2_F32
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  __m256 acc2 = _mm256_setzero_ps();
  __m256 acc3 = _mm256_setzero_ps();
  const __m256i ones = _mm256_set1_epi16(1);
  const flBlockQ8_0 *w0 = (const flBlockQ8_0 *)(wbase + 0 * rb);
  const flBlockQ8_0 *w1 = (const flBlockQ8_0 *)(wbase + 1 * rb);
  const flBlockQ8_0 *w2 = (const flBlockQ8_0 *)(wbase + 2 * rb);
  const flBlockQ8_0 *w3 = (const flBlockQ8_0 *)(wbase + 3 * rb);
  for (size_t i = 0; i < nb; i++) {
    __m256i vx = _mm256_loadu_si256((const __m256i *)x[i].qs);
    float xi_d = xd ? xd[i] : flFp16ToF32(x[i].d);

    __m256i vw0 = _mm256_loadu_si256((const __m256i *)w0[i].qs);
    __m256i vw1 = _mm256_loadu_si256((const __m256i *)w1[i].qs);
    __m256i vw2 = _mm256_loadu_si256((const __m256i *)w2[i].qs);
    __m256i vw3 = _mm256_loadu_si256((const __m256i *)w3[i].qs);

    __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw0, vw0), _mm256_sign_epi8(vx, vw0)), ones);
    __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw1, vw1), _mm256_sign_epi8(vx, vw1)), ones);
    __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw2, vw2), _mm256_sign_epi8(vx, vw2)), ones);
    __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw3, vw3), _mm256_sign_epi8(vx, vw3)), ones);

    acc0 = _mm256_fmadd_ps(_mm256_set1_ps(flFp16ToF32(w0[i].d) * xi_d), _mm256_cvtepi32_ps(p0), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_set1_ps(flFp16ToF32(w1[i].d) * xi_d), _mm256_cvtepi32_ps(p1), acc1);
    acc2 = _mm256_fmadd_ps(_mm256_set1_ps(flFp16ToF32(w2[i].d) * xi_d), _mm256_cvtepi32_ps(p2), acc2);
    acc3 = _mm256_fmadd_ps(_mm256_set1_ps(flFp16ToF32(w3[i].d) * xi_d), _mm256_cvtepi32_ps(p3), acc3);
  }
  out[0] = nn__hsum256_ps(acc0);
  out[1] = nn__hsum256_ps(acc1);
  out[2] = nn__hsum256_ps(acc2);
  out[3] = nn__hsum256_ps(acc3);
#else
  (void)xd;
  for (int r = 0; r < 4; r++) {
    out[r] = fl__vec_dot_q8_0_q8_0(nb, (const flBlockQ8_0 *)(wbase + r * rb), x);
  }
#endif
}

static inline void fl__q8_0_precompute_d_x8s(const flBlockQ8_0 *x, size_t nb,
                                              float *xd, float *x8s) {
#ifdef NN_USE_AVX2_F32
  const __m256i ones8  = _mm256_set1_epi8(1);
  const __m256i ones16 = _mm256_set1_epi16(1);
  for (size_t i = 0; i < nb; i++) {
    xd[i] = flFp16ToF32(x[i].d);
    if (x8s) {
      __m256i vx = _mm256_loadu_si256((const __m256i *)x[i].qs);
      __m256i s16 = _mm256_maddubs_epi16(ones8, vx);
      __m256i s32 = _mm256_madd_epi16(s16, ones16);
      __m128i lo = _mm256_castsi256_si128(s32);
      __m128i hi = _mm256_extracti128_si256(s32, 1);
      __m128i s = _mm_add_epi32(lo, hi);
      s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
      s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
      x8s[i] = 8.0f * (float)_mm_cvtsi128_si32(s);
    }
  }
#else
  for (size_t i = 0; i < nb; i++) {
    xd[i] = flFp16ToF32(x[i].d);
    if (x8s) {
      int32_t s = 0;
      for (int j = 0; j < 32; j++) s += (int32_t)x[i].qs[j];
      x8s[i] = 8.0f * (float)s;
    }
  }
#endif
}

static inline void fl__vec_dot_q4_0_q8_0_4rows(
    size_t nb, const uint8_t *wbase, size_t rb,
    const flBlockQ8_0 * __restrict x, const float * __restrict xd,
    const float * __restrict x8s, float out[4]) {
#ifdef NN_USE_AVX2_F32
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  __m256 acc2 = _mm256_setzero_ps();
  __m256 acc3 = _mm256_setzero_ps();
  const __m256i lowMask = _mm256_set1_epi8(0x0f);
  const __m256i ones = _mm256_set1_epi16(1);
  const flBlockQ4_0 *w0 = (const flBlockQ4_0 *)(wbase + 0 * rb);
  const flBlockQ4_0 *w1 = (const flBlockQ4_0 *)(wbase + 1 * rb);
  const flBlockQ4_0 *w2 = (const flBlockQ4_0 *)(wbase + 2 * rb);
  const flBlockQ4_0 *w3 = (const flBlockQ4_0 *)(wbase + 3 * rb);
  if (x8s) {
    float sub0 = 0.0f, sub1 = 0.0f, sub2 = 0.0f, sub3 = 0.0f;
    for (size_t i = 0; i < nb; i++) {
      __m256i vx = _mm256_loadu_si256((const __m256i *)x[i].qs);
      float xi_d = xd ? xd[i] : flFp16ToF32(x[i].d);
      float xi_8s = x8s[i];
      __m128i r0 = _mm_loadu_si128((const __m128i *)w0[i].qs);
      __m128i r1 = _mm_loadu_si128((const __m128i *)w1[i].qs);
      __m128i r2 = _mm_loadu_si128((const __m128i *)w2[i].qs);
      __m128i r3 = _mm_loadu_si128((const __m128i *)w3[i].qs);
      __m256i vw0 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r0, 4), r0), lowMask);
      __m256i vw1 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r1, 4), r1), lowMask);
      __m256i vw2 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r2, 4), r2), lowMask);
      __m256i vw3 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r3, 4), r3), lowMask);
      __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(vw0, vx), ones);
      __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(vw1, vx), ones);
      __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(vw2, vx), ones);
      __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(vw3, vx), ones);
      float d0 = flFp16ToF32(w0[i].d) * xi_d;
      float d1 = flFp16ToF32(w1[i].d) * xi_d;
      float d2 = flFp16ToF32(w2[i].d) * xi_d;
      float d3 = flFp16ToF32(w3[i].d) * xi_d;
      acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(p0), acc0);
      acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(p1), acc1);
      acc2 = _mm256_fmadd_ps(_mm256_set1_ps(d2), _mm256_cvtepi32_ps(p2), acc2);
      acc3 = _mm256_fmadd_ps(_mm256_set1_ps(d3), _mm256_cvtepi32_ps(p3), acc3);
      sub0 += d0 * xi_8s; sub1 += d1 * xi_8s;
      sub2 += d2 * xi_8s; sub3 += d3 * xi_8s;
    }
    out[0] = nn__hsum256_ps(acc0) - sub0;
    out[1] = nn__hsum256_ps(acc1) - sub1;
    out[2] = nn__hsum256_ps(acc2) - sub2;
    out[3] = nn__hsum256_ps(acc3) - sub3;
    return;
  }
  const __m256i off = _mm256_set1_epi8(8);
  for (size_t i = 0; i < nb; i++) {
    __m256i vx = _mm256_loadu_si256((const __m256i *)x[i].qs);
    float xi_d = xd ? xd[i] : flFp16ToF32(x[i].d);

    __m128i r0 = _mm_loadu_si128((const __m128i *)w0[i].qs);
    __m128i r1 = _mm_loadu_si128((const __m128i *)w1[i].qs);
    __m128i r2 = _mm_loadu_si128((const __m128i *)w2[i].qs);
    __m128i r3 = _mm_loadu_si128((const __m128i *)w3[i].qs);
    __m256i vw0 = _mm256_sub_epi8(_mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r0, 4), r0), lowMask), off);
    __m256i vw1 = _mm256_sub_epi8(_mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r1, 4), r1), lowMask), off);
    __m256i vw2 = _mm256_sub_epi8(_mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r2, 4), r2), lowMask), off);
    __m256i vw3 = _mm256_sub_epi8(_mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r3, 4), r3), lowMask), off);

    __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw0, vw0), _mm256_sign_epi8(vx, vw0)), ones);
    __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw1, vw1), _mm256_sign_epi8(vx, vw1)), ones);
    __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw2, vw2), _mm256_sign_epi8(vx, vw2)), ones);
    __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw3, vw3), _mm256_sign_epi8(vx, vw3)), ones);

    acc0 = _mm256_fmadd_ps(_mm256_set1_ps(flFp16ToF32(w0[i].d) * xi_d), _mm256_cvtepi32_ps(p0), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_set1_ps(flFp16ToF32(w1[i].d) * xi_d), _mm256_cvtepi32_ps(p1), acc1);
    acc2 = _mm256_fmadd_ps(_mm256_set1_ps(flFp16ToF32(w2[i].d) * xi_d), _mm256_cvtepi32_ps(p2), acc2);
    acc3 = _mm256_fmadd_ps(_mm256_set1_ps(flFp16ToF32(w3[i].d) * xi_d), _mm256_cvtepi32_ps(p3), acc3);
  }
  out[0] = nn__hsum256_ps(acc0);
  out[1] = nn__hsum256_ps(acc1);
  out[2] = nn__hsum256_ps(acc2);
  out[3] = nn__hsum256_ps(acc3);
#else
  (void)xd; (void)x8s;
  for (int r = 0; r < 4; r++) {
    out[r] = fl__vec_dot_q4_0_q8_0(nb, (const flBlockQ4_0 *)(wbase + r * rb), x);
  }
#endif
}

/* Multi-RHS Q8_0 x Q8_0 dot: 1 weight row x BT tokens (weight read ONCE!) */
static inline void fl__vec_dot_q8_0_q8_0_bt(
    size_t nb, const flBlockQ8_0 * __restrict w,
    const flBlockQ8_0 *const *x, uint32_t x_stride_blk, uint32_t bt, float *out) {
  (void)x_stride_blk;
#ifdef NN_USE_AVX2_F32
  const __m256i ones = _mm256_set1_epi16(1);
  if (bt == 4) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    const flBlockQ8_0 *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3];
    for (size_t i = 0; i < nb; i++) {
      __m256i vw = _mm256_loadu_si256((const __m256i *)w[i].qs);
      __m256i aw = _mm256_sign_epi8(vw, vw);
      float wd = flFp16ToF32(w[i].d);
      __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)x0[i].qs), vw)), ones);
      __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)x1[i].qs), vw)), ones);
      __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)x2[i].qs), vw)), ones);
      __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)x3[i].qs), vw)), ones);
      a0 = _mm256_fmadd_ps(_mm256_set1_ps(wd * flFp16ToF32(x0[i].d)), _mm256_cvtepi32_ps(p0), a0);
      a1 = _mm256_fmadd_ps(_mm256_set1_ps(wd * flFp16ToF32(x1[i].d)), _mm256_cvtepi32_ps(p1), a1);
      a2 = _mm256_fmadd_ps(_mm256_set1_ps(wd * flFp16ToF32(x2[i].d)), _mm256_cvtepi32_ps(p2), a2);
      a3 = _mm256_fmadd_ps(_mm256_set1_ps(wd * flFp16ToF32(x3[i].d)), _mm256_cvtepi32_ps(p3), a3);
    }
    out[0] = nn__hsum256_ps(a0); out[1] = nn__hsum256_ps(a1);
    out[2] = nn__hsum256_ps(a2); out[3] = nn__hsum256_ps(a3);
    return;
  }
  if (bt == 2) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    const flBlockQ8_0 *x0 = x[0], *x1 = x[1];
    for (size_t i = 0; i < nb; i++) {
      __m256i vw = _mm256_loadu_si256((const __m256i *)w[i].qs);
      __m256i aw = _mm256_sign_epi8(vw, vw);
      float wd = flFp16ToF32(w[i].d);
      __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)x0[i].qs), vw)), ones);
      __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)x1[i].qs), vw)), ones);
      a0 = _mm256_fmadd_ps(_mm256_set1_ps(wd * flFp16ToF32(x0[i].d)), _mm256_cvtepi32_ps(p0), a0);
      a1 = _mm256_fmadd_ps(_mm256_set1_ps(wd * flFp16ToF32(x1[i].d)), _mm256_cvtepi32_ps(p1), a1);
    }
    out[0] = nn__hsum256_ps(a0); out[1] = nn__hsum256_ps(a1);
    return;
  }
#endif
  for (uint32_t t = 0; t < bt; t++) out[t] = fl__vec_dot_q8_0_q8_0(nb, w, x[t]);
}

/* Multi-RHS Q4_0 x Q8_0 dot (unsigned maddubs + inline x8s): 1 weight row x BT tokens */
static inline void fl__vec_dot_q4_0_q8_0_bt(
    size_t nb, const flBlockQ4_0 * __restrict w,
    const flBlockQ8_0 *const *x, uint32_t bt, float *out) {
#ifdef NN_USE_AVX2_F32
  const __m256i lowMask = _mm256_set1_epi8(0x0f);
  const __m256i ones8 = _mm256_set1_epi8(1);
  const __m256i ones = _mm256_set1_epi16(1);
  if (bt == 4) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const flBlockQ8_0 *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3];
    for (size_t i = 0; i < nb; i++) {
      __m128i raw = _mm_loadu_si128((const __m128i *)w[i].qs);
      __m256i vw = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), lowMask);
      float wd = flFp16ToF32(w[i].d);
      __m256i vx0 = _mm256_loadu_si256((const __m256i *)x0[i].qs);
      __m256i vx1 = _mm256_loadu_si256((const __m256i *)x1[i].qs);
      __m256i vx2 = _mm256_loadu_si256((const __m256i *)x2[i].qs);
      __m256i vx3 = _mm256_loadu_si256((const __m256i *)x3[i].qs);
      float d0 = wd * flFp16ToF32(x0[i].d), d1 = wd * flFp16ToF32(x1[i].d);
      float d2 = wd * flFp16ToF32(x2[i].d), d3 = wd * flFp16ToF32(x3[i].d);
      a0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(vw, vx0), ones)), a0);
      a1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(vw, vx1), ones)), a1);
      a2 = _mm256_fmadd_ps(_mm256_set1_ps(d2), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(vw, vx2), ones)), a2);
      a3 = _mm256_fmadd_ps(_mm256_set1_ps(d3), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(vw, vx3), ones)), a3);
      s0 += d0 * (float)nn__hsum256_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, vx0), ones)));
      s1 += d1 * (float)nn__hsum256_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, vx1), ones)));
      s2 += d2 * (float)nn__hsum256_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, vx2), ones)));
      s3 += d3 * (float)nn__hsum256_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, vx3), ones)));
    }
    out[0] = nn__hsum256_ps(a0) - 8.0f * s0; out[1] = nn__hsum256_ps(a1) - 8.0f * s1;
    out[2] = nn__hsum256_ps(a2) - 8.0f * s2; out[3] = nn__hsum256_ps(a3) - 8.0f * s3;
    return;
  }
  if (bt == 2) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    float s0 = 0.0f, s1 = 0.0f;
    const flBlockQ8_0 *x0 = x[0], *x1 = x[1];
    for (size_t i = 0; i < nb; i++) {
      __m128i raw = _mm_loadu_si128((const __m128i *)w[i].qs);
      __m256i vw = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), lowMask);
      float wd = flFp16ToF32(w[i].d);
      __m256i vx0 = _mm256_loadu_si256((const __m256i *)x0[i].qs);
      __m256i vx1 = _mm256_loadu_si256((const __m256i *)x1[i].qs);
      float d0 = wd * flFp16ToF32(x0[i].d), d1 = wd * flFp16ToF32(x1[i].d);
      a0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(vw, vx0), ones)), a0);
      a1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(vw, vx1), ones)), a1);
      s0 += d0 * (float)nn__hsum256_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, vx0), ones)));
      s1 += d1 * (float)nn__hsum256_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, vx1), ones)));
    }
    out[0] = nn__hsum256_ps(a0) - 8.0f * s0; out[1] = nn__hsum256_ps(a1) - 8.0f * s1;
    return;
  }
#endif
  for (uint32_t t = 0; t < bt; t++) out[t] = fl__vec_dot_q4_0_q8_0(nb, w, x[t]);
}

/* 4-row blocked & Multi-RHS F16 x F32 dot products */
static inline void fl__vec_dot_f16_f32_4rows(
    size_t k, const uint8_t *wbase, size_t rb, const float * __restrict x, float out[4]) {
#if defined(NN_USE_AVX2_F32) && defined(__F16C__)
  const uint16_t *w0 = (const uint16_t *)(wbase + 0 * rb);
  const uint16_t *w1 = (const uint16_t *)(wbase + 1 * rb);
  const uint16_t *w2 = (const uint16_t *)(wbase + 2 * rb);
  const uint16_t *w3 = (const uint16_t *)(wbase + 3 * rb);
  __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
  __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
  size_t i = 0;
  for (; i + 8 <= k; i += 8) {
    __m256 vx = _mm256_loadu_ps(x + i);
    a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w0 + i))), vx, a0);
    a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w1 + i))), vx, a1);
    a2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w2 + i))), vx, a2);
    a3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w3 + i))), vx, a3);
  }
  out[0] = nn__hsum256_ps(a0); out[1] = nn__hsum256_ps(a1);
  out[2] = nn__hsum256_ps(a2); out[3] = nn__hsum256_ps(a3);
  for (; i < k; i++) {
    float xv = x[i];
    out[0] += flFp16ToF32(w0[i]) * xv; out[1] += flFp16ToF32(w1[i]) * xv;
    out[2] += flFp16ToF32(w2[i]) * xv; out[3] += flFp16ToF32(w3[i]) * xv;
  }
#else
  for (int r = 0; r < 4; r++) out[r] = fl__vec_dot_f16_f32(k, (const uint16_t *)(wbase + r * rb), x);
#endif
}

static inline void fl__vec_dot_f16_f32_bt(
    size_t k, const uint16_t * __restrict w, const float *const *x, uint32_t bt, float *out) {
#if defined(NN_USE_AVX2_F32) && defined(__F16C__)
  if (bt == 4) {
    const float *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3];
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= k; i += 8) {
      __m256 vw = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i)));
      a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x0 + i), a0);
      a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x1 + i), a1);
      a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x2 + i), a2);
      a3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x3 + i), a3);
    }
    out[0] = nn__hsum256_ps(a0); out[1] = nn__hsum256_ps(a1);
    out[2] = nn__hsum256_ps(a2); out[3] = nn__hsum256_ps(a3);
    for (; i < k; i++) {
      float wv = flFp16ToF32(w[i]);
      out[0] += wv * x0[i]; out[1] += wv * x1[i];
      out[2] += wv * x2[i]; out[3] += wv * x3[i];
    }
    return;
  }
  if (bt == 2) {
    const float *x0 = x[0], *x1 = x[1];
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= k; i += 8) {
      __m256 vw = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i)));
      a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x0 + i), a0);
      a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x1 + i), a1);
    }
    out[0] = nn__hsum256_ps(a0); out[1] = nn__hsum256_ps(a1);
    for (; i < k; i++) {
      float wv = flFp16ToF32(w[i]);
      out[0] += wv * x0[i]; out[1] += wv * x1[i];
    }
    return;
  }
#endif
  for (uint32_t t = 0; t < bt; t++) out[t] = fl__vec_dot_f16_f32(k, w, x[t]);
}

/* 2-row blocked AVX2 K-quant GEMV kernels (shares x loads across 2 rows) */
static inline void fl__vec_dot_q3_K_q8_K_2rows(
    size_t nb, const uint8_t *wbase, size_t rb, const flBlockQ8_K * __restrict x, float out[2]) {
#ifdef NN_USE_AVX2_F32
  const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
  const __m256i mask2 = _mm256_set1_epi8(3), four = _mm256_set1_epi8(4);
  const __m256i zero = _mm256_setzero_si256(), sc_off = _mm256_set1_epi16(32);
  const flBlockQ3_K *w0 = (const flBlockQ3_K *)(wbase);
  const flBlockQ3_K *w1 = (const flBlockQ3_K *)(wbase + rb);
  __m256 af0 = _mm256_setzero_ps(), af1 = _mm256_setzero_ps();
  for (size_t i = 0; i < nb; i++) {
    const float xd = x[i].d;
    const float d0 = flFp16ToF32(w0[i].d) * xd, d1 = flFp16ToF32(w1[i].d) * xd;
    uint32_t aux0[4], aux1[4];
    memcpy(aux0, w0[i].scales, 12); memcpy(aux1, w1[i].scales, 12);
    uint32_t t0 = aux0[2], t1 = aux1[2];
    aux0[2] = ((aux0[0] >> 4) & kmask2) | (((t0 >> 4) & kmask1) << 4);
    aux0[3] = ((aux0[1] >> 4) & kmask2) | (((t0 >> 6) & kmask1) << 4);
    aux0[0] = (aux0[0] & kmask2) | (((t0 >> 0) & kmask1) << 4);
    aux0[1] = (aux0[1] & kmask2) | (((t0 >> 2) & kmask1) << 4);
    aux1[2] = ((aux1[0] >> 4) & kmask2) | (((t1 >> 4) & kmask1) << 4);
    aux1[3] = ((aux1[1] >> 4) & kmask2) | (((t1 >> 6) & kmask1) << 4);
    aux1[0] = (aux1[0] & kmask2) | (((t1 >> 0) & kmask1) << 4);
    aux1[1] = (aux1[1] & kmask2) | (((t1 >> 2) & kmask1) << 4);
    const uint8_t *sc0 = (const uint8_t *)aux0, *sc1 = (const uint8_t *)aux1;
    const uint8_t *q0 = w0[i].qs, *q1 = w1[i].qs;
    const uint8_t *hm0 = w0[i].hmask, *hm1 = w1[i].hmask;
    const int8_t *q8 = x[i].qs;
    __m256i ai0 = _mm256_setzero_si256(), ai1 = _mm256_setzero_si256();
    uint8_t m = 1; int is = 0;
    for (int n = 0; n < FL_QK_K; n += 128) {
      __m256i qb0 = _mm256_loadu_si256((const __m256i *)q0);
      __m256i qb1 = _mm256_loadu_si256((const __m256i *)q1);
      __m256i hb0 = _mm256_loadu_si256((const __m256i *)hm0);
      __m256i hb1 = _mm256_loadu_si256((const __m256i *)hm1);
      for (int j = 0; j < 4; j++) {
        __m256i vm = _mm256_set1_epi8((char)m);
        __m256i xq = _mm256_loadu_si256((const __m256i *)q8);
        __m256i u0 = _mm256_or_si256(_mm256_and_si256(qb0, mask2), _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hb0, vm), zero), four));
        __m256i u1 = _mm256_or_si256(_mm256_and_si256(qb1, mask2), _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hb1, vm), zero), four));
        __m256i vs0 = _mm256_set_m128i(_mm_set1_epi16((int16_t)(sc0[is + 1] - 32)), _mm_set1_epi16((int16_t)(sc0[is] - 32)));
        __m256i vs1 = _mm256_set_m128i(_mm_set1_epi16((int16_t)(sc1[is + 1] - 32)), _mm_set1_epi16((int16_t)(sc1[is] - 32)));
        ai0 = _mm256_add_epi32(ai0, _mm256_madd_epi16(_mm256_maddubs_epi16(u0, xq), vs0));
        ai1 = _mm256_add_epi32(ai1, _mm256_madd_epi16(_mm256_maddubs_epi16(u1, xq), vs1));
        is += 2; qb0 = _mm256_srli_epi16(qb0, 2); qb1 = _mm256_srli_epi16(qb1, 2); m <<= 1; q8 += 32;
      }
      q0 += 32; q1 += 32;
    }
    __m256i bs = _mm256_loadu_si256((const __m256i *)x[i].bsums);
    __m256i s16_0 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)aux0)), sc_off);
    __m256i s16_1 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)aux1)), sc_off);
    ai0 = _mm256_sub_epi32(ai0, _mm256_slli_epi32(_mm256_madd_epi16(s16_0, bs), 2));
    ai1 = _mm256_sub_epi32(ai1, _mm256_slli_epi32(_mm256_madd_epi16(s16_1, bs), 2));
    af0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(ai0), af0);
    af1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(ai1), af1);
  }
  out[0] = nn__hsum256_ps(af0); out[1] = nn__hsum256_ps(af1);
#else
  out[0] = fl__vec_dot_q3_K_q8_K(nb, (const flBlockQ3_K *)wbase, x);
  out[1] = fl__vec_dot_q3_K_q8_K(nb, (const flBlockQ3_K *)(wbase + rb), x);
#endif
}

static inline void fl__vec_dot_q4_K_q8_K_2rows(
    size_t nb, const uint8_t *wbase, size_t rb, const flBlockQ8_K * __restrict x, float out[2]) {
#ifdef NN_USE_AVX2_F32
  const __m256i mask4 = _mm256_set1_epi8(0x0f);
  const flBlockQ4_K *w0 = (const flBlockQ4_K *)(wbase);
  const flBlockQ4_K *w1 = (const flBlockQ4_K *)(wbase + rb);
  __m256 af0 = _mm256_setzero_ps(), af1 = _mm256_setzero_ps();
  float sm0 = 0.0f, sm1 = 0.0f;
  for (size_t i = 0; i < nb; i++) {
    const float xd = x[i].d;
    const float d0 = flFp16ToF32(w0[i].d) * xd, dm0 = flFp16ToF32(w0[i].dmin) * xd;
    const float d1 = flFp16ToF32(w1[i].d) * xd, dm1 = flFp16ToF32(w1[i].dmin) * xd;
    uint8_t sc0[8], m0[8], sc1[8], m1[8];
    fl__unpack_k4_scales_mins(w0[i].scales, sc0, m0);
    fl__unpack_k4_scales_mins(w1[i].scales, sc1, m1);
    int32_t s0 = 0, s1 = 0;
    for (int j = 0; j < 8; j++) {
      int32_t bs = x[i].bsums[j * 2] + x[i].bsums[j * 2 + 1];
      s0 += (int32_t)m0[j] * bs; s1 += (int32_t)m1[j] * bs;
    }
    sm0 += dm0 * (float)s0; sm1 += dm1 * (float)s1;
    const uint8_t *q4_0 = w0[i].qs, *q4_1 = w1[i].qs;
    const int8_t *q8 = x[i].qs;
    __m256i ai0 = _mm256_setzero_si256(), ai1 = _mm256_setzero_si256();
    for (int j = 0; j < 4; j++) {
      __m256i rq0 = _mm256_loadu_si256((const __m256i *)q4_0);
      __m256i rq1 = _mm256_loadu_si256((const __m256i *)q4_1);
      __m256i x0 = _mm256_loadu_si256((const __m256i *)(q8 + 0));
      __m256i x1 = _mm256_loadu_si256((const __m256i *)(q8 + 32));
      ai0 = _mm256_add_epi32(ai0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(rq0, mask4), x0), _mm256_set1_epi16((int16_t)sc0[j * 2])));
      ai0 = _mm256_add_epi32(ai0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(rq0, 4), mask4), x1), _mm256_set1_epi16((int16_t)sc0[j * 2 + 1])));
      ai1 = _mm256_add_epi32(ai1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(rq1, mask4), x0), _mm256_set1_epi16((int16_t)sc1[j * 2])));
      ai1 = _mm256_add_epi32(ai1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(rq1, 4), mask4), x1), _mm256_set1_epi16((int16_t)sc1[j * 2 + 1])));
      q4_0 += 32; q4_1 += 32; q8 += 64;
    }
    af0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(ai0), af0);
    af1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(ai1), af1);
  }
  out[0] = nn__hsum256_ps(af0) - sm0; out[1] = nn__hsum256_ps(af1) - sm1;
#else
  out[0] = fl__vec_dot_q4_K_q8_K(nb, (const flBlockQ4_K *)wbase, x);
  out[1] = fl__vec_dot_q4_K_q8_K(nb, (const flBlockQ4_K *)(wbase + rb), x);
#endif
}

static inline void fl__vec_dot_q5_K_q8_K_2rows(
    size_t nb, const uint8_t *wbase, size_t rb, const flBlockQ8_K * __restrict x, float out[2]) {
#ifdef NN_USE_AVX2_F32
  const __m256i mask4 = _mm256_set1_epi8(0x0f), b1 = _mm256_set1_epi8(0x01), b2 = _mm256_set1_epi8(0x02);
  const flBlockQ5_K *w0 = (const flBlockQ5_K *)(wbase);
  const flBlockQ5_K *w1 = (const flBlockQ5_K *)(wbase + rb);
  __m256 af0 = _mm256_setzero_ps(), af1 = _mm256_setzero_ps();
  float sm0 = 0.0f, sm1 = 0.0f;
  for (size_t i = 0; i < nb; i++) {
    const float xd = x[i].d;
    const float d0 = flFp16ToF32(w0[i].d) * xd, dm0 = flFp16ToF32(w0[i].dmin) * xd;
    const float d1 = flFp16ToF32(w1[i].d) * xd, dm1 = flFp16ToF32(w1[i].dmin) * xd;
    uint8_t sc0[8], m0[8], sc1[8], m1[8];
    fl__unpack_k4_scales_mins(w0[i].scales, sc0, m0);
    fl__unpack_k4_scales_mins(w1[i].scales, sc1, m1);
    int32_t s0 = 0, s1 = 0;
    for (int j = 0; j < 8; j++) {
      int32_t bs = x[i].bsums[j * 2] + x[i].bsums[j * 2 + 1];
      s0 += (int32_t)m0[j] * bs; s1 += (int32_t)m1[j] * bs;
    }
    sm0 += dm0 * (float)s0; sm1 += dm1 * (float)s1;
    const uint8_t *ql0 = w0[i].qs, *ql1 = w1[i].qs;
    const int8_t *q8 = x[i].qs;
    __m256i qh0 = _mm256_loadu_si256((const __m256i *)w0[i].qh);
    __m256i qh1 = _mm256_loadu_si256((const __m256i *)w1[i].qh);
    __m256i ai0 = _mm256_setzero_si256(), ai1 = _mm256_setzero_si256();
    for (int j = 0; j < 4; j++) {
      __m256i x0 = _mm256_loadu_si256((const __m256i *)(q8 + 0));
      __m256i x1 = _mm256_loadu_si256((const __m256i *)(q8 + 32));
      __m256i r0 = _mm256_loadu_si256((const __m256i *)ql0);
      __m256i r1 = _mm256_loadu_si256((const __m256i *)ql1);
      __m256i w00 = _mm256_or_si256(_mm256_and_si256(r0, mask4), _mm256_slli_epi16(_mm256_and_si256(qh0, b1), 4));
      __m256i w01 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(r0, 4), mask4), _mm256_slli_epi16(_mm256_and_si256(qh0, b2), 3));
      __m256i w10 = _mm256_or_si256(_mm256_and_si256(r1, mask4), _mm256_slli_epi16(_mm256_and_si256(qh1, b1), 4));
      __m256i w11 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(r1, 4), mask4), _mm256_slli_epi16(_mm256_and_si256(qh1, b2), 3));
      ai0 = _mm256_add_epi32(ai0, _mm256_madd_epi16(_mm256_maddubs_epi16(w00, x0), _mm256_set1_epi16((int16_t)sc0[j * 2])));
      ai0 = _mm256_add_epi32(ai0, _mm256_madd_epi16(_mm256_maddubs_epi16(w01, x1), _mm256_set1_epi16((int16_t)sc0[j * 2 + 1])));
      ai1 = _mm256_add_epi32(ai1, _mm256_madd_epi16(_mm256_maddubs_epi16(w10, x0), _mm256_set1_epi16((int16_t)sc1[j * 2])));
      ai1 = _mm256_add_epi32(ai1, _mm256_madd_epi16(_mm256_maddubs_epi16(w11, x1), _mm256_set1_epi16((int16_t)sc1[j * 2 + 1])));
      qh0 = _mm256_srli_epi16(qh0, 2); qh1 = _mm256_srli_epi16(qh1, 2);
      ql0 += 32; ql1 += 32; q8 += 64;
    }
    af0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(ai0), af0);
    af1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(ai1), af1);
  }
  out[0] = nn__hsum256_ps(af0) - sm0; out[1] = nn__hsum256_ps(af1) - sm1;
#else
  out[0] = fl__vec_dot_q5_K_q8_K(nb, (const flBlockQ5_K *)wbase, x);
  out[1] = fl__vec_dot_q5_K_q8_K(nb, (const flBlockQ5_K *)(wbase + rb), x);
#endif
}

static inline void fl__vec_dot_q6_K_q8_K_2rows(
    size_t nb, const uint8_t *wbase, size_t rb, const flBlockQ8_K * __restrict x, float out[2]) {
#ifdef NN_USE_AVX2_F32
  const __m256i m4 = _mm256_set1_epi8(0x0f), m2 = _mm256_set1_epi8(0x03);
  const flBlockQ6_K *w0 = (const flBlockQ6_K *)(wbase);
  const flBlockQ6_K *w1 = (const flBlockQ6_K *)(wbase + rb);
  __m256 af0 = _mm256_setzero_ps(), af1 = _mm256_setzero_ps();
  for (size_t i = 0; i < nb; i++) {
    const float xd = x[i].d;
    const float d0 = flFp16ToF32(w0[i].d) * xd, d1 = flFp16ToF32(w1[i].d) * xd;
    const uint8_t *ql0 = w0[i].ql, *qh0 = w0[i].qh; const int8_t *sc0 = w0[i].scales;
    const uint8_t *ql1 = w1[i].ql, *qh1 = w1[i].qh; const int8_t *sc1 = w1[i].scales;
    const int8_t *q8 = x[i].qs;
    __m256i ai0 = _mm256_setzero_si256(), ai1 = _mm256_setzero_si256();
    for (int n = 0; n < FL_QK_K; n += 128) {
      __m256i x0 = _mm256_loadu_si256((const __m256i *)(q8 +  0));
      __m256i x1 = _mm256_loadu_si256((const __m256i *)(q8 + 32));
      __m256i x2 = _mm256_loadu_si256((const __m256i *)(q8 + 64));
      __m256i x3 = _mm256_loadu_si256((const __m256i *)(q8 + 96));
      __m256i a = _mm256_loadu_si256((const __m256i *)(ql0 + 0));
      __m256i b = _mm256_loadu_si256((const __m256i *)(ql0 + 32));
      __m256i h = _mm256_loadu_si256((const __m256i *)qh0);
      ai0 = _mm256_add_epi32(ai0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(a, m4), _mm256_slli_epi16(_mm256_and_si256(h, m2), 4)), x0), _mm256_set_m128i(_mm_set1_epi16(sc0[1]), _mm_set1_epi16(sc0[0]))));
      ai0 = _mm256_add_epi32(ai0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(b, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 2), m2), 4)), x1), _mm256_set_m128i(_mm_set1_epi16(sc0[3]), _mm_set1_epi16(sc0[2]))));
      ai0 = _mm256_add_epi32(ai0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 4), m2), 4)), x2), _mm256_set_m128i(_mm_set1_epi16(sc0[5]), _mm_set1_epi16(sc0[4]))));
      ai0 = _mm256_add_epi32(ai0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 6), m2), 4)), x3), _mm256_set_m128i(_mm_set1_epi16(sc0[7]), _mm_set1_epi16(sc0[6]))));
      a = _mm256_loadu_si256((const __m256i *)(ql1 + 0));
      b = _mm256_loadu_si256((const __m256i *)(ql1 + 32));
      h = _mm256_loadu_si256((const __m256i *)qh1);
      ai1 = _mm256_add_epi32(ai1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(a, m4), _mm256_slli_epi16(_mm256_and_si256(h, m2), 4)), x0), _mm256_set_m128i(_mm_set1_epi16(sc1[1]), _mm_set1_epi16(sc1[0]))));
      ai1 = _mm256_add_epi32(ai1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(b, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 2), m2), 4)), x1), _mm256_set_m128i(_mm_set1_epi16(sc1[3]), _mm_set1_epi16(sc1[2]))));
      ai1 = _mm256_add_epi32(ai1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 4), m2), 4)), x2), _mm256_set_m128i(_mm_set1_epi16(sc1[5]), _mm_set1_epi16(sc1[4]))));
      ai1 = _mm256_add_epi32(ai1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 6), m2), 4)), x3), _mm256_set_m128i(_mm_set1_epi16(sc1[7]), _mm_set1_epi16(sc1[6]))));
      q8 += 128; ql0 += 64; qh0 += 32; sc0 += 8; ql1 += 64; qh1 += 32; sc1 += 8;
    }
    __m256i bs = _mm256_loadu_si256((const __m256i *)x[i].bsums);
    ai0 = _mm256_sub_epi32(ai0, _mm256_slli_epi32(_mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)w0[i].scales)), bs), 5));
    ai1 = _mm256_sub_epi32(ai1, _mm256_slli_epi32(_mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)w1[i].scales)), bs), 5));
    af0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(ai0), af0);
    af1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(ai1), af1);
  }
  out[0] = nn__hsum256_ps(af0); out[1] = nn__hsum256_ps(af1);
#else
  out[0] = fl__vec_dot_q6_K_q8_K(nb, (const flBlockQ6_K *)wbase, x);
  out[1] = fl__vec_dot_q6_K_q8_K(nb, (const flBlockQ6_K *)(wbase + rb), x);
#endif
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

static inline bool fl__is_kquant(flType t);
static inline void fl__vec_dot_q3_K_q8_K_bt(size_t nb, const flBlockQ3_K * __restrict w, const flBlockQ8_K *const *x, uint32_t bt, float *out);
static inline void fl__vec_dot_q4_K_q8_K_bt(size_t nb, const flBlockQ4_K * __restrict w, const flBlockQ8_K *const *x, uint32_t bt, float *out);
static inline void fl__vec_dot_q5_K_q8_K_bt(size_t nb, const flBlockQ5_K * __restrict w, const flBlockQ8_K *const *x, uint32_t bt, float *out);
static inline void fl__vec_dot_q6_K_q8_K_bt(size_t nb, const flBlockQ6_K * __restrict w, const flBlockQ8_K *const *x, uint32_t bt, float *out);

static void fl__matvec_worker(int tid, int nt, void *vctx) {
  fl__MatVecCtx *c = (fl__MatVecCtx *)vctx;
  size_t r0 = (c->rows * (size_t)tid) / (size_t)nt;
  size_t r1 = (c->rows * (size_t)(tid + 1)) / (size_t)nt;
  size_t cols = c->cols;
  size_t rb = c->row_bytes;
  const uint8_t *wb = c->wbase;
  flType wt = c->wtype;
  if (c->x_q8 && c->x_qtype == FL_TYPE_Q8_0 && (wt == FL_TYPE_Q8_0 || wt == FL_TYPE_Q4_0)) {
    size_t nb = cols / 32;
    const flBlockQ8_0 *xq = (const flBlockQ8_0 *)c->x_q8;
    float xd_buf[512], x8s_buf[512];
    float *xd = NULL, *x8s = NULL;
    if (nb <= 512) {
      fl__q8_0_precompute_d_x8s(xq, nb, xd_buf, wt == FL_TYPE_Q4_0 ? x8s_buf : NULL);
      xd = xd_buf;
      if (wt == FL_TYPE_Q4_0) x8s = x8s_buf;
    }
    size_t r = r0;
    if (wt == FL_TYPE_Q8_0) {
      for (; r + 4 <= r1; r += 4) fl__vec_dot_q8_0_q8_0_4rows(nb, wb + r * rb, rb, xq, xd, c->y + r);
      for (; r < r1; r++) c->y[r] = fl__vec_dot_q8_0_q8_0(nb, (const flBlockQ8_0 *)(wb + r * rb), xq);
    } else {
      for (; r + 4 <= r1; r += 4) fl__vec_dot_q4_0_q8_0_4rows(nb, wb + r * rb, rb, xq, xd, x8s, c->y + r);
      for (; r < r1; r++) c->y[r] = fl__vec_dot_q4_0_q8_0(nb, (const flBlockQ4_0 *)(wb + r * rb), xq);
    }
    return;
  }
  if (c->x_q8 && c->x_qtype == FL_TYPE_Q8_K && fl__is_kquant(wt)) {
    size_t nb = cols / FL_QK_K;
    const flBlockQ8_K *xq = (const flBlockQ8_K *)c->x_q8;
    size_t r = r0;
    switch (wt) {
      case FL_TYPE_Q3_K:
        for (; r + 2 <= r1; r += 2) fl__vec_dot_q3_K_q8_K_2rows(nb, wb + r * rb, rb, xq, c->y + r);
        if (r < r1) c->y[r] = fl__vec_dot_q3_K_q8_K(nb, (const flBlockQ3_K *)(wb + r * rb), xq);
        return;
      case FL_TYPE_Q4_K:
        for (; r + 2 <= r1; r += 2) fl__vec_dot_q4_K_q8_K_2rows(nb, wb + r * rb, rb, xq, c->y + r);
        if (r < r1) c->y[r] = fl__vec_dot_q4_K_q8_K(nb, (const flBlockQ4_K *)(wb + r * rb), xq);
        return;
      case FL_TYPE_Q5_K:
        for (; r + 2 <= r1; r += 2) fl__vec_dot_q5_K_q8_K_2rows(nb, wb + r * rb, rb, xq, c->y + r);
        if (r < r1) c->y[r] = fl__vec_dot_q5_K_q8_K(nb, (const flBlockQ5_K *)(wb + r * rb), xq);
        return;
      case FL_TYPE_Q6_K:
        for (; r + 2 <= r1; r += 2) fl__vec_dot_q6_K_q8_K_2rows(nb, wb + r * rb, rb, xq, c->y + r);
        if (r < r1) c->y[r] = fl__vec_dot_q6_K_q8_K(nb, (const flBlockQ6_K *)(wb + r * rb), xq);
        return;
      default: break;
    }
  }
  if (wt == FL_TYPE_F16 && c->x_f32) {
    size_t r = r0;
    for (; r + 4 <= r1; r += 4) fl__vec_dot_f16_f32_4rows(cols, wb + r * rb, rb, c->x_f32, c->y + r);
    for (; r < r1; r++) c->y[r] = fl__vec_dot_f16_f32(cols, (const uint16_t *)(wb + r * rb), c->x_f32);
    return;
  }
  for (size_t r = r0; r < r1; r++) {
    c->y[r] = fl__dot_row(wb + r * rb, wt, cols, c->x_f32, c->x_q8, c->x_qtype);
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

/* Multi-RHS MatMul: X_f32 is [B, K], X_q8 is [B, nb], Y is [B, M] */
typedef struct {
  const uint8_t *wbase;
  size_t row_bytes;
  size_t rows;
  size_t cols;
  flType wtype;
  const float *x_f32;
  const void  *x_q8;
  flType       x_qtype;
  uint32_t     B;
  float       *y;
} fl__MatMulCtx;

static void fl__matmul_worker(int tid, int nt, void *vctx) {
  fl__MatMulCtx *c = (fl__MatMulCtx *)vctx;
  size_t r0 = (c->rows * (size_t)tid) / (size_t)nt;
  size_t r1 = (c->rows * (size_t)(tid + 1)) / (size_t)nt;
  size_t cols = c->cols;
  size_t rows = c->rows;
  size_t rb = c->row_bytes;
  const uint8_t *wb = c->wbase;
  flType wt = c->wtype;
  uint32_t B = c->B;

  if (c->x_q8 && c->x_qtype == FL_TYPE_Q8_0 && wt == FL_TYPE_Q8_0) {
    size_t nb = cols / 32;
    const flBlockQ8_0 *xq = (const flBlockQ8_0 *)c->x_q8;
    for (size_t r = r0; r < r1; r++) {
      const flBlockQ8_0 *wr = (const flBlockQ8_0 *)(wb + r * rb);
      uint32_t b = 0;
      for (; b + 4 <= B; b += 4) {
        const flBlockQ8_0 *xp[4] = { xq + (b + 0) * nb, xq + (b + 1) * nb, xq + (b + 2) * nb, xq + (b + 3) * nb };
        float o[4];
        fl__vec_dot_q8_0_q8_0_bt(nb, wr, xp, (uint32_t)nb, 4, o);
        c->y[(size_t)(b + 0) * rows + r] = o[0];
        c->y[(size_t)(b + 1) * rows + r] = o[1];
        c->y[(size_t)(b + 2) * rows + r] = o[2];
        c->y[(size_t)(b + 3) * rows + r] = o[3];
      }
      for (; b + 2 <= B; b += 2) {
        const flBlockQ8_0 *xp[2] = { xq + (b + 0) * nb, xq + (b + 1) * nb };
        float o[2];
        fl__vec_dot_q8_0_q8_0_bt(nb, wr, xp, (uint32_t)nb, 2, o);
        c->y[(size_t)(b + 0) * rows + r] = o[0];
        c->y[(size_t)(b + 1) * rows + r] = o[1];
      }
      if (b < B) {
        c->y[(size_t)b * rows + r] = fl__vec_dot_q8_0_q8_0(nb, wr, xq + b * nb);
      }
    }
    return;
  }
  if (c->x_q8 && c->x_qtype == FL_TYPE_Q8_0 && wt == FL_TYPE_Q4_0) {
    size_t nb = cols / 32;
    const flBlockQ8_0 *xq = (const flBlockQ8_0 *)c->x_q8;
    for (size_t r = r0; r < r1; r++) {
      const flBlockQ4_0 *wr = (const flBlockQ4_0 *)(wb + r * rb);
      uint32_t b = 0;
      for (; b + 4 <= B; b += 4) {
        const flBlockQ8_0 *xp[4] = { xq + (b + 0) * nb, xq + (b + 1) * nb, xq + (b + 2) * nb, xq + (b + 3) * nb };
        float o[4];
        fl__vec_dot_q4_0_q8_0_bt(nb, wr, xp, 4, o);
        c->y[(size_t)(b + 0) * rows + r] = o[0]; c->y[(size_t)(b + 1) * rows + r] = o[1];
        c->y[(size_t)(b + 2) * rows + r] = o[2]; c->y[(size_t)(b + 3) * rows + r] = o[3];
      }
      for (; b + 2 <= B; b += 2) {
        const flBlockQ8_0 *xp[2] = { xq + (b + 0) * nb, xq + (b + 1) * nb };
        float o[2];
        fl__vec_dot_q4_0_q8_0_bt(nb, wr, xp, 2, o);
        c->y[(size_t)(b + 0) * rows + r] = o[0]; c->y[(size_t)(b + 1) * rows + r] = o[1];
      }
      if (b < B) {
        c->y[(size_t)b * rows + r] = fl__vec_dot_q4_0_q8_0(nb, wr, xq + b * nb);
      }
    }
    return;
  }
  if (c->x_q8 && c->x_qtype == FL_TYPE_Q8_K && fl__is_kquant(wt)) {
    size_t nb = cols / FL_QK_K;
    const flBlockQ8_K *xq = (const flBlockQ8_K *)c->x_q8;
    for (size_t r = r0; r < r1; r++) {
      const void *wr = wb + r * rb;
      uint32_t b = 0;
      for (; b + 4 <= B; b += 4) {
        const flBlockQ8_K *xp[4] = { xq + (b + 0) * nb, xq + (b + 1) * nb, xq + (b + 2) * nb, xq + (b + 3) * nb };
        float o[4];
        if (wt == FL_TYPE_Q3_K) fl__vec_dot_q3_K_q8_K_bt(nb, (const flBlockQ3_K *)wr, xp, 4, o);
        else if (wt == FL_TYPE_Q4_K) fl__vec_dot_q4_K_q8_K_bt(nb, (const flBlockQ4_K *)wr, xp, 4, o);
        else if (wt == FL_TYPE_Q5_K) fl__vec_dot_q5_K_q8_K_bt(nb, (const flBlockQ5_K *)wr, xp, 4, o);
        else if (wt == FL_TYPE_Q6_K) fl__vec_dot_q6_K_q8_K_bt(nb, (const flBlockQ6_K *)wr, xp, 4, o);
        else { for (uint32_t t = 0; t < 4; t++) o[t] = fl__dot_row(wr, wt, cols, NULL, xp[t], FL_TYPE_Q8_K); }
        c->y[(size_t)(b + 0) * rows + r] = o[0]; c->y[(size_t)(b + 1) * rows + r] = o[1];
        c->y[(size_t)(b + 2) * rows + r] = o[2]; c->y[(size_t)(b + 3) * rows + r] = o[3];
      }
      for (; b + 2 <= B; b += 2) {
        const flBlockQ8_K *xp[2] = { xq + (b + 0) * nb, xq + (b + 1) * nb };
        float o[2];
        if (wt == FL_TYPE_Q3_K) fl__vec_dot_q3_K_q8_K_bt(nb, (const flBlockQ3_K *)wr, xp, 2, o);
        else if (wt == FL_TYPE_Q4_K) fl__vec_dot_q4_K_q8_K_bt(nb, (const flBlockQ4_K *)wr, xp, 2, o);
        else if (wt == FL_TYPE_Q5_K) fl__vec_dot_q5_K_q8_K_bt(nb, (const flBlockQ5_K *)wr, xp, 2, o);
        else if (wt == FL_TYPE_Q6_K) fl__vec_dot_q6_K_q8_K_bt(nb, (const flBlockQ6_K *)wr, xp, 2, o);
        else { for (uint32_t t = 0; t < 2; t++) o[t] = fl__dot_row(wr, wt, cols, NULL, xp[t], FL_TYPE_Q8_K); }
        c->y[(size_t)(b + 0) * rows + r] = o[0]; c->y[(size_t)(b + 1) * rows + r] = o[1];
      }
      if (b < B) {
        c->y[(size_t)b * rows + r] = fl__dot_row(wr, wt, cols, NULL, xq + b * nb, FL_TYPE_Q8_K);
      }
    }
    return;
  }
  if (wt == FL_TYPE_F16 && c->x_f32) {
    for (size_t r = r0; r < r1; r++) {
      const uint16_t *wr = (const uint16_t *)(wb + r * rb);
      uint32_t b = 0;
      for (; b + 4 <= B; b += 4) {
        const float *xp[4] = { c->x_f32 + (size_t)(b + 0) * cols, c->x_f32 + (size_t)(b + 1) * cols,
                               c->x_f32 + (size_t)(b + 2) * cols, c->x_f32 + (size_t)(b + 3) * cols };
        float o[4];
        fl__vec_dot_f16_f32_bt(cols, wr, xp, 4, o);
        c->y[(size_t)(b + 0) * rows + r] = o[0]; c->y[(size_t)(b + 1) * rows + r] = o[1];
        c->y[(size_t)(b + 2) * rows + r] = o[2]; c->y[(size_t)(b + 3) * rows + r] = o[3];
      }
      for (; b + 2 <= B; b += 2) {
        const float *xp[2] = { c->x_f32 + (size_t)(b + 0) * cols, c->x_f32 + (size_t)(b + 1) * cols };
        float o[2];
        fl__vec_dot_f16_f32_bt(cols, wr, xp, 2, o);
        c->y[(size_t)(b + 0) * rows + r] = o[0]; c->y[(size_t)(b + 1) * rows + r] = o[1];
      }
      if (b < B) {
        c->y[(size_t)b * rows + r] = fl__vec_dot_f16_f32(cols, wr, c->x_f32 + (size_t)b * cols);
      }
    }
    return;
  }
  size_t xq_bytes = (c->x_qtype == FL_TYPE_Q8_K) ? (cols / FL_QK_K) * sizeof(flBlockQ8_K)
                  : (c->x_qtype == FL_TYPE_Q8_0) ? (cols / 32) * sizeof(flBlockQ8_0) : 0;
  for (size_t r = r0; r < r1; r++) {
    const void *wrow = wb + r * rb;
    for (uint32_t b = 0; b < B; b++) {
      const float *xf = c->x_f32 ? c->x_f32 + (size_t)b * cols : NULL;
      const void  *xq = c->x_q8  ? (const uint8_t *)c->x_q8 + (size_t)b * xq_bytes : NULL;
      c->y[(size_t)b * rows + r] = fl__dot_row(wrow, wt, cols, xf, xq, c->x_qtype);
    }
  }
}

static inline void flMatMul(const flTensor *W, const float *X_f32, const void *X_q8,
                            flType x_qtype, uint32_t B, float *Y) {
  if (B == 1) {
    flMatVec(W, X_f32, X_q8, x_qtype, Y);
    return;
  }
  assert(W && W->data);
  size_t rows = (size_t)W->ne[1];
  size_t cols = (size_t)W->ne[0];
  fl__MatMulCtx ctx = {
    .wbase = (const uint8_t *)W->data,
    .row_bytes = W->row_bytes,
    .rows = rows,
    .cols = cols,
    .wtype = W->type,
    .x_f32 = X_f32,
    .x_q8 = X_q8,
    .x_qtype = x_qtype,
    .B = B,
    .y = Y
  };
  if (rows * cols >= 32768u && nnGetNumThreads() > 1) {
    nnPoolRun(fl__matmul_worker, &ctx);
  } else {
    fl__matmul_worker(0, 1, &ctx);
  }
}

static inline bool fl__is_kquant(flType t) {
  return t >= FL_TYPE_Q2_K && t <= FL_TYPE_Q6_K;
}

static inline void fl__vec_dot_f32_bt(size_t k, const float * __restrict w,
                                      const float *const *x, uint32_t bt, float *out) {
  for (uint32_t t = 0; t < bt; t++) out[t] = nnDot(w, x[t], k);
}

static inline void fl__vec_dot_q3_K_q8_K_bt(
    size_t nb, const flBlockQ3_K * __restrict w,
    const flBlockQ8_K *const *x, uint32_t bt, float *out) {
#ifdef NN_USE_AVX2_F32
  const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
  const __m256i mask2 = _mm256_set1_epi8(3), four = _mm256_set1_epi8(4);
  const __m256i zero = _mm256_setzero_si256(), sc_off = _mm256_set1_epi16(32);
  if (bt == 4) {
    __m256 af0 = _mm256_setzero_ps(), af1 = _mm256_setzero_ps();
    __m256 af2 = _mm256_setzero_ps(), af3 = _mm256_setzero_ps();
    const flBlockQ8_K *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3];
    for (size_t i = 0; i < nb; i++) {
      const float wd = flFp16ToF32(w[i].d);
      uint32_t aux[4];
      memcpy(aux, w[i].scales, 12);
      uint32_t tmp = aux[2];
      aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
      aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
      aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
      aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
      const uint8_t *sc = (const uint8_t *)aux;
      const uint8_t *q = w[i].qs, *hm = w[i].hmask;
      const int8_t *q80 = x0[i].qs, *q81 = x1[i].qs, *q82 = x2[i].qs, *q83 = x3[i].qs;
      __m256i ai0 = _mm256_setzero_si256(), ai1 = _mm256_setzero_si256();
      __m256i ai2 = _mm256_setzero_si256(), ai3 = _mm256_setzero_si256();
      uint8_t m = 1; int is = 0;
      for (int n = 0; n < FL_QK_K; n += 128) {
        __m256i qb = _mm256_loadu_si256((const __m256i *)q);
        __m256i hb = _mm256_loadu_si256((const __m256i *)hm);
        for (int j = 0; j < 4; j++) {
          __m256i u_w = _mm256_or_si256(_mm256_and_si256(qb, mask2), _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hb, _mm256_set1_epi8((char)m)), zero), four));
          __m256i vsc = _mm256_set_m128i(_mm_set1_epi16((int16_t)(sc[is + 1] - 32)), _mm_set1_epi16((int16_t)(sc[is] - 32)));
          ai0 = _mm256_add_epi32(ai0, _mm256_madd_epi16(_mm256_maddubs_epi16(u_w, _mm256_loadu_si256((const __m256i *)q80)), vsc));
          ai1 = _mm256_add_epi32(ai1, _mm256_madd_epi16(_mm256_maddubs_epi16(u_w, _mm256_loadu_si256((const __m256i *)q81)), vsc));
          ai2 = _mm256_add_epi32(ai2, _mm256_madd_epi16(_mm256_maddubs_epi16(u_w, _mm256_loadu_si256((const __m256i *)q82)), vsc));
          ai3 = _mm256_add_epi32(ai3, _mm256_madd_epi16(_mm256_maddubs_epi16(u_w, _mm256_loadu_si256((const __m256i *)q83)), vsc));
          is += 2; qb = _mm256_srli_epi16(qb, 2); m <<= 1;
          q80 += 32; q81 += 32; q82 += 32; q83 += 32;
        }
        q += 32;
      }
      __m256i sc_16 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)aux)), sc_off);
      ai0 = _mm256_sub_epi32(ai0, _mm256_slli_epi32(_mm256_madd_epi16(sc_16, _mm256_loadu_si256((const __m256i *)x0[i].bsums)), 2));
      ai1 = _mm256_sub_epi32(ai1, _mm256_slli_epi32(_mm256_madd_epi16(sc_16, _mm256_loadu_si256((const __m256i *)x1[i].bsums)), 2));
      ai2 = _mm256_sub_epi32(ai2, _mm256_slli_epi32(_mm256_madd_epi16(sc_16, _mm256_loadu_si256((const __m256i *)x2[i].bsums)), 2));
      ai3 = _mm256_sub_epi32(ai3, _mm256_slli_epi32(_mm256_madd_epi16(sc_16, _mm256_loadu_si256((const __m256i *)x3[i].bsums)), 2));
      af0 = _mm256_fmadd_ps(_mm256_set1_ps(wd * x0[i].d), _mm256_cvtepi32_ps(ai0), af0);
      af1 = _mm256_fmadd_ps(_mm256_set1_ps(wd * x1[i].d), _mm256_cvtepi32_ps(ai1), af1);
      af2 = _mm256_fmadd_ps(_mm256_set1_ps(wd * x2[i].d), _mm256_cvtepi32_ps(ai2), af2);
      af3 = _mm256_fmadd_ps(_mm256_set1_ps(wd * x3[i].d), _mm256_cvtepi32_ps(ai3), af3);
    }
    out[0] = nn__hsum256_ps(af0); out[1] = nn__hsum256_ps(af1);
    out[2] = nn__hsum256_ps(af2); out[3] = nn__hsum256_ps(af3);
    return;
  }
  if (bt == 2) {
    __m256 af0 = _mm256_setzero_ps(), af1 = _mm256_setzero_ps();
    const flBlockQ8_K *x0 = x[0], *x1 = x[1];
    for (size_t i = 0; i < nb; i++) {
      const float wd = flFp16ToF32(w[i].d);
      uint32_t aux[4];
      memcpy(aux, w[i].scales, 12);
      uint32_t tmp = aux[2];
      aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
      aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
      aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
      aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
      const uint8_t *sc = (const uint8_t *)aux;
      const uint8_t *q = w[i].qs, *hm = w[i].hmask;
      const int8_t *q80 = x0[i].qs, *q81 = x1[i].qs;
      __m256i ai0 = _mm256_setzero_si256(), ai1 = _mm256_setzero_si256();
      uint8_t m = 1; int is = 0;
      for (int n = 0; n < FL_QK_K; n += 128) {
        __m256i qb = _mm256_loadu_si256((const __m256i *)q);
        __m256i hb = _mm256_loadu_si256((const __m256i *)hm);
        for (int j = 0; j < 4; j++) {
          __m256i u_w = _mm256_or_si256(_mm256_and_si256(qb, mask2), _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hb, _mm256_set1_epi8((char)m)), zero), four));
          __m256i vsc = _mm256_set_m128i(_mm_set1_epi16((int16_t)(sc[is + 1] - 32)), _mm_set1_epi16((int16_t)(sc[is] - 32)));
          ai0 = _mm256_add_epi32(ai0, _mm256_madd_epi16(_mm256_maddubs_epi16(u_w, _mm256_loadu_si256((const __m256i *)q80)), vsc));
          ai1 = _mm256_add_epi32(ai1, _mm256_madd_epi16(_mm256_maddubs_epi16(u_w, _mm256_loadu_si256((const __m256i *)q81)), vsc));
          is += 2; qb = _mm256_srli_epi16(qb, 2); m <<= 1; q80 += 32; q81 += 32;
        }
        q += 32;
      }
      __m256i sc_16 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)aux)), sc_off);
      ai0 = _mm256_sub_epi32(ai0, _mm256_slli_epi32(_mm256_madd_epi16(sc_16, _mm256_loadu_si256((const __m256i *)x0[i].bsums)), 2));
      ai1 = _mm256_sub_epi32(ai1, _mm256_slli_epi32(_mm256_madd_epi16(sc_16, _mm256_loadu_si256((const __m256i *)x1[i].bsums)), 2));
      af0 = _mm256_fmadd_ps(_mm256_set1_ps(wd * x0[i].d), _mm256_cvtepi32_ps(ai0), af0);
      af1 = _mm256_fmadd_ps(_mm256_set1_ps(wd * x1[i].d), _mm256_cvtepi32_ps(ai1), af1);
    }
    out[0] = nn__hsum256_ps(af0); out[1] = nn__hsum256_ps(af1);
    return;
  }
#endif
  for (uint32_t t = 0; t < bt; t++) out[t] = fl__vec_dot_q3_K_q8_K(nb, w, x[t]);
}

static inline void fl__vec_dot_q4_K_q8_K_bt(
    size_t nb, const flBlockQ4_K * __restrict w,
    const flBlockQ8_K *const *x, uint32_t bt, float *out) {
#ifdef NN_USE_AVX2_F32
  const __m256i mask4 = _mm256_set1_epi8(0x0f);
  if (bt == 4) {
    __m256 af0 = _mm256_setzero_ps(), af1 = _mm256_setzero_ps();
    __m256 af2 = _mm256_setzero_ps(), af3 = _mm256_setzero_ps();
    float sm0 = 0.0f, sm1 = 0.0f, sm2 = 0.0f, sm3 = 0.0f;
    const flBlockQ8_K *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3];
    for (size_t i = 0; i < nb; i++) {
      const float wd = flFp16ToF32(w[i].d), wdm = flFp16ToF32(w[i].dmin);
      uint8_t sc[8], m[8];
      fl__unpack_k4_scales_mins(w[i].scales, sc, m);
      int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      for (int j = 0; j < 8; j++) {
        int32_t mv = m[j];
        s0 += mv * (x0[i].bsums[j * 2] + x0[i].bsums[j * 2 + 1]);
        s1 += mv * (x1[i].bsums[j * 2] + x1[i].bsums[j * 2 + 1]);
        s2 += mv * (x2[i].bsums[j * 2] + x2[i].bsums[j * 2 + 1]);
        s3 += mv * (x3[i].bsums[j * 2] + x3[i].bsums[j * 2 + 1]);
      }
      sm0 += wdm * x0[i].d * (float)s0; sm1 += wdm * x1[i].d * (float)s1;
      sm2 += wdm * x2[i].d * (float)s2; sm3 += wdm * x3[i].d * (float)s3;
      const uint8_t *q4 = w[i].qs;
      const int8_t *q80 = x0[i].qs, *q81 = x1[i].qs, *q82 = x2[i].qs, *q83 = x3[i].qs;
      __m256i ai0 = _mm256_setzero_si256(), ai1 = _mm256_setzero_si256();
      __m256i ai2 = _mm256_setzero_si256(), ai3 = _mm256_setzero_si256();
      for (int j = 0; j < 4; j++) {
        __m256i rq = _mm256_loadu_si256((const __m256i *)q4);
        __m256i wlo = _mm256_and_si256(rq, mask4);
        __m256i whi = _mm256_and_si256(_mm256_srli_epi16(rq, 4), mask4);
        __m256i vs0 = _mm256_set1_epi16((int16_t)sc[j * 2]);
        __m256i vs1 = _mm256_set1_epi16((int16_t)sc[j * 2 + 1]);
        ai0 = _mm256_add_epi32(ai0, _mm256_madd_epi16(_mm256_maddubs_epi16(wlo, _mm256_loadu_si256((const __m256i *)(q80 + 0))), vs0));
        ai0 = _mm256_add_epi32(ai0, _mm256_madd_epi16(_mm256_maddubs_epi16(whi, _mm256_loadu_si256((const __m256i *)(q80 + 32))), vs1));
        ai1 = _mm256_add_epi32(ai1, _mm256_madd_epi16(_mm256_maddubs_epi16(wlo, _mm256_loadu_si256((const __m256i *)(q81 + 0))), vs0));
        ai1 = _mm256_add_epi32(ai1, _mm256_madd_epi16(_mm256_maddubs_epi16(whi, _mm256_loadu_si256((const __m256i *)(q81 + 32))), vs1));
        ai2 = _mm256_add_epi32(ai2, _mm256_madd_epi16(_mm256_maddubs_epi16(wlo, _mm256_loadu_si256((const __m256i *)(q82 + 0))), vs0));
        ai2 = _mm256_add_epi32(ai2, _mm256_madd_epi16(_mm256_maddubs_epi16(whi, _mm256_loadu_si256((const __m256i *)(q82 + 32))), vs1));
        ai3 = _mm256_add_epi32(ai3, _mm256_madd_epi16(_mm256_maddubs_epi16(wlo, _mm256_loadu_si256((const __m256i *)(q83 + 0))), vs0));
        ai3 = _mm256_add_epi32(ai3, _mm256_madd_epi16(_mm256_maddubs_epi16(whi, _mm256_loadu_si256((const __m256i *)(q83 + 32))), vs1));
        q4 += 32; q80 += 64; q81 += 64; q82 += 64; q83 += 64;
      }
      af0 = _mm256_fmadd_ps(_mm256_set1_ps(wd * x0[i].d), _mm256_cvtepi32_ps(ai0), af0);
      af1 = _mm256_fmadd_ps(_mm256_set1_ps(wd * x1[i].d), _mm256_cvtepi32_ps(ai1), af1);
      af2 = _mm256_fmadd_ps(_mm256_set1_ps(wd * x2[i].d), _mm256_cvtepi32_ps(ai2), af2);
      af3 = _mm256_fmadd_ps(_mm256_set1_ps(wd * x3[i].d), _mm256_cvtepi32_ps(ai3), af3);
    }
    out[0] = nn__hsum256_ps(af0) - sm0; out[1] = nn__hsum256_ps(af1) - sm1;
    out[2] = nn__hsum256_ps(af2) - sm2; out[3] = nn__hsum256_ps(af3) - sm3;
    return;
  }
  if (bt == 2) {
    __m256 af0 = _mm256_setzero_ps(), af1 = _mm256_setzero_ps();
    float sm0 = 0.0f, sm1 = 0.0f;
    const flBlockQ8_K *x0 = x[0], *x1 = x[1];
    for (size_t i = 0; i < nb; i++) {
      const float wd = flFp16ToF32(w[i].d), wdm = flFp16ToF32(w[i].dmin);
      uint8_t sc[8], m[8];
      fl__unpack_k4_scales_mins(w[i].scales, sc, m);
      int32_t s0 = 0, s1 = 0;
      for (int j = 0; j < 8; j++) {
        int32_t mv = m[j];
        s0 += mv * (x0[i].bsums[j * 2] + x0[i].bsums[j * 2 + 1]);
        s1 += mv * (x1[i].bsums[j * 2] + x1[i].bsums[j * 2 + 1]);
      }
      sm0 += wdm * x0[i].d * (float)s0; sm1 += wdm * x1[i].d * (float)s1;
      const uint8_t *q4 = w[i].qs;
      const int8_t *q80 = x0[i].qs, *q81 = x1[i].qs;
      __m256i ai0 = _mm256_setzero_si256(), ai1 = _mm256_setzero_si256();
      for (int j = 0; j < 4; j++) {
        __m256i rq = _mm256_loadu_si256((const __m256i *)q4);
        __m256i wlo = _mm256_and_si256(rq, mask4);
        __m256i whi = _mm256_and_si256(_mm256_srli_epi16(rq, 4), mask4);
        __m256i vs0 = _mm256_set1_epi16((int16_t)sc[j * 2]);
        __m256i vs1 = _mm256_set1_epi16((int16_t)sc[j * 2 + 1]);
        ai0 = _mm256_add_epi32(ai0, _mm256_madd_epi16(_mm256_maddubs_epi16(wlo, _mm256_loadu_si256((const __m256i *)(q80 + 0))), vs0));
        ai0 = _mm256_add_epi32(ai0, _mm256_madd_epi16(_mm256_maddubs_epi16(whi, _mm256_loadu_si256((const __m256i *)(q80 + 32))), vs1));
        ai1 = _mm256_add_epi32(ai1, _mm256_madd_epi16(_mm256_maddubs_epi16(wlo, _mm256_loadu_si256((const __m256i *)(q81 + 0))), vs0));
        ai1 = _mm256_add_epi32(ai1, _mm256_madd_epi16(_mm256_maddubs_epi16(whi, _mm256_loadu_si256((const __m256i *)(q81 + 32))), vs1));
        q4 += 32; q80 += 64; q81 += 64;
      }
      af0 = _mm256_fmadd_ps(_mm256_set1_ps(wd * x0[i].d), _mm256_cvtepi32_ps(ai0), af0);
      af1 = _mm256_fmadd_ps(_mm256_set1_ps(wd * x1[i].d), _mm256_cvtepi32_ps(ai1), af1);
    }
    out[0] = nn__hsum256_ps(af0) - sm0; out[1] = nn__hsum256_ps(af1) - sm1;
    return;
  }
#endif
  for (uint32_t t = 0; t < bt; t++) out[t] = fl__vec_dot_q4_K_q8_K(nb, w, x[t]);
}

static inline void fl__vec_dot_q5_K_q8_K_bt(
    size_t nb, const flBlockQ5_K * __restrict w,
    const flBlockQ8_K *const *x, uint32_t bt, float *out) {
#ifdef NN_USE_AVX2_F32
  const __m256i mask4 = _mm256_set1_epi8(0x0f), b1 = _mm256_set1_epi8(0x01), b2 = _mm256_set1_epi8(0x02);
  if (bt == 4) {
    __m256 af0 = _mm256_setzero_ps(), af1 = _mm256_setzero_ps();
    __m256 af2 = _mm256_setzero_ps(), af3 = _mm256_setzero_ps();
    float sm0 = 0.0f, sm1 = 0.0f, sm2 = 0.0f, sm3 = 0.0f;
    const flBlockQ8_K *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3];
    for (size_t i = 0; i < nb; i++) {
      const float wd = flFp16ToF32(w[i].d), wdm = flFp16ToF32(w[i].dmin);
      uint8_t sc[8], m[8];
      fl__unpack_k4_scales_mins(w[i].scales, sc, m);
      int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      for (int j = 0; j < 8; j++) {
        int32_t mv = m[j];
        s0 += mv * (x0[i].bsums[j * 2] + x0[i].bsums[j * 2 + 1]);
        s1 += mv * (x1[i].bsums[j * 2] + x1[i].bsums[j * 2 + 1]);
        s2 += mv * (x2[i].bsums[j * 2] + x2[i].bsums[j * 2 + 1]);
        s3 += mv * (x3[i].bsums[j * 2] + x3[i].bsums[j * 2 + 1]);
      }
      sm0 += wdm * x0[i].d * (float)s0; sm1 += wdm * x1[i].d * (float)s1;
      sm2 += wdm * x2[i].d * (float)s2; sm3 += wdm * x3[i].d * (float)s3;
      const uint8_t *ql = w[i].qs;
      const int8_t *q80 = x0[i].qs, *q81 = x1[i].qs, *q82 = x2[i].qs, *q83 = x3[i].qs;
      __m256i vqh = _mm256_loadu_si256((const __m256i *)w[i].qh);
      __m256i ai0 = _mm256_setzero_si256(), ai1 = _mm256_setzero_si256();
      __m256i ai2 = _mm256_setzero_si256(), ai3 = _mm256_setzero_si256();
      for (int j = 0; j < 4; j++) {
        __m256i rq = _mm256_loadu_si256((const __m256i *)ql);
        __m256i w0 = _mm256_or_si256(_mm256_and_si256(rq, mask4), _mm256_slli_epi16(_mm256_and_si256(vqh, b1), 4));
        __m256i w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(rq, 4), mask4), _mm256_slli_epi16(_mm256_and_si256(vqh, b2), 3));
        __m256i vs0 = _mm256_set1_epi16((int16_t)sc[j * 2]);
        __m256i vs1 = _mm256_set1_epi16((int16_t)sc[j * 2 + 1]);
        ai0 = _mm256_add_epi32(ai0, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(q80 + 0))), vs0));
        ai0 = _mm256_add_epi32(ai0, _mm256_madd_epi16(_mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(q80 + 32))), vs1));
        ai1 = _mm256_add_epi32(ai1, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(q81 + 0))), vs0));
        ai1 = _mm256_add_epi32(ai1, _mm256_madd_epi16(_mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(q81 + 32))), vs1));
        ai2 = _mm256_add_epi32(ai2, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(q82 + 0))), vs0));
        ai2 = _mm256_add_epi32(ai2, _mm256_madd_epi16(_mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(q82 + 32))), vs1));
        ai3 = _mm256_add_epi32(ai3, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(q83 + 0))), vs0));
        ai3 = _mm256_add_epi32(ai3, _mm256_madd_epi16(_mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(q83 + 32))), vs1));
        vqh = _mm256_srli_epi16(vqh, 2); ql += 32; q80 += 64; q81 += 64; q82 += 64; q83 += 64;
      }
      af0 = _mm256_fmadd_ps(_mm256_set1_ps(wd * x0[i].d), _mm256_cvtepi32_ps(ai0), af0);
      af1 = _mm256_fmadd_ps(_mm256_set1_ps(wd * x1[i].d), _mm256_cvtepi32_ps(ai1), af1);
      af2 = _mm256_fmadd_ps(_mm256_set1_ps(wd * x2[i].d), _mm256_cvtepi32_ps(ai2), af2);
      af3 = _mm256_fmadd_ps(_mm256_set1_ps(wd * x3[i].d), _mm256_cvtepi32_ps(ai3), af3);
    }
    out[0] = nn__hsum256_ps(af0) - sm0; out[1] = nn__hsum256_ps(af1) - sm1;
    out[2] = nn__hsum256_ps(af2) - sm2; out[3] = nn__hsum256_ps(af3) - sm3;
    return;
  }
  if (bt == 2) {
    __m256 af0 = _mm256_setzero_ps(), af1 = _mm256_setzero_ps();
    float sm0 = 0.0f, sm1 = 0.0f;
    const flBlockQ8_K *x0 = x[0], *x1 = x[1];
    for (size_t i = 0; i < nb; i++) {
      const float wd = flFp16ToF32(w[i].d), wdm = flFp16ToF32(w[i].dmin);
      uint8_t sc[8], m[8];
      fl__unpack_k4_scales_mins(w[i].scales, sc, m);
      int32_t s0 = 0, s1 = 0;
      for (int j = 0; j < 8; j++) {
        int32_t mv = m[j];
        s0 += mv * (x0[i].bsums[j * 2] + x0[i].bsums[j * 2 + 1]);
        s1 += mv * (x1[i].bsums[j * 2] + x1[i].bsums[j * 2 + 1]);
      }
      sm0 += wdm * x0[i].d * (float)s0; sm1 += wdm * x1[i].d * (float)s1;
      const uint8_t *ql = w[i].qs;
      const int8_t *q80 = x0[i].qs, *q81 = x1[i].qs;
      __m256i vqh = _mm256_loadu_si256((const __m256i *)w[i].qh);
      __m256i ai0 = _mm256_setzero_si256(), ai1 = _mm256_setzero_si256();
      for (int j = 0; j < 4; j++) {
        __m256i rq = _mm256_loadu_si256((const __m256i *)ql);
        __m256i w0 = _mm256_or_si256(_mm256_and_si256(rq, mask4), _mm256_slli_epi16(_mm256_and_si256(vqh, b1), 4));
        __m256i w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(rq, 4), mask4), _mm256_slli_epi16(_mm256_and_si256(vqh, b2), 3));
        __m256i vs0 = _mm256_set1_epi16((int16_t)sc[j * 2]);
        __m256i vs1 = _mm256_set1_epi16((int16_t)sc[j * 2 + 1]);
        ai0 = _mm256_add_epi32(ai0, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(q80 + 0))), vs0));
        ai0 = _mm256_add_epi32(ai0, _mm256_madd_epi16(_mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(q80 + 32))), vs1));
        ai1 = _mm256_add_epi32(ai1, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(q81 + 0))), vs0));
        ai1 = _mm256_add_epi32(ai1, _mm256_madd_epi16(_mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(q81 + 32))), vs1));
        vqh = _mm256_srli_epi16(vqh, 2); ql += 32; q80 += 64; q81 += 64;
      }
      af0 = _mm256_fmadd_ps(_mm256_set1_ps(wd * x0[i].d), _mm256_cvtepi32_ps(ai0), af0);
      af1 = _mm256_fmadd_ps(_mm256_set1_ps(wd * x1[i].d), _mm256_cvtepi32_ps(ai1), af1);
    }
    out[0] = nn__hsum256_ps(af0) - sm0; out[1] = nn__hsum256_ps(af1) - sm1;
    return;
  }
#endif
  for (uint32_t t = 0; t < bt; t++) out[t] = fl__vec_dot_q5_K_q8_K(nb, w, x[t]);
}

static inline void fl__vec_dot_q6_K_q8_K_bt(
    size_t nb, const flBlockQ6_K * __restrict w,
    const flBlockQ8_K *const *x, uint32_t bt, float *out) {
#ifdef NN_USE_AVX2_F32
  const __m256i m4 = _mm256_set1_epi8(0x0f), m2 = _mm256_set1_epi8(0x03);
  if (bt == 4) {
    __m256 af0 = _mm256_setzero_ps(), af1 = _mm256_setzero_ps();
    __m256 af2 = _mm256_setzero_ps(), af3 = _mm256_setzero_ps();
    const flBlockQ8_K *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3];
    for (size_t i = 0; i < nb; i++) {
      const float wd = flFp16ToF32(w[i].d);
      const uint8_t *ql = w[i].ql, *qh = w[i].qh;
      const int8_t *sc = w[i].scales;
      const int8_t *q80 = x0[i].qs, *q81 = x1[i].qs, *q82 = x2[i].qs, *q83 = x3[i].qs;
      __m256i ai0 = _mm256_setzero_si256(), ai1 = _mm256_setzero_si256();
      __m256i ai2 = _mm256_setzero_si256(), ai3 = _mm256_setzero_si256();
      for (int n = 0; n < FL_QK_K; n += 128) {
        __m256i ql0 = _mm256_loadu_si256((const __m256i *)(ql + 0));
        __m256i ql1 = _mm256_loadu_si256((const __m256i *)(ql + 32));
        __m256i qhv = _mm256_loadu_si256((const __m256i *)qh);
        __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(qhv, m2), 4));
        __m256i q2 = _mm256_or_si256(_mm256_and_si256(ql1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m2), 4));
        __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m2), 4));
        __m256i q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m2), 4));
        __m256i vs0 = _mm256_set_m128i(_mm_set1_epi16(sc[1]), _mm_set1_epi16(sc[0]));
        __m256i vs1 = _mm256_set_m128i(_mm_set1_epi16(sc[3]), _mm_set1_epi16(sc[2]));
        __m256i vs2 = _mm256_set_m128i(_mm_set1_epi16(sc[5]), _mm_set1_epi16(sc[4]));
        __m256i vs3 = _mm256_set_m128i(_mm_set1_epi16(sc[7]), _mm_set1_epi16(sc[6]));
        ai0 = _mm256_add_epi32(ai0, _mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256((const __m256i *)(q80 +  0))), vs0));
        ai0 = _mm256_add_epi32(ai0, _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256((const __m256i *)(q80 + 32))), vs1));
        ai0 = _mm256_add_epi32(ai0, _mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_loadu_si256((const __m256i *)(q80 + 64))), vs2));
        ai0 = _mm256_add_epi32(ai0, _mm256_madd_epi16(_mm256_maddubs_epi16(q4, _mm256_loadu_si256((const __m256i *)(q80 + 96))), vs3));
        ai1 = _mm256_add_epi32(ai1, _mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256((const __m256i *)(q81 +  0))), vs0));
        ai1 = _mm256_add_epi32(ai1, _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256((const __m256i *)(q81 + 32))), vs1));
        ai1 = _mm256_add_epi32(ai1, _mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_loadu_si256((const __m256i *)(q81 + 64))), vs2));
        ai1 = _mm256_add_epi32(ai1, _mm256_madd_epi16(_mm256_maddubs_epi16(q4, _mm256_loadu_si256((const __m256i *)(q81 + 96))), vs3));
        ai2 = _mm256_add_epi32(ai2, _mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256((const __m256i *)(q82 +  0))), vs0));
        ai2 = _mm256_add_epi32(ai2, _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256((const __m256i *)(q82 + 32))), vs1));
        ai2 = _mm256_add_epi32(ai2, _mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_loadu_si256((const __m256i *)(q82 + 64))), vs2));
        ai2 = _mm256_add_epi32(ai2, _mm256_madd_epi16(_mm256_maddubs_epi16(q4, _mm256_loadu_si256((const __m256i *)(q82 + 96))), vs3));
        ai3 = _mm256_add_epi32(ai3, _mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256((const __m256i *)(q83 +  0))), vs0));
        ai3 = _mm256_add_epi32(ai3, _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256((const __m256i *)(q83 + 32))), vs1));
        ai3 = _mm256_add_epi32(ai3, _mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_loadu_si256((const __m256i *)(q83 + 64))), vs2));
        ai3 = _mm256_add_epi32(ai3, _mm256_madd_epi16(_mm256_maddubs_epi16(q4, _mm256_loadu_si256((const __m256i *)(q83 + 96))), vs3));
        q80 += 128; q81 += 128; q82 += 128; q83 += 128; ql += 64; qh += 32; sc += 8;
      }
      __m256i sc_16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)w[i].scales));
      ai0 = _mm256_sub_epi32(ai0, _mm256_slli_epi32(_mm256_madd_epi16(sc_16, _mm256_loadu_si256((const __m256i *)x0[i].bsums)), 5));
      ai1 = _mm256_sub_epi32(ai1, _mm256_slli_epi32(_mm256_madd_epi16(sc_16, _mm256_loadu_si256((const __m256i *)x1[i].bsums)), 5));
      ai2 = _mm256_sub_epi32(ai2, _mm256_slli_epi32(_mm256_madd_epi16(sc_16, _mm256_loadu_si256((const __m256i *)x2[i].bsums)), 5));
      ai3 = _mm256_sub_epi32(ai3, _mm256_slli_epi32(_mm256_madd_epi16(sc_16, _mm256_loadu_si256((const __m256i *)x3[i].bsums)), 5));
      af0 = _mm256_fmadd_ps(_mm256_set1_ps(wd * x0[i].d), _mm256_cvtepi32_ps(ai0), af0);
      af1 = _mm256_fmadd_ps(_mm256_set1_ps(wd * x1[i].d), _mm256_cvtepi32_ps(ai1), af1);
      af2 = _mm256_fmadd_ps(_mm256_set1_ps(wd * x2[i].d), _mm256_cvtepi32_ps(ai2), af2);
      af3 = _mm256_fmadd_ps(_mm256_set1_ps(wd * x3[i].d), _mm256_cvtepi32_ps(ai3), af3);
    }
    out[0] = nn__hsum256_ps(af0); out[1] = nn__hsum256_ps(af1);
    out[2] = nn__hsum256_ps(af2); out[3] = nn__hsum256_ps(af3);
    return;
  }
  if (bt == 2) {
    __m256 af0 = _mm256_setzero_ps(), af1 = _mm256_setzero_ps();
    const flBlockQ8_K *x0 = x[0], *x1 = x[1];
    for (size_t i = 0; i < nb; i++) {
      const float wd = flFp16ToF32(w[i].d);
      const uint8_t *ql = w[i].ql, *qh = w[i].qh;
      const int8_t *sc = w[i].scales;
      const int8_t *q80 = x0[i].qs, *q81 = x1[i].qs;
      __m256i ai0 = _mm256_setzero_si256(), ai1 = _mm256_setzero_si256();
      for (int n = 0; n < FL_QK_K; n += 128) {
        __m256i ql0 = _mm256_loadu_si256((const __m256i *)(ql + 0));
        __m256i ql1 = _mm256_loadu_si256((const __m256i *)(ql + 32));
        __m256i qhv = _mm256_loadu_si256((const __m256i *)qh);
        __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(qhv, m2), 4));
        __m256i q2 = _mm256_or_si256(_mm256_and_si256(ql1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m2), 4));
        __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m2), 4));
        __m256i q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m2), 4));
        __m256i vs0 = _mm256_set_m128i(_mm_set1_epi16(sc[1]), _mm_set1_epi16(sc[0]));
        __m256i vs1 = _mm256_set_m128i(_mm_set1_epi16(sc[3]), _mm_set1_epi16(sc[2]));
        __m256i vs2 = _mm256_set_m128i(_mm_set1_epi16(sc[5]), _mm_set1_epi16(sc[4]));
        __m256i vs3 = _mm256_set_m128i(_mm_set1_epi16(sc[7]), _mm_set1_epi16(sc[6]));
        ai0 = _mm256_add_epi32(ai0, _mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256((const __m256i *)(q80 +  0))), vs0));
        ai0 = _mm256_add_epi32(ai0, _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256((const __m256i *)(q80 + 32))), vs1));
        ai0 = _mm256_add_epi32(ai0, _mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_loadu_si256((const __m256i *)(q80 + 64))), vs2));
        ai0 = _mm256_add_epi32(ai0, _mm256_madd_epi16(_mm256_maddubs_epi16(q4, _mm256_loadu_si256((const __m256i *)(q80 + 96))), vs3));
        ai1 = _mm256_add_epi32(ai1, _mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256((const __m256i *)(q81 +  0))), vs0));
        ai1 = _mm256_add_epi32(ai1, _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256((const __m256i *)(q81 + 32))), vs1));
        ai1 = _mm256_add_epi32(ai1, _mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_loadu_si256((const __m256i *)(q81 + 64))), vs2));
        ai1 = _mm256_add_epi32(ai1, _mm256_madd_epi16(_mm256_maddubs_epi16(q4, _mm256_loadu_si256((const __m256i *)(q81 + 96))), vs3));
        q80 += 128; q81 += 128; ql += 64; qh += 32; sc += 8;
      }
      __m256i sc_16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)w[i].scales));
      ai0 = _mm256_sub_epi32(ai0, _mm256_slli_epi32(_mm256_madd_epi16(sc_16, _mm256_loadu_si256((const __m256i *)x0[i].bsums)), 5));
      ai1 = _mm256_sub_epi32(ai1, _mm256_slli_epi32(_mm256_madd_epi16(sc_16, _mm256_loadu_si256((const __m256i *)x1[i].bsums)), 5));
      af0 = _mm256_fmadd_ps(_mm256_set1_ps(wd * x0[i].d), _mm256_cvtepi32_ps(ai0), af0);
      af1 = _mm256_fmadd_ps(_mm256_set1_ps(wd * x1[i].d), _mm256_cvtepi32_ps(ai1), af1);
    }
    out[0] = nn__hsum256_ps(af0); out[1] = nn__hsum256_ps(af1);
    return;
  }
#endif
  for (uint32_t t = 0; t < bt; t++) out[t] = fl__vec_dot_q6_K_q8_K(nb, w, x[t]);
}

/* Fused multi-projection sharing the same input X in a SINGLE nnPoolRun barrier */
typedef struct {
  const flTensor *W;
  float *Y;
  bool use_q8;
} fl__ProjDesc;

typedef struct {
  fl__ProjDesc p[4];
  int n_proj;
  size_t total_rows;
  size_t cols;
  const float *x_f32;
  const flBlockQ8_0 *x_q8_0;
  const flBlockQ8_K *x_q8_k;
  uint32_t     B;
} fl__MultiProjCtx;

static void fl__matmul_multi_worker(int tid, int nt, void *vctx) {
  fl__MultiProjCtx *c = (fl__MultiProjCtx *)vctx;
  size_t vr0 = (c->total_rows * (size_t)tid) / (size_t)nt;
  size_t vr1 = (c->total_rows * (size_t)(tid + 1)) / (size_t)nt;
  size_t base = 0;
  size_t nb0 = c->cols / 32;
  size_t nbk = c->cols / FL_QK_K;
  for (int i = 0; i < c->n_proj; i++) {
    const flTensor *W = c->p[i].W;
    size_t M = (size_t)W->ne[1];
    size_t lo = vr0 > base ? vr0 - base : 0;
    size_t hi = vr1 > base ? vr1 - base : 0;
    if (hi > M) hi = M;
    if (lo < hi) {
      size_t rb = W->row_bytes;
      const uint8_t *wb = (const uint8_t *)W->data;
      float *Y = c->p[i].Y;
      flType wt = W->type;
      if (c->B == 1) {
        if (c->p[i].use_q8 && c->x_q8_0 && (wt == FL_TYPE_Q8_0 || wt == FL_TYPE_Q4_0)) {
          float xd_buf[512], x8s_buf[512];
          float *xd = NULL, *x8s = NULL;
          if (nb0 <= 512) {
            fl__q8_0_precompute_d_x8s(c->x_q8_0, nb0, xd_buf, wt == FL_TYPE_Q4_0 ? x8s_buf : NULL);
            xd = xd_buf;
            if (wt == FL_TYPE_Q4_0) x8s = x8s_buf;
          }
          size_t r = lo;
          if (wt == FL_TYPE_Q8_0) {
            for (; r + 4 <= hi; r += 4) fl__vec_dot_q8_0_q8_0_4rows(nb0, wb + r * rb, rb, c->x_q8_0, xd, Y + r);
            for (; r < hi; r++) Y[r] = fl__vec_dot_q8_0_q8_0(nb0, (const flBlockQ8_0 *)(wb + r * rb), c->x_q8_0);
          } else {
            for (; r + 4 <= hi; r += 4) fl__vec_dot_q4_0_q8_0_4rows(nb0, wb + r * rb, rb, c->x_q8_0, xd, x8s, Y + r);
            for (; r < hi; r++) Y[r] = fl__vec_dot_q4_0_q8_0(nb0, (const flBlockQ4_0 *)(wb + r * rb), c->x_q8_0);
          }
        } else if (c->p[i].use_q8 && c->x_q8_k && wt == FL_TYPE_Q6_K) {
          size_t r = lo;
          for (; r + 2 <= hi; r += 2) fl__vec_dot_q6_K_q8_K_2rows(nbk, wb + r * rb, rb, c->x_q8_k, Y + r);
          if (r < hi) Y[r] = fl__vec_dot_q6_K_q8_K(nbk, (const flBlockQ6_K *)(wb + r * rb), c->x_q8_k);
        } else if (c->p[i].use_q8 && c->x_q8_k && wt == FL_TYPE_Q3_K) {
          size_t r = lo;
          for (; r + 2 <= hi; r += 2) fl__vec_dot_q3_K_q8_K_2rows(nbk, wb + r * rb, rb, c->x_q8_k, Y + r);
          if (r < hi) Y[r] = fl__vec_dot_q3_K_q8_K(nbk, (const flBlockQ3_K *)(wb + r * rb), c->x_q8_k);
        } else if (c->p[i].use_q8 && c->x_q8_k && wt == FL_TYPE_Q4_K) {
          size_t r = lo;
          for (; r + 2 <= hi; r += 2) fl__vec_dot_q4_K_q8_K_2rows(nbk, wb + r * rb, rb, c->x_q8_k, Y + r);
          if (r < hi) Y[r] = fl__vec_dot_q4_K_q8_K(nbk, (const flBlockQ4_K *)(wb + r * rb), c->x_q8_k);
        } else if (c->p[i].use_q8 && c->x_q8_k && wt == FL_TYPE_Q5_K) {
          size_t r = lo;
          for (; r + 2 <= hi; r += 2) fl__vec_dot_q5_K_q8_K_2rows(nbk, wb + r * rb, rb, c->x_q8_k, Y + r);
          if (r < hi) Y[r] = fl__vec_dot_q5_K_q8_K(nbk, (const flBlockQ5_K *)(wb + r * rb), c->x_q8_k);
        } else if (wt == FL_TYPE_F16 && c->x_f32) {
          size_t r = lo;
          for (; r + 4 <= hi; r += 4) fl__vec_dot_f16_f32_4rows(c->cols, wb + r * rb, rb, c->x_f32, Y + r);
          for (; r < hi; r++) Y[r] = fl__vec_dot_f16_f32(c->cols, (const uint16_t *)(wb + r * rb), c->x_f32);
        } else {
          for (size_t r = lo; r < hi; r++) Y[r] = fl__dot_row(wb + r * rb, wt, c->cols, c->x_f32, NULL, FL_TYPE_F32);
        }
      } else {
        if (c->p[i].use_q8 && c->x_q8_0 && wt == FL_TYPE_Q8_0) {
          for (size_t r = lo; r < hi; r++) {
            const flBlockQ8_0 *wr = (const flBlockQ8_0 *)(wb + r * rb);
            uint32_t b = 0;
            for (; b + 4 <= c->B; b += 4) {
              const flBlockQ8_0 *xp[4] = { c->x_q8_0 + (b + 0) * nb0, c->x_q8_0 + (b + 1) * nb0, c->x_q8_0 + (b + 2) * nb0, c->x_q8_0 + (b + 3) * nb0 };
              float o[4];
              fl__vec_dot_q8_0_q8_0_bt(nb0, wr, xp, (uint32_t)nb0, 4, o);
              Y[(size_t)(b + 0) * M + r] = o[0]; Y[(size_t)(b + 1) * M + r] = o[1];
              Y[(size_t)(b + 2) * M + r] = o[2]; Y[(size_t)(b + 3) * M + r] = o[3];
            }
            for (; b + 2 <= c->B; b += 2) {
              const flBlockQ8_0 *xp[2] = { c->x_q8_0 + (b + 0) * nb0, c->x_q8_0 + (b + 1) * nb0 };
              float o[2];
              fl__vec_dot_q8_0_q8_0_bt(nb0, wr, xp, (uint32_t)nb0, 2, o);
              Y[(size_t)(b + 0) * M + r] = o[0]; Y[(size_t)(b + 1) * M + r] = o[1];
            }
            if (b < c->B) Y[(size_t)b * M + r] = fl__vec_dot_q8_0_q8_0(nb0, wr, c->x_q8_0 + b * nb0);
          }
        } else if (c->p[i].use_q8 && c->x_q8_k && wt == FL_TYPE_Q6_K) {
          for (size_t r = lo; r < hi; r++) {
            const flBlockQ6_K *wr = (const flBlockQ6_K *)(wb + r * rb);
            uint32_t b = 0;
            for (; b + 4 <= c->B; b += 4) {
              const flBlockQ8_K *xp[4] = { c->x_q8_k + (b + 0) * nbk, c->x_q8_k + (b + 1) * nbk, c->x_q8_k + (b + 2) * nbk, c->x_q8_k + (b + 3) * nbk };
              float o[4];
              fl__vec_dot_q6_K_q8_K_bt(nbk, wr, xp, 4, o);
              Y[(size_t)(b + 0) * M + r] = o[0]; Y[(size_t)(b + 1) * M + r] = o[1];
              Y[(size_t)(b + 2) * M + r] = o[2]; Y[(size_t)(b + 3) * M + r] = o[3];
            }
            for (; b + 2 <= c->B; b += 2) {
              const flBlockQ8_K *xp[2] = { c->x_q8_k + (b + 0) * nbk, c->x_q8_k + (b + 1) * nbk };
              float o[2];
              fl__vec_dot_q6_K_q8_K_bt(nbk, wr, xp, 2, o);
              Y[(size_t)(b + 0) * M + r] = o[0]; Y[(size_t)(b + 1) * M + r] = o[1];
            }
            if (b < c->B) Y[(size_t)b * M + r] = fl__vec_dot_q6_K_q8_K(nbk, wr, c->x_q8_k + b * nbk);
          }
        } else if (c->p[i].use_q8 && c->x_q8_k && fl__is_kquant(wt)) {
          for (size_t r = lo; r < hi; r++) {
            const void *wrow = wb + r * rb;
            uint32_t b = 0;
            for (; b + 4 <= c->B; b += 4) {
              const flBlockQ8_K *xp[4] = { c->x_q8_k + (b + 0) * nbk, c->x_q8_k + (b + 1) * nbk, c->x_q8_k + (b + 2) * nbk, c->x_q8_k + (b + 3) * nbk };
              float o[4];
              if (wt == FL_TYPE_Q3_K) fl__vec_dot_q3_K_q8_K_bt(nbk, (const flBlockQ3_K *)wrow, xp, 4, o);
              else if (wt == FL_TYPE_Q4_K) fl__vec_dot_q4_K_q8_K_bt(nbk, (const flBlockQ4_K *)wrow, xp, 4, o);
              else if (wt == FL_TYPE_Q5_K) fl__vec_dot_q5_K_q8_K_bt(nbk, (const flBlockQ5_K *)wrow, xp, 4, o);
              else { for (uint32_t t = 0; t < 4; t++) o[t] = fl__dot_row(wrow, wt, c->cols, NULL, xp[t], FL_TYPE_Q8_K); }
              Y[(size_t)(b + 0) * M + r] = o[0]; Y[(size_t)(b + 1) * M + r] = o[1];
              Y[(size_t)(b + 2) * M + r] = o[2]; Y[(size_t)(b + 3) * M + r] = o[3];
            }
            for (; b + 2 <= c->B; b += 2) {
              const flBlockQ8_K *xp[2] = { c->x_q8_k + (b + 0) * nbk, c->x_q8_k + (b + 1) * nbk };
              float o[2];
              if (wt == FL_TYPE_Q3_K) fl__vec_dot_q3_K_q8_K_bt(nbk, (const flBlockQ3_K *)wrow, xp, 2, o);
              else if (wt == FL_TYPE_Q4_K) fl__vec_dot_q4_K_q8_K_bt(nbk, (const flBlockQ4_K *)wrow, xp, 2, o);
              else if (wt == FL_TYPE_Q5_K) fl__vec_dot_q5_K_q8_K_bt(nbk, (const flBlockQ5_K *)wrow, xp, 2, o);
              else { for (uint32_t t = 0; t < 2; t++) o[t] = fl__dot_row(wrow, wt, c->cols, NULL, xp[t], FL_TYPE_Q8_K); }
              Y[(size_t)(b + 0) * M + r] = o[0]; Y[(size_t)(b + 1) * M + r] = o[1];
            }
            if (b < c->B) {
              Y[(size_t)b * M + r] = fl__dot_row(wrow, wt, c->cols, c->x_f32 + (size_t)b * c->cols,
                                                 c->x_q8_k + (size_t)b * nbk, FL_TYPE_Q8_K);
            }
          }
        } else if (wt == FL_TYPE_F16 && c->x_f32) {
          for (size_t r = lo; r < hi; r++) {
            const uint16_t *wr = (const uint16_t *)(wb + r * rb);
            uint32_t b = 0;
            for (; b + 4 <= c->B; b += 4) {
              const float *xp[4] = { c->x_f32 + (size_t)(b + 0) * c->cols, c->x_f32 + (size_t)(b + 1) * c->cols,
                                     c->x_f32 + (size_t)(b + 2) * c->cols, c->x_f32 + (size_t)(b + 3) * c->cols };
              float o[4];
              fl__vec_dot_f16_f32_bt(c->cols, wr, xp, 4, o);
              Y[(size_t)(b + 0) * M + r] = o[0]; Y[(size_t)(b + 1) * M + r] = o[1];
              Y[(size_t)(b + 2) * M + r] = o[2]; Y[(size_t)(b + 3) * M + r] = o[3];
            }
            for (; b + 2 <= c->B; b += 2) {
              const float *xp[2] = { c->x_f32 + (size_t)(b + 0) * c->cols, c->x_f32 + (size_t)(b + 1) * c->cols };
              float o[2];
              fl__vec_dot_f16_f32_bt(c->cols, wr, xp, 2, o);
              Y[(size_t)(b + 0) * M + r] = o[0]; Y[(size_t)(b + 1) * M + r] = o[1];
            }
            if (b < c->B) Y[(size_t)b * M + r] = fl__vec_dot_f16_f32(c->cols, wr, c->x_f32 + (size_t)b * c->cols);
          }
        } else {
          for (size_t r = lo; r < hi; r++) {
            const void *wrow = wb + r * rb;
            for (uint32_t b = 0; b < c->B; b++) {
              Y[(size_t)b * M + r] = fl__dot_row(wrow, wt, c->cols, c->x_f32 + (size_t)b * c->cols,
                                                 NULL, FL_TYPE_F32);
            }
          }
        }
      }
    }
    base += M;
  }
}

static inline void flMatMulMulti(const fl__ProjDesc *projs, int n_proj,
                                 const float *x_f32, const flBlockQ8_0 *x_q8_0,
                                 const flBlockQ8_K *x_q8_k, uint32_t B) {
  fl__MultiProjCtx ctx;
  memset(&ctx, 0, sizeof(ctx));
  ctx.n_proj = n_proj;
  ctx.x_f32 = x_f32;
  ctx.x_q8_0 = x_q8_0;
  ctx.x_q8_k = x_q8_k;
  ctx.B = B;
  ctx.cols = (size_t)projs[0].W->ne[0];
  for (int i = 0; i < n_proj; i++) {
    ctx.p[i] = projs[i];
    ctx.total_rows += (size_t)projs[i].W->ne[1];
  }
  if (ctx.total_rows * ctx.cols >= 65536u && nnGetNumThreads() > 1) {
    nnPoolRun(fl__matmul_multi_worker, &ctx);
  } else {
    fl__matmul_multi_worker(0, 1, &ctx);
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

static uintptr_t fl__page_size(void) {
#if defined(__linux__)
  static uintptr_t ps = 0;
  if (!ps) ps = (uintptr_t)sysconf(_SC_PAGESIZE);
  return ps ? ps : 4096u;
#else
  return 4096u;
#endif
}

static void fl__madv_tensor(const flTensor *t, int advice) {
#if defined(__linux__)
  if (!t || !t->data || t->nbytes == 0) return;
  uintptr_t page = fl__page_size();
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
  uintptr_t page = fl__page_size();
  uintptr_t start = base & ~(page - 1);
  uintptr_t end = (base + slice_bytes + page - 1) & ~(page - 1);
  if (end > start) (void)madvise((void *)start, end - start, MADV_WILLNEED);
#else
  (void)exps; (void)expert_id;
#endif
}

static bool fl__convert_f32_to_f16_tensor(flModel *m, flTensor *t) {
  if (!t || !t->data || t->type != FL_TYPE_F32) return false;
  size_t n = (size_t)t->ne[0] * (size_t)t->ne[1] * (size_t)t->ne[2] * (size_t)t->ne[3];
  if (n == 0) return false;
  uint16_t *buf = (uint16_t *)nnAllocAligned(n * sizeof(uint16_t));
  if (!buf) return false;
  const float *src = (const float *)t->data;
  size_t i = 0;
#if defined(NN_USE_AVX2_F32) && defined(__F16C__)
  for (; i + 8 <= n; i += 8) {
    __m128i h = _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    _mm_storeu_si128((__m128i *)(buf + i), h);
  }
#endif
  for (; i < n; i++) buf[i] = flF32ToFp16(src[i]);
  if (m->n_owned_bufs == m->cap_owned_bufs) {
    size_t ncap = m->cap_owned_bufs ? m->cap_owned_bufs * 2 : 64;
    void **nb = (void **)realloc(m->owned_bufs, ncap * sizeof(void *));
    if (!nb) { free(buf); return false; }
    m->owned_bufs = nb;
    m->cap_owned_bufs = ncap;
  }
  m->owned_bufs[m->n_owned_bufs++] = buf;
  t->data = buf;
  t->type = FL_TYPE_F16;
  t->row_bytes = (size_t)t->ne[0] * sizeof(uint16_t);
  t->nbytes = n * sizeof(uint16_t);
  return true;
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
  m->fast_lmhead = true;
  fl__madv_tensor(&m->per_layer_token_embd, MADV_RANDOM);
  fl__madv_tensor(&m->token_embd, MADV_RANDOM);
  for (uint32_t il = 0; il < m->hp.n_layer; il++) {
    flLayer *L = &m->layers[il];
    fl__convert_f32_to_f16_tensor(m, &L->ffn_gate_inp);
    if (m->hp.is_recurrent[il]) fl__convert_f32_to_f16_tensor(m, &L->ssm_beta_alpha);
  }
  if (m->has_mtp) fl__convert_f32_to_f16_tensor(m, &m->mtp.ffn_gate_inp);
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
      if (L->ffn_gate_inp.type == FL_TYPE_F32) fl__madv_tensor(&L->ffn_gate_inp, MADV_WILLNEED);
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
  for (size_t i = 0; i < m->n_owned_bufs; i++) free(m->owned_bufs[i]);
  free(m->owned_bufs);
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

typedef struct {
  const flTensor *w_up;
  const float *xn;
  const float *lo_f32;
  const flBlockQ8_0 *lo_q8;
  uint32_t n_embd, hc, hc_lr;
  float inv_hc;
  float *mixed_out;
} fl__HcUpMixCtx;

static void fl__hc_up_mix_worker(int tid, int nt, void *vctx) {
  fl__HcUpMixCtx *c = (fl__HcUpMixCtx *)vctx;
  uint32_t n_embd = c->n_embd;
  uint32_t hc = c->hc;
  uint32_t hc_lr = c->hc_lr;
  size_t rb = c->w_up->row_bytes;
  flType wt = c->w_up->type;
  const uint8_t *wb = (const uint8_t *)c->w_up->data;
  size_t nb0 = hc_lr / 32;
  float xd_buf[64], x8s_buf[64];
  float *xd = NULL, *x8s = NULL;
  if (c->lo_q8 && nb0 <= 64 && (wt == FL_TYPE_Q8_0 || wt == FL_TYPE_Q4_0)) {
    fl__q8_0_precompute_d_x8s(c->lo_q8, nb0, xd_buf, wt == FL_TYPE_Q4_0 ? x8s_buf : NULL);
    xd = xd_buf;
    if (wt == FL_TYPE_Q4_0) x8s = x8s_buf;
  }
  uint32_t n_vec = n_embd / 8;
  uint32_t d0 = ((n_vec * (uint32_t)tid) / (uint32_t)nt) * 8;
  uint32_t d1 = (tid + 1 == nt) ? n_embd : (((n_vec * (uint32_t)(tid + 1)) / (uint32_t)nt) * 8);
  for (uint32_t d = d0; d < d1; d++) c->mixed_out[d] = 0.0f;
  float g[8];
#ifdef NN_USE_AVX2_F32
  const __m256 vinv = _mm256_set1_ps(c->inv_hc);
#endif
  for (uint32_t s = 0; s < hc; s++) {
    const uint8_t *ws = wb + (size_t)s * n_embd * rb;
    const float *xns = c->xn + (size_t)s * n_embd;
    uint32_t d = d0;
    for (; d + 8 <= d1; d += 8) {
      if (wt == FL_TYPE_Q8_0 && c->lo_q8) {
        fl__vec_dot_q8_0_q8_0_4rows(nb0, ws + (size_t)d * rb, rb, c->lo_q8, xd, g);
        fl__vec_dot_q8_0_q8_0_4rows(nb0, ws + (size_t)(d + 4) * rb, rb, c->lo_q8, xd, g + 4);
      } else if (wt == FL_TYPE_Q4_0 && c->lo_q8) {
        fl__vec_dot_q4_0_q8_0_4rows(nb0, ws + (size_t)d * rb, rb, c->lo_q8, xd, x8s, g);
        fl__vec_dot_q4_0_q8_0_4rows(nb0, ws + (size_t)(d + 4) * rb, rb, c->lo_q8, xd, x8s, g + 4);
      } else if (wt == FL_TYPE_F16) {
        fl__vec_dot_f16_f32_4rows(hc_lr, ws + (size_t)d * rb, rb, c->lo_f32, g);
        fl__vec_dot_f16_f32_4rows(hc_lr, ws + (size_t)(d + 4) * rb, rb, c->lo_f32, g + 4);
      } else {
        for (int j = 0; j < 8; j++) {
          g[j] = fl__dot_row(ws + (size_t)(d + j) * rb, wt, hc_lr, c->lo_f32, c->lo_q8, FL_TYPE_Q8_0);
        }
      }
#ifdef NN_USE_AVX2_F32
      __m256 vx = _mm256_loadu_ps(xns + d);
      __m256 vg = nn__sigmoid256_ps(_mm256_loadu_ps(g));
      __m256 vm = _mm256_loadu_ps(c->mixed_out + d);
      _mm256_storeu_ps(c->mixed_out + d, _mm256_fmadd_ps(_mm256_mul_ps(vx, vg), vinv, vm));
#else
      for (int j = 0; j < 8; j++) c->mixed_out[d + j] += xns[d + j] * fl__sigmoidf(g[j]) * c->inv_hc;
#endif
    }
    for (; d < d1; d++) {
      float gv = fl__dot_row(ws + (size_t)d * rb, wt, hc_lr, c->lo_f32, c->lo_q8, FL_TYPE_Q8_0);
      c->mixed_out[d] += xns[d] * fl__sigmoidf(gv) * c->inv_hc;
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
  bool up_q8 = (w_up->type == FL_TYPE_Q8_0 || w_up->type == FL_TYPE_Q4_0);
  if (up_q8) flQuantizeQ8_0(lo_inj, lo_q8, hc_lr);

  /* Fused parallel w_up + sigmoid + 4-stream accumulation (no gate[] round-trip!) */
  fl__HcUpMixCtx hctx = {
    .w_up = w_up, .xn = xn, .lo_f32 = lo_inj, .lo_q8 = up_q8 ? lo_q8 : NULL,
    .n_embd = n_embd, .hc = hc, .hc_lr = hc_lr, .inv_hc = inv_hc, .mixed_out = mixed_out
  };
  if ((size_t)n_embd * hc * hc_lr >= 65536u && nnGetNumThreads() > 1) {
    nnPoolRun(fl__hc_up_mix_worker, &hctx);
  } else {
    fl__hc_up_mix_worker(0, 1, &hctx);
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

/* Parallel Q8_0 -> Q4_0 converter for fast lossless MTP draft LM head */
typedef struct {
  const flTensor *src;
  uint8_t *dst;
  size_t dst_rb;
} fl__Q8ToQ4Ctx;

static void fl__q8_to_q4_worker(int tid, int nt, void *vctx) {
  fl__Q8ToQ4Ctx *c = (fl__Q8ToQ4Ctx *)vctx;
  size_t rows = (size_t)c->src->ne[1];
  size_t cols = (size_t)c->src->ne[0];
  size_t nb = cols / 32;
  size_t r0 = (rows * (size_t)tid) / (size_t)nt;
  size_t r1 = (rows * (size_t)(tid + 1)) / (size_t)nt;
  const uint8_t *sbase = (const uint8_t *)c->src->data;
  size_t srb = c->src->row_bytes;
  for (size_t r = r0; r < r1; r++) {
    const flBlockQ8_0 *sb = (const flBlockQ8_0 *)(sbase + r * srb);
    flBlockQ4_0 *db = (flBlockQ4_0 *)(c->dst + r * c->dst_rb);
    for (size_t i = 0; i < nb; i++) {
      float sd = flFp16ToF32(sb[i].d);
      int8_t amax = 0;
      for (int j = 0; j < 32; j++) {
        int8_t a = sb[i].qs[j] < 0 ? (int8_t)(-sb[i].qs[j]) : sb[i].qs[j];
        if (a > amax) amax = a;
      }
      float d4 = (sd * (float)amax) / 7.0f;
      float id = d4 != 0.0f ? (sd / d4) : 0.0f;
      db[i].d = flF32ToFp16(d4);
      for (int j = 0; j < 16; j++) {
        int q0 = (int)lrintf((float)sb[i].qs[j] * id) + 8;
        int q1 = (int)lrintf((float)sb[i].qs[j + 16] * id) + 8;
        if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
        if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
        db[i].qs[j] = (uint8_t)(q0 | (q1 << 4));
      }
    }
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
  ctx->exp_step = 1000u;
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
    ctx->last_res_hc_t0 = (float *)nnAllocAligned(hc_dim * sizeof(float));
    ctx->logits_draft = (float *)nnAllocAligned((size_t)hp->n_vocab * sizeof(float));
  }
  if (m->output.data && m->output.type == FL_TYPE_Q8_0 && (ctx->enable_mtp || m->fast_lmhead)) {
    size_t dst_rb = flRowBytes(FL_TYPE_Q4_0, (size_t)m->output.ne[0]);
    size_t dst_bytes = dst_rb * (size_t)m->output.ne[1];
    uint8_t *dst_buf = (uint8_t *)nnAllocAligned(dst_bytes);
    fl__Q8ToQ4Ctx qctx = { .src = &m->output, .dst = dst_buf, .dst_rb = dst_rb };
    nnPoolRun(fl__q8_to_q4_worker, &qctx);
    ctx->mtp_output_q4 = m->output;
    ctx->mtp_output_q4.data = dst_buf;
    ctx->mtp_output_q4.type = FL_TYPE_Q4_0;
    ctx->mtp_output_q4.row_bytes = dst_rb;
    ctx->mtp_output_q4.nbytes = dst_bytes;
  }

  /* Pre-allocate forward scratch buffers */
  ctx->tmp_emb = (float *)nnAllocAligned(hp->n_embd * sizeof(float));
  ctx->tmp_res_hc = (float *)nnAllocAligned(hc_dim * 32u * sizeof(float));
  ctx->tmp_ple_emb = (float *)nnAllocAligned(hp->n_embd * 32u * sizeof(float));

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

  ctx->arena = nnArenaInit(48u * 1024u * 1024u);
  ctx->logits = (float *)nnAllocAligned((size_t)hp->n_vocab * sizeof(float));
  return true;
}

void flCtxReset(flContext *ctx) {
  const flHparams *hp = &ctx->model->hp;
  ctx->pos = 0;
  ctx->exp_step = 1000u;
  memset(ctx->exp_last_used, 0, sizeof(ctx->exp_last_used));
  memset(ctx->conv_head, 0, sizeof(ctx->conv_head));
  memset(ctx->conv_head_shadow, 0, sizeof(ctx->conv_head_shadow));
  ctx->ple_conv_head = 0;
  ctx->ple_conv_head_shadow = 0;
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
  free(ctx->last_res_hc); free(ctx->last_res_hc_t0);
  free((void *)ctx->mtp_output_q4.data);
  free(ctx->tmp_emb); free(ctx->tmp_res_hc); free(ctx->tmp_ple_emb);
  free(ctx->rope_cos); free(ctx->rope_sin);
  free(ctx->logits); free(ctx->logits_draft);
  nnArenaFree(&ctx->arena);
  memset(ctx, 0, sizeof(*ctx));
}

/* ---- Parallel Batched DeltaNet 32-head recurrence worker ----
 * Pass 1 is READ-ONLY on S (saves 63 MB/tok of writes!).
 * Pass 2 fuses S = decay*S + k*delta^T and o = S^T q in L2-hot j-tiles.
 * For batched prefill / MTP, loops t=0..B-1 inside each head so the 64 KiB S
 * matrix stays resident in L2 cache across all B tokens. */
typedef struct {
  float *state_base;
  float *shadow_base;
  bool save_shadow_after_t0;
  uint32_t B;
  const float *q, *k, *v, *gate, *beta;
  size_t q_stride, k_stride, v_stride, gate_stride, beta_stride, out_stride;
  float *out;
  uint32_t head_dim, num_k_heads, num_v_heads;
  float q_scale;
  /* Optional fused epilogue: RmsNorm(oh, ssm_norm) * sigmoid(z) -> Q8_0 */
  const float *ssm_norm;
  const float *z;
  size_t z_stride;
  flBlockQ8_0 *out_q8;
  size_t out_q8_stride;
  float eps;
} fl__DeltaNetCtx;

static inline void fl__vec_mul_sigmoid(float *dst, const float *gate, size_t n);

static void fl__deltanet_worker(int tid, int nt, void *vctx) {
  fl__DeltaNetCtx *c = (fl__DeltaNetCtx *)vctx;
  uint32_t h0 = (c->num_v_heads * (uint32_t)tid) / (uint32_t)nt;
  uint32_t h1 = (c->num_v_heads * (uint32_t)(tid + 1)) / (uint32_t)nt;
  uint32_t D = c->head_dim;
  uint32_t B = c->B ? c->B : 1u;
  for (uint32_t vh = h0; vh < h1; vh++) {
    uint32_t kh = vh % c->num_k_heads;
    float *S = c->state_base + (size_t)vh * D * D;
    for (uint32_t t = 0; t < B; t++) {
      const float *qh  = c->q + (size_t)t * c->q_stride + kh * D;
      const float *khp = c->k + (size_t)t * c->k_stride + kh * D;
      const float *vhp = c->v + (size_t)t * c->v_stride + vh * D;
      float *oh = c->out + (size_t)t * c->out_stride + vh * D;
      float decay = expf(c->gate[(size_t)t * c->gate_stride + vh]);
      float b = c->beta[(size_t)t * c->beta_stride + vh];

#ifdef NN_USE_AVX2_F32
      __m256 vdecay = _mm256_set1_ps(decay);
      __m256 vb     = _mm256_set1_ps(b);
      /* Single-tile loop: keep S[:, j..j+31] (16 KiB) L1d-resident and d0..d3 in YMM regs */
      for (uint32_t j = 0; j + 32 <= D; j += 32) {
        __m256 kv0 = _mm256_setzero_ps();
        __m256 kv1 = _mm256_setzero_ps();
        __m256 kv2 = _mm256_setzero_ps();
        __m256 kv3 = _mm256_setzero_ps();
        for (uint32_t i = 0; i < D; i++) {
          const float *Si = S + i * D + j;
          __m256 vki = _mm256_set1_ps(khp[i]);
          kv0 = _mm256_fmadd_ps(_mm256_loadu_ps(Si +  0), vki, kv0);
          kv1 = _mm256_fmadd_ps(_mm256_loadu_ps(Si +  8), vki, kv1);
          kv2 = _mm256_fmadd_ps(_mm256_loadu_ps(Si + 16), vki, kv2);
          kv3 = _mm256_fmadd_ps(_mm256_loadu_ps(Si + 24), vki, kv3);
        }
        __m256 d0 = _mm256_mul_ps(vb, _mm256_fnmadd_ps(kv0, vdecay, _mm256_loadu_ps(vhp + j +  0)));
        __m256 d1 = _mm256_mul_ps(vb, _mm256_fnmadd_ps(kv1, vdecay, _mm256_loadu_ps(vhp + j +  8)));
        __m256 d2 = _mm256_mul_ps(vb, _mm256_fnmadd_ps(kv2, vdecay, _mm256_loadu_ps(vhp + j + 16)));
        __m256 d3 = _mm256_mul_ps(vb, _mm256_fnmadd_ps(kv3, vdecay, _mm256_loadu_ps(vhp + j + 24)));
        __m256 o0 = _mm256_setzero_ps();
        __m256 o1 = _mm256_setzero_ps();
        __m256 o2 = _mm256_setzero_ps();
        __m256 o3 = _mm256_setzero_ps();
        for (uint32_t i = 0; i < D; i++) {
          float *Si = S + i * D + j;
          __m256 vki = _mm256_set1_ps(khp[i]);
          __m256 vqi = _mm256_set1_ps(qh[i] * c->q_scale);
          __m256 s0 = _mm256_fmadd_ps(_mm256_loadu_ps(Si +  0), vdecay, _mm256_mul_ps(vki, d0));
          __m256 s1 = _mm256_fmadd_ps(_mm256_loadu_ps(Si +  8), vdecay, _mm256_mul_ps(vki, d1));
          __m256 s2 = _mm256_fmadd_ps(_mm256_loadu_ps(Si + 16), vdecay, _mm256_mul_ps(vki, d2));
          __m256 s3 = _mm256_fmadd_ps(_mm256_loadu_ps(Si + 24), vdecay, _mm256_mul_ps(vki, d3));
          _mm256_storeu_ps(Si +  0, s0);
          _mm256_storeu_ps(Si +  8, s1);
          _mm256_storeu_ps(Si + 16, s2);
          _mm256_storeu_ps(Si + 24, s3);
          o0 = _mm256_fmadd_ps(s0, vqi, o0);
          o1 = _mm256_fmadd_ps(s1, vqi, o1);
          o2 = _mm256_fmadd_ps(s2, vqi, o2);
          o3 = _mm256_fmadd_ps(s3, vqi, o3);
        }
        _mm256_storeu_ps(oh + j +  0, o0);
        _mm256_storeu_ps(oh + j +  8, o1);
        _mm256_storeu_ps(oh + j + 16, o2);
        _mm256_storeu_ps(oh + j + 24, o3);
      }
#else
      float delta[256];
      float kv_mem[256] = {0};
      for (uint32_t i = 0; i < D; i++) {
        const float *Si = S + i * D;
        float ki = khp[i];
        for (uint32_t j = 0; j < D; j++) kv_mem[j] += Si[j] * ki;
      }
      for (uint32_t j = 0; j < D; j++) delta[j] = b * (vhp[j] - kv_mem[j] * decay);
      for (uint32_t j = 0; j < D; j++) oh[j] = 0.0f;
      for (uint32_t i = 0; i < D; i++) {
        float *Si = S + i * D;
        float ki = khp[i];
        float qi = qh[i] * c->q_scale;
        for (uint32_t j = 0; j < D; j++) {
          float sv = Si[j] * decay + ki * delta[j];
          Si[j] = sv;
          oh[j] += sv * qi;
        }
      }
#endif
      if (c->ssm_norm && c->z) {
        nnRmsNorm(oh, c->ssm_norm, oh, D, c->eps);
        fl__vec_mul_sigmoid(oh, c->z + (size_t)t * c->z_stride + vh * D, D);
        if (c->out_q8) {
          flQuantizeQ8_0(oh, c->out_q8 + (size_t)t * c->out_q8_stride + vh * (D / 32), D);
        }
      }
      if (c->save_shadow_after_t0 && t == 0 && c->shadow_base) {
        memcpy(c->shadow_base + (size_t)vh * D * D, S, (size_t)D * D * sizeof(float));
      }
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

/* Type-hoisted 1-token tile evaluator for K-quant / Q4_0 / Q8_0 rows */
static inline void fl__eval_rows_1tok(
    const uint8_t *wbase, size_t rb, flType wt, size_t nr, size_t cols,
    const float *x_f32, const flBlockQ8_K *x_q8k, float *out) {
  size_t r = 0;
  if (x_q8k) {
    size_t nb = cols / FL_QK_K;
    switch (wt) {
      case FL_TYPE_Q3_K:
        for (; r + 2 <= nr; r += 2) fl__vec_dot_q3_K_q8_K_2rows(nb, wbase + r * rb, rb, x_q8k, out + r);
        if (r < nr) out[r] = fl__vec_dot_q3_K_q8_K(nb, (const flBlockQ3_K *)(wbase + r * rb), x_q8k);
        return;
      case FL_TYPE_Q4_K:
        for (; r + 2 <= nr; r += 2) fl__vec_dot_q4_K_q8_K_2rows(nb, wbase + r * rb, rb, x_q8k, out + r);
        if (r < nr) out[r] = fl__vec_dot_q4_K_q8_K(nb, (const flBlockQ4_K *)(wbase + r * rb), x_q8k);
        return;
      case FL_TYPE_Q5_K:
        for (; r + 2 <= nr; r += 2) fl__vec_dot_q5_K_q8_K_2rows(nb, wbase + r * rb, rb, x_q8k, out + r);
        if (r < nr) out[r] = fl__vec_dot_q5_K_q8_K(nb, (const flBlockQ5_K *)(wbase + r * rb), x_q8k);
        return;
      case FL_TYPE_Q6_K:
        for (; r + 2 <= nr; r += 2) fl__vec_dot_q6_K_q8_K_2rows(nb, wbase + r * rb, rb, x_q8k, out + r);
        if (r < nr) out[r] = fl__vec_dot_q6_K_q8_K(nb, (const flBlockQ6_K *)(wbase + r * rb), x_q8k);
        return;
      default: break;
    }
  }
  for (; r < nr; r++) out[r] = fl__dot_row(wbase + r * rb, wt, cols, x_f32, x_q8k, FL_TYPE_Q8_K);
}

/* Type-hoisted multi-token single-row evaluator for K-quant experts (with FP32 fallback for non-K dtypes) */
static inline void fl__eval_row_bt_q8k(
    const void *wrow, flType wt, size_t nb, size_t cols,
    const flBlockQ8_K *const *xptrs, const float *const *xf32, uint32_t cnt, float *out) {
  if (wt != FL_TYPE_Q3_K && wt != FL_TYPE_Q4_K && wt != FL_TYPE_Q5_K && wt != FL_TYPE_Q6_K) {
    for (uint32_t t = 0; t < cnt; t++) out[t] = flVecDotScalar(wrow, wt, xf32[t], cols);
    return;
  }
  uint32_t t = 0;
  for (; t + 4 <= cnt; t += 4) {
    if (wt == FL_TYPE_Q3_K) fl__vec_dot_q3_K_q8_K_bt(nb, (const flBlockQ3_K *)wrow, xptrs + t, 4, out + t);
    else if (wt == FL_TYPE_Q4_K) fl__vec_dot_q4_K_q8_K_bt(nb, (const flBlockQ4_K *)wrow, xptrs + t, 4, out + t);
    else if (wt == FL_TYPE_Q5_K) fl__vec_dot_q5_K_q8_K_bt(nb, (const flBlockQ5_K *)wrow, xptrs + t, 4, out + t);
    else fl__vec_dot_q6_K_q8_K_bt(nb, (const flBlockQ6_K *)wrow, xptrs + t, 4, out + t);
  }
  for (; t + 2 <= cnt; t += 2) {
    if (wt == FL_TYPE_Q3_K) fl__vec_dot_q3_K_q8_K_bt(nb, (const flBlockQ3_K *)wrow, xptrs + t, 2, out + t);
    else if (wt == FL_TYPE_Q4_K) fl__vec_dot_q4_K_q8_K_bt(nb, (const flBlockQ4_K *)wrow, xptrs + t, 2, out + t);
    else if (wt == FL_TYPE_Q5_K) fl__vec_dot_q5_K_q8_K_bt(nb, (const flBlockQ5_K *)wrow, xptrs + t, 2, out + t);
    else fl__vec_dot_q6_K_q8_K_bt(nb, (const flBlockQ6_K *)wrow, xptrs + t, 2, out + t);
  }
  if (t < cnt) out[t] = fl__dot_row(wrow, wt, cols, xf32[t], xptrs[t], FL_TYPE_Q8_K);
}

static void fl__moe_gate_up_task(size_t task_idx, int tid, void *vctx) {
  (void)tid;
  fl__MoeCtx *c = (fl__MoeCtx *)vctx;
  size_t tile_r = 64;
  size_t tiles_per_exp = (c->n_ff + tile_r - 1) / tile_r;
  size_t e = task_idx / tiles_per_exp;
  size_t r0 = (task_idx % tiles_per_exp) * tile_r;
  size_t r1 = r0 + tile_r; if (r1 > c->n_ff) r1 = c->n_ff;
  size_t nr = r1 - r0;
  uint32_t eid = c->exp_ids[e];
  const flTensor *Wg = &c->L->ffn_gate_exps;
  const flTensor *Wu = &c->L->ffn_up_exps;
  const uint8_t *g_base = (const uint8_t *)Wg->data + ((size_t)eid * c->n_ff + r0) * Wg->row_bytes;
  const uint8_t *u_base = (const uint8_t *)Wu->data + ((size_t)eid * c->n_ff + r0) * Wu->row_bytes;
  float g_buf[64], u_buf[64];
  fl__eval_rows_1tok(g_base, Wg->row_bytes, Wg->type, nr, c->n_embd, c->x_f32, c->x_q8k, g_buf);
  fl__eval_rows_1tok(u_base, Wu->row_bytes, Wu->type, nr, c->n_embd, c->x_f32, c->x_q8k, u_buf);
  nnSiluMul(g_buf, u_buf, c->mid + e * c->n_ff + r0, nr);
}

static void fl__moe_down_task(size_t task_idx, int tid, void *vctx) {
  (void)tid;
  fl__MoeCtx *c = (fl__MoeCtx *)vctx;
  size_t tile_r = 64;
  size_t r0 = task_idx * tile_r;
  size_t r1 = r0 + tile_r; if (r1 > c->n_embd) r1 = c->n_embd;
  size_t nr = r1 - r0;
  float acc[64] = {0};
  float tmp[64];
  const flTensor *Wd = &c->L->ffn_down_exps;
  size_t nb_ff = c->n_ff / FL_QK_K;
  for (uint32_t e = 0; e < c->n_used; e++) {
    uint32_t eid = c->exp_ids[e];
    float we = c->exp_w[e];
    const uint8_t *ebase = (const uint8_t *)Wd->data + ((size_t)eid * c->n_embd + r0) * Wd->row_bytes;
    const float *m_f = c->mid + e * c->n_ff;
    const flBlockQ8_K *m_q = c->mid_q8k + e * nb_ff;
    fl__eval_rows_1tok(ebase, Wd->row_bytes, Wd->type, nr, c->n_ff, m_f, m_q, tmp);
    for (size_t i = 0; i < nr; i++) acc[i] += we * tmp[i];
  }
  memcpy(c->out + r0, acc, nr * sizeof(float));
}

/* ---- Expert-Grouped Batched MoE workers (prefill & MTP) ---- */
typedef struct {
  const flLayer *L;
  uint32_t B, n_used, n_ff, n_embd, n_active, total_pairs;
  const uint32_t *active_exps;
  const uint8_t (*exp_toks)[32];
  const float   (*exp_tok_w)[32];
  const uint8_t  *exp_cnt;
  const uint32_t *exp_off;
  const float *x_f32;
  const flBlockQ8_K *x_q8k;
  float *mid_grp;
  flBlockQ8_K *mid_grp_q8k;
  const float *sh_out;
  const float *sh_gate;
  float *out;
} fl__MoeBatchCtx;

static void fl__moe_batch_gate_up_task(size_t task_idx, int tid, void *vctx) {
  (void)tid;
  fl__MoeBatchCtx *c = (fl__MoeBatchCtx *)vctx;
  size_t tile_r = 64;
  size_t tiles_per_exp = (c->n_ff + tile_r - 1) / tile_r;
  size_t a = task_idx / tiles_per_exp;
  size_t r0 = (task_idx % tiles_per_exp) * tile_r;
  size_t r1 = r0 + tile_r; if (r1 > c->n_ff) r1 = c->n_ff;
  size_t nr = r1 - r0;
  uint32_t eid = c->active_exps[a];
  uint32_t cnt = c->exp_cnt[a];
  uint32_t off = c->exp_off[a];
  const flTensor *Wg = &c->L->ffn_gate_exps;
  const flTensor *Wu = &c->L->ffn_up_exps;
  const uint8_t *g_base = (const uint8_t *)Wg->data + ((size_t)eid * c->n_ff + r0) * Wg->row_bytes;
  const uint8_t *u_base = (const uint8_t *)Wu->data + ((size_t)eid * c->n_ff + r0) * Wu->row_bytes;
  size_t nb_embd = c->n_embd / FL_QK_K;
  if (cnt == 1) {
    uint32_t b0 = c->exp_toks[a][0];
    float g_buf[64], u_buf[64];
    fl__eval_rows_1tok(g_base, Wg->row_bytes, Wg->type, nr, c->n_embd,
                       c->x_f32 + (size_t)b0 * c->n_embd, c->x_q8k + (size_t)b0 * nb_embd, g_buf);
    fl__eval_rows_1tok(u_base, Wu->row_bytes, Wu->type, nr, c->n_embd,
                       c->x_f32 + (size_t)b0 * c->n_embd, c->x_q8k + (size_t)b0 * nb_embd, u_buf);
    nnSiluMul(g_buf, u_buf, c->mid_grp + (size_t)off * c->n_ff + r0, nr);
    return;
  }
  const flBlockQ8_K *xptrs[32];
  const float *xf32[32];
  for (uint32_t t = 0; t < cnt; t++) {
    uint32_t bt = c->exp_toks[a][t];
    xptrs[t] = c->x_q8k + (size_t)bt * nb_embd;
    xf32[t]  = c->x_f32 + (size_t)bt * c->n_embd;
  }
  float g_mat[32][64], u_mat[32][64];
  float go[32], uo[32];
  for (size_t i = 0; i < nr; i++) {
    fl__eval_row_bt_q8k(g_base + i * Wg->row_bytes, Wg->type, nb_embd, c->n_embd, xptrs, xf32, cnt, go);
    for (uint32_t t = 0; t < cnt; t++) g_mat[t][i] = go[t];
  }
  for (size_t i = 0; i < nr; i++) {
    fl__eval_row_bt_q8k(u_base + i * Wu->row_bytes, Wu->type, nb_embd, c->n_embd, xptrs, xf32, cnt, uo);
    for (uint32_t t = 0; t < cnt; t++) u_mat[t][i] = uo[t];
  }
  for (uint32_t t = 0; t < cnt; t++) {
    nnSiluMul(g_mat[t], u_mat[t], c->mid_grp + (size_t)(off + t) * c->n_ff + r0, nr);
  }
}

static void fl__moe_batch_quant_worker(int tid, int nt, void *vctx) {
  fl__MoeBatchCtx *c = (fl__MoeBatchCtx *)vctx;
  size_t nb_ff = c->n_ff / FL_QK_K;
  uint32_t i0 = (c->total_pairs * (uint32_t)tid) / (uint32_t)nt;
  uint32_t i1 = (c->total_pairs * (uint32_t)(tid + 1)) / (uint32_t)nt;
  for (uint32_t i = i0; i < i1; i++) {
    flQuantizeQ8_K(c->mid_grp + (size_t)i * c->n_ff, c->mid_grp_q8k + (size_t)i * nb_ff, c->n_ff);
  }
}

static void fl__moe_batch_down_task(size_t task_idx, int tid, void *vctx) {
  (void)tid;
  fl__MoeBatchCtx *c = (fl__MoeBatchCtx *)vctx;
  size_t tile_r = 64;
  size_t r0 = task_idx * tile_r;
  size_t r1 = r0 + tile_r; if (r1 > c->n_embd) r1 = c->n_embd;
  size_t nr = r1 - r0;
  float acc[32][64];
  for (uint32_t b = 0; b < c->B; b++) memset(acc[b], 0, nr * sizeof(float));
  const flTensor *Wd = &c->L->ffn_down_exps;
  size_t nb_ff = c->n_ff / FL_QK_K;
  for (uint32_t a = 0; a < c->n_active; a++) {
    uint32_t eid = c->active_exps[a];
    uint32_t cnt = c->exp_cnt[a];
    uint32_t off = c->exp_off[a];
    const uint8_t *ebase = (const uint8_t *)Wd->data + ((size_t)eid * c->n_embd + r0) * Wd->row_bytes;
    if (cnt == 1) {
      uint32_t b0 = c->exp_toks[a][0];
      float w0 = c->exp_tok_w[a][0];
      float tmp[64];
      fl__eval_rows_1tok(ebase, Wd->row_bytes, Wd->type, nr, c->n_ff,
                         c->mid_grp + (size_t)off * c->n_ff, c->mid_grp_q8k + (size_t)off * nb_ff, tmp);
      for (size_t i = 0; i < nr; i++) acc[b0][i] += w0 * tmp[i];
    } else {
      const flBlockQ8_K *mptrs[32];
      const float *mf32[32];
      for (uint32_t t = 0; t < cnt; t++) {
        mptrs[t] = c->mid_grp_q8k + (size_t)(off + t) * nb_ff;
        mf32[t]  = c->mid_grp + (size_t)(off + t) * c->n_ff;
      }
      float o[32];
      for (size_t i = 0; i < nr; i++) {
        fl__eval_row_bt_q8k(ebase + i * Wd->row_bytes, Wd->type, nb_ff, c->n_ff, mptrs, mf32, cnt, o);
        for (uint32_t t = 0; t < cnt; t++) acc[c->exp_toks[a][t]][i] += c->exp_tok_w[a][t] * o[t];
      }
    }
  }
  for (uint32_t b = 0; b < c->B; b++) {
    float *ob = c->out + (size_t)b * c->n_embd + r0;
    const float *sb = c->sh_out + (size_t)b * c->n_embd + r0;
    float sg = c->sh_gate[b];
    for (size_t i = 0; i < nr; i++) ob[i] = acc[b][i] + sg * sb[i];
  }
}

/* ---- Parallel AVX2+F16C GQA Attention worker ---- */
typedef struct {
  const float *q;          /* [n_head * head_dim] */
  const uint16_t *k_cache, *v_cache;
  const uint32_t *sel_pos; /* NULL = dense [0..n_kv-1] */
  uint32_t n_kv;
  uint32_t n_head, n_head_kv, head_dim;
  float scale;
  float *out;              /* [n_head * head_dim] */
} fl__AttnCtx;

static inline void fl__attn_vec_rescale(float *oh, uint32_t D, float corr) {
  uint32_t d = 0;
#ifdef NN_USE_AVX2_F32
  __m256 vc = _mm256_set1_ps(corr);
  for (; d + 16 <= D; d += 16) {
    _mm256_storeu_ps(oh + d + 0, _mm256_mul_ps(_mm256_loadu_ps(oh + d + 0), vc));
    _mm256_storeu_ps(oh + d + 8, _mm256_mul_ps(_mm256_loadu_ps(oh + d + 8), vc));
  }
  for (; d + 8 <= D; d += 8) {
    _mm256_storeu_ps(oh + d, _mm256_mul_ps(_mm256_loadu_ps(oh + d), vc));
  }
#endif
  for (; d < D; d++) oh[d] *= corr;
}

static inline void fl__attn_vec_fmadd_f16(float *oh, const uint16_t *vp, uint32_t D, float w) {
  uint32_t d = 0;
#if defined(NN_USE_AVX2_F32) && defined(__F16C__)
  __m256 vw = _mm256_set1_ps(w);
  for (; d + 16 <= D; d += 16) {
    __m256 v0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vp + d + 0)));
    __m256 v1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vp + d + 8)));
    _mm256_storeu_ps(oh + d + 0, _mm256_fmadd_ps(vw, v0, _mm256_loadu_ps(oh + d + 0)));
    _mm256_storeu_ps(oh + d + 8, _mm256_fmadd_ps(vw, v1, _mm256_loadu_ps(oh + d + 8)));
  }
  for (; d + 8 <= D; d += 8) {
    __m256 v0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vp + d)));
    _mm256_storeu_ps(oh + d, _mm256_fmadd_ps(vw, v0, _mm256_loadu_ps(oh + d)));
  }
#endif
  for (; d < D; d++) oh[d] += w * flFp16ToF32(vp[d]);
}

static void fl__attn_worker(int tid, int nt, void *vctx) {
  fl__AttnCtx *c = (fl__AttnCtx *)vctx;
  uint32_t h0 = (c->n_head * (uint32_t)tid) / (uint32_t)nt;
  uint32_t h1 = (c->n_head * (uint32_t)(tid + 1)) / (uint32_t)nt;
  uint32_t D = c->head_dim;
  uint32_t kv_stride = c->n_head_kv * D;
  uint32_t gqa = c->n_head / c->n_head_kv;
  uint32_t h = h0;
  /* GQA-grouped: process 2 Q heads sharing the same KV head per pass to halve K/V DRAM reads */
  for (; h + 1 < h1; h += 2) {
    uint32_t kvh0 = h / gqa;
    uint32_t kvh1 = (h + 1) / gqa;
    if (kvh0 != kvh1) break;
    const float *q0 = c->q + (h + 0) * D;
    const float *q1 = c->q + (h + 1) * D;
    float *o0 = c->out + (h + 0) * D;
    float *o1 = c->out + (h + 1) * D;
    memset(o0, 0, D * sizeof(float));
    memset(o1, 0, D * sizeof(float));
    float mx0 = -FLT_MAX, sum0 = 0.0f;
    float mx1 = -FLT_MAX, sum1 = 0.0f;
    for (uint32_t i = 0; i < c->n_kv; i++) {
      uint32_t p = c->sel_pos ? c->sel_pos[i] : i;
      const uint16_t *kp = c->k_cache + (size_t)p * kv_stride + kvh0 * D;
      const uint16_t *vp = c->v_cache + (size_t)p * kv_stride + kvh0 * D;
      float s0 = fl__vec_dot_f16_f32(D, kp, q0) * c->scale;
      float s1 = fl__vec_dot_f16_f32(D, kp, q1) * c->scale;
      if (s0 > mx0) { float corr = expf(mx0 - s0); mx0 = s0; sum0 *= corr; fl__attn_vec_rescale(o0, D, corr); }
      if (s1 > mx1) { float corr = expf(mx1 - s1); mx1 = s1; sum1 *= corr; fl__attn_vec_rescale(o1, D, corr); }
      float w0 = expf(s0 - mx0); sum0 += w0; fl__attn_vec_fmadd_f16(o0, vp, D, w0);
      float w1 = expf(s1 - mx1); sum1 += w1; fl__attn_vec_fmadd_f16(o1, vp, D, w1);
    }
    fl__attn_vec_rescale(o0, D, sum0 > 0.0f ? 1.0f / sum0 : 0.0f);
    fl__attn_vec_rescale(o1, D, sum1 > 0.0f ? 1.0f / sum1 : 0.0f);
  }
  for (; h < h1; h++) {
    uint32_t kvh = h / gqa;
    const float *qh = c->q + h * D;
    float *oh = c->out + h * D;
    memset(oh, 0, D * sizeof(float));
    float mx = -FLT_MAX, sum = 0.0f;
    for (uint32_t i = 0; i < c->n_kv; i++) {
      uint32_t p = c->sel_pos ? c->sel_pos[i] : i;
      const uint16_t *kp = c->k_cache + (size_t)p * kv_stride + kvh * D;
      const uint16_t *vp = c->v_cache + (size_t)p * kv_stride + kvh * D;
      float score = fl__vec_dot_f16_f32(D, kp, qh) * c->scale;
      if (score > mx) {
        float corr = expf(mx - score);
        mx = score;
        sum *= corr;
        fl__attn_vec_rescale(oh, D, corr);
      }
      float w = expf(score - mx);
      sum += w;
      fl__attn_vec_fmadd_f16(oh, vp, D, w);
    }
    fl__attn_vec_rescale(oh, D, sum > 0.0f ? 1.0f / sum : 0.0f);
  }
}

static inline void fl__vec_mul_sigmoid(float *dst, const float *gate, size_t n) {
  size_t i = 0;
#ifdef NN_USE_AVX2_F32
  for (; i + 16 <= n; i += 16) {
    __m256 s0 = nn__sigmoid256_ps(_mm256_loadu_ps(gate + i + 0));
    __m256 s1 = nn__sigmoid256_ps(_mm256_loadu_ps(gate + i + 8));
    _mm256_storeu_ps(dst + i + 0, _mm256_mul_ps(_mm256_loadu_ps(dst + i + 0), s0));
    _mm256_storeu_ps(dst + i + 8, _mm256_mul_ps(_mm256_loadu_ps(dst + i + 8), s1));
  }
  for (; i + 8 <= n; i += 8) {
    __m256 s0 = nn__sigmoid256_ps(_mm256_loadu_ps(gate + i));
    _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(dst + i), s0));
  }
#endif
  for (; i < n; i++) dst[i] *= fl__sigmoidf(gate[i]);
}

static inline void fl__prefetch_expert_cached(flContext *ctx, uint32_t il,
                                              const flLayer *L, uint32_t eid) {
  if (!ctx->prefetch_experts) return;
  if (eid < 256 && (ctx->exp_step - ctx->exp_last_used[il][eid]) < 32u) return;
  fl__prefetch_expert(&L->ffn_gate_exps, eid);
  fl__prefetch_expert(&L->ffn_up_exps, eid);
  fl__prefetch_expert(&L->ffn_down_exps, eid);
}

/* Single-token forward pass through one layer (also supports shadow state capture) */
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

  /* PLE injection at layer 1 (ring-buffered conv state + AVX2 SiLU) */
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
    fl__ProjDesc ple_p[2] = {
      { &L->ple_key, key, true },
      { &L->ple_value, val, true }
    };
    flMatMulMulti(ple_p, 2, ple_emb_opt, ple_q8, NULL, 1);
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
    uint32_t head = ctx->ple_conv_head;
    const uint16_t *w_f16 = (const uint16_t *)L->ple_conv1d.data;
    for (uint32_t c = 0; c < hc_dim; c++) {
      float acc = flFp16ToF32(w_f16[c * kern + (kern - 1)]) * norm_g[c];
      for (uint32_t k = 0; k < kern - 1; k++) {
        uint32_t hidx = (head + k * dil) % hist;
        acc += flFp16ToF32(w_f16[c * kern + k]) * ctx->ple_conv_state[hidx * hc_dim + c];
      }
      conv_out[c] = acc;
    }
    nnSiluVec(conv_out, conv_out, hc_dim);
    memcpy(ctx->ple_conv_state + head * hc_dim, norm_g, hc_dim * sizeof(float));
    ctx->ple_conv_head = (head + 1u) % hist;
    for (uint32_t i = 0; i < hc_dim; i++) res_hc[i] += gated[i] + conv_out[i];
    getT(&t1); ctx->stats.t_ple += (t1 - t0);
  }
  (void)tok;

  /* Hyper-Connection Mix (Attention) */
  getT(&t0);
  flHcMix(res_hc, &L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_up,
          n_embd, hc, hc_lr, eps, cur, inject, hc_scratch);
  getT(&t1); ctx->stats.t_hc += (t1 - t0);

  if (!is_mtp && hp->is_recurrent[il]) {
    /* Gated DeltaNet Linear Attention */
    getT(&t0);
    bool need_q8k = fl__is_kquant(L->attn_qkv_gate.type);
    bool need_q80 = (L->attn_qkv_gate.type == FL_TYPE_Q8_0 || L->attn_qkv_gate.type == FL_TYPE_Q4_0);
    if (need_q80) flQuantizeQ8_0(cur, cur_q8_0, n_embd);
    if (need_q8k) flQuantizeQ8_K(cur, cur_q8_k, n_embd);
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

    /* Fuse attn_qkv_gate + ssm_beta_alpha into ONE nnPoolRun barrier */
    fl__ProjDesc gdn_p[2] = {
      { &L->attn_qkv_gate, qkvz, true },
      { &L->ssm_beta_alpha, ba, false }
    };
    flMatMulMulti(gdn_p, 2, cur, need_q80 ? cur_q8_0 : NULL, need_q8k ? cur_q8_k : NULL, 1);

    float beta[64], gate[64];
    const float *ssm_a = (const float *)L->ssm_a.data;
    const float *dt_b  = (const float *)L->ssm_dt_bias.data;
    for (uint32_t h = 0; h < nvh; h++) {
      beta[h] = fl__sigmoidf(ba[h]);
      gate[h] = ssm_a[h] * nnSoftplusf(ba[nvh + h] + dt_b[h]);
    }

    /* Ring-buffered conv1d + AVX2 SiLU */
    uint32_t kern = hp->ssm_d_conv;
    uint32_t hist = kern - 1;
    uint32_t head = ctx->conv_head[il];
    const float *cw = (const float *)L->ssm_conv1d.data;
    float *cst = ctx->conv_state[il];
    for (uint32_t c = 0; c < conv_ch; c++) {
      float acc = cw[c * kern + (kern - 1)] * qkvz[c];
      for (uint32_t k = 0; k < hist; k++) {
        uint32_t hidx = (head + k) % hist;
        acc += cw[c * kern + k] * cst[hidx * conv_ch + c];
      }
      conv_out[c] = acc;
    }
    nnSiluVec(conv_out, conv_out, conv_ch);
    memcpy(cst + head * conv_ch, qkvz, conv_ch * sizeof(float));
    ctx->conv_head[il] = (head + 1u) % hist;

    float *q = conv_out;
    float *k = conv_out + nkh * D;
    float *v = conv_out + nkh * D * 2;
    for (uint32_t h = 0; h < nkh; h++) {
      nnL2Norm(q + h * D, q + h * D, D, eps);
      nnL2Norm(k + h * D, k + h * D, D, eps);
    }

    const float *z = qkvz + conv_ch;
    const float *sn = (const float *)L->ssm_norm.data;
    fl__DeltaNetCtx dctx = {
      .state_base = ctx->ssm_state[il],
      .shadow_base = NULL, .save_shadow_after_t0 = false, .B = 1,
      .q = q, .k = k, .v = v, .gate = gate, .beta = beta,
      .q_stride = 0, .k_stride = 0, .v_stride = 0,
      .gate_stride = 0, .beta_stride = 0, .out_stride = 0,
      .out = dn_out,
      .head_dim = D, .num_k_heads = nkh, .num_v_heads = nvh,
      .q_scale = 1.0f / sqrtf((float)D),
      .ssm_norm = sn, .z = z, .z_stride = 0,
      .out_q8 = out_q8, .out_q8_stride = 0, .eps = eps
    };
    nnPoolRun(fl__deltanet_worker, &dctx);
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

    /* Fuse attn_q + attn_k + attn_v into ONE nnPoolRun barrier */
    bool need_q8k = fl__is_kquant(L->attn_q.type) || fl__is_kquant(L->attn_k.type) || fl__is_kquant(L->attn_v.type);
    flQuantizeQ8_0(cur, cur_q8_0, n_embd);
    if (need_q8k) flQuantizeQ8_K(cur, cur_q8_k, n_embd);
    fl__ProjDesc qkv_p[3] = {
      { &L->attn_q, qfull, true },
      { &L->attn_k, k, true },
      { &L->attn_v, v, true }
    };
    flMatMulMulti(qkv_p, 3, cur, cur_q8_0, need_q8k ? cur_q8_k : NULL, 1);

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

    /* Skip QSA indexer entirely when max_ctx <= idx_top_k (sparse pruning can never trigger) */
    if (ctx->max_ctx > hp->idx_top_k && L->idx_k_proj.data) {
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

    fl__vec_mul_sigmoid(aout, gate, qdim);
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

  /* Overlapped NVMe prefetch of cold experts BEFORE running RAM-hot shared expert */
  if (ctx->prefetch_experts && !is_mtp) {
    for (uint32_t e = 0; e < n_used; e++) {
      fl__prefetch_expert_cached(ctx, il, L, exp_ids[e]);
    }
  }

  /* Quantize cur ONCE for both shared expert (Q8_0) and routed experts (Q8_K) */
  flQuantizeQ8_0(cur, cur_q8_0, n_embd);
  flQuantizeQ8_K(cur, cur_q8_k, n_embd);

  /* Shared expert (RAM-hot, fused gate+up in ONE barrier) */
  getT(&t0);
  uint32_t n_sh = hp->n_ff_shexp;
  float *sh_g   = (float *)nnArenaAlloc(&ctx->arena, n_sh * sizeof(float));
  float *sh_u   = (float *)nnArenaAlloc(&ctx->arena, n_sh * sizeof(float));
  float *sh_mid = (float *)nnArenaAlloc(&ctx->arena, n_sh * sizeof(float));
  float *sh_out = (float *)nnArenaAlloc(&ctx->arena, n_embd * sizeof(float));
  flBlockQ8_0 *sh_q8 = (flBlockQ8_0 *)nnArenaAlloc(&ctx->arena, (n_sh / 32) * sizeof(flBlockQ8_0));
  fl__ProjDesc sh_p[2] = {
    { &L->ffn_gate_shexp, sh_g, true },
    { &L->ffn_up_shexp, sh_u, true }
  };
  flMatMulMulti(sh_p, 2, cur, cur_q8_0, NULL, 1);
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
  if (!is_mtp) {
    for (uint32_t e = 0; e < n_used; e++) {
      if (exp_ids[e] < 256) ctx->exp_last_used[il][exp_ids[e]] = ctx->exp_step;
    }
  }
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

#define FL_MAX_BATCH 32

/* Batched Hyper-Connection mix: reads w_down_inject & w_up ONCE for all B tokens */
static void flHcMixBatch(const float *res_hc, const flTensor *w_norm, const flTensor *w_down_inject,
                         const flTensor *w_up, uint32_t n_embd, uint32_t hc, uint32_t hc_lr,
                         float eps, uint32_t B, float *mixed_out, float *inject_out, float *scratch) {
  if (B == 1) {
    flHcMix(res_hc, w_norm, w_down_inject, w_up, n_embd, hc, hc_lr, eps, mixed_out, inject_out, scratch);
    return;
  }
  uint32_t hc_dim = hc * n_embd;
  uint32_t n_di = (uint32_t)w_down_inject->ne[1];
  float *xn     = scratch;
  float *lo_inj = xn + (size_t)B * hc_dim;
  float *gate   = lo_inj + (size_t)B * n_di;
  flBlockQ8_0 *xn_q8 = (flBlockQ8_0 *)(gate + (size_t)B * hc_dim);
  flBlockQ8_0 *lo_q8 = xn_q8 + (size_t)B * (hc_dim / 32);

  const float *gamma = (const float *)w_norm->data;
  bool need_q8 = (w_down_inject->type == FL_TYPE_Q8_0 || w_down_inject->type == FL_TYPE_Q4_0 ||
                  w_up->type == FL_TYPE_Q8_0 || w_up->type == FL_TYPE_Q4_0);
  for (uint32_t b = 0; b < B; b++) {
    const float *rb = res_hc + (size_t)b * hc_dim;
    float *xb = xn + (size_t)b * hc_dim;
    for (uint32_t s = 0; s < hc; s++) {
      nnRmsNorm(rb + s * n_embd, gamma + s * n_embd, xb + s * n_embd, n_embd, eps);
    }
    if (need_q8) flQuantizeQ8_0(xb, xn_q8 + (size_t)b * (hc_dim / 32), hc_dim);
  }
  flMatMul(w_down_inject, xn, need_q8 ? xn_q8 : NULL, FL_TYPE_Q8_0, B, lo_inj);

  float inv_hc = 1.0f / (float)hc;
  bool up_q8 = (w_up->type == FL_TYPE_Q8_0 || w_up->type == FL_TYPE_Q4_0);
  for (uint32_t b = 0; b < B; b++) {
    float *lb = lo_inj + (size_t)b * n_di;
    for (uint32_t i = 0; i < n_di; i++) lb[i] *= inv_hc;
    if (inject_out && n_di >= hc_lr + hc) {
      memcpy(inject_out + (size_t)b * hc, lb + hc_lr, hc * sizeof(float));
    }
    nnSiluVec(lb, lb, hc_lr);
    if (up_q8) flQuantizeQ8_0(lb, lo_q8 + (size_t)b * (hc_lr / 32), hc_lr);
  }
  flMatMul(w_up, lo_inj, up_q8 ? lo_q8 : NULL, FL_TYPE_Q8_0, B, gate);

  for (uint32_t b = 0; b < B; b++) {
    float *mb = mixed_out + (size_t)b * n_embd;
    const float *xb = xn + (size_t)b * hc_dim;
    const float *gb = gate + (size_t)b * hc_dim;
    memset(mb, 0, n_embd * sizeof(float));
    for (uint32_t s = 0; s < hc; s++) {
      const float *xns = xb + s * n_embd;
      const float *gs  = gb + s * n_embd;
      size_t d = 0;
#ifdef NN_USE_AVX2_F32
      const __m256 vinv = _mm256_set1_ps(inv_hc);
      for (; d + 8 <= n_embd; d += 8) {
        __m256 vx = _mm256_loadu_ps(xns + d);
        __m256 vg = nn__sigmoid256_ps(_mm256_loadu_ps(gs + d));
        __m256 vm = _mm256_loadu_ps(mb + d);
        _mm256_storeu_ps(mb + d, _mm256_fmadd_ps(_mm256_mul_ps(vx, vg), vinv, vm));
      }
#endif
      for (; d < n_embd; d++) mb[d] += xns[d] * fl__sigmoidf(gs[d]) * inv_hc;
    }
  }
}

/* Parallel SSM shadow restore for O(1) MTP rollback */
typedef struct {
  flContext *ctx;
  uint32_t n_layer;
  size_t ssm_bytes;
} fl__RollbackCtx;

static void fl__rollback_worker(int tid, int nt, void *vctx) {
  fl__RollbackCtx *c = (fl__RollbackCtx *)vctx;
  uint32_t l0 = (c->n_layer * (uint32_t)tid) / (uint32_t)nt;
  uint32_t l1 = (c->n_layer * (uint32_t)(tid + 1)) / (uint32_t)nt;
  for (uint32_t il = l0; il < l1; il++) {
    if (c->ctx->ssm_state[il] && c->ctx->ssm_shadow[il]) {
      memcpy(c->ctx->ssm_state[il], c->ctx->ssm_shadow[il], c->ssm_bytes);
    }
  }
}

/* Batched forward pass through one layer (used for batched prefill AND 2-token batched MTP) */
static void fl__forward_layer_batch(flContext *ctx, const flLayer *L, uint32_t il,
                                    uint32_t pos0, uint32_t B,
                                    bool save_shadow_after_t0,
                                    float *res_hc, float *ple_emb_batch, bool has_ple) {
  if (B == 1 && !save_shadow_after_t0) {
    fl__forward_layer_token(ctx, L, il, pos0, 0, false, res_hc, has_ple ? ple_emb_batch : NULL);
    return;
  }
  flModel *m = ctx->model;
  const flHparams *hp = &m->hp;
  uint32_t n_embd = hp->n_embd;
  uint32_t hc = hp->hc_mult;
  uint32_t hc_lr = hp->hc_low_rank;
  uint32_t hc_dim = hc * n_embd;
  float eps = hp->rms_eps;
  double t0, t1;

  nnArenaReset(&ctx->arena);
  size_t hc_sc_sz = (size_t)B * (hc_dim * 3 + 512) + (size_t)B * ((hc_dim / 32) * 16);
  float *hc_scratch = (float *)nnArenaAlloc(&ctx->arena, hc_sc_sz * sizeof(float));
  float *cur        = (float *)nnArenaAlloc(&ctx->arena, (size_t)B * n_embd * sizeof(float));
  float *blk_out    = (float *)nnArenaAlloc(&ctx->arena, (size_t)B * n_embd * sizeof(float));
  float *inject     = (float *)nnArenaAlloc(&ctx->arena, (size_t)B * hc * sizeof(float));
  flBlockQ8_0 *cur_q8_0 = (flBlockQ8_0 *)nnArenaAlloc(&ctx->arena, (size_t)B * (n_embd / 32) * sizeof(flBlockQ8_0));
  flBlockQ8_K *cur_q8_k = (flBlockQ8_K *)nnArenaAlloc(&ctx->arena, (size_t)B * (n_embd / FL_QK_K) * sizeof(flBlockQ8_K));

  /* PLE injection at layer 1 (batched projections, sequential conv1d update) */
  if (hp->is_ple[il] && has_ple && ple_emb_batch && L->ple_key.data) {
    getT(&t0);
    float *key = (float *)nnArenaAlloc(&ctx->arena, (size_t)B * hc_dim * sizeof(float));
    float *val = (float *)nnArenaAlloc(&ctx->arena, (size_t)B * n_embd * sizeof(float));
    float *qry = (float *)nnArenaAlloc(&ctx->arena, hc_dim * sizeof(float));
    float *gated = (float *)nnArenaAlloc(&ctx->arena, hc_dim * sizeof(float));
    float *norm_g = (float *)nnArenaAlloc(&ctx->arena, hc_dim * sizeof(float));
    float *conv_out = (float *)nnArenaAlloc(&ctx->arena, hc_dim * sizeof(float));
    flBlockQ8_0 *ple_q8 = (flBlockQ8_0 *)nnArenaAlloc(&ctx->arena, (size_t)B * (n_embd / 32) * sizeof(flBlockQ8_0));
    for (uint32_t b = 0; b < B; b++) {
      flQuantizeQ8_0(ple_emb_batch + (size_t)b * n_embd, ple_q8 + (size_t)b * (n_embd / 32), n_embd);
    }
    fl__ProjDesc ple_p[2] = { { &L->ple_key, key, true }, { &L->ple_value, val, true } };
    flMatMulMulti(ple_p, 2, ple_emb_batch, ple_q8, NULL, B);
    float inv_sq = 1.0f / sqrtf((float)n_embd);
    uint32_t kern = hp->ple_conv_kernel;
    uint32_t dil = hp->ple_ngram_size;
    uint32_t hist = (kern - 1) * dil;
    const uint16_t *w_f16 = (const uint16_t *)L->ple_conv1d.data;
    for (uint32_t b = 0; b < B; b++) {
      float *kb = key + (size_t)b * hc_dim;
      float *vb = val + (size_t)b * n_embd;
      float *rb = res_hc + (size_t)b * hc_dim;
      for (uint32_t s = 0; s < hc; s++) {
        nnRmsNorm(kb + s * n_embd, (const float *)L->ple_norm_key.data + s * n_embd, kb + s * n_embd, n_embd, eps);
        nnRmsNorm(rb + s * n_embd, (const float *)L->ple_norm_query.data + s * n_embd, qry + s * n_embd, n_embd, eps);
        float dp = nnDot(kb + s * n_embd, qry + s * n_embd, n_embd) * inv_sq;
        float sgn = dp > 0.0f ? 1.0f : (dp < 0.0f ? -1.0f : 0.0f);
        float g = fl__sigmoidf(sgn * sqrtf(fmaxf(fabsf(dp), 1e-6f)));
        for (uint32_t d = 0; d < n_embd; d++) gated[s * n_embd + d] = vb[d] * g;
        nnRmsNorm(gated + s * n_embd, (const float *)L->ple_norm_conv.data + s * n_embd, norm_g + s * n_embd, n_embd, eps);
      }
      uint32_t head = ctx->ple_conv_head;
      for (uint32_t c = 0; c < hc_dim; c++) {
        float acc = flFp16ToF32(w_f16[c * kern + (kern - 1)]) * norm_g[c];
        for (uint32_t k = 0; k < kern - 1; k++) {
          uint32_t hidx = (head + k * dil) % hist;
          acc += flFp16ToF32(w_f16[c * kern + k]) * ctx->ple_conv_state[hidx * hc_dim + c];
        }
        conv_out[c] = acc;
      }
      nnSiluVec(conv_out, conv_out, hc_dim);
      memcpy(ctx->ple_conv_state + head * hc_dim, norm_g, hc_dim * sizeof(float));
      ctx->ple_conv_head = (head + 1u) % hist;
      for (uint32_t i = 0; i < hc_dim; i++) rb[i] += gated[i] + conv_out[i];
      if (save_shadow_after_t0 && b == 0 && ctx->ple_conv_shadow) {
        memcpy(ctx->ple_conv_shadow, ctx->ple_conv_state, (size_t)hist * hc_dim * sizeof(float));
        ctx->ple_conv_head_shadow = ctx->ple_conv_head;
      }
    }
    getT(&t1); ctx->stats.t_ple += (t1 - t0);
  }

  /* Batched HC Mix (Attention) */
  getT(&t0);
  flHcMixBatch(res_hc, &L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_up,
               n_embd, hc, hc_lr, eps, B, cur, inject, hc_scratch);
  getT(&t1); ctx->stats.t_hc += (t1 - t0);

  if (hp->is_recurrent[il]) {
    getT(&t0);
    bool need_q8k = fl__is_kquant(L->attn_qkv_gate.type);
    bool need_q80 = (L->attn_qkv_gate.type == FL_TYPE_Q8_0 || L->attn_qkv_gate.type == FL_TYPE_Q4_0);
    for (uint32_t b = 0; b < B; b++) {
      if (need_q80) flQuantizeQ8_0(cur + (size_t)b * n_embd, cur_q8_0 + (size_t)b * (n_embd / 32), n_embd);
      if (need_q8k) flQuantizeQ8_K(cur + (size_t)b * n_embd, cur_q8_k + (size_t)b * (n_embd / FL_QK_K), n_embd);
    }
    uint32_t D = hp->ssm_d_state;
    uint32_t nkh = hp->ssm_n_group;
    uint32_t nvh = hp->ssm_dt_rank;
    uint32_t conv_ch = nkh * D * 2 + hp->ssm_d_inner;
    uint32_t n_qkvz = conv_ch + hp->ssm_d_inner;
    float *qkvz = (float *)nnArenaAlloc(&ctx->arena, (size_t)B * n_qkvz * sizeof(float));
    float *ba   = (float *)nnArenaAlloc(&ctx->arena, (size_t)B * nvh * 2 * sizeof(float));
    float *conv_out = (float *)nnArenaAlloc(&ctx->arena, (size_t)B * conv_ch * sizeof(float));
    float *dn_out   = (float *)nnArenaAlloc(&ctx->arena, (size_t)B * hp->ssm_d_inner * sizeof(float));
    float *beta_all = (float *)nnArenaAlloc(&ctx->arena, (size_t)B * nvh * sizeof(float));
    float *gate_all = (float *)nnArenaAlloc(&ctx->arena, (size_t)B * nvh * sizeof(float));
    flBlockQ8_0 *out_q8 = (flBlockQ8_0 *)nnArenaAlloc(&ctx->arena, (size_t)B * (hp->ssm_d_inner / 32) * sizeof(flBlockQ8_0));

    fl__ProjDesc gdn_p[2] = { { &L->attn_qkv_gate, qkvz, true }, { &L->ssm_beta_alpha, ba, false } };
    flMatMulMulti(gdn_p, 2, cur, need_q80 ? cur_q8_0 : NULL, need_q8k ? cur_q8_k : NULL, B);

    const float *ssm_a = (const float *)L->ssm_a.data;
    const float *dt_b  = (const float *)L->ssm_dt_bias.data;
    uint32_t kern = hp->ssm_d_conv;
    uint32_t hist = kern - 1;
    const float *cw = (const float *)L->ssm_conv1d.data;
    float *cst = ctx->conv_state[il];
    for (uint32_t b = 0; b < B; b++) {
      const float *bab = ba + (size_t)b * nvh * 2;
      float *bt = beta_all + (size_t)b * nvh;
      float *gt = gate_all + (size_t)b * nvh;
      for (uint32_t h = 0; h < nvh; h++) {
        bt[h] = fl__sigmoidf(bab[h]);
        gt[h] = ssm_a[h] * nnSoftplusf(bab[nvh + h] + dt_b[h]);
      }
      const float *qb = qkvz + (size_t)b * n_qkvz;
      float *cb = conv_out + (size_t)b * conv_ch;
      uint32_t head = ctx->conv_head[il];
      for (uint32_t c = 0; c < conv_ch; c++) {
        float acc = cw[c * kern + (kern - 1)] * qb[c];
        for (uint32_t k = 0; k < hist; k++) {
          uint32_t hidx = (head + k) % hist;
          acc += cw[c * kern + k] * cst[hidx * conv_ch + c];
        }
        cb[c] = acc;
      }
      nnSiluVec(cb, cb, conv_ch);
      memcpy(cst + head * conv_ch, qb, conv_ch * sizeof(float));
      ctx->conv_head[il] = (head + 1u) % hist;
      if (save_shadow_after_t0 && b == 0 && ctx->conv_shadow[il]) {
        memcpy(ctx->conv_shadow[il], cst, (size_t)hist * conv_ch * sizeof(float));
        ctx->conv_head_shadow[il] = ctx->conv_head[il];
      }
      for (uint32_t h = 0; h < nkh; h++) {
        nnL2Norm(cb + h * D, cb + h * D, D, eps);
        nnL2Norm(cb + nkh * D + h * D, cb + nkh * D + h * D, D, eps);
      }
    }

    const float *sn = (const float *)L->ssm_norm.data;
    fl__DeltaNetCtx dctx = {
      .state_base = ctx->ssm_state[il],
      .shadow_base = save_shadow_after_t0 ? ctx->ssm_shadow[il] : NULL,
      .save_shadow_after_t0 = save_shadow_after_t0,
      .B = B,
      .q = conv_out, .k = conv_out + nkh * D, .v = conv_out + nkh * D * 2,
      .gate = gate_all, .beta = beta_all,
      .q_stride = conv_ch, .k_stride = conv_ch, .v_stride = conv_ch,
      .gate_stride = nvh, .beta_stride = nvh, .out_stride = hp->ssm_d_inner,
      .out = dn_out,
      .head_dim = D, .num_k_heads = nkh, .num_v_heads = nvh,
      .q_scale = 1.0f / sqrtf((float)D),
      .ssm_norm = sn, .z = qkvz + conv_ch, .z_stride = n_qkvz,
      .out_q8 = out_q8, .out_q8_stride = hp->ssm_d_inner / 32, .eps = eps
    };
    nnPoolRun(fl__deltanet_worker, &dctx);
    flMatMul(&L->ssm_out, dn_out, out_q8, FL_TYPE_Q8_0, B, blk_out);
    getT(&t1); ctx->stats.t_gdn += (t1 - t0);
  } else {
    getT(&t0);
    uint32_t nh = hp->n_head;
    uint32_t nkv = hp->n_head_kv;
    uint32_t D = hp->head_dim_k;
    uint32_t qdim = nh * D;
    uint32_t kvdim = nkv * D;
    float *qfull = (float *)nnArenaAlloc(&ctx->arena, (size_t)B * qdim * 2 * sizeof(float));
    float *q     = (float *)nnArenaAlloc(&ctx->arena, (size_t)B * qdim * sizeof(float));
    float *gate  = (float *)nnArenaAlloc(&ctx->arena, (size_t)B * qdim * sizeof(float));
    float *k     = (float *)nnArenaAlloc(&ctx->arena, (size_t)B * kvdim * sizeof(float));
    float *v     = (float *)nnArenaAlloc(&ctx->arena, (size_t)B * kvdim * sizeof(float));
    float *aout  = (float *)nnArenaAlloc(&ctx->arena, (size_t)B * qdim * sizeof(float));
    flBlockQ8_0 *ao_q8 = (flBlockQ8_0 *)nnArenaAlloc(&ctx->arena, (size_t)B * (qdim / 32) * sizeof(flBlockQ8_0));

    bool need_q8k = fl__is_kquant(L->attn_q.type) || fl__is_kquant(L->attn_k.type) || fl__is_kquant(L->attn_v.type);
    for (uint32_t b = 0; b < B; b++) {
      flQuantizeQ8_0(cur + (size_t)b * n_embd, cur_q8_0 + (size_t)b * (n_embd / 32), n_embd);
      if (need_q8k) flQuantizeQ8_K(cur + (size_t)b * n_embd, cur_q8_k + (size_t)b * (n_embd / FL_QK_K), n_embd);
    }
    fl__ProjDesc qkv_p[3] = {
      { &L->attn_q, qfull, true }, { &L->attn_k, k, true }, { &L->attn_v, v, true }
    };
    flMatMulMulti(qkv_p, 3, cur, cur_q8_0, need_q8k ? cur_q8_k : NULL, B);

    uint32_t hr = hp->rope_dim / 2;
    uint16_t *kc = ctx->k_cache[il];
    uint16_t *vc = ctx->v_cache[il];
    for (uint32_t b = 0; b < B; b++) {
      uint32_t p = pos0 + b;
      float *qfb = qfull + (size_t)b * qdim * 2;
      float *qb  = q + (size_t)b * qdim;
      float *gb  = gate + (size_t)b * qdim;
      float *kb  = k + (size_t)b * kvdim;
      float *vb  = v + (size_t)b * kvdim;
      for (uint32_t h = 0; h < nh; h++) {
        memcpy(qb + h * D, qfb + h * (2 * D), D * sizeof(float));
        memcpy(gb + h * D, qfb + h * (2 * D) + D, D * sizeof(float));
        nnRmsNorm(qb + h * D, (const float *)L->attn_q_norm.data, qb + h * D, D, eps);
      }
      for (uint32_t h = 0; h < nkv; h++) {
        nnRmsNorm(kb + h * D, (const float *)L->attn_k_norm.data, kb + h * D, D, eps);
      }
      flApplyRoPE(qb, nh, D, hp->rope_dim, ctx->rope_cos + p * hr, ctx->rope_sin + p * hr);
      flApplyRoPE(kb, nkv, D, hp->rope_dim, ctx->rope_cos + p * hr, ctx->rope_sin + p * hr);
      uint16_t *kslot = kc + (size_t)p * kvdim;
      uint16_t *vslot = vc + (size_t)p * kvdim;
      for (uint32_t i = 0; i < kvdim; i++) {
        kslot[i] = flF32ToFp16(kb[i]);
        vslot[i] = flF32ToFp16(vb[i]);
      }
      fl__AttnCtx actx = {
        .q = qb, .k_cache = kc, .v_cache = vc, .sel_pos = NULL,
        .n_kv = p + 1, .n_head = nh, .n_head_kv = nkv, .head_dim = D,
        .scale = 1.0f / sqrtf((float)D), .out = aout + (size_t)b * qdim
      };
      nnPoolRun(fl__attn_worker, &actx);
      fl__vec_mul_sigmoid(aout + (size_t)b * qdim, gb, qdim);
      flQuantizeQ8_0(aout + (size_t)b * qdim, ao_q8 + (size_t)b * (qdim / 32), qdim);
    }
    flMatMul(&L->attn_output, aout, ao_q8, FL_TYPE_Q8_0, B, blk_out);
    getT(&t1); ctx->stats.t_qsa += (t1 - t0);
  }

  /* HC Combine (Attention) + Batched HC Mix (FFN) */
  getT(&t0);
  for (uint32_t b = 0; b < B; b++) {
    flHcCombine(res_hc + (size_t)b * hc_dim, blk_out + (size_t)b * n_embd, inject + (size_t)b * hc, n_embd, hc);
  }
  flHcMixBatch(res_hc, &L->hc_ffn_norm, &L->hc_ffn_down_inject, &L->hc_ffn_up,
               n_embd, hc, hc_lr, eps, B, cur, inject, hc_scratch);
  getT(&t1); ctx->stats.t_hc += (t1 - t0);

  /* Batched Router + Top-8 Softmax */
  uint32_t n_exp = hp->n_expert;
  uint32_t n_used = hp->n_expert_used;
  float *rlogits = (float *)nnArenaAlloc(&ctx->arena, (size_t)B * n_exp * sizeof(float));
  flMatMul(&L->ffn_gate_inp, cur, NULL, FL_TYPE_F32, B, rlogits);

  uint32_t exp_ids[FL_MAX_BATCH][FL_MAX_EXPERT_USE];
  float    exp_w[FL_MAX_BATCH][FL_MAX_EXPERT_USE];
  uint8_t  seen[256] = {0};
  uint32_t active_exps[256];
  uint32_t n_active = 0;
  for (uint32_t b = 0; b < B; b++) {
    float *rb = rlogits + (size_t)b * n_exp;
    nnSoftmax(rb, rb, n_exp);
    float wsum = 0.0f;
    for (uint32_t e = 0; e < n_used; e++) {
      uint32_t best = 0; float bestv = -1.0f;
      for (uint32_t j = 0; j < n_exp; j++) {
        if (rb[j] > bestv) { bestv = rb[j]; best = j; }
      }
      exp_ids[b][e] = best;
      exp_w[b][e] = bestv;
      wsum += bestv;
      rb[best] = -2.0f;
      if (best < 256 && !seen[best]) { seen[best] = 1; active_exps[n_active++] = best; }
    }
    if (wsum > 0.0f) { for (uint32_t e = 0; e < n_used; e++) exp_w[b][e] /= wsum; }
  }

  if (ctx->prefetch_experts) {
    for (uint32_t a = 0; a < n_active; a++) fl__prefetch_expert_cached(ctx, il, L, active_exps[a]);
  }

  for (uint32_t b = 0; b < B; b++) {
    flQuantizeQ8_0(cur + (size_t)b * n_embd, cur_q8_0 + (size_t)b * (n_embd / 32), n_embd);
    flQuantizeQ8_K(cur + (size_t)b * n_embd, cur_q8_k + (size_t)b * (n_embd / FL_QK_K), n_embd);
  }

  /* Batched Shared Expert (RAM-hot) */
  getT(&t0);
  uint32_t n_sh = hp->n_ff_shexp;
  float *sh_g   = (float *)nnArenaAlloc(&ctx->arena, (size_t)B * n_sh * sizeof(float));
  float *sh_u   = (float *)nnArenaAlloc(&ctx->arena, (size_t)B * n_sh * sizeof(float));
  float *sh_mid = (float *)nnArenaAlloc(&ctx->arena, (size_t)B * n_sh * sizeof(float));
  float *sh_out = (float *)nnArenaAlloc(&ctx->arena, (size_t)B * n_embd * sizeof(float));
  flBlockQ8_0 *sh_q8 = (flBlockQ8_0 *)nnArenaAlloc(&ctx->arena, (size_t)B * (n_sh / 32) * sizeof(flBlockQ8_0));
  fl__ProjDesc sh_p[2] = { { &L->ffn_gate_shexp, sh_g, true }, { &L->ffn_up_shexp, sh_u, true } };
  flMatMulMulti(sh_p, 2, cur, cur_q8_0, NULL, B);
  float sh_gate[FL_MAX_BATCH];
  for (uint32_t b = 0; b < B; b++) {
    nnSiluMul(sh_g + (size_t)b * n_sh, sh_u + (size_t)b * n_sh, sh_mid + (size_t)b * n_sh, n_sh);
    flQuantizeQ8_0(sh_mid + (size_t)b * n_sh, sh_q8 + (size_t)b * (n_sh / 32), n_sh);
    sh_gate[b] = fl__sigmoidf(nnDot((const float *)L->ffn_gate_inp_shexp.data, cur + (size_t)b * n_embd, n_embd));
  }
  flMatMul(&L->ffn_down_shexp, sh_mid, sh_q8, FL_TYPE_Q8_0, B, sh_out);
  getT(&t1); ctx->stats.t_shexp += (t1 - t0);

  /* Batched Dynamic Work-Stealing MoE: TRUE expert-grouped execution (each active expert read ONCE) */
  getT(&t0);
  uint32_t n_ff = hp->n_ff_exp;
  uint32_t total_pairs = B * n_used;
  int16_t eid_to_act[256];
  memset(eid_to_act, -1, sizeof(eid_to_act));
  uint8_t exp_toks[256][FL_MAX_BATCH];
  float   exp_tok_w[256][FL_MAX_BATCH];
  uint8_t exp_cnt[256];
  uint32_t exp_off[256];
  for (uint32_t a = 0; a < n_active; a++) {
    eid_to_act[active_exps[a]] = (int16_t)a;
    exp_cnt[a] = 0;
  }
  for (uint32_t b = 0; b < B; b++) {
    for (uint32_t e = 0; e < n_used; e++) {
      uint32_t eid = exp_ids[b][e];
      if (eid >= 256) continue;
      int16_t a = eid_to_act[eid];
      if (a < 0) continue;
      uint8_t cidx = exp_cnt[a]++;
      if (cidx < FL_MAX_BATCH) {
        exp_toks[a][cidx] = (uint8_t)b;
        exp_tok_w[a][cidx] = exp_w[b][e];
      }
    }
  }
  uint32_t run_off = 0;
  for (uint32_t a = 0; a < n_active; a++) {
    exp_off[a] = run_off;
    run_off += exp_cnt[a];
  }

  float *mid_grp = (float *)nnArenaAlloc(&ctx->arena, (size_t)total_pairs * n_ff * sizeof(float));
  flBlockQ8_K *mid_grp_q8k = (flBlockQ8_K *)nnArenaAlloc(&ctx->arena, (size_t)total_pairs * (n_ff / FL_QK_K) * sizeof(flBlockQ8_K));
  fl__MoeBatchCtx mbctx = {
    .L = L, .B = B, .n_used = n_used, .n_ff = n_ff, .n_embd = n_embd,
    .n_active = n_active, .total_pairs = run_off,
    .active_exps = active_exps, .exp_toks = exp_toks, .exp_tok_w = exp_tok_w,
    .exp_cnt = exp_cnt, .exp_off = exp_off,
    .x_f32 = cur, .x_q8k = cur_q8_k,
    .mid_grp = mid_grp, .mid_grp_q8k = mid_grp_q8k,
    .sh_out = sh_out, .sh_gate = sh_gate,
    .out = blk_out
  };
  size_t tiles_gu = (size_t)n_active * ((n_ff + 63) / 64);
  nnPoolRunDynamic(tiles_gu, 1, fl__moe_batch_gate_up_task, &mbctx);
  if (run_off >= 16 && nnGetNumThreads() > 1) {
    nnPoolRun(fl__moe_batch_quant_worker, &mbctx);
  } else {
    fl__moe_batch_quant_worker(0, 1, &mbctx);
  }
  size_t tiles_d = (n_embd + 63) / 64;
  nnPoolRunDynamic(tiles_d, 1, fl__moe_batch_down_task, &mbctx);
  for (uint32_t a = 0; a < n_active; a++) ctx->exp_last_used[il][active_exps[a]] = ctx->exp_step;
  getT(&t1); ctx->stats.t_moe += (t1 - t0);

  /* HC Combine (FFN) */
  getT(&t0);
  for (uint32_t b = 0; b < B; b++) {
    flHcCombine(res_hc + (size_t)b * hc_dim, blk_out + (size_t)b * n_embd, inject + (size_t)b * hc, n_embd, hc);
  }
  getT(&t1); ctx->stats.t_hc += (t1 - t0);
}

static void fl__lmhead_screened(flContext *ctx, const float *head_cur,
                                const flBlockQ8_0 *head_q8, uint32_t B, float *logits_out) {
  flModel *m = ctx->model;
  uint32_t vocab = m->hp.n_vocab;
  uint32_t n_embd = m->hp.n_embd;
  size_t nb = n_embd / 32;
  flMatMul(&ctx->mtp_output_q4, head_cur, head_q8, FL_TYPE_Q8_0, B, logits_out);
  enum { FL_LMHEAD_TOPK = 256 };
  int32_t top_ids[FL_LMHEAD_TOPK];
  float   top_vals[FL_LMHEAD_TOPK];
  const uint8_t *wbase = (const uint8_t *)m->output.data;
  size_t rb = m->output.row_bytes;
  for (uint32_t b = 0; b < B; b++) {
    float *lo = logits_out + (size_t)b * vocab;
    uint32_t k = vocab < FL_LMHEAD_TOPK ? vocab : FL_LMHEAD_TOPK;
    for (uint32_t j = 0; j < k; j++) { top_ids[j] = (int32_t)j; top_vals[j] = lo[j]; }
    uint32_t min_idx = 0;
    float min_val = top_vals[0];
    for (uint32_t j = 1; j < k; j++) {
      if (top_vals[j] < min_val) { min_val = top_vals[j]; min_idx = j; }
    }
    for (uint32_t v = k; v < vocab; v++) {
      float lv = lo[v];
      if (lv > min_val) {
        top_ids[min_idx] = (int32_t)v;
        top_vals[min_idx] = lv;
        min_idx = 0; min_val = top_vals[0];
        for (uint32_t j = 1; j < k; j++) {
          if (top_vals[j] < min_val) { min_val = top_vals[j]; min_idx = j; }
        }
      }
    }
    const flBlockQ8_0 *xq = head_q8 + (size_t)b * nb;
    for (uint32_t j = 0; j < k; j++) {
      int32_t id = top_ids[j];
      lo[id] = fl__vec_dot_q8_0_q8_0(nb, (const flBlockQ8_0 *)(wbase + (size_t)id * rb), xq);
    }
  }
}

static bool fl__forward_batch_inner(flContext *ctx, const int32_t *tokens, uint32_t B,
                                    bool compute_last_logits, bool compute_all_logits,
                                    bool save_shadow_after_t0) {
  flModel *m = ctx->model;
  const flHparams *hp = &m->hp;
  uint32_t n_embd = hp->n_embd;
  uint32_t hc = hp->hc_mult;
  uint32_t hc_dim = hc * n_embd;
  uint32_t pos0 = ctx->pos;
  float *emb = ctx->tmp_emb;
  float *res_hc = ctx->tmp_res_hc;
  float *ple_emb = ctx->tmp_ple_emb;
  bool any_ple = false;

  for (uint32_t b = 0; b < B; b++) {
    uint32_t pos = pos0 + b;
    int32_t tok = tokens[b];
    ctx->prev_toks[pos] = tok;
    const uint8_t *erow = (const uint8_t *)m->token_embd.data + (uint64_t)tok * m->token_embd.row_bytes;
    flDequantRow(erow, m->token_embd.type, emb, n_embd);
    for (uint32_t s = 0; s < hc; s++) {
      memcpy(res_hc + (size_t)b * hc_dim + s * n_embd, emb, n_embd * sizeof(float));
    }
    if (fl__load_ple_emb(ctx, pos, tok, ple_emb + (size_t)b * n_embd)) any_ple = true;
  }

  ctx->exp_step++;
  for (uint32_t il = 0; il < hp->n_layer; il++) {
    fl__forward_layer_batch(ctx, &m->layers[il], il, pos0, B, save_shadow_after_t0,
                            res_hc, ple_emb, any_ple);
  }

  if (ctx->enable_mtp && ctx->last_res_hc) {
    if (save_shadow_after_t0 && ctx->last_res_hc_t0) {
      memcpy(ctx->last_res_hc_t0, res_hc, hc_dim * sizeof(float));
    }
    memcpy(ctx->last_res_hc, res_hc + (size_t)(B - 1) * hc_dim, hc_dim * sizeof(float));
  }

  if (compute_all_logits && B == 2 && ctx->logits_draft) {
    double t0, t1;
    getT(&t0);
    nnArenaReset(&ctx->arena);
    float *hc_scratch = (float *)nnArenaAlloc(&ctx->arena, (size_t)B * (hc_dim * 4 + 4096) * sizeof(float));
    float *head_cur = (float *)nnArenaAlloc(&ctx->arena, (size_t)B * n_embd * sizeof(float));
    flBlockQ8_0 *head_q8 = (flBlockQ8_0 *)nnArenaAlloc(&ctx->arena, (size_t)B * (n_embd / 32) * sizeof(flBlockQ8_0));
    float *both_logits = (float *)nnArenaAlloc(&ctx->arena, (size_t)2 * hp->n_vocab * sizeof(float));
    flHcMixBatch(res_hc, &m->output_hc_norm, &m->output_hc_down, &m->output_hc_up,
                 n_embd, hc, hp->hc_low_rank, hp->rms_eps, 2, head_cur, NULL, hc_scratch);
    flQuantizeQ8_0(head_cur, head_q8, n_embd);
    flQuantizeQ8_0(head_cur + n_embd, head_q8 + (n_embd / 32), n_embd);
    if (m->fast_lmhead && ctx->mtp_output_q4.data) {
      fl__lmhead_screened(ctx, head_cur, head_q8, 2, both_logits);
    } else {
      flMatMul(&m->output, head_cur, head_q8, FL_TYPE_Q8_0, 2, both_logits);
    }
    memcpy(ctx->logits, both_logits, (size_t)hp->n_vocab * sizeof(float));
    memcpy(ctx->logits_draft, both_logits + hp->n_vocab, (size_t)hp->n_vocab * sizeof(float));
    getT(&t1); ctx->stats.t_lmhead += (t1 - t0);
  } else if (compute_last_logits) {
    double t0, t1;
    getT(&t0);
    nnArenaReset(&ctx->arena);
    float *hc_scratch = (float *)nnArenaAlloc(&ctx->arena, (hc_dim * 4 + 4096) * sizeof(float));
    float *head_cur = (float *)nnArenaAlloc(&ctx->arena, n_embd * sizeof(float));
    flBlockQ8_0 *head_q8 = (flBlockQ8_0 *)nnArenaAlloc(&ctx->arena, (n_embd / 32) * sizeof(flBlockQ8_0));
    flHcMix(res_hc + (size_t)(B - 1) * hc_dim, &m->output_hc_norm, &m->output_hc_down, &m->output_hc_up,
            n_embd, hc, hp->hc_low_rank, hp->rms_eps, head_cur, NULL, hc_scratch);
    flQuantizeQ8_0(head_cur, head_q8, n_embd);
    if (m->fast_lmhead && ctx->mtp_output_q4.data) {
      fl__lmhead_screened(ctx, head_cur, head_q8, 1, ctx->logits);
    } else {
      flMatVec(&m->output, head_cur, head_q8, FL_TYPE_Q8_0, ctx->logits);
    }
    getT(&t1); ctx->stats.t_lmhead += (t1 - t0);
  }
  ctx->pos += B;
  return true;
}

bool flForward(flContext *ctx, const int32_t *tokens, uint32_t n_tokens) {
  if (!ctx || !tokens || n_tokens == 0) return false;
  if (ctx->pos + n_tokens >= ctx->max_ctx) {
    fprintf(stderr, "fast_llama: context limit (%u) reached\n", ctx->max_ctx);
    return false;
  }
  uint32_t off = 0;
  while (off < n_tokens) {
    uint32_t chunk = n_tokens - off;
    if (chunk > FL_MAX_BATCH) chunk = FL_MAX_BATCH;
    bool is_last = (off + chunk == n_tokens);
    fl__forward_batch_inner(ctx, tokens + off, chunk, is_last, false, false);
    off += chunk;
  }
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

  nnArenaReset(&ctx->arena);
  float *emb    = ctx->tmp_emb;
  float *e_norm = (float *)nnArenaAlloc(&ctx->arena, n_embd * sizeof(float));
  float *h_norm = (float *)nnArenaAlloc(&ctx->arena, hc_dim * sizeof(float));
  float *eh_in  = (float *)nnArenaAlloc(&ctx->arena, (size_t)hc * 2 * n_embd * sizeof(float));
  float *mtp_hc = ctx->tmp_res_hc;
  flBlockQ8_0 *eh_q8 = (flBlockQ8_0 *)nnArenaAlloc(&ctx->arena, (size_t)hc * (2 * n_embd / 32) * sizeof(flBlockQ8_0));

  const uint8_t *erow = (const uint8_t *)m->token_embd.data + (uint64_t)last_token * m->token_embd.row_bytes;
  flDequantRow(erow, m->token_embd.type, emb, n_embd);
  nnRmsNorm(emb, (const float *)L->nextn_enorm.data, e_norm, n_embd, hp->rms_eps);
  /* NOTE: MTP hnorm is a single RMS over ALL hc*n_embd elements */
  nnRmsNorm(ctx->last_res_hc, (const float *)L->nextn_hnorm.data, h_norm, hc_dim, hp->rms_eps);
  for (uint32_t s = 0; s < hc; s++) {
    float *ehs = eh_in + (size_t)s * (2 * n_embd);
    memcpy(ehs, e_norm, n_embd * sizeof(float));
    memcpy(ehs + n_embd, h_norm + s * n_embd, n_embd * sizeof(float));
    flQuantizeQ8_0(ehs, eh_q8 + (size_t)s * (2 * n_embd / 32), 2 * n_embd);
  }
  flMatMul(&L->nextn_eh_proj, eh_in, eh_q8, FL_TYPE_Q8_0, hc, mtp_hc);

  fl__forward_layer_token(ctx, L, hp->n_layer, ctx->pos > 0 ? ctx->pos - 1 : 0, last_token, true, mtp_hc, NULL);

  nnArenaReset(&ctx->arena);
  float *hc_scratch = (float *)nnArenaAlloc(&ctx->arena, (hc_dim * 4 + 4096) * sizeof(float));
  float *head_cur = (float *)nnArenaAlloc(&ctx->arena, n_embd * sizeof(float));
  flBlockQ8_0 *head_q8 = (flBlockQ8_0 *)nnArenaAlloc(&ctx->arena, (n_embd / 32) * sizeof(flBlockQ8_0));
  flHcMix(mtp_hc, &L->nextn_hc_head_norm, &L->nextn_hc_head_down, &L->nextn_hc_head_up,
          n_embd, hc, hp->hc_low_rank, hp->rms_eps, head_cur, NULL, hc_scratch);
  flQuantizeQ8_0(head_cur, head_q8, n_embd);
  /* Use fast Q4_0 draft LM head (286 MB vs 540 MB) — verification still uses exact Q8_0! */
  const flTensor *draft_lm = ctx->mtp_output_q4.data ? &ctx->mtp_output_q4 : &m->output;
  flMatVec(draft_lm, head_cur, head_q8, FL_TYPE_Q8_0, ctx->logits_draft);

  ctx->stats.mtp_drafts++;
  return flArgmax(ctx->logits_draft, hp->n_vocab);
}

int flMtpStep(flContext *ctx, int32_t t1, int32_t t_draft, const flSampleParams *sp, int32_t *out_tokens) {
  const flHparams *hp = &ctx->model->hp;
  if (ctx->pos + 2 >= ctx->max_ctx) {
    if (!flForward(ctx, &t1, 1)) return 0;
    out_tokens[0] = flSample(ctx->logits, hp->n_vocab, sp);
    return 1;
  }
  int32_t pair[2] = { t1, t_draft };
  fl__forward_batch_inner(ctx, pair, 2, false, true, true);
  int32_t verified = flSample(ctx->logits, hp->n_vocab, sp);
  out_tokens[0] = verified;
  if (verified == t_draft) {
    /* Accepted! Both tokens verified in ONE weight pass */
    ctx->stats.mtp_accepts++;
    out_tokens[1] = flSample(ctx->logits_draft, hp->n_vocab, sp);
    return 2;
  }
  /* Rejected! O(1) rollback from shadow states captured right after t1 */
  size_t ssm_bytes = (size_t)hp->ssm_dt_rank * hp->ssm_d_state * hp->ssm_d_state * sizeof(float);
  fl__RollbackCtx rctx = { .ctx = ctx, .n_layer = hp->n_layer, .ssm_bytes = ssm_bytes };
  nnPoolRun(fl__rollback_worker, &rctx);
  size_t conv_ch = (size_t)hp->ssm_n_group * hp->ssm_d_state * 2 + hp->ssm_d_inner;
  size_t conv_hist = (size_t)(hp->ssm_d_conv > 1 ? hp->ssm_d_conv - 1 : 3);
  for (uint32_t il = 0; il < hp->n_layer; il++) {
    if (ctx->conv_state[il] && ctx->conv_shadow[il]) {
      memcpy(ctx->conv_state[il], ctx->conv_shadow[il], conv_hist * conv_ch * sizeof(float));
      ctx->conv_head[il] = ctx->conv_head_shadow[il];
    }
  }
  size_t ple_hist = (size_t)(hp->ple_conv_kernel > 1 ? hp->ple_conv_kernel - 1 : 3) * hp->ple_ngram_size;
  size_t hc_dim = (size_t)hp->hc_mult * hp->n_embd;
  if (ctx->ple_conv_state && ctx->ple_conv_shadow) {
    memcpy(ctx->ple_conv_state, ctx->ple_conv_shadow, ple_hist * hc_dim * sizeof(float));
    ctx->ple_conv_head = ctx->ple_conv_head_shadow;
  }
  if (ctx->last_res_hc && ctx->last_res_hc_t0) {
    memcpy(ctx->last_res_hc, ctx->last_res_hc_t0, hc_dim * sizeof(float));
  }
  ctx->pos -= 1u;
  return 1;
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
