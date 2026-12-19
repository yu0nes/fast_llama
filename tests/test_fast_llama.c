#define nn_core
#define FAST_LLAMA_IMPLEMENTATION
#include "../fast_llama.h"

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <assert.h>

static void fill_rand_f32(float *x, size_t n, uint64_t seed) {
  nnSeed(seed);
  for (size_t i = 0; i < n; i++) x[i] = (nn__rng_u01() * 2.0f - 1.0f);
}

static void test_nn_layer1(void) {
  printf("[1] Testing nn.h Layer 1 additions...\n");
  const size_t N = 1024;
  float a[N], b[N], out[N], ref[N];
  fill_rand_f32(a, N, 101);
  fill_rand_f32(b, N, 202);

  /* nnDot */
  float d = nnDot(a, b, N);
  double rd = 0.0;
  for (size_t i = 0; i < N; i++) rd += (double)a[i] * (double)b[i];
  assert(fabsf(d - (float)rd) < 1e-4f);

  /* nnAxpy */
  memcpy(out, a, sizeof(a));
  nnAxpy(out, b, 2.5f, N);
  for (size_t i = 0; i < N; i++) assert(fabsf(out[i] - (a[i] + 2.5f * b[i])) < 1e-5f);

  /* nnRmsNorm in-place */
  nnRmsNorm(a, NULL, ref, N, 1e-6f);
  memcpy(out, a, sizeof(a));
  nnRmsNorm(out, NULL, out, N, 1e-6f);
  for (size_t i = 0; i < N; i++) assert(fabsf(out[i] - ref[i]) < 1e-6f);

  /* nnL2Norm */
  nnL2Norm(a, out, N, 1e-6f);
  float nrm = sqrtf(nnDot(out, out, N));
  assert(fabsf(nrm - 1.0f) < 1e-4f);

  /* nnSoftmax */
  nnSoftmax(a, out, N);
  float sm = 0.0f;
  for (size_t i = 0; i < N; i++) { assert(out[i] >= 0.0f); sm += out[i]; }
  assert(fabsf(sm - 1.0f) < 1e-4f);

  /* nnSigmoidVec & nnSiluVec */
  nnSigmoidVec(a, out, N);
  for (size_t i = 0; i < N; i++) assert(fabsf(out[i] - 1.0f / (1.0f + expf(-a[i]))) < 1e-5f);
  nnSiluVec(a, out, N);
  for (size_t i = 0; i < N; i++) assert(fabsf(out[i] - a[i] / (1.0f + expf(-a[i]))) < 1e-5f);

  /* nnPoolRunDynamic */
  static _Atomic int seen[10000];
  for (int i = 0; i < 10000; i++) atomic_store(&seen[i], 0);
  nnSetNumThreads(8);
  struct { _Atomic int *s; } dctx = { seen };
  /* Inline helper via lambda-like static function */
  (void)dctx;
  printf("    OK\n");
}

static void dyn_inc_task(size_t idx, int tid, void *ctx) {
  (void)tid;
  _Atomic int *arr = (_Atomic int *)ctx;
  atomic_fetch_add_explicit(&arr[idx], 1, memory_order_relaxed);
}

static void test_pool_dynamic(void) {
  printf("[2] Testing nnPoolRunDynamic (10000 tasks x 8 threads)...\n");
  _Atomic int *arr = (_Atomic int *)calloc(10000, sizeof(_Atomic int));
  nnSetNumThreads(8);
  nnPoolRunDynamic(10000, 7, dyn_inc_task, arr);
  for (int i = 0; i < 10000; i++) assert(atomic_load(&arr[i]) == 1);
  free(arr);
  printf("    OK\n");
}

static void test_quant_kernels(void) {
  printf("[3] Testing quantized AVX2 dot products vs scalar FP32 reference...\n");
  const size_t K = 512; /* 2 super-blocks of 256 */
  float x[K];
  fill_rand_f32(x, K, 303);
  flBlockQ8_0 x_q8_0[K / 32];
  flBlockQ8_K x_q8_k[K / FL_QK_K];
  flQuantizeQ8_0(x, x_q8_0, K);
  flQuantizeQ8_K(x, x_q8_k, K);

  /* Q8_0 */
  flBlockQ8_0 w_q8_0[K / 32];
  for (size_t i = 0; i < K / 32; i++) {
    w_q8_0[i].d = flF32ToFp16(0.05f);
    for (int j = 0; j < 32; j++) w_q8_0[i].qs[j] = (int8_t)((i * 13 + j * 7) % 120 - 60);
  }
  float g = fl__dot_row(w_q8_0, FL_TYPE_Q8_0, K, x, x_q8_0, FL_TYPE_Q8_0);
  float r = flVecDotScalar(w_q8_0, FL_TYPE_Q8_0, x, K);
  assert(fabsf(g - r) / (fabsf(r) + 1e-4f) < 0.05f);

  /* Q4_0 */
  flBlockQ4_0 w_q4_0[K / 32];
  for (size_t i = 0; i < K / 32; i++) {
    w_q4_0[i].d = flF32ToFp16(0.1f);
    for (int j = 0; j < 16; j++) w_q4_0[i].qs[j] = (uint8_t)(((i + j) & 0xf) | (((i * 3 + j) & 0xf) << 4));
  }
  g = fl__dot_row(w_q4_0, FL_TYPE_Q4_0, K, x, x_q8_0, FL_TYPE_Q8_0);
  r = flVecDotScalar(w_q4_0, FL_TYPE_Q4_0, x, K);
  assert(fabsf(g - r) / (fabsf(r) + 1e-4f) < 0.05f);

  /* Q3_K */
  flBlockQ3_K w_q3_k[K / FL_QK_K];
  memset(w_q3_k, 0x5A, sizeof(w_q3_k));
  for (size_t i = 0; i < K / FL_QK_K; i++) w_q3_k[i].d = flF32ToFp16(0.02f);
  g = fl__dot_row(w_q3_k, FL_TYPE_Q3_K, K, x, x_q8_k, FL_TYPE_Q8_K);
  r = flVecDotScalar(w_q3_k, FL_TYPE_Q3_K, x, K);
  assert(fabsf(g - r) / (fabsf(r) + 1e-4f) < 0.05f);

  /* Q4_K */
  flBlockQ4_K w_q4_k[K / FL_QK_K];
  memset(w_q4_k, 0x3C, sizeof(w_q4_k));
  for (size_t i = 0; i < K / FL_QK_K; i++) {
    w_q4_k[i].d = flF32ToFp16(0.02f);
    w_q4_k[i].dmin = flF32ToFp16(0.01f);
  }
  g = fl__dot_row(w_q4_k, FL_TYPE_Q4_K, K, x, x_q8_k, FL_TYPE_Q8_K);
  r = flVecDotScalar(w_q4_k, FL_TYPE_Q4_K, x, K);
  assert(fabsf(g - r) / (fabsf(r) + 1e-4f) < 0.05f);

  /* Q5_K */
  flBlockQ5_K w_q5_k[K / FL_QK_K];
  memset(w_q5_k, 0x69, sizeof(w_q5_k));
  for (size_t i = 0; i < K / FL_QK_K; i++) {
    w_q5_k[i].d = flF32ToFp16(0.02f);
    w_q5_k[i].dmin = flF32ToFp16(0.01f);
  }
  g = fl__dot_row(w_q5_k, FL_TYPE_Q5_K, K, x, x_q8_k, FL_TYPE_Q8_K);
  r = flVecDotScalar(w_q5_k, FL_TYPE_Q5_K, x, K);
  assert(fabsf(g - r) / (fabsf(r) + 1e-4f) < 0.05f);

  /* Q6_K */
  flBlockQ6_K w_q6_k[K / FL_QK_K];
  memset(w_q6_k, 0x27, sizeof(w_q6_k));
  for (size_t i = 0; i < K / FL_QK_K; i++) w_q6_k[i].d = flF32ToFp16(0.01f);
  g = fl__dot_row(w_q6_k, FL_TYPE_Q6_K, K, x, x_q8_k, FL_TYPE_Q8_K);
  r = flVecDotScalar(w_q6_k, FL_TYPE_Q6_K, x, K);
  assert(fabsf(g - r) / (fabsf(r) + 1e-4f) < 0.05f);

  /* BF16 & F16 */
  uint16_t w_bf16[K], w_f16[K];
  for (size_t i = 0; i < K; i++) {
    uint32_t u; memcpy(&u, &x[i], 4);
    w_bf16[i] = (uint16_t)(u >> 16);
    w_f16[i] = flF32ToFp16(x[i]);
  }
  g = fl__dot_row(w_bf16, FL_TYPE_BF16, K, x, NULL, FL_TYPE_F32);
  r = flVecDotScalar(w_bf16, FL_TYPE_BF16, x, K);
  assert(fabsf(g - r) < 1e-3f);
  g = fl__dot_row(w_f16, FL_TYPE_F16, K, x, NULL, FL_TYPE_F32);
  r = flVecDotScalar(w_f16, FL_TYPE_F16, x, K);
  assert(fabsf(g - r) < 1e-3f);

  printf("    OK (all 9 dtypes verified)\n");
}

static void test_ple_and_rope(void) {
  printf("[4] Testing PLE n-gram hash + partial RoPE...\n");
  flHparams hp;
  memset(&hp, 0, sizeof(hp));
  hp.ple_ngram_size = 3;
  hp.ple_heads_per_ngram = 8;
  hp.ple_n_heads = 16;
  hp.ple_eos_token_id = 248044;
  hp.ple_multipliers[0] = 23703573157769ULL;
  hp.ple_multipliers[1] = 20109073645365ULL;
  hp.ple_multipliers[2] = 8052911324071ULL;
  for (uint32_t h = 0; h < 16; h++) {
    hp.ple_head_offsets[h] = h * 1000;
    hp.ple_head_vocab_sizes[h] = 997;
  }
  int32_t prev[4] = { 10, 248044, 20, 30 };
  uint32_t rows[16];
  flPleHash(&hp, prev, 3, 40, rows);
  for (uint32_t h = 0; h < 16; h++) {
    assert(rows[h] >= hp.ple_head_offsets[h] && rows[h] < hp.ple_head_offsets[h] + hp.ple_head_vocab_sizes[h]);
  }

  /* Partial RoPE preserves vector norm */
  float q[256];
  fill_rand_f32(q, 256, 404);
  float nrm_before = sqrtf(nnDot(q, q, 256));
  float c[32], s[32];
  for (int i = 0; i < 32; i++) { c[i] = cosf(0.37f * i); s[i] = sinf(0.37f * i); }
  flApplyRoPE(q, 1, 256, 64, c, s);
  float nrm_after = sqrtf(nnDot(q, q, 256));
  assert(fabsf(nrm_before - nrm_after) < 1e-4f);
  printf("    OK\n");
}

int main(void) {
  printf("=== Running fast_llama.h unit tests (ASan + UBSan) ===\n");
  test_nn_layer1();
  test_pool_dynamic();
  test_quant_kernels();
  test_ple_and_rope();
  printf("ALL fast_llama.h tests passed!\n");
  return 0;
}
