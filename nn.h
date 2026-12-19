#ifndef NN
#define NN

#if defined(__linux__) && !defined(_GNU_SOURCE)
  #define _GNU_SOURCE
#endif

#include <cblas.h>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>
#include <stddef.h>
#include <stdbool.h>
#include <math.h>
#include <assert.h>
#include <stdio.h>
#include <time.h>
#include <pthread.h>
#include <stdatomic.h>
#include <unistd.h>
#ifdef __linux__
  #include <sched.h>
  #include <sys/mman.h>
#endif
#if defined(__AVX2__) || defined(__SSE2__)
  #include <immintrin.h>
#endif

#ifdef NN_DOUBLE
  typedef double nn_real;
  #define NN_CBLAS_GEMM cblas_dgemm
  #define NN_CBLAS_GEMV cblas_dgemv
  #define NN_CBLAS_AXPY cblas_daxpy
  #define NN_CBLAS_SCAL cblas_dscal
  #define NN_EXP(x)     exp(x)
  #define NN_SQRT(x)    sqrt(x)
  #define NN_LOG(x)     log(x)
  #define NN_FABS(x)    fabs(x)
  #define NN_REAL_C(x)  (x)
#else
  typedef float nn_real;
  #define NN_CBLAS_GEMM cblas_sgemm
  #define NN_CBLAS_GEMV cblas_sgemv
  #define NN_CBLAS_AXPY cblas_saxpy
  #define NN_CBLAS_SCAL cblas_sscal
  #define NN_EXP(x)     expf(x)
  #define NN_SQRT(x)    sqrtf(x)
  #define NN_LOG(x)     logf(x)
  #define NN_FABS(x)    fabsf(x)
  #define NN_REAL_C(x)  (x##f)
#endif

#define mat_at(m, i, j) (m).s[(j) + (i) * ((m).stride)]
#define nnInput(nn)     (nn).acts[0]
#define nnOutput(nn)    (nn).acts[(nn).l]

typedef struct {
  size_t rows, cols, stride;
  nn_real *s;
} Mat;

typedef enum {
  NN_ACT_SIGMOID = 0,
  NN_ACT_RELU    = 1,
  NN_ACT_SILU    = 2,
  NN_ACT_GELU    = 3,
} nnAct;

typedef enum {
  NN_LOSS_MSE        = 0,
  NN_LOSS_SOFTMAX_CE = 1,
} nnLoss;

// ---- Layer 1: Reusable CPU Foundation Primitives ----

// 64-byte aligned zero-initialized allocation (with MADV_HUGEPAGE on Linux for >=2 MiB)
void *nnAllocAligned(size_t bytes);

// Zero-malloc bump allocator for static execution arenas
typedef struct {
  uint8_t *base;
  size_t cap;
  size_t off;
} nnArena;

nnArena nnArenaInit(size_t bytes);
void   *nnArenaAlloc(nnArena *a, size_t bytes);
void    nnArenaReset(nnArena *a);
void    nnArenaFree(nnArena *a);

// Persistent physical-core pinned thread pool
typedef void (*nnTaskFn)(int tid, int nthreads, void *ctx);
typedef void (*nnRangeTaskFn)(size_t task_idx, int tid, void *ctx);
void nnPoolRun(nnTaskFn fn, void *ctx);
void nnPoolRunDynamic(size_t n_tasks, size_t chunk, nnRangeTaskFn fn, void *ctx);
void nnPoolSetSpinIters(int iters); // default 20000
void nnSetNumThreads(int n); // 0 = auto (physical cores), >=1 = explicit
int  nnGetNumThreads(void);

// BLAS / AVX2+FMA compute primitives (LLM foundation)
void   nnGemm(bool transA, bool transB, size_t M, size_t N, size_t K,
              nn_real alpha, const nn_real *A, size_t lda,
              const nn_real *B, size_t ldb,
              nn_real beta, nn_real *C, size_t ldc);
// y[i] = dot(W[i, :], x) + (bias ? bias[i] : 0), W is row-major [M_out, K_in]
void   nnGemvNT(size_t M_out, size_t K_in,
                const nn_real *W, size_t ldw,
                const nn_real *x, const nn_real *bias, nn_real *y);
// Single-pass RMSNorm (safe for in-place out == x): out[i] = x[i] * rsqrt(mean(x^2) + eps) * (gamma ? gamma[i] : 1)
void   nnRmsNorm(const nn_real *x, const nn_real * __restrict gamma, nn_real *out, size_t n, nn_real eps);
// Fused SwiGLU elementwise: out[i] = silu(gate[i]) * up[i]
void   nnSiluMul(const nn_real *gate, const nn_real *up, nn_real *out, size_t n);
// Additional AVX2+FMA vector math primitives (safe for in-place out == x where applicable)
nn_real nnDot(const nn_real *a, const nn_real *b, size_t n);
void    nnAxpy(nn_real *y, const nn_real *x, nn_real a, size_t n);
void    nnL2Norm(const nn_real *x, nn_real *out, size_t n, nn_real eps);
void    nnSoftmax(const nn_real *x, nn_real *out, size_t n);
void    nnSigmoidVec(const nn_real *x, nn_real *out, size_t n);
void    nnSiluVec(const nn_real *x, nn_real *out, size_t n);
static inline float nnSoftplusf(float x) {
  return x > 20.0f ? x : log1pf(expf(x));
}
// Numerically stable 2-pass Softmax+Cross-Entropy from sparse int32 targets.
// Returns total unnormalized loss. If dlogits != NULL, writes (prob - onehot) * grad_scale.
double nnSoftmaxCrossEntropySparse(const nn_real *logits, size_t ldl,
                                   const int32_t *targets,
                                   nn_real *dlogits, size_t ldd,
                                   size_t rows, size_t vocab, nn_real grad_scale);

// ---- Layer 2: High-Speed MLP Engine ----

struct nn__Workspace;

typedef struct {
  size_t l;              // number of weight layers (= len(arch) - 1)
  nn_real *param_data;   // flat contiguous 64B-aligned parameter arena (weights + biases)
  size_t param_count;    // exact number of scalar parameters
  size_t param_padded;   // padded arena length (64B-aligned per matrix/bias)
  Mat *weights;
  Mat *biases;
  Mat *acts;
  nnAct act;
  nnLoss loss;
  struct nn__Workspace *ws;
} nNet;

// Matrix helpers
Mat    matAlloc(size_t rows, size_t cols);
void   matFree(Mat m);
Mat    matRow(Mat m, size_t i);
Mat    matSlice(Mat m, size_t n, size_t i);
void   matProd(Mat dest, Mat a, Mat b); // dest = a * b (BLAS)
void   matFill(Mat m, nn_real x);
void   matRand(Mat a, nn_real min, nn_real max);
void   matSig(Mat m);
void   matCopy(Mat dst, Mat src);
size_t matArgmax(Mat row);

// Network lifecycle & utilities
nNet   nnAlloc(size_t *layers, size_t l);
nNet   nnAllocEx(size_t *layers, size_t l, nnAct act, nnLoss loss);
void   nnFree(nNet nn);
void   nnRand(nNet n);
void   nnNull(nNet nn);
void   nnSeed(uint64_t seed);
void   getT(double *ss);

// Forward & loss
void   nnForward(nNet n);
void   nnForwardBatch(nNet nn, Mat in, Mat out);
double nnCost(nNet n, Mat in, Mat out);

// Backprop & optimizers
double nnBackprop(nNet nn, nNet ng, Mat in, Mat out);
double nnStocBackprop(nNet nn, nNet ng, Mat data, size_t batch, size_t iter);
void   nnLearn(nNet nn, nNet ng, double r);
void   nnAdamWLearn(nNet nn, nNet ng, nNet v, nNet m,
                    double b1, double b2, double r, double eps, double weight_decay, int iter);
void   nnAdamLearn(nNet nn, nNet ng, nNet v, nNet m,
                   double b1, double b2, double r, double eps, int iter);

// Fused backprop + Adam/AdamW (eliminates separate ng allocation & intermediate DRAM traffic)
double nnStepAdamW(nNet nn, nNet v, nNet m, Mat in, Mat out,
                   double b1, double b2, double r, double eps, double weight_decay, int iter);
double nnStepAdam(nNet nn, nNet v, nNet m, Mat in, Mat out,
                  double b1, double b2, double r, double eps, int iter);
double nnStocStepAdamW(nNet nn, nNet v, nNet m, Mat data, size_t batch,
                       double b1, double b2, double r, double eps, double weight_decay, int iter);
double nnStocStepAdam(nNet nn, nNet v, nNet m, Mat data, size_t batch,
                      double b1, double b2, double r, double eps, int iter);

// Serialization (v2 + legacy v1 FP64 backward compatibility)
bool   nnSave(nNet nn, FILE *out);
bool   nnLoad(FILE *in, nNet *out);

#endif // !NN

#if defined(nn_core) && !defined(NN_IMPLEMENTATION)
#define NN_IMPLEMENTATION

#define NN_MAGIC_V1    "nn.h.mat"
#define NN_MAGIC_V2    "nn.h.m2"
#define NN_MAX_LAYERS  1024
#define NN_MAX_WIDTH   (1u << 20)
#define NN_MAX_THREADS 64

#ifdef NN_DOUBLE
  #define NN_ALIGN_ELEMS 8u
  #define NN_PAD(cols)   (((cols) + 7u) & ~(size_t)7u)
#else
  #define NN_ALIGN_ELEMS 16u
  #define NN_PAD(cols)   (((cols) + 15u) & ~(size_t)15u)
#endif

// ---- Aligned Allocation & Bump Arena ----

void *nnAllocAligned(size_t bytes) {
  if (bytes < 64) bytes = 64;
  bytes = (bytes + 63u) & ~(size_t)63u;
  void *p = NULL;
  int rc = posix_memalign(&p, 64, bytes);
  assert(rc == 0 && p != NULL);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
  if (bytes >= 2u * 1024u * 1024u) {
    (void)madvise(p, bytes, MADV_HUGEPAGE);
  }
#endif
  memset(p, 0, bytes);
  return p;
}

nnArena nnArenaInit(size_t bytes) {
  nnArena a;
  if (bytes < 64) bytes = 64;
  bytes = (bytes + 63u) & ~(size_t)63u;
  a.base = (uint8_t *)nnAllocAligned(bytes);
  a.cap = bytes;
  a.off = 0;
  return a;
}

void *nnArenaAlloc(nnArena *a, size_t bytes) {
  size_t aligned = (bytes + 63u) & ~(size_t)63u;
  assert(a->off + aligned <= a->cap);
  void *p = a->base + a->off;
  a->off += aligned;
  return p;
}

void nnArenaReset(nnArena *a) {
  a->off = 0;
}

void nnArenaFree(nnArena *a) {
  free(a->base);
  a->base = NULL;
  a->cap = 0;
  a->off = 0;
}

// ---- Timing ----

void getT(double *ss) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  *ss = ts.tv_sec + ts.tv_nsec / 1000000000.0;
}

// ---- Fast PRNG (xoshiro256**) ----

static uint64_t nn__rng_s[4];
static bool nn__rng_seeded = false;

static inline uint64_t nn__splitmix64(uint64_t *x) {
  uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

void nnSeed(uint64_t seed) {
  uint64_t z = seed;
  nn__rng_s[0] = nn__splitmix64(&z);
  nn__rng_s[1] = nn__splitmix64(&z);
  nn__rng_s[2] = nn__splitmix64(&z);
  nn__rng_s[3] = nn__splitmix64(&z);
  nn__rng_seeded = true;
}

static inline void nn__rng_ensure(void) {
  if (!nn__rng_seeded) {
    uint64_t s = ((uint64_t)(unsigned)rand() << 32) ^ (uint64_t)(unsigned)rand() ^ 0x9e3779b97f4a7c15ULL;
    nnSeed(s);
  }
}

static inline uint64_t nn__rotl(uint64_t x, int k) {
  return (x << k) | (x >> (64 - k));
}

static inline uint64_t nn__rng_next(void) {
  nn__rng_ensure();
  const uint64_t res = nn__rotl(nn__rng_s[1] * 5, 7) * 9;
  const uint64_t t = nn__rng_s[1] << 17;
  nn__rng_s[2] ^= nn__rng_s[0];
  nn__rng_s[3] ^= nn__rng_s[1];
  nn__rng_s[1] ^= nn__rng_s[2];
  nn__rng_s[0] ^= nn__rng_s[3];
  nn__rng_s[2] ^= t;
  nn__rng_s[3] = nn__rotl(nn__rng_s[3], 45);
  return res;
}

static inline nn_real nn__rng_u01(void) {
#ifdef NN_DOUBLE
  return (double)(nn__rng_next() >> 11) * (1.0 / 9007199254740992.0);
#else
  return (float)(nn__rng_next() >> 40) * (1.0f / 16777216.0f);
#endif
}

// ---- Persistent Physical-Core Pinned Thread Pool ----

typedef struct {
  _Alignas(64) _Atomic uint64_t done_gen;
} nn__WorkerSlot;

static int nn__phys_cpus[NN_MAX_THREADS];
static int nn__phys_count = 0;
static int nn__ordered_cpus[NN_MAX_THREADS];
static int nn__ordered_count = 0;

static struct {
  // Read-mostly dispatch cache line
  _Alignas(64) nnTaskFn fn;
  void *ctx;
  int n_threads;
  _Atomic uint64_t gen;

  // Cold lifecycle / sleep cache line
  _Alignas(64) pthread_t *threads;
  int requested; // 0 = auto, >=1 = explicit
  bool started;
  bool atexit_reg;
  _Atomic int sleeping;
  _Atomic int spin_iters;
  _Atomic bool shutdown;
  pthread_mutex_t mu;
  pthread_cond_t cv;

  // Per-worker cache-line-isolated completion flags (zero atomic RMW contention)
  nn__WorkerSlot slots[NN_MAX_THREADS];
} nn__pool = {
  .spin_iters = 20000,
  .mu = PTHREAD_MUTEX_INITIALIZER,
  .cv = PTHREAD_COND_INITIALIZER,
};

static inline void nn__cpu_pause(void) {
#if defined(__x86_64__) || defined(__i386__)
  _mm_pause();
#endif
}

static inline void nn__split_aligned(size_t n, int tid, int nt, size_t align,
                                     size_t *lo_out, size_t *hi_out) {
  if (align <= 1 || n < align) {
    *lo_out = (n * (size_t)tid) / (size_t)nt;
    *hi_out = (n * (size_t)(tid + 1)) / (size_t)nt;
    return;
  }
  size_t blocks = (n + align - 1u) / align;
  size_t b0 = (blocks * (size_t)tid) / (size_t)nt;
  size_t b1 = (blocks * (size_t)(tid + 1)) / (size_t)nt;
  size_t lo = b0 * align;
  size_t hi = b1 * align;
  if (lo > n) lo = n;
  if (hi > n) hi = n;
  *lo_out = lo;
  *hi_out = hi;
}

static int nn__detect_physical_cores(void) {
  nn__phys_count = 0;
  nn__ordered_count = 0;
#ifdef __linux__
  int pkgs[256], cores[256], count = 0;
  int smt_cpus[NN_MAX_THREADS], smt_count = 0;
  for (int cpu = 0; cpu < 256; cpu++) {
    char p_path[128], c_path[128];
    snprintf(p_path, sizeof(p_path), "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", cpu);
    snprintf(c_path, sizeof(c_path), "/sys/devices/system/cpu/cpu%d/topology/core_id", cpu);
    FILE *fp = fopen(p_path, "r");
    FILE *fc = fopen(c_path, "r");
    if (!fp || !fc) {
      if (fp) fclose(fp);
      if (fc) fclose(fc);
      continue;
    }
    int pkg = -1, core = -1;
    int ok = (fscanf(fp, "%d", &pkg) == 1) && (fscanf(fc, "%d", &core) == 1);
    fclose(fp);
    fclose(fc);
    if (!ok) continue;
    bool seen = false;
    for (int i = 0; i < count; i++) {
      if (pkgs[i] == pkg && cores[i] == core) { seen = true; break; }
    }
    if (!seen && count < NN_MAX_THREADS) {
      pkgs[count] = pkg;
      cores[count] = core;
      nn__phys_cpus[count] = cpu;
      count++;
    } else if (seen && smt_count < NN_MAX_THREADS) {
      smt_cpus[smt_count++] = cpu;
    }
  }
  nn__phys_count = count;
  for (int i = 0; i < count && nn__ordered_count < NN_MAX_THREADS; i++) {
    nn__ordered_cpus[nn__ordered_count++] = nn__phys_cpus[i];
  }
  for (int i = 0; i < smt_count && nn__ordered_count < NN_MAX_THREADS; i++) {
    nn__ordered_cpus[nn__ordered_count++] = smt_cpus[i];
  }
#endif

  const char *env = getenv("NN_NUM_THREADS");
  if (env && env[0]) {
    int v = atoi(env);
    if (v >= 1) return v > NN_MAX_THREADS ? NN_MAX_THREADS : v;
  }
  if (nn__phys_count >= 1) return nn__phys_count;

  long onln = sysconf(_SC_NPROCESSORS_ONLN);
  if (onln < 1) onln = 1;
  if (onln > NN_MAX_THREADS) onln = NN_MAX_THREADS;
  return (int)onln;
}

static void nn__pin_thread(int tid) {
#if defined(__linux__) && defined(_GNU_SOURCE)
  const char *np = getenv("NN_NO_PIN");
  if (np && np[0] == '1') return;
  cpu_set_t set;
  CPU_ZERO(&set);
  if (nn__ordered_count > 0) {
    CPU_SET(nn__ordered_cpus[tid % nn__ordered_count], &set);
  } else if (nn__phys_count > 0) {
    CPU_SET(nn__phys_cpus[tid % nn__phys_count], &set);
  } else {
    return;
  }
  (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
  (void)tid;
#endif
}

static void *nn__worker_main(void *arg) {
  int tid = (int)(intptr_t)arg;
  nn__pin_thread(tid);
  uint64_t my_gen = 0;
  for (;;) {
    bool wake = false;
    int max_spin = atomic_load_explicit(&nn__pool.spin_iters, memory_order_relaxed);
    for (int spin = 0; spin < max_spin; spin++) {
      if (atomic_load_explicit(&nn__pool.gen, memory_order_acquire) != my_gen ||
          atomic_load_explicit(&nn__pool.shutdown, memory_order_acquire)) {
        wake = true;
        break;
      }
      nn__cpu_pause();
    }
    if (!wake) {
      pthread_mutex_lock(&nn__pool.mu);
      atomic_fetch_add_explicit(&nn__pool.sleeping, 1, memory_order_seq_cst);
      while (atomic_load_explicit(&nn__pool.gen, memory_order_seq_cst) == my_gen &&
             !atomic_load_explicit(&nn__pool.shutdown, memory_order_seq_cst)) {
        pthread_cond_wait(&nn__pool.cv, &nn__pool.mu);
      }
      atomic_fetch_sub_explicit(&nn__pool.sleeping, 1, memory_order_relaxed);
      pthread_mutex_unlock(&nn__pool.mu);
    }
    if (atomic_load_explicit(&nn__pool.shutdown, memory_order_acquire)) break;
    uint64_t g = atomic_load_explicit(&nn__pool.gen, memory_order_acquire);
    if (g != my_gen) {
      my_gen = g;
      nnTaskFn fn = nn__pool.fn;
      void *ctx = nn__pool.ctx;
      fn(tid, nn__pool.n_threads, ctx);
      atomic_store_explicit(&nn__pool.slots[tid].done_gen, my_gen, memory_order_release);
    }
  }
  return NULL;
}

static void nn__pool_shutdown(void) {
  if (!nn__pool.started) return;
  if (nn__pool.n_threads > 1 && nn__pool.threads) {
    pthread_mutex_lock(&nn__pool.mu);
    atomic_store_explicit(&nn__pool.shutdown, true, memory_order_seq_cst);
    pthread_cond_broadcast(&nn__pool.cv);
    pthread_mutex_unlock(&nn__pool.mu);
    for (int i = 0; i < nn__pool.n_threads - 1; i++) {
      pthread_join(nn__pool.threads[i], NULL);
    }
    free(nn__pool.threads);
    nn__pool.threads = NULL;
  }
  atomic_store_explicit(&nn__pool.shutdown, false, memory_order_relaxed);
  atomic_store_explicit(&nn__pool.gen, 0, memory_order_relaxed);
  atomic_store_explicit(&nn__pool.sleeping, 0, memory_order_relaxed);
  for (int i = 0; i < NN_MAX_THREADS; i++) {
    atomic_store_explicit(&nn__pool.slots[i].done_gen, 0, memory_order_relaxed);
  }
  nn__pool.started = false;
}

static void nn__pool_ensure(void) {
  if (nn__pool.started) return;
  openblas_set_num_threads(1);
  int detected = nn__detect_physical_cores();
  int target = nn__pool.requested > 0 ? nn__pool.requested : detected;
  if (target < 1) target = 1;
  if (target > NN_MAX_THREADS) target = NN_MAX_THREADS;
  nn__pool.n_threads = target;
  atomic_store_explicit(&nn__pool.shutdown, false, memory_order_relaxed);
  atomic_store_explicit(&nn__pool.gen, 0, memory_order_relaxed);
  atomic_store_explicit(&nn__pool.sleeping, 0, memory_order_relaxed);
  for (int i = 0; i < NN_MAX_THREADS; i++) {
    atomic_store_explicit(&nn__pool.slots[i].done_gen, 0, memory_order_relaxed);
  }
  if (target > 1) {
    nn__pin_thread(0);
    nn__pool.threads = (pthread_t *)malloc((size_t)(target - 1) * sizeof(pthread_t));
    assert(nn__pool.threads != NULL);
    for (int i = 1; i < target; i++) {
      int rc = pthread_create(&nn__pool.threads[i - 1], NULL, nn__worker_main, (void *)(intptr_t)i);
      assert(rc == 0);
    }
  }
  nn__pool.started = true;
  if (!nn__pool.atexit_reg) {
    atexit(nn__pool_shutdown);
    nn__pool.atexit_reg = true;
  }
}

void nnSetNumThreads(int n) {
  if (n < 0) n = 0;
  if (n > NN_MAX_THREADS) n = NN_MAX_THREADS;
  int detected = nn__detect_physical_cores();
  int resolved = n > 0 ? n : detected;
  if (nn__pool.started && nn__pool.n_threads == resolved) {
    nn__pool.requested = n;
    return;
  }
  if (nn__pool.started) nn__pool_shutdown();
  nn__pool.requested = n;
  nn__pool_ensure();
}

int nnGetNumThreads(void) {
  nn__pool_ensure();
  return nn__pool.n_threads;
}

void nnPoolRun(nnTaskFn fn, void *ctx) {
  nn__pool_ensure();
  int nt = nn__pool.n_threads;
  if (nt <= 1) {
    fn(0, 1, ctx);
    return;
  }
  nn__pool.fn = fn;
  nn__pool.ctx = ctx;
  uint64_t g = atomic_fetch_add_explicit(&nn__pool.gen, 1, memory_order_seq_cst) + 1;
  if (atomic_load_explicit(&nn__pool.sleeping, memory_order_seq_cst) > 0) {
    pthread_mutex_lock(&nn__pool.mu);
    pthread_cond_broadcast(&nn__pool.cv);
    pthread_mutex_unlock(&nn__pool.mu);
  }
  fn(0, nt, ctx);
  for (int i = 1; i < nt; i++) {
    while (atomic_load_explicit(&nn__pool.slots[i].done_gen, memory_order_acquire) != g) {
      nn__cpu_pause();
    }
  }
}

void nnPoolSetSpinIters(int iters) {
  if (iters < 0) iters = 0;
  atomic_store_explicit(&nn__pool.spin_iters, iters, memory_order_relaxed);
}

struct nn__DynCtx {
  _Alignas(64) _Atomic size_t cursor;
  size_t n_tasks;
  size_t chunk;
  nnRangeTaskFn fn;
  void *user_ctx;
};

static void nn__dyn_worker(int tid, int nt, void *vctx) {
  (void)nt;
  struct nn__DynCtx *c = (struct nn__DynCtx *)vctx;
  for (;;) {
    size_t start = atomic_fetch_add_explicit(&c->cursor, c->chunk, memory_order_relaxed);
    if (start >= c->n_tasks) break;
    size_t end = start + c->chunk;
    if (end > c->n_tasks) end = c->n_tasks;
    for (size_t i = start; i < end; i++) {
      c->fn(i, tid, c->user_ctx);
    }
  }
}

void nnPoolRunDynamic(size_t n_tasks, size_t chunk, nnRangeTaskFn fn, void *ctx) {
  if (n_tasks == 0) return;
  if (chunk == 0) chunk = 1;
  nn__pool_ensure();
  if (n_tasks <= 1 || nn__pool.n_threads <= 1) {
    for (size_t i = 0; i < n_tasks; i++) fn(i, 0, ctx);
    return;
  }
  struct nn__DynCtx dc = {
    .cursor = 0,
    .n_tasks = n_tasks,
    .chunk = chunk,
    .fn = fn,
    .user_ctx = ctx,
  };
  nnPoolRun(nn__dyn_worker, &dc);
}

// ---- Activations & AVX2+FMA Vectorized Math ----

static inline bool nn__act_needs_z(nnAct act) {
  return act == NN_ACT_SILU || act == NN_ACT_GELU;
}

static inline nn_real nn__sig_scalar(nn_real a) {
  if (a < NN_REAL_C(-87.3)) return NN_REAL_C(0.0);
  if (a > NN_REAL_C(88.0)) return NN_REAL_C(1.0);
  return NN_REAL_C(1.0) / (NN_REAL_C(1.0) + NN_EXP(-a));
}

static inline nn_real nn__act_scalar(nn_real z, nnAct act) {
  if (act == NN_ACT_RELU) return z > NN_REAL_C(0.0) ? z : NN_REAL_C(0.0);
  if (act == NN_ACT_SIGMOID) return nn__sig_scalar(z);
  if (act == NN_ACT_SILU) return z * nn__sig_scalar(z);
  // GELU tanh approximation
  const nn_real k = NN_REAL_C(0.7978845608028654); // sqrt(2/pi)
  const nn_real c = NN_REAL_C(0.044715);
  nn_real u = k * (z + c * z * z * z);
  nn_real t = NN_REAL_C(2.0) * nn__sig_scalar(NN_REAL_C(2.0) * u) - NN_REAL_C(1.0);
  return NN_REAL_C(0.5) * z * (NN_REAL_C(1.0) + t);
}

static inline nn_real nn__dact_scalar(nn_real az, nnAct act) {
  if (act == NN_ACT_RELU) return az > NN_REAL_C(0.0) ? NN_REAL_C(1.0) : NN_REAL_C(0.0);
  if (act == NN_ACT_SIGMOID) return az * (NN_REAL_C(1.0) - az);
  if (act == NN_ACT_SILU) {
    nn_real s = nn__sig_scalar(az);
    return s * (NN_REAL_C(1.0) + az * (NN_REAL_C(1.0) - s));
  }
  const nn_real k = NN_REAL_C(0.7978845608028654);
  const nn_real c = NN_REAL_C(0.044715);
  nn_real z2 = az * az;
  nn_real u = k * (az + c * z2 * az);
  nn_real t = NN_REAL_C(2.0) * nn__sig_scalar(NN_REAL_C(2.0) * u) - NN_REAL_C(1.0);
  return NN_REAL_C(0.5) * (NN_REAL_C(1.0) + t) +
         NN_REAL_C(0.5) * az * (NN_REAL_C(1.0) - t * t) * k * (NN_REAL_C(1.0) + NN_REAL_C(3.0) * c * z2);
}

#if defined(__AVX2__) && defined(__FMA__) && !defined(NN_DOUBLE)
#define NN_USE_AVX2_F32 1

static inline __m256 nn__exp256_ps(__m256 x) {
  const __m256 lo = _mm256_set1_ps(-87.3f);
  const __m256 hi = _mm256_set1_ps(88.0f);
  x = _mm256_max_ps(_mm256_min_ps(x, hi), lo);

  const __m256 log2e  = _mm256_set1_ps(1.44269504088896341f);
  const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f);
  const __m256 ln2_lo = _mm256_set1_ps(1.428606765330187045e-6f);

  __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r = _mm256_fnmadd_ps(fx, ln2_lo, _mm256_fnmadd_ps(fx, ln2_hi, x));

  __m256 p = _mm256_set1_ps(1.0f / 720.0f);
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));

  __m256i ni = _mm256_cvtps_epi32(fx);
  ni = _mm256_max_epi32(_mm256_min_epi32(ni, _mm256_set1_epi32(127)), _mm256_set1_epi32(-126));
  __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23));
  return _mm256_mul_ps(p, pow2n);
}

static inline __m256 nn__sigmoid256_ps(__m256 z) {
  const __m256 one = _mm256_set1_ps(1.0f);
  __m256 t = _mm256_sub_ps(_mm256_setzero_ps(), z);
  return _mm256_div_ps(one, _mm256_add_ps(one, nn__exp256_ps(t)));
}

static inline __m256 nn__act256_ps(__m256 z, nnAct act) {
  if (act == NN_ACT_RELU) return _mm256_max_ps(z, _mm256_setzero_ps());
  if (act == NN_ACT_SIGMOID) return nn__sigmoid256_ps(z);
  if (act == NN_ACT_SILU) return _mm256_mul_ps(z, nn__sigmoid256_ps(z));
  const __m256 k = _mm256_set1_ps(0.7978845608028654f);
  const __m256 c = _mm256_set1_ps(0.044715f);
  const __m256 two = _mm256_set1_ps(2.0f);
  const __m256 half = _mm256_set1_ps(0.5f);
  __m256 z2 = _mm256_mul_ps(z, z);
  __m256 u = _mm256_mul_ps(k, _mm256_fmadd_ps(c, _mm256_mul_ps(z2, z), z));
  // 0.5 * z * (1 + tanh(u)) = z * sig(2 * u)
  return _mm256_mul_ps(z, nn__sigmoid256_ps(_mm256_mul_ps(two, u)));
  (void)half;
}

static inline __m256 nn__dact256_ps(__m256 az, nnAct act) {
  const __m256 one = _mm256_set1_ps(1.0f);
  if (act == NN_ACT_SIGMOID) {
    return _mm256_mul_ps(az, _mm256_sub_ps(one, az));
  }
  if (act == NN_ACT_SILU) {
    __m256 s = nn__sigmoid256_ps(az);
    return _mm256_mul_ps(s, _mm256_fmadd_ps(az, _mm256_sub_ps(one, s), one));
  }
  const __m256 k = _mm256_set1_ps(0.7978845608028654f);
  const __m256 c = _mm256_set1_ps(0.044715f);
  const __m256 c3 = _mm256_set1_ps(3.0f * 0.044715f);
  const __m256 two = _mm256_set1_ps(2.0f);
  const __m256 half = _mm256_set1_ps(0.5f);
  __m256 z2 = _mm256_mul_ps(az, az);
  __m256 u = _mm256_mul_ps(k, _mm256_fmadd_ps(c, _mm256_mul_ps(z2, az), az));
  __m256 sig2u = nn__sigmoid256_ps(_mm256_mul_ps(two, u));
  __m256 t = _mm256_fmsub_ps(two, sig2u, one);
  __m256 sech2 = _mm256_fnmadd_ps(t, t, one);
  __m256 du = _mm256_mul_ps(k, _mm256_fmadd_ps(c3, z2, one));
  return _mm256_fmadd_ps(_mm256_mul_ps(half, az), _mm256_mul_ps(sech2, du), sig2u);
}

static inline float nn__hsum256_ps(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  lo = _mm_add_ps(lo, hi);
  __m128 shuf = _mm_movehdup_ps(lo);
  __m128 sums = _mm_add_ps(lo, shuf);
  shuf = _mm_movehl_ps(shuf, sums);
  sums = _mm_add_ss(sums, shuf);
  return _mm_cvtss_f32(sums);
}

static inline float nn__hmax256_ps(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  lo = _mm_max_ps(lo, hi);
  __m128 shuf = _mm_movehdup_ps(lo);
  __m128 mx = _mm_max_ps(lo, shuf);
  shuf = _mm_movehl_ps(shuf, mx);
  mx = _mm_max_ss(mx, shuf);
  return _mm_cvtss_f32(mx);
}
#endif

static inline void nn__sig_vec(nn_real * __restrict x, size_t n) {
  size_t j = 0;
#ifdef NN_USE_AVX2_F32
  for (; j + 16 <= n; j += 16) {
    __m256 v0 = _mm256_loadu_ps(x + j);
    __m256 v1 = _mm256_loadu_ps(x + j + 8);
    _mm256_storeu_ps(x + j, nn__sigmoid256_ps(v0));
    _mm256_storeu_ps(x + j + 8, nn__sigmoid256_ps(v1));
  }
  for (; j + 8 <= n; j += 8) {
    _mm256_storeu_ps(x + j, nn__sigmoid256_ps(_mm256_loadu_ps(x + j)));
  }
#endif
  for (; j < n; j++) x[j] = nn__sig_scalar(x[j]);
}

void matSig(Mat m) {
  if (m.stride == m.cols) {
    nn__sig_vec(m.s, m.rows * m.cols);
    return;
  }
  for (size_t i = 0; i < m.rows; i++) nn__sig_vec(&mat_at(m, i, 0), m.cols);
}

static inline void nn__bias_act_inplace(nn_real * __restrict Z, size_t rows, size_t cols, size_t ldz,
                                        const nn_real * __restrict bias, nnAct act) {
#ifdef NN_USE_AVX2_F32
  for (size_t i = 0; i < rows; i++) {
    nn_real * __restrict r = Z + i * ldz;
    size_t j = 0;
    for (; j + 16 <= cols; j += 16) {
      __m256 v0 = _mm256_add_ps(_mm256_loadu_ps(r + j), _mm256_loadu_ps(bias + j));
      __m256 v1 = _mm256_add_ps(_mm256_loadu_ps(r + j + 8), _mm256_loadu_ps(bias + j + 8));
      _mm256_storeu_ps(r + j, nn__act256_ps(v0, act));
      _mm256_storeu_ps(r + j + 8, nn__act256_ps(v1, act));
    }
    for (; j + 8 <= cols; j += 8) {
      __m256 v = _mm256_add_ps(_mm256_loadu_ps(r + j), _mm256_loadu_ps(bias + j));
      _mm256_storeu_ps(r + j, nn__act256_ps(v, act));
    }
    for (; j < cols; j++) r[j] = nn__act_scalar(r[j] + bias[j], act);
  }
#else
  for (size_t i = 0; i < rows; i++) {
    nn_real * __restrict r = Z + i * ldz;
    for (size_t j = 0; j < cols; j++) r[j] = nn__act_scalar(r[j] + bias[j], act);
  }
#endif
}

// Writes pre-activation Z+b into Z_save and activated result into A (used by SiLU/GELU backprop)
static inline void nn__bias_act_save_z(const nn_real *Z_in, size_t ldz,
                                       nn_real * __restrict Z_save, size_t ldzs,
                                       nn_real *A_out, size_t lda,
                                       size_t rows, size_t cols,
                                       const nn_real * __restrict bias, nnAct act) {
#ifdef NN_USE_AVX2_F32
  for (size_t i = 0; i < rows; i++) {
    const nn_real *zi = Z_in + i * ldz;
    nn_real *zs = Z_save + i * ldzs;
    nn_real *ao = A_out + i * lda;
    size_t j = 0;
    for (; j + 16 <= cols; j += 16) {
      __m256 v0 = _mm256_add_ps(_mm256_loadu_ps(zi + j), _mm256_loadu_ps(bias + j));
      __m256 v1 = _mm256_add_ps(_mm256_loadu_ps(zi + j + 8), _mm256_loadu_ps(bias + j + 8));
      _mm256_storeu_ps(zs + j, v0);
      _mm256_storeu_ps(zs + j + 8, v1);
      _mm256_storeu_ps(ao + j, nn__act256_ps(v0, act));
      _mm256_storeu_ps(ao + j + 8, nn__act256_ps(v1, act));
    }
    for (; j + 8 <= cols; j += 8) {
      __m256 v = _mm256_add_ps(_mm256_loadu_ps(zi + j), _mm256_loadu_ps(bias + j));
      _mm256_storeu_ps(zs + j, v);
      _mm256_storeu_ps(ao + j, nn__act256_ps(v, act));
    }
    for (; j < cols; j++) {
      nn_real v = zi[j] + bias[j];
      zs[j] = v;
      ao[j] = nn__act_scalar(v, act);
    }
  }
#else
  for (size_t i = 0; i < rows; i++) {
    const nn_real *zi = Z_in + i * ldz;
    nn_real *zs = Z_save + i * ldzs;
    nn_real *ao = A_out + i * lda;
    for (size_t j = 0; j < cols; j++) {
      nn_real v = zi[j] + bias[j];
      zs[j] = v;
      ao[j] = nn__act_scalar(v, act);
    }
  }
#endif
}

static inline void nn__bias_softmax_inplace(nn_real * __restrict Z, size_t rows, size_t cols, size_t ldz,
                                            const nn_real * __restrict bias) {
  for (size_t i = 0; i < rows; i++) {
    nn_real * __restrict r = Z + i * ldz;
    nn_real mx = NN_REAL_C(-1e30);
    size_t j = 0;
#ifdef NN_USE_AVX2_F32
    if (cols >= 8) {
      __m256 vmax = _mm256_set1_ps(-1e30f);
      for (; j + 8 <= cols; j += 8) {
        __m256 v = _mm256_add_ps(_mm256_loadu_ps(r + j), _mm256_loadu_ps(bias + j));
        _mm256_storeu_ps(r + j, v);
        vmax = _mm256_max_ps(vmax, v);
      }
      mx = nn__hmax256_ps(vmax);
    }
#endif
    for (; j < cols; j++) {
      nn_real v = r[j] + bias[j];
      r[j] = v;
      if (v > mx) mx = v;
    }

    double sum = 0.0;
    j = 0;
#ifdef NN_USE_AVX2_F32
    if (cols >= 8) {
      __m256 vmx = _mm256_set1_ps(mx);
      __m256 vsum = _mm256_setzero_ps();
      for (; j + 8 <= cols; j += 8) {
        __m256 e = nn__exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(r + j), vmx));
        _mm256_storeu_ps(r + j, e);
        vsum = _mm256_add_ps(vsum, e);
      }
      sum = (double)nn__hsum256_ps(vsum);
    }
#endif
    for (; j < cols; j++) {
      nn_real e = NN_EXP(r[j] - mx);
      r[j] = e;
      sum += (double)e;
    }

    nn_real inv_s = (nn_real)(1.0 / sum);
    j = 0;
#ifdef NN_USE_AVX2_F32
    __m256 vinv = _mm256_set1_ps(inv_s);
    for (; j + 8 <= cols; j += 8) {
      _mm256_storeu_ps(r + j, _mm256_mul_ps(_mm256_loadu_ps(r + j), vinv));
    }
#endif
    for (; j < cols; j++) r[j] *= inv_s;
  }
}

// ---- Custom AVX2+FMA 6x16 Fused GEMM Microkernel (Zero-Packing Small/Skinny Fast Path) ----

#ifdef NN_USE_AVX2_F32
static inline void nn__sgemm_fused_avx2(const float * __restrict A, size_t lda,
                                        const float * __restrict B, size_t ldb,
                                        const float * __restrict bias,
                                        float * __restrict C, size_t ldc,
                                        float * __restrict Z_save, size_t ldzs,
                                        size_t M, size_t N, size_t K,
                                        nnAct act, bool do_act) {
  size_t j = 0;
  for (; j + 16 <= N; j += 16) {
    __m256 vb0 = bias ? _mm256_loadu_ps(bias + j) : _mm256_setzero_ps();
    __m256 vb1 = bias ? _mm256_loadu_ps(bias + j + 8) : _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 6 <= M; i += 6) {
      __m256 c00 = vb0, c01 = vb1;
      __m256 c10 = vb0, c11 = vb1;
      __m256 c20 = vb0, c21 = vb1;
      __m256 c30 = vb0, c31 = vb1;
      __m256 c40 = vb0, c41 = vb1;
      __m256 c50 = vb0, c51 = vb1;
      const float *a0 = A + (i + 0) * lda;
      const float *a1 = A + (i + 1) * lda;
      const float *a2 = A + (i + 2) * lda;
      const float *a3 = A + (i + 3) * lda;
      const float *a4 = A + (i + 4) * lda;
      const float *a5 = A + (i + 5) * lda;
      const float *bp = B + j;
      for (size_t k = 0; k < K; k++) {
        __m256 b0 = _mm256_loadu_ps(bp);
        __m256 b1 = _mm256_loadu_ps(bp + 8);
        __m256 r0 = _mm256_set1_ps(a0[k]);
        __m256 r1 = _mm256_set1_ps(a1[k]);
        c00 = _mm256_fmadd_ps(r0, b0, c00); c01 = _mm256_fmadd_ps(r0, b1, c01);
        c10 = _mm256_fmadd_ps(r1, b0, c10); c11 = _mm256_fmadd_ps(r1, b1, c11);
        __m256 r2 = _mm256_set1_ps(a2[k]);
        __m256 r3 = _mm256_set1_ps(a3[k]);
        c20 = _mm256_fmadd_ps(r2, b0, c20); c21 = _mm256_fmadd_ps(r2, b1, c21);
        c30 = _mm256_fmadd_ps(r3, b0, c30); c31 = _mm256_fmadd_ps(r3, b1, c31);
        __m256 r4 = _mm256_set1_ps(a4[k]);
        __m256 r5 = _mm256_set1_ps(a5[k]);
        c40 = _mm256_fmadd_ps(r4, b0, c40); c41 = _mm256_fmadd_ps(r4, b1, c41);
        c50 = _mm256_fmadd_ps(r5, b0, c50); c51 = _mm256_fmadd_ps(r5, b1, c51);
        bp += ldb;
      }
      if (Z_save) {
        _mm256_storeu_ps(Z_save + (i + 0) * ldzs + j, c00); _mm256_storeu_ps(Z_save + (i + 0) * ldzs + j + 8, c01);
        _mm256_storeu_ps(Z_save + (i + 1) * ldzs + j, c10); _mm256_storeu_ps(Z_save + (i + 1) * ldzs + j + 8, c11);
        _mm256_storeu_ps(Z_save + (i + 2) * ldzs + j, c20); _mm256_storeu_ps(Z_save + (i + 2) * ldzs + j + 8, c21);
        _mm256_storeu_ps(Z_save + (i + 3) * ldzs + j, c30); _mm256_storeu_ps(Z_save + (i + 3) * ldzs + j + 8, c31);
        _mm256_storeu_ps(Z_save + (i + 4) * ldzs + j, c40); _mm256_storeu_ps(Z_save + (i + 4) * ldzs + j + 8, c41);
        _mm256_storeu_ps(Z_save + (i + 5) * ldzs + j, c50); _mm256_storeu_ps(Z_save + (i + 5) * ldzs + j + 8, c51);
      }
      if (do_act) {
        c00 = nn__act256_ps(c00, act); c01 = nn__act256_ps(c01, act);
        c10 = nn__act256_ps(c10, act); c11 = nn__act256_ps(c11, act);
        c20 = nn__act256_ps(c20, act); c21 = nn__act256_ps(c21, act);
        c30 = nn__act256_ps(c30, act); c31 = nn__act256_ps(c31, act);
        c40 = nn__act256_ps(c40, act); c41 = nn__act256_ps(c41, act);
        c50 = nn__act256_ps(c50, act); c51 = nn__act256_ps(c51, act);
      }
      _mm256_storeu_ps(C + (i + 0) * ldc + j, c00); _mm256_storeu_ps(C + (i + 0) * ldc + j + 8, c01);
      _mm256_storeu_ps(C + (i + 1) * ldc + j, c10); _mm256_storeu_ps(C + (i + 1) * ldc + j + 8, c11);
      _mm256_storeu_ps(C + (i + 2) * ldc + j, c20); _mm256_storeu_ps(C + (i + 2) * ldc + j + 8, c21);
      _mm256_storeu_ps(C + (i + 3) * ldc + j, c30); _mm256_storeu_ps(C + (i + 3) * ldc + j + 8, c31);
      _mm256_storeu_ps(C + (i + 4) * ldc + j, c40); _mm256_storeu_ps(C + (i + 4) * ldc + j + 8, c41);
      _mm256_storeu_ps(C + (i + 5) * ldc + j, c50); _mm256_storeu_ps(C + (i + 5) * ldc + j + 8, c51);
    }
    for (; i + 2 <= M; i += 2) {
      __m256 c00 = vb0, c01 = vb1;
      __m256 c10 = vb0, c11 = vb1;
      const float *a0 = A + (i + 0) * lda;
      const float *a1 = A + (i + 1) * lda;
      const float *bp = B + j;
      for (size_t k = 0; k < K; k++) {
        __m256 b0 = _mm256_loadu_ps(bp);
        __m256 b1 = _mm256_loadu_ps(bp + 8);
        __m256 r0 = _mm256_set1_ps(a0[k]);
        __m256 r1 = _mm256_set1_ps(a1[k]);
        c00 = _mm256_fmadd_ps(r0, b0, c00); c01 = _mm256_fmadd_ps(r0, b1, c01);
        c10 = _mm256_fmadd_ps(r1, b0, c10); c11 = _mm256_fmadd_ps(r1, b1, c11);
        bp += ldb;
      }
      if (Z_save) {
        _mm256_storeu_ps(Z_save + (i + 0) * ldzs + j, c00); _mm256_storeu_ps(Z_save + (i + 0) * ldzs + j + 8, c01);
        _mm256_storeu_ps(Z_save + (i + 1) * ldzs + j, c10); _mm256_storeu_ps(Z_save + (i + 1) * ldzs + j + 8, c11);
      }
      if (do_act) {
        c00 = nn__act256_ps(c00, act); c01 = nn__act256_ps(c01, act);
        c10 = nn__act256_ps(c10, act); c11 = nn__act256_ps(c11, act);
      }
      _mm256_storeu_ps(C + (i + 0) * ldc + j, c00); _mm256_storeu_ps(C + (i + 0) * ldc + j + 8, c01);
      _mm256_storeu_ps(C + (i + 1) * ldc + j, c10); _mm256_storeu_ps(C + (i + 1) * ldc + j + 8, c11);
    }
    for (; i < M; i++) {
      __m256 c00 = vb0, c01 = vb1;
      const float *a0 = A + i * lda;
      const float *bp = B + j;
      for (size_t k = 0; k < K; k++) {
        __m256 b0 = _mm256_loadu_ps(bp);
        __m256 b1 = _mm256_loadu_ps(bp + 8);
        __m256 r0 = _mm256_set1_ps(a0[k]);
        c00 = _mm256_fmadd_ps(r0, b0, c00);
        c01 = _mm256_fmadd_ps(r0, b1, c01);
        bp += ldb;
      }
      if (Z_save) {
        _mm256_storeu_ps(Z_save + i * ldzs + j, c00);
        _mm256_storeu_ps(Z_save + i * ldzs + j + 8, c01);
      }
      if (do_act) {
        c00 = nn__act256_ps(c00, act);
        c01 = nn__act256_ps(c01, act);
      }
      _mm256_storeu_ps(C + i * ldc + j, c00);
      _mm256_storeu_ps(C + i * ldc + j + 8, c01);
    }
  }
  for (; j + 8 <= N; j += 8) {
    __m256 vb0 = bias ? _mm256_loadu_ps(bias + j) : _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 4 <= M; i += 4) {
      __m256 c0 = vb0, c1 = vb0, c2 = vb0, c3 = vb0;
      const float *a0 = A + (i + 0) * lda;
      const float *a1 = A + (i + 1) * lda;
      const float *a2 = A + (i + 2) * lda;
      const float *a3 = A + (i + 3) * lda;
      const float *bp = B + j;
      for (size_t k = 0; k < K; k++) {
        __m256 b0 = _mm256_loadu_ps(bp);
        c0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k]), b0, c0);
        c1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[k]), b0, c1);
        c2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[k]), b0, c2);
        c3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[k]), b0, c3);
        bp += ldb;
      }
      if (Z_save) {
        _mm256_storeu_ps(Z_save + (i + 0) * ldzs + j, c0);
        _mm256_storeu_ps(Z_save + (i + 1) * ldzs + j, c1);
        _mm256_storeu_ps(Z_save + (i + 2) * ldzs + j, c2);
        _mm256_storeu_ps(Z_save + (i + 3) * ldzs + j, c3);
      }
      if (do_act) {
        c0 = nn__act256_ps(c0, act);
        c1 = nn__act256_ps(c1, act);
        c2 = nn__act256_ps(c2, act);
        c3 = nn__act256_ps(c3, act);
      }
      _mm256_storeu_ps(C + (i + 0) * ldc + j, c0);
      _mm256_storeu_ps(C + (i + 1) * ldc + j, c1);
      _mm256_storeu_ps(C + (i + 2) * ldc + j, c2);
      _mm256_storeu_ps(C + (i + 3) * ldc + j, c3);
    }
    for (; i < M; i++) {
      __m256 c0 = vb0;
      const float *a0 = A + i * lda;
      const float *bp = B + j;
      for (size_t k = 0; k < K; k++) {
        c0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k]), _mm256_loadu_ps(bp), c0);
        bp += ldb;
      }
      if (Z_save) _mm256_storeu_ps(Z_save + i * ldzs + j, c0);
      if (do_act) c0 = nn__act256_ps(c0, act);
      _mm256_storeu_ps(C + i * ldc + j, c0);
    }
  }
  for (; j < N; j++) {
    float bj = bias ? bias[j] : 0.0f;
    for (size_t i = 0; i < M; i++) {
      float acc = bj;
      const float *a0 = A + i * lda;
      const float *bp = B + j;
      for (size_t k = 0; k < K; k++) {
        acc += a0[k] * (*bp);
        bp += ldb;
      }
      if (Z_save) Z_save[i * ldzs + j] = acc;
      C[i * ldc + j] = do_act ? nn__act_scalar(acc, act) : acc;
    }
  }
}
#endif

// Dispatches either custom fused 6x16 AVX2+FMA GEMM (small/skinny) or 1T OpenBLAS + fused act
static inline void nn__linear_fwd(const nn_real * __restrict A, size_t lda,
                                  const nn_real * __restrict W, size_t ldw,
                                  const nn_real * __restrict b,
                                  nn_real * __restrict out, size_t ldo,
                                  nn_real * __restrict z_save, size_t ldzs,
                                  size_t M, size_t N, size_t K,
                                  nnAct act, bool do_act) {
#ifdef NN_USE_AVX2_F32
  if (N <= 64 || M <= 16 || (M * N * K <= 262144u)) {
    nn__sgemm_fused_avx2(A, lda, W, ldw, b, out, ldo, z_save, ldzs, M, N, K, act, do_act);
    return;
  }
#endif
  NN_CBLAS_GEMM(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                (int)M, (int)N, (int)K,
                NN_REAL_C(1.0), A, (int)lda, W, (int)ldw,
                NN_REAL_C(0.0), out, (int)ldo);
  if (do_act) {
    if (z_save) {
      nn__bias_act_save_z(out, ldo, z_save, ldzs, out, ldo, M, N, b, act);
    } else {
      nn__bias_act_inplace(out, M, N, ldo, b, act);
    }
  }
}

// ---- Public LLM-Foundation Compute Primitives ----

void nnGemm(bool transA, bool transB, size_t M, size_t N, size_t K,
            nn_real alpha, const nn_real *A, size_t lda,
            const nn_real *B, size_t ldb,
            nn_real beta, nn_real *C, size_t ldc) {
  NN_CBLAS_GEMM(CblasRowMajor,
                transA ? CblasTrans : CblasNoTrans,
                transB ? CblasTrans : CblasNoTrans,
                (int)M, (int)N, (int)K,
                alpha, A, (int)lda, B, (int)ldb,
                beta, C, (int)ldc);
}

struct nn__GemvNTCtx {
  size_t M_out, K_in, ldw;
  const nn_real *W;
  const nn_real *x;
  const nn_real *bias;
  nn_real *y;
};

static void nn__gemv_nt_worker(int tid, int nt, void *vctx) {
  struct nn__GemvNTCtx *c = (struct nn__GemvNTCtx *)vctx;
  size_t i0, i1;
  nn__split_aligned(c->M_out, tid, nt, 4, &i0, &i1);
  if (i0 >= i1) return;
  size_t K = c->K_in;
  size_t ldw = c->ldw;
  const nn_real * __restrict x = c->x;
  const nn_real * __restrict bias = c->bias;
  nn_real * __restrict y = c->y;

  size_t i = i0;
#ifdef NN_USE_AVX2_F32
  for (; i + 4 <= i1; i += 4) {
    const float * __restrict w0 = c->W + (i + 0) * ldw;
    const float * __restrict w1 = c->W + (i + 1) * ldw;
    const float * __restrict w2 = c->W + (i + 2) * ldw;
    const float * __restrict w3 = c->W + (i + 3) * ldw;
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    size_t k = 0;
    for (; k + 8 <= K; k += 8) {
      __m256 vx = _mm256_loadu_ps(x + k);
      s0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k), vx, s0);
      s1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + k), vx, s1);
      s2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + k), vx, s2);
      s3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + k), vx, s3);
    }
    float r0 = nn__hsum256_ps(s0);
    float r1 = nn__hsum256_ps(s1);
    float r2 = nn__hsum256_ps(s2);
    float r3 = nn__hsum256_ps(s3);
    for (; k < K; k++) {
      float xv = x[k];
      r0 += w0[k] * xv;
      r1 += w1[k] * xv;
      r2 += w2[k] * xv;
      r3 += w3[k] * xv;
    }
    y[i + 0] = bias ? r0 + bias[i + 0] : r0;
    y[i + 1] = bias ? r1 + bias[i + 1] : r1;
    y[i + 2] = bias ? r2 + bias[i + 2] : r2;
    y[i + 3] = bias ? r3 + bias[i + 3] : r3;
  }
  for (; i < i1; i++) {
    const float * __restrict w0 = c->W + i * ldw;
    __m256 s0 = _mm256_setzero_ps();
    size_t k = 0;
    for (; k + 8 <= K; k += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k), _mm256_loadu_ps(x + k), s0);
    float r0 = nn__hsum256_ps(s0);
    for (; k < K; k++) r0 += w0[k] * x[k];
    y[i] = bias ? r0 + bias[i] : r0;
  }
#else
  for (; i < i1; i++) {
    const nn_real * __restrict w0 = c->W + i * ldw;
    nn_real acc = bias ? bias[i] : NN_REAL_C(0.0);
    for (size_t k = 0; k < K; k++) acc += w0[k] * x[k];
    y[i] = acc;
  }
#endif
}

void nnGemvNT(size_t M_out, size_t K_in,
              const nn_real *W, size_t ldw,
              const nn_real *x, const nn_real *bias, nn_real *y) {
  struct nn__GemvNTCtx ctx = {M_out, K_in, ldw, W, x, bias, y};
  nn__pool_ensure();
  if (M_out * K_in >= 65536u && nn__pool.n_threads > 1) {
    nnPoolRun(nn__gemv_nt_worker, &ctx);
  } else {
    nn__gemv_nt_worker(0, 1, &ctx);
  }
}

void nnRmsNorm(const nn_real *x, const nn_real * __restrict gamma,
               nn_real *out, size_t n, nn_real eps) {
  double ss = 0.0;
  size_t j = 0;
#ifdef NN_USE_AVX2_F32
  __m256 vss0 = _mm256_setzero_ps();
  __m256 vss1 = _mm256_setzero_ps();
  for (; j + 16 <= n; j += 16) {
    __m256 a0 = _mm256_loadu_ps(x + j);
    __m256 a1 = _mm256_loadu_ps(x + j + 8);
    vss0 = _mm256_fmadd_ps(a0, a0, vss0);
    vss1 = _mm256_fmadd_ps(a1, a1, vss1);
  }
  for (; j + 8 <= n; j += 8) {
    __m256 a0 = _mm256_loadu_ps(x + j);
    vss0 = _mm256_fmadd_ps(a0, a0, vss0);
  }
  ss = (double)nn__hsum256_ps(_mm256_add_ps(vss0, vss1));
#endif
  for (; j < n; j++) ss += (double)x[j] * (double)x[j];

  nn_real inv_rms = (nn_real)(1.0 / sqrt(ss / (double)n + (double)eps));
  j = 0;
#ifdef NN_USE_AVX2_F32
  __m256 vinv = _mm256_set1_ps(inv_rms);
  if (gamma) {
    for (; j + 16 <= n; j += 16) {
      __m256 v0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + j), vinv), _mm256_loadu_ps(gamma + j));
      __m256 v1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + j + 8), vinv), _mm256_loadu_ps(gamma + j + 8));
      _mm256_storeu_ps(out + j, v0);
      _mm256_storeu_ps(out + j + 8, v1);
    }
    for (; j + 8 <= n; j += 8) {
      _mm256_storeu_ps(out + j, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + j), vinv), _mm256_loadu_ps(gamma + j)));
    }
  } else {
    for (; j + 8 <= n; j += 8) {
      _mm256_storeu_ps(out + j, _mm256_mul_ps(_mm256_loadu_ps(x + j), vinv));
    }
  }
#endif
  for (; j < n; j++) out[j] = x[j] * inv_rms * (gamma ? gamma[j] : NN_REAL_C(1.0));
}

void nnSiluMul(const nn_real * __restrict gate, const nn_real * __restrict up,
               nn_real * __restrict out, size_t n) {
  size_t j = 0;
#ifdef NN_USE_AVX2_F32
  for (; j + 16 <= n; j += 16) {
    __m256 g0 = _mm256_loadu_ps(gate + j);
    __m256 g1 = _mm256_loadu_ps(gate + j + 8);
    __m256 s0 = _mm256_mul_ps(g0, nn__sigmoid256_ps(g0));
    __m256 s1 = _mm256_mul_ps(g1, nn__sigmoid256_ps(g1));
    _mm256_storeu_ps(out + j, _mm256_mul_ps(s0, _mm256_loadu_ps(up + j)));
    _mm256_storeu_ps(out + j + 8, _mm256_mul_ps(s1, _mm256_loadu_ps(up + j + 8)));
  }
  for (; j + 8 <= n; j += 8) {
    __m256 g0 = _mm256_loadu_ps(gate + j);
    __m256 s0 = _mm256_mul_ps(g0, nn__sigmoid256_ps(g0));
    _mm256_storeu_ps(out + j, _mm256_mul_ps(s0, _mm256_loadu_ps(up + j)));
  }
#endif
  for (; j < n; j++) out[j] = (gate[j] * nn__sig_scalar(gate[j])) * up[j];
}

nn_real nnDot(const nn_real *a, const nn_real *b, size_t n) {
  size_t j = 0;
#ifdef NN_USE_AVX2_F32
  __m256 s0 = _mm256_setzero_ps();
  __m256 s1 = _mm256_setzero_ps();
  for (; j + 16 <= n; j += 16) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(b + j), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j + 8), _mm256_loadu_ps(b + j + 8), s1);
  }
  for (; j + 8 <= n; j += 8) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(b + j), s0);
  }
  float acc = nn__hsum256_ps(_mm256_add_ps(s0, s1));
  for (; j < n; j++) acc += a[j] * b[j];
  return acc;
#else
  double acc = 0.0;
  for (; j < n; j++) acc += (double)a[j] * (double)b[j];
  return (nn_real)acc;
#endif
}

void nnAxpy(nn_real *y, const nn_real *x, nn_real a, size_t n) {
  size_t j = 0;
#ifdef NN_USE_AVX2_F32
  __m256 va = _mm256_set1_ps(a);
  for (; j + 16 <= n; j += 16) {
    _mm256_storeu_ps(y + j, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + j), _mm256_loadu_ps(y + j)));
    _mm256_storeu_ps(y + j + 8, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + j + 8), _mm256_loadu_ps(y + j + 8)));
  }
  for (; j + 8 <= n; j += 8) {
    _mm256_storeu_ps(y + j, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + j), _mm256_loadu_ps(y + j)));
  }
#endif
  for (; j < n; j++) y[j] += a * x[j];
}

void nnL2Norm(const nn_real *x, nn_real *out, size_t n, nn_real eps) {
  double ss = 0.0;
  size_t j = 0;
#ifdef NN_USE_AVX2_F32
  __m256 vss0 = _mm256_setzero_ps();
  __m256 vss1 = _mm256_setzero_ps();
  for (; j + 16 <= n; j += 16) {
    __m256 a0 = _mm256_loadu_ps(x + j);
    __m256 a1 = _mm256_loadu_ps(x + j + 8);
    vss0 = _mm256_fmadd_ps(a0, a0, vss0);
    vss1 = _mm256_fmadd_ps(a1, a1, vss1);
  }
  for (; j + 8 <= n; j += 8) {
    __m256 a0 = _mm256_loadu_ps(x + j);
    vss0 = _mm256_fmadd_ps(a0, a0, vss0);
  }
  ss = (double)nn__hsum256_ps(_mm256_add_ps(vss0, vss1));
#endif
  for (; j < n; j++) ss += (double)x[j] * (double)x[j];
  nn_real inv = (nn_real)(1.0 / sqrt(ss + (double)eps));
  j = 0;
#ifdef NN_USE_AVX2_F32
  __m256 vinv = _mm256_set1_ps(inv);
  for (; j + 8 <= n; j += 8) {
    _mm256_storeu_ps(out + j, _mm256_mul_ps(_mm256_loadu_ps(x + j), vinv));
  }
#endif
  for (; j < n; j++) out[j] = x[j] * inv;
}

void nnSoftmax(const nn_real *x, nn_real *out, size_t n) {
  if (n == 0) return;
  nn_real mx = x[0];
  size_t j = 0;
#ifdef NN_USE_AVX2_F32
  if (n >= 8) {
    __m256 vm = _mm256_loadu_ps(x);
    j = 8;
    for (; j + 8 <= n; j += 8) vm = _mm256_max_ps(vm, _mm256_loadu_ps(x + j));
    mx = nn__hmax256_ps(vm);
  }
#endif
  for (; j < n; j++) if (x[j] > mx) mx = x[j];
  double sum = 0.0;
  j = 0;
#ifdef NN_USE_AVX2_F32
  if (n >= 8) {
    __m256 vmx = _mm256_set1_ps(mx);
    __m256 vsum = _mm256_setzero_ps();
    for (; j + 8 <= n; j += 8) {
      __m256 e = nn__exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(x + j), vmx));
      _mm256_storeu_ps(out + j, e);
      vsum = _mm256_add_ps(vsum, e);
    }
    sum = (double)nn__hsum256_ps(vsum);
  }
#endif
  for (; j < n; j++) {
    nn_real e = NN_EXP(x[j] - mx);
    out[j] = e;
    sum += (double)e;
  }
  nn_real inv = (nn_real)(1.0 / sum);
  j = 0;
#ifdef NN_USE_AVX2_F32
  __m256 vinv = _mm256_set1_ps(inv);
  for (; j + 8 <= n; j += 8) {
    _mm256_storeu_ps(out + j, _mm256_mul_ps(_mm256_loadu_ps(out + j), vinv));
  }
#endif
  for (; j < n; j++) out[j] *= inv;
}

void nnSigmoidVec(const nn_real *x, nn_real *out, size_t n) {
  size_t j = 0;
#ifdef NN_USE_AVX2_F32
  for (; j + 16 <= n; j += 16) {
    _mm256_storeu_ps(out + j, nn__sigmoid256_ps(_mm256_loadu_ps(x + j)));
    _mm256_storeu_ps(out + j + 8, nn__sigmoid256_ps(_mm256_loadu_ps(x + j + 8)));
  }
  for (; j + 8 <= n; j += 8) {
    _mm256_storeu_ps(out + j, nn__sigmoid256_ps(_mm256_loadu_ps(x + j)));
  }
#endif
  for (; j < n; j++) out[j] = nn__sig_scalar(x[j]);
}

void nnSiluVec(const nn_real *x, nn_real *out, size_t n) {
  size_t j = 0;
#ifdef NN_USE_AVX2_F32
  for (; j + 16 <= n; j += 16) {
    __m256 g0 = _mm256_loadu_ps(x + j);
    __m256 g1 = _mm256_loadu_ps(x + j + 8);
    _mm256_storeu_ps(out + j, _mm256_mul_ps(g0, nn__sigmoid256_ps(g0)));
    _mm256_storeu_ps(out + j + 8, _mm256_mul_ps(g1, nn__sigmoid256_ps(g1)));
  }
  for (; j + 8 <= n; j += 8) {
    __m256 g0 = _mm256_loadu_ps(x + j);
    _mm256_storeu_ps(out + j, _mm256_mul_ps(g0, nn__sigmoid256_ps(g0)));
  }
#endif
  for (; j < n; j++) out[j] = x[j] * nn__sig_scalar(x[j]);
}

struct nn__SparseCeCtx {
  const nn_real *logits;
  size_t ldl;
  const int32_t *targets;
  nn_real *dlogits;
  size_t ldd;
  size_t rows, vocab;
  nn_real grad_scale;
  double partial[NN_MAX_THREADS];
};

static void nn__sparse_ce_worker(int tid, int nt, void *vctx) {
  struct nn__SparseCeCtx *c = (struct nn__SparseCeCtx *)vctx;
  size_t r0 = (c->rows * (size_t)tid) / (size_t)nt;
  size_t r1 = (c->rows * (size_t)(tid + 1)) / (size_t)nt;
  double loss = 0.0;
  size_t V = c->vocab;
  for (size_t i = r0; i < r1; i++) {
    const nn_real * __restrict z = c->logits + i * c->ldl;
    int32_t tgt = c->targets[i];
    assert(tgt >= 0 && (size_t)tgt < V);

    nn_real mx = NN_REAL_C(-1e30);
    size_t j = 0;
#ifdef NN_USE_AVX2_F32
    if (V >= 8) {
      __m256 vmax = _mm256_set1_ps(-1e30f);
      for (; j + 8 <= V; j += 8) vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(z + j));
      mx = nn__hmax256_ps(vmax);
    }
#endif
    for (; j < V; j++) if (z[j] > mx) mx = z[j];

    double sum_e = 0.0;
    nn_real * __restrict d = c->dlogits ? (c->dlogits + i * c->ldd) : NULL;
    j = 0;
#ifdef NN_USE_AVX2_F32
    if (V >= 8) {
      __m256 vmx = _mm256_set1_ps(mx);
      __m256 vse = _mm256_setzero_ps();
      for (; j + 8 <= V; j += 8) {
        __m256 ve = nn__exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(z + j), vmx));
        if (d) _mm256_storeu_ps(d + j, ve);
        vse = _mm256_add_ps(vse, ve);
      }
      sum_e = (double)nn__hsum256_ps(vse);
    }
#endif
    for (; j < V; j++) {
      nn_real e = NN_EXP(z[j] - mx);
      if (d) d[j] = e;
      sum_e += (double)e;
    }

    loss += log(sum_e) - (double)(z[tgt] - mx);
    if (d) {
      nn_real sc = (nn_real)((double)c->grad_scale / sum_e);
      j = 0;
#ifdef NN_USE_AVX2_F32
      __m256 vsc = _mm256_set1_ps(sc);
      for (; j + 8 <= V; j += 8) _mm256_storeu_ps(d + j, _mm256_mul_ps(_mm256_loadu_ps(d + j), vsc));
#endif
      for (; j < V; j++) d[j] *= sc;
      d[tgt] -= c->grad_scale;
    }
  }
  c->partial[tid] = loss;
}

double nnSoftmaxCrossEntropySparse(const nn_real *logits, size_t ldl,
                                   const int32_t *targets,
                                   nn_real *dlogits, size_t ldd,
                                   size_t rows, size_t vocab, nn_real grad_scale) {
  struct nn__SparseCeCtx ctx = {logits, ldl, targets, dlogits, ldd, rows, vocab, grad_scale, {0}};
  nn__pool_ensure();
  int nt = (rows * vocab >= 65536u && rows >= 2 && nn__pool.n_threads > 1) ? nn__pool.n_threads : 1;
  if (nt > 1) nnPoolRun(nn__sparse_ce_worker, &ctx);
  else nn__sparse_ce_worker(0, 1, &ctx);
  double total = 0.0;
  for (int t = 0; t < nt; t++) total += ctx.partial[t];
  return total;
}

// ---- Backward Elementwise Kernels (Register-Blocked dB) ----

static inline double nn__mse_bwd(const nn_real * __restrict A, size_t lda,
                                 const nn_real * __restrict Z_opt, size_t ldzs,
                                 const nn_real * __restrict Y, size_t ldy,
                                 nn_real * __restrict D, size_t ldd,
                                 nn_real * __restrict dB, size_t rows, size_t cols, nnAct act) {
  double cost = 0.0;
#ifdef NN_USE_AVX2_F32
  const __m256 two = _mm256_set1_ps(2.0f);
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 zero = _mm256_setzero_ps();
  bool use_z = nn__act_needs_z(act);
  size_t j = 0;
  for (; j + 8 <= cols; j += 8) {
    __m256 vdb = _mm256_loadu_ps(dB + j);
    __m256 vcost = _mm256_setzero_ps();
    for (size_t i = 0; i < rows; i++) {
      __m256 va = _mm256_loadu_ps(A + i * lda + j);
      __m256 vd = _mm256_sub_ps(va, _mm256_loadu_ps(Y + i * ldy + j));
      vcost = _mm256_fmadd_ps(vd, vd, vcost);
      __m256 vdz;
      if (act == NN_ACT_RELU) {
        __m256 mask = _mm256_cmp_ps(va, zero, _CMP_GT_OQ);
        vdz = _mm256_and_ps(_mm256_mul_ps(two, vd), mask);
      } else if (act == NN_ACT_SIGMOID) {
        vdz = _mm256_mul_ps(_mm256_mul_ps(two, vd), _mm256_mul_ps(va, _mm256_sub_ps(one, va)));
      } else {
        __m256 vz = use_z ? _mm256_loadu_ps(Z_opt + i * ldzs + j) : va;
        vdz = _mm256_mul_ps(_mm256_mul_ps(two, vd), nn__dact256_ps(vz, act));
      }
      _mm256_storeu_ps(D + i * ldd + j, vdz);
      vdb = _mm256_add_ps(vdb, vdz);
    }
    _mm256_storeu_ps(dB + j, vdb);
    cost += (double)nn__hsum256_ps(vcost);
  }
  for (; j < cols; j++) {
    nn_real acc_db = dB[j];
    for (size_t i = 0; i < rows; i++) {
      nn_real av = A[i * lda + j];
      nn_real diff = av - Y[i * ldy + j];
      cost += (double)diff * (double)diff;
      nn_real az = use_z ? Z_opt[i * ldzs + j] : av;
      nn_real dz = 2.0f * diff * nn__dact_scalar(az, act);
      D[i * ldd + j] = dz;
      acc_db += dz;
    }
    dB[j] = acc_db;
  }
#else
  bool use_z = nn__act_needs_z(act);
  for (size_t j = 0; j < cols; j++) {
    nn_real acc_db = dB[j];
    for (size_t i = 0; i < rows; i++) {
      nn_real av = A[i * lda + j];
      nn_real diff = av - Y[i * ldy + j];
      cost += (double)diff * (double)diff;
      nn_real az = use_z ? Z_opt[i * ldzs + j] : av;
      nn_real dz = NN_REAL_C(2.0) * diff * nn__dact_scalar(az, act);
      D[i * ldd + j] = dz;
      acc_db += dz;
    }
    dB[j] = acc_db;
  }
#endif
  return cost;
}

static inline double nn__softmax_ce_bwd(const nn_real * __restrict Z, size_t ldz,
                                        const nn_real * __restrict bias,
                                        const nn_real * __restrict Y, size_t ldy,
                                        nn_real * __restrict D, size_t ldd,
                                        nn_real * __restrict dB, size_t rows, size_t cols) {
  double cost = 0.0;
  for (size_t i = 0; i < rows; i++) {
    const nn_real *z = Z + i * ldz;
    const nn_real *y = Y + i * ldy;
    nn_real *d = D + i * ldd;

    nn_real mx = NN_REAL_C(-1e30);
    double sum_y = 0.0;
    size_t j = 0;
#ifdef NN_USE_AVX2_F32
    if (cols >= 8) {
      __m256 vmax = _mm256_set1_ps(-1e30f);
      __m256 vsy = _mm256_setzero_ps();
      for (; j + 8 <= cols; j += 8) {
        __m256 vz = _mm256_add_ps(_mm256_loadu_ps(z + j), _mm256_loadu_ps(bias + j));
        _mm256_storeu_ps(d + j, vz);
        vmax = _mm256_max_ps(vmax, vz);
        vsy = _mm256_add_ps(vsy, _mm256_loadu_ps(y + j));
      }
      mx = nn__hmax256_ps(vmax);
      sum_y = (double)nn__hsum256_ps(vsy);
    }
#endif
    for (; j < cols; j++) {
      nn_real vz = z[j] + bias[j];
      d[j] = vz;
      if (vz > mx) mx = vz;
      sum_y += (double)y[j];
    }

    double sum_e = 0.0, dot_yz = 0.0;
    j = 0;
#ifdef NN_USE_AVX2_F32
    if (cols >= 8) {
      __m256 vmx = _mm256_set1_ps(mx);
      __m256 vse = _mm256_setzero_ps();
      __m256 vdyz = _mm256_setzero_ps();
      for (; j + 8 <= cols; j += 8) {
        __m256 vsh = _mm256_sub_ps(_mm256_loadu_ps(d + j), vmx);
        __m256 ve = nn__exp256_ps(vsh);
        _mm256_storeu_ps(d + j, ve);
        vse = _mm256_add_ps(vse, ve);
        vdyz = _mm256_fmadd_ps(_mm256_loadu_ps(y + j), vsh, vdyz);
      }
      sum_e = (double)nn__hsum256_ps(vse);
      dot_yz = (double)nn__hsum256_ps(vdyz);
    }
#endif
    for (; j < cols; j++) {
      nn_real sh = d[j] - mx;
      nn_real e = NN_EXP(sh);
      d[j] = e;
      sum_e += (double)e;
      dot_yz += (double)y[j] * (double)sh;
    }

    cost += sum_y * log(sum_e) - dot_yz;

    nn_real scale = (nn_real)(sum_y / sum_e);
    j = 0;
#ifdef NN_USE_AVX2_F32
    __m256 vscale = _mm256_set1_ps(scale);
    for (; j + 8 <= cols; j += 8) {
      __m256 vdz = _mm256_fmsub_ps(_mm256_loadu_ps(d + j), vscale, _mm256_loadu_ps(y + j));
      _mm256_storeu_ps(d + j, vdz);
      _mm256_storeu_ps(dB + j, _mm256_add_ps(_mm256_loadu_ps(dB + j), vdz));
    }
#endif
    for (; j < cols; j++) {
      nn_real dz = d[j] * scale - y[j];
      d[j] = dz;
      dB[j] += dz;
    }
  }
  return cost;
}

static inline double nn__ce_loss_only(const nn_real * __restrict Z, size_t ldz,
                                      const nn_real * __restrict bias,
                                      const nn_real * __restrict Y, size_t ldy,
                                      size_t rows, size_t cols) {
  double cost = 0.0;
  for (size_t i = 0; i < rows; i++) {
    const nn_real *z = Z + i * ldz;
    const nn_real *y = Y + i * ldy;
    nn_real mx = NN_REAL_C(-1e30);
    size_t j = 0;
#ifdef NN_USE_AVX2_F32
    if (cols >= 8) {
      __m256 vmax = _mm256_set1_ps(-1e30f);
      for (; j + 8 <= cols; j += 8) {
        vmax = _mm256_max_ps(vmax, _mm256_add_ps(_mm256_loadu_ps(z + j), _mm256_loadu_ps(bias + j)));
      }
      mx = nn__hmax256_ps(vmax);
    }
#endif
    for (; j < cols; j++) {
      nn_real vz = z[j] + bias[j];
      if (vz > mx) mx = vz;
    }
    double sum_e = 0.0, sum_y = 0.0, dot_yz = 0.0;
    j = 0;
#ifdef NN_USE_AVX2_F32
    if (cols >= 8) {
      __m256 vmx = _mm256_set1_ps(mx);
      __m256 vse = _mm256_setzero_ps();
      __m256 vsy = _mm256_setzero_ps();
      __m256 vdyz = _mm256_setzero_ps();
      for (; j + 8 <= cols; j += 8) {
        __m256 vsh = _mm256_sub_ps(_mm256_add_ps(_mm256_loadu_ps(z + j), _mm256_loadu_ps(bias + j)), vmx);
        __m256 vy = _mm256_loadu_ps(y + j);
        vse = _mm256_add_ps(vse, nn__exp256_ps(vsh));
        vsy = _mm256_add_ps(vsy, vy);
        vdyz = _mm256_fmadd_ps(vy, vsh, vdyz);
      }
      sum_e = (double)nn__hsum256_ps(vse);
      sum_y = (double)nn__hsum256_ps(vsy);
      dot_yz = (double)nn__hsum256_ps(vdyz);
    }
#endif
    for (; j < cols; j++) {
      nn_real sh = (z[j] + bias[j]) - mx;
      sum_e += (double)NN_EXP(sh);
      double yv = (double)y[j];
      sum_y += yv;
      dot_yz += yv * (double)sh;
    }
    cost += sum_y * log(sum_e) - dot_yz;
  }
  return cost;
}

// Register-blocked dB accumulation: keeps dB[j..j+15] in YMM registers across all rows
static inline void nn__dact_and_db(nn_real * __restrict D, size_t ldd,
                                   const nn_real * __restrict AZ, size_t ldaz,
                                   nn_real * __restrict dB, size_t rows, size_t cols, nnAct act) {
#ifdef NN_USE_AVX2_F32
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 zero = _mm256_setzero_ps();
  size_t j = 0;
  for (; j + 16 <= cols; j += 16) {
    __m256 db0 = _mm256_loadu_ps(dB + j);
    __m256 db1 = _mm256_loadu_ps(dB + j + 8);
    for (size_t i = 0; i < rows; i++) {
      nn_real *d = D + i * ldd + j;
      const nn_real *az = AZ + i * ldaz + j;
      __m256 d0 = _mm256_loadu_ps(d);
      __m256 d1 = _mm256_loadu_ps(d + 8);
      __m256 a0 = _mm256_loadu_ps(az);
      __m256 a1 = _mm256_loadu_ps(az + 8);
      if (act == NN_ACT_RELU) {
        d0 = _mm256_and_ps(d0, _mm256_cmp_ps(a0, zero, _CMP_GT_OQ));
        d1 = _mm256_and_ps(d1, _mm256_cmp_ps(a1, zero, _CMP_GT_OQ));
      } else if (act == NN_ACT_SIGMOID) {
        d0 = _mm256_mul_ps(d0, _mm256_mul_ps(a0, _mm256_sub_ps(one, a0)));
        d1 = _mm256_mul_ps(d1, _mm256_mul_ps(a1, _mm256_sub_ps(one, a1)));
      } else {
        d0 = _mm256_mul_ps(d0, nn__dact256_ps(a0, act));
        d1 = _mm256_mul_ps(d1, nn__dact256_ps(a1, act));
      }
      _mm256_storeu_ps(d, d0);
      _mm256_storeu_ps(d + 8, d1);
      db0 = _mm256_add_ps(db0, d0);
      db1 = _mm256_add_ps(db1, d1);
    }
    _mm256_storeu_ps(dB + j, db0);
    _mm256_storeu_ps(dB + j + 8, db1);
  }
  for (; j + 8 <= cols; j += 8) {
    __m256 db0 = _mm256_loadu_ps(dB + j);
    for (size_t i = 0; i < rows; i++) {
      nn_real *d = D + i * ldd + j;
      __m256 d0 = _mm256_loadu_ps(d);
      __m256 a0 = _mm256_loadu_ps(AZ + i * ldaz + j);
      if (act == NN_ACT_RELU) {
        d0 = _mm256_and_ps(d0, _mm256_cmp_ps(a0, zero, _CMP_GT_OQ));
      } else if (act == NN_ACT_SIGMOID) {
        d0 = _mm256_mul_ps(d0, _mm256_mul_ps(a0, _mm256_sub_ps(one, a0)));
      } else {
        d0 = _mm256_mul_ps(d0, nn__dact256_ps(a0, act));
      }
      _mm256_storeu_ps(d, d0);
      db0 = _mm256_add_ps(db0, d0);
    }
    _mm256_storeu_ps(dB + j, db0);
  }
  for (; j < cols; j++) {
    nn_real acc_db = dB[j];
    for (size_t i = 0; i < rows; i++) {
      nn_real dz = D[i * ldd + j] * nn__dact_scalar(AZ[i * ldaz + j], act);
      D[i * ldd + j] = dz;
      acc_db += dz;
    }
    dB[j] = acc_db;
  }
#else
  for (size_t j = 0; j < cols; j++) {
    nn_real acc_db = dB[j];
    for (size_t i = 0; i < rows; i++) {
      nn_real dz = D[i * ldd + j] * nn__dact_scalar(AZ[i * ldaz + j], act);
      D[i * ldd + j] = dz;
      acc_db += dz;
    }
    dB[j] = acc_db;
  }
#endif
}

// ---- Matrix Helpers ----

void matRand(Mat a, nn_real min, nn_real max) {
  nn_real span = max - min;
  for (size_t i = 0; i < a.rows; i++) {
    for (size_t j = 0; j < a.cols; j++) {
      mat_at(a, i, j) = min + nn__rng_u01() * span;
    }
  }
}

Mat matAlloc(size_t rows, size_t cols) {
  assert(rows > 0 && cols > 0);
  Mat m;
  m.rows = rows;
  m.cols = cols;
  m.stride = cols;
  m.s = (nn_real *)nnAllocAligned(rows * cols * sizeof(nn_real));
  return m;
}

void matFree(Mat m) {
  free(m.s);
}

void matProd(Mat dest, Mat a, Mat b) {
  assert(a.cols == b.rows && dest.rows == a.rows && dest.cols == b.cols);
  nnGemm(false, false, a.rows, b.cols, a.cols,
         NN_REAL_C(1.0), a.s, a.stride, b.s, b.stride,
         NN_REAL_C(0.0), dest.s, dest.stride);
}

void matFill(Mat m, nn_real x) {
  if (x == NN_REAL_C(0.0) && m.stride == m.cols) {
    memset(m.s, 0, m.rows * m.cols * sizeof(nn_real));
    return;
  }
  for (size_t i = 0; i < m.rows; i++) {
    for (size_t j = 0; j < m.cols; j++) mat_at(m, i, j) = x;
  }
}

void matCopy(Mat dst, Mat src) {
  assert(src.cols == dst.cols && src.rows == dst.rows);
  if (src.stride == src.cols && dst.stride == dst.cols) {
    memcpy(dst.s, src.s, dst.rows * dst.cols * sizeof(nn_real));
    return;
  }
  for (size_t i = 0; i < src.rows; i++) {
    memcpy(&mat_at(dst, i, 0), &mat_at(src, i, 0), src.cols * sizeof(nn_real));
  }
}

Mat matRow(Mat m, size_t i) {
  assert(i < m.rows);
  return (Mat){.rows = 1, .cols = m.cols, .stride = m.stride, .s = &mat_at(m, i, 0)};
}

Mat matSlice(Mat m, size_t n, size_t i) {
  assert(n > 0 && i + n <= m.rows);
  return (Mat){.rows = n, .cols = m.cols, .stride = m.stride, .s = m.s + (i * m.stride)};
}

size_t matArgmax(Mat row) {
  assert(row.rows == 1 && row.cols > 0);
  size_t best = 0;
  nn_real bestv = mat_at(row, 0, 0);
  for (size_t j = 1; j < row.cols; j++) {
    nn_real v = mat_at(row, 0, j);
    if (v > bestv) { bestv = v; best = j; }
  }
  return best;
}

// ---- Persistent Workspace ----

#define NN_DW_TILE_ELEMS (32u * 1024u) // 128 KiB in FP32, fits comfortably in private L2

struct nn__Workspace {
  size_t n_layers;
  size_t max_w;
  size_t p_pad;
  size_t *w_off;
  size_t *b_off;

  // Regime 1 (data-parallel) per-thread scratch
  int dp_nt;
  size_t dp_tile;
  bool dp_has_z;
  nn_real *dp_buf;
  size_t dp_thread_stride;
  nn_real *dp_grad;
  double *dp_cost;

  // Regime 2 (slab-parallel) shared activation/delta scratch
  size_t sp_cap;
  int sp_nt;
  bool sp_has_z;
  nn_real *sp_buf;
  nn_real *sp_db;
  nn_real *sp_dw_tile; // per-thread L2-resident dW scratch for fused AdamW

  // Single-dispatch per-thread tiled Forward/Cost scratch
  int fb_nt;
  size_t fb_tile;
  nn_real *fb_buf;

  // Stochastic index permutation & contiguous mini-batch gather buffers
  uint32_t *perm;
  size_t perm_n;
  const nn_real *perm_src;
  size_t batch_cap;
  nn_real *batch_in;
  nn_real *batch_out;
};

static void nn__ws_free(struct nn__Workspace *ws) {
  if (!ws) return;
  free(ws->w_off);
  free(ws->b_off);
  free(ws->dp_buf);
  free(ws->dp_grad);
  free(ws->dp_cost);
  free(ws->sp_buf);
  free(ws->sp_db);
  free(ws->sp_dw_tile);
  free(ws->fb_buf);
  free(ws->perm);
  free(ws->batch_in);
  free(ws->batch_out);
  free(ws);
}

static struct nn__Workspace *nn__ws_alloc(nNet nn, const size_t *w_off, const size_t *b_off) {
  struct nn__Workspace *ws = (struct nn__Workspace *)calloc(1, sizeof(*ws));
  assert(ws != NULL);
  ws->n_layers = nn.l;
  ws->w_off = (size_t *)malloc(nn.l * sizeof(size_t));
  ws->b_off = (size_t *)malloc(nn.l * sizeof(size_t));
  assert(ws->w_off && ws->b_off);
  size_t maxw = nn.acts[0].cols;
  for (size_t l = 0; l < nn.l; l++) {
    ws->w_off[l] = w_off[l];
    ws->b_off[l] = b_off[l];
    if (nn.acts[l + 1].cols > maxw) maxw = nn.acts[l + 1].cols;
  }
  ws->max_w = maxw;
  ws->p_pad = nn.param_padded;
  return ws;
}

static void nn__ws_ensure_dp(struct nn__Workspace *ws, nNet nn, int nt, size_t tile) {
  bool need_z = nn__act_needs_z(nn.act);
  if (ws->dp_nt >= nt && ws->dp_tile >= tile && (!need_z || ws->dp_has_z) &&
      ws->dp_buf && ws->dp_grad && ws->dp_cost) return;
  free(ws->dp_buf);
  free(ws->dp_grad);
  free(ws->dp_cost);

  size_t act_elems = 0;
  for (size_t l = 1; l <= nn.l; l++) {
    size_t sz = tile * NN_PAD(nn.acts[l].cols);
    act_elems += sz;
    if (need_z) act_elems += sz;
  }
  size_t delta_elems = 2 * tile * NN_PAD(ws->max_w);
  ws->dp_thread_stride = NN_PAD(act_elems + delta_elems);

  ws->dp_buf = (nn_real *)nnAllocAligned((size_t)nt * ws->dp_thread_stride * sizeof(nn_real));
  ws->dp_grad = (nn_real *)nnAllocAligned((size_t)nt * ws->p_pad * sizeof(nn_real));
  ws->dp_cost = (double *)nnAllocAligned((size_t)nt * sizeof(double));
  ws->dp_nt = nt;
  ws->dp_tile = tile;
  ws->dp_has_z = need_z;
}

static void nn__ws_ensure_sp(struct nn__Workspace *ws, nNet nn, size_t rows, int nt, bool need_dw_tile) {
  bool need_z = nn__act_needs_z(nn.act);
  if (ws->sp_cap >= rows && ws->sp_nt >= nt && (!need_z || ws->sp_has_z) &&
      ws->sp_buf && ws->sp_db && (!need_dw_tile || ws->sp_dw_tile)) return;
  size_t cap = ws->sp_cap >= rows ? ws->sp_cap : rows;
  int n = ws->sp_nt >= nt ? ws->sp_nt : nt;
  bool hz = need_z || ws->sp_has_z;
  if (ws->sp_cap < cap || (hz && !ws->sp_has_z) || !ws->sp_buf) {
    free(ws->sp_buf);
    size_t elems = 0;
    for (size_t l = 1; l <= nn.l; l++) {
      size_t sz = cap * NN_PAD(nn.acts[l].cols);
      elems += sz;
      if (hz) elems += sz;
    }
    elems += 2 * cap * NN_PAD(ws->max_w);
    ws->sp_buf = (nn_real *)nnAllocAligned(elems * sizeof(nn_real));
    ws->sp_cap = cap;
    ws->sp_has_z = hz;
  }
  if (ws->sp_nt < n || !ws->sp_db) {
    free(ws->sp_db);
    ws->sp_db = (nn_real *)nnAllocAligned((size_t)n * NN_PAD(ws->max_w) * sizeof(nn_real));
  }
  if (need_dw_tile && (ws->sp_nt < n || !ws->sp_dw_tile)) {
    free(ws->sp_dw_tile);
    ws->sp_dw_tile = (nn_real *)nnAllocAligned((size_t)n * NN_DW_TILE_ELEMS * sizeof(nn_real));
  }
  ws->sp_nt = n;
}

static void nn__ws_ensure_fb(struct nn__Workspace *ws, int nt, size_t tile) {
  if (ws->fb_nt >= nt && ws->fb_tile >= tile && ws->fb_buf) return;
  free(ws->fb_buf);
  size_t per_thread = 2 * tile * NN_PAD(ws->max_w);
  ws->fb_buf = (nn_real *)nnAllocAligned((size_t)nt * per_thread * sizeof(nn_real));
  ws->fb_nt = nt;
  ws->fb_tile = tile;
}

// ---- Network Lifecycle (Flat Contiguous Parameter Arena) ----

nNet nnAllocEx(size_t *layers, size_t l, nnAct act, nnLoss loss) {
  assert(l >= 2 && l <= NN_MAX_LAYERS);
  nNet r_nn;
  r_nn.l = l - 1;
  r_nn.act = act;
  r_nn.loss = loss;
  r_nn.weights = (Mat *)malloc(sizeof(*r_nn.weights) * r_nn.l);
  r_nn.biases = (Mat *)malloc(sizeof(*r_nn.biases) * r_nn.l);
  r_nn.acts = (Mat *)malloc(sizeof(*r_nn.acts) * (r_nn.l + 1));
  assert(r_nn.weights && r_nn.biases && r_nn.acts);

  size_t w_off[NN_MAX_LAYERS];
  size_t b_off[NN_MAX_LAYERS];
  size_t p_exact = 0;
  size_t p_pad = 0;
  for (size_t i = 0; i < r_nn.l; i++) {
    size_t w_n = layers[i] * layers[i + 1];
    size_t b_n = layers[i + 1];
    w_off[i] = p_pad;
    p_pad += NN_PAD(w_n);
    b_off[i] = p_pad;
    p_pad += NN_PAD(b_n);
    p_exact += w_n + b_n;
  }

  r_nn.param_count = p_exact;
  r_nn.param_padded = NN_PAD(p_pad);
  r_nn.param_data = (nn_real *)nnAllocAligned(r_nn.param_padded * sizeof(nn_real));

  r_nn.acts[0] = matAlloc(1, layers[0]);
  for (size_t i = 0; i < r_nn.l; i++) {
    r_nn.weights[i] = (Mat){
      .rows = layers[i],
      .cols = layers[i + 1],
      .stride = layers[i + 1],
      .s = r_nn.param_data + w_off[i]
    };
    r_nn.biases[i] = (Mat){
      .rows = 1,
      .cols = layers[i + 1],
      .stride = layers[i + 1],
      .s = r_nn.param_data + b_off[i]
    };
    r_nn.acts[i + 1] = matAlloc(1, layers[i + 1]);
  }
  r_nn.ws = nn__ws_alloc(r_nn, w_off, b_off);
  return r_nn;
}

nNet nnAlloc(size_t *layers, size_t l) {
  return nnAllocEx(layers, l, NN_ACT_SIGMOID, NN_LOSS_MSE);
}

void nnFree(nNet nn) {
  nn__ws_free(nn.ws);
  free(nn.param_data);
  for (size_t i = 0; i <= nn.l; i++) matFree(nn.acts[i]);
  free(nn.weights);
  free(nn.biases);
  free(nn.acts);
}

// He/Kaiming uniform for ReLU/SiLU/GELU hidden layers; Glorot/Xavier uniform for Sigmoid/output layers.
void nnRand(nNet n) {
  for (size_t i = 0; i < n.l; i++) {
    bool is_he = (n.act != NN_ACT_SIGMOID) && (i + 1 < n.l || n.loss == NN_LOSS_MSE);
    nn_real lim = is_he
      ? NN_SQRT(NN_REAL_C(6.0) / (nn_real)n.weights[i].rows)
      : NN_SQRT(NN_REAL_C(6.0) / (nn_real)(n.weights[i].rows + n.weights[i].cols));
    matRand(n.weights[i], -lim, lim);
    matFill(n.biases[i], NN_REAL_C(0.0));
  }
}

void nnNull(nNet nn) {
  memset(nn.param_data, 0, nn.param_padded * sizeof(nn_real));
  for (size_t i = 0; i <= nn.l; i++) matFill(nn.acts[i], NN_REAL_C(0.0));
}

// ---- Forward & Cost (Single-Dispatch Internally L2-Tiled) ----

void nnForward(nNet n) {
  for (size_t i = 0; i < n.l; i++) {
    Mat ap = n.acts[i];
    Mat w = n.weights[i];
    Mat an = n.acts[i + 1];
    bool is_last_ce = (i + 1 == n.l && n.loss == NN_LOSS_SOFTMAX_CE);
#ifdef NN_USE_AVX2_F32
    if (w.rows * w.cols < 65536u) {
      nn__sgemm_fused_avx2(ap.s, ap.stride, w.s, w.stride,
                           is_last_ce ? NULL : n.biases[i].s,
                           an.s, an.stride, NULL, 0,
                           1, w.cols, w.rows, n.act, !is_last_ce);
      if (is_last_ce) nn__bias_softmax_inplace(an.s, 1, an.cols, an.stride, n.biases[i].s);
      continue;
    }
#endif
    NN_CBLAS_GEMV(CblasRowMajor, CblasTrans, (int)w.rows, (int)w.cols,
                  NN_REAL_C(1.0), w.s, (int)w.stride,
                  ap.s, 1, NN_REAL_C(0.0), an.s, 1);
    if (is_last_ce) nn__bias_softmax_inplace(an.s, 1, an.cols, an.stride, n.biases[i].s);
    else nn__bias_act_inplace(an.s, 1, an.cols, an.stride, n.biases[i].s, n.act);
  }
}

struct nn__FbCtx {
  nNet nn;
  Mat in;
  Mat out;
  size_t tile;
  nn_real *buf;
  size_t per_thread;
  size_t ld;
};

static void nn__fb_worker(int tid, int nt, void *vctx) {
  struct nn__FbCtx *c = (struct nn__FbCtx *)vctx;
  size_t n = c->in.rows;
  size_t b0 = (n * (size_t)tid) / (size_t)nt;
  size_t b1 = (n * (size_t)(tid + 1)) / (size_t)nt;
  if (b0 >= b1) return;
  size_t L = c->nn.l;
  nn_real *buf0 = c->buf + (size_t)tid * c->per_thread;
  nn_real *buf1 = buf0 + c->tile * c->ld;

  for (size_t off = b0; off < b1; off += c->tile) {
    size_t m = b1 - off < c->tile ? b1 - off : c->tile;
    const nn_real *cur = &mat_at(c->in, off, 0);
    size_t ldc = c->in.stride;
    for (size_t l = 0; l < L; l++) {
      Mat w = c->nn.weights[l];
      bool is_last = (l + 1 == L);
      bool is_ce = is_last && c->nn.loss == NN_LOSS_SOFTMAX_CE;
      nn_real *out_p = is_last ? &mat_at(c->out, off, 0) : ((l & 1) ? buf1 : buf0);
      size_t ldo = is_last ? c->out.stride : c->ld;
      nn__linear_fwd(cur, ldc, w.s, w.stride, c->nn.biases[l].s,
                     out_p, ldo, NULL, 0, m, w.cols, w.rows, c->nn.act, !is_ce);
      if (is_ce) nn__bias_softmax_inplace(out_p, m, w.cols, ldo, c->nn.biases[l].s);
      cur = out_p;
      ldc = ldo;
    }
  }
}

void nnForwardBatch(nNet nn, Mat in, Mat out) {
  assert(in.rows == out.rows && in.rows > 0);
  assert(in.cols == nnInput(nn).cols && out.cols == nnOutput(nn).cols);
  nn__pool_ensure();
  int nt = (in.rows >= (size_t)nn__pool.n_threads * 4 && nn__pool.n_threads > 1) ? nn__pool.n_threads : 1;
  size_t tile = nn.ws->max_w <= 128 ? 128 : 64;
  if (tile > in.rows) tile = in.rows;
  nn__ws_ensure_fb(nn.ws, nt, tile);
  size_t ld = NN_PAD(nn.ws->max_w);
  struct nn__FbCtx ctx = {nn, in, out, tile, nn.ws->fb_buf, 2 * tile * ld, ld};
  if (nt > 1) nnPoolRun(nn__fb_worker, &ctx);
  else nn__fb_worker(0, 1, &ctx);
}

struct nn__CostCtx {
  nNet nn;
  Mat in;
  Mat out;
  size_t tile;
  nn_real *buf;
  size_t per_thread;
  size_t ld;
  double partial[NN_MAX_THREADS];
};

static void nn__cost_worker(int tid, int nt, void *vctx) {
  struct nn__CostCtx *c = (struct nn__CostCtx *)vctx;
  size_t n = c->in.rows;
  size_t b0 = (n * (size_t)tid) / (size_t)nt;
  size_t b1 = (n * (size_t)(tid + 1)) / (size_t)nt;
  if (b0 >= b1) { c->partial[tid] = 0.0; return; }
  size_t L = c->nn.l;
  nn_real *buf0 = c->buf + (size_t)tid * c->per_thread;
  nn_real *buf1 = buf0 + c->tile * c->ld;
  double acc = 0.0;
  size_t oc = c->out.cols;

  for (size_t off = b0; off < b1; off += c->tile) {
    size_t m = b1 - off < c->tile ? b1 - off : c->tile;
    const nn_real *cur = &mat_at(c->in, off, 0);
    size_t ldc = c->in.stride;
    for (size_t l = 0; l < L; l++) {
      Mat w = c->nn.weights[l];
      bool is_last = (l + 1 == L);
      bool is_ce = is_last && c->nn.loss == NN_LOSS_SOFTMAX_CE;
      nn_real *out_p = (l & 1) ? buf1 : buf0;
      nn__linear_fwd(cur, ldc, w.s, w.stride, c->nn.biases[l].s,
                     out_p, c->ld, NULL, 0, m, w.cols, w.rows, c->nn.act, !is_ce);
      cur = out_p;
      ldc = c->ld;
    }
    if (c->nn.loss == NN_LOSS_SOFTMAX_CE) {
      acc += nn__ce_loss_only(cur, c->ld, c->nn.biases[L - 1].s,
                              &mat_at(c->out, off, 0), c->out.stride, m, oc);
    } else {
      for (size_t i = 0; i < m; i++) {
        const nn_real *a = cur + i * c->ld;
        const nn_real *y = &mat_at(c->out, off + i, 0);
        size_t j = 0;
#ifdef NN_USE_AVX2_F32
        __m256 vacc = _mm256_setzero_ps();
        for (; j + 8 <= oc; j += 8) {
          __m256 d = _mm256_sub_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(y + j));
          vacc = _mm256_fmadd_ps(d, d, vacc);
        }
        acc += (double)nn__hsum256_ps(vacc);
#endif
        for (; j < oc; j++) {
          double d = (double)a[j] - (double)y[j];
          acc += d * d;
        }
      }
    }
  }
  c->partial[tid] = acc;
}

double nnCost(nNet n, Mat in, Mat out) {
  assert(in.rows == out.rows && in.rows > 0);
  assert(in.cols == nnInput(n).cols && out.cols == nnOutput(n).cols);
  nn__pool_ensure();
  int nt = (in.rows >= (size_t)nn__pool.n_threads * 4 && nn__pool.n_threads > 1) ? nn__pool.n_threads : 1;
  size_t tile = n.ws->max_w <= 128 ? 128 : 64;
  if (tile > in.rows) tile = in.rows;
  nn__ws_ensure_fb(n.ws, nt, tile);
  size_t ld = NN_PAD(n.ws->max_w);
  struct nn__CostCtx ctx = {n, in, out, tile, n.ws->fb_buf, 2 * tile * ld, ld, {0}};
  if (nt > 1) nnPoolRun(nn__cost_worker, &ctx);
  else nn__cost_worker(0, 1, &ctx);
  double cost = 0.0;
  for (int t = 0; t < nt; t++) cost += ctx.partial[t];
  return cost / (double)in.rows;
}

// ---- Optimizers (Flat Contiguous Arena, Single Dispatch) ----

typedef struct {
  nn_real b1, b2, omb1, omb2, alpha_t, eps_hat, wd_mul;
} nn__AdamParams;

static inline nn__AdamParams nn__adam_make_params(double b1, double b2, double r,
                                                  double eps, double wd, int iter) {
  double c1 = 1.0 - pow(b1, iter + 1);
  double c2 = 1.0 - pow(b2, iter + 1);
  double sqrt_c2 = sqrt(c2);
  nn__AdamParams p;
  p.b1 = (nn_real)b1;
  p.b2 = (nn_real)b2;
  p.omb1 = (nn_real)(1.0 - b1);
  p.omb2 = (nn_real)(1.0 - b2);
  p.alpha_t = (nn_real)(r * sqrt_c2 / c1);
  p.eps_hat = (nn_real)(eps * sqrt_c2);
  p.wd_mul = (nn_real)(1.0 - r * wd);
  return p;
}

static inline void nn__adamw_slice(nn_real * __restrict p, const nn_real * __restrict g,
                                   nn_real * __restrict v, nn_real * __restrict m,
                                   size_t n, const nn__AdamParams *ap) {
  size_t j = 0;
#ifdef NN_USE_AVX2_F32
  const __m256 vb1 = _mm256_set1_ps(ap->b1);
  const __m256 vb2 = _mm256_set1_ps(ap->b2);
  const __m256 vom1 = _mm256_set1_ps(ap->omb1);
  const __m256 vom2 = _mm256_set1_ps(ap->omb2);
  const __m256 vat = _mm256_set1_ps(ap->alpha_t);
  const __m256 veps = _mm256_set1_ps(ap->eps_hat);
  const __m256 vwd = _mm256_set1_ps(ap->wd_mul);
  for (; j + 16 <= n; j += 16) {
    __m256 g0 = _mm256_loadu_ps(g + j);
    __m256 g1 = _mm256_loadu_ps(g + j + 8);
    __m256 v0 = _mm256_fmadd_ps(vom2, _mm256_mul_ps(g0, g0), _mm256_mul_ps(vb2, _mm256_loadu_ps(v + j)));
    __m256 v1 = _mm256_fmadd_ps(vom2, _mm256_mul_ps(g1, g1), _mm256_mul_ps(vb2, _mm256_loadu_ps(v + j + 8)));
    __m256 m0 = _mm256_fmadd_ps(vom1, g0, _mm256_mul_ps(vb1, _mm256_loadu_ps(m + j)));
    __m256 m1 = _mm256_fmadd_ps(vom1, g1, _mm256_mul_ps(vb1, _mm256_loadu_ps(m + j + 8)));
    _mm256_storeu_ps(v + j, v0);
    _mm256_storeu_ps(v + j + 8, v1);
    _mm256_storeu_ps(m + j, m0);
    _mm256_storeu_ps(m + j + 8, m1);
    __m256 p0 = _mm256_mul_ps(_mm256_loadu_ps(p + j), vwd);
    __m256 p1 = _mm256_mul_ps(_mm256_loadu_ps(p + j + 8), vwd);
    __m256 d0 = _mm256_div_ps(_mm256_mul_ps(vat, m0), _mm256_add_ps(_mm256_sqrt_ps(v0), veps));
    __m256 d1 = _mm256_div_ps(_mm256_mul_ps(vat, m1), _mm256_add_ps(_mm256_sqrt_ps(v1), veps));
    _mm256_storeu_ps(p + j, _mm256_sub_ps(p0, d0));
    _mm256_storeu_ps(p + j + 8, _mm256_sub_ps(p1, d1));
  }
  for (; j + 8 <= n; j += 8) {
    __m256 g0 = _mm256_loadu_ps(g + j);
    __m256 v0 = _mm256_fmadd_ps(vom2, _mm256_mul_ps(g0, g0), _mm256_mul_ps(vb2, _mm256_loadu_ps(v + j)));
    __m256 m0 = _mm256_fmadd_ps(vom1, g0, _mm256_mul_ps(vb1, _mm256_loadu_ps(m + j)));
    _mm256_storeu_ps(v + j, v0);
    _mm256_storeu_ps(m + j, m0);
    __m256 p0 = _mm256_mul_ps(_mm256_loadu_ps(p + j), vwd);
    __m256 d0 = _mm256_div_ps(_mm256_mul_ps(vat, m0), _mm256_add_ps(_mm256_sqrt_ps(v0), veps));
    _mm256_storeu_ps(p + j, _mm256_sub_ps(p0, d0));
  }
#endif
  for (; j < n; j++) {
    nn_real gr = g[j];
    nn_real vv = ap->b2 * v[j] + ap->omb2 * gr * gr;
    nn_real mm = ap->b1 * m[j] + ap->omb1 * gr;
    v[j] = vv;
    m[j] = mm;
    p[j] = p[j] * ap->wd_mul - (ap->alpha_t * mm) / (ap->eps_hat + NN_SQRT(vv));
  }
}

struct nn__SgdCtx {
  nn_real *p;
  const nn_real *g;
  size_t n;
  nn_real r;
};

static void nn__sgd_worker(int tid, int nt, void *vctx) {
  struct nn__SgdCtx *c = (struct nn__SgdCtx *)vctx;
  size_t i0, i1;
  nn__split_aligned(c->n, tid, nt, NN_ALIGN_ELEMS, &i0, &i1);
  size_t j = i0;
#ifdef NN_USE_AVX2_F32
  __m256 vr = _mm256_set1_ps(c->r);
  for (; j + 8 <= i1; j += 8) {
    __m256 vp = _mm256_loadu_ps(c->p + j);
    __m256 vg = _mm256_loadu_ps(c->g + j);
    _mm256_storeu_ps(c->p + j, _mm256_fnmadd_ps(vr, vg, vp));
  }
#endif
  for (; j < i1; j++) c->p[j] -= c->r * c->g[j];
}

void nnLearn(nNet nn, nNet ng, double r) {
  nn__pool_ensure();
  struct nn__SgdCtx wc = {nn.param_data, ng.param_data, nn.param_padded, (nn_real)r};
  if (nn.param_padded >= 65536u && nn__pool.n_threads > 1) nnPoolRun(nn__sgd_worker, &wc);
  else nn__sgd_worker(0, 1, &wc);
}

struct nn__AdamCtx {
  nn_real *p;
  const nn_real *g;
  nn_real *v;
  nn_real *m;
  size_t n;
  nn__AdamParams ap;
};

static void nn__adamw_worker(int tid, int nt, void *vctx) {
  struct nn__AdamCtx *c = (struct nn__AdamCtx *)vctx;
  size_t i0, i1;
  nn__split_aligned(c->n, tid, nt, NN_ALIGN_ELEMS, &i0, &i1);
  if (i0 >= i1) return;
  nn__adamw_slice(c->p + i0, c->g + i0, c->v + i0, c->m + i0, i1 - i0, &c->ap);
}

void nnAdamWLearn(nNet nn, nNet ng, nNet v, nNet m,
                  double b1, double b2, double r, double eps, double weight_decay, int iter) {
  nn__AdamParams ap = nn__adam_make_params(b1, b2, r, eps, weight_decay, iter);
  nn__pool_ensure();
  struct nn__AdamCtx wc = {nn.param_data, ng.param_data, v.param_data, m.param_data, nn.param_padded, ap};
  if (nn.param_padded >= 65536u && nn__pool.n_threads > 1) nnPoolRun(nn__adamw_worker, &wc);
  else nn__adamw_worker(0, 1, &wc);
}

void nnAdamLearn(nNet nn, nNet ng, nNet v, nNet m,
                 double b1, double b2, double r, double eps, int iter) {
  nnAdamWLearn(nn, ng, v, m, b1, b2, r, eps, 0.0, iter);
}

// ---- Two-Regime Batched Backprop & Fused AdamW ----

// Regime 1: Data-parallel cache-tiled
struct nn__DpCtx {
  nNet nn;
  Mat in;
  Mat out;
  size_t tile;
};

static void nn__dp_worker(int tid, int nt, void *vctx) {
  struct nn__DpCtx *c = (struct nn__DpCtx *)vctx;
  nNet nn = c->nn;
  struct nn__Workspace *ws = nn.ws;
  size_t B = c->in.rows;
  size_t L = nn.l;
  size_t b0 = (B * (size_t)tid) / (size_t)nt;
  size_t b1 = (B * (size_t)(tid + 1)) / (size_t)nt;

  nn_real *gbuf = ws->dp_grad + (size_t)tid * ws->p_pad;
  double cost = 0.0;
  if (b0 >= b1) {
    memset(gbuf, 0, ws->p_pad * sizeof(nn_real));
    ws->dp_cost[tid] = 0.0;
    return;
  }

  for (size_t l = 0; l < L; l++) {
    memset(gbuf + ws->b_off[l], 0, nn.biases[l].cols * sizeof(nn_real));
  }

  bool need_z = nn__act_needs_z(nn.act);
  nn_real *base = ws->dp_buf + (size_t)tid * ws->dp_thread_stride;
  nn_real *act_ptrs[NN_MAX_LAYERS];
  nn_real *z_ptrs[NN_MAX_LAYERS];
  size_t act_lds[NN_MAX_LAYERS];
  size_t pos = 0;
  for (size_t l = 1; l <= L; l++) {
    size_t ld = NN_PAD(nn.acts[l].cols);
    act_ptrs[l] = base + pos;
    act_lds[l] = ld;
    pos += c->tile * ld;
    if (need_z) {
      z_ptrs[l] = base + pos;
      pos += c->tile * ld;
    } else {
      z_ptrs[l] = NULL;
    }
  }
  size_t d_ld = NN_PAD(ws->max_w);
  nn_real *d0 = base + pos; pos += c->tile * d_ld;
  nn_real *d1 = base + pos;

  bool first_tile = true;
  for (size_t off = b0; off < b1; off += c->tile) {
    size_t m = b1 - off < c->tile ? b1 - off : c->tile;
    const nn_real *in_p = &mat_at(c->in, off, 0);
    const nn_real *out_p = &mat_at(c->out, off, 0);

    for (size_t l = 0; l < L; l++) {
      const nn_real *ap = (l == 0) ? in_p : act_ptrs[l];
      size_t ldap = (l == 0) ? c->in.stride : act_lds[l];
      Mat w = nn.weights[l];
      nn_real *an = act_ptrs[l + 1];
      size_t ldan = act_lds[l + 1];
      bool do_act = (l + 1 < L || nn.loss == NN_LOSS_MSE);
      nn__linear_fwd(ap, ldap, w.s, w.stride, nn.biases[l].s,
                     an, ldan, (do_act && need_z) ? z_ptrs[l + 1] : NULL, ldan,
                     m, w.cols, w.rows, nn.act, do_act);
    }

    nn_real *d_cur = d0, *d_nxt = d1;
    nn_real *db_last = gbuf + ws->b_off[L - 1];
    if (nn.loss == NN_LOSS_SOFTMAX_CE) {
      cost += nn__softmax_ce_bwd(act_ptrs[L], act_lds[L], nn.biases[L - 1].s,
                                 out_p, c->out.stride, d_cur, d_ld, db_last, m, nn.acts[L].cols);
    } else {
      cost += nn__mse_bwd(act_ptrs[L], act_lds[L], need_z ? z_ptrs[L] : NULL, act_lds[L],
                          out_p, c->out.stride, d_cur, d_ld, db_last, m, nn.acts[L].cols, nn.act);
    }

    nn_real beta_w = first_tile ? NN_REAL_C(0.0) : NN_REAL_C(1.0);
    for (size_t l = L; l > 0; l--) {
      const nn_real *ap = (l == 1) ? in_p : act_ptrs[l - 1];
      size_t ldap = (l == 1) ? c->in.stride : act_lds[l - 1];
      Mat w = nn.weights[l - 1];
      nn_real *dw = gbuf + ws->w_off[l - 1];

      NN_CBLAS_GEMM(CblasRowMajor, CblasTrans, CblasNoTrans,
                    (int)w.rows, (int)w.cols, (int)m,
                    NN_REAL_C(1.0), ap, (int)ldap, d_cur, (int)d_ld,
                    beta_w, dw, (int)w.cols);

      if (l > 1) {
        NN_CBLAS_GEMM(CblasRowMajor, CblasNoTrans, CblasTrans,
                      (int)m, (int)w.rows, (int)w.cols,
                      NN_REAL_C(1.0), d_cur, (int)d_ld, w.s, (int)w.stride,
                      NN_REAL_C(0.0), d_nxt, (int)d_ld);
        const nn_real *az = need_z ? z_ptrs[l - 1] : ap;
        nn__dact_and_db(d_nxt, d_ld, az, act_lds[l - 1], gbuf + ws->b_off[l - 2], m, w.rows, nn.act);
        nn_real *tmp = d_cur; d_cur = d_nxt; d_nxt = tmp;
      }
    }
    first_tile = false;
  }
  ws->dp_cost[tid] = cost;
}

struct nn__ReduceCtx {
  nn_real *dst;       // ng.param_data (unfused) or nn.param_data (fused)
  nn_real *v;         // NULL if unfused
  nn_real *m;         // NULL if unfused
  struct nn__Workspace *ws;
  int nt;
  nn_real inv_b;
  nn__AdamParams ap;
};

static void nn__reduce_worker(int tid, int nt, void *vctx) {
  struct nn__ReduceCtx *c = (struct nn__ReduceCtx *)vctx;
  struct nn__Workspace *ws = c->ws;
  size_t s0, s1;
  nn__split_aligned(ws->p_pad, tid, nt, NN_ALIGN_ELEMS, &s0, &s1);
  if (s0 >= s1) return;
  const nn_real *grad_base = ws->dp_grad;
  size_t p_pad = ws->p_pad;
  int src_nt = c->nt;
  nn_real inv_b = c->inv_b;
  nn_real *dst = c->dst;

  if (!c->v) {
    // Unfused: reduce directly into ng.param_data
    size_t j = s0;
#ifdef NN_USE_AVX2_F32
    __m256 vinv = _mm256_set1_ps(inv_b);
    for (; j + 8 <= s1; j += 8) {
      __m256 acc = _mm256_loadu_ps(grad_base + j);
      for (int t = 1; t < src_nt; t++) {
        acc = _mm256_add_ps(acc, _mm256_loadu_ps(grad_base + (size_t)t * p_pad + j));
      }
      _mm256_storeu_ps(dst + j, _mm256_mul_ps(acc, vinv));
    }
#endif
    for (; j < s1; j++) {
      nn_real acc = grad_base[j];
      for (int t = 1; t < src_nt; t++) acc += grad_base[(size_t)t * p_pad + j];
      dst[j] = acc * inv_b;
    }
  } else {
    // Fused: reduce in YMM registers and immediately update nn, v, m!
    nn_real *v = c->v;
    nn_real *m = c->m;
    const nn__AdamParams *ap = &c->ap;
    size_t j = s0;
#ifdef NN_USE_AVX2_F32
    const __m256 vinv = _mm256_set1_ps(inv_b);
    const __m256 vb1 = _mm256_set1_ps(ap->b1);
    const __m256 vb2 = _mm256_set1_ps(ap->b2);
    const __m256 vom1 = _mm256_set1_ps(ap->omb1);
    const __m256 vom2 = _mm256_set1_ps(ap->omb2);
    const __m256 vat = _mm256_set1_ps(ap->alpha_t);
    const __m256 veps = _mm256_set1_ps(ap->eps_hat);
    const __m256 vwd = _mm256_set1_ps(ap->wd_mul);
    for (; j + 8 <= s1; j += 8) {
      __m256 acc = _mm256_loadu_ps(grad_base + j);
      for (int t = 1; t < src_nt; t++) {
        acc = _mm256_add_ps(acc, _mm256_loadu_ps(grad_base + (size_t)t * p_pad + j));
      }
      __m256 g0 = _mm256_mul_ps(acc, vinv);
      __m256 v0 = _mm256_fmadd_ps(vom2, _mm256_mul_ps(g0, g0), _mm256_mul_ps(vb2, _mm256_loadu_ps(v + j)));
      __m256 m0 = _mm256_fmadd_ps(vom1, g0, _mm256_mul_ps(vb1, _mm256_loadu_ps(m + j)));
      _mm256_storeu_ps(v + j, v0);
      _mm256_storeu_ps(m + j, m0);
      __m256 p0 = _mm256_mul_ps(_mm256_loadu_ps(dst + j), vwd);
      __m256 d0 = _mm256_div_ps(_mm256_mul_ps(vat, m0), _mm256_add_ps(_mm256_sqrt_ps(v0), veps));
      _mm256_storeu_ps(dst + j, _mm256_sub_ps(p0, d0));
    }
#endif
    for (; j < s1; j++) {
      nn_real acc = grad_base[j];
      for (int t = 1; t < src_nt; t++) acc += grad_base[(size_t)t * p_pad + j];
      nn_real gr = acc * inv_b;
      nn_real vv = ap->b2 * v[j] + ap->omb2 * gr * gr;
      nn_real mm = ap->b1 * m[j] + ap->omb1 * gr;
      v[j] = vv;
      m[j] = mm;
      dst[j] = dst[j] * ap->wd_mul - (ap->alpha_t * mm) / (ap->eps_hat + NN_SQRT(vv));
    }
  }
}

// Regime 2: Intra-op slab-parallel (per-layer optimal column vs row splitting)
struct nn__SpFwdCtx {
  const nn_real *A;
  size_t lda;
  const nn_real *W;
  size_t ldw;
  const nn_real *b;
  nn_real *Z;
  nn_real *Z_save;
  size_t ldz;
  size_t B, n_in, n_out;
  nnAct act;
  bool do_act;
  bool split_cols;
};

static void nn__sp_fwd_worker(int tid, int nt, void *vctx) {
  struct nn__SpFwdCtx *c = (struct nn__SpFwdCtx *)vctx;
  if (!c->split_cols) {
    size_t b0 = (c->B * (size_t)tid) / (size_t)nt;
    size_t b1 = (c->B * (size_t)(tid + 1)) / (size_t)nt;
    if (b0 >= b1) return;
    size_t m = b1 - b0;
    nn_real *zp = c->Z + b0 * c->ldz;
    nn_real *zs = c->Z_save ? (c->Z_save + b0 * c->ldz) : NULL;
    nn__linear_fwd(c->A + b0 * c->lda, c->lda, c->W, c->ldw, c->b,
                   zp, c->ldz, zs, c->ldz, m, c->n_out, c->n_in, c->act, c->do_act);
  } else {
    size_t j0, j1;
    nn__split_aligned(c->n_out, tid, nt, NN_ALIGN_ELEMS, &j0, &j1);
    if (j0 >= j1) return;
    size_t n = j1 - j0;
    nn_real *zp = c->Z + j0;
    nn_real *zs = c->Z_save ? (c->Z_save + j0) : NULL;
    nn__linear_fwd(c->A, c->lda, c->W + j0, c->ldw, c->b + j0,
                   zp, c->ldz, zs, c->ldz, c->B, n, c->n_in, c->act, c->do_act);
  }
}

struct nn__SpLossCtx {
  const nn_real *A;
  const nn_real *Z_opt;
  size_t lda;
  const nn_real *b;
  const nn_real *Y;
  size_t ldy;
  nn_real *D;
  size_t ldd;
  nn_real *db_base;
  size_t db_ld;
  size_t B, n_out;
  nnAct act;
  nnLoss loss;
  double partial[NN_MAX_THREADS];
};

static void nn__sp_loss_worker(int tid, int nt, void *vctx) {
  struct nn__SpLossCtx *c = (struct nn__SpLossCtx *)vctx;
  size_t b0 = (c->B * (size_t)tid) / (size_t)nt;
  size_t b1 = (c->B * (size_t)(tid + 1)) / (size_t)nt;
  nn_real *db = c->db_base + (size_t)tid * c->db_ld;
  memset(db, 0, c->n_out * sizeof(nn_real));
  if (b0 >= b1) { c->partial[tid] = 0.0; return; }
  if (c->loss == NN_LOSS_SOFTMAX_CE) {
    c->partial[tid] = nn__softmax_ce_bwd(c->A + b0 * c->lda, c->lda, c->b,
                                         c->Y + b0 * c->ldy, c->ldy,
                                         c->D + b0 * c->ldd, c->ldd,
                                         db, b1 - b0, c->n_out);
  } else {
    c->partial[tid] = nn__mse_bwd(c->A + b0 * c->lda, c->lda,
                                  c->Z_opt ? (c->Z_opt + b0 * c->lda) : NULL, c->lda,
                                  c->Y + b0 * c->ldy, c->ldy,
                                  c->D + b0 * c->ldd, c->ldd,
                                  db, b1 - b0, c->n_out, c->act);
  }
}

struct nn__SpDwCtx {
  const nn_real *A;
  size_t lda;
  const nn_real *D;
  size_t ldd;
  nn_real *W;         // used when fused
  nn_real *v;         // NULL when unfused
  nn_real *m;         // NULL when unfused
  nn_real *dW;        // used when unfused
  size_t ldw;
  nn_real *tile_base; // per-thread L2-resident dW scratch when fused
  size_t B, n_in, n_out;
  nn_real inv_b;
  bool split_in;
  nn__AdamParams ap;
};

static void nn__sp_dw_worker(int tid, int nt, void *vctx) {
  struct nn__SpDwCtx *c = (struct nn__SpDwCtx *)vctx;
  if (!c->v) {
    // Unfused: write dW directly into ng.weights[l]
    if (c->split_in) {
      size_t i0 = (c->n_in * (size_t)tid) / (size_t)nt;
      size_t i1 = (c->n_in * (size_t)(tid + 1)) / (size_t)nt;
      if (i0 >= i1) return;
      NN_CBLAS_GEMM(CblasRowMajor, CblasTrans, CblasNoTrans,
                    (int)(i1 - i0), (int)c->n_out, (int)c->B,
                    c->inv_b, c->A + i0, (int)c->lda,
                    c->D, (int)c->ldd,
                    NN_REAL_C(0.0), c->dW + i0 * c->ldw, (int)c->ldw);
    } else {
      size_t j0, j1;
      nn__split_aligned(c->n_out, tid, nt, NN_ALIGN_ELEMS, &j0, &j1);
      if (j0 >= j1) return;
      NN_CBLAS_GEMM(CblasRowMajor, CblasTrans, CblasNoTrans,
                    (int)c->n_in, (int)(j1 - j0), (int)c->B,
                    c->inv_b, c->A, (int)c->lda,
                    c->D + j0, (int)c->ldd,
                    NN_REAL_C(0.0), c->dW + j0, (int)c->ldw);
    }
    return;
  }

  // Fused: compute dW sub-slab into L2-resident thread tile, then immediately AdamW-update W, v, m!
  nn_real *tile = c->tile_base + (size_t)tid * NN_DW_TILE_ELEMS;
  if (c->split_in) {
    size_t i0 = (c->n_in * (size_t)tid) / (size_t)nt;
    size_t i1 = (c->n_in * (size_t)(tid + 1)) / (size_t)nt;
    if (i0 >= i1) return;
    size_t chunk_r = NN_DW_TILE_ELEMS / c->n_out;
    if (chunk_r < 1) chunk_r = 1;
    for (size_t ir = i0; ir < i1; ir += chunk_r) {
      size_t rm = i1 - ir < chunk_r ? i1 - ir : chunk_r;
      NN_CBLAS_GEMM(CblasRowMajor, CblasTrans, CblasNoTrans,
                    (int)rm, (int)c->n_out, (int)c->B,
                    c->inv_b, c->A + ir, (int)c->lda,
                    c->D, (int)c->ldd,
                    NN_REAL_C(0.0), tile, (int)c->n_out);
      nn__adamw_slice(c->W + ir * c->ldw, tile,
                      c->v + ir * c->ldw, c->m + ir * c->ldw,
                      rm * c->n_out, &c->ap);
    }
  } else {
    size_t j0, j1;
    nn__split_aligned(c->n_out, tid, nt, NN_ALIGN_ELEMS, &j0, &j1);
    if (j0 >= j1) return;
    size_t chunk_c = NN_DW_TILE_ELEMS / c->n_in;
    if (chunk_c < NN_ALIGN_ELEMS) chunk_c = NN_ALIGN_ELEMS;
    for (size_t jc = j0; jc < j1; jc += chunk_c) {
      size_t cm = j1 - jc < chunk_c ? j1 - jc : chunk_c;
      NN_CBLAS_GEMM(CblasRowMajor, CblasTrans, CblasNoTrans,
                    (int)c->n_in, (int)cm, (int)c->B,
                    c->inv_b, c->A, (int)c->lda,
                    c->D + jc, (int)c->ldd,
                    NN_REAL_C(0.0), tile, (int)cm);
      for (size_t r = 0; r < c->n_in; r++) {
        nn__adamw_slice(c->W + r * c->ldw + jc, tile + r * cm,
                        c->v + r * c->ldw + jc, c->m + r * c->ldw + jc,
                        cm, &c->ap);
      }
    }
  }
}

struct nn__SpDzCtx {
  const nn_real *D_cur;
  size_t ldd;
  const nn_real *W;
  size_t ldw;
  const nn_real *AZ_prev;
  size_t ldap;
  nn_real *D_prev;
  nn_real *db_base;
  size_t db_ld;
  size_t B, n_in, n_out;
  nnAct act;
  bool split_cols;
};

static void nn__sp_dz_worker(int tid, int nt, void *vctx) {
  struct nn__SpDzCtx *c = (struct nn__SpDzCtx *)vctx;
  if (!c->split_cols) {
    nn_real *db = c->db_base + (size_t)tid * c->db_ld;
    memset(db, 0, c->n_in * sizeof(nn_real));
    size_t b0 = (c->B * (size_t)tid) / (size_t)nt;
    size_t b1 = (c->B * (size_t)(tid + 1)) / (size_t)nt;
    if (b0 >= b1) return;
    size_t m = b1 - b0;
    nn_real *dp = c->D_prev + b0 * c->ldd;
    NN_CBLAS_GEMM(CblasRowMajor, CblasNoTrans, CblasTrans,
                  (int)m, (int)c->n_in, (int)c->n_out,
                  NN_REAL_C(1.0), c->D_cur + b0 * c->ldd, (int)c->ldd,
                  c->W, (int)c->ldw, NN_REAL_C(0.0), dp, (int)c->ldd);
    nn__dact_and_db(dp, c->ldd, c->AZ_prev + b0 * c->ldap, c->ldap, db, m, c->n_in, c->act);
  } else {
    size_t i0, i1;
    nn__split_aligned(c->n_in, tid, nt, NN_ALIGN_ELEMS, &i0, &i1);
    if (i0 >= i1) return;
    size_t n = i1 - i0;
    nn_real *db_disjoint = c->db_base;
    memset(db_disjoint + i0, 0, n * sizeof(nn_real));
    nn_real *dp = c->D_prev + i0;
    NN_CBLAS_GEMM(CblasRowMajor, CblasNoTrans, CblasTrans,
                  (int)c->B, (int)n, (int)c->n_out,
                  NN_REAL_C(1.0), c->D_cur, (int)c->ldd,
                  c->W + i0 * c->ldw, (int)c->ldw, NN_REAL_C(0.0), dp, (int)c->ldd);
    nn__dact_and_db(dp, c->ldd, c->AZ_prev + i0, c->ldap, db_disjoint + i0, c->B, n, c->act);
  }
}

static inline void nn__reduce_db(nn_real * __restrict dst, const nn_real * __restrict db_base,
                                 size_t db_ld, int nt, size_t n, nn_real inv_b, bool split_rows) {
  size_t j = 0;
  if (!split_rows) {
#ifdef NN_USE_AVX2_F32
    __m256 vinv = _mm256_set1_ps(inv_b);
    for (; j + 8 <= n; j += 8) {
      _mm256_storeu_ps(dst + j, _mm256_mul_ps(_mm256_loadu_ps(db_base + j), vinv));
    }
#endif
    for (; j < n; j++) dst[j] = db_base[j] * inv_b;
    return;
  }
#ifdef NN_USE_AVX2_F32
  __m256 vinv = _mm256_set1_ps(inv_b);
  for (; j + 8 <= n; j += 8) {
    __m256 s = _mm256_loadu_ps(db_base + j);
    for (int t = 1; t < nt; t++) s = _mm256_add_ps(s, _mm256_loadu_ps(db_base + (size_t)t * db_ld + j));
    _mm256_storeu_ps(dst + j, _mm256_mul_ps(s, vinv));
  }
#endif
  for (; j < n; j++) {
    nn_real s = db_base[j];
    for (int t = 1; t < nt; t++) s += db_base[(size_t)t * db_ld + j];
    dst[j] = s * inv_b;
  }
}

static double nn__backprop_impl(nNet nn, nNet *ng_opt, nNet *v_opt, nNet *m_opt,
                                Mat in, Mat out, const nn__AdamParams *ap_opt) {
  assert(in.rows == out.rows && in.rows > 0);
  assert(nnInput(nn).cols == in.cols && nnOutput(nn).cols == out.cols);
  assert(nn.l <= NN_MAX_LAYERS);

  bool fused = (v_opt != NULL && m_opt != NULL && ap_opt != NULL);
  nn__pool_ensure();
  struct nn__Workspace *ws = nn.ws;
  size_t B = in.rows;
  size_t L = nn.l;
  int T = nn__pool.n_threads;
  nn_real inv_b = (nn_real)(1.0 / (double)B);
  bool need_z = nn__act_needs_z(nn.act);

  // Single-thread fast path
  if (T <= 1 || B == 1) {
    size_t tile = ws->max_w <= 128 ? 128 : 64;
    if (tile > B) tile = B;
    nn__ws_ensure_dp(ws, nn, 1, tile);
    nn_real *gbuf = fused ? ws->dp_grad : ng_opt->param_data;
    for (size_t l = 0; l < L; l++) memset(gbuf + ws->b_off[l], 0, nn.biases[l].cols * sizeof(nn_real));

    nn_real *act_ptrs[NN_MAX_LAYERS];
    nn_real *z_ptrs[NN_MAX_LAYERS];
    size_t act_lds[NN_MAX_LAYERS];
    size_t pos = 0;
    for (size_t l = 1; l <= L; l++) {
      size_t ld = NN_PAD(nn.acts[l].cols);
      act_ptrs[l] = ws->dp_buf + pos;
      act_lds[l] = ld;
      pos += tile * ld;
      if (need_z) { z_ptrs[l] = ws->dp_buf + pos; pos += tile * ld; }
      else z_ptrs[l] = NULL;
    }
    size_t d_ld = NN_PAD(ws->max_w);
    nn_real *d0 = ws->dp_buf + pos; pos += tile * d_ld;
    nn_real *d1 = ws->dp_buf + pos;

    double cost = 0.0;
    bool first_tile = true;
    for (size_t off = 0; off < B; off += tile) {
      size_t m = B - off < tile ? B - off : tile;
      const nn_real *in_p = &mat_at(in, off, 0);
      const nn_real *out_p = &mat_at(out, off, 0);
      for (size_t l = 0; l < L; l++) {
        const nn_real *ap = (l == 0) ? in_p : act_ptrs[l];
        size_t ldap = (l == 0) ? in.stride : act_lds[l];
        Mat w = nn.weights[l];
        bool do_act = (l + 1 < L || nn.loss == NN_LOSS_MSE);
        nn__linear_fwd(ap, ldap, w.s, w.stride, nn.biases[l].s,
                       act_ptrs[l + 1], act_lds[l + 1],
                       (do_act && need_z) ? z_ptrs[l + 1] : NULL, act_lds[l + 1],
                       m, w.cols, w.rows, nn.act, do_act);
      }
      nn_real *d_cur = d0, *d_nxt = d1;
      if (nn.loss == NN_LOSS_SOFTMAX_CE) {
        cost += nn__softmax_ce_bwd(act_ptrs[L], act_lds[L], nn.biases[L - 1].s,
                                   out_p, out.stride, d_cur, d_ld, gbuf + ws->b_off[L - 1], m, nn.acts[L].cols);
      } else {
        cost += nn__mse_bwd(act_ptrs[L], act_lds[L], need_z ? z_ptrs[L] : NULL, act_lds[L],
                            out_p, out.stride, d_cur, d_ld, gbuf + ws->b_off[L - 1], m, nn.acts[L].cols, nn.act);
      }
      nn_real alpha_w = (m == B) ? inv_b : NN_REAL_C(1.0);
      nn_real beta_w = first_tile ? NN_REAL_C(0.0) : NN_REAL_C(1.0);
      for (size_t l = L; l > 0; l--) {
        const nn_real *ap = (l == 1) ? in_p : act_ptrs[l - 1];
        size_t ldap = (l == 1) ? in.stride : act_lds[l - 1];
        Mat w = nn.weights[l - 1];
        NN_CBLAS_GEMM(CblasRowMajor, CblasTrans, CblasNoTrans,
                      (int)w.rows, (int)w.cols, (int)m,
                      alpha_w, ap, (int)ldap, d_cur, (int)d_ld,
                      beta_w, gbuf + ws->w_off[l - 1], (int)w.cols);
        if (l > 1) {
          NN_CBLAS_GEMM(CblasRowMajor, CblasNoTrans, CblasTrans,
                        (int)m, (int)w.rows, (int)w.cols,
                        NN_REAL_C(1.0), d_cur, (int)d_ld, w.s, (int)w.stride,
                        NN_REAL_C(0.0), d_nxt, (int)d_ld);
          const nn_real *az = need_z ? z_ptrs[l - 1] : ap;
          nn__dact_and_db(d_nxt, d_ld, az, act_lds[l - 1], gbuf + ws->b_off[l - 2], m, w.rows, nn.act);
          nn_real *tmp = d_cur; d_cur = d_nxt; d_nxt = tmp;
        }
      }
      first_tile = false;
    }
    if (B > tile) {
      for (size_t l = 0; l < L; l++) {
        NN_CBLAS_SCAL((int)(nn.weights[l].rows * nn.weights[l].cols), inv_b, gbuf + ws->w_off[l], 1);
      }
    }
    for (size_t l = 0; l < L; l++) {
      NN_CBLAS_SCAL((int)nn.biases[l].cols, inv_b, gbuf + ws->b_off[l], 1);
    }
    if (fused) {
      nn__adamw_slice(nn.param_data, gbuf, v_opt->param_data, m_opt->param_data, nn.param_padded, ap_opt);
    }
    return cost / (double)B;
  }

  // Regime selector:
  // Regime 1 (data-parallel): best when per-thread grads fit in L2 (<=384 KiB) or B/T is very large
  size_t p_bytes = nn.param_padded * sizeof(nn_real);
  bool use_dp = (B >= (size_t)T * 8) &&
                (p_bytes * (size_t)T <= 10u * 1024u * 1024u) &&
                (p_bytes <= 384u * 1024u || B >= (size_t)T * 64);

  if (use_dp) {
    size_t tile = ws->max_w <= 128 ? 128 : 64;
    nn__ws_ensure_dp(ws, nn, T, tile);
    struct nn__DpCtx ctx = {nn, in, out, tile};
    nnPoolRun(nn__dp_worker, &ctx);

    struct nn__ReduceCtx rctx = {
      .dst = fused ? nn.param_data : ng_opt->param_data,
      .v = fused ? v_opt->param_data : NULL,
      .m = fused ? m_opt->param_data : NULL,
      .ws = ws,
      .nt = T,
      .inv_b = inv_b,
      .ap = fused ? *ap_opt : (nn__AdamParams){0}
    };
    if (ws->p_pad >= 32768u) nnPoolRun(nn__reduce_worker, &rctx);
    else nn__reduce_worker(0, 1, &rctx);

    double total_cost = 0.0;
    for (int t = 0; t < T; t++) total_cost += ws->dp_cost[t];
    return total_cost / (double)B;
  }

  // Regime 2: Intra-op slab-parallel with per-layer optimal column/row splitting
  nn__ws_ensure_sp(ws, nn, B, T, fused);
  nn_real *act_ptrs[NN_MAX_LAYERS];
  nn_real *z_ptrs[NN_MAX_LAYERS];
  size_t act_lds[NN_MAX_LAYERS];
  size_t pos = 0;
  for (size_t l = 1; l <= L; l++) {
    size_t ld = NN_PAD(nn.acts[l].cols);
    act_ptrs[l] = ws->sp_buf + pos;
    act_lds[l] = ld;
    pos += B * ld;
    if (need_z) { z_ptrs[l] = ws->sp_buf + pos; pos += B * ld; }
    else z_ptrs[l] = NULL;
  }
  size_t d_ld = NN_PAD(ws->max_w);
  nn_real *d0 = ws->sp_buf + pos; pos += B * d_ld;
  nn_real *d1 = ws->sp_buf + pos;
  size_t db_ld = NN_PAD(ws->max_w);

  for (size_t l = 0; l < L; l++) {
    size_t n_in = nn.weights[l].rows, n_out = nn.weights[l].cols;
    bool split_cols = (n_out > B && n_out >= (size_t)T * 32) || (B < (size_t)T);
    bool do_act = (l + 1 < L || nn.loss == NN_LOSS_MSE);
    struct nn__SpFwdCtx fctx = {
      .A = (l == 0) ? in.s : act_ptrs[l],
      .lda = (l == 0) ? in.stride : act_lds[l],
      .W = nn.weights[l].s,
      .ldw = nn.weights[l].stride,
      .b = nn.biases[l].s,
      .Z = act_ptrs[l + 1],
      .Z_save = (do_act && need_z) ? z_ptrs[l + 1] : NULL,
      .ldz = act_lds[l + 1],
      .B = B, .n_in = n_in, .n_out = n_out,
      .act = nn.act, .do_act = do_act,
      .split_cols = split_cols
    };
    nnPoolRun(nn__sp_fwd_worker, &fctx);
  }

  nn_real *d_cur = d0, *d_nxt = d1;
  struct nn__SpLossCtx lctx = {
    .A = act_ptrs[L],
    .Z_opt = need_z ? z_ptrs[L] : NULL,
    .lda = act_lds[L],
    .b = nn.biases[L - 1].s,
    .Y = out.s, .ldy = out.stride,
    .D = d_cur, .ldd = d_ld,
    .db_base = ws->sp_db, .db_ld = db_ld,
    .B = B, .n_out = nn.acts[L].cols,
    .act = nn.act, .loss = nn.loss
  };
  nnPoolRun(nn__sp_loss_worker, &lctx);
  double cost = 0.0;
  for (int t = 0; t < T; t++) cost += lctx.partial[t];

  if (fused) {
    nn_real *tmp_db = ws->sp_dw_tile;
    nn__reduce_db(tmp_db, ws->sp_db, db_ld, T, nn.acts[L].cols, inv_b, true);
    nn__adamw_slice(nn.biases[L - 1].s, tmp_db, v_opt->biases[L - 1].s, m_opt->biases[L - 1].s,
                    nn.acts[L].cols, ap_opt);
  } else {
    nn__reduce_db(ng_opt->biases[L - 1].s, ws->sp_db, db_ld, T, nn.acts[L].cols, inv_b, true);
  }

  for (size_t l = L; l > 0; l--) {
    Mat w = nn.weights[l - 1];
    // Compute dZ BEFORE fused dW+AdamW updates w.s in-place!
    if (l > 1) {
      bool split_cols = (w.rows > B && w.rows >= (size_t)T * 32) || (B < (size_t)T);
      struct nn__SpDzCtx zctx = {
        .D_cur = d_cur, .ldd = d_ld,
        .W = w.s, .ldw = w.stride,
        .AZ_prev = need_z ? z_ptrs[l - 1] : act_ptrs[l - 1],
        .ldap = act_lds[l - 1],
        .D_prev = d_nxt,
        .db_base = ws->sp_db, .db_ld = db_ld,
        .B = B, .n_in = w.rows, .n_out = w.cols,
        .act = nn.act,
        .split_cols = split_cols
      };
      nnPoolRun(nn__sp_dz_worker, &zctx);
      if (fused) {
        nn_real *tmp_db = ws->sp_dw_tile;
        nn__reduce_db(tmp_db, ws->sp_db, db_ld, T, w.rows, inv_b, !split_cols);
        nn__adamw_slice(nn.biases[l - 2].s, tmp_db, v_opt->biases[l - 2].s, m_opt->biases[l - 2].s,
                        w.rows, ap_opt);
      } else {
        nn__reduce_db(ng_opt->biases[l - 2].s, ws->sp_db, db_ld, T, w.rows, inv_b, !split_cols);
      }
    }

    struct nn__SpDwCtx wctx = {
      .A = (l == 1) ? in.s : act_ptrs[l - 1],
      .lda = (l == 1) ? in.stride : act_lds[l - 1],
      .D = d_cur, .ldd = d_ld,
      .W = w.s,
      .v = fused ? v_opt->weights[l - 1].s : NULL,
      .m = fused ? m_opt->weights[l - 1].s : NULL,
      .dW = fused ? NULL : ng_opt->weights[l - 1].s,
      .ldw = w.stride,
      .tile_base = ws->sp_dw_tile,
      .B = B, .n_in = w.rows, .n_out = w.cols,
      .inv_b = inv_b,
      .split_in = (w.rows >= w.cols),
      .ap = fused ? *ap_opt : (nn__AdamParams){0}
    };
    nnPoolRun(nn__sp_dw_worker, &wctx);

    if (l > 1) {
      nn_real *tmp = d_cur; d_cur = d_nxt; d_nxt = tmp;
    }
  }
  return cost / (double)B;
}

double nnBackprop(nNet nn, nNet ng, Mat in, Mat out) {
  return nn__backprop_impl(nn, &ng, NULL, NULL, in, out, NULL);
}

double nnStepAdamW(nNet nn, nNet v, nNet m, Mat in, Mat out,
                   double b1, double b2, double r, double eps, double weight_decay, int iter) {
  nn__AdamParams ap = nn__adam_make_params(b1, b2, r, eps, weight_decay, iter);
  return nn__backprop_impl(nn, NULL, &v, &m, in, out, &ap);
}

double nnStepAdam(nNet nn, nNet v, nNet m, Mat in, Mat out,
                  double b1, double b2, double r, double eps, int iter) {
  return nnStepAdamW(nn, v, m, in, out, b1, b2, r, eps, 0.0, iter);
}

// ---- Stochastic Mini-Batching (O(N) index permutation + parallel gather) ----

struct nn__GatherCtx {
  Mat data;
  const uint32_t *perm;
  nn_real *dst_in;
  nn_real *dst_out;
  size_t in_cols, out_cols, batch;
};

static void nn__gather_worker(int tid, int nt, void *vctx) {
  struct nn__GatherCtx *c = (struct nn__GatherCtx *)vctx;
  size_t i0 = (c->batch * (size_t)tid) / (size_t)nt;
  size_t i1 = (c->batch * (size_t)(tid + 1)) / (size_t)nt;
  size_t in_bytes = c->in_cols * sizeof(nn_real);
  size_t out_bytes = c->out_cols * sizeof(nn_real);
  for (size_t i = i0; i < i1; i++) {
    const nn_real *src = &mat_at(c->data, c->perm[i], 0);
    memcpy(c->dst_in + i * c->in_cols, src, in_bytes);
    memcpy(c->dst_out + i * c->out_cols, src + c->in_cols, out_bytes);
  }
}

static void nn__stoc_gather(nNet nn, Mat data, size_t batch, size_t iter, Mat *s_in, Mat *s_out) {
  size_t in_cols = nnInput(nn).cols;
  size_t out_cols = nnOutput(nn).cols;
  assert(data.cols == in_cols + out_cols);
  assert(batch > 0 && batch <= data.rows);

  struct nn__Workspace *ws = nn.ws;
  size_t per_epoch = data.rows / batch;
  size_t b = iter % per_epoch;

  if (ws->perm_n != data.rows || ws->perm_src != data.s) {
    free(ws->perm);
    ws->perm = (uint32_t *)malloc(data.rows * sizeof(uint32_t));
    assert(ws->perm != NULL);
    for (size_t i = 0; i < data.rows; i++) ws->perm[i] = (uint32_t)i;
    ws->perm_n = data.rows;
    ws->perm_src = data.s;
  }
  if (b == 0 && data.rows >= 2) {
    for (size_t i = data.rows - 1; i > 0; i--) {
      size_t j = (size_t)(nn__rng_next() % (i + 1));
      uint32_t tmp = ws->perm[i];
      ws->perm[i] = ws->perm[j];
      ws->perm[j] = tmp;
    }
  }

  if (ws->batch_cap < batch) {
    free(ws->batch_in);
    free(ws->batch_out);
    ws->batch_in = (nn_real *)nnAllocAligned(batch * in_cols * sizeof(nn_real));
    ws->batch_out = (nn_real *)nnAllocAligned(batch * out_cols * sizeof(nn_real));
    ws->batch_cap = batch;
  }

  nn__pool_ensure();
  struct nn__GatherCtx gctx = {data, ws->perm + b * batch, ws->batch_in, ws->batch_out, in_cols, out_cols, batch};
  if (batch >= 256 && nn__pool.n_threads > 1) nnPoolRun(nn__gather_worker, &gctx);
  else nn__gather_worker(0, 1, &gctx);

  *s_in = (Mat){.rows = batch, .cols = in_cols, .stride = in_cols, .s = ws->batch_in};
  *s_out = (Mat){.rows = batch, .cols = out_cols, .stride = out_cols, .s = ws->batch_out};
}

double nnStocBackprop(nNet nn, nNet ng, Mat data, size_t batch, size_t iter) {
  Mat s_in, s_out;
  nn__stoc_gather(nn, data, batch, iter, &s_in, &s_out);
  return nnBackprop(nn, ng, s_in, s_out);
}

double nnStocStepAdamW(nNet nn, nNet v, nNet m, Mat data, size_t batch,
                       double b1, double b2, double r, double eps, double weight_decay, int iter) {
  Mat s_in, s_out;
  nn__stoc_gather(nn, data, batch, (size_t)iter, &s_in, &s_out);
  return nnStepAdamW(nn, v, m, s_in, s_out, b1, b2, r, eps, weight_decay, iter);
}

double nnStocStepAdam(nNet nn, nNet v, nNet m, Mat data, size_t batch,
                      double b1, double b2, double r, double eps, int iter) {
  return nnStocStepAdamW(nn, v, m, data, batch, b1, b2, r, eps, 0.0, iter);
}

// ---- Serialization (v2 + legacy v1 FP64 backward compatibility) ----

static bool nn__writeMat(Mat m, FILE *out) {
  for (size_t i = 0; i < m.rows; i++) {
    if (fwrite(&mat_at(m, i, 0), sizeof(nn_real), m.cols, out) != m.cols) return false;
  }
  return true;
}

static bool nn__readMatConvert(Mat m, FILE *in, uint8_t file_dtype) {
  if (file_dtype == sizeof(nn_real)) {
    for (size_t i = 0; i < m.rows; i++) {
      if (fread(&mat_at(m, i, 0), sizeof(nn_real), m.cols, in) != m.cols) return false;
    }
    return true;
  }
  if (file_dtype == 8) {
    double *tmp = (double *)malloc(m.cols * sizeof(double));
    if (!tmp) return false;
    bool ok = true;
    for (size_t i = 0; ok && i < m.rows; i++) {
      if (fread(tmp, sizeof(double), m.cols, in) != m.cols) { ok = false; break; }
      for (size_t j = 0; j < m.cols; j++) mat_at(m, i, j) = (nn_real)tmp[j];
    }
    free(tmp);
    return ok;
  }
  if (file_dtype == 4) {
    float *tmp = (float *)malloc(m.cols * sizeof(float));
    if (!tmp) return false;
    bool ok = true;
    for (size_t i = 0; ok && i < m.rows; i++) {
      if (fread(tmp, sizeof(float), m.cols, in) != m.cols) { ok = false; break; }
      for (size_t j = 0; j < m.cols; j++) mat_at(m, i, j) = (nn_real)tmp[j];
    }
    free(tmp);
    return ok;
  }
  return false;
}

// v2 format: "nn.h.m2\0" (8B) | meta[4] {dtype_bytes, act, loss, 0} | size_t l | size_t arch[l] | weights... | biases...
bool nnSave(nNet nn, FILE *out) {
  if (!out) return false;
  char magic[8] = {0};
  memcpy(magic, NN_MAGIC_V2, strlen(NN_MAGIC_V2));
  uint8_t meta[4] = {(uint8_t)sizeof(nn_real), (uint8_t)nn.act, (uint8_t)nn.loss, 0};
  size_t l = nn.l + 1;
  if (fwrite(magic, 1, 8, out) != 8) return false;
  if (fwrite(meta, 1, 4, out) != 4) return false;
  if (fwrite(&l, sizeof(l), 1, out) != 1) return false;
  for (size_t i = 0; i < l; i++) {
    size_t a = nn.acts[i].cols;
    if (fwrite(&a, sizeof(a), 1, out) != 1) return false;
  }
  for (size_t i = 0; i < nn.l; i++) {
    if (!nn__writeMat(nn.weights[i], out)) return false;
  }
  for (size_t i = 0; i < nn.l; i++) {
    if (!nn__writeMat(nn.biases[i], out)) return false;
  }
  return fflush(out) == 0 && !ferror(out);
}

bool nnLoad(FILE *in, nNet *out) {
  if (!in || !out) return false;

  char magic[8];
  if (fread(magic, 1, 8, in) != 8) return false;

  uint8_t file_dtype = 8;
  nnAct act = NN_ACT_SIGMOID;
  nnLoss loss = NN_LOSS_MSE;

  char v2_magic[8] = {0};
  memcpy(v2_magic, NN_MAGIC_V2, strlen(NN_MAGIC_V2));
  if (memcmp(magic, v2_magic, 8) == 0) {
    uint8_t meta[4];
    if (fread(meta, 1, 4, in) != 4) return false;
    file_dtype = meta[0];
    if (file_dtype != 4 && file_dtype != 8) return false;
    if (meta[1] > NN_ACT_GELU || meta[2] > NN_LOSS_SOFTMAX_CE) return false;
    act = (nnAct)meta[1];
    loss = (nnLoss)meta[2];
  } else if (memcmp(magic, NN_MAGIC_V1, 8) != 0) {
    return false;
  }

  size_t l;
  if (fread(&l, sizeof(l), 1, in) != 1) return false;
  if (l < 2 || l > NN_MAX_LAYERS) return false;

  size_t *arch = (size_t *)malloc(l * sizeof(*arch));
  if (!arch) return false;
  bool ok = fread(arch, sizeof(*arch), l, in) == l;
  for (size_t i = 0; ok && i < l; i++) {
    if (arch[i] == 0 || arch[i] > NN_MAX_WIDTH) ok = false;
  }
  if (!ok) {
    free(arch);
    return false;
  }

  nNet nn = nnAllocEx(arch, l, act, loss);
  free(arch);
  for (size_t i = 0; ok && i < nn.l; i++) ok = nn__readMatConvert(nn.weights[i], in, file_dtype);
  for (size_t i = 0; ok && i < nn.l; i++) ok = nn__readMatConvert(nn.biases[i], in, file_dtype);
  if (!ok) {
    nnFree(nn);
    return false;
  }
  *out = nn;
  return true;
}

#endif // nn_core
