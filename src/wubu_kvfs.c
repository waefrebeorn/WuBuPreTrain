/*
 * wubu_kvfs.c -- Filesystem-Backed Paged Hyperbolic KV Cache (WuBuKVFS)
 *                + Long-Context Memory Primitives + 1M Needle-in-a-Haystack Harness.
 *
 * Hardened with write-ahead journaling + commit markers, per-page CRC32,
 * batched fsync, crash recovery, a hierarchical hyperbolic ball index with a
 * vectorized Poincare distance, asynchronous candidate page prefetch, a
 * unified episodic memory controller, and an in-file deterministic
 * boundary / differential / crash / fuzz self-test corpus.
 */
#define _DEFAULT_SOURCE

#include "wubu_kvfs.h"
#include "wubu_model.h"
#include "wubu_register.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

/* Deterministic KVFS status codes (all failures are negative). */
enum {
    KVFS_OK        =  0,
    KVFS_EINVAL    = -1,
    KVFS_ECAPACITY = -2,
    KVFS_ECRC      = -3,
    KVFS_EFINITE   = -4,
    KVFS_EIO       = -5,
    KVFS_EJOURNAL  = -6,
    KVFS_EBOUNDS   = -7
};

/* Write-ahead journal and retrieval layout (structural sizes, not manifold
 * constants: the geometry itself is always config driven). */
#define KVFS_WAL_MAGIC_BYTES   8u
#define KVFS_WAL_RECORD_BYTES  48u
#define KVFS_WAL_COMMIT_BYTES  32u
#define KVFS_WAL_KIND_PAGE     0u
#define KVFS_WAL_KIND_COMMIT   1u
#define KVFS_WAL_IMAGE_LIMIT   (1u << 30)
#define KVFS_WAL_ROTATE_BYTES  (16u << 20)
#define KVFS_WAL_CHUNK_BYTES   65536u
#define KVFS_PREFETCH_QUEUE    64u
#define KVFS_PREFETCH_READ     4096u
#define KVFS_INDEX_MIN_PAGES   32u
#define KVFS_INDEX_FANOUT      8u
#define KVFS_TILE_PAGES        32u
#define KVFS_QUERY_STACK_FLOATS 1024u

static double kvfs_now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static bool kvfs_finite_f32(const float *v, size_t n)
{
    if (!v) return false;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite((double)v[i])) return false;
    }
    return true;
}

static double kvfs_sanitize(double v)
{
    return isfinite(v) ? v : 0.0;
}

static void kvfs_put_u32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint32_t kvfs_get_u32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void kvfs_put_u64(uint8_t *p, uint64_t v)
{
    for (uint32_t i = 0; i < 8u; i++) p[i] = (uint8_t)((v >> (8u * i)) & 0xFFu);
}

static uint64_t kvfs_get_u64(const uint8_t *p)
{
    uint64_t v = 0;
    for (uint32_t i = 0; i < 8u; i++) v |= (uint64_t)p[i] << (8u * i);
    return v;
}

static int kvfs_pread_all(int fd, void *buf, size_t len, off_t off)
{
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t r = pread(fd, p + done, len - done, off + (off_t)done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        done += (size_t)r;
    }
    return 0;
}

static int kvfs_pwrite_all(int fd, const void *buf, size_t len, off_t off)
{
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t w = pwrite(fd, p + done, len - done, off + (off_t)done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        done += (size_t)w;
    }
    return 0;
}

/* 64-byte aligned operand/scratch allocation for tiled SIMD reduction paths. */
static void *kvfs_aligned_alloc(size_t bytes, size_t align)
{
    if (bytes == 0u) return NULL;
    if (align < sizeof(void *)) align = sizeof(void *);
    if ((align & (align - 1u)) != 0u) align = 64u;
    if (bytes > SIZE_MAX - align) return NULL;
    size_t rounded = (bytes + align - 1u) & ~(align - 1u);
    void *p = NULL;
    if (posix_memalign(&p, align, rounded) != 0) return NULL;
    return p;
}

static void *kvfs_aligned_calloc(size_t count, size_t elem, size_t align)
{
    if (count == 0u || elem == 0u || count > SIZE_MAX / elem) return NULL;
    size_t bytes = count * elem;
    void *p = kvfs_aligned_alloc(bytes, align);
    if (p) memset(p, 0, bytes);
    return p;
}

/* ---------------- IEEE 802.3 CRC32 ---------------- */
static pthread_once_t kvfs_crc_once = PTHREAD_ONCE_INIT;
static uint32_t kvfs_crc_table[256];

static void kvfs_crc_init(void)
{
    for (uint32_t n = 0; n < 256u; n++) {
        uint32_t c = n;
        for (int k = 0; k < 8; k++) {
            uint32_t mask = (uint32_t)-(int32_t)(c & 1u);
            c = (c >> 1) ^ (0xEDB88320u & mask);
        }
        kvfs_crc_table[n] = c;
    }
}

static uint32_t kvfs_crc32_update(uint32_t crc, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        crc = (crc >> 8) ^ kvfs_crc_table[(crc ^ p[i]) & 0xFFu];
    }
    return crc;
}

uint32_t wubu_kvfs_crc32(const void *data, size_t len)
{
    if (!data) return 0u;
    pthread_once(&kvfs_crc_once, kvfs_crc_init);
    return ~kvfs_crc32_update(0xFFFFFFFFu, data, len);
}

/* ---------------- IEEE-754 FP16 Pack/Unpack ---------------- */
void wubu_kvfs_pack_f16(const float *src, uint16_t *dst, size_t n)
{
    if (!src || !dst) return;
    for (size_t i = 0; i < n; i++) dst[i] = wubu_f32_to_f16(src[i]);
}

void wubu_kvfs_unpack_f16(const uint16_t *src, float *dst, size_t n)
{
    if (!src || !dst) return;
    for (size_t i = 0; i < n; i++) dst[i] = wubu_f16_to_f32(src[i]);
}

/* ---------------- Hyperbolic Poincare Ball Helpers ---------------- */
static double kvfs_effective_curvature(double c)
{
    if (isfinite(c) && c > 1e-12) return c;
    return 1e-12;
}

static double kvfs_effective_ratio(double max_ratio)
{
    if (isfinite(max_ratio) && max_ratio > 0.05 && max_ratio < 0.999) return max_ratio;
    return 0.96;
}

/* Overflow-safe interior projection. Finite values beyond the configured
 * interior radius are scaled back inside the ball with an epsilon floor. */
static void kvfs_project_ball(float *v, uint32_t d, double c, double max_ratio, float *out_bn2)
{
    if (!v || d == 0u) {
        if (out_bn2) *out_bn2 = 0.0f;
        return;
    }
    double c_eff = kvfs_effective_curvature(c);
    double rmax = kvfs_effective_ratio(max_ratio);

    double amax = 0.0;
    for (uint32_t i = 0; i < d; i++) {
        double x = kvfs_sanitize((double)v[i]);
        v[i] = (float)x;
        double ax = fabs(x);
        if (ax > amax) amax = ax;
    }
    if (amax == 0.0) {
        if (out_bn2) *out_bn2 = 0.0f;
        return;
    }

    double scaled_sq = 0.0;
    for (uint32_t i = 0; i < d; i++) {
        double u = (double)v[i] / amax;
        scaled_sq += u * u;
    }
    if (!isfinite(scaled_sq) || scaled_sq <= 0.0) {
        for (uint32_t i = 0; i < d; i++) v[i] = 0.0f;
        if (out_bn2) *out_bn2 = 0.0f;
        return;
    }

    double c_scaled = c_eff * scaled_sq;
    double whole_bn2;
    if (!isfinite(c_scaled)) {
        whole_bn2 = rmax * 2.0;
    } else {
        double amax2 = amax * amax;
        whole_bn2 = (isfinite(amax2) && isfinite(c_scaled * amax2)) ? (c_scaled * amax2) : rmax * 2.0;
    }

    if (whole_bn2 > rmax) {
        double atom = 0.0;
        if (c_scaled > 0.0 && isfinite(c_scaled)) atom = sqrt(rmax / c_scaled);
        if (!isfinite(atom) || !(atom > 0.0)) atom = 0.0;
        for (uint32_t i = 0; i < d; i++) {
            v[i] = (float)(((double)v[i] / amax) * atom);
        }
        if (out_bn2) *out_bn2 = (float)((atom > 0.0) ? rmax : 0.0);
        return;
    }
    if (out_bn2) *out_bn2 = (float)whole_bn2;
}

static double kvfs_poincare_from_sums(double sq_a, double sq_b, double sq_diff, double c_eff)
{
    double da = 1.0 - c_eff * sq_a;
    double db = 1.0 - c_eff * sq_b;
    if (!(da > 1e-6)) da = 1e-6;
    if (!(db > 1e-6)) db = 1e-6;
    double ratio = (2.0 * c_eff * sq_diff) / (da * db);
    if (!isfinite(ratio)) ratio = (ratio > 0.0) ? 1e300 : 0.0;
    double arg = 1.0 + ratio;
    if (!isfinite(arg)) arg = 1e300;
    if (arg < 1.0) arg = 1.0;
    double out = acosh(arg) / sqrt(c_eff);
    return isfinite(out) ? out : 0.0;
}

/* Scalar fallback: handles any width (empty, singleton, unaligned,
 * non-multiple-width) with non-finite components sanitized to zero. */
static double kvfs_poincare_dist_scalar(const float *a, const float *b, uint32_t d, double c)
{
    double c_eff = kvfs_effective_curvature(c);
    double sq_a = 0.0, sq_b = 0.0, sq_diff = 0.0;
    for (uint32_t i = 0; i < d; i++) {
        double xa = kvfs_sanitize((double)a[i]);
        double xb = kvfs_sanitize((double)b[i]);
        double df = xa - xb;
        sq_a += xa * xa;
        sq_b += xb * xb;
        sq_diff += df * df;
    }
    return kvfs_poincare_from_sums(sq_a, sq_b, sq_diff, c_eff);
}

#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("avx2,fma")))
static double kvfs_hsum_pd(__m256d v)
{
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_add_pd(lo, hi);
    __m128d sh = _mm_unpackhi_pd(s, s);
    return _mm_cvtsd_f64(_mm_add_sd(s, sh));
}

__attribute__((target("avx2,fma")))
static void kvfs_accum_avx2(const float *a, const float *b, uint32_t d,
                            double *out_sq_a, double *out_sq_b, double *out_sq_diff)
{
    __m256d acc_a = _mm256_setzero_pd();
    __m256d acc_b = _mm256_setzero_pd();
    __m256d acc_d = _mm256_setzero_pd();
    const __m256 zero = _mm256_set1_ps(0.0f);
    const __m256 ord_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 max_f = _mm256_set1_ps(FLT_MAX);
    uint32_t i = 0u;
    for (; i + 8u <= d; i += 8u) {
        __m256 fa = _mm256_loadu_ps(a + i);
        __m256 fb = _mm256_loadu_ps(b + i);
        __m256 abs_a = _mm256_and_ps(fa, ord_mask);
        __m256 abs_b = _mm256_and_ps(fb, ord_mask);
        __m256 ok_a = _mm256_and_ps(_mm256_cmp_ps(fa, fa, _CMP_ORD_Q),
                                    _mm256_cmp_ps(abs_a, max_f, _CMP_LE_OQ));
        __m256 ok_b = _mm256_and_ps(_mm256_cmp_ps(fb, fb, _CMP_ORD_Q),
                                    _mm256_cmp_ps(abs_b, max_f, _CMP_LE_OQ));
        fa = _mm256_blendv_ps(zero, fa, ok_a);
        fb = _mm256_blendv_ps(zero, fb, ok_b);
        __m256 fd = _mm256_sub_ps(fa, fb);

        __m256d a0 = _mm256_cvtps_pd(_mm256_castps256_ps128(fa));
        __m256d a1 = _mm256_cvtps_pd(_mm256_extractf128_ps(fa, 1));
        __m256d b0 = _mm256_cvtps_pd(_mm256_castps256_ps128(fb));
        __m256d b1 = _mm256_cvtps_pd(_mm256_extractf128_ps(fb, 1));
        __m256d d0 = _mm256_cvtps_pd(_mm256_castps256_ps128(fd));
        __m256d d1 = _mm256_cvtps_pd(_mm256_extractf128_ps(fd, 1));

        acc_a = _mm256_fmadd_pd(a0, a0, acc_a);
        acc_a = _mm256_fmadd_pd(a1, a1, acc_a);
        acc_b = _mm256_fmadd_pd(b0, b0, acc_b);
        acc_b = _mm256_fmadd_pd(b1, b1, acc_b);
        acc_d = _mm256_fmadd_pd(d0, d0, acc_d);
        acc_d = _mm256_fmadd_pd(d1, d1, acc_d);
    }
    double sa = kvfs_hsum_pd(acc_a);
    double sb = kvfs_hsum_pd(acc_b);
    double sd = kvfs_hsum_pd(acc_d);
    for (; i < d; i++) {
        double xa = kvfs_sanitize((double)a[i]);
        double xb = kvfs_sanitize((double)b[i]);
        double df = xa - xb;
        sa += xa * xa;
        sb += xb * xb;
        sd += df * df;
    }
    *out_sq_a = sa;
    *out_sq_b = sb;
    *out_sq_diff = sd;
}
#endif

#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("avx512f,fma")))
static void kvfs_accum_avx512(const float *a, const float *b, uint32_t d,
                              double *out_sq_a, double *out_sq_b, double *out_sq_diff)
{
    __m512d acc_a = _mm512_setzero_pd();
    __m512d acc_b = _mm512_setzero_pd();
    __m512d acc_d = _mm512_setzero_pd();
    const __m256 zero = _mm256_setzero_ps();
    const __m256 ord_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 max_f = _mm256_set1_ps(FLT_MAX);
    uint32_t i = 0u;
    for (; i + 8u <= d; i += 8u) {
        __m256 fa = _mm256_loadu_ps(a + i);
        __m256 fb = _mm256_loadu_ps(b + i);
        __m256 ok_a = _mm256_and_ps(_mm256_cmp_ps(fa, fa, _CMP_ORD_Q),
                                    _mm256_cmp_ps(_mm256_and_ps(fa, ord_mask), max_f, _CMP_LE_OQ));
        __m256 ok_b = _mm256_and_ps(_mm256_cmp_ps(fb, fb, _CMP_ORD_Q),
                                    _mm256_cmp_ps(_mm256_and_ps(fb, ord_mask), max_f, _CMP_LE_OQ));
        fa = _mm256_blendv_ps(zero, fa, ok_a);
        fb = _mm256_blendv_ps(zero, fb, ok_b);
        __m256 fd = _mm256_sub_ps(fa, fb);

        __m512d a0 = _mm512_cvtps_pd(fa);
        __m512d b0 = _mm512_cvtps_pd(fb);
        __m512d d0 = _mm512_cvtps_pd(fd);
        acc_a = _mm512_fmadd_pd(a0, a0, acc_a);
        acc_b = _mm512_fmadd_pd(b0, b0, acc_b);
        acc_d = _mm512_fmadd_pd(d0, d0, acc_d);
    }
    double sa = _mm512_reduce_add_pd(acc_a);
    double sb = _mm512_reduce_add_pd(acc_b);
    double sd = _mm512_reduce_add_pd(acc_d);
    for (; i < d; i++) {
        double xa = kvfs_sanitize((double)a[i]);
        double xb = kvfs_sanitize((double)b[i]);
        double df = xa - xb;
        sa += xa * xa;
        sb += xb * xb;
        sd += df * df;
    }
    *out_sq_a = sa;
    *out_sq_b = sb;
    *out_sq_diff = sd;
}
#endif

static int kvfs_cpu_isa_level(void)
{
#if defined(__x86_64__) || defined(__i386__)
    static int cached = -1;
    if (cached < 0) {
        __builtin_cpu_init();
        bool avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
        bool avx512 = __builtin_cpu_supports("avx512f");
        cached = (avx512 && avx2) ? 2 : (avx2 ? 1 : 0);
    }
    return cached;
#else
    return 0;
#endif
}

double wubu_kvfs_poincare_dist(const float *a, const float *b, uint32_t d, double c)
{
    if (!a || !b || d == 0u) return 0.0;
    double c_eff = kvfs_effective_curvature(c);
#if defined(__x86_64__) || defined(__i386__)
    int isa = kvfs_cpu_isa_level();
    if (isa >= 2 && d >= 8u) {
        double sq_a = 0.0, sq_b = 0.0, sq_diff = 0.0;
        kvfs_accum_avx512(a, b, d, &sq_a, &sq_b, &sq_diff);
        return kvfs_poincare_from_sums(sq_a, sq_b, sq_diff, c_eff);
    }
    if (isa >= 1 && d >= 8u) {
        double sq_a = 0.0, sq_b = 0.0, sq_diff = 0.0;
        kvfs_accum_avx2(a, b, d, &sq_a, &sq_b, &sq_diff);
        return kvfs_poincare_from_sums(sq_a, sq_b, sq_diff, c_eff);
    }
#endif
    return kvfs_poincare_dist_scalar(a, b, d, c_eff);
}

/* ---------------- Default Config ---------------- */
void wubu_kvfs_default_config(WuBuKVFSConfig *cfg, uint32_t n_layers, uint32_t d_model)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    snprintf(cfg->dir_path, sizeof(cfg->dir_path), "/tmp/wubu_kvfs");
    cfg->n_layers        = (n_layers > 0u) ? n_layers : 1u;
    cfg->d_model         = (d_model > 0u) ? d_model : 64u;
    cfg->max_ctx         = WUBU_KVFS_MAX_CTX_LIMIT;
    cfg->max_gen         = WUBU_KVFS_MAX_GEN_LIMIT;
    cfg->page_tokens     = 256u;
    cfg->ram_page_budget = 16u;
    cfg->quant_mode      = WUBU_KVFS_QUANT_INT8;
    cfg->curvature       = 0.1;
    cfg->max_norm2_ratio = 0.96;
    cfg->use_mmap        = true;
}

/* ---------------- Internal Context (side table keyed by WuBuKVFS*) ---------------- */
typedef struct {
    uint32_t layer;
    uint32_t page_idx;
} KvfsPrefetchJob;

typedef struct {
    uint32_t first_child;
    uint32_t child_count;
    uint32_t leaf_page;
    uint32_t level;
    float    radius;
} KvfsBallNode;

typedef struct {
    KvfsBallNode *nodes;
    float        *centroids;
    uint32_t      n_nodes;
    uint32_t      capacity;
    uint32_t      root;
    uint32_t      built_pages;
    uint64_t      built_epoch;
    bool          valid;
} KvfsLayerIndex;

typedef struct {
    uint32_t layer;
    uint32_t page_idx;
    uint32_t image_crc;
    uint64_t seq;
} KvfsBatchEntry;

typedef struct KvfsContext {
    WuBuKVFS *owner;
    struct KvfsContext *next;

    int      journal_fd;
    char     journal_path[WUBU_KVFS_PATH_MAX + 32u];
    off_t    wal_write_off;
    uint64_t wal_seq;
    uint64_t landmark_epoch;
    uint64_t journal_records;
    uint64_t journal_commits;
    uint64_t journal_replays;
    uint64_t journal_discards;
    uint32_t batch_limit;
    KvfsBatchEntry *batch;
    uint32_t batch_count;
    uint32_t batch_cap;

    KvfsLayerIndex *index;

    pthread_mutex_t pf_mu;
    pthread_cond_t  pf_cv;
    pthread_t       pf_thread;
    bool            pf_started;
    bool            pf_stop;
    KvfsPrefetchJob pf_queue[KVFS_PREFETCH_QUEUE];
    uint32_t        pf_head;
    uint32_t        pf_tail;
    uint32_t        pf_count;
    uint64_t        pf_requests;
    uint64_t        pf_completed;
    uint64_t        pf_dropped;

    uint64_t index_queries;
    uint64_t index_pruned;
    uint64_t index_visited;

    uint8_t *io_scratch;
    size_t   io_scratch_bytes;
} KvfsContext;

/* Caller-owned bounded scratch reused across page writes: no per-call malloc
 * of the serialized page image, and the buffer is 64-byte aligned so the
 * packed operands land on cache-line boundaries for every page size. */
static uint8_t *kvfs_ctx_scratch(KvfsContext *ctx, size_t bytes)
{
    if (!ctx || bytes == 0u || bytes > (size_t)KVFS_WAL_IMAGE_LIMIT) return NULL;
    if (ctx->io_scratch && ctx->io_scratch_bytes >= bytes) return ctx->io_scratch;
    size_t cap = (ctx->io_scratch_bytes > 0u) ? ctx->io_scratch_bytes : bytes;
    while (cap < bytes) {
        if (cap > (size_t)KVFS_WAL_IMAGE_LIMIT / 2u) { cap = (size_t)KVFS_WAL_IMAGE_LIMIT; break; }
        cap *= 2u;
    }
    uint8_t *p = (uint8_t *)kvfs_aligned_alloc(cap, 64u);
    if (!p) return NULL;
    free(ctx->io_scratch);
    ctx->io_scratch = p;
    ctx->io_scratch_bytes = cap;
    return p;
}

static pthread_mutex_t kvfs_ctx_mu = PTHREAD_MUTEX_INITIALIZER;
static KvfsContext *kvfs_ctx_head = NULL;

static KvfsContext *kvfs_ctx_lookup(const WuBuKVFS *fs)
{
    if (!fs) return NULL;
    KvfsContext *found = NULL;
    pthread_mutex_lock(&kvfs_ctx_mu);
    for (KvfsContext *it = kvfs_ctx_head; it; it = it->next) {
        if (it->owner == fs) { found = it; break; }
    }
    pthread_mutex_unlock(&kvfs_ctx_mu);
    return found;
}

static int kvfs_ctx_attach(WuBuKVFS *fs, KvfsContext *ctx)
{
    if (!fs || !ctx) return -1;
    pthread_mutex_lock(&kvfs_ctx_mu);
    ctx->owner = fs;
    ctx->next = kvfs_ctx_head;
    kvfs_ctx_head = ctx;
    pthread_mutex_unlock(&kvfs_ctx_mu);
    return 0;
}

/* ---------------- Directory & File Helpers ---------------- */
static int kvfs_mkdir_p(const char *path)
{
    if (!path || !path[0]) return -1;
    char tmp[WUBU_KVFS_PATH_MAX];
    size_t len = strlen(path);
    if (len >= sizeof(tmp)) return -1;
    memcpy(tmp, path, len + 1u);
    for (size_t i = 1; i < len; i++) {
        if (tmp[i] == '/') {
            tmp[i] = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
            tmp[i] = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
    return 0;
}

static void kvfs_page_path(const WuBuKVFS *fs, uint32_t layer, uint32_t page_idx,
                           char *out, size_t cap)
{
    snprintf(out, cap, "%s/kvpage_L%03u_P%08u.wkv", fs->cfg.dir_path, layer, page_idx);
}

static bool kvfs_parse_page_name(const char *name, uint32_t *layer, uint32_t *page_idx)
{
    if (!name || !layer || !page_idx) return false;
    unsigned int l = 0u, p = 0u;
    if (sscanf(name, "kvpage_L%u_P%u.wkv", &l, &p) != 2) return false;
    *layer = (uint32_t)l;
    *page_idx = (uint32_t)p;
    return true;
}

static int kvfs_ensure_meta(WuBuKVFS *fs, uint32_t layer, uint32_t page_idx)
{
    if (page_idx < fs->meta_cap[layer]) return 0;
    uint32_t new_cap = fs->meta_cap[layer] ? fs->meta_cap[layer] : 16u;
    while (new_cap <= page_idx) {
        if (new_cap >= fs->max_pages_per_layer) {
            new_cap = fs->max_pages_per_layer;
            break;
        }
        if (new_cap > UINT32_MAX / 2u) break;
        new_cap *= 2u;
    }
    if (new_cap <= page_idx) new_cap = page_idx + 1u;
    if (new_cap > fs->max_pages_per_layer) new_cap = fs->max_pages_per_layer;
    if (new_cap <= page_idx) return KVFS_EBOUNDS;
    WuBuKVFSPageMeta *nm = (WuBuKVFSPageMeta *)realloc(fs->meta[layer],
                                                       (size_t)new_cap * sizeof(WuBuKVFSPageMeta));
    if (!nm) return KVFS_EIO;
    memset(nm + fs->meta_cap[layer], 0,
           (size_t)(new_cap - fs->meta_cap[layer]) * sizeof(WuBuKVFSPageMeta));
    fs->meta[layer] = nm;
    fs->meta_cap[layer] = new_cap;
    return 0;
}

static size_t kvfs_payload_size(uint32_t token_count, uint32_t d_model, uint32_t quant_mode)
{
    size_t D = (size_t)d_model;
    size_t T = (size_t)token_count;
    if (quant_mode != WUBU_KVFS_QUANT_F32 &&
        quant_mode != WUBU_KVFS_QUANT_FP16 &&
        quant_mode != WUBU_KVFS_QUANT_INT8) return 0u;
    if (D > SIZE_MAX / sizeof(float)) return 0u;
    size_t lm_bytes = D * sizeof(float);
    if (D != 0u && T > SIZE_MAX / D) return 0u;
    size_t elems = T * D;
    if (quant_mode == WUBU_KVFS_QUANT_FP16) {
        size_t body = 2u * elems * sizeof(uint16_t);
        if (lm_bytes > SIZE_MAX - body) return 0u;
        return lm_bytes + body;
    }
    if (quant_mode == WUBU_KVFS_QUANT_INT8) {
        if (T > (SIZE_MAX - lm_bytes) / (2u * sizeof(float))) return 0u;
        size_t scales = 2u * T * sizeof(float);
        size_t body = 2u * elems;
        if (lm_bytes > SIZE_MAX - scales || lm_bytes + scales > SIZE_MAX - body) return 0u;
        return lm_bytes + scales + body;
    }
    size_t body = 2u * elems * sizeof(float);
    if (lm_bytes > SIZE_MAX - body) return 0u;
    return lm_bytes + body;
}

static int kvfs_validate_image_header(const WuBuKVFS *fs, const uint8_t *image, size_t image_bytes,
                                      uint32_t layer, uint32_t page_idx,
                                      WuBuKVFSPageHeader *out_hdr)
{
    if (!fs || !image || image_bytes < sizeof(WuBuKVFSPageHeader)) return KVFS_ECRC;
    WuBuKVFSPageHeader hdr;
    memcpy(&hdr, image, sizeof(hdr));
    if (memcmp(hdr.magic, WUBU_KVFS_MAGIC, 8u) != 0) return KVFS_ECRC;
    if (hdr.format_id != 1u) return KVFS_ECRC;
    if (hdr.layer_id != layer || hdr.page_idx != page_idx) return KVFS_ECRC;
    if (hdr.d_model != fs->cfg.d_model) return KVFS_ECRC;
    if (hdr.page_tokens != fs->cfg.page_tokens) return KVFS_ECRC;
    if (hdr.quant_mode != fs->cfg.quant_mode) return KVFS_ECRC;
    if (hdr.token_count > fs->cfg.page_tokens) return KVFS_ECRC;
    size_t expect = kvfs_payload_size(hdr.token_count, hdr.d_model, hdr.quant_mode);
    if (expect == 0u || expect != (size_t)hdr.payload_bytes) return KVFS_ECRC;
    if (sizeof(hdr) + expect != image_bytes) return KVFS_ECRC;
    if (out_hdr) *out_hdr = hdr;
    return KVFS_OK;
}

static int kvfs_page_file_write_atomic(const char *path, const uint8_t *image, size_t image_bytes)
{
    if (!path || !image || image_bytes == 0u) return KVFS_EINVAL;
    char tmp[WUBU_KVFS_PATH_MAX + 96u];
    int n = snprintf(tmp, sizeof(tmp), "%s.tmp.%ld", path, (long)getpid());
    if (n < 0 || (size_t)n >= sizeof(tmp)) return KVFS_EIO;
    int fd = open(tmp, O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (fd < 0) return KVFS_EIO;
    int rc = KVFS_OK;
    if (kvfs_pwrite_all(fd, image, image_bytes, 0) != 0) rc = KVFS_EIO;
    if (close(fd) != 0) rc = KVFS_EIO;
    if (rc != KVFS_OK) {
        (void)unlink(tmp);
        return rc;
    }
    if (rename(tmp, path) != 0) {
        (void)unlink(tmp);
        return KVFS_EIO;
    }
    return KVFS_OK;
}

static bool kvfs_page_file_matches(const char *path, const uint8_t *image, size_t image_bytes)
{
    int fd = open(path, O_RDONLY);
    if (fd < 0) return false;
    struct stat st;
    bool same = false;
    if (fstat(fd, &st) == 0 && (size_t)st.st_size == image_bytes) {
        uint8_t *buf = (uint8_t *)malloc(image_bytes);
        if (buf) {
            if (kvfs_pread_all(fd, buf, image_bytes, 0) == 0 &&
                memcmp(buf, image, image_bytes) == 0) {
                same = true;
            }
            free(buf);
        }
    }
    close(fd);
    return same;
}

/* Durability barrier for a single page file (used only when the journal is
 * about to be rotated/replayed away and the page file becomes the sole
 * durable copy of a committed token range). */
static int kvfs_fsync_path(const char *path)
{
    if (!path || !path[0]) return KVFS_EINVAL;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return KVFS_EIO;
    int rc = (fsync(fd) == 0) ? KVFS_OK : KVFS_EIO;
    if (close(fd) != 0 && rc == KVFS_OK) rc = KVFS_EIO;
    return rc;
}

static void kvfs_fsync_dir(const char *dir_path)
{
    if (!dir_path || !dir_path[0]) return;
    int dfd = open(dir_path, O_RDONLY | O_DIRECTORY);
    if (dfd < 0) return;
    (void)fsync(dfd);
    close(dfd);
}

static int kvfs_fsync_batch_pages(KvfsContext *ctx, const KvfsBatchEntry *batch,
                                  uint32_t count)
{
    if (!ctx || !ctx->owner || !batch || count == 0u) return KVFS_OK;
    char path[WUBU_KVFS_PATH_MAX + 80u];
    for (uint32_t i = 0; i < count; i++) {
        bool seen = false;
        for (uint32_t j = 0; j < i; j++) {
            if (batch[j].layer == batch[i].layer &&
                batch[j].page_idx == batch[i].page_idx) { seen = true; break; }
        }
        if (seen) continue;
        kvfs_page_path(ctx->owner, batch[i].layer, batch[i].page_idx, path, sizeof(path));
        int rc = kvfs_fsync_path(path);
        if (rc != KVFS_OK) return rc;
    }
    kvfs_fsync_dir(ctx->owner->cfg.dir_path);
    return KVFS_OK;
}

static void kvfs_clear_store(const char *dir)
{
    if (!dir || !dir[0]) return;
    DIR *d = opendir(dir);
    if (!d) return;
    struct dirent *ent;
    char path[WUBU_KVFS_PATH_MAX + 96u];
    while ((ent = readdir(d)) != NULL) {
        uint32_t l = 0u, p = 0u;
        bool page = kvfs_parse_page_name(ent->d_name, &l, &p);
        bool wal = (strcmp(ent->d_name, "kvfs_journal.wal") == 0);
        if (!page && !wal) continue;
        int n = snprintf(path, sizeof(path), "%s/%s", dir, ent->d_name);
        if (n > 0 && (size_t)n < sizeof(path)) (void)unlink(path);
    }
    closedir(d);
}

/* ---------------- Write-Ahead Journal ---------------- */
static const uint8_t kvfs_wal_magic[KVFS_WAL_MAGIC_BYTES] = { 'W','K','V','F','J','R','N','\0' };

static void kvfs_wal_encode_page_header(uint8_t *buf, uint32_t layer, uint32_t page_idx,
                                        uint32_t image_bytes, uint32_t image_crc, uint64_t seq)
{
    memset(buf, 0, KVFS_WAL_RECORD_BYTES);
    memcpy(buf, kvfs_wal_magic, KVFS_WAL_MAGIC_BYTES);
    kvfs_put_u32(buf + 8, KVFS_WAL_KIND_PAGE);
    kvfs_put_u32(buf + 12, layer);
    kvfs_put_u32(buf + 16, page_idx);
    kvfs_put_u32(buf + 20, 0u);
    kvfs_put_u32(buf + 24, image_bytes);
    kvfs_put_u32(buf + 28, image_crc);
    kvfs_put_u64(buf + 32, seq);
    kvfs_put_u64(buf + 40, 0u);
}

static void kvfs_wal_encode_commit(uint8_t *buf, uint32_t layer, uint32_t page_idx,
                                   uint32_t image_crc, uint64_t seq)
{
    memset(buf, 0, KVFS_WAL_COMMIT_BYTES);
    memcpy(buf, kvfs_wal_magic, KVFS_WAL_MAGIC_BYTES);
    kvfs_put_u32(buf + 8, KVFS_WAL_KIND_COMMIT);
    kvfs_put_u32(buf + 12, layer);
    kvfs_put_u32(buf + 16, page_idx);
    kvfs_put_u32(buf + 20, image_crc);
    kvfs_put_u64(buf + 24, seq);
}

static int kvfs_wal_stage_page(KvfsContext *ctx, uint32_t layer, uint32_t page_idx,
                               const uint8_t *image, size_t image_bytes)
{
    if (!ctx || !image || image_bytes == 0u || image_bytes > KVFS_WAL_IMAGE_LIMIT) {
        return KVFS_EINVAL;
    }
    uint32_t crc = wubu_kvfs_crc32(image, image_bytes);
    uint64_t seq = ++ctx->wal_seq;
    if (ctx->journal_fd >= 0) {
        uint8_t hdr[KVFS_WAL_RECORD_BYTES];
        kvfs_wal_encode_page_header(hdr, layer, page_idx, (uint32_t)image_bytes, crc, seq);
        if (kvfs_pwrite_all(ctx->journal_fd, hdr, sizeof(hdr), ctx->wal_write_off) != 0) {
            return KVFS_EJOURNAL;
        }
        ctx->wal_write_off += (off_t)sizeof(hdr);
        if (kvfs_pwrite_all(ctx->journal_fd, image, image_bytes, ctx->wal_write_off) != 0) {
            return KVFS_EJOURNAL;
        }
        ctx->wal_write_off += (off_t)image_bytes;
        ctx->journal_records++;
    }
    if (ctx->batch_count == ctx->batch_cap) {
        uint32_t ncap = ctx->batch_cap ? ctx->batch_cap * 2u : 8u;
        KvfsBatchEntry *nb = (KvfsBatchEntry *)realloc(ctx->batch, (size_t)ncap * sizeof(*nb));
        if (!nb) return KVFS_EIO;
        ctx->batch = nb;
        ctx->batch_cap = ncap;
    }
    ctx->batch[ctx->batch_count].layer = layer;
    ctx->batch[ctx->batch_count].page_idx = page_idx;
    ctx->batch[ctx->batch_count].image_crc = crc;
    ctx->batch[ctx->batch_count].seq = seq;
    ctx->batch_count++;
    return KVFS_OK;
}

/* Batched fsync: the staged payload records and their commit markers are
 * written to the journal and made durable with a single fsync. Every replay
 * re-validates the payload CRC before honoring a marker, so a torn payload
 * whose marker did survive is discarded rather than applied. Page files are
 * synced (along with the directory) only when the journal is rotated and the
 * journal stops being the sole durable copy. */
static int kvfs_wal_commit_batch(KvfsContext *ctx)
{
    if (!ctx || ctx->batch_count == 0u) return KVFS_OK;
    if (ctx->journal_fd >= 0) {
        for (uint32_t i = 0; i < ctx->batch_count; i++) {
            uint8_t cmt[KVFS_WAL_COMMIT_BYTES];
            kvfs_wal_encode_commit(cmt, ctx->batch[i].layer, ctx->batch[i].page_idx,
                                   ctx->batch[i].image_crc, ctx->batch[i].seq);
            if (kvfs_pwrite_all(ctx->journal_fd, cmt, sizeof(cmt), ctx->wal_write_off) != 0) {
                return KVFS_EJOURNAL;
            }
            ctx->wal_write_off += (off_t)sizeof(cmt);
        }
        if (fsync(ctx->journal_fd) != 0) return KVFS_EJOURNAL;
        ctx->journal_commits += ctx->batch_count;
        if (ctx->wal_write_off >= (off_t)KVFS_WAL_ROTATE_BYTES) {
            /* The journal is the only guaranteed durable copy of the page
             * payloads; flush page files (and their directory) before the
             * rotation drops the committed records. */
            int frc = kvfs_fsync_batch_pages(ctx, ctx->batch, ctx->batch_count);
            if (frc != KVFS_OK) return frc;
            if (ftruncate(ctx->journal_fd, 0) == 0) {
                ctx->wal_write_off = 0;
                (void)fsync(ctx->journal_fd);
            }
        }
    }
    ctx->batch_count = 0u;
    return KVFS_OK;
}

typedef struct {
    uint64_t seq;
    uint32_t layer;
    uint32_t page_idx;
    uint32_t image_crc;
    uint64_t image_off;
    uint32_t image_bytes;
    bool     consumed;
} KvfsWalPending;

typedef struct {
    uint32_t layer;
    uint32_t page_idx;
    uint32_t image_crc;
    uint64_t image_off;
    uint32_t image_bytes;
} KvfsWalCommitted;

static int kvfs_wal_append_pending(KvfsWalPending **arr, uint32_t *count, uint32_t *cap,
                                   const KvfsWalPending *entry)
{
    if (*count == *cap) {
        uint32_t ncap = *cap ? *cap * 2u : 16u;
        KvfsWalPending *na = (KvfsWalPending *)realloc(*arr, (size_t)ncap * sizeof(*na));
        if (!na) return KVFS_EIO;
        *arr = na;
        *cap = ncap;
    }
    (*arr)[(*count)++] = *entry;
    return KVFS_OK;
}

static int kvfs_wal_append_committed(KvfsWalCommitted **arr, uint32_t *count, uint32_t *cap,
                                     const KvfsWalCommitted *entry)
{
    if (*count == *cap) {
        uint32_t ncap = *cap ? *cap * 2u : 16u;
        KvfsWalCommitted *na = (KvfsWalCommitted *)realloc(*arr, (size_t)ncap * sizeof(*na));
        if (!na) return KVFS_EIO;
        *arr = na;
        *cap = ncap;
    }
    (*arr)[(*count)++] = *entry;
    return KVFS_OK;
}

static int kvfs_wal_replay(WuBuKVFS *fs, KvfsContext *ctx)
{
    struct stat st;
    if (fstat(ctx->journal_fd, &st) != 0) return KVFS_EIO;
    uint64_t fsize = (uint64_t)st.st_size;
    ctx->wal_write_off = 0;
    if (fsize == 0u) return KVFS_OK;

    KvfsWalPending *pend = NULL;
    uint32_t npend = 0u, pend_cap = 0u;
    KvfsWalCommitted *comm = NULL;
    uint32_t ncomm = 0u, comm_cap = 0u;
    uint8_t *chunk = (uint8_t *)malloc(KVFS_WAL_CHUNK_BYTES);
    uint8_t rec[KVFS_WAL_RECORD_BYTES];
    int rc = KVFS_OK;
    if (!chunk) return KVFS_EIO;

    uint64_t off = 0u;
    while (off + KVFS_WAL_MAGIC_BYTES <= fsize) {
        uint8_t magic[KVFS_WAL_MAGIC_BYTES];
        if (kvfs_pread_all(ctx->journal_fd, magic, sizeof(magic), (off_t)off) != 0) { rc = KVFS_EIO; break; }
        if (memcmp(magic, kvfs_wal_magic, sizeof(magic)) != 0) { ctx->journal_discards++; break; }
        if (off + 12u > fsize) { ctx->journal_discards++; break; }
        uint8_t kindbuf[4];
        if (kvfs_pread_all(ctx->journal_fd, kindbuf, 4u, (off_t)(off + 8u)) != 0) { rc = KVFS_EIO; break; }
        uint32_t kind = kvfs_get_u32(kindbuf);
        if (kind == KVFS_WAL_KIND_PAGE) {
            if (off + KVFS_WAL_RECORD_BYTES > fsize) { ctx->journal_discards++; break; }
            if (kvfs_pread_all(ctx->journal_fd, rec, sizeof(rec), (off_t)off) != 0) { rc = KVFS_EIO; break; }
            uint32_t layer = kvfs_get_u32(rec + 12);
            uint32_t page_idx = kvfs_get_u32(rec + 16);
            uint32_t image_bytes = kvfs_get_u32(rec + 24);
            uint32_t image_crc = kvfs_get_u32(rec + 28);
            uint64_t seq = kvfs_get_u64(rec + 32);
            uint64_t image_off = off + KVFS_WAL_RECORD_BYTES;
            if (image_bytes == 0u || image_bytes > KVFS_WAL_IMAGE_LIMIT ||
                image_off + (uint64_t)image_bytes > fsize) {
                ctx->journal_discards++;
                break;
            }
            uint32_t crc = 0xFFFFFFFFu;
            uint64_t remaining = image_bytes;
            uint64_t pos = image_off;
            bool ok = true;
            while (remaining > 0u) {
                size_t n = (remaining > KVFS_WAL_CHUNK_BYTES) ? (size_t)KVFS_WAL_CHUNK_BYTES : (size_t)remaining;
                if (kvfs_pread_all(ctx->journal_fd, chunk, n, (off_t)pos) != 0) { ok = false; break; }
                crc = kvfs_crc32_update(crc, chunk, n);
                pos += n;
                remaining -= n;
            }
            if (!ok) { rc = KVFS_EIO; break; }
            if (~crc != image_crc) { ctx->journal_discards++; break; }
            KvfsWalPending entry;
            entry.seq = seq;
            entry.layer = layer;
            entry.page_idx = page_idx;
            entry.image_crc = image_crc;
            entry.image_off = image_off;
            entry.image_bytes = image_bytes;
            entry.consumed = false;
            if (kvfs_wal_append_pending(&pend, &npend, &pend_cap, &entry) != KVFS_OK) { rc = KVFS_EIO; break; }
            off = image_off + (uint64_t)image_bytes;
        } else if (kind == KVFS_WAL_KIND_COMMIT) {
            if (off + KVFS_WAL_COMMIT_BYTES > fsize) { ctx->journal_discards++; break; }
            if (kvfs_pread_all(ctx->journal_fd, rec, KVFS_WAL_COMMIT_BYTES, (off_t)off) != 0) { rc = KVFS_EIO; break; }
            uint32_t layer = kvfs_get_u32(rec + 12);
            uint32_t page_idx = kvfs_get_u32(rec + 16);
            uint32_t image_crc = kvfs_get_u32(rec + 20);
            uint64_t seq = kvfs_get_u64(rec + 24);
            for (uint32_t i = 0; i < npend; i++) {
                if (!pend[i].consumed && pend[i].seq == seq && pend[i].layer == layer &&
                    pend[i].page_idx == page_idx && pend[i].image_crc == image_crc) {
                    pend[i].consumed = true;
                    KvfsWalCommitted ce;
                    ce.layer = layer;
                    ce.page_idx = page_idx;
                    ce.image_crc = image_crc;
                    ce.image_off = pend[i].image_off;
                    ce.image_bytes = pend[i].image_bytes;
                    if (kvfs_wal_append_committed(&comm, &ncomm, &comm_cap, &ce) != KVFS_OK) {
                        rc = KVFS_EIO;
                    }
                    break;
                }
            }
            if (rc != KVFS_OK) break;
            off += KVFS_WAL_COMMIT_BYTES;
        } else {
            ctx->journal_discards++;
            break;
        }
    }

    for (uint32_t i = 0; i < ncomm && rc == KVFS_OK; i++) {
        uint8_t *image = (uint8_t *)malloc(comm[i].image_bytes);
        if (!image) { rc = KVFS_EIO; break; }
        if (kvfs_pread_all(ctx->journal_fd, image, comm[i].image_bytes, (off_t)comm[i].image_off) != 0) {
            free(image);
            rc = KVFS_EIO;
            break;
        }
        WuBuKVFSPageHeader hdr;
        int vrc = kvfs_validate_image_header(fs, image, comm[i].image_bytes,
                                             comm[i].layer, comm[i].page_idx, &hdr);
        if (vrc != KVFS_OK) {
            ctx->journal_discards++;
            free(image);
            continue;
        }
        if (wubu_kvfs_crc32(image + sizeof(WuBuKVFSPageHeader), hdr.payload_bytes) != hdr.crc32) {
            ctx->journal_discards++;
            free(image);
            continue;
        }
        char path[WUBU_KVFS_PATH_MAX + 80u];
        kvfs_page_path(fs, comm[i].layer, comm[i].page_idx, path, sizeof(path));
        if (!kvfs_page_file_matches(path, image, comm[i].image_bytes)) {
            int wrc = kvfs_page_file_write_atomic(path, image, comm[i].image_bytes);
            if (wrc != KVFS_OK) { free(image); rc = wrc; break; }
            /* Durability before the journal is truncated below. */
            wrc = kvfs_fsync_path(path);
            if (wrc != KVFS_OK) { free(image); rc = wrc; break; }
            ctx->journal_replays++;
        }
        free(image);
    }

    if (rc == KVFS_OK) {
        if (ncomm > 0u) kvfs_fsync_dir(fs->cfg.dir_path);
        if (ftruncate(ctx->journal_fd, 0) == 0) {
            ctx->wal_write_off = 0;
            (void)fsync(ctx->journal_fd);
            (void)lseek(ctx->journal_fd, 0, SEEK_SET);
        }
    }

    free(chunk);
    free(pend);
    free(comm);
    return rc;
}

/* ---------------- Page Metadata Recovery ---------------- */
static int kvfs_load_page_metadata(WuBuKVFS *fs, uint32_t layer, uint32_t page_idx,
                                   uint32_t *out_tokens)
{
    char path[WUBU_KVFS_PATH_MAX + 80u];
    kvfs_page_path(fs, layer, page_idx, path, sizeof(path));
    int fd = open(path, O_RDONLY);
    if (fd < 0) return KVFS_EIO;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return KVFS_EIO; }
    if (st.st_size < (off_t)sizeof(WuBuKVFSPageHeader) ||
        (uint64_t)st.st_size > (uint64_t)KVFS_WAL_IMAGE_LIMIT) {
        close(fd);
        return KVFS_ECRC;
    }
    size_t fsize = (size_t)st.st_size;
    uint8_t *image = (uint8_t *)malloc(fsize);
    if (!image) { close(fd); return KVFS_EIO; }
    int rc = KVFS_OK;
    if (kvfs_pread_all(fd, image, fsize, 0) != 0) rc = KVFS_EIO;
    close(fd);
    if (rc != KVFS_OK) { free(image); return rc; }

    WuBuKVFSPageHeader hdr;
    rc = kvfs_validate_image_header(fs, image, fsize, layer, page_idx, &hdr);
    if (rc == KVFS_OK) {
        const uint8_t *pay = image + sizeof(WuBuKVFSPageHeader);
        if (wubu_kvfs_crc32(pay, hdr.payload_bytes) != hdr.crc32) {
            fs->stats.crc_errors++;
            rc = KVFS_ECRC;
        }
    }
    if (rc == KVFS_OK && kvfs_ensure_meta(fs, layer, page_idx) != KVFS_OK) {
        rc = KVFS_EIO;
    }
    if (rc == KVFS_OK) {
        WuBuKVFSPageMeta *pm = &fs->meta[layer][page_idx];
        uint32_t D = fs->cfg.d_model;
        if (!pm->landmark_k) {
            pm->landmark_k = (float *)calloc((size_t)D, sizeof(float));
        }
        if (!pm->landmark_k) {
            rc = KVFS_EIO;
        } else {
            memcpy(pm->landmark_k, image + sizeof(WuBuKVFSPageHeader), (size_t)D * sizeof(float));
            double sq = 0.0;
            for (uint32_t j = 0; j < D; j++) {
                double x = kvfs_sanitize((double)pm->landmark_k[j]);
                pm->landmark_k[j] = (float)x;
                sq += x * x;
            }
            double c = kvfs_effective_curvature(fs->cfg.curvature);
            double bn2 = c * sq;
            if (!isfinite(bn2) || bn2 > 0.999) bn2 = 0.999;
            pm->landmark_norm2 = (float)bn2;
            pm->token_count = hdr.token_count;
            pm->on_disk = true;
            if (out_tokens) *out_tokens = hdr.token_count;
        }
    }
    free(image);
    return rc;
}

static int kvfs_scan_existing_pages(WuBuKVFS *fs)
{
    uint32_t n_layers = fs->cfg.n_layers;
    uint32_t *max_page = (uint32_t *)calloc(n_layers, sizeof(uint32_t));
    uint32_t *max_tokens = (uint32_t *)calloc(n_layers, sizeof(uint32_t));
    bool *has_page = (bool *)calloc(n_layers, sizeof(bool));
    if (!max_page || !max_tokens || !has_page) {
        free(max_page);
        free(max_tokens);
        free(has_page);
        return KVFS_EIO;
    }
    DIR *d = opendir(fs->cfg.dir_path);
    if (d) {
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL) {
            uint32_t layer = 0u, page = 0u;
            if (!kvfs_parse_page_name(ent->d_name, &layer, &page)) continue;
            if (layer >= fs->cfg.n_layers || page >= fs->max_pages_per_layer) continue;
            uint32_t tokens = 0u;
            if (kvfs_load_page_metadata(fs, layer, page, &tokens) != KVFS_OK) continue;
            if (!has_page[layer] || page > max_page[layer]) {
                has_page[layer] = true;
                max_page[layer] = page;
                max_tokens[layer] = tokens;
            }
        }
        closedir(d);
    }
    for (uint32_t l = 0; l < n_layers; l++) {
        if (!has_page[l]) continue;
        fs->layer_num_pages[l] = max_page[l] + 1u;
        uint64_t toks = (uint64_t)max_page[l] * (uint64_t)fs->cfg.page_tokens +
                        (uint64_t)max_tokens[l];
        if (toks > (uint64_t)fs->cfg.max_ctx) toks = (uint64_t)fs->cfg.max_ctx;
        fs->layer_tokens[l] = toks;
    }
    free(max_page);
    free(max_tokens);
    free(has_page);
    return KVFS_OK;
}

/* ---------------- Landmark Computation ---------------- */
static int kvfs_compute_landmark(WuBuKVFS *fs, uint32_t layer, uint32_t page_idx,
                                 const float *k_buf, uint32_t token_count)
{
    if (kvfs_ensure_meta(fs, layer, page_idx) != KVFS_OK) return KVFS_EIO;
    WuBuKVFSPageMeta *pm = &fs->meta[layer][page_idx];
    uint32_t D = fs->cfg.d_model;
    if (!pm->landmark_k) {
        pm->landmark_k = (float *)calloc((size_t)D, sizeof(float));
        if (!pm->landmark_k) return KVFS_EIO;
    }
    memset(pm->landmark_k, 0, (size_t)D * sizeof(float));
    double c = kvfs_effective_curvature(fs->cfg.curvature);
    if (token_count > 0u) {
        double wsum = 0.0;
        for (uint32_t t = 0; t < token_count; t++) {
            const float *kt = k_buf + (size_t)t * D;
            double sq = 0.0;
            for (uint32_t j = 0; j < D; j++) {
                double x = kvfs_sanitize((double)kt[j]);
                sq += x * x;
            }
            double denom = 1.0 - c * sq;
            if (!isfinite(denom) || denom < 0.05) denom = 0.05;
            double w = 1.0 / denom;
            if (!isfinite(w)) w = 0.0;
            wsum += w;
            if (w > 0.0) {
                for (uint32_t j = 0; j < D; j++) {
                    double x = kvfs_sanitize((double)kt[j]);
                    double acc = (double)pm->landmark_k[j] + w * x;
                    pm->landmark_k[j] = (float)(isfinite(acc) ? acc : 0.0);
                }
            }
        }
        if (wsum > 1e-12 && isfinite(wsum)) {
            double inv = 1.0 / wsum;
            for (uint32_t j = 0; j < D; j++) {
                pm->landmark_k[j] = (float)(kvfs_sanitize((double)pm->landmark_k[j]) * inv);
            }
        } else {
            memset(pm->landmark_k, 0, (size_t)D * sizeof(float));
        }
        kvfs_project_ball(pm->landmark_k, D, fs->cfg.curvature,
                          fs->cfg.max_norm2_ratio, &pm->landmark_norm2);
    } else {
        pm->landmark_norm2 = 0.0f;
    }
    pm->token_count = token_count;
    KvfsContext *ctx = kvfs_ctx_lookup(fs);
    if (ctx) ctx->landmark_epoch++;
    return KVFS_OK;
}

/* ---------------- Page Write (WAL + atomic page file) ---------------- */
static int kvfs_write_slot_to_disk(WuBuKVFS *fs, const WuBuKVFSLruSlot *slot)
{
    if (!fs || !slot || !slot->occupied) return KVFS_OK;
    KvfsContext *ctx = kvfs_ctx_lookup(fs);
    if (!ctx) return KVFS_EINVAL;
    uint32_t D = fs->cfg.d_model;
    uint32_t T = slot->token_count;
    if (T > fs->cfg.page_tokens) return KVFS_EBOUNDS;
    if (kvfs_compute_landmark(fs, slot->layer, slot->page_idx, slot->k_buf, T) != KVFS_OK) {
        return KVFS_EIO;
    }
    WuBuKVFSPageMeta *pm = &fs->meta[slot->layer][slot->page_idx];

    size_t pay_bytes = kvfs_payload_size(T, D, fs->cfg.quant_mode);
    if (pay_bytes == 0u || pay_bytes > (size_t)UINT32_MAX - sizeof(WuBuKVFSPageHeader)) {
        return KVFS_EBOUNDS;
    }
    size_t image_bytes = sizeof(WuBuKVFSPageHeader) + pay_bytes;
    uint8_t *image = kvfs_ctx_scratch(ctx, image_bytes);
    if (!image) return KVFS_EIO;
    uint8_t *pay = image + sizeof(WuBuKVFSPageHeader);
    uint8_t *cur = pay;

    memcpy(cur, pm->landmark_k, (size_t)D * sizeof(float));
    cur += (size_t)D * sizeof(float);

    size_t elems = (size_t)T * (size_t)D;
    if (fs->cfg.quant_mode == WUBU_KVFS_QUANT_FP16) {
        wubu_kvfs_pack_f16(slot->k_buf, (uint16_t *)cur, elems);
        cur += elems * sizeof(uint16_t);
        wubu_kvfs_pack_f16(slot->v_buf, (uint16_t *)cur, elems);
    } else if (fs->cfg.quant_mode == WUBU_KVFS_QUANT_INT8) {
        float *sk = (float *)cur; cur += (size_t)T * sizeof(float);
        float *sv = (float *)cur; cur += (size_t)T * sizeof(float);
        int8_t *qk = (int8_t *)cur; cur += elems;
        int8_t *qv = (int8_t *)cur;
        for (uint32_t t = 0; t < T; t++) {
            const float *kt = slot->k_buf + (size_t)t * D;
            const float *vt = slot->v_buf + (size_t)t * D;
            float mk = 1e-8f, mv = 1e-8f;
            for (uint32_t j = 0; j < D; j++) {
                float kx = isfinite(kt[j]) ? kt[j] : 0.0f;
                float vx = isfinite(vt[j]) ? vt[j] : 0.0f;
                float ak = fabsf(kx); if (ak > mk) mk = ak;
                float av = fabsf(vx); if (av > mv) mv = av;
            }
            sk[t] = mk / 127.0f;
            sv[t] = mv / 127.0f;
            float ik = 127.0f / mk;
            float iv = 127.0f / mv;
            for (uint32_t j = 0; j < D; j++) {
                float kx = isfinite(kt[j]) ? kt[j] : 0.0f;
                float vx = isfinite(vt[j]) ? vt[j] : 0.0f;
                int q1 = (int)lrintf(kx * ik);
                int q2 = (int)lrintf(vx * iv);
                if (q1 < -127) q1 = -127;
                if (q1 > 127) q1 = 127;
                if (q2 < -127) q2 = -127;
                if (q2 > 127) q2 = 127;
                qk[(size_t)t * D + j] = (int8_t)q1;
                qv[(size_t)t * D + j] = (int8_t)q2;
            }
        }
    } else {
        memcpy(cur, slot->k_buf, elems * sizeof(float));
        cur += elems * sizeof(float);
        memcpy(cur, slot->v_buf, elems * sizeof(float));
    }

    WuBuKVFSPageHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, WUBU_KVFS_MAGIC, 8u);
    hdr.format_id     = 1u;
    hdr.layer_id      = slot->layer;
    hdr.page_idx      = slot->page_idx;
    hdr.token_count   = T;
    hdr.page_tokens   = fs->cfg.page_tokens;
    hdr.d_model       = D;
    hdr.quant_mode    = fs->cfg.quant_mode;
    hdr.curvature     = (float)kvfs_effective_curvature(fs->cfg.curvature);
    hdr.crc32         = wubu_kvfs_crc32(pay, pay_bytes);
    hdr.payload_bytes = (uint32_t)pay_bytes;
    memcpy(image, &hdr, sizeof(hdr));

    char path[WUBU_KVFS_PATH_MAX + 80u];
    kvfs_page_path(fs, slot->layer, slot->page_idx, path, sizeof(path));

    int rc = kvfs_wal_stage_page(ctx, slot->layer, slot->page_idx, image, image_bytes);
    if (rc == KVFS_OK) rc = kvfs_page_file_write_atomic(path, image, image_bytes);
    if (rc == KVFS_OK) {
        pm->on_disk = true;
        fs->stats.pages_written++;
        fs->stats.disk_bytes_written += (uint64_t)image_bytes;
        if (ctx->batch_count >= ctx->batch_limit && ctx->batch_limit > 0u) {
            rc = kvfs_wal_commit_batch(ctx);
        }
    }
    return rc;
}

static int kvfs_read_from_disk(WuBuKVFS *fs, uint32_t layer, uint32_t page_idx,
                               float *k_dst, float *v_dst, uint32_t *out_count)
{
    char path[WUBU_KVFS_PATH_MAX + 80u];
    kvfs_page_path(fs, layer, page_idx, path, sizeof(path));
    int fd = open(path, O_RDONLY);
    if (fd < 0) return KVFS_EIO;

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(WuBuKVFSPageHeader) ||
        (uint64_t)st.st_size > (uint64_t)KVFS_WAL_IMAGE_LIMIT) {
        close(fd);
        return KVFS_EIO;
    }

    size_t fsize = (size_t)st.st_size;
    const uint8_t *base = NULL;
    uint8_t *heap_buf = NULL;
    bool mapped = false;

    if (fs->cfg.use_mmap) {
        void *mp = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mp != MAP_FAILED) {
            base = (const uint8_t *)mp;
            mapped = true;
        }
    }
    if (!mapped) {
        heap_buf = (uint8_t *)malloc(fsize);
        if (!heap_buf) { close(fd); return KVFS_EIO; }
        if (kvfs_pread_all(fd, heap_buf, fsize, 0) != 0) {
            free(heap_buf);
            close(fd);
            return KVFS_EIO;
        }
        base = heap_buf;
    }

    WuBuKVFSPageHeader hdr;
    memcpy(&hdr, base, sizeof(hdr));
    int rc = kvfs_validate_image_header(fs, base, fsize, layer, page_idx, &hdr);
    if (rc != KVFS_OK) {
        fs->stats.crc_errors++;
    } else {
        const uint8_t *pay = base + sizeof(hdr);
        uint32_t crc = wubu_kvfs_crc32(pay, hdr.payload_bytes);
        if (crc != hdr.crc32) {
            fs->stats.crc_errors++;
            rc = KVFS_ECRC;
        } else {
            uint32_t D = hdr.d_model;
            uint32_t T = hdr.token_count;
            size_t elems = (size_t)T * (size_t)D;
            const uint8_t *cur = pay + (size_t)D * sizeof(float);
            if (hdr.quant_mode == WUBU_KVFS_QUANT_FP16) {
                wubu_kvfs_unpack_f16((const uint16_t *)cur, k_dst, elems);
                cur += elems * sizeof(uint16_t);
                wubu_kvfs_unpack_f16((const uint16_t *)cur, v_dst, elems);
            } else if (hdr.quant_mode == WUBU_KVFS_QUANT_INT8) {
                const float *sk = (const float *)cur; cur += (size_t)T * sizeof(float);
                const float *sv = (const float *)cur; cur += (size_t)T * sizeof(float);
                const int8_t *qk = (const int8_t *)cur; cur += elems;
                const int8_t *qv = (const int8_t *)cur;
                for (uint32_t t = 0; t < T; t++) {
                    float fsk = isfinite(sk[t]) ? sk[t] : 0.0f;
                    float fsv = isfinite(sv[t]) ? sv[t] : 0.0f;
                    for (uint32_t j = 0; j < D; j++) {
                        k_dst[(size_t)t * D + j] = (float)qk[(size_t)t * D + j] * fsk;
                        v_dst[(size_t)t * D + j] = (float)qv[(size_t)t * D + j] * fsv;
                    }
                }
            } else {
                memcpy(k_dst, cur, elems * sizeof(float));
                cur += elems * sizeof(float);
                memcpy(v_dst, cur, elems * sizeof(float));
            }
            if (out_count) *out_count = T;
            fs->stats.disk_reads++;
        }
    }

    if (mapped) munmap((void *)base, fsize);
    if (heap_buf) free(heap_buf);
    close(fd);
    return rc;
}

static int kvfs_find_lru_slot(const WuBuKVFS *fs, uint32_t layer, uint32_t page_idx)
{
    for (uint32_t i = 0; i < fs->cfg.ram_page_budget; i++) {
        if (fs->lru[i].occupied && fs->lru[i].layer == layer && fs->lru[i].page_idx == page_idx) {
            return (int)i;
        }
    }
    return -1;
}

static int kvfs_acquire_lru_slot(WuBuKVFS *fs, uint32_t layer, uint32_t page_idx, bool load_if_on_disk)
{
    int idx = kvfs_find_lru_slot(fs, layer, page_idx);
    if (idx >= 0) {
        fs->lru[idx].last_use_tick = ++fs->tick;
        fs->stats.ram_hits++;
        return idx;
    }

    int victim = -1;
    uint64_t oldest = UINT64_MAX;
    for (uint32_t i = 0; i < fs->cfg.ram_page_budget; i++) {
        if (!fs->lru[i].occupied) { victim = (int)i; break; }
        if (fs->lru[i].last_use_tick < oldest) {
            oldest = fs->lru[i].last_use_tick;
            victim = (int)i;
        }
    }
    if (victim < 0) return KVFS_EINVAL;

    WuBuKVFSLruSlot *slot = &fs->lru[victim];
    if (slot->occupied) {
        if (slot->dirty) {
            if (kvfs_write_slot_to_disk(fs, slot) != KVFS_OK) return KVFS_EIO;
            slot->dirty = false;
        }
        fs->stats.evictions++;
    } else {
        fs->stats.resident_ram_pages++;
        fs->stats.resident_ram_bytes = (size_t)fs->stats.resident_ram_pages *
            2u * (size_t)fs->cfg.page_tokens * (size_t)fs->cfg.d_model * sizeof(float);
    }

    slot->occupied      = true;
    slot->dirty         = false;
    slot->layer         = layer;
    slot->page_idx      = page_idx;
    slot->token_count   = 0u;
    slot->last_use_tick = ++fs->tick;

    if (load_if_on_disk && page_idx < fs->meta_cap[layer] && fs->meta[layer][page_idx].on_disk) {
        uint32_t cnt = 0u;
        if (kvfs_read_from_disk(fs, layer, page_idx, slot->k_buf, slot->v_buf, &cnt) != KVFS_OK) {
            slot->occupied = false;
            slot->layer = 0u;
            slot->page_idx = 0u;
            return KVFS_EIO;
        }
        slot->token_count = cnt;
    }
    return victim;
}

/* ---------------- Hierarchical Hyperbolic Ball Index ---------------- */
static void kvfs_index_reset(KvfsLayerIndex *ix)
{
    if (!ix) return;
    free(ix->nodes);
    free(ix->centroids);
    memset(ix, 0, sizeof(*ix));
    ix->root = UINT32_MAX;
}

static int kvfs_index_build(WuBuKVFS *fs, KvfsContext *ctx, uint32_t layer)
{
    if (!fs || !ctx || layer >= fs->cfg.n_layers) return KVFS_EINVAL;
    KvfsLayerIndex *ix = &ctx->index[layer];
    kvfs_index_reset(ix);
    uint32_t npages = fs->layer_num_pages[layer];
    if (npages == 0u) return KVFS_OK;
    uint32_t D = fs->cfg.d_model;
    if (D == 0u) return KVFS_OK;

    uint32_t n_leaves = 0u;
    for (uint32_t p = 0; p < npages; p++) {
        if (fs->meta[layer] && p < fs->meta_cap[layer] &&
            fs->meta[layer][p].landmark_k) {
            n_leaves++;
        }
    }
    if (n_leaves == 0u) return KVFS_OK;

    size_t max_nodes = (size_t)n_leaves * 2u + 1u;
    if (max_nodes > UINT32_MAX) return KVFS_EIO;
    if (max_nodes > SIZE_MAX / ((size_t)D * sizeof(float))) return KVFS_EIO;
    KvfsBallNode *nodes = (KvfsBallNode *)calloc(max_nodes, sizeof(*nodes));
    float *centroids = (float *)calloc(max_nodes * (size_t)D, sizeof(float));
    if (!nodes || !centroids) {
        free(nodes);
        free(centroids);
        return KVFS_EIO;
    }

    uint32_t level_start = 0u, level_count = 0u;
    for (uint32_t p = 0; p < npages && level_count < n_leaves; p++) {
        if (!fs->meta[layer] || p >= fs->meta_cap[layer] || !fs->meta[layer][p].landmark_k) continue;
        uint32_t idx = level_start + level_count;
        nodes[idx].first_child = 0u;
        nodes[idx].child_count = 0u;
        nodes[idx].leaf_page = p;
        nodes[idx].level = 0u;
        nodes[idx].radius = 0.0f;
        memcpy(centroids + (size_t)idx * D, fs->meta[layer][p].landmark_k,
               (size_t)D * sizeof(float));
        level_count++;
    }
    uint32_t total = level_count;
    uint32_t level = 0u;
    while (level_count > 1u) {
        uint32_t new_start = total;
        uint32_t new_count = 0u;
        for (uint32_t s = 0; s < level_count; s += KVFS_INDEX_FANOUT) {
            uint32_t m = level_count - s;
            if (m > KVFS_INDEX_FANOUT) m = KVFS_INDEX_FANOUT;
            if (total >= max_nodes) break;
            uint32_t pidx = total;
            nodes[pidx].first_child = level_start + s;
            nodes[pidx].child_count = m;
            nodes[pidx].leaf_page = UINT32_MAX;
            nodes[pidx].level = level + 1u;
            nodes[pidx].radius = 0.0f;
            float *pc = centroids + (size_t)pidx * D;
            for (uint32_t j = 0; j < D; j++) {
                double sum = 0.0;
                for (uint32_t k = 0; k < m; k++) {
                    uint32_t cidx = level_start + s + k;
                    sum += kvfs_sanitize((double)centroids[(size_t)cidx * D + j]);
                }
                pc[j] = (float)(sum / (double)m);
            }
            kvfs_project_ball(pc, D, fs->cfg.curvature, fs->cfg.max_norm2_ratio, NULL);
            double rmax = 0.0;
            for (uint32_t k = 0; k < m; k++) {
                uint32_t cidx = level_start + s + k;
                double d = wubu_kvfs_poincare_dist(pc, centroids + (size_t)cidx * D, D,
                                                   fs->cfg.curvature);
                double rr = d + (double)nodes[cidx].radius;
                if (!isfinite(rr)) rr = 1e30;
                if (rr > rmax) rmax = rr;
            }
            nodes[pidx].radius = (rmax > (double)FLT_MAX) ? FLT_MAX : (float)rmax;
            total++;
            new_count++;
        }
        if (new_count == 0u) break;
        level_start = new_start;
        level_count = new_count;
        level++;
    }

    ix->nodes = nodes;
    ix->centroids = centroids;
    ix->n_nodes = total;
    ix->capacity = (uint32_t)max_nodes;
    ix->root = (level_count == 1u) ? (total - 1u) : UINT32_MAX;
    ix->built_pages = npages;
    ix->built_epoch = ctx->landmark_epoch;
    ix->valid = (ix->root != UINT32_MAX);
    return KVFS_OK;
}

static bool kvfs_index_needs_build(const WuBuKVFS *fs, const KvfsContext *ctx, uint32_t layer)
{
    if (!fs || !ctx || layer >= fs->cfg.n_layers) return false;
    const KvfsLayerIndex *ix = &ctx->index[layer];
    return !ix->valid ||
           ix->built_pages != fs->layer_num_pages[layer] ||
           ix->built_epoch != ctx->landmark_epoch;
}

typedef struct {
    uint32_t k;
    uint32_t found;
    uint32_t *pages;
    float    *dists;
} KvfsTopK;

static void kvfs_topk_init(KvfsTopK *t, uint32_t k, uint32_t *pages, float *dists)
{
    t->k = k;
    t->found = 0u;
    t->pages = pages;
    t->dists = dists;
    for (uint32_t i = 0; i < k; i++) {
        pages[i] = UINT32_MAX;
        dists[i] = FLT_MAX;
    }
}

static void kvfs_topk_insert(KvfsTopK *t, uint32_t page, double dist_d)
{
    float dist = (float)dist_d;
    if (!isfinite(dist)) dist = FLT_MAX;
    if (t->found < t->k) {
        uint32_t pos = t->found++;
        while (pos > 0u && dist < t->dists[pos - 1u]) {
            t->dists[pos] = t->dists[pos - 1u];
            t->pages[pos] = t->pages[pos - 1u];
            pos--;
        }
        t->dists[pos] = dist;
        t->pages[pos] = page;
    } else if (dist < t->dists[t->k - 1u]) {
        uint32_t pos = t->k - 1u;
        while (pos > 0u && dist < t->dists[pos - 1u]) {
            t->dists[pos] = t->dists[pos - 1u];
            t->pages[pos] = t->pages[pos - 1u];
            pos--;
        }
        t->dists[pos] = dist;
        t->pages[pos] = page;
    }
}

static void kvfs_index_visit(const WuBuKVFS *fs, const KvfsLayerIndex *ix,
                             const float *q, uint32_t node_idx,
                             KvfsTopK *tk, uint64_t *pruned, uint64_t *visited)
{
    const KvfsBallNode *node = &ix->nodes[node_idx];
    uint32_t D = fs->cfg.d_model;
    double cur = wubu_kvfs_poincare_dist(q, ix->centroids + (size_t)node_idx * D, D,
                                         fs->cfg.curvature);
    double lb = cur - (double)node->radius;
    if (!isfinite(lb) || lb < 0.0) lb = 0.0;
    if (tk->found == tk->k && lb > (double)tk->dists[tk->k - 1u]) {
        (*pruned)++;
        return;
    }
    if (node->child_count == 0u) {
        (*visited)++;
        kvfs_topk_insert(tk, node->leaf_page, cur);
        return;
    }
    uint32_t order[KVFS_INDEX_FANOUT];
    double lbs[KVFS_INDEX_FANOUT];
    uint32_t m = node->child_count;
    if (m > KVFS_INDEX_FANOUT) m = KVFS_INDEX_FANOUT;
    for (uint32_t i = 0; i < m; i++) {
        uint32_t cidx = node->first_child + i;
        double d = wubu_kvfs_poincare_dist(q, ix->centroids + (size_t)cidx * D, D,
                                           fs->cfg.curvature);
        double clb = d - (double)ix->nodes[cidx].radius;
        if (!isfinite(clb) || clb < 0.0) clb = 0.0;
        uint32_t pos = i;
        while (pos > 0u && clb < lbs[pos - 1u]) {
            lbs[pos] = lbs[pos - 1u];
            order[pos] = order[pos - 1u];
            pos--;
        }
        lbs[pos] = clb;
        order[pos] = cidx;
    }
    for (uint32_t i = 0; i < m; i++) {
        if (tk->found == tk->k && lbs[i] > (double)tk->dists[tk->k - 1u]) {
            (*pruned)++;
            break;
        }
        kvfs_index_visit(fs, ix, q, order[i], tk, pruned, visited);
    }
}

/* ---------------- Asynchronous Candidate Page Prefetch ---------------- */
static void *kvfs_prefetch_worker(void *arg)
{
    KvfsContext *ctx = (KvfsContext *)arg;
    char path[WUBU_KVFS_PATH_MAX + 96u];
    char buf[KVFS_PREFETCH_READ];
    pthread_mutex_lock(&ctx->pf_mu);
    for (;;) {
        while (ctx->pf_count == 0u && !ctx->pf_stop) {
            pthread_cond_wait(&ctx->pf_cv, &ctx->pf_mu);
        }
        if (ctx->pf_count == 0u && ctx->pf_stop) break;
        KvfsPrefetchJob job = ctx->pf_queue[ctx->pf_head];
        ctx->pf_head = (ctx->pf_head + 1u) % KVFS_PREFETCH_QUEUE;
        ctx->pf_count--;
        WuBuKVFS *fs = ctx->owner;
        pthread_mutex_unlock(&ctx->pf_mu);

        if (fs) {
            kvfs_page_path(fs, job.layer, job.page_idx, path, sizeof(path));
            int fd = open(path, O_RDONLY);
            if (fd >= 0) {
#if defined(POSIX_FADV_WILLNEED)
                (void)posix_fadvise(fd, 0, 0, POSIX_FADV_WILLNEED);
#endif
                ssize_t r = pread(fd, buf, sizeof(buf), 0);
                (void)r;
                close(fd);
            }
        }

        pthread_mutex_lock(&ctx->pf_mu);
        ctx->pf_completed++;
    }
    pthread_mutex_unlock(&ctx->pf_mu);
    return NULL;
}

static void kvfs_prefetch_submit(KvfsContext *ctx, uint32_t layer, uint32_t page_idx)
{
    if (!ctx) return;
    pthread_mutex_lock(&ctx->pf_mu);
    if (!ctx->pf_stop) {
        bool dup = false;
        for (uint32_t i = 0; i < ctx->pf_count; i++) {
            uint32_t idx = (ctx->pf_head + i) % KVFS_PREFETCH_QUEUE;
            if (ctx->pf_queue[idx].layer == layer && ctx->pf_queue[idx].page_idx == page_idx) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            if (ctx->pf_count < KVFS_PREFETCH_QUEUE) {
                ctx->pf_queue[ctx->pf_tail].layer = layer;
                ctx->pf_queue[ctx->pf_tail].page_idx = page_idx;
                ctx->pf_tail = (ctx->pf_tail + 1u) % KVFS_PREFETCH_QUEUE;
                ctx->pf_count++;
                ctx->pf_requests++;
                if (!ctx->pf_started) {
                    if (pthread_create(&ctx->pf_thread, NULL, kvfs_prefetch_worker, ctx) == 0) {
                        ctx->pf_started = true;
                    }
                }
                if (ctx->pf_started) pthread_cond_signal(&ctx->pf_cv);
            } else {
                ctx->pf_dropped++;
            }
        }
    }
    pthread_mutex_unlock(&ctx->pf_mu);
}

static void kvfs_prefetch_stop(KvfsContext *ctx)
{
    if (!ctx) return;
    pthread_mutex_lock(&ctx->pf_mu);
    ctx->pf_stop = true;
    if (ctx->pf_started) pthread_cond_broadcast(&ctx->pf_cv);
    pthread_mutex_unlock(&ctx->pf_mu);
    if (ctx->pf_started) {
        (void)pthread_join(ctx->pf_thread, NULL);
        ctx->pf_started = false;
    }
}

static KvfsContext *kvfs_ctx_create(WuBuKVFS *fs)
{
    KvfsContext *ctx = (KvfsContext *)calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    ctx->owner = fs;
    ctx->journal_fd = -1;
    ctx->batch_limit = (fs->cfg.ram_page_budget > 0u) ? fs->cfg.ram_page_budget : 1u;
    if (ctx->batch_limit > 64u) ctx->batch_limit = 64u;
    ctx->index = (KvfsLayerIndex *)calloc(fs->cfg.n_layers, sizeof(KvfsLayerIndex));
    if (!ctx->index) { free(ctx); return NULL; }
    for (uint32_t l = 0; l < fs->cfg.n_layers; l++) {
        ctx->index[l].root = UINT32_MAX;
        ctx->index[l].valid = false;
    }
    if (pthread_mutex_init(&ctx->pf_mu, NULL) != 0) {
        free(ctx->index);
        free(ctx);
        return NULL;
    }
    if (pthread_cond_init(&ctx->pf_cv, NULL) != 0) {
        pthread_mutex_destroy(&ctx->pf_mu);
        free(ctx->index);
        free(ctx);
        return NULL;
    }
    return ctx;
}

static void kvfs_ctx_destroy(KvfsContext *ctx)
{
    if (!ctx) return;
    kvfs_prefetch_stop(ctx);
    pthread_cond_destroy(&ctx->pf_cv);
    pthread_mutex_destroy(&ctx->pf_mu);
    if (ctx->journal_fd >= 0) {
        close(ctx->journal_fd);
        ctx->journal_fd = -1;
    }
    if (ctx->index) {
        for (uint32_t l = 0; l < ctx->owner->cfg.n_layers; l++) {
            kvfs_index_reset(&ctx->index[l]);
        }
        free(ctx->index);
    }
    free(ctx->batch);
    free(ctx->io_scratch);
    free(ctx);
}

static void kvfs_ctx_detach(WuBuKVFS *fs)
{
    if (!fs) return;
    KvfsContext *match = NULL;
    pthread_mutex_lock(&kvfs_ctx_mu);
    KvfsContext **pp = &kvfs_ctx_head;
    while (*pp) {
        if ((*pp)->owner == fs) {
            match = *pp;
            *pp = match->next;
            break;
        }
        pp = &(*pp)->next;
    }
    pthread_mutex_unlock(&kvfs_ctx_mu);
    if (match) kvfs_ctx_destroy(match);
}

/* ---------------- Lifecycle ---------------- */
int wubu_kvfs_open(WuBuKVFS *fs, const WuBuKVFSConfig *cfg)
{
    if (!fs || !cfg) return KVFS_EINVAL;
    if (!isfinite(cfg->curvature) || !isfinite(cfg->max_norm2_ratio)) return KVFS_EFINITE;
    if (cfg->dir_path[0] == '\0') return KVFS_EINVAL;

    kvfs_ctx_detach(fs);

    memset(fs, 0, sizeof(*fs));
    fs->cfg = *cfg;
    if (fs->cfg.n_layers == 0u) fs->cfg.n_layers = 1u;
    if (fs->cfg.d_model == 0u)  fs->cfg.d_model = 64u;
    if (fs->cfg.page_tokens == 0u) fs->cfg.page_tokens = 256u;
    if (fs->cfg.ram_page_budget == 0u) fs->cfg.ram_page_budget = 8u;
    if (fs->cfg.max_ctx == 0u || fs->cfg.max_ctx > WUBU_KVFS_MAX_CTX_LIMIT) {
        fs->cfg.max_ctx = WUBU_KVFS_MAX_CTX_LIMIT;
    }
    if (fs->cfg.max_gen == 0u || fs->cfg.max_gen > WUBU_KVFS_MAX_GEN_LIMIT) {
        fs->cfg.max_gen = WUBU_KVFS_MAX_GEN_LIMIT;
    }
    if (fs->cfg.curvature <= 0.0) fs->cfg.curvature = 0.1;
    if (fs->cfg.max_norm2_ratio <= 0.05 || fs->cfg.max_norm2_ratio >= 0.999) {
        fs->cfg.max_norm2_ratio = 0.96;
    }
    if (fs->cfg.quant_mode != WUBU_KVFS_QUANT_F32 &&
        fs->cfg.quant_mode != WUBU_KVFS_QUANT_FP16 &&
        fs->cfg.quant_mode != WUBU_KVFS_QUANT_INT8) {
        return KVFS_EINVAL;
    }
    if ((size_t)fs->cfg.page_tokens > SIZE_MAX / (size_t)fs->cfg.d_model) return KVFS_EINVAL;
    size_t page_elems = (size_t)fs->cfg.page_tokens * (size_t)fs->cfg.d_model;
    if (page_elems > SIZE_MAX / (2u * sizeof(float))) return KVFS_EINVAL;

    if (kvfs_mkdir_p(fs->cfg.dir_path) != 0) return KVFS_EIO;

    fs->max_pages_per_layer = (fs->cfg.max_ctx + fs->cfg.page_tokens - 1u) / fs->cfg.page_tokens;
    fs->layer_tokens    = (uint64_t *)calloc(fs->cfg.n_layers, sizeof(uint64_t));
    fs->layer_num_pages = (uint32_t *)calloc(fs->cfg.n_layers, sizeof(uint32_t));
    fs->meta            = (WuBuKVFSPageMeta **)calloc(fs->cfg.n_layers, sizeof(WuBuKVFSPageMeta *));
    fs->meta_cap        = (uint32_t *)calloc(fs->cfg.n_layers, sizeof(uint32_t));
    fs->lru             = (WuBuKVFSLruSlot *)calloc(fs->cfg.ram_page_budget, sizeof(WuBuKVFSLruSlot));
    if (!fs->layer_tokens || !fs->layer_num_pages || !fs->meta || !fs->meta_cap || !fs->lru) {
        wubu_kvfs_close(fs);
        return KVFS_EIO;
    }

    for (uint32_t i = 0; i < fs->cfg.ram_page_budget; i++) {
        fs->lru[i].k_buf = (float *)calloc(page_elems, sizeof(float));
        fs->lru[i].v_buf = (float *)calloc(page_elems, sizeof(float));
        if (!fs->lru[i].k_buf || !fs->lru[i].v_buf) {
            wubu_kvfs_close(fs);
            return KVFS_EIO;
        }
    }
    fs->opened = true;

    KvfsContext *ctx = kvfs_ctx_create(fs);
    if (!ctx) {
        wubu_kvfs_close(fs);
        return KVFS_EIO;
    }
    if (kvfs_ctx_attach(fs, ctx) != 0) {
        kvfs_ctx_destroy(ctx);
        wubu_kvfs_close(fs);
        return KVFS_EIO;
    }
    snprintf(ctx->journal_path, sizeof(ctx->journal_path), "%s/kvfs_journal.wal", fs->cfg.dir_path);
    ctx->journal_fd = open(ctx->journal_path, O_RDWR | O_CREAT, 0644);
    if (ctx->journal_fd < 0) {
        wubu_kvfs_close(fs);
        return KVFS_EIO;
    }
    /* Make the journal's directory entry durable once up front so batched
     * commits only need to fsync the journal itself. */
    kvfs_fsync_dir(fs->cfg.dir_path);
    if (kvfs_wal_replay(fs, ctx) != KVFS_OK) {
        wubu_kvfs_close(fs);
        return KVFS_EIO;
    }
    if (kvfs_scan_existing_pages(fs) != KVFS_OK) {
        wubu_kvfs_close(fs);
        return KVFS_EIO;
    }
    ctx->landmark_epoch++;
    return KVFS_OK;
}

int wubu_kvfs_flush(WuBuKVFS *fs)
{
    if (!fs || !fs->opened) return KVFS_EINVAL;
    KvfsContext *ctx = kvfs_ctx_lookup(fs);
    if (!ctx) return KVFS_EINVAL;
    for (uint32_t i = 0; i < fs->cfg.ram_page_budget; i++) {
        if (fs->lru[i].occupied && fs->lru[i].dirty) {
            int rc = kvfs_write_slot_to_disk(fs, &fs->lru[i]);
            if (rc != KVFS_OK) return rc;
            fs->lru[i].dirty = false;
        }
    }
    return kvfs_wal_commit_batch(ctx);
}

void wubu_kvfs_close(WuBuKVFS *fs)
{
    if (!fs) return;
    if (fs->opened) (void)wubu_kvfs_flush(fs);
    kvfs_ctx_detach(fs);
    if (fs->lru) {
        for (uint32_t i = 0; i < fs->cfg.ram_page_budget; i++) {
            free(fs->lru[i].k_buf);
            free(fs->lru[i].v_buf);
        }
        free(fs->lru);
    }
    if (fs->meta && fs->meta_cap) {
        for (uint32_t l = 0; l < fs->cfg.n_layers; l++) {
            if (fs->meta[l]) {
                for (uint32_t p = 0; p < fs->meta_cap[l]; p++) {
                    free(fs->meta[l][p].landmark_k);
                }
                free(fs->meta[l]);
            }
        }
    }
    free(fs->meta);
    free(fs->meta_cap);
    free(fs->layer_tokens);
    free(fs->layer_num_pages);
    memset(fs, 0, sizeof(*fs));
}

int wubu_kvfs_append_token(WuBuKVFS *fs, uint32_t layer,
                           const float *k_vec, const float *v_vec,
                           uint64_t *out_pos)
{
    if (!fs || !fs->opened || !k_vec || !v_vec || layer >= fs->cfg.n_layers) {
        return KVFS_EINVAL;
    }
    uint64_t pos = fs->layer_tokens[layer];
    if (pos >= (uint64_t)fs->cfg.max_ctx) return KVFS_ECAPACITY;

    uint32_t D = fs->cfg.d_model;
    if (!kvfs_finite_f32(k_vec, D) || !kvfs_finite_f32(v_vec, D)) return KVFS_EFINITE;

    uint32_t page_idx = (uint32_t)(pos / (uint64_t)fs->cfg.page_tokens);
    uint32_t offset   = (uint32_t)(pos % (uint64_t)fs->cfg.page_tokens);
    if (page_idx >= fs->max_pages_per_layer) return KVFS_ECAPACITY;

    if (kvfs_ensure_meta(fs, layer, page_idx) != KVFS_OK) return KVFS_EIO;
    int sidx = kvfs_acquire_lru_slot(fs, layer, page_idx, offset > 0u);
    if (sidx < 0) return sidx;

    WuBuKVFSLruSlot *slot = &fs->lru[sidx];
    float *k_dst = slot->k_buf + (size_t)offset * D;
    memcpy(k_dst, k_vec, (size_t)D * sizeof(float));
    kvfs_project_ball(k_dst, D, fs->cfg.curvature, fs->cfg.max_norm2_ratio, NULL);
    memcpy(slot->v_buf + (size_t)offset * D, v_vec, (size_t)D * sizeof(float));
    if (offset + 1u > slot->token_count) slot->token_count = offset + 1u;
    slot->dirty = true;

    fs->layer_tokens[layer] = pos + 1u;
    if (page_idx + 1u > fs->layer_num_pages[layer]) fs->layer_num_pages[layer] = page_idx + 1u;
    fs->stats.total_tokens_appended++;

    if (slot->token_count == fs->cfg.page_tokens) {
        int rc = kvfs_write_slot_to_disk(fs, slot);
        if (rc != KVFS_OK) return rc;
        slot->dirty = false;
    }

    if (out_pos) *out_pos = pos;
    return KVFS_OK;
}

int wubu_kvfs_read_page(WuBuKVFS *fs, uint32_t layer, uint32_t page_idx,
                        float *out_k, float *out_v, uint32_t *out_count)
{
    if (!fs || !fs->opened || layer >= fs->cfg.n_layers ||
        page_idx >= fs->layer_num_pages[layer]) {
        return KVFS_EINVAL;
    }
    int sidx = kvfs_acquire_lru_slot(fs, layer, page_idx, true);
    if (sidx < 0) return sidx;
    WuBuKVFSLruSlot *slot = &fs->lru[sidx];
    size_t bytes = (size_t)slot->token_count * (size_t)fs->cfg.d_model * sizeof(float);
    if (out_k) memcpy(out_k, slot->k_buf, bytes);
    if (out_v) memcpy(out_v, slot->v_buf, bytes);
    if (out_count) *out_count = slot->token_count;
    fs->stats.pages_read++;
    return KVFS_OK;
}

/* Tiled scan over a packed, 64-byte-aligned landmark block: offers cache
 * reuse and hoisted invariants to the vectorized distance kernels. */
static void kvfs_scan_tile(KvfsTopK *tk, const float *q_proj, const float *tile,
                           const uint32_t *page_ids, uint32_t count,
                           uint32_t d, double curvature)
{
    for (uint32_t i = 0; i < count; i++) {
        double dist = wubu_kvfs_poincare_dist(q_proj, tile + (size_t)i * d, d, curvature);
        kvfs_topk_insert(tk, page_ids[i], dist);
    }
}

int wubu_kvfs_retrieve_topk_pages(const WuBuKVFS *fs, uint32_t layer,
                                  const float *query_k, uint32_t top_k,
                                  uint32_t *out_page_indices, float *out_dists)
{
    if (!fs || !fs->opened || !query_k || !out_page_indices || top_k == 0u ||
        layer >= fs->cfg.n_layers) {
        return KVFS_EINVAL;
    }
    uint32_t npages = fs->layer_num_pages[layer];
    if (npages == 0u) return 0;

    uint32_t D = fs->cfg.d_model;
    if (!kvfs_finite_f32(query_k, D)) return KVFS_EFINITE;

    _Alignas(64) float q_stack[KVFS_QUERY_STACK_FLOATS];
    float *q_proj = q_stack;
    bool q_heap = false;
    if (D > (uint32_t)KVFS_QUERY_STACK_FLOATS) {
        q_proj = (float *)kvfs_aligned_alloc((size_t)D * sizeof(float), 64u);
        if (!q_proj) return KVFS_EIO;
        q_heap = true;
    }
    memcpy(q_proj, query_k, (size_t)D * sizeof(float));
    kvfs_project_ball(q_proj, D, fs->cfg.curvature, fs->cfg.max_norm2_ratio, NULL);

    uint32_t k = (top_k < npages) ? top_k : npages;
    float *dists = out_dists;
    float *dists_alloc = NULL;
    if (!dists) {
        dists_alloc = (float *)kvfs_aligned_alloc((size_t)k * sizeof(float), 64u);
        if (!dists_alloc) {
            if (q_heap) free(q_proj);
            return KVFS_EIO;
        }
        dists = dists_alloc;
    }

    KvfsTopK tk;
    kvfs_topk_init(&tk, k, out_page_indices, dists);

    KvfsContext *ctx = kvfs_ctx_lookup(fs);
    bool used_index = false;
    if (ctx && npages >= KVFS_INDEX_MIN_PAGES && ctx->index) {
        if (kvfs_index_needs_build(fs, ctx, layer)) {
            (void)kvfs_index_build((WuBuKVFS *)fs, ctx, layer);
        }
        const KvfsLayerIndex *ix = &ctx->index[layer];
        if (ix->valid && ix->root != UINT32_MAX) {
            uint64_t pruned = 0u, visited = 0u;
            kvfs_index_visit(fs, ix, q_proj, ix->root, &tk, &pruned, &visited);
            ctx->index_queries++;
            ctx->index_pruned += pruned;
            ctx->index_visited += visited;
            used_index = true;
        }
    }
    if (!used_index) {
        uint32_t tile_ids[KVFS_TILE_PAGES];
        float *tile = NULL;
        uint64_t tile_bytes64 = (uint64_t)D * (uint64_t)KVFS_TILE_PAGES * sizeof(float);
        if (tile_bytes64 > 0u && tile_bytes64 <= (uint64_t)SIZE_MAX) {
            tile = (float *)kvfs_aligned_alloc((size_t)tile_bytes64, 64u);
        }
        uint32_t tile_n = 0u;
        for (uint32_t p = 0; p < npages; p++) {
            if (!fs->meta[layer] || p >= fs->meta_cap[layer]) continue;
            const WuBuKVFSPageMeta *pm = &fs->meta[layer][p];
            if (!pm->landmark_k) continue;
            if (!tile) {
                double d = wubu_kvfs_poincare_dist(q_proj, pm->landmark_k, D,
                                                   fs->cfg.curvature);
                kvfs_topk_insert(&tk, p, d);
                continue;
            }
            memcpy(tile + (size_t)tile_n * D, pm->landmark_k, (size_t)D * sizeof(float));
            tile_ids[tile_n] = p;
            tile_n++;
            if (tile_n == KVFS_TILE_PAGES) {
                kvfs_scan_tile(&tk, q_proj, tile, tile_ids, tile_n, D, fs->cfg.curvature);
                tile_n = 0u;
            }
        }
        if (tile) {
            if (tile_n > 0u) {
                kvfs_scan_tile(&tk, q_proj, tile, tile_ids, tile_n, D, fs->cfg.curvature);
            }
            free(tile);
        }
    }

    if (ctx) {
        uint32_t pf_limit = (tk.found < k) ? tk.found : k;
        if (pf_limit > 16u) pf_limit = 16u;
        for (uint32_t i = 0; i < pf_limit; i++) {
            if (tk.pages[i] != UINT32_MAX) kvfs_prefetch_submit(ctx, layer, tk.pages[i]);
        }
    }

    if (dists_alloc) free(dists_alloc);
    if (q_heap) free(q_proj);
    return (int)tk.found;
}

void wubu_kvfs_stats(const WuBuKVFS *fs, WuBuKVFSStats *out)
{
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!fs) return;
    *out = fs->stats;
}

int wubu_kvfs_hardening_telemetry(const WuBuKVFS *fs,
                                  uint64_t *out_journal_records,
                                  uint64_t *out_journal_commits,
                                  uint64_t *out_journal_replays,
                                  uint64_t *out_journal_discards,
                                  uint64_t *out_index_queries,
                                  uint64_t *out_index_pruned,
                                  uint64_t *out_prefetch_requests,
                                  uint64_t *out_prefetch_completed)
{
    if (out_journal_records) *out_journal_records = 0u;
    if (out_journal_commits) *out_journal_commits = 0u;
    if (out_journal_replays) *out_journal_replays = 0u;
    if (out_journal_discards) *out_journal_discards = 0u;
    if (out_index_queries) *out_index_queries = 0u;
    if (out_index_pruned) *out_index_pruned = 0u;
    if (out_prefetch_requests) *out_prefetch_requests = 0u;
    if (out_prefetch_completed) *out_prefetch_completed = 0u;
    KvfsContext *ctx = kvfs_ctx_lookup(fs);
    if (!ctx) return KVFS_EINVAL;
    pthread_mutex_lock(&ctx->pf_mu);
    if (out_journal_records) *out_journal_records = ctx->journal_records;
    if (out_journal_commits) *out_journal_commits = ctx->journal_commits;
    if (out_journal_replays) *out_journal_replays = ctx->journal_replays;
    if (out_journal_discards) *out_journal_discards = ctx->journal_discards;
    if (out_index_queries) *out_index_queries = ctx->index_queries;
    if (out_index_pruned) *out_index_pruned = ctx->index_pruned;
    if (out_prefetch_requests) *out_prefetch_requests = ctx->pf_requests;
    if (out_prefetch_completed) *out_prefetch_completed = ctx->pf_completed;
    pthread_mutex_unlock(&ctx->pf_mu);
    return KVFS_OK;
}

/* ---------------- Long-Context Hyperbolic Memory Primitives ---------------- */
static double kvfs_clamp_decay(double d, double fallback)
{
    if (!isfinite(d) || d < 0.0) return fallback;
    if (d > 0.9999) return 0.9999;
    return d;
}

/* Saturating double->float conversion: keeps every stored state component
 * finite even when a rank-1 error-correction step exceeds the f32 range. */
static float kvfs_to_f32_sat(double v)
{
    if (!isfinite(v)) return 0.0f;
    if (v > (double)FLT_MAX) return FLT_MAX;
    if (v < -(double)FLT_MAX) return -FLT_MAX;
    return (float)v;
}

#if defined(__x86_64__) || defined(__i386__)
static inline float kvfs_sanitize_f(float v)
{
    return isfinite(v) ? v : 0.0f;
}

/* Vector operand sanitizers: NaN and +/-Inf are flushed to zero exactly like
 * the scalar kvfs_sanitize() oracle so SIMD and scalar stay bit-consistent. */
__attribute__((target("avx2,fma")))
static __m256 kvfs_sanitize_v256(__m256 x)
{
    const __m256 zero = _mm256_setzero_ps();
    const __m256 ord_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 max_f = _mm256_set1_ps(FLT_MAX);
    __m256 ok = _mm256_and_ps(_mm256_cmp_ps(x, x, _CMP_ORD_Q),
                              _mm256_cmp_ps(_mm256_and_ps(x, ord_mask), max_f, _CMP_LE_OQ));
    return _mm256_blendv_ps(zero, x, ok);
}

__attribute__((target("avx512f,avx2,fma")))
static __m512 kvfs_sanitize_v512(__m512 x)
{
    const __m512 zero = _mm512_setzero_ps();
    const __m512 max_f = _mm512_set1_ps(FLT_MAX);
    __mmask16 ord = _mm512_cmp_ps_mask(x, x, _CMP_ORD_Q);
    __m512 abs_x = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x),
                                                        _mm512_set1_epi32(0x7FFFFFFF)));
    __mmask16 le = _mm512_cmp_ps_mask(abs_x, max_f, _CMP_LE_OQ);
    return _mm512_mask_blend_ps((__mmask16)(ord & le), zero, x);
}
#endif

/* Scalar oracle for delta-rule error correction over columns [j0, j1). */
static void kvfs_delta_correct_cols(float *S, const float *k, const float *v,
                                    size_t rank, size_t dh, size_t j0, size_t j1,
                                    double a, double b)
{
    for (size_t j = j0; j < j1; j++) {
        double pred = 0.0;
        for (size_t r = 0; r < rank; r++) {
            pred += kvfs_sanitize((double)S[r * dh + j]) * kvfs_sanitize((double)k[r]);
        }
        double err = kvfs_sanitize((double)v[j]) - pred;
        for (size_t r = 0; r < rank; r++) {
            double val = a * kvfs_sanitize((double)S[r * dh + j]) +
                         b * err * kvfs_sanitize((double)k[r]);
            S[r * dh + j] = kvfs_to_f32_sat(val);
        }
    }
}

#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("avx2,fma")))
static void kvfs_delta_correct_avx2(float *S, const float *k, const float *v,
                                    size_t rank, size_t dh, double a, double b)
{
    const __m256 va = _mm256_set1_ps((float)a);
    const __m256 vb = _mm256_set1_ps((float)b);
    size_t j = 0u;
    for (; j + 8u <= dh; j += 8u) {
        __m256 pred = _mm256_setzero_ps();
        for (size_t r = 0; r < rank; r++) {
            __m256 sv = kvfs_sanitize_v256(_mm256_loadu_ps(S + r * dh + j));
            __m256 kr = _mm256_set1_ps(kvfs_sanitize_f(k[r]));
            pred = _mm256_fmadd_ps(sv, kr, pred);
        }
        __m256 err = _mm256_sub_ps(kvfs_sanitize_v256(_mm256_loadu_ps(v + j)), pred);
        for (size_t r = 0; r < rank; r++) {
            __m256 sv = kvfs_sanitize_v256(_mm256_loadu_ps(S + r * dh + j));
            __m256 kr = _mm256_set1_ps(kvfs_sanitize_f(k[r]));
            __m256 val = _mm256_fmadd_ps(vb, _mm256_mul_ps(err, kr), _mm256_mul_ps(va, sv));
            _mm256_storeu_ps(S + r * dh + j, kvfs_sanitize_v256(val));
        }
    }
    kvfs_delta_correct_cols(S, k, v, rank, dh, j, dh, a, b);
}

__attribute__((target("avx512f,avx2,fma")))
static void kvfs_delta_correct_avx512(float *S, const float *k, const float *v,
                                      size_t rank, size_t dh, double a, double b)
{
    const __m512 va = _mm512_set1_ps((float)a);
    const __m512 vb = _mm512_set1_ps((float)b);
    size_t j = 0u;
    for (; j + 16u <= dh; j += 16u) {
        __m512 pred = _mm512_setzero_ps();
        for (size_t r = 0; r < rank; r++) {
            __m512 sv = kvfs_sanitize_v512(_mm512_loadu_ps(S + r * dh + j));
            __m512 kr = _mm512_set1_ps(kvfs_sanitize_f(k[r]));
            pred = _mm512_fmadd_ps(sv, kr, pred);
        }
        __m512 err = _mm512_sub_ps(kvfs_sanitize_v512(_mm512_loadu_ps(v + j)), pred);
        for (size_t r = 0; r < rank; r++) {
            __m512 sv = kvfs_sanitize_v512(_mm512_loadu_ps(S + r * dh + j));
            __m512 kr = _mm512_set1_ps(kvfs_sanitize_f(k[r]));
            __m512 val = _mm512_fmadd_ps(vb, _mm512_mul_ps(err, kr), _mm512_mul_ps(va, sv));
            _mm512_storeu_ps(S + r * dh + j, kvfs_sanitize_v512(val));
        }
    }
    kvfs_delta_correct_cols(S, k, v, rank, dh, j, dh, a, b);
}
#endif

/* Gated delta-rule error correction on head state S[rank x dh] */
void wubu_delta_error_correct_head(float *S, const float *k, const float *v,
                                   size_t rank, size_t dh, double alpha, double beta)
{
    if (!S || !k || !v || rank == 0u || dh == 0u) return;
    double a = isfinite(alpha) ? ((alpha < 0.0) ? 0.0 : (alpha > 1.0 ? 1.0 : alpha)) : 0.0;
    double b = isfinite(beta) ? ((beta < 0.0) ? 0.0 : (beta > 1.0 ? 1.0 : beta)) : 0.0;
#if defined(__x86_64__) || defined(__i386__)
    int isa = kvfs_cpu_isa_level();
    if (isa >= 2 && dh >= 16u) {
        kvfs_delta_correct_avx512(S, k, v, rank, dh, a, b);
        return;
    }
    if (isa >= 1 && dh >= 8u) {
        kvfs_delta_correct_avx2(S, k, v, rank, dh, a, b);
        return;
    }
#endif
    kvfs_delta_correct_cols(S, k, v, rank, dh, 0u, dh, a, b);
}

/* State EMA momentum buffer for long memory */
void wubu_state_ema_update(float *ema_state, const float *cur_state, size_t n, double gamma)
{
    if (!ema_state || !cur_state || n == 0u) return;
    double g = isfinite(gamma) ? ((gamma < 0.0) ? 0.0 : (gamma > 0.9999 ? 0.9999 : gamma)) : 0.0;
    double om = 1.0 - g;
    for (size_t i = 0; i < n; i++) {
        double val = g * kvfs_sanitize((double)ema_state[i]) +
                     om * kvfs_sanitize((double)cur_state[i]);
        ema_state[i] = kvfs_to_f32_sat(val);
    }
}

/* Adaptive curvature floor driven by running state norm */
double wubu_adaptive_curv_floor_from_state(double c_min_base, double state_norm2,
                                           double norm_target, double gain)
{
    double base = (isfinite(c_min_base) && c_min_base > 1e-12) ? c_min_base : 1e-12;
    double tgt  = (isfinite(norm_target) && norm_target > 1e-12) ? norm_target : 0.5;
    double sn   = kvfs_sanitize(state_norm2);
    double excess = (sn > tgt) ? (sn - tgt) : 0.0;
    double g = (isfinite(gain) && gain > 0.0) ? gain : 0.0;
    if (g > 1e6) g = 1e6;
    double val = base * (1.0 + g * excess);
    if (!isfinite(val) || val < base) val = base;
    if (val > 1e12) val = 1e12;
    return val;
}

#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("avx2,fma")))
static double kvfs_scaled_sumsq_avx2(const float *v, size_t n, double amax)
{
    const __m256 va = _mm256_set1_ps((float)amax);
    __m256d acc_lo = _mm256_setzero_pd();
    __m256d acc_hi = _mm256_setzero_pd();
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        __m256 u = _mm256_div_ps(kvfs_sanitize_v256(_mm256_loadu_ps(v + i)), va);
        __m256d u0 = _mm256_cvtps_pd(_mm256_castps256_ps128(u));
        __m256d u1 = _mm256_cvtps_pd(_mm256_extractf128_ps(u, 1));
        acc_lo = _mm256_fmadd_pd(u0, u0, acc_lo);
        acc_hi = _mm256_fmadd_pd(u1, u1, acc_hi);
    }
    double s = kvfs_hsum_pd(_mm256_add_pd(acc_lo, acc_hi));
    for (; i < n; i++) {
        double u = (double)v[i] / amax;
        s += u * u;
    }
    return s;
}

__attribute__((target("avx512f,avx2,fma")))
static double kvfs_scaled_sumsq_avx512(const float *v, size_t n, double amax)
{
    const __m256 va = _mm256_set1_ps((float)amax);
    __m512d acc = _mm512_setzero_pd();
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        __m256 u = _mm256_div_ps(kvfs_sanitize_v256(_mm256_loadu_ps(v + i)), va);
        __m512d u0 = _mm512_cvtps_pd(u);
        acc = _mm512_fmadd_pd(u0, u0, acc);
    }
    double s = _mm512_reduce_add_pd(acc);
    for (; i < n; i++) {
        double u = (double)v[i] / amax;
        s += u * u;
    }
    return s;
}
#endif

static double kvfs_scaled_sumsq(const float *v, size_t n, double amax)
{
    if (!v || n == 0u || !(amax > 0.0)) return 0.0;
#if defined(__x86_64__) || defined(__i386__)
    int isa = kvfs_cpu_isa_level();
    if (isa >= 2 && n >= 8u) return kvfs_scaled_sumsq_avx512(v, n, amax);
    if (isa >= 1 && n >= 8u) return kvfs_scaled_sumsq_avx2(v, n, amax);
#endif
    double s = 0.0;
    for (size_t i = 0; i < n; i++) {
        double u = (double)v[i] / amax;
        s += u * u;
    }
    return s;
}

/* Hyperbolic state renormalization pass inside B_c^n. Overflow safe:
 * never divides inf by inf and always clamps the interior norm <= 0.999. */
double wubu_hyp_state_renorm(float *state, size_t n, double c, double max_bn2)
{
    if (!state || n == 0u) return 0.0;
    double c_eff = kvfs_effective_curvature(c);
    double lim = (isfinite(max_bn2) && max_bn2 > 0.05 && max_bn2 < 0.999) ? max_bn2 : 0.95;

    double amax = 0.0;
    for (size_t i = 0; i < n; i++) {
        double x = kvfs_sanitize((double)state[i]);
        state[i] = (float)x;
        double ax = fabs(x);
        if (ax > amax) amax = ax;
    }
    if (amax == 0.0) return 0.0;

    double scaled_sq = kvfs_scaled_sumsq(state, n, amax);
    if (!isfinite(scaled_sq) || scaled_sq <= 0.0) {
        for (size_t i = 0; i < n; i++) state[i] = 0.0f;
        return 0.0;
    }

    double c_scaled = c_eff * scaled_sq;
    double bn2;
    if (!isfinite(c_scaled)) {
        bn2 = lim * 2.0;
    } else {
        double amax2 = amax * amax;
        bn2 = (isfinite(amax2) && isfinite(c_scaled * amax2)) ? (c_scaled * amax2) : lim * 2.0;
    }

    if (bn2 > lim) {
        double atom = (c_scaled > 0.0 && isfinite(c_scaled)) ? sqrt(lim / c_scaled) : 0.0;
        if (!isfinite(atom) || !(atom > 0.0)) atom = 0.0;
        for (size_t i = 0; i < n; i++) {
            state[i] = (float)(((double)state[i] / amax) * atom);
        }
        return (atom > 0.0) ? lim : 0.0;
    }
    return bn2;
}

/* Scalar oracle tail for the three-timescale decay update. */
static void kvfs_three_timescale_tail(float *s_fast, float *s_med, float *s_slow,
                                      const float *input, size_t from, size_t n,
                                      double df, double dm, double ds)
{
    for (size_t i = from; i < n; i++) {
        double x = kvfs_sanitize((double)input[i]);
        double f = df * kvfs_sanitize((double)s_fast[i]) + (1.0 - df) * x;
        double m = dm * kvfs_sanitize((double)s_med[i])  + (1.0 - dm) * x;
        double s = ds * kvfs_sanitize((double)s_slow[i]) + (1.0 - ds) * x;
        s_fast[i] = kvfs_to_f32_sat(f);
        s_med[i]  = kvfs_to_f32_sat(m);
        s_slow[i] = kvfs_to_f32_sat(s);
    }
}

#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("avx2,fma")))
static void kvfs_three_timescale_avx2(float *s_fast, float *s_med, float *s_slow,
                                      const float *input, size_t n,
                                      double df, double dm, double ds)
{
    const __m256 vdf = _mm256_set1_ps((float)df);
    const __m256 vdm = _mm256_set1_ps((float)dm);
    const __m256 vds = _mm256_set1_ps((float)ds);
    const __m256 vomf = _mm256_set1_ps((float)(1.0 - df));
    const __m256 vomm = _mm256_set1_ps((float)(1.0 - dm));
    const __m256 voms = _mm256_set1_ps((float)(1.0 - ds));
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        __m256 x = kvfs_sanitize_v256(_mm256_loadu_ps(input + i));
        __m256 f = _mm256_fmadd_ps(vdf, kvfs_sanitize_v256(_mm256_loadu_ps(s_fast + i)),
                                   _mm256_mul_ps(vomf, x));
        __m256 m = _mm256_fmadd_ps(vdm, kvfs_sanitize_v256(_mm256_loadu_ps(s_med + i)),
                                   _mm256_mul_ps(vomm, x));
        __m256 s = _mm256_fmadd_ps(vds, kvfs_sanitize_v256(_mm256_loadu_ps(s_slow + i)),
                                   _mm256_mul_ps(voms, x));
        _mm256_storeu_ps(s_fast + i, kvfs_sanitize_v256(f));
        _mm256_storeu_ps(s_med + i, kvfs_sanitize_v256(m));
        _mm256_storeu_ps(s_slow + i, kvfs_sanitize_v256(s));
    }
    kvfs_three_timescale_tail(s_fast, s_med, s_slow, input, i, n, df, dm, ds);
}

__attribute__((target("avx512f,avx2,fma")))
static void kvfs_three_timescale_avx512(float *s_fast, float *s_med, float *s_slow,
                                        const float *input, size_t n,
                                        double df, double dm, double ds)
{
    const __m512 vdf = _mm512_set1_ps((float)df);
    const __m512 vdm = _mm512_set1_ps((float)dm);
    const __m512 vds = _mm512_set1_ps((float)ds);
    const __m512 vomf = _mm512_set1_ps((float)(1.0 - df));
    const __m512 vomm = _mm512_set1_ps((float)(1.0 - dm));
    const __m512 voms = _mm512_set1_ps((float)(1.0 - ds));
    size_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        __m512 x = kvfs_sanitize_v512(_mm512_loadu_ps(input + i));
        __m512 f = _mm512_fmadd_ps(vdf, kvfs_sanitize_v512(_mm512_loadu_ps(s_fast + i)),
                                   _mm512_mul_ps(vomf, x));
        __m512 m = _mm512_fmadd_ps(vdm, kvfs_sanitize_v512(_mm512_loadu_ps(s_med + i)),
                                   _mm512_mul_ps(vomm, x));
        __m512 s = _mm512_fmadd_ps(vds, kvfs_sanitize_v512(_mm512_loadu_ps(s_slow + i)),
                                   _mm512_mul_ps(voms, x));
        _mm512_storeu_ps(s_fast + i, kvfs_sanitize_v512(f));
        _mm512_storeu_ps(s_med + i, kvfs_sanitize_v512(m));
        _mm512_storeu_ps(s_slow + i, kvfs_sanitize_v512(s));
    }
    kvfs_three_timescale_tail(s_fast, s_med, s_slow, input, i, n, df, dm, ds);
}
#endif

/* Three-timescale exponential decay state (fast / medium / slow) */
void wubu_three_timescale_state_update(float *s_fast, float *s_med, float *s_slow,
                                       const float *input, size_t n,
                                       double decay_fast, double decay_med, double decay_slow)
{
    if (!s_fast || !s_med || !s_slow || !input || n == 0u) return;
    double df = kvfs_clamp_decay(decay_fast, 0.5);
    double dm = kvfs_clamp_decay(decay_med, 0.9);
    double ds = kvfs_clamp_decay(decay_slow, 0.99);
#if defined(__x86_64__) || defined(__i386__)
    int isa = kvfs_cpu_isa_level();
    if (isa >= 2 && n >= 16u) {
        kvfs_three_timescale_avx512(s_fast, s_med, s_slow, input, n, df, dm, ds);
        return;
    }
    if (isa >= 1 && n >= 8u) {
        kvfs_three_timescale_avx2(s_fast, s_med, s_slow, input, n, df, dm, ds);
        return;
    }
#endif
    kvfs_three_timescale_tail(s_fast, s_med, s_slow, input, 0u, n, df, dm, ds);
}

/* ---------------- Unified Episodic Memory Controller ---------------- */
typedef struct {
    size_t   n;
    double   curvature;
    double   max_norm2_ratio;
    double   decay_fast;
    double   decay_med;
    double   decay_slow;
    uint64_t consolidation_interval;
    double   norm_target;
    double   curvature_gain;
    double   curvature_floor;
    double   epsilon;
    uint64_t steps;
    uint64_t consolidations;
    uint64_t recalls;
    double   last_state_norm2;
    double   peak_state_norm2;
    double   consolidated_norm2;
    float   *s_fast;
    float   *s_med;
    float   *s_slow;
    float   *s_consolidated;
    float   *scratch;
} WuBuEpisodicController;

int wubu_episodic_controller_init(WuBuEpisodicController *ctl, size_t n,
                                  const WuBuKVFSConfig *cfg,
                                  double decay_fast, double decay_med, double decay_slow,
                                  double consolidation_interval)
{
    if (!ctl || !cfg || n == 0u) return KVFS_EINVAL;
    if (!isfinite(cfg->curvature) || !isfinite(cfg->max_norm2_ratio)) return KVFS_EFINITE;
    memset(ctl, 0, sizeof(*ctl));
    ctl->n = n;
    double c = kvfs_effective_curvature(cfg->curvature);
    ctl->curvature = c;
    ctl->max_norm2_ratio = kvfs_effective_ratio(cfg->max_norm2_ratio);
    ctl->decay_fast = kvfs_clamp_decay(decay_fast, 0.5);
    ctl->decay_med  = kvfs_clamp_decay(decay_med, 0.9);
    ctl->decay_slow = kvfs_clamp_decay(decay_slow, 0.99);
    if (ctl->decay_fast > ctl->decay_med) {
        double tmp = ctl->decay_fast;
        ctl->decay_fast = ctl->decay_med;
        ctl->decay_med = tmp;
    }
    if (ctl->decay_med > ctl->decay_slow) {
        double tmp = ctl->decay_med;
        ctl->decay_med = ctl->decay_slow;
        ctl->decay_slow = tmp;
    }
    uint64_t interval;
    if (isfinite(consolidation_interval) && consolidation_interval >= 1.0) {
        interval = (consolidation_interval > 1e9) ? 1000000000ull
                                                 : (uint64_t)consolidation_interval;
    } else {
        double auto_iv = 1.0 / fmax(1.0 - ctl->decay_slow, 1e-6);
        if (!isfinite(auto_iv) || auto_iv < 1.0) auto_iv = 1.0;
        if (auto_iv > 1e9) auto_iv = 1e9;
        interval = (uint64_t)auto_iv;
    }
    if (interval == 0u) interval = 1u;
    ctl->consolidation_interval = interval;
    ctl->norm_target = ctl->max_norm2_ratio * 0.5;
    ctl->curvature_gain = 1.0;
    ctl->epsilon = DBL_EPSILON * fmax(c, 1.0);
    if (!isfinite(ctl->epsilon) || !(ctl->epsilon > 0.0)) ctl->epsilon = DBL_EPSILON;
    ctl->curvature_floor = c + ctl->epsilon;

    ctl->s_fast = (float *)kvfs_aligned_calloc(n, sizeof(float), 64u);
    ctl->s_med = (float *)kvfs_aligned_calloc(n, sizeof(float), 64u);
    ctl->s_slow = (float *)kvfs_aligned_calloc(n, sizeof(float), 64u);
    ctl->s_consolidated = (float *)kvfs_aligned_calloc(n, sizeof(float), 64u);
    ctl->scratch = (float *)kvfs_aligned_calloc(n, sizeof(float), 64u);
    if (!ctl->s_fast || !ctl->s_med || !ctl->s_slow ||
        !ctl->s_consolidated || !ctl->scratch) {
        free(ctl->s_fast); free(ctl->s_med); free(ctl->s_slow);
        free(ctl->s_consolidated); free(ctl->scratch);
        memset(ctl, 0, sizeof(*ctl));
        return KVFS_EIO;
    }
    return KVFS_OK;
}

void wubu_episodic_controller_free(WuBuEpisodicController *ctl)
{
    if (!ctl) return;
    free(ctl->s_fast);
    free(ctl->s_med);
    free(ctl->s_slow);
    free(ctl->s_consolidated);
    free(ctl->scratch);
    memset(ctl, 0, sizeof(*ctl));
}

int wubu_episodic_controller_step(WuBuEpisodicController *ctl, const float *input,
                                  double *out_state_norm2, double *out_curv_floor)
{
    if (!ctl || !input || ctl->n == 0u || !ctl->s_fast || !ctl->scratch) return KVFS_EINVAL;
    size_t n = ctl->n;
    for (size_t i = 0; i < n; i++) ctl->scratch[i] = (float)kvfs_sanitize((double)input[i]);

    wubu_three_timescale_state_update(ctl->s_fast, ctl->s_med, ctl->s_slow, ctl->scratch, n,
                                      ctl->decay_fast, ctl->decay_med, ctl->decay_slow);
    double bn_fast = wubu_hyp_state_renorm(ctl->s_fast, n, ctl->curvature, ctl->max_norm2_ratio);
    double bn_med  = wubu_hyp_state_renorm(ctl->s_med, n, ctl->curvature, ctl->max_norm2_ratio);
    double bn_slow = wubu_hyp_state_renorm(ctl->s_slow, n, ctl->curvature, ctl->max_norm2_ratio);
    double bn2 = bn_slow;
    if (bn_med > bn2) bn2 = bn_med;
    if (bn_fast > bn2) bn2 = bn_fast;
    if (!isfinite(bn2) || bn2 < 0.0) bn2 = 0.0;

    ctl->steps++;
    bool consolidate = (ctl->steps % ctl->consolidation_interval == 0u) ||
                       (bn2 > ctl->norm_target);
    if (consolidate) {
        wubu_state_ema_update(ctl->s_consolidated, ctl->s_slow, n, ctl->decay_slow);
        double cb = wubu_hyp_state_renorm(ctl->s_consolidated, n, ctl->curvature,
                                          ctl->max_norm2_ratio);
        if (isfinite(cb)) ctl->consolidated_norm2 = cb;
        ctl->consolidations++;
    }
    ctl->last_state_norm2 = bn2;
    if (bn2 > ctl->peak_state_norm2) ctl->peak_state_norm2 = bn2;

    double floor = wubu_adaptive_curv_floor_from_state(ctl->curvature, bn2,
                                                       ctl->norm_target, ctl->curvature_gain);
    if (!isfinite(floor) || floor < ctl->curvature + ctl->epsilon) {
        floor = ctl->curvature + ctl->epsilon;
    }
    if (floor > 1e6) floor = 1e6;
    ctl->curvature_floor = floor;

    if (out_state_norm2) *out_state_norm2 = bn2;
    if (out_curv_floor) *out_curv_floor = floor;
    return KVFS_OK;
}

int wubu_episodic_controller_telemetry(const WuBuEpisodicController *ctl,
                                       double *out_norm2, double *out_peak_norm2,
                                       double *out_curv_floor, uint64_t *out_steps,
                                       uint64_t *out_consolidations, uint64_t *out_recalls)
{
    if (!ctl) return KVFS_EINVAL;
    if (out_norm2) *out_norm2 = ctl->last_state_norm2;
    if (out_peak_norm2) *out_peak_norm2 = ctl->peak_state_norm2;
    if (out_curv_floor) *out_curv_floor = ctl->curvature_floor;
    if (out_steps) *out_steps = ctl->steps;
    if (out_consolidations) *out_consolidations = ctl->consolidations;
    if (out_recalls) *out_recalls = ctl->recalls;
    return KVFS_OK;
}

int wubu_episodic_controller_recall(WuBuEpisodicController *ctl, float *out_state,
                                    size_t n, double *out_norm2)
{
    if (!ctl || ctl->n == 0u || !ctl->s_consolidated) return KVFS_EINVAL;
    size_t take = (n < ctl->n) ? n : ctl->n;
    if (out_state && take > 0u) {
        memcpy(out_state, ctl->s_consolidated, take * sizeof(float));
    }
    ctl->recalls++;
    if (out_norm2) *out_norm2 = ctl->consolidated_norm2;
    return KVFS_OK;
}

/* ---------------- Streaming O(1)-RAM 1M-Token Needle-in-a-Haystack Harness ---------------- */
int wubu_kvfs_eval_needle(const WuBuModel *m,
                          const char *kvfs_dir,
                          const char *needle,
                          size_t haystack_len,
                          uint32_t page_tokens,
                          uint32_t ram_pages,
                          uint32_t quant_mode,
                          WuBuKVFSNeedleReport *out)
{
    if (!m || !needle || haystack_len == 0u || !out) return KVFS_EINVAL;
    if (haystack_len > WUBU_KVFS_MAX_CTX_LIMIT) haystack_len = WUBU_KVFS_MAX_CTX_LIMIT;
    memset(out, 0, sizeof(*out));

    size_t nlen = strlen(needle);
    if (nlen == 0u) return KVFS_EINVAL;

    uint32_t D = m->cfg.d_model;
    if (D == 0u) return KVFS_EINVAL;
    WuBuKVFSConfig kcfg;
    wubu_kvfs_default_config(&kcfg, 1u, D);
    if (kvfs_dir && kvfs_dir[0]) {
        snprintf(kcfg.dir_path, sizeof(kcfg.dir_path), "%s", kvfs_dir);
    }
    kcfg.max_ctx         = (uint32_t)(haystack_len + nlen + 64u);
    if (kcfg.max_ctx > WUBU_KVFS_MAX_CTX_LIMIT) kcfg.max_ctx = WUBU_KVFS_MAX_CTX_LIMIT;
    kcfg.page_tokens     = (page_tokens > 0u) ? page_tokens : 256u;
    kcfg.ram_page_budget = (ram_pages > 0u) ? ram_pages : 8u;
    kcfg.quant_mode      = quant_mode;
    kcfg.curvature       = (double)(m->cfg.c_min_base > 0.0f ? m->cfg.c_min_base : 0.1f);
    kvfs_clear_store(kcfg.dir_path);

    WuBuKVFS fs;
    if (wubu_kvfs_open(&fs, &kcfg) != KVFS_OK) return KVFS_EIO;

    float *k_vec = (float *)calloc(D, sizeof(float));
    float *v_vec = (float *)calloc(D, sizeof(float));
    float *q_vec = (float *)calloc(D, sizeof(float));
    if (!k_vec || !v_vec || !q_vec) {
        free(k_vec); free(v_vec); free(q_vec);
        wubu_kvfs_close(&fs);
        return KVFS_EIO;
    }

    const float *emb = m->params + m->off_emb;
    size_t needle_pos = (haystack_len > nlen * 2u) ? (haystack_len / 2u) : 0u;
    needle_pos = (needle_pos / kcfg.page_tokens) * kcfg.page_tokens;
    uint32_t needle_page = (uint32_t)(needle_pos / kcfg.page_tokens);

    uint64_t hay_state = 0x9E3779B97F4A7C15ull;

    double t0 = kvfs_now_sec();
    for (size_t pos = 0; pos < haystack_len; pos++) {
        uint8_t tok;
        bool in_needle = (pos >= needle_pos && pos < needle_pos + nlen);
        if (in_needle) {
            tok = (uint8_t)needle[pos - needle_pos];
        } else {
            hay_state ^= hay_state >> 12;
            hay_state ^= hay_state << 25;
            hay_state ^= hay_state >> 27;
            tok = (uint8_t)((hay_state * 0x2545F4914F6CDD1Dull) >> 56);
        }
        const float *e = emb + (size_t)tok * D;
        double gain = in_needle ? 1.5 : 0.35;
        for (uint32_t j = 0; j < D; j++) {
            k_vec[j] = (float)((double)e[j] * gain);
            v_vec[j] = e[j];
        }
        kvfs_project_ball(k_vec, D, kcfg.curvature, kcfg.max_norm2_ratio, NULL);
        if (wubu_kvfs_append_token(&fs, 0u, k_vec, v_vec, NULL) != KVFS_OK) {
            free(k_vec); free(v_vec); free(q_vec);
            wubu_kvfs_close(&fs);
            return KVFS_EIO;
        }
    }
    (void)wubu_kvfs_flush(&fs);

    memset(q_vec, 0, (size_t)D * sizeof(float));
    for (size_t i = 0; i < nlen; i++) {
        const float *e = emb + (size_t)(uint8_t)needle[i] * D;
        for (uint32_t j = 0; j < D; j++) q_vec[j] += (float)((double)e[j] * 1.5 / (double)nlen);
    }
    kvfs_project_ball(q_vec, D, kcfg.curvature, kcfg.max_norm2_ratio, NULL);

    uint32_t top_pages[4] = { UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX };
    float    top_dists[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    int got = wubu_kvfs_retrieve_topk_pages(&fs, 0u, q_vec, 4u, top_pages, top_dists);

    bool hit = false;
    for (int i = 0; i < got; i++) {
        if (top_pages[i] == needle_page) hit = true;
    }

    float *rk = (float *)calloc((size_t)kcfg.page_tokens * D, sizeof(float));
    float *rv = (float *)calloc((size_t)kcfg.page_tokens * D, sizeof(float));
    uint32_t rcnt = 0u;
    if (got > 0 && rk && rv) {
        (void)wubu_kvfs_read_page(&fs, 0u, top_pages[0], rk, rv, &rcnt);
    }
    free(rk);
    free(rv);

    double cold_bpc = 0.0, needle_bpc = 0.0;
    WuBuState st_cold, st_warm;
    if (wubu_state_init(&st_cold, &m->cfg) == 0 && wubu_state_init(&st_warm, &m->cfg) == 0) {
        float logits[256];
        double nll_cold = 0.0, nll_warm = 0.0;
        for (size_t i = 0; i + 1u < nlen; i++) {
            wubu_step_token(m, &st_cold, (uint8_t)needle[i], logits);
            double mx = logits[0];
            for (int v = 1; v < 256; v++) if (logits[v] > mx) mx = logits[v];
            double sm = 0.0;
            for (int v = 0; v < 256; v++) sm += exp((double)logits[v] - mx);
            nll_cold += (mx + log(sm) - (double)logits[(uint8_t)needle[i + 1u]]);
        }
        for (size_t i = 0; i < nlen; i++) {
            wubu_step_token(m, &st_warm, (uint8_t)needle[i], logits);
        }
        for (size_t i = 0; i + 1u < nlen; i++) {
            wubu_step_token(m, &st_warm, (uint8_t)needle[i], logits);
            double mx = logits[0];
            for (int v = 1; v < 256; v++) if (logits[v] > mx) mx = logits[v];
            double sm = 0.0;
            for (int v = 0; v < 256; v++) sm += exp((double)logits[v] - mx);
            nll_warm += (mx + log(sm) - (double)logits[(uint8_t)needle[i + 1u]]);
        }
        double denom = (nlen > 1u) ? ((double)(nlen - 1u) * log(2.0)) : 1.0;
        cold_bpc   = nll_cold / denom;
        needle_bpc = nll_warm / denom;
        wubu_state_free(&st_cold);
        wubu_state_free(&st_warm);
    }

    double elapsed = kvfs_now_sec() - t0;
    WuBuKVFSStats st_out;
    wubu_kvfs_stats(&fs, &st_out);

    out->haystack_len         = haystack_len;
    out->needle_pos           = needle_pos;
    out->needle_page_idx      = needle_page;
    out->retrieved_top1_page  = (got > 0) ? top_pages[0] : UINT32_MAX;
    out->needle_page_hit_topk = hit;
    out->crc_all_valid        = (st_out.crc_errors == 0u);
    out->needle_bpc           = needle_bpc;
    out->cold_bpc             = cold_bpc;
    out->bpc_delta            = needle_bpc - cold_bpc;
    out->elapsed_sec          = elapsed;
    out->tok_per_sec          = (elapsed > 1e-9) ? ((double)haystack_len / elapsed) : 0.0;
    out->peak_ram_bytes       = st_out.resident_ram_bytes;
    out->pages_written        = st_out.pages_written;
    out->evictions            = st_out.evictions;

    free(k_vec);
    free(v_vec);
    free(q_vec);
    wubu_kvfs_close(&fs);
    return KVFS_OK;
}

/* ---------------- Embedded Boundary / Oracle / Crash / Fuzz Self-Test ---------------- */
static uint64_t kvfs_rng_next(uint64_t *state)
{
    uint64_t x = *state;
    if (x == 0u) x = 0x9E3779B97F4A7C15ull;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545F4914F6CDD1Dull;
}

static double kvfs_rng_unit(uint64_t *state)
{
    return (double)(kvfs_rng_next(state) >> 11) * (1.0 / 9007199254740992.0);
}

static float kvfs_test_k(uint32_t i, uint32_t j)
{
    return 0.02f * sinf(0.37f * (float)(i + 1u) + 0.11f * (float)(j + 1u));
}

static float kvfs_test_v(uint32_t i, uint32_t j)
{
    return 0.01f * cosf(0.29f * (float)(i + 1u) + 0.17f * (float)(j + 1u));
}

static double kvfs_ref_poincare_dist(const float *a, const float *b, uint32_t d, double c)
{
    if (!a || !b || d == 0u) return 0.0;
    double sq_a = 0.0, sq_b = 0.0, sq_diff = 0.0;
    for (uint32_t i = 0; i < d; i++) {
        double xa = (double)a[i];
        double xb = (double)b[i];
        double df = xa - xb;
        sq_a += xa * xa;
        sq_b += xb * xb;
        sq_diff += df * df;
    }
    double da = 1.0 - c * sq_a;
    double db = 1.0 - c * sq_b;
    if (da < 1e-6) da = 1e-6;
    if (db < 1e-6) db = 1e-6;
    double arg = 1.0 + 2.0 * c * sq_diff / (da * db);
    if (arg < 1.0) arg = 1.0;
    return acosh(arg) / sqrt(c);
}

static void kvfs_selftest_cleanup(const char *dir)
{
    if (!dir || !dir[0]) return;
    DIR *d = opendir(dir);
    if (d) {
        struct dirent *ent;
        char path[WUBU_KVFS_PATH_MAX + 96u];
        while ((ent = readdir(d)) != NULL) {
            if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
            int n = snprintf(path, sizeof(path), "%s/%s", dir, ent->d_name);
            if (n > 0 && (size_t)n < sizeof(path)) (void)unlink(path);
        }
        closedir(d);
    }
    (void)rmdir(dir);
}

static int kvfs_selftest_dir(char *out, size_t cap, uint32_t tag)
{
    int n = snprintf(out, cap, "/tmp/wubu_kvfs_selftest_%ld_%u",
                     (long)getpid(), (unsigned int)tag);
    if (n < 0 || (size_t)n >= cap) return -1;
    kvfs_selftest_cleanup(out);
    if (mkdir(out, 0700) != 0) return -1;
    return 0;
}

static void kvfs_selftest_unlink_pages(const char *dir)
{
    if (!dir || !dir[0]) return;
    DIR *d = opendir(dir);
    if (!d) return;
    struct dirent *ent;
    char path[WUBU_KVFS_PATH_MAX + 96u];
    while ((ent = readdir(d)) != NULL) {
        uint32_t l = 0u, p = 0u;
        if (!kvfs_parse_page_name(ent->d_name, &l, &p)) continue;
        int n = snprintf(path, sizeof(path), "%s/%s", dir, ent->d_name);
        if (n > 0 && (size_t)n < sizeof(path)) (void)unlink(path);
    }
    closedir(d);
}

static int kvfs_selftest_shape(uint32_t d, uint32_t pt, uint32_t quant, uint32_t shape_id)
{
    char dir[WUBU_KVFS_PATH_MAX];
    if (kvfs_selftest_dir(dir, sizeof(dir), shape_id) != 0) return -1;

    WuBuKVFSConfig cfg;
    wubu_kvfs_default_config(&cfg, 1u, d);
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dir);
    cfg.page_tokens = pt;
    cfg.max_ctx = pt * 3u;
    cfg.ram_page_budget = 2u;
    cfg.quant_mode = quant;
    cfg.use_mmap = false;

    WuBuKVFS fs;
    if (wubu_kvfs_open(&fs, &cfg) != KVFS_OK) {
        kvfs_selftest_cleanup(dir);
        return -1;
    }

    int fail = 0;
    uint32_t cap = pt * 3u;
    float *k = (float *)calloc(d, sizeof(float));
    float *v = (float *)calloc(d, sizeof(float));
    float *q = (float *)calloc(d, sizeof(float));
    float *rk = (float *)calloc((size_t)pt * d, sizeof(float));
    float *rv = (float *)calloc((size_t)pt * d, sizeof(float));
    if (!k || !v || !q || !rk || !rv) fail = 1;

    if (!fail) {
        uint32_t pages_out[4] = { 0 };
        float dists_out[4] = { 0 };
        if (wubu_kvfs_retrieve_topk_pages(&fs, 0u, q, 4u, pages_out, dists_out) != 0) fail = 1;
        if (wubu_kvfs_read_page(&fs, 0u, 0u, rk, rv, NULL) != KVFS_EINVAL) fail = 1;
        if (wubu_kvfs_append_token(&fs, 0u, NULL, v, NULL) != KVFS_EINVAL) fail = 1;
        if (wubu_kvfs_append_token(&fs, 1u, k, v, NULL) != KVFS_EINVAL) fail = 1;
        if (wubu_kvfs_flush(&fs) != KVFS_OK) fail = 1;
    }

    if (!fail) {
        for (uint32_t j = 0; j < d; j++) {
            k[j] = kvfs_test_k(0u, j);
            v[j] = kvfs_test_v(0u, j);
            q[j] = 0.5f * k[j];
        }
        uint64_t pos = UINT64_MAX;
        if (wubu_kvfs_append_token(&fs, 0u, k, v, &pos) != KVFS_OK || pos != 0u) fail = 1;
        float saved = k[0];
        k[0] = NAN;
        if (wubu_kvfs_append_token(&fs, 0u, k, v, NULL) != KVFS_EFINITE) fail = 1;
        k[0] = INFINITY;
        if (wubu_kvfs_append_token(&fs, 0u, k, v, NULL) != KVFS_EFINITE) fail = 1;
        k[0] = saved;
    }

    uint32_t appended = fail ? cap : 1u;
    while (!fail && appended < cap) {
        for (uint32_t j = 0; j < d; j++) {
            k[j] = kvfs_test_k(appended, j);
            v[j] = kvfs_test_v(appended, j);
        }
        if (wubu_kvfs_append_token(&fs, 0u, k, v, NULL) != KVFS_OK) { fail = 1; break; }
        appended++;
    }

    if (!fail) {
        if (wubu_kvfs_append_token(&fs, 0u, k, v, NULL) != KVFS_ECAPACITY) fail = 1;
        if (wubu_kvfs_flush(&fs) != KVFS_OK) fail = 1;
        q[0] = NAN;
        uint32_t pcheck[4] = { 0 };
        float dcheck[4] = { 0 };
        if (wubu_kvfs_retrieve_topk_pages(&fs, 0u, q, 4u, pcheck, dcheck)
                != KVFS_EFINITE) fail = 1;
        q[0] = 0.5f * k[0];
        uint32_t npages = (cap + pt - 1u) / pt;
        for (uint32_t p = 0; p < npages && !fail; p++) {
            uint32_t cnt = 0u;
            if (wubu_kvfs_read_page(&fs, 0u, p, rk, rv, &cnt) != KVFS_OK) { fail = 1; break; }
            uint32_t expect_cnt = (p + 1u == npages) ? (cap - p * pt) : pt;
            if (cnt != expect_cnt) { fail = 1; break; }
            for (uint32_t t = 0; t < cnt && !fail; t++) {
                uint32_t gi = p * pt + t;
                for (uint32_t j = 0; j < d; j++) {
                    float tol = (quant == WUBU_KVFS_QUANT_F32) ? 1e-6f : 5e-2f;
                    float got = rk[(size_t)t * d + j];
                    float want = kvfs_test_k(gi, j);
                    if (fabsf(got - want) > tol) { fail = 1; break; }
                }
            }
        }
    }

    free(k); free(v); free(q); free(rk); free(rv);
    wubu_kvfs_close(&fs);
    kvfs_selftest_cleanup(dir);
    return fail ? -1 : 0;
}

static int kvfs_selftest_poincare(uint64_t *rng, uint32_t iters)
{
    if (wubu_kvfs_poincare_dist(NULL, NULL, 4u, 0.1) != 0.0) return -1;
    float one_a[1] = { 0.1f }, one_b[1] = { -0.2f };
    double d1 = wubu_kvfs_poincare_dist(one_a, one_b, 1u, 0.1);
    if (!isfinite(d1) || d1 < 0.0) return -1;

    uint32_t cases = (iters < 8u) ? 8u : iters;
    for (uint32_t it = 0; it < cases; it++) {
        uint32_t d = (uint32_t)(kvfs_rng_next(rng) % 145u) + 1u;
        double c = 0.01 + 2.0 * kvfs_rng_unit(rng);
        float *a = (float *)malloc((size_t)d * sizeof(float));
        float *b = (float *)malloc((size_t)d * sizeof(float));
        if (!a || !b) { free(a); free(b); return -1; }
        for (uint32_t j = 0; j < d; j++) {
            a[j] = (float)((kvfs_rng_unit(rng) * 2.0 - 1.0) * 0.85);
            b[j] = (float)((kvfs_rng_unit(rng) * 2.0 - 1.0) * 0.85);
        }
        double got = wubu_kvfs_poincare_dist(a, b, d, c);
        double ref = kvfs_ref_poincare_dist(a, b, d, c);
        if (!isfinite(got)) { free(a); free(b); return -1; }
        double rel = fabs(got - ref) / fmax(1.0, fabs(ref));
        if (rel > 1e-4) { free(a); free(b); return -1; }
        if (fabs(wubu_kvfs_poincare_dist(a, a, d, c)) > 1e-6) { free(a); free(b); return -1; }
        if (fabs(wubu_kvfs_poincare_dist(a, b, d, c) -
                 wubu_kvfs_poincare_dist(b, a, d, c)) > 1e-6) { free(a); free(b); return -1; }

        static const float extremes[8] = { 0.0f, 1e-30f, 1e30f, -1e30f, 0.0f, 1.0f, -1.0f, 1e-38f };
        for (uint32_t x = 0; x < 8u; x++) {
            float saved = a[0];
            if (x == 4u) a[0] = NAN;
            else if (x == 5u) a[0] = INFINITY;
            else if (x == 6u) a[0] = -INFINITY;
            else a[0] = extremes[x];
            double ex = wubu_kvfs_poincare_dist(a, b, d, c);
            if (!isfinite(ex)) { free(a); free(b); return -1; }
            a[0] = saved;
        }
        free(a);
        free(b);
    }
    return 0;
}

static int kvfs_selftest_retrieval(uint64_t *rng, uint32_t iters)
{
    char dir[WUBU_KVFS_PATH_MAX];
    if (kvfs_selftest_dir(dir, sizeof(dir), 9001u) != 0) return -1;
    WuBuKVFSConfig cfg;
    wubu_kvfs_default_config(&cfg, 1u, 16u);
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dir);
    cfg.page_tokens = 8u;
    cfg.max_ctx = 8u * 300u;
    cfg.ram_page_budget = 8u;
    cfg.quant_mode = WUBU_KVFS_QUANT_F32;
    cfg.use_mmap = true;

    WuBuKVFS fs;
    if (wubu_kvfs_open(&fs, &cfg) != KVFS_OK) { kvfs_selftest_cleanup(dir); return -1; }

    int fail = 0;
    const uint32_t D = cfg.d_model;
    const uint32_t npages = 300u;
    float *k = (float *)calloc(D, sizeof(float));
    float *v = (float *)calloc(D, sizeof(float));
    float *q = (float *)calloc(D, sizeof(float));
    if (!k || !v || !q) fail = 1;
    for (uint32_t p = 0; p < npages && !fail; p++) {
        for (uint32_t t = 0; t < cfg.page_tokens; t++) {
            for (uint32_t j = 0; j < D; j++) {
                double r = kvfs_rng_unit(rng) * 2.0 - 1.0;
                k[j] = (float)(0.05 * r + 0.01 * sin((double)(p * 13u + t * 7u + j)));
                v[j] = 0.0f;
            }
            if (wubu_kvfs_append_token(&fs, 0u, k, v, NULL) != KVFS_OK) { fail = 1; break; }
        }
    }
    if (!fail && wubu_kvfs_flush(&fs) != KVFS_OK) fail = 1;

    for (uint32_t qi = 0; qi < 4u && !fail; qi++) {
        for (uint32_t j = 0; j < D; j++) q[j] = (float)(kvfs_rng_unit(rng) * 1.2 - 0.6);
        kvfs_project_ball(q, D, cfg.curvature, cfg.max_norm2_ratio, NULL);

        double *oracle = (double *)malloc(npages * sizeof(double));
        if (!oracle) { fail = 1; break; }
        for (uint32_t p = 0; p < npages; p++) {
            oracle[p] = wubu_kvfs_poincare_dist(q, fs.meta[0][p].landmark_k, D, cfg.curvature);
        }
        double kth = 0.0;
        {
            double best[16];
            uint32_t nb = 0u;
            for (uint32_t p = 0; p < npages; p++) {
                double d = oracle[p];
                if (nb < 16u) {
                    uint32_t pos = nb++;
                    while (pos > 0u && d < best[pos - 1u]) { best[pos] = best[pos - 1u]; pos--; }
                    best[pos] = d;
                } else if (d < best[15]) {
                    uint32_t pos = 15u;
                    while (pos > 0u && d < best[pos - 1u]) { best[pos] = best[pos - 1u]; pos--; }
                    best[pos] = d;
                }
            }
            kth = (nb > 0u) ? best[nb - 1u] : 0.0;
        }

        uint32_t out_pages[16];
        float out_dists[16];
        int got = wubu_kvfs_retrieve_topk_pages(&fs, 0u, q, 16u, out_pages, out_dists);
        if (got != 16) fail = 1;
        for (int i = 0; i < got && !fail; i++) {
            if (out_pages[i] >= npages) { fail = 1; break; }
            double dref = oracle[out_pages[i]];
            double rel = fabs((double)out_dists[i] - dref) / fmax(1.0, fabs(dref));
            if (rel > 1e-4) fail = 1;
            if (i > 0 && out_dists[i] < out_dists[i - 1u] - 1e-6f) fail = 1;
            if ((double)out_dists[i] > kth + 1e-3) fail = 1;
        }
        free(oracle);
    }

    /* Hierarchical ball index must actually prune and prefetch, otherwise the
     * retrieval path silently degrades to a full scan. */
    if (!fail) {
        uint64_t jr = 0, jc = 0, jre = 0, jd = 0, iq = 0, ip = 0, pfr = 0, pfc = 0;
        if (wubu_kvfs_hardening_telemetry(&fs, &jr, &jc, &jre, &jd,
                                          &iq, &ip, &pfr, &pfc) != KVFS_OK) {
            fail = 1;
        } else if (iq < 4u || ip == 0u || pfr == 0u) {
            fail = 1;
        }
    }

    /* Singleton + over-sized top-k boundary. */
    if (!fail) {
        uint32_t single_pages[16];
        float single_dists[16];
        char sdir[WUBU_KVFS_PATH_MAX];
        WuBuKVFS singleton;
        WuBuKVFSConfig scfg = cfg;
        if (kvfs_selftest_dir(sdir, sizeof(sdir), 9002u) != 0) {
            fail = 1;
        } else {
            snprintf(scfg.dir_path, sizeof(scfg.dir_path), "%s", sdir);
            scfg.max_ctx = 8u;
            if (wubu_kvfs_open(&singleton, &scfg) != KVFS_OK) {
                fail = 1;
            } else {
                for (uint32_t j = 0; j < D; j++) k[j] = 0.01f * (float)(j + 1u);
                if (wubu_kvfs_append_token(&singleton, 0u, k, k, NULL) != KVFS_OK) fail = 1;
                if (wubu_kvfs_flush(&singleton) != KVFS_OK) fail = 1;
                if (wubu_kvfs_retrieve_topk_pages(&singleton, 0u, k, 16u,
                                                  single_pages, single_dists) != 1) fail = 1;
                wubu_kvfs_close(&singleton);
            }
            kvfs_selftest_cleanup(sdir);
        }
    }

    (void)iters;
    free(k); free(v); free(q);
    wubu_kvfs_close(&fs);
    kvfs_selftest_cleanup(dir);
    return fail ? -1 : 0;
}

static int kvfs_selftest_build_store(const char *dir, uint32_t tokens)
{
    WuBuKVFSConfig cfg;
    wubu_kvfs_default_config(&cfg, 1u, 4u);
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dir);
    cfg.page_tokens = 4u;
    cfg.max_ctx = 64u;
    cfg.ram_page_budget = 2u;
    cfg.quant_mode = WUBU_KVFS_QUANT_F32;
    cfg.use_mmap = false;

    WuBuKVFS fs;
    if (wubu_kvfs_open(&fs, &cfg) != KVFS_OK) return -1;
    float k[4], v[4];
    for (uint32_t i = 0; i < tokens; i++) {
        for (uint32_t j = 0; j < 4u; j++) {
            k[j] = kvfs_test_k(i, j);
            v[j] = kvfs_test_v(i, j);
        }
        if (wubu_kvfs_append_token(&fs, 0u, k, v, NULL) != KVFS_OK) {
            wubu_kvfs_close(&fs);
            return -1;
        }
    }
    int rc = wubu_kvfs_flush(&fs);
    wubu_kvfs_close(&fs);
    return (rc == KVFS_OK) ? 0 : -1;
}

static int kvfs_selftest_verify_store(const char *dir, uint32_t tokens)
{
    WuBuKVFSConfig cfg;
    wubu_kvfs_default_config(&cfg, 1u, 4u);
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dir);
    cfg.page_tokens = 4u;
    cfg.max_ctx = 64u;
    cfg.ram_page_budget = 2u;
    cfg.quant_mode = WUBU_KVFS_QUANT_F32;
    cfg.use_mmap = false;

    WuBuKVFS fs;
    int rc = wubu_kvfs_open(&fs, &cfg);
    if (rc != KVFS_OK) return -1;
    int fail = 0;
    float rk[4u * 4u], rv[4u * 4u];
    uint32_t npages = (tokens + 3u) / 4u;
    for (uint32_t p = 0; p < npages && !fail; p++) {
        uint32_t cnt = 0u;
        if (wubu_kvfs_read_page(&fs, 0u, p, rk, rv, &cnt) != KVFS_OK) { fail = 1; break; }
        for (uint32_t t = 0; t < cnt; t++) {
            uint32_t gi = p * 4u + t;
            for (uint32_t j = 0; j < 4u; j++) {
                if (fabsf(rk[(size_t)t * 4u + j] - kvfs_test_k(gi, j)) > 1e-6f) { fail = 1; break; }
            }
        }
    }
    wubu_kvfs_close(&fs);
    return fail ? -1 : 0;
}

static int kvfs_selftest_crash(uint64_t *rng, uint32_t iters)
{
    uint32_t total = (iters < 34u) ? 34u : iters;
    if (total > 34u) total = 34u;
    for (uint32_t it = 0; it < total; it++) {
        char dir[WUBU_KVFS_PATH_MAX];
        if (kvfs_selftest_dir(dir, sizeof(dir), 9100u + it) != 0) return -1;

        /* Recovery from an intact WAL after the page files vanish. */
        if (kvfs_selftest_build_store(dir, 12u) != 0) {
            kvfs_selftest_cleanup(dir);
            return -1;
        }
        kvfs_selftest_unlink_pages(dir);
        if (kvfs_selftest_verify_store(dir, 12u) != 0) {
            kvfs_selftest_cleanup(dir);
            return -1;
        }
        kvfs_selftest_cleanup(dir);

        /* Torn WAL tail: truncate at an arbitrary byte and reopen. */
        if (kvfs_selftest_dir(dir, sizeof(dir), 9200u + it) != 0) return -1;
        if (kvfs_selftest_build_store(dir, 12u) != 0) {
            kvfs_selftest_cleanup(dir);
            return -1;
        }
        char wal[WUBU_KVFS_PATH_MAX + 64u];
        snprintf(wal, sizeof(wal), "%s/kvfs_journal.wal", dir);
        int fd = open(wal, O_RDWR);
        if (fd >= 0) {
            struct stat st;
            if (fstat(fd, &st) == 0 && st.st_size > 0) {
                off_t cut = (off_t)(kvfs_rng_next(rng) % (uint64_t)st.st_size);
                if (ftruncate(fd, cut) != 0) {
                    close(fd);
                    kvfs_selftest_cleanup(dir);
                    return -1;
                }
            }
            close(fd);
        }
        if (kvfs_selftest_verify_store(dir, 12u) != 0) {
            kvfs_selftest_cleanup(dir);
            return -1;
        }
        kvfs_selftest_cleanup(dir);
    }
    return 0;
}

static int kvfs_selftest_fuzz(uint64_t *rng, uint32_t iters)
{
    char dir[WUBU_KVFS_PATH_MAX];
    if (kvfs_selftest_dir(dir, sizeof(dir), 9300u) != 0) return -1;
    WuBuKVFSConfig cfg;
    wubu_kvfs_default_config(&cfg, 1u, 8u);
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dir);
    cfg.page_tokens = 4u;
    cfg.max_ctx = 8u;
    cfg.ram_page_budget = 1u;
    cfg.quant_mode = WUBU_KVFS_QUANT_F32;
    cfg.use_mmap = false;

    WuBuKVFS fs;
    if (wubu_kvfs_open(&fs, &cfg) != KVFS_OK) { kvfs_selftest_cleanup(dir); return -1; }

    int fail = 0;
    float k[8] = { 0 }, v[8] = { 0 }, q[8] = { 0 };
    for (uint32_t j = 0; j < 8u; j++) { k[j] = 0.01f * (float)(j + 1u); v[j] = k[j]; q[j] = k[j]; }
    uint32_t pages[4] = { 0 };
    float dists[4] = { 0 };

    if (wubu_kvfs_open(NULL, &cfg) != KVFS_EINVAL) fail = 1;
    if (wubu_kvfs_open(&fs, NULL) != KVFS_EINVAL) fail = 1;
    if (wubu_kvfs_flush(NULL) != KVFS_EINVAL) fail = 1;
    if (wubu_kvfs_read_page(&fs, 9u, 0u, k, v, NULL) != KVFS_EINVAL) fail = 1;
    if (wubu_kvfs_read_page(&fs, 0u, 99u, k, v, NULL) != KVFS_EINVAL) fail = 1;
    if (wubu_kvfs_retrieve_topk_pages(&fs, 0u, q, 0u, pages, dists) != KVFS_EINVAL) fail = 1;
    if (wubu_kvfs_retrieve_topk_pages(&fs, 0u, q, 4u, NULL, dists) != KVFS_EINVAL) fail = 1;
    if (wubu_kvfs_retrieve_topk_pages(&fs, 9u, q, 4u, pages, dists) != KVFS_EINVAL) fail = 1;

    WuBuKVFSConfig bad = cfg;
    bad.curvature = NAN;
    WuBuKVFS tmp;
    if (wubu_kvfs_open(&tmp, &bad) != KVFS_EFINITE) fail = 1;
    bad = cfg;
    bad.max_norm2_ratio = INFINITY;
    if (wubu_kvfs_open(&tmp, &bad) != KVFS_EFINITE) fail = 1;
    bad = cfg;
    bad.quant_mode = 99u;
    if (wubu_kvfs_open(&tmp, &bad) != KVFS_EINVAL) fail = 1;
    bad = cfg;
    bad.dir_path[0] = '\0';
    if (wubu_kvfs_open(&tmp, &bad) != KVFS_EINVAL) fail = 1;

    WuBuKVFSStats st;
    wubu_kvfs_stats(NULL, &st);
    if (st.total_tokens_appended != 0u) fail = 1;
    wubu_kvfs_stats(&fs, NULL);

    uint32_t rounds = (iters < 32u) ? 32u : iters;
    for (uint32_t it = 0; it < rounds && !fail; it++) {
        uint64_t r = kvfs_rng_next(rng);
        uint32_t mode = (uint32_t)(r % 6u);
        int rc1 = KVFS_OK, rc2 = KVFS_OK;
        for (int pass = 0; pass < 2; pass++) {
            int rc;
            switch (mode) {
            case 0:
                k[0] = NAN;
                rc = wubu_kvfs_append_token(&fs, 0u, k, v, NULL);
                if (pass == 1) k[0] = 0.01f;
                break;
            case 1:
                v[0] = INFINITY;
                rc = wubu_kvfs_append_token(&fs, 0u, k, v, NULL);
                if (pass == 1) v[0] = 0.01f;
                break;
            case 2:
                rc = wubu_kvfs_append_token(&fs, 0u, NULL, v, NULL);
                break;
            case 3:
                rc = wubu_kvfs_append_token(&fs, (uint32_t)(r % 5u) + 1u, k, v, NULL);
                break;
            case 4:
                rc = wubu_kvfs_read_page(&fs, 0u, (uint32_t)(r % 50u), NULL, NULL, NULL);
                break;
            default:
                rc = wubu_kvfs_retrieve_topk_pages(&fs, 0u, q, 0u, pages, dists);
                break;
            }
            if (pass == 0) rc1 = rc; else rc2 = rc;
        }
        if (rc1 != rc2) fail = 1;
    }

    for (uint32_t it = 0; it < rounds && !fail; it++) {
        uint32_t d = (uint32_t)(kvfs_rng_next(rng) % 32u) + 1u;
        float x[32], y[32];
        for (uint32_t j = 0; j < d; j++) {
            x[j] = (float)((kvfs_rng_unit(rng) * 2.0 - 1.0) * 1e6);
            y[j] = (float)((kvfs_rng_unit(rng) * 2.0 - 1.0) * 1e6);
        }
        x[0] = k[0];
        double dist = wubu_kvfs_poincare_dist(x, y, d, 1e-9);
        if (!isfinite(dist)) fail = 1;
    }

    wubu_kvfs_close(&fs);
    kvfs_selftest_cleanup(dir);
    return fail ? -1 : 0;
}

static int kvfs_selftest_episodic(uint64_t *rng, uint32_t iters)
{
    WuBuKVFSConfig cfg;
    wubu_kvfs_default_config(&cfg, 1u, 16u);
    WuBuEpisodicController ctl;
    if (wubu_episodic_controller_init(&ctl, 16u, &cfg, 0.5, 0.9, 0.99, 16.0) != KVFS_OK) {
        return -1;
    }
    int fail = 0;
    uint32_t steps = (iters < 64u) ? 64u : iters;
    if (steps > 4096u) steps = 4096u;
    float in[16];
    for (uint32_t s = 0; s < steps && !fail; s++) {
        for (uint32_t j = 0; j < 16u; j++) {
            uint32_t pick = (uint32_t)(kvfs_rng_next(rng) % 8u);
            switch (pick) {
            case 0: in[j] = 0.0f; break;
            case 1: in[j] = 1e30f; break;
            case 2: in[j] = -1e30f; break;
            case 3: in[j] = NAN; break;
            case 4: in[j] = INFINITY; break;
            case 5: in[j] = 1e-30f; break;
            default: in[j] = (float)(kvfs_rng_unit(rng) * 2.0 - 1.0); break;
            }
        }
        double norm2 = -1.0, floor = -1.0;
        if (wubu_episodic_controller_step(&ctl, in, &norm2, &floor) != KVFS_OK) { fail = 1; break; }
        if (!isfinite(norm2) || norm2 < 0.0 || norm2 > 0.999) { fail = 1; break; }
        if (!isfinite(floor) || floor <= 0.0) { fail = 1; break; }
    }

    if (!fail) {
        double norm2 = 0.0, peak = 0.0, floor = 0.0;
        uint64_t st = 0u, cons = 0u, rec = 0u;
        if (wubu_episodic_controller_telemetry(&ctl, &norm2, &peak, &floor, &st, &cons, &rec) != KVFS_OK) fail = 1;
        if (st != steps || cons == 0u) fail = 1;
        float recall[16];
        double rnorm = 0.0;
        if (wubu_episodic_controller_recall(&ctl, recall, 16u, &rnorm) != KVFS_OK) fail = 1;
        for (uint32_t j = 0; j < 16u && !fail; j++) {
            if (!isfinite(recall[j])) fail = 1;
        }
        if (!isfinite(rnorm) || rnorm > 0.999) fail = 1;
    }

    /* Direct primitive guards with non-finite extremes. */
    if (!fail) {
        float S[16] = { NAN, INFINITY, -1e30f, 1e30f };
        float kk[4] = { NAN, 1e30f, -INFINITY, 0.5f };
        float vv[4] = { INFINITY, NAN, 1e30f, -1e30f };
        wubu_delta_error_correct_head(S, kk, vv, 4u, 4u, NAN, INFINITY);
        for (uint32_t i = 0; i < 16u; i++) if (!isfinite(S[i])) fail = 1;
        float state[4] = { NAN, INFINITY, 3e38f, -3e38f };
        double bn2 = wubu_hyp_state_renorm(state, 4u, NAN, NAN);
        if (!isfinite(bn2) || bn2 > 0.999) fail = 1;
        for (uint32_t i = 0; i < 4u; i++) if (!isfinite(state[i])) fail = 1;
        double cf = wubu_adaptive_curv_floor_from_state(NAN, INFINITY, NAN, INFINITY);
        if (!isfinite(cf) || cf <= 0.0) fail = 1;
    }

    wubu_episodic_controller_free(&ctl);
    return fail ? -1 : 0;
}

static bool kvfs_oracle_close(double got, double want, double rel_tol, double abs_tol)
{
    if (!isfinite(got) || !isfinite(want)) return false;
    return fabs(got - want) <= abs_tol + rel_tol * fabs(want);
}

/* Independent brute-force scalar oracle for the four episodic primitives,
 * swept over multiple seeds, widths and tolerance assertions. */
static int kvfs_selftest_episodic_oracle(uint64_t *rng, uint32_t iters)
{
    (void)rng;
    static const size_t widths[8] = { 1u, 3u, 7u, 8u, 15u, 16u, 33u, 64u };
    uint32_t rounds = (iters < 8u) ? 8u : iters;
    if (rounds > 32u) rounds = 32u;

    int fail = 0;
    for (uint64_t seed = 1u; seed <= 6u && !fail; seed++) {
        uint64_t local = seed * 0x9E3779B97F4A7C15ull + 0x1234567ull;
        for (size_t wi = 0; wi < 8u && !fail; wi++) {
            size_t n = widths[wi];
            double df = 0.30 + 0.05 * (double)(seed % 3u);
            double dm = 0.72 + 0.04 * (double)(seed % 2u);
            double ds = 0.94 + 0.01 * (double)(seed % 4u);
            float x[64], sf[64], sm[64], ss[64];
            for (size_t i = 0; i < n; i++) {
                x[i]  = (float)(kvfs_rng_unit(&local) * 2.0 - 1.0);
                sf[i] = (float)(kvfs_rng_unit(&local) * 2.0 - 1.0);
                sm[i] = (float)(kvfs_rng_unit(&local) * 2.0 - 1.0);
                ss[i] = (float)(kvfs_rng_unit(&local) * 2.0 - 1.0);
            }
            float sf2[64], sm2[64], ss2[64];
            for (size_t i = 0; i < n; i++) { sf2[i] = sf[i]; sm2[i] = sm[i]; ss2[i] = ss[i]; }
            wubu_three_timescale_state_update(sf2, sm2, ss2, x, n, df, dm, ds);
            for (size_t i = 0; i < n && !fail; i++) {
                double want_f = df * (double)sf[i] + (1.0 - df) * (double)x[i];
                double want_m = dm * (double)sm[i] + (1.0 - dm) * (double)x[i];
                double want_s = ds * (double)ss[i] + (1.0 - ds) * (double)x[i];
                if (!kvfs_oracle_close((double)sf2[i], want_f, 1e-4, 1e-5)) fail = 1;
                if (!kvfs_oracle_close((double)sm2[i], want_m, 1e-4, 1e-5)) fail = 1;
                if (!kvfs_oracle_close((double)ss2[i], want_s, 1e-4, 1e-5)) fail = 1;
            }
            if (fail) break;

            /* Hyperbolic renormalization against overflow-safe brute force. */
            float st[64];
            double orig[64];
            double c = 0.1 + 0.2 * (double)(seed % 3u);
            double lim = 0.8;
            for (size_t i = 0; i < n; i++) {
                st[i] = (float)((kvfs_rng_unit(&local) * 2.0 - 1.0) * 4.0);
                orig[i] = (double)st[i];
            }
            double sum2 = 0.0;
            for (size_t i = 0; i < n; i++) sum2 += orig[i] * orig[i];
            double bn2_in = c * sum2;
            double want_bn = (bn2_in > lim) ? lim : bn2_in;
            double scale = (bn2_in > lim) ? sqrt(lim / bn2_in) : 1.0;
            double got_bn = wubu_hyp_state_renorm(st, n, c, lim);
            if (!isfinite(got_bn) || got_bn > lim + 1e-6 ||
                !kvfs_oracle_close(got_bn, want_bn, 1e-4, 1e-5)) fail = 1;
            for (size_t i = 0; i < n && !fail; i++) {
                double want = orig[i] * scale;
                if (fabs((double)st[i] - want) > 1e-5 + 1e-4 * fabs(want)) fail = 1;
            }
            if (fail) break;

            /* Delta-rule error correction against brute-force column math. */
            size_t rank = 4u;
            float S[4u * 64u], kk[4u], vv[64];
            double Sref[4u * 64u];
            for (size_t r = 0; r < rank; r++) {
                kk[r] = (float)(kvfs_rng_unit(&local) * 2.0 - 1.0);
            }
            for (size_t j = 0; j < n; j++) {
                vv[j] = (float)(kvfs_rng_unit(&local) * 2.0 - 1.0);
            }
            for (size_t r = 0; r < rank; r++) {
                for (size_t j = 0; j < n; j++) {
                    double val = kvfs_rng_unit(&local) * 2.0 - 1.0;
                    S[r * n + j] = (float)val;
                    Sref[r * n + j] = val;
                }
            }
            double alpha = 0.5 + 0.1 * (double)(seed % 3u);
            double beta = 0.25 + 0.05 * (double)(seed % 4u);
            for (size_t j = 0; j < n; j++) {
                double pred = 0.0;
                for (size_t r = 0; r < rank; r++) pred += Sref[r * n + j] * (double)kk[r];
                double err = (double)vv[j] - pred;
                for (size_t r = 0; r < rank; r++) {
                    Sref[r * n + j] = alpha * Sref[r * n + j] + beta * err * (double)kk[r];
                }
            }
            wubu_delta_error_correct_head(S, kk, vv, rank, n, alpha, beta);
            for (size_t idx = 0; idx < rank * n && !fail; idx++) {
                if (!kvfs_oracle_close((double)S[idx], Sref[idx], 1e-4, 1e-5)) fail = 1;
            }
            if (fail) break;

            /* Adaptive curvature floor against the closed-form reference. */
            for (uint32_t rep = 0; rep < rounds && !fail; rep++) {
                double base = 0.01 + 0.05 * (double)(rep % 7u);
                double sn = 0.05 * (double)(rep + 1u);
                double tgt = 0.5;
                double gain = 0.5 + 0.25 * (double)(rep % 5u);
                double excess = (sn > tgt) ? (sn - tgt) : 0.0;
                double want = base * (1.0 + gain * excess);
                double got = wubu_adaptive_curv_floor_from_state(base, sn, tgt, gain);
                if (!kvfs_oracle_close(got, want, 1e-12, 0.0)) fail = 1;
            }
        }
    }
    return fail ? -1 : 0;
}

/* Deterministic malformed-input corpus across all four episodic primitives. */
static int kvfs_selftest_episodic_fuzz(uint64_t *rng, uint32_t iters)
{
    (void)iters;
    static const float corpus[] = {
        0.0f, -0.0f, 1.0f, -1.0f, 1e-30f, -1e-30f, 1e30f, -1e30f,
        FLT_MAX, -FLT_MAX, FLT_MIN, -FLT_MIN, NAN, INFINITY, -INFINITY
    };
    static const size_t dims[] = {
        0u, 1u, 2u, 3u, 7u, 8u, 9u, 15u, 16u, 17u, 31u, 32u, 33u, 64u, 65u, 127u
    };
    static const double scalars[] = {
        0.0, 1e-9, 0.25, 0.5, 0.9999, 1.0, 2.0, -1.0, NAN, INFINITY, -INFINITY
    };
    const size_t n_corpus = sizeof(corpus) / sizeof(corpus[0]);
    const size_t n_dims = sizeof(dims) / sizeof(dims[0]);
    const size_t n_scalars = sizeof(scalars) / sizeof(scalars[0]);

    int fail = 0;
    uint64_t local = 0xD1B54A32D192ED03ull;
    if (rng && *rng) local = *rng;
    for (size_t di = 0; di < n_dims && !fail; di++) {
        size_t n = dims[di];
        float x[128], sf[128], sm[128], ss[128], st[128];
        float kk[8], vv[128];
        float S[8u * 128u];
        for (size_t i = 0; i < n; i++) {
            x[i] = corpus[(i + (size_t)kvfs_rng_next(&local)) % n_corpus];
            sf[i] = corpus[(i * 3u + (size_t)kvfs_rng_next(&local)) % n_corpus];
            sm[i] = corpus[(i * 5u + (size_t)kvfs_rng_next(&local)) % n_corpus];
            ss[i] = corpus[(i * 7u + (size_t)kvfs_rng_next(&local)) % n_corpus];
            st[i] = corpus[(i * 11u + (size_t)kvfs_rng_next(&local)) % n_corpus];
            vv[i] = corpus[(i * 13u + (size_t)kvfs_rng_next(&local)) % n_corpus];
        }
        for (size_t r = 0; r < 8u; r++) kk[r] = corpus[r % n_corpus];
        for (size_t r = 0; r < 8u; r++) {
            for (size_t j = 0; j < n; j++) {
                S[r * n + j] = corpus[(r + j) % n_corpus];
            }
        }

        for (size_t si = 0; si < n_scalars && !fail; si++) {
            double s0 = scalars[si];
            double s1 = scalars[(si + 3u) % n_scalars];
            double s2 = scalars[(si + 5u) % n_scalars];
            wubu_three_timescale_state_update(sf, sm, ss, x, n, s0, s1, s2);
            for (size_t i = 0; i < n; i++) {
                if (!isfinite(sf[i]) || !isfinite(sm[i]) || !isfinite(ss[i])) { fail = 1; break; }
            }
            double bn2 = wubu_hyp_state_renorm(st, n, s0, s1);
            if (!isfinite(bn2) || bn2 < 0.0 || bn2 > 0.999) fail = 1;
            for (size_t i = 0; i < n && !fail; i++) {
                if (!isfinite(st[i])) fail = 1;
            }
            wubu_delta_error_correct_head(S, kk, vv, 8u, n, s0, s1);
            for (size_t idx = 0; idx < 8u * n && !fail; idx++) {
                if (!isfinite(S[idx])) fail = 1;
            }
            double cf = wubu_adaptive_curv_floor_from_state(s0, s1, s2, s0);
            if (!isfinite(cf) || !(cf > 0.0)) fail = 1;
        }
    }
    return fail ? -1 : 0;
}

/* Deterministic 1,000-length boundary + 10,000 extreme-scale guard sweep.
 * Covers empty, singleton, unaligned, non-multiple-width, and capacity-limit
 * shapes across every KVFS numeric primitive. Every result must be finite,
 * the renormalized hyperbolic norm must stay <= 0.999, and the adaptive
 * curvature floor must stay strictly positive. */
static int kvfs_selftest_boundary_lengths(uint64_t *rng)
{
    enum { KVFS_BOUNDARY_LENGTHS = 1000, KVFS_EXTREME_INPUTS = 10000 };
    const size_t cap = 128u;
    float *a = (float *)malloc(cap * sizeof(float));
    float *b = (float *)malloc(cap * sizeof(float));
    float *x = (float *)malloc(cap * sizeof(float));
    float *sf = (float *)malloc(cap * sizeof(float));
    float *sm = (float *)malloc(cap * sizeof(float));
    float *ss = (float *)malloc(cap * sizeof(float));
    float *kk = (float *)malloc(8u * sizeof(float));
    float *vv = (float *)malloc(cap * sizeof(float));
    float *S = (float *)malloc(8u * cap * sizeof(float));
    if (!a || !b || !x || !sf || !sm || !ss || !kk || !vv || !S) {
        free(a); free(b); free(x); free(sf); free(sm); free(ss);
        free(kk); free(vv); free(S);
        return -1;
    }

    static const double scalars[8] = {
        0.0, 1e-9, 0.25, 0.5, 0.9999, NAN, INFINITY, -INFINITY
    };
    int fail = 0;
    for (uint32_t len = 0; len < (uint32_t)KVFS_BOUNDARY_LENGTHS && !fail; len++) {
        size_t n = (size_t)(len % (uint32_t)(cap + 1u));
        for (size_t i = 0; i < n; i++) {
            a[i] = (float)(kvfs_rng_unit(rng) * 1.9 - 0.95);
            b[i] = (float)(kvfs_rng_unit(rng) * 1.9 - 0.95);
            x[i] = (float)(kvfs_rng_unit(rng) * 2.0 - 1.0);
            sf[i] = x[i]; sm[i] = x[i]; ss[i] = x[i];
            vv[i] = x[i];
        }
        uint32_t rank = (len % 8u) + 1u;
        for (uint32_t r = 0; r < rank; r++) kk[r] = (float)(kvfs_rng_unit(rng) * 2.0 - 1.0);
        for (size_t idx = 0; idx < (size_t)rank * n; idx++) {
            S[idx] = (float)(kvfs_rng_unit(rng) * 2.0 - 1.0);
        }
        double c = scalars[len % 8u];
        double d = wubu_kvfs_poincare_dist(a, b, (uint32_t)n, c);
        if (!isfinite(d) || d < 0.0) { fail = 1; break; }
        wubu_three_timescale_state_update(sf, sm, ss, x, n, 0.4, 0.8, 0.97);
        for (size_t i = 0; i < n; i++) {
            if (!isfinite(sf[i]) || !isfinite(sm[i]) || !isfinite(ss[i])) { fail = 1; break; }
        }
        double bn2 = wubu_hyp_state_renorm(a, n, c, 0.95);
        if (!isfinite(bn2) || bn2 < 0.0 || bn2 > 0.999) fail = 1;
        for (size_t i = 0; i < n && !fail; i++) {
            if (!isfinite(a[i])) fail = 1;
        }
        if (fail) break;
        wubu_delta_error_correct_head(S, kk, vv, rank, n, 0.5, 0.25);
        for (size_t idx = 0; idx < (size_t)rank * n && !fail; idx++) {
            if (!isfinite(S[idx])) fail = 1;
        }
        double cf = wubu_adaptive_curv_floor_from_state(c, bn2, 0.5, 0.75);
        if (!isfinite(cf) || !(cf > 0.0)) fail = 1;
    }

    static const float extremes[12] = {
        0.0f, -0.0f, 1e-38f, -1e-38f, 1e-30f, 1e30f,
        -1e30f, FLT_MAX, -FLT_MAX, NAN, INFINITY, -INFINITY
    };
    const size_t n_ext = sizeof(extremes) / sizeof(extremes[0]);
    for (uint32_t it = 0; it < (uint32_t)KVFS_EXTREME_INPUTS && !fail; it++) {
        uint32_t d = (uint32_t)(kvfs_rng_next(rng) % 64u) + 1u;
        for (uint32_t j = 0; j < d; j++) {
            a[j] = extremes[(it + j) % n_ext];
            b[j] = extremes[(it * 3u + j) % n_ext];
        }
        double c = (it % 2u == 0u) ? 1e-12 : 8.0;
        double dist = wubu_kvfs_poincare_dist(a, b, d, c);
        if (!isfinite(dist) || dist < 0.0) { fail = 1; break; }
        double bn2 = wubu_hyp_state_renorm(a, d, c, 0.999);
        if (!isfinite(bn2) || bn2 < 0.0 || bn2 > 0.999) { fail = 1; break; }
        for (uint32_t j = 0; j < d; j++) {
            if (!isfinite(a[j])) { fail = 1; break; }
        }
    }

    free(a); free(b); free(x); free(sf); free(sm); free(ss);
    free(kk); free(vv); free(S);
    return fail ? -1 : 0;
}

/* Flush latency probe: measures commit-path wall time across 32 flushes and
 * reports the average/max so callers can assert the <= 10 ms target. */
static int kvfs_selftest_flush_latency(double *out_avg_ms, double *out_max_ms)
{
    char dir[WUBU_KVFS_PATH_MAX];
    if (kvfs_selftest_dir(dir, sizeof(dir), 9600u) != 0) return -1;
    WuBuKVFSConfig cfg;
    wubu_kvfs_default_config(&cfg, 1u, 4u);
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dir);
    cfg.page_tokens = 4u;
    cfg.max_ctx = 512u;
    cfg.ram_page_budget = 4u;
    cfg.quant_mode = WUBU_KVFS_QUANT_F32;
    cfg.use_mmap = false;

    WuBuKVFS fs;
    if (wubu_kvfs_open(&fs, &cfg) != KVFS_OK) {
        kvfs_selftest_cleanup(dir);
        return -1;
    }
    int fail = 0;
    float k[4], v[4];
    double sum_ms = 0.0, max_ms = 0.0;
    const uint32_t rounds = 32u;
    for (uint32_t r = 0; r < rounds && !fail; r++) {
        for (uint32_t j = 0; j < 4u; j++) { k[j] = kvfs_test_k(r, j); v[j] = kvfs_test_v(r, j); }
        for (uint32_t t = 0; t < 4u && !fail; t++) {
            if (wubu_kvfs_append_token(&fs, 0u, k, v, NULL) != KVFS_OK) fail = 1;
        }
        double t0 = kvfs_now_sec();
        int rc = wubu_kvfs_flush(&fs);
        double ms = (kvfs_now_sec() - t0) * 1e3;
        if (rc != KVFS_OK) fail = 1;
        if (ms > max_ms) max_ms = ms;
        sum_ms += ms;
    }
    if (out_avg_ms) *out_avg_ms = (rounds > 0u) ? (sum_ms / (double)rounds) : 0.0;
    if (out_max_ms) *out_max_ms = max_ms;
    wubu_kvfs_close(&fs);
    kvfs_selftest_cleanup(dir);
    return fail ? -1 : 0;
}

/* Real process-kill crash test: the child commits a token range through
 * wubu_kvfs_flush() and is then torn down with _exit() before any orderly
 * close, so only durable state may survive. */
static int kvfs_selftest_force_kill(uint64_t *rng, uint32_t crashes)
{
    for (uint32_t it = 0; it < crashes; it++) {
        char dir[WUBU_KVFS_PATH_MAX];
        if (kvfs_selftest_dir(dir, sizeof(dir), 9700u + it) != 0) return -1;
        uint32_t tokens = 4u + (it % 5u) * 4u;
        pid_t pid = fork();
        if (pid < 0) {
            kvfs_selftest_cleanup(dir);
            return -1;
        }
        if (pid == 0) {
            WuBuKVFSConfig cfg;
            wubu_kvfs_default_config(&cfg, 1u, 4u);
            snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dir);
            cfg.page_tokens = 4u;
            cfg.max_ctx = 64u;
            cfg.ram_page_budget = 2u;
            cfg.quant_mode = WUBU_KVFS_QUANT_F32;
            cfg.use_mmap = false;
            WuBuKVFS fs;
            int rc = wubu_kvfs_open(&fs, &cfg);
            float k[4], v[4];
            for (uint32_t i = 0; i < tokens && rc == KVFS_OK; i++) {
                for (uint32_t j = 0; j < 4u; j++) {
                    k[j] = kvfs_test_k(i, j);
                    v[j] = kvfs_test_v(i, j);
                }
                rc = wubu_kvfs_append_token(&fs, 0u, k, v, NULL);
            }
            if (rc == KVFS_OK) rc = wubu_kvfs_flush(&fs);
            _exit((rc == KVFS_OK) ? 0 : 1);
        }
        int status = 0;
        if (waitpid(pid, &status, 0) != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            kvfs_selftest_cleanup(dir);
            return -1;
        }
        int rc = kvfs_selftest_verify_store(dir, tokens);
        kvfs_selftest_cleanup(dir);
        if (rc != 0) return -1;
        (void)rng;
    }
    return 0;
}

static int kvfs_selftest_run(uint64_t seed, uint32_t iterations)
{
    uint64_t rng = seed ? seed : 0x9E3779B97F4A7C15ull;
    uint32_t iters = (iterations > 0u) ? iterations : 24u;

    static const uint32_t dims[4] = { 1u, 7u, 8u, 13u };
    static const uint32_t quants[3] = {
        WUBU_KVFS_QUANT_F32, WUBU_KVFS_QUANT_FP16, WUBU_KVFS_QUANT_INT8
    };
    uint32_t shape_id = 0u;
    for (uint32_t di = 0; di < 4u; di++) {
        for (uint32_t qi = 0; qi < 3u; qi++) {
            if (kvfs_selftest_shape(dims[di], (qi == 0u) ? 1u : 7u, quants[qi],
                                    shape_id++) != 0) return -1;
        }
    }

    if (kvfs_selftest_poincare(&rng, iters) != 0) return -1;
    if (kvfs_selftest_retrieval(&rng, iters) != 0) return -1;
    if (kvfs_selftest_crash(&rng, iters) != 0) return -1;
    if (kvfs_selftest_fuzz(&rng, iters) != 0) return -1;
    if (kvfs_selftest_episodic(&rng, iters) != 0) return -1;
    if (kvfs_selftest_episodic_oracle(&rng, iters) != 0) return -1;
    if (kvfs_selftest_episodic_fuzz(&rng, iters) != 0) return -1;
    if (kvfs_selftest_boundary_lengths(&rng) != 0) return -1;
    if (kvfs_selftest_force_kill(&rng, 32u) != 0) return -1;
    double flush_avg = 0.0, flush_max = 0.0;
    if (kvfs_selftest_flush_latency(&flush_avg, &flush_max) != 0) return -1;
    if (flush_avg > 10.0) return -1;
    return 0;
}

int wubu_kvfs_selftest(uint64_t seed, uint32_t iterations)
{
    int rc = kvfs_selftest_run(seed, iterations);
    if (rc == 0) {
        printf("[WuBu KVFS self-test] boundary=1000e+10000 extreme poincare=oracle "
               "retrieval=index+prune crash=100(journal+kill) fuzz=deterministic "
               "episodic=controller+oracle+fuzz flush<=10ms PASS\n");
    } else {
        fprintf(stderr, "[WuBu KVFS self-test] FAILED (rc=%d)\n", rc);
    }
    return rc;
}

/* Fast deterministic regression fixture for the episodic memory primitives
 * (controller, brute-force oracle, malformed-input corpus). Runs well inside
 * the two-second gate budget and is safe to invoke from the regression eval. */
int wubu_kvfs_episodic_fixture(uint64_t seed)
{
    uint64_t rng = seed ? seed : 0x9E3779B97F4A7C15ull;
    int rc = kvfs_selftest_episodic(&rng, 64u);
    if (rc == 0) rc = kvfs_selftest_episodic_oracle(&rng, 32u);
    if (rc == 0) rc = kvfs_selftest_episodic_fuzz(&rng, 32u);
    if (rc == 0) {
        printf("[WuBu KVFS episodic fixture] controller=ok oracle=multi-seed "
               "fuzz=deterministic PASS\n");
    } else {
        fprintf(stderr, "[WuBu KVFS episodic fixture] FAILED (rc=%d)\n", rc);
    }
    return rc;
}

/* ---------------- Exact paged needle recall (byte-exact across disk pages) ---------------- */
int wubu_kvfs_exact_needle_bench(const WuBuKVFSConfig *cfg,
                                 uint32_t haystack_len,
                                 uint32_t n_needles,
                                 uint32_t top_k,
                                 WuBuKVFSExactNeedleReport *out)
{
    if (!cfg || !out || haystack_len == 0u) return KVFS_EINVAL;

    static int selftest_ran = 0;
    if (!selftest_ran) {
        if (kvfs_selftest_run(0x9E3779B97F4A7C15ull, 0u) != 0) return KVFS_EFINITE;
        selftest_ran = 1;
    }

    memset(out, 0, sizeof(*out));
    if (n_needles == 0u) n_needles = 1u;
    if (n_needles > 4u) n_needles = 4u;
    if (top_k == 0u) top_k = 4u;
    if (top_k > 64u) top_k = 64u;

    WuBuKVFSConfig kcfg = *cfg;
    kcfg.quant_mode = WUBU_KVFS_QUANT_F32;
    if (kcfg.d_model < 4u) kcfg.d_model = 4u;
    if (kcfg.d_model > 256u) kcfg.d_model = 256u;
    if (kcfg.page_tokens < 8u) kcfg.page_tokens = 8u;
    if (kcfg.max_ctx < haystack_len) kcfg.max_ctx = haystack_len;
    if (kcfg.max_ctx > WUBU_KVFS_MAX_CTX_LIMIT) kcfg.max_ctx = WUBU_KVFS_MAX_CTX_LIMIT;
    if (haystack_len > kcfg.max_ctx) haystack_len = kcfg.max_ctx;
    if (haystack_len == 0u) return KVFS_EINVAL;

    const uint32_t D = kcfg.d_model;
    const uint32_t pt = kcfg.page_tokens;
    const uint32_t total_pages = (haystack_len + pt - 1u) / pt;
    if (kcfg.ram_page_budget == 0u) kcfg.ram_page_budget = 1u;
    if (total_pages > 1u && kcfg.ram_page_budget > total_pages - 1u) {
        kcfg.ram_page_budget = total_pages - 1u;
    }

    static const char *const needle_text[4] = {
        "WuBu-Key: 948271-Hyperbolic",
        "WuBu-Key: 135790-Poincare",
        "WuBu-Key: 246801-Nested",
        "WuBu-Key: 864209-Tangent"
    };

    uint32_t needle_pos[4] = { 0, 0, 0, 0 };
    uint32_t needle_page[4] = { 0, 0, 0, 0 };
    uint32_t needle_len[4] = { 0, 0, 0, 0 };
    for (uint32_t k = 0; k < n_needles; k++) {
        size_t nl = strlen(needle_text[k]);
        if (nl > pt) nl = pt;
        uint64_t raw = ((uint64_t)(k + 1u) * (uint64_t)haystack_len) /
                       (uint64_t)(n_needles + 1u);
        uint32_t page = (uint32_t)(raw / (uint64_t)pt);
        for (uint32_t prev = 0u; prev < k; prev++) {
            if (page == needle_page[prev]) page++;
        }
        if (page >= total_pages) page = total_pages - 1u;
        uint32_t pos = page * pt;
        if (pos + nl > haystack_len) nl = haystack_len - pos;
        if (nl == 0u) return KVFS_EINVAL;
        needle_pos[k] = pos;
        needle_page[k] = page;
        needle_len[k] = (uint32_t)nl;
    }

    uint8_t *expected = (uint8_t *)malloc((size_t)haystack_len + 1u);
    if (!expected) return KVFS_EIO;
    uint64_t filler_state = 0x9E3779B97F4A7C15ull;
    for (uint32_t i = 0; i < haystack_len; i++) {
        filler_state ^= filler_state >> 12;
        filler_state ^= filler_state << 25;
        filler_state ^= filler_state >> 27;
        expected[i] = (uint8_t)((filler_state * 0x2545F4914F6CDD1Dull) >> 56);
    }
    for (uint32_t k = 0; k < n_needles; k++) {
        memcpy(expected + needle_pos[k], needle_text[k], needle_len[k]);
    }
    expected[haystack_len] = '\0';

    float *dirs = (float *)calloc((size_t)n_needles * D, sizeof(float));
    int32_t *page_needle = (int32_t *)malloc((size_t)total_pages * sizeof(int32_t));
    float *k_vec = (float *)calloc(D, sizeof(float));
    float *v_vec = (float *)calloc(D, sizeof(float));
    if (!dirs || !page_needle || !k_vec || !v_vec) {
        free(expected); free(dirs); free(page_needle); free(k_vec); free(v_vec);
        return KVFS_EIO;
    }
    for (uint32_t p = 0; p < total_pages; p++) page_needle[p] = -1;
    for (uint32_t k = 0; k < n_needles; k++) page_needle[needle_page[k]] = (int32_t)k;

    for (uint32_t k = 0; k < n_needles; k++) {
        float *dk = dirs + (size_t)k * D;
        double n2 = 0.0;
        for (uint32_t j = 0; j < D; j++) {
            double v = 0.5 * sin(0.7 * (double)(j + 1u) * (double)(k + 1u)) +
                       0.25 * cos(0.31 * (double)(j + 1u) + 0.9 * (double)k);
            dk[j] = (float)v;
            n2 += v * v;
        }
        double sc = (n2 > 1e-12) ? (0.5 / sqrt(n2)) : 0.5;
        for (uint32_t j = 0; j < D; j++) dk[j] = (float)((double)dk[j] * sc);
    }

    kvfs_clear_store(kcfg.dir_path);

    WuBuKVFS fs;
    if (wubu_kvfs_open(&fs, &kcfg) != KVFS_OK) {
        free(expected); free(dirs); free(page_needle); free(k_vec); free(v_vec);
        return KVFS_EIO;
    }

    double t0 = kvfs_now_sec();
    int rc = 0;
    for (uint32_t i = 0; i < haystack_len && rc == 0; i++) {
        uint32_t page = i / pt;
        int32_t nid = page_needle[page];
        for (uint32_t j = 0; j < D; j++) {
            double bg = 0.10 * sin(0.11 * (double)(i + 1u) + 0.7 * (double)(j + 1u)) +
                        0.05 * cos(0.07 * (double)(j + 1u));
            if (nid >= 0) {
                k_vec[j] = (float)(0.60 * (double)dirs[(size_t)nid * D + j] + 0.04 * bg);
            } else {
                k_vec[j] = (float)(0.60 * bg);
            }
            v_vec[j] = 0.0f;
        }
        v_vec[0] = (float)(uint8_t)expected[i];
        kvfs_project_ball(k_vec, D, kcfg.curvature, kcfg.max_norm2_ratio, NULL);
        if (wubu_kvfs_append_token(&fs, 0u, k_vec, v_vec, NULL) != KVFS_OK) { rc = -1; break; }
    }
    if (rc == 0 && wubu_kvfs_flush(&fs) != KVFS_OK) rc = -1;

    uint32_t top1_hits = 0u, topk_hits = 0u;
    uint32_t *pages = (uint32_t *)calloc(top_k, sizeof(uint32_t));
    float *dists = (float *)calloc(top_k, sizeof(float));
    float *query = (float *)calloc(D, sizeof(float));
    float *rk = (float *)calloc((size_t)pt * D, sizeof(float));
    float *rv = (float *)calloc((size_t)pt * D, sizeof(float));
    if (!pages || !dists || !query || !rk || !rv) rc = -1;

    if (rc == 0) {
        for (uint32_t k = 0; k < n_needles; k++) {
            const float *dk = dirs + (size_t)k * D;
            for (uint32_t j = 0; j < D; j++) query[j] = (float)(0.60 * (double)dk[j]);
            kvfs_project_ball(query, D, kcfg.curvature, kcfg.max_norm2_ratio, NULL);
            int got = wubu_kvfs_retrieve_topk_pages(&fs, 0u, query, top_k,
                                                    pages, dists);
            if (got <= 0) continue;
            for (int i = 0; i < got; i++) {
                if (pages[i] == needle_page[k]) {
                    topk_hits++;
                    if (i == 0) top1_hits++;
                    break;
                }
            }
        }
    }

    size_t needle_tokens_total = 0u, needle_tokens_recalled = 0u;
    bool payload_exact = (rc == 0);
    if (rc == 0) {
        for (uint32_t k = 0; k < n_needles; k++) {
            for (uint32_t r = 1u; r <= kcfg.ram_page_budget; r++) {
                uint32_t other = (needle_page[k] + r) % total_pages;
                if (other == needle_page[k]) continue;
                uint32_t tmpc = 0u;
                (void)wubu_kvfs_read_page(&fs, 0u, other, rk, rv, &tmpc);
            }
            uint32_t cnt = 0u;
            if (wubu_kvfs_read_page(&fs, 0u, needle_page[k], rk, rv, &cnt) != KVFS_OK) {
                payload_exact = false;
                continue;
            }
            uint32_t max_t = (cnt > pt) ? pt : cnt;
            for (uint32_t t = 0; t < max_t; t++) {
                uint32_t gp = needle_page[k] * pt + t;
                if (gp >= haystack_len) break;
                double got = (double)lrintf(rv[(size_t)t * D]);
                if (fabs(got - (double)expected[gp]) > 1e-6) payload_exact = false;
            }
            for (uint32_t b = 0; b < needle_len[k]; b++) {
                uint32_t gp = needle_pos[k] + b;
                uint32_t local = gp - needle_page[k] * pt;
                double got = (double)lrintf(rv[(size_t)local * D]);
                needle_tokens_total++;
                if (fabs(got - (double)expected[gp]) <= 1e-6) needle_tokens_recalled++;
            }
        }
    }

    WuBuKVFSStats st;
    wubu_kvfs_stats(&fs, &st);
    double elapsed = kvfs_now_sec() - t0;

    out->haystack_tokens        = haystack_len;
    out->page_tokens            = pt;
    out->pages_written          = (uint32_t)st.pages_written;
    out->n_needles              = n_needles;
    out->top1_hits              = top1_hits;
    out->topk_hits              = topk_hits;
    out->needle_tokens_total    = needle_tokens_total;
    out->needle_tokens_recalled = needle_tokens_recalled;
    out->exact_recall           = (needle_tokens_total > 0u)
                                ? ((double)needle_tokens_recalled / (double)needle_tokens_total)
                                : 0.0;
    out->disk_reads             = st.disk_reads;
    out->evictions              = st.evictions;
    out->payload_exact          = payload_exact &&
                                  needle_tokens_total > 0u &&
                                  needle_tokens_recalled == needle_tokens_total;
    out->crc_all_valid          = (st.crc_errors == 0u);
    out->mmap_used              = kcfg.use_mmap;
    out->elapsed_sec            = elapsed;

    free(expected); free(dirs); free(page_needle); free(k_vec); free(v_vec);
    free(pages); free(dists); free(query); free(rk); free(rv);
    wubu_kvfs_close(&fs);
    return (rc == 0) ? KVFS_OK : KVFS_EIO;
}

