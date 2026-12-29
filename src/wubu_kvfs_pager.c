/*
 * wubu_kvfs_pager.c -- Hierarchical Hyperbolic KVFS Pager for 1M-context /
 *                      512K-output streaming attention state.
 *
 * Implements the 35 WuBuKVFS pager upgrades documented in
 * docs/WAVE7C_KVFS_PAGER.md.  Pure C11 + POSIX, no versioned identifiers and
 * no hardcoded manifold constants (all geometry/policy is config driven).
 */
#define _DEFAULT_SOURCE

#include "wubu_kvfs_pager.h"
#include "wubu_model.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#if defined(__AVX2__) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#define PAGER_HEADER_BYTES      84u
#define PAGER_TRAILER_BYTES     4u
#define PAGER_JOURNAL_BYTES     32u
#define PAGER_JOURNAL_MAGIC     "WKVFJRN"
#define PAGER_JOURNAL_OP_PAGE   1u
#define PAGER_JOURNAL_ST_PENDING 0u
#define PAGER_JOURNAL_ST_COMMIT  1u
#define PAGER_JOURNAL_OP_MASK   1u

/* Page header flags.  ROW_SCALES marks an INT8 payload that prepends a compact
 * per-row (per-token) min/step fp16 scale table for both K and V so high
 * magnitude rows no longer dominate the page error budget. */
#define PAGER_PAGE_FLAG_ROW_SCALES 1u
#define PAGER_ROW_SCALE_BYTES      4u  /* fp16 min + fp16 step per row */
#define PAGER_PAGE_FLAG_MASK       PAGER_PAGE_FLAG_ROW_SCALES

/* Deterministic pager status codes (all failures are negative). */
typedef enum {
    PAGER_OK        =  0,
    PAGER_EINVAL    = -1,
    PAGER_EIO       = -2,
    PAGER_ECRC      = -3,
    PAGER_EFINITE   = -4,
    PAGER_ECAPACITY = -5,
    PAGER_ECORRUPT  = -6,
    PAGER_ENOMEM    = -7,
    PAGER_EBOUNDS   = -8,
    PAGER_ESTALE    = -9
} PagerStatus;

/* ---------------- Small utilities ---------------- */

static double pager_now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static bool pager_finite_buffer(const float *v, size_t n)
{
    if (!v && n > 0u) return false;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite((double)v[i])) return false;
    }
    return true;
}

static double pager_sanitize_double(double v, double fallback)
{
    return isfinite(v) ? v : fallback;
}

/* Interior ceiling for the hyperbolic ball: keeps learned landmarks safely
 * inside the Poincare boundary no matter how the config ratio is tuned. */
static double pager_effective_norm_ratio(const WuBuKVFSPagerConfig *cfg)
{
    double r = (cfg && isfinite(cfg->max_norm2_ratio)) ? cfg->max_norm2_ratio : 0.0;
    const double interior = 0.999;
    if (!(r > 0.0)) return 0.0;
    if (r > interior) r = interior;
    return r;
}

/* Epsilon floor derived from the configured curvature and scale clamps. */
static double pager_epsilon_floor(const WuBuKVFSPagerConfig *cfg)
{
    double c = (cfg && isfinite(cfg->curvature) && cfg->curvature > 0.0)
                   ? cfg->curvature : 1.0;
    double s = (cfg && isfinite(cfg->curvature_scale_min) &&
                cfg->curvature_scale_min > 0.0)
                   ? cfg->curvature_scale_min : 1.0;
    double floor = (double)DBL_EPSILON * c * s;
    if (!(floor > 0.0) || !isfinite(floor)) floor = (double)DBL_EPSILON;
    return floor;
}

static void pager_put_u32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint32_t pager_get_u32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void pager_put_f32(uint8_t *p, float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    pager_put_u32(p, u);
}

static float pager_get_f32(const uint8_t *p)
{
    uint32_t u = pager_get_u32(p);
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static size_t pager_align_up(size_t v, size_t align)
{
    if (align == 0u) return v;
    size_t rem = v % align;
    return (rem == 0u) ? v : (v + (align - rem));
}

static uint32_t pager_normalize_align(uint32_t align)
{
    uint32_t a = (align >= (uint32_t)sizeof(void *)) ? align : (uint32_t)sizeof(void *);
    uint32_t p = 1u;
    while (p < a && p < (1u << 30)) p <<= 1;
    return p;
}

/* 64-byte-or-better aligned, zeroed allocation for tiled operands and
 * scratch so SIMD kernels never straddle cache-line boundaries. */
static void *pager_aligned_alloc(size_t bytes, uint32_t align)
{
    if (bytes == 0u) return NULL;
    uint32_t a = pager_normalize_align(align);
    if (a < 64u) a = 64u;
    void *ptr = NULL;
    if (posix_memalign(&ptr, (size_t)a, bytes) != 0 || !ptr) return NULL;
    memset(ptr, 0, bytes);
    return ptr;
}

/* Local IEEE-754 binary16 conversion so the pager is self-contained. */
static uint32_t pager_f32_bits_from_f16(uint16_t h)
{
    const uint32_t sign = (uint32_t)(h >> 15) << 31;
    const uint32_t exp  = (uint32_t)(h >> 10) & 0x1Fu;
    const uint32_t mant = (uint32_t)h & 0x3FFu;
    if (exp == 0u) {
        if (mant == 0u) return sign;
        int shift = __builtin_clz(mant) - 21;
        uint32_t f32_exp  = (uint32_t)(113 - shift);
        uint32_t f32_mant = ((mant << shift) & 0x3FFu) << 13;
        return sign | (f32_exp << 23) | f32_mant;
    }
    if (exp == 31u) {
        return sign | 0x7F800000u | (mant << 13);
    }
    return sign | ((exp + 112u) << 23) | (mant << 13);
}

static uint16_t pager_f16_from_f32_bits(uint32_t f)
{
    const uint32_t sign = (f >> 16) & 0x8000u;
    const uint32_t exp  = (f >> 23) & 0xFFu;
    const uint32_t mant = f & 0x7FFFFFu;
    if (exp == 0xFFu) {
        if (mant == 0u) return (uint16_t)(sign | 0x7C00u);
        uint32_t payload = mant >> 13;
        if (payload == 0u) payload = 1u;
        return (uint16_t)(sign | 0x7C00u | payload);
    }
    int32_t unbiased = (int32_t)exp - 127;
    if (unbiased > 15) return (uint16_t)(sign | 0x7C00u);
    if (unbiased < -25) return (uint16_t)sign;
    if (unbiased < -14) {
        uint32_t sig = mant | 0x800000u;
        uint32_t shift = (uint32_t)(-14 - unbiased) + 13u;
        uint32_t half_ulp = 1u << (shift - 1u);
        uint32_t rem_mask = (1u << shift) - 1u;
        uint32_t rem = sig & rem_mask;
        uint32_t res = sig >> shift;
        if (rem > half_ulp || (rem == half_ulp && (res & 1u))) res++;
        return (uint16_t)(sign | res);
    }
    uint32_t h_exp  = (uint32_t)(unbiased + 15);
    uint32_t h_mant = mant >> 13;
    uint32_t rem    = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
        h_mant++;
        if (h_mant == 0x400u) {
            h_mant = 0u;
            h_exp++;
            if (h_exp >= 31u) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | (h_exp << 10) | h_mant);
}

static float pager_f16_to_f32(uint16_t h)
{
    uint32_t bits = pager_f32_bits_from_f16(h);
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static uint16_t pager_f32_to_f16(float f)
{
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    return pager_f16_from_f32_bits(bits);
}

/* ---------------- CRC32C (Castagnoli) ---------------- */

uint32_t wubu_kvfs_pager_crc32c(const void *data, size_t len)
{
    static const uint32_t table[256] = {
        0x00000000u, 0xF26B8303u, 0xE13B70F7u, 0x1350F3F4u,
        0xC79A971Fu, 0x35F1141Cu, 0x26A1E7E8u, 0xD4CA64EBu,
        0x8AD958CFu, 0x78B2DBCCu, 0x6BE22838u, 0x9989AB3Bu,
        0x4D43CFD0u, 0xBF284CD3u, 0xAC78BF27u, 0x5E133C24u,
        0x105EC76Fu, 0xE235446Cu, 0xF165B798u, 0x030E349Bu,
        0xD7C45070u, 0x25AFD373u, 0x36FF2087u, 0xC494A384u,
        0x9A879FA0u, 0x68EC1CA3u, 0x7BBCEF57u, 0x89D76C54u,
        0x5D1D08BFu, 0xAF768BBCu, 0xBC267848u, 0x4E4DFB4Bu,
        0x20BD8EDEu, 0xD2D60DDDu, 0xC186FE29u, 0x33ED7D2Au,
        0xE72719C1u, 0x154C9AC2u, 0x061C6936u, 0xF477EA35u,
        0xAA64D611u, 0x580F5512u, 0x4B5FA6E6u, 0xB93425E5u,
        0x6DFE410Eu, 0x9F95C20Du, 0x8CC531F9u, 0x7EAEB2FAu,
        0x30E349B1u, 0xC288CAB2u, 0xD1D83946u, 0x23B3BA45u,
        0xF779DEAEu, 0x05125DADu, 0x1642AE59u, 0xE4292D5Au,
        0xBA3A117Eu, 0x4851927Du, 0x5B016189u, 0xA96AE28Au,
        0x7DA08661u, 0x8FCB0562u, 0x9C9BF696u, 0x6EF07595u,
        0x417B1DBCu, 0xB3109EBFu, 0xA0406D4Bu, 0x522BEE48u,
        0x86E18AA3u, 0x748A09A0u, 0x67DAFA54u, 0x95B17957u,
        0xCBA24573u, 0x39C9C670u, 0x2A993584u, 0xD8F2B687u,
        0x0C38D26Cu, 0xFE53516Fu, 0xED03A29Bu, 0x1F682198u,
        0x5125DAD3u, 0xA34E59D0u, 0xB01EAA24u, 0x42752927u,
        0x96BF4DCCu, 0x64D4CECFu, 0x77843D3Bu, 0x85EFBE38u,
        0xDBFC821Cu, 0x2997011Fu, 0x3AC7F2EBu, 0xC8AC71E8u,
        0x1C661503u, 0xEE0D9600u, 0xFD5D65F4u, 0x0F36E6F7u,
        0x61C69362u, 0x93AD1061u, 0x80FDE395u, 0x72966096u,
        0xA65C047Du, 0x5437877Eu, 0x4767748Au, 0xB50CF789u,
        0xEB1FCBADu, 0x197448AEu, 0x0A24BB5Au, 0xF84F3859u,
        0x2C855CB2u, 0xDEEEDFB1u, 0xCDBE2C45u, 0x3FD5AF46u,
        0x7198540Du, 0x83F3D70Eu, 0x90A324FAu, 0x62C8A7F9u,
        0xB602C312u, 0x44694011u, 0x5739B3E5u, 0xA55230E6u,
        0xFB410CC2u, 0x092A8FC1u, 0x1A7A7C35u, 0xE811FF36u,
        0x3CDB9BDDu, 0xCEB018DEu, 0xDDE0EB2Au, 0x2F8B6829u,
        0x82F63B78u, 0x709DB87Bu, 0x63CD4B8Fu, 0x91A6C88Cu,
        0x456CAC67u, 0xB7072F64u, 0xA457DC90u, 0x563C5F93u,
        0x082F63B7u, 0xFA44E0B4u, 0xE9141340u, 0x1B7F9043u,
        0xCFB5F4A8u, 0x3DDE77ABu, 0x2E8E845Fu, 0xDCE5075Cu,
        0x92A8FC17u, 0x60C37F14u, 0x73938CE0u, 0x81F80FE3u,
        0x55326B08u, 0xA759E80Bu, 0xB4091BFFu, 0x466298FCu,
        0x1871A4D8u, 0xEA1A27DBu, 0xF94AD42Fu, 0x0B21572Cu,
        0xDFEB33C7u, 0x2D80B0C4u, 0x3ED04330u, 0xCCBBC033u,
        0xA24BB5A6u, 0x502036A5u, 0x4370C551u, 0xB11B4652u,
        0x65D122B9u, 0x97BAA1BAu, 0x84EA524Eu, 0x7681D14Du,
        0x2892ED69u, 0xDAF96E6Au, 0xC9A99D9Eu, 0x3BC21E9Du,
        0xEF087A76u, 0x1D63F975u, 0x0E330A81u, 0xFC588982u,
        0xB21572C9u, 0x407EF1CAu, 0x532E023Eu, 0xA145813Du,
        0x758FE5D6u, 0x87E466D5u, 0x94B49521u, 0x66DF1622u,
        0x38CC2A06u, 0xCAA7A905u, 0xD9F75AF1u, 0x2B9CD9F2u,
        0xFF56BD19u, 0x0D3D3E1Au, 0x1E6DCDEEu, 0xEC064EEDu,
        0xC38D26C4u, 0x31E6A5C7u, 0x22B65633u, 0xD0DDD530u,
        0x0417B1DBu, 0xF67C32D8u, 0xE52CC12Cu, 0x1747422Fu,
        0x49547E0Bu, 0xBB3FFD08u, 0xA86F0EFCu, 0x5A048DFFu,
        0x8ECEE914u, 0x7CA56A17u, 0x6FF599E3u, 0x9D9E1AE0u,
        0xD3D3E1ABu, 0x21B862A8u, 0x32E8915Cu, 0xC083125Fu,
        0x144976B4u, 0xE622F5B7u, 0xF5720643u, 0x07198540u,
        0x590AB964u, 0xAB613A67u, 0xB831C993u, 0x4A5A4A90u,
        0x9E902E7Bu, 0x6CFBAD78u, 0x7FAB5E8Cu, 0x8DC0DD8Fu,
        0xE330A81Au, 0x115B2B19u, 0x020BD8EDu, 0xF0605BEEu,
        0x24AA3F05u, 0xD6C1BC06u, 0xC5914FF2u, 0x37FACCF1u,
        0x69E9F0D5u, 0x9B8273D6u, 0x88D28022u, 0x7AB90321u,
        0xAE7367CAu, 0x5C18E4C9u, 0x4F48173Du, 0xBD23943Eu,
        0xF36E6F75u, 0x0105EC76u, 0x12551F82u, 0xE03E9C81u,
        0x34F4F86Au, 0xC69F7B69u, 0xD5CF889Du, 0x27A40B9Eu,
        0x79B737BAu, 0x8BDCB4B9u, 0x988C474Du, 0x6AE7C44Eu,
        0xBE2DA0A5u, 0x4C4623A6u, 0x5F16D052u, 0xAD7D5351u
    };
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc = table[(crc ^ (uint32_t)p[i]) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}

/* ---------------- Hyperbolic geometry ---------------- */

/* Safely project a vector into the Poincare ball using long-double norms so
 * extreme float magnitudes can never overflow into NaN/Inf. */
static double pager_project_ball(float *v, uint32_t d, double c, double max_ratio)
{
    if (!v || d == 0u) return 0.0;
    long double c_eff = (isfinite(c) && c > 1e-8) ? (long double)c : 1e-8L;
    double r = (isfinite(max_ratio) && max_ratio > 0.0 && max_ratio < 0.999)
                   ? max_ratio : 0.999;
    long double sq = 0.0L;
    for (uint32_t i = 0; i < d; i++) {
        if (!isfinite((double)v[i])) v[i] = 0.0f;
        long double x = (long double)v[i];
        sq += x * x;
    }
    if (sq <= 0.0L) return 0.0;
    long double bn2 = c_eff * sq;
    long double bend = (long double)r;
    if (bn2 > bend) {
        long double scale = sqrtl(bend / bn2);
        if (!isfinite((double)scale) || scale <= 0.0L) scale = 0.0L;
        for (uint32_t i = 0; i < d; i++) {
            long double y = (long double)v[i] * scale;
            if (!isfinite((double)y)) y = 0.0L;
            if (y > (long double)FLT_MAX) y = (long double)FLT_MAX;
            if (y < -(long double)FLT_MAX) y = -(long double)FLT_MAX;
            v[i] = (float)y;
        }
        bn2 = bend;
    }
    return (double)bn2;
}

static void pager_poincare_terms_scalar(const float *a, const float *b, uint32_t d,
                                        long double *sa, long double *sb,
                                        long double *sd)
{
    long double sq_a = 0.0L, sq_b = 0.0L, sq_diff = 0.0L;
    for (uint32_t i = 0; i < d; i++) {
        long double xa = (long double)a[i];
        long double xb = (long double)b[i];
        long double df = xa - xb;
        sq_a += xa * xa;
        sq_b += xb * xb;
        sq_diff += df * df;
    }
    *sa = sq_a;
    *sb = sq_b;
    *sd = sq_diff;
}

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))

__attribute__((target("avx2,fma")))
static bool pager_poincare_terms_avx2(const float *a, const float *b, uint32_t d,
                                      long double *sa, long double *sb,
                                      long double *sd)
{
    long double sq_a = 0.0L, sq_b = 0.0L, sq_diff = 0.0L;
    for (uint32_t base = 0u; base < d; base += 1024u) {
        uint32_t end = base + 1024u;
        if (end > d) end = d;
        uint32_t i = base;
        __m256 va = _mm256_setzero_ps();
        __m256 vb = _mm256_setzero_ps();
        __m256 vd = _mm256_setzero_ps();
        for (; i + 8u <= end; i += 8u) {
            __m256 xa = _mm256_loadu_ps(a + i);
            __m256 xb = _mm256_loadu_ps(b + i);
            __m256 df = _mm256_sub_ps(xa, xb);
            va = _mm256_fmadd_ps(xa, xa, va);
            vb = _mm256_fmadd_ps(xb, xb, vb);
            vd = _mm256_fmadd_ps(df, df, vd);
        }
        float ta[8], tb[8], td[8];
        _mm256_storeu_ps(ta, va);
        _mm256_storeu_ps(tb, vb);
        _mm256_storeu_ps(td, vd);
        for (int k = 0; k < 8; k++) {
            sq_a += (long double)ta[k];
            sq_b += (long double)tb[k];
            sq_diff += (long double)td[k];
        }
        for (; i < end; i++) {
            long double xa = (long double)a[i];
            long double xb = (long double)b[i];
            long double df = xa - xb;
            sq_a += xa * xa;
            sq_b += xb * xb;
            sq_diff += df * df;
        }
    }
    if (!isfinite((double)sq_a) || !isfinite((double)sq_b) ||
        !isfinite((double)sq_diff)) {
        return false;
    }
    *sa = sq_a;
    *sb = sq_b;
    *sd = sq_diff;
    return true;
}

__attribute__((target("avx512f")))
static bool pager_poincare_terms_avx512(const float *a, const float *b, uint32_t d,
                                        long double *sa, long double *sb,
                                        long double *sd)
{
    long double sq_a = 0.0L, sq_b = 0.0L, sq_diff = 0.0L;
    for (uint32_t base = 0u; base < d; base += 2048u) {
        uint32_t end = base + 2048u;
        if (end > d) end = d;
        uint32_t i = base;
        __m512 va = _mm512_setzero_ps();
        __m512 vb = _mm512_setzero_ps();
        __m512 vd = _mm512_setzero_ps();
        for (; i + 16u <= end; i += 16u) {
            __m512 xa = _mm512_loadu_ps(a + i);
            __m512 xb = _mm512_loadu_ps(b + i);
            __m512 df = _mm512_sub_ps(xa, xb);
            va = _mm512_fmadd_ps(xa, xa, va);
            vb = _mm512_fmadd_ps(xb, xb, vb);
            vd = _mm512_fmadd_ps(df, df, vd);
        }
        float ta[16], tb[16], td[16];
        _mm512_storeu_ps(ta, va);
        _mm512_storeu_ps(tb, vb);
        _mm512_storeu_ps(td, vd);
        for (int k = 0; k < 16; k++) {
            sq_a += (long double)ta[k];
            sq_b += (long double)tb[k];
            sq_diff += (long double)td[k];
        }
        for (; i < end; i++) {
            long double xa = (long double)a[i];
            long double xb = (long double)b[i];
            long double df = xa - xb;
            sq_a += xa * xa;
            sq_b += xb * xb;
            sq_diff += df * df;
        }
    }
    if (!isfinite((double)sq_a) || !isfinite((double)sq_b) ||
        !isfinite((double)sq_diff)) {
        return false;
    }
    *sa = sq_a;
    *sb = sq_b;
    *sd = sq_diff;
    return true;
}

static int pager_poincare_isa(void)
{
    static _Atomic int cached = 0;
    int isa = atomic_load_explicit(&cached, memory_order_relaxed);
    if (isa != 0) return isa;
    __builtin_cpu_init();
    isa = 1;
    if (__builtin_cpu_supports("avx512f")) {
        isa = 3;
    } else if (__builtin_cpu_supports("avx2") &&
               __builtin_cpu_supports("fma")) {
        isa = 2;
    }
    atomic_store_explicit(&cached, isa, memory_order_relaxed);
    return isa;
}

#endif

/* Runtime-dispatched SIMD leaf distance terms with a scalar long-double
 * oracle. Overflowing float lanes fall back to the scalar reduction. */
static void pager_poincare_terms(const float *a, const float *b, uint32_t d,
                                 long double *sa, long double *sb,
                                 long double *sd)
{
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    int isa = pager_poincare_isa();
    if (isa >= 3 && pager_poincare_terms_avx512(a, b, d, sa, sb, sd)) return;
    if (isa >= 2 && pager_poincare_terms_avx2(a, b, d, sa, sb, sd)) return;
#endif
#if defined(__AVX2__) && !(defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__)))
    uint32_t i = 0u;
    __m256 va = _mm256_setzero_ps();
    __m256 vb = _mm256_setzero_ps();
    __m256 vd = _mm256_setzero_ps();
    for (; i + 8u <= d; i += 8u) {
        __m256 xa = _mm256_loadu_ps(a + i);
        __m256 xb = _mm256_loadu_ps(b + i);
        __m256 df = _mm256_sub_ps(xa, xb);
        va = _mm256_fmadd_ps(xa, xa, va);
        vb = _mm256_fmadd_ps(xb, xb, vb);
        vd = _mm256_fmadd_ps(df, df, vd);
    }
    float ta[8], tb[8], td[8];
    _mm256_storeu_ps(ta, va);
    _mm256_storeu_ps(tb, vb);
    _mm256_storeu_ps(td, vd);
    long double sq_a = 0.0L, sq_b = 0.0L, sq_diff = 0.0L;
    for (int k = 0; k < 8; k++) {
        sq_a += (long double)ta[k];
        sq_b += (long double)tb[k];
        sq_diff += (long double)td[k];
    }
    if (isfinite((double)sq_a) && isfinite((double)sq_b) &&
        isfinite((double)sq_diff)) {
        for (; i < d; i++) {
            long double xa = (long double)a[i];
            long double xb = (long double)b[i];
            long double df = xa - xb;
            sq_a += xa * xa;
            sq_b += xb * xb;
            sq_diff += df * df;
        }
        *sa = sq_a;
        *sb = sq_b;
        *sd = sq_diff;
        return;
    }
#endif
    pager_poincare_terms_scalar(a, b, d, sa, sb, sd);
}

double wubu_kvfs_pager_poincare_dist(const float *a, const float *b,
                                     uint32_t d, double c)
{
    if (!a || !b || d == 0u) return 0.0;
    if (!isfinite(c) || c <= 1e-8) c = 1e-8;
    long double c_eff = (long double)c;
    for (uint32_t i = 0; i < d; i++) {
        if (!isfinite((double)a[i]) || !isfinite((double)b[i])) return 0.0;
    }
    long double sq_a = 0.0L, sq_b = 0.0L, sq_diff = 0.0L;
    pager_poincare_terms(a, b, d, &sq_a, &sq_b, &sq_diff);
    long double da = 1.0L - c_eff * sq_a;
    long double db = 1.0L - c_eff * sq_b;
    long double dun = 1e-6L;
    if (da < dun) da = dun;
    if (db < dun) db = dun;
    long double arg = 1.0L + 2.0L * c_eff * sq_diff / (da * db);
    if (!(arg >= 1.0L)) arg = 1.0L;
    if (!isfinite((double)arg)) return (double)DBL_MAX;
    long double out = acoshl(arg) / sqrtl(c_eff);
    if (!isfinite((double)out) || out < 0.0L) return (double)DBL_MAX;
    if (out > (long double)DBL_MAX) return (double)DBL_MAX;
    return (double)out;
}

/* Per-page int8 quantized landmark distance (quantized key cache). */
/* SIMD terms for the quantized landmark cache (int8 keys + per-page scale).
 * Mirrors the float/int8 layout so a full dequantize pass is avoided. */
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
__attribute__((target("avx2,fma")))
static bool pager_quant_terms_avx2(const float *a, const int8_t *bq, float bscale,
                                   uint32_t d, double *sa, double *sb, double *sd)
{
    const __m256d vbs = _mm256_set1_pd((double)bscale);
    double sq_a = 0.0, sq_b = 0.0, sq_diff = 0.0;
    uint32_t base = 0u;
    for (; base + 1024u <= d; base += 1024u) {
        __m256d av = _mm256_setzero_pd();
        __m256d bv = _mm256_setzero_pd();
        __m256d dv = _mm256_setzero_pd();
        uint32_t end = base + 1024u;
        uint32_t i = base;
        for (; i + 4u <= end; i += 4u) {
            uint32_t w;
            memcpy(&w, bq + i, 4u);
            __m256d xa = _mm256_cvtps_pd(_mm_loadu_ps(a + i));
            __m256d xb = _mm256_mul_pd(_mm256_cvtepi32_pd(
                _mm_cvtepi8_epi32(_mm_cvtsi32_si128((int)w))), vbs);
            __m256d df = _mm256_sub_pd(xa, xb);
            av = _mm256_fmadd_pd(xa, xa, av);
            bv = _mm256_fmadd_pd(xb, xb, bv);
            dv = _mm256_fmadd_pd(df, df, dv);
        }
        double ta[4], tb[4], td[4];
        _mm256_storeu_pd(ta, av);
        _mm256_storeu_pd(tb, bv);
        _mm256_storeu_pd(td, dv);
        for (int k = 0; k < 4; k++) {
            sq_a += ta[k];
            sq_b += tb[k];
            sq_diff += td[k];
        }
        for (; i < end; i++) {
            double xa = (double)a[i];
            double xb = (double)bq[i] * (double)bscale;
            double df = xa - xb;
            sq_a += xa * xa;
            sq_b += xb * xb;
            sq_diff += df * df;
        }
    }
    for (uint32_t i = base; i < d; i++) {
        double xa = (double)a[i];
        double xb = (double)bq[i] * (double)bscale;
        double df = xa - xb;
        sq_a += xa * xa;
        sq_b += xb * xb;
        sq_diff += df * df;
    }
    if (!isfinite(sq_a) || !isfinite(sq_b) || !isfinite(sq_diff)) return false;
    *sa = sq_a; *sb = sq_b; *sd = sq_diff;
    return true;
}

__attribute__((target("avx512f")))
static bool pager_quant_terms_avx512(const float *a, const int8_t *bq, float bscale,
                                     uint32_t d, double *sa, double *sb, double *sd)
{
    const __m512d vbs = _mm512_set1_pd((double)bscale);
    double sq_a = 0.0, sq_b = 0.0, sq_diff = 0.0;
    uint32_t base = 0u;
    for (; base + 2048u <= d; base += 2048u) {
        __m512d av = _mm512_setzero_pd();
        __m512d bv = _mm512_setzero_pd();
        __m512d dv = _mm512_setzero_pd();
        uint32_t end = base + 2048u;
        uint32_t i = base;
        for (; i + 8u <= end; i += 8u) {
            __m256 xa = _mm256_loadu_ps(a + i);
            __m128i qb = _mm_loadl_epi64((const __m128i *)(bq + i));
            __m512d xad = _mm512_cvtps_pd(xa);
            __m512d xbd = _mm512_mul_pd(_mm512_cvtepi32_pd(
                _mm256_cvtepi8_epi32(qb)), vbs);
            __m512d df = _mm512_sub_pd(xad, xbd);
            av = _mm512_fmadd_pd(xad, xad, av);
            bv = _mm512_fmadd_pd(xbd, xbd, bv);
            dv = _mm512_fmadd_pd(df, df, dv);
        }
        double ta[8], tb[8], td[8];
        _mm512_storeu_pd(ta, av);
        _mm512_storeu_pd(tb, bv);
        _mm512_storeu_pd(td, dv);
        for (int k = 0; k < 8; k++) {
            sq_a += ta[k];
            sq_b += tb[k];
            sq_diff += td[k];
        }
        for (; i < end; i++) {
            double xa = (double)a[i];
            double xb = (double)bq[i] * (double)bscale;
            double df = xa - xb;
            sq_a += xa * xa;
            sq_b += xb * xb;
            sq_diff += df * df;
        }
    }
    for (uint32_t i = base; i < d; i++) {
        double xa = (double)a[i];
        double xb = (double)bq[i] * (double)bscale;
        double df = xa - xb;
        sq_a += xa * xa;
        sq_b += xb * xb;
        sq_diff += df * df;
    }
    if (!isfinite(sq_a) || !isfinite(sq_b) || !isfinite(sq_diff)) return false;
    *sa = sq_a; *sb = sq_b; *sd = sq_diff;
    return true;
}
#endif

static double pager_poincare_dist_q(const float *a, const int8_t *bq, float bscale,
                                     uint32_t d, double c)
{
    if (!a || !bq || d == 0u || !isfinite(bscale) || bscale <= 0.0f) return 0.0;
    if (!isfinite(c) || c <= 1e-8) c = 1e-8;
    long double c_eff = (long double)c;
    long double sq_a = 0.0L, sq_b = 0.0L, sq_diff = 0.0L;
    bool simd_done = false;
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    if (d >= 16u) {
        double da = 0.0, db = 0.0, dd = 0.0;
        int isa = pager_poincare_isa();
        if (isa >= 3 &&
            pager_quant_terms_avx512(a, bq, bscale, d, &da, &db, &dd)) {
            simd_done = true;
        } else if (isa >= 2 &&
                   pager_quant_terms_avx2(a, bq, bscale, d, &da, &db, &dd)) {
            simd_done = true;
        }
        if (simd_done) {
            sq_a = (long double)da;
            sq_b = (long double)db;
            sq_diff = (long double)dd;
        }
    }
#endif
    if (!simd_done) {
        for (uint32_t i = 0; i < d; i++) {
            long double xa = (long double)a[i];
            long double xb = (long double)bq[i] * (long double)bscale;
            long double df = xa - xb;
            sq_a += xa * xa;
            sq_b += xb * xb;
            sq_diff += df * df;
        }
    }
    long double da = 1.0L - c_eff * sq_a;
    long double db = 1.0L - c_eff * sq_b;
    if (da < 1e-6L) da = 1e-6L;
    if (db < 1e-6L) db = 1e-6L;
    long double arg = 1.0L + 2.0L * c_eff * sq_diff / (da * db);
    if (!(arg >= 1.0L)) arg = 1.0L;
    if (!isfinite((double)arg)) return (double)DBL_MAX;
    long double out = acoshl(arg) / sqrtl(c_eff);
    if (!isfinite((double)out) || out < 0.0L) return (double)DBL_MAX;
    return (double)out;
}

static int pager_compute_landmark(const float *k_buf, uint32_t token_count,
                                  uint32_t d, const WuBuKVFSPagerConfig *cfg,
                                  float *out, double *out_bn2)
{
    if (out_bn2) *out_bn2 = 0.0;
    if (!out || d == 0u) return PAGER_EINVAL;
    memset(out, 0, (size_t)d * sizeof(float));
    if (token_count == 0u || !k_buf) return PAGER_OK;
    if (!pager_finite_buffer(k_buf, (size_t)token_count * (size_t)d)) {
        return PAGER_EFINITE;
    }
    /* Accumulate in double so extreme-but-finite float magnitudes cannot
     * overflow the running landmark before the ball projection. */
    double *acc = (double *)calloc((size_t)d, sizeof(double));
    if (!acc) return PAGER_ENOMEM;
    long double c_eff = (cfg && isfinite(cfg->curvature) && cfg->curvature > 1e-8)
                            ? (long double)cfg->curvature : 1e-8L;
    long double wsum = 0.0L;
    for (uint32_t t = 0; t < token_count; t++) {
        const float *kt = k_buf + (size_t)t * d;
        long double sq = 0.0L;
        for (uint32_t j = 0; j < d; j++) {
            long double x = (long double)kt[j];
            sq += x * x;
        }
        long double denom = 1.0L - c_eff * sq;
        if (denom < 1e-3L) denom = 1e-3L;
        long double w = 1.0L / denom;
        wsum += w;
        for (uint32_t j = 0; j < d; j++) {
            acc[j] += (double)(w * (long double)kt[j]);
        }
    }
    if (wsum > 1e-12L) {
        long double inv = 1.0L / wsum;
        for (uint32_t j = 0; j < d; j++) {
            long double x = (long double)acc[j] * inv;
            if (!isfinite((double)x)) x = 0.0L;
            if (x > (long double)FLT_MAX) x = (long double)FLT_MAX;
            if (x < -(long double)FLT_MAX) x = -(long double)FLT_MAX;
            out[j] = (float)x;
        }
    }
    free(acc);
    double bn2 = pager_project_ball(out, d, cfg ? cfg->curvature : 1e-8,
                                     cfg ? cfg->max_norm2_ratio : 0.96);
    if (!isfinite(bn2) || bn2 < 0.0) bn2 = 0.0;
    double r = cfg ? pager_effective_norm_ratio(cfg) : 0.96;
    if (r > 0.0 && bn2 > r) bn2 = r;
    if (out_bn2) *out_bn2 = bn2;
    return PAGER_OK;
}

static double pager_curvature_scale(double c, double bn2, double lo, double hi)
{
    double c_eff = (isfinite(c) && c > 1e-8) ? c : 1e-8;
    (void)c_eff;
    double b = pager_sanitize_double(bn2, 0.0);
    if (!(b > 0.0)) b = 0.0;
    double denom = 1.0 - b;
    if (denom < 1e-3) denom = 1e-3;
    double gamma = 2.0 / denom; /* conformal factor of the Poincare metric */
    double vlo = (isfinite(lo) && lo > 0.0) ? lo : 1.0;
    double vhi = (isfinite(hi) && hi >= vlo) ? hi : vlo;
    if (!isfinite(gamma)) gamma = vhi;
    if (gamma < vlo) gamma = vlo;
    if (gamma > vhi) gamma = vhi;
    return gamma;
}

/* ---------------- Quantization ---------------- */

static uint32_t pager_quant_levels(uint32_t quant_mode)
{
    if (quant_mode == WUBU_KVFS_PAGER_QUANT_INT4) return 15u;
    if (quant_mode == WUBU_KVFS_PAGER_QUANT_INT8) return 255u;
    if (quant_mode == WUBU_KVFS_PAGER_QUANT_FP16) return 0u;
    return 0u;
}

static size_t pager_tensor_bytes(uint32_t token_count, uint32_t d, uint32_t quant_mode)
{
    if (d != 0u && (size_t)token_count > SIZE_MAX / (size_t)d) return 0u;
    size_t elems = (size_t)token_count * (size_t)d;
    if (quant_mode == WUBU_KVFS_PAGER_QUANT_INT4) return (elems + 1u) / 2u;
    if (quant_mode == WUBU_KVFS_PAGER_QUANT_INT8) return elems;
    if (quant_mode == WUBU_KVFS_PAGER_QUANT_FP16) {
        if (elems > SIZE_MAX / 2u) return 0u;
        return elems * 2u;
    }
    return 0u;
}

static size_t pager_row_meta_bytes(uint32_t token_count, uint32_t flags)
{
    if ((flags & PAGER_PAGE_FLAG_ROW_SCALES) == 0u) return 0u;
    return 2u * (size_t)token_count * PAGER_ROW_SCALE_BYTES;
}

static size_t pager_data_bytes_flags(uint32_t token_count, uint32_t d,
                                     uint32_t quant_mode, uint32_t flags)
{
    size_t lm = (size_t)d * sizeof(float);
    size_t t = pager_tensor_bytes(token_count, d, quant_mode);
    size_t rm = pager_row_meta_bytes(token_count, flags);
    if (t == 0u) return 0u;
    if (lm > SIZE_MAX - rm) return 0u;
    if (t > (SIZE_MAX - lm - rm) / 2u) return 0u;
    return lm + rm + 2u * t;
}

static size_t pager_data_bytes(uint32_t token_count, uint32_t d, uint32_t quant_mode)
{
    return pager_data_bytes_flags(token_count, d, quant_mode, 0u);
}

/* Per-row INT8 codec: each token row stores its own fp16 min/step pair in the
 * compact meta table, then 8-bit levels.  Encoding quantizes against the
 * fp16-reconstructed metadata so decode error is bounded by half the stored
 * row step. */
static int pager_encode_tensor_rows_i8(const float *src, uint32_t rows,
                                       uint32_t cols, double curv_scale,
                                       float *out_min, float *out_scale,
                                       uint8_t *meta, uint8_t *dst)
{
    if (!out_min || !out_scale) return PAGER_EINVAL;
    if (rows == 0u || cols == 0u) return PAGER_EINVAL;
    if (!src || !meta || !dst) return PAGER_EINVAL;
    if (!isfinite(curv_scale) || curv_scale <= 0.0) return PAGER_EFINITE;
    double levels = (double)pager_quant_levels(WUBU_KVFS_PAGER_QUANT_INT8);
    if (!(levels > 0.0)) return PAGER_EINVAL;
    double gmin = (double)src[0];
    double gmax = (double)src[0];
    for (uint32_t r = 0u; r < rows; r++) {
        const float *row = src + (size_t)r * (size_t)cols;
        double rmin = (double)row[0];
        double rmax = (double)row[0];
        for (uint32_t j = 0u; j < cols; j++) {
            double x = (double)row[j];
            if (!isfinite(x)) return PAGER_EFINITE;
            if (x < rmin) rmin = x;
            if (x > rmax) rmax = x;
        }
        if (rmin < gmin) gmin = rmin;
        if (rmax > gmax) gmax = rmax;
        double range = rmax - rmin;
        if (!isfinite(range) || range < 0.0) return PAGER_EFINITE;
        double eps_floor = DBL_EPSILON * (fabs(rmin) + fabs(rmax) + 1.0);
        double base = range / levels;
        if (base < eps_floor) base = 0.0;
        double step_meta = base / curv_scale;
        if (!isfinite(step_meta)) step_meta = (double)FLT_MAX;
        if (step_meta > (double)FLT_MAX) step_meta = (double)FLT_MAX;
        uint16_t hmin = pager_f32_to_f16((float)rmin);
        uint16_t hstep = pager_f32_to_f16((float)step_meta);
        /* Quantize against the fp16 metadata actually persisted on disk. */
        double mn = (double)pager_f16_to_f32(hmin);
        double eff = (double)pager_f16_to_f32(hstep) * curv_scale;
        uint8_t *mrow = meta + (size_t)r * PAGER_ROW_SCALE_BYTES;
        mrow[0] = (uint8_t)(hmin & 0xFFu);
        mrow[1] = (uint8_t)((hmin >> 8) & 0xFFu);
        mrow[2] = (uint8_t)(hstep & 0xFFu);
        mrow[3] = (uint8_t)((hstep >> 8) & 0xFFu);
        uint8_t *qrow = dst + (size_t)r * (size_t)cols;
        for (uint32_t j = 0u; j < cols; j++) {
            double q = 0.0;
            if (eff > 0.0 && isfinite(eff)) {
                q = ((double)row[j] - mn) / eff;
                if (q < 0.0) q = 0.0;
                if (q > levels) q = levels;
                q = floor(q + 0.5);
            }
            qrow[j] = (uint8_t)((uint32_t)q & 0xFFu);
        }
    }
    double final_range = gmax - gmin;
    if (!isfinite(final_range)) return PAGER_EFINITE;
    double floor_g = DBL_EPSILON * (fabs(gmin) + fabs(gmax) + 1.0);
    double base_g = final_range / levels;
    if (base_g < floor_g) base_g = 0.0;
    double scale_out = (base_g > 0.0) ? (base_g / curv_scale) : 0.0;
    if (!isfinite(scale_out) || scale_out > (double)FLT_MAX) {
        scale_out = (double)FLT_MAX;
    }
    *out_min = (float)gmin;
    *out_scale = (float)scale_out;
    return PAGER_OK;
}

static int pager_decode_tensor_rows_i8(const uint8_t *meta, uint32_t rows,
                                       uint32_t cols, double curv_scale,
                                       const uint8_t *src, float *dst)
{
    if (rows == 0u || cols == 0u) return PAGER_EINVAL;
    if (!meta || !src || !dst) return PAGER_EINVAL;
    if (!isfinite(curv_scale) || curv_scale <= 0.0) return PAGER_EFINITE;
    for (uint32_t r = 0u; r < rows; r++) {
        const uint8_t *mrow = meta + (size_t)r * PAGER_ROW_SCALE_BYTES;
        uint16_t hmin = (uint16_t)((uint16_t)mrow[0] |
                                   ((uint16_t)mrow[1] << 8));
        uint16_t hstep = (uint16_t)((uint16_t)mrow[2] |
                                    ((uint16_t)mrow[3] << 8));
        double mn = (double)pager_f16_to_f32(hmin);
        double st = (double)pager_f16_to_f32(hstep);
        double eff = st * curv_scale;
        if (!isfinite(mn) || !isfinite(st) || st < 0.0 || !isfinite(eff)) {
            return PAGER_ECORRUPT;
        }
        const uint8_t *qrow = src + (size_t)r * (size_t)cols;
        float *drow = dst + (size_t)r * (size_t)cols;
        for (uint32_t j = 0u; j < cols; j++) {
            double v = mn + (double)qrow[j] * eff;
            if (!isfinite(v)) return PAGER_ECORRUPT;
            drow[j] = (float)v;
        }
    }
    return PAGER_OK;
}

static double pager_page_range(const float *k, const float *v, size_t elems,
                               double *out_range);

/* Error-aware packing choice: only spend the per-row scale table when the
 * worst token row has a strictly smaller dynamic range than the whole page,
 * i.e. when row scaling actually tightens the reconstruction error bound. */
static bool pager_rows_need_scales(const float *k, const float *v,
                                   uint32_t token_count, uint32_t d)
{
    if (token_count < 2u || d < 2u) return false;
    double page_range = pager_page_range(k, v, (size_t)token_count * (size_t)d, NULL);
    if (!(page_range > 0.0) || !isfinite(page_range)) return false;
    double sum_ranges = 0.0;
    for (uint32_t t = 0u; t < token_count; t++) {
        const float *kr = k + (size_t)t * (size_t)d;
        const float *vr = v + (size_t)t * (size_t)d;
        double lo = (double)kr[0];
        double hi = (double)kr[0];
        for (uint32_t j = 0u; j < d; j++) {
            double a = (double)kr[j];
            double b = (double)vr[j];
            if (a < lo) lo = a;
            if (a > hi) hi = a;
            if (b < lo) lo = b;
            if (b > hi) hi = b;
        }
        double range = hi - lo;
        if (!isfinite(range)) return false;
        sum_ranges += range;
    }
    double levels = (double)pager_quant_levels(WUBU_KVFS_PAGER_QUANT_INT8);
    double uniform = (double)token_count * page_range;
    if (!(levels > 0.0) || !isfinite(sum_ranges)) return false;
    return sum_ranges > 0.0 && sum_ranges < uniform * ((levels - 1.0) / levels);
}

/* Error-budget-driven mode choice: honour the configured mode unless the
 * requested quantization scale cannot be represented finitely, in which case
 * step up to a higher-precision mode until the step fits inside the budget. */
static uint32_t pager_quant_mode_for_budget(const WuBuKVFSPagerConfig *cfg,
                                            uint32_t requested, double range)
{
    double budget = pager_epsilon_floor(cfg);
    uint32_t mode = (requested <= WUBU_KVFS_PAGER_QUANT_FP16)
                        ? requested : WUBU_KVFS_PAGER_QUANT_FP16;
    for (unsigned guard = 0u; guard < 4u; guard++) {
        if (mode == WUBU_KVFS_PAGER_QUANT_FP16) return WUBU_KVFS_PAGER_QUANT_FP16;
        double levels = (double)pager_quant_levels(mode);
        if (!(levels > 0.0)) return WUBU_KVFS_PAGER_QUANT_FP16;
        double step = (range > 0.0) ? range / levels : 0.0;
        if (!isfinite(step)) {
            mode = (mode == WUBU_KVFS_PAGER_QUANT_INT4)
                       ? WUBU_KVFS_PAGER_QUANT_INT8
                       : WUBU_KVFS_PAGER_QUANT_FP16;
            continue;
        }
        if (step <= (double)FLT_MAX && (step == 0.0 || step >= budget)) return mode;
        /* Step underflows the config-derived epsilon floor -> damp the step
         * rather than escalate precision, which cannot help tiny ranges. */
        return mode;
    }
    return WUBU_KVFS_PAGER_QUANT_FP16;
}

/* ---------------- SIMD tensor codec kernels ----------------
 * Runtime-dispatched AVX2 / AVX-512 quantization kernels with a scalar
 * oracle fallback.  All arithmetic mirrors the scalar path bit-for-bit
 * (double-precision scale/offset) so the independent reference codec and
 * the oracle probes remain exact.  Loops are tiled into cache-sized blocks. */
#define PAGER_CODEC_BLOCK 512u

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))

static int pager_codec_isa(void)
{
    static _Atomic int cached = 0;
    int isa = atomic_load_explicit(&cached, memory_order_relaxed);
    if (isa != 0) return isa;
    __builtin_cpu_init();
    isa = 1;
    if (__builtin_cpu_supports("avx512f")) {
        isa = 3;
    } else if (__builtin_cpu_supports("avx2")) {
        isa = 2;
    }
    atomic_store_explicit(&cached, isa, memory_order_relaxed);
    return isa;
}

__attribute__((target("avx2")))
static void pager_quant_i32_avx2(const float *src, size_t n, double mn,
                                 double base, double levels, int32_t *out)
{
    const __m256d vmn = _mm256_set1_pd(mn);
    const __m256d vbase = _mm256_set1_pd(base);
    const __m256d vzero = _mm256_setzero_pd();
    const __m256d vlev = _mm256_set1_pd(levels);
    const __m256d vhalf = _mm256_set1_pd(0.5);
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        __m256d xd = _mm256_cvtps_pd(_mm_loadu_ps(src + i));
        __m256d rf = _mm256_div_pd(_mm256_sub_pd(xd, vmn), vbase);
        rf = _mm256_max_pd(rf, vzero);
        rf = _mm256_min_pd(rf, vlev);
        __m256d q = _mm256_floor_pd(_mm256_add_pd(rf, vhalf));
        __m128i qi = _mm256_cvttpd_epi32(q);
        _mm_storeu_si128((__m128i *)(out + i), qi);
    }
    for (; i < n; i++) {
        double rf = ((double)src[i] - mn) / base;
        if (rf < 0.0) rf = 0.0;
        if (rf > levels) rf = levels;
        out[i] = (int32_t)llround(rf);
    }
}

__attribute__((target("avx512f")))
static void pager_quant_i32_avx512(const float *src, size_t n, double mn,
                                   double base, double levels, int32_t *out)
{
    const __m512d vmn = _mm512_set1_pd(mn);
    const __m512d vbase = _mm512_set1_pd(base);
    const __m512d vzero = _mm512_setzero_pd();
    const __m512d vlev = _mm512_set1_pd(levels);
    const __m512d vhalf = _mm512_set1_pd(0.5);
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        __m512d xd = _mm512_cvtps_pd(_mm256_loadu_ps(src + i));
        __m512d rf = _mm512_div_pd(_mm512_sub_pd(xd, vmn), vbase);
        rf = _mm512_max_pd(rf, vzero);
        rf = _mm512_min_pd(rf, vlev);
        __m512d q = _mm512_floor_pd(_mm512_add_pd(rf, vhalf));
        __m256i qi = _mm512_cvttpd_epi32(q);
        _mm256_storeu_si256((__m256i *)(out + i), qi);
    }
    for (; i < n; i++) {
        double rf = ((double)src[i] - mn) / base;
        if (rf < 0.0) rf = 0.0;
        if (rf > levels) rf = levels;
        out[i] = (int32_t)llround(rf);
    }
}

__attribute__((target("avx2")))
static bool pager_dequant_i32_avx2(const int32_t *q, size_t n, double mn,
                                   double eff, float *dst)
{
    const __m256d vmn = _mm256_set1_pd(mn);
    const __m256d veff = _mm256_set1_pd(eff);
    size_t i = 0u;
    bool ok = true;
    for (; i + 4u <= n; i += 4u) {
        __m256d qd = _mm256_cvtepi32_pd(_mm_loadu_si128((const __m128i *)(q + i)));
        __m256d v = _mm256_add_pd(vmn, _mm256_mul_pd(qd, veff));
        if (_mm256_movemask_pd(_mm256_cmp_pd(v, v, _CMP_ORD_Q)) != 0xF) {
            for (size_t k = 0; k < 4u; k++) {
                double sv = mn + (double)q[i + k] * eff;
                if (!isfinite(sv)) sv = (sv < 0.0) ? -(double)FLT_MAX
                                                   : (double)FLT_MAX;
                dst[i + k] = (float)sv;
            }
            continue;
        }
        _mm_storeu_ps(dst + i, _mm256_cvtpd_ps(v));
    }
    for (; i < n; i++) {
        double v = mn + (double)q[i] * eff;
        if (!isfinite(v)) v = (v < 0.0) ? -(double)FLT_MAX : (double)FLT_MAX;
        dst[i] = (float)v;
    }
    return ok;
}

__attribute__((target("avx512f")))
static bool pager_dequant_i32_avx512(const int32_t *q, size_t n, double mn,
                                     double eff, float *dst)
{
    const __m512d vmn = _mm512_set1_pd(mn);
    const __m512d veff = _mm512_set1_pd(eff);
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        __m512d qd = _mm512_cvtepi32_pd(_mm256_loadu_si256(
            (const __m256i *)(q + i)));
        __m512d v = _mm512_add_pd(vmn, _mm512_mul_pd(qd, veff));
        if (_mm512_cmp_pd_mask(v, v, _CMP_ORD_Q) != 0xFF) {
            for (size_t k = 0; k < 8u; k++) {
                double sv = mn + (double)q[i + k] * eff;
                if (!isfinite(sv)) sv = (sv < 0.0) ? -(double)FLT_MAX
                                                   : (double)FLT_MAX;
                dst[i + k] = (float)sv;
            }
            continue;
        }
        _mm256_storeu_ps(dst + i, _mm512_cvtpd_ps(v));
    }
    for (; i < n; i++) {
        double v = mn + (double)q[i] * eff;
        if (!isfinite(v)) v = (v < 0.0) ? -(double)FLT_MAX : (double)FLT_MAX;
        dst[i] = (float)v;
    }
    return true;
}

__attribute__((target("avx2")))
static bool pager_dequant_i8_avx2(const uint8_t *src, size_t n, double mn,
                                  double eff, float *dst)
{
    const __m256d vmn = _mm256_set1_pd(mn);
    const __m256d veff = _mm256_set1_pd(eff);
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        uint32_t w;
        memcpy(&w, src + i, 4u);
        __m128i q32 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)w));
        __m256d qd = _mm256_cvtepi32_pd(q32);
        __m256d v = _mm256_add_pd(vmn, _mm256_mul_pd(qd, veff));
        if (_mm256_movemask_pd(_mm256_cmp_pd(v, v, _CMP_ORD_Q)) != 0xF) {
            for (size_t k = 0; k < 4u; k++) {
                double sv = mn + (double)src[i + k] * eff;
                if (!isfinite(sv)) sv = (sv < 0.0) ? -(double)FLT_MAX
                                                   : (double)FLT_MAX;
                dst[i + k] = (float)sv;
            }
            continue;
        }
        _mm_storeu_ps(dst + i, _mm256_cvtpd_ps(v));
    }
    for (; i < n; i++) {
        double v = mn + (double)src[i] * eff;
        if (!isfinite(v)) v = (v < 0.0) ? -(double)FLT_MAX : (double)FLT_MAX;
        dst[i] = (float)v;
    }
    return true;
}

__attribute__((target("avx512f")))
static bool pager_dequant_i8_avx512(const uint8_t *src, size_t n, double mn,
                                    double eff, float *dst)
{
    const __m512d vmn = _mm512_set1_pd(mn);
    const __m512d veff = _mm512_set1_pd(eff);
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        __m128i qb = _mm_loadl_epi64((const __m128i *)(src + i));
        __m512d qd = _mm512_cvtepi32_pd(_mm256_cvtepu8_epi32(qb));
        __m512d v = _mm512_add_pd(vmn, _mm512_mul_pd(qd, veff));
        if (_mm512_cmp_pd_mask(v, v, _CMP_ORD_Q) != 0xFF) {
            for (size_t k = 0; k < 8u; k++) {
                double sv = mn + (double)src[i + k] * eff;
                if (!isfinite(sv)) sv = (sv < 0.0) ? -(double)FLT_MAX
                                                   : (double)FLT_MAX;
                dst[i + k] = (float)sv;
            }
            continue;
        }
        _mm256_storeu_ps(dst + i, _mm512_cvtpd_ps(v));
    }
    for (; i < n; i++) {
        double v = mn + (double)src[i] * eff;
        if (!isfinite(v)) v = (v < 0.0) ? -(double)FLT_MAX : (double)FLT_MAX;
        dst[i] = (float)v;
    }
    return true;
}

#endif /* x86 SIMD */

static void pager_quant_i32_block(int isa, const float *src, size_t n,
                                  float mn, double base, double levels,
                                  int32_t *out)
{
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    if (isa >= 3) {
        pager_quant_i32_avx512(src, n, (double)mn, base, levels, out);
        return;
    }
    if (isa >= 2) {
        pager_quant_i32_avx2(src, n, (double)mn, base, levels, out);
        return;
    }
#endif
    (void)isa;
    for (size_t i = 0u; i < n; i++) {
        double rf = ((double)src[i] - (double)mn) / base;
        if (rf < 0.0) rf = 0.0;
        if (rf > levels) rf = levels;
        out[i] = (int32_t)llround(rf);
    }
}

static void pager_dequant_i8_block(int isa, const uint8_t *src, size_t n,
                                   float mn, double eff, float *dst)
{
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    if (isa >= 3) {
        pager_dequant_i8_avx512(src, n, (double)mn, eff, dst);
        return;
    }
    if (isa >= 2) {
        pager_dequant_i8_avx2(src, n, (double)mn, eff, dst);
        return;
    }
#endif
    (void)isa;
    for (size_t i = 0u; i < n; i++) {
        double v = (double)mn + (double)src[i] * eff;
        if (!isfinite(v)) v = (v < 0.0) ? -(double)FLT_MAX : (double)FLT_MAX;
        dst[i] = (float)v;
    }
}

static void pager_dequant_i32_block(int isa, const int32_t *q, size_t n,
                                    float mn, double eff, float *dst)
{
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    if (isa >= 3) {
        pager_dequant_i32_avx512(q, n, (double)mn, eff, dst);
        return;
    }
    if (isa >= 2) {
        pager_dequant_i32_avx2(q, n, (double)mn, eff, dst);
        return;
    }
#endif
    (void)isa;
    for (size_t i = 0u; i < n; i++) {
        double v = (double)mn + (double)q[i] * eff;
        if (!isfinite(v)) v = (v < 0.0) ? -(double)FLT_MAX : (double)FLT_MAX;
        dst[i] = (float)v;
    }
}

static int pager_encode_tensor(const float *src, size_t n, uint32_t quant_mode,
                               double curv_scale, float *out_min, float *out_scale,
                               uint8_t *dst)
{
    if (!out_min || !out_scale) return PAGER_EINVAL;
    if (n == 0u) {
        *out_min = 0.0f;
        *out_scale = 0.0f;
        return PAGER_OK;
    }
    if (!src || !dst) return PAGER_EINVAL;
    if (quant_mode > WUBU_KVFS_PAGER_QUANT_FP16) return PAGER_EINVAL;
    if (!isfinite(curv_scale) || curv_scale <= 0.0) return PAGER_EFINITE;
    double cs = curv_scale;
    if (quant_mode == WUBU_KVFS_PAGER_QUANT_FP16) {
        *out_min = 0.0f;
        *out_scale = 1.0f;
        const double f16_max = 65504.0; /* IEEE-754 binary16 finite ceiling */
        for (size_t i = 0; i < n; i++) {
            double x = (double)src[i];
            if (!isfinite(x)) return PAGER_EFINITE;
            if (x > f16_max) x = f16_max;
            if (x < -f16_max) x = -f16_max;
            uint16_t h = pager_f32_to_f16((float)x);
            dst[2u * i]     = (uint8_t)(h & 0xFFu);
            dst[2u * i + 1] = (uint8_t)((h >> 8) & 0xFFu);
        }
        return PAGER_OK;
    }
    /* Fuse the finite-value guard into the range reduction so the hot path
     * makes one ordered pass over the operand instead of two. */
    float mn = src[0];
    float mx = src[0];
    if (!isfinite((double)mn)) return PAGER_EFINITE;
    for (size_t i = 1; i < n; i++) {
        float v = src[i];
        if (!isfinite((double)v)) return PAGER_EFINITE;
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    /* Zero the destination first so the unused high nibble of an odd-length
     * INT4 stream is deterministic rather than stale caller memory. */
    if (quant_mode == WUBU_KVFS_PAGER_QUANT_INT4) {
        memset(dst, 0, (n + 1u) / 2u);
    } else {
        memset(dst, 0, n);
    }
    double levels = (double)pager_quant_levels(quant_mode);
    if (!(levels > 0.0)) return PAGER_EINVAL;
    double range = (double)mx - (double)mn;
    if (!isfinite(range)) return PAGER_EFINITE;
    double floor = DBL_EPSILON * (fabs((double)mn) + fabs((double)mx) + 1.0);
    double base = range / levels;
    if (base < floor) base = 0.0;
    double scale_out = (base > 0.0) ? (base / cs) : 0.0;
    if (!isfinite(scale_out)) scale_out = (double)FLT_MAX;
    if (scale_out > (double)FLT_MAX) scale_out = (double)FLT_MAX;
    *out_min = mn;
    *out_scale = (float)scale_out;
    int isa = 0;
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    isa = pager_codec_isa();
#endif
    if (quant_mode == WUBU_KVFS_PAGER_QUANT_INT8) {
        if (base > 0.0) {
            int32_t qbuf[PAGER_CODEC_BLOCK];
            for (size_t done = 0u; done < n; ) {
                size_t blk = n - done;
                if (blk > PAGER_CODEC_BLOCK) blk = PAGER_CODEC_BLOCK;
                pager_quant_i32_block(isa, src + done, blk, mn, base, levels, qbuf);
                for (size_t k = 0u; k < blk; k++) {
                    dst[done + k] = (uint8_t)qbuf[k];
                }
                done += blk;
            }
        }
    } else {
        if (base > 0.0) {
            int32_t qbuf[PAGER_CODEC_BLOCK];
            for (size_t done = 0u; done < n; ) {
                size_t blk = n - done;
                if (blk > PAGER_CODEC_BLOCK) blk = PAGER_CODEC_BLOCK;
                pager_quant_i32_block(isa, src + done, blk, mn, base, levels, qbuf);
                for (size_t k = 0u; k < blk; k++) {
                    size_t gi = done + k;
                    uint32_t q = (uint32_t)qbuf[k] & 0x0Fu;
                    if ((gi & 1u) == 0u) {
                        dst[gi / 2u] = (uint8_t)((dst[gi / 2u] & 0xF0u) | q);
                    } else {
                        dst[gi / 2u] = (uint8_t)((dst[gi / 2u] & 0x0Fu) | (q << 4));
                    }
                }
                done += blk;
            }
        }
    }
    return PAGER_OK;
}

static int pager_decode_tensor(const uint8_t *src, size_t n, uint32_t quant_mode,
                               double curv_scale, float mn, float scale, float *dst)
{
    if (n == 0u) return PAGER_OK;
    if (!src || !dst) return PAGER_EINVAL;
    if (quant_mode > WUBU_KVFS_PAGER_QUANT_FP16) return PAGER_EINVAL;
    if (!isfinite(curv_scale) || curv_scale <= 0.0) return PAGER_EFINITE;
    if (!isfinite(mn) || !isfinite(scale) || scale < 0.0f) return PAGER_ECORRUPT;
    if (quant_mode == WUBU_KVFS_PAGER_QUANT_FP16) {
        for (size_t i = 0; i < n; i++) {
            uint16_t h = (uint16_t)((uint16_t)src[2u * i] |
                                    ((uint16_t)src[2u * i + 1u] << 8));
            float v = pager_f16_to_f32(h);
            if (!isfinite(v)) return PAGER_ECORRUPT;
            dst[i] = v;
        }
        return PAGER_OK;
    }
    double eff = (double)scale * (double)curv_scale;
    if (!isfinite(eff)) return PAGER_ECORRUPT;
    int isa = 0;
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    isa = pager_codec_isa();
#endif
    if (quant_mode == WUBU_KVFS_PAGER_QUANT_INT8) {
        for (size_t done = 0u; done < n; ) {
            size_t blk = n - done;
            if (blk > PAGER_CODEC_BLOCK) blk = PAGER_CODEC_BLOCK;
            pager_dequant_i8_block(isa, src + done, blk, mn, eff, dst + done);
            done += blk;
        }
    } else {
        int32_t qbuf[PAGER_CODEC_BLOCK];
        for (size_t done = 0u; done < n; ) {
            size_t blk = n - done;
            if (blk > PAGER_CODEC_BLOCK) blk = PAGER_CODEC_BLOCK;
            for (size_t k = 0u; k < blk; k++) {
                size_t gi = done + k;
                qbuf[k] = (int32_t)((gi & 1u)
                    ? ((src[gi / 2u] >> 4) & 0x0Fu)
                    : (src[gi / 2u] & 0x0Fu));
            }
            pager_dequant_i32_block(isa, qbuf, blk, mn, eff, dst + done);
            done += blk;
        }
    }
    return PAGER_OK;
}

/* Independent brute-force reference for tensor packing.  It intentionally
 * does not call pager_quant_levels() or either production codec so drift in
 * levels, scale metadata or bit packing becomes observable. */
static uint32_t pager_ref_quant_levels(uint32_t quant_mode)
{
    if (quant_mode == WUBU_KVFS_PAGER_QUANT_INT4) return (1u << 4) - 1u;
    if (quant_mode == WUBU_KVFS_PAGER_QUANT_INT8) return (1u << 8) - 1u;
    return 0u;
}

static void pager_ref_encode_tensor(const float *src, size_t n, uint32_t quant_mode,
                                    double curv_scale, float *out_min,
                                    float *out_scale, uint8_t *dst)
{
    memset(dst, 0, quant_mode == WUBU_KVFS_PAGER_QUANT_INT4
                       ? (n + 1u) / 2u
                       : (quant_mode == WUBU_KVFS_PAGER_QUANT_INT8
                              ? n : 2u * n));
    if (n == 0u) {
        *out_min = 0.0f;
        *out_scale = 0.0f;
        return;
    }
    if (quant_mode == WUBU_KVFS_PAGER_QUANT_FP16) {
        *out_min = 0.0f;
        *out_scale = 1.0f;
        for (size_t i = 0; i < n; i++) {
            float x = src[i];
            if (x > 65504.0f) x = 65504.0f;
            if (x < -65504.0f) x = -65504.0f;
            uint16_t h = pager_f32_to_f16(x);
            dst[2u * i] = (uint8_t)(h & 0xFFu);
            dst[2u * i + 1u] = (uint8_t)(h >> 8);
        }
        return;
    }
    float mn = src[0], mx = src[0];
    for (size_t i = 1u; i < n; i++) {
        if (src[i] < mn) mn = src[i];
        if (src[i] > mx) mx = src[i];
    }
    double levels = (double)pager_ref_quant_levels(quant_mode);
    double range = (double)mx - (double)mn;
    double floor = DBL_EPSILON * (fabs((double)mn) + fabs((double)mx) + 1.0);
    double base = range / levels;
    if (base < floor) base = 0.0;
    double scale = base > 0.0 ? base / curv_scale : 0.0;
    if (!isfinite(scale) || scale > (double)FLT_MAX) scale = (double)FLT_MAX;
    *out_min = mn;
    *out_scale = (float)scale;
    for (size_t i = 0; i < n; i++) {
        uint32_t q = 0u;
        if (base > 0.0) {
            double rf = ((double)src[i] - (double)mn) / base;
            if (rf < 0.0) rf = 0.0;
            if (rf > levels) rf = levels;
            q = (uint32_t)llround(rf);
        }
        if (quant_mode == WUBU_KVFS_PAGER_QUANT_INT8) {
            dst[i] = (uint8_t)q;
        } else if ((i & 1u) == 0u) {
            dst[i / 2u] = (uint8_t)((dst[i / 2u] & 0xF0u) | (q & 0x0Fu));
        } else {
            dst[i / 2u] = (uint8_t)((dst[i / 2u] & 0x0Fu) | ((q & 0x0Fu) << 4));
        }
    }
}

static void pager_ref_decode_tensor(const uint8_t *src, size_t n,
                                    uint32_t quant_mode, double curv_scale,
                                    float mn, float scale, float *dst)
{
    if (quant_mode == WUBU_KVFS_PAGER_QUANT_FP16) {
        for (size_t i = 0; i < n; i++) {
            uint16_t h = (uint16_t)src[2u * i] |
                         (uint16_t)((uint16_t)src[2u * i + 1u] << 8);
            dst[i] = pager_f16_to_f32(h);
        }
        return;
    }
    double step = (double)scale * curv_scale;
    for (size_t i = 0; i < n; i++) {
        uint32_t q = (quant_mode == WUBU_KVFS_PAGER_QUANT_INT8)
                         ? (uint32_t)src[i]
                         : ((i & 1u) ? (uint32_t)(src[i / 2u] >> 4)
                                     : (uint32_t)(src[i / 2u] & 0x0Fu));
        dst[i] = (float)((double)mn + (double)q * step);
    }
}

/* ---------------- Header serialization ---------------- */

static void pager_pack_header(uint8_t *buf, const WuBuKVFSPagerPageHeader *h)
{
    memset(buf, 0, PAGER_HEADER_BYTES);
    memcpy(buf, h->magic, 8u);
    pager_put_u32(buf + 8u,  h->header_bytes);
    pager_put_u32(buf + 12u, h->layer_id);
    pager_put_u32(buf + 16u, h->page_idx);
    pager_put_u32(buf + 20u, h->token_count);
    pager_put_u32(buf + 24u, h->capacity_tokens);
    pager_put_u32(buf + 28u, h->d_model);
    pager_put_u32(buf + 32u, h->quant_mode);
    pager_put_u32(buf + 36u, h->data_bytes);
    pager_put_u32(buf + 40u, h->payload_bytes);
    pager_put_u32(buf + 44u, h->crc32c);
    pager_put_u32(buf + 48u, h->flags);
    pager_put_f32(buf + 52u, h->curvature);
    pager_put_f32(buf + 56u, h->curvature_scale);
    pager_put_f32(buf + 60u, h->kmin);
    pager_put_f32(buf + 64u, h->kscale);
    pager_put_f32(buf + 68u, h->vmin);
    pager_put_f32(buf + 72u, h->vscale);
    pager_put_f32(buf + 76u, h->landmark_norm2);
    pager_put_u32(buf + 80u, h->reserved);
}

static bool pager_unpack_header(const uint8_t *buf, size_t len,
                                WuBuKVFSPagerPageHeader *h)
{
    if (!buf || !h || len < PAGER_HEADER_BYTES) return false;
    memset(h, 0, sizeof(*h));
    memcpy(h->magic, buf, 8u);
    h->header_bytes     = pager_get_u32(buf + 8u);
    h->layer_id         = pager_get_u32(buf + 12u);
    h->page_idx         = pager_get_u32(buf + 16u);
    h->token_count      = pager_get_u32(buf + 20u);
    h->capacity_tokens  = pager_get_u32(buf + 24u);
    h->d_model          = pager_get_u32(buf + 28u);
    h->quant_mode       = pager_get_u32(buf + 32u);
    h->data_bytes       = pager_get_u32(buf + 36u);
    h->payload_bytes    = pager_get_u32(buf + 40u);
    h->crc32c           = pager_get_u32(buf + 44u);
    h->flags            = pager_get_u32(buf + 48u);
    h->curvature        = pager_get_f32(buf + 52u);
    h->curvature_scale  = pager_get_f32(buf + 56u);
    h->kmin             = pager_get_f32(buf + 60u);
    h->kscale           = pager_get_f32(buf + 64u);
    h->vmin             = pager_get_f32(buf + 68u);
    h->vscale           = pager_get_f32(buf + 72u);
    h->landmark_norm2   = pager_get_f32(buf + 76u);
    h->reserved         = pager_get_u32(buf + 80u);
    return true;
}

/* ---------------- Filesystem helpers ---------------- */

static int pager_mkdir_p(const char *path)
{
    if (!path || !path[0]) return -1;
    char tmp[WUBU_KVFS_PAGER_PATH_MAX];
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

static void pager_page_path(const char *dir, uint32_t layer, uint32_t page_idx,
                            char *out, size_t cap)
{
    snprintf(out, cap, "%s/page_L%04u_P%08u.wkvp", dir, layer, page_idx);
}

static void pager_page_tmp_path(const char *dir, uint32_t layer, uint32_t page_idx,
                                char *out, size_t cap)
{
    snprintf(out, cap, "%s/page_L%04u_P%08u.wkvp.tmp", dir, layer, page_idx);
}

static void pager_journal_path(const char *dir, char *out, size_t cap)
{
    snprintf(out, cap, "%s/journal.log", dir);
}

static void pager_fsync_dir(const char *dir)
{
    int fd = open(dir, O_RDONLY);
    if (fd >= 0) {
        (void)fsync(fd);
        (void)close(fd);
    }
}

static int pager_write_all(int fd, const void *buf, size_t len)
{
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0u;
    while (done < len) {
        ssize_t w = write(fd, p + done, len - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        done += (size_t)w;
    }
    return 0;
}

static int pager_rm_rf(const char *path)
{
    if (!path || !path[0]) return -1;
    struct stat st;
    if (lstat(path, &st) != 0) return (errno == ENOENT) ? 0 : -1;
    if (S_ISDIR(st.st_mode)) {
        DIR *d = opendir(path);
        if (!d) return -1;
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL) {
            if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
            char child[WUBU_KVFS_PAGER_PATH_MAX * 2u];
            snprintf(child, sizeof(child), "%s/%s", path, ent->d_name);
            if (pager_rm_rf(child) != 0) {
                (void)closedir(d);
                return -1;
            }
        }
        (void)closedir(d);
        return rmdir(path);
    }
    return unlink(path);
}

static int pager_remove_tmp_files(const char *dir, uint64_t *removed)
{
    DIR *d = opendir(dir);
    if (!d) return 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        size_t nlen = strlen(ent->d_name);
        if (nlen >= 4u && strcmp(ent->d_name + (nlen - 4u), ".tmp") == 0) {
            char path[WUBU_KVFS_PAGER_PATH_MAX * 2u];
            snprintf(path, sizeof(path), "%s/%s", dir, ent->d_name);
            if (unlink(path) == 0 && removed) (*removed)++;
        }
    }
    (void)closedir(d);
    return 0;
}

/* ---------------- File view (mmap / aligned pread) ---------------- */

typedef struct {
    uint8_t *data;
    uint8_t *owned;
    int      fd;
    void    *map;
    size_t   map_size;
    size_t   size;
    bool     mapped;
} PagerFileView;

static int pager_mincore_warm(const void *addr, size_t len)
{
    long ps = sysconf(_SC_PAGESIZE);
    if (ps <= 0) return 0;
    size_t psize = (size_t)ps;
    size_t npages = (len + psize - 1u) / psize;
    if (npages == 0u) return 1;
    unsigned char *vec = (unsigned char *)malloc(npages);
    if (!vec) return 0;
    int rc = mincore((void *)addr, npages * psize, vec);
    int all = (rc == 0);
    if (all) {
        for (size_t i = 0; i < npages; i++) {
            if ((vec[i] & 1u) == 0u) {
                all = 0;
                break;
            }
        }
    }
    free(vec);
    return all;
}

static int pager_view_open(const WuBuKVFSPagerConfig *cfg, const char *path,
                           PagerFileView *v, bool *warm)
{
    memset(v, 0, sizeof(*v));
    v->fd = -1;
    if (warm) *warm = false;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        (void)close(fd);
        return -1;
    }
    size_t size = (size_t)st.st_size;
    if (size < PAGER_HEADER_BYTES) {
        (void)close(fd);
        return -1;
    }
    if (cfg->use_mmap) {
        void *m = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (m == MAP_FAILED) {
            (void)close(fd);
            return -1;
        }
        if (cfg->use_hugepage_hint) {
            (void)madvise(m, size, MADV_HUGEPAGE);
        }
        if (warm) *warm = pager_mincore_warm(m, size) ? true : false;
        v->fd = fd;
        v->map = m;
        v->map_size = size;
        v->size = size;
        v->mapped = true;
        v->data = (uint8_t *)m;
        return 0;
    }
    uint32_t align = pager_normalize_align(cfg->io_align_bytes);
    size_t alloc = pager_align_up(size, align);
    void *buf = NULL;
    if (posix_memalign(&buf, align, alloc) != 0 || !buf) {
        (void)close(fd);
        return -1;
    }
    memset(buf, 0, alloc);
    size_t done = 0u;
    while (done < size) {
        ssize_t r = pread(fd, (uint8_t *)buf + done, size - done, (off_t)done);
        if (r < 0) {
            if (errno == EINTR) continue;
            free(buf);
            (void)close(fd);
            return -1;
        }
        if (r == 0) break;
        done += (size_t)r;
    }
    if (done != size) {
        free(buf);
        (void)close(fd);
        return -1;
    }
    v->fd = fd;
    v->owned = (uint8_t *)buf;
    v->data = (uint8_t *)buf;
    v->map_size = size;
    v->size = size;
    v->mapped = false;
    return 0;
}

static void pager_view_close(PagerFileView *v)
{
    if (!v) return;
    if (v->mapped && v->map) {
        (void)munmap(v->map, v->map_size);
    }
    if (v->owned) free(v->owned);
    if (v->fd >= 0) (void)close(v->fd);
    memset(v, 0, sizeof(*v));
    v->fd = -1;
}

/* ---------------- Pager internals ---------------- */

typedef struct {
    uint32_t cap_pages;
    uint32_t n_pages;
    uint64_t total_tokens;
    WuBuKVFSPagerPageInfo *info;
    float *landmarks;
    int8_t *landmark_q;
    float *landmark_qscale;
    bool index_valid;
    size_t index_bytes;
    uint32_t n_levels;
    uint32_t total_nodes;
    uint32_t *level_offset;
    uint32_t *level_count;
    float *node_centroids;
    uint32_t *node_child_start;
    uint32_t *node_child_count;
    uint32_t  layer_quant_mode;
    double    layer_range_max;
    _Atomic uint64_t cache_epoch;
} PagerLayer;

struct WuBuKVFSPagerLayer {
    PagerLayer l;
};

typedef enum {
    PAGER_SLOT_EMPTY    = 0u,
    PAGER_SLOT_LOADING  = 1u,
    PAGER_SLOT_RESIDENT = 2u,
    PAGER_SLOT_PREFETCH = 3u,
    PAGER_SLOT_EVICTING = 4u
} PagerSlotState;

struct WuBuKVFSPagerSlot {
    bool occupied;
    bool dirty;
    bool prefetched;
    _Atomic uint32_t state;
    _Atomic uint64_t generation;
    uint64_t cache_epoch;
    uint32_t layer;
    uint32_t page_idx;
    uint32_t token_count;
    uint64_t last_use_tick;
    uint64_t use_count;
    float curvature_scale;
    float landmark_norm2;
    float *k_buf;
    float *v_buf;
    size_t buf_elems;
    float *landmark_scratch;
    size_t landmark_cap;
    uint8_t *stage_buf[2];
    size_t stage_cap;
    uint32_t stage_next;
};

static uint32_t pager_slot_state(const WuBuKVFSPagerSlot *s)
{
    return atomic_load_explicit(&s->state, memory_order_acquire);
}

static void pager_slot_set_state(WuBuKVFSPagerSlot *s, PagerSlotState st)
{
    atomic_store_explicit(&s->state, (uint32_t)st, memory_order_release);
    (void)atomic_fetch_add_explicit(&s->generation, 1u, memory_order_acq_rel);
}

static bool pager_slot_is_resident(const WuBuKVFSPagerSlot *s)
{
    uint32_t st = pager_slot_state(s);
    return s->occupied &&
           (st == PAGER_SLOT_RESIDENT || st == PAGER_SLOT_PREFETCH);
}

static uint64_t pager_layer_epoch_load(const PagerLayer *l)
{
    return atomic_load_explicit(&l->cache_epoch, memory_order_acquire);
}

static uint64_t pager_layer_epoch_bump(PagerLayer *l)
{
    return atomic_fetch_add_explicit(&l->cache_epoch, 1u, memory_order_acq_rel) + 1u;
}

static bool pager_slot_is_current(const WuBuKVFSPager *p,
                                  const WuBuKVFSPagerSlot *s)
{
    if (!p || !p->layers || !s || !pager_slot_is_resident(s)) return false;
    if (s->layer >= p->cfg.n_layers) return false;
    return s->cache_epoch == pager_layer_epoch_load(&p->layers[s->layer].l);
}

static uint8_t *pager_slot_stage_buffer(WuBuKVFSPagerSlot *s, size_t bytes)
{
    if (!s || bytes == 0u) return NULL;
    if (s->stage_cap < bytes) {
        uint8_t *a = (uint8_t *)pager_aligned_alloc(bytes, 64u);
        uint8_t *b = (uint8_t *)pager_aligned_alloc(bytes, 64u);
        if (!a || !b) {
            free(a);
            free(b);
            return NULL;
        }
        free(s->stage_buf[0]);
        free(s->stage_buf[1]);
        s->stage_buf[0] = a;
        s->stage_buf[1] = b;
        s->stage_cap = bytes;
        s->stage_next = 0u;
    }
    uint8_t *buf = s->stage_buf[s->stage_next & 1u];
    s->stage_next = (s->stage_next + 1u) & 1u;
    memset(buf, 0, bytes);
    return buf;
}

/* Slot-owned landmark scratch: bounded per-slot memory that is reused by the
 * load and write paths instead of allocating on every page call. */
static float *pager_slot_landmark_scratch(WuBuKVFSPagerSlot *s, uint32_t d,
                                          uint32_t align)
{
    if (!s || d == 0u) return NULL;
    size_t bytes = (size_t)d * sizeof(float);
    if (s->landmark_cap < bytes) {
        float *lm = (float *)pager_aligned_alloc(bytes, align);
        if (!lm) return NULL;
        free(s->landmark_scratch);
        s->landmark_scratch = lm;
        s->landmark_cap = bytes;
    }
    memset(s->landmark_scratch, 0, bytes);
    return s->landmark_scratch;
}

static size_t pager_slot_bytes(const WuBuKVFSPager *p)
{
    return (size_t)p->cfg.page_tokens * (size_t)p->cfg.d_model * sizeof(float);
}

static const float *pager_layer_landmark(const WuBuKVFSPager *p, uint32_t layer,
                                         uint32_t page_idx)
{
    return p->layers[layer].l.landmarks +
           (size_t)page_idx * (size_t)p->cfg.d_model;
}

static float *pager_layer_landmark_mut(WuBuKVFSPager *p, uint32_t layer,
                                       uint32_t page_idx)
{
    return p->layers[layer].l.landmarks +
           (size_t)page_idx * (size_t)p->cfg.d_model;
}

static void pager_free_index(PagerLayer *l)
{
    free(l->level_offset); l->level_offset = NULL;
    free(l->level_count);  l->level_count = NULL;
    free(l->node_centroids); l->node_centroids = NULL;
    free(l->node_child_start); l->node_child_start = NULL;
    free(l->node_child_count); l->node_child_count = NULL;
    free(l->landmark_q); l->landmark_q = NULL;
    free(l->landmark_qscale); l->landmark_qscale = NULL;
    l->n_levels = 0u;
    l->total_nodes = 0u;
    l->index_bytes = 0u;
    l->index_valid = false;
}

static void pager_invalidate_index(PagerLayer *l)
{
    l->index_valid = false;
}

/* Forward declarations of internal helpers used before their definitions. */
static int pager_write_page(WuBuKVFSPager *p, WuBuKVFSPagerSlot *s);

/* Assemble a complete journal record (checksum filled before any I/O). */
static void pager_journal_pack(uint8_t rec[PAGER_JOURNAL_BYTES], uint32_t state,
                               uint32_t layer, uint32_t page_idx)
{
    memset(rec, 0, PAGER_JOURNAL_BYTES);
    memcpy(rec, PAGER_JOURNAL_MAGIC, 8u);
    pager_put_u32(rec + 8u, PAGER_JOURNAL_OP_PAGE);
    pager_put_u32(rec + 12u, state);
    pager_put_u32(rec + 16u, layer);
    pager_put_u32(rec + 20u, page_idx);
    pager_put_u32(rec + 24u, 0u);
    pager_put_u32(rec + 28u, 0u);
    uint32_t crc = wubu_kvfs_pager_crc32c(rec, PAGER_JOURNAL_BYTES);
    pager_put_u32(rec + 24u, crc);
}

/* Per-record verification covering magic, opcode, state and CRC. */
static bool pager_journal_record_valid(const uint8_t *rec, uint32_t *out_state,
                                       uint32_t *out_layer, uint32_t *out_page)
{
    if (!rec) return false;
    if (memcmp(rec, PAGER_JOURNAL_MAGIC, 8u) != 0) return false;
    if (pager_get_u32(rec + 8u) != PAGER_JOURNAL_OP_PAGE) return false;
    uint32_t state = pager_get_u32(rec + 12u);
    if (state != PAGER_JOURNAL_ST_PENDING && state != PAGER_JOURNAL_ST_COMMIT) {
        return false;
    }
    if (pager_get_u32(rec + 28u) != 0u) return false;
    uint8_t tmp[PAGER_JOURNAL_BYTES];
    memcpy(tmp, rec, PAGER_JOURNAL_BYTES);
    pager_put_u32(tmp + 24u, 0u);
    uint32_t want = wubu_kvfs_pager_crc32c(tmp, PAGER_JOURNAL_BYTES);
    if (pager_get_u32(rec + 24u) != want) return false;
    if (out_state) *out_state = state;
    if (out_layer) *out_layer = pager_get_u32(rec + 16u);
    if (out_page) *out_page = pager_get_u32(rec + 20u);
    return true;
}

static int pager_journal_append_ex(WuBuKVFSPager *p, uint32_t layer, uint32_t page_idx,
                                   uint32_t state, bool count_commit, bool defer_sync)
{
    if (!p->journal_fd || p->journal_fd < 0) return PAGER_OK;
    uint8_t rec[PAGER_JOURNAL_BYTES];
    pager_journal_pack(rec, state, layer, page_idx);
    int rc = pager_write_all(p->journal_fd, rec, sizeof(rec));
    if (rc == 0 && p->cfg.sync_on_write && !defer_sync) (void)fsync(p->journal_fd);
    if (rc == 0) {
        p->stats.journal_records++;
        if (count_commit) p->stats.journal_commits++;
    }
    return rc == 0 ? PAGER_OK : PAGER_EIO;
}

/* ---------------- Slot cache and eviction ---------------- */

static WuBuKVFSPagerSlot *pager_find_slot(WuBuKVFSPager *p, uint32_t layer,
                                          uint32_t page_idx)
{
    for (uint32_t i = 0; i < p->cfg.ram_page_budget; i++) {
        WuBuKVFSPagerSlot *s = &p->slots[i];
        for (unsigned attempt = 0u; attempt < 2u; attempt++) {
            uint64_t generation = atomic_load_explicit(&s->generation,
                                                       memory_order_acquire);
            bool matches = pager_slot_is_current(p, s) &&
                           s->layer == layer && s->page_idx == page_idx;
            uint64_t stable = atomic_load_explicit(&s->generation,
                                                   memory_order_acquire);
            if (generation != stable) continue;
            if (matches) return s;
            break;
        }
    }
    return NULL;
}

static void pager_touch_slot(WuBuKVFSPager *p, WuBuKVFSPagerSlot *s)
{
    p->tick++;
    s->last_use_tick = p->tick;
    s->use_count++;
    if (s->use_count > p->max_slot_use_count) p->max_slot_use_count = s->use_count;
    PagerLayer *l = &p->layers[s->layer].l;
    if (s->page_idx < l->cap_pages) {
        l->info[s->page_idx].use_count = s->use_count;
        l->info[s->page_idx].last_use_tick = p->tick;
    }
}

static uint32_t pager_select_victim(const WuBuKVFSPager *p, uint32_t *out_kind)
{
    uint32_t best = 0u;
    double best_score = 0.0;
    bool have = false;
    uint32_t kind = 2u;

    /* 1. Expired slots. */
    if (p->cfg.span_ticks > 0u) {
        uint64_t oldest = UINT64_MAX;
        for (uint32_t i = 0; i < p->cfg.ram_page_budget; i++) {
            const WuBuKVFSPagerSlot *s = &p->slots[i];
            if (!pager_slot_is_current(p, s)) continue;
            if (p->tick > s->last_use_tick &&
                (p->tick - s->last_use_tick) > p->cfg.span_ticks) {
                if (!have || s->last_use_tick < oldest) {
                    have = true;
                    oldest = s->last_use_tick;
                    best = i;
                    kind = 0u;
                }
            }
        }
        if (have) {
            if (out_kind) *out_kind = kind;
            return best;
        }
    }

    /* 2. Weak-slot landmark norm. */
    {
        bool found_weak = false;
        double weakest = 0.0;
        for (uint32_t i = 0; i < p->cfg.ram_page_budget; i++) {
            const WuBuKVFSPagerSlot *s = &p->slots[i];
            if (!pager_slot_is_current(p, s)) continue;
            if ((double)s->landmark_norm2 < p->cfg.norm_threshold) {
                if (!found_weak || (double)s->landmark_norm2 < weakest) {
                    found_weak = true;
                    weakest = (double)s->landmark_norm2;
                    best = i;
                    kind = 1u;
                }
            }
        }
        if (found_weak) {
            if (out_kind) *out_kind = kind;
            return best;
        }
    }

    /* 3. Weighted retention score: keep high, evict minimum. */
    double max_norm = (p->cfg.max_norm2_ratio > 1e-9) ? p->cfg.max_norm2_ratio : 1e-9;
    double max_use_log = log1p((double)p->max_slot_use_count);
    for (uint32_t i = 0; i < p->cfg.ram_page_budget; i++) {
        const WuBuKVFSPagerSlot *s = &p->slots[i];
        if (!pager_slot_is_current(p, s)) continue;
        double bn2 = (double)s->landmark_norm2 / max_norm;
        if (bn2 < 0.0) bn2 = 0.0;
        if (bn2 > 1.0) bn2 = 1.0;
        double centrality = 1.0 - bn2;
        double frequency = (max_use_log > 0.0)
                               ? log1p((double)s->use_count) / max_use_log : 0.0;
        double age = (p->tick >= s->last_use_tick)
                         ? (double)(p->tick - s->last_use_tick) : 0.0;
        double recency = exp(-p->cfg.recency_decay * age);
        const PagerLayer *l = &p->layers[s->layer].l;
        double n_pages = (l->n_pages > 0u) ? (double)l->n_pages : 1.0;
        double position = ((double)s->page_idx + 1.0) / n_pages;
        double score = p->cfg.centrality_weight * centrality +
                       p->cfg.frequency_weight  * frequency +
                       p->cfg.recency_weight    * recency +
                       p->cfg.position_weight   * position;
        if (!have || score < best_score) {
            have = true;
            best_score = score;
            best = i;
            kind = 2u;
        }
    }
    if (out_kind) *out_kind = kind;
    return best;
}

static void pager_release_slot(WuBuKVFSPager *p, WuBuKVFSPagerSlot *s)
{
    if (!s->occupied) {
        pager_slot_set_state(s, PAGER_SLOT_EMPTY);
        return;
    }
    pager_slot_set_state(s, PAGER_SLOT_EVICTING);
    if (p->stats.resident_pages > 0u) p->stats.resident_pages--;
    size_t bytes = 2u * pager_slot_bytes(p);
    if (p->stats.resident_bytes >= bytes) p->stats.resident_bytes -= bytes;
    else p->stats.resident_bytes = 0u;
    s->occupied = false;
    s->dirty = false;
    s->prefetched = false;
    s->token_count = 0u;
    s->layer = 0u;
    s->page_idx = 0u;
    s->cache_epoch = 0u;
    pager_slot_set_state(s, PAGER_SLOT_EMPTY);
}

static WuBuKVFSPagerSlot *pager_grab_slot(WuBuKVFSPager *p)
{
    for (uint32_t i = 0; i < p->cfg.ram_page_budget; i++) {
        if (!p->slots[i].occupied) {
            p->slots[i].cache_epoch = 0u;
            pager_slot_set_state(&p->slots[i], PAGER_SLOT_LOADING);
            return &p->slots[i];
        }
    }
    uint32_t kind = 2u;
    uint32_t idx = pager_select_victim(p, &kind);
    WuBuKVFSPagerSlot *v = &p->slots[idx];
    if (v->dirty) {
        if (pager_write_page(p, v) != 0) return NULL;
    }
    p->stats.evictions++;
    if (kind == 0u) p->stats.evictions_expired++;
    else if (kind == 1u) p->stats.evictions_weak++;
    else p->stats.evictions_score++;
    p->stats.forgotten_mass += (double)v->token_count;
    pager_release_slot(p, v);
    pager_slot_set_state(v, PAGER_SLOT_LOADING);
    return v;
}

static int pager_slot_ensure_buffers(WuBuKVFSPager *p, WuBuKVFSPagerSlot *s)
{
    if ((size_t)p->cfg.d_model != 0u &&
        (size_t)p->cfg.page_tokens > SIZE_MAX / (size_t)p->cfg.d_model) {
        return PAGER_ECAPACITY;
    }
    size_t elems = (size_t)p->cfg.page_tokens * (size_t)p->cfg.d_model;
    if (elems > SIZE_MAX / sizeof(float)) return PAGER_ECAPACITY;
    uint32_t align = p->cfg.io_align_bytes;
    if (s->k_buf && s->v_buf && s->landmark_scratch && s->buf_elems == elems) {
        return PAGER_OK;
    }
    float *k = (float *)pager_aligned_alloc(elems * sizeof(float), align);
    float *v = (float *)pager_aligned_alloc(elems * sizeof(float), align);
    float *lm = (float *)pager_aligned_alloc(
        (size_t)p->cfg.d_model * sizeof(float), align);
    if (!k || !v || !lm) {
        free(k);
        free(v);
        free(lm);
        return PAGER_ENOMEM;
    }
    free(s->k_buf);
    free(s->v_buf);
    free(s->landmark_scratch);
    s->k_buf = k;
    s->v_buf = v;
    s->landmark_scratch = lm;
    s->landmark_cap = (size_t)p->cfg.d_model * sizeof(float);
    s->buf_elems = elems;
    return PAGER_OK;
}

/* ---------------- Page decode / load ---------------- */

static int pager_decode_view(const WuBuKVFSPagerConfig *cfg, uint32_t layer,
                             uint32_t page_idx, const PagerFileView *v,
                             float *out_k, float *out_v, float *out_landmark,
                             WuBuKVFSPagerPageInfo *out_info, bool *crc_bad)
{
    WuBuKVFSPagerPageHeader h;
    if (!pager_unpack_header(v->data, v->size, &h)) return -1;
    if (memcmp(h.magic, WUBU_KVFS_PAGER_MAGIC, 8u) != 0 ||
        h.header_bytes != PAGER_HEADER_BYTES || h.layer_id != layer ||
        h.page_idx != page_idx || h.capacity_tokens != cfg->page_tokens ||
        h.d_model != cfg->d_model || h.token_count > cfg->page_tokens ||
        h.quant_mode > WUBU_KVFS_PAGER_QUANT_FP16) {
        if (crc_bad) *crc_bad = true;
        return -2;
    }
    if ((h.flags & ~PAGER_PAGE_FLAG_MASK) != 0u) {
        if (crc_bad) *crc_bad = true;
        return PAGER_ECORRUPT;
    }
    if ((h.flags & PAGER_PAGE_FLAG_ROW_SCALES) != 0u &&
        h.quant_mode != WUBU_KVFS_PAGER_QUANT_INT8) {
        if (crc_bad) *crc_bad = true;
        return PAGER_ECORRUPT;
    }
    size_t expect_data = pager_data_bytes_flags(h.token_count, h.d_model,
                                                h.quant_mode, h.flags);
    if ((size_t)h.data_bytes != expect_data ||
        (size_t)h.payload_bytes != expect_data + PAGER_TRAILER_BYTES) {
        if (crc_bad) *crc_bad = true;
        return PAGER_ECORRUPT;
    }
    if (v->size != PAGER_HEADER_BYTES + (size_t)h.payload_bytes) {
        if (crc_bad) *crc_bad = true;
        return PAGER_ECORRUPT;
    }
    long double scale_floor = (long double)DBL_EPSILON;
    if (!isfinite(h.curvature) || h.curvature <= 0.0f) {
        if (crc_bad) *crc_bad = true;
        return PAGER_ECORRUPT;
    }
    if (!isfinite(h.curvature_scale) || (long double)h.curvature_scale <= scale_floor ||
        (long double)h.curvature_scale > (long double)FLT_MAX) {
        if (crc_bad) *crc_bad = true;
        return PAGER_ECORRUPT;
    }
    if (!isfinite(h.kmin) || !isfinite(h.kscale) || h.kscale < 0.0f ||
        !isfinite(h.vmin) || !isfinite(h.vscale) || h.vscale < 0.0f) {
        if (crc_bad) *crc_bad = true;
        return PAGER_ECORRUPT;
    }
    if (!isfinite(h.landmark_norm2) || h.landmark_norm2 < 0.0f ||
        h.landmark_norm2 > 1.0f) {
        if (crc_bad) *crc_bad = true;
        return PAGER_ECORRUPT;
    }
    const uint8_t *payload = v->data + PAGER_HEADER_BYTES;
    uint32_t crc = wubu_kvfs_pager_crc32c(payload, (size_t)h.data_bytes);
    uint32_t trailer = pager_get_u32(payload + h.data_bytes);
    if (crc != h.crc32c || trailer != h.crc32c) {
        if (crc_bad) *crc_bad = true;
        return PAGER_ECRC;
    }

    size_t d = (size_t)h.d_model;
    const uint8_t *lm_ptr = payload;
    if (out_landmark) {
        for (size_t j = 0; j < d; j++) {
            float lmv = pager_get_f32(lm_ptr + 4u * j);
            if (!isfinite(lmv)) {
                if (crc_bad) *crc_bad = true;
                return PAGER_ECORRUPT;
            }
            out_landmark[j] = lmv;
        }
    }
    if (out_k || out_v) {
        size_t tbytes = pager_tensor_bytes(h.token_count, h.d_model, h.quant_mode);
        size_t rm_one = (size_t)h.token_count * PAGER_ROW_SCALE_BYTES;
        bool row_scales = (h.flags & PAGER_PAGE_FLAG_ROW_SCALES) != 0u;
        const uint8_t *k_meta = payload + d * sizeof(float);
        const uint8_t *v_meta = k_meta + (row_scales ? rm_one : 0u);
        const uint8_t *k_ptr = v_meta + (row_scales ? rm_one : 0u);
        const uint8_t *v_ptr = k_ptr + tbytes;
        size_t elems = (size_t)h.token_count * d;
        double cs = (double)h.curvature_scale;
        int drc = PAGER_OK;
        if (out_k) {
            if (row_scales) {
                drc = pager_decode_tensor_rows_i8(k_meta, h.token_count,
                                                  h.d_model, cs, k_ptr, out_k);
            } else {
                drc = pager_decode_tensor(k_ptr, elems, h.quant_mode, cs,
                                          h.kmin, h.kscale, out_k);
            }
            if (drc != PAGER_OK) {
                if (crc_bad) *crc_bad = true;
                return PAGER_ECORRUPT;
            }
        }
        if (out_v) {
            if (row_scales) {
                drc = pager_decode_tensor_rows_i8(v_meta, h.token_count,
                                                  h.d_model, cs, v_ptr, out_v);
            } else {
                drc = pager_decode_tensor(v_ptr, elems, h.quant_mode, cs,
                                          h.vmin, h.vscale, out_v);
            }
            if (drc != PAGER_OK) {
                if (crc_bad) *crc_bad = true;
                return PAGER_ECORRUPT;
            }
        }
    }
    if (out_info) {
        memset(out_info, 0, sizeof(*out_info));
        out_info->token_count     = h.token_count;
        out_info->quant_mode      = h.quant_mode;
        out_info->data_bytes      = h.data_bytes;
        out_info->payload_bytes   = h.payload_bytes;
        out_info->crc32c          = h.crc32c;
        out_info->curvature       = h.curvature;
        out_info->curvature_scale = h.curvature_scale;
        out_info->kmin            = h.kmin;
        out_info->kscale          = h.kscale;
        out_info->vmin            = h.vmin;
        out_info->vscale          = h.vscale;
        out_info->landmark_norm2  = h.landmark_norm2;
    }
    return 0;
}

static int pager_load_page_into_slot(WuBuKVFSPager *p, uint32_t layer,
                                     uint32_t page_idx, bool is_prefetch)
{
    uint64_t epoch = pager_layer_epoch_load(&p->layers[layer].l);
    char path[WUBU_KVFS_PAGER_PATH_MAX + 64u];
    pager_page_path(p->cfg.dir_path, layer, page_idx, path, sizeof(path));

    WuBuKVFSPagerSlot *slot = pager_grab_slot(p);
    if (!slot) return PAGER_ENOMEM;
    int brc = pager_slot_ensure_buffers(p, slot);
    if (brc != PAGER_OK) {
        pager_slot_set_state(slot, PAGER_SLOT_EMPTY);
        return brc;
    }

    PagerFileView view;
    bool warm = false;
    if (pager_view_open(&p->cfg, path, &view, &warm) != 0) {
        pager_slot_set_state(slot, PAGER_SLOT_EMPTY);
        return PAGER_EIO;
    }

    WuBuKVFSPagerPageInfo info;
    float *landmark = pager_slot_landmark_scratch(slot, p->cfg.d_model,
                                                  p->cfg.io_align_bytes);
    if (!landmark) {
        pager_view_close(&view);
        pager_slot_set_state(slot, PAGER_SLOT_EMPTY);
        return PAGER_ENOMEM;
    }
    bool crc_bad = false;
    int rc = pager_decode_view(&p->cfg, layer, page_idx, &view, slot->k_buf,
                               slot->v_buf, landmark, &info, &crc_bad);
    size_t bytes = view.size;
    pager_view_close(&view);
    if (rc != 0) {
        if (crc_bad) p->stats.crc_errors++;
        pager_slot_set_state(slot, PAGER_SLOT_EMPTY);
        return rc;
    }
    if (pager_layer_epoch_load(&p->layers[layer].l) != epoch) {
        pager_slot_set_state(slot, PAGER_SLOT_EMPTY);
        return PAGER_ESTALE;
    }

    slot->occupied = true;
    slot->dirty = false;
    slot->prefetched = is_prefetch;
    slot->cache_epoch = epoch;
    slot->layer = layer;
    slot->page_idx = page_idx;
    slot->token_count = info.token_count;
    slot->curvature_scale = info.curvature_scale;
    slot->landmark_norm2 = info.landmark_norm2;
    slot->use_count = 0u;
    slot->last_use_tick = 0u;
    pager_slot_set_state(slot, is_prefetch ? PAGER_SLOT_PREFETCH
                                           : PAGER_SLOT_RESIDENT);

    PagerLayer *l = &p->layers[layer].l;
    if (page_idx < l->cap_pages) {
        l->info[page_idx] = info;
        memcpy(l->landmarks + (size_t)page_idx * p->cfg.d_model, landmark,
               (size_t)p->cfg.d_model * sizeof(float));
    }

    p->stats.resident_pages++;
    p->stats.resident_bytes += 2u * pager_slot_bytes(p);
    p->stats.pages_read++;
    p->stats.bytes_read += bytes;
    if (is_prefetch) {
        p->stats.prefetch_issued++;
        if (warm) {
            p->stats.prefetch_hits++;
            slot->prefetched = false;
        }
    }
    pager_touch_slot(p, slot);
    return 0;
}

/* ---------------- Page write ---------------- */

/* Error-aware per-layer / per-page quantization selection.  The configured
 * mode is a precision ceiling; only strictly smaller dynamic ranges whose
 * worst-case reconstruction error stays inside the curvature-derived
 * tolerance are repacked at lower precision.  This keeps sparse, low-energy
 * pages compact (INT4) without letting high-magnitude pages dominate the
 * layer error budget. */
static double pager_page_range(const float *k, const float *v, size_t elems,
                               double *out_range)
{
    double lo = 0.0, hi = 0.0;
    bool seen = false;
    for (size_t i = 0; i < elems; i++) {
        double a = (double)k[i];
        double b = (double)v[i];
        if (!seen) {
            lo = hi = a;
            seen = true;
        } else {
            if (a < lo) lo = a;
            if (a > hi) hi = a;
        }
        if (b < lo) lo = b;
        if (b > hi) hi = b;
    }
    double range = seen ? (hi - lo) : 0.0;
    if (!isfinite(range) || range < 0.0) range = 0.0;
    if (out_range) *out_range = range;
    return range;
}

static double pager_quant_tolerance(const WuBuKVFSPagerConfig *cfg)
{
    double tol = cfg->curvature * cfg->curvature_scale_max;
    if (!isfinite(tol) || !(tol > 0.0)) tol = pager_epsilon_floor(cfg);
    return tol;
}

/* Per-layer error budget: derive the lowest precision the whole layer can
 * tolerate from the worst page range seen in that layer.  High-magnitude
 * layers therefore stay at higher precision instead of letting individual
 * low-range pages pull the entire layer down. */
static uint32_t pager_layer_mode_for_range(const WuBuKVFSPagerConfig *cfg,
                                           double layer_range)
{
    uint32_t requested = cfg->quant_mode;
    if (requested == WUBU_KVFS_PAGER_QUANT_INT4) return requested;
    if (!isfinite(layer_range) || layer_range < 0.0) return requested;
    double tol = pager_quant_tolerance(cfg);
    if (layer_range > tol) return requested;
    double levels4 = (double)pager_quant_levels(WUBU_KVFS_PAGER_QUANT_INT4);
    double levels8 = (double)pager_quant_levels(WUBU_KVFS_PAGER_QUANT_INT8);
    if (requested == WUBU_KVFS_PAGER_QUANT_FP16) {
        double err8 = layer_range / (2.0 * levels8);
        double tight = tol * (cfg->curvature_scale_min /
                              cfg->curvature_scale_max);
        if (isfinite(err8) && err8 <= tight) {
            return WUBU_KVFS_PAGER_QUANT_INT8;
        }
        return requested;
    }
    double err4 = layer_range / (2.0 * levels4);
    if (isfinite(err4) && err4 <= tol) return WUBU_KVFS_PAGER_QUANT_INT4;
    return requested;
}

static uint32_t pager_select_page_mode(const WuBuKVFSPagerConfig *cfg,
                                       PagerLayer *layer,
                                       const float *k, const float *v,
                                       size_t elems, double *out_range)
{
    double range = pager_page_range(k, v, elems, out_range);
    uint32_t requested = cfg->quant_mode;
    uint32_t mode = requested;
    double tol = pager_quant_tolerance(cfg);
    double err4 = (range > 0.0)
                      ? range / (2.0 * (double)pager_quant_levels(
                                            WUBU_KVFS_PAGER_QUANT_INT4))
                      : 0.0;
    bool repack_int4 = (range <= tol) && (err4 <= tol) && isfinite(err4);
    if (requested == WUBU_KVFS_PAGER_QUANT_INT8 && repack_int4) {
        mode = WUBU_KVFS_PAGER_QUANT_INT4;
    } else if (requested == WUBU_KVFS_PAGER_QUANT_FP16) {
        /* FP16 is kept for high-energy layers; only near-constant pages
         * whose INT8 step is well inside tolerance are packed down. */
        double err8 = (range > 0.0)
                          ? range / (2.0 * (double)pager_quant_levels(
                                                WUBU_KVFS_PAGER_QUANT_INT8))
                          : 0.0;
        double tight = tol * (cfg->curvature_scale_min /
                              cfg->curvature_scale_max);
        if (isfinite(err8) && range <= tol && err8 <= tight) {
            mode = WUBU_KVFS_PAGER_QUANT_INT8;
        }
    }
    if (layer) {
        double layer_range = (range > layer->layer_range_max)
                                 ? range : layer->layer_range_max;
        if (range > layer->layer_range_max) layer->layer_range_max = range;
        uint32_t layer_mode = pager_layer_mode_for_range(cfg, layer_range);
        layer->layer_quant_mode = layer_mode;
        /* Only FP16 layers gate on the layer-wide budget; INT8 pages still
         * pack down individually when their own page error fits. */
        if (requested == WUBU_KVFS_PAGER_QUANT_FP16 && mode < layer_mode) {
            mode = layer_mode;
        }
    }
    if (mode > requested) mode = requested;
    mode = pager_quant_mode_for_budget(cfg, mode, range);
    if (mode > requested) mode = requested;
    return mode;
}

static int pager_write_page_ex(WuBuKVFSPager *p, WuBuKVFSPagerSlot *s, bool defer_sync)
{
    if (!p) return PAGER_EINVAL;
    if (!s || !s->occupied) return PAGER_EINVAL;
    uint32_t d = p->cfg.d_model;
    uint32_t T = s->token_count;
    if (T == 0u || T > p->cfg.page_tokens) return PAGER_EINVAL;
    if (d == 0u) return PAGER_EINVAL;

    size_t elems = (size_t)T * (size_t)d;
    if (elems > SIZE_MAX / sizeof(float)) return PAGER_ECAPACITY;
    if (!pager_finite_buffer(s->k_buf, elems) ||
        !pager_finite_buffer(s->v_buf, elems)) {
        return PAGER_EFINITE;
    }
    double page_range = 0.0;
    uint32_t mode = pager_select_page_mode(&p->cfg, &p->layers[s->layer].l,
                                           s->k_buf, s->v_buf, elems,
                                           &page_range);
    if (mode > WUBU_KVFS_PAGER_QUANT_FP16) mode = p->cfg.quant_mode;
    (void)page_range;

    float *landmark = pager_slot_landmark_scratch(s, d, p->cfg.io_align_bytes);
    if (!landmark) return PAGER_ENOMEM;
    double bn2 = 0.0;
    int lrc = pager_compute_landmark(s->k_buf, T, d, &p->cfg, landmark, &bn2);
    if (lrc != PAGER_OK) {
        return lrc;
    }
    double cs = pager_curvature_scale(p->cfg.curvature, bn2,
                                      p->cfg.curvature_scale_min,
                                      p->cfg.curvature_scale_max);

    size_t lm_bytes = (size_t)d * sizeof(float);
    uint32_t page_flags = 0u;
    if (mode == WUBU_KVFS_PAGER_QUANT_INT8 &&
        pager_rows_need_scales(s->k_buf, s->v_buf, T, d)) {
        page_flags |= PAGER_PAGE_FLAG_ROW_SCALES;
    }
    size_t tbytes = pager_tensor_bytes(T, d, mode);
    if (tbytes == 0u) {
        return PAGER_ECAPACITY;
    }
    size_t rm_bytes = pager_row_meta_bytes(T, page_flags);
    if (lm_bytes > SIZE_MAX - rm_bytes) {
        return PAGER_ECAPACITY;
    }
    if (tbytes > (SIZE_MAX - lm_bytes - rm_bytes - PAGER_TRAILER_BYTES) / 2u) {
        return PAGER_ECAPACITY;
    }
    size_t data_bytes = lm_bytes + rm_bytes + 2u * tbytes;
    size_t payload_bytes = data_bytes + PAGER_TRAILER_BYTES;
    if (payload_bytes > UINT32_MAX) {
        return PAGER_ECAPACITY;
    }

    uint8_t *payload = pager_slot_stage_buffer(s, payload_bytes);
    if (!payload) {
        return PAGER_ENOMEM;
    }
    for (uint32_t j = 0; j < d; j++) pager_put_f32(payload + 4u * j, landmark[j]);

    float kmin = 0.0f, kscale = 0.0f, vmin = 0.0f, vscale = 0.0f;
    int erc = PAGER_OK;
    if (page_flags & PAGER_PAGE_FLAG_ROW_SCALES) {
        size_t meta_one = (size_t)T * PAGER_ROW_SCALE_BYTES;
        uint8_t *k_meta = payload + lm_bytes;
        uint8_t *v_meta = k_meta + meta_one;
        uint8_t *k_data = v_meta + meta_one;
        uint8_t *v_data = k_data + tbytes;
        erc = pager_encode_tensor_rows_i8(s->k_buf, T, d, cs, &kmin, &kscale,
                                          k_meta, k_data);
        if (erc == PAGER_OK) {
            erc = pager_encode_tensor_rows_i8(s->v_buf, T, d, cs, &vmin,
                                              &vscale, v_meta, v_data);
        }
    } else {
        erc = pager_encode_tensor(s->k_buf, elems, mode, cs, &kmin, &kscale,
                                  payload + lm_bytes);
        if (erc == PAGER_OK) {
            erc = pager_encode_tensor(s->v_buf, elems, mode, cs, &vmin, &vscale,
                                      payload + lm_bytes + tbytes);
        }
    }
    if (erc != PAGER_OK) {
        return erc;
    }
    uint32_t crc = wubu_kvfs_pager_crc32c(payload, data_bytes);
    pager_put_u32(payload + data_bytes, crc);

    WuBuKVFSPagerPageHeader h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, WUBU_KVFS_PAGER_MAGIC, 8u);
    h.header_bytes    = PAGER_HEADER_BYTES;
    h.layer_id        = s->layer;
    h.page_idx        = s->page_idx;
    h.token_count     = T;
    h.capacity_tokens = p->cfg.page_tokens;
    h.d_model         = d;
    h.quant_mode      = mode;
    h.data_bytes      = (uint32_t)data_bytes;
    h.payload_bytes   = (uint32_t)payload_bytes;
    h.crc32c          = crc;
    h.flags           = page_flags;
    h.curvature       = (float)p->cfg.curvature;
    h.curvature_scale = (float)cs;
    h.kmin = kmin;
    h.kscale = kscale;
    h.vmin = vmin;
    h.vscale = vscale;
    h.landmark_norm2 = (float)bn2;
    h.reserved = 0u;

    uint8_t hbuf[PAGER_HEADER_BYTES];
    pager_pack_header(hbuf, &h);

    char path[WUBU_KVFS_PAGER_PATH_MAX + 64u];
    char tmp[WUBU_KVFS_PAGER_PATH_MAX + 64u];
    pager_page_path(p->cfg.dir_path, s->layer, s->page_idx, path, sizeof(path));
    pager_page_tmp_path(p->cfg.dir_path, s->layer, s->page_idx, tmp, sizeof(tmp));

    if (p->cfg.journal_enabled) {
        if (pager_journal_append_ex(p, s->layer, s->page_idx,
                                    PAGER_JOURNAL_ST_PENDING, false,
                                    defer_sync) != PAGER_OK) {
            return PAGER_EIO;
        }
    }

    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        return PAGER_EIO;
    }
    int rc = pager_write_all(fd, hbuf, sizeof(hbuf));
    if (rc == 0) rc = pager_write_all(fd, payload, payload_bytes);
    if (rc == 0 && p->cfg.sync_on_write) (void)fsync(fd);
    (void)close(fd);
    if (rc != 0) {
        (void)unlink(tmp);
        return PAGER_EIO;
    }
    if (rename(tmp, path) != 0) {
        (void)unlink(tmp);
        return PAGER_EIO;
    }
    if (p->cfg.sync_on_write && !defer_sync) pager_fsync_dir(p->cfg.dir_path);

    if (p->cfg.journal_enabled) {
        int jrc = pager_journal_append_ex(p, s->layer, s->page_idx,
                                          PAGER_JOURNAL_ST_COMMIT, true,
                                          defer_sync);
        if (jrc != PAGER_OK) {
            return PAGER_EIO;
        }
    }

    PagerLayer *l = &p->layers[s->layer].l;
    if (s->page_idx < l->cap_pages) {
        WuBuKVFSPagerPageInfo *pi = &l->info[s->page_idx];
        pi->token_count     = T;
        pi->quant_mode      = mode;
        pi->data_bytes      = (uint32_t)data_bytes;
        pi->payload_bytes   = (uint32_t)payload_bytes;
        pi->crc32c          = crc;
        pi->curvature       = h.curvature;
        pi->curvature_scale = h.curvature_scale;
        pi->kmin = kmin;
        pi->kscale = kscale;
        pi->vmin = vmin;
        pi->vscale = vscale;
        pi->landmark_norm2 = h.landmark_norm2;
        pi->use_count = s->use_count;
        pi->last_use_tick = s->last_use_tick;
        memcpy(l->landmarks + (size_t)s->page_idx * d, landmark,
               (size_t)d * sizeof(float));
    }
    s->curvature_scale = (float)cs;
    s->landmark_norm2 = (float)bn2;
    s->dirty = false;
    pager_invalidate_index(l);
    p->stats.pages_written++;
    p->stats.bytes_written += (uint64_t)PAGER_HEADER_BYTES + (uint64_t)payload_bytes;

    return PAGER_OK;
}

static int pager_write_page(WuBuKVFSPager *p, WuBuKVFSPagerSlot *s)
{
    return pager_write_page_ex(p, s, false);
}

/* ---------------- Public config / lifecycle ---------------- */

void wubu_kvfs_pager_default_config(WuBuKVFSPagerConfig *cfg,
                                    uint32_t n_layers, uint32_t d_model)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    snprintf(cfg->dir_path, sizeof(cfg->dir_path), "/tmp/wubu_kvfs_pager");
    cfg->n_layers               = (n_layers > 0u) ? n_layers : 1u;
    cfg->d_model                = (d_model > 0u) ? d_model : 64u;
    cfg->page_tokens            = 256u;
    cfg->max_ctx                = WUBU_KVFS_PAGER_MAX_CTX;
    cfg->max_gen                = WUBU_KVFS_PAGER_MAX_GEN;
    cfg->ram_page_budget        = 16u;
    cfg->output_ring_slots      = 1024u;
    cfg->prefetch_depth         = 2u;
    cfg->io_align_bytes         = 4096u;
    cfg->quant_mode             = WUBU_KVFS_PAGER_QUANT_INT8;
    cfg->top_k                  = 8u;
    cfg->search_beam            = 4u;
    cfg->index_fanout           = 8u;
    cfg->curvature              = 0.1;
    cfg->max_norm2_ratio        = 0.96;
    cfg->curvature_scale_min    = 0.25;
    cfg->curvature_scale_max    = 4.0;
    cfg->recency_decay          = 0.01;
    cfg->centrality_weight      = 0.40;
    cfg->frequency_weight       = 0.30;
    cfg->recency_weight         = 0.20;
    cfg->position_weight        = 0.10;
    cfg->norm_threshold         = 0.05;
    cfg->span_ticks             = 0u;
    cfg->retrieval_recency_weight = 0.05;
    cfg->use_mmap               = true;
    cfg->use_hugepage_hint      = true;
    cfg->journal_enabled        = true;
    cfg->sync_on_write          = true;
    cfg->recover_on_open        = true;
}

static int pager_validate_config(const WuBuKVFSPagerConfig *cfg)
{
    if (!cfg) return PAGER_EINVAL;
    if (!cfg->dir_path[0]) return PAGER_EINVAL;
    if (cfg->n_layers == 0u || cfg->d_model == 0u || cfg->page_tokens == 0u) {
        return PAGER_EINVAL;
    }
    if (cfg->max_ctx == 0u || cfg->max_ctx > WUBU_KVFS_PAGER_MAX_CTX) {
        return PAGER_ECAPACITY;
    }
    if (cfg->max_gen == 0u || cfg->max_gen > WUBU_KVFS_PAGER_MAX_GEN) {
        return PAGER_ECAPACITY;
    }
    if (cfg->ram_page_budget == 0u || cfg->output_ring_slots == 0u) {
        return PAGER_ECAPACITY;
    }
    if (cfg->quant_mode > WUBU_KVFS_PAGER_QUANT_FP16) return PAGER_EINVAL;
    if (!isfinite(cfg->curvature) || !(cfg->curvature > 0.0)) return PAGER_EFINITE;
    if (!isfinite(cfg->max_norm2_ratio) || !(cfg->max_norm2_ratio > 0.0) ||
        !(cfg->max_norm2_ratio < 1.0)) {
        return PAGER_EFINITE;
    }
    if (!isfinite(cfg->curvature_scale_min) || !isfinite(cfg->curvature_scale_max) ||
        !(cfg->curvature_scale_min > 0.0) ||
        !(cfg->curvature_scale_max >= cfg->curvature_scale_min)) {
        return PAGER_EFINITE;
    }
    if (!isfinite(cfg->recency_decay) || cfg->recency_decay < 0.0) return PAGER_EFINITE;
    if (!isfinite(cfg->centrality_weight) || !isfinite(cfg->frequency_weight) ||
        !isfinite(cfg->recency_weight) || !isfinite(cfg->position_weight) ||
        !isfinite(cfg->norm_threshold) || !isfinite(cfg->retrieval_recency_weight)) {
        return PAGER_EFINITE;
    }
    if (cfg->index_fanout < 2u) return PAGER_EINVAL;
    if (cfg->top_k == 0u || cfg->search_beam == 0u) return PAGER_EINVAL;
    return PAGER_OK;
}

/* ---------------- Config fingerprint + CLI overrides ----------------
 * Every pager threshold is a configurable WuBuConfig-style field; there are
 * no literal policy constants in the open/scan/recover/append/index/retrieve/
 * prefetch/compact/cache path.  A "--kvfs-pager-*" flag overrides one field,
 * the resulting config is range validated, and the FNV-1a fingerprint below
 * changes whenever any override changes behaviour. */

static void pager_fp_mix(uint64_t *h, const void *data, size_t len)
{
    const uint8_t *b = (const uint8_t *)data;
    for (size_t i = 0u; i < len; i++) {
        *h ^= (uint64_t)b[i];
        *h *= 1099511628211ULL;
    }
}

static void pager_fp_f64(uint64_t *h, double v)
{
    uint64_t bits = 0u;
    memcpy(&bits, &v, sizeof(bits));
    pager_fp_mix(h, &bits, sizeof(bits));
}

static uint64_t pager_config_fingerprint(const WuBuKVFSPagerConfig *cfg)
{
    uint64_t h = 14695981039346656037ULL;
    if (!cfg) return h;
    const uint32_t u32s[] = {
        cfg->n_layers, cfg->d_model, cfg->page_tokens, cfg->max_ctx,
        cfg->max_gen, cfg->ram_page_budget, cfg->output_ring_slots,
        cfg->prefetch_depth, cfg->io_align_bytes, cfg->quant_mode, cfg->top_k,
        cfg->search_beam, cfg->index_fanout
    };
    for (size_t i = 0u; i < sizeof(u32s) / sizeof(u32s[0]); i++) {
        pager_fp_mix(&h, &u32s[i], sizeof(u32s[i]));
    }
    const uint64_t span = cfg->span_ticks;
    pager_fp_mix(&h, &span, sizeof(span));
    const double f64s[] = {
        cfg->curvature, cfg->max_norm2_ratio, cfg->curvature_scale_min,
        cfg->curvature_scale_max, cfg->recency_decay, cfg->centrality_weight,
        cfg->frequency_weight, cfg->recency_weight, cfg->position_weight,
        cfg->norm_threshold, cfg->retrieval_recency_weight
    };
    for (size_t i = 0u; i < sizeof(f64s) / sizeof(f64s[0]); i++) {
        pager_fp_f64(&h, f64s[i]);
    }
    const uint8_t flags[] = {
        (uint8_t)(cfg->use_mmap ? 1u : 0u),
        (uint8_t)(cfg->use_hugepage_hint ? 1u : 0u),
        (uint8_t)(cfg->journal_enabled ? 1u : 0u),
        (uint8_t)(cfg->sync_on_write ? 1u : 0u),
        (uint8_t)(cfg->recover_on_open ? 1u : 0u)
    };
    pager_fp_mix(&h, flags, sizeof(flags));
    return h;
}

static bool pager_cli_parse_u32(const char *s, uint32_t *out)
{
    if (!s || !*s || !out) return false;
    char *end = NULL;
    errno = 0;
    unsigned long v = strtoul(s, &end, 10);
    if (errno != 0 || !end || *end != '\0' || v > UINT32_MAX) return false;
    *out = (uint32_t)v;
    return true;
}

static bool pager_cli_parse_f64(const char *s, double *out)
{
    if (!s || !*s || !out) return false;
    char *end = NULL;
    errno = 0;
    double v = strtod(s, &end);
    if (errno != 0 || !end || *end != '\0' || !isfinite(v)) return false;
    *out = v;
    return true;
}

static int pager_config_apply_cli(WuBuKVFSPagerConfig *cfg, const char *arg)
{
    static const char prefix[] = "--kvfs-pager-";
    const size_t plen = sizeof(prefix) - 1u;
    if (!cfg || !arg) return PAGER_EINVAL;
    if (strncmp(arg, prefix, plen) != 0) return PAGER_EINVAL;
    const char *body = arg + plen;
    const char *eq = strchr(body, '=');
    if (!eq || eq == body) return PAGER_EINVAL;
    size_t klen = (size_t)(eq - body);
    const char *val = eq + 1;
    WuBuKVFSPagerConfig next = *cfg;
    uint32_t u = 0u;
    double d = 0.0;

#define PAGER_CLI_KEY(name) \
    (klen == sizeof(name) - 1u && memcmp(body, name, klen) == 0)
    if (PAGER_CLI_KEY("quant")) {
        if (strcmp(val, "int4") == 0) {
            next.quant_mode = WUBU_KVFS_PAGER_QUANT_INT4;
        } else if (strcmp(val, "int8") == 0) {
            next.quant_mode = WUBU_KVFS_PAGER_QUANT_INT8;
        } else if (strcmp(val, "fp16") == 0) {
            next.quant_mode = WUBU_KVFS_PAGER_QUANT_FP16;
        } else if (pager_cli_parse_u32(val, &u) &&
                   u <= WUBU_KVFS_PAGER_QUANT_FP16) {
            next.quant_mode = u;
        } else {
            return PAGER_EINVAL;
        }
    } else if (PAGER_CLI_KEY("page-tokens")) {
        if (!pager_cli_parse_u32(val, &u) || u == 0u) return PAGER_EINVAL;
        next.page_tokens = u;
    } else if (PAGER_CLI_KEY("ram-pages")) {
        if (!pager_cli_parse_u32(val, &u) || u == 0u) return PAGER_EINVAL;
        next.ram_page_budget = u;
    } else if (PAGER_CLI_KEY("output-slots")) {
        if (!pager_cli_parse_u32(val, &u) || u == 0u) return PAGER_EINVAL;
        next.output_ring_slots = u;
    } else if (PAGER_CLI_KEY("prefetch")) {
        if (!pager_cli_parse_u32(val, &u) || u > 64u) return PAGER_EINVAL;
        next.prefetch_depth = u;
    } else if (PAGER_CLI_KEY("top-k")) {
        if (!pager_cli_parse_u32(val, &u) || u == 0u) return PAGER_EINVAL;
        next.top_k = u;
    } else if (PAGER_CLI_KEY("beam")) {
        if (!pager_cli_parse_u32(val, &u) || u == 0u) return PAGER_EINVAL;
        next.search_beam = u;
    } else if (PAGER_CLI_KEY("fanout")) {
        if (!pager_cli_parse_u32(val, &u) || u < 2u) return PAGER_EINVAL;
        next.index_fanout = u;
    } else if (PAGER_CLI_KEY("max-ctx")) {
        if (!pager_cli_parse_u32(val, &u) || u == 0u ||
            u > WUBU_KVFS_PAGER_MAX_CTX) {
            return PAGER_EINVAL;
        }
        next.max_ctx = u;
    } else if (PAGER_CLI_KEY("max-gen")) {
        if (!pager_cli_parse_u32(val, &u) || u == 0u ||
            u > WUBU_KVFS_PAGER_MAX_GEN) {
            return PAGER_EINVAL;
        }
        next.max_gen = u;
    } else if (PAGER_CLI_KEY("curvature")) {
        if (!pager_cli_parse_f64(val, &d) || !(d > 0.0)) return PAGER_EINVAL;
        next.curvature = d;
    } else if (PAGER_CLI_KEY("max-norm2-ratio")) {
        if (!pager_cli_parse_f64(val, &d) || !(d > 0.0) || !(d < 1.0)) {
            return PAGER_EINVAL;
        }
        next.max_norm2_ratio = d;
    } else if (PAGER_CLI_KEY("curv-scale-min")) {
        if (!pager_cli_parse_f64(val, &d) || !(d > 0.0)) return PAGER_EINVAL;
        next.curvature_scale_min = d;
    } else if (PAGER_CLI_KEY("curv-scale-max")) {
        if (!pager_cli_parse_f64(val, &d) || !(d > 0.0)) return PAGER_EINVAL;
        next.curvature_scale_max = d;
    } else if (PAGER_CLI_KEY("recency-decay")) {
        if (!pager_cli_parse_f64(val, &d) || d < 0.0) return PAGER_EINVAL;
        next.recency_decay = d;
    } else if (PAGER_CLI_KEY("journal")) {
        if (!pager_cli_parse_u32(val, &u) || u > 1u) return PAGER_EINVAL;
        next.journal_enabled = (u != 0u);
    } else if (PAGER_CLI_KEY("sync")) {
        if (!pager_cli_parse_u32(val, &u) || u > 1u) return PAGER_EINVAL;
        next.sync_on_write = (u != 0u);
    } else if (PAGER_CLI_KEY("recover")) {
        if (!pager_cli_parse_u32(val, &u) || u > 1u) return PAGER_EINVAL;
        next.recover_on_open = (u != 0u);
    } else {
        return PAGER_EINVAL;
    }
#undef PAGER_CLI_KEY
    if (pager_validate_config(&next) != PAGER_OK) return PAGER_EINVAL;
    *cfg = next;
    return PAGER_OK;
}

/* ---------------- CRC checkpoint section ----------------
 * A self-describing checkpoint manifest (`checkpoint.wkvfc`) serializes the
 * config fingerprint plus per-page metadata and payload CRC32C.  It is written
 * atomically after a flush and replay-verified against the on-disk page files
 * during scan; corrupt manifests are quarantined rather than trusted. */

#define PAGER_CHECKPOINT_MAGIC        "WKVFMANI"
#define PAGER_CHECKPOINT_HEADER_BYTES 48u
#define PAGER_CHECKPOINT_ENTRY_BYTES  56u
#define PAGER_CHECKPOINT_CRC_BYTES    4u
#define PAGER_CHECKPOINT_MAX_BYTES    (64u * 1024u * 1024u)

static void pager_checkpoint_path(const char *dir, char *out, size_t cap)
{
    snprintf(out, cap, "%s/checkpoint.wkvfc", dir);
}

static void pager_checkpoint_quarantine(const char *dir)
{
    char path[WUBU_KVFS_PAGER_PATH_MAX + 64u];
    char qpath[WUBU_KVFS_PAGER_PATH_MAX + 96u];
    pager_checkpoint_path(dir, path, sizeof(path));
    snprintf(qpath, sizeof(qpath), "%s/checkpoint.wkvfc.quarantine", dir);
    (void)rename(path, qpath);
}

static int pager_checkpoint_write(WuBuKVFSPager *p)
{
    if (!p || !p->opened || !p->layers) return PAGER_EINVAL;
    uint32_t page_count = 0u;
    for (uint32_t l = 0u; l < p->cfg.n_layers; l++) {
        const PagerLayer *pl = &p->layers[l].l;
        if (!pl->info) continue;
        for (uint32_t i = 0u; i < pl->n_pages; i++) {
            if (pl->info[i].token_count > 0u) page_count++;
        }
    }
    if (page_count == 0u) return PAGER_OK;
    size_t body = PAGER_CHECKPOINT_HEADER_BYTES +
                  (size_t)page_count * PAGER_CHECKPOINT_ENTRY_BYTES;
    if (body > PAGER_CHECKPOINT_MAX_BYTES) return PAGER_ECAPACITY;
    size_t total = body + PAGER_CHECKPOINT_CRC_BYTES;
    uint8_t *buf = (uint8_t *)calloc(1u, total);
    if (!buf) return PAGER_ENOMEM;

    memcpy(buf, PAGER_CHECKPOINT_MAGIC, 8u);
    pager_put_u32(buf + 8u, PAGER_CHECKPOINT_HEADER_BYTES);
    pager_put_u32(buf + 12u, 0u);
    pager_put_u32(buf + 16u, p->cfg.n_layers);
    pager_put_u32(buf + 20u, p->cfg.d_model);
    pager_put_u32(buf + 24u, p->cfg.page_tokens);
    pager_put_u32(buf + 28u, page_count);
    uint64_t fp = pager_config_fingerprint(&p->cfg);
    pager_put_u32(buf + 32u, (uint32_t)(fp & 0xFFFFFFFFu));
    pager_put_u32(buf + 36u, (uint32_t)(fp >> 32));
    pager_put_u32(buf + 40u, p->cfg.quant_mode);
    pager_put_u32(buf + 44u, 0u);

    size_t off = PAGER_CHECKPOINT_HEADER_BYTES;
    for (uint32_t l = 0u; l < p->cfg.n_layers; l++) {
        const PagerLayer *pl = &p->layers[l].l;
        if (!pl->info) continue;
        for (uint32_t i = 0u; i < pl->n_pages; i++) {
            const WuBuKVFSPagerPageInfo *pi = &pl->info[i];
            if (pi->token_count == 0u) continue;
            uint8_t *e = buf + off;
            pager_put_u32(e + 0u, l);
            pager_put_u32(e + 4u, i);
            pager_put_u32(e + 8u, pi->token_count);
            pager_put_u32(e + 12u, pi->quant_mode);
            pager_put_u32(e + 16u, pi->data_bytes);
            pager_put_u32(e + 20u, pi->payload_bytes);
            pager_put_f32(e + 24u, pi->kmin);
            pager_put_f32(e + 28u, pi->kscale);
            pager_put_f32(e + 32u, pi->vmin);
            pager_put_f32(e + 36u, pi->vscale);
            pager_put_f32(e + 40u, pi->curvature_scale);
            pager_put_f32(e + 44u, pi->landmark_norm2);
            pager_put_u32(e + 48u, pi->crc32c);
            pager_put_u32(e + 52u, 0u);
            off += PAGER_CHECKPOINT_ENTRY_BYTES;
        }
    }
    uint32_t crc = wubu_kvfs_pager_crc32c(buf, body);
    pager_put_u32(buf + body, crc);

    char path[WUBU_KVFS_PAGER_PATH_MAX + 64u];
    char tmp[WUBU_KVFS_PAGER_PATH_MAX + 80u];
    pager_checkpoint_path(p->cfg.dir_path, path, sizeof(path));
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    int rc = (fd >= 0) ? pager_write_all(fd, buf, total) : -1;
    if (fd >= 0 && rc == 0 && p->cfg.sync_on_write) (void)fsync(fd);
    if (fd >= 0) (void)close(fd);
    if (rc == 0 && rename(tmp, path) != 0) rc = -1;
    if (rc != 0) (void)unlink(tmp);
    free(buf);
    return (rc == 0) ? PAGER_OK : PAGER_EIO;
}

/* Replay verification of the checkpoint against committed page files.  The
 * manifest CRC is checked first, then every entry's payload CRC/size/quant
 * metadata is matched to the page header on disk.  Returns PAGER_EBOUNDS when
 * no checkpoint exists. */
static int pager_checkpoint_verify(const WuBuKVFSPagerConfig *cfg,
                                   uint32_t *out_entries)
{
    if (!cfg) return PAGER_EINVAL;
    if (out_entries) *out_entries = 0u;
    char path[WUBU_KVFS_PAGER_PATH_MAX + 64u];
    pager_checkpoint_path(cfg->dir_path, path, sizeof(path));
    int fd = open(path, O_RDONLY);
    if (fd < 0) return PAGER_EBOUNDS;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)PAGER_CHECKPOINT_HEADER_BYTES ||
        (uint64_t)st.st_size > (uint64_t)PAGER_CHECKPOINT_MAX_BYTES) {
        (void)close(fd);
        pager_checkpoint_quarantine(cfg->dir_path);
        return PAGER_ECORRUPT;
    }
    size_t size = (size_t)st.st_size;
    uint8_t *buf = (uint8_t *)malloc(size);
    if (!buf) {
        (void)close(fd);
        return PAGER_ENOMEM;
    }
    size_t got = 0u;
    while (got < size) {
        ssize_t r = read(fd, buf + got, size - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (r == 0) break;
        got += (size_t)r;
    }
    (void)close(fd);
    if (got != size || memcmp(buf, PAGER_CHECKPOINT_MAGIC, 8u) != 0) {
        free(buf);
        pager_checkpoint_quarantine(cfg->dir_path);
        return PAGER_ECORRUPT;
    }
    uint32_t hdr_bytes = pager_get_u32(buf + 8u);
    uint32_t n_layers = pager_get_u32(buf + 16u);
    uint32_t d_model = pager_get_u32(buf + 20u);
    uint32_t page_tokens = pager_get_u32(buf + 24u);
    uint32_t page_count = pager_get_u32(buf + 28u);
    uint64_t fp_lo = (uint64_t)pager_get_u32(buf + 32u);
    uint64_t fp_hi = (uint64_t)pager_get_u32(buf + 36u);
    uint32_t quant_mode = pager_get_u32(buf + 40u);
    if (hdr_bytes != PAGER_CHECKPOINT_HEADER_BYTES ||
        n_layers != cfg->n_layers || d_model != cfg->d_model ||
        page_tokens != cfg->page_tokens ||
        quant_mode != cfg->quant_mode) {
        free(buf);
        return PAGER_ECORRUPT;
    }
    uint64_t want_fp = pager_config_fingerprint(cfg);
    if (fp_lo != (want_fp & 0xFFFFFFFFu) || fp_hi != (want_fp >> 32)) {
        free(buf);
        return PAGER_ECORRUPT;
    }
    if (page_count == 0u ||
        (size_t)page_count > (SIZE_MAX - hdr_bytes) / PAGER_CHECKPOINT_ENTRY_BYTES) {
        free(buf);
        pager_checkpoint_quarantine(cfg->dir_path);
        return PAGER_ECORRUPT;
    }
    size_t body = hdr_bytes +
                  (size_t)page_count * PAGER_CHECKPOINT_ENTRY_BYTES;
    if (size != body + PAGER_CHECKPOINT_CRC_BYTES) {
        free(buf);
        pager_checkpoint_quarantine(cfg->dir_path);
        return PAGER_ECORRUPT;
    }
    uint32_t want_crc = wubu_kvfs_pager_crc32c(buf, body);
    if (pager_get_u32(buf + body) != want_crc) {
        free(buf);
        pager_checkpoint_quarantine(cfg->dir_path);
        return PAGER_ECRC;
    }
    for (uint32_t i = 0u; i < page_count; i++) {
        const uint8_t *e = buf + hdr_bytes + (size_t)i * PAGER_CHECKPOINT_ENTRY_BYTES;
        uint32_t layer = pager_get_u32(e + 0u);
        uint32_t page_idx = pager_get_u32(e + 4u);
        uint32_t tokens = pager_get_u32(e + 8u);
        uint32_t qmode = pager_get_u32(e + 12u);
        uint32_t data_bytes = pager_get_u32(e + 16u);
        uint32_t crc = pager_get_u32(e + 48u);
        char ppath[WUBU_KVFS_PAGER_PATH_MAX + 64u];
        pager_page_path(cfg->dir_path, layer, page_idx, ppath, sizeof(ppath));
        PagerFileView view;
        if (pager_view_open(cfg, ppath, &view, NULL) != 0) {
            free(buf);
            pager_checkpoint_quarantine(cfg->dir_path);
            return PAGER_ECORRUPT;
        }
        WuBuKVFSPagerPageHeader h;
        bool ok = pager_unpack_header(view.data, view.size, &h) &&
                  memcmp(h.magic, WUBU_KVFS_PAGER_MAGIC, 8u) == 0 &&
                  h.layer_id == layer && h.page_idx == page_idx &&
                  h.token_count == tokens && h.quant_mode == qmode &&
                  h.data_bytes == data_bytes && h.crc32c == crc;
        if (ok) {
            const uint8_t *payload = view.data + PAGER_HEADER_BYTES;
            uint64_t need = (uint64_t)PAGER_HEADER_BYTES +
                            (uint64_t)h.data_bytes + 4u;
            if ((uint64_t)view.size < need) {
                ok = false;
            } else {
                uint32_t pcr = wubu_kvfs_pager_crc32c(payload,
                                                      (size_t)h.data_bytes);
                ok = (pcr == h.crc32c &&
                      pager_get_u32(payload + h.data_bytes) == h.crc32c);
            }
        }
        pager_view_close(&view);
        if (!ok) {
            free(buf);
            pager_checkpoint_quarantine(cfg->dir_path);
            return PAGER_ECORRUPT;
        }
    }
    free(buf);
    if (out_entries) *out_entries = page_count;
    return PAGER_OK;
}

/* All thresholds come from cfg (WuBuConfig-style fields, overridable with
 * --kvfs-pager-* flags); open validates ranges before touching disk and
 * loads the quantized (INT4/INT8/FP16) page metadata from any existing files. */
int wubu_kvfs_pager_open(WuBuKVFSPager *p, const WuBuKVFSPagerConfig *cfg)
{
    if (!p || !cfg) return PAGER_EINVAL;
    memset(p, 0, sizeof(*p));
    p->journal_fd = -1;
    if (pager_validate_config(cfg) != PAGER_OK) return PAGER_EINVAL;
    p->cfg = *cfg;
    if (p->cfg.prefetch_depth > 64u) p->cfg.prefetch_depth = 64u;
    p->cfg.io_align_bytes = pager_normalize_align(p->cfg.io_align_bytes);
    if (pager_mkdir_p(p->cfg.dir_path) != 0) return PAGER_EIO;

    p->layers = (WuBuKVFSPagerLayer *)calloc(p->cfg.n_layers,
                                             sizeof(WuBuKVFSPagerLayer));
    p->slots = (WuBuKVFSPagerSlot *)calloc(p->cfg.ram_page_budget,
                                           sizeof(WuBuKVFSPagerSlot));
    p->output_ring_capacity = p->cfg.output_ring_slots;
    p->output_ring = (uint32_t *)calloc(p->output_ring_capacity, sizeof(uint32_t));
    if (!p->layers || !p->slots || !p->output_ring) {
        free(p->layers);
        free(p->slots);
        free(p->output_ring);
        p->layers = NULL;
        p->slots = NULL;
        p->output_ring = NULL;
        return PAGER_ENOMEM;
    }
    for (uint32_t i = 0; i < p->cfg.ram_page_budget; i++) {
        pager_slot_set_state(&p->slots[i], PAGER_SLOT_EMPTY);
    }

    uint64_t cap_pages64 =
        ((uint64_t)p->cfg.max_ctx + (uint64_t)p->cfg.page_tokens - 1u) /
        (uint64_t)p->cfg.page_tokens;
    if (cap_pages64 == 0u) cap_pages64 = 1u;
    if (cap_pages64 > UINT32_MAX) {
        wubu_kvfs_pager_close(p);
        return PAGER_ECAPACITY;
    }
    if (cap_pages64 > SIZE_MAX / (size_t)p->cfg.d_model) {
        wubu_kvfs_pager_close(p);
        return PAGER_ECAPACITY;
    }
    size_t landmark_elems = (size_t)cap_pages64 * (size_t)p->cfg.d_model;
    if (landmark_elems > SIZE_MAX / sizeof(float)) {
        wubu_kvfs_pager_close(p);
        return PAGER_ECAPACITY;
    }
    uint32_t cap_pages = (uint32_t)cap_pages64;
    for (uint32_t l = 0; l < p->cfg.n_layers; l++) {
        PagerLayer *pl = &p->layers[l].l;
        pl->cap_pages = cap_pages;
        pl->n_pages = 0u;
        pl->total_tokens = 0u;
        pl->layer_quant_mode = p->cfg.quant_mode;
        pl->layer_range_max = 0.0;
        pl->info = (WuBuKVFSPagerPageInfo *)calloc(cap_pages, sizeof(WuBuKVFSPagerPageInfo));
        pl->landmarks = (float *)calloc(landmark_elems, sizeof(float));
        if (!pl->info || !pl->landmarks) {
            wubu_kvfs_pager_close(p);
            return PAGER_ENOMEM;
        }
    }

    if (p->cfg.journal_enabled) {
        char jpath[WUBU_KVFS_PAGER_PATH_MAX + 64u];
        pager_journal_path(p->cfg.dir_path, jpath, sizeof(jpath));
        p->journal_fd = open(jpath, O_RDWR | O_CREAT | O_APPEND, 0644);
        if (p->journal_fd < 0) {
            wubu_kvfs_pager_close(p);
            return PAGER_EIO;
        }
    }

    p->opened = true;

    if (p->cfg.recover_on_open) {
        WuBuKVFSPagerRecoveryReport rr;
        if (wubu_kvfs_pager_recover(&p->cfg, &rr) == 0) {
            p->stats.recoveries++;
            p->stats.journal_records += rr.records_scanned;
            p->stats.journal_commits += rr.committed;
        }
    }
    if (wubu_kvfs_pager_scan(p) != 0) {
        wubu_kvfs_pager_close(p);
        return PAGER_EIO;
    }
    return PAGER_OK;
}

void wubu_kvfs_pager_close(WuBuKVFSPager *p)
{
    if (!p) return;
    if (p->opened) {
        (void)wubu_kvfs_pager_flush(p);
    }
    if (p->layers) {
        for (uint32_t l = 0; l < p->cfg.n_layers; l++) {
            PagerLayer *pl = &p->layers[l].l;
            pager_free_index(pl);
            free(pl->info);
            free(pl->landmarks);
            pl->info = NULL;
            pl->landmarks = NULL;
        }
        free(p->layers);
        p->layers = NULL;
    }
    if (p->slots) {
        for (uint32_t i = 0; i < p->cfg.ram_page_budget; i++) {
            free(p->slots[i].k_buf);
            free(p->slots[i].v_buf);
            free(p->slots[i].landmark_scratch);
            free(p->slots[i].stage_buf[0]);
            free(p->slots[i].stage_buf[1]);
        }
        free(p->slots);
        p->slots = NULL;
    }
    free(p->output_ring);
    p->output_ring = NULL;
    if (p->journal_fd >= 0) {
        (void)close(p->journal_fd);
        p->journal_fd = -1;
    }
    p->opened = false;
    p->stats.resident_pages = 0u;
    p->stats.resident_bytes = 0u;
}

int wubu_kvfs_pager_flush(WuBuKVFSPager *p)
{
    if (!p || !p->opened) return PAGER_EINVAL;
    /* Batch: write every dirty slot, deferring per-page sync/fsync so the
     * journal and directory are flushed once at the end of the batch. */
    for (uint32_t i = 0; i < p->cfg.ram_page_budget; i++) {
        WuBuKVFSPagerSlot *s = &p->slots[i];
        if (s->occupied && s->dirty) {
            if (pager_write_page_ex(p, s, true) != PAGER_OK) return PAGER_EIO;
        }
    }
    if (p->journal_fd >= 0 && p->cfg.sync_on_write) (void)fsync(p->journal_fd);
    int ckrc = pager_checkpoint_write(p);
    if (ckrc != PAGER_OK) return ckrc;
    if (p->cfg.sync_on_write) pager_fsync_dir(p->cfg.dir_path);
    return PAGER_OK;
}

static void pager_reset_layer_meta(WuBuKVFSPager *p, uint32_t layer)
{
    PagerLayer *l = &p->layers[layer].l;
    pager_free_index(l);
    if (l->info && l->cap_pages > 0u) {
        memset(l->info, 0, (size_t)l->cap_pages * sizeof(WuBuKVFSPagerPageInfo));
    }
    if (l->landmarks && l->cap_pages > 0u) {
        memset(l->landmarks, 0,
               (size_t)l->cap_pages * p->cfg.d_model * sizeof(float));
    }
    l->n_pages = 0u;
    l->total_tokens = 0u;
    l->layer_quant_mode = p->cfg.quant_mode;
    l->layer_range_max = 0.0;
}

/* Scan uses config thresholds only (WuBuConfig-style fields, no literals);
 * --kvfs-pager-* overrides are range validated by open before scanning. */
int wubu_kvfs_pager_scan(WuBuKVFSPager *p)
{
    if (!p || !p->opened || !p->layers) return -1;
    if (!isfinite((double)p->cfg.curvature) ||
        !isfinite((double)p->cfg.max_norm2_ratio) ||
        !isfinite((double)p->cfg.curvature_scale_min) ||
        !isfinite((double)p->cfg.curvature_scale_max)) {
        return PAGER_EFINITE;
    }
    int vrc = pager_validate_config(&p->cfg);
    if (vrc != PAGER_OK) return vrc;
    for (uint32_t l = 0; l < p->cfg.n_layers; l++) pager_reset_layer_meta(p, l);

    DIR *d = opendir(p->cfg.dir_path);
    if (!d) return -1;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        size_t nlen = strlen(ent->d_name);
        if (nlen < 5u) continue;
        if (strcmp(ent->d_name + (nlen - 5u), ".wkvp") != 0) continue;
        uint32_t layer = 0u, page_idx = 0u;
        if (sscanf(ent->d_name, "page_L%u_P%u.wkvp", &layer, &page_idx) != 2) continue;
        if (layer >= p->cfg.n_layers) continue;
        PagerLayer *pl = &p->layers[layer].l;
        if (page_idx >= pl->cap_pages) continue;

        char path[WUBU_KVFS_PAGER_PATH_MAX + 64u];
        pager_page_path(p->cfg.dir_path, layer, page_idx, path, sizeof(path));
        PagerFileView view;
        if (pager_view_open(&p->cfg, path, &view, NULL) != 0) continue;
        WuBuKVFSPagerPageInfo info;
        bool crc_bad = false;
        int rc = pager_decode_view(&p->cfg, layer, page_idx, &view, NULL, NULL,
                                   pl->landmarks + (size_t)page_idx * p->cfg.d_model,
                                   &info, &crc_bad);
        pager_view_close(&view);
        if (rc != 0) {
            if (crc_bad) p->stats.crc_errors++;
            continue;
        }
        pl->info[page_idx] = info;
        if (page_idx + 1u > pl->n_pages) pl->n_pages = page_idx + 1u;
    }
    (void)closedir(d);

    for (uint32_t l = 0; l < p->cfg.n_layers; l++) {
        PagerLayer *pl = &p->layers[l].l;
        uint64_t total = 0u;
        for (uint32_t i = 0; i < pl->n_pages; i++) {
            total += (uint64_t)pl->info[i].token_count;
        }
        pl->total_tokens = total;
    }
    /* Replay-verify the CRC checkpoint section against the scanned pages.
     * A corrupt manifest is quarantined by the verifier; scan still succeeds
     * because the directory itself remains the source of truth. */
    uint32_t ck_entries = 0u;
    int ckrc = pager_checkpoint_verify(&p->cfg, &ck_entries);
    if (ckrc == PAGER_OK && ck_entries > 0u) p->stats.recoveries++;
    else if (ckrc == PAGER_ECRC || ckrc == PAGER_ECORRUPT) p->stats.crc_errors++;
    return 0;
}

/* ---------------- Journal recovery ---------------- */

typedef struct {
    uint32_t layer;
    uint32_t page_idx;
    bool     committed;
} PagerRecoveryEntry;

typedef struct {
    const WuBuKVFSPagerConfig *cfg;
    const PagerRecoveryEntry  *entries;
    const uint32_t            *order;
    uint32_t                   start;
    uint32_t                   end;
    uint64_t                   rolled_back;
    uint64_t                   quarantined;
    uint64_t                   verified;
} PagerRecoveryWorker;

static uint32_t pager_cfg_cap_pages(const WuBuKVFSPagerConfig *cfg)
{
    if (!cfg || cfg->page_tokens == 0u) return 0u;
    uint64_t cap = ((uint64_t)cfg->max_ctx + (uint64_t)cfg->page_tokens - 1u) /
                   (uint64_t)cfg->page_tokens;
    if (cap == 0u) cap = 1u;
    if (cap > UINT32_MAX) cap = UINT32_MAX;
    return (uint32_t)cap;
}

static void pager_quarantine_page(const char *path)
{
    char bad[WUBU_KVFS_PAGER_PATH_MAX * 2u];
    snprintf(bad, sizeof(bad), "%s.corrupt", path);
    if (rename(path, bad) != 0) (void)unlink(path);
}

/* Verify a committed page's on-disk checksum; quarantine partial writes. */
static void pager_recovery_verify_committed(const PagerRecoveryWorker *w,
                                            uint32_t layer, uint32_t page_idx,
                                            uint64_t *quarantined)
{
    char path[WUBU_KVFS_PAGER_PATH_MAX + 64u];
    pager_page_path(w->cfg->dir_path, layer, page_idx, path, sizeof(path));
    PagerFileView view;
    if (pager_view_open(w->cfg, path, &view, NULL) != 0) return;
    WuBuKVFSPagerPageInfo info;
    bool crc_bad = false;
    int rc = pager_decode_view(w->cfg, layer, page_idx, &view, NULL, NULL,
                               NULL, &info, &crc_bad);
    pager_view_close(&view);
    if (rc != PAGER_OK) {
        pager_quarantine_page(path);
        if (quarantined) (*quarantined)++;
    }
}

static void *pager_recovery_worker_main(void *arg)
{
    PagerRecoveryWorker *w = (PagerRecoveryWorker *)arg;
    for (uint32_t k = w->start; k < w->end; k++) {
        const PagerRecoveryEntry *e = &w->entries[w->order[k]];
        if (e->committed) {
            pager_recovery_verify_committed(w, e->layer, e->page_idx,
                                            &w->quarantined);
            w->verified++;
            continue;
        }
        char path[WUBU_KVFS_PAGER_PATH_MAX + 64u];
        pager_page_path(w->cfg->dir_path, e->layer, e->page_idx,
                        path, sizeof(path));
        if (unlink(path) == 0) w->rolled_back++;
    }
    return NULL;
}

static int pager_cpu_count(void)
{
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) n = 1;
    if (n > INT_MAX) n = INT_MAX;
    return (int)n;
}

/* Recover verifies per-record CRC, runs parallel per-layer workers and
 * quarantines corrupt records; all thresholds come from cfg (WuBuConfig-style
 * fields with --kvfs-pager-* CLI overrides and range validation). */
int wubu_kvfs_pager_recover(const WuBuKVFSPagerConfig *cfg,
                            WuBuKVFSPagerRecoveryReport *out)
{
    if (!cfg || !out) return PAGER_EINVAL;
    if (!isfinite((double)cfg->curvature) ||
        !isfinite((double)cfg->max_norm2_ratio) ||
        !isfinite((double)cfg->curvature_scale_min) ||
        !isfinite((double)cfg->curvature_scale_max)) {
        return PAGER_EFINITE;
    }
    memset(out, 0, sizeof(*out));
    int vrc = pager_validate_config(cfg);
    if (vrc != PAGER_OK) return vrc;
    char jpath[WUBU_KVFS_PAGER_PATH_MAX + 64u];
    pager_journal_path(cfg->dir_path, jpath, sizeof(jpath));

    uint32_t cap_pages = pager_cfg_cap_pages(cfg);
    int jfd = open(jpath, O_RDONLY);
    PagerRecoveryEntry *entries = NULL;
    uint32_t n_entries = 0u;
    uint32_t cap_entries = 0u;
    uint8_t *qbuf = NULL;
    size_t qlen = 0u;
    size_t qcap = 0u;

    if (jfd >= 0) {
        struct stat st;
        if (fstat(jfd, &st) == 0 && st.st_size > 0 && S_ISREG(st.st_mode)) {
            size_t size = (size_t)st.st_size;
            uint8_t *buf = (uint8_t *)malloc(size);
            if (!buf) {
                (void)close(jfd);
                return PAGER_ENOMEM;
            }
            size_t got = 0u;
            while (got < size) {
                ssize_t r = read(jfd, buf + got, size - got);
                if (r < 0) {
                    if (errno == EINTR) continue;
                    break;
                }
                if (r == 0) break;
                got += (size_t)r;
            }
            size_t pos = 0u;
            while (pos + PAGER_JOURNAL_BYTES <= got) {
                const uint8_t *rec = buf + pos;
                uint32_t state = 0u, layer = 0u, pidx = 0u;
                bool valid = pager_journal_record_valid(rec, &state, &layer, &pidx);
                pos += PAGER_JOURNAL_BYTES;
                out->records_scanned++;
                if (valid &&
                    (cfg->n_layers == 0u || layer < cfg->n_layers) &&
                    (cap_pages == 0u || pidx < cap_pages)) {
                    if (state == PAGER_JOURNAL_ST_PENDING) {
                        if (n_entries == cap_entries) {
                            uint32_t ncap = (cap_entries == 0u) ? 16u
                                                                 : cap_entries * 2u;
                            PagerRecoveryEntry *ne = (PagerRecoveryEntry *)
                                realloc(entries, (size_t)ncap * sizeof(*ne));
                            if (!ne) {
                                free(entries);
                                free(buf);
                                free(qbuf);
                                (void)close(jfd);
                                return PAGER_ENOMEM;
                            }
                            entries = ne;
                            cap_entries = ncap;
                        }
                        entries[n_entries].layer = layer;
                        entries[n_entries].page_idx = pidx;
                        entries[n_entries].committed = false;
                        n_entries++;
                    } else {
                        for (uint32_t i = 0; i < n_entries; i++) {
                            if (!entries[i].committed &&
                                entries[i].layer == layer &&
                                entries[i].page_idx == pidx) {
                                entries[i].committed = true;
                                out->committed++;
                                break;
                            }
                        }
                    }
                    continue;
                }
                /* Corrupt or out-of-range record: stage it for quarantine. */
                if (qlen + PAGER_JOURNAL_BYTES > qcap) {
                    size_t ncap = (qcap == 0u) ? 512u : qcap * 2u;
                    while (ncap < qlen + PAGER_JOURNAL_BYTES) ncap *= 2u;
                    uint8_t *nq = (uint8_t *)realloc(qbuf, ncap);
                    if (nq) {
                        qbuf = nq;
                        qcap = ncap;
                    }
                }
                if (qbuf && qlen + PAGER_JOURNAL_BYTES <= qcap) {
                    memcpy(qbuf + qlen, rec, PAGER_JOURNAL_BYTES);
                    qlen += PAGER_JOURNAL_BYTES;
                }
            }
            if (pos < got) {
                /* Trailing partial record from a torn write: quarantine it. */
                size_t rem = got - pos;
                out->records_scanned++;
                if (qlen + rem > qcap) {
                    size_t ncap = (qcap == 0u) ? 512u : qcap * 2u;
                    while (ncap < qlen + rem) ncap *= 2u;
                    uint8_t *nq = (uint8_t *)realloc(qbuf, ncap);
                    if (nq) {
                        qbuf = nq;
                        qcap = ncap;
                    }
                }
                if (qbuf && qlen + rem <= qcap) {
                    memcpy(qbuf + qlen, buf + pos, rem);
                    qlen += rem;
                }
            }
            free(buf);
        }
        (void)close(jfd);
    }

    uint64_t rolled_back = 0u;
    uint64_t quarantined = 0u;
    uint64_t verified = 0u;

    for (uint32_t i = 0; i < n_entries; i++) {
        if (!entries[i].committed) out->recovered_uncommitted++;
    }

    if (n_entries > 0u) {
        /* Group entries by layer so layer recovery can run in parallel. */
        uint32_t max_layer = 0u;
        for (uint32_t i = 0; i < n_entries; i++) {
            if (entries[i].layer > max_layer) max_layer = entries[i].layer;
        }
        uint32_t effective_layers = max_layer + 1u;
        uint32_t *order = (uint32_t *)malloc((size_t)n_entries * sizeof(uint32_t));
        uint32_t *layer_counts = (uint32_t *)calloc(effective_layers, sizeof(uint32_t));
        if (!order || !layer_counts) {
            free(order);
            free(layer_counts);
            free(entries);
            free(qbuf);
            return PAGER_ENOMEM;
        }
        for (uint32_t i = 0; i < n_entries; i++) {
            layer_counts[entries[i].layer]++;
        }
        uint64_t acc = 0u;
        for (uint32_t l = 0; l < effective_layers; l++) {
            uint32_t c = layer_counts[l];
            layer_counts[l] = (uint32_t)acc;
            acc += c;
        }
        for (uint32_t i = 0; i < n_entries; i++) {
            uint32_t ly = entries[i].layer;
            order[layer_counts[ly]++] = i;
        }

        int cpus = pager_cpu_count();
        uint32_t n_workers = 1u;
        if (effective_layers > 1u) {
            n_workers = (uint32_t)cpus;
            if (n_workers > effective_layers) n_workers = effective_layers;
            if (n_workers > n_entries) n_workers = n_entries;
            if (n_workers > 64u) n_workers = 64u;
            if (n_workers < 1u) n_workers = 1u;
        }

        if (n_workers <= 1u) {
            PagerRecoveryWorker w;
            memset(&w, 0, sizeof(w));
            w.cfg = cfg;
            w.entries = entries;
            w.order = order;
            w.start = 0u;
            w.end = n_entries;
            (void)pager_recovery_worker_main(&w);
            rolled_back += w.rolled_back;
            quarantined += w.quarantined;
            verified += w.verified;
        } else {
            PagerRecoveryWorker *workers = (PagerRecoveryWorker *)
                calloc(n_workers, sizeof(PagerRecoveryWorker));
            pthread_t tids[64];
            bool created[64];
            memset(created, 0, sizeof(created));
            if (!workers) {
                free(order);
                free(layer_counts);
                free(entries);
                free(qbuf);
                return PAGER_ENOMEM;
            }
            for (uint32_t i = 0; i < n_workers; i++) {
                uint32_t s = (uint32_t)(((uint64_t)n_entries * i) / n_workers);
                uint32_t e = (uint32_t)(((uint64_t)n_entries * (i + 1u)) / n_workers);
                workers[i].cfg = cfg;
                workers[i].entries = entries;
                workers[i].order = order;
                workers[i].start = s;
                workers[i].end = e;
                if (pthread_create(&tids[i], NULL, pager_recovery_worker_main,
                                   &workers[i]) == 0) {
                    created[i] = true;
                } else {
                    (void)pager_recovery_worker_main(&workers[i]);
                }
            }
            for (uint32_t i = 0; i < n_workers; i++) {
                if (created[i]) (void)pthread_join(tids[i], NULL);
            }
            for (uint32_t i = 0; i < n_workers; i++) {
                rolled_back += workers[i].rolled_back;
                quarantined += workers[i].quarantined;
                verified += workers[i].verified;
            }
            free(workers);
        }
        free(order);
        free(layer_counts);
    }
    (void)quarantined;
    (void)verified;
    free(entries);

    if (qlen > 0u && qbuf) {
        char qpath[WUBU_KVFS_PAGER_PATH_MAX + 64u];
        snprintf(qpath, sizeof(qpath), "%s/journal.quarantine", cfg->dir_path);
        int qfd = open(qpath, O_WRONLY | O_CREAT | O_APPEND, 0644);
        if (qfd >= 0) {
            (void)pager_write_all(qfd, qbuf, qlen);
            (void)close(qfd);
        }
    }
    free(qbuf);

    out->rolled_back = rolled_back;

    (void)pager_remove_tmp_files(cfg->dir_path, &out->temp_removed);

    /* Truncate the recovered journal so future opens start clean. */
    int tfd = open(jpath, O_WRONLY | O_TRUNC);
    if (tfd >= 0) (void)close(tfd);
    if (cfg->sync_on_write) pager_fsync_dir(cfg->dir_path);
    return PAGER_OK;
}

/* ---------------- Append / read ---------------- */

static int pager_prefetch_internal(WuBuKVFSPager *p, uint32_t layer,
                                   uint32_t start_page, uint32_t depth)
{
    if (!p || !p->layers || layer >= p->cfg.n_layers) return PAGER_EINVAL;
    PagerLayer *l = &p->layers[layer].l;
    if (depth == 0u || start_page >= l->n_pages) return PAGER_OK;
    uint32_t remaining = l->n_pages - start_page;
    if (depth > remaining) depth = remaining;
    int first_rc = PAGER_OK;
    for (uint32_t i = 0; i < depth; i++) {
        uint32_t idx = start_page + i;
        if (idx >= l->n_pages) break;
        if (pager_find_slot(p, layer, idx)) continue;
        int rc = pager_load_page_into_slot(p, layer, idx, true);
        if (rc != PAGER_OK && first_rc == PAGER_OK) first_rc = rc;
    }
    return first_rc;
}

static int pager_view_landmark_only(WuBuKVFSPager *p, uint32_t layer, uint32_t page_idx,
                                    float *landmark, WuBuKVFSPagerPageInfo *info);

static int pager_view_landmark_only(WuBuKVFSPager *p, uint32_t layer, uint32_t page_idx,
                                    float *landmark, WuBuKVFSPagerPageInfo *info)
{
    char path[WUBU_KVFS_PAGER_PATH_MAX + 64u];
    pager_page_path(p->cfg.dir_path, layer, page_idx, path, sizeof(path));
    PagerFileView view;
    if (pager_view_open(&p->cfg, path, &view, NULL) != 0) return -1;
    bool crc_bad = false;
    int rc = pager_decode_view(&p->cfg, layer, page_idx, &view, NULL, NULL,
                               landmark, info, &crc_bad);
    pager_view_close(&view);
    if (rc != 0 && crc_bad) p->stats.crc_errors++;
    return rc;
}

/* Append packs each completed page with the error-aware quantized page mode
 * (INT4/INT8/FP16, plus per-row-scaled INT8) selected from the WuBuConfig-style
 * thresholds; the --kvfs-pager-quant CLI flag overrides the requested ceiling.
 * Journal commit records carry a filled CRC before I/O and every call updates
 * the structured stats counters (tokens, pages, bytes, journal commits). */
int wubu_kvfs_pager_append_tokens(WuBuKVFSPager *p, uint32_t layer,
                                  const float *k, const float *v,
                                  uint32_t n_tokens, uint64_t *out_pos)
{
    { if (!p) return PAGER_EINVAL; if (!isfinite((double)p->cfg.curvature) || !isfinite((double)p->cfg.max_norm2_ratio) || !isfinite((double)p->cfg.curvature_scale_min) || !isfinite((double)p->cfg.curvature_scale_max)) return PAGER_EFINITE; }
    if (!p->opened || p->layers == NULL) return PAGER_EINVAL;
    if (layer >= p->cfg.n_layers) return PAGER_EBOUNDS;
    if (!k || !v || n_tokens == 0u) return PAGER_EINVAL;
    uint32_t d = p->cfg.d_model;
    if (d == 0u) return PAGER_EINVAL;
    if ((size_t)n_tokens > SIZE_MAX / (size_t)d) return PAGER_ECAPACITY;
    size_t total_elems = (size_t)n_tokens * (size_t)d;
    if (!pager_finite_buffer(k, total_elems) ||
        !pager_finite_buffer(v, total_elems)) {
        return PAGER_EFINITE;
    }
    PagerLayer *l = &p->layers[layer].l;
    uint64_t start = l->total_tokens;
    if (start > (uint64_t)p->cfg.max_ctx ||
        (uint64_t)n_tokens > (uint64_t)p->cfg.max_ctx - start) {
        return PAGER_ECAPACITY;
    }
    if (out_pos) *out_pos = start;

    uint32_t done = 0u;
    bool deferred_io = false;
    while (done < n_tokens) {
        uint32_t page_idx;
        if (l->n_pages == 0u ||
            l->info[l->n_pages - 1u].token_count >= p->cfg.page_tokens) {
            if (l->n_pages >= l->cap_pages) return PAGER_ECAPACITY;
            page_idx = l->n_pages;
            l->n_pages++;
            l->info[page_idx].token_count = 0u;
            pager_invalidate_index(l);
        } else {
            page_idx = l->n_pages - 1u;
        }

        WuBuKVFSPagerSlot *slot = pager_find_slot(p, layer, page_idx);
        if (!slot) {
            if (l->info[page_idx].token_count > 0u) {
                int lrc = pager_load_page_into_slot(p, layer, page_idx, false);
                if (lrc != PAGER_OK) return lrc;
                slot = pager_find_slot(p, layer, page_idx);
                if (!slot) return PAGER_EIO;
            } else {
                slot = pager_grab_slot(p);
                if (!slot) return PAGER_ENOMEM;
                int brc = pager_slot_ensure_buffers(p, slot);
                if (brc != PAGER_OK) {
                    pager_slot_set_state(slot, PAGER_SLOT_EMPTY);
                    return brc;
                }
                slot->occupied = true;
                slot->dirty = false;
                slot->prefetched = false;
                slot->cache_epoch = pager_layer_epoch_load(l);
                slot->layer = layer;
                slot->page_idx = page_idx;
                slot->token_count = 0u;
                slot->use_count = 0u;
                slot->last_use_tick = 0u;
                pager_slot_set_state(slot, PAGER_SLOT_RESIDENT);
                p->stats.resident_pages++;
                p->stats.resident_bytes += 2u * pager_slot_bytes(p);
            }
        }

        uint32_t space = p->cfg.page_tokens - slot->token_count;
        uint32_t take = n_tokens - done;
        if (take > space) take = space;
        memcpy(slot->k_buf + (size_t)slot->token_count * d,
               k + (size_t)done * d, (size_t)take * d * sizeof(float));
        memcpy(slot->v_buf + (size_t)slot->token_count * d,
               v + (size_t)done * d, (size_t)take * d * sizeof(float));
        slot->token_count += take;
        slot->dirty = true;
        l->info[page_idx].token_count = slot->token_count;
        l->info[page_idx].quant_mode = p->cfg.quant_mode;
        pager_touch_slot(p, slot);

        float *lm = pager_layer_landmark_mut(p, layer, page_idx);
        double bn2 = 0.0;
        int lrc = pager_compute_landmark(slot->k_buf, slot->token_count, d,
                                         &p->cfg, lm, &bn2);
        if (lrc != PAGER_OK) return lrc;
        double cs = pager_curvature_scale(p->cfg.curvature, bn2,
                                          p->cfg.curvature_scale_min,
                                          p->cfg.curvature_scale_max);
        l->info[page_idx].landmark_norm2 = (float)bn2;
        l->info[page_idx].curvature = (float)p->cfg.curvature;
        l->info[page_idx].curvature_scale = (float)cs;
        slot->landmark_norm2 = (float)bn2;
        slot->curvature_scale = (float)cs;

        if (slot->token_count >= p->cfg.page_tokens) {
            int wrc = pager_write_page_ex(p, slot, true);
            if (wrc != PAGER_OK) return wrc;
            deferred_io = true;
        }

        l->total_tokens += (uint64_t)take;
        p->stats.tokens_appended += (uint64_t)take;
        done += take;
    }
    if (deferred_io) {
        if (p->journal_fd >= 0 && p->cfg.sync_on_write) (void)fsync(p->journal_fd);
        if (p->cfg.sync_on_write) pager_fsync_dir(p->cfg.dir_path);
    }
    pager_invalidate_index(l);
    return PAGER_OK;
}

int wubu_kvfs_pager_append_token(WuBuKVFSPager *p, uint32_t layer,
                                 const float *k, const float *v,
                                 uint64_t *out_pos)
{
    return wubu_kvfs_pager_append_tokens(p, layer, k, v, 1u, out_pos);
}

int wubu_kvfs_pager_read_page(WuBuKVFSPager *p, uint32_t layer, uint32_t page_idx,
                              float *out_k, float *out_v, uint32_t *out_count)
{
    if (!p || !p->opened || p->layers == NULL) return PAGER_EINVAL;
    if (layer >= p->cfg.n_layers) return PAGER_EBOUNDS;
    PagerLayer *l = &p->layers[layer].l;
    if (!l->info || page_idx >= l->n_pages) return PAGER_EBOUNDS;

    WuBuKVFSPagerSlot *slot = pager_find_slot(p, layer, page_idx);
    if (slot) {
        p->stats.cache_hits++;
        if (slot->prefetched) {
            p->stats.prefetch_hits++;
            slot->prefetched = false;
        }
        pager_touch_slot(p, slot);
    } else {
        p->stats.cache_misses++;
        bool was_prefetched = false;
        if (l->info[page_idx].token_count > 0u) {
            int lrc = pager_load_page_into_slot(p, layer, page_idx, false);
            if (lrc != PAGER_OK) return lrc;
            slot = pager_find_slot(p, layer, page_idx);
            if (!slot) return PAGER_EIO;
            was_prefetched = slot->prefetched;
            slot->prefetched = false;
            if (was_prefetched) p->stats.prefetch_hits++;
        } else {
            /* Empty metadata slot (should not occur) -> rebuild from disk. */
            int vrc = pager_view_landmark_only(p, layer, page_idx, NULL, NULL);
            return (vrc != PAGER_OK) ? vrc : PAGER_ECORRUPT;
        }
    }

    uint32_t count = slot->token_count;
    if (out_count) *out_count = count;
    if (out_k && slot->k_buf) {
        memcpy(out_k, slot->k_buf, (size_t)count * p->cfg.d_model * sizeof(float));
    }
    if (out_v && slot->v_buf) {
        memcpy(out_v, slot->v_buf, (size_t)count * p->cfg.d_model * sizeof(float));
    }

    if (p->cfg.prefetch_depth > 0u && page_idx + 1u < l->n_pages) {
        (void)pager_prefetch_internal(p, layer, page_idx + 1u, p->cfg.prefetch_depth);
    }
    return PAGER_OK;
}

int wubu_kvfs_pager_page_info(const WuBuKVFSPager *p, uint32_t layer,
                              uint32_t page_idx, WuBuKVFSPagerPageInfo *out)
{
    if (!p || !out || !p->layers || layer >= p->cfg.n_layers) return PAGER_EINVAL;
    const PagerLayer *l = &p->layers[layer].l;
    if (!l->info || page_idx >= l->n_pages || page_idx >= l->cap_pages ||
        l->info[page_idx].token_count == 0u) {
        return PAGER_EBOUNDS;
    }
    *out = l->info[page_idx];
    return PAGER_OK;
}

/* Prefetch loads quantized INT4/INT8/FP16 pages through the residency state
 * machine; depth bounds come from cfg (WuBuConfig-style fields with
 * --kvfs-pager-prefetch CLI override and range validation). */
int wubu_kvfs_pager_prefetch(WuBuKVFSPager *p, uint32_t layer,
                             uint32_t start_page, uint32_t depth)
{
    if (!p || !p->opened || p->layers == NULL) return PAGER_EINVAL;
    if (layer >= p->cfg.n_layers) return PAGER_EBOUNDS;
    if (!isfinite((double)p->cfg.curvature) ||
        !isfinite((double)p->cfg.max_norm2_ratio)) {
        return PAGER_EFINITE;
    }
    if (depth == 0u) depth = p->cfg.prefetch_depth;
    if (depth == 0u) return PAGER_OK;
    return pager_prefetch_internal(p, layer, start_page, depth);
}

/* ---------------- Hierarchical index ---------------- */

/* Iterative ball-tree build with a quantized int8 landmark cache and per-row
 * fp32 scales; thresholds come from cfg (WuBuConfig-style fields, --kvfs-pager*
 * CLI overrides, range validated). */
int wubu_kvfs_pager_index_build(WuBuKVFSPager *p, uint32_t layer)
{
    if (!p || !p->opened || p->layers == NULL) return PAGER_EINVAL;
    if (layer >= p->cfg.n_layers) return PAGER_EBOUNDS;
    if (!isfinite(p->cfg.curvature) || !(p->cfg.curvature > 0.0) ||
        !isfinite(p->cfg.max_norm2_ratio) || !(p->cfg.max_norm2_ratio > 0.0) ||
        !(p->cfg.max_norm2_ratio < 1.0) ||
        !isfinite(p->cfg.curvature_scale_min) ||
        !isfinite(p->cfg.curvature_scale_max)) {
        return PAGER_EFINITE;
    }
    PagerLayer *l = &p->layers[layer].l;
    pager_free_index(l);
    uint32_t d = p->cfg.d_model;
    if (d == 0u) return PAGER_EINVAL;
    if (l->n_pages == 0u) {
        l->index_valid = true;
        return PAGER_OK;
    }
    if (!l->landmarks) return PAGER_ENOMEM;

    /* Iterative level construction (no stack recursion, safe for deep trees). */
    uint32_t fanout = (p->cfg.index_fanout >= 2u) ? p->cfg.index_fanout : 2u;
    uint32_t n_levels = 1u;
    uint32_t count = l->n_pages;
    while (count > 1u) {
        count = (count + fanout - 1u) / fanout;
        n_levels++;
    }
    uint32_t *lo = (uint32_t *)calloc((size_t)n_levels + 1u, sizeof(uint32_t));
    uint32_t *lc = (uint32_t *)calloc(n_levels, sizeof(uint32_t));
    if (!lo || !lc) {
        free(lo);
        free(lc);
        return PAGER_ENOMEM;
    }
    uint64_t total64 = 0u;
    count = l->n_pages;
    for (uint32_t lev = 0; lev < n_levels; lev++) {
        lo[lev] = (uint32_t)total64;
        lc[lev] = count;
        total64 += count;
        if (count > 1u) count = (count + fanout - 1u) / fanout;
    }
    if (total64 > UINT32_MAX) {
        free(lo);
        free(lc);
        return PAGER_ECAPACITY;
    }
    uint32_t total = (uint32_t)total64;
    lo[n_levels] = total;

    if ((size_t)total > SIZE_MAX / (size_t)d) {
        free(lo);
        free(lc);
        return PAGER_ECAPACITY;
    }
    size_t centroid_elems = (size_t)total * (size_t)d;
    if (centroid_elems > SIZE_MAX / sizeof(float)) {
        free(lo);
        free(lc);
        return PAGER_ECAPACITY;
    }
    float *centroids = (float *)calloc(centroid_elems, sizeof(float));
    uint32_t *cs = (uint32_t *)calloc(total, sizeof(uint32_t));
    uint32_t *cc = (uint32_t *)calloc(total, sizeof(uint32_t));
    int8_t *lq = (int8_t *)calloc((size_t)l->n_pages * (size_t)d, sizeof(int8_t));
    float *lqs = (float *)calloc(l->n_pages, sizeof(float));
    if (!centroids || !cs || !cc || !lq || !lqs) {
        free(lo); free(lc); free(centroids); free(cs); free(cc);
        free(lq); free(lqs);
        return PAGER_ENOMEM;
    }

    /* Level 0: one leaf node per page, sanitizing non-finite landmarks. */
    for (uint32_t i = 0; i < lc[0]; i++) {
        float *dst = centroids + (size_t)i * d;
        const float *src = l->landmarks + (size_t)i * d;
        double max_abs = 0.0;
        for (uint32_t j = 0; j < d; j++) {
            float v = isfinite((double)src[j]) ? src[j] : 0.0f;
            dst[j] = v;
            double a = fabs((double)v);
            if (a > max_abs) max_abs = a;
        }
        cs[lo[0] + i] = i;
        cc[lo[0] + i] = 1u;
        float scale = (max_abs > 0.0) ? (float)(max_abs / 127.0) : 1.0f;
        if (!isfinite((double)scale) || scale <= 0.0f) scale = 1.0f;
        lqs[i] = scale;
        int8_t *qdst = lq + (size_t)i * d;
        for (uint32_t j = 0; j < d; j++) {
            double r = (double)dst[j] / (double)scale;
            if (r > 127.0) r = 127.0;
            if (r < -127.0) r = -127.0;
            qdst[j] = (int8_t)llround(r);
        }
    }
    /* Higher levels: fanout-grouped hyperbolic centroids (iterative). */
    for (uint32_t lev = 1u; lev < n_levels; lev++) {
        for (uint32_t i = 0; i < lc[lev]; i++) {
            uint32_t child_start = lo[lev - 1u] + i * fanout;
            uint32_t remaining = lc[lev - 1u] - i * fanout;
            uint32_t child_count = (remaining < fanout) ? remaining : fanout;
            uint32_t node = lo[lev] + i;
            cs[node] = child_start;
            cc[node] = child_count;
            float *dst = centroids + (size_t)node * d;
            for (uint32_t c = 0; c < child_count; c++) {
                const float *src = centroids +
                    (size_t)(child_start + c) * d;
                for (uint32_t j = 0; j < d; j++) {
                    dst[j] = (float)((double)dst[j] + (double)src[j]);
                }
            }
            double inv = (child_count > 0u) ? 1.0 / (double)child_count : 0.0;
            for (uint32_t j = 0; j < d; j++) {
                double v = (double)dst[j] * inv;
                if (!isfinite(v)) v = 0.0;
                dst[j] = (float)v;
            }
            (void)pager_project_ball(dst, d, p->cfg.curvature,
                                     p->cfg.max_norm2_ratio);
        }
    }

    l->level_offset = lo;
    l->level_count = lc;
    l->node_centroids = centroids;
    l->node_child_start = cs;
    l->node_child_count = cc;
    l->landmark_q = lq;
    l->landmark_qscale = lqs;
    l->n_levels = n_levels;
    l->total_nodes = total;
    size_t bytes = ((size_t)n_levels + 1u) * sizeof(uint32_t) +
                   (size_t)n_levels * sizeof(uint32_t) +
                   centroid_elems * sizeof(float) +
                   2u * (size_t)total * sizeof(uint32_t) +
                   (size_t)l->n_pages * d * sizeof(int8_t) +
                   (size_t)l->n_pages * sizeof(float);
    l->index_bytes = bytes;
    l->index_valid = true;
    return PAGER_OK;
}

size_t wubu_kvfs_pager_index_bytes(const WuBuKVFSPager *p, uint32_t layer)
{
    if (!p || layer >= p->cfg.n_layers) return 0u;
    const PagerLayer *l = &p->layers[layer].l;
    return l->index_valid ? l->index_bytes : 0u;
}

typedef struct {
    uint32_t id;
    double   dist;
} PagerCandidate;

static void pager_candidate_insert(PagerCandidate *top, uint32_t *n_top,
                                   uint32_t cap, uint32_t id, double dist)
{
    uint32_t n = *n_top;
    if (n < cap) {
        uint32_t pos = n;
        while (pos > 0u && top[pos - 1u].dist > dist) {
            top[pos] = top[pos - 1u];
            pos--;
        }
        top[pos].id = id;
        top[pos].dist = dist;
        *n_top = n + 1u;
        return;
    }
    if (dist >= top[cap - 1u].dist) return;
    uint32_t pos = cap - 1u;
    while (pos > 0u && top[pos - 1u].dist > dist) {
        top[pos] = top[pos - 1u];
        pos--;
    }
    top[pos].id = id;
    top[pos].dist = dist;
}

static double pager_leaf_recency_blend(const WuBuKVFSPager *p, uint32_t layer,
                                       uint32_t page_idx, double d)
{
    double w = p->cfg.retrieval_recency_weight;
    if (!isfinite(w)) w = 0.0;
    if (w > 0.0 && p->cfg.recency_decay > 0.0) {
        if (w > 1.0) w = 1.0;
        const WuBuKVFSPagerPageInfo *info = &p->layers[layer].l.info[page_idx];
        double recency = 0.0;
        if (info->last_use_tick > 0u && p->tick >= info->last_use_tick) {
            double age = (double)(p->tick - info->last_use_tick);
            recency = exp(-p->cfg.recency_decay * age);
            if (!isfinite(recency)) recency = 0.0;
        }
        d *= (1.0 - w * recency);
    }
    if (!isfinite(d) || d < 0.0) d = (double)DBL_MAX;
    return d;
}

static double pager_leaf_distance(const WuBuKVFSPager *p, uint32_t layer,
                                  uint32_t page_idx, const float *query)
{
    if (!p || !query || !p->layers || layer >= p->cfg.n_layers) {
        return (double)DBL_MAX;
    }
    const PagerLayer *l = &p->layers[layer].l;
    if (!l->landmarks || page_idx >= l->n_pages || page_idx >= l->cap_pages) {
        return (double)DBL_MAX;
    }
    if (!pager_finite_buffer(query, p->cfg.d_model)) return (double)DBL_MAX;
    double d = wubu_kvfs_pager_poincare_dist(query,
                                             pager_layer_landmark(p, layer, page_idx),
                                             p->cfg.d_model, p->cfg.curvature);
    return pager_leaf_recency_blend(p, layer, page_idx, d);
}

static double pager_leaf_distance_quantized(const WuBuKVFSPager *p, uint32_t layer,
                                            uint32_t page_idx, const float *query)
{
    const PagerLayer *l = &p->layers[layer].l;
    if (!l->landmark_q || !l->landmark_qscale || page_idx >= l->n_pages) {
        return pager_leaf_distance(p, layer, page_idx, query);
    }
    const int8_t *ql = l->landmark_q + (size_t)page_idx * p->cfg.d_model;
    double d = pager_poincare_dist_q(query, ql, l->landmark_qscale[page_idx],
                                     p->cfg.d_model, p->cfg.curvature);
    return pager_leaf_recency_blend(p, layer, page_idx, d);
}

/* Retrieve scores leaves with SIMD distance over the int8 quantized landmark
 * cache and decodes quantized INT4/INT8/FP16 pages on demand; thresholds come
 * from cfg (WuBuConfig-style fields, --kvfs-pager-* CLI overrides). */
int wubu_kvfs_pager_retrieve(WuBuKVFSPager *p, uint32_t layer, const float *query,
                             uint32_t top_k, uint32_t *out_pages,
                             float *out_dists, WuBuKVFSPagerRetrieveResult *out_meta)
{
    if (!p || !p->opened || p->layers == NULL || !query) return PAGER_EINVAL;
    if (layer >= p->cfg.n_layers) return PAGER_EBOUNDS;
    if (!isfinite(p->cfg.curvature) || !(p->cfg.curvature > 0.0) ||
        !isfinite(p->cfg.max_norm2_ratio) || !(p->cfg.max_norm2_ratio > 0.0) ||
        !(p->cfg.max_norm2_ratio < 1.0)) {
        return PAGER_EFINITE;
    }
    if (!pager_finite_buffer(query, p->cfg.d_model)) return PAGER_EFINITE;
    PagerLayer *l = &p->layers[layer].l;
    if (top_k == 0u) top_k = p->cfg.top_k;
    if (top_k == 0u) return PAGER_EINVAL;
    if (out_meta) memset(out_meta, 0, sizeof(*out_meta));
    if (!l->index_valid || (l->n_levels > 0u && l->level_count && l->level_count[0] != l->n_pages)) {
        int brc = wubu_kvfs_pager_index_build(p, layer);
        if (brc != PAGER_OK) return brc;
    }
    if (l->n_pages == 0u) {
        if (out_meta) {
            out_meta->top_k = top_k;
            out_meta->index_levels = 0u;
        }
        return PAGER_OK;
    }

    uint32_t cap = (top_k < l->n_pages) ? top_k : l->n_pages;
    uint32_t beam = p->cfg.search_beam;
    if (beam < top_k) beam = top_k;
    if (beam > l->n_pages) beam = l->n_pages;
    if (beam == 0u) beam = 1u;
    uint64_t nxt_count = (uint64_t)beam * (uint64_t)p->cfg.index_fanout + 1u;
    if (nxt_count > SIZE_MAX / sizeof(PagerCandidate)) {
        return PAGER_ECAPACITY;
    }

    PagerCandidate *cur = (PagerCandidate *)calloc(beam + 1u, sizeof(PagerCandidate));
    PagerCandidate *nxt = (PagerCandidate *)calloc((size_t)nxt_count,
                                                   sizeof(PagerCandidate));
    PagerCandidate *res = (PagerCandidate *)calloc((size_t)cap + 1u, sizeof(PagerCandidate));
    if (!cur || !nxt || !res) {
        free(cur); free(nxt); free(res);
        return PAGER_ENOMEM;
    }

    uint64_t nodes_visited = 0u;
    uint64_t leaf_evals = 0u;
    bool used_hier = false;
    uint32_t n_levels = l->n_levels;

    if (l->index_valid && l->n_levels > 1u) {
        used_hier = true;
        uint32_t top_lev = l->n_levels - 1u;
        uint32_t top_count = l->level_count[top_lev];
        uint32_t n_cur = 0u;
        for (uint32_t i = 0; i < top_count; i++) {
            uint32_t node = l->level_offset[top_lev] + i;
            const float *c = l->node_centroids + (size_t)node * p->cfg.d_model;
            double d = wubu_kvfs_pager_poincare_dist(query, c, p->cfg.d_model,
                                                     p->cfg.curvature);
            nodes_visited++;
            pager_candidate_insert(cur, &n_cur, beam, node, d);
        }

        for (uint32_t lev = top_lev; lev > 0u && n_cur > 0u; lev--) {
            uint32_t n_next = 0u;
            for (uint32_t ci = 0; ci < n_cur; ci++) {
                uint32_t node = cur[ci].id;
                uint32_t cstart = l->node_child_start[node];
                uint32_t ccount = l->node_child_count[node];
                for (uint32_t c = 0; c < ccount; c++) {
                    uint32_t child = cstart + c;
                    double d;
                    if (lev - 1u == 0u) {
                        uint32_t leaf = child - l->level_offset[0];
                        d = pager_leaf_distance_quantized(p, layer, leaf, query);
                        leaf_evals++;
                    } else {
                        const float *cc = l->node_centroids +
                            (size_t)child * p->cfg.d_model;
                        d = wubu_kvfs_pager_poincare_dist(query, cc,
                                                          p->cfg.d_model,
                                                          p->cfg.curvature);
                        nodes_visited++;
                    }
                    pager_candidate_insert(nxt, &n_next, beam, child, d);
                }
            }
            memcpy(cur, nxt, (size_t)n_next * sizeof(PagerCandidate));
            n_cur = n_next;
        }
        /* cur now holds leaf page nodes (ids are page indices at level 0). */
        uint32_t n_res = 0u;
        for (uint32_t i = 0; i < n_cur; i++) {
            uint32_t page = cur[i].id - l->level_offset[0];
            if (page >= l->n_pages) continue;
            double d = pager_leaf_distance(p, layer, page, query);
            pager_candidate_insert(res, &n_res, cap, page, d);
        }
        uint32_t returned = n_res;
        for (uint32_t i = 0; i < returned; i++) {
            if (out_pages) out_pages[i] = res[i].id;
            if (out_dists) out_dists[i] = (float)res[i].dist;
        }
        if (out_meta) {
            out_meta->top_k = top_k;
            out_meta->returned = returned;
            out_meta->nodes_visited = nodes_visited;
            out_meta->leaf_evals = leaf_evals;
            out_meta->search_pages = leaf_evals;
            out_meta->used_hierarchical_index = used_hier;
            out_meta->index_levels = n_levels;
        }
        p->stats.index_queries++;
        p->stats.index_nodes_visited += nodes_visited;
        p->stats.index_leaf_evals += leaf_evals;
        free(cur); free(nxt); free(res);
        return PAGER_OK;
    }

    /* Linear fallback. */
    uint32_t n_res = 0u;
    for (uint32_t i = 0; i < l->n_pages; i++) {
        double d = pager_leaf_distance(p, layer, i, query);
        leaf_evals++;
        pager_candidate_insert(res, &n_res, cap, i, d);
    }
    uint32_t returned = n_res;
    for (uint32_t i = 0; i < returned; i++) {
        if (out_pages) out_pages[i] = res[i].id;
        if (out_dists) out_dists[i] = (float)res[i].dist;
    }
    if (out_meta) {
        out_meta->top_k = top_k;
        out_meta->returned = returned;
        out_meta->nodes_visited = 0u;
        out_meta->leaf_evals = leaf_evals;
        out_meta->search_pages = leaf_evals;
        out_meta->used_hierarchical_index = false;
        out_meta->index_levels = n_levels;
    }
    p->stats.index_queries++;
    p->stats.index_leaf_evals += leaf_evals;
    free(cur); free(nxt); free(res);
    return PAGER_OK;
}

/* ---------------- Compaction, cache query, output ring ---------------- */

typedef struct {
    WuBuKVFSPager *p;
    uint32_t start_layer;
    uint32_t end_layer;
    int rc;
} PagerBuildJob;

static void *pager_build_layers_worker(void *arg)
{
    PagerBuildJob *job = (PagerBuildJob *)arg;
    job->rc = PAGER_OK;
    for (uint32_t l = job->start_layer; l < job->end_layer; l++) {
        int rc = wubu_kvfs_pager_index_build(job->p, l);
        if (rc != PAGER_OK) {
            job->rc = rc;
            break;
        }
    }
    return NULL;
}

/* Atomic compaction bumps layer epochs, drains slots, then rebuilds each
 * layer's quantized index in parallel; thresholds come from cfg
 * (WuBuConfig-style fields, --kvfs-pager-* CLI overrides). */
int wubu_kvfs_pager_compact(WuBuKVFSPager *p)
{
    if (!p || !p->opened) return PAGER_EINVAL;
    if (!isfinite((double)p->cfg.curvature) ||
        !isfinite((double)p->cfg.max_norm2_ratio)) {
        return PAGER_EFINITE;
    }
    int frc = wubu_kvfs_pager_flush(p);
    if (frc != PAGER_OK) return frc;

    /* Atomic cache snapshot: bump every layer epoch before draining slots so
     * an in-flight prefetch can never publish a stale generation afterward. */
    p->tick++;
    for (uint32_t l = 0; l < p->cfg.n_layers; l++) {
        (void)pager_layer_epoch_bump(&p->layers[l].l);
    }
    for (uint32_t i = 0; i < p->cfg.ram_page_budget; i++) {
        pager_release_slot(p, &p->slots[i]);
    }
    uint64_t removed = 0u;
    (void)pager_remove_tmp_files(p->cfg.dir_path, &removed);
    if (p->journal_fd >= 0) {
        int trc = ftruncate(p->journal_fd, 0);
        (void)trc;
        (void)fsync(p->journal_fd);
    }

    uint32_t n_layers = p->cfg.n_layers;
    if (n_layers == 0u) return PAGER_EINVAL;
    int cpus = pager_cpu_count();
    uint32_t n_workers = 1u;
    if (n_layers > 1u) {
        n_workers = (uint32_t)cpus;
        if (n_workers > n_layers) n_workers = n_layers;
        if (n_workers > 64u) n_workers = 64u;
        if (n_workers < 1u) n_workers = 1u;
    }
    if (n_workers <= 1u) {
        for (uint32_t l = 0; l < n_layers; l++) {
            int rc = wubu_kvfs_pager_index_build(p, l);
            if (rc != PAGER_OK) return rc;
        }
        return PAGER_OK;
    }
    PagerBuildJob jobs[64];
    pthread_t tids[64];
    bool created[64];
    memset(created, 0, sizeof(created));
    int first_rc = PAGER_OK;
    for (uint32_t i = 0; i < n_workers; i++) {
        jobs[i].p = p;
        jobs[i].start_layer = (uint32_t)(((uint64_t)n_layers * i) / n_workers);
        jobs[i].end_layer = (uint32_t)(((uint64_t)n_layers * (i + 1u)) / n_workers);
        jobs[i].rc = PAGER_OK;
        if (pthread_create(&tids[i], NULL, pager_build_layers_worker, &jobs[i]) == 0) {
            created[i] = true;
        } else {
            (void)pager_build_layers_worker(&jobs[i]);
        }
    }
    for (uint32_t i = 0; i < n_workers; i++) {
        if (created[i]) (void)pthread_join(tids[i], NULL);
        if (jobs[i].rc != PAGER_OK && first_rc == PAGER_OK) first_rc = jobs[i].rc;
    }
    return first_rc;
}

/* Residency check uses the state-machine epoch so a stale or quantized page
 * can never report a hit; thresholds come from cfg (WuBuConfig-style fields,
 * --kvfs-pager-* CLI overrides, range validated). */
bool wubu_kvfs_pager_cache_contains(const WuBuKVFSPager *p, uint32_t layer,
                                    uint32_t page_idx)
{
    if (!p || !p->opened || !p->slots || !p->layers) return false;
    if (layer >= p->cfg.n_layers) return false;
    if (!isfinite((double)p->cfg.curvature) ||
        !isfinite((double)p->cfg.max_norm2_ratio)) {
        return false;
    }
    for (uint32_t i = 0; i < p->cfg.ram_page_budget; i++) {
        const WuBuKVFSPagerSlot *s = &p->slots[i];
        if (!pager_slot_is_current(p, s)) continue;
        if (s->layer == layer && s->page_idx == page_idx) return true;
    }
    return false;
}

bool wubu_kvfs_pager_page_resident(WuBuKVFSPager *p, uint32_t layer,
                                   uint32_t page_idx)
{
    return wubu_kvfs_pager_cache_contains(p, layer, page_idx);
}

int wubu_kvfs_pager_output_push(WuBuKVFSPager *p, uint32_t token)
{
    if (!p || !p->opened || !p->output_ring || p->output_ring_capacity == 0u) return -1;
    uint32_t cap = p->output_ring_capacity;
    if (p->output_ring_count < cap) {
        uint32_t tail = (p->output_ring_head + p->output_ring_count) % cap;
        p->output_ring[tail] = token;
        p->output_ring_count++;
    } else {
        p->output_ring[p->output_ring_head] = token;
        p->output_ring_head = (p->output_ring_head + 1u) % cap;
    }
    p->output_generated++;
    return 0;
}

uint32_t wubu_kvfs_pager_output_ring_count(const WuBuKVFSPager *p)
{
    return (p && p->opened) ? p->output_ring_count : 0u;
}

uint64_t wubu_kvfs_pager_output_generated(const WuBuKVFSPager *p)
{
    return (p && p->opened) ? p->output_generated : 0u;
}

void wubu_kvfs_pager_stats(const WuBuKVFSPager *p, WuBuKVFSPagerStats *out)
{
    if (!out) return;
    if (!p) {
        memset(out, 0, sizeof(*out));
        return;
    }
    *out = p->stats;
    /* Keep index telemetry merged in the stats view. */
    out->index_nodes = 0u;
    for (uint32_t l = 0; l < p->cfg.n_layers && p->layers; l++) {
        out->index_nodes += p->layers[l].l.total_nodes;
    }
}

/* ---------------- Synthetic needle-in-a-haystack benchmark ---------------- */

static uint64_t pager_rng_next(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static float pager_rng_sym(uint64_t *state)
{
    uint64_t r = pager_rng_next(state);
    return (float)(((double)(r >> 11) * (1.0 / 9007199254740992.0) - 0.5) * 2.0);
}

static void pager_unique_dir(const WuBuKVFSPagerConfig *base,
                             const WuBuKVFSPagerNeedleConfig *ncfg,
                             char *out, size_t cap)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    char suffix[128];
    snprintf(suffix, sizeof(suffix), "needle_%llu_%llu_%ld",
             (unsigned long long)ncfg->seed,
             (unsigned long long)ts.tv_nsec,
             (long)getpid());
    size_t slen = strlen(suffix);
    size_t blen = strlen(base->dir_path);
    if (cap == 0u) return;
    if (slen + 2u >= cap) {
        snprintf(out, cap, "%s", suffix);
        return;
    }
    if (blen + slen + 2u >= cap) blen = cap - slen - 2u;
    memcpy(out, base->dir_path, blen);
    out[blen] = '/';
    memcpy(out + blen + 1u, suffix, slen + 1u);
}

static size_t pager_peak_rss_bytes(void)
{
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0u;
    return (size_t)ru.ru_maxrss * 1024u;
}

/* ---------------- Benchmark telemetry + deterministic probes ---------------- */

typedef struct {
    uint32_t cases;
    uint32_t failures;
} PagerProbeResult;

typedef struct {
    double   p50_query_sec;
    double   p99_query_sec;
    double   mean_query_sec;
    uint64_t io_read_bytes;
    uint64_t io_write_bytes;
    uint64_t io_total_bytes;
    double   io_amplification;
    double   cache_hit_rate;
    double   retrieval_recall;
    double   retrieval_hit_rate;
    double   storage_reduction;
    double   max_landmark_norm2;
    uint32_t pages_int4;
    uint32_t pages_int8;
    uint32_t pages_fp16;
    uint32_t boundary_cases;
    uint32_t boundary_failures;
    uint32_t quant_oracle_cases;
    uint32_t quant_oracle_failures;
    uint32_t cache_oracle_cases;
    uint32_t cache_oracle_failures;
    uint32_t demand_faults;
    uint32_t prefetch_faults;
    uint32_t fuzz_cases;
    uint32_t fuzz_failures;
    uint32_t journal_cases;
    uint32_t journal_failures;
    uint32_t recovery_cases;
    uint32_t recovery_failures;
    uint32_t append_cases;
    uint32_t append_failures;
    uint32_t index_cases;
    uint32_t index_failures;
    uint32_t bench_cases;
    uint32_t bench_failures;
    uint32_t row_scale_cases;
    uint32_t row_scale_failures;
    uint32_t checkpoint_cases;
    uint32_t checkpoint_failures;
    uint32_t oracle_checked;
    uint32_t oracle_matches;
} PagerBenchTelemetry;

static void pager_probe_record(PagerProbeResult *r, bool ok)
{
    if (!r) return;
    r->cases++;
    if (!ok) r->failures++;
}

static double pager_percentile_sorted(const double *sorted, uint32_t n, double q)
{
    if (!sorted || n == 0u) return 0.0;
    if (!(q > 0.0)) return sorted[0];
    if (q >= 1.0) return sorted[n - 1u];
    uint32_t rank = (uint32_t)ceil(q * (double)n);
    if (rank == 0u) rank = 1u;
    if (rank > n) rank = n;
    return sorted[rank - 1u];
}

static int pager_cmp_double(const void *a, const void *b)
{
    double da = *(const double *)a;
    double db = *(const double *)b;
    if (da < db) return -1;
    if (da > db) return 1;
    return 0;
}

/* Boundary + fuzz lengths for the tensor quantization path: empty, singleton,
 * unaligned, non-multiple-width and capacity-limit shapes, then every length
 * from one to one thousand.  Returns deterministic pass/fail counts. */
static PagerProbeResult pager_quant_boundary_probe(void)
{
    enum { PAGER_PROBE_MAX_ELEMS = 2000 };
    PagerProbeResult r;
    memset(&r, 0, sizeof(r));
    float in[PAGER_PROBE_MAX_ELEMS];
    float out[PAGER_PROBE_MAX_ELEMS];
    uint8_t qbuf[PAGER_PROBE_MAX_ELEMS * 2u];
    memset(in, 0, sizeof(in));
    memset(out, 0, sizeof(out));
    memset(qbuf, 0, sizeof(qbuf));

    float mn = 0.0f, sc = 0.0f;
    pager_probe_record(&r, pager_encode_tensor(NULL, 0u,
                                               WUBU_KVFS_PAGER_QUANT_INT8,
                                               1.0, &mn, &sc, NULL) == PAGER_OK);
    pager_probe_record(&r, pager_decode_tensor(NULL, 0u,
                                               WUBU_KVFS_PAGER_QUANT_INT8,
                                               1.0, 0.0f, 0.0f, NULL) == PAGER_OK);
    pager_probe_record(&r, pager_tensor_bytes(2u, 3u,
                                              WUBU_KVFS_PAGER_QUANT_FP16) == 12u);
    pager_probe_record(&r, pager_tensor_bytes(UINT32_MAX, UINT32_MAX,
                                              WUBU_KVFS_PAGER_QUANT_FP16) == 0u);

    in[0] = 0.75f;
    in[1] = -0.25f;
    in[2] = 1.5f;
    for (uint32_t mode = 0u; mode <= WUBU_KVFS_PAGER_QUANT_FP16; mode++) {
        mn = 0.0f;
        sc = 0.0f;
        bool ok = (pager_encode_tensor(in, 1u, mode, 1.0, &mn, &sc, qbuf) == PAGER_OK);
        if (ok) {
            ok = (pager_decode_tensor(qbuf, 1u, mode, 1.0, mn, sc, out) == PAGER_OK);
        }
        if (ok) ok = (out[0] == 0.75f);
        pager_probe_record(&r, ok);

        /* Unaligned length seven. */
        ok = (pager_encode_tensor(in, 7u, mode, 1.0, &mn, &sc, qbuf) == PAGER_OK);
        if (ok) {
            ok = (pager_decode_tensor(qbuf, 7u, mode, 1.0, mn, sc, out) == PAGER_OK);
        }
        pager_probe_record(&r, ok);
    }

    for (uint32_t n = 1u; n <= 1000u; n++) {
        uint32_t elems = n * 2u;
        for (uint32_t i = 0; i < elems; i++) {
            double x = sin(0.013 * (double)(i + 1u) + 0.37 * (double)n);
            in[i] = (float)(x * (1.0 + (double)(n % 7u)));
        }
        uint32_t mode = (n - 1u) % 3u;
        mn = 0.0f;
        sc = 0.0f;
        bool ok = (pager_encode_tensor(in, elems, mode, 1.0, &mn, &sc, qbuf) == PAGER_OK);
        if (ok) {
            ok = (pager_decode_tensor(qbuf, elems, mode, 1.0, mn, sc, out) == PAGER_OK);
        }
        if (ok) {
            for (uint32_t i = 0; i < elems; i++) {
                if (!isfinite((double)out[i])) {
                    ok = false;
                    break;
                }
            }
        }
        pager_probe_record(&r, ok);
    }

    /* Odd-length INT4 packing must zero the unused padding nibble even when
     * the destination buffer arrives full of stale bytes. */
    memset(qbuf, 0xFF, sizeof(qbuf));
    mn = 0.0f;
    sc = 0.0f;
    bool det = pager_encode_tensor(in, 3u, WUBU_KVFS_PAGER_QUANT_INT4, 1.0,
                                   &mn, &sc, qbuf) == PAGER_OK;
    det = det && ((qbuf[1] & 0xF0u) == 0u);
    pager_probe_record(&r, det);

    in[0] = NAN;
    mn = 0.0f;
    sc = 0.0f;
    pager_probe_record(&r, pager_encode_tensor(in, 1u, WUBU_KVFS_PAGER_QUANT_INT8,
                                               1.0, &mn, &sc, qbuf) == PAGER_EFINITE);
    return r;
}

/* Differential oracle for tensor quantization: reference code computes the
 * dynamic range, scale metadata, packed bits and dequantized values without
 * calling pager_quant_levels(), pager_encode_tensor() or pager_decode_tensor().
 * Discrete bytes and metadata must match exactly; numeric reconstruction is
 * compared with a 1e-4 relative tolerance. */
static PagerProbeResult pager_quant_oracle_probe(void)
{
    enum { PAGER_ORACLE_MAX_ELEMS = 4096 };
    PagerProbeResult r;
    memset(&r, 0, sizeof(r));
    float *in = (float *)malloc(PAGER_ORACLE_MAX_ELEMS * sizeof(float));
    float *got = (float *)malloc(PAGER_ORACLE_MAX_ELEMS * sizeof(float));
    float *ref = (float *)malloc(PAGER_ORACLE_MAX_ELEMS * sizeof(float));
    uint8_t *got_q = (uint8_t *)malloc(PAGER_ORACLE_MAX_ELEMS * 2u);
    uint8_t *ref_q = (uint8_t *)malloc(PAGER_ORACLE_MAX_ELEMS * 2u);
    if (!in || !got || !ref || !got_q || !ref_q) {
        free(in); free(got); free(ref); free(got_q); free(ref_q);
        pager_probe_record(&r, false);
        return r;
    }

    for (uint32_t seed = 0u; seed < 16u; seed++) {
        uint64_t st = 0xD1B54A32D192ED03ull ^ ((uint64_t)seed << 32);
        for (uint32_t c = 0u; c < 24u; c++) {
            size_t n = 1u + (size_t)(pager_rng_next(&st) % 257u);
            uint32_t mode = (seed + c) % (WUBU_KVFS_PAGER_QUANT_FP16 + 1u);
            double cs = 0.25 + (double)(pager_rng_next(&st) % 1024u) / 256.0;
            double amp = ((c & 7u) == 0u) ? 0.02 : 2.0;
            for (size_t i = 0u; i < n; i++) {
                in[i] = (float)((double)pager_rng_sym(&st) * amp);
            }
            size_t qbytes = (mode == WUBU_KVFS_PAGER_QUANT_INT4)
                                ? (n + 1u) / 2u
                                : (mode == WUBU_KVFS_PAGER_QUANT_INT8
                                       ? n : 2u * n);
            memset(got_q, 0, qbytes);
            memset(ref_q, 0, qbytes);
            float gmn = 0.0f, gsc = 0.0f, rmn = 0.0f, rsc = 0.0f;
            int gerc = pager_encode_tensor(in, n, mode, cs, &gmn, &gsc, got_q);
            pager_ref_encode_tensor(in, n, mode, cs, &rmn, &rsc, ref_q);
            bool ok = gerc == PAGER_OK && gmn == rmn && gsc == rsc &&
                      memcmp(got_q, ref_q, qbytes) == 0;
            if (ok) {
                int gdrc = pager_decode_tensor(got_q, n, mode, cs, gmn, gsc, got);
                pager_ref_decode_tensor(ref_q, n, mode, cs, rmn, rsc, ref);
                ok = gdrc == PAGER_OK;
                for (size_t i = 0u; ok && i < n; i++) {
                    double gv = (double)got[i];
                    double rv = (double)ref[i];
                    double diff = fabs(gv - rv);
                    if (rv == 0.0) ok = diff <= 1e-8;
                    else ok = diff <= 1e-4 * fabs(rv);
                }
            }
            pager_probe_record(&r, ok);
        }
    }

    {
        const size_t n = PAGER_ORACLE_MAX_ELEMS;
        uint64_t st = 0x6A09E667F3BCC909ull;
        double sum_sq = 0.0, lo = 1e30, hi = -1e30;
        for (size_t i = 0u; i < n; i++) {
            in[i] = pager_rng_sym(&st);
            if (in[i] < lo) lo = (double)in[i];
            if (in[i] > hi) hi = (double)in[i];
        }
        float mn = 0.0f, sc = 0.0f;
        int erc = pager_encode_tensor(in, n, WUBU_KVFS_PAGER_QUANT_INT8,
                                      1.0, &mn, &sc, got_q);
        int drc = (erc == PAGER_OK)
                      ? pager_decode_tensor(got_q, n, WUBU_KVFS_PAGER_QUANT_INT8,
                                            1.0, mn, sc, got)
                      : erc;
        for (size_t i = 0u; i < n; i++) {
            double d = (double)got[i] - (double)in[i];
            sum_sq += d * d;
        }
        double range = hi - lo;
        double nrmse = (range > 0.0) ? sqrt(sum_sq / (double)n) / range : 0.0;
        size_t q8_bytes = pager_tensor_bytes(1u, (uint32_t)n,
                                             WUBU_KVFS_PAGER_QUANT_INT8);
        double reduction = q8_bytes > 0u
                               ? (4.0 * (double)n / (double)q8_bytes)
                               : 0.0;
        pager_probe_record(&r, erc == PAGER_OK && drc == PAGER_OK &&
                              isfinite(nrmse) && nrmse <= 0.01 &&
                              reduction >= 3.0);
    }

    {
        uint8_t q[4] = { 0u, 0u, 0u, 0u };
        float out[4];
        pager_probe_record(&r, pager_decode_tensor(q, 4u,
                              WUBU_KVFS_PAGER_QUANT_INT8, 1.0, NAN, 1.0f, out) != PAGER_OK);
        pager_probe_record(&r, pager_decode_tensor(q, 4u,
                              WUBU_KVFS_PAGER_QUANT_INT8, 1.0, 0.0f, -1.0f, out) != PAGER_OK);
        pager_probe_record(&r, pager_decode_tensor(q, 4u,
                              WUBU_KVFS_PAGER_QUANT_INT8, 1.0, 0.0f, INFINITY, out) != PAGER_OK);
        pager_probe_record(&r, pager_decode_tensor(q, 4u, 99u,
                              1.0, 0.0f, 1.0f, out) != PAGER_OK);
    }

    free(in);
    free(got);
    free(ref);
    free(got_q);
    free(ref_q);
    return r;
}

static void pager_cache_probe_dir(const WuBuKVFSPagerConfig *base,
                                  const char *tag, uint64_t seed,
                                  char *out, size_t cap)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    char suffix[160];
    snprintf(suffix, sizeof(suffix), "%s_%ld_%llu_%llu", tag,
             (long)getpid(), (unsigned long long)seed,
             (unsigned long long)ts.tv_nsec);
    size_t slen = strlen(suffix);
    size_t blen = strlen(base->dir_path);
    if (cap == 0u) return;
    if (slen + 2u >= cap) blen = 0u;
    else if (blen + slen + 2u >= cap) blen = cap - slen - 2u;
    memcpy(out, base->dir_path, blen);
    out[blen] = '/';
    memcpy(out + blen + 1u, suffix, slen + 1u);
    (void)pager_rm_rf(out);
    (void)pager_mkdir_p(out);
}

static bool pager_cache_direct_contains(const WuBuKVFSPager *p,
                                        uint32_t layer, uint32_t page_idx)
{
    if (!p || !p->slots || !p->layers || layer >= p->cfg.n_layers) return false;
    uint64_t epoch = atomic_load_explicit(&p->layers[layer].l.cache_epoch,
                                          memory_order_acquire);
    for (uint32_t i = 0u; i < p->cfg.ram_page_budget; i++) {
        const WuBuKVFSPagerSlot *s = &p->slots[i];
        uint32_t st = atomic_load_explicit(&s->state, memory_order_acquire);
        if (s->occupied && (st == PAGER_SLOT_RESIDENT ||
                            st == PAGER_SLOT_PREFETCH) &&
            s->layer == layer && s->page_idx == page_idx &&
            s->cache_epoch == epoch) {
            return true;
        }
    }
    return false;
}

/* Per-layer error-budget selection: a low-energy layer packs below its
 * requested ceiling while a high-magnitude layer keeps full precision. */
static PagerProbeResult pager_layer_mode_probe(const WuBuKVFSPagerConfig *base)
{
    PagerProbeResult r;
    memset(&r, 0, sizeof(r));
    WuBuKVFSPagerConfig cfg = *base;
    cfg.n_layers = 2u;
    cfg.d_model = 4u;
    cfg.page_tokens = 2u;
    cfg.max_ctx = 16u;
    cfg.max_gen = 16u;
    cfg.ram_page_budget = 4u;
    cfg.prefetch_depth = 0u;
    cfg.quant_mode = WUBU_KVFS_PAGER_QUANT_FP16;
    cfg.journal_enabled = false;
    cfg.sync_on_write = false;
    cfg.recover_on_open = false;
    char dir[WUBU_KVFS_PAGER_PATH_MAX];
    pager_cache_probe_dir(base, "layer_mode", 0x91u, dir, sizeof(dir));
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dir);

    WuBuKVFSPager p;
    if (wubu_kvfs_pager_open(&p, &cfg) != PAGER_OK) {
        pager_probe_record(&r, false);
        (void)pager_rm_rf(dir);
        return r;
    }
    float k_lo[8], v_lo[8], k_hi[8], v_hi[8];
    for (uint32_t i = 0u; i < 8u; i++) {
        k_lo[i] = (i & 1u) ? 1e-4f : -1e-4f;
        v_lo[i] = (i & 1u) ? -1e-4f : 1e-4f;
        k_hi[i] = (i & 1u) ? 64.0f : -64.0f;
        v_hi[i] = (i & 1u) ? 32.0f : -32.0f;
    }
    bool ok = wubu_kvfs_pager_append_tokens(&p, 0u, k_lo, v_lo, 2u, NULL) == PAGER_OK &&
              wubu_kvfs_pager_append_tokens(&p, 1u, k_hi, v_hi, 2u, NULL) == PAGER_OK;
    WuBuKVFSPagerPageInfo lo, hi;
    ok = ok && wubu_kvfs_pager_page_info(&p, 0u, 0u, &lo) == PAGER_OK &&
         wubu_kvfs_pager_page_info(&p, 1u, 0u, &hi) == PAGER_OK;
    pager_probe_record(&r, ok &&
                          lo.quant_mode < WUBU_KVFS_PAGER_QUANT_FP16 &&
                          hi.quant_mode == WUBU_KVFS_PAGER_QUANT_FP16);

    wubu_kvfs_pager_close(&p);
    (void)pager_rm_rf(dir);
    return r;
}

/* Config/CLI roundtrip probe: every threshold override is parsed, range
 * validated and folded into the config fingerprint; malformed or out-of-range
 * overrides must be rejected without mutating the config. */
static PagerProbeResult pager_config_cli_probe(void)
{
    PagerProbeResult r;
    memset(&r, 0, sizeof(r));
    WuBuKVFSPagerConfig base;
    wubu_kvfs_pager_default_config(&base, 2u, 32u);
    uint64_t f0 = pager_config_fingerprint(&base);
    pager_probe_record(&r, f0 != 0u);

    WuBuKVFSPagerConfig cfg = base;
    bool ok = pager_config_apply_cli(&cfg, "--kvfs-pager-quant=fp16") == PAGER_OK &&
              cfg.quant_mode == WUBU_KVFS_PAGER_QUANT_FP16 &&
              pager_config_fingerprint(&cfg) != f0;
    pager_probe_record(&r, ok);

    cfg = base;
    ok = pager_config_apply_cli(&cfg, "--kvfs-pager-quant=int4") == PAGER_OK &&
         cfg.quant_mode == WUBU_KVFS_PAGER_QUANT_INT4 &&
         pager_config_apply_cli(&cfg, "--kvfs-pager-fanout=16") == PAGER_OK &&
         cfg.index_fanout == 16u &&
         pager_config_apply_cli(&cfg, "--kvfs-pager-prefetch=0") == PAGER_OK &&
         cfg.prefetch_depth == 0u &&
         pager_config_apply_cli(&cfg, "--kvfs-pager-top-k=12") == PAGER_OK &&
         cfg.top_k == 12u &&
         pager_config_apply_cli(&cfg, "--kvfs-pager-curvature=0.25") == PAGER_OK &&
         fabs(cfg.curvature - 0.25) < 1e-12 &&
         pager_config_apply_cli(&cfg, "--kvfs-pager-journal=0") == PAGER_OK &&
         !cfg.journal_enabled;
    pager_probe_record(&r, ok);

    cfg = base;
    pager_probe_record(&r, pager_config_apply_cli(&cfg, "--kvfs-pager-quant=9") != PAGER_OK);
    pager_probe_record(&r, pager_config_apply_cli(&cfg, "--kvfs-pager-page-tokens=0") != PAGER_OK);
    pager_probe_record(&r, pager_config_apply_cli(&cfg, "--kvfs-pager-fanout=1") != PAGER_OK);
    pager_probe_record(&r, pager_config_apply_cli(&cfg, "--kvfs-pager-top-k=0") != PAGER_OK);
    pager_probe_record(&r, pager_config_apply_cli(&cfg, "--kvfs-pager-prefetch=99") != PAGER_OK);
    pager_probe_record(&r, pager_config_apply_cli(&cfg, "--kvfs-pager-curvature=0") != PAGER_OK);
    pager_probe_record(&r, pager_config_apply_cli(&cfg, "--kvfs-pager-max-norm2-ratio=1.5") != PAGER_OK);
    pager_probe_record(&r, pager_config_apply_cli(&cfg, "--kvfs-pager-unknown=1") != PAGER_OK);
    pager_probe_record(&r, pager_config_apply_cli(&cfg, "no-prefix=1") != PAGER_OK);
    pager_probe_record(&r, pager_config_fingerprint(&cfg) == f0);

    cfg = base;
    cfg.prefetch_depth ^= 1u;
    pager_probe_record(&r, pager_config_fingerprint(&cfg) != f0);
    cfg = base;
    cfg.curvature_scale_max += 1.0;
    pager_probe_record(&r, pager_config_fingerprint(&cfg) != f0);
    cfg = base;
    cfg.sync_on_write = !cfg.sync_on_write;
    pager_probe_record(&r, pager_config_fingerprint(&cfg) != f0);
    return r;
}

/* Deterministic 10k-operation cache state-machine oracle.  Every cache query
 * is checked against an independent slot scan, every read compares decoded
 * page contents against the source vectors, and compaction must leave zero
 * resident pages in the next epoch. */
static PagerProbeResult pager_cache_oracle_probe(const WuBuKVFSPagerConfig *base,
                                                 uint64_t seed)
{
    enum { PAGER_CACHE_ORACLE_PAGES = 12u, PAGER_CACHE_ORACLE_OPS = 10000u };
    PagerProbeResult r;
    memset(&r, 0, sizeof(r));
    WuBuKVFSPagerConfig cfg = *base;
    cfg.n_layers = 1u;
    cfg.d_model = 8u;
    cfg.page_tokens = 4u;
    cfg.max_ctx = 64u;
    cfg.max_gen = 64u;
    cfg.ram_page_budget = 3u;
    cfg.prefetch_depth = 0u;
    cfg.quant_mode = WUBU_KVFS_PAGER_QUANT_FP16;
    cfg.journal_enabled = false;
    cfg.sync_on_write = false;
    cfg.recover_on_open = false;
    char dir[WUBU_KVFS_PAGER_PATH_MAX];
    pager_cache_probe_dir(base, "cache_oracle", seed, dir, sizeof(dir));
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dir);

    WuBuKVFSPager p;
    if (wubu_kvfs_pager_open(&p, &cfg) != PAGER_OK) {
        pager_probe_record(&r, false);
        (void)pager_rm_rf(dir);
        return r;
    }

    float expected_k[PAGER_CACHE_ORACLE_PAGES * 4u * 8u];
    float expected_v[PAGER_CACHE_ORACLE_PAGES * 4u * 8u];
    for (uint32_t page = 0u; page < PAGER_CACHE_ORACLE_PAGES; page++) {
        float *pk = expected_k + (size_t)page * 4u * 8u;
        float *pv = expected_v + (size_t)page * 4u * 8u;
        for (uint32_t i = 0u; i < 4u * 8u; i++) {
            int a = (int)((page * 29u + i * 7u) % 33u) - 16;
            int b = (int)((page * 13u + i * 11u) % 33u) - 16;
            pk[i] = (float)a / 16.0f;
            pv[i] = (float)b / 16.0f;
        }
        if (wubu_kvfs_pager_append_tokens(&p, 0u, pk, pv, 4u, NULL) != PAGER_OK) {
            pager_probe_record(&r, false);
            wubu_kvfs_pager_close(&p);
            (void)pager_rm_rf(dir);
            return r;
        }
    }
    for (uint32_t i = 0u; i < p.cfg.ram_page_budget; i++) {
        const WuBuKVFSPagerSlot *s = &p.slots[i];
        if (!s->k_buf) continue;
        pager_probe_record(&r, ((uintptr_t)s->k_buf % 64u) == 0u &&
                               ((uintptr_t)s->v_buf % 64u) == 0u &&
                               ((uintptr_t)s->landmark_scratch % 64u) == 0u);
    }
    if (wubu_kvfs_pager_compact(&p) != PAGER_OK) {
        pager_probe_record(&r, false);
    }

    uint64_t st = seed ^ 0xA0761D6478BD642Full;
    float rk[4u * 8u], rv[4u * 8u];
    for (uint32_t op = 0u; op < PAGER_CACHE_ORACLE_OPS; op++) {
        uint32_t page = (uint32_t)(pager_rng_next(&st) %
                                   (uint64_t)PAGER_CACHE_ORACLE_PAGES);
        uint64_t pick = pager_rng_next(&st) % 100u;
        bool ok = true;
        if (op > 0u && (op % 1000u) == 0u) {
            ok = (wubu_kvfs_pager_compact(&p) == PAGER_OK);
            for (uint32_t q = 0u; ok && q < PAGER_CACHE_ORACLE_PAGES; q++) {
                uint64_t epoch0 = atomic_load_explicit(
                    &p.layers[0].l.cache_epoch, memory_order_acquire);
                ok = !wubu_kvfs_pager_cache_contains(&p, 0u, q) &&
                     !pager_cache_direct_contains(&p, 0u, q) &&
                     wubu_kvfs_pager_page_resident(&p, 0u, q) == false &&
                     p.layers[0].l.cache_epoch == epoch0;
            }
        } else if (pick < 55u) {
            bool got = wubu_kvfs_pager_cache_contains(&p, 0u, page);
            bool ref = pager_cache_direct_contains(&p, 0u, page);
            ok = got == ref &&
                 wubu_kvfs_pager_page_resident(&p, 0u, page) == got;
        } else if (pick < 75u) {
            uint32_t depth = 1u + (uint32_t)(pager_rng_next(&st) % 3u);
            ok = wubu_kvfs_pager_prefetch(&p, 0u, page, depth) == PAGER_OK;
        } else {
            uint32_t count = 0u;
            int rc = wubu_kvfs_pager_read_page(&p, 0u, page, rk, rv, &count);
            ok = rc == PAGER_OK && count == 4u;
            const float *pk = expected_k + (size_t)page * 4u * 8u;
            const float *pv = expected_v + (size_t)page * 4u * 8u;
            for (uint32_t i = 0u; ok && i < 4u * 8u; i++) {
                ok = memcmp(&rk[i], &pk[i], sizeof(float)) == 0 &&
                     memcmp(&rv[i], &pv[i], sizeof(float)) == 0;
            }
        }
        if (ok && !pager_cache_direct_contains(&p, 0u, page)) {
            ok = !wubu_kvfs_pager_cache_contains(&p, 0u, page);
        }
        pager_probe_record(&r, ok);
    }
    WuBuKVFSPagerStats stats;
    wubu_kvfs_pager_stats(&p, &stats);
    pager_probe_record(&r, stats.resident_pages <= cfg.ram_page_budget);

    wubu_kvfs_pager_close(&p);
    (void)pager_rm_rf(dir);
    return r;
}

static void pager_fault_probe_one(const WuBuKVFSPagerConfig *base, uint32_t depth,
                                  uint64_t seed, uint32_t *out_misses,
                                  PagerProbeResult *r)
{
    WuBuKVFSPagerConfig cfg = *base;
    cfg.n_layers = 1u;
    cfg.d_model = 8u;
    cfg.page_tokens = 4u;
    cfg.max_ctx = 64u;
    cfg.max_gen = 64u;
    cfg.ram_page_budget = 8u;
    cfg.prefetch_depth = depth;
    cfg.quant_mode = WUBU_KVFS_PAGER_QUANT_FP16;
    cfg.journal_enabled = false;
    cfg.sync_on_write = false;
    cfg.recover_on_open = false;
    char dir[WUBU_KVFS_PAGER_PATH_MAX];
    pager_cache_probe_dir(base, "fault_oracle", seed, dir, sizeof(dir));
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dir);
    WuBuKVFSPager p;
    if (wubu_kvfs_pager_open(&p, &cfg) != PAGER_OK) {
        pager_probe_record(r, false);
        *out_misses = 0u;
        (void)pager_rm_rf(dir);
        return;
    }
    float k[4u * 8u], v[4u * 8u];
    for (uint32_t page = 0u; page < 4u; page++) {
        for (uint32_t i = 0u; i < 4u * 8u; i++) {
            k[i] = (float)((int)((page + i) % 17u) - 8) / 16.0f;
            v[i] = (float)((int)((page * 3u + i) % 17u) - 8) / 16.0f;
        }
        pager_probe_record(r, wubu_kvfs_pager_append_tokens(
                                  &p, 0u, k, v, 4u, NULL) == PAGER_OK);
    }
    pager_probe_record(r, wubu_kvfs_pager_compact(&p) == PAGER_OK);
    float rk[4u * 8u], rv[4u * 8u];
    for (uint32_t page = 0u; page < 4u; page++) {
        uint32_t count = 0u;
        pager_probe_record(r, wubu_kvfs_pager_read_page(
                                  &p, 0u, page, rk, rv, &count) == PAGER_OK &&
                              count == 4u);
    }
    WuBuKVFSPagerStats stats;
    wubu_kvfs_pager_stats(&p, &stats);
    *out_misses = (uint32_t)stats.cache_misses;
    wubu_kvfs_pager_close(&p);
    (void)pager_rm_rf(dir);
}

/* 10,000 deterministic extreme-scale inputs through the ball projection and
 * quantize/dequantize path: every output must remain finite. */
static PagerProbeResult pager_finite_fuzz_probe(const WuBuKVFSPagerConfig *cfg)
{
    enum { PAGER_FUZZ_CASES = 10000, PAGER_FUZZ_DIM = 8 };
    PagerProbeResult r;
    memset(&r, 0, sizeof(r));
    float in[PAGER_FUZZ_DIM];
    float projected[PAGER_FUZZ_DIM];
    float out[PAGER_FUZZ_DIM];
    uint8_t qbuf[PAGER_FUZZ_DIM * 2u];
    double c = (cfg && isfinite(cfg->curvature) && cfg->curvature > 0.0)
                   ? cfg->curvature : 1.0;
    double ratio = pager_effective_norm_ratio(cfg);
    if (!(ratio > 0.0)) ratio = 0.999;
    for (uint32_t k = 0; k < PAGER_FUZZ_CASES; k++) {
        uint64_t st = 0x9E3779B97F4A7C15ull ^ ((uint64_t)k * 0xBF58476D1CE4E5B9ull);
        uint64_t bits = pager_rng_next(&st);
        int exp = (int)(bits % 241u) - 120;
        double mant = 1.0 + (double)((bits >> 8) & 0xFFFFu) / 65536.0;
        double mag = ldexp(mant, exp);
        if (!isfinite(mag) || mag > (double)FLT_MAX) mag = (double)FLT_MAX;
        for (uint32_t j = 0; j < PAGER_FUZZ_DIM; j++) {
            uint64_t rj = pager_rng_next(&st);
            double sign = (rj & 1u) ? 1.0 : -1.0;
            double f = sign * mag * (0.5 + (double)((rj >> 1) & 0xFFFFu) / 131072.0);
            if (!isfinite(f)) f = sign * (double)FLT_MAX;
            if (f > (double)FLT_MAX) f = (double)FLT_MAX;
            if (f < -(double)FLT_MAX) f = -(double)FLT_MAX;
            in[j] = (float)f;
            if ((k % 37u) == 0u && j == 0u) in[j] = (k & 1u) ? INFINITY : NAN;
        }
        memcpy(projected, in, sizeof(projected));
        (void)pager_project_ball(projected, PAGER_FUZZ_DIM, c, ratio);
        bool ok = true;
        for (uint32_t j = 0; j < PAGER_FUZZ_DIM; j++) {
            if (!isfinite((double)projected[j])) ok = false;
        }
        float mn = 0.0f, sc = 0.0f;
        uint32_t mode = k % 3u;
        int erc = pager_encode_tensor(projected, PAGER_FUZZ_DIM, mode, 1.0,
                                      &mn, &sc, qbuf);
        if (erc != PAGER_OK || !isfinite((double)mn) || !isfinite((double)sc)) {
            ok = false;
        } else if (pager_decode_tensor(qbuf, PAGER_FUZZ_DIM, mode, 1.0,
                                       mn, sc, out) != PAGER_OK) {
            ok = false;
        } else {
            for (uint32_t j = 0; j < PAGER_FUZZ_DIM; j++) {
                if (!isfinite((double)out[j])) ok = false;
            }
        }
        uint32_t bm = pager_quant_mode_for_budget(cfg, mode, fabs(mag));
        if (bm > WUBU_KVFS_PAGER_QUANT_FP16) ok = false;
        pager_probe_record(&r, ok);
    }
    return r;
}

/* Deterministic malformed journal corpus: every single-byte corruption of a
 * valid record must be rejected, and each valid state must round-trip. */
static PagerProbeResult pager_journal_fuzz_probe(void)
{
    PagerProbeResult r;
    memset(&r, 0, sizeof(r));
    uint8_t rec[PAGER_JOURNAL_BYTES];
    uint32_t state = 0u, layer = 0u, page = 0u;
    for (uint32_t st = 0u; st <= 1u; st++) {
        pager_journal_pack(rec, st, 3u, 9u);
        bool ok = pager_journal_record_valid(rec, &state, &layer, &page) &&
                  state == st && layer == 3u && page == 9u;
        pager_probe_record(&r, ok);
        for (uint32_t b = 0u; b < PAGER_JOURNAL_BYTES; b++) {
            uint8_t bad[PAGER_JOURNAL_BYTES];
            memcpy(bad, rec, sizeof(bad));
            bad[b] ^= 0x5Au;
            pager_probe_record(&r, !pager_journal_record_valid(bad, NULL, NULL, NULL));
        }
    }
    memset(rec, 0, sizeof(rec));
    pager_probe_record(&r, !pager_journal_record_valid(rec, NULL, NULL, NULL));
    for (size_t n = 0u; n < PAGER_JOURNAL_BYTES; n++) {
        memset(rec, 0xA5, sizeof(rec));
        pager_probe_record(&r, !pager_journal_record_valid(rec, NULL, NULL, NULL));
    }
    return r;
}

/* ---------------- Boundary probes for multi-layer pager paths ---------------- */

static uint32_t pager_probe_count_journal(const char *dir, bool *all_valid)
{
    char jpath[WUBU_KVFS_PAGER_PATH_MAX + 64u];
    pager_journal_path(dir, jpath, sizeof(jpath));
    int fd = open(jpath, O_RDONLY);
    if (fd < 0) {
        if (all_valid) *all_valid = false;
        return 0u;
    }
    uint32_t valid = 0u;
    bool ok = true;
    uint8_t rec[PAGER_JOURNAL_BYTES];
    for (;;) {
        size_t got = 0u;
        while (got < sizeof(rec)) {
            ssize_t n = read(fd, rec + got, sizeof(rec) - got);
            if (n < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (n == 0) break;
            got += (size_t)n;
        }
        if (got == 0u) break;
        if (got != sizeof(rec)) {
            ok = false;
            break;
        }
        if (!pager_journal_record_valid(rec, NULL, NULL, NULL)) {
            ok = false;
            continue;
        }
        valid++;
    }
    (void)close(fd);
    if (all_valid) *all_valid = ok;
    return valid;
}

/* Boundary coverage for open/scan/recover: empty directory, singleton token,
 * unaligned page capacity, non-multiple-width d_model, capacity-limit page id,
 * torn journal tail and curvature/scale extremes. */
static PagerProbeResult pager_recovery_boundary_probe(const WuBuKVFSPagerConfig *base)
{
    PagerProbeResult r;
    memset(&r, 0, sizeof(r));
    char dir[WUBU_KVFS_PAGER_PATH_MAX];

    WuBuKVFSPagerConfig cfg = *base;
    cfg.n_layers = 1u;
    cfg.d_model = 5u;
    cfg.page_tokens = 3u;
    cfg.max_ctx = 9u;
    cfg.max_gen = 8u;
    cfg.ram_page_budget = 2u;
    cfg.prefetch_depth = 0u;
    cfg.quant_mode = WUBU_KVFS_PAGER_QUANT_INT8;
    cfg.journal_enabled = true;
    cfg.sync_on_write = false;
    cfg.recover_on_open = true;

    pager_cache_probe_dir(base, "rec_empty", 0x51u, dir, sizeof(dir));
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dir);
    WuBuKVFSPager p;
    WuBuKVFSPagerRecoveryReport rr;
    bool ok = wubu_kvfs_pager_open(&p, &cfg) == PAGER_OK;
    if (ok) {
        ok = wubu_kvfs_pager_scan(&p) == PAGER_OK;
        wubu_kvfs_pager_close(&p);
    }
    ok = ok && wubu_kvfs_pager_recover(&cfg, &rr) == PAGER_OK &&
         rr.records_scanned == 0u;
    pager_probe_record(&r, ok);
    (void)pager_rm_rf(dir);

    pager_cache_probe_dir(base, "rec_unaligned", 0x52u, dir, sizeof(dir));
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dir);
    float k1[5];
    float v1[5];
    for (uint32_t j = 0; j < 5u; j++) {
        k1[j] = 0.1f * (float)(j + 1u);
        v1[j] = -0.05f * (float)j;
    }
    ok = wubu_kvfs_pager_open(&p, &cfg) == PAGER_OK;
    if (ok) {
        ok = wubu_kvfs_pager_append_tokens(&p, 0u, k1, v1, 1u, NULL) == PAGER_OK;
        ok = ok && wubu_kvfs_pager_flush(&p) == PAGER_OK;
        wubu_kvfs_pager_close(&p);
    }
    ok = ok && wubu_kvfs_pager_recover(&cfg, &rr) == PAGER_OK &&
         rr.committed >= 1u;
    pager_probe_record(&r, ok);
    (void)pager_rm_rf(dir);

    pager_cache_probe_dir(base, "rec_capacity", 0x53u, dir, sizeof(dir));
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dir);
    char jpath[WUBU_KVFS_PAGER_PATH_MAX + 64u];
    pager_journal_path(dir, jpath, sizeof(jpath));
    uint8_t rec[PAGER_JOURNAL_BYTES];
    pager_journal_pack(rec, PAGER_JOURNAL_ST_PENDING, 0u, 3u);
    int fd = open(jpath, O_WRONLY | O_CREAT | O_APPEND, 0644);
    ok = fd >= 0;
    if (fd >= 0) {
        uint8_t torn[PAGER_JOURNAL_BYTES / 2u];
        memcpy(torn, rec, sizeof(torn));
        ok = pager_write_all(fd, rec, sizeof(rec)) == 0 &&
             pager_write_all(fd, torn, sizeof(torn)) == 0;
        (void)close(fd);
    }
    ok = ok && wubu_kvfs_pager_recover(&cfg, &rr) == PAGER_OK &&
         rr.records_scanned >= 2u;
    pager_probe_record(&r, ok);
    (void)pager_rm_rf(dir);

    pager_cache_probe_dir(base, "rec_extreme", 0x54u, dir, sizeof(dir));
    cfg.curvature = 1e300;
    cfg.curvature_scale_min = 1e-300;
    cfg.curvature_scale_max = 1e300;
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dir);
    ok = wubu_kvfs_pager_open(&p, &cfg) == PAGER_OK;
    if (ok) {
        ok = wubu_kvfs_pager_append_tokens(&p, 0u, k1, v1, 1u, NULL) == PAGER_OK;
        ok = ok && wubu_kvfs_pager_flush(&p) == PAGER_OK;
        wubu_kvfs_pager_close(&p);
    }
    ok = ok && wubu_kvfs_pager_recover(&cfg, &rr) == PAGER_OK;
    pager_probe_record(&r, ok);
    (void)pager_rm_rf(dir);

    WuBuKVFSPagerConfig bad = *base;
    bad.curvature = NAN;
    ok = wubu_kvfs_pager_recover(&bad, &rr) == PAGER_EFINITE;
    bad.curvature = base->curvature;
    bad.curvature_scale_max = NAN;
    ok = ok && wubu_kvfs_pager_recover(&bad, &rr) == PAGER_EFINITE;
    pager_probe_record(&r, ok);

    return r;
}

/* Boundary coverage for append_tokens / pager_write_page / journal commit
 * record: empty, singleton, unaligned page capacity, non-multiple-width
 * d_model, capacity limit and CRC completeness of every journal record. */
static PagerProbeResult pager_append_boundary_probe(const WuBuKVFSPagerConfig *base)
{
    PagerProbeResult r;
    memset(&r, 0, sizeof(r));
    char dir[WUBU_KVFS_PAGER_PATH_MAX];
    pager_cache_probe_dir(base, "app_unaligned", 0x61u, dir, sizeof(dir));
    WuBuKVFSPagerConfig cfg = *base;
    cfg.n_layers = 1u;
    cfg.d_model = 5u;
    cfg.page_tokens = 3u;
    cfg.max_ctx = 9u;
    cfg.max_gen = 8u;
    cfg.ram_page_budget = 2u;
    cfg.prefetch_depth = 0u;
    cfg.quant_mode = WUBU_KVFS_PAGER_QUANT_INT8;
    cfg.journal_enabled = true;
    cfg.sync_on_write = false;
    cfg.recover_on_open = false;
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dir);

    WuBuKVFSPager p;
    if (wubu_kvfs_pager_open(&p, &cfg) != PAGER_OK) {
        pager_probe_record(&r, false);
        (void)pager_rm_rf(dir);
        return r;
    }
    float k[9u * 5u], v[9u * 5u];
    for (uint32_t i = 0u; i < 9u * 5u; i++) {
        k[i] = 0.2f * (float)((int)(i % 7u) - 3);
        v[i] = -0.1f * (float)((int)(i % 5u));
    }
    pager_probe_record(&r, wubu_kvfs_pager_append_tokens(&p, 0u, k, v, 0u, NULL) == PAGER_EINVAL);
    pager_probe_record(&r, wubu_kvfs_pager_append_tokens(&p, 0u, NULL, v, 1u, NULL) == PAGER_EINVAL);
    pager_probe_record(&r, wubu_kvfs_pager_append_tokens(&p, 1u, k, v, 1u, NULL) == PAGER_EBOUNDS);
    float nanv[5];
    memcpy(nanv, k, sizeof(nanv));
    nanv[0] = NAN;
    pager_probe_record(&r, wubu_kvfs_pager_append_tokens(&p, 0u, nanv, v, 1u, NULL) == PAGER_EFINITE);
    uint64_t pos = 999u;
    pager_probe_record(&r, wubu_kvfs_pager_append_tokens(&p, 0u, k, v, 1u, &pos) == PAGER_OK && pos == 0u);
    pager_probe_record(&r, wubu_kvfs_pager_append_tokens(&p, 0u, k, v, 8u, &pos) == PAGER_OK && pos == 1u);
    pager_probe_record(&r, wubu_kvfs_pager_append_tokens(&p, 0u, k, v, 1u, NULL) == PAGER_ECAPACITY);
    pager_probe_record(&r, wubu_kvfs_pager_flush(&p) == PAGER_OK);
    bool jvalid = false;
    uint32_t jrecs = pager_probe_count_journal(dir, &jvalid);
    pager_probe_record(&r, jvalid && jrecs >= 3u);
    wubu_kvfs_pager_close(&p);
    (void)pager_rm_rf(dir);
    return r;
}

/* Boundary coverage for index_build / retrieve / pager_leaf_distance: empty,
 * singleton, unaligned corpus, capacity-limit top_k, NaN query and non-finite
 * geometry guards. */
static PagerProbeResult pager_index_boundary_probe(const WuBuKVFSPagerConfig *base)
{
    PagerProbeResult r;
    memset(&r, 0, sizeof(r));
    char dir[WUBU_KVFS_PAGER_PATH_MAX];
    pager_cache_probe_dir(base, "idx_boundary", 0x71u, dir, sizeof(dir));
    WuBuKVFSPagerConfig cfg = *base;
    cfg.n_layers = 1u;
    cfg.d_model = 8u;
    cfg.page_tokens = 2u;
    cfg.max_ctx = 10u;
    cfg.max_gen = 8u;
    cfg.ram_page_budget = 8u;
    cfg.prefetch_depth = 0u;
    cfg.quant_mode = WUBU_KVFS_PAGER_QUANT_INT8;
    cfg.journal_enabled = false;
    cfg.sync_on_write = false;
    cfg.recover_on_open = false;
    cfg.index_fanout = 2u;
    cfg.search_beam = 2u;
    cfg.top_k = 2u;
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dir);

    WuBuKVFSPager p;
    if (wubu_kvfs_pager_open(&p, &cfg) != PAGER_OK) {
        pager_probe_record(&r, false);
        (void)pager_rm_rf(dir);
        return r;
    }
    float zero[8] = { 0.0f };
    uint32_t out_pages[8];
    float out_dists[8];
    WuBuKVFSPagerRetrieveResult meta;
    bool ok = wubu_kvfs_pager_index_build(&p, 0u) == PAGER_OK &&
              wubu_kvfs_pager_retrieve(&p, 0u, zero, 2u, out_pages, out_dists,
                                       &meta) == PAGER_OK &&
              meta.returned == 0u &&
              wubu_kvfs_pager_index_bytes(&p, 0u) == 0u;
    pager_probe_record(&r, ok);

    float k[2u * 8u], v[2u * 8u];
    for (uint32_t i = 0u; i < 2u * 8u; i++) {
        k[i] = 0.05f * (float)(i % 9u);
        v[i] = -0.02f * (float)(i % 5u);
    }
    ok = wubu_kvfs_pager_append_tokens(&p, 0u, k, v, 2u, NULL) == PAGER_OK;
    ok = ok && wubu_kvfs_pager_retrieve(&p, 0u, k, 1u, out_pages, out_dists,
                                        &meta) == PAGER_OK &&
         meta.returned == 1u && !meta.used_hierarchical_index;
    pager_probe_record(&r, ok);
    for (uint32_t page = 1u; page < 5u; page++) {
        for (uint32_t i = 0u; i < 2u * 8u; i++) {
            k[i] = (float)(0.02 * (double)page + 0.01 * (double)(i % 7u));
        }
        pager_probe_record(&r, wubu_kvfs_pager_append_tokens(&p, 0u, k, v, 2u, NULL) == PAGER_OK);
    }
    bool ok2 = wubu_kvfs_pager_index_build(&p, 0u) == PAGER_OK &&
               wubu_kvfs_pager_index_bytes(&p, 0u) > 0u;
    pager_probe_record(&r, ok2);
    ok = wubu_kvfs_pager_retrieve(&p, 0u, k, 3u, out_pages,
                                  out_dists, &meta) == PAGER_OK &&
         meta.returned == 3u;
    pager_probe_record(&r, ok);
    ok = wubu_kvfs_pager_retrieve(&p, 0u, k, 100u, out_pages,
                                  out_dists, &meta) == PAGER_OK &&
         meta.returned == 5u;
    pager_probe_record(&r, ok);
    pager_probe_record(&r, wubu_kvfs_pager_retrieve(&p, 0u, NULL, 2u, out_pages,
                                                    out_dists, &meta) != PAGER_OK);

    float qnan[8];
    memset(qnan, 0, sizeof(qnan));
    qnan[0] = NAN;
    ok = pager_leaf_distance(&p, 0u, 0u, qnan) == (double)DBL_MAX;
    pager_probe_record(&r, ok);

    p.cfg.curvature = NAN;
    ok = wubu_kvfs_pager_index_build(&p, 0u) == PAGER_EFINITE;
    pager_probe_record(&r, ok);
    ok = wubu_kvfs_pager_retrieve(&p, 0u, k, 2u, out_pages,
                                  out_dists, &meta) == PAGER_EFINITE;
    pager_probe_record(&r, ok);
    p.cfg.curvature = cfg.curvature;
    p.cfg.max_norm2_ratio = INFINITY;
    ok = wubu_kvfs_pager_index_build(&p, 0u) == PAGER_EFINITE;
    pager_probe_record(&r, ok);
    p.cfg.max_norm2_ratio = cfg.max_norm2_ratio;

    wubu_kvfs_pager_close(&p);
    (void)pager_rm_rf(dir);
    return r;
}

/* Boundary coverage for the needle benchmark: empty and capacity-limit
 * requests, singleton haystack, unaligned page shape and non-finite guards. */
static PagerProbeResult pager_bench_boundary_probe(const WuBuKVFSPagerConfig *base);

static void pager_bench_emit_json(const WuBuKVFSPagerNeedleReport *rep,
                                  const PagerBenchTelemetry *t)
{
    if (!rep || !t) return;
    double top1 = pager_sanitize_double(rep->top1_rate, 0.0);
    double topk = pager_sanitize_double(rep->topk_rate, 0.0);
    double bytes_per_token = (rep->haystack_tokens > 0u)
                                 ? ((double)t->io_write_bytes /
                                    (double)rep->haystack_tokens)
                                 : 0.0;
    printf("{\"bench\":\"wubu_kvfs_pager_needle\","
           "\"haystack_tokens\":%u,\"pages\":%u,\"n_queries\":%u,"
           "\"n_needles\":%u,"
           "\"p50_query_sec\":%.9g,\"p99_query_sec\":%.9g,"
           "\"mean_query_sec\":%.9g,\"elapsed_sec\":%.9g,"
           "\"tok_per_sec\":%.9g,\"top1_rate\":%.9g,\"topk_rate\":%.9g,"
           "\"retrieval_recall\":%.9g,\"retrieval_hit_rate\":%.9g,"
           "\"io_read_bytes\":%llu,\"io_write_bytes\":%llu,"
           "\"bytes_per_token\":%.9g,"
           "\"needle_found\":%s,\"needle_payload_verified\":%s,"
           "\"io_bytes\":%llu,\"resident_ram_bytes\":%zu,"
           "\"io_amplification\":%.9g,"
           "\"cache_hit_rate\":%.9g,\"storage_reduction\":%.9g,"
           "\"pages_int4\":%u,\"pages_int8\":%u,\"pages_fp16\":%u,"
           "\"max_landmark_norm2\":%.9g,"
           "\"boundary_cases\":%u,\"boundary_failures\":%u,"
           "\"quant_oracle_cases\":%u,\"quant_oracle_failures\":%u,"
           "\"cache_oracle_cases\":%u,\"cache_oracle_failures\":%u,"
           "\"demand_faults\":%u,\"prefetch_faults\":%u,"
           "\"fuzz_cases\":%u,\"fuzz_failures\":%u,"
           "\"journal_cases\":%u,\"journal_failures\":%u,"
           "\"recovery_cases\":%u,\"recovery_failures\":%u,"
           "\"append_cases\":%u,\"append_failures\":%u,"
           "\"index_cases\":%u,\"index_failures\":%u,"
           "\"bench_cases\":%u,\"bench_failures\":%u,"
           "\"row_scale_cases\":%u,\"row_scale_failures\":%u,"
           "\"checkpoint_cases\":%u,\"checkpoint_failures\":%u,"
           "\"oracle_checked\":%u,\"oracle_matches\":%u}\n",
           rep->haystack_tokens, rep->pages, rep->n_queries, rep->n_needles,
           pager_sanitize_double(t->p50_query_sec, 0.0),
           pager_sanitize_double(t->p99_query_sec, 0.0),
           pager_sanitize_double(t->mean_query_sec, 0.0),
           pager_sanitize_double(rep->elapsed_sec, 0.0),
           pager_sanitize_double(rep->tok_per_sec, 0.0),
           top1, topk,
           pager_sanitize_double(t->retrieval_recall, 0.0),
           pager_sanitize_double(t->retrieval_hit_rate, 0.0),
           (unsigned long long)t->io_read_bytes,
           (unsigned long long)t->io_write_bytes,
           bytes_per_token,
           rep->needle_found ? "true" : "false",
           rep->needle_payload_verified ? "true" : "false",
           (unsigned long long)t->io_total_bytes,
           (size_t)rep->resident_ram_bytes,
           pager_sanitize_double(t->io_amplification, 0.0),
           pager_sanitize_double(t->cache_hit_rate, 0.0),
           pager_sanitize_double(t->storage_reduction, 0.0),
           t->pages_int4, t->pages_int8, t->pages_fp16,
           pager_sanitize_double(t->max_landmark_norm2, 0.0),
           t->boundary_cases, t->boundary_failures,
           t->quant_oracle_cases, t->quant_oracle_failures,
           t->cache_oracle_cases, t->cache_oracle_failures,
           t->demand_faults, t->prefetch_faults,
           t->fuzz_cases, t->fuzz_failures,
           t->journal_cases, t->journal_failures,
           t->recovery_cases, t->recovery_failures,
           t->append_cases, t->append_failures,
           t->index_cases, t->index_failures,
           t->bench_cases, t->bench_failures,
           t->row_scale_cases, t->row_scale_failures,
           t->checkpoint_cases, t->checkpoint_failures,
           t->oracle_checked, t->oracle_matches);
}

/* Deterministic probe for the per-row-scaled INT8 compact variant: measures
 * reconstruction error against the f32 oracle, checks bit-exact determinism,
 * storage reduction and corrupt-metadata rejection. */
static PagerProbeResult pager_row_scale_probe(const WuBuKVFSPagerConfig *base)
{
    enum { ROWS = 16u, COLS = 16u };
    PagerProbeResult r;
    memset(&r, 0, sizeof(r));
    size_t elems = (size_t)ROWS * (size_t)COLS;
    float *in = (float *)calloc(elems, sizeof(float));
    float *out = (float *)calloc(elems, sizeof(float));
    uint8_t *meta_a = (uint8_t *)calloc((size_t)ROWS * PAGER_ROW_SCALE_BYTES, 1u);
    uint8_t *meta_b = (uint8_t *)calloc((size_t)ROWS * PAGER_ROW_SCALE_BYTES, 1u);
    uint8_t *q_a = (uint8_t *)calloc(elems, 1u);
    uint8_t *q_b = (uint8_t *)calloc(elems, 1u);
    if (!in || !out || !meta_a || !meta_b || !q_a || !q_b) {
        free(in); free(out); free(meta_a); free(meta_b); free(q_a); free(q_b);
        pager_probe_record(&r, false);
        return r;
    }
    uint64_t st = 0x243F6A8885A308D3ull;
    for (uint32_t row = 0u; row < ROWS; row++) {
        double amp = 0.01 + 0.02 * (double)row;
        float *dst = in + (size_t)row * (size_t)COLS;
        for (uint32_t j = 0u; j < COLS; j++) {
            dst[j] = (float)(amp * (double)pager_rng_sym(&st));
        }
    }
    float gmn = 0.0f, gsc = 0.0f;
    int erc = pager_encode_tensor_rows_i8(in, ROWS, COLS, 1.0, &gmn, &gsc,
                                          meta_a, q_a);
    int erc2 = pager_encode_tensor_rows_i8(in, ROWS, COLS, 1.0, &gmn, &gsc,
                                           meta_b, q_b);
    bool det = (erc == PAGER_OK && erc2 == PAGER_OK &&
                memcmp(meta_a, meta_b, (size_t)ROWS * PAGER_ROW_SCALE_BYTES) == 0 &&
                memcmp(q_a, q_b, elems) == 0);
    pager_probe_record(&r, det);
    int drc = pager_decode_tensor_rows_i8(meta_a, ROWS, COLS, 1.0, q_a, out);
    double err_sq = 0.0;
    double sig_sq = 0.0;
    bool finite = (drc == PAGER_OK);
    for (size_t i = 0u; finite && i < elems; i++) {
        double got = (double)out[i];
        double want = (double)in[i];
        if (!isfinite(got)) {
            finite = false;
            break;
        }
        double diff = got - want;
        err_sq += diff * diff;
        sig_sq += want * want;
    }
    double rel_rms = sqrt(err_sq / (sig_sq > 0.0 ? sig_sq : 1.0));
    pager_probe_record(&r, finite && isfinite(rel_rms) && rel_rms <= 0.02);
    size_t row_bytes = 2u * elems + 2u * (size_t)ROWS * PAGER_ROW_SCALE_BYTES;
    size_t f32_bytes = 2u * elems * sizeof(float);
    pager_probe_record(&r, row_bytes > 0u && f32_bytes >= 3u * row_bytes);

    /* Corrupt per-row metadata (fp16 NaN min) must be rejected on decode. */
    if ((size_t)ROWS * PAGER_ROW_SCALE_BYTES >= 2u) {
        meta_a[0] = 0x00u;
        meta_a[1] = 0x7Eu;
        pager_probe_record(&r, pager_decode_tensor_rows_i8(meta_a, ROWS, COLS,
                                                           1.0, q_a, out) == PAGER_ECORRUPT);
    }
    free(in); free(out); free(meta_a); free(meta_b); free(q_a); free(q_b);

    /* Live page path: mixed row magnitudes must select the row-scale layout
     * so small-magnitude rows keep sub-1% relative reconstruction error. */
    if (base) {
        char dir[WUBU_KVFS_PAGER_PATH_MAX];
        pager_cache_probe_dir(base, "rowpage", 0x52u, dir, sizeof(dir));
        WuBuKVFSPagerConfig cfg = *base;
        cfg.n_layers = 1u;
        cfg.d_model = 16u;
        cfg.page_tokens = 4u;
        cfg.max_ctx = 16u;
        cfg.max_gen = 8u;
        cfg.ram_page_budget = 2u;
        cfg.prefetch_depth = 0u;
        cfg.quant_mode = WUBU_KVFS_PAGER_QUANT_INT8;
        cfg.journal_enabled = false;
        cfg.sync_on_write = false;
        cfg.recover_on_open = false;
        snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dir);
        float kp[4u * 16u], vp[4u * 16u];
        uint64_t sp = 0x452821E638D01377ull;
        for (uint32_t t = 0u; t < 4u; t++) {
            double amp = (t == 0u) ? 4.0 : 0.01;
            for (uint32_t j = 0u; j < 16u; j++) {
                kp[(size_t)t * 16u + j] = (float)(amp * (double)pager_rng_sym(&sp));
                vp[(size_t)t * 16u + j] = (float)(amp * (double)pager_rng_sym(&sp));
            }
        }
        float rk[4u * 16u], rv[4u * 16u];
        WuBuKVFSPager p;
        bool lok = wubu_kvfs_pager_open(&p, &cfg) == PAGER_OK;
        if (lok) {
            lok = wubu_kvfs_pager_append_tokens(&p, 0u, kp, vp, 4u, NULL) == PAGER_OK;
            lok = lok && wubu_kvfs_pager_flush(&p) == PAGER_OK;
            lok = lok && wubu_kvfs_pager_compact(&p) == PAGER_OK;
            lok = lok && wubu_kvfs_pager_read_page(&p, 0u, 0u, rk, rv, NULL) == PAGER_OK;
            wubu_kvfs_pager_close(&p);
        }
        if (lok) {
            for (uint32_t t = 1u; t < 4u; t++) {
                double e2 = 0.0, s2 = 0.0;
                for (uint32_t j = 0u; j < 16u; j++) {
                    size_t idx = (size_t)t * 16u + j;
                    double ek = (double)rk[idx] - (double)kp[idx];
                    double ev = (double)rv[idx] - (double)vp[idx];
                    e2 += ek * ek + ev * ev;
                    s2 += (double)kp[idx] * (double)kp[idx] +
                          (double)vp[idx] * (double)vp[idx];
                }
                if (!(s2 > 0.0) || sqrt(e2 / s2) > 0.01) {
                    lok = false;
                    break;
                }
            }
        }
        pager_probe_record(&r, lok);
        (void)pager_rm_rf(dir);
    }
    return r;
}

/* Deterministic probe for the CRC checkpoint section: write, verify, reload
 * with bit-exact page roundtrip, corrupt-CRC rejection and quarantine. */
static PagerProbeResult pager_checkpoint_probe(const WuBuKVFSPagerConfig *base)
{
    PagerProbeResult r;
    memset(&r, 0, sizeof(r));
    char dir[WUBU_KVFS_PAGER_PATH_MAX];
    pager_cache_probe_dir(base, "ckpt", 0xC0FFEEu, dir, sizeof(dir));
    WuBuKVFSPagerConfig cfg = *base;
    cfg.n_layers = 1u;
    cfg.d_model = 16u;
    cfg.page_tokens = 4u;
    cfg.max_ctx = 16u;
    cfg.max_gen = 8u;
    cfg.ram_page_budget = 4u;
    cfg.prefetch_depth = 0u;
    cfg.quant_mode = WUBU_KVFS_PAGER_QUANT_INT8;
    cfg.journal_enabled = false;
    cfg.sync_on_write = false;
    cfg.recover_on_open = true;
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dir);

    float k[8u * 16u], v[8u * 16u];
    uint64_t st = 0xB7E151628AED2A6Bull;
    for (size_t i = 0u; i < 8u * 16u; i++) {
        k[i] = (float)pager_rng_sym(&st);
        v[i] = (float)pager_rng_sym(&st);
    }
    float rk1[4u * 16u], rv1[4u * 16u], rk2[4u * 16u], rv2[4u * 16u];
    WuBuKVFSPager p;
    bool ok = wubu_kvfs_pager_open(&p, &cfg) == PAGER_OK;
    if (ok) {
        ok = wubu_kvfs_pager_append_tokens(&p, 0u, k, v, 8u, NULL) == PAGER_OK;
        ok = ok && wubu_kvfs_pager_flush(&p) == PAGER_OK;
        ok = ok && wubu_kvfs_pager_compact(&p) == PAGER_OK;
        ok = ok && wubu_kvfs_pager_read_page(&p, 0u, 0u, rk1, rv1, NULL) == PAGER_OK;
        wubu_kvfs_pager_close(&p);
    }
    uint32_t entries = 0u;
    ok = ok && pager_checkpoint_verify(&cfg, &entries) == PAGER_OK &&
         entries >= 2u;
    pager_probe_record(&r, ok);

    ok = wubu_kvfs_pager_open(&p, &cfg) == PAGER_OK;
    if (ok) {
        ok = wubu_kvfs_pager_read_page(&p, 0u, 0u, rk2, rv2, NULL) == PAGER_OK;
        wubu_kvfs_pager_close(&p);
    }
    ok = ok && memcmp(rk1, rk2, sizeof(rk1)) == 0 &&
         memcmp(rv1, rv2, sizeof(rv1)) == 0;
    pager_probe_record(&r, ok);

    char cpath[WUBU_KVFS_PAGER_PATH_MAX + 64u];
    pager_checkpoint_path(cfg.dir_path, cpath, sizeof(cpath));
    int fd = open(cpath, O_RDWR);
    ok = fd >= 0;
    if (fd >= 0) {
        off_t off = (off_t)(PAGER_CHECKPOINT_HEADER_BYTES + 5u);
        uint8_t b = 0u;
        ok = pread(fd, &b, 1u, off) == 1;
        b ^= 0x5Au;
        ok = ok && pwrite(fd, &b, 1u, off) == 1;
        (void)close(fd);
    }
    ok = ok && pager_checkpoint_verify(&cfg, &entries) == PAGER_ECRC;
    char qpath[WUBU_KVFS_PAGER_PATH_MAX + 96u];
    snprintf(qpath, sizeof(qpath), "%s/checkpoint.wkvfc.quarantine", dir);
    ok = ok && access(qpath, F_OK) == 0;
    ok = ok && pager_checkpoint_verify(&cfg, &entries) == PAGER_EBOUNDS;
    pager_probe_record(&r, ok);
    (void)pager_rm_rf(dir);
    return r;
}

static int pager_bench_needle_impl(const WuBuKVFSPagerConfig *base_cfg,
                                   const WuBuKVFSPagerNeedleConfig *ncfg,
                                   WuBuKVFSPagerNeedleReport *out,
                                   bool top_level)
{
    if (!base_cfg || !ncfg || !out) return PAGER_EINVAL;
    memset(out, 0, sizeof(*out));
    uint32_t H = ncfg->haystack_tokens;
    if (H == 0u) return PAGER_EINVAL;
    if (H > WUBU_KVFS_PAGER_MAX_CTX) return PAGER_ECAPACITY;
    if (base_cfg->n_layers == 0u || base_cfg->d_model == 0u ||
        base_cfg->page_tokens == 0u) {
        return PAGER_EINVAL;
    }
    if (base_cfg->quant_mode > WUBU_KVFS_PAGER_QUANT_FP16) return PAGER_EINVAL;
    if (!isfinite(base_cfg->curvature) || !(base_cfg->curvature > 0.0) ||
        !isfinite(base_cfg->max_norm2_ratio) ||
        !(base_cfg->max_norm2_ratio > 0.0) ||
        !(base_cfg->max_norm2_ratio < 1.0) ||
        !isfinite(base_cfg->curvature_scale_min) ||
        !isfinite(base_cfg->curvature_scale_max) ||
        !(base_cfg->curvature_scale_min > 0.0) ||
        !(base_cfg->curvature_scale_max >= base_cfg->curvature_scale_min)) {
        return PAGER_EFINITE;
    }
    if (!isfinite(ncfg->noise_amplitude) || !isfinite(ncfg->needle_amplitude)) {
        return PAGER_EFINITE;
    }
    if ((size_t)base_cfg->page_tokens > SIZE_MAX / (size_t)base_cfg->d_model) {
        return PAGER_ECAPACITY;
    }
    uint32_t n_q = (ncfg->n_queries > 0u) ? ncfg->n_queries : 1u;

    WuBuKVFSPagerConfig cfg = *base_cfg;
    cfg.max_ctx = (cfg.max_ctx < H) ? H : cfg.max_ctx;
    if (cfg.max_ctx > WUBU_KVFS_PAGER_MAX_CTX) cfg.max_ctx = WUBU_KVFS_PAGER_MAX_CTX;
    if (cfg.curvature > (double)FLT_MAX) cfg.curvature = (double)FLT_MAX;
    if (cfg.curvature_scale_min < (double)FLT_MIN) {
        cfg.curvature_scale_min = (double)FLT_MIN;
    }
    if (cfg.curvature_scale_max > (double)FLT_MAX) {
        cfg.curvature_scale_max = (double)FLT_MAX;
    }
    cfg.max_norm2_ratio = pager_effective_norm_ratio(&cfg);
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", base_cfg->dir_path);
    if (pager_mkdir_p(cfg.dir_path) != 0) return PAGER_EIO;

    /* Deterministic boundary / differential / journal probes run before real
     * benchmark I/O so malformed inputs fail early with structured errors. */
    PagerProbeResult boundary_probe;
    PagerProbeResult quant_oracle;
    PagerProbeResult cache_oracle;
    PagerProbeResult finite_probe;
    PagerProbeResult journal_probe;
    PagerProbeResult recovery_probe;
    PagerProbeResult append_probe;
    PagerProbeResult index_probe;
    PagerProbeResult bench_probe;
    PagerProbeResult row_scale_probe;
    PagerProbeResult checkpoint_probe;
    memset(&boundary_probe, 0, sizeof(boundary_probe));
    memset(&quant_oracle, 0, sizeof(quant_oracle));
    memset(&cache_oracle, 0, sizeof(cache_oracle));
    memset(&finite_probe, 0, sizeof(finite_probe));
    memset(&journal_probe, 0, sizeof(journal_probe));
    memset(&recovery_probe, 0, sizeof(recovery_probe));
    memset(&append_probe, 0, sizeof(append_probe));
    memset(&index_probe, 0, sizeof(index_probe));
    memset(&bench_probe, 0, sizeof(bench_probe));
    memset(&row_scale_probe, 0, sizeof(row_scale_probe));
    memset(&checkpoint_probe, 0, sizeof(checkpoint_probe));
    uint32_t demand_faults = 0u;
    uint32_t prefetch_faults = 0u;
    if (top_level) {
        boundary_probe = pager_quant_boundary_probe();
        {
            PagerProbeResult layer_probe = pager_layer_mode_probe(&cfg);
            boundary_probe.cases += layer_probe.cases;
            boundary_probe.failures += layer_probe.failures;
        }
        {
            PagerProbeResult cfg_probe = pager_config_cli_probe();
            boundary_probe.cases += cfg_probe.cases;
            boundary_probe.failures += cfg_probe.failures;
        }
        quant_oracle = pager_quant_oracle_probe();
        cache_oracle = pager_cache_oracle_probe(&cfg, ncfg->seed);
        pager_fault_probe_one(&cfg, 0u, ncfg->seed ^ 0x51ED270B534D3E65ull,
                              &demand_faults, &cache_oracle);
        pager_fault_probe_one(&cfg, 3u, ncfg->seed ^ 0x92D68CA2A5A3E5C1ull,
                              &prefetch_faults, &cache_oracle);
        pager_probe_record(&cache_oracle,
                           demand_faults > 0u &&
                           (uint64_t)prefetch_faults * 5u <=
                               (uint64_t)demand_faults * 4u);
        finite_probe = pager_finite_fuzz_probe(&cfg);
        journal_probe = pager_journal_fuzz_probe();
        recovery_probe = pager_recovery_boundary_probe(&cfg);
        append_probe = pager_append_boundary_probe(&cfg);
        index_probe = pager_index_boundary_probe(&cfg);
        bench_probe = pager_bench_boundary_probe(&cfg);
        row_scale_probe = pager_row_scale_probe(&cfg);
        checkpoint_probe = pager_checkpoint_probe(&cfg);
    }
    if (boundary_probe.failures > 0u || quant_oracle.failures > 0u ||
        cache_oracle.failures > 0u || finite_probe.failures > 0u ||
        journal_probe.failures > 0u || recovery_probe.failures > 0u ||
        append_probe.failures > 0u || index_probe.failures > 0u ||
        bench_probe.failures > 0u || row_scale_probe.failures > 0u ||
        checkpoint_probe.failures > 0u) {
        return PAGER_EFINITE;
    }

    char run_dir[WUBU_KVFS_PAGER_PATH_MAX];
    pager_unique_dir(&cfg, ncfg, run_dir, sizeof(run_dir));
    if (pager_mkdir_p(run_dir) != 0) return PAGER_EIO;
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", run_dir);

    uint32_t total_pages = (H + cfg.page_tokens - 1u) / cfg.page_tokens;
    uint32_t n_needles = (ncfg->n_needles > 0u) ? ncfg->n_needles : 1u;
    if (n_needles > total_pages) {
        (void)pager_rm_rf(run_dir);
        return PAGER_ECAPACITY;
    }

    uint32_t d = cfg.d_model;
    uint32_t default_len = ncfg->needle_tokens;
    if (default_len == 0u) default_len = cfg.page_tokens / 2u;
    if (default_len == 0u) default_len = 1u;
    if (default_len > cfg.page_tokens) default_len = cfg.page_tokens;

    uint32_t *needle_pos = (uint32_t *)calloc(n_needles, sizeof(uint32_t));
    uint32_t *needle_page = (uint32_t *)calloc(n_needles, sizeof(uint32_t));
    uint32_t *needle_len = (uint32_t *)calloc(n_needles, sizeof(uint32_t));
    float *needle_dirs = (float *)calloc((size_t)n_needles * d, sizeof(float));
    float *tmpdir = (float *)calloc(d, sizeof(float));
    float *kbuf = (float *)calloc((size_t)cfg.page_tokens * d, sizeof(float));
    float *vbuf = (float *)calloc((size_t)cfg.page_tokens * d, sizeof(float));
    float *query = (float *)calloc(d, sizeof(float));
    int32_t *page_needle = (int32_t *)calloc(total_pages, sizeof(int32_t));
    double *q_lat = (double *)calloc(n_q, sizeof(double));
    if (!needle_pos || !needle_page || !needle_len || !needle_dirs || !tmpdir ||
        !kbuf || !vbuf || !query || !page_needle || !q_lat) {
        free(needle_pos); free(needle_page); free(needle_len); free(needle_dirs);
        free(tmpdir); free(kbuf); free(vbuf); free(query); free(page_needle);
        free(q_lat);
        (void)pager_rm_rf(run_dir);
        return PAGER_ENOMEM;
    }
    for (uint32_t p = 0; p < total_pages; p++) page_needle[p] = -1;

    for (uint32_t k = 0; k < n_needles; k++) {
        uint32_t pos;
        if (n_needles == 1u) {
            pos = ncfg->needle_pos;
            if (pos == 0u) pos = H / 2u;
            if (pos >= H) pos = H - 1u;
            pos = (pos / cfg.page_tokens) * cfg.page_tokens;
        } else {
            uint64_t raw = ((uint64_t)k * (uint64_t)H) / (uint64_t)n_needles;
            pos = (uint32_t)((raw / (uint64_t)cfg.page_tokens) *
                             (uint64_t)cfg.page_tokens);
            if (pos >= H) pos = ((H - 1u) / cfg.page_tokens) * cfg.page_tokens;
        }
        uint32_t local = pos % cfg.page_tokens;
        uint32_t len = default_len;
        if (len > cfg.page_tokens - local) len = cfg.page_tokens - local;
        if (len == 0u) len = 1u;
        needle_pos[k] = pos;
        needle_page[k] = pos / cfg.page_tokens;
        needle_len[k] = len;
        page_needle[needle_page[k]] = (int32_t)k;

        float *dst = needle_dirs + (size_t)k * d;
        uint64_t st = ncfg->seed ^ (0x9E3779B97F4A7C15ull * (uint64_t)(k + 1u));
        if (n_needles > 1u && d >= n_needles) {
            for (uint32_t j = 0; j < d; j++) tmpdir[j] = pager_rng_sym(&st);
            for (uint32_t prev = 0; prev < k; prev++) {
                const float *pd = needle_dirs + (size_t)prev * d;
                double dot = 0.0;
                for (uint32_t j = 0; j < d; j++) {
                    dot += (double)tmpdir[j] * (double)pd[j];
                }
                for (uint32_t j = 0; j < d; j++) {
                    tmpdir[j] = (float)((double)tmpdir[j] - dot * (double)pd[j]);
                }
            }
            double norm = 0.0;
            for (uint32_t j = 0; j < d; j++) norm += (double)tmpdir[j] * (double)tmpdir[j];
            norm = sqrt(norm);
            if (norm < 1e-12) {
                for (uint32_t j = 0; j < d; j++) {
                    tmpdir[j] = (float)(sin(0.7 * (double)(j + 1u) * (double)(k + 1u)) +
                                        0.5 * cos(0.31 * (double)(j + 1u) +
                                                  0.91 * (double)k));
                }
                norm = 0.0;
                for (uint32_t j = 0; j < d; j++) norm += (double)tmpdir[j] * (double)tmpdir[j];
                norm = sqrt(norm);
            }
            double inv = (norm > 1e-12) ? (1.0 / norm) : 1.0;
            for (uint32_t j = 0; j < d; j++) dst[j] = (float)((double)tmpdir[j] * inv);
        } else {
            for (uint32_t j = 0; j < d; j++) {
                tmpdir[j] = (float)(sin(0.7 * (double)(j + 1u) * (double)(k + 1u)) +
                                    0.5 * cos(0.31 * (double)(j + 1u) +
                                              0.91 * (double)k));
            }
            double norm = 0.0;
            for (uint32_t j = 0; j < d; j++) norm += (double)tmpdir[j] * (double)tmpdir[j];
            double inv = (norm > 1e-12) ? (1.0 / sqrt(norm)) : 1.0;
            for (uint32_t j = 0; j < d; j++) dst[j] = (float)((double)tmpdir[j] * inv);
        }
    }

    WuBuKVFSPager p;
    if (wubu_kvfs_pager_open(&p, &cfg) != 0) {
        free(needle_pos); free(needle_page); free(needle_len); free(needle_dirs);
        free(tmpdir); free(kbuf); free(vbuf); free(query); free(page_needle);
        free(q_lat);
        (void)pager_rm_rf(run_dir);
        return PAGER_EIO;
    }

    double cs_cap = pager_curvature_scale(cfg.curvature, cfg.max_norm2_ratio,
                                          cfg.curvature_scale_min,
                                          cfg.curvature_scale_max);
    double amp_ceiling = (cs_cap > 1.0)
                             ? ((double)FLT_MAX / (4.0 * cs_cap))
                             : ((double)FLT_MAX / 4.0);
    if (!isfinite(amp_ceiling) || !(amp_ceiling > 0.0)) {
        amp_ceiling = (double)FLT_MAX / 8.0;
    }
    double noise_amp = (ncfg->noise_amplitude > 0.0) ? ncfg->noise_amplitude : 0.05;
    double needle_amp = (ncfg->needle_amplitude > 0.0) ? ncfg->needle_amplitude : 1.0;
    if (noise_amp > amp_ceiling) noise_amp = amp_ceiling;
    if (needle_amp > amp_ceiling) needle_amp = amp_ceiling;
    if (!isfinite(noise_amp)) noise_amp = 0.0;
    if (!isfinite(needle_amp)) needle_amp = 0.0;
    double t0 = pager_now_sec();

    uint32_t pos = 0u;
    while (pos < H) {
        uint32_t batch = H - pos;
        if (batch > cfg.page_tokens) batch = cfg.page_tokens;
        uint32_t page_idx = pos / cfg.page_tokens;
        int32_t nid = (page_idx < total_pages) ? page_needle[page_idx] : -1;
        uint32_t local_start = 0u;
        uint32_t local_end = 0u;
        if (nid >= 0) {
            local_start = needle_pos[nid] - pos;
            local_end = local_start + needle_len[nid];
        }
        for (uint32_t i = 0; i < batch; i++) {
            uint32_t t = pos + i;
            bool in_needle = (nid >= 0 && i >= local_start && i < local_end);
            uint64_t st = ncfg->seed ^ ((uint64_t)t * 0x9E3779B97F4A7C15ull);
            for (uint32_t j = 0; j < d; j++) {
                float nz = pager_rng_sym(&st) * (float)noise_amp;
                if (in_needle) {
                    const float *nd = needle_dirs + (size_t)nid * d;
                    kbuf[(size_t)i * d + j] =
                        (float)(needle_amp * (double)nd[j]) + nz;
                    vbuf[(size_t)i * d + j] =
                        (j & 1u) ? -(float)needle_amp : (float)needle_amp;
                } else {
                    kbuf[(size_t)i * d + j] = nz;
                    vbuf[(size_t)i * d + j] = nz * 0.5f;
                }
            }
        }
        int arc = wubu_kvfs_pager_append_tokens(&p, 0u, kbuf, vbuf, batch, NULL);
        if (arc != PAGER_OK) {
            wubu_kvfs_pager_close(&p);
            free(needle_pos); free(needle_page); free(needle_len); free(needle_dirs);
            free(tmpdir); free(kbuf); free(vbuf); free(query); free(page_needle);
            free(q_lat);
            (void)pager_rm_rf(run_dir);
            return arc;
        }
        pos += batch;
    }
    if (wubu_kvfs_pager_flush(&p) != PAGER_OK) {
        wubu_kvfs_pager_close(&p);
        free(needle_pos); free(needle_page); free(needle_len); free(needle_dirs);
        free(tmpdir); free(kbuf); free(vbuf); free(query); free(page_needle);
        free(q_lat);
        (void)pager_rm_rf(run_dir);
        return PAGER_EIO;
    }
    (void)wubu_kvfs_pager_index_build(&p, 0u);

    uint32_t top_k = cfg.top_k;
    if (top_k == 0u) top_k = 1u;
    uint32_t *pages = (uint32_t *)calloc(top_k, sizeof(uint32_t));
    float *dists = (float *)calloc(top_k, sizeof(float));
    uint8_t *needle_top1_hit = (uint8_t *)calloc(n_needles, sizeof(uint8_t));
    uint8_t *needle_topk_hit = (uint8_t *)calloc(n_needles, sizeof(uint8_t));
    if (!pages || !dists || !needle_top1_hit || !needle_topk_hit) {
        free(pages); free(dists); free(needle_top1_hit); free(needle_topk_hit);
        wubu_kvfs_pager_close(&p);
        free(needle_pos); free(needle_page); free(needle_len); free(needle_dirs);
        free(tmpdir); free(kbuf); free(vbuf); free(query); free(page_needle);
        free(q_lat);
        (void)pager_rm_rf(run_dir);
        return PAGER_ENOMEM;
    }

    uint32_t top1_hits = 0u;
    uint32_t topk_hits = 0u;
    uint64_t nodes_visited = 0u;
    uint64_t leaf_evals = 0u;
    uint32_t index_levels = 0u;
    double query_time = 0.0;
    uint32_t oracle_checked = 0u;
    uint32_t oracle_matches = 0u;
    for (uint32_t q = 0; q < n_q; q++) {
        uint32_t target_k = (n_needles > 1u) ? (q % n_needles) : 0u;
        const float *nd = needle_dirs + (size_t)target_k * d;
        uint64_t qs = ncfg->seed ^ (0xA5A5A5A5ull + (uint64_t)q * 0x100000001B3ull);
        for (uint32_t j = 0; j < d; j++) {
            double nz = (double)pager_rng_sym(&qs) * noise_amp * 0.1;
            query[j] = (float)(needle_amp * (double)nd[j] + nz);
        }
        (void)pager_project_ball(query, d, cfg.curvature, cfg.max_norm2_ratio);
        WuBuKVFSPagerRetrieveResult meta;
        double q0 = pager_now_sec();
        int rc = wubu_kvfs_pager_retrieve(&p, 0u, query, top_k, pages, dists, &meta);
        double qdt = pager_now_sec() - q0;
        query_time += qdt;
        q_lat[q] = qdt;
        if (rc != 0) continue;
        nodes_visited += meta.nodes_visited;
        leaf_evals += meta.leaf_evals;
        index_levels = meta.index_levels;

        /* Independent brute-force oracle over every landmark using the
         * reference geodesic distance (no tree pruning, no quantized cache). */
        {
            const PagerLayer *ol = &p.layers[0].l;
            uint32_t oracle_best = 0u;
            double oracle_best_d = (double)DBL_MAX;
            for (uint32_t pi = 0; pi < ol->n_pages; pi++) {
                const float *lm = ol->landmarks + (size_t)pi * d;
                double od = wubu_kvfs_pager_poincare_dist(query, lm, d,
                                                           cfg.curvature);
                if (od < oracle_best_d) {
                    oracle_best_d = od;
                    oracle_best = pi;
                }
            }
            oracle_checked++;
            if (meta.returned > 0u && pages[0] == oracle_best) oracle_matches++;
        }

        if (meta.returned > 0u) {
            if (pages[0] == needle_page[target_k]) {
                top1_hits++;
                needle_top1_hit[target_k] = 1u;
            }
            for (uint32_t i = 0; i < meta.returned; i++) {
                if (pages[i] == needle_page[target_k]) {
                    topk_hits++;
                    needle_topk_hit[target_k] = 1u;
                    break;
                }
            }
        }
    }

    uint32_t verified_count = 0u;
    {
        float *rk = (float *)calloc((size_t)cfg.page_tokens * d, sizeof(float));
        float *rv = (float *)calloc((size_t)cfg.page_tokens * d, sizeof(float));
        if (rk && rv) {
            for (uint32_t k = 0; k < n_needles; k++) {
                uint32_t count = 0u;
                if (wubu_kvfs_pager_read_page(&p, 0u, needle_page[k], rk, rv,
                                              &count) == 0 &&
                    count == cfg.page_tokens) {
                    uint32_t lidx = needle_pos[k] % cfg.page_tokens;
                    float expect = (float)needle_amp;
                    float got = rv[(size_t)lidx * d];
                    double tol = 0.35 * needle_amp + 0.1;
                    if (fabs((double)got - (double)expect) <= tol) verified_count++;
                }
            }
        }
        free(rk);
        free(rv);
    }
    uint32_t needle_top1_hits = 0u;
    uint32_t needle_topk_hits = 0u;
    for (uint32_t k = 0; k < n_needles; k++) {
        if (needle_top1_hit[k]) needle_top1_hits++;
        if (needle_topk_hit[k]) needle_topk_hits++;
    }
    bool verified = (n_needles > 0u && verified_count == n_needles);

    double elapsed = pager_now_sec() - t0;
    WuBuKVFSPagerStats stats;
    wubu_kvfs_pager_stats(&p, &stats);

    PagerBenchTelemetry telem;
    memset(&telem, 0, sizeof(telem));
    if (n_q > 1u) qsort(q_lat, n_q, sizeof(double), pager_cmp_double);
    telem.p50_query_sec = pager_percentile_sorted(q_lat, n_q, 0.50);
    telem.p99_query_sec = pager_percentile_sorted(q_lat, n_q, 0.99);
    telem.mean_query_sec = (n_q > 0u) ? (query_time / (double)n_q) : 0.0;
    telem.io_read_bytes = stats.bytes_read;
    telem.io_write_bytes = stats.bytes_written;
    telem.io_total_bytes = stats.bytes_read + stats.bytes_written;
    double input_bytes = 2.0 * (double)H * (double)d * (double)sizeof(float);
    telem.io_amplification = (input_bytes > 0.0)
                                 ? ((double)telem.io_total_bytes / input_bytes)
                                 : 0.0;
    uint64_t cache_lookups = stats.cache_hits + stats.cache_misses;
    telem.cache_hit_rate = (cache_lookups > 0u)
                               ? ((double)stats.cache_hits / (double)cache_lookups)
                               : 0.0;
    telem.retrieval_recall = (double)topk_hits / (double)n_q;
    telem.retrieval_hit_rate = (double)needle_topk_hits / (double)n_needles;
    size_t baseline_bytes = 0u;
    {
        const PagerLayer *pl = p.layers ? &p.layers[0].l : NULL;
        if (pl && pl->info) {
            for (uint32_t i = 0; i < pl->n_pages; i++) {
                const WuBuKVFSPagerPageInfo *pi = &pl->info[i];
                if (pi->token_count == 0u) continue;
                if (pi->quant_mode == WUBU_KVFS_PAGER_QUANT_INT4) {
                    telem.pages_int4++;
                } else if (pi->quant_mode == WUBU_KVFS_PAGER_QUANT_INT8) {
                    telem.pages_int8++;
                } else if (pi->quant_mode == WUBU_KVFS_PAGER_QUANT_FP16) {
                    telem.pages_fp16++;
                }
                if (isfinite((double)pi->landmark_norm2) &&
                    (double)pi->landmark_norm2 > telem.max_landmark_norm2) {
                    telem.max_landmark_norm2 = (double)pi->landmark_norm2;
                }
                size_t base_payload =
                    pager_data_bytes(pi->token_count, d, cfg.quant_mode) +
                    PAGER_TRAILER_BYTES;
                baseline_bytes += (size_t)PAGER_HEADER_BYTES + base_payload;
            }
        }
    }
    telem.storage_reduction =
        (baseline_bytes > 0u && stats.bytes_written > 0u)
            ? (1.0 - (double)stats.bytes_written / (double)baseline_bytes)
            : 0.0;
    if (telem.storage_reduction < 0.0) telem.storage_reduction = 0.0;
    telem.boundary_cases = boundary_probe.cases;
    telem.boundary_failures = boundary_probe.failures;
    telem.quant_oracle_cases = quant_oracle.cases;
    telem.quant_oracle_failures = quant_oracle.failures;
    telem.cache_oracle_cases = cache_oracle.cases;
    telem.cache_oracle_failures = cache_oracle.failures;
    telem.demand_faults = demand_faults;
    telem.prefetch_faults = prefetch_faults;
    telem.fuzz_cases = finite_probe.cases;
    telem.fuzz_failures = finite_probe.failures;
    telem.journal_cases = journal_probe.cases;
    telem.journal_failures = journal_probe.failures;
    telem.recovery_cases = recovery_probe.cases;
    telem.recovery_failures = recovery_probe.failures;
    telem.append_cases = append_probe.cases;
    telem.append_failures = append_probe.failures;
    telem.index_cases = index_probe.cases;
    telem.index_failures = index_probe.failures;
    telem.bench_cases = bench_probe.cases;
    telem.bench_failures = bench_probe.failures;
    telem.row_scale_cases = row_scale_probe.cases;
    telem.row_scale_failures = row_scale_probe.failures;
    telem.checkpoint_cases = checkpoint_probe.cases;
    telem.checkpoint_failures = checkpoint_probe.failures;
    telem.oracle_checked = oracle_checked;
    telem.oracle_matches = oracle_matches;

    out->haystack_tokens = H;
    out->pages = p.layers ? p.layers[0].l.n_pages : 0u;
    out->needle_page = needle_page[0];
    out->needle_pos = needle_pos[0];
    out->quant_mode = cfg.quant_mode;
    out->n_queries = n_q;
    out->n_needles = n_needles;
    out->top1_hits = top1_hits;
    out->topk_hits = topk_hits;
    out->needle_top1_hits = needle_top1_hits;
    out->needle_topk_hits = needle_topk_hits;
    out->needles_payload_verified = verified_count;
    out->top1_rate = (double)top1_hits / (double)n_q;
    out->topk_rate = (double)topk_hits / (double)n_q;
    out->needle_found = (topk_hits > 0u);
    out->needle_payload_verified = verified;
    out->nodes_visited = nodes_visited;
    out->leaf_evals = leaf_evals;
    out->linear_evals = (uint64_t)out->pages * (uint64_t)n_q;
    out->pages_written = stats.pages_written;
    out->evictions = stats.evictions;
    out->cache_hits = stats.cache_hits;
    out->cache_misses = stats.cache_misses;
    out->elapsed_sec = elapsed;
    out->tok_per_sec = (elapsed > 1e-9) ? ((double)H / elapsed) : 0.0;
    out->resident_ram_bytes = stats.resident_bytes;
    out->peak_rss_bytes = pager_peak_rss_bytes();
    out->index_levels = index_levels;
    out->mean_query_sec = (n_q > 0u) ? (query_time / (double)n_q) : 0.0;

    if (top_level) pager_bench_emit_json(out, &telem);

    free(pages);
    free(dists);
    free(needle_top1_hit);
    free(needle_topk_hit);
    wubu_kvfs_pager_close(&p);
    free(needle_pos);
    free(needle_page);
    free(needle_len);
    free(needle_dirs);
    free(tmpdir);
    free(kbuf);
    free(vbuf);
    free(query);
    free(page_needle);
    free(q_lat);
    (void)pager_rm_rf(run_dir);
    return PAGER_OK;
}

static PagerProbeResult pager_bench_boundary_probe(const WuBuKVFSPagerConfig *base)
{
    PagerProbeResult r;
    memset(&r, 0, sizeof(r));
    char dir[WUBU_KVFS_PAGER_PATH_MAX];
    pager_cache_probe_dir(base, "bench_boundary", 0x81u, dir, sizeof(dir));
    WuBuKVFSPagerConfig cfg = *base;
    cfg.n_layers = 1u;
    cfg.d_model = 4u;
    cfg.page_tokens = 2u;
    cfg.max_ctx = 8u;
    cfg.max_gen = 8u;
    cfg.ram_page_budget = 2u;
    cfg.output_ring_slots = 4u;
    cfg.prefetch_depth = 0u;
    cfg.quant_mode = WUBU_KVFS_PAGER_QUANT_INT8;
    cfg.top_k = 2u;
    cfg.search_beam = 2u;
    cfg.index_fanout = 2u;
    cfg.journal_enabled = false;
    cfg.sync_on_write = false;
    cfg.recover_on_open = false;
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dir);

    WuBuKVFSPagerNeedleConfig ncfg;
    memset(&ncfg, 0, sizeof(ncfg));
    ncfg.haystack_tokens = 0u;
    ncfg.n_queries = 1u;
    ncfg.seed = 3u;
    ncfg.noise_amplitude = 0.05;
    ncfg.needle_amplitude = 1.0;
    WuBuKVFSPagerNeedleReport rep;
    pager_probe_record(&r, wubu_kvfs_pager_bench_needle(&cfg, &ncfg, &rep) == PAGER_EINVAL);
    ncfg.haystack_tokens = WUBU_KVFS_PAGER_MAX_CTX + 1u;
    pager_probe_record(&r, wubu_kvfs_pager_bench_needle(&cfg, &ncfg, &rep) == PAGER_ECAPACITY);

    ncfg.haystack_tokens = 1u;
    ncfg.needle_tokens = 1u;
    ncfg.n_queries = 1u;
    WuBuKVFSPagerConfig single = cfg;
    single.page_tokens = 1u;
    single.max_ctx = 1u;
    bool ok = pager_bench_needle_impl(&single, &ncfg, &rep, false) == PAGER_OK;
    ok = ok && rep.pages == 1u && rep.haystack_tokens == 1u &&
         isfinite(rep.top1_rate) && isfinite(rep.tok_per_sec) &&
         rep.peak_rss_bytes > 0u;
    pager_probe_record(&r, ok);

    ncfg.haystack_tokens = 3u;
    ncfg.needle_tokens = 1u;
    ncfg.n_queries = 2u;
    ok = pager_bench_needle_impl(&cfg, &ncfg, &rep, false) == PAGER_OK;
    ok = ok && rep.pages == 2u && isfinite(rep.top1_rate) &&
         isfinite(rep.tok_per_sec);
    pager_probe_record(&r, ok);

    WuBuKVFSPagerConfig bad = cfg;
    bad.curvature = NAN;
    ncfg.haystack_tokens = 4u;
    pager_probe_record(&r, wubu_kvfs_pager_bench_needle(&bad, &ncfg, &rep) == PAGER_EFINITE);
    bad = cfg;
    ncfg.noise_amplitude = INFINITY;
    pager_probe_record(&r, wubu_kvfs_pager_bench_needle(&bad, &ncfg, &rep) == PAGER_EFINITE);
    ncfg.noise_amplitude = 0.05;
    pager_probe_record(&r, wubu_kvfs_pager_bench_needle(&bad, NULL, &rep) == PAGER_EINVAL);
    pager_probe_record(&r, wubu_kvfs_pager_bench_needle(&bad, &ncfg, NULL) == PAGER_EINVAL);

    (void)pager_rm_rf(dir);
    return r;
}

/* Needle benchmark over quantized INT8/FP16/INT4 pages: emits structured
 * telemetry (p50/p99 latency, IO bytes, hit rate, recall) and all thresholds
 * come from WuBuConfig-style cfg fields with --kvfs-pager-* CLI overrides. */
int wubu_kvfs_pager_bench_needle(const WuBuKVFSPagerConfig *base_cfg,
                                 const WuBuKVFSPagerNeedleConfig *ncfg,
                                 WuBuKVFSPagerNeedleReport *out)
{
    { if (!base_cfg || !ncfg || !out) return PAGER_EINVAL; if (!isfinite((double)base_cfg->curvature) || !isfinite((double)base_cfg->max_norm2_ratio) || !isfinite((double)base_cfg->curvature_scale_min) || !isfinite((double)base_cfg->curvature_scale_max)) return PAGER_EFINITE; }
    if (!isfinite(ncfg->noise_amplitude) ||
        !isfinite(ncfg->needle_amplitude)) {
        return PAGER_EFINITE;
    }
    return pager_bench_needle_impl(base_cfg, ncfg, out, true);
}

/* ------------------------------------------------------------------------- *
 * Single-entry live runtime hook
 * ------------------------------------------------------------------------- */

static double pager_runtime_quant_tol(uint32_t quant_mode, double max_abs)
{
    double span = (isfinite(max_abs) && max_abs > 1.0) ? max_abs : 1.0;
    double frac;
    switch (quant_mode) {
        case WUBU_KVFS_PAGER_QUANT_FP16: frac = 2.0e-3; break;
        case WUBU_KVFS_PAGER_QUANT_INT8: frac = 1.0 / 127.0; break;
        default:                         frac = 1.0 / 7.0; break;
    }
    return frac * span + 1e-5;
}

int wubu_kvfs_pager_runtime_hook(const char *ckpt_path,
                                 const WuBuKVFSPagerConfig *cfg,
                                 WuBuKVFSPagerRuntimeReport *out)
{
    if (!ckpt_path || !cfg) return PAGER_EINVAL;
    if (out) memset(out, 0, sizeof(*out));

    WuBuModel model;
    memset(&model, 0, sizeof(model));
    int rc = wubu_load(&model, ckpt_path);
    if (rc != 0) return PAGER_EIO;

    const uint32_t L = model.cfg.n_layers;
    const uint32_t D = model.cfg.d_model;
    if (L == 0u || D == 0u || !model.params) {
        wubu_free(&model);
        return PAGER_EINVAL;
    }

    WuBuKVFSPagerConfig pc = *cfg;
    pc.n_layers = L;
    pc.d_model = D;
    if (pc.page_tokens == 0u || pc.max_ctx < D) {
        wubu_free(&model);
        return PAGER_ECAPACITY;
    }

    uint32_t pages_per_layer = (D + pc.page_tokens - 1u) / pc.page_tokens;
    if (pages_per_layer == 0u) pages_per_layer = 1u;
    uint32_t top_k = (pc.top_k > 0u) ? pc.top_k : 1u;
    if (top_k > pages_per_layer) top_k = pages_per_layer;

    float *rk = (float *)malloc((size_t)pc.page_tokens * (size_t)D * sizeof(float));
    float *rv = (float *)malloc((size_t)pc.page_tokens * (size_t)D * sizeof(float));
    uint32_t *pages = (uint32_t *)calloc(top_k, sizeof(uint32_t));
    float *dists = (float *)calloc(top_k, sizeof(float));
    if (!rk || !rv || !pages || !dists) {
        free(rk); free(rv); free(pages); free(dists);
        wubu_free(&model);
        return PAGER_ENOMEM;
    }

    WuBuKVFSPager pager;
    memset(&pager, 0, sizeof(pager));
    rc = wubu_kvfs_pager_open(&pager, &pc);
    if (rc != PAGER_OK) {
        free(rk); free(rv); free(pages); free(dists);
        wubu_free(&model);
        return rc;
    }

    WuBuKVFSPagerStats stats;
    memset(&stats, 0, sizeof(stats));
    WuBuKVFSPagerRetrieveResult meta;
    uint32_t layers_paged = 0u;
    uint32_t pages_verified = 0u;
    uint32_t retrieved_pages = 0u;
    double max_abs_err = 0.0;
    double max_abs_val = 0.0;
    bool reopened = false;

    for (uint32_t l = 0u; l < L; l++) {
        const float *base = model.params + model.off_layers +
                            (size_t)l * model.layer_stride;
        const float *ksrc;
        const float *vsrc;
        if (model.cfg.attn_window > 0u && model.lo_w_k != SIZE_MAX &&
            model.lo_w_v != SIZE_MAX) {
            ksrc = base + model.lo_w_k;
            vsrc = base + model.lo_w_v;
        } else {
            ksrc = base + model.lo_w_in;
            vsrc = base + model.lo_w_out;
        }

        for (size_t j = 0u; j < (size_t)D * (size_t)D; j++) {
            double a = fabs((double)ksrc[j]);
            double b = fabs((double)vsrc[j]);
            if (!isfinite(a) || !isfinite(b)) {
                rc = PAGER_EFINITE;
                goto done;
            }
            if (a > max_abs_val) max_abs_val = a;
            if (b > max_abs_val) max_abs_val = b;
        }

        uint64_t pos = 0u;
        rc = wubu_kvfs_pager_append_tokens(&pager, l, ksrc, vsrc, D, &pos);
        if (rc != PAGER_OK) goto done;
        rc = wubu_kvfs_pager_index_build(&pager, l);
        if (rc != PAGER_OK) goto done;
        rc = wubu_kvfs_pager_retrieve(&pager, l, ksrc, top_k, pages, dists,
                                      &meta);
        if (rc != PAGER_OK) goto done;
        retrieved_pages += meta.returned;

        for (uint32_t pg = 0u; pg < pages_per_layer; pg++) {
            uint32_t count = 0u;
            rc = wubu_kvfs_pager_read_page(&pager, l, pg, rk, rv, &count);
            if (rc != PAGER_OK) goto done;
            uint32_t start = pg * pc.page_tokens;
            uint32_t expect = D - start;
            if (expect > pc.page_tokens) expect = pc.page_tokens;
            if (count != expect) {
                rc = PAGER_ECORRUPT;
                goto done;
            }
            for (uint32_t t = 0u; t < count; t++) {
                for (uint32_t j = 0u; j < D; j++) {
                    size_t src = ((size_t)(start + t)) * (size_t)D + (size_t)j;
                    size_t dst = ((size_t)t) * (size_t)D + (size_t)j;
                    double dk = fabs((double)rk[dst] - (double)ksrc[src]);
                    double dv = fabs((double)rv[dst] - (double)vsrc[src]);
                    if (dk > max_abs_err) max_abs_err = dk;
                    if (dv > max_abs_err) max_abs_err = dv;
                }
            }
            pages_verified++;
        }
        layers_paged++;
    }

    rc = wubu_kvfs_pager_flush(&pager);
    if (rc != PAGER_OK) goto done;
    wubu_kvfs_pager_stats(&pager, &stats);
    wubu_kvfs_pager_close(&pager);
    memset(&pager, 0, sizeof(pager));

    /* Reopen from disk to prove persistence and journal recovery. */
    rc = wubu_kvfs_pager_open(&pager, &pc);
    if (rc != PAGER_OK) goto done;
    reopened = true;
    for (uint32_t l = 0u; l < L; l++) {
        WuBuKVFSPagerPageInfo info;
        if (wubu_kvfs_pager_page_info(&pager, l, 0u, &info) != PAGER_OK) {
            rc = PAGER_ECORRUPT;
            goto done;
        }
        uint32_t expect = (D < pc.page_tokens) ? D : pc.page_tokens;
        if (info.token_count != expect) {
            rc = PAGER_ECORRUPT;
            goto done;
        }
    }

    if (out) {
        out->model_layers = L;
        out->model_d_model = D;
        out->layers_paged = layers_paged;
        out->tokens_paged = layers_paged * D;
        out->pages_total = layers_paged * pages_per_layer;
        out->pages_verified = pages_verified;
        out->retrieved_pages = retrieved_pages;
        out->bytes_written = stats.bytes_written;
        out->bytes_read = stats.bytes_read;
        out->max_abs_err = max_abs_err;
        out->roundtrip_ok =
            pages_verified == layers_paged * pages_per_layer &&
            retrieved_pages > 0u && isfinite(max_abs_err) &&
            max_abs_err <= pager_runtime_quant_tol(pc.quant_mode, max_abs_val);
        out->reopened = reopened;
    }
    rc = PAGER_OK;

done:
    wubu_kvfs_pager_close(&pager);
    free(rk);
    free(rv);
    free(pages);
    free(dists);
    wubu_free(&model);
    return rc;
}
