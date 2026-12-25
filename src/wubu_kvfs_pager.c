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

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#define PAGER_HEADER_BYTES      84u
#define PAGER_TRAILER_BYTES     4u
#define PAGER_JOURNAL_BYTES     32u
#define PAGER_JOURNAL_MAGIC     "WKVFJRN"
#define PAGER_JOURNAL_OP_PAGE   1u
#define PAGER_JOURNAL_ST_PENDING 0u
#define PAGER_JOURNAL_ST_COMMIT  1u

/* ---------------- Small utilities ---------------- */

static double pager_now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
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

static double pager_project_ball(float *v, uint32_t d, double c, double max_ratio)
{
    if (!v || d == 0u) return 0.0;
    double c_eff = (c > 1e-8) ? c : 1e-8;
    double rmax = (max_ratio > 0.05 && max_ratio < 0.999) ? max_ratio : 0.96;
    double sq = 0.0;
    for (uint32_t i = 0; i < d; i++) {
        double x = (double)v[i];
        sq += x * x;
    }
    double bn2 = c_eff * sq;
    if (bn2 > rmax) {
        double scale = sqrt(rmax / bn2);
        for (uint32_t i = 0; i < d; i++) v[i] = (float)((double)v[i] * scale);
        bn2 = rmax;
    }
    return bn2;
}

double wubu_kvfs_pager_poincare_dist(const float *a, const float *b,
                                     uint32_t d, double c)
{
    if (!a || !b || d == 0u) return 0.0;
    double c_eff = (c > 1e-8) ? c : 1e-8;
    double sq_a = 0.0, sq_b = 0.0, sq_diff = 0.0;
    for (uint32_t i = 0; i < d; i++) {
        double xa = (double)a[i];
        double xb = (double)b[i];
        double df = xa - xb;
        sq_a += xa * xa;
        sq_b += xb * xb;
        sq_diff += df * df;
    }
    double da = 1.0 - c_eff * sq_a;
    double db = 1.0 - c_eff * sq_b;
    if (da < 1e-6) da = 1e-6;
    if (db < 1e-6) db = 1e-6;
    double arg = 1.0 + 2.0 * c_eff * sq_diff / (da * db);
    if (arg < 1.0) arg = 1.0;
    return acosh(arg) / sqrt(c_eff);
}

static double pager_compute_landmark(const float *k_buf, uint32_t token_count,
                                     uint32_t d, const WuBuKVFSPagerConfig *cfg,
                                     float *out)
{
    if (!out || d == 0u) return 0.0;
    memset(out, 0, (size_t)d * sizeof(float));
    if (token_count == 0u || !k_buf) return 0.0;
    double c_eff = (cfg->curvature > 1e-8) ? cfg->curvature : 1e-8;
    double wsum = 0.0;
    for (uint32_t t = 0; t < token_count; t++) {
        const float *kt = k_buf + (size_t)t * d;
        double sq = 0.0;
        for (uint32_t j = 0; j < d; j++) sq += (double)kt[j] * (double)kt[j];
        double denom = 1.0 - c_eff * sq;
        if (denom < 1e-3) denom = 1e-3;
        double w = 1.0 / denom;
        wsum += w;
        for (uint32_t j = 0; j < d; j++) {
            out[j] = (float)((double)out[j] + w * (double)kt[j]);
        }
    }
    if (wsum > 1e-12) {
        double inv = 1.0 / wsum;
        for (uint32_t j = 0; j < d; j++) out[j] = (float)((double)out[j] * inv);
    }
    return pager_project_ball(out, d, cfg->curvature, cfg->max_norm2_ratio);
}

static double pager_curvature_scale(double c, double bn2, double lo, double hi)
{
    double c_eff = (c > 1e-8) ? c : 1e-8;
    (void)c_eff;
    double denom = 1.0 - bn2;
    if (denom < 1e-3) denom = 1e-3;
    double gamma = 2.0 / denom; /* conformal factor of the Poincare metric */
    if (gamma < lo) gamma = lo;
    if (gamma > hi) gamma = hi;
    return gamma;
}

/* ---------------- Quantization ---------------- */

static uint32_t pager_quant_levels(uint32_t quant_mode)
{
    if (quant_mode == WUBU_KVFS_PAGER_QUANT_INT4) return 15u;
    if (quant_mode == WUBU_KVFS_PAGER_QUANT_INT8) return 255u;
    return 0u;
}

static size_t pager_tensor_bytes(uint32_t token_count, uint32_t d, uint32_t quant_mode)
{
    size_t elems = (size_t)token_count * (size_t)d;
    if (quant_mode == WUBU_KVFS_PAGER_QUANT_INT4) return (elems + 1u) / 2u;
    if (quant_mode == WUBU_KVFS_PAGER_QUANT_INT8) return elems;
    if (quant_mode == WUBU_KVFS_PAGER_QUANT_FP16) return elems * 2u;
    return 0u;
}

static size_t pager_data_bytes(uint32_t token_count, uint32_t d, uint32_t quant_mode)
{
    size_t lm = (size_t)d * sizeof(float);
    size_t t = pager_tensor_bytes(token_count, d, quant_mode);
    return lm + 2u * t;
}

static void pager_encode_tensor(const float *src, size_t n, uint32_t quant_mode,
                                double curv_scale, float *out_min, float *out_scale,
                                uint8_t *dst)
{
    if (!src || n == 0u || !dst) {
        if (out_min) *out_min = 0.0f;
        if (out_scale) *out_scale = 0.0f;
        return;
    }
    double cs = (curv_scale > 1e-12) ? curv_scale : 1.0;
    if (quant_mode == WUBU_KVFS_PAGER_QUANT_FP16) {
        if (out_min) *out_min = 0.0f;
        if (out_scale) *out_scale = 1.0f;
        for (size_t i = 0; i < n; i++) {
            uint16_t h = pager_f32_to_f16(src[i]);
            dst[2u * i]     = (uint8_t)(h & 0xFFu);
            dst[2u * i + 1] = (uint8_t)((h >> 8) & 0xFFu);
        }
        return;
    }
    float mn = src[0];
    float mx = src[0];
    for (size_t i = 1; i < n; i++) {
        if (src[i] < mn) mn = src[i];
        if (src[i] > mx) mx = src[i];
    }
    double levels = (double)pager_quant_levels(quant_mode);
    double base = (levels > 0.0) ? ((double)mx - (double)mn) / levels : 0.0;
    if (base < 1e-12) base = 0.0;
    if (out_min) *out_min = mn;
    if (out_scale) *out_scale = (float)(base / cs);
    if (quant_mode == WUBU_KVFS_PAGER_QUANT_INT8) {
        for (size_t i = 0; i < n; i++) {
            uint32_t q = 0u;
            if (base > 0.0) {
                double rf = ((double)src[i] - (double)mn) / base;
                if (rf < 0.0) rf = 0.0;
                if (rf > levels) rf = levels;
                q = (uint32_t)llround(rf);
            }
            dst[i] = (uint8_t)q;
        }
    } else {
        for (size_t i = 0; i < n; i++) {
            uint32_t q = 0u;
            if (base > 0.0) {
                double rf = ((double)src[i] - (double)mn) / base;
                if (rf < 0.0) rf = 0.0;
                if (rf > levels) rf = levels;
                q = (uint32_t)llround(rf);
            }
            if ((i & 1u) == 0u) {
                dst[i / 2u] = (uint8_t)((dst[i / 2u] & 0xF0u) | (q & 0x0Fu));
            } else {
                dst[i / 2u] = (uint8_t)((dst[i / 2u] & 0x0Fu) | ((q & 0x0Fu) << 4));
            }
        }
    }
}

static void pager_decode_tensor(const uint8_t *src, size_t n, uint32_t quant_mode,
                                double curv_scale, float mn, float scale, float *dst)
{
    if (!src || !dst || n == 0u) return;
    double cs = (curv_scale > 1e-12) ? curv_scale : 1.0;
    if (quant_mode == WUBU_KVFS_PAGER_QUANT_FP16) {
        for (size_t i = 0; i < n; i++) {
            uint16_t h = (uint16_t)((uint16_t)src[2u * i] |
                                    ((uint16_t)src[2u * i + 1u] << 8));
            dst[i] = pager_f16_to_f32(h);
        }
        return;
    }
    double eff = (double)scale * cs;
    if (quant_mode == WUBU_KVFS_PAGER_QUANT_INT8) {
        for (size_t i = 0; i < n; i++) {
            dst[i] = (float)((double)mn + (double)src[i] * eff);
        }
    } else {
        for (size_t i = 0; i < n; i++) {
            uint32_t q = (i & 1u) ? (uint32_t)((src[i / 2u] >> 4) & 0x0Fu)
                                  : (uint32_t)(src[i / 2u] & 0x0Fu);
            dst[i] = (float)((double)mn + (double)q * eff);
        }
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
    bool index_valid;
    size_t index_bytes;
    uint32_t n_levels;
    uint32_t total_nodes;
    uint32_t *level_offset;
    uint32_t *level_count;
    float *node_centroids;
    uint32_t *node_child_start;
    uint32_t *node_child_count;
} PagerLayer;

struct WuBuKVFSPagerLayer {
    PagerLayer l;
};

struct WuBuKVFSPagerSlot {
    bool occupied;
    bool dirty;
    bool prefetched;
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
};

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

static int pager_journal_append(WuBuKVFSPager *p, uint32_t layer, uint32_t page_idx,
                                uint32_t state, bool count_commit);

static int pager_journal_append(WuBuKVFSPager *p, uint32_t layer, uint32_t page_idx,
                                uint32_t state, bool count_commit)
{
    if (!p->journal_fd || p->journal_fd < 0) return 0;
    uint8_t rec[PAGER_JOURNAL_BYTES];
    memset(rec, 0, sizeof(rec));
    memcpy(rec, PAGER_JOURNAL_MAGIC, 8u);
    pager_put_u32(rec + 8u, PAGER_JOURNAL_OP_PAGE);
    pager_put_u32(rec + 12u, state);
    pager_put_u32(rec + 16u, layer);
    pager_put_u32(rec + 20u, page_idx);
    pager_put_u32(rec + 24u, 0u); /* checksum placeholder */
    pager_put_u32(rec + 28u, 0u);
    uint32_t crc = wubu_kvfs_pager_crc32c(rec, sizeof(rec));
    pager_put_u32(rec + 24u, crc);
    int rc = pager_write_all(p->journal_fd, rec, sizeof(rec));
    if (rc == 0 && p->cfg.sync_on_write) (void)fsync(p->journal_fd);
    if (rc == 0) {
        p->stats.journal_records++;
        if (count_commit) p->stats.journal_commits++;
    }
    return rc;
}

/* ---------------- Slot cache and eviction ---------------- */

static WuBuKVFSPagerSlot *pager_find_slot(WuBuKVFSPager *p, uint32_t layer,
                                          uint32_t page_idx)
{
    for (uint32_t i = 0; i < p->cfg.ram_page_budget; i++) {
        WuBuKVFSPagerSlot *s = &p->slots[i];
        if (s->occupied && s->layer == layer && s->page_idx == page_idx) return s;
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
            if (!s->occupied) continue;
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
            if (!s->occupied) continue;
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
        if (!s->occupied) continue;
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
    if (!s->occupied) return;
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
}

static WuBuKVFSPagerSlot *pager_grab_slot(WuBuKVFSPager *p)
{
    for (uint32_t i = 0; i < p->cfg.ram_page_budget; i++) {
        if (!p->slots[i].occupied) return &p->slots[i];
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
    return v;
}

static int pager_slot_ensure_buffers(WuBuKVFSPager *p, WuBuKVFSPagerSlot *s)
{
    size_t elems = (size_t)p->cfg.page_tokens * (size_t)p->cfg.d_model;
    if (s->k_buf && s->v_buf && s->buf_elems == elems) return 0;
    float *k = (float *)calloc(elems, sizeof(float));
    float *v = (float *)calloc(elems, sizeof(float));
    if (!k || !v) {
        free(k);
        free(v);
        return -1;
    }
    free(s->k_buf);
    free(s->v_buf);
    s->k_buf = k;
    s->v_buf = v;
    s->buf_elems = elems;
    return 0;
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
    size_t expect_data = pager_data_bytes(h.token_count, h.d_model, h.quant_mode);
    if ((size_t)h.data_bytes != expect_data ||
        (size_t)h.payload_bytes != expect_data + PAGER_TRAILER_BYTES) {
        if (crc_bad) *crc_bad = true;
        return -2;
    }
    if (v->size < PAGER_HEADER_BYTES + (size_t)h.payload_bytes) {
        if (crc_bad) *crc_bad = true;
        return -2;
    }
    const uint8_t *payload = v->data + PAGER_HEADER_BYTES;
    uint32_t crc = wubu_kvfs_pager_crc32c(payload, (size_t)h.data_bytes);
    uint32_t trailer = pager_get_u32(payload + h.data_bytes);
    if (crc != h.crc32c || trailer != h.crc32c) {
        if (crc_bad) *crc_bad = true;
        return -2;
    }

    size_t d = (size_t)h.d_model;
    const uint8_t *lm_ptr = payload;
    if (out_landmark) {
        for (size_t j = 0; j < d; j++) {
            out_landmark[j] = pager_get_f32(lm_ptr + 4u * j);
        }
    }
    if (out_k || out_v) {
        size_t tbytes = pager_tensor_bytes(h.token_count, h.d_model, h.quant_mode);
        const uint8_t *k_ptr = payload + d * sizeof(float);
        const uint8_t *v_ptr = k_ptr + tbytes;
        size_t elems = (size_t)h.token_count * d;
        double cs = (double)h.curvature_scale;
        if (out_k) pager_decode_tensor(k_ptr, elems, h.quant_mode, cs,
                                       h.kmin, h.kscale, out_k);
        if (out_v) pager_decode_tensor(v_ptr, elems, h.quant_mode, cs,
                                       h.vmin, h.vscale, out_v);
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
    char path[WUBU_KVFS_PAGER_PATH_MAX + 64u];
    pager_page_path(p->cfg.dir_path, layer, page_idx, path, sizeof(path));

    WuBuKVFSPagerSlot *slot = pager_grab_slot(p);
    if (!slot) return -1;
    if (pager_slot_ensure_buffers(p, slot) != 0) return -1;

    PagerFileView view;
    bool warm = false;
    if (pager_view_open(&p->cfg, path, &view, &warm) != 0) return -1;

    WuBuKVFSPagerPageInfo info;
    float *landmark = (float *)calloc((size_t)p->cfg.d_model, sizeof(float));
    if (!landmark) {
        pager_view_close(&view);
        return -1;
    }
    bool crc_bad = false;
    int rc = pager_decode_view(&p->cfg, layer, page_idx, &view, slot->k_buf,
                               slot->v_buf, landmark, &info, &crc_bad);
    size_t bytes = view.size;
    pager_view_close(&view);
    if (rc != 0) {
        if (crc_bad) p->stats.crc_errors++;
        free(landmark);
        return -1;
    }

    slot->occupied = true;
    slot->dirty = false;
    slot->prefetched = is_prefetch;
    slot->layer = layer;
    slot->page_idx = page_idx;
    slot->token_count = info.token_count;
    slot->curvature_scale = info.curvature_scale;
    slot->landmark_norm2 = info.landmark_norm2;
    slot->use_count = 0u;
    slot->last_use_tick = 0u;

    PagerLayer *l = &p->layers[layer].l;
    if (page_idx < l->cap_pages) {
        l->info[page_idx] = info;
        memcpy(l->landmarks + (size_t)page_idx * p->cfg.d_model, landmark,
               (size_t)p->cfg.d_model * sizeof(float));
    }
    free(landmark);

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

static int pager_write_page(WuBuKVFSPager *p, WuBuKVFSPagerSlot *s)
{
    if (!p || !s || !s->occupied) return 0;
    uint32_t d = p->cfg.d_model;
    uint32_t T = s->token_count;
    uint32_t mode = p->cfg.quant_mode;
    if (T == 0u || T > p->cfg.page_tokens) return -1;

    float *landmark = (float *)calloc((size_t)d, sizeof(float));
    if (!landmark) return -1;
    double bn2 = pager_compute_landmark(s->k_buf, T, d, &p->cfg, landmark);
    double cs = pager_curvature_scale(p->cfg.curvature, bn2,
                                      p->cfg.curvature_scale_min,
                                      p->cfg.curvature_scale_max);

    size_t lm_bytes = (size_t)d * sizeof(float);
    size_t tbytes = pager_tensor_bytes(T, d, mode);
    size_t data_bytes = lm_bytes + 2u * tbytes;
    size_t payload_bytes = data_bytes + PAGER_TRAILER_BYTES;

    uint8_t *payload = (uint8_t *)calloc(payload_bytes, 1u);
    if (!payload) {
        free(landmark);
        return -1;
    }
    for (uint32_t j = 0; j < d; j++) pager_put_f32(payload + 4u * j, landmark[j]);

    float kmin = 0.0f, kscale = 0.0f, vmin = 0.0f, vscale = 0.0f;
    size_t elems = (size_t)T * (size_t)d;
    pager_encode_tensor(s->k_buf, elems, mode, cs, &kmin, &kscale,
                        payload + lm_bytes);
    pager_encode_tensor(s->v_buf, elems, mode, cs, &vmin, &vscale,
                        payload + lm_bytes + tbytes);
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
    h.flags           = 0u;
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
        if (pager_journal_append(p, s->layer, s->page_idx,
                                 PAGER_JOURNAL_ST_PENDING, false) != 0) {
            free(payload);
            free(landmark);
            return -1;
        }
    }

    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        free(payload);
        free(landmark);
        return -1;
    }
    int rc = pager_write_all(fd, hbuf, sizeof(hbuf));
    if (rc == 0) rc = pager_write_all(fd, payload, payload_bytes);
    if (rc == 0 && p->cfg.sync_on_write) (void)fsync(fd);
    (void)close(fd);
    if (rc != 0) {
        (void)unlink(tmp);
        free(payload);
        free(landmark);
        return -1;
    }
    if (rename(tmp, path) != 0) {
        (void)unlink(tmp);
        free(payload);
        free(landmark);
        return -1;
    }
    if (p->cfg.sync_on_write) pager_fsync_dir(p->cfg.dir_path);

    if (p->cfg.journal_enabled) {
        (void)pager_journal_append(p, s->layer, s->page_idx,
                                   PAGER_JOURNAL_ST_COMMIT, true);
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
    p->stats.pages_written++;
    p->stats.bytes_written += (uint64_t)PAGER_HEADER_BYTES + (uint64_t)payload_bytes;

    free(payload);
    free(landmark);
    return 0;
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
    if (!cfg) return -1;
    if (!cfg->dir_path[0]) return -1;
    if (cfg->n_layers == 0u || cfg->d_model == 0u || cfg->page_tokens == 0u) return -1;
    if (cfg->max_ctx == 0u || cfg->max_ctx > WUBU_KVFS_PAGER_MAX_CTX) return -1;
    if (cfg->max_gen == 0u || cfg->max_gen > WUBU_KVFS_PAGER_MAX_GEN) return -1;
    if (cfg->ram_page_budget == 0u || cfg->output_ring_slots == 0u) return -1;
    if (cfg->quant_mode > WUBU_KVFS_PAGER_QUANT_FP16) return -1;
    if (!(cfg->curvature > 0.0) || !isfinite(cfg->curvature)) return -1;
    if (!(cfg->max_norm2_ratio > 0.0) || !(cfg->max_norm2_ratio < 1.0)) return -1;
    if (!(cfg->curvature_scale_min > 0.0) || !(cfg->curvature_scale_max >= cfg->curvature_scale_min)) return -1;
    if (cfg->index_fanout < 2u) return -1;
    if (cfg->top_k == 0u || cfg->search_beam == 0u) return -1;
    if (cfg->recency_decay < 0.0) return -1;
    return 0;
}

int wubu_kvfs_pager_open(WuBuKVFSPager *p, const WuBuKVFSPagerConfig *cfg)
{
    if (!p || !cfg) return -1;
    memset(p, 0, sizeof(*p));
    p->journal_fd = -1;
    if (pager_validate_config(cfg) != 0) return -1;
    p->cfg = *cfg;
    if (p->cfg.prefetch_depth > 64u) p->cfg.prefetch_depth = 64u;
    p->cfg.io_align_bytes = pager_normalize_align(p->cfg.io_align_bytes);
    if (pager_mkdir_p(p->cfg.dir_path) != 0) return -1;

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
        return -1;
    }

    uint32_t cap_pages = (p->cfg.max_ctx + p->cfg.page_tokens - 1u) / p->cfg.page_tokens;
    if (cap_pages == 0u) cap_pages = 1u;
    for (uint32_t l = 0; l < p->cfg.n_layers; l++) {
        PagerLayer *pl = &p->layers[l].l;
        pl->cap_pages = cap_pages;
        pl->n_pages = 0u;
        pl->total_tokens = 0u;
        pl->info = (WuBuKVFSPagerPageInfo *)calloc(cap_pages, sizeof(WuBuKVFSPagerPageInfo));
        pl->landmarks = (float *)calloc((size_t)cap_pages * p->cfg.d_model,
                                        sizeof(float));
        if (!pl->info || !pl->landmarks) {
            wubu_kvfs_pager_close(p);
            return -1;
        }
    }

    if (p->cfg.journal_enabled) {
        char jpath[WUBU_KVFS_PAGER_PATH_MAX + 64u];
        pager_journal_path(p->cfg.dir_path, jpath, sizeof(jpath));
        p->journal_fd = open(jpath, O_RDWR | O_CREAT | O_APPEND, 0644);
        if (p->journal_fd < 0) {
            wubu_kvfs_pager_close(p);
            return -1;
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
        return -1;
    }
    return 0;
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
    if (!p || !p->opened) return -1;
    for (uint32_t i = 0; i < p->cfg.ram_page_budget; i++) {
        WuBuKVFSPagerSlot *s = &p->slots[i];
        if (s->occupied && s->dirty) {
            if (pager_write_page(p, s) != 0) return -1;
        }
    }
    if (p->journal_fd >= 0 && p->cfg.sync_on_write) (void)fsync(p->journal_fd);
    if (p->cfg.sync_on_write) pager_fsync_dir(p->cfg.dir_path);
    return 0;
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
}

int wubu_kvfs_pager_scan(WuBuKVFSPager *p)
{
    if (!p || !p->opened || !p->layers) return -1;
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
    return 0;
}

/* ---------------- Journal recovery ---------------- */

static void pager_recovery_record_committed(WuBuKVFSPagerRecoveryReport *rep,
                                            uint32_t *pend_layers,
                                            uint32_t *pend_pages,
                                            bool *pend_committed,
                                            uint32_t n_pending,
                                            uint32_t layer, uint32_t page_idx)
{
    for (uint32_t i = 0; i < n_pending; i++) {
        if (!pend_committed[i] && pend_layers[i] == layer && pend_pages[i] == page_idx) {
            pend_committed[i] = true;
            if (rep) rep->committed++;
            return;
        }
    }
}

int wubu_kvfs_pager_recover(const WuBuKVFSPagerConfig *cfg,
                            WuBuKVFSPagerRecoveryReport *out)
{
    if (!cfg || !out) return -1;
    memset(out, 0, sizeof(*out));
    char jpath[WUBU_KVFS_PAGER_PATH_MAX + 64u];
    pager_journal_path(cfg->dir_path, jpath, sizeof(jpath));

    int jfd = open(jpath, O_RDONLY);
    uint32_t *pend_layers = NULL;
    uint32_t *pend_pages = NULL;
    bool *pend_committed = NULL;
    uint32_t n_pending = 0u;
    uint32_t cap_pending = 0u;

    if (jfd >= 0) {
        struct stat st;
        if (fstat(jfd, &st) == 0 && st.st_size > 0 && S_ISREG(st.st_mode)) {
            size_t size = (size_t)st.st_size;
            uint8_t *buf = (uint8_t *)malloc(size);
            if (!buf) {
                (void)close(jfd);
                return -1;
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
                if (memcmp(rec, PAGER_JOURNAL_MAGIC, 8u) != 0) {
                    pos += PAGER_JOURNAL_BYTES;
                    continue;
                }
                uint32_t op    = pager_get_u32(rec + 8u);
                uint32_t state = pager_get_u32(rec + 12u);
                uint32_t layer = pager_get_u32(rec + 16u);
                uint32_t pidx  = pager_get_u32(rec + 20u);
                uint32_t crc   = pager_get_u32(rec + 24u);
                uint8_t tmp[PAGER_JOURNAL_BYTES];
                memcpy(tmp, rec, PAGER_JOURNAL_BYTES);
                pager_put_u32(tmp + 24u, 0u);
                uint32_t want = wubu_kvfs_pager_crc32c(tmp, sizeof(tmp));
                pos += PAGER_JOURNAL_BYTES;
                if (op != PAGER_JOURNAL_OP_PAGE || crc != want) continue;
                out->records_scanned++;
                if (state == PAGER_JOURNAL_ST_PENDING) {
                    if (n_pending == cap_pending) {
                        uint32_t ncap = (cap_pending == 0u) ? 16u : cap_pending * 2u;
                        uint32_t *nl = (uint32_t *)realloc(pend_layers, (size_t)ncap * sizeof(uint32_t));
                        uint32_t *np = (uint32_t *)realloc(pend_pages, (size_t)ncap * sizeof(uint32_t));
                        bool *nc = (bool *)realloc(pend_committed, (size_t)ncap * sizeof(bool));
                        if (!nl || !np || !nc) {
                            free(nl ? nl : pend_layers);
                            free(np ? np : pend_pages);
                            free(nc ? nc : pend_committed);
                            free(buf);
                            (void)close(jfd);
                            return -1;
                        }
                        pend_layers = nl;
                        pend_pages = np;
                        pend_committed = nc;
                        cap_pending = ncap;
                    }
                    pend_layers[n_pending] = layer;
                    pend_pages[n_pending] = pidx;
                    pend_committed[n_pending] = false;
                    n_pending++;
                } else if (state == PAGER_JOURNAL_ST_COMMIT) {
                    pager_recovery_record_committed(out, pend_layers, pend_pages,
                                                    pend_committed, n_pending,
                                                    layer, pidx);
                }
            }
            free(buf);
        }
        (void)close(jfd);
    }

    for (uint32_t i = 0; i < n_pending; i++) {
        if (pend_committed[i]) continue;
        out->recovered_uncommitted++;
        char path[WUBU_KVFS_PAGER_PATH_MAX + 64u];
        pager_page_path(cfg->dir_path, pend_layers[i], pend_pages[i], path, sizeof(path));
        if (unlink(path) == 0) out->rolled_back++;
    }
    free(pend_layers);
    free(pend_pages);
    free(pend_committed);

    (void)pager_remove_tmp_files(cfg->dir_path, &out->temp_removed);

    /* Truncate the recovered journal so future opens start clean. */
    int tfd = open(jpath, O_WRONLY | O_TRUNC);
    if (tfd >= 0) (void)close(tfd);
    if (cfg->sync_on_write) pager_fsync_dir(cfg->dir_path);
    return 0;
}

/* ---------------- Append / read ---------------- */

static int pager_prefetch_internal(WuBuKVFSPager *p, uint32_t layer,
                                   uint32_t start_page, uint32_t depth)
{
    PagerLayer *l = &p->layers[layer].l;
    for (uint32_t i = 0; i < depth; i++) {
        uint32_t idx = start_page + i;
        if (idx >= l->n_pages) break;
        if (pager_find_slot(p, layer, idx)) continue;
        (void)pager_load_page_into_slot(p, layer, idx, true);
    }
    return 0;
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

int wubu_kvfs_pager_append_tokens(WuBuKVFSPager *p, uint32_t layer,
                                  const float *k, const float *v,
                                  uint32_t n_tokens, uint64_t *out_pos)
{
    if (!p || !p->opened || layer >= p->cfg.n_layers || !k || !v || n_tokens == 0u) return -1;
    PagerLayer *l = &p->layers[layer].l;
    uint64_t start = l->total_tokens;
    if (start + (uint64_t)n_tokens > (uint64_t)p->cfg.max_ctx) return -1;
    if (out_pos) *out_pos = start;

    uint32_t d = p->cfg.d_model;
    uint32_t done = 0u;
    while (done < n_tokens) {
        uint32_t page_idx;
        if (l->n_pages == 0u ||
            l->info[l->n_pages - 1u].token_count >= p->cfg.page_tokens) {
            if (l->n_pages >= l->cap_pages) return -1;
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
                if (pager_load_page_into_slot(p, layer, page_idx, false) != 0) return -1;
                slot = pager_find_slot(p, layer, page_idx);
                if (!slot) return -1;
            } else {
                slot = pager_grab_slot(p);
                if (!slot) return -1;
                if (pager_slot_ensure_buffers(p, slot) != 0) return -1;
                slot->occupied = true;
                slot->dirty = false;
                slot->prefetched = false;
                slot->layer = layer;
                slot->page_idx = page_idx;
                slot->token_count = 0u;
                slot->use_count = 0u;
                slot->last_use_tick = 0u;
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
        double bn2 = pager_compute_landmark(slot->k_buf, slot->token_count, d,
                                            &p->cfg, lm);
        double cs = pager_curvature_scale(p->cfg.curvature, bn2,
                                          p->cfg.curvature_scale_min,
                                          p->cfg.curvature_scale_max);
        l->info[page_idx].landmark_norm2 = (float)bn2;
        l->info[page_idx].curvature = (float)p->cfg.curvature;
        l->info[page_idx].curvature_scale = (float)cs;
        slot->landmark_norm2 = (float)bn2;
        slot->curvature_scale = (float)cs;

        if (slot->token_count >= p->cfg.page_tokens) {
            if (pager_write_page(p, slot) != 0) return -1;
        }

        l->total_tokens += (uint64_t)take;
        p->stats.tokens_appended += (uint64_t)take;
        done += take;
    }
    pager_invalidate_index(l);
    return 0;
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
    if (!p || !p->opened || layer >= p->cfg.n_layers) return -1;
    PagerLayer *l = &p->layers[layer].l;
    if (page_idx >= l->n_pages) return -1;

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
            if (pager_load_page_into_slot(p, layer, page_idx, false) != 0) return -1;
            slot = pager_find_slot(p, layer, page_idx);
            if (!slot) return -1;
            was_prefetched = slot->prefetched;
            slot->prefetched = false;
            if (was_prefetched) p->stats.prefetch_hits++;
        } else {
            /* Empty metadata slot (should not occur) -> rebuild from disk. */
            if (pager_view_landmark_only(p, layer, page_idx, NULL, NULL) != 0) return -1;
            return -1;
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
    return 0;
}

int wubu_kvfs_pager_page_info(const WuBuKVFSPager *p, uint32_t layer,
                              uint32_t page_idx, WuBuKVFSPagerPageInfo *out)
{
    if (!p || !out || layer >= p->cfg.n_layers) return -1;
    const PagerLayer *l = &p->layers[layer].l;
    if (page_idx >= l->n_pages || l->info[page_idx].token_count == 0u) return -1;
    *out = l->info[page_idx];
    return 0;
}

int wubu_kvfs_pager_prefetch(WuBuKVFSPager *p, uint32_t layer,
                             uint32_t start_page, uint32_t depth)
{
    if (!p || !p->opened || layer >= p->cfg.n_layers) return -1;
    if (depth == 0u) depth = p->cfg.prefetch_depth;
    return pager_prefetch_internal(p, layer, start_page, depth);
}

/* ---------------- Hierarchical index ---------------- */

int wubu_kvfs_pager_index_build(WuBuKVFSPager *p, uint32_t layer)
{
    if (!p || !p->opened || layer >= p->cfg.n_layers) return -1;
    PagerLayer *l = &p->layers[layer].l;
    pager_free_index(l);
    if (l->n_pages == 0u) {
        l->index_valid = true;
        return 0;
    }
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
        return -1;
    }
    uint32_t total = 0u;
    count = l->n_pages;
    for (uint32_t lev = 0; lev < n_levels; lev++) {
        lo[lev] = total;
        lc[lev] = count;
        total += count;
        if (count > 1u) count = (count + fanout - 1u) / fanout;
    }
    lo[n_levels] = total;

    float *centroids = (float *)calloc((size_t)total * p->cfg.d_model, sizeof(float));
    uint32_t *cs = (uint32_t *)calloc(total, sizeof(uint32_t));
    uint32_t *cc = (uint32_t *)calloc(total, sizeof(uint32_t));
    if (!centroids || !cs || !cc) {
        free(lo); free(lc); free(centroids); free(cs); free(cc);
        return -1;
    }

    /* Level 0: one leaf node per page. */
    for (uint32_t i = 0; i < lc[0]; i++) {
        memcpy(centroids + (size_t)i * p->cfg.d_model,
               l->landmarks + (size_t)i * p->cfg.d_model,
               (size_t)p->cfg.d_model * sizeof(float));
        cs[lo[0] + i] = i;
        cc[lo[0] + i] = 1u;
    }
    /* Higher levels: fanout-grouped hyperbolic centroids. */
    for (uint32_t lev = 1u; lev < n_levels; lev++) {
        for (uint32_t i = 0; i < lc[lev]; i++) {
            uint32_t child_start = lo[lev - 1u] + i * fanout;
            uint32_t remaining = lc[lev - 1u] - i * fanout;
            uint32_t child_count = (remaining < fanout) ? remaining : fanout;
            uint32_t node = lo[lev] + i;
            cs[node] = child_start;
            cc[node] = child_count;
            float *dst = centroids + (size_t)node * p->cfg.d_model;
            for (uint32_t c = 0; c < child_count; c++) {
                const float *src = centroids +
                    (size_t)(child_start + c) * p->cfg.d_model;
                for (uint32_t j = 0; j < p->cfg.d_model; j++) dst[j] += src[j];
            }
            double inv = (child_count > 0u) ? 1.0 / (double)child_count : 0.0;
            for (uint32_t j = 0; j < p->cfg.d_model; j++) dst[j] = (float)((double)dst[j] * inv);
            (void)pager_project_ball(dst, p->cfg.d_model, p->cfg.curvature,
                                     p->cfg.max_norm2_ratio);
        }
    }

    l->level_offset = lo;
    l->level_count = lc;
    l->node_centroids = centroids;
    l->node_child_start = cs;
    l->node_child_count = cc;
    l->n_levels = n_levels;
    l->total_nodes = total;
    size_t bytes = ((size_t)n_levels + 1u) * sizeof(uint32_t) +
                   (size_t)n_levels * sizeof(uint32_t) +
                   (size_t)total * p->cfg.d_model * sizeof(float) +
                   2u * (size_t)total * sizeof(uint32_t);
    l->index_bytes = bytes;
    l->index_valid = true;
    return 0;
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

static double pager_leaf_distance(const WuBuKVFSPager *p, uint32_t layer,
                                  uint32_t page_idx, const float *query)
{
    double d = wubu_kvfs_pager_poincare_dist(query,
                                             pager_layer_landmark(p, layer, page_idx),
                                             p->cfg.d_model, p->cfg.curvature);
    double w = p->cfg.retrieval_recency_weight;
    if (w > 0.0 && p->cfg.recency_decay > 0.0) {
        if (w > 1.0) w = 1.0;
        const WuBuKVFSPagerPageInfo *info = &p->layers[layer].l.info[page_idx];
        double recency = 0.0;
        if (info->last_use_tick > 0u && p->tick >= info->last_use_tick) {
            double age = (double)(p->tick - info->last_use_tick);
            recency = exp(-p->cfg.recency_decay * age);
        }
        d *= (1.0 - w * recency);
    }
    return d;
}

int wubu_kvfs_pager_retrieve(WuBuKVFSPager *p, uint32_t layer, const float *query,
                             uint32_t top_k, uint32_t *out_pages,
                             float *out_dists, WuBuKVFSPagerRetrieveResult *out_meta)
{
    if (!p || !p->opened || layer >= p->cfg.n_layers || !query) return -1;
    PagerLayer *l = &p->layers[layer].l;
    if (top_k == 0u) top_k = p->cfg.top_k;
    if (top_k == 0u) return -1;
    if (out_meta) memset(out_meta, 0, sizeof(*out_meta));
    if (!l->index_valid || (l->n_levels > 0u && l->level_count && l->level_count[0] != l->n_pages)) {
        if (wubu_kvfs_pager_index_build(p, layer) != 0) return -1;
    }
    if (l->n_pages == 0u) {
        if (out_meta) {
            out_meta->top_k = top_k;
            out_meta->index_levels = 0u;
        }
        return 0;
    }

    uint32_t cap = (top_k < l->n_pages) ? top_k : l->n_pages;
    uint32_t beam = p->cfg.search_beam;
    if (beam < top_k) beam = top_k;
    if (beam > l->n_pages) beam = l->n_pages;
    if (beam == 0u) beam = 1u;

    PagerCandidate *cur = (PagerCandidate *)calloc(beam + 1u, sizeof(PagerCandidate));
    PagerCandidate *nxt = (PagerCandidate *)calloc((size_t)beam * p->cfg.index_fanout + 1u,
                                                   sizeof(PagerCandidate));
    PagerCandidate *res = (PagerCandidate *)calloc((size_t)cap + 1u, sizeof(PagerCandidate));
    if (!cur || !nxt || !res) {
        free(cur); free(nxt); free(res);
        return -1;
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
                    const float *cc = l->node_centroids +
                        (size_t)child * p->cfg.d_model;
                    double d = wubu_kvfs_pager_poincare_dist(query, cc,
                                                             p->cfg.d_model,
                                                             p->cfg.curvature);
                    if (lev - 1u == 0u) leaf_evals++;
                    else nodes_visited++;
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
        return 0;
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
    return 0;
}

/* ---------------- Compaction, cache query, output ring ---------------- */

int wubu_kvfs_pager_compact(WuBuKVFSPager *p)
{
    if (!p || !p->opened) return -1;
    if (wubu_kvfs_pager_flush(p) != 0) return -1;

    for (uint32_t i = 0; i < p->cfg.ram_page_budget; i++) {
        pager_release_slot(p, &p->slots[i]);
    }
    uint64_t removed = 0u;
    (void)pager_remove_tmp_files(p->cfg.dir_path, &removed);
    if (p->journal_fd >= 0) {
        (void)ftruncate(p->journal_fd, 0);
        (void)fsync(p->journal_fd);
    }
    for (uint32_t l = 0; l < p->cfg.n_layers; l++) {
        if (wubu_kvfs_pager_index_build(p, l) != 0) return -1;
    }
    return 0;
}

bool wubu_kvfs_pager_cache_contains(const WuBuKVFSPager *p, uint32_t layer,
                                    uint32_t page_idx)
{
    if (!p || !p->opened || layer >= p->cfg.n_layers) return false;
    for (uint32_t i = 0; i < p->cfg.ram_page_budget; i++) {
        const WuBuKVFSPagerSlot *s = &p->slots[i];
        if (s->occupied && s->layer == layer && s->page_idx == page_idx) return true;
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

int wubu_kvfs_pager_bench_needle(const WuBuKVFSPagerConfig *base_cfg,
                                 const WuBuKVFSPagerNeedleConfig *ncfg,
                                 WuBuKVFSPagerNeedleReport *out)
{
    if (!base_cfg || !ncfg || !out) return -1;
    memset(out, 0, sizeof(*out));
    uint32_t H = ncfg->haystack_tokens;
    if (H == 0u) return -1;
    if (H > WUBU_KVFS_PAGER_MAX_CTX) return -1;
    uint32_t n_q = (ncfg->n_queries > 0u) ? ncfg->n_queries : 1u;

    WuBuKVFSPagerConfig cfg = *base_cfg;
    if (cfg.page_tokens == 0u) return -1;
    if (cfg.max_ctx < H) cfg.max_ctx = H;
    if (cfg.max_ctx > WUBU_KVFS_PAGER_MAX_CTX) cfg.max_ctx = WUBU_KVFS_PAGER_MAX_CTX;
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", base_cfg->dir_path);
    if (pager_mkdir_p(cfg.dir_path) != 0) return -1;

    char run_dir[WUBU_KVFS_PAGER_PATH_MAX];
    pager_unique_dir(&cfg, ncfg, run_dir, sizeof(run_dir));
    if (pager_mkdir_p(run_dir) != 0) return -1;
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", run_dir);

    uint32_t total_pages = (H + cfg.page_tokens - 1u) / cfg.page_tokens;
    uint32_t n_needles = (ncfg->n_needles > 0u) ? ncfg->n_needles : 1u;
    if (n_needles > total_pages) {
        (void)pager_rm_rf(run_dir);
        return -1;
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
    if (!needle_pos || !needle_page || !needle_len || !needle_dirs || !tmpdir ||
        !kbuf || !vbuf || !query || !page_needle) {
        free(needle_pos); free(needle_page); free(needle_len); free(needle_dirs);
        free(tmpdir); free(kbuf); free(vbuf); free(query); free(page_needle);
        (void)pager_rm_rf(run_dir);
        return -1;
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
        (void)pager_rm_rf(run_dir);
        return -1;
    }

    double noise_amp = (ncfg->noise_amplitude > 0.0) ? ncfg->noise_amplitude : 0.05;
    double needle_amp = (ncfg->needle_amplitude > 0.0) ? ncfg->needle_amplitude : 1.0;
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
        if (wubu_kvfs_pager_append_tokens(&p, 0u, kbuf, vbuf, batch, NULL) != 0) {
            wubu_kvfs_pager_close(&p);
            free(needle_pos); free(needle_page); free(needle_len); free(needle_dirs);
            free(tmpdir); free(kbuf); free(vbuf); free(query); free(page_needle);
            (void)pager_rm_rf(run_dir);
            return -1;
        }
        pos += batch;
    }
    (void)wubu_kvfs_pager_flush(&p);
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
        (void)pager_rm_rf(run_dir);
        return -1;
    }

    uint32_t top1_hits = 0u;
    uint32_t topk_hits = 0u;
    uint64_t nodes_visited = 0u;
    uint64_t leaf_evals = 0u;
    uint32_t index_levels = 0u;
    double query_time = 0.0;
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
        query_time += pager_now_sec() - q0;
        if (rc != 0) continue;
        nodes_visited += meta.nodes_visited;
        leaf_evals += meta.leaf_evals;
        index_levels = meta.index_levels;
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
    (void)pager_rm_rf(run_dir);
    return 0;
}
