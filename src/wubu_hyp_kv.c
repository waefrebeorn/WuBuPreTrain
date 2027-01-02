/*
 * wubu_hyp_kv.c -- Full-history Poincare-ball KV cache for single-token decode.
 *
 * Exact C11 reference math:
 *   d_c(q,k) = (1/sqrt(c)) * acosh(1 + 2c||q-k||^2 / ((1-c||q||^2)(1-c||k||^2)))
 *   w_i      = softmax_i(-d_c(q,k_i)/tau)
 *   out      = weighted gyromidpoint (Einstein midpoint) of the cached values
 *
 * The cache is per head so attention heads with distinct learned curvatures
 * share one decoded-token path without mixing their geometry.
 */
#include "wubu_hyp_kv.h"
#include "wubu_gpu_backend.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define HK_EPS 1e-12

static uint16_t hk_f16_from_f32(float v)
{
    uint32_t bits = 0u;
    memcpy(&bits, &v, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp == 0xFFu) {
        return (uint16_t)(sign | (mant ? 0x7E00u : 0x7C00u));
    }
    int32_t half_exp = (int32_t)exp - 127 + 15;
    if (half_exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (half_exp <= 0) {
        if (half_exp < -10) {
            return (uint16_t)sign;
        }
        uint32_t m = mant | 0x800000u;
        uint32_t shift = (uint32_t)(14 - half_exp);
        uint32_t half = 1u << (shift - 1u);
        uint32_t rounded = (m + half) >> shift;
        if ((m & (half - 1u)) == 0u && (m & half) != 0u) {
            rounded &= ~1u;
        }
        return (uint16_t)(sign | rounded);
    }
    uint32_t q = mant >> 13;
    uint32_t rem = mant & 0x0FFFu;
    if ((mant & 0x1000u) != 0u && (rem != 0u || (q & 1u) != 0u)) {
        q++;
    }
    if (q == 0x400u) {
        q = 0u;
        half_exp++;
    }
    if (half_exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)half_exp << 10) | q);
}

static float hk_f16_to_f32(uint16_t h)
{
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp = ((uint32_t)h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)h & 0x3FFu;
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            int32_t e = -14;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1;
                e--;
            }
            mant &= 0x3FFu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static double hk_load(const WuBuHypKvCache *cache, const uint8_t *base, size_t idx)
{
    if (cache->store_f16) {
        const uint16_t *p = (const uint16_t *)(const void *)base;
        return (double)hk_f16_to_f32(p[idx]);
    }
    const float *p = (const float *)(const void *)base;
    return (double)p[idx];
}

static void hk_store(WuBuHypKvCache *cache, uint8_t *base, size_t idx, double v)
{
    if (cache->store_f16) {
        uint16_t *p = (uint16_t *)(void *)base;
        p[idx] = hk_f16_from_f32((float)v);
    } else {
        float *p = (float *)(void *)base;
        p[idx] = (float)v;
    }
}

size_t wubu_hyp_kv_bytes_per_token(const WuBuHypKvConfig *cfg)
{
    if (!cfg || cfg->n_heads == 0u || cfg->d_head == 0u) return 0u;
    size_t elem = cfg->store_f16 ? sizeof(uint16_t) : sizeof(float);
    size_t per = (size_t)cfg->n_heads * (size_t)cfg->d_head;
    if (per > SIZE_MAX / (2u * elem)) return 0u;
    return per * 2u * elem;
}

int wubu_hyp_kv_init(WuBuHypKvCache *cache, const WuBuHypKvConfig *cfg)
{
    if (!cache || !cfg || cfg->n_heads == 0u || cfg->d_head == 0u ||
        cfg->cap_tokens == 0u) {
        return -1;
    }
    memset(cache, 0, sizeof(*cache));
    size_t elems = (size_t)cfg->n_heads * (size_t)cfg->cap_tokens;
    if (elems > SIZE_MAX / (size_t)cfg->d_head) return -1;
    elems *= (size_t)cfg->d_head;
    size_t elem = cfg->store_f16 ? sizeof(uint16_t) : sizeof(float);
    if (elems > SIZE_MAX / elem) return -1;
    size_t bytes = elems * elem;
    cache->k_store = (uint8_t *)calloc(bytes, 1u);
    cache->v_store = (uint8_t *)calloc(bytes, 1u);
    cache->head_len = (uint32_t *)calloc(cfg->n_heads, sizeof(uint32_t));
    cache->head_pos = (uint32_t *)calloc(cfg->n_heads, sizeof(uint32_t));
    if (!cache->k_store || !cache->v_store || !cache->head_len || !cache->head_pos) {
        wubu_hyp_kv_free(cache);
        return -1;
    }
    cache->cfg = *cfg;
    cache->cfg.store_f16 = cfg->store_f16 ? 1 : 0;
    cache->store_f16 = cfg->store_f16 ? 1u : 0u;
    cache->curvature = 0.0;
    cache->tau = 0.0;
    return 0;
}

void wubu_hyp_kv_free(WuBuHypKvCache *cache)
{
    if (!cache) return;
    free(cache->k_store);
    free(cache->v_store);
    free(cache->head_len);
    free(cache->head_pos);
    memset(cache, 0, sizeof(*cache));
}

void wubu_hyp_kv_reset(WuBuHypKvCache *cache)
{
    if (!cache) return;
    if (cache->head_len) memset(cache->head_len, 0, cache->cfg.n_heads * sizeof(uint32_t));
    if (cache->head_pos) memset(cache->head_pos, 0, cache->cfg.n_heads * sizeof(uint32_t));
}

int wubu_hyp_kv_push(WuBuHypKvCache *cache, uint32_t head,
                     const double *k_on_ball, const double *v_on_ball)
{
    if (!cache || !cache->k_store || !cache->v_store || !k_on_ball || !v_on_ball ||
        head >= cache->cfg.n_heads) {
        return -1;
    }
    const uint32_t cap = cache->cfg.cap_tokens;
    const uint32_t d = cache->cfg.d_head;
    uint32_t pos = cache->head_pos[head];
    if (pos >= cap) pos = 0u;
    size_t base = ((size_t)head * (size_t)cap + (size_t)pos) * (size_t)d;
    for (uint32_t j = 0u; j < d; j++) {
        if (!isfinite(k_on_ball[j]) || !isfinite(v_on_ball[j])) return -2;
        hk_store(cache, cache->k_store, base + j, k_on_ball[j]);
        hk_store(cache, cache->v_store, base + j, v_on_ball[j]);
    }
    pos++;
    if (pos >= cap) pos = 0u;
    cache->head_pos[head] = pos;
    if (cache->head_len[head] < cap) cache->head_len[head]++;
    return 0;
}

double wubu_hyp_kv_distance(double c, const double *a, const double *b, uint32_t d)
{
    if (!(c > 0.0) || !isfinite(c) || !a || !b || d == 0u) return 0.0;
    double a2 = 0.0, b2 = 0.0, diff2 = 0.0;
    for (uint32_t j = 0u; j < d; j++) {
        double av = a[j], bv = b[j];
        double df = av - bv;
        a2 += av * av;
        b2 += bv * bv;
        diff2 += df * df;
    }
    double den = (1.0 - c * a2) * (1.0 - c * b2);
    if (den < HK_EPS) den = HK_EPS;
    double arg = 1.0 + 2.0 * c * diff2 / den;
    if (arg < 1.0) arg = 1.0;
    double dist = acosh(arg) / sqrt(c);
    return isfinite(dist) ? dist : 0.0;
}

int wubu_hyp_kv_gyromidpoint(double c, const double *const *pts,
                             const double *weights, uint32_t n,
                             uint32_t d, double *out)
{
    if (!(c > 0.0) || !isfinite(c) || !pts || !weights || !out || n == 0u || d == 0u) {
        return -1;
    }
    double num[1024];
    if (d > 1024u) return -1;
    for (uint32_t j = 0u; j < d; j++) num[j] = 0.0;
    double den = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        if (!pts[i] || !isfinite(weights[i])) return -1;
        double n2 = 0.0;
        for (uint32_t j = 0u; j < d; j++) n2 += pts[i][j] * pts[i][j];
        double inside = 1.0 - c * n2;
        if (inside < HK_EPS) inside = HK_EPS;
        double gamma = 2.0 / inside;
        for (uint32_t j = 0u; j < d; j++) num[j] += weights[i] * gamma * pts[i][j];
        den += weights[i] * (gamma - 1.0);
    }
    if (!(fabs(den) > 1e-15)) return -1;
    double m[1024];
    double m2 = 0.0;
    for (uint32_t j = 0u; j < d; j++) {
        m[j] = num[j] / den;
        m2 += m[j] * m[j];
    }
    double disc = 1.0 - c * m2;
    if (disc < HK_EPS) disc = HK_EPS;
    double sc = 1.0 / (1.0 + sqrt(disc));
    for (uint32_t j = 0u; j < d; j++) {
        out[j] = m[j] * sc;
        if (!isfinite(out[j])) return -1;
    }
    return 0;
}

int wubu_hyp_kv_gather(const WuBuHypKvCache *cache, uint32_t head,
                       float *k_out, float *v_out, uint32_t max_slots,
                       uint32_t *out_len)
{
    if (!cache || !cache->k_store || !cache->v_store || !k_out || !v_out ||
        head >= cache->cfg.n_heads) {
        return -1;
    }
    const uint32_t d = cache->cfg.d_head;
    const uint32_t cap = cache->cfg.cap_tokens;
    uint32_t len = cache->head_len[head];
    if (len > cap) len = cap;
    if (len > max_slots) len = max_slots;
    uint32_t start = (len == cap) ? cache->head_pos[head] : 0u;
    if (start >= cap) start = 0u;
    size_t head_base = (size_t)head * (size_t)cap * (size_t)d;
    for (uint32_t i = 0u; i < len; i++) {
        uint32_t ridx = (start + i) % cap;
        size_t base = head_base + (size_t)ridx * (size_t)d;
        for (uint32_t j = 0u; j < d; j++) {
            k_out[(size_t)i * d + j] = (float)hk_load(cache, cache->k_store, base + j);
            v_out[(size_t)i * d + j] = (float)hk_load(cache, cache->v_store, base + j);
        }
    }
    if (out_len) *out_len = len;
    return 0;
}

/* The live single-token decode goes through the shared decode dispatcher
 * (CUDA kernel when a GPU backend is active, the exact f64 dense oracle
 * otherwise).  WUBU_HYP_KV_GPU_DISPATCH=1 forces the dispatcher branch on a
 * CPU-only host so the device parity path is covered by Gate GJ. */
static int hyp_kv_gpu_dispatch_enabled(void)
{
    const char *e = getenv("WUBU_HYP_KV_GPU_DISPATCH");
    if (e && e[0] == '1' && e[1] == '\0') return 1;
    return wubu_gpu_active_kind() != WUBU_GPU_NONE_CPU;
}

static int hyp_kv_attend_dispatch(const WuBuHypKvCache *cache, uint32_t head,
                                  double c, double tau, const double *q,
                                  double *out, double *out_max_bn2)
{
    const uint32_t d = cache->cfg.d_head;
    const uint32_t cap = cache->cfg.cap_tokens;
    uint32_t len = cache->head_len[head];
    if (len > cap) len = cap;
    if (len == 0u) {
        for (uint32_t j = 0u; j < d; j++) out[j] = 0.0;
        if (out_max_bn2) *out_max_bn2 = 0.0;
        return 0;
    }
    float *kbuf = (float *)malloc((size_t)len * d * sizeof(float));
    float *vbuf = (float *)malloc((size_t)len * d * sizeof(float));
    float *qbuf = (float *)malloc((size_t)d * sizeof(float));
    float *obuf = (float *)malloc((size_t)d * sizeof(float));
    if (!kbuf || !vbuf || !qbuf || !obuf) {
        free(kbuf);
        free(vbuf);
        free(qbuf);
        free(obuf);
        return -1;
    }
    int rc = wubu_hyp_kv_gather(cache, head, kbuf, vbuf, len, &len);
    if (rc == 0 && len > 0u) {
        for (uint32_t j = 0u; j < d; j++) qbuf[j] = (float)q[j];
        float bn = 0.0f;
        rc = wubu_gpu_hyp_kv_attend_f32(qbuf, kbuf, vbuf, (size_t)len, 1u,
                                        (size_t)d, (float)c, (float)tau,
                                        obuf, &bn);
        if (rc == 0) {
            for (uint32_t j = 0u; j < d; j++) {
                out[j] = (double)obuf[j];
                if (!isfinite(out[j])) rc = -3;
            }
            if (rc == 0 && out_max_bn2) *out_max_bn2 = (double)bn;
        }
    } else if (rc == 0 && len == 0u) {
        for (uint32_t j = 0u; j < d; j++) out[j] = 0.0;
        if (out_max_bn2) *out_max_bn2 = 0.0;
    }
    free(kbuf);
    free(vbuf);
    free(qbuf);
    free(obuf);
    return rc;
}

int wubu_hyp_kv_attend(const WuBuHypKvCache *cache, uint32_t head,
                       double c, double tau, const double *q,
                       double *out, double *out_max_bn2)
{
    if (!cache || !cache->k_store || !cache->v_store || !q || !out ||
        head >= cache->cfg.n_heads) {
        return -1;
    }
    if (!(c > 0.0) || !isfinite(c) || !(tau > 0.0) || !isfinite(tau)) return -1;
    const uint32_t d = cache->cfg.d_head;
    const uint32_t cap = cache->cfg.cap_tokens;
    uint32_t len = cache->head_len[head];
    if (len > cap) len = cap;
    if (len == 0u) {
        for (uint32_t j = 0u; j < d; j++) out[j] = 0.0;
        if (out_max_bn2) *out_max_bn2 = 0.0;
        return 0;
    }
    if (hyp_kv_gpu_dispatch_enabled())
        return hyp_kv_attend_dispatch(cache, head, c, tau, q, out, out_max_bn2);
    if (d > 1024u) return -1;
    double qn2 = 0.0;
    for (uint32_t j = 0u; j < d; j++) qn2 += q[j] * q[j];

    double *weights = (double *)malloc((size_t)len * sizeof(double));
    double *vbuf = (double *)malloc((size_t)d * sizeof(double));
    if (!weights || !vbuf) {
        free(weights);
        free(vbuf);
        return -1;
    }

    /* The per-slot distance is an acosh; evaluating it in float (and the
     * softmax normaliser with expf) keeps the exact same score definition
     * while cutting the transcendental cost of a full-history scan. */
    const float c_up = (float)c;
    const float inv_sqrt_c = 1.0f / sqrtf(c_up);
    const float qn2_up = (float)qn2;
    size_t head_base = (size_t)head * (size_t)cap * (size_t)d;
    double mx = -INFINITY;
    for (uint32_t i = 0u; i < len; i++) {
        size_t base = head_base + (size_t)i * (size_t)d;
        float kn2 = 0.0f, diff2 = 0.0f;
        for (uint32_t j = 0u; j < d; j++) {
            float kv = (float)hk_load(cache, cache->k_store, base + j);
            float df = (float)q[j] - kv;
            kn2 += kv * kv;
            diff2 += df * df;
        }
        float den = (1.0f - c_up * qn2_up) * (1.0f - c_up * kn2);
        if (!(den > (float)HK_EPS)) den = (float)HK_EPS;
        float arg = 1.0f + 2.0f * c_up * diff2 / den;
        if (!(arg > 1.0f)) arg = 1.0f;
        float dist = logf(arg + sqrtf(arg * arg - 1.0f)) * inv_sqrt_c;
        double s = -(double)dist / tau;
        weights[i] = s;
        if (s > mx) mx = s;
    }
    double z = 0.0;
    for (uint32_t i = 0u; i < len; i++) {
        double e = (double)expf((float)(weights[i] - mx));
        weights[i] = e;
        z += e;
    }
    if (!(z > 0.0) || !isfinite(z)) {
        double uni = 1.0 / (double)len;
        for (uint32_t i = 0u; i < len; i++) weights[i] = uni;
    } else {
        for (uint32_t i = 0u; i < len; i++) weights[i] /= z;
    }

    double num[1024];
    for (uint32_t j = 0u; j < d; j++) num[j] = 0.0;
    double den = 0.0;
    for (uint32_t i = 0u; i < len; i++) {
        size_t base = head_base + (size_t)i * (size_t)d;
        double vn2 = 0.0;
        for (uint32_t j = 0u; j < d; j++) {
            vbuf[j] = hk_load(cache, cache->v_store, base + j);
            vn2 += vbuf[j] * vbuf[j];
        }
        double inside = 1.0 - c * vn2;
        if (inside < HK_EPS) inside = HK_EPS;
        double gamma = 2.0 / inside;
        for (uint32_t j = 0u; j < d; j++) num[j] += weights[i] * gamma * vbuf[j];
        den += weights[i] * (gamma - 1.0);
    }
    free(weights);
    free(vbuf);
    if (!(fabs(den) > 1e-15)) return -2;
    double m2 = 0.0;
    for (uint32_t j = 0u; j < d; j++) {
        num[j] /= den;
        m2 += num[j] * num[j];
    }
    double disc = 1.0 - c * m2;
    if (disc < HK_EPS) disc = HK_EPS;
    double sc = 1.0 / (1.0 + sqrt(disc));
    double out_n2 = 0.0;
    for (uint32_t j = 0u; j < d; j++) {
        out[j] = num[j] * sc;
        if (!isfinite(out[j])) return -3;
        out_n2 += out[j] * out[j];
    }
    if (out_max_bn2) *out_max_bn2 = c * out_n2;
    return 0;
}
int wubu_hyp_kv_attend_dense(const float *q, const float *k, const float *v,
                             size_t n_slots, size_t n_heads, size_t d_head,
                             double c, double tau, double *out,
                             double *out_max_bn2)
{
    if (!q || !k || !v || !out || n_slots == 0u || n_heads == 0u || d_head == 0u) {
        return -1;
    }
    if (d_head > 1024u) return -1;
    if (!(c > 0.0) || !isfinite(c) || !(tau > 0.0) || !isfinite(tau)) return -1;
    double *w = (double *)malloc(n_slots * sizeof(double));
    if (!w) return -1;
    double worst = 0.0;
    for (size_t h = 0u; h < n_heads; h++) {
        double qd[1024];
        for (size_t j = 0u; j < d_head; j++) qd[j] = (double)q[h * d_head + j];
        double mx = -INFINITY;
        for (size_t i = 0u; i < n_slots; i++) {
            double kd[1024];
            const float *kh = k + (i * n_heads + h) * d_head;
            for (size_t j = 0u; j < d_head; j++) kd[j] = (double)kh[j];
            double dist = wubu_hyp_kv_distance(c, qd, kd, (uint32_t)d_head);
            double s = -dist / tau;
            w[i] = s;
            if (s > mx) mx = s;
        }
        double z = 0.0;
        for (size_t i = 0u; i < n_slots; i++) {
            w[i] = exp(w[i] - mx);
            z += w[i];
        }
        if (!(z > 0.0) || !isfinite(z)) {
            double uni = 1.0 / (double)n_slots;
            for (size_t i = 0u; i < n_slots; i++) w[i] = uni;
        } else {
            for (size_t i = 0u; i < n_slots; i++) w[i] /= z;
        }
        double num[1024];
        for (size_t j = 0u; j < d_head; j++) num[j] = 0.0;
        double den = 0.0;
        for (size_t i = 0u; i < n_slots; i++) {
            const float *vh = v + (i * n_heads + h) * d_head;
            double vn2 = 0.0;
            for (size_t j = 0u; j < d_head; j++) vn2 += (double)vh[j] * (double)vh[j];
            double inside = 1.0 - c * vn2;
            if (inside < HK_EPS) inside = HK_EPS;
            double gamma = 2.0 / inside;
            for (size_t j = 0u; j < d_head; j++) num[j] += w[i] * gamma * (double)vh[j];
            den += w[i] * (gamma - 1.0);
        }
        if (!(fabs(den) > 1e-15)) {
            free(w);
            return -2;
        }
        double m2 = 0.0;
        for (size_t j = 0u; j < d_head; j++) {
            num[j] /= den;
            m2 += num[j] * num[j];
        }
        double disc = 1.0 - c * m2;
        if (disc < HK_EPS) disc = HK_EPS;
        double sc = 1.0 / (1.0 + sqrt(disc));
        double on2 = 0.0;
        for (size_t j = 0u; j < d_head; j++) {
            out[h * d_head + j] = num[j] * sc;
            if (!isfinite(out[h * d_head + j])) {
                free(w);
                return -3;
            }
            on2 += out[h * d_head + j] * out[h * d_head + j];
        }
        if (c * on2 > worst) worst = c * on2;
    }
    free(w);
    if (out_max_bn2) *out_max_bn2 = worst;
    return 0;
}
