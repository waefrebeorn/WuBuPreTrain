/*
 * wubu_nemo_data.c -- NVIDIA-NeMo SLERM Lane 3: hyperbolic data curation,
 * pluggable DataDesigner + PGM synthetic generation, context-aware PII
 * anonymization, differentially private safe synthesis, and population-grounded
 * UserSim personas on the Poincare ball B_c^d.
 *
 * Pure C11.  Every curvature, radius, threshold, weight and privacy budget is
 * supplied by the caller through WuBuNemoConfig; no manifold constant or
 * hyperparameter is baked in here.
 */
#include "wubu_nemo_data.h"

#include <ctype.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>

/* ======================================================================== */
/* Small numeric, PRNG and string helpers                                   */
/* ======================================================================== */

#define NEMO_FNV_OFFSET 14695981039346656037ULL
#define NEMO_FNV_PRIME  1099511628211ULL
#define NEMO_TWO_PI     6.28318530717958647692

static int nemo_finite_vec(const double *v, size_t n)
{
    for (size_t i = 0; i < n; i++)
        if (!isfinite(v[i])) return 0;
    return 1;
}

static double nemo_norm2(const double *v, size_t n)
{
    double s = 0.0;
    for (size_t i = 0; i < n; i++) s += v[i] * v[i];
    return s;
}

static uint64_t nemo_rng_next(uint64_t *state)
{
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double nemo_rng_uniform(uint64_t *state)
{
    return (double)(nemo_rng_next(state) >> 11) * (1.0 / 9007199254740992.0);
}

static double nemo_rng_normal(uint64_t *state)
{
    double u1 = (double)(nemo_rng_next(state) >> 11) + 0.5;
    double u2 = (double)(nemo_rng_next(state) >> 11);
    u1 *= 1.0 / 9007199254740992.0;
    u2 *= 1.0 / 9007199254740992.0;
    return sqrt(-2.0 * log(u1)) * cos(NEMO_TWO_PI * u2);
}

static uint64_t nemo_fnv1a(const unsigned char *p, size_t n)
{
    uint64_t h = NEMO_FNV_OFFSET;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= NEMO_FNV_PRIME;
    }
    return h;
}

static int nemo_ci_prefix(const char *s, size_t len, size_t at, const char *prefix)
{
    size_t plen = strlen(prefix);
    if (at + plen > len) return 0;
    for (size_t i = 0; i < plen; i++) {
        unsigned char a = (unsigned char)tolower((unsigned char)s[at + i]);
        unsigned char b = (unsigned char)tolower((unsigned char)prefix[i]);
        if (a != b) return 0;
    }
    return 1;
}

/* ======================================================================== */
/* Configuration defaults and validation                                    */
/* ======================================================================== */

void wubu_nemo_config_init(WuBuNemoConfig *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->dim = 64u;
    cfg->curvature = 1.0;
    cfg->max_bn2 = 0.80;
    cfg->eps = 1e-9;
    cfg->embed_fill = 0.35;
    cfg->feature_ngram = 3u;
    cfg->dedup_threshold = 0.35;
    cfg->quality_min = 0.20;
    cfg->quality_len_chars = 100.0;
    cfg->quality_w_length = 0.20;
    cfg->quality_w_diversity = 0.40;
    cfg->quality_w_alpha = 0.15;
    cfg->quality_w_repeat = 0.25;
    cfg->phone_min_digits = 10u;
    cfg->token_min_len = 24u;
    cfg->key_min_len = 16u;
    cfg->max_clusters = 0u;
    cfg->min_diversity = 0.30;
    cfg->dp_epsilon = 1.0;
    cfg->dp_sensitivity = 0.50;
    cfg->usersim_region_radius = 0.50;
    cfg->usersim_min_separation = 0.25;
    cfg->seed = 42ULL;
}

int wubu_nemo_config_valid(const WuBuNemoConfig *cfg)
{
    if (!cfg) return 0;
    if (cfg->dim < 2u || cfg->dim > 4096u) return 0;
    if (!(cfg->curvature > 0.0) || !isfinite(cfg->curvature)) return 0;
    if (!(cfg->max_bn2 > 0.0) || !(cfg->max_bn2 < 1.0)) return 0;
    if (!(cfg->eps > 0.0) || !(cfg->eps < 1.0) || !isfinite(cfg->eps)) return 0;
    if (!(cfg->embed_fill > 0.0) || !(cfg->embed_fill <= 1.0)) return 0;
    if (cfg->feature_ngram < 1u || cfg->feature_ngram > 16u) return 0;
    if (!(cfg->dedup_threshold > 0.0) || !isfinite(cfg->dedup_threshold)) return 0;
    if (!(cfg->quality_min >= 0.0) || !(cfg->quality_min <= 1.0)) return 0;
    if (!(cfg->quality_len_chars > 0.0) || !isfinite(cfg->quality_len_chars)) return 0;
    if (!(cfg->quality_w_length >= 0.0) || !(cfg->quality_w_diversity >= 0.0) ||
        !(cfg->quality_w_alpha >= 0.0) || !(cfg->quality_w_repeat >= 0.0)) return 0;
    if (!(cfg->quality_w_length + cfg->quality_w_diversity + cfg->quality_w_alpha +
          cfg->quality_w_repeat > 0.0)) return 0;
    if (cfg->phone_min_digits < 1u) return 0;
    if (cfg->token_min_len < 4u) return 0;
    if (cfg->key_min_len < 4u) return 0;
    if (!(cfg->min_diversity >= 0.0) || !(cfg->min_diversity <= 1.0)) return 0;
    if (!(cfg->dp_epsilon > 0.0) || !isfinite(cfg->dp_epsilon)) return 0;
    if (!(cfg->dp_sensitivity > 0.0) || !isfinite(cfg->dp_sensitivity)) return 0;
    if (!(cfg->usersim_region_radius > 0.0) || !isfinite(cfg->usersim_region_radius)) return 0;
    if (!(cfg->usersim_min_separation >= 0.0) || !isfinite(cfg->usersim_min_separation)) return 0;
    return 1;
}

/* ======================================================================== */
/* Poincare ball B_c^d geometry                                             */
/* ======================================================================== */

double wubu_nemo_bn2(const double *x, uint32_t dim, double curvature)
{
    if (!x || dim == 0u) return 0.0;
    return curvature * nemo_norm2(x, dim);
}

int wubu_nemo_clamp(double *x, uint32_t dim, double curvature,
                    double max_bn2, double eps)
{
    if (!x || dim == 0u) return -1;
    if (!(curvature > 0.0) || !(max_bn2 > 0.0) || !(eps > 0.0) || !(eps < 1.0))
        return -1;
    if (!nemo_finite_vec(x, dim)) return -2;
    double bn2 = curvature * nemo_norm2(x, dim);
    if (bn2 <= max_bn2 * (1.0 - eps)) return 0;
    double target = max_bn2 * (1.0 - eps);
    double scale = sqrt(target / bn2);
    for (uint32_t i = 0; i < dim; i++) x[i] *= scale;
    if (!nemo_finite_vec(x, dim)) return -2;
    return 0;
}

double wubu_nemo_poincare_dist(const double *a, const double *b, uint32_t dim,
                               double curvature, double eps)
{
    if (!a || !b || dim == 0u) return NAN;
    if (!(curvature > 0.0) || !(eps > 0.0) || !isfinite(curvature) || !isfinite(eps))
        return NAN;
    double diff2 = 0.0, na2 = 0.0, nb2 = 0.0;
    for (uint32_t i = 0; i < dim; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return NAN;
        double d = a[i] - b[i];
        diff2 += d * d;
        na2 += a[i] * a[i];
        nb2 += b[i] * b[i];
    }
    if (diff2 <= 0.0) return 0.0;
    double ca = curvature * na2;
    double cb = curvature * nb2;
    double ua = 1.0 - ca;
    double ub = 1.0 - cb;
    double floor_v = eps;
    if (ua < floor_v) ua = floor_v;
    if (ub < floor_v) ub = floor_v;
    double denom = ua * ub;
    double arg = 1.0 + 2.0 * curvature * diff2 / denom;
    if (arg < 1.0) arg = 1.0;
    return acosh(arg) / sqrt(curvature);
}

int wubu_nemo_exp0(const double *tangent, double *out, uint32_t dim,
                   double curvature)
{
    if (!tangent || !out || dim == 0u) return -1;
    if (!(curvature > 0.0) || !isfinite(curvature)) return -1;
    if (!nemo_finite_vec(tangent, dim)) return -2;
    double nrm = sqrt(nemo_norm2(tangent, dim));
    double sc = sqrt(curvature);
    double r = sc * nrm;
    if (r <= 0.0) {
        memset(out, 0, (size_t)dim * sizeof(double));
        return 0;
    }
    double factor = tanh(r) / r;
    for (uint32_t i = 0; i < dim; i++) out[i] = tangent[i] * factor;
    if (!nemo_finite_vec(out, dim)) return -2;
    return 0;
}

int wubu_nemo_log0(const double *x, double *out, uint32_t dim, double curvature)
{
    if (!x || !out || dim == 0u) return -1;
    if (!(curvature > 0.0) || !isfinite(curvature)) return -1;
    if (!nemo_finite_vec(x, dim)) return -2;
    double sc = sqrt(curvature);
    double s = sc * sqrt(nemo_norm2(x, dim));
    if (s <= 0.0) {
        memset(out, 0, (size_t)dim * sizeof(double));
        return 0;
    }
    if (s >= 1.0) return -3;
    double factor = atanh(s) / s;
    for (uint32_t i = 0; i < dim; i++) out[i] = x[i] * factor;
    if (!nemo_finite_vec(out, dim)) return -2;
    return 0;
}

/* ======================================================================== */
/* Text embedding and quality                                               */
/* ======================================================================== */

static void nemo_feature_add(double *vec, uint32_t dim, uint64_t h, double w)
{
    uint32_t idx = (uint32_t)(h % (uint64_t)dim);
    double sign = (h & (1ULL << 63)) ? -1.0 : 1.0;
    vec[idx] += sign * w;
}

int wubu_nemo_embed_text(const char *text, size_t len,
                         const WuBuNemoConfig *cfg, double *out)
{
    if (!text || !out || !cfg) return -1;
    if (wubu_nemo_config_valid(cfg) != 1) return -1;
    memset(out, 0, (size_t)cfg->dim * sizeof(double));

    size_t ngram = (size_t)cfg->feature_ngram;
    size_t norm_len = 0u;
    char *norm = (char *)malloc(len + 1u);
    if (!norm) return -2;

    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)text[i];
        if (isalnum(c)) {
            norm[norm_len++] = (char)tolower(c);
        } else if (norm_len > 0u && norm[norm_len - 1u] != ' ') {
            norm[norm_len++] = ' ';
        }
    }
    while (norm_len > 0u && norm[norm_len - 1u] == ' ') norm_len--;

    /* Whole-token hashing: robust to punctuation, case and whitespace edits. */
    size_t i = 0u;
    while (i < norm_len) {
        while (i < norm_len && norm[i] == ' ') i++;
        size_t j = i;
        while (j < norm_len && norm[j] != ' ') j++;
        if (j > i) {
            uint64_t h = nemo_fnv1a((const unsigned char *)norm + i, j - i);
            nemo_feature_add(out, cfg->dim, h, 1.0);
        }
        i = j;
    }
    /* Character n-grams: captures sub-word similarity for near duplicates. */
    if (norm_len >= ngram) {
        for (size_t p = 0; p + ngram <= norm_len; p++) {
            uint64_t h = nemo_fnv1a((const unsigned char *)norm + p, ngram);
            nemo_feature_add(out, cfg->dim, h, 0.5);
        }
    }
    free(norm);

    double nrm = sqrt(nemo_norm2(out, (size_t)cfg->dim));
    if (nrm <= 1e-12) {
        out[0] = 1.0;
        nrm = 1.0;
    }
    /* Place the embedding on a fixed-radius shell inside the interior bound. */
    double radius = sqrt(cfg->max_bn2 * cfg->embed_fill * cfg->embed_fill /
                         cfg->curvature);
    double scale = radius / nrm;
    for (uint32_t k = 0; k < cfg->dim; k++) out[k] *= scale;
    if (wubu_nemo_clamp(out, cfg->dim, cfg->curvature, cfg->max_bn2, cfg->eps) != 0)
        return -2;
    return 0;
}

double wubu_nemo_quality_score(const char *text, size_t len,
                               const WuBuNemoConfig *cfg)
{
    if (!text || !cfg || len == 0u) return 0.0;
    size_t non_space = 0u, alnum = 0u, tokens = 0u, distinct = 0u;
    uint64_t seen[256];
    memset(seen, 0, sizeof(seen));

    size_t i = 0u;
    while (i < len) {
        unsigned char c = (unsigned char)text[i];
        if (isspace(c)) { i++; continue; }
        non_space++;
        if (isalnum(c)) {
            alnum++;
            size_t j = i + 1u;
            while (j < len && isalnum((unsigned char)text[j])) j++;
            uint64_t h = nemo_fnv1a((const unsigned char *)text + i, j - i);
            if (h == 0ULL) h = 1ULL;
            size_t slot = (size_t)(h & 255ULL);
            for (size_t probe = 0u; probe < 256u; probe++) {
                size_t pos = (slot + probe) & 255u;
                if (seen[pos] == 0ULL) { seen[pos] = h; distinct++; break; }
                if (seen[pos] == h) break;
            }
            tokens++;
            i = j;
            continue;
        }
        i++;
    }

    double length_comp = (double)len / cfg->quality_len_chars;
    if (length_comp > 1.0) length_comp = 1.0;
    double diversity = tokens ? (double)distinct / (double)tokens : 0.0;
    double alpha = non_space ? (double)alnum / (double)non_space : 0.0;
    double repeat_penalty = 1.0 - diversity;

    double score = length_comp * (cfg->quality_w_length +
                                  cfg->quality_w_diversity * diversity +
                                  cfg->quality_w_alpha * alpha) -
                   cfg->quality_w_repeat * repeat_penalty;
    if (score < 0.0) score = 0.0;
    if (score > 1.0) score = 1.0;
    return score;
}

/* ======================================================================== */
/* Streaming hyperbolic curator                                             */
/* ======================================================================== */

struct WuBuNemoCurator {
    WuBuNemoConfig cfg;
    double        *centroids;   /* [cap_clusters * dim] */
    uint64_t      *counts;      /* [cap_clusters]       */
    size_t         n_clusters;
    size_t         cap_clusters;
    size_t         seen;
    size_t         accepted;
    size_t         duplicates;
    size_t         low_quality;
    double         pair_sum;
    double         pair_count;
};

int wubu_nemo_curator_init(WuBuNemoCurator **out, const WuBuNemoConfig *cfg)
{
    if (!out || !cfg) return -1;
    if (wubu_nemo_config_valid(cfg) != 1) return -1;
    WuBuNemoCurator *cur = (WuBuNemoCurator *)calloc(1u, sizeof(*cur));
    if (!cur) return -2;
    cur->cfg = *cfg;
    cur->cap_clusters = 16u;
    if (cfg->max_clusters > 0u && cfg->max_clusters < cur->cap_clusters)
        cur->cap_clusters = cfg->max_clusters;
    cur->centroids = (double *)calloc(cur->cap_clusters * cfg->dim, sizeof(double));
    cur->counts = (uint64_t *)calloc(cur->cap_clusters, sizeof(uint64_t));
    if (!cur->centroids || !cur->counts) {
        free(cur->centroids);
        free(cur->counts);
        free(cur);
        return -2;
    }
    *out = cur;
    return 0;
}

static int nemo_curator_grow(WuBuNemoCurator *cur)
{
    size_t ncap = cur->cap_clusters * 2u;
    if (cur->cfg.max_clusters > 0u && ncap > cur->cfg.max_clusters)
        ncap = cur->cfg.max_clusters;
    if (ncap <= cur->cap_clusters) return -3;
    if (ncap > SIZE_MAX / (cur->cfg.dim * sizeof(double))) return -3;
    double *nc = (double *)realloc(cur->centroids, ncap * cur->cfg.dim * sizeof(double));
    if (!nc) return -2;
    cur->centroids = nc;
    uint64_t *nw = (uint64_t *)realloc(cur->counts, ncap * sizeof(uint64_t));
    if (!nw) return -2;
    cur->counts = nw;
    memset(cur->centroids + cur->cap_clusters * cur->cfg.dim, 0,
           (ncap - cur->cap_clusters) * cur->cfg.dim * sizeof(double));
    memset(cur->counts + cur->cap_clusters, 0,
           (ncap - cur->cap_clusters) * sizeof(uint64_t));
    cur->cap_clusters = ncap;
    return 0;
}

int wubu_nemo_curator_push(WuBuNemoCurator *cur, const char *text, size_t len,
                           WuBuNemoDecision *decision)
{
    if (!cur || !decision) return -1;
    if (!text && len > 0u) return -1;
    if (!text) { text = ""; len = 0u; }

    memset(decision, 0, sizeof(*decision));
    cur->seen++;
    double quality = wubu_nemo_quality_score(text, len, &cur->cfg);
    decision->quality = quality;
    if (quality < cur->cfg.quality_min) {
        decision->kind = WUBU_NEMO_DECISION_LOW_QUALITY;
        decision->accepted = false;
        cur->low_quality++;
        return 0;
    }

    double *emb = (double *)malloc((size_t)cur->cfg.dim * sizeof(double));
    if (!emb) return -2;
    int erc = wubu_nemo_embed_text(text, len, &cur->cfg, emb);
    if (erc != 0) { free(emb); return -3; }

    double best = INFINITY;
    size_t best_idx = 0u;
    for (size_t c = 0u; c < cur->n_clusters; c++) {
        double d = wubu_nemo_poincare_dist(emb, cur->centroids + c * cur->cfg.dim,
                                           cur->cfg.dim, cur->cfg.curvature,
                                           cur->cfg.eps);
        if (!isfinite(d)) { free(emb); return -4; }
        if (d < best) { best = d; best_idx = c; }
    }
    decision->distance = isfinite(best) ? best : 0.0;

    if (cur->n_clusters > 0u && best < cur->cfg.dedup_threshold) {
        decision->kind = WUBU_NEMO_DECISION_DUPLICATE;
        decision->accepted = false;
        decision->cluster_id = best_idx;
        cur->duplicates++;
        /* Update the running centroid of the matched cluster. */
        uint64_t cnt = cur->counts[best_idx] + 1u;
        double *cen = cur->centroids + best_idx * cur->cfg.dim;
        for (uint32_t k = 0; k < cur->cfg.dim; k++)
            cen[k] = (cen[k] * (double)cur->counts[best_idx] + emb[k]) / (double)cnt;
        cur->counts[best_idx] = cnt;
        if (wubu_nemo_clamp(cen, cur->cfg.dim, cur->cfg.curvature,
                            cur->cfg.max_bn2, cur->cfg.eps) != 0) {
            free(emb);
            return -4;
        }
        free(emb);
        return 0;
    }

    if (cur->cfg.max_clusters > 0u && cur->n_clusters >= cur->cfg.max_clusters) {
        decision->kind = WUBU_NEMO_DECISION_DUPLICATE;
        decision->accepted = false;
        decision->cluster_id = best_idx;
        cur->duplicates++;
        free(emb);
        return 0;
    }

    if (cur->n_clusters >= cur->cap_clusters) {
        int grc = nemo_curator_grow(cur);
        if (grc != 0) { free(emb); return grc; }
    }

    /* New cluster: accumulate pairwise distances to existing centroids. */
    for (size_t c = 0u; c < cur->n_clusters; c++) {
        double d = wubu_nemo_poincare_dist(emb, cur->centroids + c * cur->cfg.dim,
                                           cur->cfg.dim, cur->cfg.curvature,
                                           cur->cfg.eps);
        if (isfinite(d)) { cur->pair_sum += d; cur->pair_count += 1.0; }
    }

    memcpy(cur->centroids + cur->n_clusters * cur->cfg.dim, emb,
           (size_t)cur->cfg.dim * sizeof(double));
    cur->counts[cur->n_clusters] = 1u;
    decision->kind = WUBU_NEMO_DECISION_ACCEPT;
    decision->accepted = true;
    decision->cluster_id = cur->n_clusters;
    cur->n_clusters++;
    cur->accepted++;
    free(emb);
    return 0;
}

int wubu_nemo_curator_finish(WuBuNemoCurator *cur, WuBuNemoCurationStats *stats)
{
    if (!cur || !stats) return -1;
    memset(stats, 0, sizeof(*stats));
    stats->seen = cur->seen;
    stats->accepted = cur->accepted;
    stats->duplicates = cur->duplicates;
    stats->low_quality = cur->low_quality;
    stats->clusters = cur->n_clusters;
    stats->duplicate_rate = cur->seen ? (double)cur->duplicates / (double)cur->seen : 0.0;
    stats->mean_pairwise_distance = cur->pair_count > 0.0
        ? cur->pair_sum / cur->pair_count : 0.0;
    return 0;
}

void wubu_nemo_curator_free(WuBuNemoCurator *cur)
{
    if (!cur) return;
    free(cur->centroids);
    free(cur->counts);
    free(cur);
}

/* ======================================================================== */
/* Context-aware PII anonymizer                                             */
/* ======================================================================== */

enum {
    NEMO_PII_NONE = 0,
    NEMO_PII_EMAIL,
    NEMO_PII_PHONE,
    NEMO_PII_KEY,
    NEMO_PII_TOKEN,
    NEMO_PII_SSN
};

static int nemo_pii_is_email_local(unsigned char c)
{
    return isalnum(c) || c == '+' || c == '-' || c == '_' || c == '.' || c == '%';
}

static int nemo_pii_is_email_domain(unsigned char c)
{
    return isalnum(c) || c == '-' || c == '.';
}

static int nemo_pii_is_key_char(unsigned char c)
{
    return isalnum(c) || c == '_' || c == '-' || c == '.' || c == '+' ||
           c == '/' || c == '=';
}

static double nemo_pii_entropy(const char *s, size_t len)
{
    size_t freq[256];
    memset(freq, 0, sizeof(freq));
    for (size_t i = 0; i < len; i++) freq[(unsigned char)s[i]]++;
    double h = 0.0;
    for (size_t i = 0; i < 256; i++) {
        if (!freq[i]) continue;
        double p = (double)freq[i] / (double)len;
        h -= p * log2(p);
    }
    return h;
}

static int nemo_pii_all_hex(const char *s, size_t len)
{
    for (size_t i = 0; i < len; i++)
        if (!isxdigit((unsigned char)s[i])) return 0;
    return 1;
}

static int nemo_pii_phone_context(const char *text, size_t start)
{
    static const char *const words[] = {
        "phone", "tel", "call", "mobile", "cell", "sms", "fax", "whatsapp"
    };
    size_t begin = start > 24u ? start - 24u : 0u;
    for (size_t w = 0; w < sizeof(words) / sizeof(words[0]); w++) {
        size_t wlen = strlen(words[w]);
        for (size_t p = begin; p + wlen <= start; p++)
            if (nemo_ci_prefix(text, start, p, words[w])) return 1;
    }
    return 0;
}

static int nemo_pii_mark(uint8_t *mask, size_t len, size_t start, size_t end,
                         uint8_t label, WuBuNemoPiiStats *stats)
{
    if (start >= end || end > len) return 0;
    for (size_t p = start; p < end; p++)
        if (mask[p] != NEMO_PII_NONE) return 0;
    for (size_t p = start; p < end; p++) mask[p] = label;
    if (stats) {
        switch (label) {
            case NEMO_PII_EMAIL: stats->emails++; break;
            case NEMO_PII_PHONE: stats->phones++; break;
            case NEMO_PII_KEY:   stats->keys++;   break;
            case NEMO_PII_TOKEN: stats->tokens++; break;
            case NEMO_PII_SSN:   stats->ssns++;   break;
            default: break;
        }
    }
    return 1;
}

static void nemo_pii_detect(const char *text, size_t len,
                            const WuBuNemoConfig *cfg, uint8_t *mask,
                            WuBuNemoPiiStats *stats)
{
    /* 1. Emails */
    for (size_t i = 0; i < len; i++) {
        if (text[i] != '@' || mask[i] != NEMO_PII_NONE) continue;
        size_t l = i;
        while (l > 0u && nemo_pii_is_email_local((unsigned char)text[l - 1u])) l--;
        size_t r = i + 1u;
        while (r < len && nemo_pii_is_email_domain((unsigned char)text[r])) r++;
        while (r > i + 1u && text[r - 1u] == '.') r--;
        if (l == i || r <= i + 1u) continue;
        size_t dot = 0u, last_dot = 0u;
        for (size_t p = i + 1u; p < r; p++)
            if (text[p] == '.') { dot++; last_dot = p; }
        if (dot == 0u || r - last_dot < 3u) continue;
        if (l > 0u && nemo_pii_is_email_local((unsigned char)text[l - 1u])) continue;
        if (r < len) {
            unsigned char after = (unsigned char)text[r];
            if (isalnum(after) || after == '-' || after == '@') continue;
            if (after == '.' && r + 1u < len &&
                isalnum((unsigned char)text[r + 1u])) continue;
        }
        nemo_pii_mark(mask, len, l, r, NEMO_PII_EMAIL, stats);
    }

    /* 2. Prefixed API keys */
    static const char *const key_prefixes[] = {
        "sk-", "pk-", "AKIA", "ASIA", "ghp_", "gho_", "ghs_", "ghu_",
        "xoxb-", "xoxp-", "AIza", "ya29.", "glpat-", "hf_"
    };
    for (size_t i = 0; i < len; i++) {
        if (mask[i] != NEMO_PII_NONE) continue;
        if (i > 0u && (isalnum((unsigned char)text[i - 1u]) || text[i - 1u] == '_'))
            continue;
        for (size_t k = 0; k < sizeof(key_prefixes) / sizeof(key_prefixes[0]); k++) {
            if (!nemo_ci_prefix(text, len, i, key_prefixes[k])) continue;
            size_t j = i + strlen(key_prefixes[k]);
            while (j < len && nemo_pii_is_key_char((unsigned char)text[j])) j++;
            if (j - i >= (size_t)cfg->key_min_len &&
                nemo_pii_mark(mask, len, i, j, NEMO_PII_KEY, stats))
                break;
        }
    }

    /* 3. Contextual key/secret assignments (api_key=..., password: ...) */
    static const char *const key_names[] = {
        "api_key", "apikey", "api-key", "access_key", "secret", "password",
        "passwd", "bearer"
    };
    for (size_t i = 0; i < len; i++) {
        if (mask[i] != NEMO_PII_NONE) continue;
        for (size_t k = 0; k < sizeof(key_names) / sizeof(key_names[0]); k++) {
            if (!nemo_ci_prefix(text, len, i, key_names[k])) continue;
            size_t p = i + strlen(key_names[k]);
            while (p < len && (text[p] == ' ' || text[p] == '\t')) p++;
            if (p >= len || (text[p] != ':' && text[p] != '=')) continue;
            p++;
            while (p < len && (text[p] == ' ' || text[p] == '\t' ||
                               text[p] == '"' || text[p] == '\'')) p++;
            size_t j = p;
            while (j < len && nemo_pii_is_key_char((unsigned char)text[j])) j++;
            if (j - p >= (size_t)cfg->key_min_len)
                nemo_pii_mark(mask, len, p, j, NEMO_PII_KEY, stats);
        }
    }

    /* 4. Social security numbers (ddd-dd-dddd) */
    for (size_t i = 0; i + 11u <= len; i++) {
        if (mask[i] != NEMO_PII_NONE) continue;
        if (i > 0u && isdigit((unsigned char)text[i - 1u])) continue;
        if (!(isdigit((unsigned char)text[i]) && isdigit((unsigned char)text[i + 1u]) &&
              isdigit((unsigned char)text[i + 2u]) && text[i + 3u] == '-' &&
              isdigit((unsigned char)text[i + 4u]) && isdigit((unsigned char)text[i + 5u]) &&
              text[i + 6u] == '-' && isdigit((unsigned char)text[i + 7u]) &&
              isdigit((unsigned char)text[i + 8u]) && isdigit((unsigned char)text[i + 9u]) &&
              isdigit((unsigned char)text[i + 10u]))) continue;
        if (i + 11u < len && isdigit((unsigned char)text[i + 11u])) continue;
        nemo_pii_mark(mask, len, i, i + 11u, NEMO_PII_SSN, stats);
    }

    /* 5. High-entropy tokens */
    for (size_t i = 0; i < len; i++) {
        if (mask[i] != NEMO_PII_NONE || !nemo_pii_is_key_char((unsigned char)text[i]))
            continue;
        if (i > 0u && nemo_pii_is_key_char((unsigned char)text[i - 1u])) continue;
        size_t j = i;
        while (j < len && nemo_pii_is_key_char((unsigned char)text[j])) j++;
        size_t tlen = j - i;
        if (tlen >= (size_t)cfg->token_min_len && tlen >= 8u) {
            int upper = 0, lower = 0, digit = 0, sym = 0;
            for (size_t p = i; p < j; p++) {
                unsigned char c = (unsigned char)text[p];
                if (isdigit(c)) digit = 1;
                else if (isupper(c)) upper = 1;
                else if (islower(c)) lower = 1;
                else sym = 1;
            }
            int classes = upper + lower + digit + sym;
            double ent = nemo_pii_entropy(text + i, tlen);
            int hexish = nemo_pii_all_hex(text + i, tlen) && tlen >= 32u;
            int looks_secret = (digit && classes >= 3 && ent >= 3.0) || hexish;
            if (looks_secret)
                nemo_pii_mark(mask, len, i, j, NEMO_PII_TOKEN, stats);
        }
        i = j;
    }

    /* 6. Phone numbers */
    for (size_t i = 0; i < len; i++) {
        if (mask[i] != NEMO_PII_NONE) continue;
        unsigned char c0 = (unsigned char)text[i];
        if (!isdigit(c0) && c0 != '+') continue;
        if (i > 0u && (isalnum((unsigned char)text[i - 1u]) || text[i - 1u] == '_'))
            continue;
        size_t j = i;
        size_t digits = 0u;
        int has_sep = 0;
        while (j < len) {
            unsigned char c = (unsigned char)text[j];
            if (isdigit(c)) { digits++; j++; continue; }
            if (c == '-' || c == '.' || c == '(' || c == ')') { has_sep = 1; j++; continue; }
            if (c == ' ') {
                if (j + 1u < len && isdigit((unsigned char)text[j + 1u])) {
                    has_sep = 1; j++; continue;
                }
            }
            break;
        }
        while (j > i && !isdigit((unsigned char)text[j - 1u])) j--;
        if (j - i > 32u) continue;
        if (digits < (size_t)cfg->phone_min_digits) continue;
        if (!has_sep && c0 != '+' && !nemo_pii_phone_context(text, i)) continue;
        nemo_pii_mark(mask, len, i, j, NEMO_PII_PHONE, stats);
    }
}

static size_t nemo_pii_total(const WuBuNemoPiiStats *s)
{
    return s->emails + s->phones + s->keys + s->tokens + s->ssns;
}

void wubu_nemo_pii_scan(const char *text, size_t len,
                        const WuBuNemoConfig *cfg, WuBuNemoPiiStats *stats)
{
    if (!stats) return;
    memset(stats, 0, sizeof(*stats));
    if (!text || len == 0u || !cfg) return;
    uint8_t *mask = (uint8_t *)calloc(len, 1u);
    if (!mask) return;
    nemo_pii_detect(text, len, cfg, mask, stats);
    stats->leaks = nemo_pii_total(stats);
    free(mask);
}

static const char *nemo_pii_tag(uint8_t label)
{
    switch (label) {
        case NEMO_PII_EMAIL: return "[EMAIL]";
        case NEMO_PII_PHONE: return "[PHONE]";
        case NEMO_PII_KEY:   return "[KEY]";
        case NEMO_PII_TOKEN: return "[TOKEN]";
        case NEMO_PII_SSN:   return "[SSN]";
        default:             return "";
    }
}

int wubu_nemo_anonymize(const char *in, size_t in_len,
                        char *out, size_t out_cap,
                        const WuBuNemoConfig *cfg, WuBuNemoPiiStats *stats)
{
    if (!in || !out || out_cap == 0u || !cfg) return -1;
    if (wubu_nemo_config_valid(cfg) != 1) return -1;
    if (stats) memset(stats, 0, sizeof(*stats));

    uint8_t *mask = (uint8_t *)calloc(in_len ? in_len : 1u, 1u);
    if (!mask) return -2;
    WuBuNemoPiiStats in_stats;
    memset(&in_stats, 0, sizeof(in_stats));
    nemo_pii_detect(in, in_len, cfg, mask, &in_stats);

    size_t o = 0u;
    for (size_t i = 0; i < in_len; ) {
        uint8_t lab = mask[i];
        if (lab == NEMO_PII_NONE) {
            if (o + 1u >= out_cap) { free(mask); out[0] = '\0'; return -3; }
            out[o++] = in[i++];
            continue;
        }
        size_t j = i + 1u;
        while (j < in_len && mask[j] == lab) j++;
        const char *tag = nemo_pii_tag(lab);
        size_t tlen = strlen(tag);
        if (o + tlen >= out_cap) { free(mask); out[0] = '\0'; return -3; }
        memcpy(out + o, tag, tlen);
        o += tlen;
        i = j;
    }
    out[o] = '\0';
    free(mask);

    /* Verify the redacted output is clean; any residual PII is reported. */
    WuBuNemoPiiStats out_stats;
    memset(&out_stats, 0, sizeof(out_stats));
    wubu_nemo_pii_scan(out, o, cfg, &out_stats);
    if (stats) {
        *stats = in_stats;
        stats->leaks = out_stats.leaks;
    }
    return 0;
}

/* ======================================================================== */
/* DataDesigner + hyperbolic PGM synthetic generator                        */
/* ======================================================================== */

int wubu_nemo_designer_init(WuBuNemoDesigner *d,
                            const WuBuNemoConfig *cfg,
                            uint32_t pgm_depth, uint32_t pgm_branching)
{
    if (!d || !cfg) return -1;
    if (wubu_nemo_config_valid(cfg) != 1) return -1;
    if (pgm_branching < 1u) return -1;
    memset(d, 0, sizeof(*d));
    d->cfg = *cfg;
    d->pgm_depth = pgm_depth;
    d->pgm_branching = pgm_branching;

    uint64_t total = 1ULL, level = 1ULL;
    for (uint32_t dep = 0; dep < pgm_depth; dep++) {
        if (level > UINT64_MAX / pgm_branching) return -2;
        level *= pgm_branching;
        if (total > UINT64_MAX - level) return -2;
        total += level;
        if (total > (uint64_t)(SIZE_MAX / (cfg->dim * sizeof(double) + 64u)))
            return -2;
    }
    if (total == 0ULL || total > (uint64_t)SIZE_MAX) return -2;
    d->pgm_nodes = (size_t)total;

    size_t n = d->pgm_nodes;
    if (n > SIZE_MAX / ((size_t)cfg->dim * sizeof(double))) return -2;
    d->pgm_anchor = (double *)calloc(n * (size_t)cfg->dim, sizeof(double));
    d->pgm_weight = (double *)calloc(n, sizeof(double));
    d->pgm_depth_of = (uint32_t *)calloc(n, sizeof(uint32_t));
    d->pgm_visits = (uint64_t *)calloc(n, sizeof(uint64_t));
    if (!d->pgm_anchor || !d->pgm_weight || !d->pgm_depth_of || !d->pgm_visits) {
        wubu_nemo_designer_free(d);
        return -2;
    }

    uint64_t rng = cfg->seed ^ 0xd1b54a32d192ed03ULL;
    double wsum = 0.0;
    size_t level_start = 0u, level_count = 1u;
    uint32_t dep = 0u;
    for (size_t idx = 0u; idx < n; idx++) {
        if (idx >= level_start + level_count && dep < pgm_depth) {
            level_start += level_count;
            level_count *= pgm_branching;
            dep++;
        }
        d->pgm_depth_of[idx] = dep;
        double w = 1.0 / (1.0 + (double)dep);
        d->pgm_weight[idx] = w;
        wsum += w;

        double *tan = (double *)malloc((size_t)cfg->dim * sizeof(double));
        if (!tan) { wubu_nemo_designer_free(d); return -2; }
        double tn2 = 0.0;
        for (uint32_t k = 0; k < cfg->dim; k++) {
            tan[k] = nemo_rng_normal(&rng);
            tn2 += tan[k] * tan[k];
        }
        double tn = sqrt(tn2);
        if (tn <= 1e-12) { tan[0] = 1.0; tn = 1.0; }
        double radius = cfg->embed_fill * sqrt(cfg->max_bn2 / cfg->curvature) /
                        (1.0 + (double)dep);
        for (uint32_t k = 0; k < cfg->dim; k++) tan[k] *= radius / tn;
        double *anchor = d->pgm_anchor + idx * (size_t)cfg->dim;
        if (wubu_nemo_exp0(tan, anchor, cfg->dim, cfg->curvature) != 0 ||
            wubu_nemo_clamp(anchor, cfg->dim, cfg->curvature,
                            cfg->max_bn2, cfg->eps) != 0) {
            free(tan);
            wubu_nemo_designer_free(d);
            return -3;
        }
        free(tan);
    }
    if (wsum > 0.0)
        for (size_t idx = 0u; idx < n; idx++) d->pgm_weight[idx] /= wsum;

    d->rng_state = cfg->seed ? cfg->seed : 1ULL;
    return 0;
}

int wubu_nemo_designer_add_plugin(WuBuNemoDesigner *d,
                                  const WuBuNemoDesignerPlugin *plugin)
{
    if (!d || !plugin || !plugin->generate) return -1;
    if (d->n_plugins >= SIZE_MAX / sizeof(WuBuNemoDesignerPlugin)) return -2;
    WuBuNemoDesignerPlugin *np = (WuBuNemoDesignerPlugin *)realloc(
        d->plugins, (d->n_plugins + 1u) * sizeof(WuBuNemoDesignerPlugin));
    if (!np) return -2;
    d->plugins = np;
    d->plugins[d->n_plugins] = *plugin;
    d->n_plugins++;
    return 0;
}

void wubu_nemo_designer_free(WuBuNemoDesigner *d)
{
    if (!d) return;
    free(d->pgm_anchor);
    free(d->pgm_weight);
    free(d->pgm_depth_of);
    free(d->pgm_visits);
    free(d->plugins);
    memset(d, 0, sizeof(*d));
}

int wubu_nemo_pgm_sample(WuBuNemoDesigner *d, char *out, size_t cap,
                         size_t *node_index)
{
    if (!d || d->pgm_nodes == 0u) return -1;
    double r = nemo_rng_uniform(&d->rng_state);
    double acc = 0.0;
    size_t pick = d->pgm_nodes - 1u;
    for (size_t i = 0u; i < d->pgm_nodes; i++) {
        acc += d->pgm_weight[i];
        if (r <= acc) { pick = i; break; }
    }
    d->pgm_visits[pick]++;
    if (node_index) *node_index = pick;
    if (out && cap > 0u) {
        int wrote = snprintf(out, cap, "pgm node=%zu depth=%u weight=%.6f",
                             pick, d->pgm_depth_of[pick], d->pgm_weight[pick]);
        if (wrote < 0 || (size_t)wrote >= cap) return -2;
    }
    return 0;
}

int wubu_nemo_designer_step(WuBuNemoDesigner *d, char *out, size_t cap,
                            size_t *plugin_index)
{
    if (!d || !out || cap == 0u || d->n_plugins == 0u) return -1;
    size_t attempts = d->n_plugins * 2u + 2u;
    for (size_t a = 0u; a < attempts; a++) {
        size_t pi = (size_t)((d->rows_generated + a) % d->n_plugins);
        size_t node = 0u;
        if (wubu_nemo_pgm_sample(d, NULL, 0u, &node) != 0) return -2;
        WuBuNemoDesignerPlugin *pl = &d->plugins[pi];
        out[0] = '\0';
        int grc = pl->generate(pl->ctx, &d->cfg, d->rows_generated, out, cap);
        if (grc != 0 || out[0] == '\0') { d->rows_rejected++; continue; }
        size_t len = strlen(out);
        if (pl->validate && !pl->validate(pl->ctx, &d->cfg, out, len)) {
            d->rows_rejected++;
            continue;
        }
        d->rows_generated++;
        if (plugin_index) *plugin_index = pi;
        return 0;
    }
    return -3;
}

int wubu_nemo_sdg_diversity(const char *const *rows, const size_t *lens,
                            size_t n_rows, const WuBuNemoConfig *cfg,
                            WuBuNemoDiversity *out)
{
    if (!rows || !lens || !out || n_rows == 0u || !cfg) return -1;
    if (wubu_nemo_config_valid(cfg) != 1) return -1;
    size_t dim = (size_t)cfg->dim;
    double *emb = (double *)calloc(n_rows * dim, sizeof(double));
    double *cent = (double *)calloc(n_rows * dim, sizeof(double));
    if (!emb || !cent) { free(emb); free(cent); return -2; }

    size_t distinct = 0u;
    double pair_sum = 0.0;
    size_t pair_cnt = 0u;
    for (size_t r = 0u; r < n_rows; r++) {
        if (!rows[r]) { free(emb); free(cent); return -1; }
        double *e = emb + r * dim;
        if (wubu_nemo_embed_text(rows[r], lens[r], cfg, e) != 0) {
            free(emb); free(cent); return -3;
        }
        int matched = 0;
        for (size_t c = 0u; c < distinct; c++) {
            double dd = wubu_nemo_poincare_dist(e, cent + c * dim,
                                                cfg->dim, cfg->curvature, cfg->eps);
            if (isfinite(dd) && dd < cfg->dedup_threshold) { matched = 1; break; }
        }
        if (!matched) {
            memcpy(cent + distinct * dim, e, dim * sizeof(double));
            distinct++;
        }
        for (size_t q = 0u; q < r; q++) {
            double dd = wubu_nemo_poincare_dist(e, emb + q * dim,
                                                cfg->dim, cfg->curvature, cfg->eps);
            if (isfinite(dd)) { pair_sum += dd; pair_cnt++; }
        }
    }
    out->rows = n_rows;
    out->distinct = distinct;
    out->diversity = (double)distinct / (double)n_rows;
    out->mean_distance = pair_cnt ? pair_sum / (double)pair_cnt : 0.0;
    free(emb);
    free(cent);
    return 0;
}

/* ======================================================================== */
/* Differentially private safe synthesizer                                  */
/* ======================================================================== */

int wubu_nemo_dp_synthesize(const double *seeds, size_t n_seeds,
                            const WuBuNemoConfig *cfg,
                            double *out, size_t n_out,
                            WuBuNemoDpStats *stats)
{
    if (!seeds || !out || !stats || n_seeds == 0u || n_out == 0u || !cfg)
        return -1;
    if (wubu_nemo_config_valid(cfg) != 1) return -1;
    memset(stats, 0, sizeof(*stats));

    size_t dim = (size_t)cfg->dim;
    double *seed = (double *)malloc(dim * sizeof(double));
    double *tan = (double *)malloc(dim * sizeof(double));
    double *noise = (double *)malloc(dim * sizeof(double));
    double *y = (double *)malloc(dim * sizeof(double));
    if (!seed || !tan || !noise || !y) {
        free(seed); free(tan); free(noise); free(y);
        return -2;
    }

    uint64_t rng = cfg->seed ? cfg->seed : 1ULL;
    double sigma = cfg->dp_sensitivity / cfg->dp_epsilon;
    double shift_sum = 0.0;

    for (size_t j = 0u; j < n_out; j++) {
        const double *src = seeds + (j % n_seeds) * dim;
        if (!nemo_finite_vec(src, dim)) {
            free(seed); free(tan); free(noise); free(y);
            return -3;
        }
        memcpy(seed, src, dim * sizeof(double));
        if (wubu_nemo_clamp(seed, cfg->dim, cfg->curvature, cfg->max_bn2, cfg->eps) != 0) {
            free(seed); free(tan); free(noise); free(y);
            return -3;
        }
        if (wubu_nemo_log0(seed, tan, cfg->dim, cfg->curvature) != 0) {
            free(seed); free(tan); free(noise); free(y);
            return -4;
        }

        double nn2 = 0.0;
        for (size_t k = 0u; k < dim; k++) {
            noise[k] = nemo_rng_normal(&rng) * sigma;
            nn2 += noise[k] * noise[k];
        }
        double nn = sqrt(nn2);
        if (nn > cfg->dp_sensitivity) {
            double scale = cfg->dp_sensitivity / nn;
            for (size_t k = 0u; k < dim; k++) noise[k] *= scale;
            stats->clipped++;
        }
        for (size_t k = 0u; k < dim; k++) y[k] = tan[k] + noise[k];
        double *dst = out + j * dim;
        if (wubu_nemo_exp0(y, dst, cfg->dim, cfg->curvature) != 0) {
            free(seed); free(tan); free(noise); free(y);
            return -5;
        }
        if (wubu_nemo_clamp(dst, cfg->dim, cfg->curvature, cfg->max_bn2, cfg->eps) != 0) {
            free(seed); free(tan); free(noise); free(y);
            return -5;
        }
        double shift = wubu_nemo_poincare_dist(seed, dst, cfg->dim,
                                               cfg->curvature, cfg->eps);
        if (!isfinite(shift)) {
            free(seed); free(tan); free(noise); free(y);
            return -5;
        }
        if (shift > stats->max_geodesic_shift) stats->max_geodesic_shift = shift;
        shift_sum += shift;
    }

    stats->generated = n_out;
    stats->epsilon_spent = cfg->dp_epsilon * (double)n_out;
    stats->sensitivity_bound = cfg->dp_sensitivity;
    stats->mean_geodesic_shift = shift_sum / (double)n_out;
    free(seed); free(tan); free(noise); free(y);
    return 0;
}

/* ======================================================================== */
/* Population-grounded UserSim personas                                     */
/* ======================================================================== */

int wubu_nemo_usersim_init(WuBuNemoUserSim *sim, const WuBuNemoConfig *cfg,
                           size_t n_personas, const double *weights)
{
    if (!sim || !cfg || n_personas == 0u) return -1;
    if (wubu_nemo_config_valid(cfg) != 1) return -1;
    memset(sim, 0, sizeof(*sim));
    sim->cfg = *cfg;
    sim->n_personas = n_personas;
    sim->rng_state = cfg->seed ? cfg->seed : 1ULL;
    sim->personas = (WuBuNemoUserPersona *)calloc(n_personas, sizeof(WuBuNemoUserPersona));
    if (!sim->personas) return -2;

    size_t dim = (size_t)cfg->dim;
    double wsum = 0.0;
    if (weights) {
        for (size_t i = 0u; i < n_personas; i++) {
            if (!isfinite(weights[i]) || weights[i] < 0.0) {
                wubu_nemo_usersim_free(sim);
                return -1;
            }
            wsum += weights[i];
        }
        if (!(wsum > 0.0)) { wubu_nemo_usersim_free(sim); return -1; }
    }

    uint64_t rng = sim->rng_state;
    double radius = cfg->usersim_region_radius;
    double *tan = (double *)malloc(dim * sizeof(double));
    if (!tan) { wubu_nemo_usersim_free(sim); return -2; }

    for (size_t i = 0u; i < n_personas; i++) {
        WuBuNemoUserPersona *p = &sim->personas[i];
        p->anchor = (double *)calloc(dim, sizeof(double));
        if (!p->anchor) { free(tan); wubu_nemo_usersim_free(sim); return -2; }
        int wrote = snprintf(p->label, sizeof(p->label), "persona-%zu", i);
        if (wrote < 0 || (size_t)wrote >= sizeof(p->label)) {
            free(tan); wubu_nemo_usersim_free(sim); return -2;
        }
        p->weight = weights ? weights[i] / wsum : 1.0 / (double)n_personas;

        memset(tan, 0, dim * sizeof(double));
        if (i < dim) {
            /* Orthogonal axes guarantee wide separation when the ball has room. */
            tan[i] = radius;
        } else {
            double tn2 = 0.0;
            for (size_t k = 0u; k < dim; k++) {
                tan[k] = nemo_rng_normal(&rng);
                tn2 += tan[k] * tan[k];
            }
            double tn = sqrt(tn2);
            if (tn <= 1e-12) { tan[0] = radius; tn = radius; }
            for (size_t k = 0u; k < dim; k++) tan[k] *= radius / tn;
        }
        if (wubu_nemo_exp0(tan, p->anchor, cfg->dim, cfg->curvature) != 0 ||
            wubu_nemo_clamp(p->anchor, cfg->dim, cfg->curvature,
                            cfg->max_bn2, cfg->eps) != 0) {
            free(tan);
            wubu_nemo_usersim_free(sim);
            return -3;
        }
    }
    free(tan);

    /* Enforce the configured minimum persona separation, fail loudly if unmet. */
    for (size_t i = 0u; i < n_personas; i++) {
        for (size_t j = i + 1u; j < n_personas; j++) {
            double d = wubu_nemo_poincare_dist(sim->personas[i].anchor,
                                               sim->personas[j].anchor,
                                               cfg->dim, cfg->curvature, cfg->eps);
            if (!isfinite(d) || d < cfg->usersim_min_separation) {
                wubu_nemo_usersim_free(sim);
                return -4;
            }
        }
    }
    return 0;
}

void wubu_nemo_usersim_free(WuBuNemoUserSim *sim)
{
    if (!sim) return;
    if (sim->personas) {
        for (size_t i = 0u; i < sim->n_personas; i++)
            free(sim->personas[i].anchor);
        free(sim->personas);
    }
    memset(sim, 0, sizeof(*sim));
}

int wubu_nemo_usersim_sample(WuBuNemoUserSim *sim, char *out, size_t cap,
                             size_t *persona_index, double *out_embedding)
{
    if (!sim || sim->n_personas == 0u) return -1;
    double r = nemo_rng_uniform(&sim->rng_state);
    size_t pick = sim->n_personas - 1u;
    double acc = 0.0;
    for (size_t i = 0u; i < sim->n_personas; i++) {
        acc += sim->personas[i].weight;
        if (r <= acc) { pick = i; break; }
    }
    WuBuNemoUserPersona *p = &sim->personas[pick];
    size_t dim = (size_t)sim->cfg.dim;
    double *tan = (double *)malloc(dim * sizeof(double));
    double *noise = (double *)malloc(dim * sizeof(double));
    if (!tan || !noise) { free(tan); free(noise); return -2; }

    if (wubu_nemo_log0(p->anchor, tan, sim->cfg.dim, sim->cfg.curvature) != 0) {
        free(tan); free(noise);
        return -3;
    }
    double nn2 = 0.0;
    for (size_t k = 0u; k < dim; k++) {
        noise[k] = nemo_rng_normal(&sim->rng_state);
        nn2 += noise[k] * noise[k];
    }
    double nn = sqrt(nn2);
    if (nn <= 1e-12) { noise[0] = 1.0; nn = 1.0; }
    double mag = sim->cfg.usersim_region_radius * sqrt(nemo_rng_uniform(&sim->rng_state));
    for (size_t k = 0u; k < dim; k++) tan[k] += noise[k] * (mag / nn);

    double *emb = (double *)malloc(dim * sizeof(double));
    if (!emb) { free(tan); free(noise); return -2; }
    if (wubu_nemo_exp0(tan, emb, sim->cfg.dim, sim->cfg.curvature) != 0 ||
        wubu_nemo_clamp(emb, sim->cfg.dim, sim->cfg.curvature,
                        sim->cfg.max_bn2, sim->cfg.eps) != 0) {
        free(tan); free(noise); free(emb);
        return -4;
    }
    free(tan); free(noise);

    if (out_embedding) memcpy(out_embedding, emb, dim * sizeof(double));
    free(emb);
    if (out && cap > 0u) {
        int wrote = snprintf(out, cap, "persona=%s weight=%.6f", p->label, p->weight);
        if (wrote < 0 || (size_t)wrote >= cap) return -2;
    }
    if (persona_index) *persona_index = pick;
    return 0;
}

int wubu_nemo_usersim_stats(const WuBuNemoUserSim *sim,
                            double *min_separation, double *weight_l1)
{
    if (!sim || sim->n_personas == 0u) return -1;
    double min_d = INFINITY;
    for (size_t i = 0u; i < sim->n_personas; i++) {
        for (size_t j = i + 1u; j < sim->n_personas; j++) {
            double d = wubu_nemo_poincare_dist(sim->personas[i].anchor,
                                               sim->personas[j].anchor,
                                               sim->cfg.dim, sim->cfg.curvature,
                                               sim->cfg.eps);
            if (isfinite(d) && d < min_d) min_d = d;
        }
    }
    if (!isfinite(min_d)) min_d = 0.0;
    if (min_separation) *min_separation = min_d;
    if (weight_l1) {
        double uniform = 1.0 / (double)sim->n_personas;
        double l1 = 0.0;
        for (size_t i = 0u; i < sim->n_personas; i++)
            l1 += fabs(sim->personas[i].weight - uniform);
        *weight_l1 = l1;
    }
    return 0;
}

/* ======================================================================== */
/* Streaming filter/anonymizer hook (wubu_fast --nemo-curate)               */
/* ======================================================================== */

int wubu_nemo_stream_filter(FILE *in, FILE *out,
                            const WuBuNemoConfig *cfg,
                            WuBuNemoStreamStats *stats)
{
    if (!in || !out || !cfg || !stats) return -1;
    if (wubu_nemo_config_valid(cfg) != 1) return -1;
    memset(stats, 0, sizeof(*stats));

    WuBuNemoCurator *cur = NULL;
    if (wubu_nemo_curator_init(&cur, cfg) != 0) return -2;

    char *line = NULL;
    size_t line_cap = 0u;
    int rc = 0;
    ssize_t nread;
    while ((nread = getline(&line, &line_cap, in)) != -1) {
        size_t n = (size_t)nread;
        stats->lines_in++;
        size_t clean_cap = n * 3u + 256u;
        char *clean = (char *)malloc(clean_cap);
        if (!clean) { rc = -3; break; }
        WuBuNemoPiiStats pst;
        if (wubu_nemo_anonymize(line, n, clean, clean_cap, cfg, &pst) != 0) {
            free(clean);
            rc = -4;
            break;
        }
        stats->pii.emails += pst.emails;
        stats->pii.phones += pst.phones;
        stats->pii.keys += pst.keys;
        stats->pii.tokens += pst.tokens;
        stats->pii.ssns += pst.ssns;
        stats->pii.leaks += pst.leaks;

        WuBuNemoDecision dec;
        int prc = wubu_nemo_curator_push(cur, clean, strlen(clean), &dec);
        if (prc != 0) { free(clean); rc = -5; break; }
        if (dec.accepted) {
            size_t clen = strlen(clean);
            if (clen > 0u && fwrite(clean, 1u, clen, out) != clen) {
                free(clean);
                rc = -6;
                break;
            }
            stats->lines_out++;
        } else if (dec.kind == WUBU_NEMO_DECISION_DUPLICATE) {
            stats->duplicates++;
        } else {
            stats->low_quality++;
        }
        free(clean);
    }
    if (ferror(in) && rc == 0) rc = -7;
    free(line);
    wubu_nemo_curator_free(cur);
    return rc;
}
