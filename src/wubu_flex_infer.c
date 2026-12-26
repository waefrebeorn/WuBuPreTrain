/*
 * wubu_flex_infer.c -- Unified multi-mode inference & decoding engine for ~ WuBu ~.
 *
 * Pure C11 (libc + libm only). All tunables live in runtime configuration
 * structs; no manifold constants or hyperparameters are compiled in.
 */
#include "wubu_flex_infer.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ======================================================================== */
/* 1. Deterministic RNG and probability primitives                          */
/* ======================================================================== */

static uint64_t wubu_splitmix64(uint64_t *x)
{
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

void wubu_flex_rng_seed(WuBuFlexRng *rng, uint64_t seed)
{
    if (!rng) {
        return;
    }
    uint64_t x = seed;
    rng->state = wubu_splitmix64(&x);
    rng->inc = wubu_splitmix64(&x) | 1ULL;
}

uint32_t wubu_flex_rng_u32(WuBuFlexRng *rng)
{
    uint64_t old = rng->state;
    rng->state = old * 6364136223846793005ULL + rng->inc;
    uint32_t xorshifted = (uint32_t)(((old >> 18u) ^ old) >> 27u);
    uint32_t rot = (uint32_t)(old >> 59u);
    return (xorshifted >> rot) | (xorshifted << ((-rot) & 31u));
}

double wubu_flex_rng_f64(WuBuFlexRng *rng)
{
    return (double)(wubu_flex_rng_u32(rng) >> 8) * (1.0 / 16777216.0);
}

double wubu_logsumexp(const float *logits, uint32_t n)
{
    if (!logits || n == 0u) {
        return -INFINITY;
    }
    double maxv = -INFINITY;
    for (uint32_t i = 0; i < n; i++) {
        double v = (double)logits[i];
        if (v > maxv) {
            maxv = v;
        }
    }
    if (!isfinite(maxv)) {
        return maxv;
    }
    double sum = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        double v = (double)logits[i];
        if (isfinite(v)) {
            sum += exp(v - maxv);
        }
    }
    if (sum <= 0.0) {
        return -INFINITY;
    }
    return maxv + log(sum);
}

int wubu_softmax(const float *logits, uint32_t n, float temperature, float *probs)
{
    if (!logits || !probs || n == 0u || !(temperature > 0.0f) || !isfinite(temperature)) {
        return -1;
    }
    double maxv = -INFINITY;
    for (uint32_t i = 0; i < n; i++) {
        double v = (double)logits[i] / (double)temperature;
        if (v > maxv) {
            maxv = v;
        }
    }
    if (!isfinite(maxv)) {
        return -1;
    }
    double sum = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        double v = (double)logits[i] / (double)temperature;
        double e = isfinite(v) ? exp(v - maxv) : 0.0;
        probs[i] = (float)e;
        sum += e;
    }
    if (sum <= 0.0) {
        return -1;
    }
    for (uint32_t i = 0; i < n; i++) {
        probs[i] = (float)((double)probs[i] / sum);
    }
    return 0;
}

double wubu_entropy_nats(const float *probs, uint32_t n)
{
    if (!probs || n == 0u) {
        return 0.0;
    }
    double h = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        double p = (double)probs[i];
        if (p > 0.0) {
            h -= p * log(p);
        }
    }
    return h < 0.0 ? 0.0 : h;
}

double wubu_entropy_bits(const float *probs, uint32_t n)
{
    return wubu_entropy_nats(probs, n) / log(2.0);
}

double wubu_total_variation(const float *p, const float *q, uint32_t n)
{
    if (!p || !q || n == 0u) {
        return 0.0;
    }
    double acc = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        acc += fabs((double)p[i] - (double)q[i]);
    }
    return 0.5 * acc;
}

double wubu_kl_divergence(const float *p, const float *q, uint32_t n)
{
    if (!p || !q || n == 0u) {
        return 0.0;
    }
    double acc = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        double pi = (double)p[i];
        double qi = (double)q[i];
        if (pi > 0.0) {
            if (qi <= 0.0) {
                return INFINITY;
            }
            acc += pi * log(pi / qi);
        }
    }
    return acc < 0.0 ? 0.0 : acc;
}

int wubu_argmax(const float *values, uint32_t n, uint32_t *out)
{
    if (!values || !out || n == 0u) {
        return -1;
    }
    uint32_t best = 0;
    double bestv = -INFINITY;
    for (uint32_t i = 0; i < n; i++) {
        double v = (double)values[i];
        if (isfinite(v) && v > bestv) {
            bestv = v;
            best = i;
        }
    }
    if (!isfinite(bestv)) {
        return -1;
    }
    *out = best;
    return 0;
}

int wubu_sample_probs(const float *probs, uint32_t n, WuBuFlexRng *rng, uint32_t *out)
{
    if (!probs || !rng || !out || n == 0u) {
        return -1;
    }
    double total = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        if (probs[i] > 0.0f) {
            total += (double)probs[i];
        }
    }
    if (!(total > 0.0)) {
        return -1;
    }
    double u = wubu_flex_rng_f64(rng) * total;
    double acc = 0.0;
    uint32_t last = UINT32_MAX;
    for (uint32_t i = 0; i < n; i++) {
        double p = (double)probs[i];
        if (p > 0.0) {
            last = i;
            acc += p;
            if (u < acc) {
                *out = i;
                return 0;
            }
        }
    }
    if (last == UINT32_MAX) {
        return -1;
    }
    *out = last;
    return 0;
}

/* ======================================================================== */
/* 2. Autoregressive sampler suite                                          */
/* ======================================================================== */

void wubu_sampler_config_default(WuBuSamplerConfig *cfg)
{
    if (!cfg) {
        return;
    }
    cfg->kind = WUBU_SAMPLE_STOCHASTIC;
    cfg->temperature = 0.8f;
    cfg->top_k = 40u;
    cfg->top_p = 0.95f;
    cfg->min_p = 0.05f;
    cfg->typical_p = 1.0f;
    cfg->repetition_penalty = 1.0f;
    cfg->frequency_penalty = 0.0f;
    cfg->presence_penalty = 0.0f;
    cfg->dry_multiplier = 0.0f;
    cfg->dry_base = 1.75f;
    cfg->dry_allowed_length = 2u;
    cfg->dry_max_exponent = 8u;
    cfg->mirostat_tau = 3.0f;
    cfg->mirostat_eta = 0.3f;
    cfg->mirostat_max_surprise = 32.0f;
}

void wubu_mirostat_init(WuBuMirostatState *st, const WuBuSamplerConfig *cfg)
{
    if (!st || !cfg) {
        return;
    }
    st->tau = (double)cfg->mirostat_tau;
    st->eta = (double)cfg->mirostat_eta;
    st->mu = 2.0 * st->tau;
    st->steps = 0;
    st->surprise_sum = 0.0;
}

typedef struct {
    double p;
    uint32_t idx;
} WuBuProbIdx;

static int wubu_prob_idx_desc(const void *pa, const void *pb)
{
    const WuBuProbIdx *a = (const WuBuProbIdx *)pa;
    const WuBuProbIdx *b = (const WuBuProbIdx *)pb;
    if (a->p > b->p) {
        return -1;
    }
    if (a->p < b->p) {
        return 1;
    }
    return (a->idx < b->idx) ? -1 : (a->idx > b->idx ? 1 : 0);
}

typedef struct {
    double shift;
    uint32_t idx;
} WuBuTypicalIdx;

static int wubu_typical_idx_asc(const void *pa, const void *pb)
{
    const WuBuTypicalIdx *a = (const WuBuTypicalIdx *)pa;
    const WuBuTypicalIdx *b = (const WuBuTypicalIdx *)pb;
    if (a->shift < b->shift) {
        return -1;
    }
    if (a->shift > b->shift) {
        return 1;
    }
    return (a->idx < b->idx) ? -1 : (a->idx > b->idx ? 1 : 0);
}

static void wubu_apply_repetition_penalties(const WuBuSamplerConfig *cfg,
                                           const uint32_t *history, uint32_t history_len,
                                           uint32_t vocab, double *adj)
{
    if (!history || history_len == 0u) {
        return;
    }
    uint32_t *freq = (uint32_t *)calloc(vocab, sizeof(uint32_t));
    if (!freq) {
        return;
    }
    for (uint32_t i = 0; i < history_len; i++) {
        if (history[i] < vocab) {
            freq[history[i]]++;
        }
    }
    for (uint32_t i = 0; i < vocab; i++) {
        if (freq[i] == 0u) {
            continue;
        }
        if (cfg->repetition_penalty > 0.0f && cfg->repetition_penalty != 1.0f) {
            if (adj[i] > 0.0) {
                adj[i] /= (double)cfg->repetition_penalty;
            } else {
                adj[i] *= (double)cfg->repetition_penalty;
            }
        }
        if (cfg->frequency_penalty != 0.0f) {
            adj[i] -= (double)cfg->frequency_penalty * (double)freq[i];
        }
        if (cfg->presence_penalty != 0.0f) {
            adj[i] -= (double)cfg->presence_penalty;
        }
    }
    free(freq);

    if (cfg->dry_multiplier > 0.0f && cfg->dry_allowed_length >= 1u &&
        history_len > cfg->dry_allowed_length) {
        double *dry = (double *)calloc(vocab, sizeof(double));
        if (!dry) {
            return;
        }
        uint32_t m = history_len;
        for (uint32_t p = 0; p + 1u < m; p++) {
            uint32_t l = 0u;
            while (l < p + 1u && l < m - 1u &&
                   history[p - l] == history[m - 1u - l]) {
                l++;
            }
            if (l >= cfg->dry_allowed_length) {
                uint32_t e = l - cfg->dry_allowed_length;
                if (e > cfg->dry_max_exponent) {
                    e = cfg->dry_max_exponent;
                }
                double pen = (double)cfg->dry_multiplier *
                             pow((double)cfg->dry_base, (double)e);
                uint32_t follower = history[p + 1u];
                if (follower < vocab && pen > dry[follower]) {
                    dry[follower] = pen;
                }
            }
        }
        for (uint32_t i = 0; i < vocab; i++) {
            adj[i] -= dry[i];
        }
        free(dry);
    }
}

static double wubu_clamp_mu(double mu, const WuBuSamplerConfig *cfg)
{
    if (mu < 0.0) {
        mu = 0.0;
    }
    double hi = (double)cfg->mirostat_max_surprise;
    if (hi > 0.0 && mu > hi) {
        mu = hi;
    }
    return mu;
}

int wubu_sample_logits(const float *logits, uint32_t vocab,
                       const WuBuSamplerConfig *cfg,
                       const uint32_t *history, uint32_t history_len,
                       WuBuMirostatState *mirostat,
                       WuBuFlexRng *rng,
                       const uint8_t *token_mask,
                       uint32_t *out_token, WuBuSampleInfo *info)
{
    if (!logits || !cfg || !rng || !out_token || vocab == 0u) {
        return -1;
    }

    double *adj = (double *)malloc((size_t)vocab * sizeof(double));
    double *probs = (double *)malloc((size_t)vocab * sizeof(double));
    if (!adj || !probs) {
        free(adj);
        free(probs);
        return -1;
    }

    uint32_t allowed_count = 0u;
    for (uint32_t i = 0; i < vocab; i++) {
        if (token_mask && token_mask[i] == 0u) {
            adj[i] = -INFINITY;
        } else {
            adj[i] = (double)logits[i];
            if (isfinite(adj[i])) {
                allowed_count++;
            }
        }
    }
    if (allowed_count == 0u) {
        free(adj);
        free(probs);
        return -1;
    }

    wubu_apply_repetition_penalties(cfg, history, history_len, vocab, adj);

    double temp = (double)cfg->temperature;
    if (!(temp > 0.0) || !isfinite(temp)) {
        temp = 1.0;
    }
    double maxv = -INFINITY;
    for (uint32_t i = 0; i < vocab; i++) {
        if (isfinite(adj[i]) && adj[i] > maxv) {
            maxv = adj[i];
        }
    }
    if (!isfinite(maxv)) {
        free(adj);
        free(probs);
        return -1;
    }
    double sum = 0.0;
    for (uint32_t i = 0; i < vocab; i++) {
        double e = isfinite(adj[i]) ? exp((adj[i] - maxv) / temp) : 0.0;
        probs[i] = e;
        sum += e;
    }
    if (!(sum > 0.0)) {
        free(adj);
        free(probs);
        return -1;
    }
    for (uint32_t i = 0; i < vocab; i++) {
        probs[i] /= sum;
    }

    double hbits = 0.0;
    for (uint32_t i = 0; i < vocab; i++) {
        if (probs[i] > 0.0) {
            hbits -= probs[i] * log2(probs[i]);
        }
    }
    if (hbits < 0.0) {
        hbits = 0.0;
    }

    uint32_t chosen = 0u;
    uint32_t candidates = allowed_count;
    int sampled = 0;

    int force_greedy = (cfg->kind == WUBU_SAMPLE_GREEDY) || !(cfg->temperature > 0.0f);

    if (force_greedy) {
        double bestv = -INFINITY;
        for (uint32_t i = 0; i < vocab; i++) {
            if (isfinite(adj[i]) && adj[i] > bestv) {
                bestv = adj[i];
                chosen = i;
            }
        }
        candidates = 1u;
        sampled = 0;
    } else if (cfg->kind == WUBU_SAMPLE_MIROSTAT) {
        WuBuMirostatState local;
        WuBuMirostatState *st = mirostat;
        if (!st) {
            wubu_mirostat_init(&local, cfg);
            st = &local;
        }
        double threshold = pow(2.0, -st->mu);
        double kept_sum = 0.0;
        uint32_t kept = 0u;
        for (uint32_t i = 0; i < vocab; i++) {
            if (probs[i] >= threshold) {
                kept_sum += probs[i];
                kept++;
            }
        }
        if (kept == 0u || !(kept_sum > 0.0)) {
            uint32_t am = 0u;
            if (wubu_argmax(logits, vocab, &am) != 0) {
                am = 0u;
            }
            chosen = am;
            candidates = 1u;
        } else {
            double u = wubu_flex_rng_f64(rng) * kept_sum;
            double acc = 0.0;
            int found = 0;
            for (uint32_t i = 0; i < vocab; i++) {
                if (probs[i] >= threshold) {
                    acc += probs[i];
                    chosen = i;
                    if (u < acc) {
                        found = 1;
                        break;
                    }
                }
            }
            if (!found) {
                for (uint32_t i = vocab; i > 0u; i--) {
                    if (probs[i - 1u] >= threshold) {
                        chosen = i - 1u;
                        break;
                    }
                }
            }
            candidates = kept;
        }
        double p_chosen = probs[chosen];
        double surprise = (p_chosen > 0.0) ? -log2(p_chosen) : hbits;
        st->mu = wubu_clamp_mu(st->mu - st->eta * (surprise - st->tau), cfg);
        st->steps++;
        st->surprise_sum += surprise;
        sampled = 1;
    } else {
        double *filt = (double *)malloc((size_t)vocab * sizeof(double));
        WuBuProbIdx *order = (WuBuProbIdx *)malloc((size_t)vocab * sizeof(WuBuProbIdx));
        if (!filt || !order) {
            free(filt);
            free(order);
            free(adj);
            free(probs);
            return -1;
        }
        for (uint32_t i = 0; i < vocab; i++) {
            filt[i] = probs[i];
        }

        if (cfg->typical_p < 1.0f && cfg->typical_p > 0.0f) {
            WuBuTypicalIdx *tid = (WuBuTypicalIdx *)malloc((size_t)vocab * sizeof(WuBuTypicalIdx));
            if (tid) {
                uint32_t nt = 0u;
                double hnats = hbits * log(2.0);
                for (uint32_t i = 0; i < vocab; i++) {
                    if (probs[i] > 0.0) {
                        tid[nt].idx = i;
                        tid[nt].shift = fabs(-log(probs[i]) - hnats);
                        nt++;
                    }
                }
                qsort(tid, nt, sizeof(WuBuTypicalIdx), wubu_typical_idx_asc);
                uint8_t *keep = (uint8_t *)calloc(vocab, sizeof(uint8_t));
                if (keep) {
                    double cum = 0.0;
                    for (uint32_t k = 0; k < nt; k++) {
                        keep[tid[k].idx] = 1u;
                        cum += probs[tid[k].idx];
                        if (cum >= (double)cfg->typical_p) {
                            break;
                        }
                    }
                    for (uint32_t i = 0; i < vocab; i++) {
                        if (!keep[i]) {
                            filt[i] = 0.0;
                        }
                    }
                    free(keep);
                }
                free(tid);
            }
        }

        if (cfg->top_k > 0u && cfg->top_k < vocab) {
            uint32_t nz = 0u;
            for (uint32_t i = 0; i < vocab; i++) {
                if (filt[i] > 0.0) {
                    order[nz].p = filt[i];
                    order[nz].idx = i;
                    nz++;
                }
            }
            qsort(order, nz, sizeof(WuBuProbIdx), wubu_prob_idx_desc);
            for (uint32_t k = cfg->top_k; k < nz; k++) {
                filt[order[k].idx] = 0.0;
            }
        }

        if (cfg->top_p < 1.0f && cfg->top_p > 0.0f) {
            uint32_t nz = 0u;
            for (uint32_t i = 0; i < vocab; i++) {
                if (filt[i] > 0.0) {
                    order[nz].p = filt[i];
                    order[nz].idx = i;
                    nz++;
                }
            }
            qsort(order, nz, sizeof(WuBuProbIdx), wubu_prob_idx_desc);
            double total = 0.0;
            for (uint32_t k = 0; k < nz; k++) {
                total += order[k].p;
            }
            if (total > 0.0) {
                double cum = 0.0;
                uint32_t keep_n = 0u;
                for (uint32_t k = 0; k < nz; k++) {
                    cum += order[k].p / total;
                    keep_n = k + 1u;
                    if (cum >= (double)cfg->top_p) {
                        break;
                    }
                }
                if (keep_n == 0u) {
                    keep_n = 1u;
                }
                for (uint32_t k = keep_n; k < nz; k++) {
                    filt[order[k].idx] = 0.0;
                }
            }
        }

        if (cfg->min_p > 0.0f) {
            double maxp = 0.0;
            for (uint32_t i = 0; i < vocab; i++) {
                if (filt[i] > maxp) {
                    maxp = filt[i];
                }
            }
            double th = (double)cfg->min_p * maxp;
            for (uint32_t i = 0; i < vocab; i++) {
                if (filt[i] < th) {
                    filt[i] = 0.0;
                }
            }
        }

        double fsum = 0.0;
        uint32_t kept = 0u;
        for (uint32_t i = 0; i < vocab; i++) {
            if (filt[i] > 0.0) {
                fsum += filt[i];
                kept++;
            }
        }
        if (kept == 0u || !(fsum > 0.0)) {
            double bestv = -INFINITY;
            for (uint32_t i = 0; i < vocab; i++) {
                if (isfinite(adj[i]) && adj[i] > bestv) {
                    bestv = adj[i];
                    chosen = i;
                }
            }
            candidates = 1u;
        } else {
            double u = wubu_flex_rng_f64(rng) * fsum;
            double acc = 0.0;
            int found = 0;
            for (uint32_t i = 0; i < vocab; i++) {
                if (filt[i] > 0.0) {
                    acc += filt[i];
                    chosen = i;
                    if (u < acc) {
                        found = 1;
                        break;
                    }
                }
            }
            if (!found) {
                for (uint32_t i = vocab; i > 0u; i--) {
                    if (filt[i - 1u] > 0.0) {
                        chosen = i - 1u;
                        break;
                    }
                }
            }
            candidates = kept;
        }
        free(filt);
        free(order);
        sampled = 1;
    }

    double pch = probs[chosen];
    double surprise = (pch > 0.0) ? -log2(pch) : 0.0;

    *out_token = chosen;
    if (info) {
        info->token = chosen;
        info->candidates = candidates;
        info->prob = (float)pch;
        info->entropy_bits = (float)hbits;
        info->surprise_bits = (float)surprise;
        info->greedy = (uint8_t)(force_greedy ? 1u : 0u);
    }
    (void)sampled;

    free(adj);
    free(probs);
    return 0;
}

/* ======================================================================== */
/* 3. Exact CFG / JSON grammar constrained masking                          */
/* ======================================================================== */

void wubu_cfg_grammar_init(WuBuCfgGrammar *g, uint32_t vocab, uint32_t n_states,
                           uint32_t start_state, uint32_t accept_state,
                           const uint8_t *allowed, const uint32_t *next_state)
{
    if (!g) {
        return;
    }
    g->vocab = vocab;
    g->n_states = n_states;
    g->start_state = start_state;
    g->accept_state = accept_state;
    g->allowed = allowed;
    g->next_state = next_state;
    g->state = start_state;
}

uint32_t wubu_cfg_grammar_mask(const WuBuCfgGrammar *g, uint8_t *mask_out)
{
    if (!g || !mask_out || !g->allowed || g->n_states == 0u || g->state >= g->n_states) {
        return 0u;
    }
    const uint8_t *row = g->allowed + (size_t)g->state * (size_t)g->vocab;
    uint32_t count = 0u;
    for (uint32_t i = 0; i < g->vocab; i++) {
        mask_out[i] = row[i];
        if (row[i] != 0u) {
            count++;
        }
    }
    return count;
}

int wubu_cfg_grammar_accept(WuBuCfgGrammar *g, uint32_t token)
{
    if (!g || !g->allowed || !g->next_state || g->n_states == 0u ||
        g->state >= g->n_states || token >= g->vocab) {
        return -1;
    }
    size_t offset = (size_t)g->state * (size_t)g->vocab + (size_t)token;
    uint32_t next = g->next_state[offset];
    if (next == UINT32_MAX || next >= g->n_states) {
        return -1;
    }
    g->state = next;
    return 0;
}

enum {
    WUBU_JSON_PH_VALUE = 0,
    WUBU_JSON_PH_FIRST_OBJ,
    WUBU_JSON_PH_FIRST_ARR,
    WUBU_JSON_PH_OBJ_KEY,
    WUBU_JSON_PH_COLON,
    WUBU_JSON_PH_OBJ_COMMA_END,
    WUBU_JSON_PH_ARR_COMMA_END,
    WUBU_JSON_PH_STRING,
    WUBU_JSON_PH_ESCAPE,
    WUBU_JSON_PH_UNICODE,
    WUBU_JSON_PH_NUMBER,
    WUBU_JSON_PH_LITERAL,
    WUBU_JSON_PH_DONE
};

enum {
    WUBU_JSON_NUM_AFTER_MINUS = 0,
    WUBU_JSON_NUM_ZERO = 1,
    WUBU_JSON_NUM_INT = 2,
    WUBU_JSON_NUM_DOT = 3,
    WUBU_JSON_NUM_FRAC = 4,
    WUBU_JSON_NUM_EXP = 5,
    WUBU_JSON_NUM_EXP_SIGN = 6,
    WUBU_JSON_NUM_EXP_DIGITS = 7
};

static int wubu_json_is_digit(uint8_t c)
{
    return c >= '0' && c <= '9';
}

static int wubu_json_is_hex(uint8_t c)
{
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

static int wubu_json_num_complete(uint8_t state)
{
    return state == WUBU_JSON_NUM_ZERO || state == WUBU_JSON_NUM_INT ||
           state == WUBU_JSON_NUM_FRAC || state == WUBU_JSON_NUM_EXP_DIGITS;
}

static const char *wubu_json_literal_text(uint8_t id)
{
    switch (id) {
    case 0u: return "true";
    case 1u: return "false";
    default: return "null";
    }
}

static void wubu_json_value_complete(WuBuJsonGrammar *g)
{
    if (g->depth == 0u) {
        g->finished = 1u;
        g->phase = WUBU_JSON_PH_DONE;
    } else if (g->containers[g->depth - 1u] == 0u) {
        g->phase = WUBU_JSON_PH_OBJ_COMMA_END;
    } else {
        g->phase = WUBU_JSON_PH_ARR_COMMA_END;
    }
}

static int wubu_json_container_term_allowed(const WuBuJsonGrammar *g, uint8_t c)
{
    if (g->depth == 0u) {
        return 0;
    }
    uint8_t cont = g->containers[g->depth - 1u];
    if (c == ',') {
        return 1;
    }
    if (cont == 0u && c == '}') {
        return 1;
    }
    if (cont == 1u && c == ']') {
        return 1;
    }
    return 0;
}

int wubu_json_grammar_init(WuBuJsonGrammar *g, uint32_t vocab, uint32_t max_depth)
{
    if (!g || vocab == 0u || max_depth == 0u) {
        return -1;
    }
    memset(g, 0, sizeof(*g));
    g->vocab = vocab;
    g->max_depth = max_depth;
    g->containers = (uint8_t *)calloc(max_depth, sizeof(uint8_t));
    if (!g->containers) {
        return -1;
    }
    g->phase = WUBU_JSON_PH_VALUE;
    g->literal_id = 0u;
    return 0;
}

void wubu_json_grammar_free(WuBuJsonGrammar *g)
{
    if (!g) {
        return;
    }
    free(g->containers);
    g->containers = NULL;
    g->max_depth = 0u;
    g->depth = 0u;
}

int wubu_json_grammar_done(const WuBuJsonGrammar *g)
{
    return (g && g->finished != 0u) ? 1 : 0;
}

static int wubu_json_byte_allowed_in_string(uint8_t c)
{
    return c >= 0x20u && c <= 0x7Eu && c != '"' && c != '\\';
}

static int wubu_json_simple_escape(uint8_t c)
{
    return c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' ||
           c == 'n' || c == 'r' || c == 't' || c == 'u';
}

static int wubu_json_byte_allowed(const WuBuJsonGrammar *g, uint8_t c)
{
    if (g->finished) {
        return 0;
    }
    switch (g->phase) {
    case WUBU_JSON_PH_VALUE:
        if (g->depth == 0u && g->started) {
            return 0;
        }
        if (c == '{' || c == '[' || c == '"' || c == '-' || c == 't' ||
            c == 'f' || c == 'n') {
            return 1;
        }
        return wubu_json_is_digit(c);
    case WUBU_JSON_PH_FIRST_OBJ:
        return c == '"' || c == '}';
    case WUBU_JSON_PH_FIRST_ARR:
        if (c == ']' || c == '{' || c == '[' || c == '"' || c == '-' ||
            c == 't' || c == 'f' || c == 'n') {
            return 1;
        }
        return wubu_json_is_digit(c);
    case WUBU_JSON_PH_OBJ_KEY:
        return c == '"';
    case WUBU_JSON_PH_COLON:
        return c == ':';
    case WUBU_JSON_PH_OBJ_COMMA_END:
        return c == ',' || c == '}';
    case WUBU_JSON_PH_ARR_COMMA_END:
        return c == ',' || c == ']';
    case WUBU_JSON_PH_STRING:
        return wubu_json_byte_allowed_in_string(c) || c == '\\' || c == '"';
    case WUBU_JSON_PH_ESCAPE:
        return wubu_json_simple_escape(c);
    case WUBU_JSON_PH_UNICODE:
        return wubu_json_is_hex(c);
    case WUBU_JSON_PH_NUMBER: {
        int term_ok = wubu_json_container_term_allowed(g, c);
        switch (g->number_state) {
        case WUBU_JSON_NUM_AFTER_MINUS:
            return wubu_json_is_digit(c);
        case WUBU_JSON_NUM_ZERO:
            return c == '.' || c == 'e' || c == 'E' || term_ok;
        case WUBU_JSON_NUM_INT:
            return wubu_json_is_digit(c) || c == '.' || c == 'e' || c == 'E' || term_ok;
        case WUBU_JSON_NUM_DOT:
            return wubu_json_is_digit(c);
        case WUBU_JSON_NUM_FRAC:
            return wubu_json_is_digit(c) || c == 'e' || c == 'E' || term_ok;
        case WUBU_JSON_NUM_EXP:
            return c == '+' || c == '-' || wubu_json_is_digit(c);
        case WUBU_JSON_NUM_EXP_SIGN:
            return wubu_json_is_digit(c);
        case WUBU_JSON_NUM_EXP_DIGITS:
            return wubu_json_is_digit(c) || term_ok;
        default:
            return 0;
        }
    }
    case WUBU_JSON_PH_LITERAL: {
        const char *txt = wubu_json_literal_text(g->literal_id);
        return (uint8_t)txt[g->literal_pos] == c;
    }
    default:
        return 0;
    }
}

int wubu_json_grammar_mask(const WuBuJsonGrammar *g, uint8_t *mask_out)
{
    if (!g || !mask_out || !g->containers || g->vocab == 0u) {
        return 0;
    }
    for (uint32_t i = 0; i < g->vocab; i++) {
        mask_out[i] = 0u;
    }
    uint32_t count = 0u;
    uint32_t limit = g->vocab < 256u ? g->vocab : 256u;
    for (uint32_t c = 0; c < limit; c++) {
        if (wubu_json_byte_allowed(g, (uint8_t)c)) {
            mask_out[c] = 1u;
            count++;
        }
    }
    return (int)count;
}

static int wubu_json_accept_number(WuBuJsonGrammar *g, uint8_t c)
{
    if (c == ',' || c == '}' || c == ']') {
        if (!wubu_json_num_complete(g->number_state) ||
            !wubu_json_container_term_allowed(g, c)) {
            return -1;
        }
        uint8_t cont = g->containers[g->depth - 1u];
        wubu_json_value_complete(g);
        if (c == ',') {
            g->phase = (cont == 0u) ? WUBU_JSON_PH_OBJ_KEY : WUBU_JSON_PH_VALUE;
        } else {
            g->depth--;
            wubu_json_value_complete(g);
        }
        return 0;
    }
    switch (g->number_state) {
    case WUBU_JSON_NUM_AFTER_MINUS:
        if (c == '0') {
            g->number_state = WUBU_JSON_NUM_ZERO;
        } else if (c >= '1' && c <= '9') {
            g->number_state = WUBU_JSON_NUM_INT;
        } else {
            return -1;
        }
        break;
    case WUBU_JSON_NUM_ZERO:
        if (c == '.') {
            g->number_state = WUBU_JSON_NUM_DOT;
        } else if (c == 'e' || c == 'E') {
            g->number_state = WUBU_JSON_NUM_EXP;
        } else {
            return -1;
        }
        break;
    case WUBU_JSON_NUM_INT:
        if (wubu_json_is_digit(c)) {
            g->number_state = WUBU_JSON_NUM_INT;
        } else if (c == '.') {
            g->number_state = WUBU_JSON_NUM_DOT;
        } else if (c == 'e' || c == 'E') {
            g->number_state = WUBU_JSON_NUM_EXP;
        } else {
            return -1;
        }
        break;
    case WUBU_JSON_NUM_DOT:
        if (wubu_json_is_digit(c)) {
            g->number_state = WUBU_JSON_NUM_FRAC;
        } else {
            return -1;
        }
        break;
    case WUBU_JSON_NUM_FRAC:
        if (wubu_json_is_digit(c)) {
            g->number_state = WUBU_JSON_NUM_FRAC;
        } else if (c == 'e' || c == 'E') {
            g->number_state = WUBU_JSON_NUM_EXP;
        } else {
            return -1;
        }
        break;
    case WUBU_JSON_NUM_EXP:
        if (c == '+' || c == '-') {
            g->number_state = WUBU_JSON_NUM_EXP_SIGN;
        } else if (wubu_json_is_digit(c)) {
            g->number_state = WUBU_JSON_NUM_EXP_DIGITS;
        } else {
            return -1;
        }
        break;
    case WUBU_JSON_NUM_EXP_SIGN:
        if (wubu_json_is_digit(c)) {
            g->number_state = WUBU_JSON_NUM_EXP_DIGITS;
        } else {
            return -1;
        }
        break;
    case WUBU_JSON_NUM_EXP_DIGITS:
        if (wubu_json_is_digit(c)) {
            g->number_state = WUBU_JSON_NUM_EXP_DIGITS;
        } else {
            return -1;
        }
        break;
    default:
        return -1;
    }
    if (g->depth == 0u && wubu_json_num_complete(g->number_state)) {
        g->finished = 1u;
        g->phase = WUBU_JSON_PH_DONE;
    }
    return 0;
}

int wubu_json_grammar_accept(WuBuJsonGrammar *g, uint32_t token)
{
    if (!g || !g->containers || token > 255u || g->finished) {
        return -1;
    }
    uint8_t c = (uint8_t)token;
    if (!wubu_json_byte_allowed(g, c)) {
        return -1;
    }
    switch (g->phase) {
    case WUBU_JSON_PH_VALUE:
        g->started = 1u;
        if (c == '{') {
            if (g->depth >= g->max_depth) {
                return -1;
            }
            g->containers[g->depth++] = 0u;
            g->phase = WUBU_JSON_PH_FIRST_OBJ;
            return 0;
        }
        if (c == '[') {
            if (g->depth >= g->max_depth) {
                return -1;
            }
            g->containers[g->depth++] = 1u;
            g->phase = WUBU_JSON_PH_FIRST_ARR;
            return 0;
        }
        if (c == '"') {
            g->string_is_key = 0u;
            g->escape = 0u;
            g->phase = WUBU_JSON_PH_STRING;
            return 0;
        }
        if (c == '-' || wubu_json_is_digit(c)) {
            g->number_state = (c == '-') ? WUBU_JSON_NUM_AFTER_MINUS
                            : (c == '0' ? WUBU_JSON_NUM_ZERO : WUBU_JSON_NUM_INT);
            g->phase = WUBU_JSON_PH_NUMBER;
            if (g->depth == 0u && wubu_json_num_complete(g->number_state)) {
                g->finished = 1u;
                g->phase = WUBU_JSON_PH_DONE;
            }
            return 0;
        }
        g->literal_id = (c == 't') ? 0u : (c == 'f' ? 1u : 2u);
        g->literal_pos = 1u;
        g->phase = WUBU_JSON_PH_LITERAL;
        return 0;
    case WUBU_JSON_PH_FIRST_OBJ:
        if (c == '}') {
            g->depth--;
            wubu_json_value_complete(g);
            return 0;
        }
        g->string_is_key = 1u;
        g->escape = 0u;
        g->phase = WUBU_JSON_PH_STRING;
        return 0;
    case WUBU_JSON_PH_FIRST_ARR:
        if (c == ']') {
            g->depth--;
            wubu_json_value_complete(g);
            return 0;
        }
        g->phase = WUBU_JSON_PH_VALUE;
        /* Fall through: re-dispatch the value starter via recursive call. */
        return wubu_json_grammar_accept(g, token);
    case WUBU_JSON_PH_OBJ_KEY:
        g->string_is_key = 1u;
        g->escape = 0u;
        g->phase = WUBU_JSON_PH_STRING;
        return 0;
    case WUBU_JSON_PH_COLON:
        g->phase = WUBU_JSON_PH_VALUE;
        return 0;
    case WUBU_JSON_PH_OBJ_COMMA_END:
        if (c == ',') {
            g->phase = WUBU_JSON_PH_OBJ_KEY;
        } else {
            g->depth--;
            wubu_json_value_complete(g);
        }
        return 0;
    case WUBU_JSON_PH_ARR_COMMA_END:
        if (c == ',') {
            g->phase = WUBU_JSON_PH_VALUE;
        } else {
            g->depth--;
            wubu_json_value_complete(g);
        }
        return 0;
    case WUBU_JSON_PH_STRING:
        if (c == '"') {
            if (g->string_is_key) {
                g->string_is_key = 0u;
                g->phase = WUBU_JSON_PH_COLON;
            } else {
                wubu_json_value_complete(g);
            }
            return 0;
        }
        if (c == '\\') {
            g->escape = 1u;
            g->phase = WUBU_JSON_PH_ESCAPE;
        }
        return 0;
    case WUBU_JSON_PH_ESCAPE:
        if (c == 'u') {
            g->unicode_left = 4u;
            g->phase = WUBU_JSON_PH_UNICODE;
        } else {
            g->phase = WUBU_JSON_PH_STRING;
        }
        return 0;
    case WUBU_JSON_PH_UNICODE:
        g->unicode_left--;
        if (g->unicode_left == 0u) {
            g->phase = WUBU_JSON_PH_STRING;
        }
        return 0;
    case WUBU_JSON_PH_NUMBER:
        return wubu_json_accept_number(g, c);
    case WUBU_JSON_PH_LITERAL: {
        const char *txt = wubu_json_literal_text(g->literal_id);
        g->literal_pos++;
        if (txt[g->literal_pos] == '\0') {
            wubu_json_value_complete(g);
        }
        return 0;
    }
    default:
        return -1;
    }
}

/* ======================================================================== */
/* 4. Speculative / MTP parallel draft-verify decoding                      */
/* ======================================================================== */

static int wubu_sample_residual(const float *p, const float *q, uint32_t vocab,
                                WuBuFlexRng *rng, uint32_t *out)
{
    double total = 0.0;
    for (uint32_t i = 0; i < vocab; i++) {
        double d = (double)p[i] - (double)q[i];
        if (d > 0.0) {
            total += d;
        }
    }
    if (!(total > 0.0)) {
        return wubu_sample_probs(p, vocab, rng, out);
    }
    double u = wubu_flex_rng_f64(rng) * total;
    double acc = 0.0;
    uint32_t last = UINT32_MAX;
    for (uint32_t i = 0; i < vocab; i++) {
        double d = (double)p[i] - (double)q[i];
        if (d > 0.0) {
            last = i;
            acc += d;
            if (u < acc) {
                *out = i;
                return 0;
            }
        }
    }
    if (last == UINT32_MAX) {
        return -1;
    }
    *out = last;
    return 0;
}

int wubu_speculative_verify(const float *draft_probs,
                            const float *target_probs,
                            uint32_t n_draft,
                            uint32_t vocab,
                            WuBuFlexRng *rng,
                            uint32_t *out_tokens,
                            uint32_t out_cap,
                            uint32_t *out_count,
                            WuBuSpecStats *stats)
{
    if (!draft_probs || !target_probs || !rng || !out_tokens || !out_count ||
        n_draft == 0u || vocab == 0u || out_cap < n_draft + 1u) {
        return -1;
    }

    uint32_t emitted = 0u;
    for (uint32_t i = 0; i < n_draft; i++) {
        const float *q = draft_probs + (size_t)i * (size_t)vocab;
        const float *p = target_probs + (size_t)i * (size_t)vocab;
        uint32_t draft_tok = 0u;
        if (wubu_sample_probs(q, vocab, rng, &draft_tok) != 0) {
            return -1;
        }
        double qd = (double)q[draft_tok];
        double pd = (double)p[draft_tok];
        double accept_prob = (qd > 0.0) ? (pd / qd) : 0.0;
        if (accept_prob > 1.0) {
            accept_prob = 1.0;
        }
        if (accept_prob < 0.0) {
            accept_prob = 0.0;
        }
        if (wubu_flex_rng_f64(rng) < accept_prob) {
            out_tokens[emitted++] = draft_tok;
            if (stats) {
                stats->accepted++;
                stats->draft_tokens++;
            }
        } else {
            uint32_t replacement = 0u;
            if (wubu_sample_residual(p, q, vocab, rng, &replacement) != 0) {
                return -1;
            }
            out_tokens[emitted++] = replacement;
            if (stats) {
                stats->rejected++;
                stats->draft_tokens++;
            }
            *out_count = emitted;
            if (stats) {
                stats->target_calls++;
                stats->emitted_tokens += emitted;
                uint64_t total = stats->accepted + stats->rejected;
                stats->acceptance_rate = total > 0u
                    ? (double)stats->accepted / (double)total : 0.0;
                stats->speedup = stats->target_calls > 0u
                    ? (double)stats->emitted_tokens / (double)stats->target_calls : 0.0;
            }
            return 0;
        }
    }

    const float *p_bonus = target_probs + (size_t)n_draft * (size_t)vocab;
    uint32_t bonus = 0u;
    if (wubu_sample_probs(p_bonus, vocab, rng, &bonus) != 0) {
        return -1;
    }
    out_tokens[emitted++] = bonus;
    *out_count = emitted;
    if (stats) {
        stats->target_calls++;
        stats->emitted_tokens += emitted;
        uint64_t total = stats->accepted + stats->rejected;
        stats->acceptance_rate = total > 0u
            ? (double)stats->accepted / (double)total : 0.0;
        stats->speedup = stats->target_calls > 0u
            ? (double)stats->emitted_tokens / (double)stats->target_calls : 0.0;
    }
    return 0;
}

/* ======================================================================== */
/* 5. Masked diffusion / rectified-flow parallel canvas unmasking           */
/* ======================================================================== */

typedef struct {
    uint32_t pos;
    double confidence;
    uint32_t token;
} WuBuUnmaskCandidate;

static int wubu_unmask_desc(const void *pa, const void *pb)
{
    const WuBuUnmaskCandidate *a = (const WuBuUnmaskCandidate *)pa;
    const WuBuUnmaskCandidate *b = (const WuBuUnmaskCandidate *)pb;
    if (a->confidence > b->confidence) {
        return -1;
    }
    if (a->confidence < b->confidence) {
        return 1;
    }
    return (a->pos < b->pos) ? -1 : (a->pos > b->pos ? 1 : 0);
}

int wubu_diffusion_unmask(const WuBuDiffusionConfig *cfg,
                          const uint32_t *initial_grid, uint32_t n_pos,
                          WuBuDiffusionLogitsFn fn, void *ctx,
                          WuBuFlexRng *rng,
                          uint32_t *out_grid, WuBuDiffusionStats *stats)
{
    if (!cfg || !initial_grid || !fn || !out_grid || n_pos == 0u || cfg->vocab == 0u ||
        cfg->steps == 0u) {
        return -1;
    }
    memcpy(out_grid, initial_grid, (size_t)n_pos * sizeof(uint32_t));

    uint32_t masked = 0u;
    for (uint32_t i = 0; i < n_pos; i++) {
        if (out_grid[i] == cfg->mask_token) {
            masked++;
        }
    }
    if (stats) {
        memset(stats, 0, sizeof(*stats));
        stats->initial_masked = masked;
        stats->remaining_masked = masked;
    }

    float *logits = (float *)malloc((size_t)n_pos * (size_t)cfg->vocab * sizeof(float));
    float *probs = (float *)malloc((size_t)cfg->vocab * sizeof(float));
    WuBuUnmaskCandidate *cand = (WuBuUnmaskCandidate *)malloc((size_t)n_pos * sizeof(WuBuUnmaskCandidate));
    if (!logits || !probs || !cand) {
        free(logits);
        free(probs);
        free(cand);
        return -1;
    }

    double conf_sum = 0.0;
    uint32_t conf_count = 0u;
    uint32_t steps_used = 0u;
    double last_entropy = 0.0;

    for (uint32_t step = 0; step < cfg->steps && masked > 0u; step++) {
        steps_used = step + 1u;
        fn(out_grid, n_pos, step, cfg->steps, ctx, logits);
        uint32_t masked_before = masked;
        uint32_t nc = 0u;
        double step_conf_sum = 0.0;
        double step_ent_sum = 0.0;
        for (uint32_t pos = 0; pos < n_pos; pos++) {
            if (out_grid[pos] != cfg->mask_token) {
                continue;
            }
            const float *row = logits + (size_t)pos * (size_t)cfg->vocab;
            uint32_t tok = 0u;
            double conf = 0.0;
            double ent = 0.0;
            int have_probs = 0;
            if (wubu_softmax(row, cfg->vocab,
                             (cfg->temperature > 0.0f) ? cfg->temperature : 1.0f,
                             probs) == 0) {
                have_probs = 1;
                ent = wubu_entropy_bits(probs, cfg->vocab);
            }
            if (cfg->temperature > 0.0f && rng && have_probs) {
                if (cfg->confidence_mode == 1u) {
                    double maxh = log2((double)cfg->vocab);
                    conf = (maxh > 0.0) ? 1.0 - ent / maxh : 1.0;
                } else {
                    for (uint32_t k = 0; k < cfg->vocab; k++) {
                        if ((double)probs[k] > conf) {
                            conf = (double)probs[k];
                        }
                    }
                }
                if (wubu_sample_probs(probs, cfg->vocab, rng, &tok) != 0) {
                    tok = 0u;
                }
            } else {
                if (!have_probs || wubu_argmax(row, cfg->vocab, &tok) != 0) {
                    tok = 0u;
                    conf = 0.0;
                } else {
                    conf = (double)probs[tok];
                }
            }
            cand[nc].pos = pos;
            cand[nc].confidence = conf;
            cand[nc].token = tok;
            step_conf_sum += conf;
            step_ent_sum += ent;
            nc++;
        }
        if (nc == 0u) {
            break;
        }
        qsort(cand, nc, sizeof(WuBuUnmaskCandidate), wubu_unmask_desc);

        uint32_t want = (uint32_t)ceil((double)cfg->unmask_fraction * (double)nc);
        if (want < cfg->min_unmask) {
            want = cfg->min_unmask;
        }
        if (want < 1u) {
            want = 1u;
        }
        if (step + 1u == cfg->steps) {
            want = nc;
        }
        if (want > nc) {
            want = nc;
        }
        double step_conf = 0.0;
        for (uint32_t k = 0; k < want; k++) {
            out_grid[cand[k].pos] = cand[k].token;
            conf_sum += cand[k].confidence;
            conf_count++;
            step_conf += cand[k].confidence;
        }
        masked = (masked > want) ? (masked - want) : 0u;
        double mean_conf_step = (want > 0u) ? step_conf / (double)want : 0.0;
        double mean_ent_step = (double)step_ent_sum / (double)nc;
        last_entropy = mean_ent_step;
        if (stats) {
            stats->unmasked_total += want;
            if (stats->history_len < WUBU_DIFFUSION_HISTORY_MAX) {
                uint32_t hi = stats->history_len++;
                stats->step_masked[hi] = masked_before;
                stats->step_unmasked[hi] = want;
                stats->step_remaining[hi] = masked;
                stats->step_confidence[hi] = mean_conf_step;
                stats->step_entropy[hi] = mean_ent_step;
            }
        }
    }

    if (stats) {
        stats->steps_used = steps_used;
        stats->remaining_masked = masked;
        stats->mean_confidence = conf_count > 0u ? conf_sum / (double)conf_count : 0.0;
        stats->final_entropy_bits = last_entropy;
    }
    free(logits);
    free(probs);
    free(cand);
    return 0;
}

int wubu_canvas_diffusion_unmask(const WuBuDiffusionConfig *cfg,
                                 const uint32_t *initial_page,
                                 WuBuDiffusionLogitsFn fn, void *ctx,
                                 WuBuFlexRng *rng,
                                 uint32_t *out_page, WuBuDiffusionStats *stats)
{
    if (!cfg || !initial_page || !out_page || !fn || cfg->rows == 0u || cfg->cols == 0u) {
        return -1;
    }
    uint64_t n64 = (uint64_t)cfg->rows * (uint64_t)cfg->cols;
    if (n64 == 0u || n64 > (uint64_t)UINT32_MAX) return -1;
    return wubu_diffusion_unmask(cfg, initial_page, (uint32_t)n64, fn, ctx, rng, out_page, stats);
}

double wubu_canvas_page_ball_norm2(uint32_t row, uint32_t col,
                                   uint32_t rows, uint32_t cols,
                                   double curvature)
{
    if (rows == 0u || cols == 0u) return 0.0;
    double u = (2.0 * (double)col + 1.0 - (double)cols) / (double)cols;
    double v = (2.0 * (double)row + 1.0 - (double)rows) / (double)rows;
    double radial = 0.5 * (u * u + v * v);
    double scale = (curvature > 0.0) ? sqrt(curvature) : 1.0;
    double rho = tanh(scale * sqrt(radial));
    return rho * rho;
}

double wubu_canvas_page_mean_ball_norm2(uint32_t rows, uint32_t cols, double curvature)
{
    if (rows == 0u || cols == 0u) return 0.0;
    double sum = 0.0;
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t c = 0; c < cols; c++) {
            sum += wubu_canvas_page_ball_norm2(r, c, rows, cols, curvature);
        }
    }
    return sum / ((double)rows * (double)cols);
}

int wubu_rectified_flow_integrate(const float *x_init, uint32_t n, uint32_t steps,
                                  WuBuFlowVelocityFn fn, void *ctx,
                                  float *x_out, double *rmse_out)
{
    if (!x_init || !fn || !x_out || n == 0u || steps == 0u) {
        return -1;
    }
    float *x = (float *)malloc((size_t)n * sizeof(float));
    float *v = (float *)malloc((size_t)n * sizeof(float));
    if (!x || !v) {
        free(x);
        free(v);
        return -1;
    }
    memcpy(x, x_init, (size_t)n * sizeof(float));
    double dt = 1.0 / (double)steps;
    double last_energy = 0.0;
    for (uint32_t s = 0; s < steps; s++) {
        double t = (double)s * dt;
        fn(x, n, (float)t, ctx, v);
        double acc = 0.0;
        for (uint32_t i = 0; i < n; i++) {
            x[i] = (float)((double)x[i] + dt * (double)v[i]);
            acc += (double)v[i] * (double)v[i];
        }
        last_energy = acc;
    }
    memcpy(x_out, x, (size_t)n * sizeof(float));
    if (rmse_out) {
        *rmse_out = sqrt(last_energy / (double)n);
    }
    free(x);
    free(v);
    return 0;
}

/* ======================================================================== */
/* 6. Adaptive looped-ball early-exit pondering                             */
/* ======================================================================== */

int wubu_ponder_decode(const WuBuPonderConfig *cfg, uint32_t token, uint32_t vocab,
                       const uint32_t *context, uint32_t n_ctx,
                       WuBuPonderFn fn, void *ctx, WuBuFlexRng *rng,
                       uint32_t *out_token, WuBuPonderStats *stats)
{
    (void)rng;
    if (!cfg || !fn || !out_token || vocab == 0u || cfg->max_loops == 0u ||
        cfg->hidden_dim == 0u || cfg->min_loops > cfg->max_loops) {
        return -1;
    }
    uint32_t dim = cfg->hidden_dim;
    float *hidden_a = (float *)malloc((size_t)dim * sizeof(float));
    float *hidden_b = (float *)malloc((size_t)dim * sizeof(float));
    float *logits = (float *)malloc((size_t)vocab * sizeof(float));
    float *probs = (float *)malloc((size_t)vocab * sizeof(float));
    if (!hidden_a || !hidden_b || !logits || !probs) {
        free(hidden_a);
        free(hidden_b);
        free(logits);
        free(probs);
        return -1;
    }

    float *prev = NULL;
    float *cur = hidden_a;
    float final_entropy = 0.0f;
    float final_delta = 0.0f;
    uint32_t loops_used = 0u;
    uint8_t early = 0u;

    for (uint32_t loop = 1u; loop <= cfg->max_loops; loop++) {
        WuBuPonderInput in;
        in.token = token;
        in.loop = loop;
        in.hidden_dim = dim;
        in.context = context;
        in.n_ctx = n_ctx;
        in.prev_hidden = prev;
        fn(&in, ctx, cur, logits);
        loops_used = loop;

        float delta = 0.0f;
        if (prev) {
            double acc = 0.0;
            for (uint32_t i = 0; i < dim; i++) {
                double d = (double)cur[i] - (double)prev[i];
                acc += d * d;
            }
            delta = (float)sqrt(acc / (double)dim);
        }
        float entropy_bits = 0.0f;
        if (wubu_softmax(logits, vocab, 1.0f, probs) == 0) {
            entropy_bits = (float)wubu_entropy_bits(probs, vocab);
        }
        final_entropy = entropy_bits;
        final_delta = delta;

        int converged = (entropy_bits <= cfg->entropy_tol_bits) ||
                        (loop > 1u && delta <= cfg->delta_tol);
        if (loop >= cfg->min_loops && converged) {
            early = (uint8_t)(loop < cfg->max_loops ? 1u : 0u);
            break;
        }
        float *tmp = prev ? prev : hidden_b;
        prev = cur;
        cur = tmp;
    }

    uint32_t chosen = 0u;
    if (wubu_argmax(logits, vocab, &chosen) != 0) {
        chosen = 0u;
    }
    *out_token = chosen;
    if (stats) {
        stats->loops_used = loops_used;
        stats->final_entropy_bits = final_entropy;
        stats->final_delta = final_delta;
        stats->early_exit = early;
        stats->token = chosen;
    }
    free(hidden_a);
    free(hidden_b);
    free(logits);
    free(probs);
    return 0;
}

/* ======================================================================== */
/* 7. Test-time compute: beam, hyperbolic MCTS, Best-of-N consensus         */
/* ======================================================================== */

typedef struct {
    uint32_t *tokens;
    uint32_t len;
    double score;
    uint8_t finished;
} WuBuBeam;

static int wubu_beam_alloc(WuBuBeam *b, uint32_t max_len)
{
    b->tokens = (uint32_t *)malloc((size_t)max_len * sizeof(uint32_t));
    if (!b->tokens) {
        return -1;
    }
    b->len = 0u;
    b->score = 0.0;
    b->finished = 0u;
    return 0;
}

int wubu_beam_search(const WuBuBeamConfig *cfg,
                     const uint32_t *prompt, uint32_t prompt_len,
                     WuBuSeqLogitsFn fn, void *ctx,
                     uint32_t *out_seq, uint32_t out_cap,
                     uint32_t *out_len, double *out_score)
{
    if (!cfg || !fn || !out_seq || !out_len || cfg->vocab == 0u || cfg->beam_width == 0u ||
        cfg->max_len == 0u || out_cap == 0u || (prompt_len > 0u && !prompt)) {
        return -1;
    }
    uint32_t bw = cfg->beam_width;
    uint32_t vocab = cfg->vocab;
    uint32_t max_len = cfg->max_len;

    WuBuBeam *cur = (WuBuBeam *)calloc(bw, sizeof(WuBuBeam));
    WuBuBeam *next = (WuBuBeam *)calloc(bw, sizeof(WuBuBeam));
    WuBuBeam *done = (WuBuBeam *)calloc(bw + 1u, sizeof(WuBuBeam));
    WuBuBeam *expansions = (WuBuBeam *)calloc((size_t)bw * (size_t)vocab, sizeof(WuBuBeam));
    float *logits = (float *)malloc((size_t)vocab * sizeof(float));
    float *probs = (float *)malloc((size_t)vocab * sizeof(float));
    uint32_t *ctx_seq = (uint32_t *)malloc((size_t)(prompt_len + max_len + 1u) * sizeof(uint32_t));
    if (!cur || !next || !done || !expansions || !logits || !probs || !ctx_seq) {
        goto fail;
    }
    for (uint32_t i = 0; i < bw; i++) {
        if (wubu_beam_alloc(&cur[i], max_len) != 0 ||
            wubu_beam_alloc(&next[i], max_len) != 0) {
            goto fail;
        }
    }
    for (uint32_t i = 0; i <= bw; i++) {
        if (wubu_beam_alloc(&done[i], max_len) != 0) {
            goto fail;
        }
    }
    size_t n_exp = (size_t)bw * (size_t)vocab;
    for (size_t i = 0; i < n_exp; i++) {
        if (wubu_beam_alloc(&expansions[i], max_len) != 0) {
            goto fail;
        }
    }
    if (prompt_len > 0u) {
        memcpy(ctx_seq, prompt, (size_t)prompt_len * sizeof(uint32_t));
    }

    cur[0].len = 0u;
    cur[0].score = 0.0;
    cur[0].finished = 0u;
    uint32_t n_cur = 1u;
    uint32_t n_done = 0u;

    for (uint32_t step = 0; step < max_len; step++) {
        uint32_t n_exp_used = 0u;
        for (uint32_t b = 0; b < n_cur; b++) {
            if (cur[b].finished) {
                continue;
            }
            memcpy(ctx_seq + prompt_len, cur[b].tokens,
                   (size_t)cur[b].len * sizeof(uint32_t));
            fn(ctx, ctx_seq, prompt_len + cur[b].len, logits);
            if (wubu_softmax(logits, vocab, cfg->temperature > 0.0f ? cfg->temperature : 1.0f,
                             probs) != 0) {
                continue;
            }
            for (uint32_t t = 0; t < vocab; t++) {
                if (probs[t] <= 0.0f) {
                    continue;
                }
                WuBuBeam *e = &expansions[n_exp_used];
                memcpy(e->tokens, cur[b].tokens, (size_t)cur[b].len * sizeof(uint32_t));
                e->tokens[cur[b].len] = t;
                e->len = cur[b].len + 1u;
                e->score = cur[b].score + log((double)probs[t]);
                e->finished = (cfg->has_eos && t == cfg->eos_token) ? 1u : 0u;
                n_exp_used++;
            }
        }
        if (n_exp_used == 0u) {
            break;
        }
        /* Sort expansions by score descending using a simple selection of top bw. */
        for (uint32_t pick = 0; pick < bw && pick < n_exp_used; pick++) {
            uint32_t best = pick;
            for (uint32_t k = pick + 1u; k < n_exp_used; k++) {
                if (expansions[k].score > expansions[best].score) {
                    best = k;
                }
            }
            if (best != pick) {
                WuBuBeam tmp = expansions[pick];
                expansions[pick] = expansions[best];
                expansions[best] = tmp;
            }
        }
        uint32_t n_next = 0u;
        for (uint32_t pick = 0; pick < bw && pick < n_exp_used; pick++) {
            WuBuBeam *e = &expansions[pick];
            if (e->finished) {
                if (n_done < bw) {
                    memcpy(done[n_done].tokens, e->tokens, (size_t)e->len * sizeof(uint32_t));
                    done[n_done].len = e->len;
                    done[n_done].score = e->score;
                    done[n_done].finished = 1u;
                    n_done++;
                }
            } else {
                memcpy(next[n_next].tokens, e->tokens, (size_t)e->len * sizeof(uint32_t));
                next[n_next].len = e->len;
                next[n_next].score = e->score;
                next[n_next].finished = 0u;
                n_next++;
            }
        }
        for (uint32_t i = 0; i < n_next; i++) {
            WuBuBeam tmp = cur[i];
            cur[i] = next[i];
            next[i] = tmp;
        }
        n_cur = n_next;
        if (n_cur == 0u) {
            break;
        }
    }

    double best_norm = -INFINITY;
    WuBuBeam *best = NULL;
    for (uint32_t i = 0; i < n_done; i++) {
        double lp = cfg->length_penalty;
        double norm = done[i].score / pow((double)done[i].len, lp);
        if (norm > best_norm) {
            best_norm = norm;
            best = &done[i];
        }
    }
    for (uint32_t i = 0; i < n_cur; i++) {
        double lp = cfg->length_penalty;
        double norm = cur[i].score / pow((double)cur[i].len, lp);
        if (norm > best_norm) {
            best_norm = norm;
            best = &cur[i];
        }
    }
    if (!best) {
        goto fail;
    }
    uint32_t out_n = best->len < out_cap ? best->len : out_cap;
    memcpy(out_seq, best->tokens, (size_t)out_n * sizeof(uint32_t));
    *out_len = out_n;
    if (out_score) {
        *out_score = best_norm;
    }

    for (uint32_t i = 0; i < bw; i++) {
        free(cur[i].tokens);
        free(next[i].tokens);
    }
    for (uint32_t i = 0; i <= bw; i++) {
        free(done[i].tokens);
    }
    for (size_t i = 0; i < n_exp; i++) {
        free(expansions[i].tokens);
    }
    free(cur);
    free(next);
    free(done);
    free(expansions);
    free(logits);
    free(probs);
    free(ctx_seq);
    return 0;

fail:
    if (cur) {
        for (uint32_t i = 0; i < bw; i++) {
            free(cur[i].tokens);
        }
    }
    if (next) {
        for (uint32_t i = 0; i < bw; i++) {
            free(next[i].tokens);
        }
    }
    if (done) {
        for (uint32_t i = 0; i <= bw; i++) {
            free(done[i].tokens);
        }
    }
    if (expansions) {
        size_t n_exp = (size_t)bw * (size_t)vocab;
        for (size_t i = 0; i < n_exp; i++) {
            free(expansions[i].tokens);
        }
    }
    free(cur);
    free(next);
    free(done);
    free(expansions);
    free(logits);
    free(probs);
    free(ctx_seq);
    return -1;
}

/* ---- Hyperbolic geometry helpers (defined here, used by MCTS/rerank) --- */

static double wubu_dot(const float *a, const float *b, uint32_t dim)
{
    double acc = 0.0;
    for (uint32_t i = 0; i < dim; i++) {
        acc += (double)a[i] * (double)b[i];
    }
    return acc;
}

double wubu_poincare_inner(const float *a, const float *b, uint32_t dim)
{
    return wubu_dot(a, b, dim);
}

double wubu_poincare_norm(const float *x, uint32_t dim)
{
    return sqrt(wubu_dot(x, x, dim));
}

int wubu_poincare_exp0(const float *tangent, uint32_t dim, float curvature, float *out)
{
    if (!tangent || !out || dim == 0u || !(curvature > 0.0f) || !isfinite(curvature)) {
        return -1;
    }
    double c = (double)curvature;
    double sqrt_c = sqrt(c);
    double n = wubu_poincare_norm(tangent, dim);
    if (!(n > 0.0)) {
        for (uint32_t i = 0; i < dim; i++) {
            out[i] = 0.0f;
        }
        return 0;
    }
    double r = sqrt_c * n;
    double factor;
    if (r > 1.0e-8) {
        factor = tanh(r * 0.5) / r;
    } else {
        factor = 0.5;
    }
    for (uint32_t i = 0; i < dim; i++) {
        out[i] = (float)((double)tangent[i] * factor);
    }
    return 0;
}

int wubu_poincare_log0(const float *point, uint32_t dim, float curvature, float *out)
{
    if (!point || !out || dim == 0u || !(curvature > 0.0f) || !isfinite(curvature)) {
        return -1;
    }
    double c = (double)curvature;
    double sqrt_c = sqrt(c);
    double n = wubu_poincare_norm(point, dim);
    if (!(n > 0.0)) {
        for (uint32_t i = 0; i < dim; i++) {
            out[i] = 0.0f;
        }
        return 0;
    }
    double r = sqrt_c * n;
    double max_r = 1.0 - 1.0e-12;
    if (r >= max_r) {
        /* Project onto the interior of the ball before taking artanh. */
        double scale = max_r / r;
        double factor = 2.0 * atanh(max_r) / max_r;
        for (uint32_t i = 0; i < dim; i++) {
            out[i] = (float)((double)point[i] * scale * factor);
        }
        return 0;
    }
    double factor = (r > 1.0e-12) ? (2.0 * atanh(r) / r) : 2.0;
    for (uint32_t i = 0; i < dim; i++) {
        out[i] = (float)((double)point[i] * factor);
    }
    return 0;
}

int wubu_poincare_mobius_add(const float *a, const float *b, uint32_t dim,
                             float curvature, float *out)
{
    if (!a || !b || !out || dim == 0u || !(curvature > 0.0f) || !isfinite(curvature)) {
        return -1;
    }
    double c = (double)curvature;
    double ab = wubu_dot(a, b, dim);
    double aa = wubu_dot(a, a, dim);
    double bb = wubu_dot(b, b, dim);
    double denom = 1.0 + 2.0 * c * ab + c * c * aa * bb;
    if (fabs(denom) < 1.0e-18) {
        return -1;
    }
    double ca = (1.0 + 2.0 * c * ab + c * bb) / denom;
    double cb = (1.0 - c * aa) / denom;
    for (uint32_t i = 0; i < dim; i++) {
        out[i] = (float)(ca * (double)a[i] + cb * (double)b[i]);
    }
    return 0;
}

int wubu_poincare_distance(const float *a, const float *b, uint32_t dim,
                           float curvature, double *out)
{
    if (!a || !b || !out || dim == 0u || !(curvature > 0.0f) || !isfinite(curvature)) {
        return -1;
    }
    float *neg_a = (float *)malloc((size_t)dim * sizeof(float));
    float *diff = (float *)malloc((size_t)dim * sizeof(float));
    if (!neg_a || !diff) {
        free(neg_a);
        free(diff);
        return -1;
    }
    for (uint32_t i = 0; i < dim; i++) {
        neg_a[i] = -a[i];
    }
    int rc = wubu_poincare_mobius_add(neg_a, b, dim, curvature, diff);
    if (rc == 0) {
        double c = (double)curvature;
        double sqrt_c = sqrt(c);
        double n = wubu_poincare_norm(diff, dim);
        double r = sqrt_c * n;
        double max_r = 1.0 - 1.0e-12;
        if (r >= max_r) {
            r = max_r;
        }
        *out = (r > 1.0e-12) ? (2.0 * atanh(r) / sqrt_c) : 0.0;
    }
    free(neg_a);
    free(diff);
    return rc;
}

int wubu_poincare_frechet_mean(const float *points, uint32_t n_points, uint32_t dim,
                               float curvature, uint32_t max_iters, float step,
                               float *mean_out)
{
    if (!points || !mean_out || n_points == 0u || dim == 0u ||
        !(curvature > 0.0f) || !isfinite(curvature) ||
        !(step > 0.0f) || max_iters == 0u) {
        return -1;
    }
    double c = (double)curvature;
    float *mean = (float *)calloc(dim, sizeof(float));
    float *grad = (float *)calloc(dim, sizeof(float));
    float *neg_mean = (float *)malloc((size_t)dim * sizeof(float));
    float *shifted = (float *)malloc((size_t)dim * sizeof(float));
    float *logv = (float *)malloc((size_t)dim * sizeof(float));
    float *scaled = (float *)malloc((size_t)dim * sizeof(float));
    float *u = (float *)malloc((size_t)dim * sizeof(float));
    float *mean_new = (float *)malloc((size_t)dim * sizeof(float));
    if (!mean || !grad || !neg_mean || !shifted || !logv || !scaled || !u || !mean_new) {
        free(mean);
        free(grad);
        free(neg_mean);
        free(shifted);
        free(logv);
        free(scaled);
        free(u);
        free(mean_new);
        return -1;
    }

    int rc = -1;
    for (uint32_t it = 0; it < max_iters; it++) {
        for (uint32_t d = 0; d < dim; d++) {
            grad[d] = 0.0f;
            neg_mean[d] = -mean[d];
        }
        double norm_mean = wubu_poincare_norm(mean, dim);
        double lambda = 2.0 / (1.0 - c * norm_mean * norm_mean);
        double inv_lambda = 1.0 / lambda;      /* == (1 - c||m||^2) / 2 */
        double exp_scale = lambda * 0.5;       /* == 1 / (1 - c||m||^2) */
        for (uint32_t p = 0; p < n_points; p++) {
            const float *x = points + (size_t)p * (size_t)dim;
            if (wubu_poincare_mobius_add(neg_mean, x, dim, curvature, shifted) != 0) {
                goto done;
            }
            if (wubu_poincare_log0(shifted, dim, curvature, logv) != 0) {
                goto done;
            }
            for (uint32_t d = 0; d < dim; d++) {
                grad[d] += (float)((double)logv[d] * 2.0 * inv_lambda);
            }
        }
        double gnorm = 0.0;
        for (uint32_t d = 0; d < dim; d++) {
            grad[d] = (float)((double)grad[d] / (double)n_points);
            gnorm += (double)grad[d] * (double)grad[d];
        }
        gnorm = sqrt(gnorm);
        if (gnorm < 1.0e-10) {
            break;
        }
        for (uint32_t d = 0; d < dim; d++) {
            scaled[d] = (float)((double)grad[d] * (double)step * exp_scale);
        }
        if (wubu_poincare_exp0(scaled, dim, curvature, u) != 0) {
            goto done;
        }
        if (wubu_poincare_mobius_add(mean, u, dim, curvature, mean_new) != 0) {
            goto done;
        }
        memcpy(mean, mean_new, (size_t)dim * sizeof(float));
    }
    memcpy(mean_out, mean, (size_t)dim * sizeof(float));
    rc = 0;

done:
    free(mean);
    free(grad);
    free(neg_mean);
    free(shifted);
    free(logv);
    free(scaled);
    free(u);
    free(mean_new);
    return rc;
}

/* ---- Hyperbolic MCTS ---------------------------------------------------- */

typedef struct {
    uint32_t parent;
    uint32_t action;
    uint32_t depth;
    uint32_t visits;
    double value_sum;
    uint32_t n_children;
    uint32_t *children;
    float point[2];
} WuBuMctsNode;

static int wubu_mcts_ucb_select(const WuBuMctsNode *nodes, uint32_t node_idx,
                                float exploration, float curvature)
{
    const WuBuMctsNode *node = &nodes[node_idx];
    uint32_t best = 0u;
    double best_score = -INFINITY;
    double log_parent = log((double)node->visits + 1.0);
    for (uint32_t i = 0; i < node->n_children; i++) {
        uint32_t cid = node->children[i];
        const WuBuMctsNode *child = &nodes[cid];
        double q = child->visits > 0u ? child->value_sum / (double)child->visits : 0.0;
        double dist = 0.0;
        (void)wubu_poincare_distance(node->point, child->point, 2u, curvature, &dist);
        double explore = (child->visits > 0u)
            ? (double)exploration * sqrt(log_parent / (double)child->visits) * (1.0 + dist)
            : 1.0e9;
        double score = q + explore;
        if (score > best_score) {
            best_score = score;
            best = i;
        }
    }
    return (int)best;
}

int wubu_hyperbolic_mcts(const WuBuMctsConfig *cfg,
                         WuBuMctsRewardFn reward_fn, void *ctx,
                         uint32_t *best_actions, uint32_t *best_len,
                         float *best_reward, WuBuMctsStats *stats)
{
    if (!cfg || !reward_fn || !best_actions || !best_len || cfg->n_actions == 0u ||
        cfg->max_depth == 0u || cfg->n_sims == 0u || !(cfg->curvature > 0.0f)) {
        return -1;
    }
    uint32_t max_nodes = 1u + cfg->n_sims * cfg->max_depth;
    WuBuMctsNode *nodes = (WuBuMctsNode *)calloc(max_nodes, sizeof(WuBuMctsNode));
    float *action_points = (float *)calloc((size_t)cfg->n_actions * 2u, sizeof(float));
    uint32_t *path = (uint32_t *)calloc(cfg->max_depth + 1u, sizeof(uint32_t));
    if (!nodes || !action_points || !path) {
        free(nodes);
        free(action_points);
        free(path);
        return -1;
    }

    for (uint32_t a = 0; a < cfg->n_actions; a++) {
        double angle = 2.0 * 3.14159265358979323846 * (double)a / (double)cfg->n_actions;
        double radius = tanh(0.5 * (double)(a + 1u) / (double)cfg->n_actions);
        action_points[a * 2u] = (float)(radius * cos(angle));
        action_points[a * 2u + 1u] = (float)(radius * sin(angle));
    }

    nodes[0].parent = UINT32_MAX;
    nodes[0].action = UINT32_MAX;
    nodes[0].depth = 0u;
    nodes[0].point[0] = 0.0f;
    nodes[0].point[1] = 0.0f;
    uint32_t n_nodes = 1u;

    WuBuFlexRng rng;
    wubu_flex_rng_seed(&rng, cfg->seed);
    float global_best = -INFINITY;
    uint32_t global_best_len = 0u;

    for (uint32_t sim = 0; sim < cfg->n_sims; sim++) {
        uint32_t path_len = 0u;
        uint32_t node_idx = 0u;
        uint32_t depth = 0u;

        while (depth < cfg->max_depth) {
            WuBuMctsNode *node = &nodes[node_idx];
            if (node->n_children < cfg->n_actions) {
                if (n_nodes >= max_nodes) {
                    break;
                }
                uint32_t action = node->n_children;
                uint32_t cid = n_nodes++;
                WuBuMctsNode *child = &nodes[cid];
                child->parent = node_idx;
                child->action = action;
                child->depth = depth + 1u;
                child->visits = 0u;
                child->value_sum = 0.0;
                child->n_children = 0u;
                child->children = NULL;
                if (wubu_poincare_mobius_add(node->point, &action_points[action * 2u],
                                             2u, cfg->curvature, child->point) != 0) {
                    child->point[0] = node->point[0];
                    child->point[1] = node->point[1];
                }
                if (!node->children) {
                    node->children = (uint32_t *)malloc((size_t)cfg->n_actions * sizeof(uint32_t));
                    if (!node->children) {
                        goto fail;
                    }
                }
                node->children[node->n_children++] = cid;
                path[path_len++] = action;
                node_idx = cid;
                depth++;
                break;
            }
            int sel = wubu_mcts_ucb_select(nodes, node_idx, cfg->exploration, cfg->curvature);
            if (sel < 0) {
                break;
            }
            uint32_t cid = nodes[node_idx].children[(uint32_t)sel];
            path[path_len++] = nodes[cid].action;
            node_idx = cid;
            depth++;
        }
        /* Random rollout to max_depth, keeping the path consistent. */
        uint32_t rollout_len = depth;
        for (uint32_t d = depth; d < cfg->max_depth; d++) {
            uint32_t action = wubu_flex_rng_u32(&rng) % cfg->n_actions;
            path[rollout_len++] = action;
        }
        float reward = reward_fn(path, rollout_len, ctx);
        if (reward > global_best) {
            global_best = reward;
            global_best_len = rollout_len;
            for (uint32_t k = 0; k < rollout_len; k++) {
                best_actions[k] = path[k];
            }
        }
        /* Backpropagation along the selected tree path. */
        uint32_t bp = node_idx;
        for (uint32_t back = 0; back < depth; back++) {
            nodes[bp].visits++;
            nodes[bp].value_sum += (double)reward;
            uint32_t parent = nodes[bp].parent;
            if (parent == UINT32_MAX) {
                break;
            }
            bp = parent;
        }
        nodes[0].visits++;
        nodes[0].value_sum += (double)reward;
    }

    double radius_sum = 0.0;
    for (uint32_t i = 1u; i < n_nodes; i++) {
        radius_sum += wubu_poincare_norm(nodes[i].point, 2u);
    }
    *best_len = global_best_len;
    if (best_reward) {
        *best_reward = global_best;
    }
    if (stats) {
        stats->simulations = cfg->n_sims;
        stats->nodes_allocated = n_nodes;
        stats->best_reward = global_best;
        stats->best_depth = global_best_len;
        stats->mean_hyperbolic_radius = n_nodes > 1u ? radius_sum / (double)(n_nodes - 1u) : 0.0;
    }

    for (uint32_t i = 0; i < n_nodes; i++) {
        free(nodes[i].children);
    }
    free(nodes);
    free(action_points);
    free(path);
    return 0;

fail:
    for (uint32_t i = 0; i < n_nodes; i++) {
        free(nodes[i].children);
    }
    free(nodes);
    free(action_points);
    free(path);
    return -1;
}

/* ---- Geodesic reranking and Best-of-N consensus ------------------------ */

void wubu_geo_config_default(WuBuGeoConfig *cfg)
{
    if (!cfg) {
        return;
    }
    cfg->curvature = 1.0f;
    cfg->tangent_beta = 0.5f;
    cfg->distance_weight = 1.0f;
    cfg->base_weight = 0.1f;
}

typedef struct {
    double score;
    uint32_t idx;
} WuBuRankPair;

static int wubu_rank_desc(const void *pa, const void *pb)
{
    const WuBuRankPair *a = (const WuBuRankPair *)pa;
    const WuBuRankPair *b = (const WuBuRankPair *)pb;
    if (a->score > b->score) {
        return -1;
    }
    if (a->score < b->score) {
        return 1;
    }
    return (a->idx < b->idx) ? -1 : (a->idx > b->idx ? 1 : 0);
}

int wubu_geodesic_rerank(const float *query, const float *candidates,
                         const float *base_scores, uint32_t n_candidates,
                         uint32_t dim, const WuBuGeoConfig *cfg,
                         uint32_t *order_out, float *scores_out)
{
    if (!query || !candidates || !order_out || n_candidates == 0u || dim == 0u ||
        !cfg || !(cfg->curvature > 0.0f)) {
        return -1;
    }
    float *q_scaled = (float *)malloc((size_t)dim * sizeof(float));
    float *q_ball = (float *)malloc((size_t)dim * sizeof(float));
    float *c_scaled = (float *)malloc((size_t)dim * sizeof(float));
    float *c_ball = (float *)malloc((size_t)dim * sizeof(float));
    WuBuRankPair *pairs = (WuBuRankPair *)malloc((size_t)n_candidates * sizeof(WuBuRankPair));
    if (!q_scaled || !q_ball || !c_scaled || !c_ball || !pairs) {
        free(q_scaled);
        free(q_ball);
        free(c_scaled);
        free(c_ball);
        free(pairs);
        return -1;
    }
    for (uint32_t d = 0; d < dim; d++) {
        q_scaled[d] = (float)((double)query[d] * (double)cfg->tangent_beta);
    }
    if (wubu_poincare_exp0(q_scaled, dim, cfg->curvature, q_ball) != 0) {
        goto fail;
    }
    for (uint32_t c = 0; c < n_candidates; c++) {
        const float *cand = candidates + (size_t)c * (size_t)dim;
        for (uint32_t d = 0; d < dim; d++) {
            c_scaled[d] = (float)((double)cand[d] * (double)cfg->tangent_beta);
        }
        if (wubu_poincare_exp0(c_scaled, dim, cfg->curvature, c_ball) != 0) {
            goto fail;
        }
        double dist = 0.0;
        if (wubu_poincare_distance(q_ball, c_ball, dim, cfg->curvature, &dist) != 0) {
            goto fail;
        }
        double base = base_scores ? (double)base_scores[c] : 0.0;
        double score = (double)cfg->base_weight * base - (double)cfg->distance_weight * dist;
        pairs[c].score = score;
        pairs[c].idx = c;
    }
    qsort(pairs, n_candidates, sizeof(WuBuRankPair), wubu_rank_desc);
    for (uint32_t i = 0; i < n_candidates; i++) {
        order_out[i] = pairs[i].idx;
        if (scores_out) {
            scores_out[i] = (float)pairs[i].score;
        }
    }
    free(q_scaled);
    free(q_ball);
    free(c_scaled);
    free(c_ball);
    free(pairs);
    return 0;

fail:
    free(q_scaled);
    free(q_ball);
    free(c_scaled);
    free(c_ball);
    free(pairs);
    return -1;
}

int wubu_best_of_n_consensus(const float *candidates, const float *scores,
                             uint32_t n_candidates, uint32_t dim,
                             const WuBuGeoConfig *geo, const WuBuConsensusConfig *cfg,
                             WuBuConsensusResult *result)
{
    if (!candidates || !scores || !geo || !cfg || !result || n_candidates == 0u ||
        dim == 0u || !(geo->curvature > 0.0f)) {
        return -1;
    }
    float *ball = (float *)malloc((size_t)n_candidates * (size_t)dim * sizeof(float));
    float *scaled = (float *)malloc((size_t)dim * sizeof(float));
    float *mean = (float *)malloc((size_t)dim * sizeof(float));
    if (!ball || !scaled || !mean) {
        free(ball);
        free(scaled);
        free(mean);
        return -1;
    }
    for (uint32_t c = 0; c < n_candidates; c++) {
        const float *v = candidates + (size_t)c * (size_t)dim;
        for (uint32_t d = 0; d < dim; d++) {
            scaled[d] = (float)((double)v[d] * (double)geo->tangent_beta);
        }
        if (wubu_poincare_exp0(scaled, dim, geo->curvature,
                               ball + (size_t)c * (size_t)dim) != 0) {
            free(ball);
            free(scaled);
            free(mean);
            return -1;
        }
    }
    if (wubu_poincare_frechet_mean(ball, n_candidates, dim, geo->curvature,
                                   cfg->max_iters, cfg->step, mean) != 0) {
        free(ball);
        free(scaled);
        free(mean);
        return -1;
    }
    double best_combined = -INFINITY;
    uint32_t best_idx = 0u;
    double best_dist = 0.0;
    for (uint32_t c = 0; c < n_candidates; c++) {
        double dist = 0.0;
        (void)wubu_poincare_distance(ball + (size_t)c * (size_t)dim, mean, dim,
                                     geo->curvature, &dist);
        double combined = (double)geo->base_weight * (double)scores[c] -
                          (double)geo->distance_weight * dist;
        if (combined > best_combined) {
            best_combined = combined;
            best_idx = c;
            best_dist = dist;
        }
    }
    result->best_index = best_idx;
    result->best_combined = (float)best_combined;
    result->best_score = scores[best_idx];
    result->best_distance = best_dist;
    result->n_candidates = n_candidates;
    free(ball);
    free(scaled);
    free(mean);
    return 0;
}

/* ======================================================================== */
/* 8. CanvasGPT 2D spatial page editing                                     */
/* ======================================================================== */

int wubu_flex_canvas_init(WuBuCanvas2D *c, uint32_t width, uint32_t height, uint32_t vocab)
{
    if (!c || width == 0u || height == 0u || vocab == 0u) {
        return -1;
    }
    uint64_t total = (uint64_t)width * (uint64_t)height;
    if (total > (uint64_t)(SIZE_MAX / sizeof(uint32_t))) {
        return -1;
    }
    memset(c, 0, sizeof(*c));
    c->cells = (uint32_t *)calloc((size_t)total, sizeof(uint32_t));
    if (!c->cells) {
        return -1;
    }
    c->width = width;
    c->height = height;
    c->vocab = vocab;
    c->cursor_x = 0u;
    c->cursor_y = 0u;
    return 0;
}

void wubu_flex_canvas_free(WuBuCanvas2D *c)
{
    if (!c) {
        return;
    }
    free(c->cells);
    c->cells = NULL;
    c->width = 0u;
    c->height = 0u;
    c->vocab = 0u;
}

int wubu_flex_canvas_get_patch(const WuBuCanvas2D *c, uint32_t x, uint32_t y,
                          uint32_t w, uint32_t h, uint32_t *out)
{
    if (!c || !c->cells || !out || w == 0u || h == 0u ||
        x > c->width || y > c->height || w > c->width - x || h > c->height - y) {
        return -1;
    }
    for (uint32_t row = 0; row < h; row++) {
        for (uint32_t col = 0; col < w; col++) {
            out[row * w + col] = c->cells[(size_t)(y + row) * c->width + (x + col)];
        }
    }
    return 0;
}

int wubu_flex_canvas_put_patch(WuBuCanvas2D *c, uint32_t x, uint32_t y,
                          uint32_t w, uint32_t h, const uint32_t *patch)
{
    if (!c || !c->cells || !patch || w == 0u || h == 0u ||
        x > c->width || y > c->height || w > c->width - x || h > c->height - y) {
        return -1;
    }
    for (uint32_t row = 0; row < h; row++) {
        for (uint32_t col = 0; col < w; col++) {
            uint32_t v = patch[row * w + col];
            if (v >= c->vocab) {
                return -1;
            }
            c->cells[(size_t)(y + row) * c->width + (x + col)] = v;
        }
    }
    c->cursor_x = x;
    c->cursor_y = y;
    return 0;
}

int wubu_flex_canvas_apply(WuBuCanvas2D *c, const WuBuCanvasOpDesc *op)
{
    if (!c || !c->cells || !op) {
        return -1;
    }
    switch (op->op) {
    case WUBU_CANVAS_OP_PUT:
        if (op->x >= c->width || op->y >= c->height || op->token >= c->vocab) {
            return -1;
        }
        c->cells[(size_t)op->y * c->width + op->x] = op->token;
        c->cursor_x = op->x;
        c->cursor_y = op->y;
        return 0;
    case WUBU_CANVAS_OP_ERASE:
        if (op->x >= c->width || op->y >= c->height) {
            return -1;
        }
        c->cells[(size_t)op->y * c->width + op->x] = 0u;
        c->cursor_x = op->x;
        c->cursor_y = op->y;
        return 0;
    case WUBU_CANVAS_OP_FILL_ROW:
        if (op->y >= c->height || op->x >= c->width || op->token >= c->vocab) {
            return -1;
        }
        for (uint32_t i = 0; i < op->w && op->x + i < c->width; i++) {
            c->cells[(size_t)op->y * c->width + op->x + i] = op->token;
        }
        c->cursor_x = op->x;
        c->cursor_y = op->y;
        return 0;
    case WUBU_CANVAS_OP_COPY: {
        if (op->w == 0u || op->h == 0u ||
            op->src_x > c->width || op->src_y > c->height ||
            op->w > c->width - op->src_x || op->h > c->height - op->src_y ||
            op->x > c->width || op->y > c->height ||
            op->w > c->width - op->x || op->h > c->height - op->y) {
            return -1;
        }
        uint32_t *tmp = (uint32_t *)malloc((size_t)op->w * (size_t)op->h * sizeof(uint32_t));
        if (!tmp) {
            return -1;
        }
        for (uint32_t row = 0; row < op->h; row++) {
            for (uint32_t col = 0; col < op->w; col++) {
                tmp[row * op->w + col] =
                    c->cells[(size_t)(op->src_y + row) * c->width + (op->src_x + col)];
            }
        }
        for (uint32_t row = 0; row < op->h; row++) {
            for (uint32_t col = 0; col < op->w; col++) {
                c->cells[(size_t)(op->y + row) * c->width + (op->x + col)] =
                    tmp[row * op->w + col];
            }
        }
        free(tmp);
        c->cursor_x = op->x;
        c->cursor_y = op->y;
        return 0;
    }
    case WUBU_CANVAS_OP_MOVE_CURSOR: {
        int64_t nx = (int64_t)c->cursor_x + (int64_t)op->dx;
        int64_t ny = (int64_t)c->cursor_y + (int64_t)op->dy;
        if (nx < 0) {
            nx = 0;
        }
        if (ny < 0) {
            ny = 0;
        }
        if (nx >= (int64_t)c->width) {
            nx = (int64_t)c->width - 1;
        }
        if (ny >= (int64_t)c->height) {
            ny = (int64_t)c->height - 1;
        }
        c->cursor_x = (uint32_t)nx;
        c->cursor_y = (uint32_t)ny;
        return 0;
    }
    default:
        return -1;
    }
}

uint64_t wubu_flex_canvas_hash(const WuBuCanvas2D *c)
{
    if (!c || !c->cells) {
        return 0u;
    }
    uint64_t h = 1469598103934665603ULL;
    const uint8_t *meta = (const uint8_t *)&c->width;
    for (size_t i = 0; i < sizeof(c->width); i++) {
        h ^= (uint64_t)meta[i];
        h *= 1099511628211ULL;
    }
    meta = (const uint8_t *)&c->height;
    for (size_t i = 0; i < sizeof(c->height); i++) {
        h ^= (uint64_t)meta[i];
        h *= 1099511628211ULL;
    }
    size_t total = (size_t)c->width * (size_t)c->height;
    for (size_t i = 0; i < total; i++) {
        uint32_t v = c->cells[i];
        for (size_t b = 0; b < sizeof(v); b++) {
            h ^= (uint64_t)((v >> (8u * b)) & 0xFFu);
            h *= 1099511628211ULL;
        }
    }
    return h;
}

/* ======================================================================== */
/* 9. Omni multimodal unified I/O dispatcher                                */
/* ======================================================================== */

static uint64_t wubu_fnv1a_tokens(const uint32_t *tokens, uint32_t n_tokens)
{
    uint64_t h = 1469598103934665603ULL;
    for (uint32_t i = 0; i < n_tokens; i++) {
        uint32_t v = tokens[i];
        for (size_t b = 0; b < sizeof(v); b++) {
            h ^= (uint64_t)((v >> (8u * b)) & 0xFFu);
            h *= 1099511628211ULL;
        }
    }
    return h;
}

int wubu_omni_dispatcher_init(WuBuOmniDispatcher *d, uint32_t max_tokens)
{
    if (!d) {
        return -1;
    }
    memset(d, 0, sizeof(*d));
    d->max_tokens = max_tokens;
    return 0;
}

int wubu_omni_dispatcher_register(WuBuOmniDispatcher *d, WuBuFlexModality modality,
                                  WuBuOmniHandlerFn fn, void *ctx)
{
    if (!d || !fn || (uint32_t)modality >= (uint32_t)WUBU_FLEX_MOD_COUNT) {
        return -1;
    }
    d->handlers[(uint32_t)modality] = fn;
    d->handler_ctx[(uint32_t)modality] = ctx;
    return 0;
}

int wubu_omni_dispatcher_dispatch(WuBuOmniDispatcher *d, WuBuFlexModality modality,
                                  const void *payload, uint32_t n_bytes,
                                  uint32_t *tokens_out, uint32_t token_cap,
                                  uint32_t *n_tokens_out, WuBuOmniDispatchStats *stats)
{
    if (!d || !tokens_out || !n_tokens_out ||
        (uint32_t)modality >= (uint32_t)WUBU_FLEX_MOD_COUNT) {
        return -1;
    }
    uint32_t midx = (uint32_t)modality;
    WuBuOmniHandlerFn fn = d->handlers[midx];
    if (!fn) {
        return -1;
    }
    uint32_t effective_cap = token_cap;
    if (d->max_tokens > 0u && effective_cap > d->max_tokens) {
        effective_cap = d->max_tokens;
    }
    uint32_t nt = 0u;
    if (fn(d->handler_ctx[midx], payload, n_bytes, tokens_out, effective_cap, &nt) != 0) {
        return -1;
    }
    if (nt > effective_cap) {
        return -1;
    }
    d->dispatch_count[midx]++;
    d->token_count[midx] += nt;
    *n_tokens_out = nt;
    if (stats) {
        stats->modality = modality;
        stats->n_tokens = nt;
        stats->checksum = wubu_fnv1a_tokens(tokens_out, nt);
        double energy = 0.0;
        const uint8_t *bytes = (const uint8_t *)payload;
        if (bytes) {
            for (uint32_t i = 0; i < n_bytes; i++) {
                energy += (double)bytes[i];
            }
        }
        stats->payload_energy = energy;
    }
    return 0;
}

uint32_t wubu_omni_encode_text(const uint8_t *bytes, uint32_t n_bytes, uint32_t *tokens_out)
{
    if (!bytes || !tokens_out) {
        return 0u;
    }
    for (uint32_t i = 0; i < n_bytes; i++) {
        tokens_out[i] = (uint32_t)bytes[i];
    }
    return n_bytes;
}

uint32_t wubu_omni_decode_text(const uint32_t *tokens, uint32_t n_tokens, uint8_t *bytes_out)
{
    if (!tokens || !bytes_out) {
        return 0u;
    }
    for (uint32_t i = 0; i < n_tokens; i++) {
        bytes_out[i] = (uint8_t)(tokens[i] & 0xFFu);
    }
    return n_tokens;
}

uint32_t wubu_omni_encode_zephyr_audio(const float *samples, uint32_t n_samples,
                                       uint32_t quant_levels, uint32_t *tokens_out)
{
    if (!samples || !tokens_out || quant_levels < 2u) {
        return 0u;
    }
    double max_q = (double)(quant_levels - 1u);
    for (uint32_t i = 0; i < n_samples; i++) {
        double s = (double)samples[i];
        if (s < -1.0) {
            s = -1.0;
        }
        if (s > 1.0) {
            s = 1.0;
        }
        double q = (s * 0.5 + 0.5) * max_q;
        if (q < 0.0) {
            q = 0.0;
        }
        if (q > max_q) {
            q = max_q;
        }
        tokens_out[i] = (uint32_t)llround(q);
    }
    return n_samples;
}

uint32_t wubu_omni_decode_zephyr_audio(const uint32_t *tokens, uint32_t n_tokens,
                                       uint32_t quant_levels, float *samples_out)
{
    if (!tokens || !samples_out || quant_levels < 2u) {
        return 0u;
    }
    double max_q = (double)(quant_levels - 1u);
    for (uint32_t i = 0; i < n_tokens; i++) {
        uint32_t q = tokens[i];
        if (q >= quant_levels) {
            q = quant_levels - 1u;
        }
        samples_out[i] = (float)(((double)q / max_q) * 2.0 - 1.0);
    }
    return n_tokens;
}

uint32_t wubu_omni_encode_rgb(const uint8_t *rgb, uint32_t n_pixels, uint32_t *tokens_out)
{
    if (!rgb || !tokens_out) {
        return 0u;
    }
    for (uint32_t i = 0; i < n_pixels; i++) {
        uint32_t r = rgb[i * 3u];
        uint32_t g = rgb[i * 3u + 1u];
        uint32_t b = rgb[i * 3u + 2u];
        tokens_out[i] = (r << 16) | (g << 8) | b;
    }
    return n_pixels;
}

uint32_t wubu_omni_decode_rgb(const uint32_t *tokens, uint32_t n_tokens, uint8_t *rgb_out)
{
    if (!tokens || !rgb_out) {
        return 0u;
    }
    for (uint32_t i = 0; i < n_tokens; i++) {
        uint32_t t = tokens[i];
        rgb_out[i * 3u] = (uint8_t)((t >> 16) & 0xFFu);
        rgb_out[i * 3u + 1u] = (uint8_t)((t >> 8) & 0xFFu);
        rgb_out[i * 3u + 2u] = (uint8_t)(t & 0xFFu);
    }
    return n_tokens;
}

uint32_t wubu_omni_encode_video(const uint8_t *frames, uint32_t n_frames,
                                uint32_t pixels_per_frame, uint32_t *tokens_out)
{
    if (!frames || !tokens_out || n_frames == 0u || pixels_per_frame == 0u) {
        return 0u;
    }
    uint64_t n_pixels = (uint64_t)n_frames * (uint64_t)pixels_per_frame;
    if (n_pixels > (uint64_t)UINT32_MAX) {
        return 0u;
    }
    return wubu_omni_encode_rgb(frames, (uint32_t)n_pixels, tokens_out);
}

/* ======================================================================== */
/* 10. Unified model interface, generation, FIM, and engine dispatcher      */
/* ======================================================================== */

int wubu_flex_generate(const WuBuFlexModel *model,
                       const uint32_t *prompt, uint32_t prompt_len,
                       const WuBuGenConfig *cfg, WuBuFlexRng *rng,
                       uint32_t *out_tokens, uint32_t out_cap,
                       uint32_t *out_len, WuBuGenStats *stats)
{
    if (!model || !model->next_logits || !cfg || !rng || !out_tokens || !out_len ||
        model->vocab == 0u || out_cap == 0u || (prompt_len > 0u && !prompt)) {
        return -1;
    }
    uint32_t max_new = cfg->max_new_tokens;
    if (max_new == 0u) {
        *out_len = 0u;
        return 0;
    }
    if (max_new > out_cap) {
        max_new = out_cap;
    }
    size_t ctx_cap = (size_t)prompt_len + (size_t)max_new + 1u;
    uint32_t *ctx_buf = (uint32_t *)malloc(ctx_cap * sizeof(uint32_t));
    float *logits = (float *)malloc((size_t)model->vocab * sizeof(float));
    if (!ctx_buf || !logits) {
        free(ctx_buf);
        free(logits);
        return -1;
    }
    if (prompt_len > 0u) {
        memcpy(ctx_buf, prompt, (size_t)prompt_len * sizeof(uint32_t));
    }
    uint32_t ctx_len = prompt_len;
    WuBuMirostatState mirostat;
    wubu_mirostat_init(&mirostat, &cfg->sampler);

    if (stats) {
        memset(stats, 0, sizeof(*stats));
        stats->n_prompt = prompt_len;
    }
    double entropy_sum = 0.0;
    double surprise_sum = 0.0;
    uint32_t generated = 0u;

    for (uint32_t step = 0; step < max_new; step++) {
        uint32_t start = 0u;
        uint32_t n_ctx = ctx_len;
        if (model->max_ctx > 0u && n_ctx > model->max_ctx) {
            start = n_ctx - model->max_ctx;
            n_ctx = model->max_ctx;
        }
        if (model->next_logits(model->ctx, ctx_buf + start, n_ctx, logits) != 0) {
            free(ctx_buf);
            free(logits);
            return -1;
        }
        uint32_t tok = 0u;
        WuBuSampleInfo info;
        memset(&info, 0, sizeof(info));
        if (wubu_sample_logits(logits, model->vocab, &cfg->sampler,
                               ctx_buf + start, n_ctx, &mirostat, rng,
                               NULL, &tok, &info) != 0) {
            free(ctx_buf);
            free(logits);
            return -1;
        }
        out_tokens[generated] = tok;
        ctx_buf[ctx_len++] = tok;
        generated++;
        entropy_sum += (double)info.entropy_bits;
        surprise_sum += (double)info.surprise_bits;
        if (cfg->stream_fn) {
            cfg->stream_fn(cfg->stream_ctx, tok, &info);
        }
        if (cfg->has_stop_token && tok == cfg->stop_token) {
            break;
        }
    }

    *out_len = generated;
    if (stats) {
        stats->n_generated = generated;
        stats->total_surprise_bits = surprise_sum;
        stats->mean_entropy_bits = generated > 0u ? entropy_sum / (double)generated : 0.0;
        stats->n_ponder_loops = 0u;
    }
    free(ctx_buf);
    free(logits);
    return 0;
}

static int wubu_generate_constrained_json(const WuBuFlexModel *model,
                                          const uint32_t *prompt, uint32_t prompt_len,
                                          const WuBuGenConfig *cfg, WuBuFlexRng *rng,
                                          uint32_t max_depth,
                                          uint32_t *out_tokens, uint32_t out_cap,
                                          uint32_t *out_len, WuBuGenStats *stats)
{
    if (!model || !model->next_logits || !cfg || !rng || !out_tokens || !out_len ||
        model->vocab == 0u || out_cap == 0u || (prompt_len > 0u && !prompt)) {
        return -1;
    }
    WuBuJsonGrammar grammar;
    if (wubu_json_grammar_init(&grammar, model->vocab, max_depth) != 0) {
        return -1;
    }
    uint32_t max_new = cfg->max_new_tokens;
    if (max_new == 0u || max_new > out_cap) {
        max_new = out_cap;
    }
    size_t ctx_cap = (size_t)prompt_len + (size_t)max_new + 1u;
    uint32_t *ctx_buf = (uint32_t *)malloc(ctx_cap * sizeof(uint32_t));
    float *logits = (float *)malloc((size_t)model->vocab * sizeof(float));
    uint8_t *mask = (uint8_t *)malloc((size_t)model->vocab);
    if (!ctx_buf || !logits || !mask) {
        free(ctx_buf);
        free(logits);
        free(mask);
        wubu_json_grammar_free(&grammar);
        return -1;
    }
    if (prompt_len > 0u) {
        memcpy(ctx_buf, prompt, (size_t)prompt_len * sizeof(uint32_t));
    }
    uint32_t ctx_len = prompt_len;
    WuBuMirostatState mirostat;
    wubu_mirostat_init(&mirostat, &cfg->sampler);
    if (stats) {
        memset(stats, 0, sizeof(*stats));
        stats->n_prompt = prompt_len;
    }
    uint32_t generated = 0u;
    double entropy_sum = 0.0;
    double surprise_sum = 0.0;
    int rc = 0;

    for (uint32_t step = 0; step < max_new && !wubu_json_grammar_done(&grammar); step++) {
        uint32_t start = 0u;
        uint32_t n_ctx = ctx_len;
        if (model->max_ctx > 0u && n_ctx > model->max_ctx) {
            start = n_ctx - model->max_ctx;
            n_ctx = model->max_ctx;
        }
        if (model->next_logits(model->ctx, ctx_buf + start, n_ctx, logits) != 0) {
            rc = -1;
            break;
        }
        if (wubu_json_grammar_mask(&grammar, mask) <= 0) {
            break;
        }
        uint32_t tok = 0u;
        WuBuSampleInfo info;
        memset(&info, 0, sizeof(info));
        if (wubu_sample_logits(logits, model->vocab, &cfg->sampler,
                               ctx_buf + start, n_ctx, &mirostat, rng,
                               mask, &tok, &info) != 0) {
            rc = -1;
            break;
        }
        if (wubu_json_grammar_accept(&grammar, tok) != 0) {
            rc = -1;
            break;
        }
        out_tokens[generated] = tok;
        ctx_buf[ctx_len++] = tok;
        generated++;
        entropy_sum += (double)info.entropy_bits;
        surprise_sum += (double)info.surprise_bits;
        if (cfg->stream_fn) {
            cfg->stream_fn(cfg->stream_ctx, tok, &info);
        }
    }
    *out_len = generated;
    if (stats) {
        stats->n_generated = generated;
        stats->total_surprise_bits = surprise_sum;
        stats->mean_entropy_bits = generated > 0u ? entropy_sum / (double)generated : 0.0;
        stats->n_ponder_loops = 0u;
    }
    free(ctx_buf);
    free(logits);
    free(mask);
    wubu_json_grammar_free(&grammar);
    return rc;
}

int wubu_flex_fim(const WuBuFlexModel *model,
                  const uint32_t *prefix, uint32_t prefix_len,
                  const uint32_t *suffix, uint32_t suffix_len,
                  uint32_t infill_len, const WuBuFimConfig *cfg,
                  uint32_t *out_infill, WuBuFimStats *stats)
{
    if (!model || !model->masked_logits || !cfg || !out_infill || infill_len == 0u ||
        model->vocab == 0u || cfg->mask_token >= model->vocab ||
        (prefix_len > 0u && !prefix) || (suffix_len > 0u && !suffix)) {
        return -1;
    }
    uint64_t seq_len64 = (uint64_t)prefix_len + (uint64_t)infill_len + (uint64_t)suffix_len;
    if (seq_len64 == 0u || seq_len64 > (uint64_t)UINT32_MAX) {
        return -1;
    }
    uint32_t seq_len = (uint32_t)seq_len64;
    uint32_t vocab = model->vocab;

    uint32_t *seq = (uint32_t *)malloc((size_t)seq_len * sizeof(uint32_t));
    uint8_t *masked = (uint8_t *)calloc(seq_len, sizeof(uint8_t));
    uint8_t *next_masked = (uint8_t *)calloc(seq_len, sizeof(uint8_t));
    float *logits = (float *)malloc((size_t)seq_len * (size_t)vocab * sizeof(float));
    float *probs = (float *)malloc((size_t)vocab * sizeof(float));
    uint32_t *cand_pos = (uint32_t *)malloc((size_t)infill_len * sizeof(uint32_t));
    double *cand_conf = (double *)malloc((size_t)infill_len * sizeof(double));
    uint32_t *cand_tok = (uint32_t *)malloc((size_t)infill_len * sizeof(uint32_t));
    if (!seq || !masked || !next_masked || !logits || !probs || !cand_pos ||
        !cand_conf || !cand_tok) {
        free(seq);
        free(masked);
        free(next_masked);
        free(logits);
        free(probs);
        free(cand_pos);
        free(cand_conf);
        free(cand_tok);
        return -1;
    }
    if (prefix_len > 0u) {
        memcpy(seq, prefix, (size_t)prefix_len * sizeof(uint32_t));
    }
    for (uint32_t i = 0; i < infill_len; i++) {
        seq[prefix_len + i] = cfg->mask_token;
        masked[prefix_len + i] = 1u;
    }
    if (suffix_len > 0u) {
        memcpy(seq + prefix_len + infill_len, suffix, (size_t)suffix_len * sizeof(uint32_t));
    }

    uint32_t remaining = infill_len;
    uint32_t steps_used = 0u;
    double conf_sum = 0.0;
    uint32_t conf_count = 0u;

    for (uint32_t step = 0; step < cfg->steps && remaining > 0u; step++) {
        steps_used = step + 1u;
        if (model->masked_logits(model->ctx, seq, seq_len, masked, logits) != 0) {
            goto fail;
        }
        uint32_t n_conf = 0u;
        uint32_t best_pos = 0u;
        uint32_t best_tok = 0u;
        double best_conf = -1.0;
        for (uint32_t pos = 0; pos < seq_len; pos++) {
            if (!masked[pos]) {
                continue;
            }
            const float *row = logits + (size_t)pos * (size_t)vocab;
            uint32_t tok = 0u;
            if (wubu_softmax(row, vocab, 1.0f, probs) != 0 ||
                wubu_argmax(row, vocab, &tok) != 0) {
                continue;
            }
            double conf = (double)probs[tok];
            if (conf > best_conf) {
                best_conf = conf;
                best_pos = pos;
                best_tok = tok;
            }
            if (conf >= (double)cfg->confidence_threshold) {
                cand_pos[n_conf] = pos;
                cand_conf[n_conf] = conf;
                cand_tok[n_conf] = tok;
                n_conf++;
            }
        }
        if (n_conf == 0u) {
            cand_pos[0] = best_pos;
            cand_conf[0] = best_conf;
            cand_tok[0] = best_tok;
            n_conf = 1u;
        }
        memcpy(next_masked, masked, (size_t)seq_len * sizeof(uint8_t));
        for (uint32_t k = 0; k < n_conf; k++) {
            uint32_t pos = cand_pos[k];
            seq[pos] = cand_tok[k];
            next_masked[pos] = 0u;
            remaining--;
            conf_sum += cand_conf[k];
            conf_count++;
        }
        memcpy(masked, next_masked, (size_t)seq_len * sizeof(uint8_t));
    }

    memcpy(out_infill, seq + prefix_len, (size_t)infill_len * sizeof(uint32_t));
    if (stats) {
        stats->steps_used = steps_used;
        stats->filled = infill_len - remaining;
        stats->mean_confidence = conf_count > 0u ? conf_sum / (double)conf_count : 0.0;
    }
    free(seq);
    free(masked);
    free(next_masked);
    free(logits);
    free(probs);
    free(cand_pos);
    free(cand_conf);
    free(cand_tok);
    return remaining == 0u ? 0 : -1;

fail:
    free(seq);
    free(masked);
    free(next_masked);
    free(logits);
    free(probs);
    free(cand_pos);
    free(cand_conf);
    free(cand_tok);
    return -1;
}

static int wubu_valid_tool_name(const char *name)
{
    if (!name || !name[0]) {
        return 0;
    }
    for (size_t i = 0; name[i]; i++) {
        unsigned char c = (unsigned char)name[i];
        int ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                 (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.';
        if (!ok) {
            return 0;
        }
    }
    return 1;
}

int wubu_flex_tool_call(const WuBuFlexModel *model, const char *tool_name,
                        const uint32_t *prompt, uint32_t prompt_len,
                        const WuBuToolCallConfig *cfg, WuBuFlexRng *rng,
                        char *json_out, uint32_t json_cap, uint32_t *json_len,
                        WuBuGenStats *stats)
{
    if (!model || !model->next_logits || !cfg || !rng || !json_out || !json_len ||
        !wubu_valid_tool_name(tool_name) || model->vocab == 0u ||
        (prompt_len > 0u && !prompt)) {
        return -1;
    }
    WuBuJsonGrammar grammar;
    if (wubu_json_grammar_init(&grammar, model->vocab, cfg->max_depth) != 0) {
        return -1;
    }
    int prefix_n = snprintf(json_out, (size_t)json_cap,
                            "{\"tool\":\"%s\",\"arguments\":", tool_name);
    if (prefix_n < 0 || (uint32_t)prefix_n >= json_cap) {
        wubu_json_grammar_free(&grammar);
        return -1;
    }
    uint32_t written = (uint32_t)prefix_n;
    uint32_t max_new = cfg->max_new_tokens;
    uint32_t ctx_cap_len = prompt_len + max_new + 8u;
    uint32_t *ctx_buf = (uint32_t *)malloc((size_t)ctx_cap_len * sizeof(uint32_t));
    float *logits = (float *)malloc((size_t)model->vocab * sizeof(float));
    uint8_t *mask = (uint8_t *)malloc((size_t)model->vocab);
    if (!ctx_buf || !logits || !mask) {
        free(ctx_buf);
        free(logits);
        free(mask);
        wubu_json_grammar_free(&grammar);
        return -1;
    }
    if (prompt_len > 0u) {
        memcpy(ctx_buf, prompt, (size_t)prompt_len * sizeof(uint32_t));
    }
    uint32_t ctx_len = prompt_len;
    WuBuMirostatState mirostat;
    wubu_mirostat_init(&mirostat, &cfg->sampler);
    uint32_t generated = 0u;
    double entropy_sum = 0.0;
    double surprise_sum = 0.0;
    int rc = 0;

    for (uint32_t step = 0; step < max_new && !wubu_json_grammar_done(&grammar); step++) {
        uint32_t start = 0u;
        uint32_t n_ctx = ctx_len;
        if (model->max_ctx > 0u && n_ctx > model->max_ctx) {
            start = n_ctx - model->max_ctx;
            n_ctx = model->max_ctx;
        }
        if (model->next_logits(model->ctx, ctx_buf + start, n_ctx, logits) != 0) {
            rc = -1;
            break;
        }
        if (wubu_json_grammar_mask(&grammar, mask) <= 0) {
            break;
        }
        uint32_t tok = 0u;
        WuBuSampleInfo info;
        memset(&info, 0, sizeof(info));
        if (wubu_sample_logits(logits, model->vocab, &cfg->sampler,
                               ctx_buf + start, n_ctx, &mirostat, rng,
                               mask, &tok, &info) != 0) {
            rc = -1;
            break;
        }
        if (wubu_json_grammar_accept(&grammar, tok) != 0) {
            rc = -1;
            break;
        }
        if (tok > 255u || written + 1u >= json_cap) {
            rc = -1;
            break;
        }
        json_out[written++] = (char)(uint8_t)tok;
        ctx_buf[ctx_len++] = tok;
        generated++;
        entropy_sum += (double)info.entropy_bits;
        surprise_sum += (double)info.surprise_bits;
    }
    if (rc == 0) {
        if (written + 1u >= json_cap) {
            rc = -1;
        } else {
            json_out[written++] = '}';
            json_out[written] = '\0';
        }
    }
    *json_len = written;
    if (stats) {
        memset(stats, 0, sizeof(*stats));
        stats->n_prompt = prompt_len;
        stats->n_generated = generated;
        stats->total_surprise_bits = surprise_sum;
        stats->mean_entropy_bits = generated > 0u ? entropy_sum / (double)generated : 0.0;
    }
    free(ctx_buf);
    free(logits);
    free(mask);
    wubu_json_grammar_free(&grammar);
    return rc;
}

const char *wubu_flex_mode_name(WuBuFlexMode mode)
{
    switch (mode) {
    case WUBU_FLEX_MODE_STREAM_CHAT:        return "stream_chat";
    case WUBU_FLEX_MODE_COMPLETION:         return "completion";
    case WUBU_FLEX_MODE_FIM:                return "fim";
    case WUBU_FLEX_MODE_CANVAS_EDIT:        return "canvas_edit";
    case WUBU_FLEX_MODE_STRUCTURED_JSON:    return "structured_json";
    case WUBU_FLEX_MODE_TOOL_CALL:          return "tool_call";
    case WUBU_FLEX_MODE_GEODESIC_RETRIEVE:  return "geodesic_retrieve";
    case WUBU_FLEX_MODE_OMNI_DISPATCH:      return "omni_dispatch";
    case WUBU_FLEX_MODE_SPECULATIVE:        return "speculative";
    case WUBU_FLEX_MODE_DIFFUSION:          return "diffusion";
    case WUBU_FLEX_MODE_BEAM_SEARCH:        return "beam_search";
    case WUBU_FLEX_MODE_HYPERBOLIC_MCTS:    return "hyperbolic_mcts";
    case WUBU_FLEX_MODE_BEST_OF_N:          return "best_of_n";
    case WUBU_FLEX_MODE_PONDER:             return "ponder";
    default:                                return "unknown";
    }
}

int wubu_flex_engine_init(WuBuFlexEngine *engine, const WuBuFlexModel *model)
{
    if (!engine || !model) {
        return -1;
    }
    memset(engine, 0, sizeof(*engine));
    engine->model = *model;
    wubu_sampler_config_default(&engine->sampler);
    engine->ponder.max_loops = 4u;
    engine->ponder.min_loops = 1u;
    engine->ponder.entropy_tol_bits = 0.5f;
    engine->ponder.delta_tol = 1.0e-3f;
    engine->ponder.hidden_dim = 16u;
    engine->gen.max_new_tokens = 64u;
    engine->gen.sampler = engine->sampler;
    engine->grammar_max_depth = 8u;
    return 0;
}

void wubu_flex_engine_free(WuBuFlexEngine *engine)
{
    if (!engine) {
        return;
    }
    memset(engine, 0, sizeof(*engine));
}

static int wubu_engine_ponder_generate(WuBuFlexEngine *engine,
                                       const uint32_t *prompt, uint32_t prompt_len,
                                       WuBuFlexRng *rng,
                                       uint32_t *out_tokens, uint32_t out_cap,
                                       uint32_t *out_len, WuBuGenStats *stats)
{
    if (!engine->ponder_fn || engine->ponder.hidden_dim == 0u ||
        engine->model.vocab == 0u || out_cap == 0u) {
        return -1;
    }
    uint32_t max_new = engine->gen.max_new_tokens;
    if (max_new == 0u) {
        *out_len = 0u;
        return 0;
    }
    if (max_new > out_cap) {
        max_new = out_cap;
    }
    size_t ctx_cap = (size_t)prompt_len + (size_t)max_new + 1u;
    uint32_t *ctx_buf = (uint32_t *)malloc(ctx_cap * sizeof(uint32_t));
    if (!ctx_buf) {
        return -1;
    }
    if (prompt_len > 0u) {
        memcpy(ctx_buf, prompt, (size_t)prompt_len * sizeof(uint32_t));
    }
    uint32_t ctx_len = prompt_len;
    if (stats) {
        memset(stats, 0, sizeof(*stats));
        stats->n_prompt = prompt_len;
    }
    uint32_t generated = 0u;
    uint32_t total_loops = 0u;
    double entropy_sum = 0.0;

    for (uint32_t step = 0; step < max_new; step++) {
        uint32_t start = 0u;
        uint32_t n_ctx = ctx_len;
        if (engine->model.max_ctx > 0u && n_ctx > engine->model.max_ctx) {
            start = n_ctx - engine->model.max_ctx;
            n_ctx = engine->model.max_ctx;
        }
        uint32_t last_tok = n_ctx > 0u ? ctx_buf[ctx_len - 1u] : 0u;
        uint32_t tok = 0u;
        WuBuPonderStats pstats;
        memset(&pstats, 0, sizeof(pstats));
        if (wubu_ponder_decode(&engine->ponder, last_tok, engine->model.vocab,
                               ctx_buf + start, n_ctx,
                               engine->ponder_fn, engine->ponder_ctx,
                               rng, &tok, &pstats) != 0) {
            free(ctx_buf);
            return -1;
        }
        out_tokens[generated] = tok;
        ctx_buf[ctx_len++] = tok;
        generated++;
        total_loops += pstats.loops_used;
        entropy_sum += (double)pstats.final_entropy_bits;
        if (engine->gen.stream_fn) {
            WuBuSampleInfo info;
            memset(&info, 0, sizeof(info));
            info.token = tok;
            info.entropy_bits = pstats.final_entropy_bits;
            engine->gen.stream_fn(engine->gen.stream_ctx, tok, &info);
        }
        if (engine->gen.has_stop_token && tok == engine->gen.stop_token) {
            break;
        }
    }
    *out_len = generated;
    if (stats) {
        stats->n_generated = generated;
        stats->mean_entropy_bits = generated > 0u ? entropy_sum / (double)generated : 0.0;
        stats->n_ponder_loops = total_loops;
    }
    free(ctx_buf);
    return 0;
}

int wubu_flex_engine_generate(WuBuFlexEngine *engine, WuBuFlexMode mode,
                              const uint32_t *prompt, uint32_t prompt_len,
                              WuBuFlexRng *rng,
                              uint32_t *out_tokens, uint32_t out_cap,
                              uint32_t *out_len, WuBuGenStats *stats)
{
    if (!engine || !rng || !out_tokens || !out_len) {
        return -1;
    }
    switch (mode) {
    case WUBU_FLEX_MODE_STREAM_CHAT:
    case WUBU_FLEX_MODE_COMPLETION:
        return wubu_flex_generate(&engine->model, prompt, prompt_len, &engine->gen,
                                  rng, out_tokens, out_cap, out_len, stats);
    case WUBU_FLEX_MODE_STRUCTURED_JSON:
    case WUBU_FLEX_MODE_TOOL_CALL:
        return wubu_generate_constrained_json(&engine->model, prompt, prompt_len,
                                              &engine->gen, rng, engine->grammar_max_depth,
                                              out_tokens, out_cap, out_len, stats);
    case WUBU_FLEX_MODE_PONDER:
        return wubu_engine_ponder_generate(engine, prompt, prompt_len, rng,
                                           out_tokens, out_cap, out_len, stats);
    default:
        return -1;
    }
}




