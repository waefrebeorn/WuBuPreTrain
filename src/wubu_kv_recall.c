/*
 * wubu_kv_recall.c -- Two-regime long-context KV recall.
 *
 * Composition: a small resident window (last window_tokens tokens) attends
 * locally for every head; a query-key similarity gate derived from the
 * hierarchical pager retrieval distance decides whether the retrieval heads
 * pull topk_pages from the pager and blend their KV into the head readout.
 * Non-retrieval heads never read evicted pages. Corrupt or truncated pages
 * are rejected fail-closed by the CRC32C page reader.
 */
#include "wubu_kv_recall.h"
#include "wubu_kvfs_pager.h"
#include "wubu_kvfs.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#define RECALL_PI 3.14159265358979323846
#define RECALL_GOLDEN 0x9E3779B97F4A7C15ull

typedef struct {
    uint64_t state;
} RecallRng;

static uint64_t recall_rng_next(RecallRng *rng)
{
    uint64_t z = (rng->state += RECALL_GOLDEN);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static double recall_rng_uniform(RecallRng *rng)
{
    return (double)(recall_rng_next(rng) >> 11) *
               (1.0 / 9007199254740992.0) * 2.0 - 1.0;
}

static double recall_now_sec(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double recall_dot(const float *a, const float *b, uint32_t n)
{
    double s = 0.0;
    for (uint32_t i = 0; i < n; i++) s += (double)a[i] * (double)b[i];
    return s;
}

static double recall_norm(const float *a, uint32_t n)
{
    double s = 0.0;
    for (uint32_t i = 0; i < n; i++) s += (double)a[i] * (double)a[i];
    return sqrt(s);
}

bool wubu_kv_recall_cosine(const float *a, const float *b, uint32_t n,
                           double *out)
{
    if (!a || !b || !out || n == 0u) return false;
    double na = recall_norm(a, n);
    double nb = recall_norm(b, n);
    if (!(na > 1e-12) || !(nb > 1e-12) || !isfinite(na) || !isfinite(nb)) {
        *out = 0.0;
        return false;
    }
    double c = recall_dot(a, b, n) / (na * nb);
    if (!isfinite(c)) c = 0.0;
    if (c > 1.0) c = 1.0;
    if (c < -1.0) c = -1.0;
    *out = c;
    return true;
}

static void recall_rand_unit(RecallRng *rng, float *out, uint32_t d)
{
    double s = 0.0;
    for (uint32_t i = 0; i < d; i++) {
        double v = recall_rng_uniform(rng);
        out[i] = (float)v;
        s += v * v;
    }
    double inv = (s > 1e-18) ? 1.0 / sqrt(s) : 0.0;
    for (uint32_t i = 0; i < d; i++) out[i] = (float)((double)out[i] * inv);
}

static void recall_rand_direction(RecallRng *rng, float *out, uint32_t d)
{
    recall_rand_unit(rng, out, d);
}

/* ---------------------------------------------------------------------- */
/* Config                                                                  */
/* ---------------------------------------------------------------------- */

void wubu_kv_recall_default_config(WuBuKvRecallCfg *cfg, uint32_t d_model)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    snprintf(cfg->dir_path, sizeof(cfg->dir_path), "/tmp/wubu_kv_recall");
    cfg->d_model = (d_model > 0u) ? d_model : 16u;
    cfg->n_layers = 1u;
    cfg->page_tokens = 128u;
    cfg->window_tokens = 256u;
    cfg->topk_pages = 1u;
    cfg->n_heads = 4u;
    cfg->retrieval_heads = 3u;
    cfg->curvature = 0.1;
    cfg->score_floor = 0.02;
    cfg->max_bn2 = 0.99;
    cfg->probe_bytes = 1048576u;
    cfg->needles = 9u;
    cfg->depth_buckets = 5u;
    cfg->resident_needles = 2u;
    cfg->needle_span = 64u;
    cfg->heldout_queries = 4u;
    cfg->quant_mode = WUBU_KVFS_PAGER_QUANT_FP16;
    cfg->ram_page_budget = 2u;
    cfg->prefetch_depth = 0u;
    cfg->index_fanout = 8u;
    cfg->search_beam = 4u;
    cfg->haystack_tokens = 0u;
    cfg->seed = 42u;
    cfg->haystack_noise = 0.15;
    cfg->needle_amplitude = 1.5;
    cfg->query_noise = 0.05;
    cfg->blend_weight = 1.0;
    cfg->answer_match_floor = 0.8;
    cfg->bpc_sigma = 0.75;
    cfg->max_depth_gap_pp = 10.0;
    /* Hyperbolic YaRN / NTK-aware positional scaling defaults.  Positional
     * phase weighting is opt-in through pos_phase_weight so synthetic
     * similarity fixtures are not perturbed unless a caller enables it. */
    cfg->rope_base = 10000.0;
    cfg->ntk_scale = 1.0;
    cfg->yarn_scale = 1.0;
    cfg->yarn_extrapolation = 1.0;
    cfg->yarn_beta_fast = 32.0;
    cfg->yarn_beta_slow = 1.0;
    cfg->yarn_orig_ctx = 0u;
    cfg->pos_phase_weight = 0.0;
    /* Salience-preserving retention defaults: pin the single most surprising
     * evicted page and keep every token inside it unless a tighter token
     * budget is configured. */
    cfg->salient_pages = 1u;
    cfg->salient_tokens = 0u;
    cfg->salience_floor = 0.0;
}

int wubu_kv_recall_validate_config(const WuBuKvRecallCfg *cfg)
{
    if (!cfg) return -1;
    if (!cfg->dir_path[0]) return -1;
    if (strlen(cfg->dir_path) > (size_t)(WUBU_KV_RECALL_PATH_MAX - 32u)) return -1;
    if (cfg->d_model == 0u || cfg->n_heads == 0u || cfg->n_layers == 0u) return -1;
    if (cfg->d_model % cfg->n_heads != 0u) return -1;
    if (cfg->retrieval_heads == 0u ||
        cfg->retrieval_heads > cfg->n_heads) return -1;
    if (cfg->page_tokens == 0u || cfg->window_tokens == 0u) return -1;
    if (cfg->topk_pages == 0u) return -1;
    if (cfg->needles == 0u || cfg->depth_buckets == 0u) return -1;
    if (cfg->needle_span == 0u || cfg->needle_span > cfg->page_tokens) return -1;
    if (cfg->probe_bytes == 0u && cfg->haystack_tokens == 0u) return -1;
    if (cfg->quant_mode > WUBU_KVFS_PAGER_QUANT_FP16) return -1;
    if (cfg->ram_page_budget == 0u) return -1;
    if (!isfinite(cfg->curvature) || !(cfg->curvature > 0.0)) return -1;
    if (!isfinite(cfg->score_floor) || cfg->score_floor < 0.0 ||
        cfg->score_floor > 1.0) return -1;
    if (!isfinite(cfg->max_bn2) || !(cfg->max_bn2 > 0.0) ||
        !(cfg->max_bn2 < 1.0)) return -1;
    if (!isfinite(cfg->haystack_noise) || !(cfg->haystack_noise > 0.0)) return -1;
    if (!isfinite(cfg->needle_amplitude) || !(cfg->needle_amplitude > 0.0)) return -1;
    if (!isfinite(cfg->query_noise) || cfg->query_noise < 0.0) return -1;
    if (!isfinite(cfg->blend_weight) || cfg->blend_weight < 0.0 ||
        cfg->blend_weight > 1.0) return -1;
    if (!isfinite(cfg->answer_match_floor) || cfg->answer_match_floor < 0.0 ||
        cfg->answer_match_floor > 1.0) return -1;
    if (!isfinite(cfg->bpc_sigma) || !(cfg->bpc_sigma > 0.0)) return -1;
    if (!isfinite(cfg->max_depth_gap_pp) || cfg->max_depth_gap_pp < 0.0) return -1;
    if (cfg->index_fanout < 2u || cfg->search_beam == 0u) return -1;
    if (!isfinite(cfg->rope_base) || !(cfg->rope_base > 1.0)) return -1;
    if (!isfinite(cfg->ntk_scale) || !(cfg->ntk_scale >= 1.0)) return -1;
    if (!isfinite(cfg->yarn_scale) || !(cfg->yarn_scale >= 1.0)) return -1;
    if (!isfinite(cfg->yarn_extrapolation) || cfg->yarn_extrapolation < 0.0 ||
        cfg->yarn_extrapolation > 1.0) return -1;
    if (!isfinite(cfg->yarn_beta_slow) || cfg->yarn_beta_slow < 0.0) return -1;
    if (!isfinite(cfg->yarn_beta_fast) ||
        cfg->yarn_beta_fast < cfg->yarn_beta_slow) return -1;
    if (!isfinite(cfg->pos_phase_weight) || cfg->pos_phase_weight < 0.0 ||
        cfg->pos_phase_weight > 1.0) return -1;
    if (!isfinite(cfg->salience_floor) || cfg->salience_floor < 0.0 ||
        cfg->salience_floor > 1.0) return -1;
    return 0;
}

/* ---------------------------------------------------------------------- */
/* Gate primitives                                                         */
/* ---------------------------------------------------------------------- */

double wubu_kv_recall_gate_score(double landmark_distance)
{
    if (!isfinite(landmark_distance) || landmark_distance < 0.0) return 0.0;
    double s = exp(-landmark_distance);
    if (!isfinite(s)) return 0.0;
    if (s > 1.0) s = 1.0;
    if (s < 0.0) s = 0.0;
    return s;
}

bool wubu_kv_recall_gate_open(const WuBuKvRecallCfg *cfg,
                              double landmark_distance)
{
    if (!cfg) return false;
    return wubu_kv_recall_gate_score(landmark_distance) >= cfg->score_floor;
}

bool wubu_kv_recall_is_retrieval_head(const WuBuKvRecallCfg *cfg, uint32_t head)
{
    if (!cfg) return false;
    return head < cfg->retrieval_heads;
}

bool wubu_kv_recall_depth_flip_guard(const WuBuKvRecallCfg *cfg,
                                     double depth_gap_pp,
                                     double flip_false_positive_rate)
{
    if (!cfg) return false;
    if (!isfinite(depth_gap_pp) || !isfinite(flip_false_positive_rate)) {
        return false;
    }
    if (depth_gap_pp < 0.0 || flip_false_positive_rate < 0.0) return false;
    return depth_gap_pp <= cfg->max_depth_gap_pp &&
           flip_false_positive_rate <= 0.0;
}

/* ---------------------------------------------------------------------- */
/* Hyperbolic YaRN / NTK-aware positional scaling                          */
/* ---------------------------------------------------------------------- */

double wubu_kv_recall_effective_yarn_scale(const WuBuKvRecallCfg *cfg)
{
    if (!cfg) return 1.0;
    double ys = (isfinite(cfg->yarn_scale) && cfg->yarn_scale > 1.0)
                    ? cfg->yarn_scale : 1.0;
    if (!isfinite(ys) || ys < 1.0) ys = 1.0;
    return ys;
}

/* Base NTK-aware frequency for a rotary dimension pair.  The YaRN ramp
 * interpolates long wavelengths (small `yarn_orig_ctx / wavelength`) and
 * extrapolates the short wavelengths, exactly following the YaRN definition
 * with every threshold supplied through WuBuKvRecallCfg. */
double wubu_kv_recall_rope_frequency(const WuBuKvRecallCfg *cfg,
                                     uint32_t pair, uint32_t pairs)
{
    if (!cfg || pairs == 0u || pair >= pairs) return -1.0;
    if (!isfinite(cfg->rope_base) || !(cfg->rope_base > 1.0)) return -1.0;
    double dimension = 2.0 * (double)pairs;
    double base = pow(cfg->rope_base, -2.0 * (double)pair / dimension);
    if (!isfinite(base) || !(base > 0.0)) return -1.0;

    double exponent = (pairs > 1u) ? (2.0 * (double)pair / (dimension - 2.0))
                                   : 0.0;
    double ntk = (cfg->ntk_scale > 1.0)
                     ? base * pow(cfg->ntk_scale, -exponent)
                     : base;
    if (!isfinite(ntk) || !(ntk > 0.0)) ntk = base;

    double ys = wubu_kv_recall_effective_yarn_scale(cfg);
    if (ys <= 1.0 || cfg->yarn_orig_ctx == 0u) return ntk;

    double wavelength = 2.0 * RECALL_PI / base;
    double ratio = (double)cfg->yarn_orig_ctx / wavelength;
    double span = cfg->yarn_beta_fast - cfg->yarn_beta_slow;
    double gamma = (span > 0.0)
                       ? (ratio - cfg->yarn_beta_slow) / span : 1.0;
    if (gamma < 0.0) gamma = 0.0;
    if (gamma > 1.0) gamma = 1.0;
    double ramp = gamma * cfg->yarn_extrapolation;
    double interpolated = ntk / ys;
    double freq = interpolated * (1.0 - ramp) + ntk * ramp;
    if (!isfinite(freq) || !(freq > 0.0)) return ntk;
    return freq;
}

/* Radial Poincare coordinate of a context position.  Positions are mapped
 * monotonically into the ball interior so the geodesic radial distance grows
 * logarithmically instead of linearly, which is what keeps the rotary phase
 * bounded at 1M context without collapsing local resolution. */
static double recall_hyperbolic_rho(const WuBuKvRecallCfg *cfg, uint64_t pos)
{
    double c = (isfinite(cfg->curvature) && cfg->curvature > 1e-12)
                   ? cfg->curvature : 1e-12;
    double sqrt_c = sqrt(c);
    if (!(sqrt_c > 0.0) || !isfinite(sqrt_c)) sqrt_c = 1.0;
    double orig = (cfg->yarn_orig_ctx > 0u) ? (double)cfg->yarn_orig_ctx
                                             : (double)(cfg->window_tokens > 0u
                                                            ? cfg->window_tokens
                                                            : 1u);
    double u = (double)pos / ((double)pos + orig);
    if (!isfinite(u) || u < 0.0) u = 0.0;
    if (u > 1.0) u = 1.0;
    double cap = (isfinite(cfg->max_bn2) && cfg->max_bn2 > 0.0 &&
                  cfg->max_bn2 < 1.0) ? cfg->max_bn2 : (1.0 - 1e-3);
    double rad = cap * u;
    if (rad >= 1.0) rad = 1.0 - 1e-3;
    double rho = atanh(rad) / sqrt_c;
    if (!isfinite(rho) || rho < 0.0) rho = 0.0;
    return rho;
}

double wubu_kv_recall_hyperbolic_phase(const WuBuKvRecallCfg *cfg,
                                       uint64_t query_pos, uint64_t key_pos,
                                       uint32_t pair, uint32_t pairs)
{
    double freq = wubu_kv_recall_rope_frequency(cfg, pair, pairs);
    if (!(freq > 0.0)) return 0.0;
    double rq = recall_hyperbolic_rho(cfg, query_pos);
    double rk = recall_hyperbolic_rho(cfg, key_pos);
    double phase = (rq - rk) * freq;
    if (!isfinite(phase)) return 0.0;
    return phase;
}

double wubu_kv_recall_position_score(const WuBuKvRecallCfg *cfg,
                                     uint64_t query_pos, uint64_t key_pos,
                                     uint32_t head_dim)
{
    if (!cfg || head_dim < 2u) return 0.0;
    uint32_t pairs = head_dim / 2u;
    double sum = 0.0;
    for (uint32_t j = 0; j < pairs; j++) {
        double phase = wubu_kv_recall_hyperbolic_phase(cfg, query_pos,
                                                       key_pos, j, pairs);
        sum += cos(phase);
    }
    double score = sum / (double)pairs;
    if (!isfinite(score)) return 0.0;
    if (score > 1.0) score = 1.0;
    if (score < -1.0) score = -1.0;
    return score;
}

/* ---------------------------------------------------------------------- */
/* Salience-preserving paged-KV retention                                  */
/* ---------------------------------------------------------------------- */

double wubu_kv_recall_token_salience(const float *k, const float *v,
                                     const float *centroid, uint32_t d)
{
    if (!k || !v || d == 0u) return 0.0;
    double dk = 0.0;
    double nv = 0.0;
    for (uint32_t j = 0; j < d; j++) {
        double kj = (double)k[j];
        double cj = centroid ? (double)centroid[j] : 0.0;
        double diff = kj - cj;
        dk += diff * diff;
        nv += (double)v[j] * (double)v[j];
    }
    double s = sqrt(dk) + sqrt(nv);
    if (!isfinite(s) || s < 0.0) return 0.0;
    return s;
}

typedef struct {
    double   score;
    uint32_t idx;
} RecallSaliencePair;

static int recall_cmp_salience_desc(const void *a, const void *b)
{
    const RecallSaliencePair *x = (const RecallSaliencePair *)a;
    const RecallSaliencePair *y = (const RecallSaliencePair *)b;
    if (x->score < y->score) return 1;
    if (x->score > y->score) return -1;
    return (x->idx > y->idx) - (x->idx < y->idx);
}

static int recall_cmp_u32_asc(const void *a, const void *b)
{
    uint32_t x = *(const uint32_t *)a;
    uint32_t y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

int wubu_kv_recall_retain_tokens(const float *k, const float *v,
                                 uint32_t n_tokens, uint32_t d,
                                 uint32_t budget, uint32_t recent,
                                 uint32_t *out_indices,
                                 uint32_t *out_retained_count)
{
    if (!out_retained_count) return -1;
    *out_retained_count = 0u;
    if (!k || !v || n_tokens == 0u || d == 0u) return -1;
    if (budget == 0u || budget >= n_tokens) {
        for (uint32_t i = 0; i < n_tokens; i++) {
            if (out_indices) out_indices[i] = i;
        }
        *out_retained_count = n_tokens;
        return 0;
    }
    float *centroid = (float *)calloc(d, sizeof(float));
    RecallSaliencePair *pairs = (RecallSaliencePair *)calloc(
        n_tokens, sizeof(RecallSaliencePair));
    uint8_t *keep = (uint8_t *)calloc(n_tokens, sizeof(uint8_t));
    uint32_t *selected = (uint32_t *)calloc(n_tokens, sizeof(uint32_t));
    if (!centroid || !pairs || !keep || !selected) {
        free(centroid);
        free(pairs);
        free(keep);
        free(selected);
        return -2;
    }
    for (uint32_t i = 0; i < n_tokens; i++) {
        for (uint32_t j = 0; j < d; j++) {
            centroid[j] += k[(size_t)i * d + j];
        }
    }
    double inv_n = 1.0 / (double)n_tokens;
    for (uint32_t j = 0; j < d; j++) {
        centroid[j] = (float)((double)centroid[j] * inv_n);
    }
    for (uint32_t i = 0; i < n_tokens; i++) {
        pairs[i].idx = i;
        pairs[i].score = wubu_kv_recall_token_salience(
            k + (size_t)i * d, v + (size_t)i * d, centroid, d);
    }
    qsort(pairs, n_tokens, sizeof(RecallSaliencePair),
          recall_cmp_salience_desc);
    for (uint32_t i = 0; i < budget; i++) keep[pairs[i].idx] = 1u;
    uint32_t tail = (recent < n_tokens) ? recent : n_tokens;
    for (uint32_t i = 0; i < tail; i++) keep[n_tokens - 1u - i] = 1u;
    uint32_t count = 0u;
    for (uint32_t i = 0; i < n_tokens; i++) {
        if (keep[i]) selected[count++] = i;
    }
    qsort(selected, count, sizeof(uint32_t), recall_cmp_u32_asc);
    if (out_indices) {
        for (uint32_t i = 0; i < count; i++) out_indices[i] = selected[i];
    }
    *out_retained_count = count;
    free(centroid);
    free(pairs);
    free(keep);
    free(selected);
    return 0;
}

/* ---------------------------------------------------------------------- */
/* Per-head attention over a contiguous KV candidate set                   */
/* ---------------------------------------------------------------------- */

static void recall_attend_arrays(const float *query, uint32_t head,
                                 uint32_t head_dim, uint32_t d_model,
                                 const float *k, const float *v, uint32_t n,
                                 const double *logit_bias,
                                 double *logits, float *out_head,
                                 uint32_t *out_best_index, bool *out_finite)
{
    const size_t off = (size_t)head * (size_t)head_dim;
    double inv_sqrt = (head_dim > 0u) ? 1.0 / sqrt((double)head_dim) : 1.0;
    double maxl = -DBL_MAX;
    bool finite = true;

    for (uint32_t i = 0; i < n; i++) {
        const float *ki = k + (size_t)i * d_model + off;
        double dot = 0.0;
        for (uint32_t j = 0; j < head_dim; j++) {
            dot += (double)query[off + j] * (double)ki[j];
        }
        double l = dot * inv_sqrt;
        if (logit_bias) l += logit_bias[i];
        if (!isfinite(l)) {
            finite = false;
            l = 0.0;
        }
        logits[i] = l;
        if (l > maxl) maxl = l;
    }

    double sum = 0.0;
    if (n == 0u) {
        if (out_head) {
            for (uint32_t j = 0; j < head_dim; j++) out_head[j] = 0.0f;
        }
        if (out_best_index) *out_best_index = 0u;
        if (out_finite) *out_finite = finite;
        return;
    }
    for (uint32_t i = 0; i < n; i++) {
        double e = exp(logits[i] - maxl);
        if (!isfinite(e)) {
            finite = false;
            e = 0.0;
        }
        logits[i] = e;
        sum += e;
    }
    if (!isfinite(sum) || !(sum > 0.0)) {
        finite = false;
        sum = 1.0;
    }
    double inv_sum = 1.0 / sum;

    if (out_head) {
        for (uint32_t j = 0; j < head_dim; j++) out_head[j] = 0.0f;
    }
    uint32_t best = 0u;
    double best_w = -1.0;
    for (uint32_t i = 0; i < n; i++) {
        double w = logits[i] * inv_sum;
        if (w > best_w) {
            best_w = w;
            best = i;
        }
        if (out_head) {
            const float *vi = v + (size_t)i * d_model + off;
            for (uint32_t j = 0; j < head_dim; j++) {
                double acc = (double)out_head[j] + w * (double)vi[j];
                out_head[j] = isfinite(acc) ? (float)acc : 0.0f;
            }
        }
    }
    if (out_best_index) *out_best_index = best;
    if (out_finite) *out_finite = finite;
}

int wubu_kv_recall_attention(const WuBuKvRecallCfg *cfg, const float *query,
                             const float *window_k, const float *window_v,
                             uint32_t window_tokens, const float *paged_k,
                             const float *paged_v, uint32_t paged_tokens,
                             uint32_t head, float *out_head,
                             uint32_t *out_best_pos, bool *out_finite)
{
    if (!cfg || !query || !window_k || !window_v || !out_head) return -1;
    if (head >= cfg->n_heads) return -1;
    if (window_tokens > UINT32_MAX - paged_tokens) return -1;
    uint32_t total = window_tokens + paged_tokens;
    if (total == 0u) return -1;
    uint32_t d = cfg->d_model;
    uint32_t hd = d / cfg->n_heads;
    float *k = (float *)malloc((size_t)total * d * sizeof(float));
    float *v = (float *)malloc((size_t)total * d * sizeof(float));
    double *logits = (double *)malloc((size_t)total * sizeof(double));
    if (!k || !v || !logits) {
        free(k);
        free(v);
        free(logits);
        return -2;
    }
    if (window_tokens > 0u) {
        memcpy(k, window_k, (size_t)window_tokens * d * sizeof(float));
        memcpy(v, window_v, (size_t)window_tokens * d * sizeof(float));
    }
    if (paged_tokens > 0u && paged_k && paged_v) {
        memcpy(k + (size_t)window_tokens * d, paged_k,
               (size_t)paged_tokens * d * sizeof(float));
        memcpy(v + (size_t)window_tokens * d, paged_v,
               (size_t)paged_tokens * d * sizeof(float));
    }
    uint32_t best = 0u;
    bool finite = true;
    recall_attend_arrays(query, head, hd, d, k, v, total, NULL, logits,
                         out_head, &best, &finite);
    if (out_best_pos) *out_best_pos = best;
    if (out_finite) *out_finite = finite;
    free(k);
    free(v);
    free(logits);
    return 0;
}

/* ---------------------------------------------------------------------- */
/* Fail-closed page reader                                                 */
/* ---------------------------------------------------------------------- */

int wubu_kv_recall_read_page(WuBuKVFSPager *pager, uint32_t layer,
                             uint32_t page_idx, const WuBuKvRecallCfg *cfg,
                             float *out_k, float *out_v, uint32_t *out_count,
                             uint64_t *io_disk_reads, uint64_t *io_bytes)
{
    if (!pager || !cfg || !out_count) return -1;
    bool resident = wubu_kvfs_pager_page_resident(pager, layer, page_idx);
    uint32_t cnt = 0u;
    int rc = wubu_kvfs_pager_read_page(pager, layer, page_idx, out_k, out_v,
                                       &cnt);
    if (rc != 0) return rc;
    if (cnt > cfg->page_tokens) return -1;
    size_t elems = (size_t)cnt * cfg->d_model;
    for (size_t i = 0; i < elems; i++) {
        if (!isfinite(out_k[i]) || !isfinite(out_v[i])) return -1;
    }
    *out_count = cnt;
    if (io_disk_reads && !resident) (*io_disk_reads)++;
    if (io_bytes) {
        /* Exact quantized K/V byte accounting from the page header.  The old
         * FP32 estimate over-counted INT4/INT8/FP16 pages by 2-8x and could
         * not distinguish quant modes. */
        WuBuKVFSPagerPageInfo info;
        memset(&info, 0, sizeof(info));
        uint64_t kv_bytes = 0ull;
        if (wubu_kvfs_pager_page_info(pager, layer, page_idx, &info) == 0 &&
            info.data_bytes >= (uint32_t)(cfg->d_model * sizeof(float))) {
            kv_bytes = (uint64_t)info.data_bytes -
                       (uint64_t)cfg->d_model * sizeof(float);
        } else {
            kv_bytes = (uint64_t)elems * 2u * sizeof(float);
        }
        *io_bytes += kv_bytes;
    }
    return 0;
}

/* ---------------------------------------------------------------------- */
/* Composition context                                                     */
/* ---------------------------------------------------------------------- */

typedef struct {
    WuBuKvRecallCfg cfg;
    WuBuKVFSPager pager;
    bool pager_open;
    uint32_t d_model;
    uint32_t head_dim;
    uint32_t layer;
    uint32_t window_count;
    uint32_t window_start;
    uint64_t total_tokens;
    float *window_k;
    float *window_v;
    float *page_k;
    float *page_v;
    float *cand_k;
    float *cand_v;
    uint32_t *cand_pos;
    uint32_t cand_cap;
    double *logits;
    float *local_out;
    float *paged_out;
    uint32_t *retr_pages;
    float *retr_dists;
    uint32_t *salient_pages;
    uint32_t n_salient;
    uint32_t salient_used;
    double *pos_bias;
    uint32_t *retained_idx;
    uint32_t retained_cap;
    uint64_t tokens_read;
    uint64_t retained_tokens;
    uint64_t retained_kv_bytes;
    uint64_t disk_reads;
    uint64_t page_read_bytes;
    uint64_t page_read_errors;
    uint64_t nan_inf;
    double max_bn2;
} RecallCtx;

static void recall_copy_str(char *dst, size_t cap, const char *src)
{
    if (!dst || cap == 0u) return;
    size_t n = src ? strlen(src) : 0u;
    if (n >= cap) n = cap - 1u;
    if (n > 0u) memcpy(dst, src, n);
    dst[n] = '\0';
}

static void recall_pager_cfg(const WuBuKvRecallCfg *cfg, uint32_t max_ctx,
                             const char *dir, WuBuKVFSPagerConfig *pcfg)
{
    wubu_kvfs_pager_default_config(pcfg, cfg->n_layers, cfg->d_model);
    recall_copy_str(pcfg->dir_path, sizeof(pcfg->dir_path), dir);
    pcfg->page_tokens = cfg->page_tokens;
    pcfg->max_ctx = max_ctx;
    pcfg->ram_page_budget = cfg->ram_page_budget;
    pcfg->prefetch_depth = cfg->prefetch_depth;
    pcfg->quant_mode = cfg->quant_mode;
    pcfg->top_k = cfg->topk_pages;
    pcfg->search_beam = cfg->search_beam;
    pcfg->index_fanout = cfg->index_fanout;
    pcfg->curvature = cfg->curvature;
    pcfg->max_norm2_ratio = cfg->max_bn2;
    pcfg->journal_enabled = false;
    pcfg->sync_on_write = false;
    pcfg->recover_on_open = false;
}

static int recall_ctx_open(RecallCtx *ctx, const WuBuKvRecallCfg *cfg,
                           const char *dir, uint32_t max_ctx,
                           uint32_t window_count, uint32_t window_start,
                           uint64_t total_tokens)
{
    memset(ctx, 0, sizeof(*ctx));
    ctx->cfg = *cfg;
    ctx->d_model = cfg->d_model;
    ctx->head_dim = cfg->d_model / cfg->n_heads;
    ctx->layer = 0u;
    ctx->window_count = window_count;
    ctx->window_start = window_start;
    ctx->total_tokens = total_tokens;
    uint64_t cand_cap64 = (uint64_t)cfg->window_tokens +
                          (uint64_t)(cfg->topk_pages + cfg->salient_pages) *
                              (uint64_t)cfg->page_tokens;
    if (cand_cap64 > UINT32_MAX) return -1;
    ctx->cand_cap = (uint32_t)cand_cap64;
    if (ctx->cand_cap < window_count) ctx->cand_cap = window_count;
    if (ctx->cand_cap > 0u) {
        size_t cap = (size_t)ctx->cand_cap * cfg->d_model;
        if (cap > SIZE_MAX / sizeof(float)) return -1;
        ctx->window_k = (float *)calloc((size_t)window_count * cfg->d_model,
                                        sizeof(float));
        ctx->window_v = (float *)calloc((size_t)window_count * cfg->d_model,
                                        sizeof(float));
        ctx->page_k = (float *)calloc((size_t)cfg->page_tokens * cfg->d_model,
                                      sizeof(float));
        ctx->page_v = (float *)calloc((size_t)cfg->page_tokens * cfg->d_model,
                                      sizeof(float));
        ctx->cand_k = (float *)calloc(cap, sizeof(float));
        ctx->cand_v = (float *)calloc(cap, sizeof(float));
        ctx->cand_pos = (uint32_t *)calloc(ctx->cand_cap, sizeof(uint32_t));
        ctx->logits = (double *)calloc(ctx->cand_cap, sizeof(double));
        ctx->pos_bias = (double *)calloc(ctx->cand_cap, sizeof(double));
        ctx->local_out = (float *)calloc(ctx->head_dim, sizeof(float));
        ctx->paged_out = (float *)calloc(ctx->head_dim, sizeof(float));
        ctx->retr_pages = (uint32_t *)calloc(cfg->topk_pages,
                                             sizeof(uint32_t));
        ctx->retr_dists = (float *)calloc(cfg->topk_pages, sizeof(float));
        ctx->retained_cap = cfg->page_tokens;
        ctx->retained_idx = (uint32_t *)calloc(cfg->page_tokens,
                                               sizeof(uint32_t));
        if (cfg->salient_pages > 0u) {
            ctx->salient_pages = (uint32_t *)calloc(cfg->salient_pages,
                                                    sizeof(uint32_t));
        }
    }
    if (!ctx->window_k || !ctx->window_v || !ctx->page_k || !ctx->page_v ||
        !ctx->cand_k || !ctx->cand_v || !ctx->cand_pos || !ctx->logits ||
        !ctx->pos_bias || !ctx->local_out || !ctx->paged_out ||
        !ctx->retr_pages || !ctx->retr_dists || !ctx->retained_idx ||
        (cfg->salient_pages > 0u && !ctx->salient_pages)) {
        return -1;
    }
    WuBuKVFSPagerConfig pcfg;
    recall_pager_cfg(cfg, max_ctx, dir, &pcfg);
    if (wubu_kvfs_pager_open(&ctx->pager, &pcfg) != 0) return -1;
    ctx->pager_open = true;
    return 0;
}

static void recall_ctx_close(RecallCtx *ctx)
{
    if (!ctx) return;
    if (ctx->pager_open) {
        wubu_kvfs_pager_close(&ctx->pager);
        ctx->pager_open = false;
    }
    free(ctx->window_k);
    free(ctx->window_v);
    free(ctx->page_k);
    free(ctx->page_v);
    free(ctx->cand_k);
    free(ctx->cand_v);
    free(ctx->cand_pos);
    free(ctx->logits);
    free(ctx->local_out);
    free(ctx->paged_out);
    free(ctx->retr_pages);
    free(ctx->retr_dists);
    free(ctx->salient_pages);
    free(ctx->pos_bias);
    free(ctx->retained_idx);
    memset(ctx, 0, sizeof(*ctx));
}

typedef struct {
    double   score;
    uint32_t page;
} RecallPageSalience;

static int recall_cmp_page_salience_desc(const void *a, const void *b)
{
    const RecallPageSalience *x = (const RecallPageSalience *)a;
    const RecallPageSalience *y = (const RecallPageSalience *)b;
    if (x->score < y->score) return 1;
    if (x->score > y->score) return -1;
    return (x->page > y->page) - (x->page < y->page);
}

/* Rank evicted pages by peak per-token surprise and pin the highest-scoring
 * ones behind the query-key gate.  This keeps rare/high-surprise needle pages
 * reachable even when the hierarchical landmark search misses them. */
static void recall_build_salient_pages(RecallCtx *ctx, const float *k_all,
                                       const float *v_all, uint32_t n_tokens,
                                       uint32_t n_evict_pages)
{
    if (!ctx || !k_all || !v_all || ctx->cfg.salient_pages == 0u ||
        n_evict_pages == 0u || n_tokens == 0u) {
        return;
    }
    uint32_t d = ctx->d_model;
    uint32_t pt = ctx->cfg.page_tokens;
    RecallPageSalience *scores = (RecallPageSalience *)calloc(
        n_evict_pages, sizeof(RecallPageSalience));
    float *centroid = (float *)calloc(d, sizeof(float));
    if (!scores || !centroid) {
        free(scores);
        free(centroid);
        return;
    }
    double global_max = 0.0;
    for (uint32_t p = 0; p < n_evict_pages; p++) {
        uint32_t start = p * pt;
        if (start >= n_tokens) break;
        uint32_t count = n_tokens - start;
        if (count > pt) count = pt;
        memset(centroid, 0, (size_t)d * sizeof(float));
        for (uint32_t i = 0; i < count; i++) {
            for (uint32_t j = 0; j < d; j++) {
                centroid[j] += k_all[(size_t)(start + i) * d + j];
            }
        }
        double inv = 1.0 / (double)count;
        for (uint32_t j = 0; j < d; j++) {
            centroid[j] = (float)((double)centroid[j] * inv);
        }
        double peak = 0.0;
        for (uint32_t i = 0; i < count; i++) {
            double s = wubu_kv_recall_token_salience(
                k_all + (size_t)(start + i) * d,
                v_all + (size_t)(start + i) * d, centroid, d);
            if (s > peak) peak = s;
        }
        scores[p].page = p;
        scores[p].score = peak;
        if (peak > global_max) global_max = peak;
    }
    if (global_max > 0.0) {
        for (uint32_t p = 0; p < n_evict_pages; p++) {
            scores[p].score /= global_max;
        }
        qsort(scores, n_evict_pages, sizeof(RecallPageSalience),
              recall_cmp_page_salience_desc);
        uint32_t n = 0u;
        for (uint32_t i = 0; i < n_evict_pages && n < ctx->cfg.salient_pages;
             i++) {
            if (scores[i].score < ctx->cfg.salience_floor) break;
            ctx->salient_pages[n++] = scores[i].page;
        }
        ctx->n_salient = n;
    }
    free(scores);
    free(centroid);
}

static int recall_query(RecallCtx *ctx, const float *query, bool local_only,
                        float *out_readout, uint32_t *out_head_best,
                        double *out_gate_score, bool *out_gate_open,
                        uint32_t *out_pages_read)
{
    const uint32_t d = ctx->d_model;
    const uint32_t hd = ctx->head_dim;
    const uint32_t nh = ctx->cfg.n_heads;
    const uint32_t nret = ctx->cfg.retrieval_heads;
    *out_gate_score = 0.0;
    *out_gate_open = false;
    *out_pages_read = 0u;

    uint32_t n_retr = 0u;
    if (!local_only) {
        WuBuKVFSPagerRetrieveResult meta;
        memset(&meta, 0, sizeof(meta));
        int rc = wubu_kvfs_pager_retrieve(&ctx->pager, ctx->layer, query,
                                          ctx->cfg.topk_pages, ctx->retr_pages,
                                          ctx->retr_dists, &meta);
        if (rc == 0) {
            n_retr = meta.returned;
            if (n_retr > ctx->cfg.topk_pages) n_retr = ctx->cfg.topk_pages;
        }
        if (n_retr > 0u) {
            double dmin = (double)ctx->retr_dists[0];
            for (uint32_t i = 1u; i < n_retr; i++) {
                double di = (double)ctx->retr_dists[i];
                if (isfinite(di) && di < dmin) dmin = di;
            }
            if (!isfinite(dmin)) {
                ctx->nan_inf++;
                dmin = 0.0;
            }
            *out_gate_score = wubu_kv_recall_gate_score(dmin);
            *out_gate_open = *out_gate_score >= ctx->cfg.score_floor;
        }
    }
    if (nret == 0u) *out_gate_open = false;

    /* Candidate 0..window_count-1: resident window. */
    uint32_t n_cands = 0u;
    for (uint32_t i = 0; i < ctx->window_count; i++) {
        memcpy(ctx->cand_k + (size_t)n_cands * d,
               ctx->window_k + (size_t)i * d, (size_t)d * sizeof(float));
        memcpy(ctx->cand_v + (size_t)n_cands * d,
               ctx->window_v + (size_t)i * d, (size_t)d * sizeof(float));
        ctx->cand_pos[n_cands] = ctx->window_start + i;
        n_cands++;
    }

    if (!local_only && *out_gate_open) {
        uint32_t page_cap = n_retr + ctx->n_salient;
        uint32_t *pages = (page_cap > 0u)
                              ? (uint32_t *)malloc((size_t)page_cap *
                                                   sizeof(uint32_t))
                              : NULL;
        uint32_t np = 0u;
        if (pages) {
            for (uint32_t p = 0; p < n_retr; p++) pages[np++] = ctx->retr_pages[p];
            for (uint32_t s = 0; s < ctx->n_salient; s++) {
                bool dup = false;
                for (uint32_t p = 0; p < np; p++) {
                    if (pages[p] == ctx->salient_pages[s]) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) pages[np++] = ctx->salient_pages[s];
            }
        }
        for (uint32_t p = 0; p < np; p++) {
            uint32_t page = pages[p];
            uint32_t cnt = 0u;
            uint64_t reads_before = ctx->disk_reads;
            uint64_t bytes_before = ctx->page_read_bytes;
            int rc = wubu_kv_recall_read_page(&ctx->pager, ctx->layer, page,
                                              &ctx->cfg, ctx->page_k,
                                              ctx->page_v, &cnt,
                                              &ctx->disk_reads,
                                              &ctx->page_read_bytes);
            if (rc != 0) {
                ctx->disk_reads = reads_before;
                ctx->page_read_bytes = bytes_before;
                ctx->page_read_errors++;
                continue;
            }
            uint64_t page_bytes = ctx->page_read_bytes - bytes_before;
            ctx->tokens_read += cnt;
            uint32_t keep_count = cnt;
            const uint32_t *keep_idx = NULL;
            if (ctx->cfg.salient_tokens > 0u &&
                ctx->cfg.salient_tokens < cnt) {
                uint32_t kept = 0u;
                if (wubu_kv_recall_retain_tokens(
                        ctx->page_k, ctx->page_v, cnt, d,
                        ctx->cfg.salient_tokens, 0u, ctx->retained_idx,
                        &kept) == 0 && kept > 0u) {
                    keep_count = kept;
                    keep_idx = ctx->retained_idx;
                }
            }
            ctx->retained_tokens += keep_count;
            ctx->retained_kv_bytes += (cnt > 0u)
                ? (page_bytes * (uint64_t)keep_count) / (uint64_t)cnt : 0ull;
            for (uint32_t k = 0; k < keep_count; k++) {
                uint32_t j = keep_idx ? keep_idx[k] : k;
                uint32_t pos = page * ctx->cfg.page_tokens + j;
                if (pos >= ctx->window_start && pos < ctx->total_tokens) continue;
                if (n_cands >= ctx->cand_cap) break;
                memcpy(ctx->cand_k + (size_t)n_cands * d,
                       ctx->page_k + (size_t)j * d, (size_t)d * sizeof(float));
                memcpy(ctx->cand_v + (size_t)n_cands * d,
                       ctx->page_v + (size_t)j * d, (size_t)d * sizeof(float));
                ctx->cand_pos[n_cands] = pos;
                n_cands++;
            }
            (*out_pages_read)++;
        }
        free(pages);
    }

    for (uint32_t i = 0; i < n_cands; i++) {
        if (ctx->cfg.pos_phase_weight > 0.0) {
            double ps = wubu_kv_recall_position_score(
                &ctx->cfg, ctx->total_tokens, ctx->cand_pos[i], hd);
            ctx->pos_bias[i] = ctx->cfg.pos_phase_weight * ps;
        } else {
            ctx->pos_bias[i] = 0.0;
        }
    }

    for (uint32_t h = 0; h < nh; h++) {
        uint32_t local_best = 0u;
        bool local_finite = true;
        recall_attend_arrays(query, h, hd, d, ctx->cand_k, ctx->cand_v,
                             ctx->window_count, ctx->pos_bias, ctx->logits,
                             ctx->local_out, &local_best, &local_finite);
        if (!local_finite) ctx->nan_inf++;
        uint32_t best_pos = ctx->cand_pos[local_best];
        if (h < nret && *out_gate_open && n_cands > ctx->window_count) {
            uint32_t paged_best = 0u;
            bool paged_finite = true;
            recall_attend_arrays(query, h, hd, d, ctx->cand_k, ctx->cand_v,
                                 n_cands, ctx->pos_bias, ctx->logits,
                                 ctx->paged_out, &paged_best, &paged_finite);
            if (!paged_finite) ctx->nan_inf++;
            double w = ctx->cfg.blend_weight;
            for (uint32_t j = 0; j < hd; j++) {
                double v = (1.0 - w) * (double)ctx->local_out[j] +
                           w * (double)ctx->paged_out[j];
                out_readout[(size_t)h * hd + j] =
                    isfinite(v) ? (float)v : 0.0f;
            }
            best_pos = ctx->cand_pos[paged_best];
        } else {
            for (uint32_t j = 0; j < hd; j++) {
                out_readout[(size_t)h * hd + j] = ctx->local_out[j];
            }
        }
        out_head_best[h] = best_pos;
    }

    double bn2 = wubu_hyp_state_renorm(out_readout, d, ctx->cfg.curvature,
                                       ctx->cfg.max_bn2);
    if (!isfinite(bn2)) {
        ctx->nan_inf++;
        bn2 = 0.0;
    }
    if (bn2 > ctx->max_bn2) ctx->max_bn2 = bn2;
    for (uint32_t i = 0; i < d; i++) {
        if (!isfinite(out_readout[i])) ctx->nan_inf++;
    }
    return 0;
}

/* ---------------------------------------------------------------------- */
/* Haystack entropy audits                                                 */
/* ---------------------------------------------------------------------- */

static int recall_cmp_u64(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a;
    uint64_t y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static double recall_unique_5gram_ratio(const uint32_t *ids, uint32_t n)
{
    if (n < 5u) return 0.0;
    uint32_t count = n - 4u;
    uint64_t *hashes = (uint64_t *)malloc((size_t)count * sizeof(uint64_t));
    if (!hashes) return 0.0;
    for (uint32_t i = 0; i < count; i++) {
        uint64_t h = 1469598103934665603ull;
        for (uint32_t k = 0; k < 5u; k++) {
            uint64_t v = (uint64_t)ids[i + k] + 1u;
            h ^= v;
            h *= 1099511628211ull;
        }
        hashes[i] = h;
    }
    qsort(hashes, count, sizeof(uint64_t), recall_cmp_u64);
    uint32_t unique = 1u;
    for (uint32_t i = 1u; i < count; i++) {
        if (hashes[i] != hashes[i - 1u]) unique++;
    }
    free(hashes);
    return (double)unique / (double)count;
}

static double recall_gzip_ratio(const uint32_t *ids, uint32_t n,
                                const char *dir)
{
    char path[WUBU_KV_RECALL_PATH_MAX + 64u];
    snprintf(path, sizeof(path), "%s/haystack_probe_%ld.txt", dir,
             (long)getpid());
    FILE *f = fopen(path, "w");
    if (!f) return 0.0;
    size_t written = 0u;
    for (uint32_t i = 0; i < n; i++) {
        int w = fprintf(f, "%06x%c", (unsigned)(ids[i] & 0xFFFFFFu),
                        ((i + 1u) % 16u == 0u) ? '\n' : ' ');
        if (w > 0) written += (size_t)w;
    }
    fclose(f);
    if (written == 0u) {
        (void)remove(path);
        return 0.0;
    }
    char cmd[WUBU_KV_RECALL_PATH_MAX + 128u];
    snprintf(cmd, sizeof(cmd), "gzip -9 -c '%s' 2>/dev/null | wc -c", path);
    FILE *p = popen(cmd, "r");
    unsigned long long comp = 0ull;
    if (p) {
        if (fscanf(p, "%llu", &comp) != 1) comp = 0ull;
        (void)pclose(p);
    }
    (void)remove(path);
    if (comp == 0ull) return 0.0;
    double ratio = (double)comp / (double)written;
    if (!isfinite(ratio) || ratio < 0.0) ratio = 0.0;
    if (ratio > 1.0) ratio = 1.0;
    return ratio;
}

/* ---------------------------------------------------------------------- */
/* Corrupt / truncated page fixtures                                       */
/* ---------------------------------------------------------------------- */

static void recall_rm_rf(const char *path)
{
    struct stat st;
    if (lstat(path, &st) != 0) return;
    if (S_ISDIR(st.st_mode)) {
        DIR *d = opendir(path);
        if (d) {
            struct dirent *ent;
            while ((ent = readdir(d)) != NULL) {
                if (strcmp(ent->d_name, ".") == 0 ||
                    strcmp(ent->d_name, "..") == 0) continue;
                char child[WUBU_KV_RECALL_PATH_MAX + 256u];
                snprintf(child, sizeof(child), "%s/%s", path, ent->d_name);
                recall_rm_rf(child);
            }
            (void)closedir(d);
        }
        (void)rmdir(path);
    } else {
        (void)unlink(path);
    }
}

static void recall_page_path(const char *dir, uint32_t page_idx,
                             char *out, size_t cap)
{
    snprintf(out, cap, "%s/page_L%04u_P%08u.wkvp", dir, 0u, page_idx);
}

static int recall_fixture_write_pages(const WuBuKvRecallCfg *cfg,
                                      const char *dir, uint32_t n_pages)
{
    WuBuKVFSPagerConfig pcfg;
    uint32_t max_ctx = n_pages * cfg->page_tokens;
    recall_pager_cfg(cfg, max_ctx, dir, &pcfg);
    WuBuKVFSPager p;
    if (wubu_kvfs_pager_open(&p, &pcfg) != 0) return -1;

    uint32_t total = n_pages * cfg->page_tokens;
    size_t elems = (size_t)total * cfg->d_model;
    float *k = (float *)malloc(elems * sizeof(float));
    float *v = (float *)malloc(elems * sizeof(float));
    if (!k || !v) {
        free(k);
        free(v);
        wubu_kvfs_pager_close(&p);
        return -1;
    }
    RecallRng rng;
    rng.state = cfg->seed ^ 0x51ED270B534D3E65ull;
    for (uint32_t t = 0; t < total; t++) {
        recall_rand_unit(&rng, k + (size_t)t * cfg->d_model, cfg->d_model);
        recall_rand_unit(&rng, v + (size_t)t * cfg->d_model, cfg->d_model);
    }
    int rc = wubu_kvfs_pager_append_tokens(&p, 0u, k, v, total, NULL);
    if (rc == 0) rc = wubu_kvfs_pager_flush(&p);
    wubu_kvfs_pager_close(&p);
    free(k);
    free(v);
    return rc;
}

static bool recall_fixture_rejects_page(const WuBuKvRecallCfg *cfg,
                                        const char *dir, uint32_t page_idx,
                                        uint32_t n_pages)
{
    WuBuKVFSPagerConfig pcfg;
    uint32_t max_ctx = n_pages * cfg->page_tokens;
    recall_pager_cfg(cfg, max_ctx, dir, &pcfg);
    WuBuKVFSPager p;
    if (wubu_kvfs_pager_open(&p, &pcfg) != 0) return true;
    size_t elems = (size_t)cfg->page_tokens * cfg->d_model;
    float *k = (float *)calloc(elems, sizeof(float));
    float *v = (float *)calloc(elems, sizeof(float));
    if (!k || !v) {
        free(k);
        free(v);
        wubu_kvfs_pager_close(&p);
        return true;
    }
    uint32_t cnt = 0u;
    int rc = wubu_kvfs_pager_read_page(&p, 0u, page_idx, k, v, &cnt);
    wubu_kvfs_pager_close(&p);
    free(k);
    free(v);
    return rc != 0;
}

static void recall_fixture_corrupt_byte(const char *dir, uint32_t page_idx)
{
    char path[WUBU_KV_RECALL_PATH_MAX + 64u];
    recall_page_path(dir, page_idx, path, sizeof(path));
    int fd = open(path, O_RDWR);
    if (fd < 0) return;
    struct stat st;
    if (fstat(fd, &st) == 0 && st.st_size > 96) {
        unsigned char byte = 0u;
        off_t off = 92;
        if (pread(fd, &byte, 1u, off) == 1) {
            byte ^= 0x5Au;
            ssize_t pwc = pwrite(fd, &byte, 1u, off);
            (void)pwc;
        }
    }
    (void)close(fd);
}

static void recall_fixture_truncate(const char *dir, uint32_t page_idx)
{
    char path[WUBU_KV_RECALL_PATH_MAX + 64u];
    recall_page_path(dir, page_idx, path, sizeof(path));
    int fd = open(path, O_RDWR);
    if (fd < 0) return;
    int trc = ftruncate(fd, 88);
    (void)trc;
    (void)close(fd);
}

static bool recall_run_corrupt_fixture(const WuBuKvRecallCfg *cfg,
                                       const char *dir, bool truncate)
{
    char sub[WUBU_KV_RECALL_PATH_MAX];
    size_t base_len = strlen(dir);
    if (base_len >= sizeof(sub)) return false;
    memcpy(sub, dir, base_len);
    const char *suffix = truncate ? "/fixture_truncated" : "/fixture_corrupt";
    size_t suffix_len = strlen(suffix);
    if (base_len + suffix_len >= sizeof(sub)) return false;
    memcpy(sub + base_len, suffix, suffix_len + 1u);
    recall_rm_rf(sub);
    const uint32_t n_pages = 2u;
    if (recall_fixture_write_pages(cfg, sub, n_pages) != 0) return false;
    if (truncate) recall_fixture_truncate(sub, 0u);
    else recall_fixture_corrupt_byte(sub, 0u);
    bool rejected = recall_fixture_rejects_page(cfg, sub, 0u, n_pages);
    recall_rm_rf(sub);
    return rejected;
}

/* ---------------------------------------------------------------------- */
/* Held-out BPC                                                            */
/* ---------------------------------------------------------------------- */

static double recall_bpc_metric(const float *pred, const float *target,
                                uint32_t d, double sigma)
{
    double s = (isfinite(sigma) && sigma > 1e-9) ? sigma : 1.0;
    double mse = 0.0;
    for (uint32_t i = 0; i < d; i++) {
        double diff = (double)pred[i] - (double)target[i];
        mse += diff * diff;
    }
    mse /= (double)d;
    double log_term = 0.5 * log2(2.0 * RECALL_PI * s * s);
    double bpc = log_term + mse / (2.0 * s * s * log(2.0));
    if (!isfinite(bpc)) return 0.0;
    return bpc;
}

/* ---------------------------------------------------------------------- */
/* Full benchmark                                                          */
/* ---------------------------------------------------------------------- */

typedef struct {
    uint32_t pos;
    uint32_t span;
    uint32_t bucket;
    bool resident;
    float *u;
    float *w;
} RecallNeedle;

static int recall_owner_of(const int32_t *span_owner, uint32_t pos)
{
    return (int)span_owner[pos];
}

int wubu_kv_recall_run(const WuBuKvRecallCfg *cfg, WuBuKvRecallReport *out)
{
    if (!cfg || !out) return -1;
    memset(out, 0, sizeof(*out));
    int vrc = wubu_kv_recall_validate_config(cfg);
    if (vrc != 0) return vrc;

    double t0 = recall_now_sec();
    const uint32_t d = cfg->d_model;
    const uint64_t token_bytes = (uint64_t)d * 2u * sizeof(float);
    uint32_t H = cfg->haystack_tokens;
    if (H == 0u) {
        uint64_t h64 = (uint64_t)cfg->probe_bytes / token_bytes;
        if (h64 == 0ull || h64 > (uint64_t)WUBU_KVFS_PAGER_MAX_CTX) return -3;
        H = (uint32_t)h64;
    }
    if (H > WUBU_KVFS_PAGER_MAX_CTX) return -3;
    uint32_t pages = (H + cfg->page_tokens - 1u) / cfg->page_tokens;
    uint32_t window_tokens = cfg->window_tokens;
    if (window_tokens >= H) return -3;
    uint32_t window_start = H - window_tokens;
    uint32_t evict_pages = window_start / cfg->page_tokens;
    if (evict_pages < cfg->needles) return -3;
    if (cfg->resident_needles > 0u && window_tokens < cfg->needle_span + 1u)
        return -3;

    uint32_t total_needles = cfg->needles + cfg->resident_needles;
    RecallNeedle *needles = (RecallNeedle *)calloc(total_needles,
                                                   sizeof(RecallNeedle));
    float *u_buf = (float *)calloc((size_t)total_needles * d, sizeof(float));
    float *w_buf = (float *)calloc((size_t)total_needles * d, sizeof(float));
    int32_t *owner = (int32_t *)malloc((size_t)H * sizeof(int32_t));
    uint32_t *token_ids = (uint32_t *)calloc(H, sizeof(uint32_t));
    float *k_all = (float *)calloc((size_t)H * d, sizeof(float));
    float *v_all = (float *)calloc((size_t)H * d, sizeof(float));
    float *tmp = (float *)calloc(d, sizeof(float));
    RecallCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    bool ctx_open = false;
    int rc = 0;

    if (!needles || !u_buf || !w_buf || !owner || !token_ids || !k_all ||
        !v_all || !tmp) {
        rc = -2;
        goto cleanup_arrays;
    }
    for (uint32_t i = 0; i < H; i++) owner[i] = -1;

    for (uint32_t i = 0; i < total_needles; i++) {
        RecallRng rng;
        rng.state = cfg->seed ^ (RECALL_GOLDEN * (uint64_t)(i + 1u));
        needles[i].u = u_buf + (size_t)i * d;
        needles[i].w = w_buf + (size_t)i * d;
        recall_rand_direction(&rng, needles[i].u, d);
        recall_rand_direction(&rng, needles[i].w, d);
        needles[i].span = cfg->needle_span;
    }
    for (uint32_t i = 0; i < cfg->needles; i++) {
        uint32_t bucket = (uint32_t)(((uint64_t)i * cfg->depth_buckets) /
                                     cfg->needles);
        if (bucket >= cfg->depth_buckets) bucket = cfg->depth_buckets - 1u;
        uint32_t page = (uint32_t)((((uint64_t)(2u * i + 1u)) *
                                    (uint64_t)evict_pages) /
                                   (2u * (uint64_t)cfg->needles));
        if (page >= evict_pages) page = evict_pages - 1u;
        uint32_t offset = (cfg->page_tokens - cfg->needle_span) / 2u;
        needles[i].pos = page * cfg->page_tokens + offset;
        needles[i].bucket = bucket;
        needles[i].resident = false;
    }
    for (uint32_t j = 0; j < cfg->resident_needles; j++) {
        uint32_t idx = cfg->needles + j;
        uint32_t slot = (uint32_t)(((uint64_t)(j + 1u) *
                                    window_tokens) /
                                   (cfg->resident_needles + 1u));
        uint32_t half = cfg->needle_span / 2u;
        uint32_t p = window_start + (slot > half ? slot - half : 0u);
        if (p + cfg->needle_span > H) p = H - cfg->needle_span;
        needles[idx].pos = p;
        needles[idx].bucket = cfg->depth_buckets;
        needles[idx].resident = true;
    }
    for (uint32_t i = 0; i < total_needles; i++) {
        for (uint32_t k = 0; k < needles[i].span; k++) {
            uint32_t p = needles[i].pos + k;
            if (p >= H) { rc = -3; goto cleanup_arrays; }
            if (owner[p] >= 0) { rc = -3; goto cleanup_arrays; }
            owner[p] = (int32_t)i;
        }
    }

    {
        RecallRng rng;
        rng.state = cfg->seed ^ 0xD1B54A32D192ED03ull;
        for (uint32_t t = 0; t < H; t++) {
            token_ids[t] = (uint32_t)(recall_rng_next(&rng) & 0xFFFFFFu);
            int own = recall_owner_of(owner, t);
            for (uint32_t j = 0; j < d; j++) {
                double kv = recall_rng_uniform(&rng);
                double vv = recall_rng_uniform(&rng);
                k_all[(size_t)t * d + j] = (float)kv;
                v_all[(size_t)t * d + j] = (float)vv;
            }
            if (own >= 0) {
                const RecallNeedle *nd = &needles[own];
                for (uint32_t j = 0; j < d; j++) {
                    k_all[(size_t)t * d + j] = (float)(
                        cfg->needle_amplitude * (double)nd->u[j] +
                        0.05 * (double)k_all[(size_t)t * d + j]);
                    v_all[(size_t)t * d + j] = (float)(
                        cfg->needle_amplitude * (double)nd->w[j] +
                        0.05 * (double)v_all[(size_t)t * d + j]);
                }
            } else {
                double nk = 0.0, nv = 0.0;
                for (uint32_t j = 0; j < d; j++) {
                    nk += (double)k_all[(size_t)t * d + j] *
                          (double)k_all[(size_t)t * d + j];
                    nv += (double)v_all[(size_t)t * d + j] *
                          (double)v_all[(size_t)t * d + j];
                }
                double ik = (nk > 1e-18) ? cfg->haystack_noise / sqrt(nk) : 0.0;
                double iv = (nv > 1e-18) ? cfg->haystack_noise / sqrt(nv) : 0.0;
                for (uint32_t j = 0; j < d; j++) {
                    k_all[(size_t)t * d + j] = (float)((double)k_all[(size_t)t * d + j] * ik);
                    v_all[(size_t)t * d + j] = (float)((double)v_all[(size_t)t * d + j] * iv);
                }
            }
        }
    }

    if (recall_ctx_open(&ctx, cfg, cfg->dir_path, H, window_tokens,
                        window_start, H) != 0) {
        recall_ctx_close(&ctx);
        rc = -4;
        goto cleanup_arrays;
    }
    ctx_open = true;
    memcpy(ctx.window_k, k_all + (size_t)window_start * d,
           (size_t)window_tokens * d * sizeof(float));
    memcpy(ctx.window_v, v_all + (size_t)window_start * d,
           (size_t)window_tokens * d * sizeof(float));

    if (wubu_kvfs_pager_append_tokens(&ctx.pager, ctx.layer, k_all, v_all, H,
                                      NULL) != 0) {
        rc = -4;
        goto cleanup_arrays;
    }
    if (wubu_kvfs_pager_index_build(&ctx.pager, ctx.layer) != 0) {
        rc = -4;
        goto cleanup_arrays;
    }
    recall_build_salient_pages(&ctx, k_all, v_all, H, evict_pages);

    out->haystack_tokens = H;
    out->haystack_pages = pages;
    out->probe_bytes = (uint32_t)((uint64_t)H * token_bytes);
    out->haystack_unique_5gram_ratio = recall_unique_5gram_ratio(token_ids, H);
    out->haystack_gzip_ratio = recall_gzip_ratio(token_ids, H, cfg->dir_path);

    uint32_t *bucket_hits = (uint32_t *)calloc(cfg->depth_buckets,
                                               sizeof(uint32_t));
    uint32_t *bucket_total = (uint32_t *)calloc(cfg->depth_buckets,
                                                sizeof(uint32_t));
    float *readout = (float *)calloc(d, sizeof(float));
    float *readout_local = (float *)calloc(d, sizeof(float));
    uint32_t *head_best = (uint32_t *)calloc(cfg->n_heads, sizeof(uint32_t));
    if (!bucket_hits || !bucket_total || !readout || !readout_local ||
        !head_best) {
        free(bucket_hits);
        free(bucket_total);
        free(readout);
        free(readout_local);
        free(head_best);
        rc = -2;
        goto cleanup_arrays;
    }

    uint32_t evicted_hits = 0u;
    uint32_t resident_hits = 0u;
    uint32_t gate_open_count = 0u;
    uint64_t retr_head_hits = 0u;
    uint64_t nonretr_head_hits = 0u;

    for (uint32_t i = 0; i < cfg->needles; i++) {
        RecallRng rng;
        rng.state = cfg->seed ^ 0x6A09E667F3BCC909ull ^ (uint64_t)i;
        recall_rand_direction(&rng, tmp, d);
        float *q = (float *)calloc(d, sizeof(float));
        if (!q) {
            free(bucket_hits); free(bucket_total);
            free(readout); free(readout_local); free(head_best);
            rc = -2;
            goto cleanup_arrays;
        }
        for (uint32_t j = 0; j < d; j++) {
            q[j] = (float)(cfg->needle_amplitude *
                               (double)needles[i].u[j] +
                           cfg->query_noise * (double)tmp[j]);
        }
        double gscore = 0.0;
        bool gopen = false;
        uint32_t nread = 0u;
        (void)recall_query(&ctx, q, false, readout, head_best, &gscore, &gopen,
                           &nread);
        free(q);
        if (gopen) gate_open_count++;
        bool hit = false, rhit = false, nhit = false;
        uint32_t lo = needles[i].pos;
        uint32_t hi = lo + needles[i].span;
        for (uint32_t h = 0; h < cfg->n_heads; h++) {
            bool in_span = (head_best[h] >= lo && head_best[h] < hi);
            if (in_span) {
                hit = true;
                if (h < cfg->retrieval_heads) rhit = true;
                else nhit = true;
            }
        }
        if (hit) evicted_hits++;
        if (rhit) retr_head_hits++;
        if (nhit) nonretr_head_hits++;
        bucket_total[needles[i].bucket]++;
        if (hit) bucket_hits[needles[i].bucket]++;
    }
    for (uint32_t j = 0; j < cfg->resident_needles; j++) {
        uint32_t idx = cfg->needles + j;
        RecallRng rng;
        rng.state = cfg->seed ^ 0xBB67AE8584CAA73Bull ^ (uint64_t)j;
        recall_rand_direction(&rng, tmp, d);
        float *q = (float *)calloc(d, sizeof(float));
        if (!q) {
            free(bucket_hits); free(bucket_total);
            free(readout); free(readout_local); free(head_best);
            rc = -2;
            goto cleanup_arrays;
        }
        for (uint32_t k = 0; k < d; k++) {
            q[k] = (float)(cfg->needle_amplitude *
                               (double)needles[idx].u[k] +
                           cfg->query_noise * (double)tmp[k]);
        }
        double gscore = 0.0;
        bool gopen = false;
        uint32_t nread = 0u;
        (void)recall_query(&ctx, q, true, readout, head_best, &gscore, &gopen,
                           &nread);
        free(q);
        uint32_t lo = needles[idx].pos;
        uint32_t hi = lo + needles[idx].span;
        bool hit = false;
        for (uint32_t h = 0; h < cfg->n_heads; h++) {
            if (head_best[h] >= lo && head_best[h] < hi) hit = true;
        }
        if (hit) resident_hits++;
    }

    uint32_t flip_fp = 0u;
    for (uint32_t i = 0; i < cfg->needles; i++) {
        RecallRng rng;
        rng.state = cfg->seed ^ 0x3C6EF372FE94F82Bull ^ (uint64_t)i;
        recall_rand_direction(&rng, tmp, d);
        float *q = (float *)calloc(d, sizeof(float));
        if (!q) {
            free(bucket_hits); free(bucket_total);
            free(readout); free(readout_local); free(head_best);
            rc = -2;
            goto cleanup_arrays;
        }
        for (uint32_t j = 0; j < d; j++) {
            q[j] = (float)(-cfg->needle_amplitude *
                               (double)needles[i].u[j] +
                           cfg->query_noise * (double)tmp[j]);
        }
        double gscore = 0.0;
        bool gopen = false;
        uint32_t nread = 0u;
        (void)recall_query(&ctx, q, false, readout, head_best, &gscore, &gopen,
                           &nread);
        free(q);
        double cos = 0.0;
        (void)wubu_kv_recall_cosine(readout, needles[i].w, d, &cos);
        if (cos >= cfg->answer_match_floor) flip_fp++;
    }

    {
        uint32_t hq = cfg->heldout_queries;
        double bpc_paged_sum = 0.0, bpc_res_sum = 0.0;
        uint32_t bpc_count = 0u, overlap = 0u;
        float *target = (float *)calloc(d, sizeof(float));
        float *q_hold = (float *)calloc(d, sizeof(float));
        for (uint32_t i = 0; i < hq && target && q_hold; i++) {
            RecallRng rng;
            /* Independent stream: the held-out split draws fresh query and
             * target directions that are never used by the recall stages. */
            rng.state = cfg->seed ^ 0xA54FF53A5F1D36F1ull ^ (uint64_t)i;
            recall_rand_direction(&rng, tmp, d);
            recall_rand_direction(&rng, q_hold, d);
            for (uint32_t n = 0u; n < total_needles; n++) {
                double cosv = 0.0;
                (void)wubu_kv_recall_cosine(q_hold, needles[n].u, d, &cosv);
                if (fabs(cosv) >= 0.999) overlap++;
                (void)wubu_kv_recall_cosine(q_hold, needles[n].w, d, &cosv);
                if (fabs(cosv) >= 0.999) overlap++;
            }
            float *q = (float *)calloc(d, sizeof(float));
            if (!q) break;
            for (uint32_t j = 0; j < d; j++) {
                q[j] = (float)(cfg->needle_amplitude * (double)tmp[j]);
                target[j] = (float)(cfg->needle_amplitude *
                                    (double)q_hold[j]);
            }
            double gscore = 0.0;
            bool gopen = false;
            uint32_t nread = 0u;
            (void)recall_query(&ctx, q, false, readout, head_best, &gscore,
                               &gopen, &nread);
            (void)recall_query(&ctx, q, true, readout_local, head_best,
                               &gscore, &gopen, &nread);
            free(q);
            double bp = recall_bpc_metric(readout, target, d,
                                          cfg->bpc_sigma);
            double br = recall_bpc_metric(readout_local, target, d,
                                          cfg->bpc_sigma);
            if (isfinite(bp) && isfinite(br)) {
                bpc_paged_sum += bp;
                bpc_res_sum += br;
                bpc_count++;
            }
        }
        free(target);
        free(q_hold);
        if (bpc_count > 0u) {
            out->heldout_bpc_paged = bpc_paged_sum / (double)bpc_count;
            out->heldout_bpc_resident = bpc_res_sum / (double)bpc_count;
            out->heldout_bpc_delta = out->heldout_bpc_paged -
                                     out->heldout_bpc_resident;
            out->heldout_queries = bpc_count;
        }
        out->heldout_query_overlap = overlap;
    }

    double best_bucket = 0.0;
    double worst_bucket = 1.0;
    uint32_t buckets_seen = 0u;
    for (uint32_t b = 0; b < cfg->depth_buckets; b++) {
        if (bucket_total[b] == 0u) continue;
        double r = (double)bucket_hits[b] / (double)bucket_total[b];
        if (buckets_seen == 0u || r > best_bucket) best_bucket = r;
        if (r < worst_bucket) worst_bucket = r;
        buckets_seen++;
    }
    if (buckets_seen == 0u) {
        best_bucket = 0.0;
        worst_bucket = 0.0;
    }

    out->needles = cfg->needles;
    out->depth_buckets = cfg->depth_buckets;
    out->retrieval_heads = cfg->retrieval_heads;
    out->nonretrieval_heads = cfg->n_heads - cfg->retrieval_heads;
    out->evicted_paged_recall = (double)evicted_hits / (double)cfg->needles;
    out->resident_recall = (cfg->resident_needles > 0u)
                               ? (double)resident_hits /
                                     (double)cfg->resident_needles
                               : 0.0;
    out->best_bucket_recall = best_bucket;
    out->worst_bucket_recall = worst_bucket;
    out->depth_gap_pp = (best_bucket - worst_bucket) * 100.0;
    out->flip_false_positive_rate = (double)flip_fp / (double)cfg->needles;
    out->gate_open_fraction = (double)gate_open_count / (double)cfg->needles;
    out->retrieval_head_hits = retr_head_hits;
    out->nonretrieval_head_hits = nonretr_head_hits;
    out->head_split_ok = (retr_head_hits == (uint64_t)cfg->needles) &&
                         (nonretr_head_hits == 0ull);
    out->nan_inf = ctx.nan_inf;
    out->disk_reads = ctx.disk_reads;
    out->page_read_bytes = ctx.page_read_bytes;
    out->retained_kv_bytes = ctx.retained_kv_bytes;
    out->page_read_errors = (uint32_t)ctx.page_read_errors;
    out->tokens_read = (uint32_t)ctx.tokens_read;
    out->salient_pages_retained = ctx.n_salient;
    out->salient_tokens_retained = (uint32_t)ctx.retained_tokens;
    out->positional_scale = wubu_kv_recall_effective_yarn_scale(cfg);
    out->full_kv_bytes = (uint64_t)H * token_bytes;
    out->kv_bytes_ratio = (out->full_kv_bytes > 0ull)
                              ? (double)out->page_read_bytes /
                                    (double)out->full_kv_bytes
                              : 0.0;
    out->paged_kv_bytes_per_token =
        (H > 0u) ? (double)out->page_read_bytes / (double)H : 0.0;
    out->retained_kv_bytes_per_token =
        (H > 0u) ? (double)out->retained_kv_bytes / (double)H : 0.0;
    out->max_bn2 = ctx.max_bn2;

    /* Always-emit cheat policy: a query-independent policy that emits the
     * first planted answer for every flip control.  Measure its false-positive
     * behaviour through the same cosine answer-match path used by the gated
     * policy instead of asserting the rate. */
    {
        uint32_t cheat_fp = 0u;
        float *emitted = (float *)calloc(d, sizeof(float));
        if (!emitted) {
            free(bucket_hits); free(bucket_total);
            free(readout); free(readout_local); free(head_best);
            rc = -2;
            goto cleanup_arrays;
        }
        if (cfg->needles > 0u) {
            memcpy(emitted, needles[0].w, (size_t)d * sizeof(float));
            for (uint32_t i = 0u; i < cfg->needles; i++) {
                double cos = 0.0;
                (void)wubu_kv_recall_cosine(emitted, needles[i].w, d, &cos);
                if (isfinite(cos) && cos >= cfg->answer_match_floor) cheat_fp++;
            }
        }
        free(emitted);
        out->cheat_flip_false_positive_rate =
            (cfg->needles > 0u) ? (double)cheat_fp / (double)cfg->needles
                                : 0.0;
        out->always_emit_cheat_rejected = !wubu_kv_recall_depth_flip_guard(
            cfg, 0.0, out->cheat_flip_false_positive_rate);
    }

    /* Planted head-split failure: allow every head to read evicted pages and
     * confirm the routing metric observes non-retrieval heads landing on the
     * needle span (so head_split_ok is not purely structural). */
    {
        WuBuKvRecallCfg saved = ctx.cfg;
        WuBuKvRecallCfg leak_cfg = *cfg;
        leak_cfg.retrieval_heads = cfg->n_heads;
        ctx.cfg = leak_cfg;
        bool leak_ok = false;
        if (cfg->needles > 0u) {
            RecallRng rng;
            rng.state = cfg->seed ^ 0x6A09E667F3BCC909ull;
            recall_rand_direction(&rng, tmp, d);
            float *q = (float *)calloc(d, sizeof(float));
            if (q) {
                for (uint32_t j = 0; j < d; j++) {
                    q[j] = (float)(cfg->needle_amplitude *
                                       (double)needles[0].u[j] +
                                   cfg->query_noise * (double)tmp[j]);
                }
                double gscore = 0.0;
                bool gopen = false;
                uint32_t nread = 0u;
                (void)recall_query(&ctx, q, false, readout, head_best, &gscore,
                                   &gopen, &nread);
                free(q);
                uint32_t lo = needles[0].pos;
                uint32_t hi = lo + needles[0].span;
                for (uint32_t h = cfg->retrieval_heads; h < cfg->n_heads; h++) {
                    if (head_best[h] >= lo && head_best[h] < hi) leak_ok = true;
                }
            }
        }
        ctx.cfg = saved;
        out->head_split_planted_rejected = leak_ok;
    }

    out->corrupt_page_rejected = recall_run_corrupt_fixture(cfg,
                                                            cfg->dir_path,
                                                            false);
    out->truncated_page_rejected = recall_run_corrupt_fixture(cfg,
                                                              cfg->dir_path,
                                                              true);
    out->elapsed_sec = recall_now_sec() - t0;

    free(bucket_hits);
    free(bucket_total);
    free(readout);
    free(readout_local);
    free(head_best);

cleanup_arrays:
    if (ctx_open) recall_ctx_close(&ctx);
    free(needles);
    free(u_buf);
    free(w_buf);
    free(owner);
    free(token_ids);
    free(k_all);
    free(v_all);
    free(tmp);
    return rc;
}
