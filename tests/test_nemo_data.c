/*
 * test_nemo_data.c -- Gate AO anti-LARP suite for the hyperbolic data stack:
 * streaming curator dedup (Poincare recall/FPR), PII anonymizer, pluggable
 * DataDesigner + hyperbolic PGM SDG, differentially private synthesizer, and
 * population-grounded UserSim personas.
 *
 * Emits `NEMO_DATA_GATE_JSON {...}` on success and exits non-zero on any
 * failed invariant.  Planted-failing fixtures (leaked PII, duplicate flood,
 * collapsed synthetic diversity, unsatisfiable persona separation) must trip.
 */
#include "wubu_nemo_data.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_failures = 0;
static int g_checks = 0;

#define CHECK(cond, name) do { \
    g_checks++; \
    if (!(cond)) { \
        g_failures++; \
        fprintf(stderr, "FAIL: %s (line %d)\n", name, __LINE__); \
    } \
} while (0)

static uint64_t g_seed = 42ULL;

static double elapsed_sec(const struct timespec *t0)
{
    struct timespec t1;
    clock_gettime(CLOCK_MONOTONIC, &t1);
    return (double)(t1.tv_sec - t0->tv_sec) +
           (double)(t1.tv_nsec - t0->tv_nsec) * 1e-9;
}

/* ------------------------------------------------------------------ */
/* Dedup fixtures                                                      */
/* ------------------------------------------------------------------ */

static void make_topic_sentence(unsigned topic, unsigned variant, char *out, size_t cap)
{
    char buf[512];
    size_t off = 0u;
    buf[0] = '\0';
    for (unsigned w = 0u; w < 16u; w++) {
        char word[32];
        unsigned idx = w;
        if (variant == 2u && w == 15u) idx = 14u; /* near-duplicate word reuse */
        snprintf(word, sizeof(word), "t%02uword%02u", topic, idx);
        int wrote = snprintf(buf + off, sizeof(buf) - off, "%s%s",
                             w ? " " : "", word);
        if (wrote < 0 || (size_t)wrote >= sizeof(buf) - off) break;
        off += (size_t)wrote;
    }
    if (variant == 1u) {
        /* Case, punctuation and whitespace edits: should stay a duplicate. */
        size_t n = strlen(buf);
        size_t pos = 0u;
        out[pos++] = ' ';
        out[pos++] = ' ';
        for (size_t i = 0; i < n && pos + 5u < cap; i++) {
            char c = buf[i];
            out[pos++] = (char)((c >= 'a' && c <= 'z') ? c - 32 : c);
        }
        out[pos++] = '.';
        out[pos++] = ' ';
        out[pos++] = ' ';
        out[pos] = '\0';
    } else {
        size_t n = strlen(buf);
        if (n >= cap) n = cap - 1u;
        memcpy(out, buf, n);
        out[n] = '\0';
    }
}

static void run_dedup_fixture(double *recall_out, double *fpr_out,
                              size_t *stats_clusters_out)
{
    WuBuNemoConfig cfg;
    wubu_nemo_config_init(&cfg);
    cfg.dim = 128u;
    cfg.seed = g_seed;

    WuBuNemoCurator *cur = NULL;
    CHECK(wubu_nemo_curator_init(&cur, &cfg) == 0, "curator init");
    if (!cur) {
        *recall_out = 0.0;
        *fpr_out = 1.0;
        *stats_clusters_out = 0u;
        return;
    }

    const unsigned n_topics = 48u;
    char base[512], variant[512];
    WuBuNemoDecision dec;
    size_t dup_total = 0u, dup_hit = 0u;
    size_t distinct_total = 0u, distinct_fp = 0u;

    for (unsigned t = 0u; t < n_topics; t++) {
        make_topic_sentence(t, 0u, base, sizeof(base));
        CHECK(wubu_nemo_curator_push(cur, base, strlen(base), &dec) == 0, "push base");
        distinct_total++;
        if (!dec.accepted) distinct_fp++;

        make_topic_sentence(t, 1u, variant, sizeof(variant));
        CHECK(wubu_nemo_curator_push(cur, variant, strlen(variant), &dec) == 0, "push dup1");
        dup_total++;
        if (dec.kind == WUBU_NEMO_DECISION_DUPLICATE) dup_hit++;

        make_topic_sentence(t, 2u, variant, sizeof(variant));
        CHECK(wubu_nemo_curator_push(cur, variant, strlen(variant), &dec) == 0, "push dup2");
        dup_total++;
        if (dec.kind == WUBU_NEMO_DECISION_DUPLICATE) dup_hit++;
    }

    WuBuNemoCurationStats stats;
    CHECK(wubu_nemo_curator_finish(cur, &stats) == 0, "curator finish");
    CHECK(stats.seen == dup_total + distinct_total, "curator seen total");
    CHECK(stats.clusters == stats.accepted, "curator clusters == accepted");
    CHECK(stats.mean_pairwise_distance > 0.0, "curator mean pairwise distance");

    *recall_out = dup_total ? (double)dup_hit / (double)dup_total : 0.0;
    *fpr_out = distinct_total ? (double)distinct_fp / (double)distinct_total : 1.0;
    *stats_clusters_out = stats.clusters;
    wubu_nemo_curator_free(cur);
}

/* ------------------------------------------------------------------ */
/* Quality fixtures                                                    */
/* ------------------------------------------------------------------ */

static void run_quality_fixture(size_t *low_rejected_out, size_t *high_accepted_out)
{
    WuBuNemoConfig cfg;
    wubu_nemo_config_init(&cfg);
    cfg.seed = g_seed;

    const char *low[4] = {
        "a a a a a a a a a a a a a a a a a a a a",
        "!!!! ???? ....",
        "x",
        ""
    };
    const char *high =
        "Hyperbolic curation clusters documents by geodesic distance on the "
        "Poincare ball while preserving semantic diversity across the corpus.";

    size_t low_rejected = 0u;
    for (size_t i = 0u; i < 4u; i++) {
        double q = wubu_nemo_quality_score(low[i], strlen(low[i]), &cfg);
        CHECK(q < cfg.quality_min, "low-quality score below threshold");
        WuBuNemoCurator *cur = NULL;
        CHECK(wubu_nemo_curator_init(&cur, &cfg) == 0, "quality curator init");
        WuBuNemoDecision dec;
        memset(&dec, 0, sizeof(dec));
        CHECK(wubu_nemo_curator_push(cur, low[i], strlen(low[i]), &dec) == 0,
              "push low quality");
        if (!dec.accepted && dec.kind == WUBU_NEMO_DECISION_LOW_QUALITY) low_rejected++;
        wubu_nemo_curator_free(cur);
    }

    double hq = wubu_nemo_quality_score(high, strlen(high), &cfg);
    CHECK(hq >= cfg.quality_min, "high-quality score above threshold");
    WuBuNemoCurator *cur = NULL;
    CHECK(wubu_nemo_curator_init(&cur, &cfg) == 0, "high quality curator init");
    WuBuNemoDecision dec;
    memset(&dec, 0, sizeof(dec));
    CHECK(wubu_nemo_curator_push(cur, high, strlen(high), &dec) == 0,
          "push high quality");
    size_t high_accepted = dec.accepted ? 1u : 0u;
    wubu_nemo_curator_free(cur);

    *low_rejected_out = low_rejected;
    *high_accepted_out = high_accepted;
}

/* ------------------------------------------------------------------ */
/* PII anonymizer fixtures                                             */
/* ------------------------------------------------------------------ */

static const char *PII_TEXT =
    "Contact alice.smith@example.org or bob_jones+tag@mail.example.co.uk.\n"
    "Call +1-415-555-0199 or (415) 555-0142; phone 4155550173.\n"
    "SSN 123-45-6789 backup 987-65-4321.\n"
    "API key " "sk-" "live-9f3a7c2b1e4d6f8a0b3c5d7e9f1a2b4c and AKIAIOSFODNN7EXAMPLE.\n"
    "password: Sup3rS3cretPassw0rd! token=Q2hlY2sxMjM0NTY3ODkwYWJjZGVmZ2hpamtsbW5vcA==\n"
    "token dGhpcy1pcy1hLXRlc3QtdG9rZW4tMTIzNDU= hex 9f3a7c2b1e4d6f8a0b3c5d7e9f1a2b4c5d6e7f8091a2b3c\n"
    "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0\n";

static void run_pii_fixture(double *redaction_rate_out, size_t *leaks_out,
                            size_t *categories_out, unsigned *planted_sink)
{
    WuBuNemoConfig cfg;
    wubu_nemo_config_init(&cfg);
    cfg.seed = g_seed;

    WuBuNemoPiiStats scan;
    wubu_nemo_pii_scan(PII_TEXT, strlen(PII_TEXT), &cfg, &scan);
    CHECK(scan.emails >= 2u, "scan found emails");
    CHECK(scan.phones >= 3u, "scan found phones");
    CHECK(scan.keys >= 3u, "scan found keys");
    CHECK(scan.tokens >= 2u, "scan found tokens");
    CHECK(scan.ssns >= 2u, "scan found ssns");
    CHECK(scan.leaks >= 9u, "raw planted text leaks loudly");

    size_t categories = 0u;
    if (scan.emails) categories++;
    if (scan.phones) categories++;
    if (scan.keys) categories++;
    if (scan.tokens) categories++;
    if (scan.ssns) categories++;

    char clean[4096];
    WuBuNemoPiiStats red;
    int rc = wubu_nemo_anonymize(PII_TEXT, strlen(PII_TEXT), clean, sizeof(clean),
                                 &cfg, &red);
    CHECK(rc == 0, "anonymize succeeds");
    CHECK(red.leaks == 0u, "anonymized output has zero residual leaks");
    CHECK(strstr(clean, "[EMAIL]") != NULL, "email tag emitted");
    CHECK(strstr(clean, "[PHONE]") != NULL, "phone tag emitted");
    CHECK(strstr(clean, "[KEY]") != NULL, "key tag emitted");
    CHECK(strstr(clean, "[TOKEN]") != NULL, "token tag emitted");
    CHECK(strstr(clean, "[SSN]") != NULL, "ssn tag emitted");
    CHECK(strstr(clean, "alice.smith") == NULL, "email removed");
    CHECK(strstr(clean, "415-555-0199") == NULL, "phone removed");
    CHECK(strstr(clean, "123-45-6789") == NULL, "ssn removed");
    CHECK(strstr(clean, "sk-live") == NULL, "api key removed");
    CHECK(strstr(clean, "Sup3rS3cretPassw0rd") == NULL, "password removed");

    /* Planted-failing fixture: truncated output must fail, never leak. */
    char tiny[8];
    WuBuNemoPiiStats trunc;
    int trc = wubu_nemo_anonymize(PII_TEXT, strlen(PII_TEXT), tiny, sizeof(tiny),
                                  &cfg, &trunc);
    CHECK(trc != 0, "truncated anonymize fails loudly");

    size_t total_seen = scan.emails + scan.phones + scan.keys + scan.tokens + scan.ssns;
    double rate = 0.0;
    if (total_seen > 0u) {
        size_t redacted = total_seen - red.leaks;
        if (redacted > total_seen) redacted = total_seen;
        rate = (double)redacted / (double)total_seen;
    }
    if (rc == 0 && red.leaks == 0u && trc != 0) *planted_sink |= 1u;

    *redaction_rate_out = rate;
    *leaks_out = red.leaks;
    *categories_out = categories;
}

/* ------------------------------------------------------------------ */
/* DataDesigner + hyperbolic PGM SDG fixtures                          */
/* ------------------------------------------------------------------ */

static const char *const GEN_VOCAB[64] = {
    "algebra", "geometry", "calculus", "probability", "topology",
    "combinatorics", "analysis", "numbertheory", "vector", "matrix",
    "tensor", "scalar", "gradient", "hessian", "manifold", "geodesic",
    "curvature", "tangent", "poincare", "metric", "ball", "radius",
    "sphere", "orbit", "cluster", "centroid", "distance", "similarity",
    "privacy", "secrecy", "noise", "budget", "sensitivity", "release",
    "synthesis", "sample", "corpus", "filter", "quality", "diversity",
    "dedup", "stream", "buffer", "cache", "pipeline", "schema",
    "plugin", "validator", "generator", "persona", "region", "anchor",
    "weight", "entropy", "token", "secret", "redact", "policy",
    "audit", "report", "curriculum", "horizon", "kernel", "signal"
};

static int gen_good(void *ctx, const WuBuNemoConfig *cfg, size_t index,
                    char *out, size_t cap)
{
    (void)ctx;
    (void)cfg;
    size_t vn = sizeof(GEN_VOCAB) / sizeof(GEN_VOCAB[0]);
    size_t start = (index * 7u) % vn;
    size_t step = 5u + (index % 7u);
    char buf[256];
    size_t off = 0u;
    int wrote = snprintf(buf, sizeof(buf), "task %zu:", index);
    if (wrote < 0) return -1;
    off = (size_t)wrote;
    for (unsigned k = 0u; k < 10u; k++) {
        const char *word = GEN_VOCAB[(start + (size_t)k * step) % vn];
        wrote = snprintf(buf + off, sizeof(buf) - off, " %s", word);
        if (wrote < 0 || (size_t)wrote >= sizeof(buf) - off) break;
        off += (size_t)wrote;
    }
    snprintf(out, cap, "%s", buf);
    return 0;
}

static bool validate_good(void *ctx, const WuBuNemoConfig *cfg,
                          const char *row, size_t len)
{
    (void)ctx;
    (void)cfg;
    return len >= 24u && strstr(row, "task ") != NULL;
}

static int gen_empty(void *ctx, const WuBuNemoConfig *cfg, size_t index,
                     char *out, size_t cap)
{
    (void)ctx;
    (void)cfg;
    (void)index;
    if (out && cap > 0u) out[0] = '\0';
    return 0;
}

static int gen_collapsed(void *ctx, const WuBuNemoConfig *cfg, size_t index,
                         char *out, size_t cap)
{
    (void)ctx;
    (void)cfg;
    (void)index;
    snprintf(out, cap,
             "constant synthetic row with identical content repeated across every output");
    return 0;
}

static void run_sdg_fixture(double *diversity_out, double *collapsed_out,
                            double *min_div_out, size_t *gen_out,
                            size_t *rej_out, unsigned *planted_sink)
{
    WuBuNemoConfig cfg;
    wubu_nemo_config_init(&cfg);
    cfg.seed = g_seed;
    cfg.min_diversity = 0.50;

    WuBuNemoDesigner d;
    CHECK(wubu_nemo_designer_init(&d, &cfg, 2u, 2u) == 0, "designer init");
    CHECK(d.pgm_nodes == 7u, "pgm tree node count");
    WuBuNemoDesignerPlugin good = { "good", gen_good, validate_good, NULL };
    WuBuNemoDesignerPlugin empty = { "empty", gen_empty, NULL, NULL };
    CHECK(wubu_nemo_designer_add_plugin(&d, &good) == 0, "add good plugin");
    CHECK(wubu_nemo_designer_add_plugin(&d, &empty) == 0, "add empty plugin");

    const size_t n_rows = 24u;
    char rows[24][160];
    const char *ptrs[24];
    size_t lens[24];
    size_t generated = 0u;
    size_t plugin_hits[2] = {0u, 0u};
    for (size_t i = 0u; i < n_rows; i++) {
        size_t pi = 99u;
        int rc = wubu_nemo_designer_step(&d, rows[i], sizeof(rows[i]), &pi);
        if (rc != 0) break;
        if (pi < 2u) plugin_hits[pi]++;
        ptrs[i] = rows[i];
        lens[i] = strlen(rows[i]);
        generated++;
    }
    CHECK(generated == n_rows, "designer generated requested rows");
    CHECK(d.rows_rejected > 0u, "designer rejected invalid plugin rows");
    CHECK(plugin_hits[0] > 0u, "good plugin exercised");
    size_t rejected = d.rows_rejected;

    WuBuNemoDiversity div;
    CHECK(wubu_nemo_sdg_diversity(ptrs, lens, generated, &cfg, &div) == 0,
          "sdg diversity computes");
    CHECK(div.diversity >= cfg.min_diversity, "generated rows meet diversity floor");
    wubu_nemo_designer_free(&d);

    /* Collapsed synthetic diversity must fall below the configured floor. */
    char collapsed_rows[16][160];
    const char *cptrs[16];
    size_t clens[16];
    for (size_t i = 0u; i < 16u; i++) {
        gen_collapsed(NULL, &cfg, i, collapsed_rows[i], sizeof(collapsed_rows[i]));
        cptrs[i] = collapsed_rows[i];
        clens[i] = strlen(collapsed_rows[i]);
    }
    WuBuNemoDiversity cdiv;
    CHECK(wubu_nemo_sdg_diversity(cptrs, clens, 16u, &cfg, &cdiv) == 0,
          "collapsed diversity computes");
    CHECK(cdiv.diversity < cfg.min_diversity, "collapsed diversity fails loudly");
    if (cdiv.diversity < cfg.min_diversity) *planted_sink |= 2u;

    *diversity_out = div.diversity;
    *collapsed_out = cdiv.diversity;
    *min_div_out = cfg.min_diversity;
    *gen_out = generated;
    *rej_out = rejected;
}

/* ------------------------------------------------------------------ */
/* Differentially private synthesizer fixtures                         */
/* ------------------------------------------------------------------ */

static void run_dp_fixture(double *max_shift_out, double *max_bn2_out,
                           int *bound_ok_out, size_t *clipped_out)
{
    WuBuNemoConfig cfg;
    wubu_nemo_config_init(&cfg);
    cfg.seed = g_seed;

    const char *seeds_txt[4] = {
        "Hyperbolic privacy guarantees bound the geodesic shift of every release.",
        "Differential privacy composes over sequential synthetic releases.",
        "The Poincare ball interior keeps every noisy sample finite and bounded.",
        "Riemannian sensitivity follows from the tangent-space exponential map."
    };
    size_t dim = (size_t)cfg.dim;
    double *seeds = (double *)calloc(4u * dim, sizeof(double));
    for (size_t i = 0u; i < 4u; i++)
        CHECK(wubu_nemo_embed_text(seeds_txt[i], strlen(seeds_txt[i]), &cfg,
                                   seeds + i * dim) == 0, "dp seed embed");

    const size_t n_out = 16u;
    double *out = (double *)calloc(n_out * dim, sizeof(double));
    WuBuNemoDpStats stats;
    CHECK(wubu_nemo_dp_synthesize(seeds, 4u, &cfg, out, n_out, &stats) == 0,
          "dp synthesize");
    CHECK(stats.generated == n_out, "dp generated count");
    CHECK(stats.sensitivity_bound == cfg.dp_sensitivity, "dp sensitivity bound reported");
    CHECK(stats.max_geodesic_shift > 0.0, "dp applies non-zero noise");
    CHECK(stats.mean_geodesic_shift > 0.0, "dp mean shift positive");
    CHECK(fabs(stats.epsilon_spent - cfg.dp_epsilon * (double)n_out) < 1e-9,
          "dp epsilon accounting");

    double max_bn2 = 0.0;
    int finite = 1;
    for (size_t i = 0u; i < n_out; i++) {
        for (size_t k = 0u; k < dim; k++)
            if (!isfinite(out[i * dim + k])) finite = 0;
        double b = wubu_nemo_bn2(out + i * dim, cfg.dim, cfg.curvature);
        if (b > max_bn2) max_bn2 = b;
    }
    CHECK(finite == 1, "dp outputs finite");
    CHECK(max_bn2 <= cfg.max_bn2 + 1e-12, "dp outputs inside interior bound");

    /* Hyperbolic law of cosines bound: for tangent seeds of norm r1 and a
     * bounded tangent perturbation of norm s (bounded Riemannian sensitivity),
     * the geodesic shift cannot exceed the worst-case angle bound below. */
    double r_seed = 0.0;
    double *tan_tmp = (double *)malloc(dim * sizeof(double));
    for (size_t i = 0u; i < 4u; i++) {
        wubu_nemo_log0(seeds + i * dim, tan_tmp, cfg.dim, cfg.curvature);
        double n2 = 0.0;
        for (size_t k = 0u; k < dim; k++) n2 += tan_tmp[k] * tan_tmp[k];
        double nrm = sqrt(n2);
        if (nrm > r_seed) r_seed = nrm;
    }
    free(tan_tmp);
    double r2 = r_seed + cfg.dp_sensitivity;
    double cos_min = r2 > 0.0 ? (r_seed - cfg.dp_sensitivity) / r2 : -1.0;
    if (cos_min < -1.0) cos_min = -1.0;
    if (cos_min > 1.0) cos_min = 1.0;
    double cosh_d = cosh(2.0 * r_seed) * cosh(2.0 * r2) -
                    sinh(2.0 * r_seed) * sinh(2.0 * r2) * cos_min;
    if (cosh_d < 1.0) cosh_d = 1.0;
    double shift_bound = acosh(cosh_d);
    int bound_ok = (stats.max_geodesic_shift <= shift_bound + 1e-6) ? 1 : 0;
    CHECK(bound_ok == 1, "dp geodesic shift bounded by Riemannian sensitivity");

    WuBuNemoConfig tight = cfg;
    tight.dp_epsilon = 1e-4;
    tight.dp_sensitivity = 0.05;
    double *out2 = (double *)calloc(n_out * dim, sizeof(double));
    WuBuNemoDpStats stats2;
    CHECK(wubu_nemo_dp_synthesize(seeds, 4u, &tight, out2, n_out, &stats2) == 0,
          "tight dp synthesize");
    CHECK(stats2.clipped > 0u, "noise clipped to sensitivity bound");
    double rt2 = r_seed + tight.dp_sensitivity;
    double cos_t = rt2 > 0.0 ? (r_seed - tight.dp_sensitivity) / rt2 : -1.0;
    if (cos_t < -1.0) cos_t = -1.0;
    if (cos_t > 1.0) cos_t = 1.0;
    double cosh_t = cosh(2.0 * r_seed) * cosh(2.0 * rt2) -
                    sinh(2.0 * r_seed) * sinh(2.0 * rt2) * cos_t;
    if (cosh_t < 1.0) cosh_t = 1.0;
    double tight_bound = acosh(cosh_t);
    CHECK(stats2.max_geodesic_shift <= tight_bound + 1e-6,
          "tight dp bounded shift");

    *max_shift_out = stats.max_geodesic_shift;
    *max_bn2_out = max_bn2;
    *bound_ok_out = bound_ok;
    *clipped_out = stats2.clipped;
    free(seeds);
    free(out);
    free(out2);
}

/* ------------------------------------------------------------------ */
/* UserSim fixtures                                                    */
/* ------------------------------------------------------------------ */

static void run_usersim_fixture(double *min_sep_out, double *weight_l1_out,
                                double *anchor_bn2_out, size_t *samples_out)
{
    WuBuNemoConfig cfg;
    wubu_nemo_config_init(&cfg);
    cfg.seed = g_seed;
    cfg.usersim_region_radius = 0.60;
    cfg.usersim_min_separation = 0.40;

    const size_t n_personas = 8u;
    double weights[8] = { 1.0, 2.0, 1.0, 3.0, 0.5, 1.5, 2.5, 1.0 };
    WuBuNemoUserSim sim;
    CHECK(wubu_nemo_usersim_init(&sim, &cfg, n_personas, weights) == 0,
          "usersim init");

    double min_sep = 0.0, wl1 = 0.0;
    CHECK(wubu_nemo_usersim_stats(&sim, &min_sep, &wl1) == 0, "usersim stats");
    CHECK(min_sep >= cfg.usersim_min_separation, "usersim personas separated");
    CHECK(wl1 > 0.0, "usersim weights normalized non-uniformly");

    double anchor_bn2 = 0.0;
    for (size_t i = 0u; i < sim.n_personas; i++) {
        double b = wubu_nemo_bn2(sim.personas[i].anchor, cfg.dim, cfg.curvature);
        if (b > anchor_bn2) anchor_bn2 = b;
    }
    CHECK(anchor_bn2 <= cfg.max_bn2 + 1e-12, "usersim anchors inside interior bound");

    size_t samples_ok = 0u;
    double *emb = (double *)malloc((size_t)cfg.dim * sizeof(double));
    for (size_t s = 0u; s < 32u; s++) {
        char line[128];
        size_t pidx = 99u;
        if (wubu_nemo_usersim_sample(&sim, line, sizeof(line), &pidx, emb) == 0 &&
            pidx < n_personas && line[0] != '\0' &&
            wubu_nemo_bn2(emb, cfg.dim, cfg.curvature) <= cfg.max_bn2 + 1e-12)
            samples_ok++;
    }
    CHECK(samples_ok == 32u, "usersim samples grounded in personas");
    free(emb);

    /* Planted-failing fixture: impossible separation must reject at init. */
    WuBuNemoConfig impossible = cfg;
    impossible.usersim_min_separation = 100.0;
    WuBuNemoUserSim bad;
    CHECK(wubu_nemo_usersim_init(&bad, &impossible, 4u, NULL) != 0,
          "unsatisfiable persona separation fails loudly");
    wubu_nemo_usersim_free(&sim);

    *min_sep_out = min_sep;
    *weight_l1_out = wl1;
    *anchor_bn2_out = anchor_bn2;
    *samples_out = samples_ok;
}

/* ------------------------------------------------------------------ */
/* Streaming filter fixtures                                           */
/* ------------------------------------------------------------------ */

static void run_stream_fixture(size_t *lines_in_out, size_t *lines_out_out,
                               size_t *dups_out, size_t *lowq_out,
                               size_t *pii_out, unsigned *planted_sink)
{
    WuBuNemoConfig cfg;
    wubu_nemo_config_init(&cfg);
    cfg.seed = g_seed;

    FILE *in = tmpfile();
    FILE *out = tmpfile();
    CHECK(in != NULL && out != NULL, "tmpfile open");
    if (!in || !out) return;
    const char *doc =
        "Hyperbolic curation filters duplicate documents while keeping diverse "
        "high quality rows for downstream training.\n";
    fputs(doc, in);
    fputs(doc, in);
    fputs("a a a a a a a a a a a a a a a a\n", in);
    fputs("Reach alice.smith@example.org for the private audit report regarding "
          "synthetic data safety and policy review.\n", in);
    rewind(in);

    WuBuNemoStreamStats stats;
    CHECK(wubu_nemo_stream_filter(in, out, &cfg, &stats) == 0, "stream filter");
    CHECK(stats.lines_in == 4u, "stream lines_in");
    CHECK(stats.lines_out == 2u, "stream lines_out");
    CHECK(stats.duplicates == 1u, "stream duplicates");
    CHECK(stats.low_quality == 1u, "stream low quality");
    CHECK(stats.pii.emails == 1u, "stream redacted email");
    CHECK(stats.pii.leaks == 0u, "stream residual leaks zero");

    rewind(out);
    char buf[512];
    size_t got = fread(buf, 1u, sizeof(buf) - 1u, out);
    buf[got] = '\0';
    CHECK(strstr(buf, "[EMAIL]") != NULL, "stream emits email tag");
    CHECK(strstr(buf, "alice.smith") == NULL, "stream withholds raw email");

    fclose(in);
    fclose(out);

    /* Planted-failing fixture: duplicate flood must collapse to one row. */
    FILE *fin = tmpfile();
    FILE *fout = tmpfile();
    CHECK(fin != NULL && fout != NULL, "flood tmpfile open");
    if (!fin || !fout) return;
    for (size_t i = 0u; i < 20u; i++) fputs(doc, fin);
    rewind(fin);
    WuBuNemoStreamStats fstats;
    CHECK(wubu_nemo_stream_filter(fin, fout, &cfg, &fstats) == 0, "flood filter");
    CHECK(fstats.lines_in == 20u, "flood lines_in");
    CHECK(fstats.lines_out == 1u, "flood collapsed to one row");
    CHECK(fstats.duplicates >= 19u, "flood duplicates detected");
    if (fstats.lines_in == 20u && fstats.lines_out == 1u && fstats.duplicates >= 19u)
        *planted_sink |= 4u;
    fclose(fin);
    fclose(fout);

    *lines_in_out = stats.lines_in;
    *lines_out_out = stats.lines_out;
    *dups_out = stats.duplicates;
    *lowq_out = stats.low_quality;
    *pii_out = stats.pii.emails;
}

/* ------------------------------------------------------------------ */

int main(int argc, char **argv)
{
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc)
            g_seed = (uint64_t)strtoull(argv[++i], NULL, 10);
    }

    struct timespec t0;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    double dedup_recall = 0.0, dedup_fpr = 0.0;
    size_t dedup_clusters = 0u;
    run_dedup_fixture(&dedup_recall, &dedup_fpr, &dedup_clusters);
    CHECK(dedup_recall >= 0.98, "dedup recall >= 0.98");
    CHECK(dedup_fpr <= 0.02, "dedup FPR <= 0.02");

    size_t low_rejected = 0u, high_accepted = 0u;
    run_quality_fixture(&low_rejected, &high_accepted);
    CHECK(low_rejected == 4u, "all low-quality rows rejected");
    CHECK(high_accepted == 1u, "high-quality row accepted");

    double pii_rate = 0.0;
    size_t pii_leaks = 0u, pii_categories = 0u;
    unsigned planted = 0u;
    run_pii_fixture(&pii_rate, &pii_leaks, &pii_categories, &planted);
    CHECK(pii_rate >= 1.0, "PII redaction rate == 100%");
    CHECK(pii_leaks == 0u, "PII leaks == 0");

    double sdg_div = 0.0, sdg_collapsed = 1.0, sdg_floor = 0.0;
    size_t sdg_gen = 0u, sdg_rej = 0u;
    run_sdg_fixture(&sdg_div, &sdg_collapsed, &sdg_floor, &sdg_gen, &sdg_rej,
                    &planted);
    CHECK(sdg_gen == 24u, "SDG generated row count");
    CHECK(sdg_rej > 0u, "SDG rejected invalid rows");
    CHECK(sdg_div >= sdg_floor, "SDG diversity above floor");
    CHECK(sdg_collapsed < sdg_floor, "collapsed SDG diversity rejected");

    double dp_shift = 0.0, dp_bn2 = 0.0;
    int dp_bound_ok = 0;
    size_t dp_clipped = 0u;
    run_dp_fixture(&dp_shift, &dp_bn2, &dp_bound_ok, &dp_clipped);
    CHECK(dp_bound_ok == 1, "DP sensitivity bound holds");

    double us_min_sep = 0.0, us_wl1 = 0.0, us_bn2 = 0.0;
    size_t us_samples = 0u;
    run_usersim_fixture(&us_min_sep, &us_wl1, &us_bn2, &us_samples);
    CHECK(us_samples == 32u, "usersim samples complete");

    size_t st_in = 0u, st_out = 0u, st_dups = 0u, st_lowq = 0u, st_pii = 0u;
    run_stream_fixture(&st_in, &st_out, &st_dups, &st_lowq, &st_pii, &planted);
    CHECK(planted == 7u, "all three planted-failing fixtures tripped");

    WuBuNemoConfig cfg;
    wubu_nemo_config_init(&cfg);
    CHECK(wubu_nemo_config_valid(&cfg) == 1, "default config valid");

    /* Negative validation: invalid budgets and curvature must be rejected. */
    WuBuNemoConfig bad = cfg;
    bad.dp_epsilon = -1.0;
    CHECK(wubu_nemo_config_valid(&bad) == 0, "negative dp_epsilon rejected");
    bad = cfg;
    bad.curvature = 0.0;
    CHECK(wubu_nemo_config_valid(&bad) == 0, "zero curvature rejected");

    int finite = (isfinite(dedup_recall) && isfinite(dedup_fpr) &&
                  isfinite(pii_rate) && isfinite(sdg_div) &&
                  isfinite(dp_shift) && isfinite(us_min_sep)) ? 1 : 0;
    CHECK(finite == 1, "all reported metrics finite");
    CHECK(g_failures == 0, "no failed checks");

    double elapsed = elapsed_sec(&t0);
    printf("NEMO_DATA_GATE_JSON {\"schema\":\"wubu.nemo_data_gate/1\","
           "\"dedup_recall\":%.6f,\"dedup_fpr\":%.6f,\"dedup_clusters\":%zu,"
           "\"quality_low_rejected\":%zu,\"quality_high_accepted\":%zu,"
           "\"pii_redaction_rate\":%.6f,\"pii_leaks\":%zu,\"pii_categories\":%zu,"
           "\"sdg_diversity\":%.6f,\"sdg_collapsed_diversity\":%.6f,"
           "\"sdg_min_diversity\":%.6f,"
           "\"pgm_rows_generated\":%zu,\"pgm_rows_rejected\":%zu,"
           "\"dp_max_geodesic_shift\":%.6f,\"dp_max_bn2\":%.6f,"
           "\"dp_sensitivity_bound_ok\":%d,\"dp_clipped\":%zu,"
           "\"usersim_min_separation\":%.6f,\"usersim_weight_l1\":%.6f,"
           "\"usersim_anchor_bn2\":%.6f,\"usersim_samples\":%zu,"
           "\"stream_lines_in\":%zu,\"stream_lines_out\":%zu,"
           "\"stream_duplicates\":%zu,\"stream_low_quality\":%zu,"
           "\"stream_pii_emails\":%zu,"
           "\"planted_fixtures\":%u,\"max_bn2\":%.6f,\"finite\":%d,"
           "\"elapsed_s\":%.6f,\"checks\":%d,\"failures\":%d}\n",
           dedup_recall, dedup_fpr, dedup_clusters,
           low_rejected, high_accepted,
           pii_rate, pii_leaks, pii_categories,
           sdg_div, sdg_collapsed, sdg_floor, sdg_gen, sdg_rej,
           dp_shift, dp_bn2, dp_bound_ok, dp_clipped,
           us_min_sep, us_wl1, us_bn2, us_samples,
           st_in, st_out, st_dups, st_lowq, st_pii,
           planted, dp_bn2 > us_bn2 ? dp_bn2 : us_bn2, finite,
           elapsed, g_checks, g_failures);

    if (g_failures == 0) {
        printf("[PASS] Gate AO nemo data: dedup recall=%.4f fpr=%.4f "
               "pii_rate=%.4f sdg_div=%.4f dp_shift=%.4f usersim_sep=%.4f\n",
               dedup_recall, dedup_fpr, pii_rate, sdg_div, dp_shift, us_min_sep);
        return 0;
    }
    printf("[FAIL] Gate AO nemo data: %d/%d checks failed\n", g_failures, g_checks);
    return 1;
}
