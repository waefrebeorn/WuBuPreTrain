/*
 * aether_outer.c -- DiLoCo-style outer optimizer over real .wubu checkpoints.
 *
 * Loads a base checkpoint and one or more worker checkpoints produced by
 * wubu_fast on disjoint data shards, computes the pseudo-gradient
 * delta = local - base in the full float32 parameter space, runs the shared
 * C aether_sync outer step (staleness-weighted aggregation, Nesterov outer
 * momentum and optional consensus) on that delta vector, applies the result
 * to the base parameters and writes a checksum-valid .wubu checkpoint with
 * wubu_save().
 *
 * Every hyperparameter (outer lr, momentum, staleness decay, curvature,
 * max_bn2, eps, staleness limit, poison ratio, max update ratio) comes from
 * the command line.  Nothing about the manifold or optimizer is hardcoded.
 */
#include "wubu_aether_sync.h"
#include "wubu_model.h"
#include "wubu_nest_merge.h"

#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define OUTER_MAX_DELTAS 128u
#define OUTER_VELOCITY_MAGIC "WUBUVEL"

typedef struct {
    char   *path;
    double  weight;
    double  staleness;
} OuterDeltaSpec;

typedef struct {
    char *path;
    char *reason;
} OuterReject;

typedef struct {
    const char *base_path;
    const char *out_path;
    const char *velocity_in;
    const char *velocity_out;
    const char *json_out;
    OuterDeltaSpec deltas[OUTER_MAX_DELTAS];
    size_t n_deltas;
    double outer_lr;
    double momentum;
    double staleness_decay;
    double consensus_blend;
    double curvature;
    double max_bn2;
    double eps;
    double max_tangent_norm;
    double max_delta_ratio;
    double max_update_ratio;
    double max_abs_param;
    double best_val_bpc;
    double last_train_loss;
    bool   has_best_val_bpc;
    bool   has_last_train_loss;
    uint64_t max_staleness;
    uint64_t step_add;
    uint64_t tokens_add;
    uint64_t tokens_per_worker;
    size_t inner_steps;
    uint64_t round;
    int    blend_mode;        /* 0 arithmetic, 1 einstein, 2 geodesic          */
    double blend_alpha;       /* total weight placed on the accepted peers     */
    size_t blend_group_dim;   /* 0 = base model d_model row groups             */
} OuterArgs;

static const char *outer_blend_name(int mode)
{
    switch (mode) {
    case WUBU_NEST_BLEND_EINSTEIN: return "einstein";
    case WUBU_NEST_BLEND_GEODESIC: return "geodesic";
    default: return "arithmetic";
    }
}

static void outer_usage(FILE *fp)
{
    fprintf(fp,
        "Usage: wubu_aether_outer --base BASE.wubu --out OUT.wubu \\\n"
        "  --delta PATH,WEIGHT,STALENESS [--delta ...] \\\n"
        "  [--velocity-in FILE] [--velocity-out FILE] [--json-out FILE] \\\n"
        "  [--outer-lr F] [--momentum F] [--staleness-decay F] \\\n"
        "  [--consensus-blend F] [--curvature F] [--max-bn2 F] [--eps F] \\\n"
        "  [--max-tangent-norm F] [--max-staleness N] \\\n"
        "  [--max-delta-ratio F] [--max-update-ratio F] [--max-abs-param F] \\\n"
        "  [--blend-mode arithmetic|einstein|geodesic] [--blend-alpha F] \\\n"
        "  [--blend-group-dim N] \\\n"
        "  [--step-add N] [--tokens-add N] [--tokens-per-worker N] \\\n"
        "  [--inner-steps N] [--best-val-bpc F] [--last-train-loss F]\n");
}

static bool outer_parse_double(const char *text, double *out)
{
    if (!text || !text[0] || !out) return false;
    errno = 0;
    char *end = NULL;
    double v = strtod(text, &end);
    if (errno != 0 || !end || *end != '\0' || !isfinite(v)) return false;
    *out = v;
    return true;
}

static bool outer_parse_u64(const char *text, uint64_t *out)
{
    if (!text || !text[0] || !out) return false;
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(text, &end, 10);
    if (errno != 0 || !end || *end != '\0') return false;
    *out = (uint64_t)v;
    return true;
}

static bool outer_parse_delta_spec(const char *spec, OuterDeltaSpec *dst)
{
    if (!spec || !dst) return false;
    const char *c1 = strchr(spec, ',');
    if (!c1) return false;
    const char *c2 = strchr(c1 + 1, ',');
    if (!c2) return false;
    size_t plen = (size_t)(c1 - spec);
    if (plen == 0u) return false;
    char *path = (char *)malloc(plen + 1u);
    if (!path) return false;
    memcpy(path, spec, plen);
    path[plen] = '\0';
    double w = 1.0, st = 0.0;
    char wbuf[64], sbuf[64];
    size_t wlen = (size_t)(c2 - (c1 + 1));
    size_t slen = strlen(c2 + 1);
    if (wlen == 0u || wlen >= sizeof(wbuf) || slen == 0u ||
        slen >= sizeof(sbuf)) {
        free(path);
        return false;
    }
    memcpy(wbuf, c1 + 1, wlen);
    wbuf[wlen] = '\0';
    memcpy(sbuf, c2 + 1, slen + 1u);
    if (!outer_parse_double(wbuf, &w) || !outer_parse_double(sbuf, &st) ||
        !(w > 0.0) || !(st >= 0.0)) {
        free(path);
        return false;
    }
    dst->path = path;
    dst->weight = w;
    dst->staleness = st;
    return true;
}

static void outer_args_free(OuterArgs *a)
{
    for (size_t i = 0u; i < a->n_deltas; i++) free(a->deltas[i].path);
    a->n_deltas = 0u;
}

static bool outer_args_parse(int argc, char **argv, OuterArgs *a)
{
    memset(a, 0, sizeof(*a));
    a->outer_lr = 0.5;
    a->momentum = 0.0;
    a->staleness_decay = 0.0;
    a->consensus_blend = 0.0;
    a->curvature = 1e-8;
    a->max_bn2 = 0.9;
    a->eps = 1e-9;
    a->max_tangent_norm = 1.0;
    a->max_delta_ratio = 1.0;
    a->max_update_ratio = 2.0;
    a->max_abs_param = 1e6;
    a->max_staleness = 2u;
    a->step_add = 1u;
    a->tokens_per_worker = 1u;
    a->inner_steps = 1u;
    a->blend_mode = WUBU_NEST_BLEND_ARITHMETIC;
    a->blend_alpha = 0.5;
    a->blend_group_dim = 0u;

    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
            outer_usage(stdout);
            outer_args_free(a);
            exit(0);
        } else if (strcmp(arg, "--base") == 0 && i + 1 < argc) {
            a->base_path = argv[++i];
        } else if (strcmp(arg, "--out") == 0 && i + 1 < argc) {
            a->out_path = argv[++i];
        } else if (strcmp(arg, "--velocity-in") == 0 && i + 1 < argc) {
            a->velocity_in = argv[++i];
        } else if (strcmp(arg, "--velocity-out") == 0 && i + 1 < argc) {
            a->velocity_out = argv[++i];
        } else if (strcmp(arg, "--json-out") == 0 && i + 1 < argc) {
            a->json_out = argv[++i];
        } else if (strcmp(arg, "--delta") == 0 && i + 1 < argc) {
            if (a->n_deltas >= OUTER_MAX_DELTAS) return false;
            if (!outer_parse_delta_spec(argv[++i], &a->deltas[a->n_deltas]))
                return false;
            a->n_deltas++;
        } else if (strcmp(arg, "--outer-lr") == 0 && i + 1 < argc) {
            if (!outer_parse_double(argv[++i], &a->outer_lr)) return false;
        } else if (strcmp(arg, "--momentum") == 0 && i + 1 < argc) {
            if (!outer_parse_double(argv[++i], &a->momentum)) return false;
        } else if (strcmp(arg, "--staleness-decay") == 0 && i + 1 < argc) {
            if (!outer_parse_double(argv[++i], &a->staleness_decay)) return false;
        } else if (strcmp(arg, "--consensus-blend") == 0 && i + 1 < argc) {
            if (!outer_parse_double(argv[++i], &a->consensus_blend)) return false;
        } else if (strcmp(arg, "--curvature") == 0 && i + 1 < argc) {
            if (!outer_parse_double(argv[++i], &a->curvature)) return false;
        } else if (strcmp(arg, "--max-bn2") == 0 && i + 1 < argc) {
            if (!outer_parse_double(argv[++i], &a->max_bn2)) return false;
        } else if (strcmp(arg, "--eps") == 0 && i + 1 < argc) {
            if (!outer_parse_double(argv[++i], &a->eps)) return false;
        } else if (strcmp(arg, "--max-tangent-norm") == 0 && i + 1 < argc) {
            if (!outer_parse_double(argv[++i], &a->max_tangent_norm)) return false;
        } else if (strcmp(arg, "--max-delta-ratio") == 0 && i + 1 < argc) {
            if (!outer_parse_double(argv[++i], &a->max_delta_ratio)) return false;
        } else if (strcmp(arg, "--max-update-ratio") == 0 && i + 1 < argc) {
            if (!outer_parse_double(argv[++i], &a->max_update_ratio)) return false;
        } else if (strcmp(arg, "--max-abs-param") == 0 && i + 1 < argc) {
            if (!outer_parse_double(argv[++i], &a->max_abs_param)) return false;
        } else if (strcmp(arg, "--max-staleness") == 0 && i + 1 < argc) {
            if (!outer_parse_u64(argv[++i], &a->max_staleness)) return false;
        } else if (strcmp(arg, "--step-add") == 0 && i + 1 < argc) {
            if (!outer_parse_u64(argv[++i], &a->step_add)) return false;
        } else if (strcmp(arg, "--tokens-add") == 0 && i + 1 < argc) {
            if (!outer_parse_u64(argv[++i], &a->tokens_add)) return false;
        } else if (strcmp(arg, "--tokens-per-worker") == 0 && i + 1 < argc) {
            if (!outer_parse_u64(argv[++i], &a->tokens_per_worker)) return false;
        } else if (strcmp(arg, "--inner-steps") == 0 && i + 1 < argc) {
            uint64_t v = 0u;
            if (!outer_parse_u64(argv[++i], &v) || v == 0u) return false;
            a->inner_steps = (size_t)v;
        } else if (strcmp(arg, "--best-val-bpc") == 0 && i + 1 < argc) {
            if (!outer_parse_double(argv[++i], &a->best_val_bpc)) return false;
            a->has_best_val_bpc = true;
        } else if (strcmp(arg, "--last-train-loss") == 0 && i + 1 < argc) {
            if (!outer_parse_double(argv[++i], &a->last_train_loss)) return false;
            a->has_last_train_loss = true;
        } else if (strcmp(arg, "--round") == 0 && i + 1 < argc) {
            if (!outer_parse_u64(argv[++i], &a->round)) return false;
        } else if (strcmp(arg, "--blend-mode") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            if (strcmp(v, "arithmetic") == 0)
                a->blend_mode = WUBU_NEST_BLEND_ARITHMETIC;
            else if (strcmp(v, "einstein") == 0)
                a->blend_mode = WUBU_NEST_BLEND_EINSTEIN;
            else if (strcmp(v, "geodesic") == 0)
                a->blend_mode = WUBU_NEST_BLEND_GEODESIC;
            else return false;
        } else if (strcmp(arg, "--blend-alpha") == 0 && i + 1 < argc) {
            if (!outer_parse_double(argv[++i], &a->blend_alpha)) return false;
        } else if (strcmp(arg, "--blend-group-dim") == 0 && i + 1 < argc) {
            uint64_t v = 0u;
            if (!outer_parse_u64(argv[++i], &v)) return false;
            a->blend_group_dim = (size_t)v;
        } else {
            fprintf(stderr, "unknown or malformed argument: %s\n", arg);
            return false;
        }
    }
    if (!a->base_path || !a->out_path || a->n_deltas == 0u) return false;
    if (!(a->outer_lr > 0.0) || a->momentum < 0.0 || a->momentum >= 1.0 ||
        a->staleness_decay < 0.0 || a->consensus_blend < 0.0 ||
        a->consensus_blend > 1.0 || !(a->curvature > 0.0) ||
        !(a->max_bn2 > 0.0) || !(a->max_bn2 < 1.0) ||
        !(a->eps > 0.0) || !(a->eps < 1.0) ||
        !(a->max_tangent_norm > 0.0) || !(a->max_delta_ratio > 0.0) ||
        !(a->max_update_ratio > 0.0) || !(a->max_abs_param > 0.0) ||
        !(a->tokens_per_worker > 0u) || a->inner_steps == 0u ||
        !(a->blend_alpha >= 0.0) || !(a->blend_alpha <= 1.0) ||
        (a->blend_mode != WUBU_NEST_BLEND_ARITHMETIC &&
         a->blend_mode != WUBU_NEST_BLEND_EINSTEIN &&
         a->blend_mode != WUBU_NEST_BLEND_GEODESIC)) {
        return false;
    }
    return true;
}

static bool outer_params_finite(const float *p, size_t n)
{
    if (!p || n == 0u) return false;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite((double)p[i])) return false;
    }
    return true;
}

static double outer_l2_f32(const float *p, size_t n)
{
    double acc = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double v = (double)p[i];
        acc += v * v;
    }
    return sqrt(acc);
}

static int outer_velocity_read(const char *path, double *vel, size_t dim)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    char magic[8];
    uint64_t stored_dim = 0u;
    if (fread(magic, 1u, 8u, fp) != 8u ||
        memcmp(magic, OUTER_VELOCITY_MAGIC, 8u) != 0 ||
        fread(&stored_dim, sizeof(stored_dim), 1u, fp) != 1u ||
        stored_dim != (uint64_t)dim) {
        fclose(fp);
        return -1;
    }
    size_t got = fread(vel, sizeof(double), dim, fp);
    fclose(fp);
    if (got != dim) return -1;
    for (size_t i = 0u; i < dim; i++) {
        if (!isfinite(vel[i])) return -1;
    }
    return 0;
}

static int outer_velocity_write(const char *path, const double *vel, size_t dim)
{
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    uint64_t stored_dim = (uint64_t)dim;
    bool ok = fwrite(OUTER_VELOCITY_MAGIC, 1u, 8u, fp) == 8u &&
              fwrite(&stored_dim, sizeof(stored_dim), 1u, fp) == 1u &&
              fwrite(vel, sizeof(double), dim, fp) == dim;
    if (fflush(fp) != 0) ok = false;
    if (fclose(fp) != 0) ok = false;
    return ok ? 0 : -1;
}

static void outer_json_string(FILE *fp, const char *s)
{
    fputc('"', fp);
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
            if (*p == '"' || *p == '\\') {
                fputc('\\', fp);
                fputc((int)*p, fp);
            } else if (*p == '\n') {
                fputs("\\n", fp);
            } else if (*p == '\r') {
                fputs("\\r", fp);
            } else if (*p == '\t') {
                fputs("\\t", fp);
            } else if (*p < 0x20u) {
                fprintf(fp, "\\u%04x", (unsigned)*p);
            } else {
                fputc((int)*p, fp);
            }
        }
    }
    fputc('"', fp);
}

static int outer_reject_push(OuterReject *rej, size_t *n_rej, const char *path,
                             const char *reason)
{
    if (*n_rej >= OUTER_MAX_DELTAS) return -1;
    rej[*n_rej].path = strdup(path ? path : "");
    rej[*n_rej].reason = strdup(reason ? reason : "unknown");
    if (!rej[*n_rej].path || !rej[*n_rej].reason) {
        free(rej[*n_rej].path);
        free(rej[*n_rej].reason);
        return -1;
    }
    (*n_rej)++;
    return 0;
}

int main(int argc, char **argv)
{
    OuterArgs args;
    if (!outer_args_parse(argc, argv, &args)) {
        outer_usage(stderr);
        outer_args_free(&args);
        return 2;
    }

    WuBuModel base;
    memset(&base, 0, sizeof(base));
    if (wubu_load(&base, args.base_path) != 0) {
        fprintf(stderr, "aether_outer: cannot load base %s\n", args.base_path);
        outer_args_free(&args);
        return 1;
    }
    const size_t dim = base.n_params;
    if (dim == 0u || dim > (size_t)UINT32_MAX) {
        fprintf(stderr, "aether_outer: unsupported parameter count %zu\n", dim);
        wubu_free(&base);
        outer_args_free(&args);
        return 1;
    }
    if (!outer_params_finite(base.params, dim)) {
        fprintf(stderr, "aether_outer: base checkpoint contains non-finite params\n");
        wubu_free(&base);
        outer_args_free(&args);
        return 1;
    }
    const uint64_t base_fp = wubu_config_fingerprint(&base.cfg);
    const double base_l2 = outer_l2_f32(base.params, dim);

    OuterReject rejects[OUTER_MAX_DELTAS];
    size_t n_rejects = 0u;
    memset(rejects, 0, sizeof(rejects));

    double *pending = (double *)calloc(OUTER_MAX_DELTAS * dim, sizeof(double));
    double pool_weights[OUTER_MAX_DELTAS];
    double pool_staleness[OUTER_MAX_DELTAS];
    double pool_delta_norms[OUTER_MAX_DELTAS];
    double *zeros = (double *)calloc(dim, sizeof(double));
    if (!pending || !zeros) {
        fprintf(stderr, "aether_outer: out of memory\n");
        free(pending);
        free(zeros);
        wubu_free(&base);
        outer_args_free(&args);
        return 1;
    }

    size_t accepted = 0u;
    for (size_t d = 0u; d < args.n_deltas; d++) {
        const OuterDeltaSpec *spec = &args.deltas[d];
        if (spec->staleness > (double)args.max_staleness) {
            (void)outer_reject_push(rejects, &n_rejects, spec->path,
                                    "stale_beyond_limit");
            continue;
        }
        WuBuModel w;
        memset(&w, 0, sizeof(w));
        if (wubu_load(&w, spec->path) != 0) {
            (void)outer_reject_push(rejects, &n_rejects, spec->path,
                                    "checksum_or_parse_failure");
            continue;
        }
        if (w.n_params != dim || wubu_config_fingerprint(&w.cfg) != base_fp) {
            (void)outer_reject_push(rejects, &n_rejects, spec->path,
                                    "shape_or_config_mismatch");
            wubu_free(&w);
            continue;
        }
        if (!outer_params_finite(w.params, dim)) {
            (void)outer_reject_push(rejects, &n_rejects, spec->path,
                                    "non_finite_params");
            wubu_free(&w);
            continue;
        }
        double *slot = pending + accepted * dim;
        double dnorm = 0.0;
        for (size_t i = 0u; i < dim; i++) {
            double dv = (double)w.params[i] - (double)base.params[i];
            if (!isfinite(dv)) {
                dnorm = NAN;
                break;
            }
            slot[i] = dv;
            dnorm += dv * dv;
        }
        if (!isfinite(dnorm)) {
            (void)outer_reject_push(rejects, &n_rejects, spec->path,
                                    "non_finite_delta");
            wubu_free(&w);
            continue;
        }
        dnorm = sqrt(dnorm);
        double limit = args.max_delta_ratio * (base_l2 > args.eps ? base_l2 : args.eps);
        if (!isfinite(dnorm) || dnorm > limit) {
            (void)outer_reject_push(rejects, &n_rejects, spec->path,
                                    "poison_delta_norm");
            wubu_free(&w);
            continue;
        }
        pool_weights[accepted] = spec->weight;
        pool_staleness[accepted] = spec->staleness;
        pool_delta_norms[accepted] = dnorm;
        accepted++;
        wubu_free(&w);
    }

    if (accepted == 0u) {
        fprintf(stderr, "aether_outer: all %zu deltas rejected\n", args.n_deltas);
        free(pending);
        free(zeros);
        wubu_free(&base);
        outer_args_free(&args);
        return 1;
    }

    WuBuAetherSyncCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    WuBuAetherSyncState st;
    memset(&st, 0, sizeof(st));
    WuBuNestMidpointReport brep;
    memset(&brep, 0, sizeof(brep));
    const bool use_blend = (args.blend_mode != WUBU_NEST_BLEND_ARITHMETIC);
    double update_norm = 0.0;
    double rep_mean_delta = 0.0;
    double rep_momentum_norm = 0.0;
    double rep_max_bn2 = 0.0;
    double rep_weight_sum = 0.0;
    size_t rep_active = accepted;
    const double upd_limit = args.max_update_ratio *
                             (base_l2 > args.eps ? base_l2 : args.eps);

    /* The outer contract is shared by both aggregation paths: the midpoint
     * blend and the arithmetic aether_sync step honour the same staleness
     * decay, outer lr, Nesterov momentum, consensus pull and velocity file. */
    cfg.n_pools = accepted;
    cfg.dim = (uint32_t)dim;
    cfg.inner_steps = args.inner_steps;
    cfg.n_tokens_per_step = (size_t)args.tokens_per_worker;
    cfg.curvature = args.curvature;
    cfg.max_bn2 = args.max_bn2;
    cfg.inner_lr = 1.0;
    cfg.outer_lr = args.outer_lr;
    cfg.momentum = args.momentum;
    cfg.staleness_decay = args.staleness_decay;
    cfg.consensus_blend = args.consensus_blend;
    cfg.max_tangent_norm = args.max_tangent_norm;
    cfg.local_noise = 0.0;
    cfg.speed_spread = 1.0;
    cfg.donor_lr = 1.0;
    cfg.donor_forget_tol = 0.0;
    cfg.donor_steps = 1u;
    cfg.eps = args.eps;
    cfg.bpc_scale = 1.0;
    cfg.value_bytes = 4u;
    cfg.seed = args.round;

    double *blend_vel = NULL;
    if (use_blend) {
        /* Geodesic / Einstein midpoint target on the ball
         * (docs/GEODESIC_CHECKPOINT_MIDPOINT.md), then the outer contract:
         * staleness-decayed pool weights -> midpoint -> tangent step ->
         * Nesterov momentum -> optional consensus pull -> exp map.  With
         * outer_lr=1, momentum=0 and consensus_blend=0 the result is the
         * midpoint target itself. */
        size_t group_dim = args.blend_group_dim ? (size_t)args.blend_group_dim
                                                : (size_t)base.cfg.d_model;
        if (group_dim == 0u || group_dim > dim) group_dim = dim;
        const size_t n_pts = accepted + 1u;
        float *peers = (float *)malloc(accepted * dim * sizeof(float));
        const float **points = (const float **)malloc((n_pts + 1u) * sizeof(*points));
        double *point_w = (double *)malloc((n_pts + 1u) * sizeof(double));
        float *merged_buf = (float *)malloc(dim * sizeof(float));
        float *cons_f = (float *)calloc(dim, sizeof(float));
        double *w_eff = (double *)calloc(accepted, sizeof(double));
        double *base_d = (double *)calloc(dim, sizeof(double));
        double *targ_d = (double *)calloc(dim, sizeof(double));
        double *step = (double *)calloc(dim, sizeof(double));
        double *cons_tan = (double *)calloc(dim, sizeof(double));
        blend_vel = (double *)calloc(dim, sizeof(double));
        int brc = 0;
        double wsum = 0.0;
        if (!peers || !points || !point_w || !merged_buf || !cons_f ||
            !w_eff || !base_d || !targ_d || !step || !cons_tan || !blend_vel) {
            fprintf(stderr, "aether_outer: out of memory for midpoint blend\n");
            brc = -1;
        }
        if (brc == 0) {
            for (size_t p = 0u; p < accepted; p++) {
                const double *src = pending + p * dim;
                for (size_t i = 0u; i < dim; i++) {
                    peers[p * dim + i] = (float)((double)base.params[i] + src[i]);
                }
                double denom = 1.0 + args.staleness_decay * pool_staleness[p];
                if (!(denom > args.eps)) denom = args.eps;
                w_eff[p] = pool_weights[p] / denom;
                if (!isfinite(w_eff[p]) || w_eff[p] < 0.0) { brc = -1; break; }
                wsum += w_eff[p];
            }
            if (brc == 0 && !(wsum > 0.0)) {
                fprintf(stderr, "aether_outer: no positive pool weight\n");
                brc = -1;
            }
        }
        if (brc == 0) {
            points[0] = base.params;
            point_w[0] = 1.0 - args.blend_alpha;
            for (size_t p = 0u; p < accepted; p++) {
                points[p + 1u] = peers + p * dim;
                point_w[p + 1u] = args.blend_alpha * (w_eff[p] / wsum);
            }
            brc = wubu_nest_midpoint_blend_multi(points, point_w, n_pts, dim,
                                                 group_dim, args.blend_mode,
                                                 args.curvature, args.max_bn2,
                                                 merged_buf, &brep);
            if (brc != 0) fprintf(stderr, "aether_outer: midpoint blend failed\n");
        }
        if (brc == 0) {
            for (size_t i = 0u; i < dim; i++) {
                base_d[i] = (double)base.params[i];
                targ_d[i] = (double)merged_buf[i];
            }
            wubu_riem_log_map(args.curvature, base_d, targ_d, step, dim);
            if (args.velocity_in &&
                outer_velocity_read(args.velocity_in, blend_vel, dim) != 0) {
                fprintf(stderr, "aether_outer: cannot read velocity %s\n",
                        args.velocity_in);
                brc = -1;
            }
        }
        if (brc == 0) {
            for (size_t i = 0u; i < dim; i++) {
                blend_vel[i] = args.momentum * blend_vel[i] + step[i];
                if (!isfinite(blend_vel[i])) { brc = -1; break; }
            }
        }
        if (brc == 0) {
            for (size_t i = 0u; i < dim; i++) {
                double nesterov = step[i] + args.momentum * blend_vel[i];
                step[i] = (1.0 - args.consensus_blend) * args.outer_lr *
                          nesterov;
                if (!isfinite(step[i])) { brc = -1; break; }
            }
        }
        if (brc == 0 && args.consensus_blend > 0.0) {
            WuBuNestMidpointReport crep;
            memset(&crep, 0, sizeof(crep));
            for (size_t p = 0u; p < accepted; p++) points[p] = peers + p * dim;
            brc = wubu_nest_midpoint_blend_multi(points, w_eff, accepted, dim,
                                                 group_dim,
                                                 WUBU_NEST_BLEND_EINSTEIN,
                                                 args.curvature, args.max_bn2,
                                                 cons_f, &crep);
            if (brc == 0) {
                for (size_t i = 0u; i < dim; i++) {
                    targ_d[i] = (double)cons_f[i];
                }
                wubu_riem_log_map(args.curvature, base_d, targ_d, cons_tan, dim);
                for (size_t i = 0u; i < dim; i++) {
                    step[i] += args.consensus_blend * cons_tan[i];
                    if (!isfinite(step[i])) { brc = -1; break; }
                }
            }
        }
        if (brc == 0) {
            wubu_riem_exp_map(args.curvature, base_d, step, targ_d, dim);
            double ratio = sqrt(args.max_bn2);
            if (wubu_absorb_clamp(targ_d, (uint32_t)dim, args.curvature,
                                  ratio, args.eps) != 0) brc = -1;
        }
        if (brc == 0) {
            for (size_t i = 0u; i < dim; i++) {
                if (!isfinite(targ_d[i])) { brc = -1; break; }
                double dv = targ_d[i] - (double)base.params[i];
                update_norm += dv * dv;
            }
            update_norm = sqrt(update_norm);
            if (brc == 0 && (!isfinite(update_norm) || update_norm > upd_limit)) {
                fprintf(stderr, "aether_outer: update norm %.6g exceeds limit %.6g\n",
                        update_norm, upd_limit);
                brc = -1;
            }
        }
        if (brc == 0) {
            for (size_t i = 0u; i < dim; i++) {
                double merged = targ_d[i];
                if (!isfinite(merged) || fabs(merged) > args.max_abs_param) {
                    fprintf(stderr, "aether_outer: merged parameter out of bounds\n");
                    brc = -1;
                    break;
                }
                base.params[i] = (float)merged;
            }
        }
        if (brc == 0) {
            double delta_sum = 0.0;
            for (size_t p = 0u; p < accepted; p++) delta_sum += pool_delta_norms[p];
            rep_mean_delta = delta_sum / (double)accepted;
            rep_weight_sum = wsum;
            rep_active = accepted;
            rep_momentum_norm = 0.0;
            for (size_t i = 0u; i < dim; i++) {
                rep_momentum_norm += blend_vel[i] * blend_vel[i];
            }
            rep_momentum_norm = sqrt(rep_momentum_norm);
            rep_max_bn2 = 0.0;
            for (size_t i = 0u; i < dim; i++) {
                rep_max_bn2 += targ_d[i] * targ_d[i];
            }
            rep_max_bn2 *= args.curvature;
        }
        free(peers);
        free(points);
        free(point_w);
        free(merged_buf);
        free(cons_f);
        free(w_eff);
        free(base_d);
        free(targ_d);
        free(step);
        free(cons_tan);
        if (brc != 0) {
            free(blend_vel);
            free(pending);
            free(zeros);
            wubu_free(&base);
            outer_args_free(&args);
            return 1;
        }
    } else {
    if (wubu_aether_sync_init(&st, zeros, &cfg, pool_weights, NULL) != 0) {
        fprintf(stderr, "aether_outer: aether_sync_init failed\n");
        free(pending);
        free(zeros);
        wubu_free(&base);
        outer_args_free(&args);
        return 1;
    }
    for (size_t p = 0u; p < accepted; p++) {
        WuBuAetherPool *pool = &st.pools[p];
        double *src = pending + p * dim;
        for (size_t i = 0u; i < dim; i++) {
            pool->pseudo_grad[i] = src[i];
            pool->local[i] = (double)base.params[i] + src[i];
        }
        pool->delta_norm = pool_delta_norms[p];
        pool->staleness = pool_staleness[p];
        pool->fresh = true;
        pool->online = true;
    }
    if (args.velocity_in) {
        if (outer_velocity_read(args.velocity_in, st.velocity, dim) != 0) {
            fprintf(stderr, "aether_outer: cannot read velocity %s\n",
                    args.velocity_in);
            wubu_aether_sync_free(&st);
            free(pending);
            free(zeros);
            wubu_free(&base);
            outer_args_free(&args);
            return 1;
        }
    }

    WuBuAetherRoundReport rep;
    memset(&rep, 0, sizeof(rep));
    if (wubu_aether_sync_outer_step(&st, &cfg, &rep) != 0 || !rep.advanced) {
        fprintf(stderr, "aether_outer: outer step failed or stalled\n");
        wubu_aether_sync_free(&st);
        free(pending);
        free(zeros);
        wubu_free(&base);
        outer_args_free(&args);
        return 1;
    }

    for (size_t i = 0u; i < dim; i++) {
        if (!isfinite(st.shared[i])) {
            fprintf(stderr, "aether_outer: non-finite update\n");
            wubu_aether_sync_free(&st);
            free(pending);
            free(zeros);
            wubu_free(&base);
            outer_args_free(&args);
            return 1;
        }
        update_norm += st.shared[i] * st.shared[i];
    }
    update_norm = sqrt(update_norm);
    if (!isfinite(update_norm) || update_norm > upd_limit) {
        fprintf(stderr, "aether_outer: update norm %.6g exceeds limit %.6g\n",
                update_norm, upd_limit);
        wubu_aether_sync_free(&st);
        free(pending);
        free(zeros);
        wubu_free(&base);
        outer_args_free(&args);
        return 1;
    }
    for (size_t i = 0u; i < dim; i++) {
        double merged = (double)base.params[i] + st.shared[i];
        if (!isfinite(merged) || fabs(merged) > args.max_abs_param) {
            fprintf(stderr, "aether_outer: merged parameter out of bounds\n");
            wubu_aether_sync_free(&st);
            free(pending);
            free(zeros);
            wubu_free(&base);
            outer_args_free(&args);
            return 1;
        }
        base.params[i] = (float)merged;
    }
    rep_mean_delta = rep.mean_geodesic_delta;
    rep_momentum_norm = rep.momentum_norm;
    rep_max_bn2 = rep.max_bn2;
    rep_weight_sum = rep.effective_weight_sum;
    rep_active = rep.active_pools;
    }

    base.step += args.step_add;
    base.tokens_seen += args.tokens_add;
    base.hive_sync_rounds += 1u;
    if (args.has_best_val_bpc) base.best_val_bpc = args.best_val_bpc;
    if (args.has_last_train_loss) base.last_train_loss = args.last_train_loss;

    double diloco_bpt = 0.0, sync_bpt = 0.0;
    if (wubu_aether_sync_comms(&cfg, accepted, &diloco_bpt, &sync_bpt) != 0) {
        diloco_bpt = -1.0;
        sync_bpt = -1.0;
    }
    double comms_reduction = (diloco_bpt > 0.0 && sync_bpt > 0.0)
                           ? (sync_bpt / diloco_bpt) : 0.0;

    int save_rc = wubu_save(&base, args.out_path, false);
    if (save_rc != 0) {
        fprintf(stderr, "aether_outer: wubu_save failed rc=%d\n", save_rc);
        wubu_aether_sync_free(&st);
        free(pending);
        free(zeros);
        wubu_free(&base);
        outer_args_free(&args);
        return 1;
    }
    if (args.velocity_out) {
        const double *vel_out = use_blend ? blend_vel : st.velocity;
        if (outer_velocity_write(args.velocity_out, vel_out, dim) != 0) {
            fprintf(stderr, "aether_outer: cannot write velocity %s\n",
                    args.velocity_out);
            wubu_aether_sync_free(&st);
            free(pending);
            free(zeros);
            wubu_free(&base);
            outer_args_free(&args);
            return 1;
        }
    }

    FILE *out = stdout;
    if (args.json_out) {
        out = fopen(args.json_out, "w");
        if (!out) {
            fprintf(stderr, "aether_outer: cannot write report %s\n",
                    args.json_out);
            wubu_aether_sync_free(&st);
            free(pending);
            free(zeros);
            wubu_free(&base);
            outer_args_free(&args);
            return 1;
        }
    }
    fprintf(out, "{\n");
    fprintf(out, "  \"schema\": \"wubu.sync_cluster.outer_report\",\n");
    fprintf(out, "  \"base\": "); outer_json_string(out, args.base_path);
    fprintf(out, ",\n  \"out\": "); outer_json_string(out, args.out_path);
    fprintf(out, ",\n  \"round\": %llu,\n", (unsigned long long)args.round);
    fprintf(out, "  \"params\": %zu,\n", dim);
    fprintf(out, "  \"accepted\": %zu,\n", accepted);
    fprintf(out, "  \"rejected_count\": %zu,\n", n_rejects);
    fprintf(out, "  \"rejected\": [");
    for (size_t i = 0u; i < n_rejects; i++) {
        fprintf(out, "%s{\"path\": ", i ? ", " : "");
        outer_json_string(out, rejects[i].path);
        fprintf(out, ", \"reason\": ");
        outer_json_string(out, rejects[i].reason);
        fprintf(out, "}");
    }
    fprintf(out, "],\n");
    fprintf(out, "  \"blend_mode\": %d,\n", args.blend_mode);
    fprintf(out, "  \"blend_mode_name\": ");
    outer_json_string(out, outer_blend_name(args.blend_mode));
    fprintf(out, ",\n  \"blend_alpha\": %.12g,\n", args.blend_alpha);
    fprintf(out, "  \"blend_groups\": %llu,\n", (unsigned long long)brep.groups);
    fprintf(out, "  \"blend_geodesic_groups\": %llu,\n",
            (unsigned long long)brep.geodesic_groups);
    fprintf(out, "  \"blend_fallback_groups\": %llu,\n",
            (unsigned long long)brep.fallback_groups);
    fprintf(out, "  \"blend_max_bn2\": %.12g,\n", brep.max_bn2);
    fprintf(out, "  \"blend_max_path_excess\": %.12g,\n", brep.max_path_excess);
    fprintf(out, "  \"blend_max_step_ratio\": %.12g,\n", brep.max_step_ratio);
    fprintf(out, "  \"active_pools\": %zu,\n", rep_active);
    fprintf(out, "  \"effective_weight_sum\": %.12g,\n", rep_weight_sum);
    fprintf(out, "  \"mean_geodesic_delta\": %.12g,\n", rep_mean_delta);
    fprintf(out, "  \"momentum_norm\": %.12g,\n", rep_momentum_norm);
    fprintf(out, "  \"update_norm\": %.12g,\n", update_norm);
    fprintf(out, "  \"max_bn2\": %.12g,\n", rep_max_bn2);
    fprintf(out, "  \"diloco_bytes_per_token\": %.12g,\n", diloco_bpt);
    fprintf(out, "  \"sync_bytes_per_token\": %.12g,\n", sync_bpt);
    fprintf(out, "  \"comms_reduction\": %.12g,\n", comms_reduction);
    fprintf(out, "  \"tokens_per_worker\": %llu,\n",
            (unsigned long long)args.tokens_per_worker);
    fprintf(out, "  \"inner_steps\": %zu,\n", args.inner_steps);
    fprintf(out, "  \"steps\": %llu,\n", (unsigned long long)base.step);
    fprintf(out, "  \"tokens_seen\": %llu,\n", (unsigned long long)base.tokens_seen);
    fprintf(out, "  \"max_staleness\": %llu,\n", (unsigned long long)args.max_staleness);
    fprintf(out, "  \"outer_lr\": %.12g,\n", args.outer_lr);
    fprintf(out, "  \"momentum\": %.12g,\n", args.momentum);
    fprintf(out, "  \"staleness_decay\": %.12g,\n", args.staleness_decay);
    fprintf(out, "  \"curvature\": %.12g,\n", args.curvature);
    fprintf(out, "  \"max_bn2_config\": %.12g\n", args.max_bn2);
    fprintf(out, "}\n");
    if (args.json_out) fclose(out);

    for (size_t i = 0u; i < n_rejects; i++) {
        free(rejects[i].path);
        free(rejects[i].reason);
    }
    free(blend_vel);
    wubu_aether_sync_free(&st);
    free(pending);
    free(zeros);
    wubu_free(&base);
    outer_args_free(&args);
    return 0;
}