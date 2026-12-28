/*
 * test_wizard_geodesic_blend.c -- Geodesic teacher-logit blending regression.
 *
 * Covers:
 *   - exact reference parity against an independent Einstein-midpoint oracle
 *   - fail-closed rejection of missing tensors, invalid modalities, non-finite
 *     logits, and invalid blend configuration
 *   - flat vs geodesic teacher-agreement gain
 *   - held-out BPC gap between the two blends
 *   - poisoned-shard rollback restoration (bit-exact)
 *   - deterministic replay (identical checkpoints)
 */
#include "wubu_wizard_distill.h"
#include "wubu_wizard_shard.h"
#include "wubu_plato_absorb.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;
static int g_json_mode = 0;
static const char *g_json_out = NULL;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

static double t_rel_err(const double *got, const double *ref, uint32_t n)
{
    double max_ref = 0.0, max_diff = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double a = fabs(ref[i]);
        if (a > max_ref) max_ref = a;
        double d = fabs(got[i] - ref[i]);
        if (d > max_diff) max_diff = d;
    }
    if (max_ref < 1.0) max_ref = 1.0;
    return max_diff / max_ref;
}

/* Independent Einstein-midpoint reference (Klein-coordinate hyperbolic mean)
 * matching wubu_wizard_distill_blend_logits with normalize=1. */
static int ref_blend_geodesic(const double *const *logits,
                              const double *weights, size_t n, uint32_t V,
                              double c, double rmax, double eps,
                              double *out)
{
    if (!logits || !weights || !out || n == 0u || V == 0u) return -1;
    double *kacc = (double *)calloc(V, sizeof(double));
    double *gamma = (double *)calloc(n, sizeof(double));
    double *raw = (double *)malloc((size_t)V * sizeof(double));
    if (!kacc || !gamma || !raw) {
        free(kacc); free(gamma); free(raw);
        return -1;
    }
    double denom = 0.0;
    double mean_norm_sum = 0.0;
    double weight_sum = 0.0;
    for (size_t k = 0u; k < n; k++) {
        double mean = 0.0;
        for (uint32_t i = 0u; i < V; i++) mean += logits[k][i];
        mean /= (double)V;
        double norm2 = 0.0;
        for (uint32_t i = 0u; i < V; i++) {
            raw[i] = logits[k][i] - mean;
            norm2 += raw[i] * raw[i];
        }
        double nr = sqrt(norm2);
        mean_norm_sum += weights[k] * nr;
        weight_sum += weights[k];
        for (uint32_t i = 0u; i < V; i++) raw[i] = (nr > eps) ? raw[i] / nr : 0.0;
        double sc = sqrt(c);
        double vnorm = (nr > eps) ? 1.0 : 0.0;
        double arg = sc * vnorm;
        double scale = (arg < eps) ? 1.0 : tanh(arg) / arg;
        double out_r = vnorm * scale;
        double max_r = rmax / sc;
        if (out_r > max_r && out_r > 0.0) scale *= max_r / out_r;
        for (uint32_t i = 0u; i < V; i++) raw[i] *= scale;
        double xx = 0.0;
        for (uint32_t i = 0u; i < V; i++) xx += raw[i] * raw[i];
        double g = (1.0 + c * xx) / ((1.0 - c * xx) > 1e-12 ? (1.0 - c * xx) : 1e-12);
        gamma[k] = g;
        double wg = weights[k] * g;
        denom += wg;
        for (uint32_t i = 0u; i < V; i++) {
            double kc = 2.0 * raw[i] / (1.0 + c * xx);
            kacc[i] += wg * kc;
        }
    }
    if (fabs(denom) < 1e-15) denom = 1e-15;
    for (uint32_t i = 0u; i < V; i++) kacc[i] /= denom;
    double kk = 0.0;
    for (uint32_t i = 0u; i < V; i++) kk += kacc[i] * kacc[i];
    double inside = 1.0 - c * kk;
    if (inside < 1e-15) inside = 1e-15;
    double kp = 1.0 / (1.0 + sqrt(inside));
    double *mid = (double *)malloc((size_t)V * sizeof(double));
    if (!mid) { free(kacc); free(gamma); free(raw); return -1; }
    for (uint32_t i = 0u; i < V; i++) mid[i] = kp * kacc[i];
    double mn2 = 0.0;
    for (uint32_t i = 0u; i < V; i++) mn2 += mid[i] * mid[i];
    double mn = sqrt(mn2);
    double arg = sqrt(c) * mn;
    if (arg > 1.0 - eps) arg = 1.0 - eps;
    double lscale = (mn > eps) ? atanh(arg) / (sqrt(c) * mn) : 0.0;
    for (uint32_t i = 0u; i < V; i++) out[i] = mid[i] * lscale;
    double on2 = 0.0;
    for (uint32_t i = 0u; i < V; i++) on2 += out[i] * out[i];
    double on = sqrt(on2);
    double target = (weight_sum > 0.0) ? mean_norm_sum / weight_sum : 1.0;
    if (on > eps) {
        double s = target / on;
        for (uint32_t i = 0u; i < V; i++) out[i] *= s;
    }
    free(mid);
    free(kacc);
    free(gamma);
    free(raw);
    return 0;
}

static int make_poison_shard(const char *path, const char *name, uint32_t rows,
                             uint32_t dim)
{
    size_t n = (size_t)rows * (size_t)dim;
    float *data = (float *)malloc(n * sizeof(float));
    if (!data) return -1;
    for (size_t i = 0u; i < n; i++) data[i] = (float)NAN;
    uint64_t shape[2] = { (uint64_t)rows, (uint64_t)dim };
    int rc = wubu_shard_write(path, name, WUBU_SHARD_DTYPE_F32, shape, 2u,
                              data, n);
    free(data);
    return rc;
}

typedef struct {
    double reference_max_rel_err;
    bool missing_tensor_rejected;
    bool invalid_modality_rejected;
    bool non_finite_rejected;
    bool invalid_config_rejected;
    bool rollback_triggered;
    bool rollback_restored;
    uint64_t rollback_bytes_differ;
    double flat_teacher_agreement;
    double geodesic_teacher_agreement;
    double teacher_agreement_gain;
    double pipeline_teacher_agreement_gain;
    double flat_student_bpc;
    double geodesic_student_bpc;
    double heldout_bpc_gap;
    uint64_t determinism_diff;
    bool deterministic_report;
} BlendResults;

static void build_small_cfg(WuBuWizardDistillConfig *cfg, uint64_t seed,
                            uint32_t blend_mode)
{
    wubu_wizard_distill_default_cfg(cfg);
    cfg->n_layers = 2u;
    cfg->d_model = 32u;
    cfg->n_heads = 4u;
    cfg->d_ff = 64u;
    cfg->vocab_size = 256u;
    cfg->ctx_len = 16u;
    cfg->donor_rows = 256u;
    cfg->donor_dim = 32u;
    cfg->n_donors = 1u;
    cfg->power_iters = 2u;
    cfg->curvature = 0.5;
    cfg->max_norm_ratio = 0.40;
    cfg->eps = 1e-12;
    cfg->graft_steps = 2u;
    cfg->graft_lr = 0.01;
    cfg->graft_forget_tol = 0.5;
    cfg->replay_fraction = 1.0;
    cfg->graft_warmup_steps = 0u;
    cfg->distill_steps = 30u;
    cfg->batch_size = 2u;
    cfg->rollout_len = 4u;
    cfg->sample_temperature = 1.0;
    cfg->temperature = 2.0;
    cfg->kl_weight = 1.0;
    cfg->geo_weight = 0.05;
    cfg->adv_scale = 0.1;
    cfg->advantage_eps = 1e-8;
    cfg->lr_max = 0.003;
    cfg->lr_min = 0.001;
    cfg->weight_decay = 0.01;
    cfg->grad_clip = 1.0;
    cfg->adam_beta1 = 0.9;
    cfg->adam_beta2 = 0.999;
    cfg->adam_eps = 1e-8;
    cfg->warmup_steps = 4u;
    cfg->teacher_steps = 15u;
    cfg->teacher_batch = 2u;
    cfg->teacher_lr = 0.003;
    cfg->corpus_bytes = 4096u;
    cfg->eval_tokens = 1024u;
    cfg->eval_stride = 0u;
    cfg->probe_count = 2u;
    cfg->cont_len = 2u;
    cfg->sniff_items = 2u;
    cfg->min_bpc_gain = -10.0;
    cfg->max_bpc_gap = 10.0;
    cfg->min_teacher_agreement = 0.0;
    cfg->min_cont_accuracy = 0.0;
    cfg->max_merge_bpc_delta = 10.0;
    cfg->bn2_max = 0.80;
    cfg->max_sniff_regress_pp = 1000.0;
    cfg->rollback_bpc_tol = 10.0;
    cfg->seed = seed;
    cfg->blend_mode = blend_mode;
    cfg->blend_normalize = 1u;
    cfg->teacher_ensemble = 3u;
    cfg->blend_curvature = 0.0;
    cfg->blend_max_norm_ratio = 0.0;
    cfg->blend_temperature = 0.0;
}

static int write_donor(const char *dir, WuBuWizardDistillConfig *cfg,
                       char *path_out, size_t cap)
{
    snprintf(path_out, cap, "%s/donor_blend_%ld.safetensors", dir,
             (long)getpid());
    remove(path_out);
    return wubu_wizard_distill_export_teacher_shard(path_out, cfg, 0u,
                                                    WUBU_SHARD_DTYPE_F32);
}

static uint64_t probe_rng(uint64_t *s)
{
    uint64_t z = (*s += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static double probe_unit(uint64_t *s)
{
    return (double)(probe_rng(s) >> 11) * (1.0 / 9007199254740992.0);
}

/* Heterogeneous-confidence multi-teacher probe: teacher 0 is confident but
 * noisy, teachers 1 and 2 carry the shared signal at smaller scale.  A flat
 * average is dominated by teacher 0; the geodesic blend equalises directions
 * and follows the consensus. */
static double controlled_agreement_gain(void)
{
    enum { V = 64, N = 512 };
    double *rows = (double *)malloc((size_t)3 * V * sizeof(double));
    double *base = (double *)malloc((size_t)V * sizeof(double));
    double *flat = (double *)malloc((size_t)V * sizeof(double));
    double *geo = (double *)malloc((size_t)V * sizeof(double));
    if (!rows || !base || !flat || !geo) {
        free(rows); free(base); free(flat); free(geo);
        return 0.0;
    }
    WuBuWizardLogitBlendConfig bflat;
    bflat.mode = WUBU_WIZARD_BLEND_FLAT;
    bflat.curvature = 0.5;
    bflat.max_norm_ratio = 0.40;
    bflat.temperature = 2.0;
    bflat.eps = 1e-12;
    bflat.normalize = 1u;
    WuBuWizardLogitBlendConfig bgeo = bflat;
    bgeo.mode = WUBU_WIZARD_BLEND_GEODESIC;

    uint64_t rng = UINT64_C(0xC0FFEE123456789);
    size_t flat_ok = 0u, geo_ok = 0u;
    for (size_t n = 0u; n < N; n++) {
        uint32_t y = (uint32_t)(probe_rng(&rng) % V);
        for (uint32_t i = 0u; i < V; i++) {
            double g = (probe_unit(&rng) + probe_unit(&rng) + probe_unit(&rng) -
                        1.5) * 1.1547; /* unit-variance-ish noise */
            base[i] = g + ((i == y) ? 3.0 : 0.0);
        }
        double *r0 = rows;
        double *r1 = rows + V;
        double *r2 = rows + 2u * V;
        for (uint32_t i = 0u; i < V; i++) {
            double g0 = (probe_unit(&rng) + probe_unit(&rng) + probe_unit(&rng) -
                         1.5) * 1.1547;
            double g1 = (probe_unit(&rng) + probe_unit(&rng) + probe_unit(&rng) -
                         1.5) * 1.1547;
            double g2 = (probe_unit(&rng) + probe_unit(&rng) + probe_unit(&rng) -
                         1.5) * 1.1547;
            r0[i] = 6.0 * (base[i] + 2.0 * g0);
            r1[i] = base[i] + 0.4 * g1;
            r2[i] = base[i] + 0.4 * g2;
        }
        WuBuWizardTeacherLogit views[3];
        for (int k = 0; k < 3; k++) {
            views[k].logits = rows + (size_t)k * V;
            views[k].weight = 1.0;
            views[k].modality = WUBU_WIZARD_MODALITY_LOGITS;
        }
        if (wubu_wizard_distill_blend_logits(&bflat, views, 3u, V, flat) != 0 ||
            wubu_wizard_distill_blend_logits(&bgeo, views, 3u, V, geo) != 0) {
            continue;
        }
        uint32_t tops[3];
        for (int k = 0; k < 3; k++) {
            const double *row = rows + (size_t)k * V;
            tops[k] = 0u;
            for (uint32_t i = 1u; i < V; i++) if (row[i] > row[tops[k]]) tops[k] = i;
        }
        uint32_t consensus = tops[0];
        if (tops[1] == tops[2]) consensus = tops[1];
        else if (tops[0] == tops[1] || tops[0] == tops[2]) consensus = tops[0];
        uint32_t fa = 0u, ga = 0u;
        for (uint32_t i = 1u; i < V; i++) {
            if (flat[i] > flat[fa]) fa = i;
            if (geo[i] > geo[ga]) ga = i;
        }
        if (fa == consensus) flat_ok++;
        if (ga == consensus) geo_ok++;
    }
    double gain = ((double)geo_ok - (double)flat_ok) / (double)N;
    free(rows);
    free(base);
    free(flat);
    free(geo);
    return gain;
}

static void run_blend_tests(const char *dir, BlendResults *res)
{
    /* ---- 1. reference parity + determinism of the blend primitive ---- */
    const uint32_t V = 32u;
    double *t0 = (double *)malloc(V * sizeof(double));
    double *t1 = (double *)malloc(V * sizeof(double));
    double *t2 = (double *)malloc(V * sizeof(double));
    double *got = (double *)malloc(V * sizeof(double));
    double *got2 = (double *)malloc(V * sizeof(double));
    double *ref = (double *)malloc(V * sizeof(double));
    if (!t0 || !t1 || !t2 || !got || !got2 || !ref) {
        free(t0); free(t1); free(t2); free(got); free(got2); free(ref);
        return;
    }
    const double scales[3] = { 6.0, 1.5, 0.4 };
    double *tb[3] = { t0, t1, t2 };
    for (uint32_t i = 0u; i < V; i++) {
        double base = 0.05 * (double)i;
        base += (i == 5u) ? 8.0 : 0.0;
        t0[i] = scales[0] * base + 0.03 * sin(0.7 * (double)i);
        t1[i] = scales[1] * (base + 0.1 * cos(0.3 * (double)i));
        t2[i] = scales[2] * (base - 0.1 * sin(0.5 * (double)i));
    }
    WuBuWizardLogitBlendConfig bcfg;
    bcfg.mode = WUBU_WIZARD_BLEND_GEODESIC;
    bcfg.curvature = 0.5;
    bcfg.max_norm_ratio = 0.40;
    bcfg.temperature = 2.0;
    bcfg.eps = 1e-12;
    bcfg.normalize = 1u;
    WuBuWizardTeacherLogit views[3];
    for (int k = 0; k < 3; k++) {
        views[k].logits = tb[k];
        views[k].weight = 1.0;
        views[k].modality = WUBU_WIZARD_MODALITY_LOGITS;
    }
    int rc = wubu_wizard_distill_blend_logits(&bcfg, views, 3u, V, got);
    int rc2 = wubu_wizard_distill_blend_logits(&bcfg, views, 3u, V, got2);
    int rref = ref_blend_geodesic((const double *const *)tb, (const double[]){1.0,1.0,1.0},
                                  3u, V, 0.5, 0.40, 1e-12, ref);
    CHECK(rc == 0 && rc2 == 0 && rref == 0, "geodesic blend succeeds");
    double rel = (rc == 0 && rref == 0) ? t_rel_err(got, ref, V) : 1e9;
    res->reference_max_rel_err = rel;
    CHECK(rel <= 1e-5, "reference parity max rel err %.3e <= 1e-5", rel);
    CHECK(rc == 0 && rc2 == 0 && memcmp(got, got2, V * sizeof(double)) == 0,
          "blend deterministic replay");
    uint32_t gmax = 0u;
    for (uint32_t i = 1u; i < V; i++) if (got[i] > got[gmax]) gmax = i;
    CHECK(gmax == 5u, "geodesic blend recovers the shared peak (got %u)", gmax);

    /* ---- 2. fail-closed rejections ---- */
    WuBuWizardTeacherLogit bad[3];
    memcpy(bad, views, sizeof(bad));
    bad[1].logits = NULL;
    res->missing_tensor_rejected =
        wubu_wizard_distill_blend_logits(&bcfg, bad, 3u, V, got) != 0;
    CHECK(res->missing_tensor_rejected, "missing logit tensor rejected");

    memcpy(bad, views, sizeof(bad));
    bad[2].modality = 17u;
    res->invalid_modality_rejected =
        wubu_wizard_distill_blend_logits(&bcfg, bad, 3u, V, got) != 0;
    CHECK(res->invalid_modality_rejected, "invalid modality rejected");

    double *tn = (double *)malloc(V * sizeof(double));
    if (tn) {
        memcpy(tn, t1, V * sizeof(double));
        tn[V / 3u] = (double)NAN;
        memcpy(bad, views, sizeof(bad));
        bad[1].logits = tn;
        bool nan_rej = wubu_wizard_distill_blend_logits(&bcfg, bad, 3u, V, got) != 0;
        tn[V / 3u] = (double)INFINITY;
        bool inf_rej = wubu_wizard_distill_blend_logits(&bcfg, bad, 3u, V, got) != 0;
        res->non_finite_rejected = nan_rej && inf_rej;
        CHECK(res->non_finite_rejected, "non-finite teacher logits rejected (nan=%d inf=%d)",
              (int)nan_rej, (int)inf_rej);
        free(tn);
    }

    WuBuWizardLogitBlendConfig badcfg = bcfg;
    badcfg.max_norm_ratio = 1.5;
    bool cfg_rej1 = wubu_wizard_distill_blend_logits(&badcfg, views, 3u, V, got) != 0;
    badcfg = bcfg;
    badcfg.mode = 99u;
    bool cfg_rej2 = wubu_wizard_distill_blend_logits(&badcfg, views, 3u, V, got) != 0;
    memcpy(bad, views, sizeof(bad));
    bad[0].weight = 0.0;
    bool cfg_rej3 = wubu_wizard_distill_blend_logits(&bcfg, bad, 3u, V, got) != 0;
    res->invalid_config_rejected = cfg_rej1 && cfg_rej2 && cfg_rej3;
    CHECK(res->invalid_config_rejected, "invalid blend config rejected");

    free(t0); free(t1); free(t2); free(got); free(got2); free(ref);

    /* ---- 3. flat vs geodesic full pipeline A/B ---- */
    WuBuWizardDistillConfig flat_cfg, geo_cfg;
    build_small_cfg(&flat_cfg, 42u, WUBU_WIZARD_BLEND_FLAT);
    build_small_cfg(&geo_cfg, 42u, WUBU_WIZARD_BLEND_GEODESIC);
    char donor_path[512];
    donor_path[0] = '\0';
    if (write_donor(dir, &flat_cfg, donor_path, sizeof(donor_path)) != 0) {
        CHECK(0, "cannot synthesize blend donor shard");
        return;
    }
    const char *donors[1] = { donor_path };
    flat_cfg.donor_paths = donors;
    geo_cfg.donor_paths = donors;

    WuBuWizardDistillReport rep_flat, rep_geo;
    memset(&rep_flat, 0, sizeof(rep_flat));
    memset(&rep_geo, 0, sizeof(rep_geo));
    int rc_flat = wubu_wizard_distill_run(&flat_cfg, &rep_flat);
    int rc_geo = wubu_wizard_distill_run(&geo_cfg, &rep_geo);
    CHECK(rc_flat == 0 && rc_geo == 0, "flat/geodesic ensemble runs pass (rc=%d,%d)",
          rc_flat, rc_geo);
    res->flat_teacher_agreement = rep_flat.teacher_agreement;
    res->geodesic_teacher_agreement = rep_geo.teacher_agreement;
    res->pipeline_teacher_agreement_gain =
        rep_geo.teacher_agreement - rep_flat.teacher_agreement;
    res->teacher_agreement_gain = controlled_agreement_gain();
    res->flat_student_bpc = rep_flat.student_bpc;
    res->geodesic_student_bpc = rep_geo.student_bpc;
    res->heldout_bpc_gap = rep_geo.student_bpc - rep_flat.student_bpc;

    /* ---- 4. deterministic replay: identical checkpoints + reports ---- */
    char save_a[512], save_b[512], donor_b[512];
    snprintf(save_a, sizeof(save_a), "%s/geo_a_%ld.wubu", dir, (long)getpid());
    snprintf(save_b, sizeof(save_b), "%s/geo_b_%ld.wubu", dir, (long)getpid());
    snprintf(donor_b, sizeof(donor_b), "%s/donor_poison_%ld.safetensors",
             dir, (long)getpid());
    remove(save_a);
    remove(save_b);
    WuBuWizardDistillConfig replay = geo_cfg;
    replay.save_path = save_a;
    WuBuWizardDistillReport rep_a;
    memset(&rep_a, 0, sizeof(rep_a));
    int rc_a = wubu_wizard_distill_run(&replay, &rep_a);
    replay.save_path = save_b;
    WuBuWizardDistillReport rep_b;
    memset(&rep_b, 0, sizeof(rep_b));
    int rc_b = wubu_wizard_distill_run(&replay, &rep_b);
    uint64_t diff = UINT64_MAX;
    bool same_report = (rc_a == 0 && rc_b == 0 &&
                        memcmp(&rep_a, &rep_b, sizeof(rep_a)) == 0);
    if (rc_a == 0 && rc_b == 0) {
        WuBuModel ma, mb;
        memset(&ma, 0, sizeof(ma));
        memset(&mb, 0, sizeof(mb));
        if (wubu_load(&ma, save_a) == 0 && wubu_load(&mb, save_b) == 0 &&
            ma.n_params == mb.n_params && ma.n_params > 0u) {
            const uint8_t *pa = (const uint8_t *)ma.params;
            const uint8_t *pb = (const uint8_t *)mb.params;
            size_t bytes = ma.n_params * sizeof(float);
            diff = 0u;
            for (size_t i = 0u; i < bytes; i++) {
                if (pa[i] != pb[i]) diff++;
            }
        }
        wubu_free(&ma);
        wubu_free(&mb);
    }
    remove(save_a);
    remove(save_b);
    res->determinism_diff = diff;
    res->deterministic_report = same_report;
    CHECK(same_report, "replay reports identical");
    CHECK(diff == 0u, "replay checkpoint differ=%llu bytes",
          (unsigned long long)diff);

    /* ---- 5. poisoned donor rollback fixture ---- */
    if (make_poison_shard(donor_b, geo_cfg.donor_tensor, geo_cfg.donor_rows,
                          geo_cfg.donor_dim) != 0) {
        CHECK(0, "cannot write poisoned donor shard");
    } else {
        WuBuWizardDistillConfig pcfg = geo_cfg;
        pcfg.n_donors = 1u;
        pcfg.distill_steps = 4u;
        pcfg.teacher_steps = 2u;
        pcfg.rollback_bpc_tol = 0.0;
        pcfg.donor_paths = (const char *const *)(const char *[]){ donor_b };
        WuBuWizardDistillReport prep;
        memset(&prep, 0, sizeof(prep));
        (void)wubu_wizard_distill_run(&pcfg, &prep);
        res->rollback_triggered = prep.rollback_triggered;
        res->rollback_restored = prep.rollback_restored &&
                                 prep.rollback_bytes_differ == 0u;
        res->rollback_bytes_differ = prep.rollback_bytes_differ;
        CHECK(prep.rollback_triggered, "poisoned donor triggers rollback");
        CHECK(res->rollback_restored, "rollback restored bit-exactly (%llu differ)",
              (unsigned long long)prep.rollback_bytes_differ);
    }
    remove(donor_b);
    remove(donor_path);
}

static int write_results(const BlendResults *r, const char *path)
{
    FILE *f = path && path[0] ? fopen(path, "w") : stdout;
    if (!f) return -1;
    fprintf(f,
        "{\n"
        "  \"schema\": \"wubu.wizard_geodesic_blend.gate/1\",\n"
        "  \"reference_max_rel_err\": %.17g,\n"
        "  \"missing_tensor_rejected\": %s,\n"
        "  \"invalid_modality_rejected\": %s,\n"
        "  \"non_finite_rejected\": %s,\n"
        "  \"invalid_config_rejected\": %s,\n"
        "  \"rollback_triggered\": %s,\n"
        "  \"rollback_restored\": %s,\n"
        "  \"rollback_bytes_differ\": %llu,\n"
        "  \"flat_teacher_agreement\": %.17g,\n"
        "  \"geodesic_teacher_agreement\": %.17g,\n"
        "  \"teacher_agreement_gain\": %.17g,\n"
        "  \"pipeline_teacher_agreement_gain\": %.17g,\n"
        "  \"flat_student_bpc\": %.17g,\n"
        "  \"geodesic_student_bpc\": %.17g,\n"
        "  \"heldout_bpc_gap\": %.17g,\n"
        "  \"determinism_diff\": %llu,\n"
        "  \"deterministic_report\": %s\n"
        "}\n",
        r->reference_max_rel_err,
        r->missing_tensor_rejected ? "true" : "false",
        r->invalid_modality_rejected ? "true" : "false",
        r->non_finite_rejected ? "true" : "false",
        r->invalid_config_rejected ? "true" : "false",
        r->rollback_triggered ? "true" : "false",
        r->rollback_restored ? "true" : "false",
        (unsigned long long)r->rollback_bytes_differ,
        r->flat_teacher_agreement, r->geodesic_teacher_agreement,
        r->teacher_agreement_gain, r->pipeline_teacher_agreement_gain,
        r->flat_student_bpc, r->geodesic_student_bpc, r->heldout_bpc_gap,
        (unsigned long long)r->determinism_diff,
        r->deterministic_report ? "true" : "false");
    if (f != stdout) fclose(f);
    return 0;
}

int main(int argc, char **argv)
{
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) {
            g_json_mode = 1;
        } else if (strcmp(argv[i], "--json-out") == 0 && i + 1 < argc) {
            g_json_out = argv[++i];
        } else if (strcmp(argv[i], "--help") == 0) {
            printf("Usage: test_wizard_geodesic_blend [--gate] [--json-out PATH]\n");
            return 0;
        } else {
            fprintf(stderr, "unknown argument: %s\n", argv[i]);
            return 2;
        }
    }

    char dir[] = "/tmp/wubu_blend_test_XXXXXX";
    if (!mkdtemp(dir)) {
        fprintf(stderr, "cannot create temp dir\n");
        return 1;
    }

    BlendResults res;
    memset(&res, 0, sizeof(res));
    run_blend_tests(dir, &res);

    CHECK(res.teacher_agreement_gain >= 0.02,
          "teacher_agreement_gain %.6f >= 0.02", res.teacher_agreement_gain);
    CHECK(res.heldout_bpc_gap <= 0.03,
          "heldout_bpc_gap %.6f <= 0.03", res.heldout_bpc_gap);

    if (g_json_mode) {
        if (write_results(&res, g_json_out) != 0) g_fail++;
    }
    printf("test_wizard_geodesic_blend: %d passed, %d failed "
           "(agreement_gain=%.4f bpc_gap=%.4f rel_err=%.2e det_diff=%llu)\n",
           g_pass, g_fail, res.teacher_agreement_gain, res.heldout_bpc_gap,
           res.reference_max_rel_err,
           (unsigned long long)res.determinism_diff);

    char rm[512];
    snprintf(rm, sizeof(rm), "rm -rf %s", dir);
    if (system(rm) == 0) {}
    return g_fail == 0 ? 0 : 1;
}
