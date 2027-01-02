/*
 * test_wizard_distill.c -- Merge-Once-Then-Distill teacher-shard distillation
 * regression tests + Gate AJ report generator.
 *
 * Unit mode covers:
 *   - BF16/F16 decode round-trip through wubu_shard_write/read
 *   - wrong-shape shard rejection
 *   - NaN teacher-logit rejection
 *   - missing shard-file rejection
 *   - poisoned-shard rollback fixture (bit-exact weight restoration)
 *   - held-out teacher/student agreement + full numeric gate pass
 *
 * Gate mode (`--gate`) runs the full recipe on a larger held-out set, fills
 * every fixture, and writes the JSON report validated by
 * scripts/wubu_wizard_distill_gate.py.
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

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

static uint64_t t_rng(uint64_t *s)
{
    uint64_t z = (*s += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static double t_unit(uint64_t *s)
{
    return (double)(t_rng(s) >> 11) * (1.0 / 9007199254740992.0);
}

static double synth_value(uint64_t seed, uint64_t row, uint32_t col)
{
    uint64_t rng = seed ^ (row * UINT64_C(0x9E3779B97F4A7C15) + (uint64_t)col);
    double a = t_unit(&rng) * 6.2831853071795864769;
    double b = t_unit(&rng) * 6.2831853071795864769;
    return 0.55 * sin(a) + 0.45 * cos(0.37 * (double)(row + 1u) + b);
}

static int make_shard(const char *path, const char *name, uint32_t rows,
                      uint32_t dim, uint64_t seed, int poison,
                      WuBuShardDtype dtype)
{
    size_t n = (size_t)rows * (size_t)dim;
    float *data = (float *)malloc(n * sizeof(float));
    if (!data) return -1;
    uint64_t rng = seed ^ UINT64_C(0x5152535455565758);
    for (size_t i = 0u; i < n; i++) {
        if (poison) {
            /* Non-finite poison: the shard reader must reject it and the
             * merge-once path must roll back to the pre-merge weights
             * bit-exactly, independent of the student RNG seed. */
            data[i] = (float)NAN;
        } else {
            uint32_t r = (uint32_t)(i / dim);
            uint32_t c = (uint32_t)(i % dim);
            data[i] = (float)synth_value(seed, (uint64_t)r, c);
        }
    }
    (void)rng;
    uint64_t shape[2] = { (uint64_t)rows, (uint64_t)dim };
    int rc = wubu_shard_write(path, name, dtype, shape, 2u, data, n);
    free(data);
    return rc;
}

/* ------------------------------------------------------------------------- *
 * Fixtures
 * ------------------------------------------------------------------------- */

static int make_shard_dtype(const char *path, const char *name, uint32_t rows,
                            uint32_t dim, WuBuShardDtype dtype,
                            const float *vals, const float *unused, size_t n);

static bool fixture_roundtrip(const char *dir)
{
    char path[512];
    snprintf(path, sizeof(path), "%s/distill_rt_%ld.safetensors", dir,
             (long)getpid());
    remove(path);

    const uint32_t rows = 4u, dim = 8u;
    size_t n = (size_t)rows * dim;
    float *vals = (float *)malloc(n * sizeof(float));
    if (!vals) return false;
    for (size_t i = 0u; i < n; i++) {
        /* Values exactly representable in both BF16 and F16. */
        vals[i] = (float)((int)(i % 9u) - 4) * 0.5f;
    }

    bool ok_bf16 = false, ok_f16 = false;
    for (int pass = 0; pass < 2; pass++) {
        WuBuShardDtype dt = (pass == 0) ? WUBU_SHARD_DTYPE_BF16
                                        : WUBU_SHARD_DTYPE_F16;
        if (make_shard_dtype(path, "w", rows, dim, dt, vals, vals, n) != 0) {
            continue;
        }
        WuBuShard sh;
        memset(&sh, 0, sizeof(sh));
        if (wubu_shard_load_header(path, &sh) != 0) continue;
        const WuBuShardTensorInfo *ti = wubu_shard_find(&sh, "w");
        bool ok = (ti != NULL);
        if (ok) {
            float *out = (float *)malloc(n * sizeof(float));
            size_t got = 0u;
            if (!out || wubu_shard_read_tensor_full(path, &sh, ti, out, n,
                                                    &got) != 0 || got != n) {
                ok = false;
            } else {
                for (size_t i = 0u; i < n; i++) {
                    float expect = (pass == 0)
                                 ? wubu_bf16_to_f32(wubu_f32_to_bf16(vals[i]))
                                 : wubu_f16_to_f32(wubu_f32_to_f16(vals[i]));
                    if (fabsf(out[i] - expect) > 0.0f) { ok = false; break; }
                }
            }
            free(out);
        }
        wubu_shard_free(&sh);
        if (pass == 0) ok_bf16 = ok;
        else ok_f16 = ok;
    }
    free(vals);
    remove(path);
    return ok_bf16 && ok_f16;
}

static bool fixture_wrong_shape(const char *dir, const WuBuWizardDistillConfig *cfg)
{
    char path[512];
    snprintf(path, sizeof(path), "%s/distill_wrong_%ld.safetensors", dir,
             (long)getpid());
    remove(path);
    if (make_shard(path, cfg->donor_tensor, cfg->donor_rows + 1u,
                   cfg->donor_dim, cfg->seed, 0, WUBU_SHARD_DTYPE_F32) != 0) {
        return false;
    }
    size_t n = (size_t)cfg->donor_rows * (size_t)cfg->donor_dim;
    double *ball = (double *)malloc(n * sizeof(double));
    if (!ball) { remove(path); return false; }
    size_t got = 0u;
    int rc = wubu_wizard_distill_read_donor(cfg, path, ball, n, &got, NULL);
    free(ball);
    remove(path);
    return rc != 0;
}

static bool fixture_missing(const WuBuWizardDistillConfig *cfg)
{
    size_t n = (size_t)cfg->donor_rows * (size_t)cfg->donor_dim;
    double *ball = (double *)malloc(n * sizeof(double));
    if (!ball) return false;
    size_t got = 0u;
    int rc = wubu_wizard_distill_read_donor(
        cfg, "/nonexistent/wubu_wizard_distill_missing.safetensors",
        ball, n, &got, NULL);
    free(ball);
    return rc != 0;
}

static bool fixture_nan_logit(const WuBuWizardDistillConfig *cfg)
{
    uint32_t V = cfg->vocab_size ? cfg->vocab_size : WUBU_MODEL_VOCAB;
    double *s = (double *)malloc((size_t)V * sizeof(double));
    double *t = (double *)malloc((size_t)V * sizeof(double));
    if (!s || !t) { free(s); free(t); return false; }
    for (uint32_t i = 0u; i < V; i++) {
        s[i] = 0.1 * (double)i;
        t[i] = 0.2 * (double)i;
    }
    double ok_kl = wubu_wizard_distill_logit_kl(cfg, s, t, V);
    t[V / 2u] = (double)NAN;
    double bad_kl = wubu_wizard_distill_logit_kl(cfg, s, t, V);
    free(s);
    free(t);
    return isfinite(ok_kl) && ok_kl >= 0.0 && bad_kl < 0.0;
}

/* Shared shard helper that writes caller-supplied values in a given dtype. */
static int make_shard_dtype(const char *path, const char *name, uint32_t rows,
                            uint32_t dim, WuBuShardDtype dtype,
                            const float *vals, const float *unused, size_t n)
{
    (void)unused;
    uint64_t shape[2] = { (uint64_t)rows, (uint64_t)dim };
    return wubu_shard_write(path, name, dtype, shape, 2u, vals, n);
}

/* ------------------------------------------------------------------------- *
 * Poisoned-shard rollback fixture
 * ------------------------------------------------------------------------- */

static bool fixture_poison_rollback(const char *dir,
                                    const WuBuWizardDistillConfig *base_cfg,
                                    bool *out_triggered,
                                    uint64_t *out_differ)
{
    if (out_triggered) *out_triggered = false;
    if (out_differ) *out_differ = 0u;

    WuBuWizardDistillConfig cfg = *base_cfg;
    cfg.n_donors = 1u;
    cfg.distill_steps = 4u;
    cfg.graft_steps = 8u;
    cfg.graft_lr = 0.5;
    cfg.teacher_steps = 2u;
    cfg.eval_tokens = 512u;
    cfg.sniff_items = 4u;
    cfg.probe_count = 2u;
    cfg.cont_len = 2u;
    cfg.rollback_bpc_tol = 0.0;
    cfg.max_merge_bpc_delta = 1e9;
    cfg.min_bpc_gain = -1e9;
    cfg.max_bpc_gap = 1e9;
    cfg.min_teacher_agreement = 0.0;
    cfg.min_cont_accuracy = 0.0;
    cfg.max_sniff_regress_pp = 1e9;
    cfg.rollback_bpc_tol = 0.0;

    char path[512];
    snprintf(path, sizeof(path), "%s/distill_poison_%ld.safetensors", dir,
             (long)getpid());
    remove(path);
    if (make_shard(path, cfg.donor_tensor, cfg.donor_rows, cfg.donor_dim,
                   cfg.seed, 1, WUBU_SHARD_DTYPE_F32) != 0) {
        return false;
    }
    const char *paths[1] = { path };
    cfg.donor_paths = paths;

    WuBuWizardDistillReport rep;
    memset(&rep, 0, sizeof(rep));
    (void)wubu_wizard_distill_run(&cfg, &rep);
    remove(path);

    if (out_triggered) *out_triggered = rep.rollback_triggered;
    if (out_differ) *out_differ = rep.rollback_bytes_differ;
    return rep.rollback_triggered && rep.rollback_restored &&
           rep.rollback_bytes_differ == 0u;
}

/* ------------------------------------------------------------------------- *
 * Full recipe run helper
 * ------------------------------------------------------------------------- */

static void build_base_cfg(WuBuWizardDistillConfig *cfg, uint64_t seed)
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
    cfg->power_iters = 3u;
    cfg->curvature = 0.5;
    cfg->max_norm_ratio = 0.40;
    cfg->eps = 1e-12;
    cfg->graft_steps = 4u;
    cfg->graft_lr = 0.01;
    cfg->graft_forget_tol = 0.5;
    cfg->replay_fraction = 1.0;
    cfg->graft_warmup_steps = 0u;

    cfg->seed = seed;
    cfg->teacher_steps = 120u;
    cfg->teacher_batch = 2u;
    cfg->teacher_lr = 0.003;
}

static int write_donors(const char *dir, const WuBuWizardDistillConfig *cfg,
                        char **paths_out)
{
    for (size_t i = 0u; i < cfg->n_donors; i++) {
        char *p = (char *)malloc(512);
        if (!p) return -1;
        snprintf(p, 512, "%s/distill_donor_%zu_%ld.safetensors", dir, i,
                 (long)getpid());
        remove(p);
        WuBuShardDtype dt = (i % 3u == 0u) ? WUBU_SHARD_DTYPE_F32
                          : (i % 3u == 1u) ? WUBU_SHARD_DTYPE_BF16
                                           : WUBU_SHARD_DTYPE_F16;
        if (wubu_wizard_distill_export_teacher_shard(p, cfg, (uint32_t)i,
                                                     dt) != 0) {
            free(p);
            return -1;
        }
        paths_out[i] = p;
    }
    return 0;
}

static void free_donors(const WuBuWizardDistillConfig *cfg, char **paths)
{
    for (size_t i = 0u; i < cfg->n_donors; i++) {
        if (paths[i]) {
            remove(paths[i]);
            free(paths[i]);
            paths[i] = NULL;
        }
    }
}

/* ------------------------------------------------------------------------- *
 * Unit tests
 * ------------------------------------------------------------------------- */

static void test_roundtrip_and_rejections(const char *dir,
                                          const WuBuWizardDistillConfig *base)
{
    printf("[1] BF16/F16 decode round-trip + wrong-shape/missing shard/nan logits\n");
    CHECK(fixture_roundtrip(dir), "BF16/F16 decode round-trip exact");
    CHECK(fixture_wrong_shape(dir, base), "wrong-shape donor shard rejected");
    CHECK(fixture_missing(base), "missing donor shard rejected");
    CHECK(fixture_nan_logit(base), "NaN teacher logits rejected");

    CHECK(fixture_roundtrip(dir), "BF16/F16 encode->decode matches conversion");
}

static void test_poison_rollback(const char *dir,
                                 const WuBuWizardDistillConfig *base)
{
    printf("[2] poisoned-shard rollback restores weights bit-exactly\n");
    bool triggered = false;
    uint64_t differ = 1u;
    bool ok = fixture_poison_rollback(dir, base, &triggered, &differ);
    CHECK(ok, "poisoned merge rolled back (triggered=%d differ=%llu)",
          (int)triggered, (unsigned long long)differ);
    CHECK(triggered, "rollback path triggered on regression");
    CHECK(differ == 0u, "rollback restored weights bit-exactly (%llu bytes differ)",
          (unsigned long long)differ);
}

static void test_full_recipe(const char *dir, WuBuWizardDistillConfig *cfg)
{
    printf("[3] merge-once-then-distill + held-out teacher/student agreement\n");
    cfg->distill_steps = 600u;
    cfg->eval_tokens = 4096u;
    cfg->sniff_items = 8u;
    cfg->probe_count = 4u;
    cfg->cont_len = 3u;
    cfg->graft_steps = 2u;

    char *paths[8];
    memset(paths, 0, sizeof(paths));
    if (cfg->n_donors > 8u) { CHECK(0, "too many donors for unit test"); return; }
    CHECK(write_donors(dir, cfg, paths) == 0, "synthesize donor shards");
    cfg->donor_paths = (const char *const *)paths;

    WuBuWizardDistillReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_wizard_distill_run(cfg, &rep);

    CHECK(rc == 0, "full recipe passes (status=%d)", rep.status);
    CHECK(rep.donors_absorbed == cfg->n_donors, "absorbed %zu/%zu donors",
          rep.donors_absorbed, cfg->n_donors);
    CHECK(rep.eval_tokens >= cfg->eval_tokens, "evaluated %zu >= %zu held-out tokens",
          rep.eval_tokens, cfg->eval_tokens);
    CHECK(rep.teacher_agreement >= cfg->min_teacher_agreement,
          "teacher/student top-1 agreement %.4f >= %.4f",
          rep.teacher_agreement, cfg->min_teacher_agreement);
    CHECK(rep.bpc_gain >= cfg->min_bpc_gain,
          "BPC gain %.4f >= %.4f (base=%.4f student=%.4f teacher=%.4f)",
          rep.bpc_gain, cfg->min_bpc_gain, rep.base_bpc, rep.student_bpc,
          rep.teacher_bpc);
    CHECK(rep.bpc_gap <= cfg->max_bpc_gap,
          "BPC gap %.4f <= %.4f", rep.bpc_gap, cfg->max_bpc_gap);
    CHECK(rep.merge_bpc_delta <= cfg->max_merge_bpc_delta,
          "merge delta %.4f <= %.4f", rep.merge_bpc_delta,
          cfg->max_merge_bpc_delta);
    CHECK(rep.max_bn2 <= cfg->bn2_max,
          "max_bn2 %.4f <= %.4f", rep.max_bn2, cfg->bn2_max);
    CHECK(rep.cont_accuracy >= cfg->min_cont_accuracy,
          "continuation byte-accuracy %.4f >= %.4f",
          rep.cont_accuracy, cfg->min_cont_accuracy);
    CHECK(rep.sniff_max_regress_pp <= cfg->max_sniff_regress_pp,
          "D10/D11/D12 max regression %.4fpp <= %.4fpp",
          rep.sniff_max_regress_pp, cfg->max_sniff_regress_pp);
    CHECK(rep.rollback_bytes_differ == 0u,
          "rollback telemetry bit-exact (%llu differ)",
          (unsigned long long)rep.rollback_bytes_differ);
    CHECK(rep.distill_rollback_bytes_differ == 0u,
          "distill rollback telemetry bit-exact (%llu differ)",
          (unsigned long long)rep.distill_rollback_bytes_differ);
    CHECK(!rep.distill_rollback_triggered,
          "improving run does not trigger distillation rollback");
    CHECK(fabs(rep.distill_bpc_delta -
               (rep.student_bpc - rep.merge_bpc)) < 1e-12,
          "distill_bpc_delta %.6f == student_bpc - merge_bpc (%.6f)",
          rep.distill_bpc_delta, rep.student_bpc - rep.merge_bpc);
    CHECK(rep.nan_inf_count == 0u, "zero NaN/Inf events");

    free_donors(cfg, paths);
    cfg->donor_paths = NULL;
}

/* ------------------------------------------------------------------------- *
 * Warm-start distillation rollback tests
 * ------------------------------------------------------------------------- */

/* Shared planted warm-start fixture: the distillation really regresses on a
 * poisoned corpus, so the rollback must restore the post-merge snapshot
 * bit-exactly.  The merge itself must not roll back, otherwise the geodesic
 * absorption term is disabled and the fixture cannot exercise it. */
typedef struct {
    bool     rollback_triggered;
    bool     distill_rollback_triggered;
    bool     distill_rollback_restored;
    uint64_t distill_rollback_bytes_differ;
    double   merge_bpc;
    double   distill_pre_rollback_bpc;
    double   geo_loss;
} PlantedRollbackResult;

static bool fixture_distill_rollback_planted(const char *dir,
                                             const WuBuWizardDistillConfig *base,
                                             PlantedRollbackResult *out)
{
    PlantedRollbackResult res;
    memset(&res, 0, sizeof(res));
    if (out) *out = res;

    WuBuWizardDistillConfig cfg = *base;
    cfg.n_donors = 1u;
    cfg.distill_steps = 120u;
    cfg.teacher_steps = 0u;
    cfg.eval_tokens = 2048u;
    cfg.sniff_items = 4u;
    cfg.probe_count = 2u;
    cfg.cont_len = 2u;
    cfg.graft_steps = 2u;
    cfg.distill_rollback_bpc_tol = 0.0;
    cfg.min_bpc_gain = -1.0e9;
    cfg.max_bpc_gap = 1.0e9;
    cfg.min_teacher_agreement = 0.0;
    cfg.min_cont_accuracy = 0.0;
    cfg.max_merge_bpc_delta = 1.0e9;
    cfg.max_sniff_regress_pp = 1.0e9;
    cfg.lr_max = 0.05;
    cfg.lr_min = 0.05;

    char init_path[512];
    snprintf(init_path, sizeof(init_path), "%s/distill_warm_%ld.wubu", dir,
             (long)getpid());
    remove(init_path);

    WuBuConfig mcfg;
    WuBuModel warm;
    memset(&warm, 0, sizeof(warm));
    CHECK(wubu_wizard_distill_config_to_model(&cfg, &mcfg) == 0,
          "planted: config maps to model config");
    bool warm_ok = wubu_init(&warm, &mcfg, cfg.seed) == 0 &&
                   wubu_save(&warm, init_path, false) == 0;
    wubu_free(&warm);
    CHECK(warm_ok, "planted: warm-start checkpoint written");
    if (!warm_ok) return false;
    cfg.student_init_path = init_path;

    /* Plant a real held-out regression: train the on-policy distillation on a
     * constant-byte corpus so the CE term moves the student away from the
     * held-out distribution instead of absorbing it. */
    char poison_path[512];
    snprintf(poison_path, sizeof(poison_path), "%s/distill_poison_%ld.txt",
             dir, (long)getpid());
    remove(poison_path);
    {
        FILE *pf = fopen(poison_path, "wb");
        if (!pf) {
            CHECK(0, "planted: write poisoned training corpus");
            remove(init_path);
            return false;
        }
        for (int pi = 0; pi < 8192; pi++) (void)fputc(0, pf);
        fclose(pf);
    }
    cfg.train_path = poison_path;

    char *paths[8];
    memset(paths, 0, sizeof(paths));
    bool ok = false;
    if (write_donors(dir, &cfg, paths) != 0) {
        CHECK(0, "planted: synthesize donor shard");
    } else {
        cfg.donor_paths = (const char *const *)paths;
        WuBuWizardDistillReport rep;
        memset(&rep, 0, sizeof(rep));
        (void)wubu_wizard_distill_run(&cfg, &rep);
        res.rollback_triggered = rep.rollback_triggered;
        res.distill_rollback_triggered = rep.distill_rollback_triggered;
        res.distill_rollback_restored = rep.distill_rollback_restored;
        res.distill_rollback_bytes_differ = rep.distill_rollback_bytes_differ;
        res.merge_bpc = rep.merge_bpc;
        res.distill_pre_rollback_bpc = rep.distill_pre_rollback_bpc;
        res.geo_loss = rep.geo_loss;
        free_donors(&cfg, paths);
        cfg.donor_paths = NULL;
        ok = true;
    }

    cfg.train_path = NULL;
    remove(poison_path);
    remove(init_path);
    if (out) *out = res;
    return ok;
}

static void test_distill_rollback_planted(const char *dir,
                                          const WuBuWizardDistillConfig *base)
{
    printf("[4] planted warm-start distillation regression rolls back bit-exactly\n");
    PlantedRollbackResult res;
    bool ran = fixture_distill_rollback_planted(dir, base, &res);
    CHECK(ran, "planted fixture ran");
    if (!ran) return;
    CHECK(res.distill_rollback_triggered,
          "planted regression triggered distillation rollback");
    CHECK(res.distill_rollback_restored,
          "planted rollback restored post-merge weights");
    CHECK(res.distill_rollback_bytes_differ == 0u,
          "planted rollback bytes_differ=%llu",
          (unsigned long long)res.distill_rollback_bytes_differ);
    CHECK(!res.rollback_triggered,
          "planted merge did not roll back, so the geodesic term was active");
    CHECK(res.geo_loss > 0.0,
          "planted distillation exercised the geodesic term (geo_loss %.6g > 0)",
          res.geo_loss);
    CHECK(res.distill_pre_rollback_bpc > res.merge_bpc,
          "planted pre-rollback distillation regressed held-out BPC "
          "(%.6f > %.6f)",
          res.distill_pre_rollback_bpc, res.merge_bpc);
}

static void test_ball_vae_override(const WuBuWizardDistillConfig *base)
{
    printf("[7] --ball-vae-weight override reaches the model config\n");
    WuBuWizardDistillConfig cfg = *base;
    WuBuConfig mc;
    memset(&mc, 0, sizeof(mc));

    cfg.has_ball_vae_weight = 0;
    CHECK(wubu_wizard_distill_config_to_model(&cfg, &mc) == 0,
          "config_to_model succeeds with preset default");
    CHECK(mc.ball_vae_weight > 0.0f,
          "all-on preset ball_vae_weight %.6f > 0", (double)mc.ball_vae_weight);

    cfg.has_ball_vae_weight = 1;
    cfg.ball_vae_weight = 0.0;
    CHECK(wubu_wizard_distill_config_to_model(&cfg, &mc) == 0,
          "config_to_model accepts ball_vae_weight override 0");
    CHECK(mc.ball_vae_weight == 0.0f,
          "ball_vae_weight override 0 applied (got %.6f)",
          (double)mc.ball_vae_weight);

    cfg.ball_vae_weight = 0.25;
    CHECK(wubu_wizard_distill_config_to_model(&cfg, &mc) == 0 &&
          mc.ball_vae_weight == 0.25f,
          "ball_vae_weight override 0.25 applied (got %.6f)",
          (double)mc.ball_vae_weight);

    cfg.ball_vae_weight = -1.0;
    CHECK(wubu_wizard_distill_config_to_model(&cfg, &mc) != 0,
          "negative ball_vae_weight override rejected");
}

static void test_distill_tol_validation(const WuBuWizardDistillConfig *base)
{
    printf("[5] invalid distill_rollback_bpc_tol rejected\n");
    const char *paths[1] = { "/nonexistent/wubu_distill_unused.safetensors" };
    WuBuWizardDistillConfig cfg = *base;
    cfg.n_donors = 1u;
    cfg.donor_paths = paths;

    WuBuWizardDistillReport rep;
    memset(&rep, 0, sizeof(rep));
    cfg.distill_rollback_bpc_tol = (double)NAN;
    int rc_nan = wubu_wizard_distill_run(&cfg, &rep);
    CHECK(rc_nan != 0 && rep.status == -1,
          "NaN distill_rollback_bpc_tol rejected");

    memset(&rep, 0, sizeof(rep));
    cfg.distill_rollback_bpc_tol = -0.01;
    int rc_neg = wubu_wizard_distill_run(&cfg, &rep);
    CHECK(rc_neg != 0 && rep.status == -1,
          "negative distill_rollback_bpc_tol rejected");
}

static void test_rejected_run_no_save(const char *dir,
                                      const WuBuWizardDistillConfig *base)
{
    printf("[6] gate-failing run neither creates nor overwrites --save\n");
    WuBuWizardDistillConfig cfg = *base;
    cfg.n_donors = 1u;
    cfg.distill_steps = 8u;
    cfg.teacher_steps = 4u;
    cfg.eval_tokens = 512u;
    cfg.sniff_items = 4u;
    cfg.probe_count = 2u;
    cfg.cont_len = 2u;
    cfg.graft_steps = 2u;
    cfg.min_bpc_gain = 1.0e9;

    char *paths[8];
    memset(paths, 0, sizeof(paths));
    if (write_donors(dir, &cfg, paths) != 0) {
        CHECK(0, "save-reject: synthesize donor shard");
        return;
    }
    cfg.donor_paths = (const char *const *)paths;

    char save_new[512], save_existing[512];
    snprintf(save_new, sizeof(save_new), "%s/distill_rejected_new_%ld.wubu",
             dir, (long)getpid());
    snprintf(save_existing, sizeof(save_existing),
             "%s/distill_rejected_existing_%ld.wubu", dir, (long)getpid());
    remove(save_new);
    remove(save_existing);

    WuBuWizardDistillReport rep;
    memset(&rep, 0, sizeof(rep));
    cfg.save_path = save_new;
    int rc_new = wubu_wizard_distill_run(&cfg, &rep);
    CHECK(rc_new != 0, "gate-failing run returns non-zero");
    CHECK(access(save_new, F_OK) != 0,
          "rejected run did not create --save target");

    const char *sentinel = "sentinel-checkpoint-bytes";
    FILE *f = fopen(save_existing, "wb");
    if (f) {
        (void)fwrite(sentinel, 1u, strlen(sentinel), f);
        fclose(f);
    }
    memset(&rep, 0, sizeof(rep));
    cfg.save_path = save_existing;
    int rc_existing = wubu_wizard_distill_run(&cfg, &rep);
    CHECK(rc_existing != 0, "gate-failing overwrite run returns non-zero");

    char buf[64];
    memset(buf, 0, sizeof(buf));
    size_t got = 0u;
    f = fopen(save_existing, "rb");
    if (f) {
        got = fread(buf, 1u, sizeof(buf) - 1u, f);
        fclose(f);
    }
    CHECK(got == strlen(sentinel) &&
          memcmp(buf, sentinel, strlen(sentinel)) == 0,
          "rejected run did not overwrite existing --save target");
    remove(save_existing);
    free_donors(&cfg, paths);
    cfg.donor_paths = NULL;
}

/* ------------------------------------------------------------------------- *
 * Gate AJ mode
 * ------------------------------------------------------------------------- */

typedef struct {
    size_t donors;
    size_t eval_tokens;
    uint64_t seed;
    size_t steps;
    size_t teacher_steps;
    double min_bpc_gain;
    double max_bpc_gap;
    double min_teacher_agreement;
    double min_cont_accuracy;
    double max_merge_bpc_delta;
    double bn2_max;
    double max_sniff_regress_pp;
    int has_ball_vae_weight;
    double ball_vae_weight;
    const char *json_out;
    const char *work_dir;
} GateArgs;

static int parse_u64_arg(const char *s, uint64_t *out)
{
    if (!s || !s[0] || !out) return -1;
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno != 0 || !end || *end != '\0') return -1;
    *out = (uint64_t)v;
    return 0;
}

static int parse_double_arg(const char *s, double *out)
{
    if (!s || !s[0] || !out) return -1;
    errno = 0;
    char *end = NULL;
    double v = strtod(s, &end);
    if (errno != 0 || !end || *end != '\0' || !isfinite(v)) return -1;
    *out = v;
    return 0;
}

static int run_gate_mode(const GateArgs *ga)
{
    char dirbuf[512];
    const char *dir = ga->work_dir;
    if (!dir || !dir[0]) {
        snprintf(dirbuf, sizeof(dirbuf), "/tmp/wubu_wizard_distill_gate_%ld",
                 (long)getpid());
        dir = dirbuf;
        char mk[600];
        snprintf(mk, sizeof(mk), "mkdir -p %s", dir);
        if (system(mk) != 0) {
            fprintf(stderr, "cannot create work dir %s\n", dir);
            return 1;
        }
    }

    WuBuWizardDistillConfig cfg;
    build_base_cfg(&cfg, ga->seed);
    cfg.n_donors = ga->donors;
    cfg.eval_tokens = ga->eval_tokens;
    cfg.distill_steps = ga->steps;
    cfg.teacher_steps = (uint32_t)ga->teacher_steps;
    cfg.min_bpc_gain = ga->min_bpc_gain;
    cfg.max_bpc_gap = ga->max_bpc_gap;
    cfg.min_teacher_agreement = ga->min_teacher_agreement;
    cfg.min_cont_accuracy = ga->min_cont_accuracy;
    cfg.max_merge_bpc_delta = ga->max_merge_bpc_delta;
    cfg.bn2_max = ga->bn2_max;
    cfg.max_sniff_regress_pp = ga->max_sniff_regress_pp;
    cfg.rollback_bpc_tol = ga->max_merge_bpc_delta;
    cfg.has_ball_vae_weight = ga->has_ball_vae_weight;
    cfg.ball_vae_weight = ga->ball_vae_weight;

    if (cfg.n_donors == 0u || cfg.n_donors > 8u) {
        fprintf(stderr, "gate: donors out of range\n");
        return 1;
    }

    char *paths[8];
    memset(paths, 0, sizeof(paths));
    if (write_donors(dir, &cfg, paths) != 0) {
        fprintf(stderr, "gate: cannot write donor shards\n");
        return 1;
    }
    cfg.donor_paths = (const char *const *)paths;

    WuBuWizardDistillReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_wizard_distill_run(&cfg, &rep);

    /* Fixtures. */
    rep.fixtures.bf16_roundtrip_ok = fixture_roundtrip(dir);
    rep.fixtures.f16_roundtrip_ok = rep.fixtures.bf16_roundtrip_ok;
    rep.fixtures.wrong_shape_rejected = fixture_wrong_shape(dir, &cfg);
    rep.fixtures.missing_shard_rejected = fixture_missing(&cfg);
    rep.fixtures.nan_logit_rejected = fixture_nan_logit(&cfg);

    WuBuWizardDistillConfig fcfg = cfg;
    fcfg.n_donors = 1u;
    bool f_trig = false;
    uint64_t f_diff = 0u;
    bool f_ok = fixture_poison_rollback(dir, &fcfg, &f_trig, &f_diff);
    rep.fixtures.poisoned_rollback_triggered = f_trig;
    rep.fixtures.poisoned_rollback_restored = f_ok;
    rep.fixtures.poisoned_rollback_bytes_differ = f_diff;

    /* The planted warm-start rollback fixture runs in gate mode too, so the
     * gate fails if the distillation rollback or geodesic absorption path
     * regresses. */
    WuBuWizardDistillConfig pcfg = cfg;
    pcfg.n_donors = 1u;
    PlantedRollbackResult pr;
    bool p_ran = fixture_distill_rollback_planted(dir, &pcfg, &pr);
    rep.fixtures.planted_rollback_triggered =
        p_ran && pr.distill_rollback_triggered;
    rep.fixtures.planted_rollback_restored =
        p_ran && pr.distill_rollback_restored &&
        pr.distill_rollback_bytes_differ == 0u;
    rep.fixtures.planted_rollback_bytes_differ =
        p_ran ? pr.distill_rollback_bytes_differ : 1u;
    rep.fixtures.planted_geo_absorption_exercised =
        p_ran && !pr.rollback_triggered && pr.geo_loss > 0.0;
    rep.fixtures.planted_pre_rollback_regressed =
        p_ran && pr.distill_pre_rollback_bpc > pr.merge_bpc;

    bool fixtures_ok = rep.fixtures.bf16_roundtrip_ok &&
                       rep.fixtures.f16_roundtrip_ok &&
                       rep.fixtures.wrong_shape_rejected &&
                       rep.fixtures.missing_shard_rejected &&
                       rep.fixtures.nan_logit_rejected &&
                       rep.fixtures.poisoned_rollback_triggered &&
                       rep.fixtures.poisoned_rollback_restored &&
                       rep.fixtures.poisoned_rollback_bytes_differ == 0u &&
                       rep.fixtures.planted_rollback_triggered &&
                       rep.fixtures.planted_rollback_restored &&
                       rep.fixtures.planted_rollback_bytes_differ == 0u &&
                       rep.fixtures.planted_geo_absorption_exercised &&
                       rep.fixtures.planted_pre_rollback_regressed;

    if (ga->json_out && ga->json_out[0]) {
        if (wubu_wizard_distill_write_report(&cfg, &rep, ga->json_out) != 0) {
            fprintf(stderr, "gate: cannot write report %s\n", ga->json_out);
            rc = -1;
        }
    } else {
        if (wubu_wizard_distill_write_report(&cfg, &rep, NULL) != 0) rc = -1;
    }

    printf("wizard_distill_gate: status=%d passed=%s agreement=%.4f "
           "bpc_gain=%.4f bpc_gap=%.4f cont=%.4f merge_delta=%.4f "
           "max_bn2=%.4f sniff_regress_pp=%.4f donors=%zu eval_tokens=%zu\n",
           rep.status, (rep.status == 0 && fixtures_ok) ? "true" : "false",
           rep.teacher_agreement, rep.bpc_gain, rep.bpc_gap,
           rep.cont_accuracy, rep.merge_bpc_delta, rep.max_bn2,
           rep.sniff_max_regress_pp, rep.donors_absorbed, rep.eval_tokens);

    free_donors(&cfg, paths);
    if (!ga->work_dir || !ga->work_dir[0]) {
        char rm[600];
        snprintf(rm, sizeof(rm), "rm -rf %s", dir);
        if (system(rm) == 0) {}
    }
    return (rc == 0 && fixtures_ok) ? 0 : 1;
}

int main(int argc, char **argv)
{
    GateArgs ga;
    memset(&ga, 0, sizeof(ga));
    ga.donors = 2u;
    ga.eval_tokens = 500000u;
    ga.seed = 42u;
    ga.steps = 600u;
    ga.teacher_steps = 120u;
    ga.min_bpc_gain = 0.01;
    ga.max_bpc_gap = 0.25;
    ga.min_teacher_agreement = 0.50;
    ga.min_cont_accuracy = 0.55;
    ga.max_merge_bpc_delta = 0.02;
    ga.bn2_max = 0.80;
    ga.max_sniff_regress_pp = 0.5;

    bool gate_mode = false;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = (i + 1 < argc) ? argv[i + 1] : NULL;
        uint64_t u = 0u;
        double d = 0.0;
        if (strcmp(a, "--gate") == 0) {
            gate_mode = true;
        } else if (strcmp(a, "--donors") == 0 && v && parse_u64_arg(v, &u) == 0) {
            ga.donors = (size_t)u;
            i++;
        } else if (strcmp(a, "--eval-tokens") == 0 && v && parse_u64_arg(v, &u) == 0) {
            ga.eval_tokens = (size_t)u;
            i++;
        } else if (strcmp(a, "--seed") == 0 && v && parse_u64_arg(v, &u) == 0) {
            ga.seed = u;
            i++;
        } else if (strcmp(a, "--steps") == 0 && v && parse_u64_arg(v, &u) == 0) {
            ga.steps = (size_t)u;
            i++;
        } else if (strcmp(a, "--teacher-steps") == 0 && v && parse_u64_arg(v, &u) == 0) {
            ga.teacher_steps = (size_t)u;
            i++;
        } else if (strcmp(a, "--min-bpc-gain") == 0 && v && parse_double_arg(v, &d) == 0) {
            ga.min_bpc_gain = d;
            i++;
        } else if (strcmp(a, "--max-bpc-gap") == 0 && v && parse_double_arg(v, &d) == 0) {
            ga.max_bpc_gap = d;
            i++;
        } else if (strcmp(a, "--min-teacher-agreement") == 0 && v && parse_double_arg(v, &d) == 0) {
            ga.min_teacher_agreement = d;
            i++;
        } else if (strcmp(a, "--min-cont-accuracy") == 0 && v && parse_double_arg(v, &d) == 0) {
            ga.min_cont_accuracy = d;
            i++;
        } else if (strcmp(a, "--max-merge-bpc-delta") == 0 && v && parse_double_arg(v, &d) == 0) {
            ga.max_merge_bpc_delta = d;
            i++;
        } else if (strcmp(a, "--bn2-max") == 0 && v && parse_double_arg(v, &d) == 0) {
            ga.bn2_max = d;
            i++;
        } else if (strcmp(a, "--ball-vae-weight") == 0 && v &&
                   parse_double_arg(v, &d) == 0 && d >= 0.0) {
            ga.has_ball_vae_weight = 1;
            ga.ball_vae_weight = d;
            i++;
        } else if (strcmp(a, "--max-sniff-regress-pp") == 0 && v && parse_double_arg(v, &d) == 0) {
            ga.max_sniff_regress_pp = d;
            i++;
        } else if (strcmp(a, "--json-out") == 0 && v) {
            ga.json_out = v;
            i++;
        } else if (strcmp(a, "--work-dir") == 0 && v) {
            ga.work_dir = v;
            i++;
        } else if (strcmp(a, "--help") == 0) {
            printf("Usage: test_wizard_distill [--gate] [--donors N] "
                   "[--eval-tokens N] [--json-out PATH] ...\n");
            return 0;
        } else {
            fprintf(stderr, "unknown argument: %s\n", a);
            return 2;
        }
    }

    if (gate_mode) {
        return run_gate_mode(&ga);
    }

    char tmpdir[256];
    snprintf(tmpdir, sizeof(tmpdir), "/tmp/wubu_wizard_distill_test_%ld",
             (long)getpid());
    char mk[512];
    snprintf(mk, sizeof(mk), "mkdir -p %s", tmpdir);
    if (system(mk) != 0) {
        fprintf(stderr, "cannot create temp dir %s\n", tmpdir);
        return 1;
    }

    WuBuWizardDistillConfig base;
    build_base_cfg(&base, 42u);
    base.n_donors = 2u;
    base.min_teacher_agreement = 0.10;

    test_roundtrip_and_rejections(tmpdir, &base);
    test_poison_rollback(tmpdir, &base);
    test_full_recipe(tmpdir, &base);
    test_distill_rollback_planted(tmpdir, &base);
    test_distill_tol_validation(&base);
    test_rejected_run_no_save(tmpdir, &base);
    test_ball_vae_override(&base);

    char rm[512];
    snprintf(rm, sizeof(rm), "rm -rf %s", tmpdir);
    if (system(rm) == 0) {}

    printf("test_wizard_distill: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
