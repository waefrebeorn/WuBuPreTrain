/*
 * test_wizard_train.c -- Wizard-native training loop regression tests.
 *
 * Enforces every numeric gate:
 *   - held-out student BPC gain over the random-init control
 *   - interior Poincare ball closure (max_bn2 < gate) and zero NaN/Inf
 *   - teacher/student alignment KL
 *   - safetensors BF16/F16/F32 round-trip fidelity
 *   - byte-exact .wubu checkpoint reload
 */
#include "wubu_wizard_train.h"
#include "wubu_wizard_shard.h"

#include <math.h>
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

static int all_finite_report(const WuBuWizardTrainReport *r)
{
    return isfinite(r->spectral_energy) && isfinite(r->cosine_corr) &&
           isfinite(r->absorb_max_bn2) && isfinite(r->absorb_mean_norm) &&
           isfinite(r->curvature) && isfinite(r->control_bpc) &&
           isfinite(r->absorbed_bpc) && isfinite(r->student_bpc) &&
           isfinite(r->bpc_gain) && isfinite(r->initial_kl) &&
           isfinite(r->mean_kl) && isfinite(r->max_bn2) &&
           isfinite(r->final_train_loss) && isfinite(r->roundtrip_max_err);
}

static void test_config_and_roundtrip(const char *tmpdir)
{
    printf("[1] config defaults + safetensors BF16/F16/F32 round-trip\n");
    WuBuWizardTrainConfig cfg;
    wubu_wizard_train_default_cfg(&cfg);
    CHECK(cfg.steps >= 1u, "default steps set (%zu)", cfg.steps);
    CHECK(cfg.min_bpc_gain == 0.05, "default min_bpc_gain=%.3f", cfg.min_bpc_gain);
    CHECK(cfg.max_bn2 == 0.80, "default max_bn2=%.3f", cfg.max_bn2);
    CHECK(cfg.max_kl == 0.10, "default max_kl=%.3f", cfg.max_kl);
    CHECK(cfg.roundtrip_max_err == 1e-6, "default roundtrip_max_err=%.1e",
          cfg.roundtrip_max_err);
    CHECK(cfg.max_norm_ratio > 0.0 && cfg.max_norm_ratio < 1.0,
          "default interior max_norm_ratio=%.3f in (0,1)", cfg.max_norm_ratio);

    WuBuConfig scfg;
    CHECK(wubu_wizard_train_config_to_model(&cfg, &scfg) == 0, "config_to_model succeeds");

    double rt_err = 1.0;
    bool rt_exact = false;
    CHECK(wubu_wizard_train_roundtrip_probe(tmpdir, cfg.roundtrip_max_err,
                                            &rt_err, &rt_exact) == 0,
          "round-trip probe passes (err=%.3e exact=%d)", rt_err, (int)rt_exact);
    CHECK(rt_err <= cfg.roundtrip_max_err, "round-trip err %.3e <= %.3e",
          rt_err, cfg.roundtrip_max_err);
    CHECK(rt_exact, "BF16 and F16 round-trip exact");
}

static void test_synthetic_shard_determinism(const char *tmpdir)
{
    printf("[2] deterministic synthetic teacher shard\n");
    WuBuWizardTrainConfig cfg;
    wubu_wizard_train_default_cfg(&cfg);
    cfg.n_layers = 2u;
    cfg.d_model = 32u;
    cfg.n_heads = 4u;
    cfg.d_ff = 64u;
    cfg.ctx_len = 16u;
    cfg.teacher_dim = 48u;
    cfg.seed = 1234u;

    char p1[512], p2[512];
    snprintf(p1, sizeof(p1), "%s/wubu_wiz_shard_a_%ld.safetensors", tmpdir, (long)getpid());
    snprintf(p2, sizeof(p2), "%s/wubu_wiz_shard_b_%ld.safetensors", tmpdir, (long)getpid());
    remove(p1); remove(p2);

    CHECK(wubu_wizard_train_synthesize_shard(p1, &cfg, WUBU_SHARD_DTYPE_F32) == 0,
          "synthesize shard A");
    CHECK(wubu_wizard_train_synthesize_shard(p2, &cfg, WUBU_SHARD_DTYPE_F32) == 0,
          "synthesize shard B");

    FILE *fa = fopen(p1, "rb");
    FILE *fb = fopen(p2, "rb");
    bool same = (fa != NULL && fb != NULL);
    if (same) {
        int ca, cb;
        do {
            ca = fgetc(fa);
            cb = fgetc(fb);
            if (ca != cb) { same = false; break; }
        } while (ca != EOF);
    }
    if (fa) fclose(fa);
    if (fb) fclose(fb);
    CHECK(same, "synthetic teacher shard is byte-deterministic");

    WuBuShard sh;
    int hrc = wubu_shard_load_header(p1, &sh);
    CHECK(hrc == 0, "load synthetic shard header");
    if (hrc == 0) {
        const WuBuShardTensorInfo *ti = wubu_shard_find(&sh, cfg.teacher_tensor);
        CHECK(ti != NULL, "find teacher tensor");
        if (ti) {
            CHECK(ti->rank == 2u && ti->shape[0] == cfg.vocab_size &&
                  ti->shape[1] == cfg.teacher_dim,
                  "teacher shard shape [%llu,%llu]",
                  (unsigned long long)ti->shape[0],
                  (unsigned long long)ti->shape[1]);
        }
        wubu_shard_free(&sh);
    }
    remove(p1);
    remove(p2);
}

static void test_full_wizard_run(const char *tmpdir)
{
    printf("[3] full wizard loop: absorb -> distill -> BPC gate -> reload\n");
    WuBuWizardTrainConfig cfg;
    wubu_wizard_train_default_cfg(&cfg);

    /* Compact geometry keeps the san gate fast while exercising every path. */
    cfg.n_layers = 2u;
    cfg.d_model = 32u;
    cfg.n_heads = 4u;
    cfg.d_ff = 64u;
    cfg.vocab_size = 256u;
    cfg.ctx_len = 16u;
    cfg.teacher_dim = 64u;
    cfg.steps = 200u;
    cfg.batch_size = 2u;
    cfg.teacher_steps = 60u;
    cfg.warmup_steps = 10u;
    cfg.seed = 4242u;
    cfg.curvature = 0.5;
    cfg.lr_max = 0.003;
    cfg.lr_min = 0.001;

    char shard[512], ckpt[512];
    snprintf(shard, sizeof(shard), "%s/wubu_wiz_teacher_%ld.safetensors",
             tmpdir, (long)getpid());
    snprintf(ckpt, sizeof(ckpt), "%s/wubu_wiz_student_%ld.wubu",
             tmpdir, (long)getpid());
    remove(shard);
    remove(ckpt);

    CHECK(wubu_wizard_train_synthesize_shard(shard, &cfg, WUBU_SHARD_DTYPE_F32) == 0,
          "synthesize teacher shard");
    cfg.teacher_path = shard;
    cfg.save_path = ckpt;

    WuBuWizardTrainReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_wizard_train_run(&cfg, &rep);
    CHECK(rc == 0, "wizard run returns 0 (status=%d reason=%s)",
          rep.status, rep.fail_reason);
    CHECK(rep.status == 0, "report status 0");
    CHECK(rep.fail_reason[0] == '\0', "no failure reason on success");
    CHECK(all_finite_report(&rep), "all reported metrics finite");
    CHECK(rep.nan_inf_count == 0u, "zero NaN/Inf events");
    CHECK(rep.rows_absorbed > 0u, "teacher tensor rows absorbed (%llu)",
          (unsigned long long)rep.rows_absorbed);
    CHECK(rep.absorb_max_bn2 < cfg.max_bn2,
          "absorbed ball interior: %.6f < %.6f", rep.absorb_max_bn2, cfg.max_bn2);
    CHECK(rep.max_bn2 < cfg.max_bn2,
          "loop max_bn2 interior: %.6f < %.6f", rep.max_bn2, cfg.max_bn2);
    CHECK(rep.bpc_gain >= cfg.min_bpc_gain,
          "held-out BPC gain %.6f >= %.6f (control=%.4f student=%.4f)",
          rep.bpc_gain, cfg.min_bpc_gain, rep.control_bpc, rep.student_bpc);
    CHECK(rep.student_bpc < rep.absorbed_bpc,
          "distillation compounds BPC: %.4f < %.4f",
          rep.student_bpc, rep.absorbed_bpc);
    CHECK(rep.mean_kl <= cfg.max_kl,
          "alignment KL %.6f <= %.6f", rep.mean_kl, cfg.max_kl);
    CHECK(rep.roundtrip_max_err <= cfg.roundtrip_max_err,
          "roundtrip err %.3e <= %.3e", rep.roundtrip_max_err, cfg.roundtrip_max_err);
    CHECK(rep.roundtrip_exact, "BF16/F16 roundtrip exact");
    CHECK(rep.byte_exact_reload, "checkpoint reload byte-exact");

    /* Independent reload via the existing .wubu loader. */
    WuBuModel reloaded;
    memset(&reloaded, 0, sizeof(reloaded));
    int lrc = wubu_load(&reloaded, ckpt);
    CHECK(lrc == 0, "independent wubu_load succeeds");
    if (lrc == 0) {
        CHECK(reloaded.params != NULL && reloaded.n_params > 0u,
              "reloaded model has %zu params", reloaded.n_params);
        CHECK((uint64_t)reloaded.n_params == rep.reloaded_params,
              "reloaded param count matches report");
        wubu_free(&reloaded);
    }
    remove(shard);
    remove(ckpt);
}

static void test_hard_gate_failure(const char *tmpdir)
{
    printf("[4] hard numeric gate fails loudly\n");
    WuBuWizardTrainConfig cfg;
    wubu_wizard_train_default_cfg(&cfg);
    cfg.n_layers = 2u;
    cfg.d_model = 32u;
    cfg.n_heads = 4u;
    cfg.d_ff = 64u;
    cfg.ctx_len = 16u;
    cfg.teacher_dim = 32u;
    cfg.steps = 4u;
    cfg.batch_size = 1u;
    cfg.teacher_steps = 2u;
    cfg.warmup_steps = 1u;
    cfg.seed = 7u;
    cfg.curvature = 0.5;
    cfg.min_bpc_gain = 100.0; /* impossible */

    char shard[512];
    snprintf(shard, sizeof(shard), "%s/wubu_wiz_fail_%ld.safetensors",
             tmpdir, (long)getpid());
    remove(shard);
    CHECK(wubu_wizard_train_synthesize_shard(shard, &cfg, WUBU_SHARD_DTYPE_F32) == 0,
          "synthesize gate-failure shard");
    cfg.teacher_path = shard;

    WuBuWizardTrainReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_wizard_train_run(&cfg, &rep);
    CHECK(rc != 0, "impossible BPC gate returns failure");
    CHECK(rep.status != 0, "report status marks failure");
    CHECK(rep.fail_reason[0] != '\0', "fail_reason recorded (%s)", rep.fail_reason);
    remove(shard);
}

static void test_checkpoint_wallclock_independence(const char *tmpdir)
{
    printf("[5] checkpoint bytes are wall-clock independent\n");
    WuBuWizardTrainConfig cfg;
    wubu_wizard_train_default_cfg(&cfg);
    cfg.n_layers = 2u;
    cfg.d_model = 32u;
    cfg.n_heads = 4u;
    cfg.d_ff = 64u;
    cfg.vocab_size = 256u;
    cfg.ctx_len = 16u;
    cfg.seed = 99u;

    WuBuConfig scfg;
    CHECK(wubu_wizard_train_config_to_model(&cfg, &scfg) == 0, "config_to_model");
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &scfg, cfg.seed) == 0, "init model for wall-clock probe");

    char pa[512], pb[512];
    snprintf(pa, sizeof(pa), "%s/wubu_wiz_wall_a_%ld.wubu", tmpdir, (long)getpid());
    snprintf(pb, sizeof(pb), "%s/wubu_wiz_wall_b_%ld.wubu", tmpdir, (long)getpid());
    remove(pa);
    remove(pb);

    int sa = wubu_save(&m, pa, false);
    /* Cross a wall-clock second boundary: a timestamp in the payload would
     * make the two saves differ and would flake byte-exact reload checks. */
    sleep(2);
    int sb = wubu_save(&m, pb, false);
    CHECK(sa == 0 && sb == 0, "two saves succeed");

    FILE *fa = fopen(pa, "rb");
    FILE *fb = fopen(pb, "rb");
    bool same = (fa != NULL && fb != NULL);
    if (same) {
        int ca, cb;
        do {
            ca = fgetc(fa);
            cb = fgetc(fb);
            if (ca != cb) { same = false; break; }
        } while (ca != EOF);
    }
    if (fa) fclose(fa);
    if (fb) fclose(fb);
    CHECK(same, "checkpoint bytes identical across a wall-clock second boundary");

    wubu_free(&m);
    remove(pa);
    remove(pb);
}

int main(void)
{
    char tmpdir[256];
    snprintf(tmpdir, sizeof(tmpdir), "/tmp/wubu_wizard_train_test_%ld",
             (long)getpid());
    char mk[512];
    snprintf(mk, sizeof(mk), "mkdir -p %s", tmpdir);
    if (system(mk) != 0) {
        fprintf(stderr, "cannot create temp dir %s\n", tmpdir);
        return 1;
    }

    test_config_and_roundtrip(tmpdir);
    test_synthetic_shard_determinism(tmpdir);
    test_full_wizard_run(tmpdir);
    test_hard_gate_failure(tmpdir);
    test_checkpoint_wallclock_independence(tmpdir);

    char rm[512];
    snprintf(rm, sizeof(rm), "rm -rf %s", tmpdir);
    (void)system(rm);

    printf("test_wizard_train: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
