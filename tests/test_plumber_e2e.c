/*
 * test_plumber_e2e.c -- Phase 10 unified "everything together" pipeline.
 *
 * One continuous end-to-end run that exercises the production stack:
 *   text tokenization/patch plan
 *     -> fastpath model forward/backward on real bytes
 *     -> Riemannian optimizer step
 *     -> bidirectional physics scaling (grow -> shrink -> interior clamp)
 *     -> paged-KV evicted recall benchmark
 *     -> checkpoint save/reload (bit-exact params + provenance, max_bn2 < 0.85)
 *     -> wubuos tool-use + hyperbolic voice/speech turn.
 */
#define _POSIX_C_SOURCE 200809L
#include "wubu_model.h"
#include "wubu_byte_patch.h"
#include "wubu_physics_scale.h"
#include "wubu_riemann_opt.h"
#include "wubu_kv_recall.h"
#include "wubu_os.h"
#include "wubu_nemo_speech.h"

#include <dirent.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, ...) do { \
    if (cond) { g_pass++; } \
    else { \
        g_fail++; \
        fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
    } \
} while (0)

static int rm_rf(const char *path)
{
    struct stat st;
    if (lstat(path, &st) != 0) return 0;
    if (S_ISDIR(st.st_mode)) {
        DIR *d = opendir(path);
        if (!d) return -1;
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL) {
            if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0)
                continue;
            char child[1024];
            snprintf(child, sizeof(child), "%s/%s", path, ent->d_name);
            (void)rm_rf(child);
        }
        (void)closedir(d);
        return rmdir(path);
    }
    return unlink(path);
}

static int all_params_finite(const WuBuModel *m)
{
    for (size_t i = 0u; i < m->n_params; i++)
        if (!isfinite(m->params[i])) return 0;
    return 1;
}

int main(void)
{
    const uint64_t seed = 20261227ULL;
    const char *text =
        "WuBu plumber: nested hyperbolic recurrence with paged KV recall and voice turns.\n";
    const size_t T = strlen(text);
    uint8_t calib[1024];
    for (size_t i = 0u; i < sizeof(calib); i++) calib[i] = (uint8_t)text[i % T];

    char workdir[256];
    snprintf(workdir, sizeof(workdir), "/tmp/wubu_plumber_e2e_%ld", (long)getpid());
    (void)rm_rf(workdir);
    if (mkdir(workdir, 0755) != 0) {
        fprintf(stderr, "FAIL cannot create %s\n", workdir);
        return 1;
    }

    /* 1. Real text tokenization / causal byte-patch plan. */
    WuBuBytePatchCfg pcfg;
    wubu_byte_patch_default_cfg(&pcfg);
    pcfg.seed = seed;
    WuBuBytePatchPlan plan;
    wubu_byte_patch_plan_init(&plan);
    int prc = wubu_byte_patch_plan_build_entropy(&pcfg, (const uint8_t *)text, T,
                                                 WUBU_BYTE_CLASS_TEXT, &plan);
    WuBuBytePatchStats pstats;
    memset(&pstats, 0, sizeof(pstats));
    int psrc = wubu_byte_patch_plan_stats(&plan, &pstats);
    CHECK(prc == 0 && psrc == 0 && plan.count > 0u,
          "text patch plan built (patches=%zu rc=%d)", plan.count, prc);
    CHECK(wubu_byte_patch_plan_validate(&plan, T) == 0,
          "patch plan validates over %zu bytes", T);
    CHECK(pstats.patches == plan.count && pstats.bytes_per_patch > 0.0,
          "patch stats coherent (%.2f bytes/patch)", pstats.bytes_per_patch);
    wubu_byte_patch_plan_free(&plan);

    /* 2. Model init with fastpath hot path enabled (--fastpath). */
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.ctx_len = 96u;
    cfg.fastpath = 1u;
    char cfg_err[256];
    CHECK(wubu_validate_config(&cfg, cfg_err, sizeof(cfg_err)) == 0,
          "fastpath model config valid (%s)", cfg_err);
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &cfg, seed) == 0, "model init");
    CHECK(m.cfg.fastpath == 1u, "fastpath enabled on model config");
    CHECK(all_params_finite(&m), "initial params finite");

    /* 3. Forward/backward on the real text bytes. */
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    CHECK(grad != NULL, "gradient buffer allocated");
    double fb_bn2 = 0.0;
    double loss = grad ? wubu_seq_forward_backward(&m, (const uint8_t *)text, T,
                                                   grad, &fb_bn2) : NAN;
    CHECK(isfinite(loss), "forward/backward loss finite (%.6f)", loss);
    CHECK(isfinite(fb_bn2) && fb_bn2 > 0.0 && fb_bn2 < 0.85,
          "forward/backward max_bn2 %.6f < 0.85", fb_bn2);

    /* 4. Riemannian optimizer step on a ball slice of the gradient. */
    WuBuRiemAdamCfg rac;
    wubu_riem_adam_cfg_default(&rac);
    WuBuRiemAdam radam;
    int arc = wubu_riem_adam_init(&radam, &rac, 8u);
    CHECK(arc == 0, "riemannian adam init");
    double ball[8], rgrad[8];
    for (size_t i = 0u; i < 8u; i++) {
        ball[i] = 0.05 + 0.01 * (double)i;
        rgrad[i] = grad ? grad[m.off_emb + i] : 0.0;
    }
    double ball_before = wubu_riem_distance(1.0, ball, ball, 8u);
    int sstep = (arc == 0) ? wubu_riem_adam_step(&radam, 1.0, ball, rgrad, 0.01) : -1;
    CHECK(sstep == 0, "riemannian optimizer step");
    CHECK(wubu_riem_conformal(1.0, ball, 8u) > 0.0,
          "riemannian step stays inside Poincare ball");
    CHECK(ball_before == 0.0, "riemannian distance identity");
    (void)ball_before;
    if (arc == 0) wubu_riem_adam_destroy(&radam);
    free(grad);

    /* 5. Bidirectional physics scaling: grow then shrink, interior clamped. */
    WuBuScaleConfig scfg;
    wubu_scale_config_default(&scfg);
    scfg.energy_floor = 0.0;
    scfg.ffn_step = 16u;
    scfg.min_d_ff = m.cfg.d_ff;
    size_t params_before_scale = m.n_params;
    double d_ball = 0.0, d_ffn = 0.0;
    int grow_ball = wubu_scale_nest_ball(&m, &scfg, &d_ball);
    uint32_t orig_ff = m.cfg.d_ff;
    int grow_ffn = wubu_scale_widen_ffn(&m, orig_ff + scfg.ffn_step, &scfg, &d_ffn);
    size_t params_grown = m.n_params;
    CHECK(grow_ball == 0 && grow_ffn == 0, "physics grow morphisms (rc=%d,%d)",
          grow_ball, grow_ffn);
    CHECK(params_grown > params_before_scale, "params grew (%zu -> %zu)",
          params_before_scale, params_grown);
    WuBuFoldReport fold;
    memset(&fold, 0, sizeof(fold));
    int shrink_ffn = wubu_scale_fold_ffn(&m, orig_ff, &scfg, NULL,
                                         calib, sizeof(calib), &fold);
    WuBuMergeReport mrg;
    memset(&mrg, 0, sizeof(mrg));
    int shrink_ball = wubu_scale_merge_ball_best(&m, &scfg, calib,
                                                 sizeof(calib), &mrg);
    CHECK(shrink_ffn == 0 && shrink_ball == 0, "physics shrink morphisms (rc=%d,%d)",
          shrink_ffn, shrink_ball);
    CHECK(m.n_params < params_grown, "params shrank (%zu -> %zu)",
          params_grown, m.n_params);
    CHECK(wubu_scale_clamp_interior(&m, calib, sizeof(calib), 0.80) == 0,
          "interior clamp after bidirectional scale");
    WuBuPhysicsTracker tracker;
    wubu_physics_tracker_init(&tracker);
    WuBuPhysicsTelemetry tel;
    memset(&tel, 0, sizeof(tel));
    int phrc = wubu_physics_telemetry(&m, calib, sizeof(calib), sizeof(calib),
                                      (size_t)T, &tracker, &tel);
    CHECK(phrc == 0 && isfinite(tel.bpc) && isfinite(tel.max_bn2) &&
          tel.max_bn2 < 0.85,
          "physics telemetry finite (max_bn2=%.5f)", tel.max_bn2);

    /* 6. Paged-KV evicted recall over the KVFS pager. */
    WuBuKvRecallCfg krc;
    wubu_kv_recall_default_config(&krc, 16u);
    krc.haystack_tokens = 2048u;
    krc.seed = seed;
    snprintf(krc.dir_path, sizeof(krc.dir_path), "%s/kv_recall", workdir);
    (void)mkdir(krc.dir_path, 0755);
    WuBuKvRecallReport krep;
    memset(&krep, 0, sizeof(krep));
    int krc_rc = wubu_kv_recall_run(&krc, &krep);
    CHECK(krc_rc == 0, "paged-kv recall run rc=%d", krc_rc);
    CHECK(krep.evicted_paged_recall >= 0.90 && krep.resident_recall >= 0.90,
          "two-regime recall evicted=%.3f resident=%.3f",
          krep.evicted_paged_recall, krep.resident_recall);
    CHECK(krep.nan_inf == 0u && krep.max_bn2 < 0.85,
          "kv recall finite (nan=%llu max_bn2=%.4f)",
          (unsigned long long)krep.nan_inf, krep.max_bn2);
    CHECK(krep.head_split_ok && krep.corrupt_page_rejected &&
          krep.truncated_page_rejected && krep.always_emit_cheat_rejected,
          "kv recall fail-closed guards");

    /* 7. Checkpoint save -> reload: bit-exact params + provenance, no NaN. */
    m.created_unix = 1700000000ULL;
    char ckpt_path[512];
    snprintf(ckpt_path, sizeof(ckpt_path), "%s/e2e.wubu", workdir);
    CHECK(wubu_save(&m, ckpt_path, true) == 0, "checkpoint save");
    WuBuModel m2;
    memset(&m2, 0, sizeof(m2));
    int lrc = wubu_load(&m2, ckpt_path);
    CHECK(lrc == 0, "checkpoint reload rc=%d", lrc);
    CHECK(m2.n_params == m.n_params, "param count preserved (%zu == %zu)",
          m2.n_params, m.n_params);
    CHECK(memcmp(m2.params, m.params, m.n_params * sizeof(float)) == 0,
          "reloaded params bit-exact");
    CHECK(m2.created_unix == m.created_unix,
          "provenance created_unix preserved (%llu == %llu)",
          (unsigned long long)m2.created_unix,
          (unsigned long long)m.created_unix);
    CHECK(wubu_config_fingerprint(&m2.cfg) == wubu_config_fingerprint(&m.cfg),
          "config fingerprint preserved");
    CHECK(all_params_finite(&m2), "reloaded params finite (zero NaN)");
    double reload_bn2 = 0.0;
    CHECK(wubu_probe_geometric_bn2(&m2, (const uint8_t *)text, T, &reload_bn2) == 0,
          "reloaded geometric probe");
    CHECK(isfinite(reload_bn2) && reload_bn2 < 0.85,
          "reloaded max_bn2 %.5f < 0.85", reload_bn2);

    /* 8. wubuos tool-use + hyperbolic voice/speech turn. */
    char osdir[512];
    snprintf(osdir, sizeof(osdir), "%s/wubuos", workdir);
    (void)mkdir(osdir, 0755);
    WuBuOSConfig ocfg;
    wubu_os_default_config(&ocfg);
    snprintf(ocfg.kv_dir, sizeof(ocfg.kv_dir), "%s", osdir);
    ocfg.kv_budget_bytes = 4u * 1024u * 1024u;
    ocfg.kv_d_model = 8u;
    ocfg.kv_page_tokens = 8u;
    ocfg.kv_ram_pages = 4u;
    ocfg.kv_max_ctx = 128u;
    ocfg.kv_max_gen = 128u;
    WuBuOS os;
    int orc = wubu_os_init(&os, &ocfg);
    CHECK(orc == WUBU_OS_OK, "wubuos init rc=%d", orc);
    WuBuOSToolResult tool_res;
    memset(&tool_res, 0, sizeof(tool_res));
    int trc = wubu_os_tool_eval(&ocfg, "2 + 3 * 4", strlen("2 + 3 * 4"), &tool_res);
    CHECK(trc == WUBU_OS_OK && tool_res.valid && tool_res.value == 14,
          "wubuos trapped tool eval -> %lld", (long long)tool_res.value);
    WuBuOSSyscall call;
    memset(&call, 0, sizeof(call));
    call.op = WUBU_OS_SYSCALL_TOOL_EXEC;
    call.expr = "7 * 6";
    call.expr_len = strlen(call.expr);
    int sub_rc = wubu_os_submit(&os, &call);
    uint64_t dispatched = 0u;
    int run_rc = (sub_rc == WUBU_OS_OK) ? wubu_os_run_pending(&os, &dispatched) : sub_rc;
    WuBuOSStats ostats;
    memset(&ostats, 0, sizeof(ostats));
    wubu_os_stats(&os, &ostats);
    CHECK(sub_rc == WUBU_OS_OK && run_rc == WUBU_OS_OK && dispatched == 1u,
          "wubuos tool-use syscall dispatched");
    CHECK(ostats.tool_accepted >= 1u && ostats.tool_rejected == 0u,
          "wubuos tool accepted (a=%llu r=%llu)",
          (unsigned long long)ostats.tool_accepted,
          (unsigned long long)ostats.tool_rejected);

    WuBuSpeechCfg spcfg;
    wubu_speech_default_cfg(&spcfg);
    WuBuVoiceTurn turn;
    int vrc = wubu_voice_turn_init(&turn, &spcfg, &ocfg);
    CHECK(vrc == WUBU_SPEECH_OK, "voice-turn init rc=%d", vrc);
    WuBuSpeechEvent ev = WUBU_SPEECH_EVENT_NONE;
    WuBuSpeechFrameInfo info;
    memset(&info, 0, sizeof(info));
    info.energy = 0.2;
    info.noise_floor = spcfg.vad_energy_floor;
    info.speech_score = info.energy / (spcfg.vad_energy_floor + spcfg.eps);
    info.speech = true;
    info.token_count = spcfg.token_count;
    for (uint32_t i = 0u; i < info.token_count; i++)
        info.acoustic_tokens[i] = (5u + i) % spcfg.token_levels;
    int frc = wubu_voice_turn_on_frame(&turn, &info, &ev);
    if (frc == WUBU_SPEECH_OK) {
        WuBuSpeechFrameInfo silent = info;
        silent.energy = 1e-6;
        silent.speech = false;
        silent.speech_score = 0.0;
        silent.token_count = 0u;
        frc = wubu_voice_turn_on_frame(&turn, &silent, &ev);
    }
    char vexpr[WUBU_SPEECH_MAX_TOOL_EXPR];
    vexpr[0] = '\0';
    int brc = (frc == WUBU_SPEECH_OK) ? wubu_voice_turn_build_expr(&turn, vexpr, sizeof(vexpr)) : frc;
    int64_t vval = -1;
    int crc = (brc == WUBU_SPEECH_OK) ? wubu_voice_turn_commit(&turn, &vval) : brc;
    CHECK(frc == WUBU_SPEECH_OK && brc == WUBU_SPEECH_OK && crc == WUBU_SPEECH_OK,
          "voice turn built and committed (frc=%d brc=%d crc=%d)", frc, brc, crc);
    CHECK(turn.tool_turns_accepted >= 1u && vval >= 0,
          "voice tool turn accepted=%u value=%lld",
          turn.tool_turns_accepted, (long long)vval);

    WuBuSpeechStream stream;
    int src = wubu_speech_stream_init(&stream, &spcfg);
    uint32_t stream_out = 0u;
    WuBuSpeechFrameInfo finfo;
    memset(&finfo, 0, sizeof(finfo));
    if (src == WUBU_SPEECH_OK) {
        uint32_t nfeed = spcfg.frame_len;
        double *in = (double *)calloc(nfeed, sizeof(double));
        double *rec = (double *)calloc(nfeed, sizeof(double));
        if (in && rec) {
            for (uint32_t i = 0u; i < nfeed; i++)
                in[i] = 0.3 * sin(6.28318530717958647692 * 440.0 *
                                  (double)i / (double)spcfg.sample_rate);
            src = wubu_speech_stream_feed(&stream, in, nfeed, rec, nfeed,
                                          &stream_out, &finfo);
        } else {
            src = -1;
        }
        free(in);
        free(rec);
        wubu_speech_stream_destroy(&stream);
    }
    CHECK(src == WUBU_SPEECH_OK && stream_out > 0u,
          "speech stream processed %u samples (rc=%d)", stream_out, src);
    CHECK(isfinite(finfo.max_bn2) && finfo.max_bn2 < 0.85,
          "speech frame ball boundary %.4f < 0.85", finfo.max_bn2);

    wubu_os_destroy(&os);
    wubu_free(&m2);
    wubu_free(&m);
    (void)rm_rf(workdir);

    printf("\nplumber e2e: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
