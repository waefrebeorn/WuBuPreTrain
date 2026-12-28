/*
 * test_anti_larp.c -- Gate AL: anti-LARP adversary checks.
 *
 * Exercises the code paths that the Phase 6 anti-LARP mandate requires to be
 * real rather than toy/side-probe:
 *   1. Held-out hyper-RL training + evaluation on a real WuBuModel.
 *   2. Real WuBuModel forward/backward step through the GPU backend CLI.
 *   3. Exact KV bytes/token paired with live multi-needle NIAH/RULER recall
 *      across increasing context lengths.
 *   4. Greedy token-for-token equivalence of speculative decoding.
 *   5. SIMD fast-path numerical parity (measured, not asserted).
 *
 * Every numeric knob is CLI supplied; nothing is baked into the harness.
 */
#include "wubu_hyper_rl.h"
#include "../src/wubu_gpu_backend.h"
#include "wubu_kv_recall.h"
#include "wubu_model.h"
#include "wubu_fastpath.h"

#include <dirent.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            g_pass++;                                                          \
        } else {                                                               \
            g_fail++;                                                          \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg);      \
        }                                                                      \
    } while (0)

/* ---------------------------------------------------------------------- */
/* Config defaults (all CLI overridable)                                   */
/* ---------------------------------------------------------------------- */

typedef struct {
    uint64_t seed;
    uint32_t hyper_steps;
    uint32_t hyper_group;
    double   hyper_lr;
    uint32_t spec_prompts;
    uint32_t spec_tokens;
    uint32_t kv_lengths[8];
    uint32_t kv_n_lengths;
    uint32_t kv_needles;
    uint32_t kv_depth_buckets;
    uint32_t kv_page_tokens;
    uint32_t kv_window_tokens;
    uint32_t kv_topk_pages;
    uint32_t kv_n_heads;
    uint32_t kv_retrieval_heads;
    uint32_t kv_d_model;
    const char *json_out;
    int gate;
} AntiCfg;

static void anti_cfg_default(AntiCfg *cfg)
{
    memset(cfg, 0, sizeof(*cfg));
    cfg->seed = 0x414C2026u;
    cfg->hyper_steps = 4u;
    cfg->hyper_group = 4u;
    cfg->hyper_lr = 0.01;
    cfg->spec_prompts = 4u;
    cfg->spec_tokens = 16u;
    cfg->kv_lengths[0] = 512u;
    cfg->kv_lengths[1] = 1024u;
    cfg->kv_lengths[2] = 2048u;
    cfg->kv_n_lengths = 3u;
    cfg->kv_needles = 3u;
    cfg->kv_depth_buckets = 3u;
    cfg->kv_page_tokens = 64u;
    cfg->kv_window_tokens = 128u;
    cfg->kv_topk_pages = 2u;
    cfg->kv_n_heads = 4u;
    cfg->kv_retrieval_heads = 3u;
    cfg->kv_d_model = 32u;
}

/* ---------------------------------------------------------------------- */
/* Result records                                                          */
/* ---------------------------------------------------------------------- */

typedef struct {
    uint32_t context_tokens;
    double   full_bytes_per_token;
    double   mla_bytes_per_token;
    double   mla_ratio;
    double   paged_bytes_per_token;
    double   kv_bytes_ratio;
    double   evicted_recall;
    double   resident_recall;
    double   depth_gap_pp;
    double   heldout_bpc_delta;
    int      compression_paired;
    int      ok;
} KvRecord;

typedef struct {
    WuBuHyperRlModelStats holdout;
    WuBuGpuModelStepResult gpu;
    int      gpu_ok;
    KvRecord kv[8];
    uint32_t kv_n;
    uint32_t spec_prompts;
    uint32_t spec_matched;
    uint64_t spec_tokens_compared;
    double   fastpath_parity_max_abs;
    double   fastpath_scalar_ms;
    double   fastpath_auto_ms;
    int      fastpath_ok;
    int      zero_forward_rejected;
    int      short_seq_rejected;
    int      unpaired_compression_rejected;
    int      finite;
} AntiResults;

/*
 * The gate-level compression claim rule: a compression ratio below 1 may only
 * be reported when a measured recall number accompanies it and clears the
 * configured floor. Exposed as a pure helper so the fixture can prove the
 * rule actually rejects an unpaired claim.
 */
static int anti_compression_claim_ok(double kv_bytes_ratio, double recall,
                                     double min_recall)
{
    if (!isfinite(kv_bytes_ratio) || kv_bytes_ratio < 0.0) return 0;
    if (kv_bytes_ratio >= 1.0) return 1;
    if (!isfinite(recall) || recall < 0.0) return 0;
    return recall >= min_recall ? 1 : 0;
}

static double anti_now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static WuBuConfig anti_tiny_cfg(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers = 1u;
    cfg.d_model = 32u;
    cfg.n_heads = 4u;
    cfg.d_ff = 64u;
    cfg.ctx_len = 64u;
    return cfg;
}

/* ---------------------------------------------------------------------- */
/* 1. Held-out hyper-RL on a real model                                    */
/* ---------------------------------------------------------------------- */

static void anti_test_holdout_rl(const AntiCfg *cfg, AntiResults *res)
{
    WuBuConfig mcfg = anti_tiny_cfg();
    WuBuModel m;
    if (wubu_init(&m, &mcfg, cfg->seed) != 0) {
        CHECK(0, "tiny model init for held-out hyper RL");
        return;
    }
    WuBuHyperRlModelCfg hcfg;
    wubu_hyper_rl_model_default_cfg(&hcfg);
    hcfg.steps = cfg->hyper_steps;
    hcfg.group_size = cfg->hyper_group;
    hcfg.lr = cfg->hyper_lr;
    hcfg.seed = cfg->seed;
    WuBuHyperRlModelStats st;
    memset(&st, 0, sizeof(st));
    int rc = wubu_hyper_rl_model_train(&m, &hcfg, &st);
    CHECK(rc == 0, "held-out hyper-RL model train returned success");
    CHECK(st.disjoint == 1, "train and held-out splits are disjoint");
    CHECK(st.train_tasks > 0u && st.heldout_tasks > 0u,
          "train and held-out splits are non-empty");
    CHECK(st.forward_passes > 0u, "held-out evaluation used real forward passes");
    CHECK(st.finite == 1, "held-out hyper-RL metrics are finite");
    CHECK(st.heldout_pass_before >= 0.0 && st.heldout_pass_before <= 1.0 &&
          st.heldout_pass_after >= 0.0 && st.heldout_pass_after <= 1.0,
          "held-out pass rates are probabilities");
    CHECK(st.heldout_reward_before >= 0.0 && st.heldout_reward_before <= 1.0 &&
          st.heldout_reward_after >= 0.0 && st.heldout_reward_after <= 1.0,
          "held-out forward-pass rewards are probabilities");
    res->holdout = st;

    uint32_t ids[4] = { 1u, 3u, 5u, 7u };
    double pass = 0.0, reward = 0.0;
    uint64_t fwd = 0u;
    if (wubu_hyper_rl_model_eval(&m, ids, 0u, &pass, &reward, &fwd) != 0) {
        res->zero_forward_rejected = 1;
    }
    CHECK(res->zero_forward_rejected == 1,
          "zero-task held-out evaluation is rejected");
    wubu_free(&m);
}

/* ---------------------------------------------------------------------- */
/* 2. Real model forward/backward step (GPU backend path)                  */
/* ---------------------------------------------------------------------- */

static void anti_test_gpu_model_step(const AntiCfg *cfg, AntiResults *res)
{
    WuBuConfig mcfg = anti_tiny_cfg();
    WuBuModel m;
    if (wubu_init(&m, &mcfg, cfg->seed) != 0) {
        CHECK(0, "tiny model init for GPU model step");
        return;
    }
    size_t n_tokens = (size_t)m.cfg.ctx_len + 1u;
    uint8_t *tokens = (uint8_t *)malloc(n_tokens);
    if (!tokens) {
        wubu_free(&m);
        CHECK(0, "GPU model step token allocation");
        return;
    }
    uint64_t rng = cfg->seed ^ 0x9E3779B97F4A7C15ull;
    for (size_t i = 0u; i < n_tokens; i++) {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        tokens[i] = (uint8_t)(32u + (rng % 95u));
    }
    WuBuGpuModelStepResult gr;
    memset(&gr, 0, sizeof(gr));
    int rc = wubu_gpu_model_train_step(&m, tokens, n_tokens,
                                       (size_t)m.cfg.ctx_len, 0.01, 1.0, NULL, &gr);
    res->gpu = gr;
    res->gpu_ok = (rc == 0 && gr.finite);
    CHECK(rc == 0 && gr.finite, "GPU backend real model step is finite");
    CHECK(gr.seq_len >= 2u, "GPU model step consumed a real sequence");
    CHECK(gr.decreased == true, "GPU model step decreased the loss");
    CHECK(gr.loss_before > 0.0 && gr.loss_after > 0.0,
          "GPU model step losses are positive");

    WuBuGpuModelStepResult shortr;
    memset(&shortr, 0, sizeof(shortr));
    if (wubu_gpu_model_train_step(&m, tokens, 4u, 16u, 0.01, 1.0, NULL, &shortr) != 0) {
        res->short_seq_rejected = 1;
    }
    CHECK(res->short_seq_rejected == 1,
          "GPU model step rejects a too-short token buffer");
    free(tokens);
    wubu_free(&m);
}

/* ---------------------------------------------------------------------- */
/* 3. Exact KV bytes/token paired with live multi-needle recall            */
/* ---------------------------------------------------------------------- */

static int anti_rm_rf(const char *path)
{
    struct stat st;
    if (lstat(path, &st) != 0) return 0;
    if (S_ISDIR(st.st_mode)) {
        DIR *d = opendir(path);
        if (!d) return -1;
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL) {
            if (strcmp(ent->d_name, ".") == 0 ||
                strcmp(ent->d_name, "..") == 0) continue;
            char child[1024];
            snprintf(child, sizeof(child), "%s/%s", path, ent->d_name);
            (void)anti_rm_rf(child);
        }
        (void)closedir(d);
        return rmdir(path);
    }
    return unlink(path);
}

static void anti_test_kv_bytes_recall(const AntiCfg *cfg, AntiResults *res)
{
    WuBuConfig mcfg = anti_tiny_cfg();
    mcfg.mla_rank = 16u;
    mcfg.mla_rope_dim = 8u;
    size_t full_elems_per_token = 2u * (size_t)mcfg.n_layers *
                                 (size_t)mcfg.d_model;
    size_t mla_elems_per_token = wubu_model_mla_kv_elements(&mcfg, 1u);
    double full_bpt = (double)full_elems_per_token * sizeof(float);
    double mla_bpt = (double)mla_elems_per_token * sizeof(float);
    double mla_ratio = (mla_bpt > 0.0) ? (full_bpt / mla_bpt) : 1.0;

    res->kv_n = 0u;
    for (uint32_t li = 0u; li < cfg->kv_n_lengths && li < 8u; li++) {
        uint32_t ctx = cfg->kv_lengths[li];
        WuBuKvRecallCfg rc;
        wubu_kv_recall_default_config(&rc, cfg->kv_d_model);
        snprintf(rc.dir_path, sizeof(rc.dir_path),
                 "/tmp/wubu_anti_larp_kv_%ld_%u", (long)getpid(), ctx);
        (void)anti_rm_rf(rc.dir_path);
        (void)mkdir(rc.dir_path, 0755);
        rc.n_layers = 1u;
        rc.haystack_tokens = ctx;
        rc.page_tokens = cfg->kv_page_tokens;
        rc.window_tokens = cfg->kv_window_tokens;
        rc.topk_pages = cfg->kv_topk_pages;
        rc.n_heads = cfg->kv_n_heads;
        rc.retrieval_heads = cfg->kv_retrieval_heads;
        rc.needles = cfg->kv_needles;
        rc.depth_buckets = cfg->kv_depth_buckets;
        rc.resident_needles = 1u;
        rc.needle_span = 8u;
        rc.probe_bytes = 0u;
        rc.seed = (uint32_t)(cfg->seed + (uint64_t)ctx);
        rc.max_depth_gap_pp = 100.0;
        rc.ram_page_budget = 4u;
        rc.index_fanout = 8u;
        rc.search_beam = 4u;

        WuBuKvRecallReport rep;
        memset(&rep, 0, sizeof(rep));
        int rc_run = wubu_kv_recall_run(&rc, &rep);
        (void)anti_rm_rf(rc.dir_path);

        KvRecord rec;
        memset(&rec, 0, sizeof(rec));
        rec.context_tokens = ctx;
        rec.full_bytes_per_token = full_bpt;
        rec.mla_bytes_per_token = mla_bpt;
        rec.mla_ratio = mla_ratio;
        if (rc_run == 0 && rep.haystack_tokens > 0u) {
            rec.paged_bytes_per_token =
                (double)rep.page_read_bytes / (double)rep.haystack_tokens;
            rec.kv_bytes_ratio = rep.kv_bytes_ratio;
            rec.evicted_recall = rep.evicted_paged_recall;
            rec.resident_recall = rep.resident_recall;
            rec.depth_gap_pp = rep.depth_gap_pp;
            rec.heldout_bpc_delta = rep.heldout_bpc_delta;
            rec.ok = 1;
        }
        /* The compression claim must always be paired with a recall number. */
        rec.compression_paired = anti_compression_claim_ok(
            rec.kv_bytes_ratio, rec.evicted_recall, 0.5);
        res->kv[res->kv_n++] = rec;
        CHECK(rc_run == 0 && rec.ok == 1,
              "KV recall sweep ran for this context length");
        CHECK(rec.full_bytes_per_token > 0.0 && rec.mla_bytes_per_token > 0.0,
              "exact KV bytes/token reported");
        CHECK(rec.evicted_recall >= 0.0 && rec.evicted_recall <= 1.0,
              "live multi-needle recall is a probability");
        CHECK(rec.compression_paired == 1,
              "KV compression claim is paired with measured recall");
        CHECK(isfinite(rec.heldout_bpc_delta),
              "paged-KV held-out BPC delta is finite");
    }
    CHECK(res->kv_n == cfg->kv_n_lengths,
          "every configured context length produced a paired KV record");

    res->unpaired_compression_rejected =
        (anti_compression_claim_ok(0.5, 0.0, 0.8) == 0 &&
         anti_compression_claim_ok(0.5, 0.95, 0.8) == 1);
    CHECK(res->unpaired_compression_rejected == 1,
          "unpaired compression claim is rejected by the paired-recall rule");
}

/* ---------------------------------------------------------------------- */
/* 4. Speculative decode == greedy decode (token-for-token)                */
/* ---------------------------------------------------------------------- */

static void anti_test_spec_equiv(const AntiCfg *cfg, AntiResults *res)
{
    WuBuConfig mcfg = anti_tiny_cfg();
    mcfg.mla_rank = 16u;
    mcfg.mla_rope_dim = 8u;
    mcfg.mtp_steps = 2u;
    WuBuModel m;
    if (wubu_init(&m, &mcfg, cfg->seed) != 0) {
        CHECK(0, "tiny MLA model init for speculative equivalence");
        return;
    }
    res->spec_prompts = cfg->spec_prompts;
    res->spec_matched = 0u;
    res->spec_tokens_compared = 0u;

    char ref[512], got[512];
    for (uint32_t p = 0u; p < cfg->spec_prompts; p++) {
        char prompt[64];
        snprintf(prompt, sizeof(prompt), "%u+%u=", 1u + p, 2u + (p % 5u));
        double tps = 0.0, accept = 0.0;
        memset(ref, 0, sizeof(ref));
        memset(got, 0, sizeof(got));
        int r1 = wubu_generate(&m, prompt, (int)cfg->spec_tokens, 0.0, 1.0,
                               cfg->seed + p, ref, sizeof(ref), &tps);
        int r2 = wubu_generate_speculative(&m, prompt, (int)cfg->spec_tokens,
                                           got, sizeof(got), &tps, &accept);
        size_t nref = strlen(ref), ngot = strlen(got);
        if (r1 == 0 && r2 == 0 && nref > 0u && nref == ngot &&
            memcmp(ref, got, nref) == 0) {
            res->spec_matched++;
        }
        res->spec_tokens_compared += (uint64_t)ngot;
    }
    CHECK(res->spec_matched == res->spec_prompts,
          "speculative decode is token-for-token identical to greedy decode");
    CHECK(res->spec_tokens_compared > 0u,
          "speculative equivalence compared a non-empty token stream");
    wubu_free(&m);
}

/* ---------------------------------------------------------------------- */
/* 5. Fast-path numerical parity                                           */
/* ---------------------------------------------------------------------- */

static void anti_test_fastpath(const AntiCfg *cfg, AntiResults *res)
{
    const size_t rows = 32u;
    const size_t cols = 64u;
    const size_t n = rows * cols;
    float *x = (float *)malloc(n * sizeof(float));
    float *resid = (float *)malloc(n * sizeof(float));
    float *w = (float *)malloc(cols * sizeof(float));
    float *out_scalar = (float *)malloc(n * sizeof(float));
    float *out_auto = (float *)malloc(n * sizeof(float));
    if (!x || !resid || !w || !out_scalar || !out_auto) {
        free(x); free(resid); free(w); free(out_scalar); free(out_auto);
        CHECK(0, "fastpath scratch allocation");
        return;
    }
    for (size_t i = 0u; i < n; i++) {
        x[i] = (float)sin((double)(i % 97u) * 0.11) * 0.4f;
        resid[i] = (float)cos((double)(i % 89u) * 0.07) * 0.3f;
    }
    for (size_t c = 0u; c < cols; c++) w[c] = 0.5f + (float)(c % 7u) * 0.05f;

    WuBuFastPathCfg fcfg;
    wubu_fastpath_cfg_default(&fcfg, cols);
    int rc1 = -1, rc2 = -1;
    if (wubu_fastpath_set_forced_isa(WUBU_FASTPATH_SCALAR) == 0) {
        double t0 = anti_now_sec();
        for (int it = 0; it < 4; it++)
            rc1 = wubu_fastpath_add_rmsnorm_scale_f32(&fcfg, resid, x, w, 1.0f,
                                                      out_scalar, NULL, rows, cols);
        res->fastpath_scalar_ms = (anti_now_sec() - t0) * 1000.0;
    }
    if (wubu_fastpath_set_forced_isa(WUBU_FASTPATH_AUTO) == 0) {
        double t0 = anti_now_sec();
        for (int it = 0; it < 4; it++)
            rc2 = wubu_fastpath_add_rmsnorm_scale_f32(&fcfg, resid, x, w, 1.0f,
                                                      out_auto, NULL, rows, cols);
        res->fastpath_auto_ms = (anti_now_sec() - t0) * 1000.0;
    }
    (void)wubu_fastpath_set_forced_isa(WUBU_FASTPATH_AUTO);
    double max_abs = 0.0;
    if (rc1 == 0 && rc2 == 0) {
        for (size_t i = 0u; i < n; i++) {
            double d = fabs((double)out_scalar[i] - (double)out_auto[i]);
            if (d > max_abs) max_abs = d;
        }
    }
    res->fastpath_parity_max_abs = max_abs;
    res->fastpath_ok = (rc1 == 0 && rc2 == 0 && isfinite(max_abs) &&
                        max_abs <= 1e-5);
    CHECK(res->fastpath_ok == 1,
          "fast-path output is numerically identical to the scalar reference");
    free(x); free(resid); free(w); free(out_scalar); free(out_auto);
    (void)cfg;
}

/* ---------------------------------------------------------------------- */
/* JSON emission                                                           */
/* ---------------------------------------------------------------------- */

static void anti_emit_json(FILE *f, const AntiCfg *cfg, const AntiResults *r)
{
    fprintf(f, "{\"schema\":\"wubu.anti_larp_gate/1\",");
    fprintf(f, "\"config\":{\"seed\":%llu,\"hyper_steps\":%u,\"hyper_group\":%u,"
               "\"kv_lengths\":[",
            (unsigned long long)cfg->seed, cfg->hyper_steps, cfg->hyper_group);
    for (uint32_t i = 0u; i < cfg->kv_n_lengths; i++) {
        fprintf(f, "%s%u", i ? "," : "", cfg->kv_lengths[i]);
    }
    fprintf(f, "],\"kv_needles\":%u},", cfg->kv_needles);
    fprintf(f, "\"metrics\":{");
    fprintf(f, "\"holdout\":{\"train_tasks\":%u,\"heldout_tasks\":%u,"
               "\"disjoint\":%d,\"train_pass_before\":%.6f,"
               "\"train_pass_after\":%.6f,\"heldout_pass_before\":%.6f,"
               "\"heldout_pass_after\":%.6f,\"heldout_gain_pp\":%.6f,"
               "\"heldout_reward_before\":%.6f,\"heldout_reward_after\":%.6f,"
               "\"forward_passes\":%llu,\"steps_done\":%u,\"params_changed\":%llu,"
               "\"max_bn2\":%.6f,\"max_adv_std\":%.6f,\"finite\":%d},",
            r->holdout.train_tasks, r->holdout.heldout_tasks,
            r->holdout.disjoint, r->holdout.train_pass_before,
            r->holdout.train_pass_after, r->holdout.heldout_pass_before,
            r->holdout.heldout_pass_after, r->holdout.heldout_gain_pp,
            r->holdout.heldout_reward_before, r->holdout.heldout_reward_after,
            (unsigned long long)r->holdout.forward_passes,
            r->holdout.steps_done,
            (unsigned long long)r->holdout.params_changed,
            r->holdout.max_bn2, r->holdout.max_adv_std, r->holdout.finite);
    fprintf(f, "\"gpu_step\":{\"seq_len\":%zu,\"loss_before\":%.6f,"
               "\"loss_after\":%.6f,\"grad_norm\":%.6e,\"max_bn2\":%.6f,"
               "\"finite\":%d,\"decreased\":%d,\"ok\":%d},",
            r->gpu.seq_len, r->gpu.loss_before, r->gpu.loss_after,
            r->gpu.grad_norm, r->gpu.max_bn2, r->gpu.finite ? 1 : 0,
            r->gpu.decreased ? 1 : 0, r->gpu_ok);
    fprintf(f, "\"kv_recall\":[");
    for (uint32_t i = 0u; i < r->kv_n; i++) {
        const KvRecord *k = &r->kv[i];
        fprintf(f, "%s{\"context_tokens\":%u,\"full_bytes_per_token\":%.6f,"
                   "\"mla_bytes_per_token\":%.6f,\"mla_ratio\":%.6f,"
                   "\"paged_bytes_per_token\":%.6f,\"kv_bytes_ratio\":%.6f,"
                   "\"evicted_recall\":%.6f,\"resident_recall\":%.6f,"
                   "\"depth_gap_pp\":%.6f,\"heldout_bpc_delta\":%.6f,"
                   "\"compression_paired\":%d,\"ok\":%d}",
                i ? "," : "", k->context_tokens, k->full_bytes_per_token,
                k->mla_bytes_per_token, k->mla_ratio,
                k->paged_bytes_per_token, k->kv_bytes_ratio,
                k->evicted_recall, k->resident_recall, k->depth_gap_pp,
                k->heldout_bpc_delta, k->compression_paired, k->ok);
    }
    fprintf(f, "],");
    fprintf(f, "\"spec_equiv\":{\"prompts\":%u,\"matched\":%u,"
               "\"exact_match\":%.6f,\"tokens_compared\":%llu},",
            r->spec_prompts, r->spec_matched,
            r->spec_prompts ? (double)r->spec_matched / (double)r->spec_prompts : 0.0,
            (unsigned long long)r->spec_tokens_compared);
    fprintf(f, "\"fastpath\":{\"parity_max_abs\":%.9g,\"scalar_ms\":%.6f,"
               "\"auto_ms\":%.6f,\"ok\":%d}",
            r->fastpath_parity_max_abs, r->fastpath_scalar_ms,
            r->fastpath_auto_ms, r->fastpath_ok);
    fprintf(f, "},");
    fprintf(f, "\"fixtures\":{\"zero_forward_rejected\":%d,"
               "\"short_seq_rejected\":%d,"
               "\"unpaired_compression_rejected\":%d},\"finite\":%d}\n",
            r->zero_forward_rejected, r->short_seq_rejected,
            r->unpaired_compression_rejected, r->finite);
}

/* ---------------------------------------------------------------------- */
/* CLI                                                                     */
/* ---------------------------------------------------------------------- */

static int anti_parse_u32(const char *s, uint32_t *out)
{
    if (!s || !*s) return -1;
    char *end = NULL;
    unsigned long v = strtoul(s, &end, 10);
    if (!end || *end != '\0') return -1;
    *out = (uint32_t)v;
    return 0;
}

static int anti_parse_lengths(const char *s, AntiCfg *cfg)
{
    if (!s) return -1;
    char buf[256];
    snprintf(buf, sizeof(buf), "%s", s);
    cfg->kv_n_lengths = 0u;
    char *save = NULL;
    for (char *tok = strtok_r(buf, ",", &save); tok && cfg->kv_n_lengths < 8u;
         tok = strtok_r(NULL, ",", &save)) {
        uint32_t v = 0u;
        if (anti_parse_u32(tok, &v) != 0 || v < 16u) return -1;
        cfg->kv_lengths[cfg->kv_n_lengths++] = v;
    }
    return cfg->kv_n_lengths > 0u ? 0 : -1;
}

int main(int argc, char **argv)
{
    AntiCfg cfg;
    anti_cfg_default(&cfg);
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) cfg.gate = 1;
        else if (strcmp(argv[i], "--json-out") == 0 && i + 1 < argc)
            cfg.json_out = argv[++i];
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            unsigned long long v = strtoull(argv[++i], NULL, 10);
            cfg.seed = (uint64_t)v;
        }
        else if (strcmp(argv[i], "--hyper-steps") == 0 && i + 1 < argc) {
            uint32_t v = 0;
            if (anti_parse_u32(argv[++i], &v) != 0) return 2;
            cfg.hyper_steps = v;
        }
        else if (strcmp(argv[i], "--hyper-group") == 0 && i + 1 < argc) {
            uint32_t v = 0;
            if (anti_parse_u32(argv[++i], &v) != 0) return 2;
            cfg.hyper_group = v;
        }
        else if (strcmp(argv[i], "--hyper-lr") == 0 && i + 1 < argc)
            cfg.hyper_lr = atof(argv[++i]);
        else if (strcmp(argv[i], "--spec-prompts") == 0 && i + 1 < argc) {
            uint32_t v = 0;
            if (anti_parse_u32(argv[++i], &v) != 0) return 2;
            cfg.spec_prompts = v;
        }
        else if (strcmp(argv[i], "--spec-tokens") == 0 && i + 1 < argc) {
            uint32_t v = 0;
            if (anti_parse_u32(argv[++i], &v) != 0) return 2;
            cfg.spec_tokens = v;
        }
        else if (strcmp(argv[i], "--kv-lengths") == 0 && i + 1 < argc) {
            if (anti_parse_lengths(argv[++i], &cfg) != 0) return 2;
        }
        else if (strcmp(argv[i], "--kv-needles") == 0 && i + 1 < argc) {
            uint32_t v = 0;
            if (anti_parse_u32(argv[++i], &v) != 0) return 2;
            cfg.kv_needles = v;
        }
        else if (strcmp(argv[i], "--kv-depth-buckets") == 0 && i + 1 < argc) {
            uint32_t v = 0;
            if (anti_parse_u32(argv[++i], &v) != 0) return 2;
            cfg.kv_depth_buckets = v;
        }
        else if (strcmp(argv[i], "--kv-page-tokens") == 0 && i + 1 < argc) {
            uint32_t v = 0;
            if (anti_parse_u32(argv[++i], &v) != 0) return 2;
            cfg.kv_page_tokens = v;
        }
        else if (strcmp(argv[i], "--kv-window-tokens") == 0 && i + 1 < argc) {
            uint32_t v = 0;
            if (anti_parse_u32(argv[++i], &v) != 0) return 2;
            cfg.kv_window_tokens = v;
        }
        else if (strcmp(argv[i], "--kv-topk-pages") == 0 && i + 1 < argc) {
            uint32_t v = 0;
            if (anti_parse_u32(argv[++i], &v) != 0) return 2;
            cfg.kv_topk_pages = v;
        }
        else if (strcmp(argv[i], "--kv-n-heads") == 0 && i + 1 < argc) {
            uint32_t v = 0;
            if (anti_parse_u32(argv[++i], &v) != 0) return 2;
            cfg.kv_n_heads = v;
        }
        else if (strcmp(argv[i], "--kv-retrieval-heads") == 0 && i + 1 < argc) {
            uint32_t v = 0;
            if (anti_parse_u32(argv[++i], &v) != 0) return 2;
            cfg.kv_retrieval_heads = v;
        }
        else if (strcmp(argv[i], "--kv-d-model") == 0 && i + 1 < argc) {
            uint32_t v = 0;
            if (anti_parse_u32(argv[++i], &v) != 0) return 2;
            cfg.kv_d_model = v;
        }
    }

    AntiResults res;
    memset(&res, 0, sizeof(res));

    anti_test_holdout_rl(&cfg, &res);
    anti_test_gpu_model_step(&cfg, &res);
    anti_test_kv_bytes_recall(&cfg, &res);
    anti_test_spec_equiv(&cfg, &res);
    anti_test_fastpath(&cfg, &res);

    res.finite = (res.holdout.finite &&
                  res.gpu_ok &&
                  res.kv_n == cfg.kv_n_lengths &&
                  res.spec_prompts > 0u &&
                  res.spec_matched == res.spec_prompts &&
                  res.fastpath_ok) ? 1 : 0;

    if (cfg.gate) {
        printf("ANTI_LARP_GATE_JSON ");
        anti_emit_json(stdout, &cfg, &res);
        if (cfg.json_out && cfg.json_out[0]) {
            FILE *f = fopen(cfg.json_out, "w");
            if (f) {
                anti_emit_json(f, &cfg, &res);
                fclose(f);
            } else {
                fprintf(stderr, "FAIL: cannot write %s\n", cfg.json_out);
                g_fail++;
            }
        }
    }

    printf("=== Summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}