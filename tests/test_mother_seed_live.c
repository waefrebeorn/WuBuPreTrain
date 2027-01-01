/*
 * test_mother_seed_live.c -- Regression and correctness tests for the
 * live streaming Dory2.0 mother-seed geodesic grafting driver.
 *
 * Covers:
 *   - bounded-memory WuBuShardStream row-block iteration + rewind
 *   - streaming Plato's Key graft with interior closure (max_bn2 < 0.85)
 *   - geodesic blend of external teacher-pool ball rows
 *   - matched-budget control vs grafted held-out BPC drop
 *   - planted failures rejected (tight interior bound, impossible BPC drop)
 */
#include "wubu_model.h"
#include "wubu_wizard_shard.h"
#include "wubu_mother_seed_live.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;
static WuBuMotherSeedLiveReport g_live_report;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

static uint64_t test_rng(uint64_t *state)
{
    uint64_t z = (*state += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static void fill_corpus(uint8_t *buf, size_t len, uint64_t seed)
{
    static const char *const words[] = {
        "wubu", "ball", "curve", "tangent", "loop", "plato", "key", "graft",
        "student", "teacher", "shard", "manifold", "geodesic", "token", "stream"
    };
    uint64_t rng = seed ? seed : 1ull;
    size_t pos = 0u;
    while (pos < len) {
        const char *w = words[(size_t)(test_rng(&rng) % (sizeof(words) / sizeof(words[0])))];
        size_t wl = strlen(w);
        for (size_t i = 0u; i < wl && pos < len; i++) buf[pos++] = (uint8_t)w[i];
        if (pos < len) buf[pos++] = (test_rng(&rng) % 5u == 0u) ? (uint8_t)'\n' : (uint8_t)' ';
    }
}

static int write_corpus(const char *path, size_t len, uint64_t seed)
{
    uint8_t *buf = (uint8_t *)malloc(len);
    if (!buf) return -1;
    fill_corpus(buf, len, seed);
    FILE *fp = fopen(path, "wb");
    if (!fp) { free(buf); return -1; }
    size_t n = fwrite(buf, 1u, len, fp);
    fclose(fp);
    free(buf);
    return (n == len) ? 0 : -1;
}

static void test_stream_iterator(const char *tmpdir)
{
    printf("[1] WuBuShardStream bounded row-block iteration\n");
    const uint64_t rows = 64u, cols = 32u;
    float *data = (float *)malloc((size_t)rows * cols * sizeof(float));
    if (!data) { CHECK(0, "alloc stream data"); return; }
    for (uint64_t i = 0u; i < rows * cols; i++) {
        data[i] = (float)(((int)(i % 37u) - 18) * 0.125);
    }
    char path[512];
    snprintf(path, sizeof(path), "%s/wubu_live_stream_%ld.safetensors",
             tmpdir, (long)getpid());
    uint64_t shape[2] = { rows, cols };
    CHECK(wubu_shard_write(path, "model.embed_tokens.weight",
                           WUBU_SHARD_DTYPE_BF16, shape, 2u, data,
                           (size_t)rows * cols) == 0, "write stream shard");

    WuBuShard sh;
    CHECK(wubu_shard_load_header(path, &sh) == 0, "load stream shard header");
    const WuBuShardTensorInfo *ti = wubu_shard_find(&sh, "model.embed_tokens.weight");
    CHECK(ti != NULL, "find stream tensor");
    if (!ti) { wubu_shard_free(&sh); free(data); return; }

    WuBuShardStream st;
    CHECK(wubu_shard_stream_open(&st, path, &sh, ti, 8u) == 0, "stream open block=8");
    CHECK(st.block_rows == 8u && st.cols == cols && st.end_row == rows,
          "stream geometry block=%llu cols=%llu end=%llu",
          (unsigned long long)st.block_rows, (unsigned long long)st.cols,
          (unsigned long long)st.end_row);

    float *block = (float *)malloc((size_t)st.block_elems * sizeof(float));
    uint64_t covered = 0u, blocks = 0u;
    int s = 0;
    double max_err = 0.0;
    while ((s = wubu_shard_stream_next(&st, block, (size_t)st.block_elems,
                                       NULL, NULL)) == 0) {
        /* re-read the block offset via a second full read for verification */
        blocks++;
    }
    CHECK(s == 1, "stream reaches EOF cleanly (rc=%d)", s);
    CHECK(blocks == rows / 8u, "stream block count %llu == %llu",
          (unsigned long long)blocks, (unsigned long long)(rows / 8u));

    /* Verify block contents match the source exactly. */
    CHECK(wubu_shard_stream_rewind(&st) == 0, "stream rewind");
    uint64_t off = 0u;
    while ((s = wubu_shard_stream_next(&st, block, (size_t)st.block_elems,
                                       &off, NULL)) == 0) {
        for (uint64_t i = 0u; i < cols * 8u; i++) {
            double d = fabs((double)block[i] - (double)data[off * cols + i]);
            if (d > max_err) max_err = d;
        }
        covered += 8u;
    }
    CHECK(s == 1 && covered == rows, "stream covers all rows (%llu)",
          (unsigned long long)covered);
    CHECK(max_err == 0.0, "stream block contents exact (%.2e)", max_err);

    /* block_rows == 0 must derive a block that fits the bounded buffer. */
    WuBuShardStream st2;
    CHECK(wubu_shard_stream_open(&st2, path, &sh, ti, 0u) == 0, "stream open auto");
    CHECK(st2.block_rows >= 1u &&
          st2.block_rows * st2.cols <= WUBU_SHARD_SLICE_BUF_BYTES,
          "auto block fits buffer (%llu rows)",
          (unsigned long long)st2.block_rows);
    wubu_shard_stream_close(&st2);

    /* Out-of-capacity read must fail closed. */
    CHECK(wubu_shard_stream_rewind(&st) == 0, "stream rewind 2");
    CHECK(wubu_shard_stream_next(&st, block, 1u, NULL, NULL) == -1,
          "stream rejects undersized output buffer");

    wubu_shard_stream_close(&st);
    wubu_shard_free(&sh);
    free(block);
    free(data);
    remove(path);
}

static void test_stream_graft(const char *tmpdir)
{
    printf("[2] streaming Plato's Key graft + interior closure\n");
    const uint64_t rows = 64u, cols = 96u;
    float *teacher = (float *)malloc((size_t)rows * cols * sizeof(float));
    if (!teacher) { CHECK(0, "alloc teacher"); return; }
    for (uint64_t i = 0u; i < rows; i++) {
        for (uint64_t j = 0u; j < cols; j++) {
            double a = (double)(i + 1u), b = (double)(j + 1u);
            teacher[i * cols + j] = (float)(0.35 * sin(0.37 * a + 0.11 * b) +
                                            0.25 * cos(0.07 * a * b) +
                                            0.10 * sin(0.9 * b));
        }
    }
    char path[512];
    snprintf(path, sizeof(path), "%s/wubu_live_graft_%ld.safetensors",
             tmpdir, (long)getpid());
    uint64_t shape[2] = { rows, cols };
    CHECK(wubu_shard_write(path, "model.embed_tokens.weight",
                           WUBU_SHARD_DTYPE_BF16, shape, 2u, teacher,
                           (size_t)rows * cols) == 0, "write graft shard");

    WuBuMotherSeedLiveCfg cfg;
    wubu_mother_seed_live_default_cfg(&cfg);
    WuBuConfig mcfg;
    CHECK(wubu_preset(WUBU_SCALE_TINY).d_model == 64u, "tiny preset geometry");
    mcfg = wubu_preset(WUBU_SCALE_TINY);
    WuBuModel m;
    CHECK(wubu_init(&m, &mcfg, 7u) == 0, "init graft target");

    cfg.block_rows = 16u;
    cfg.bn2_max = 0.85;
    WuBuMotherSeedLiveReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_mother_seed_graft_stream(&m, path, "model.embed_tokens.weight",
                                           &cfg, &rep);
    CHECK(rc == 0, "stream graft succeeds");
    CHECK(rep.blocks_streamed == 4u, "blocks streamed %llu == 4",
          (unsigned long long)rep.blocks_streamed);
    CHECK(rep.rows_grafted == rows, "rows grafted %llu == %llu",
          (unsigned long long)rep.rows_grafted, (unsigned long long)rows);
    CHECK(rep.spectral_energy >= 0.80, "spectral energy %.4f >= 0.80",
          rep.spectral_energy);
    CHECK(rep.absorb_max_bn2 > 0.0 && rep.absorb_max_bn2 < 0.85,
          "interior closure %.4f < 0.85", rep.absorb_max_bn2);
    CHECK(rep.dim_in == cols && rep.dim_out == mcfg.d_model,
          "dims %u -> %u", rep.dim_in, rep.dim_out);

    wubu_free(&m);
    remove(path);
    free(teacher);
}

static void test_ball_rows_graft(const char *tmpdir)
{
    printf("[3] geodesic blend of teacher-pool ball rows\n");
    (void)tmpdir;
    WuBuConfig mcfg = wubu_preset(WUBU_SCALE_TINY);
    WuBuModel m;
    CHECK(wubu_init(&m, &mcfg, 11u) == 0, "init ball-row target");
    const uint32_t D = mcfg.d_model;
    const size_t nrows = 8u;
    const uint32_t srcdim = D * 2u;   /* wider source rows must project cleanly */

    float *ball = (float *)malloc(nrows * (size_t)srcdim * sizeof(float));
    if (!ball) { CHECK(0, "alloc ball rows"); wubu_free(&m); return; }
    for (size_t i = 0u; i < nrows; i++) {
        for (uint32_t j = 0u; j < srcdim; j++) {
            ball[i * srcdim + j] = (float)(0.25 * sin(0.31 * (double)(i + 1u) +
                                                      0.17 * (double)(j + 1u)));
        }
    }

    WuBuMotherSeedLiveCfg cfg;
    wubu_mother_seed_live_default_cfg(&cfg);
    cfg.graft_alpha = 0.0;
    double bn2_zero = 0.0;
    CHECK(wubu_mother_seed_graft_ball_rows(&m, ball, nrows, srcdim, 0u,
                                           &cfg, &bn2_zero) == 0,
          "alpha=0 graft succeeds");
    float *snap = (float *)malloc(nrows * (size_t)D * sizeof(float));
    memcpy(snap, m.params + m.off_emb, nrows * (size_t)D * sizeof(float));

    cfg.graft_alpha = 1.0;
    double bn2_one = 0.0;
    CHECK(wubu_mother_seed_graft_ball_rows(&m, ball, nrows, srcdim, 0u,
                                           &cfg, &bn2_one) == 0,
          "alpha=1 graft succeeds");
    double moved = 0.0;
    for (size_t i = 0u; i < nrows * (size_t)D; i++) {
        double d = fabs((double)snap[i] - (double)(m.params + m.off_emb)[i]);
        if (d > moved) moved = d;
    }
    CHECK(moved > 1e-4, "alpha=1 moves embeddings (%.4e)", moved);
    CHECK(bn2_one > 0.0 && bn2_one < 0.85, "alpha=1 interior bn2 %.4f < 0.85", bn2_one);

    cfg.graft_alpha = 0.5;
    double bn2_half = 0.0;
    CHECK(wubu_mother_seed_graft_ball_rows(&m, ball, nrows, srcdim, 0u,
                                           &cfg, &bn2_half) == 0,
          "alpha=0.5 graft succeeds");
    CHECK(bn2_half > 0.0 && bn2_half < 0.85, "alpha=0.5 interior bn2 %.4f < 0.85",
          bn2_half);

    /* Out-of-range destination must fail closed. */
    CHECK(wubu_mother_seed_graft_ball_rows(&m, ball, nrows, srcdim,
                                           (uint64_t)mcfg.vocab_size, &cfg,
                                           NULL) == -1,
          "out-of-range rows rejected");

    free(snap);
    free(ball);
    wubu_free(&m);
}

static void test_live_run(const char *tmpdir)
{
    printf("[4] matched-budget live graft: verified BPC drop + closure\n");
    char train_path[512], val_path[512], shard_path[512], ckpt_path[512];
    snprintf(train_path, sizeof(train_path), "%s/wubu_live_train_%ld.txt",
             tmpdir, (long)getpid());
    snprintf(val_path, sizeof(val_path), "%s/wubu_live_val_%ld.txt",
             tmpdir, (long)getpid());
    snprintf(shard_path, sizeof(shard_path), "%s/wubu_live_teacher_%ld.safetensors",
             tmpdir, (long)getpid());
    snprintf(ckpt_path, sizeof(ckpt_path), "%s/wubu_live_out_%ld.wubu",
             tmpdir, (long)getpid());
    CHECK(write_corpus(train_path, 8192u, 0x1234u) == 0, "write train corpus");
    CHECK(write_corpus(val_path, 2048u, 0x5678u) == 0, "write val corpus");

    WuBuMotherSeedLiveCfg cfg;
    wubu_mother_seed_live_default_cfg(&cfg);
    cfg.steps = 40u;
    cfg.batch_size = 4u;
    cfg.seed = 42u;
    cfg.block_rows = 64u;
    cfg.bn2_max = 0.85;
    cfg.min_bpc_drop = 0.05;
    cfg.shard_path = shard_path;
    cfg.train_path = train_path;
    cfg.val_path = val_path;
    cfg.save_path = ckpt_path;

    /* Train a tiny teacher on the same corpus and export its embedding table
     * as the streamed mother-seed shard. */
    WuBuConfig scfg = wubu_preset(WUBU_SCALE_TINY);
    WuBuModel teacher;
    CHECK(wubu_init(&teacher, &scfg, 99u) == 0, "init teacher");
    {
        uint8_t *tr = (uint8_t *)malloc(8192u);
        uint8_t *va = (uint8_t *)malloc(2048u);
        if (tr && va) {
            FILE *f = fopen(train_path, "rb");
            if (f) { size_t wubu_mseed_read_ = fread(tr, 1u, 8192u, f); (void)wubu_mseed_read_; fclose(f); }
            f = fopen(val_path, "rb");
            if (f) { size_t wubu_mseed_read_ = fread(va, 1u, 2048u, f); (void)wubu_mseed_read_; fclose(f); }
            WuBuTrainConfig tc;
            memset(&tc, 0, sizeof(tc));
            tc.steps = 80;
            tc.batch_size = 4;
            tc.num_workers = 1;
            tc.lr_max = 0.01;
            tc.lr_min = 0.001;
            tc.warmup_steps = 5;
            tc.weight_decay = 0.01;
            tc.grad_clip = 1.0;
            tc.eval_every = 80;
            tc.eval_batches = 8;
            tc.seed = 99u;
            tc.lr_schedule = (WuBuLrSchedule)scfg.lr_schedule;
            tc.warmup_frac = (double)scfg.warmup_frac;
            tc.decay_frac = (double)scfg.decay_frac;
            tc.min_lr_ratio = (double)scfg.min_lr_ratio;
            tc.opt_type = (WuBuOptType)scfg.opt_type;
            tc.muon_lr = (double)scfg.muon_lr;
            tc.muon_beta = (double)scfg.muon_beta;
            tc.ns_steps = (int)scfg.ns_steps;
            tc.ns_a = (double)scfg.ns_a;
            tc.ns_b = (double)scfg.ns_b;
            tc.ns_c = (double)scfg.ns_c;
            WuBuTrainStats st;
            memset(&st, 0, sizeof(st));
            (void)wubu_train(&teacher, tr, 8192u, va, 2048u, &tc, &st);
        }
        free(tr);
        free(va);
    }
    {
        uint64_t shape[2] = { (uint64_t)scfg.vocab_size, (uint64_t)scfg.d_model };
        CHECK(wubu_shard_write(shard_path, "model.embed_tokens.weight",
                               WUBU_SHARD_DTYPE_BF16, shape, 2u,
                               teacher.params + teacher.off_emb,
                               (size_t)scfg.vocab_size * scfg.d_model) == 0,
              "export teacher embeddings shard");
    }
    wubu_free(&teacher);

    WuBuMotherSeedLiveReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_mother_seed_live_run(&cfg, &rep);
    if (rep.max_bn2 > 0.0) g_live_report = rep;
    CHECK(rc == 0, "live run passes all gates (rc=%d)", rc);
    CHECK(rep.blocks_streamed >= 2u, "streamed blocks %llu >= 2",
          (unsigned long long)rep.blocks_streamed);
    CHECK(rep.rows_grafted > 0u, "rows grafted %llu > 0",
          (unsigned long long)rep.rows_grafted);
    CHECK(isfinite(rep.control_bpc) && isfinite(rep.grafted_bpc),
          "control/grafted BPC finite (%.4f / %.4f)", rep.control_bpc,
          rep.grafted_bpc);
    CHECK(rep.bpc_drop >= cfg.min_bpc_drop,
          "verified BPC drop %.4f >= %.4f (control %.4f -> grafted %.4f)",
          rep.bpc_drop, cfg.min_bpc_drop, rep.control_bpc, rep.grafted_bpc);
    CHECK(rep.max_bn2 < cfg.bn2_max,
          "interior closure max_bn2 %.4f < %.4f", rep.max_bn2, cfg.bn2_max);
    CHECK(rep.interior_ok && rep.bpc_drop_ok, "gate booleans set");
    CHECK(rep.reload_exact, "saved checkpoint reloads exactly");

    remove(train_path);
    remove(val_path);
    remove(shard_path);
    remove(ckpt_path);
}

static void test_planted_failures(const char *tmpdir)
{
    printf("[5] planted failures rejected (tight interior bound / impossible BPC)\n");
    char shard_path[512];
    snprintf(shard_path, sizeof(shard_path), "%s/wubu_live_planted_%ld.safetensors",
             tmpdir, (long)getpid());
    const uint64_t rows = 64u, cols = 32u;
    float *data = (float *)malloc((size_t)rows * cols * sizeof(float));
    for (uint64_t i = 0u; i < rows * cols; i++) data[i] = 0.1f * sinf((float)i);
    uint64_t shape[2] = { rows, cols };
    (void)wubu_shard_write(shard_path, "model.embed_tokens.weight",
                           WUBU_SHARD_DTYPE_F32, shape, 2u, data,
                           (size_t)rows * cols);
    free(data);

    WuBuMotherSeedLiveCfg cfg;
    wubu_mother_seed_live_default_cfg(&cfg);
    cfg.shard_path = shard_path;
    cfg.steps = 2u;
    cfg.batch_size = 2u;

    /* Interior ceiling below the clamped radius must fail closed. */
    cfg.bn2_max = 0.01;
    WuBuMotherSeedLiveReport rep;
    CHECK(wubu_mother_seed_live_run(&cfg, &rep) != 0,
          "planted interior violation rejected");
    CHECK(rep.status != 0, "planted interior status != 0");

    /* Impossible BPC drop must fail closed. */
    cfg.bn2_max = 0.85;
    cfg.min_bpc_drop = 1000.0;
    CHECK(wubu_mother_seed_live_run(&cfg, &rep) != 0,
          "planted impossible BPC drop rejected");

    remove(shard_path);
}

/* Fill a WuBuTrainConfig with the same hyper-parameters the live driver uses. */
static void live_test_tc(WuBuTrainConfig *tc, const WuBuConfig *scfg,
                         int steps, uint64_t seed)
{
    memset(tc, 0, sizeof(*tc));
    tc->steps = steps;
    tc->batch_size = 4;
    tc->num_workers = 1;
    tc->lr_max = 0.01;
    tc->lr_min = 0.001;
    tc->warmup_steps = (steps >= 20) ? (steps / 10) : 1;
    tc->weight_decay = 0.01;
    tc->grad_clip = 1.0;
    tc->hclip_riem = 2.0;
    tc->max_bn2_guard = 0.85;
    tc->eval_every = steps;
    tc->eval_batches = 8;
    tc->seed = seed;
    tc->lr_schedule = (WuBuLrSchedule)scfg->lr_schedule;
    tc->warmup_frac = (double)scfg->warmup_frac;
    tc->decay_frac = (double)scfg->decay_frac;
    tc->min_lr_ratio = (double)scfg->min_lr_ratio;
    tc->opt_type = (WuBuOptType)scfg->opt_type;
    tc->muon_lr = (double)scfg->muon_lr;
    tc->muon_beta = (double)scfg->muon_beta;
    tc->ns_steps = (int)scfg->ns_steps;
    tc->ns_a = (double)scfg->ns_a;
    tc->ns_b = (double)scfg->ns_b;
    tc->ns_c = (double)scfg->ns_c;
}

static int read_file_bytes(const char *path, unsigned char **out, size_t *len)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); return -1; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return -1; }
    size_t n = (size_t)sz;
    unsigned char *buf = (unsigned char *)malloc(n ? n : 1u);
    if (!buf) { fclose(fp); return -1; }
    if (n > 0u && fread(buf, 1u, n, fp) != n) {
        free(buf); fclose(fp); return -1;
    }
    fclose(fp);
    *out = buf; *len = n;
    return 0;
}

static void test_warm_start_and_rollback(const char *tmpdir)
{
    printf("[6] existing-checkpoint graft: matched control + rollback\n");
    char train_path[512], val_path[512], warm_ckpt[512], shard_path[512];
    char out_ckpt[512], bad_shard[512];
    snprintf(train_path, sizeof(train_path), "%s/wubu_live_ws_train_%ld.txt",
             tmpdir, (long)getpid());
    snprintf(val_path, sizeof(val_path), "%s/wubu_live_ws_val_%ld.txt",
             tmpdir, (long)getpid());
    snprintf(warm_ckpt, sizeof(warm_ckpt), "%s/wubu_live_ws_base_%ld.wubu",
             tmpdir, (long)getpid());
    snprintf(shard_path, sizeof(shard_path), "%s/wubu_live_ws_seed_%ld.safetensors",
             tmpdir, (long)getpid());
    snprintf(out_ckpt, sizeof(out_ckpt), "%s/wubu_live_ws_out_%ld.wubu",
             tmpdir, (long)getpid());
    snprintf(bad_shard, sizeof(bad_shard), "%s/wubu_live_ws_bad_%ld.safetensors",
             tmpdir, (long)getpid());

    CHECK(write_corpus(train_path, 8192u, 0x1234u) == 0, "ws write train corpus");
    CHECK(write_corpus(val_path, 2048u, 0x5678u) == 0, "ws write val corpus");

    unsigned char *tr = NULL, *va = NULL;
    size_t tr_len = 0u, va_len = 0u;
    CHECK(read_file_bytes(train_path, &tr, &tr_len) == 0 && tr_len == 8192u,
          "ws read train corpus");
    CHECK(read_file_bytes(val_path, &va, &va_len) == 0 && va_len == 2048u,
          "ws read val corpus");
    if (!tr || !va) { free(tr); free(va); return; }

    WuBuConfig scfg = wubu_preset(WUBU_SCALE_TINY);

    /* Existing trained checkpoint (the warm start for both sides). */
    {
        WuBuModel base;
        CHECK(wubu_init(&base, &scfg, 42u) == 0, "ws init base");
        WuBuTrainConfig tc;
        live_test_tc(&tc, &scfg, 40, 42u);
        WuBuTrainStats st;
        memset(&st, 0, sizeof(st));
        CHECK(wubu_train(&base, tr, tr_len, va, va_len, &tc, &st) == 0,
              "ws train base checkpoint");
        CHECK(wubu_save(&base, warm_ckpt, false) == 0, "ws save base checkpoint");
        wubu_free(&base);
    }

    /* Better teacher embedding table -> a seed that can win. */
    {
        WuBuModel teacher;
        CHECK(wubu_init(&teacher, &scfg, 42u) == 0, "ws init teacher");
        WuBuTrainConfig tc;
        live_test_tc(&tc, &scfg, 80, 42u);
        WuBuTrainStats st;
        memset(&st, 0, sizeof(st));
        CHECK(wubu_train(&teacher, tr, tr_len, va, va_len, &tc, &st) == 0,
              "ws train teacher");
        uint64_t shape[2] = { (uint64_t)scfg.vocab_size, (uint64_t)scfg.d_model };
        CHECK(wubu_shard_write(shard_path, "model.embed_tokens.weight",
                               WUBU_SHARD_DTYPE_BF16, shape, 2u,
                               teacher.params + teacher.off_emb,
                               (size_t)scfg.vocab_size * scfg.d_model) == 0,
              "ws export teacher shard");
        wubu_free(&teacher);
    }

    /* Independent matched-budget control reference from the warm checkpoint. */
    double ref_bpc = 0.0;
    {
        WuBuModel ref;
        CHECK(wubu_load(&ref, warm_ckpt) == 0, "ws load warm ref");
        WuBuTrainConfig tc;
        live_test_tc(&tc, &scfg, 40, 42u);
        WuBuTrainStats st;
        memset(&st, 0, sizeof(st));
        CHECK(wubu_train(&ref, tr, tr_len, va, va_len, &tc, &st) == 0,
              "ws train warm ref control");
        ref_bpc = st.final_val_bpc;
        wubu_free(&ref);
    }

    WuBuMotherSeedLiveCfg cfg;
    wubu_mother_seed_live_default_cfg(&cfg);
    cfg.shard_path = shard_path;
    cfg.warm_start_path = warm_ckpt;
    cfg.train_path = train_path;
    cfg.val_path = val_path;
    cfg.save_path = out_ckpt;
    cfg.steps = 40u;
    cfg.batch_size = 4u;
    cfg.block_rows = 64u;
    cfg.bn2_max = 0.85;
    cfg.min_bpc_drop = 0.05;
    cfg.seed = 42u;

    WuBuMotherSeedLiveReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_mother_seed_live_run(&cfg, &rep);
    CHECK(rep.warm_started, "ws control warm-started from existing checkpoint");
    CHECK(fabs(rep.control_bpc - ref_bpc) < 1e-3,
          "ws matched control reproduces warm-start ref (%.6f vs %.6f)",
          rep.control_bpc, ref_bpc);
    CHECK(rep.control_bpc > 0.0 && rep.grafted_bpc > 0.0,
          "ws control and grafted BPC measured");
    CHECK((rc == 0) == (rep.bpc_drop >= cfg.min_bpc_drop),
          "ws gate matches measured held-out BPC drop (%.6f vs %.6f)",
          rep.bpc_drop, cfg.min_bpc_drop);
    if (rc == 0) {
        CHECK(rep.bpc_drop_ok && rep.reload_exact && !rep.rolled_back,
              "ws accepted graft saved and reloaded exactly");
        CHECK(access(out_ckpt, F_OK) == 0, "ws accepted checkpoint exists");
    } else {
        CHECK(!rep.bpc_drop_ok && rep.rolled_back,
              "ws rejected graft is rolled back");
        CHECK(access(out_ckpt, F_OK) != 0,
              "ws rejected graft did not write a checkpoint");
    }

    /* Poisoned seed: gate must reject and leave the checkpoint byte-identical. */
    {
        const uint64_t rows = 64u, cols = 64u;
        float *poison = (float *)malloc((size_t)rows * cols * sizeof(float));
        if (poison) {
            for (uint64_t i = 0u; i < rows * cols; i++) {
                poison[i] = (float)((int)(i % 29u) - 14) * 0.5f;
            }
            uint64_t shape[2] = { rows, cols };
            (void)wubu_shard_write(bad_shard, "model.embed_tokens.weight",
                                   WUBU_SHARD_DTYPE_F32, shape, 2u, poison,
                                   (size_t)rows * cols);
            free(poison);
        }
    }

    unsigned char *before = NULL, *after = NULL;
    size_t before_len = 0u, after_len = 0u;
    CHECK(read_file_bytes(warm_ckpt, &before, &before_len) == 0,
          "ws read warm checkpoint before poisoned graft");

    cfg.shard_path = bad_shard;
    cfg.warm_start_path = warm_ckpt;
    cfg.save_path = warm_ckpt;
    cfg.min_bpc_drop = 0.05;
    WuBuMotherSeedLiveReport bad_rep;
    memset(&bad_rep, 0, sizeof(bad_rep));
    int bad_rc = wubu_mother_seed_live_run(&cfg, &bad_rep);
    CHECK(bad_rc != 0, "ws poisoned graft rejected");
    CHECK(bad_rep.rolled_back, "ws poisoned graft rolled back");
    CHECK(!bad_rep.bpc_drop_ok, "ws poisoned graft bpc gate false");

    CHECK(read_file_bytes(warm_ckpt, &after, &after_len) == 0,
          "ws read warm checkpoint after poisoned graft");
    CHECK(before_len == after_len &&
          before_len > 0u &&
          memcmp(before, after, before_len) == 0,
          "ws rejected graft left checkpoint byte-identical");

    free(before);
    free(after);
    free(tr);
    free(va);
    remove(train_path);
    remove(val_path);
    remove(warm_ckpt);
    remove(shard_path);
    remove(out_ckpt);
    remove(bad_shard);
}

int main(void)
{
    char tmpdir[256];
    snprintf(tmpdir, sizeof(tmpdir), "/tmp/wubu_live_test_%ld", (long)getpid());
    if (mkdir(tmpdir, 0700) != 0) {
        /* fall back to /tmp */
        snprintf(tmpdir, sizeof(tmpdir), "/tmp");
    }

    test_stream_iterator(tmpdir);
    test_stream_graft(tmpdir);
    test_ball_rows_graft(tmpdir);
    test_live_run(tmpdir);
    test_planted_failures(tmpdir);
    test_warm_start_and_rollback(tmpdir);

    const WuBuMotherSeedLiveReport *r = &g_live_report;
    bool finite = isfinite(r->control_bpc) && isfinite(r->grafted_bpc) &&
                  isfinite(r->absorbed_bpc) && isfinite(r->bpc_drop) &&
                  isfinite(r->max_bn2) && isfinite(r->absorb_max_bn2) &&
                  isfinite(r->spectral_energy) && isfinite(r->cosine_corr_min);
    printf("MOTHER_SEED_LIVE_GATE_JSON {"
           "\"schema\":\"wubu.mother_seed_live_gate/1\","
           "\"blocks_streamed\":%llu,"
           "\"rows_grafted\":%llu,"
           "\"dim_in\":%u,"
           "\"dim_out\":%u,"
           "\"spectral_energy\":%.6f,"
           "\"cosine_corr_min\":%.6f,"
           "\"absorb_max_bn2\":%.6f,"
           "\"max_bn2\":%.6f,"
           "\"control_bpc\":%.6f,"
           "\"absorbed_bpc\":%.6f,"
           "\"grafted_bpc\":%.6f,"
           "\"bpc_drop\":%.6f,"
           "\"interior_ok\":%s,"
           "\"bpc_drop_ok\":%s,"
           "\"reload_exact\":%s,"
           "\"finite\":%s,"
           "\"checks_passed\":%d,"
           "\"checks_failed\":%d}"
           "\n",
           (unsigned long long)r->blocks_streamed,
           (unsigned long long)r->rows_grafted,
           r->dim_in, r->dim_out,
           r->spectral_energy, r->cosine_corr_min,
           r->absorb_max_bn2, r->max_bn2,
           r->control_bpc, r->absorbed_bpc, r->grafted_bpc, r->bpc_drop,
           r->interior_ok ? "true" : "false",
           r->bpc_drop_ok ? "true" : "false",
           r->reload_exact ? "true" : "false",
           finite ? "true" : "false",
           g_pass, g_fail);

    printf("\n=== Mother-Seed Live Test Summary: %d passed, %d failed ===\n",
           g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
