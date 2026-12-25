#define _POSIX_C_SOURCE 200809L

#include "wubu_curriculum.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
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

static double now_seconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static size_t make_doc(char *out, size_t cap, uint64_t seed, size_t target)
{
    static const char *words[] = {
        "hyperbolic", "geometry", "curriculum", "stream", "parquet",
        "bandit", "entropy", "perplexity", "quarantine", "deduplication",
        "bloom", "minhash", "gradient", "temperature", "basin", "shard",
        "token", "window", "quality", "analysis", "metric", "sample",
        "buffer", "selfplay", "verify", "resume", "cursor", "weight",
        "novelty", "diversity", "pattern", "sequence"
    };
    const size_t nwords = sizeof(words) / sizeof(words[0]);
    WuBuRng rng;
    wubu_rng_seed(&rng, seed);
    size_t len = 0;
    size_t line_pos = 0;
    while (len + 16u < target && len + 16u < cap) {
        const char *w = words[wubu_rng_bounded(&rng, (uint32_t)nwords)];
        const char *sep = (line_pos > 45u) ? "\n" : " ";
        int n = snprintf(out + len, cap - len, "%s%s", w, sep);
        if (n < 0) break;
        len += (size_t)n;
        if (sep[0] == '\n') line_pos = 0;
        else line_pos += strlen(w) + 1u;
    }
    if (cap > 0) out[len < cap ? len : cap - 1u] = '\0';
    return len;
}

static void make_chunks(char chunks[4][65], uint64_t seed)
{
    static const char alphabet[] =
        "abcdefghijklmnopqrstuvwxyz0123456789";
    size_t alen = strlen(alphabet);
    WuBuRng rng;
    wubu_rng_seed(&rng, seed);
    for (int c = 0; c < 4; c++) {
        for (int i = 0; i < 64; i++) {
            chunks[c][i] = alphabet[wubu_rng_bounded(&rng, (uint32_t)alen)];
        }
        chunks[c][64] = '\0';
    }
}

/* ---------------- Test 1: xxHash64 + deterministic RNG ---------------- */
static void test_xxhash_and_rng(void)
{
    printf("[Test 1] Streaming xxHash64 + SplitMix64 RNG\n");
    CHECK(wubu_xxh64("", 0, 0) == 0xef46db3751d8e999ULL,
          "empty xxh64 vector");
    CHECK(wubu_xxh64("a", 1, 0) == 0xd24ec4f1a98c6e5bULL,
          "a xxh64 vector");
    CHECK(wubu_xxh64("abc", 3, 0) == 0x44bc2cf5ad770999ULL,
          "abc xxh64 vector");
    CHECK(wubu_xxh64("abcd", 4, 0) == 0xde0327b0d25d92ccULL,
          "abcd xxh64 vector");

    unsigned char buf[4096];
    for (size_t i = 0; i < sizeof(buf); i++) {
        buf[i] = (unsigned char)((i * 131u + 17u) & 0xffu);
    }
    uint64_t one = wubu_xxh64(buf, sizeof(buf), 42);
    for (size_t step = 1; step <= 37; step++) {
        WuBuXxHash64 st;
        wubu_xxh64_init(&st, 42);
        size_t off = 0;
        while (off < sizeof(buf)) {
            size_t n = step;
            if (off + n > sizeof(buf)) n = sizeof(buf) - off;
            wubu_xxh64_update(&st, buf + off, n);
            off += n;
        }
        CHECK(wubu_xxh64_digest(&st) == one,
              "streaming xxh64 matches one-shot at step=%zu", step);
    }
    CHECK(wubu_xxh64(buf, sizeof(buf), 43) != one,
          "xxh64 seed changes digest");

    /* xxHash64 throughput: hard >= 1.0 GB/s gate under -O2. */
    {
        const size_t bench_bytes = 1u << 20;
        unsigned char *bb = (unsigned char *)calloc(bench_bytes, 1u);
        CHECK(bb != NULL, "xxh64 benchmark buffer alloc");
        if (bb) {
            for (size_t i = 0; i < bench_bytes; i++) bb[i] = (unsigned char)(i * 37u + 11u);
            volatile uint64_t sink = 0u;
            double best = 1e30;
            for (int trial = 0; trial < 3; trial++) {
                double t0 = now_seconds();
                for (int rep = 0; rep < 64; rep++) {
                    sink += wubu_xxh64(bb, bench_bytes, (uint64_t)rep);
                }
                double dt = now_seconds() - t0;
                if (dt < best) best = dt;
            }
            double gbps = ((double)bench_bytes * 64.0 / 1e9) / (best > 0.0 ? best : 1.0);
            (void)sink;
#if !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_UNDEFINED__)
            CHECK(gbps >= 1.0, "xxHash64 throughput %.2f GB/s >= 1.0 GB/s", gbps);
#endif
            printf("  xxHash64 throughput: %.2f GB/s\n", gbps);
            free(bb);
        }
    }

    WuBuRng r1, r2;
    wubu_rng_seed(&r1, 1234);
    wubu_rng_seed(&r2, 1234);
    uint64_t a = wubu_rng_next(&r1);
    uint64_t b = wubu_rng_next(&r2);
    CHECK(a == b && a != 0, "SplitMix64 deterministic sequence");
    bool in_range = true;
    for (int i = 0; i < 10000; i++) {
        if (wubu_rng_bounded(&r1, 7) >= 7u) in_range = false;
        double u = wubu_rng_uniform(&r1);
        if (!(u >= 0.0 && u < 1.0)) in_range = false;
    }
    CHECK(in_range, "RNG bounded/uniform ranges respected");

    uint32_t arr[16], arr2[16];
    for (uint32_t i = 0; i < 16; i++) arr[i] = i;
    memcpy(arr2, arr, sizeof(arr));
    WuBuRng sr1, sr2;
    wubu_rng_seed(&sr1, 99);
    wubu_rng_seed(&sr2, 99);
    wubu_rng_shuffle_u32(&sr1, arr, 16);
    wubu_rng_shuffle_u32(&sr2, arr2, 16);
    bool perm = true;
    bool same = true;
    uint32_t seen[16] = {0};
    for (int i = 0; i < 16; i++) {
        if (arr[i] >= 16u) perm = false;
        else if (seen[arr[i]]++) perm = false;
        if (arr[i] != arr2[i]) same = false;
    }
    CHECK(perm && same, "shuffle is a deterministic permutation");
}

/* ---------------- Test 2: text statistics, bigram & quality ---------------- */
static void test_text_quality(void)
{
    printf("[Test 2] Text entropy, normalization, bigram model & quality gates\n");
    uint8_t uniform[512];
    for (size_t i = 0; i < sizeof(uniform); i++) uniform[i] = (uint8_t)(i % 256u);
    double h = wubu_byte_entropy_bits(uniform, sizeof(uniform));
    CHECK(fabs(h - 8.0) < 1e-9, "uniform 256-byte entropy=8 bits (got %.6f)", h);
    uint8_t zeros[64];
    memset(zeros, 0, sizeof(zeros));
    CHECK(wubu_byte_entropy_bits(zeros, sizeof(zeros)) == 0.0,
          "constant byte entropy=0");

    char norm[64];
    size_t nl = wubu_text_normalize_whitespace("  Hello\t\tWORLD\r\n", 16,
                                               norm, sizeof(norm));
    CHECK(nl == 11u && strcmp(norm, "hello world") == 0,
          "whitespace/case normalization '%s'", norm);

    WuBuByteBigramModel model;
    wubu_bigram_init(&model);
    double ce0 = wubu_bigram_cross_entropy(&model, (const uint8_t *)"abab",
                                           4, 0.1);
    CHECK(fabs(ce0 - 8.0) < 0.1, "uniform bigram CE≈8 bits (got %.4f)", ce0);
    char train[1025];
    for (int i = 0; i < 1024; i++) train[i] = (i % 2 == 0) ? 'a' : 'b';
    train[1024] = '\0';
    wubu_bigram_train(&model, (const uint8_t *)train, 1024u);
    double ce1 = wubu_bigram_cross_entropy(&model, (const uint8_t *)train,
                                           1024u, 0.1);
    CHECK(ce1 < 2.0, "trained bigram CE drops (got %.4f)", ce1);

    WuBuQualityConfig qcfg;
    wubu_quality_config_default(&qcfg);
    qcfg.min_doc_bytes = 32u;
    qcfg.max_doc_bytes = 4096u;
    qcfg.min_unique_bytes = 6u;
    qcfg.min_unique_tokens = 6u;
    qcfg.min_entropy_bits = 1.0;
    qcfg.max_entropy_bits = 7.95;
    qcfg.max_line_repeat_ratio = 0.5;
    qcfg.min_bigram_perplexity = 0.5;
    qcfg.max_bigram_perplexity = 1e9;
    qcfg.min_bigram_train_bytes = 1000000u;

    char doc[512];
    size_t dlen = make_doc(doc, sizeof(doc), 5, 240);
    WuBuQualityReport rep;
    wubu_quality_evaluate(&model, &qcfg, false, (const uint8_t *)doc, dlen, &rep);
    CHECK(rep.accepted && rep.reason == WUBU_QUALITY_OK,
          "varied doc passes quality (reason=%s unique_bytes=%u tokens=%u)",
          wubu_quality_reason_name(rep.reason), rep.unique_bytes,
          rep.unique_tokens);
    CHECK(rep.entropy_bits > 3.0 && rep.unique_bytes > 10u,
          "varied doc stats populated H=%.3f", rep.entropy_bits);

    wubu_quality_evaluate(&model, &qcfg, false, (const uint8_t *)"tiny", 4, &rep);
    CHECK(!rep.accepted && rep.reason == WUBU_QUALITY_TOO_SHORT,
          "short doc rejected");

    char low[128];
    memset(low, 'a', sizeof(low) - 1u);
    low[sizeof(low) - 1u] = '\0';
    wubu_quality_evaluate(&model, &qcfg, false, (const uint8_t *)low, 127, &rep);
    CHECK(!rep.accepted &&
          (rep.reason == WUBU_QUALITY_LOW_DIVERSITY ||
           rep.reason == WUBU_QUALITY_LOW_ENTROPY),
          "low-diversity doc rejected (%s)", wubu_quality_reason_name(rep.reason));

    const char *rep_lines =
        "alpha beta gamma delta epsilon zeta eta theta iota kappa\n"
        "repeated boilerplate text line with many distinct words\n"
        "repeated boilerplate text line with many distinct words\n"
        "repeated boilerplate text line with many distinct words\n"
        "final unique tail line with different tokens !@#%^&*()\n";
    size_t rl = strlen(rep_lines);
    wubu_quality_evaluate(&model, &qcfg, false, (const uint8_t *)rep_lines, rl, &rep);
    CHECK(rep.accepted && rep.line_repeat_ratio > 0.3,
          "repetitive doc passes normal bar ratio=%.2f", rep.line_repeat_ratio);

    WuBuQualityConfig qanneal = qcfg;
    qanneal.anneal_strictness = 1.5;
    wubu_quality_evaluate(&model, &qanneal, true, (const uint8_t *)rep_lines, rl, &rep);
    CHECK(!rep.accepted && rep.reason == WUBU_QUALITY_REPETITIVE_LINES,
          "anneal strictness rejects repetitive doc (%s)",
          wubu_quality_reason_name(rep.reason));
}

/* ---------------- Test 3: EXP3 basin bandit & temperature ---------------- */
static void test_bandit(void)
{
    printf("[Test 3] EXP3 basin bandit + dynamic basin temperature\n");
    WuBuBanditConfig cfg;
    wubu_bandit_config_default(&cfg);
    cfg.eta = 0.5;
    cfg.gamma_init = 0.05;
    cfg.gamma_min = 0.005;
    cfg.gamma_decay = 0.99;
    cfg.temp_init = 1.0;
    cfg.temp_min = 0.2;
    cfg.temp_max = 5.0;
    cfg.temp_lr = 0.05;
    cfg.target_entropy_frac = 0.85;
    cfg.min_prob = 0.02;
    cfg.ucb_scale = 0.1;
    cfg.worst_loss_gap = 0.05;
    cfg.worst_boost = 0.0;
    cfg.epoch_penalty = 0.02;

    WuBuBasinBandit b;
    CHECK(wubu_bandit_init(&b, &cfg, 3) == 0, "bandit init");
    double sum = b.probs[0] + b.probs[1] + b.probs[2];
    CHECK(fabs(sum - 1.0) < 1e-12, "initial probabilities sum to 1 (%.12f)", sum);
    CHECK(fabs(b.probs[0] - 1.0 / 3.0) < 1e-12, "initial uniform probabilities");
    CHECK(fabs(b.entropy - log(3.0)) < 1e-12, "initial entropy=ln(K)");

    uint32_t counts[3] = {0, 0, 0};
    bool temp_ok = true;
    for (int i = 0; i < 30000; i++) {
        uint32_t idx = 99;
        double temp = -1.0;
        if (wubu_bandit_select(&b, &idx, &temp) != 0 || idx >= 3u) temp_ok = false;
        else {
            counts[idx]++;
            if (!(temp >= cfg.temp_min - 1e-12 && temp <= cfg.temp_max + 1e-12)) {
                temp_ok = false;
            }
        }
    }
    CHECK(counts[0] > 7000u && counts[1] > 7000u && counts[2] > 7000u,
          "uniform sampling spread (%u/%u/%u)", counts[0], counts[1], counts[2]);
    CHECK(temp_ok, "basin temperatures remain in configured range");

    for (int i = 0; i < 60; i++) {
        CHECK(wubu_bandit_update(&b, 0, 0.1, 16) == 0, "update basin 0");
        CHECK(wubu_bandit_update(&b, 1, 5.0, 16) == 0, "update basin 1");
        CHECK(wubu_bandit_update(&b, 2, 5.0, 16) == 0, "update basin 2");
    }
    CHECK(b.probs[0] > b.probs[1],
          "low-loss basin gains probability (%.4f vs %.4f)", b.probs[0], b.probs[1]);
    CHECK(b.probs[0] > 0.5, "low-loss basin dominates (%.4f)", b.probs[0]);
    CHECK(b.entropy < log(3.0), "entropy contracts after learning (%.4f)", b.entropy);
    double floor_ok = 1.0;
    for (int i = 0; i < 3; i++) {
        if (b.probs[i] < cfg.min_prob - 1e-12) floor_ok = 0.0;
    }
    CHECK(floor_ok > 0.0, "exploration floor preserved");
    CHECK(b.temperature >= cfg.temp_min && b.temperature <= cfg.temp_max,
          "temperature adapted within bounds (%.4f)", b.temperature);
    CHECK(b.gamma >= cfg.gamma_min && b.gamma <= cfg.gamma_init,
          "gamma decay within bounds (%.6f)", b.gamma);

    WuBuBanditConfig lcfg = cfg;
    lcfg.worst_loss_gap = 0.05;
    lcfg.worst_boost = 1.0;
    WuBuBasinBandit bl;
    CHECK(wubu_bandit_init(&bl, &lcfg, 3) == 0, "lagrange bandit init");
    wubu_bandit_update(&bl, 0, 0.1, 8);
    wubu_bandit_update(&bl, 1, 5.0, 8);
    wubu_bandit_update(&bl, 2, 4.0, 8);
    CHECK(bl.lagrange_boosts > 0u, "worst-domain Lagrangian boosted (%llu)",
          (unsigned long long)bl.lagrange_boosts);
    CHECK(bl.weights[1] >= bl.weights[0],
          "worst basin weight boosted (%.4f >= %.4f)", bl.weights[1], bl.weights[0]);
    wubu_bandit_destroy(&bl);

    uint64_t h1 = wubu_bandit_state_hash(&b);
    char text[4096];
    int tl = wubu_bandit_serialize(&b, text, sizeof(text));
    CHECK(tl > 0, "bandit serialize returned %d", tl);
    WuBuBasinBandit b2;
    CHECK(wubu_bandit_init(&b2, &cfg, 3) == 0, "bandit2 init");
    CHECK(wubu_bandit_deserialize(&b2, text) == 0, "bandit deserialize");
    CHECK(wubu_bandit_state_hash(&b2) == h1, "bandit round-trip hash identical");
    CHECK(b2.t == b.t && b2.gamma == b.gamma && b2.temperature == b.temperature,
          "bandit round-trip scalars identical");

    char *bad = (char *)malloc(strlen(text) + 1u);
    CHECK(bad != NULL, "buffer alloc");
    if (bad) {
        memcpy(bad, text, strlen(text) + 1u);
        size_t blen = strlen(bad);
        bad[blen - 3u] = (bad[blen - 3u] == '0') ? '1' : '0';
        WuBuBasinBandit b3;
        CHECK(wubu_bandit_init(&b3, &cfg, 3) == 0, "bandit3 init");
        CHECK(wubu_bandit_deserialize(&b3, bad) != 0,
              "corrupt bandit checksum rejected");
        wubu_bandit_destroy(&b3);
        free(bad);
    }

    const char *bpath = "/tmp/wubu_bandit_state.txt";
    remove(bpath);
    CHECK(wubu_bandit_save(&b, bpath) == 0, "bandit save file");
    WuBuBasinBandit b4;
    CHECK(wubu_bandit_init(&b4, &cfg, 3) == 0, "bandit4 init");
    CHECK(wubu_bandit_load(&b4, bpath) == 0, "bandit load file");
    CHECK(wubu_bandit_state_hash(&b4) == h1, "bandit file round-trip hash");
    remove(bpath);

    CHECK(wubu_bandit_mask(&b2, 0, true) == 0, "mask basin 0");
    CHECK(b2.probs[0] == 0.0, "masked basin prob 0");
    bool never = true;
    for (int i = 0; i < 500; i++) {
        uint32_t idx = 0;
        double tmp = 0.0;
        wubu_bandit_select(&b2, &idx, &tmp);
        if (idx == 0u) never = false;
    }
    CHECK(never, "masked basin never selected");
    wubu_bandit_mask(&b2, 0, false);
    CHECK(b2.probs[0] > 0.0, "unmask restores probability");

    WuBuBanditConfig fcfg = cfg;
    fcfg.frozen = true;
    WuBuBasinBandit bf;
    CHECK(wubu_bandit_init(&bf, &fcfg, 3) == 0, "frozen bandit init");
    for (int i = 0; i < 50; i++) wubu_bandit_update(&bf, 0, 0.01, 8);
    CHECK(fabs(bf.probs[0] - 1.0 / 3.0) < 1e-12 &&
          fabs(bf.probs[1] - 1.0 / 3.0) < 1e-12,
          "fixed-weight control arm stays uniform");
    wubu_bandit_destroy(&bf);

    WuBuBanditConfig rcfg = cfg;
    rcfg.frozen = false;
    rcfg.ramp_steps = 1000.0;
    rcfg.worst_boost = 0.0;
    WuBuBasinBandit br;
    CHECK(wubu_bandit_init(&br, &rcfg, 3) == 0, "ramped bandit init");
    CHECK(fabs(br.probs[0] - 1.0 / 3.0) < 1e-12,
          "ramp starts uniform at t=0");
    for (int i = 0; i < 10; i++) wubu_bandit_update(&br, 0, 0.01, 8);
    CHECK(br.probs[0] < 0.5, "ramp dampens early lock-in (%.4f)", br.probs[0]);
    wubu_bandit_destroy(&br);

    /* High-standard EXP3 convergence: >=80% sampling weight on best basin. */
    WuBuBanditConfig ccfg = cfg;
    ccfg.target_entropy_frac = 0.10;
    ccfg.temp_max = 5.0;
    ccfg.ucb_scale = 0.05;
    ccfg.worst_boost = 0.0;
    ccfg.epoch_penalty = 0.0;
    WuBuBasinBandit bc;
    CHECK(wubu_bandit_init(&bc, &ccfg, 3) == 0, "convergence bandit init");
    uint32_t conv_counts[3] = {0u, 0u, 0u};
    for (int i = 0; i < 10000; i++) {
        uint32_t arm = 0u;
        double tmp = 0.0;
        CHECK(wubu_bandit_select(&bc, &arm, &tmp) == 0, "convergence select");
        conv_counts[arm]++;
        double loss = (arm == 0u) ? 0.1 : 5.0;
        CHECK(wubu_bandit_update(&bc, arm, loss, 16) == 0, "convergence update");
    }
    double wsum = bc.weights[0] + bc.weights[1] + bc.weights[2];
    double wfrac = (wsum > 0.0) ? bc.weights[0] / wsum : 0.0;
    CHECK(bc.probs[0] >= 0.80,
          "EXP3 best-basin probability %.4f >= 0.80", bc.probs[0]);
    CHECK(wfrac >= 0.80,
          "EXP3 best-basin weight share %.4f >= 0.80", wfrac);
    CHECK(conv_counts[0] >= 8000u,
          "EXP3 best basin selected %.4f >= 0.80",
          (double)conv_counts[0] / 10000.0);
    wubu_bandit_destroy(&bc);

    wubu_bandit_destroy(&b);
    wubu_bandit_destroy(&b2);
    wubu_bandit_destroy(&b4);
}

/* ---------------- Test 4: streaming near-duplicate filter ---------------- */
static WuBuDedupConfig small_dedup_cfg(void)
{
    WuBuDedupConfig c;
    wubu_dedup_config_default(&c);
    c.seed = 0x9e3779b97f4a7c15ULL;
    c.shingle_bytes = 4u;
    c.minhash_rows = 16u;
    c.minhash_bands = 4u;
    c.jaccard_threshold = 0.8;
    c.bloom_bits_log2 = 14u;
    c.bloom_hashes = 3u;
    c.exact_window_log2 = 10u;
    c.lsh_buckets_log2 = 8u;
    c.lsh_bucket_cap = 4u;
    c.open_table_log2 = 10u;
    c.countmin_depth = 2u;
    c.countmin_width_log2 = 8u;
    c.chunk_bytes = 64u;
    c.max_dup_fraction = 1.0;
    c.countmin_max_count = 2u;
    return c;
}

static void test_dedup(void)
{
    printf("[Test 4] Streaming xxHash64 + Bloom/MinHash near-duplicate filter\n");
    WuBuDedupConfig cfg = small_dedup_cfg();
    WuBuDedupFilter f;
    CHECK(wubu_dedup_init(&f, &cfg) == 0, "dedup init");

    char doc[512];
    size_t dlen = make_doc(doc, sizeof(doc), 1, 256);
    CHECK(wubu_dedup_check(&f, (const uint8_t *)doc, dlen) == WUBU_DEDUP_ACCEPT,
          "first doc accepted");

    char variant[512];
    memcpy(variant, doc, dlen + 1u);
    for (size_t i = 0; i < dlen; i++) {
        if (variant[i] >= 'a' && variant[i] <= 'z') variant[i] -= ('a' - 'A');
        if (variant[i] == ' ') { variant[i] = ' '; }
    }
    /* Insert extra whitespace so normalization is exercised. */
    char variant2[1024];
    size_t v2 = 0;
    for (size_t i = 0; i < dlen && v2 + 4u < sizeof(variant2); i++) {
        if (variant[i] == ' ') {
            variant2[v2++] = ' ';
            variant2[v2++] = '\t';
        } else {
            variant2[v2++] = variant[i];
        }
    }
    variant2[v2] = '\0';
    CHECK(wubu_dedup_check(&f, (const uint8_t *)variant2, v2) ==
          WUBU_DEDUP_REJECT_EXACT,
          "case/whitespace variant rejected as exact duplicate");

    char near[512];
    memcpy(near, doc, dlen + 1u);
    near[dlen / 2u] = (near[dlen / 2u] == 'x') ? 'y' : 'x';
    near[dlen / 2u + 1u] = (near[dlen / 2u + 1u] == 'q') ? 'z' : 'q';
    uint32_t nd = wubu_dedup_check(&f, (const uint8_t *)near, dlen);
    CHECK(nd == WUBU_DEDUP_REJECT_MINHASH || nd == WUBU_DEDUP_REJECT_EXACT,
          "near-duplicate rejected (%s)", wubu_dedup_decision_name(nd));

    char other[512];
    size_t olen = make_doc(other, sizeof(other), 2, 256);
    CHECK(wubu_dedup_check(&f, (const uint8_t *)other, olen) == WUBU_DEDUP_ACCEPT,
          "unrelated doc accepted");
    CHECK(wubu_dedup_check(&f, (const uint8_t *)doc, dlen) ==
          WUBU_DEDUP_REJECT_EXACT, "exact duplicate rejected");
    CHECK(f.docs_seen >= 5u && f.docs_accepted >= 2u && f.docs_rejected >= 2u,
          "dedup accounting seen=%llu accepted=%llu rejected=%llu",
          (unsigned long long)f.docs_seen,
          (unsigned long long)f.docs_accepted,
          (unsigned long long)f.docs_rejected);
    CHECK(f.bytes_accepted > 0u && f.bytes_seen > f.bytes_accepted,
          "dedup byte accounting");

    /* Block-level Bloom/open-table/Count-Min behaviour. */
    WuBuDedupFilter fb;
    CHECK(wubu_dedup_init(&fb, &cfg) == 0, "block dedup init");
    char ca[4][65], cb[4][65];
    make_chunks(ca, 31);
    make_chunks(cb, 77);
    char doc_a[4 * 64 + 1];
    for (int i = 0; i < 4; i++) memcpy(doc_a + i * 64, ca[i], 64);
    doc_a[4 * 64] = '\0';
    CHECK(wubu_dedup_check(&fb, (const uint8_t *)doc_a, 4u * 64u) ==
          WUBU_DEDUP_ACCEPT, "block doc A accepted");

    char doc_b[4 * 64 + 1];
    memcpy(doc_b, ca[0], 64);
    memcpy(doc_b + 64, cb[1], 64);
    memcpy(doc_b + 128, cb[2], 64);
    memcpy(doc_b + 192, cb[3], 64);
    doc_b[4 * 64] = '\0';
    CHECK(wubu_dedup_check(&fb, (const uint8_t *)doc_b, 4u * 64u) ==
          WUBU_DEDUP_ACCEPT, "block doc B with 1/4 shared blocks accepted");

    char doc_c[4 * 64 + 1];
    memcpy(doc_c, ca[0], 64);
    memcpy(doc_c + 64, cb[1], 64);
    memcpy(doc_c + 128, cb[2], 64);
    memcpy(doc_c + 192, cb[3], 64);
    doc_c[4 * 64] = '\0';
    uint32_t cdec = wubu_dedup_check(&fb, (const uint8_t *)doc_c, 4u * 64u);
    CHECK(cdec == WUBU_DEDUP_REJECT_COUNTMIN || cdec == WUBU_DEDUP_REJECT_BLOOM ||
          cdec == WUBU_DEDUP_REJECT_FRACTION || cdec == WUBU_DEDUP_REJECT_EXACT,
          "repeated-block doc rejected (%s)", wubu_dedup_decision_name(cdec));

    char page[8 * 64 + 1];
    memcpy(page, doc_a, 4u * 64u);
    memcpy(page + 4u * 64u, doc_a, 4u * 64u);
    page[8u * 64u] = '\0';
    uint64_t skips_before = fb.page_skips;
    CHECK(wubu_dedup_check_page(&fb, (const uint8_t *)page, 8u * 64u, 0.5) ==
          WUBU_DEDUP_REJECT_PAGE, "duplicate-heavy page skipped");
    CHECK(fb.page_skips == skips_before + 1u, "page skip counted");

    const char *dpath = "/tmp/wubu_dedup_state.bin";
    remove(dpath);
    uint64_t fh = wubu_dedup_state_hash(&f);
    CHECK(wubu_dedup_save(&f, dpath) == 0, "dedup state save");
    WuBuDedupFilter f2;
    CHECK(wubu_dedup_init(&f2, &cfg) == 0, "dedup2 init");
    CHECK(wubu_dedup_load(&f2, dpath) == 0, "dedup state load");
    CHECK(wubu_dedup_state_hash(&f2) == fh, "dedup state hash preserved");
    CHECK(wubu_dedup_check(&f2, (const uint8_t *)doc, dlen) ==
          WUBU_DEDUP_REJECT_EXACT, "loaded filter still rejects duplicate");
    remove(dpath);

    WuBuDedupFilter fresh1, fresh2;
    CHECK(wubu_dedup_init(&fresh1, &cfg) == 0 &&
          wubu_dedup_init(&fresh2, &cfg) == 0, "fresh dedup init");
    CHECK(wubu_dedup_state_hash(&fresh1) == wubu_dedup_state_hash(&fresh2),
          "dedup deterministic initial state");

    wubu_dedup_destroy(&fresh1);
    wubu_dedup_destroy(&fresh2);
    wubu_dedup_destroy(&f2);
    wubu_dedup_destroy(&fb);
    wubu_dedup_destroy(&f);
}

static void test_minhash_lsh_recall_and_fpr(void)
{
    printf("[Test 4b] MinHash LSH recall >= 95%% and false-positive rate <= 2%%\n");
    WuBuDedupConfig cfg;
    wubu_dedup_config_default(&cfg);
    cfg.chunk_bytes = 2048u;         /* keep Bloom block prefilter out of the way */
    cfg.max_dup_fraction = 1.0;
    cfg.countmin_max_count = 64u;
    cfg.lsh_buckets_log2 = 12u;
    cfg.lsh_bucket_cap = 8u;

    WuBuDedupFilter f;
    CHECK(wubu_dedup_init(&f, &cfg) == 0, "LSH recall filter init");
    enum { N_BASE = 100, N_UNRELATED = 200 };
    const size_t doclen = 1024u;
    char *base = (char *)calloc(doclen + 2u, 1u);
    char *var = (char *)calloc(doclen + 2u, 1u);
    char *unrel = (char *)calloc(doclen + 2u, 1u);
    CHECK(base && var && unrel, "LSH recall buffers alloc");
    if (!base || !var || !unrel) {
        free(base); free(var); free(unrel);
        wubu_dedup_destroy(&f);
        return;
    }

    WuBuRng rng;
    uint32_t base_ok = 0u;
    uint32_t near_total = 0u;
    uint32_t near_rejected = 0u;
    uint32_t fp = 0u;
    for (int i = 0; i < N_BASE; i++) {
        wubu_rng_seed(&rng, 1000u + (uint64_t)i);
        for (size_t j = 0; j < doclen; j++) {
            base[j] = (char)('a' + wubu_rng_bounded(&rng, 26u));
            if ((j % 16u) == 15u) base[j] = ' ';
        }
        base[doclen] = '\0';
        if (wubu_dedup_check(&f, (const uint8_t *)base, doclen) == WUBU_DEDUP_ACCEPT) {
            base_ok++;
        }
        memcpy(var, base, doclen + 1u);
        for (int k = 0; k < 5; k++) {
            uint32_t pos = wubu_rng_bounded(&rng, (uint32_t)doclen);
            var[pos] = (char)('a' + wubu_rng_bounded(&rng, 26u));
        }
        near_total++;
        uint32_t d = wubu_dedup_check(&f, (const uint8_t *)var, doclen);
        if (d == WUBU_DEDUP_REJECT_MINHASH) near_rejected++;
    }
    for (int i = 0; i < N_UNRELATED; i++) {
        wubu_rng_seed(&rng, 50000u + (uint64_t)i);
        for (size_t j = 0; j < doclen; j++) {
            unrel[j] = (char)('a' + wubu_rng_bounded(&rng, 26u));
            if ((j % 16u) == 15u) unrel[j] = ' ';
        }
        unrel[doclen] = '\0';
        if (wubu_dedup_check(&f, (const uint8_t *)unrel, doclen) != WUBU_DEDUP_ACCEPT) {
            fp++;
        }
    }

    double recall = (double)near_rejected / (double)(near_total > 0u ? near_total : 1u);
    double fpr = (double)fp / (double)N_UNRELATED;
    printf("  LSH recall=%.4f (%u/%u) fpr=%.4f (%u/%d)\n",
           recall, near_rejected, near_total, fpr, fp, N_UNRELATED);
    CHECK(base_ok == N_BASE, "all %u base docs accepted (%u)", (unsigned)N_BASE, base_ok);
    CHECK(recall >= 0.95, "MinHash LSH recall %.4f >= 0.95", recall);
    CHECK(fpr <= 0.02, "MinHash LSH false-positive rate %.4f <= 0.02", fpr);
    CHECK(f.reject_minhash >= near_rejected && near_rejected > 0u,
          "MinHash rejection telemetry exercised (%llu)",
          (unsigned long long)f.reject_minhash);

    free(base);
    free(var);
    free(unrel);
    wubu_dedup_destroy(&f);
}

/* ---------------- Test 5: difficulty-aware curriculum ---------------- */
static void test_difficulty(void)
{
    printf("[Test 5] Difficulty-aware loss-gradient curriculum weighting\n");
    WuBuDifficultyConfig cfg;
    wubu_difficulty_config_default(&cfg);
    cfg.ema_alpha = 0.2;
    cfg.var_eps = 1e-6;
    cfg.easy_bias = 1.0;
    cfg.hard_bias = 2.0;
    cfg.anneal_bias_scale = 1.5;
    cfg.weight_floor = 0.05;
    cfg.weight_ceiling = 10.0;
    cfg.plateau_eps = 1e-6;
    cfg.plateau_patience = 4u;
    cfg.n_buckets = 4u;
    cfg.bucket_length_mix = 0.25;

    WuBuDifficultyCurriculum c;
    CHECK(wubu_difficulty_init(&c, &cfg) == 0, "difficulty init");
    wubu_difficulty_set_progress(&c, 0.0);
    double w, d;
    for (int i = 0; i < 20; i++) {
        double loss = (i % 2 == 0) ? 1.0 : 3.0;
        double grad = (i % 2 == 0) ? 1.0 : 2.0;
        double ent = (i % 2 == 0) ? 4.0 : 6.0;
        CHECK(wubu_difficulty_weigh(&c, loss, grad, ent, &w, &d) == 0,
              "warmup weigh %d", i);
    }
    double wl0 = 0.0, wh0 = 0.0, dl0 = 0.0, dh0 = 0.0;
    wubu_difficulty_weigh(&c, 0.4, 0.4, 2.0, &wl0, &dl0);
    wubu_difficulty_weigh(&c, 5.5, 5.5, 7.0, &wh0, &dh0);
    CHECK(dl0 < dh0, "difficulty discriminates loss/gradient (%.3f < %.3f)",
          dl0, dh0);
    CHECK(wl0 > wh0, "early curriculum favors easy docs (%.3f > %.3f)",
          wl0, wh0);

    wubu_difficulty_set_progress(&c, 1.0);
    double wl1 = 0.0, wh1 = 0.0, dl1 = 0.0, dh1 = 0.0;
    wubu_difficulty_weigh(&c, 0.4, 0.4, 2.0, &wl1, &dl1);
    wubu_difficulty_weigh(&c, 5.5, 5.5, 7.0, &wh1, &dh1);
    CHECK(wh1 > wl1, "late curriculum favors hard docs (%.3f > %.3f)",
          wh1, wl1);
    CHECK(c.last_weight == wh1 && c.last_difficulty == dh1,
          "last weight/difficulty recorded");

    WuBuDifficultyCurriculum c_normal, c_anneal;
    CHECK(wubu_difficulty_init(&c_normal, &cfg) == 0 &&
          wubu_difficulty_init(&c_anneal, &cfg) == 0,
          "anneal comparison init");
    wubu_difficulty_set_progress(&c_normal, 1.0);
    wubu_difficulty_set_progress(&c_anneal, 1.0);
    wubu_difficulty_set_anneal(&c_anneal, true);
    for (int i = 0; i < 20; i++) {
        double wn, wa, dn, da;
        double loss = (i % 2 == 0) ? 1.0 : 3.0;
        wubu_difficulty_weigh(&c_normal, loss, 1.0, 4.0, &wn, &dn);
        wubu_difficulty_weigh(&c_anneal, loss, 1.0, 4.0, &wa, &da);
    }
    double wn = 0.0, wa = 0.0, dn = 0.0, da = 0.0;
    wubu_difficulty_weigh(&c_normal, 5.0, 4.0, 7.0, &wn, &dn);
    wubu_difficulty_weigh(&c_anneal, 5.0, 4.0, 7.0, &wa, &da);
    CHECK(wa >= wn, "anneal mode strengthens hard-doc bias (%.3f >= %.3f)",
          wa, wn);

    WuBuDifficultyCurriculum c2;
    CHECK(wubu_difficulty_init(&c2, &cfg) == 0, "loss band init");
    for (int i = 0; i < 10; i++) {
        wubu_difficulty_weigh(&c2, 2.0, 1.0, 4.0, &w, &d);
    }
    CHECK(wubu_difficulty_accept_loss(&c2, 2.0), "normal loss accepted");
    CHECK(!wubu_difficulty_accept_loss(&c2, 500.0),
          "extreme high loss rejected");
    wubu_difficulty_set_progress(&c2, 1.0);
    CHECK(!wubu_difficulty_accept_loss(&c2, 0.0001),
          "trivial low loss rejected late in curriculum");
    CHECK(c2.accepted >= 1u && c2.rejected_high >= 1u &&
          c2.rejected_low >= 1u, "loss-band counters");

    WuBuDifficultyCurriculum c3;
    CHECK(wubu_difficulty_init(&c3, &cfg) == 0, "plateau init");
    for (int i = 0; i < 10; i++) {
        wubu_difficulty_weigh(&c3, 2.0, 1.0, 4.0, &w, &d);
    }
    CHECK(wubu_difficulty_is_plateau(&c3), "plateau detected");

    uint32_t b_low = wubu_difficulty_bucket(&c, 0.05, 0.05);
    uint32_t b_high = wubu_difficulty_bucket(&c, 0.95, 0.95);
    CHECK(b_low == 0u && b_high == 3u,
          "difficulty buckets span 0..3 (%u, %u)", b_low, b_high);
    wubu_difficulty_set_progress(&c, 0.0);
    CHECK(wubu_difficulty_bucket_weight(&c, 0u) >
          wubu_difficulty_bucket_weight(&c, 3u),
          "bucket weight peaks at active tier (early)");
    wubu_difficulty_set_progress(&c, 1.0);
    CHECK(wubu_difficulty_bucket_weight(&c, 3u) >
          wubu_difficulty_bucket_weight(&c, 0u),
          "bucket weight peaks at active tier (late)");
    uint32_t order[4] = {0, 0, 0, 0};
    wubu_difficulty_set_progress(&c, 0.0);
    wubu_difficulty_set_bucket_order(&c, order);
    CHECK(order[0] == 0u, "early bucket order starts easy");
    wubu_difficulty_set_progress(&c, 1.0);
    wubu_difficulty_set_bucket_order(&c, order);
    CHECK(order[0] == 3u, "late bucket order starts hard");
    bool perm = true;
    uint32_t seen[4] = {0};
    for (int i = 0; i < 4; i++) {
        if (order[i] >= 4u || seen[order[i]]++) perm = false;
    }
    CHECK(perm, "bucket order is a permutation");

    wubu_difficulty_destroy(&c);
    wubu_difficulty_destroy(&c_normal);
    wubu_difficulty_destroy(&c_anneal);
    wubu_difficulty_destroy(&c2);
    wubu_difficulty_destroy(&c3);
}

/* ---------------- Test 6: perplexity/entropy quarantine ---------------- */
static void test_quarantine(void)
{
    printf("[Test 6] Perplexity/entropy anomaly quarantine\n");
    WuBuQuarantineConfig cfg;
    wubu_quarantine_config_default(&cfg);
    cfg.z_threshold = 3.0;
    cfg.hysteresis = 0.5;
    cfg.min_perplexity = 1.2;
    cfg.max_perplexity = 1000.0;
    cfg.min_entropy_bits = 1.0;
    cfg.max_entropy_bits = 7.5;
    cfg.ema_alpha = 0.2;
    cfg.var_eps = 1e-6;
    cfg.warmup_samples = 4u;
    cfg.capacity_log2 = 4u;
    cfg.release_after = 3u;
    cfg.max_loss = 100.0;

    WuBuQuarantine q;
    CHECK(wubu_quarantine_init(&q, &cfg, 1) == 0, "quarantine init");
    for (int i = 0; i < 4; i++) {
        uint32_t r = wubu_quarantine_check(&q, 0, 1.0, 4.0, (uint64_t)i);
        CHECK(r == WUBU_QUARANTINE_HEALTHY, "healthy warmup %d", i);
    }
    uint32_t r = wubu_quarantine_check(&q, 0, 20.0, 4.0, 5);
    CHECK(r == WUBU_QUARANTINE_HIGH_PERPLEXITY, "high perplexity flagged");
    CHECK(wubu_quarantine_is_blocked(&q, 0), "basin blocked after anomaly");
    const WuBuQuarantineEntry *last = wubu_quarantine_last(&q);
    CHECK(last != NULL && last->reason == WUBU_QUARANTINE_HIGH_PERPLEXITY &&
          last->basin == 0u, "quarantine ring stores anomaly");
    CHECK(q.quarantined == 1u, "quarantine counter incremented");

    for (int i = 0; i < 2; i++) {
        wubu_quarantine_check(&q, 0, 1.0, 4.0, (uint64_t)(10 + i));
        CHECK(wubu_quarantine_is_blocked(&q, 0), "still blocked before release");
    }
    wubu_quarantine_check(&q, 0, 1.0, 4.0, 12);
    CHECK(!wubu_quarantine_is_blocked(&q, 0), "released after healthy streak");
    CHECK(q.released == 1u, "release counter incremented");

    r = wubu_quarantine_check(&q, 0, 1.0, 0.2, 13);
    CHECK(r == WUBU_QUARANTINE_LOW_ENTROPY && wubu_quarantine_is_blocked(&q, 0),
          "low entropy flagged");
    wubu_quarantine_release(&q, 0);
    CHECK(!wubu_quarantine_is_blocked(&q, 0), "manual release works");

    r = wubu_quarantine_check(&q, 0, 1.0, 7.9, 14);
    CHECK(r == WUBU_QUARANTINE_HIGH_ENTROPY, "high entropy flagged");
    wubu_quarantine_release(&q, 0);

    r = wubu_quarantine_check(&q, 0, NAN, 4.0, 15);
    CHECK(r == WUBU_QUARANTINE_NONFINITE, "non-finite loss flagged");
    wubu_quarantine_release(&q, 0);

    r = wubu_quarantine_check(&q, 0, 0.0, 4.0, 16);
    CHECK(r == WUBU_QUARANTINE_LOW_PERPLEXITY, "low perplexity flagged");
    wubu_quarantine_release(&q, 0);

    WuBuQuarantineConfig zcfg = cfg;
    zcfg.min_perplexity = 0.5;
    zcfg.max_perplexity = 1e9;
    zcfg.min_entropy_bits = 0.0;
    zcfg.max_entropy_bits = 8.0;
    zcfg.warmup_samples = 12u;
    WuBuQuarantine zq;
    CHECK(wubu_quarantine_init(&zq, &zcfg, 1) == 0, "zscore quarantine init");
    for (int i = 0; i < 12; i++) {
        wubu_quarantine_check(&zq, 0, 1.0, 4.0, (uint64_t)i);
    }
    r = wubu_quarantine_check(&zq, 0, 1.1, 4.0, 20);
    CHECK(r == WUBU_QUARANTINE_ZSCORE && wubu_quarantine_is_blocked(&zq, 0),
          "z-score anomaly flagged (%s)", wubu_quarantine_reason_name(r));
    CHECK(strcmp(wubu_quarantine_reason_name(WUBU_QUARANTINE_HIGH_PERPLEXITY),
                 "high_perplexity") == 0, "reason names stable");

    wubu_quarantine_destroy(&zq);
    wubu_quarantine_destroy(&q);
}

/* ---------------- Test 7: deterministic resumable stream cursor ---------------- */
static void test_cursor(void)
{
    printf("[Test 7] Deterministic resumable stream cursor serialization\n");
    WuBuStreamCursor c;
    wubu_cursor_init(&c);
    c.step = 12345u;
    c.basin = 2u;
    c.shard = 77u;
    c.page = 991u;
    c.row_offset = 424242u;
    c.byte_offset = 8589934592ULL;
    c.tokens_seen = 123456789ULL;
    c.rng_state = 0x0123456789abcdefULL;
    c.bandit_hash = 0xdeadbeefcafef00dULL;
    c.dedup_hash = 0x0f1e2d3c4b5a6978ULL;
    c.checksum = wubu_cursor_checksum(&c);

    char text[WUBU_CURSOR_TEXT_MAX];
    int n = wubu_cursor_serialize(&c, text, sizeof(text));
    CHECK(n > 0, "cursor serialize (%d bytes)", n);
    WuBuStreamCursor d;
    CHECK(wubu_cursor_deserialize(&d, text) == 0, "cursor deserialize");
    CHECK(d.step == c.step && d.basin == c.basin && d.shard == c.shard &&
          d.page == c.page && d.row_offset == c.row_offset &&
          d.byte_offset == c.byte_offset && d.tokens_seen == c.tokens_seen &&
          d.rng_state == c.rng_state && d.bandit_hash == c.bandit_hash &&
          d.dedup_hash == c.dedup_hash && d.checksum == c.checksum,
          "cursor fields round-trip exactly");

    char corrupt[WUBU_CURSOR_TEXT_MAX];
    memcpy(corrupt, text, (size_t)n + 1u);
    size_t clen = strlen(corrupt);
    size_t pos = strstr(corrupt, "checksum=") - corrupt + 9u;
    if (pos < clen) corrupt[pos] = (corrupt[pos] == '0') ? '1' : '0';
    CHECK(wubu_cursor_deserialize(&d, corrupt) != 0,
          "corrupt cursor checksum rejected");

    char trunc[WUBU_CURSOR_TEXT_MAX];
    memcpy(trunc, text, (size_t)n + 1u);
    trunc[clen / 2u] = '\0';
    CHECK(wubu_cursor_deserialize(&d, trunc) != 0,
          "truncated cursor rejected");

    const char *cpath = "/tmp/wubu_cursor_state.txt";
    const char *cpath_tmp = "/tmp/wubu_cursor_state.txt.tmp";
    remove(cpath);
    remove(cpath_tmp);
    CHECK(wubu_cursor_save(&c, cpath) == 0, "cursor save");
    CHECK(access(cpath_tmp, F_OK) != 0, "atomic save leaves no .tmp file");
    WuBuStreamCursor e;
    CHECK(wubu_cursor_load(&e, cpath) == 0, "cursor load");
    CHECK(e.step == c.step && e.tokens_seen == c.tokens_seen &&
          e.checksum == c.checksum, "cursor file round-trip");
    remove(cpath);
}

/* ---------------- Test 8: synthetic self-play buffer ---------------- */
static void test_selfplay(void)
{
    printf("[Test 8] Synthetic self-play verification buffer\n");
    WuBuSelfPlayConfig cfg;
    wubu_selfplay_config_default(&cfg);
    cfg.capacity = 4u;
    cfg.max_bytes = 512u;
    cfg.min_bytes = 32u;
    cfg.min_entropy_bits = 1.5;
    cfg.max_entropy_bits = 7.8;
    cfg.min_bigram_perplexity = 1.0;
    cfg.max_bigram_perplexity = 1e6;
    cfg.bigram_smoothing = 0.1;
    cfg.max_ngram_overlap = 0.98;
    cfg.shingle_bytes = 5u;
    cfg.min_quality = 0.0;
    cfg.self_play_share = 1.0;
    cfg.seed = 777u;
    cfg.seen_table_log2 = 10u;

    WuBuSelfPlayBuffer b;
    CHECK(wubu_selfplay_init(&b, &cfg) == 0, "selfplay init");
    char docs[4][512];
    size_t lens[4];
    for (uint32_t i = 0; i < 4; i++) {
        lens[i] = make_doc(docs[i], sizeof(docs[i]), 500u + i, 160);
        int rc = wubu_selfplay_add(&b, (const uint8_t *)docs[i], lens[i], 0.9);
        CHECK(rc == 0, "selfplay add doc %u (rc=%d)", i, rc);
    }
    CHECK(b.count == 4u && b.accepted == 4u, "selfplay buffer filled");

    int rc = wubu_selfplay_add(&b, (const uint8_t *)docs[0], lens[0], 0.9);
    CHECK(rc == -5, "exact duplicate rejected (rc=%d)", rc);
    const uint8_t tiny[] = "hi";
    rc = wubu_selfplay_add(&b, tiny, 2, 0.9);
    CHECK(rc == -2, "too-short rejected (rc=%d)", rc);
    char low[130];
    memset(low, 'z', sizeof(low) - 1u);
    low[sizeof(low) - 1u] = '\0';
    rc = wubu_selfplay_add(&b, (const uint8_t *)low, 129, 0.9);
    CHECK(rc == -3, "low-entropy rejected (rc=%d)", rc);
    char qdoc[512];
    size_t qlen = make_doc(qdoc, sizeof(qdoc), 987u, 160);
    rc = wubu_selfplay_add(&b, (const uint8_t *)qdoc, qlen, -1.0);
    CHECK(rc == -6, "low-quality rejected (rc=%d)", rc);
    CHECK(b.rejected_dup == 1u && b.rejected_short == 1u &&
          b.rejected_entropy == 1u && b.rejected_quality == 1u,
          "selfplay rejection counters");

    WuBuSelfPlayConfig pcfg = cfg;
    pcfg.max_bigram_perplexity = 1.0;
    WuBuSelfPlayBuffer pb;
    CHECK(wubu_selfplay_init(&pb, &pcfg) == 0, "perplexity buffer init");
    rc = wubu_selfplay_add(&pb, (const uint8_t *)docs[0], lens[0], 0.9);
    CHECK(rc == -4 && pb.rejected_perplexity == 1u,
          "perplexity gate rejects (rc=%d)", rc);
    wubu_selfplay_destroy(&pb);

    uint32_t sampled[4] = {0};
    bool without_replacement = true;
    for (int i = 0; i < 4; i++) {
        uint32_t idx = 99u;
        if (wubu_selfplay_sample(&b, &idx) != 0 || idx >= 4u) {
            without_replacement = false;
        } else {
            if (sampled[idx]++) without_replacement = false;
        }
    }
    CHECK(without_replacement, "sampling covers each slot once per epoch");
    uint32_t any = 99u;
    CHECK(wubu_selfplay_sample(&b, &any) == 0 && any < 4u,
          "new epoch refills order");

    WuBuSelfPlayBuffer b2;
    CHECK(wubu_selfplay_init(&b2, &cfg) == 0, "selfplay2 init");
    for (uint32_t i = 0; i < 4; i++) {
        wubu_selfplay_add(&b2, (const uint8_t *)docs[i], lens[i], 0.9);
    }
    WuBuSelfPlayBuffer b3;
    CHECK(wubu_selfplay_init(&b3, &cfg) == 0, "selfplay3 init");
    for (uint32_t i = 0; i < 4; i++) {
        wubu_selfplay_add(&b3, (const uint8_t *)docs[i], lens[i], 0.9);
    }
    bool deterministic = true;
    for (int i = 0; i < 4; i++) {
        uint32_t i2 = 0, i3 = 0;
        wubu_selfplay_sample(&b2, &i2);
        wubu_selfplay_sample(&b3, &i3);
        if (i2 != i3) deterministic = false;
    }
    CHECK(deterministic, "selfplay epoch order is deterministic by seed");

    uint32_t before = b.count;
    uint32_t removed = wubu_selfplay_compact(&b);
    CHECK(removed == 0u && b.count == before, "compact preserves unique items");
    uint32_t ilen = 0;
    const uint8_t *item = wubu_selfplay_item(&b, 0, &ilen);
    CHECK(item != NULL && ilen == lens[0], "selfplay item accessor");

    bool always = true;
    for (int i = 0; i < 50; i++) {
        if (!wubu_selfplay_should_use(&b)) always = false;
    }
    CHECK(always, "share=1 always chooses self-play");
    WuBuSelfPlayConfig zcfg = cfg;
    zcfg.self_play_share = 0.0;
    WuBuSelfPlayBuffer zb;
    CHECK(wubu_selfplay_init(&zb, &zcfg) == 0, "zero-share init");
    bool never = true;
    for (int i = 0; i < 50; i++) {
        if (wubu_selfplay_should_use(&zb)) never = false;
    }
    CHECK(never, "share=0 never chooses self-play");
    wubu_selfplay_destroy(&zb);

    wubu_selfplay_destroy(&b);
    wubu_selfplay_destroy(&b2);
    wubu_selfplay_destroy(&b3);
}

/* ---------------- Test 9: unified curriculum engine ---------------- */
static void test_engine(void)
{
    printf("[Test 9] Unified zero-download streaming curriculum engine\n");
    WuBuCurriculumConfig cfg;
    wubu_curriculum_config_default(&cfg);
    cfg.seed = 20261225ULL;
    cfg.n_basins = 3u;
    cfg.bandit.seed = cfg.seed;
    cfg.bandit.eta = 0.4;
    cfg.bandit.ucb_scale = 0.05;
    cfg.bandit.worst_boost = 0.0;
    cfg.dedup = small_dedup_cfg();
    cfg.dedup.seed = cfg.seed;
    cfg.quality.min_doc_bytes = 32u;
    cfg.quality.max_doc_bytes = 4096u;
    cfg.quality.min_unique_bytes = 6u;
    cfg.quality.min_unique_tokens = 6u;
    cfg.quality.min_bigram_train_bytes = 1000000u;
    cfg.quarantine.warmup_samples = 2u;
    cfg.quarantine.release_after = 2u;
    cfg.quarantine.max_perplexity = 1000.0;
    cfg.selfplay.seed = cfg.seed;
    cfg.selfplay.capacity = 4u;
    cfg.selfplay.min_bytes = 32u;
    cfg.selfplay.max_bytes = 512u;
    cfg.difficulty.plateau_patience = 4u;

    WuBuCurriculumEngine e;
    CHECK(wubu_curriculum_init(&e, &cfg) == 0, "engine init");

    bool sel_ok = true;
    for (int i = 0; i < 20; i++) {
        uint32_t basin = 99u;
        double temp = 0.0;
        if (wubu_curriculum_select_basin(&e, &basin, &temp) != 0 || basin >= 3u) {
            sel_ok = false;
        }
        if (temp < cfg.bandit.temp_min || temp > cfg.bandit.temp_max) {
            sel_ok = false;
        }
    }
    CHECK(sel_ok, "engine basin selection valid");

    char docs[12][512];
    size_t lens[12];
    WuBuCurriculumDecision dec;
    for (int i = 0; i < 8; i++) {
        lens[i] = make_doc(docs[i], sizeof(docs[i]), 900u + (uint64_t)i, 220);
        CHECK(wubu_curriculum_admit(&e, 0, (const uint8_t *)docs[i], lens[i],
                                    1.0, 0.5, &dec) == 0, "admit %d", i);
        CHECK(dec.accepted, "valid doc %d admitted (q=%s d=%s)", i,
              wubu_quality_reason_name(dec.quality_reason),
              wubu_dedup_decision_name(dec.dedup_decision));
        CHECK(dec.weight > 0.0 && dec.difficulty > 0.0,
              "decision weight/difficulty populated");
    }
    CHECK(e.docs_admitted == 8u && e.tokens_seen > 0u, "engine admission counters");

    CHECK(wubu_curriculum_admit(&e, 0, (const uint8_t *)docs[0], lens[0],
                                1.0, 0.5, &dec) == 0, "admit duplicate");
    CHECK(!dec.accepted && dec.dedup_decision == WUBU_DEDUP_REJECT_EXACT,
          "engine rejects exact duplicate");
    CHECK(wubu_curriculum_admit(&e, 0, (const uint8_t *)"short", 5,
                                1.0, 0.5, &dec) == 0, "admit short");
    CHECK(!dec.accepted && dec.quality_reason == WUBU_QUALITY_TOO_SHORT,
          "engine rejects short doc");

    uint32_t b0 = 0;
    CHECK(wubu_curriculum_select_basin(&e, &b0, NULL) == 0, "select for observe");
    CHECK(wubu_curriculum_observe(&e, 0, 0.5, 0.5, 64) == 0, "observe step");
    CHECK(e.step == 1u && e.cursor.step == 1u, "step incremented");

    lens[8] = make_doc(docs[8], sizeof(docs[8]), 908u, 220);
    CHECK(wubu_curriculum_admit(&e, 1, (const uint8_t *)docs[8], lens[8],
                                50.0, 1.0, &dec) == 0, "admit anomaly");
    CHECK(!dec.accepted && dec.quarantined_now &&
          dec.quarantine_reason == WUBU_QUARANTINE_HIGH_PERPLEXITY,
          "engine quarantines high perplexity");
    CHECK(wubu_quarantine_is_blocked(&e.quarantine, 1) &&
          e.bandit.blocked[1] != 0u, "engine blocks anomalous basin");
    CHECK(e.bandit.probs[1] == 0.0, "blocked basin has zero probability");

    lens[9] = make_doc(docs[9], sizeof(docs[9]), 909u, 220);
    lens[10] = make_doc(docs[10], sizeof(docs[10]), 910u, 220);
    CHECK(wubu_curriculum_admit(&e, 1, (const uint8_t *)docs[9], lens[9],
                                1.0, 0.5, &dec) == 0, "admit recovery 1");
    CHECK(!dec.accepted, "still blocked after first recovery doc");
    CHECK(wubu_curriculum_admit(&e, 1, (const uint8_t *)docs[10], lens[10],
                                1.0, 0.5, &dec) == 0, "admit recovery 2");
    CHECK(dec.accepted, "basin accepted after release streak");
    CHECK(!wubu_quarantine_is_blocked(&e.quarantine, 1) &&
          e.bandit.blocked[1] == 0u && e.bandit.probs[1] > 0.0,
          "released basin restored to scheduler");

    wubu_curriculum_set_progress(&e, 0.75);
    wubu_curriculum_set_anneal(&e, true);
    CHECK(fabs(e.difficulty.progress - 0.75) < 1e-12 &&
          e.difficulty.anneal_mode, "progress + anneal propagated");

    uint64_t state_before = wubu_curriculum_state_hash(&e);
    uint64_t step_before = e.step;
    uint64_t tokens_before = e.tokens_seen;
    uint64_t bandit_hash = wubu_bandit_state_hash(&e.bandit);
    uint64_t dedup_hash = wubu_dedup_state_hash(&e.dedup);

    const char *cur_path = "/tmp/wubu_engine_cursor.txt";
    const char *cur_bandit = "/tmp/wubu_engine_cursor.txt.bandit";
    const char *cur_dedup = "/tmp/wubu_engine_cursor.txt.dedup";
    const char *cur_meta = "/tmp/wubu_engine_cursor.txt.meta";
    remove(cur_path);
    remove(cur_bandit);
    remove(cur_dedup);
    remove(cur_meta);
    CHECK(wubu_curriculum_save_cursor(&e, cur_path) == 0, "engine cursor save");
    wubu_curriculum_destroy(&e);

    WuBuCurriculumEngine e2;
    CHECK(wubu_curriculum_init(&e2, &cfg) == 0, "engine2 init");
    int lrc = wubu_curriculum_load_cursor(&e2, cur_path);
    CHECK(lrc == 0, "engine cursor load with matching sidecars (rc=%d)", lrc);
    CHECK(e2.step == step_before && e2.tokens_seen == tokens_before,
          "engine cursor restored step/tokens");
    CHECK(wubu_bandit_state_hash(&e2.bandit) == bandit_hash &&
          wubu_dedup_state_hash(&e2.dedup) == dedup_hash,
          "engine cursor restored bandit + dedup state");
    CHECK(wubu_curriculum_state_hash(&e2) == state_before,
          "engine state hash preserved across save/load");
    remove(cur_path);
    remove(cur_bandit);
    remove(cur_dedup);
    remove(cur_meta);
    wubu_curriculum_destroy(&e2);

    WuBuCurriculumEngine d1, d2;
    CHECK(wubu_curriculum_init(&d1, &cfg) == 0 &&
          wubu_curriculum_init(&d2, &cfg) == 0, "determinism init");
    CHECK(wubu_curriculum_state_hash(&d1) == wubu_curriculum_state_hash(&d2),
          "engine initial state deterministic");
    wubu_curriculum_destroy(&d1);
    wubu_curriculum_destroy(&d2);
}

static void test_dedup_init_overflow_guard(void)
{
    WuBuDedupFilter f;
    WuBuDedupConfig dc;
    wubu_dedup_config_default(&dc);
    dc.lsh_buckets_log2 = 20u;
    dc.lsh_bucket_cap = 32768u;
    dc.minhash_rows = 268435456u;
    CHECK(wubu_dedup_init(&f, &dc) != 0,
          "dedup_init rejects lsh_buckets*lsh_cap*rows size_t overflow");
}

int main(void)
{
    test_xxhash_and_rng();
    test_text_quality();
    test_bandit();
    test_dedup();
    test_minhash_lsh_recall_and_fpr();
    test_difficulty();
    test_quarantine();
    test_cursor();
    test_selfplay();
    test_engine();
    test_dedup_init_overflow_guard();

    printf("\n=== WuBuWave7 Curriculum Test Summary: %d passed, %d failed ===\n",
           g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}

