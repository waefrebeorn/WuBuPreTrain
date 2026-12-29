/*
 * test_kvfs_pager.c -- Unit + integration tests for the hierarchical
 *                      hyperbolic WuBuKVFS pager.
 */
#include "wubu_kvfs_pager.h"
#include "wubu_hive_mesh.h"
#include "wubu_plato_absorb.h"
#include "wubu_model.h"

#include <dirent.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

#define WUBU_TEST_IGNORE_RESULT(expr) do { \
    ssize_t wubu_ign_result_ = (expr); \
    (void)wubu_ign_result_; \
} while (0)

/* ---------------- Test helpers ---------------- */

static int rm_rf(const char *path)
{
    struct stat st;
    if (lstat(path, &st) != 0) return 0;
    if (S_ISDIR(st.st_mode)) {
        DIR *d = opendir(path);
        if (!d) return -1;
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL) {
            if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
            char child[1024];
            snprintf(child, sizeof(child), "%s/%s", path, ent->d_name);
            (void)rm_rf(child);
        }
        (void)closedir(d);
        return rmdir(path);
    }
    return unlink(path);
}

static void make_test_dir(char *buf, size_t cap, const char *tag)
{
    snprintf(buf, cap, "/tmp/wubu_kvfs_pager_test_%ld_%s", (long)getpid(), tag);
    (void)rm_rf(buf);
    (void)mkdir(buf, 0755);
}

static void fill_vectors(float *k, float *v, uint32_t n, uint32_t d, uint32_t salt)
{
    for (uint32_t t = 0; t < n; t++) {
        for (uint32_t j = 0; j < d; j++) {
            double x = (double)(t * d + j) * 0.17 + (double)salt * 0.31;
            k[(size_t)t * d + j] = (float)(0.8 * sin(x));
            v[(size_t)t * d + j] = (float)(0.8 * cos(x * 1.3));
        }
    }
}

static long file_size(const char *path)
{
    struct stat st;
    if (stat(path, &st) != 0) return -1;
    return (long)st.st_size;
}

static void page_file_path(const char *dir, uint32_t layer, uint32_t page,
                           char *out, size_t cap)
{
    snprintf(out, cap, "%s/page_L%04u_P%08u.wkvp", dir, layer, page);
}

static void put_u32_le(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void journal_record(uint8_t rec[32], uint32_t state, uint32_t layer,
                           uint32_t page)
{
    memset(rec, 0, 32u);
    memcpy(rec, "WKVFJRN", 8u);
    put_u32_le(rec + 8u, 1u);
    put_u32_le(rec + 12u, state);
    put_u32_le(rec + 16u, layer);
    put_u32_le(rec + 20u, page);
    put_u32_le(rec + 24u, 0u);
    put_u32_le(rec + 28u, 0u);
    uint32_t crc = wubu_kvfs_pager_crc32c(rec, 32u);
    put_u32_le(rec + 24u, crc);
}

/* ---------------- Tests ---------------- */

static void test_crc_and_geometry(void)
{
    printf("[Test 1] CRC32C + Poincare geometry\n");
    const char *vec = "123456789";
    uint32_t crc = wubu_kvfs_pager_crc32c(vec, 9u);
    CHECK(crc == 0xE3069283u, "CRC32C castagnoli check value: %08X", crc);
    CHECK(wubu_kvfs_pager_crc32c("", 0u) == 0u, "CRC32C empty == 0");
    uint8_t buf[17];
    for (size_t i = 0; i < sizeof(buf); i++) buf[i] = (uint8_t)(i * 7u + 3u);
    uint32_t c1 = wubu_kvfs_pager_crc32c(buf, sizeof(buf));
    uint32_t c2 = wubu_kvfs_pager_crc32c(buf, sizeof(buf));
    buf[3] ^= 0x40u;
    uint32_t c3 = wubu_kvfs_pager_crc32c(buf, sizeof(buf));
    CHECK(c1 == c2 && c1 != c3, "CRC32C deterministic + sensitive to bit flip");

    float a[4] = { 0.10f, 0.20f, -0.10f, 0.05f };
    float b[4] = { 0.15f, 0.18f, -0.12f, 0.04f };
    double d0 = wubu_kvfs_pager_poincare_dist(a, a, 4u, 0.1);
    double dab = wubu_kvfs_pager_poincare_dist(a, b, 4u, 0.1);
    double dba = wubu_kvfs_pager_poincare_dist(b, a, 4u, 0.1);
    CHECK(d0 < 1e-9 && isfinite(dab) && dab > 0.0, "Poincare self=0 and positive distance");
    CHECK(fabs(dab - dba) < 1e-9, "Poincare distance symmetric (%.6f vs %.6f)", dab, dba);
    float b2[4] = { 0.30f, 0.36f, -0.20f, 0.08f };
    double dab2 = wubu_kvfs_pager_poincare_dist(a, b2, 4u, 0.1);
    CHECK(dab2 > dab && isfinite(dab2), "Poincare distance grows toward boundary");
}

static void test_config_and_lifecycle(void)
{
    printf("[Test 2] Config validation + open/close lifecycle\n");
    WuBuKVFSPagerConfig cfg;
    wubu_kvfs_pager_default_config(&cfg, 2u, 32u);
    CHECK(cfg.n_layers == 2u && cfg.d_model == 32u, "default layer/dim");
    CHECK(cfg.max_ctx == WUBU_KVFS_PAGER_MAX_CTX, "default max_ctx limit");
    CHECK(cfg.max_gen == WUBU_KVFS_PAGER_MAX_GEN, "default max_gen limit");
    CHECK(cfg.page_tokens > 0u && cfg.ram_page_budget > 0u, "default capacities");
    CHECK(cfg.top_k > 0u && cfg.search_beam > 0u && cfg.index_fanout >= 2u,
          "default index policy");
    CHECK(cfg.curvature > 0.0 && cfg.max_norm2_ratio > 0.0 && cfg.max_norm2_ratio < 1.0,
          "default ball geometry");

    char dir[512];
    make_test_dir(dir, sizeof(dir), "lifecycle");
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dir);
    cfg.n_layers = 1u;
    cfg.d_model = 8u;
    cfg.page_tokens = 4u;
    cfg.max_ctx = 32u;
    cfg.max_gen = 32u;
    cfg.ram_page_budget = 4u;
    cfg.output_ring_slots = 8u;

    WuBuKVFSPager p;
    WuBuKVFSPagerConfig bad;
    bad = cfg; bad.d_model = 0u;
    CHECK(wubu_kvfs_pager_open(&p, &bad) != 0, "reject d_model=0");
    bad = cfg; bad.max_ctx = WUBU_KVFS_PAGER_MAX_CTX + 1u;
    CHECK(wubu_kvfs_pager_open(&p, &bad) != 0, "reject max_ctx overflow");
    bad = cfg; bad.max_gen = WUBU_KVFS_PAGER_MAX_GEN + 1u;
    CHECK(wubu_kvfs_pager_open(&p, &bad) != 0, "reject max_gen overflow");
    bad = cfg; bad.quant_mode = 99u;
    CHECK(wubu_kvfs_pager_open(&p, &bad) != 0, "reject invalid quant mode");
    bad = cfg; bad.curvature = 0.0;
    CHECK(wubu_kvfs_pager_open(&p, &bad) != 0, "reject non-positive curvature");
    bad = cfg; bad.max_norm2_ratio = 1.0;
    CHECK(wubu_kvfs_pager_open(&p, &bad) != 0, "reject boundary max_norm2_ratio");

    CHECK(wubu_kvfs_pager_open(&p, &cfg) == 0, "open valid pager");
    WuBuKVFSPagerStats st;
    wubu_kvfs_pager_stats(&p, &st);
    CHECK(st.resident_pages == 0u && st.pages_written == 0u, "fresh stats zero");
    CHECK(wubu_kvfs_pager_flush(&p) == 0, "flush empty pager");
    CHECK(wubu_kvfs_pager_compact(&p) == 0, "compact empty pager");
    wubu_kvfs_pager_close(&p);
    wubu_kvfs_pager_close(&p); /* idempotent */
    (void)rm_rf(dir);
}

static void test_quant_roundtrip_and_persistence(void)
{
    printf("[Test 3] Append/read round-trip + persistence (INT4/INT8/FP16)\n");
    const uint32_t modes[3] = {
        WUBU_KVFS_PAGER_QUANT_INT4,
        WUBU_KVFS_PAGER_QUANT_INT8,
        WUBU_KVFS_PAGER_QUANT_FP16
    };
    const char *tags[3] = { "int4", "int8", "fp16" };
    const uint32_t d = 16u;
    const uint32_t page_tokens = 8u;
    const uint32_t total_tokens = 24u;
    const uint32_t initial_tokens = 20u;

    for (int mi = 0; mi < 3; mi++) {
        uint32_t mode = modes[mi];
        char dir[512];
        make_test_dir(dir, sizeof(dir), tags[mi]);

        WuBuKVFSPagerConfig cfg;
        wubu_kvfs_pager_default_config(&cfg, 1u, d);
        snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dir);
        cfg.page_tokens = page_tokens;
        cfg.max_ctx = 64u;
        cfg.max_gen = 64u;
        cfg.ram_page_budget = 16u;
        cfg.prefetch_depth = 0u;
        cfg.quant_mode = mode;
        cfg.use_mmap = (mode == WUBU_KVFS_PAGER_QUANT_INT8) ? false : true;
        cfg.use_hugepage_hint = false;
        cfg.journal_enabled = true;
        cfg.sync_on_write = false;
        cfg.recover_on_open = true;
        cfg.curvature_scale_min = 0.25;
        cfg.curvature_scale_max = 4.0;
        cfg.top_k = 4u;

        WuBuKVFSPager p;
        CHECK(wubu_kvfs_pager_open(&p, &cfg) == 0, "%s open", tags[mi]);

        float *kall = (float *)calloc((size_t)total_tokens * d, sizeof(float));
        float *vall = (float *)calloc((size_t)total_tokens * d, sizeof(float));
        float *rk = (float *)calloc((size_t)page_tokens * d, sizeof(float));
        float *rv = (float *)calloc((size_t)page_tokens * d, sizeof(float));
        fill_vectors(kall, vall, total_tokens, d, (uint32_t)mi + 7u);

        uint64_t pos = 999u;
        CHECK(wubu_kvfs_pager_append_tokens(&p, 0u, kall, vall, initial_tokens, &pos) == 0,
              "%s append_tokens", tags[mi]);
        CHECK(pos == 0u, "%s out_pos == 0", tags[mi]);
        CHECK(wubu_kvfs_pager_flush(&p) == 0, "%s flush", tags[mi]);

        WuBuKVFSPagerStats st;
        wubu_kvfs_pager_stats(&p, &st);
        CHECK(st.tokens_appended == initial_tokens, "%s tokens_appended=%llu",
              tags[mi], (unsigned long long)st.tokens_appended);
        CHECK(st.pages_written == 3u, "%s pages_written=%llu", tags[mi],
              (unsigned long long)st.pages_written);
        CHECK(st.resident_pages == 3u, "%s resident_pages=%u", tags[mi],
              st.resident_pages);
        CHECK(st.resident_bytes == (size_t)3u * 2u * page_tokens * d * sizeof(float),
              "%s resident_bytes=%zu", tags[mi], st.resident_bytes);
        CHECK(st.crc_errors == 0u, "%s no crc errors", tags[mi]);

        for (uint32_t page = 0; page < 3u; page++) {
            WuBuKVFSPagerPageInfo info;
            CHECK(wubu_kvfs_pager_page_info(&p, 0u, page, &info) == 0,
                  "%s page_info %u", tags[mi], page);
            CHECK(info.quant_mode == mode, "%s quant mode persisted", tags[mi]);
            uint32_t expect_tokens = (page < 2u) ? page_tokens : (initial_tokens - 2u * page_tokens);
            CHECK(info.token_count == expect_tokens, "%s page token count %u", tags[mi],
                  info.token_count);
            CHECK(fabs((double)info.curvature - cfg.curvature) < 1e-5,
                  "%s curvature persisted", tags[mi]);
            CHECK((double)info.curvature_scale >= cfg.curvature_scale_min - 1e-5 &&
                  (double)info.curvature_scale <= cfg.curvature_scale_max + 1e-5,
                  "%s curvature scale clamped: %g", tags[mi],
                  (double)info.curvature_scale);
            CHECK((double)info.landmark_norm2 <= cfg.max_norm2_ratio + 1e-4,
                  "%s landmark interior norm2: %g", tags[mi],
                  (double)info.landmark_norm2);

            uint32_t count = 0u;
            CHECK(wubu_kvfs_pager_read_page(&p, 0u, page, rk, rv, &count) == 0,
                  "%s read page %u", tags[mi], page);
            CHECK(count == expect_tokens, "%s read count", tags[mi]);

            double step = fabs((double)info.kscale * (double)info.curvature_scale);
            double tol = (mode == WUBU_KVFS_PAGER_QUANT_FP16) ? 1e-2 : (0.5 * step + 2e-3);
            if (mode == WUBU_KVFS_PAGER_QUANT_INT8) tol = 0.5 * step + 1e-5;
            double max_err_k = 0.0, max_err_v = 0.0;
            double err2 = 0.0, sig2 = 0.0;
            for (uint32_t t = 0; t < count; t++) {
                for (uint32_t j = 0; j < d; j++) {
                    size_t src = (size_t)(page * page_tokens + t) * d + j;
                    size_t dst = (size_t)t * d + j;
                    double ek = fabs((double)rk[dst] - (double)kall[src]);
                    double ev = fabs((double)rv[dst] - (double)vall[src]);
                    if (ek > max_err_k) max_err_k = ek;
                    if (ev > max_err_v) max_err_v = ev;
                    if (mode == WUBU_KVFS_PAGER_QUANT_INT8) {
                        err2 += ek * ek + ev * ev;
                        sig2 += (double)kall[src] * (double)kall[src] +
                                (double)vall[src] * (double)vall[src];
                    }
                }
            }
            CHECK(max_err_k <= tol && max_err_v <= tol,
                  "%s page %u quant err k=%g v=%g tol=%g", tags[mi], page,
                  max_err_k, max_err_v, tol);
            if (mode == WUBU_KVFS_PAGER_QUANT_INT8) {
                double rel_rms = sqrt(err2 / (sig2 > 0.0 ? sig2 : 1.0));
                CHECK(rel_rms < 0.003,
                      "%s page %u INT8 dequant rel RMS=%.6f", tags[mi], page, rel_rms);
            }
        }

        WuBuKVFSPagerPageInfo oob;
        CHECK(wubu_kvfs_pager_page_info(&p, 0u, 3u, &oob) != 0,
              "%s out-of-range page_info fails", tags[mi]);
        uint32_t dummy = 0u;
        CHECK(wubu_kvfs_pager_read_page(&p, 0u, 3u, rk, rv, &dummy) != 0,
              "%s out-of-range read fails", tags[mi]);
        wubu_kvfs_pager_close(&p);

        /* Reopen: scan must rebuild metadata and total token count. */
        CHECK(wubu_kvfs_pager_open(&p, &cfg) == 0, "%s reopen", tags[mi]);
        WuBuKVFSPagerPageInfo info_re;
        CHECK(wubu_kvfs_pager_page_info(&p, 0u, 0u, &info_re) == 0 &&
              info_re.token_count == page_tokens, "%s scanned page 0", tags[mi]);
        CHECK(wubu_kvfs_pager_read_page(&p, 0u, 0u, rk, rv, &dummy) == 0,
              "%s post-open disk read", tags[mi]);
        wubu_kvfs_pager_stats(&p, &st);
        CHECK(st.cache_misses == 1u, "%s reopen cold read is cache miss", tags[mi]);

        /* Append more tokens onto the partial last page after scan. */
        uint64_t pos2 = 999u;
        uint32_t extra = 4u;
        CHECK(wubu_kvfs_pager_append_tokens(&p, 0u, kall + (size_t)20u * d,
                                            vall + (size_t)20u * d, extra, &pos2) == 0,
              "%s append after reopen", tags[mi]);
        CHECK(pos2 == 20u, "%s resumed position == 20 (%llu)", tags[mi],
              (unsigned long long)pos2);
        CHECK(wubu_kvfs_pager_flush(&p) == 0, "%s flush after reopen", tags[mi]);
        WuBuKVFSPagerPageInfo info2;
        CHECK(wubu_kvfs_pager_page_info(&p, 0u, 2u, &info2) == 0 &&
              info2.token_count == 8u, "%s partial page extended to 8", tags[mi]);
        wubu_kvfs_pager_close(&p);

        free(kall);
        free(vall);
        free(rk);
        free(rv);
        (void)rm_rf(dir);
    }
}

static void test_hierarchical_index_and_retrieve(void)
{
    printf("[Test 4] Hierarchical Poincare index + beam retrieval\n");
    char dir[512];
    make_test_dir(dir, sizeof(dir), "index");

    WuBuKVFSPagerConfig cfg;
    wubu_kvfs_pager_default_config(&cfg, 1u, 8u);
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dir);
    cfg.page_tokens = 4u;
    cfg.max_ctx = 64u;
    cfg.max_gen = 64u;
    cfg.ram_page_budget = 32u;
    cfg.prefetch_depth = 0u;
    cfg.quant_mode = WUBU_KVFS_PAGER_QUANT_FP16;
    cfg.index_fanout = 2u;
    cfg.search_beam = 2u;
    cfg.top_k = 3u;
    cfg.retrieval_recency_weight = 0.0;
    cfg.journal_enabled = false;
    cfg.sync_on_write = false;

    WuBuKVFSPager p;
    CHECK(wubu_kvfs_pager_open(&p, &cfg) == 0, "index pager open");

    const uint32_t d = 8u;
    const uint32_t n_pages = 8u;
    float kvec[4 * 8], vvec[4 * 8];
    for (uint32_t page = 0; page < n_pages; page++) {
        for (uint32_t t = 0; t < 4u; t++) {
            for (uint32_t j = 0; j < d; j++) {
                kvec[t * d + j] = (j == page) ? 0.60f : -0.05f;
                vvec[t * d + j] = (float)page;
            }
        }
        uint64_t pos = 0u;
        CHECK(wubu_kvfs_pager_append_tokens(&p, 0u, kvec, vvec, 4u, &pos) == 0,
              "append page %u", page);
        CHECK(pos == (uint64_t)page * 4u, "page position %u", page);
    }
    CHECK(wubu_kvfs_pager_index_build(&p, 0u) == 0, "index_build");
    CHECK(wubu_kvfs_pager_index_bytes(&p, 0u) > 0u, "index_bytes > 0");

    float query[8];
    for (uint32_t j = 0; j < d; j++) query[j] = (j == 2u) ? 0.60f : -0.05f;

    uint32_t pages[8];
    float dists[8];
    WuBuKVFSPagerRetrieveResult meta;
    int rc = wubu_kvfs_pager_retrieve(&p, 0u, query, 3u, pages, dists, &meta);
    CHECK(rc == 0, "retrieve rc");
    CHECK(meta.returned == 3u, "retrieve returned 3 (%u)", meta.returned);
    CHECK(meta.used_hierarchical_index, "used hierarchical index");
    CHECK(meta.index_levels == 4u, "index levels=%u", meta.index_levels);
    CHECK(meta.nodes_visited > 0u, "nodes_visited=%llu",
          (unsigned long long)meta.nodes_visited);
    CHECK(meta.leaf_evals > 0u, "leaf_evals=%llu",
          (unsigned long long)meta.leaf_evals);
    CHECK(meta.search_pages == meta.leaf_evals, "search_pages == leaf_evals");
    CHECK(meta.returned > 0u && pages[0] == 2u, "top1 page == 2 (got %u)",
          meta.returned > 0u ? pages[0] : 9999u);
    CHECK(meta.returned > 1u && dists[0] <= dists[1] + 1e-6, "distances sorted");
    CHECK(meta.leaf_evals < n_pages, "hierarchical pruning leaf_evals=%llu < %u",
          (unsigned long long)meta.leaf_evals, n_pages);

    WuBuKVFSPagerStats st;
    wubu_kvfs_pager_stats(&p, &st);
    CHECK(st.index_queries == 1u, "index_queries stat");
    CHECK(st.index_nodes_visited == meta.nodes_visited, "index_nodes_visited stat");
    CHECK(st.index_leaf_evals == meta.leaf_evals, "index_leaf_evals stat");
    CHECK(st.index_nodes > 0u, "index_nodes stat populated");

    /* top_k larger than the corpus returns all pages. */
    CHECK(wubu_kvfs_pager_retrieve(&p, 0u, query, 32u, pages, dists, &meta) == 0,
          "retrieve oversized top_k");
    CHECK(meta.returned == n_pages, "oversized top_k clamps to n_pages");

    /* Invalid query returns an error. */
    CHECK(wubu_kvfs_pager_retrieve(&p, 0u, NULL, 2u, pages, dists, &meta) != 0,
          "NULL query rejected");

    wubu_kvfs_pager_close(&p);

    /* Single page: hierarchical descent is unnecessary and falls back to linear. */
    make_test_dir(dir, sizeof(dir), "index_one");
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dir);
    cfg.max_ctx = 4u;
    CHECK(wubu_kvfs_pager_open(&p, &cfg) == 0, "single-page open");
    uint64_t pos = 0u;
    CHECK(wubu_kvfs_pager_append_tokens(&p, 0u, kvec, vvec, 4u, &pos) == 0,
          "single-page append");
    rc = wubu_kvfs_pager_retrieve(&p, 0u, query, 1u, pages, dists, &meta);
    CHECK(rc == 0 && meta.returned == 1u && pages[0] == 0u &&
          !meta.used_hierarchical_index && meta.leaf_evals == 1u,
          "single-page linear fallback");
    wubu_kvfs_pager_close(&p);
    (void)rm_rf(dir);
}

static void test_eviction_and_prefetch(void)
{
    printf("[Test 5] Eviction policies + prefetch ring\n");
    char dir[512];
    make_test_dir(dir, sizeof(dir), "evict");

    WuBuKVFSPagerConfig cfg;
    wubu_kvfs_pager_default_config(&cfg, 1u, 8u);
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dir);
    cfg.page_tokens = 4u;
    cfg.max_ctx = 256u;
    cfg.max_gen = 64u;
    cfg.ram_page_budget = 2u;
    cfg.prefetch_depth = 0u;
    cfg.quant_mode = WUBU_KVFS_PAGER_QUANT_INT8;
    cfg.journal_enabled = false;
    cfg.sync_on_write = false;

    WuBuKVFSPager p;
    CHECK(wubu_kvfs_pager_open(&p, &cfg) == 0, "evict pager open");

    float kvec[4 * 8], vvec[4 * 8];
    for (uint32_t page = 0; page < 6u; page++) {
        for (uint32_t t = 0; t < 4u; t++) {
            for (uint32_t j = 0; j < 8u; j++) {
                kvec[t * 8u + j] = (float)(0.05 + 0.01 * (double)page + 0.001 * (double)j);
                vvec[t * 8u + j] = (float)page;
            }
        }
        uint64_t pos = 0u;
        CHECK(wubu_kvfs_pager_append_tokens(&p, 0u, kvec, vvec, 4u, &pos) == 0,
              "evict append page %u", page);
    }

    WuBuKVFSPagerStats st;
    wubu_kvfs_pager_stats(&p, &st);
    CHECK(st.evictions >= 4u, "evictions >= 4 (%llu)", (unsigned long long)st.evictions);
    CHECK(st.resident_pages <= 2u, "resident pages bounded (%u)", st.resident_pages);
    CHECK(st.resident_bytes == (size_t)st.resident_pages * 2u * 4u * 8u * sizeof(float),
          "resident bytes tracked");
    CHECK(st.forgotten_mass > 0.0, "forgotten_mass accumulated (%g)", st.forgotten_mass);

    /* Force expired, weak, and weighted-score eviction paths. */
    uint64_t ev0 = st.evictions_expired;
    p.cfg.span_ticks = 1u;
    p.tick += 1000000u;
    float rk[4 * 8], rv[4 * 8];
    uint32_t count = 0u;
    CHECK(wubu_kvfs_pager_read_page(&p, 0u, 0u, rk, rv, &count) == 0,
          "read after tick advance");
    wubu_kvfs_pager_stats(&p, &st);
    CHECK(st.evictions_expired > ev0, "expired eviction path triggered");

    uint64_t ev1 = st.evictions_weak;
    p.cfg.span_ticks = 0u;
    p.cfg.norm_threshold = 0.99;
    CHECK(wubu_kvfs_pager_read_page(&p, 0u, 1u, rk, rv, &count) == 0,
          "read for weak eviction");
    wubu_kvfs_pager_stats(&p, &st);
    CHECK(st.evictions_weak > ev1, "weak landmark eviction path triggered");

    uint64_t ev2 = st.evictions_score;
    p.cfg.norm_threshold = 0.0;
    CHECK(wubu_kvfs_pager_read_page(&p, 0u, 2u, rk, rv, &count) == 0,
          "read for weighted eviction");
    wubu_kvfs_pager_stats(&p, &st);
    CHECK(st.evictions_score > ev2, "weighted score eviction path triggered");

    /* Prefetch ring loads pages ahead and marks subsequent reads as hits. */
    uint64_t pissued = st.prefetch_issued;
    uint64_t phits = st.prefetch_hits;
    CHECK(wubu_kvfs_pager_prefetch(&p, 0u, 3u, 2u) == 0, "prefetch pages 3..4");
    wubu_kvfs_pager_stats(&p, &st);
    CHECK(st.prefetch_issued >= pissued + 2u, "prefetch_issued incremented");
    CHECK(wubu_kvfs_pager_cache_contains(&p, 0u, 3u) ||
          wubu_kvfs_pager_cache_contains(&p, 0u, 4u),
          "prefetched page resident");
    CHECK(wubu_kvfs_pager_page_resident(&p, 0u, 4u), "page 4 resident after prefetch");
    CHECK(wubu_kvfs_pager_read_page(&p, 0u, 4u, rk, rv, &count) == 0,
          "read prefetched page 4");
    wubu_kvfs_pager_stats(&p, &st);
    CHECK(st.prefetch_hits > phits, "prefetch_hits incremented");

    wubu_kvfs_pager_close(&p);
    (void)rm_rf(dir);
}

static void test_output_ring(void)
{
    printf("[Test 6] Bounded generated-output ring\n");
    char dir[512];
    make_test_dir(dir, sizeof(dir), "ring");

    WuBuKVFSPagerConfig cfg;
    wubu_kvfs_pager_default_config(&cfg, 1u, 4u);
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dir);
    cfg.page_tokens = 4u;
    cfg.max_ctx = 16u;
    cfg.max_gen = 16u;
    cfg.output_ring_slots = 4u;
    cfg.journal_enabled = false;
    cfg.sync_on_write = false;

    WuBuKVFSPager p;
    CHECK(wubu_kvfs_pager_open(&p, &cfg) == 0, "ring pager open");
    for (uint32_t i = 0; i < 10u; i++) {
        CHECK(wubu_kvfs_pager_output_push(&p, 100u + i) == 0, "output push %u", i);
    }
    CHECK(wubu_kvfs_pager_output_ring_count(&p) == 4u,
          "ring count == capacity (%u)", wubu_kvfs_pager_output_ring_count(&p));
    CHECK(wubu_kvfs_pager_output_generated(&p) == 10u,
          "generated == 10 (%llu)",
          (unsigned long long)wubu_kvfs_pager_output_generated(&p));
    CHECK(p.output_ring_head == 2u, "ring head advanced to 2 (%u)", p.output_ring_head);
    uint32_t expect[4] = { 106u, 107u, 108u, 109u };
    bool ring_ok = true;
    for (uint32_t i = 0; i < 4u; i++) {
        uint32_t got = p.output_ring[(p.output_ring_head + i) % 4u];
        if (got != expect[i]) ring_ok = false;
    }
    CHECK(ring_ok, "ring contains most recent 4 tokens in order");
    wubu_kvfs_pager_close(&p);
    (void)rm_rf(dir);
}

static void test_journal_and_recovery(void)
{
    printf("[Test 7] Atomic journal recovery\n");
    char dir[512];
    make_test_dir(dir, sizeof(dir), "journal");

    WuBuKVFSPagerConfig cfg;
    wubu_kvfs_pager_default_config(&cfg, 1u, 8u);
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dir);
    cfg.page_tokens = 4u;
    cfg.max_ctx = 64u;
    cfg.max_gen = 16u;
    cfg.ram_page_budget = 8u;
    cfg.prefetch_depth = 0u;
    cfg.quant_mode = WUBU_KVFS_PAGER_QUANT_INT8;
    cfg.journal_enabled = true;
    cfg.sync_on_write = false;
    cfg.recover_on_open = true;

    WuBuKVFSPager p;
    CHECK(wubu_kvfs_pager_open(&p, &cfg) == 0, "journal open");
    float k[4 * 8], v[4 * 8];
    fill_vectors(k, v, 4u, 8u, 3u);
    uint64_t pos = 0u;
    CHECK(wubu_kvfs_pager_append_tokens(&p, 0u, k, v, 4u, &pos) == 0, "journal append");
    CHECK(wubu_kvfs_pager_flush(&p) == 0, "journal flush");
    wubu_kvfs_pager_close(&p);

    /* Simulate a crash: uncommitted page file, temp file, and pending record. */
    char p2[1024], tmp3[1024], jpath[1024];
    page_file_path(dir, 0u, 2u, p2, sizeof(p2));
    snprintf(tmp3, sizeof(tmp3), "%s/page_L0000_P00000003.wkvp.tmp", dir);
    snprintf(jpath, sizeof(jpath), "%s/journal.log", dir);
    int fd = open(p2, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd >= 0) {
        const char junk[] = "uncommitted-page";
        WUBU_TEST_IGNORE_RESULT(write(fd, junk, sizeof(junk) - 1u));
        (void)close(fd);
    }
    fd = open(tmp3, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd >= 0) {
        const char junk[] = "temp";
        WUBU_TEST_IGNORE_RESULT(write(fd, junk, sizeof(junk) - 1u));
        (void)close(fd);
    }
    uint8_t rec[32];
    journal_record(rec, 0u, 0u, 2u);
    fd = open(jpath, O_WRONLY | O_APPEND);
    if (fd >= 0) {
        WUBU_TEST_IGNORE_RESULT(write(fd, rec, sizeof(rec)));
        (void)close(fd);
    }

    WuBuKVFSPagerRecoveryReport rr;
    CHECK(wubu_kvfs_pager_recover(&cfg, &rr) == 0, "recover rc");
    CHECK(rr.records_scanned >= 3u, "records scanned=%llu",
          (unsigned long long)rr.records_scanned);
    CHECK(rr.committed >= 1u, "committed records=%llu",
          (unsigned long long)rr.committed);
    CHECK(rr.recovered_uncommitted == 1u, "recovered_uncommitted=%llu",
          (unsigned long long)rr.recovered_uncommitted);
    CHECK(rr.rolled_back == 1u, "rolled_back=%llu",
          (unsigned long long)rr.rolled_back);
    CHECK(rr.temp_removed == 1u, "temp_removed=%llu",
          (unsigned long long)rr.temp_removed);
    CHECK(file_size(p2) < 0, "uncommitted page rolled back");
    CHECK(file_size(tmp3) < 0, "temp file removed");
    CHECK(file_size(jpath) == 0, "journal truncated after recovery");

    /* Committed page 0 must survive recovery. */
    char p0[1024];
    page_file_path(dir, 0u, 0u, p0, sizeof(p0));
    CHECK(file_size(p0) > 0, "committed page 0 survives recovery");

    /* Committed records are preserved and not rolled back. */
    CHECK(wubu_kvfs_pager_open(&p, &cfg) == 0, "reopen after recovery");
    CHECK(wubu_kvfs_pager_append_tokens(&p, 0u, k, v, 4u, &pos) == 0,
          "append committed page");
    CHECK(wubu_kvfs_pager_flush(&p) == 0, "flush committed page");
    wubu_kvfs_pager_close(&p);
    WuBuKVFSPagerRecoveryReport rr2;
    CHECK(wubu_kvfs_pager_recover(&cfg, &rr2) == 0, "second recover rc");
    CHECK(rr2.committed >= 1u && rr2.rolled_back == 0u,
          "committed records kept (committed=%llu rolled_back=%llu)",
          (unsigned long long)rr2.committed, (unsigned long long)rr2.rolled_back);

    (void)rm_rf(dir);
}

static void test_crc_corruption_detection(void)
{
    printf("[Test 8] Page CRC corruption detection\n");
    char dir[512];
    make_test_dir(dir, sizeof(dir), "corrupt");

    WuBuKVFSPagerConfig cfg;
    wubu_kvfs_pager_default_config(&cfg, 1u, 8u);
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dir);
    cfg.page_tokens = 4u;
    cfg.max_ctx = 16u;
    cfg.max_gen = 16u;
    cfg.ram_page_budget = 4u;
    cfg.prefetch_depth = 0u;
    cfg.quant_mode = WUBU_KVFS_PAGER_QUANT_INT8;
    cfg.journal_enabled = false;
    cfg.sync_on_write = false;

    WuBuKVFSPager p;
    CHECK(wubu_kvfs_pager_open(&p, &cfg) == 0, "corrupt pager open");
    float k[4 * 8], v[4 * 8];
    fill_vectors(k, v, 4u, 8u, 11u);
    uint64_t pos = 0u;
    CHECK(wubu_kvfs_pager_append_tokens(&p, 0u, k, v, 4u, &pos) == 0, "corrupt append");
    CHECK(wubu_kvfs_pager_flush(&p) == 0, "corrupt flush");
    CHECK(wubu_kvfs_pager_compact(&p) == 0, "compact clears resident cache");

    char path[1024];
    page_file_path(dir, 0u, 0u, path, sizeof(path));
    int fd = open(path, O_RDWR);
    CHECK(fd >= 0, "open page for corruption");
    if (fd >= 0) {
        uint8_t b = 0u;
        WUBU_TEST_IGNORE_RESULT(pread(fd, &b, 1u, 96));
        b ^= 0xFFu;
        WUBU_TEST_IGNORE_RESULT(pwrite(fd, &b, 1u, 96));
        (void)close(fd);
    }

    WuBuKVFSPagerStats before;
    wubu_kvfs_pager_stats(&p, &before);
    float rk[4 * 8], rv[4 * 8];
    uint32_t count = 0u;
    CHECK(wubu_kvfs_pager_read_page(&p, 0u, 0u, rk, rv, &count) != 0,
          "corrupted page read rejected");
    WuBuKVFSPagerStats after;
    wubu_kvfs_pager_stats(&p, &after);
    CHECK(after.crc_errors > before.crc_errors,
          "crc_errors incremented (%llu -> %llu)",
          (unsigned long long)before.crc_errors,
          (unsigned long long)after.crc_errors);

    wubu_kvfs_pager_close(&p);
    (void)rm_rf(dir);
}

static void test_needle_benchmark(void)
{
    printf("[Test 9] 1M-capable synthetic needle-in-a-haystack benchmark\n");
    char dir[512];
    snprintf(dir, sizeof(dir), "/tmp/wubu_kvfs_pager_bench_%ld", (long)getpid());
    (void)rm_rf(dir);
    (void)mkdir(dir, 0755);

    WuBuKVFSPagerConfig base;
    wubu_kvfs_pager_default_config(&base, 1u, 16u);
    snprintf(base.dir_path, sizeof(base.dir_path), "%s", dir);
    base.page_tokens = 64u;
    base.max_ctx = 4096u;
    base.max_gen = 64u;
    base.ram_page_budget = 4u;
    base.output_ring_slots = 16u;
    base.prefetch_depth = 2u;
    base.quant_mode = WUBU_KVFS_PAGER_QUANT_INT8;
    base.top_k = 4u;
    base.search_beam = 2u;
    base.index_fanout = 4u;
    base.journal_enabled = true;
    base.sync_on_write = false;
    base.recover_on_open = true;

    WuBuKVFSPagerNeedleConfig ncfg;
    memset(&ncfg, 0, sizeof(ncfg));
    ncfg.haystack_tokens = 2048u;
    ncfg.needle_pos = 0u;
    ncfg.needle_tokens = 32u;
    ncfg.n_queries = 4u;
    ncfg.seed = 42u;
    ncfg.noise_amplitude = 0.05;
    ncfg.needle_amplitude = 1.0;

    WuBuKVFSPagerNeedleReport rep;
    CHECK(wubu_kvfs_pager_bench_needle(&base, &ncfg, &rep) == 0, "needle bench rc");
    CHECK(rep.haystack_tokens == 2048u && rep.pages == 32u,
          "needle haystack pages=%u", rep.pages);
    CHECK(rep.needle_page == 16u, "needle page=%u", rep.needle_page);
    CHECK(rep.n_queries == 4u, "needle queries=%u", rep.n_queries);
    CHECK(rep.needle_found, "needle found (top1=%u topk=%u)", rep.top1_hits, rep.topk_hits);
    CHECK(rep.top1_hits >= 2u, "needle top1 hits=%u", rep.top1_hits);
    CHECK(rep.topk_rate >= rep.top1_rate - 1e-9, "topk rate >= top1 rate");
    CHECK(rep.needle_payload_verified, "needle payload verified");
    CHECK(rep.nodes_visited > 0u && rep.leaf_evals > 0u,
          "hierarchical telemetry nodes=%llu leaves=%llu",
          (unsigned long long)rep.nodes_visited,
          (unsigned long long)rep.leaf_evals);
    CHECK(rep.leaf_evals < rep.linear_evals,
          "hierarchical leaf_evals (%llu) < linear (%llu)",
          (unsigned long long)rep.leaf_evals,
          (unsigned long long)rep.linear_evals);
    CHECK(rep.index_levels >= 2u, "needle index_levels=%u", rep.index_levels);
    CHECK(rep.pages_written >= 32u, "needle pages_written=%llu",
          (unsigned long long)rep.pages_written);
    CHECK(rep.elapsed_sec > 0.0 && rep.tok_per_sec > 0.0,
          "needle timing elapsed=%g tok/s=%g", rep.elapsed_sec, rep.tok_per_sec);
    CHECK(rep.resident_ram_bytes > 0u &&
          rep.resident_ram_bytes <=
              (size_t)base.ram_page_budget * 2u * base.page_tokens *
              base.d_model * sizeof(float),
          "needle resident RAM bounded (%zu)", rep.resident_ram_bytes);
    CHECK(rep.peak_rss_bytes > 0u, "peak RSS sampled (%zu)", rep.peak_rss_bytes);
    CHECK(rep.mean_query_sec >= 0.0, "mean query time");

    /* INT4 variant on a smaller haystack. */
    base.quant_mode = WUBU_KVFS_PAGER_QUANT_INT4;
    base.max_ctx = 1024u;
    base.page_tokens = 64u;
    base.index_fanout = 2u;
    ncfg.haystack_tokens = 512u;
    ncfg.needle_tokens = 16u;
    ncfg.n_queries = 2u;
    ncfg.seed = 77u;
    WuBuKVFSPagerNeedleReport rep4;
    CHECK(wubu_kvfs_pager_bench_needle(&base, &ncfg, &rep4) == 0, "int4 needle bench rc");
    CHECK(rep4.pages == 8u, "int4 needle pages=%u", rep4.pages);
    CHECK(rep4.needle_found && rep4.needle_payload_verified,
          "int4 needle found=%d verified=%d", (int)rep4.needle_found,
          (int)rep4.needle_payload_verified);

    /* Full 1,048,576-token window with 16 distinct needles. */
    WuBuKVFSPagerConfig big = base;
    big.quant_mode = WUBU_KVFS_PAGER_QUANT_INT8;
    big.page_tokens = 2048u;
    big.max_ctx = WUBU_KVFS_PAGER_MAX_CTX;
    big.max_gen = 64u;
    big.ram_page_budget = 3u;
    big.output_ring_slots = 16u;
    big.prefetch_depth = 2u;
    big.top_k = 2u;
    big.search_beam = 2u;
    big.index_fanout = 4u;
    big.journal_enabled = true;
    big.sync_on_write = false;
    big.recover_on_open = true;
    WuBuKVFSPagerNeedleConfig bcfg = ncfg;
    bcfg.haystack_tokens = WUBU_KVFS_PAGER_MAX_CTX;
    bcfg.needle_pos = 0u;
    bcfg.needle_tokens = 64u;
    bcfg.n_needles = 16u;
    bcfg.n_queries = 16u;
    bcfg.seed = 4242u;
    bcfg.noise_amplitude = 0.05;
    bcfg.needle_amplitude = 1.0;
    WuBuKVFSPagerNeedleReport bigrep;
    CHECK(wubu_kvfs_pager_bench_needle(&big, &bcfg, &bigrep) == 0,
          "1M 16-needle bench rc");
    CHECK(bigrep.haystack_tokens == 1048576u, "1M haystack tokens=%u",
          bigrep.haystack_tokens);
    CHECK(bigrep.pages == 512u, "1M pages=%u", bigrep.pages);
    CHECK(bigrep.n_needles == 16u && bigrep.n_queries == 16u,
          "1M needle count=%u queries=%u", bigrep.n_needles, bigrep.n_queries);
    CHECK(bigrep.top1_hits == 16u && bigrep.needle_top1_hits == 16u,
          "1M 16/16 top-1 recall (hits=%u distinct=%u)",
          bigrep.top1_hits, bigrep.needle_top1_hits);
    CHECK(bigrep.top1_rate >= 1.0 - 1e-12, "1M top-1 rate=%.6f", bigrep.top1_rate);
    CHECK(bigrep.needle_topk_hits == 16u, "1M distinct top-k hits=%u",
          bigrep.needle_topk_hits);
    CHECK(bigrep.leaf_evals * 20u <= bigrep.linear_evals,
          "1M hierarchical page evals=%llu <= 5%% of linear=%llu",
          (unsigned long long)bigrep.leaf_evals,
          (unsigned long long)bigrep.linear_evals);
    CHECK(bigrep.resident_ram_bytes > 0u &&
          bigrep.resident_ram_bytes <= 1024u * 1024u,
          "1M resident RAM <= 1MB (%zu)", bigrep.resident_ram_bytes);
    CHECK(bigrep.needles_payload_verified == 16u && bigrep.needle_payload_verified,
          "1M needles payload verified=%u/%u",
          bigrep.needles_payload_verified, bigrep.n_needles);
    CHECK(bigrep.elapsed_sec > 0.0 && bigrep.tok_per_sec > 0.0,
          "1M timing elapsed=%g tok/s=%g", bigrep.elapsed_sec, bigrep.tok_per_sec);
    CHECK(bigrep.index_levels >= 2u, "1M index levels=%u", bigrep.index_levels);
    printf("  1M needles: top1=%u/%u leaf_evals=%llu/%llu (%.2f%%) resident=%zu bytes\n",
           bigrep.needle_top1_hits, bigrep.n_needles,
           (unsigned long long)bigrep.leaf_evals,
           (unsigned long long)bigrep.linear_evals,
           100.0 * (double)bigrep.leaf_evals / (double)bigrep.linear_evals,
           bigrep.resident_ram_bytes);

    (void)rm_rf(dir);
}

/* ---------------- Test 10: live runtime hooks on a real .wubu checkpoint ---------------- */

static void test_runtime_checkpoint_hooks(void)
{
    printf("[Test 10] Live runtime hooks against real .wubu checkpoints\n");

    char dir[256];
    make_test_dir(dir, sizeof(dir), "runtime");
    char student_ckpt[512];
    char teacher_ckpt[512];
    char absorbed_ckpt[512];
    char synced_ckpt[512];
    char pager_dir[512];
    snprintf(student_ckpt, sizeof(student_ckpt), "%s/student.wubu", dir);
    snprintf(teacher_ckpt, sizeof(teacher_ckpt), "%s/teacher.wubu", dir);
    snprintf(absorbed_ckpt, sizeof(absorbed_ckpt), "%s/absorbed.wubu", dir);
    snprintf(synced_ckpt, sizeof(synced_ckpt), "%s/synced.wubu", dir);
    snprintf(pager_dir, sizeof(pager_dir), "%s/pager", dir);

    WuBuConfig scfg = wubu_preset(WUBU_SCALE_TINY);
    scfg.attn_window = 8u;  /* exercise the attention K/V weight paging path */
    WuBuModel student;
    memset(&student, 0, sizeof(student));
    CHECK(wubu_init(&student, &scfg, 42u) == 0, "init tiny student model");

    const uint32_t align_rows = 32u;
    const uint32_t align_dim = 16u;
    /* Push the student embedding rows toward the interior boundary so the
     * hyperbolic log/exp maps are genuinely nonlinear during absorption. */
    for (uint32_t i = 0u; i < align_rows; i++) {
        for (uint32_t j = 0u; j < align_dim; j++) {
            size_t idx = student.off_emb + (size_t)i * student.cfg.d_model + j;
            student.params[idx] *= 6.0f;
        }
    }
    CHECK(wubu_save(&student, student_ckpt, false) == 0,
          "save real student .wubu checkpoint");

    WuBuConfig tcfg = wubu_preset(WUBU_SCALE_TINY);
    WuBuModel teacher;
    memset(&teacher, 0, sizeof(teacher));
    CHECK(wubu_init(&teacher, &tcfg, 4242u) == 0, "init tiny teacher model");

    /* Give the teacher a real manifold relationship to the student: the first
     * embedding block is a scaled copy of the student's ball rows. */
    for (uint32_t i = 0u; i < align_rows; i++) {
        for (uint32_t j = 0u; j < align_dim; j++) {
            float sv = student.params[student.off_emb +
                                      (size_t)i * student.cfg.d_model + j];
            teacher.params[teacher.off_emb +
                           (size_t)i * teacher.cfg.d_model + j] = 0.75f * sv;
        }
    }
    CHECK(wubu_save(&teacher, teacher_ckpt, false) == 0,
          "save real teacher .wubu checkpoint");
    wubu_free(&student);
    wubu_free(&teacher);

    /* ---- KVFS pager hook: page + persist + recover + retrieve ---- */
    WuBuKVFSPagerConfig pcfg;
    wubu_kvfs_pager_default_config(&pcfg, 1u, 1u);
    snprintf(pcfg.dir_path, sizeof(pcfg.dir_path), "%s", pager_dir);
    pcfg.page_tokens = 16u;
    pcfg.max_ctx = 1024u;
    pcfg.max_gen = 64u;
    pcfg.ram_page_budget = 4u;
    pcfg.output_ring_slots = 16u;
    pcfg.prefetch_depth = 2u;
    pcfg.quant_mode = WUBU_KVFS_PAGER_QUANT_FP16;
    pcfg.top_k = 4u;
    pcfg.search_beam = 2u;
    pcfg.index_fanout = 4u;
    pcfg.journal_enabled = true;
    pcfg.sync_on_write = false;
    pcfg.recover_on_open = true;

    WuBuKVFSPagerRuntimeReport krep;
    memset(&krep, 0, sizeof(krep));
    CHECK(wubu_kvfs_pager_runtime_hook(student_ckpt, &pcfg, &krep) == 0,
          "kvfs pager runtime hook on real checkpoint");
    CHECK(krep.model_layers == 2u && krep.model_d_model == 64u,
          "pager sees checkpoint shape L=%u D=%u",
          krep.model_layers, krep.model_d_model);
    CHECK(krep.layers_paged == krep.model_layers,
          "pager paged layers=%u", krep.layers_paged);
    CHECK(krep.tokens_paged == krep.model_layers * krep.model_d_model,
          "pager paged tokens=%u", krep.tokens_paged);
    CHECK(krep.pages_total == 8u,
          "pager pages_total=%u (expect 2 layers x 4 pages)", krep.pages_total);
    CHECK(krep.pages_verified == krep.pages_total,
          "pager verified %u/%u persisted pages",
          krep.pages_verified, krep.pages_total);
    CHECK(krep.retrieved_pages > 0u, "pager retrieved pages=%u",
          krep.retrieved_pages);
    CHECK(krep.roundtrip_ok, "pager roundtrip max_abs_err=%g", krep.max_abs_err);
    CHECK(krep.reopened, "pager reopened and recovered from disk");
    CHECK(krep.bytes_written > 0u && krep.bytes_read > 0u,
          "pager IO bytes w=%llu r=%llu",
          (unsigned long long)krep.bytes_written,
          (unsigned long long)krep.bytes_read);

    /* ---- Plato absorb hook: align + graft teacher into student checkpoint ---- */
    WuBuAbsorbRuntimeCfg acfg;
    memset(&acfg, 0, sizeof(acfg));
    wubu_absorb_align_default_cfg(&acfg.align);
    acfg.n_rows = align_rows;
    acfg.dim = align_dim;
    acfg.write_back = true;

    WuBuAbsorbRuntimeReport arep;
    memset(&arep, 0, sizeof(arep));
    CHECK(wubu_absorb_runtime_hook(student_ckpt, teacher_ckpt, absorbed_ckpt,
                                   &acfg, &arep) == 0,
          "plato absorb runtime hook on real checkpoints");
    CHECK(arep.rows == align_rows && arep.dim == align_dim,
          "absorb rows=%u dim=%u", arep.rows, arep.dim);
    CHECK(arep.alignment_ok,
          "absorb alignment ok (ortho=%g max_bn2=%g)",
          arep.ortho_err, arep.max_bn2);
    CHECK(isfinite(arep.cka_before) && isfinite(arep.cka_after) &&
          arep.cka_after > arep.cka_before,
          "absorb improves CKA before=%g after=%g",
          arep.cka_before, arep.cka_after);
    CHECK(isfinite(arep.scale) && arep.max_bn2 < 1.0,
          "absorb scale=%g max_bn2=%g", arep.scale, arep.max_bn2);
    CHECK(arep.student_saved && arep.student_reloaded,
          "absorbed student saved=%d reloaded=%d",
          (int)arep.student_saved, (int)arep.student_reloaded);

    /* Absorbed checkpoint must still evaluate as a live model. */
    WuBuModel absorbed;
    memset(&absorbed, 0, sizeof(absorbed));
    CHECK(wubu_load(&absorbed, absorbed_ckpt) == 0,
          "reload absorbed .wubu checkpoint");
    const char *text = "wubu hyperbolic manifold absorption runtime checkpoint ";
    size_t text_len = strlen(text);
    WuBuEvalStats ev;
    memset(&ev, 0, sizeof(ev));
    CHECK(wubu_eval_bytes(&absorbed, (const uint8_t *)text, text_len, 1,
                          &ev) == 0,
          "evaluate absorbed checkpoint");
    CHECK(isfinite(ev.bpc) && ev.bpc > 0.0 && ev.max_ball_norm2 < 1.0,
          "absorbed eval bpc=%g max_bn2=%g", ev.bpc, ev.max_ball_norm2);
    wubu_free(&absorbed);

    /* ---- Hive mesh hook: checkpoint-backed ring/tree/Einstein sync ---- */
    WuBuMeshRuntimeCfg mcfg;
    memset(&mcfg, 0, sizeof(mcfg));
    mcfg.mesh.world_size = 3u;
    mcfg.mesh.dim = 32u;
    mcfg.mesh.curvature = 0.75;
    mcfg.mesh.max_norm_ratio = 0.85;
    mcfg.mesh.eps = 1e-12;
    mcfg.mesh.tree_fanout = 2u;
    mcfg.mesh.n_byzantine = 0u;
    mcfg.mesh.max_staleness = 8u;
    mcfg.mesh.staleness_decay = 0.75;
    mcfg.mesh.straggler_weight_floor = 0.25;
    mcfg.mesh.trim_k = 0u;
    mcfg.mesh.outlier_sigma = 0.0;
    mcfg.mesh.quant_buckets = 0u;
    mcfg.mesh.draft_branch = 2u;
    mcfg.mesh.draft_depth = 2u;
    mcfg.mesh.queue_capacity = 16u;
    mcfg.slice_offset = 0u;
    mcfg.rounds = 2u;
    mcfg.seed = 0x5eedu;
    mcfg.perturbation = 0.01;

    WuBuMeshRuntimeReport mrep;
    memset(&mrep, 0, sizeof(mrep));
    CHECK(wubu_mesh_runtime_hook(absorbed_ckpt, synced_ckpt, &mcfg, &mrep) == 0,
          "hive mesh runtime hook on real checkpoint");
    CHECK(mrep.world_size == 3u && mrep.dim == 32u && mrep.rounds == 2u,
          "mesh world=%u dim=%u rounds=%u",
          mrep.world_size, mrep.dim, mrep.rounds);
    CHECK(mrep.ring_vs_tree_max_err < 1e-9,
          "mesh ring vs tree err=%g", mrep.ring_vs_tree_max_err);
    CHECK(mrep.ring_vs_reference_max_err < 1e-9,
          "mesh ring vs exact mean err=%g", mrep.ring_vs_reference_max_err);
    CHECK(mrep.bytes_sent > 0u && mrep.bytes_recv > 0u,
          "mesh traffic sent=%llu recv=%llu",
          (unsigned long long)mrep.bytes_sent,
          (unsigned long long)mrep.bytes_recv);
    CHECK(mrep.einstein_finite && mrep.max_bn2 < 1.0,
          "mesh Einstein sync finite=%d max_bn2=%g",
          (int)mrep.einstein_finite, mrep.max_bn2);
    CHECK(mrep.einstein_merges == 2u, "mesh Einstein merges=%u",
          mrep.einstein_merges);
    CHECK(mrep.wrote_checkpoint && mrep.reload_verified,
          "mesh synced checkpoint saved=%d reloaded=%d",
          (int)mrep.wrote_checkpoint, (int)mrep.reload_verified);

    WuBuModel synced;
    memset(&synced, 0, sizeof(synced));
    CHECK(wubu_load(&synced, synced_ckpt) == 0, "reload synced .wubu checkpoint");
    wubu_free(&synced);

    printf("  runtime: kvfs %u pages err=%g | absorb cka %.4f->%.4f max_bn2=%.4f | "
           "mesh ring/tree err=%.3g max_bn2=%.4f\n",
           krep.pages_verified, krep.max_abs_err, arep.cka_before,
           arep.cka_after, arep.max_bn2, mrep.ring_vs_tree_max_err,
           mrep.max_bn2);

    (void)rm_rf(dir);
}

/* ---------------- Test 11: boundary shapes ---------------- */

static void test_boundary_shapes(void)
{
    printf("[Test 11] Boundary shapes (empty, singleton, unaligned, capacity)\n");
    char dir[512];
    make_test_dir(dir, sizeof(dir), "boundary");

    WuBuKVFSPagerConfig cfg;
    wubu_kvfs_pager_default_config(&cfg, 1u, 5u);
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dir);
    cfg.d_model = 5u;          /* non-multiple-width width */
    cfg.page_tokens = 3u;      /* unaligned non-power-of-two capacity */
    cfg.max_ctx = 9u;          /* exactly three pages: capacity limit */
    cfg.max_gen = 9u;
    cfg.ram_page_budget = 2u;
    cfg.prefetch_depth = 0u;
    cfg.quant_mode = WUBU_KVFS_PAGER_QUANT_INT8;
    cfg.journal_enabled = true;
    cfg.sync_on_write = false;
    cfg.recover_on_open = true;

    WuBuKVFSPager p;
    CHECK(wubu_kvfs_pager_open(&p, &cfg) == 0, "boundary open empty pager");
    CHECK(wubu_kvfs_pager_scan(&p) == 0, "boundary scan empty pager");
    WuBuKVFSPagerRecoveryReport rr;
    CHECK(wubu_kvfs_pager_recover(&cfg, &rr) == 0 && rr.records_scanned == 0u,
          "boundary recover empty journal");

    float k[9u * 5u], v[9u * 5u];
    fill_vectors(k, v, 9u, 5u, 4u);
    uint64_t pos = 99u;
    CHECK(wubu_kvfs_pager_append_tokens(&p, 0u, k, v, 0u, &pos) != 0,
          "boundary empty append rejected");
    CHECK(wubu_kvfs_pager_append_tokens(&p, 0u, k, v, 1u, &pos) == 0 && pos == 0u,
          "boundary singleton append token");
    CHECK(wubu_kvfs_pager_append_tokens(&p, 0u, k, v, 8u, &pos) == 0 && pos == 1u,
          "boundary unaligned append fills capacity");
    CHECK(wubu_kvfs_pager_append_tokens(&p, 0u, k, v, 1u, NULL) != 0,
          "boundary capacity-limit append rejected");
    CHECK(wubu_kvfs_pager_flush(&p) == 0, "boundary flush unaligned pages");

    CHECK(wubu_kvfs_pager_index_build(&p, 0u) == 0,
          "boundary index_build unaligned corpus");
    uint32_t pages[4];
    float dists[4];
    WuBuKVFSPagerRetrieveResult meta;
    CHECK(wubu_kvfs_pager_retrieve(&p, 0u, k, 3u, pages, dists, &meta) == 0 &&
          meta.returned == 3u, "boundary retrieve top_k at capacity");
    CHECK(wubu_kvfs_pager_retrieve(&p, 0u, k, 99u, pages, dists, &meta) == 0 &&
          meta.returned == 3u, "boundary retrieve capacity-limit top_k");
    CHECK(wubu_kvfs_pager_prefetch(&p, 0u, 0u, 0u) == 0,
          "boundary prefetch depth zero");
    CHECK(wubu_kvfs_pager_prefetch(&p, 0u, 99u, 2u) == 0,
          "boundary prefetch past last page");
    CHECK(!wubu_kvfs_pager_cache_contains(&p, 0u, 99u),
          "boundary cache_contains out-of-range page");
    CHECK(wubu_kvfs_pager_compact(&p) == 0, "boundary compact cache");
    CHECK(!wubu_kvfs_pager_cache_contains(&p, 0u, 0u),
          "boundary cache_contains cleared after compact");
    CHECK(wubu_kvfs_pager_scan(&p) == 0, "boundary scan unaligned pages");
    WuBuKVFSPagerPageInfo info;
    CHECK(wubu_kvfs_pager_page_info(&p, 0u, 2u, &info) == 0 && info.token_count == 3u,
          "boundary page_info last capacity page");
    wubu_kvfs_pager_close(&p);
    (void)rm_rf(dir);

    /* Bench-needle boundary: empty haystack rejected, singleton + unaligned ok. */
    char bdir[512];
    make_test_dir(bdir, sizeof(bdir), "boundary_bench");
    WuBuKVFSPagerConfig bcfg;
    wubu_kvfs_pager_default_config(&bcfg, 1u, 4u);
    snprintf(bcfg.dir_path, sizeof(bcfg.dir_path), "%s", bdir);
    bcfg.d_model = 4u;
    bcfg.page_tokens = 1u;
    bcfg.max_ctx = 2u;
    bcfg.journal_enabled = false;
    bcfg.sync_on_write = false;
    bcfg.recover_on_open = false;
    WuBuKVFSPagerNeedleConfig ncfg;
    memset(&ncfg, 0, sizeof(ncfg));
    ncfg.haystack_tokens = 0u;
    ncfg.n_queries = 1u;
    ncfg.seed = 42u;
    WuBuKVFSPagerNeedleReport rep;
    CHECK(wubu_kvfs_pager_bench_needle(&bcfg, &ncfg, &rep) != 0,
          "boundary bench_needle empty haystack rejected");
    ncfg.haystack_tokens = 1u;
    ncfg.needle_tokens = 1u;
    CHECK(wubu_kvfs_pager_bench_needle(&bcfg, &ncfg, &rep) == 0 && rep.pages == 1u,
          "boundary bench_needle singleton haystack");
    ncfg.haystack_tokens = 3u;
    ncfg.n_queries = 2u;
    CHECK(wubu_kvfs_pager_bench_needle(&bcfg, &ncfg, &rep) == 0,
          "boundary bench_needle unaligned haystack");
    (void)rm_rf(bdir);
}

int main(void)
{
    test_crc_and_geometry();
    test_config_and_lifecycle();
    test_quant_roundtrip_and_persistence();
    test_hierarchical_index_and_retrieve();
    test_eviction_and_prefetch();
    test_output_ring();
    test_journal_and_recovery();
    test_crc_corruption_detection();
    test_needle_benchmark();
    test_runtime_checkpoint_hooks();
    test_boundary_shapes();

    printf("\n=== WuBuKVFS Pager Test Summary: %d passed, %d failed ===\n",
           g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
