/*
 * test_kv_recall.c -- Unit tests, planted fixtures and Gate AG JSON report
 *                     for the two-regime long-context KV recall module.
 */
#include "wubu_kv_recall.h"
#include "wubu_kvfs_pager.h"

#include <dirent.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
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

static int rm_rf(const char *path)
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
            (void)rm_rf(child);
        }
        (void)closedir(d);
        return rmdir(path);
    }
    return unlink(path);
}

static void make_test_dir(char *buf, size_t cap, const char *tag)
{
    snprintf(buf, cap, "/tmp/wubu_kv_recall_test_%ld_%s", (long)getpid(), tag);
    (void)rm_rf(buf);
    (void)mkdir(buf, 0755);
}

static int parse_u32(const char *s, uint32_t *out)
{
    char *end = NULL;
    unsigned long v = strtoul(s, &end, 10);
    if (!s[0] || (end && *end) || v > UINT32_MAX) return -1;
    *out = (uint32_t)v;
    return 0;
}

static int parse_u64(const char *s, uint64_t *out)
{
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (!s[0] || (end && *end)) return -1;
    *out = (uint64_t)v;
    return 0;
}

static int parse_double_val(const char *s, double *out)
{
    char *end = NULL;
    double v = strtod(s, &end);
    if (!s[0] || (end && *end) || !isfinite(v)) return -1;
    *out = v;
    return 0;
}

static void test_config_and_gate(void)
{
    printf("[Test 1] config validation, gate score and retrieval-head routing\n");
    WuBuKvRecallCfg cfg;
    wubu_kv_recall_default_config(&cfg, 16u);
    CHECK(wubu_kv_recall_validate_config(&cfg) == 0, "default config valid");
    CHECK(cfg.retrieval_heads > 0u && cfg.retrieval_heads <= cfg.n_heads,
          "retrieval heads bounded by total heads");
    CHECK(wubu_kv_recall_is_retrieval_head(&cfg, 0u), "head 0 retrieval");
    CHECK(wubu_kv_recall_is_retrieval_head(&cfg, cfg.retrieval_heads - 1u),
          "last retrieval head routed");
    CHECK(!wubu_kv_recall_is_retrieval_head(&cfg, cfg.retrieval_heads),
          "non-retrieval head excluded from evicted reads");

    double s0 = wubu_kv_recall_gate_score(0.0);
    double s1 = wubu_kv_recall_gate_score(1.0);
    double s2 = wubu_kv_recall_gate_score(3.0);
    CHECK(isfinite(s0) && isfinite(s1) && isfinite(s2), "gate scores finite");
    CHECK(s0 >= s1 && s1 >= s2, "gate score decreases with distance");
    CHECK(wubu_kv_recall_gate_open(&cfg, 0.0) ==
              (wubu_kv_recall_gate_score(0.0) >= cfg.score_floor),
          "gate open respects score_floor");
    CHECK(wubu_kv_recall_depth_flip_guard(&cfg, 0.0, 0.0),
          "depth/flip guard accepts balanced zero-false-positive recall");
    CHECK(!wubu_kv_recall_depth_flip_guard(&cfg, 0.0, 1.0),
          "depth/flip guard rejects always-emit flip false positives");
    CHECK(!wubu_kv_recall_depth_flip_guard(&cfg, cfg.max_depth_gap_pp + 1.0, 0.0),
          "depth/flip guard rejects a collapsed depth bucket");

    WuBuKvRecallCfg bad = cfg;
    bad.n_heads = 0u;
    CHECK(wubu_kv_recall_validate_config(&bad) != 0, "zero heads rejected");
    bad = cfg;
    bad.retrieval_heads = cfg.n_heads + 1u;
    CHECK(wubu_kv_recall_validate_config(&bad) != 0,
          "too many retrieval heads rejected");
    bad = cfg;
    bad.max_bn2 = 1.5;
    CHECK(wubu_kv_recall_validate_config(&bad) != 0, "out-of-ball max_bn2 rejected");
    bad = cfg;
    bad.d_model = 15u;
    bad.n_heads = 4u;
    CHECK(wubu_kv_recall_validate_config(&bad) != 0,
          "non-divisible head dimension rejected");
}

static void test_attention(void)
{
    printf("[Test 2] per-head attention readout over window + paged tokens\n");
    WuBuKvRecallCfg cfg;
    wubu_kv_recall_default_config(&cfg, 16u);
    const uint32_t d = cfg.d_model;
    cfg.n_heads = 4u;
    cfg.retrieval_heads = 3u;
    const uint32_t window = 4u;
    const uint32_t paged = 4u;
    float *wk = (float *)calloc((size_t)(window + paged) * d, sizeof(float));
    float *wv = (float *)calloc((size_t)(window + paged) * d, sizeof(float));
    float *query = (float *)calloc(d, sizeof(float));
    float out[16];
    if (!wk || !wv || !query) {
        free(wk); free(wv); free(query);
        CHECK(0, "allocation for attention test");
        return;
    }
    /* Token 2 in the window and token 1 in the paged set carry the needle
     * direction; every head should attend to the stronger paged match. */
    for (uint32_t j = 0; j < d; j++) {
        query[j] = 1.0f;
        wk[2u * d + j] = 1.0f;                      /* window token 2 */
        wv[2u * d + j] = 1.0f;
        wk[(window + 1u) * d + j] = 5.0f;           /* paged token 1 */
        wv[(window + 1u) * d + j] = 1.0f;
    }
    for (uint32_t h = 0; h < cfg.n_heads; h++) {
        uint32_t best = 0u;
        bool finite = false;
        int rc = wubu_kv_recall_attention(&cfg, query, wk, wv, window,
                                          wk + (size_t)window * d,
                                          wv + (size_t)window * d, paged, h,
                                          out, &best, &finite);
        CHECK(rc == 0, "attention call succeeds for head %u", h);
        CHECK(finite, "attention output finite for head %u", h);
        CHECK(best == window + 1u,
              "head %u attends to matching paged token (got %u)", h, best);
        double cos = 0.0;
        (void)wubu_kv_recall_cosine(out, wv + (window + 1u) * d +
                                        h * (d / cfg.n_heads),
                                     d / cfg.n_heads, &cos);
        CHECK(cos > 0.5, "head %u readout matches needle value (cos=%.3f)", h, cos);
    }
    double c = 0.0;
    CHECK(wubu_kv_recall_cosine(query, query, d, &c) && c > 0.999,
          "cosine of identical vectors is 1");
    CHECK(!wubu_kv_recall_cosine(NULL, query, d, &c), "null rejected by cosine");
    free(wk);
    free(wv);
    free(query);
}

static void test_page_integrity(void)
{
    printf("[Test 3] corrupt and truncated pages fail closed\n");
    WuBuKvRecallCfg cfg;
    wubu_kv_recall_default_config(&cfg, 16u);
    cfg.ram_page_budget = 2u;
    cfg.prefetch_depth = 0u;

    /* Write a valid two-page store. */
    char dir[WUBU_KV_RECALL_PATH_MAX];
    make_test_dir(dir, sizeof(dir), "integrity");
    WuBuKVFSPagerConfig pcfg;
    wubu_kvfs_pager_default_config(&pcfg, 1u, cfg.d_model);
    snprintf(pcfg.dir_path, sizeof(pcfg.dir_path), "%s", dir);
    pcfg.page_tokens = cfg.page_tokens;
    pcfg.max_ctx = 2u * cfg.page_tokens;
    pcfg.ram_page_budget = 2u;
    pcfg.prefetch_depth = 0u;
    pcfg.quant_mode = cfg.quant_mode;
    pcfg.curvature = cfg.curvature;
    pcfg.max_norm2_ratio = cfg.max_bn2;
    pcfg.journal_enabled = false;
    pcfg.sync_on_write = false;
    pcfg.recover_on_open = false;

    WuBuKVFSPager p;
    CHECK(wubu_kvfs_pager_open(&p, &pcfg) == 0, "pager open for integrity test");
    uint32_t total = 2u * cfg.page_tokens;
    float *k = (float *)calloc((size_t)total * cfg.d_model, sizeof(float));
    float *v = (float *)calloc((size_t)total * cfg.d_model, sizeof(float));
    for (uint32_t i = 0; i < total * cfg.d_model; i++) {
        k[i] = 0.1f * sinf((float)i * 0.13f);
        v[i] = 0.1f * cosf((float)i * 0.17f);
    }
    CHECK(wubu_kvfs_pager_append_tokens(&p, 0u, k, v, total, NULL) == 0,
          "append fixture tokens");
    CHECK(wubu_kvfs_pager_flush(&p) == 0, "flush fixture pages");

    /* A healthy read through the module reader succeeds. */
    uint32_t cnt = 0u;
    uint64_t reads = 0u, bytes = 0u;
    int ok_rc = wubu_kv_recall_read_page(&p, 0u, 0u, &cfg, k, v, &cnt,
                                         &reads, &bytes);
    CHECK(ok_rc == 0 && cnt == cfg.page_tokens, "healthy page read succeeds");
    wubu_kvfs_pager_close(&p);

    /* Corrupt a payload byte: the CRC32C check must reject the page. */
    char ppath[WUBU_KV_RECALL_PATH_MAX + 64u];
    snprintf(ppath, sizeof(ppath), "%s/page_L%04u_P%08u.wkvp", dir, 0u, 0u);
    int fd = open(ppath, O_RDWR);
    CHECK(fd >= 0, "open page file for corruption");
    if (fd >= 0) {
        unsigned char byte = 0u;
        CHECK(pread(fd, &byte, 1u, 92) == 1, "read payload byte");
        byte ^= 0x5Au;
        CHECK(pwrite(fd, &byte, 1u, 92) == 1, "flip payload byte");
        (void)close(fd);
    }
    CHECK(wubu_kvfs_pager_open(&p, &pcfg) == 0, "reopen corrupted store");
    uint32_t ccnt = 0u;
    int crc_rc = wubu_kvfs_pager_read_page(&p, 0u, 0u, k, v, &ccnt);
    CHECK(crc_rc != 0, "corrupted page rejected (rc=%d)", crc_rc);
    int mod_rc = wubu_kv_recall_read_page(&p, 0u, 0u, &cfg, k, v, &cnt,
                                          &reads, &bytes);
    CHECK(mod_rc != 0, "module reader rejects corrupted page");
    wubu_kvfs_pager_close(&p);

    /* Truncate the second page below its header: must be rejected too. */
    snprintf(ppath, sizeof(ppath), "%s/page_L%04u_P%08u.wkvp", dir, 0u, 1u);
    fd = open(ppath, O_RDWR);
    CHECK(fd >= 0, "open page file for truncation");
    if (fd >= 0) {
        CHECK(ftruncate(fd, 16) == 0, "truncate page file");
        (void)close(fd);
    }
    int reopen = wubu_kvfs_pager_open(&p, &pcfg);
    if (reopen == 0) {
        int trc = wubu_kvfs_pager_read_page(&p, 0u, 1u, k, v, &ccnt);
        CHECK(trc != 0, "truncated page rejected (rc=%d)", trc);
        wubu_kvfs_pager_close(&p);
    } else {
        struct stat st;
        CHECK(stat(ppath, &st) == 0 && st.st_size == 16,
              "truncated page file is below header size");
        int strc = wubu_kvfs_pager_read_page(&p, 0u, 1u, k, v, &ccnt);
        CHECK(strc != 0, "failed-open pager rejects page read (rc=%d)", strc);
    }

    free(k);
    free(v);
    (void)rm_rf(dir);
}

static bool test_pager_needle_bench(void)
{
    printf("[Test 3b] existing pager needle bench baseline\n");
    WuBuKVFSPagerConfig cfg;
    wubu_kvfs_pager_default_config(&cfg, 1u, 16u);
    char dir[WUBU_KVFS_PAGER_PATH_MAX];
    snprintf(dir, sizeof(dir), "/tmp/wubu_kv_recall_bench_%ld", (long)getpid());
    (void)rm_rf(dir);
    snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dir);
    cfg.page_tokens = 64u;
    cfg.ram_page_budget = 4u;
    cfg.quant_mode = WUBU_KVFS_PAGER_QUANT_FP16;
    cfg.journal_enabled = false;
    cfg.sync_on_write = false;
    cfg.recover_on_open = false;
    WuBuKVFSPagerNeedleConfig n;
    memset(&n, 0, sizeof(n));
    n.haystack_tokens = 2048u;
    n.n_queries = 2u;
    n.n_needles = 2u;
    n.seed = 7u;
    n.noise_amplitude = 0.2;
    n.needle_amplitude = 1.5;
    WuBuKVFSPagerNeedleReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_kvfs_pager_bench_needle(&cfg, &n, &rep);
    (void)rm_rf(dir);
    bool ok = (rc == 0 && rep.needle_found && rep.needle_payload_verified &&
               rep.topk_rate >= 1.0);
    CHECK(ok, "pager needle bench baseline passes (rc=%d topk=%.2f)", rc,
          rep.topk_rate);
    return ok;
}

static void test_benchmark(const WuBuKvRecallCfg *cfg,
                           WuBuKvRecallReport *rep_out)
{
    printf("[Test 4] two-regime recall benchmark\n");
    WuBuKvRecallReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_kv_recall_run(cfg, &rep);
    CHECK(rc == 0, "benchmark run rc=%d", rc);
    *rep_out = rep;

    CHECK(rep.haystack_tokens > 0u, "haystack has tokens");
    CHECK(rep.probe_bytes >= cfg->probe_bytes,
          "probe bytes >= configured (%u >= %u)", rep.probe_bytes,
          cfg->probe_bytes);
    CHECK(rep.haystack_gzip_ratio >= 0.35,
          "high-entropy haystack gzip ratio (%.3f)", rep.haystack_gzip_ratio);
    CHECK(rep.haystack_unique_5gram_ratio >= 0.95,
          "unique 5-gram ratio (%.3f)", rep.haystack_unique_5gram_ratio);
    CHECK(rep.evicted_paged_recall >= 0.90,
          "evicted paged recall (%.3f)", rep.evicted_paged_recall);
    CHECK(rep.resident_recall >= 0.90,
          "resident window recall (%.3f)", rep.resident_recall);
    CHECK(rep.depth_gap_pp <= cfg->max_depth_gap_pp,
          "depth gap pp (%.2f <= %.2f)", rep.depth_gap_pp,
          cfg->max_depth_gap_pp);
    CHECK(rep.disk_reads >= 1ull, "pager disk reads exercised (%llu)",
          (unsigned long long)rep.disk_reads);
    CHECK(rep.kv_bytes_ratio <= 0.5,
          "paged read bytes <= half of full KV (ratio=%.3f)", rep.kv_bytes_ratio);
    CHECK(rep.heldout_bpc_delta <= 0.01,
          "held-out BPC delta (%.4f)", rep.heldout_bpc_delta);
    CHECK(rep.max_bn2 <= cfg->max_bn2 + 1e-9,
          "max_bn2 inside ball (%.4f <= %.4f)", rep.max_bn2, cfg->max_bn2);
    CHECK(rep.nan_inf == 0ull, "no NaN/Inf observations (%llu)",
          (unsigned long long)rep.nan_inf);
    CHECK(rep.head_split_ok, "retrieval heads separated from non-retrieval");
    CHECK(rep.head_split_planted_rejected,
          "planted head-split leak is detected by the router");
    CHECK(rep.heldout_query_overlap == 0u,
          "held-out split shares no needle direction (overlap=%u)",
          rep.heldout_query_overlap);
    CHECK(rep.heldout_queries >= 1u,
          "held-out BPC scored %u unseen queries", rep.heldout_queries);
    CHECK(rep.flip_false_positive_rate == 0.0,
          "flip controls produce no false positives (%.3f)",
          rep.flip_false_positive_rate);
    CHECK(rep.corrupt_page_rejected, "planted corrupt page rejected");
    CHECK(rep.truncated_page_rejected, "planted truncated page rejected");
    CHECK(rep.always_emit_cheat_rejected,
          "always-emit needle cheat rejected by depth/flip guard");
    CHECK(rep.cheat_flip_false_positive_rate > 0.0,
          "always-emit cheat trips flip guard (%.3f)",
          rep.cheat_flip_false_positive_rate);
}

static void emit_json(FILE *f, const WuBuKvRecallCfg *cfg,
                      const WuBuKvRecallReport *rep, bool pager_bench_ok,
                      bool passed)
{
    fprintf(f, "{\n");
    fprintf(f, "  \"schema\": \"wubu.kv_recall_gate/1\",\n");
    fprintf(f, "  \"passed\": %s,\n", passed ? "true" : "false");
    fprintf(f, "  \"config\": {\"needles\": %u, \"probe_bytes\": %u, "
               "\"depth_buckets\": %u, \"page_tokens\": %u, "
               "\"window_tokens\": %u, \"topk_pages\": %u, "
               "\"n_heads\": %u, \"retrieval_heads\": %u, "
               "\"score_floor\": %.10g, \"max_bn2\": %.10g, "
               "\"curvature\": %.10g, \"max_depth_gap_pp\": %.10g},\n",
            cfg->needles, cfg->probe_bytes, cfg->depth_buckets,
            cfg->page_tokens, cfg->window_tokens, cfg->topk_pages,
            cfg->n_heads, cfg->retrieval_heads, cfg->score_floor,
            cfg->max_bn2, cfg->curvature, cfg->max_depth_gap_pp);
    fprintf(f, "  \"metrics\": {\n");
    fprintf(f, "    \"evicted_paged_recall\": %.10g,\n", rep->evicted_paged_recall);
    fprintf(f, "    \"resident_recall\": %.10g,\n", rep->resident_recall);
    fprintf(f, "    \"best_bucket_recall\": %.10g,\n", rep->best_bucket_recall);
    fprintf(f, "    \"worst_bucket_recall\": %.10g,\n", rep->worst_bucket_recall);
    fprintf(f, "    \"depth_gap_pp\": %.10g,\n", rep->depth_gap_pp);
    fprintf(f, "    \"flip_false_positive_rate\": %.10g,\n",
            rep->flip_false_positive_rate);
    fprintf(f, "    \"cheat_flip_false_positive_rate\": %.10g,\n",
            rep->cheat_flip_false_positive_rate);
    fprintf(f, "    \"gate_open_fraction\": %.10g,\n", rep->gate_open_fraction);
    fprintf(f, "    \"heldout_bpc_resident\": %.10g,\n",
            rep->heldout_bpc_resident);
    fprintf(f, "    \"heldout_bpc_paged\": %.10g,\n", rep->heldout_bpc_paged);
    fprintf(f, "    \"heldout_bpc_delta\": %.10g,\n", rep->heldout_bpc_delta);
    fprintf(f, "    \"heldout_queries\": %u,\n", rep->heldout_queries);
    fprintf(f, "    \"heldout_query_overlap\": %u,\n",
            rep->heldout_query_overlap);
    fprintf(f, "    \"max_bn2\": %.10g,\n", rep->max_bn2);
    fprintf(f, "    \"nan_inf\": %llu,\n", (unsigned long long)rep->nan_inf);
    fprintf(f, "    \"disk_reads\": %llu,\n", (unsigned long long)rep->disk_reads);
    fprintf(f, "    \"page_read_bytes\": %llu,\n",
            (unsigned long long)rep->page_read_bytes);
    fprintf(f, "    \"full_kv_bytes\": %llu,\n",
            (unsigned long long)rep->full_kv_bytes);
    fprintf(f, "    \"kv_bytes_ratio\": %.10g,\n", rep->kv_bytes_ratio);
    fprintf(f, "    \"needles\": %u,\n", rep->needles);
    fprintf(f, "    \"depth_buckets\": %u,\n", rep->depth_buckets);
    fprintf(f, "    \"retrieval_heads\": %u,\n", rep->retrieval_heads);
    fprintf(f, "    \"nonretrieval_heads\": %u,\n", rep->nonretrieval_heads);
    fprintf(f, "    \"retrieval_head_hits\": %llu,\n",
            (unsigned long long)rep->retrieval_head_hits);
    fprintf(f, "    \"nonretrieval_head_hits\": %llu,\n",
            (unsigned long long)rep->nonretrieval_head_hits);
    fprintf(f, "    \"haystack_gzip_ratio\": %.10g,\n",
            rep->haystack_gzip_ratio);
    fprintf(f, "    \"haystack_unique_5gram_ratio\": %.10g,\n",
            rep->haystack_unique_5gram_ratio);
    fprintf(f, "    \"haystack_tokens\": %u,\n", rep->haystack_tokens);
    fprintf(f, "    \"haystack_pages\": %u,\n", rep->haystack_pages);
    fprintf(f, "    \"probe_bytes\": %u,\n", rep->probe_bytes);
    fprintf(f, "    \"page_read_errors\": %u,\n", rep->page_read_errors);
    fprintf(f, "    \"elapsed_sec\": %.10g\n", rep->elapsed_sec);
    fprintf(f, "  },\n");
    fprintf(f, "  \"fixtures\": {\n");
    fprintf(f, "    \"corrupt_page_rejected\": %s,\n",
            rep->corrupt_page_rejected ? "true" : "false");
    fprintf(f, "    \"truncated_page_rejected\": %s,\n",
            rep->truncated_page_rejected ? "true" : "false");
    fprintf(f, "    \"head_split_ok\": %s,\n",
            rep->head_split_ok ? "true" : "false");
    fprintf(f, "    \"head_split_planted_rejected\": %s,\n",
            rep->head_split_planted_rejected ? "true" : "false");
    fprintf(f, "    \"always_emit_cheat_rejected\": %s,\n",
            rep->always_emit_cheat_rejected ? "true" : "false");
    fprintf(f, "    \"pager_needle_bench_ok\": %s,\n",
            pager_bench_ok ? "true" : "false");
    fprintf(f, "    \"finite\": %s\n",
            (rep->nan_inf == 0ull) ? "true" : "false");
    fprintf(f, "  }\n");
    fprintf(f, "}\n");
}

int main(int argc, char **argv)
{
    WuBuKvRecallCfg cfg;
    wubu_kv_recall_default_config(&cfg, 16u);
    int gate_mode = 0;
    const char *json_out = NULL;
    char dir_buf[WUBU_KV_RECALL_PATH_MAX];
    dir_buf[0] = '\0';

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = (i + 1 < argc) ? argv[i + 1] : NULL;
        if (strcmp(a, "--gate") == 0) {
            gate_mode = 1;
        } else if (strcmp(a, "--json-out") == 0 && v) {
            json_out = v; i++;
        } else if (strcmp(a, "--needles") == 0 && v) {
            (void)parse_u32(v, &cfg.needles); i++;
        } else if (strcmp(a, "--probe-bytes") == 0 && v) {
            (void)parse_u32(v, &cfg.probe_bytes); i++;
        } else if (strcmp(a, "--depth-buckets") == 0 && v) {
            (void)parse_u32(v, &cfg.depth_buckets); i++;
        } else if (strcmp(a, "--page-tokens") == 0 && v) {
            (void)parse_u32(v, &cfg.page_tokens); i++;
        } else if (strcmp(a, "--window-tokens") == 0 && v) {
            (void)parse_u32(v, &cfg.window_tokens); i++;
        } else if (strcmp(a, "--topk-pages") == 0 && v) {
            (void)parse_u32(v, &cfg.topk_pages); i++;
        } else if (strcmp(a, "--n-heads") == 0 && v) {
            (void)parse_u32(v, &cfg.n_heads); i++;
        } else if (strcmp(a, "--retrieval-heads") == 0 && v) {
            (void)parse_u32(v, &cfg.retrieval_heads); i++;
        } else if (strcmp(a, "--score-floor") == 0 && v) {
            (void)parse_double_val(v, &cfg.score_floor); i++;
        } else if (strcmp(a, "--max-bn2") == 0 && v) {
            (void)parse_double_val(v, &cfg.max_bn2); i++;
        } else if (strcmp(a, "--max-depth-gap-pp") == 0 && v) {
            (void)parse_double_val(v, &cfg.max_depth_gap_pp); i++;
        } else if (strcmp(a, "--seed") == 0 && v) {
            (void)parse_u64(v, &cfg.seed); i++;
        } else if (strcmp(a, "--dir") == 0 && v) {
            snprintf(dir_buf, sizeof(dir_buf), "%s", v); i++;
        }
    }

    printf("=== WuBu KV Recall test suite ===\n");
    test_config_and_gate();
    test_attention();
    test_page_integrity();
    bool pager_bench_ok = test_pager_needle_bench();

    if (dir_buf[0]) {
        snprintf(cfg.dir_path, sizeof(cfg.dir_path), "%s", dir_buf);
        (void)rm_rf(cfg.dir_path);
        (void)mkdir(cfg.dir_path, 0755);
    } else {
        make_test_dir(cfg.dir_path, sizeof(cfg.dir_path), "run");
    }

    WuBuKvRecallReport rep;
    memset(&rep, 0, sizeof(rep));
    test_benchmark(&cfg, &rep);

    bool passed = (g_fail == 0);

    if (gate_mode || json_out) {
        FILE *out = stdout;
        printf("KV_RECALL_GATE_JSON ");
        emit_json(stdout, &cfg, &rep, pager_bench_ok, passed);
        if (json_out) {
            out = fopen(json_out, "w");
            if (out) {
                emit_json(out, &cfg, &rep, pager_bench_ok, passed);
                fclose(out);
            } else {
                fprintf(stderr, "FAIL: cannot write %s\n", json_out);
                g_fail++;
            }
        }
        (void)out;
    }

    (void)rm_rf(cfg.dir_path);
    printf("=== Summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
