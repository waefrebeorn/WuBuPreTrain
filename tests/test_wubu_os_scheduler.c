/*
 * test_wubu_os_scheduler.c -- Regression tests for WuBuOS worker routing.
 *
 * Confirmed weakness: the affinity policy hashed only (op, arg_a, arg_b) and
 * took the raw FNV low bits modulo the worker count. Syscalls that differed
 * only in arg_u64 or expression text collapsed onto one worker, so the
 * affinity smoke workload failed the fairness gate (skew 0.65625 vs 0.05).
 */
#include "wubu_os.h"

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
    snprintf(buf, cap, "/tmp/wubuos_sched_test_%ld_%s", (long)getpid(), tag);
    (void)rm_rf(buf);
    (void)mkdir(buf, 0755);
}

static void sched_cfg(WuBuOSConfig *cfg, const char *dir)
{
    wubu_os_default_config(cfg);
    snprintf(cfg->kv_dir, sizeof(cfg->kv_dir), "%s", dir);
    cfg->queue_depth = 16u;
    cfg->workers = 4u;
    cfg->kv_d_model = 8u;
    cfg->kv_page_tokens = 8u;
    cfg->kv_ram_pages = 4u;
    cfg->kv_max_ctx = 128u;
    cfg->kv_max_gen = 128u;
    cfg->kv_output_ring = 64u;
    cfg->kv_budget_bytes = 4u * 1024u * 1024u;
}

static void test_affinity_fairness(void)
{
    printf("[Test 1] affinity routing stays inside the fairness gate\n");
    static const uint32_t worker_counts[] = { 2u, 4u, 8u };
    for (size_t i = 0u; i < sizeof(worker_counts) / sizeof(worker_counts[0]); i++) {
        char dir[512];
        make_test_dir(dir, sizeof(dir), "affinity");
        WuBuOSConfig cfg;
        sched_cfg(&cfg, dir);
        cfg.workers = worker_counts[i];
        cfg.policy = WUBU_OS_POLICY_AFFINITY;
        WuBuOS os;
        CHECK(wubu_os_init(&os, &cfg) == WUBU_OS_OK, "affinity init workers=%u",
              cfg.workers);
        WuBuOSSmokeReport rep;
        int rc = wubu_os_smoke(&os, 1024u, &rep);
        WuBuOSStats st;
        wubu_os_stats(&os, &st);
        CHECK(rc == WUBU_OS_OK && rep.ok,
              "affinity smoke passes at default gate workers=%u (skew=%.6f)",
              cfg.workers, rep.fairness_skew);
        CHECK(rep.fairness_skew <= cfg.max_fairness_skew,
              "affinity skew %.6f <= %.6f workers=%u",
              rep.fairness_skew, cfg.max_fairness_skew, cfg.workers);
        CHECK(rep.avg_dispatch_us <= cfg.max_dispatch_us,
              "affinity dispatch %.4f us <= %.2f us workers=%u",
              rep.avg_dispatch_us, cfg.max_dispatch_us, cfg.workers);
        CHECK(st.max_worker_share <= (1.0 / (double)cfg.workers) + cfg.max_fairness_skew,
              "affinity max share %.6f bounded workers=%u",
              st.max_worker_share, cfg.workers);
        wubu_os_destroy(&os);
        (void)rm_rf(dir);
    }
}

static void test_affinity_determinism(void)
{
    printf("[Test 2] affinity routing is deterministic and policy-invariant\n");
    uint64_t digests[3] = { 0u, 0u, 0u };
    double skews[3] = { 0.0, 0.0, 0.0 };
    static const uint32_t policies[3] = {
        WUBU_OS_POLICY_ROUND_ROBIN,
        WUBU_OS_POLICY_LEAST_LOADED,
        WUBU_OS_POLICY_AFFINITY
    };
    for (int p = 0; p < 3; p++) {
        char dir[512];
        make_test_dir(dir, sizeof(dir), "policy");
        WuBuOSConfig cfg;
        sched_cfg(&cfg, dir);
        cfg.policy = policies[p];
        WuBuOS os;
        CHECK(wubu_os_init(&os, &cfg) == WUBU_OS_OK, "policy init %s",
              wubu_os_policy_name(policies[p]));
        WuBuOSSmokeReport rep;
        int rc = wubu_os_smoke(&os, 512u, &rep);
        CHECK(rc == WUBU_OS_OK && rep.ok, "policy %s smoke passes",
              wubu_os_policy_name(policies[p]));
        digests[p] = rep.result_digest;
        skews[p] = rep.fairness_skew;
        wubu_os_destroy(&os);
        (void)rm_rf(dir);
    }
    CHECK(digests[0] == digests[1] && digests[1] == digests[2],
          "policies produce identical results (%016llx/%016llx/%016llx)",
          (unsigned long long)digests[0], (unsigned long long)digests[1],
          (unsigned long long)digests[2]);
    CHECK(skews[0] <= 0.05 && skews[1] <= 0.05 && skews[2] <= 0.05,
          "all policies fair (rr=%.6f ll=%.6f aff=%.6f)",
          skews[0], skews[1], skews[2]);
}

static void test_kv_error_classification(void)
{
    printf("[Test 3] CRC corruption stays distinguishable from generic KV errors\n");
    char dir[512];
    make_test_dir(dir, sizeof(dir), "kverr");
    WuBuOSConfig cfg;
    sched_cfg(&cfg, dir);
    cfg.kv_d_model = 8u;
    cfg.kv_page_tokens = 4u;
    cfg.kv_max_ctx = 64u;
    cfg.kv_max_gen = 64u;
    cfg.kv_output_ring = 32u;
    cfg.kv_recover = false;

    WuBuOS os;
    CHECK(wubu_os_init(&os, &cfg) == WUBU_OS_OK, "kv error init");
    for (uint32_t i = 0u; i < 8u; i++) {
        CHECK(wubu_os_kv_store(&os, 0u, i, NULL) == WUBU_OS_OK, "kv store %u", i);
    }
    CHECK(wubu_kvfs_pager_flush(&os.pager) == 0, "kv flush");
    CHECK(wubu_kvfs_pager_compact(&os.pager) == 0, "kv compact");

    char path[1024];
    snprintf(path, sizeof(path), "%s/page_L%04u_P%08u.wkvp", cfg.kv_dir, 0u, 0u);
    int fd = open(path, O_RDWR);
    CHECK(fd >= 0, "open page file for corruption");
    if (fd >= 0) {
        uint8_t b = 0u;
        (void)pread(fd, &b, 1u, 96);
        b ^= 0xFFu;
        (void)pwrite(fd, &b, 1u, 96);
        (void)close(fd);
    }
    CHECK(wubu_kvfs_pager_compact(&os.pager) == 0, "compact after corruption");

    uint64_t ck = 0u;
    int crc_rc = wubu_os_kv_fetch(&os, 0u, 0u, &ck);
    CHECK(crc_rc == WUBU_OS_ECRC, "corrupted page rejected with ECRC (rc=%d)", crc_rc);

    int oob_rc = wubu_os_kv_fetch(&os, 0u, 9999u, &ck);
    CHECK(oob_rc == WUBU_OS_EIO,
          "out-of-range page is EIO, not stale ECRC (rc=%d)", oob_rc);

    wubu_os_destroy(&os);
    (void)rm_rf(dir);
}

int main(void)
{
    test_affinity_fairness();
    test_affinity_determinism();
    test_kv_error_classification();

    printf("\nwubuos scheduler tests: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
