/*
 * test_rl_curriculum_pairs.c -- D12 bidirectional pair-integrity regression.
 *
 * The D12 family promises forward/reverse pairs sharing a pair_id.  A dedupe
 * rejection or a single remaining slot must never emit a lone half-pair: the
 * reversal-curse training signal needs both directions of the same fact.
 */
#include "wubu_rl_curriculum.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

/* Count pair_ids in `items` that do not occur exactly twice (one forward,
 * one reverse).  Returns the number of malformed/missing pairs and writes the
 * total distinct pair_ids seen to *out_total. */
static int count_broken_pairs(const WuBuRlCurriculumItem *items, size_t n,
                              uint32_t *out_total)
{
    uint32_t total = 0u;
    int broken = 0;
    for (size_t i = 0u; i < n; i++) {
        if (items[i].family != WUBU_RL_CURRICULUM_D12) continue;
        if (items[i].pair_id[0] == '\0') { broken++; continue; }
        int seen = 0;
        for (size_t j = 0u; j < n; j++) {
            if (items[j].family != WUBU_RL_CURRICULUM_D12) continue;
            if (strcmp(items[j].pair_id, items[i].pair_id) == 0) seen++;
        }
        /* Only judge each distinct pair_id once (first occurrence). */
        int first = 1;
        for (size_t j = 0u; j < i; j++) {
            if (items[j].family == WUBU_RL_CURRICULUM_D12 &&
                strcmp(items[j].pair_id, items[i].pair_id) == 0) { first = 0; break; }
        }
        if (!first) continue;
        total++;
        if (seen != 2) { broken++; continue; }
        int fwd = 0, rev = 0;
        for (size_t j = 0u; j < n; j++) {
            if (items[j].family != WUBU_RL_CURRICULUM_D12) continue;
            if (strcmp(items[j].pair_id, items[i].pair_id) != 0) continue;
            if (items[j].reverse) rev++; else fwd++;
        }
        if (fwd != 1 || rev != 1) broken++;
    }
    if (out_total) *out_total = total;
    return broken;
}

static void test_pair_matrix(void)
{
    printf("[Pairs 1] complete forward/reverse pairs across config matrix\n");
    static const uint64_t seeds[] = { 1u, 3u, 7u, 11u, 42u };
    static const uint32_t vmaxes[] = { 3u, 5u, 7u, 9u };
    static const uint32_t ns[] = { 12u, 24u, 36u, 48u, 60u, 96u };
    static const uint32_t masks[] = { 4u, 7u };

    WuBuRlCurriculumItem items[WUBU_RL_CURRICULUM_ITEMS_MAX];
    uint32_t ok_builds = 0u, d12_pairs = 0u;
    int broken_total = 0;
    int verify_ok = 1;

    for (size_t si = 0u; si < sizeof(seeds) / sizeof(seeds[0]); si++) {
        for (size_t vi = 0u; vi < sizeof(vmaxes) / sizeof(vmaxes[0]); vi++) {
            for (size_t ni = 0u; ni < sizeof(ns) / sizeof(ns[0]); ni++) {
                for (size_t mi = 0u; mi < sizeof(masks) / sizeof(masks[0]); mi++) {
                    WuBuRlCurriculumCfg cfg;
                    wubu_rl_curriculum_default_cfg(&cfg);
                    cfg.seed = seeds[si];
                    cfg.value_max = vmaxes[vi];
                    cfg.n_items = ns[ni];
                    cfg.family_mask = masks[mi];
                    size_t n = 0u;
                    int rc = wubu_rl_curriculum_build(&cfg, items,
                                                      sizeof(items) / sizeof(items[0]),
                                                      &n);
                    if (rc != 0) {
                        /* Exhausted prompt space is allowed to fail closed. */
                        uint32_t total = 0u;
                        int broken = count_broken_pairs(items, n, &total);
                        if (broken != 0) broken_total += broken;
                        continue;
                    }
                    ok_builds++;
                    uint32_t total = 0u;
                    int broken = count_broken_pairs(items, n, &total);
                    broken_total += broken;
                    d12_pairs += total;
                    for (size_t i = 0u; i < n; i++) {
                        if (wubu_rl_curriculum_verify(&items[i], items[i].expected) != 0)
                            verify_ok = 0;
                    }
                }
            }
        }
    }
    CHECK(ok_builds >= 200u, "matrix exercised successful builds (%u)", ok_builds);
    CHECK(broken_total == 0, "no unpaired D12 half-pairs across matrix (%d broken)",
          broken_total);
    CHECK(d12_pairs > 0u, "matrix covered D12 pairs (%u pairs)", d12_pairs);
    CHECK(verify_ok, "every generated item verifies through wubu_sym_eval");
}

static void test_mixed_regression(void)
{
    printf("[Pairs 2] dedupe drift regression (seed=7 vmax=5 n=60 all)\n");
    WuBuRlCurriculumCfg cfg;
    wubu_rl_curriculum_default_cfg(&cfg);
    cfg.seed = 7u;
    cfg.value_max = 5u;
    cfg.n_items = 60u;
    cfg.family_mask = 7u;
    WuBuRlCurriculumItem items[60];
    size_t n = 0u;
    CHECK(wubu_rl_curriculum_build(&cfg, items, 60u, &n) == 0,
          "regression config builds");
    uint32_t total = 0u;
    int broken = count_broken_pairs(items, n, &total);
    CHECK(n == 60u, "requested count honoured (%zu)", n);
    CHECK(total > 0u, "regression config contains D12 pairs (%u)", total);
    CHECK(broken == 0, "no lone D12 half-pair after dedupe drift (%d)", broken);
}

static void test_d12_only_odd_fails_closed(void)
{
    printf("[Pairs 3] D12-only odd target fails closed (no half-pair)\n");
    static const uint32_t odd_ns[] = { 3u, 5u, 7u };
    for (size_t k = 0u; k < sizeof(odd_ns) / sizeof(odd_ns[0]); k++) {
        WuBuRlCurriculumCfg cfg;
        wubu_rl_curriculum_default_cfg(&cfg);
        cfg.seed = 123u;
        cfg.value_max = 9u;
        cfg.n_items = odd_ns[k];
        cfg.family_mask = WUBU_RL_CURRICULUM_FAMILY_BIT(WUBU_RL_CURRICULUM_D12);
        WuBuRlCurriculumItem items[16];
        size_t n = 0u;
        int rc = wubu_rl_curriculum_build(&cfg, items, 16u, &n);
        uint32_t total = 0u;
        int broken = count_broken_pairs(items, n, &total);
        CHECK(rc != 0, "odd D12-only target %u fails closed (rc=%d)",
              odd_ns[k], rc);
        CHECK(n < odd_ns[k], "no lone half-pair emitted (n=%zu < %u)",
              n, odd_ns[k]);
        CHECK(broken == 0, "emitted D12 items still pair-complete (%d)", broken);
    }
}

static void test_d12_only_even_complete(void)
{
    printf("[Pairs 4] D12-only even target yields complete pairs\n");
    WuBuRlCurriculumCfg cfg;
    wubu_rl_curriculum_default_cfg(&cfg);
    cfg.seed = 456u;
    cfg.value_max = 9u;
    cfg.n_items = 8u;
    cfg.family_mask = WUBU_RL_CURRICULUM_FAMILY_BIT(WUBU_RL_CURRICULUM_D12);
    WuBuRlCurriculumItem items[8];
    size_t n = 0u;
    CHECK(wubu_rl_curriculum_build(&cfg, items, 8u, &n) == 0,
          "even D12-only target builds");
    uint32_t total = 0u;
    int broken = count_broken_pairs(items, n, &total);
    CHECK(n == 8u && total == 4u, "four complete pairs (%zu items, %u pairs)",
          n, total);
    CHECK(broken == 0, "no broken pairs (%d)", broken);
}

int main(void)
{
    printf("=== WuBu RL curriculum D12 pair-integrity tests ===\n");
    test_pair_matrix();
    test_mixed_regression();
    test_d12_only_odd_fails_closed();
    test_d12_only_even_complete();
    printf("=== Summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
