/*
 * test_wubu_hive_store.c -- Deterministic 100,000-slot gate for the live
 * WuBuHiveStore (include/wubu_hive.h):
 *   - address-sorted block index + binary-search drop (fast) vs linear scan
 *   - geometric block growth up to max_block_cap
 *   - broadword skipfield iteration in wubu_hive_next
 *   - wubu_hive_clear_with destructor teardown + wubu_hive_validate invariants
 *   - stable addresses and per-slot generation counters across drops/reuse
 *
 * Also measures drop latency for the linear (control) and fast stores at the
 * same 100,000-slot count and fails closed unless the fast path is >= 2x lower.
 */
#define _POSIX_C_SOURCE 200809L

#include "wubu_hive.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N_SLOTS 100000u
#define ELEM_SIZE 16u
#define MAX_BLOCK_CAP 1024u

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

static double now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

typedef struct {
    size_t count;
} ClearCtx;

static void count_live_cb(void *elem, void *ctx)
{
    (void)elem;
    ClearCtx *c = (ClearCtx *)ctx;
    c->count++;
}

static uint32_t xorshift32(uint32_t *s)
{
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}

typedef struct {
    void  *p;
    size_t i;
} PtrIdx;

static int cmp_ptr(const void *a, const void *b)
{
    uintptr_t pa = (uintptr_t)*(void *const *)a;
    uintptr_t pb = (uintptr_t)*(void *const *)b;
    return (pa > pb) - (pa < pb);
}

static int cmp_ptr_idx(const void *a, const void *b)
{
    uintptr_t pa = (uintptr_t)((const PtrIdx *)a)->p;
    uintptr_t pb = (uintptr_t)((const PtrIdx *)b)->p;
    return (pa > pb) - (pa < pb);
}

/* Exercise emit / reverse + random drop / reuse / iteration / validate. */
static void exercise(bool fast)
{
    WuBuHiveStore h;
    CHECK(wubu_hive_store_init_ex(&h, ELEM_SIZE, 8u, MAX_BLOCK_CAP, fast) == 0,
          "init_ex(fast=%d) failed", (int)fast);
    CHECK(wubu_hive_validate(&h) == 0, "validate(empty, fast=%d)=%d", (int)fast,
          wubu_hive_validate(&h));

    void **ptrs = (void **)calloc(N_SLOTS, sizeof(void *));
    uint8_t *dropped = (uint8_t *)calloc(N_SLOTS, 1u);
    uint32_t *gens = (uint32_t *)calloc(N_SLOTS, sizeof(uint32_t));
    CHECK(ptrs && dropped && gens, "allocation failed");
    if (!ptrs || !dropped || !gens) return;

    memset(dropped, 0, N_SLOTS);
    /* marker recorded so we can detect moved/overwritten survivors */
    uint64_t *markers = (uint64_t *)calloc(N_SLOTS, sizeof(uint64_t));
    CHECK(markers != NULL, "marker allocation failed");
    if (!markers) return;

    size_t emitted = 0;
    for (size_t i = 0; i < N_SLOTS; i++) {
        unsigned char *slot = (unsigned char *)wubu_hive_emit(&h);
        if (!slot) break;
        ptrs[i] = slot;
        markers[i] = (uint64_t)i * 2654435761ull + 12345ull;
        memcpy(slot, &markers[i], sizeof(uint64_t));
        gens[i] = wubu_hive_slot_gen(&h, slot);
        emitted++;
    }
    CHECK(emitted == N_SLOTS, "emit %zu != %u", emitted, N_SLOTS);
    CHECK(wubu_hive_validate(&h) == 0, "validate(full, fast=%d)=%d", (int)fast,
          wubu_hive_validate(&h));

    /* Unique addresses (kept sorted for O(log N) reuse lookup below). */
    PtrIdx *sorted = (PtrIdx *)calloc(N_SLOTS, sizeof(PtrIdx));
    CHECK(sorted != NULL, "sorted allocation failed");
    if (!sorted) return;
    for (size_t i = 0; i < N_SLOTS; i++) { sorted[i].p = ptrs[i]; sorted[i].i = i; }
    qsort(sorted, N_SLOTS, sizeof(PtrIdx), cmp_ptr_idx);
    size_t dup = 0;
    for (size_t i = 1; i < N_SLOTS; i++) if (sorted[i].p == sorted[i - 1].p) dup++;
    CHECK(dup == 0, "duplicate emitted addresses=%zu", dup);

    /* Reverse drops of the upper half. */
    for (size_t i = N_SLOTS; i-- > N_SLOTS / 2u; ) {
        int rc = wubu_hive_drop(&h, ptrs[i]);
        if (rc != 0) { CHECK(rc == 0, "reverse drop i=%zu rc=%d", i, rc); break; }
        dropped[i] = 1u;
        CHECK(wubu_hive_slot_gen(&h, ptrs[i]) == gens[i],
              "generation changed by drop i=%zu", i);
    }
    CHECK(wubu_hive_validate(&h) == 0, "validate(reverse, fast=%d)=%d", (int)fast,
          wubu_hive_validate(&h));
    CHECK(h.total_live == N_SLOTS / 2u, "total_live=%zu after reverse drops",
          h.total_live);

    /* Deterministic pseudo-random drops of a quarter of the remaining slots. */
    uint32_t rng = 0x9E3779B9u;
    size_t target = N_SLOTS / 4u;
    size_t did = 0;
    size_t guard = 0;
    while (did < target && guard < N_SLOTS * 8u) {
        guard++;
        size_t idx = (size_t)(xorshift32(&rng) % (N_SLOTS / 2u));
        if (dropped[idx]) continue;
        int rc = wubu_hive_drop(&h, ptrs[idx]);
        if (rc != 0) { CHECK(rc == 0, "random drop idx=%zu rc=%d", idx, rc); break; }
        dropped[idx] = 1u;
        did++;
    }
    CHECK(did == target, "random drops did=%zu target=%zu", did, target);
    CHECK(wubu_hive_validate(&h) == 0, "validate(random, fast=%d)=%d", (int)fast,
          wubu_hive_validate(&h));
    CHECK(wubu_hive_slot_gen(&h, ptrs[N_SLOTS / 2u - 1u]) == gens[N_SLOTS / 2u - 1u],
          "survivor generation changed");

    /* Address stability: surviving markers still in place, addresses unchanged. */
    size_t survivors = 0;
    for (size_t i = 0; i < N_SLOTS; i++) {
        if (dropped[i]) continue;
        survivors++;
        uint64_t m = 0;
        memcpy(&m, ptrs[i], sizeof(uint64_t));
        if (m != markers[i]) {
            CHECK(m == markers[i], "survivor marker moved i=%zu", i);
            break;
        }
        if (wubu_hive_slot_gen(&h, ptrs[i]) != gens[i]) {
            CHECK(0, "survivor generation changed i=%zu", i);
            break;
        }
    }
    CHECK(survivors == h.total_live, "survivors=%zu total_live=%zu", survivors, h.total_live);

    /* Broadword iteration visits exactly the survivors at their stable addresses. */
    void **iterated = (void **)calloc(survivors ? survivors : 1u, sizeof(void *));
    size_t n_iter = 0;
    WuBuHiveIter it;
    for (void *p = wubu_hive_first(&h, &it); p; p = wubu_hive_next(&h, &it)) {
        if (n_iter < survivors) iterated[n_iter] = p;
        n_iter++;
    }
    CHECK(n_iter == survivors, "iterated=%zu survivors=%zu", n_iter, survivors);
    qsort(iterated, survivors, sizeof(void *), cmp_ptr);
    void **expected = (void **)calloc(survivors ? survivors : 1u, sizeof(void *));
    CHECK(expected != NULL, "expected allocation failed");
    size_t ne = 0;
    for (size_t i = 0; i < N_SLOTS; i++) if (!dropped[i]) expected[ne++] = ptrs[i];
    qsort(expected, ne, sizeof(void *), cmp_ptr);
    size_t bad_addr = 0;
    for (size_t k = 0; k < ne; k++) if (iterated[k] != expected[k]) bad_addr++;
    CHECK(bad_addr == 0, "iterated addresses differ from emitted addresses: %zu", bad_addr);
    free(expected);
    free(iterated);

    /* Reuse: emit recycles freed slots (bumping the generation) or grows the
     * current block into a fresh slot; either way validate stays clean. */
    size_t reused = 0;
    size_t fresh = 0;
    for (size_t k = 0; k < N_SLOTS / 10u; k++) {
        unsigned char *slot = (unsigned char *)wubu_hive_emit(&h);
        if (!slot) { CHECK(0, "reuse emit %zu failed", k); break; }
        /* binary search the original stable pool for this address */
        size_t lo = 0, hi = N_SLOTS;
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2u;
            if ((uintptr_t)sorted[mid].p < (uintptr_t)slot) lo = mid + 1u;
            else hi = mid;
        }
        if (lo >= N_SLOTS || sorted[lo].p != (void *)slot) {
            /* fresh bump slot in the current block: first generation */
            if (wubu_hive_slot_gen(&h, slot) != 1u) {
                CHECK(0, "fresh slot generation=%u", wubu_hive_slot_gen(&h, slot));
                break;
            }
            fresh++;
            continue;
        }
        size_t idx = sorted[lo].i;
        if (!dropped[idx]) { CHECK(0, "reused slot %zu was not dropped", idx); break; }
        if (wubu_hive_slot_gen(&h, slot) <= gens[idx]) {
            CHECK(0, "generation did not increase on reuse idx=%zu", idx);
            break;
        }
        dropped[idx] = 0u;
        gens[idx] = wubu_hive_slot_gen(&h, slot);
        reused++;
    }
    CHECK(reused + fresh == N_SLOTS / 10u, "reused=%zu fresh=%zu", reused, fresh);
    CHECK(reused > 0u, "no freed slot was recycled (reused=0 fresh=%zu)", fresh);
    CHECK(wubu_hive_validate(&h) == 0, "validate(reuse, fast=%d)=%d", (int)fast,
          wubu_hive_validate(&h));

    /* Destructor teardown visits every live element exactly once. */
    size_t expect_live = h.total_live;
    ClearCtx cctx = { 0 };
    wubu_hive_clear_with(&h, count_live_cb, &cctx);
    CHECK(cctx.count == expect_live, "clear_with visited=%zu live=%zu", cctx.count, expect_live);
    CHECK(wubu_hive_validate(&h) == 0, "validate(cleared)=%d", wubu_hive_validate(&h));
    CHECK(h.total_live == 0 && h.num_blocks == 0, "store not empty after clear_with");

    free(markers);
    free(sorted);
    free(gens);
    free(dropped);
    free(ptrs);
}

/* Measure the full drop pass over N_SLOTS at the same slot count. */
static double measure_drop_ns(bool fast)
{
    WuBuHiveStore h;
    if (wubu_hive_store_init_ex(&h, ELEM_SIZE, 8u, MAX_BLOCK_CAP, fast) != 0) return -1.0;
    void **ptrs = (void **)calloc(N_SLOTS, sizeof(void *));
    if (!ptrs) return -1.0;
    for (size_t i = 0; i < N_SLOTS; i++) {
        ptrs[i] = wubu_hive_emit(&h);
        if (!ptrs[i]) { free(ptrs); wubu_hive_clear_with(&h, NULL, NULL); return -1.0; }
    }
    double t0 = now_ns();
    for (size_t i = N_SLOTS; i-- > 0; ) (void)wubu_hive_drop(&h, ptrs[i]);
    double dt = now_ns() - t0;
    free(ptrs);
    wubu_hive_clear_with(&h, NULL, NULL);
    return dt / (double)N_SLOTS;
}

int main(void)
{
    exercise(false);
    exercise(true);

    double best_lin = 1e18, best_fast = 1e18;
    for (int r = 0; r < 3; r++) {
        double lin = measure_drop_ns(false);
        double fast = measure_drop_ns(true);
        if (lin > 0.0 && lin < best_lin) best_lin = lin;
        if (fast > 0.0 && fast < best_fast) best_fast = fast;
    }
    printf("METRIC hive_drop_linear_ns %.4f\n", best_lin);
    printf("METRIC hive_drop_fast_ns %.4f\n", best_fast);
    if (best_fast > 0.0)
        printf("METRIC hive_drop_speedup %.4f\n", best_lin / best_fast);
    CHECK(best_lin > 0.0 && best_fast > 0.0, "drop benchmark failed");
    CHECK(best_fast * 2.0 <= best_lin,
          "fast drop not >=2x lower: linear=%.4f ns fast=%.4f ns", best_lin, best_fast);

    printf("test_wubu_hive_store: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}