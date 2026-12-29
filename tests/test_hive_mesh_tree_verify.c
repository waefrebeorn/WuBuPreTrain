/*
 * test_hive_mesh_tree_verify.c -- exact-parity oracle and hot-path benchmark
 * for the speculative draft-verify tree in wubu_hive_mesh.
 *
 * The reference implementation below is the original O(nodes) full rescan per
 * hop. The library implementation indexes the child adjacency once per verify
 * call (O(nodes)) and then visits only the children of the current node. This
 * test proves identical RNG draw order / token streams / statistics between
 * the two, and measures the throughput delta of the indexed verifier.
 */
#define _POSIX_C_SOURCE 200809L

#include "wubu_hive_mesh.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static double splitmix_unit(uint64_t *s)
{
    return (double)(splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
}

/* ------------------------------------------------------------------------- *
 * Pre-change reference verifier: rescans every node at every hop.
 * ------------------------------------------------------------------------- */

static int ref_emit_bonus(const double *bonus_probs, uint32_t bonus_vocab,
                          WuBuMeshRng *rng, uint32_t *out_tokens,
                          uint32_t out_cap, uint32_t *emitted,
                          WuBuMeshSpecStats *stats)
{
    if (*emitted >= out_cap) return 0;
    if (!bonus_probs || bonus_vocab == 0u) return 0;
    uint32_t bt = 0u;
    if (wubu_mesh_spec_sample_distribution(bonus_probs, bonus_vocab, rng,
                                           &bt) != 0) {
        bt = 0u;
    }
    out_tokens[(*emitted)++] = bt;
    stats->bonus_tokens++;
    return 1;
}

static int ref_verify_root(const WuBuMeshSpecTree *tree, uint32_t root,
                           WuBuMeshRng *rng, double eps,
                           const double *bonus_probs, uint32_t bonus_vocab,
                           uint32_t *out_tokens, uint32_t out_cap,
                           uint32_t *out_emitted, WuBuMeshSpecStats *stats)
{
    uint32_t current = root;
    uint32_t hops = 0u;
    uint32_t hop_limit = tree->count + 1u;
    for (;;) {
        if (*out_emitted >= out_cap) break;
        if (++hops > hop_limit) return -1;
        uint32_t n_children = 0u;
        double qsum = 0.0;
        double psum = 0.0;
        for (uint32_t i = 0u; i < tree->count; i++) {
            const WuBuMeshSpecNode *n = &tree->nodes[i];
            if (n->parent != current) continue;
            if (n->depth != tree->nodes[current].depth + 1u) return -1;
            n_children++;
            qsum += n->draft_prob;
            psum += n->target_prob;
            if (!isfinite(qsum) || !isfinite(psum)) return -1;
        }
        if (n_children == 0u) {
            ref_emit_bonus(bonus_probs, bonus_vocab, rng, out_tokens, out_cap,
                           out_emitted, stats);
            break;
        }
        if (qsum <= eps) {
            ref_emit_bonus(bonus_probs, bonus_vocab, rng, out_tokens, out_cap,
                           out_emitted, stats);
            break;
        }
        double p_other = 1.0 - psum;
        if (!isfinite(p_other)) return -1;
        if (p_other < 0.0) p_other = 0.0;
        double s_accept = 0.0;
        double resid_total = p_other;
        for (uint32_t i = 0u; i < tree->count; i++) {
            const WuBuMeshSpecNode *n = &tree->nodes[i];
            if (n->parent != current) continue;
            double qn = n->draft_prob / qsum;
            double p = n->target_prob;
            s_accept += (p < qn) ? p : qn;
            resid_total += (p > qn) ? (p - qn) : 0.0;
        }
        if (!isfinite(s_accept) || !isfinite(resid_total)) return -1;
        if (s_accept < 0.0) s_accept = 0.0;
        if (s_accept > 1.0) s_accept = 1.0;
        if (resid_total < 0.0) resid_total = 0.0;
        if (resid_total > 1.0) resid_total = 1.0;
        stats->verified_nodes += n_children;

        double u = wubu_mesh_rng_uniform(rng);
        if (u < s_accept && s_accept > eps) {
            double r = wubu_mesh_rng_uniform(rng) * s_accept;
            double acc = 0.0;
            uint32_t chosen = UINT32_MAX;
            uint32_t last_pos = UINT32_MAX;
            for (uint32_t i = 0u; i < tree->count; i++) {
                const WuBuMeshSpecNode *n = &tree->nodes[i];
                if (n->parent != current) continue;
                double qn = n->draft_prob / qsum;
                double p = n->target_prob;
                double w = (p < qn) ? p : qn;
                if (w <= 0.0) continue;
                last_pos = i;
                acc += w;
                if (chosen == UINT32_MAX && r < acc) chosen = i;
            }
            if (chosen == UINT32_MAX) chosen = last_pos;
            if (chosen == UINT32_MAX) break;
            out_tokens[(*out_emitted)++] = tree->nodes[chosen].token;
            stats->accepted_nodes++;
            current = chosen;
            continue;
        }
        if (resid_total > eps) {
            double r = wubu_mesh_rng_uniform(rng) * resid_total;
            double acc = 0.0;
            uint32_t chosen = UINT32_MAX;
            for (uint32_t i = 0u; i < tree->count; i++) {
                const WuBuMeshSpecNode *n = &tree->nodes[i];
                if (n->parent != current) continue;
                double qn = n->draft_prob / qsum;
                double p = n->target_prob;
                double w = (p > qn) ? (p - qn) : 0.0;
                if (w <= 0.0) continue;
                acc += w;
                if (chosen == UINT32_MAX && r < acc) chosen = i;
            }
            if (chosen != UINT32_MAX) {
                out_tokens[(*out_emitted)++] = tree->nodes[chosen].token;
            } else {
                ref_emit_bonus(bonus_probs, bonus_vocab, rng, out_tokens,
                               out_cap, out_emitted, stats);
            }
        } else {
            ref_emit_bonus(bonus_probs, bonus_vocab, rng, out_tokens, out_cap,
                           out_emitted, stats);
        }
        stats->rejected_rounds++;
        break;
    }
    return 0;
}

static int ref_verify_tree(const WuBuMeshSpecTree *tree, uint32_t root,
                           WuBuMeshRng *rng, double eps,
                           const double *bonus_probs, uint32_t bonus_vocab,
                           uint32_t *out_tokens, uint32_t out_cap,
                           uint32_t *out_len, WuBuMeshSpecStats *stats)
{
    if (!tree || !tree->nodes || !rng || !out_tokens || !out_len || !stats ||
        !isfinite(eps) || eps <= 0.0) return -1;
    if (tree->count == 0u) return -1;
    for (uint32_t i = 0u; i < tree->count; i++) {
        const WuBuMeshSpecNode *n = &tree->nodes[i];
        if (!isfinite(n->draft_prob) || !isfinite(n->target_prob) ||
            n->draft_prob < 0.0 || n->target_prob < 0.0) return -1;
        if (n->depth > tree->depth) return -1;
        if (n->parent == UINT32_MAX) {
            if (n->depth != 0u) return -1;
        } else {
            if (n->parent >= tree->count || n->parent >= i) return -1;
            if (tree->nodes[n->parent].depth + 1u != n->depth) return -1;
        }
    }
    uint32_t emitted = 0u;
    if (root == UINT32_MAX) {
        uint32_t n_roots = 0u;
        for (uint32_t i = 0u; i < tree->count; i++) {
            if (tree->nodes[i].parent != UINT32_MAX) continue;
            n_roots++;
            int rc = ref_verify_root(tree, i, rng, eps, bonus_probs,
                                     bonus_vocab, out_tokens, out_cap,
                                     &emitted, stats);
            if (rc != 0) return rc;
        }
        if (n_roots == 0u) return -1;
    } else {
        if (root >= tree->count) return -1;
        int rc = ref_verify_root(tree, root, rng, eps, bonus_probs,
                                 bonus_vocab, out_tokens, out_cap, &emitted,
                                 stats);
        if (rc != 0) return rc;
    }
    *out_len = emitted;
    stats->rounds++;
    stats->emitted_tokens += emitted;
    uint64_t denom = stats->accepted_nodes + stats->rejected_rounds;
    stats->acceptance_rate = (denom > 0u)
        ? (double)stats->accepted_nodes / (double)denom : 0.0;
    stats->expected_tokens_per_round =
        (stats->expected_tokens_per_round * (double)(stats->rounds - 1u) +
         (double)emitted) / (double)stats->rounds;
    return 0;
}

/* ------------------------------------------------------------------------- *
 * Deterministic random draft tree builder
 * ------------------------------------------------------------------------- */

static uint32_t tree_capacity_for(uint32_t branch, uint32_t depth)
{
    uint32_t cap = 0u;
    uint32_t level = 1u;
    for (uint32_t d = 0u; d <= depth; d++) {
        cap += level;
        if (d < depth) level *= branch;
    }
    return cap;
}

static void build_full_tree(WuBuMeshSpecTree *tree, uint32_t branch,
                            uint32_t depth, uint64_t seed)
{
    uint32_t cap = tree_capacity_for(branch, depth);
    if (wubu_mesh_spec_tree_init(tree, cap, branch, depth) != 0) return;
    (void)wubu_mesh_spec_tree_add_node(tree, UINT32_MAX, 0u, 0.0, 0.0);

    uint32_t frontier[1024];
    uint32_t frontier_n = 1u;
    frontier[0] = 0u;
    uint64_t s = seed;
    for (uint32_t d = 0u; d < depth; d++) {
        uint32_t next[1024];
        uint32_t next_n = 0u;
        for (uint32_t f = 0u; f < frontier_n; f++) {
            double wq[16], wp[16];
            double sq = 0.0, sp = 0.0;
            for (uint32_t c = 0u; c < branch; c++) {
                wq[c] = 0.05 + splitmix_unit(&s);
                wp[c] = 0.05 + splitmix_unit(&s);
                sq += wq[c];
                sp += wp[c];
            }
            for (uint32_t c = 0u; c < branch; c++) {
                double q = wq[c] / sq;
                double p = 0.85 * wp[c] / sp;
                int idx = wubu_mesh_spec_tree_add_node(tree, frontier[f], c, q, p);
                next[next_n++] = (uint32_t)idx;
            }
        }
        memcpy(frontier, next, (size_t)next_n * sizeof(uint32_t));
        frontier_n = next_n;
    }
}

static void build_two_root_tree(WuBuMeshSpecTree *tree, uint32_t branch,
                                uint32_t depth, uint64_t seed)
{
    uint32_t cap = 2u * tree_capacity_for(branch, depth);
    if (wubu_mesh_spec_tree_init(tree, cap, branch, depth) != 0) return;
    uint64_t s = seed;
    uint32_t roots[2];
    for (uint32_t r = 0u; r < 2u; r++) {
        roots[r] = (uint32_t)wubu_mesh_spec_tree_add_node(tree, UINT32_MAX, r,
                                                          0.0, 0.0);
        double wq[16], wp[16];
        double sq = 0.0, sp = 0.0;
        for (uint32_t c = 0u; c < branch; c++) {
            wq[c] = 0.05 + splitmix_unit(&s);
            wp[c] = 0.05 + splitmix_unit(&s);
            sq += wq[c];
            sp += wp[c];
        }
        for (uint32_t c = 0u; c < branch; c++) {
            (void)wubu_mesh_spec_tree_add_node(tree, roots[r], c, wq[c] / sq,
                                               0.85 * wp[c] / sp);
        }
        (void)depth;
    }
}

static uint64_t hash_tokens(uint64_t h, const uint32_t *tok, uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) {
        h ^= (uint64_t)tok[i];
        h *= UINT64_C(1099511628211);
    }
    return h;
}

/* ------------------------------------------------------------------------- *
 * Tests
 * ------------------------------------------------------------------------- */

static void test_exact_parity_shape(uint32_t branch, uint32_t depth,
                                    uint64_t tree_seed, uint32_t rounds)
{
    WuBuMeshSpecTree tree;
    memset(&tree, 0, sizeof(tree));
    build_full_tree(&tree, branch, depth, tree_seed);
    CHECK(tree.count == tree_capacity_for(branch, depth),
          "shape %ux%u built (%u nodes)", branch, depth, tree.count);

    double bonus[4] = {0.25, 0.25, 0.25, 0.25};
    uint32_t toks_ref[8], toks_lib[8];
    uint32_t len_ref = 0u, len_lib = 0u;
    WuBuMeshRng rng_ref, rng_lib;
    wubu_mesh_rng_seed(&rng_ref, 0x5eed0000u + tree_seed);
    wubu_mesh_rng_seed(&rng_lib, 0x5eed0000u + tree_seed);
    WuBuMeshSpecStats st_ref, st_lib;
    memset(&st_ref, 0, sizeof(st_ref));
    memset(&st_lib, 0, sizeof(st_lib));

    uint64_t h_lib = UINT64_C(1469598103934665603);
    uint64_t h_ref = UINT64_C(1469598103934665603);
    uint32_t mismatches = 0u;
    for (uint32_t r = 0u; r < rounds; r++) {
        int rc_ref = ref_verify_tree(&tree, 0u, &rng_ref, 1e-12, bonus, 4u,
                                     toks_ref, 8u, &len_ref, &st_ref);
        int rc_lib = wubu_mesh_spec_verify_tree(&tree, 0u, &rng_lib, 1e-12,
                                                bonus, 4u, toks_lib, 8u,
                                                &len_lib, &st_lib);
        if (rc_ref != rc_lib || len_ref != len_lib) {
            mismatches++;
            break;
        }
        for (uint32_t k = 0u; k < len_ref; k++) {
            if (toks_ref[k] != toks_lib[k]) { mismatches++; break; }
        }
        h_ref = hash_tokens(h_ref, toks_ref, len_ref);
        h_lib = hash_tokens(h_lib, toks_lib, len_lib);
        if (mismatches) break;
    }
    CHECK(mismatches == 0u, "branch=%u depth=%u exact token-stream parity (%u mismatches)",
          branch, depth, mismatches);
    CHECK(h_ref == h_lib, "token stream hash parity (%llx vs %llx)",
          (unsigned long long)h_ref, (unsigned long long)h_lib);
    CHECK(st_ref.verified_nodes == st_lib.verified_nodes &&
          st_ref.accepted_nodes == st_lib.accepted_nodes &&
          st_ref.rejected_rounds == st_lib.rejected_rounds &&
          st_ref.bonus_tokens == st_lib.bonus_tokens &&
          st_ref.emitted_tokens == st_lib.emitted_tokens,
          "branch=%u depth=%u stats parity", branch, depth);
    CHECK(fabs(st_ref.acceptance_rate - st_lib.acceptance_rate) == 0.0,
          "acceptance_rate parity");
    CHECK(fabs(st_ref.expected_tokens_per_round -
               st_lib.expected_tokens_per_round) == 0.0,
          "expected_tokens_per_round parity");
    wubu_mesh_spec_tree_destroy(&tree);
}

static void test_multitree_seed_parity(void)
{
    /* Many seeds on the same shape must stay bit-identical. */
    WuBuMeshSpecTree tree;
    memset(&tree, 0, sizeof(tree));
    build_full_tree(&tree, 3u, 3u, 99u);
    double bonus[3] = {0.2, 0.3, 0.5};
    uint32_t mismatches = 0u;
    for (uint64_t seed = 1u; seed <= 64u; seed++) {
        WuBuMeshRng r1, r2;
        wubu_mesh_rng_seed(&r1, seed * UINT64_C(2654435761));
        wubu_mesh_rng_seed(&r2, seed * UINT64_C(2654435761));
        WuBuMeshSpecStats s1, s2;
        memset(&s1, 0, sizeof(s1));
        memset(&s2, 0, sizeof(s2));
        for (uint32_t r = 0u; r < 200u; r++) {
            uint32_t t1[8], t2[8], l1 = 0u, l2 = 0u;
            int rc1 = ref_verify_tree(&tree, 0u, &r1, 1e-12, bonus, 3u,
                                      t1, 8u, &l1, &s1);
            int rc2 = wubu_mesh_spec_verify_tree(&tree, 0u, &r2, 1e-12,
                                                 bonus, 3u, t2, 8u, &l2, &s2);
            if (rc1 != rc2 || l1 != l2) { mismatches++; break; }
            for (uint32_t k = 0u; k < l1; k++) {
                if (t1[k] != t2[k]) { mismatches++; break; }
            }
            if (mismatches) break;
        }
        if (mismatches) break;
    }
    CHECK(mismatches == 0u, "64-seed parity on 3x3 tree");
    wubu_mesh_spec_tree_destroy(&tree);
}

static void test_multi_root_parity(void)
{
    WuBuMeshSpecTree tree;
    memset(&tree, 0, sizeof(tree));
    build_two_root_tree(&tree, 3u, 1u, 7u);
    CHECK(tree.count == 8u, "two-root tree built (%u nodes)", tree.count);
    double bonus[4] = {0.1, 0.2, 0.3, 0.4};
    WuBuMeshRng r1, r2;
    wubu_mesh_rng_seed(&r1, 4242u);
    wubu_mesh_rng_seed(&r2, 4242u);
    WuBuMeshSpecStats s1, s2;
    memset(&s1, 0, sizeof(s1));
    memset(&s2, 0, sizeof(s2));
    uint32_t mismatches = 0u;
    for (uint32_t r = 0u; r < 5000u; r++) {
        uint32_t t1[16], t2[16], l1 = 0u, l2 = 0u;
        int rc1 = ref_verify_tree(&tree, UINT32_MAX, &r1, 1e-12, bonus, 4u,
                                  t1, 16u, &l1, &s1);
        int rc2 = wubu_mesh_spec_verify_tree(&tree, UINT32_MAX, &r2, 1e-12,
                                             bonus, 4u, t2, 16u, &l2, &s2);
        if (rc1 != rc2 || l1 != l2) { mismatches++; break; }
        for (uint32_t k = 0u; k < l1; k++) {
            if (t1[k] != t2[k]) { mismatches++; break; }
        }
        if (mismatches) break;
    }
    CHECK(mismatches == 0u, "multi-root batch parity (%u mismatches)", mismatches);
    CHECK(s1.emitted_tokens == s2.emitted_tokens, "multi-root emitted parity");
    CHECK(s1.accepted_nodes == s2.accepted_nodes, "multi-root accepted parity");
    wubu_mesh_spec_tree_destroy(&tree);
}

static void test_large_tree_heap_scratch(void)
{
    /* 2^8 - 1 = 255 internal/leaf nodes at depth 8 (count 511), which exceeds
     * the stack scratch threshold and exercises the heap index path. */
    WuBuMeshSpecTree tree;
    memset(&tree, 0, sizeof(tree));
    build_full_tree(&tree, 2u, 8u, 123u);
    CHECK(tree.count == 511u, "deep binary tree built (%u nodes)", tree.count);
    WuBuMeshRng r1, r2;
    wubu_mesh_rng_seed(&r1, 88u);
    wubu_mesh_rng_seed(&r2, 88u);
    WuBuMeshSpecStats s1, s2;
    memset(&s1, 0, sizeof(s1));
    memset(&s2, 0, sizeof(s2));
    uint32_t t1[16], t2[16], l1 = 0u, l2 = 0u;
    int rc1 = ref_verify_tree(&tree, 0u, &r1, 1e-12, NULL, 0u,
                              t1, 16u, &l1, &s1);
    int rc2 = wubu_mesh_spec_verify_tree(&tree, 0u, &r2, 1e-12, NULL, 0u,
                                         t2, 16u, &l2, &s2);
    CHECK(rc1 == 0 && rc2 == 0, "deep tree verify succeeds");
    CHECK(l1 == l2 && memcmp(t1, t2, (size_t)l1 * sizeof(uint32_t)) == 0,
          "deep tree heap-scratch parity");
    wubu_mesh_spec_tree_destroy(&tree);
}

static void test_self_test_suite_wired(void)
{
    int fails = wubu_mesh_self_test();
    CHECK(fails == 0, "in-file oracle self-test executes cleanly (%d fails)", fails);
}

typedef struct {
    double rounds_per_s;
    double tokens_per_s;
    double mean_tokens;
} BenchResult;

typedef int (*TreeVerifyFn)(const WuBuMeshSpecTree *, uint32_t, WuBuMeshRng *,
                            double, const double *, uint32_t, uint32_t *,
                            uint32_t, uint32_t *, WuBuMeshSpecStats *);

/* Volatile function pointers keep both sides of the benchmark at the same
 * indirect-call cost (the reference is static in this translation unit). */
static TreeVerifyFn volatile g_ref_verify_fn = ref_verify_tree;
static TreeVerifyFn volatile g_lib_verify_fn = wubu_mesh_spec_verify_tree;

static BenchResult bench_tree(const WuBuMeshSpecTree *tree, int use_ref,
                              uint64_t seed, uint32_t rounds)
{
    BenchResult best;
    best.rounds_per_s = 0.0;
    best.tokens_per_s = 0.0;
    best.mean_tokens = 0.0;
    TreeVerifyFn fn = use_ref ? g_ref_verify_fn : g_lib_verify_fn;
    for (uint32_t trial = 0u; trial < 3u; trial++) {
        WuBuMeshRng rng;
        wubu_mesh_rng_seed(&rng, seed);
        WuBuMeshSpecStats st;
        memset(&st, 0, sizeof(st));
        double bonus[4] = {0.25, 0.25, 0.25, 0.25};
        uint32_t toks[8];
        uint32_t len = 0u;
        double t0 = now_ms();
        for (uint32_t r = 0u; r < rounds; r++) {
            (void)fn(tree, 0u, &rng, 1e-12, bonus, 4u, toks, 8u, &len, &st);
        }
        double dt = now_ms() - t0;
        BenchResult res;
        res.rounds_per_s = (double)rounds / (dt / 1000.0);
        res.mean_tokens = st.expected_tokens_per_round;
        res.tokens_per_s = res.rounds_per_s * res.mean_tokens;
        if (res.rounds_per_s > best.rounds_per_s) best = res;
    }
    return best;
}

static void test_benchmark(void)
{
    static const uint32_t shapes[][3] = {
        {2u, 4u, 20000u},
        {4u, 3u, 20000u},
        {4u, 4u, 4000u}
    };
    for (size_t si = 0u; si < sizeof(shapes) / sizeof(shapes[0]); si++) {
        uint32_t branch = shapes[si][0];
        uint32_t depth = shapes[si][1];
        uint32_t rounds = shapes[si][2];
        WuBuMeshSpecTree tree;
        memset(&tree, 0, sizeof(tree));
        build_full_tree(&tree, branch, depth, 31u + branch);
        BenchResult before = bench_tree(&tree, 1, 2024u, rounds);
        BenchResult after = bench_tree(&tree, 0, 2024u, rounds);
        printf("BENCH tree_verify branch=%u depth=%u nodes=%u "
               "ref=%.0f rounds/s lib=%.0f rounds/s "
               "ref=%.0f tok/s lib=%.0f tok/s speedup=%.2fx\n",
               branch, depth, tree.count, before.rounds_per_s,
               after.rounds_per_s, before.tokens_per_s, after.tokens_per_s,
               (before.rounds_per_s > 0.0)
                   ? after.rounds_per_s / before.rounds_per_s : 0.0);
        CHECK(after.rounds_per_s > 0.0 && before.rounds_per_s > 0.0,
              "benchmark produced timing");
        wubu_mesh_spec_tree_destroy(&tree);
    }
}

int main(void)
{
    printf("[hive_mesh tree_verify] exact parity across shapes\n");
    test_exact_parity_shape(2u, 4u, 11u, 3000u);
    test_exact_parity_shape(3u, 3u, 22u, 2000u);
    test_exact_parity_shape(4u, 2u, 33u, 2000u);
    test_exact_parity_shape(4u, 3u, 44u, 1000u);
    printf("[hive_mesh tree_verify] multi-seed parity\n");
    test_multitree_seed_parity();
    printf("[hive_mesh tree_verify] multi-root batch parity\n");
    test_multi_root_parity();
    printf("[hive_mesh tree_verify] deep tree heap scratch\n");
    test_large_tree_heap_scratch();
    printf("[hive_mesh tree_verify] in-file self-test\n");
    test_self_test_suite_wired();
    printf("[hive_mesh tree_verify] benchmark\n");
    test_benchmark();

    printf("\n=== WuBuHive Mesh Tree Verify Summary: %d passed, %d failed ===\n",
           g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
