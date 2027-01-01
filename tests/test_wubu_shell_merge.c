/*
 * test_wubu_shell_merge.c -- Gate FM: average-linkage / Dasgupta shell merge
 * ordering (WuBuMath test_wubu_dasgupta.c + test_wubu_hiermerge.c invariants).
 *
 * Deterministic, no training:
 *   1. n-1 internal nodes exactly (n=4 and n=6);
 *   2. two tight pairs merge within pairs before across (well-separated
 *      pairs first) for the average-linkage / distance tree;
 *   3. Dasgupta cost is non-negative and a good tree is cheaper than a bad
 *      tree on the same similarities;
 *   4. the root prototype is on-ball (c * ||root||^2 < 1);
 *   5. the merge order and order hash are reproducible across rebuilds;
 *   6. the invariant gate rejects a corrupted tree (root with a parent).
 */
#include "wubu_shell_merge.h"
#include "wubu_nest_merge.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "[FAIL] %s\n", msg);                               \
            failures++;                                                        \
        }                                                                      \
    } while (0)

static void tight_pairs_sim(double *sim, int n, int half)
{
    (void)half;
    memset(sim, 0, (size_t)n * (size_t)n * sizeof(double));
    for (int i = 0; i < n; i += 2) {
        sim[i * n + (i + 1)] = 0.95;
        sim[(i + 1) * n + i] = 0.95;
    }
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++) {
            if (sim[i * n + j] == 0.0 && sim[j * n + i] == 0.0) {
                sim[i * n + j] = 0.05;
                sim[j * n + i] = 0.05;
            }
        }
}

int main(void)
{
    printf("=== WuBu shell merge tree / Dasgupta cost tests ===\n");

    int n = 4;
    double sim[16];
    tight_pairs_sim(sim, n, 2);

    WuBuShellMergeTree tree;
    CHECK(wubu_shell_merge_tree_build((uint32_t)n, sim, &tree) == 0,
          "tree build (n=4)");

    double cost = -1.0;
    uint32_t n_internal = 0u;
    CHECK(wubu_shell_merge_invariants(&tree, &cost, &n_internal) == 0,
          "tree invariants (n=4)");
    printf("  n_internal=%u cost=%.6f\n", n_internal, cost);
    CHECK(n_internal == 3u, "exactly n-1 internal nodes");
    CHECK(cost >= 0.0, "Dasgupta cost non-negative");

    int first = tree.merge_order[0];
    int second = tree.merge_order[1];
    int last = tree.merge_order[2];
    CHECK(tree.nodes[first].left == 0 && tree.nodes[first].right == 1,
          "first merge is tight pair {0,1}");
    CHECK(tree.nodes[second].left == 2 && tree.nodes[second].right == 3,
          "second merge is tight pair {2,3}");
    CHECK(tree.nodes[last].leaves == 4u, "root merges the two tight pairs last");

    WuBuShellMergeTree bad = tree;
    bad.nodes[4].left = 0; bad.nodes[4].right = 2;
    bad.nodes[5].left = 1; bad.nodes[5].right = 3;
    bad.nodes[0].parent = 4; bad.nodes[2].parent = 4;
    bad.nodes[1].parent = 5; bad.nodes[3].parent = 5;
    double bad_cost = wubu_shell_dasgupta_cost((uint32_t)n, sim, &bad);
    printf("  cost_good=%.6f cost_bad=%.6f\n", cost, bad_cost);
    CHECK(bad_cost >= 0.0, "bad tree cost non-negative");
    CHECK(cost < bad_cost, "good tree cheaper than bad tree");

    double pts[4 * 4];
    for (int i = 0; i < 4; i++)
        for (int k = 0; k < 4; k++)
            pts[i * 4 + k] = ((i < 2) ? -0.25 : 0.25) + 0.01 * (double)k;
    double proto[4];
    CHECK(wubu_shell_merge_root_prototype(pts, 4u, 4u, 1.0, &tree, proto) == 0,
          "root prototype");
    double bn2 = 0.0;
    for (int k = 0; k < 4; k++) bn2 += proto[k] * proto[k];
    printf("  root_bn2=%.6f\n", bn2);
    CHECK(bn2 < 1.0, "root prototype is on-ball");

    WuBuShellMergeTree again;
    CHECK(wubu_shell_merge_tree_build((uint32_t)n, sim, &again) == 0,
          "tree rebuild");
    printf("  hash_a=%016llx hash_b=%016llx\n",
           (unsigned long long)tree.order_hash,
           (unsigned long long)again.order_hash);
    CHECK(tree.order_hash == again.order_hash, "order hash reproducible");
    CHECK(memcmp(tree.merge_order, again.merge_order, sizeof(tree.merge_order)) == 0,
          "merge order reproducible");

    int ranks[4];
    for (int i = 0; i < 4; i++) ranks[i] = wubu_shell_merge_leaf_rank(&tree, (uint32_t)i);
    printf("  leaf_ranks=%d,%d,%d,%d\n", ranks[0], ranks[1], ranks[2], ranks[3]);
    CHECK(ranks[0] == 0 && ranks[1] == 0 && ranks[2] == 1 && ranks[3] == 1,
          "leaf ranks follow within-pair merges first");

    int six = 6;
    double sim6[36];
    tight_pairs_sim(sim6, six, 3);
    WuBuShellMergeTree tree6;
    CHECK(wubu_shell_merge_tree_build((uint32_t)six, sim6, &tree6) == 0,
          "tree build (n=6)");
    uint32_t internal6 = 0u;
    CHECK(wubu_shell_merge_invariants(&tree6, NULL, &internal6) == 0,
          "tree invariants (n=6)");
    printf("  n6_internal=%u n6_nodes=%u\n", internal6, tree6.n_nodes);
    CHECK(internal6 == 5u && tree6.n_nodes == 11u, "n=6 has n-1 internal nodes");

    WuBuShellMergeTree broken = tree;
    broken.nodes[tree.root].parent = 0;
    CHECK(wubu_shell_merge_invariants(&broken, NULL, NULL) != 0,
          "invariant gate rejects corrupted root");

    WuBuShellMergeOrder order = WUBU_SHELL_MERGE_GREEDY;
    CHECK(wubu_shell_merge_order_parse("dasgupta", &order) == 0 &&
          order == WUBU_SHELL_MERGE_DASGUPTA, "parse dasgupta");
    CHECK(wubu_shell_merge_order_parse("greedy", &order) == 0 &&
          order == WUBU_SHELL_MERGE_GREEDY, "parse greedy");
    CHECK(wubu_shell_merge_order_parse("bogus", &order) != 0,
          "parse rejects unknown order");

    /* Wired path: the nest merge consumes the configured order and reports
     * the applied order kind, internal-node count and order hash. */
    for (int arm = 0; arm < 2; arm++) {
        WuBuShellMergeOrder arm_order =
            (arm == 0) ? WUBU_SHELL_MERGE_GREEDY : WUBU_SHELL_MERGE_DASGUPTA;
        WuBuConfig mcfg = wubu_preset(WUBU_SCALE_TINY);
        WuBuModel recv, donor;
        memset(&recv, 0, sizeof(recv));
        memset(&donor, 0, sizeof(donor));
        if (wubu_init(&recv, &mcfg, 1ULL) != 0 ||
            wubu_init(&donor, &mcfg, 7ULL) != 0) {
            CHECK(0, "tiny model init for wired merge");
            wubu_free(&recv); wubu_free(&donor);
            continue;
        }
        uint8_t anchors[512];
        const char *seedtext = "the quick brown fox jumps over the lazy dog ";
        size_t sl = strlen(seedtext);
        for (size_t i = 0u; i < sizeof(anchors); i++)
            anchors[i] = (uint8_t)seedtext[i % sl];
        WuBuNestCfg ncfg;
        wubu_nest_default_cfg(&ncfg);
        ncfg.max_anchors = 32u;
        ncfg.anchor_chunk = 32u;
        ncfg.n_chunks = 4u;
        ncfg.merge_order = arm_order;
        WuBuNestReport rep;
        WuBuModel *donors[1] = { &donor };
        int mrc = wubu_nest_merge(&recv, donors, 1u, anchors, sizeof(anchors),
                                  &ncfg, &rep);
        printf("  wired_%s: rc=%d kind=%u internal=%u cost=%.6f hash=%016llx\n",
               wubu_shell_merge_order_name(arm_order), mrc,
               rep.merge_order_kind, rep.merge_internal_nodes,
               rep.dasgupta_cost,
               (unsigned long long)rep.merge_order_hash);
        CHECK(mrc == 0, "wired nest merge succeeds");
        CHECK(rep.merge_order_kind == (uint32_t)arm_order,
              "wired nest merge reports configured order");
        if (arm == 1) {
            CHECK(rep.merge_internal_nodes == 1u,
                  "dasgupta merge reports n-1 internal nodes");
            CHECK(rep.dasgupta_cost >= 0.0, "dasgupta merge reports cost");
        }
        wubu_free(&recv);
        wubu_free(&donor);
    }

    printf("=== Results: %s (failures=%d) ===\n",
           failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}