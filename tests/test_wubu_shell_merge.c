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

    /* Off-ball points: the clamp branch must actually engage. */
    double pts_far[4 * 4];
    for (int i = 0; i < 4; i++)
        for (int k = 0; k < 4; k++)
            pts_far[i * 4 + k] = 10.0 + (double)i + 0.1 * (double)k;
    double proto_far[4];
    double raw_n2 = 0.0;
    double mean_far[4] = { 0, 0, 0, 0 };
    for (int i = 0; i < 4; i++)
        for (int k = 0; k < 4; k++)
            mean_far[k] += pts_far[i * 4 + k] / 4.0;
    for (int k = 0; k < 4; k++) raw_n2 += mean_far[k] * mean_far[k];
    CHECK(wubu_shell_merge_root_prototype(pts_far, 4u, 4u, 1.0, &tree, proto_far) == 0,
          "root prototype (off-ball)");
    double bn2_far = 0.0;
    for (int k = 0; k < 4; k++) bn2_far += proto_far[k] * proto_far[k];
    printf("  root_far_raw_bn2=%.6f root_far_bn2=%.6f\n", raw_n2, bn2_far);
    CHECK(raw_n2 > 1.0, "off-ball fixture is genuinely outside the ball");
    CHECK(bn2_far > 0.9 && bn2_far < 1.0,
          "clamp branch engaged: off-ball prototype projected on-ball");

    /* Tree-weighted prototype: two valid trees over the same leaf points must
     * produce different prototypes, and the weighting differs from uniform. */
    WuBuShellMergeTree ta, tb;
    memset(&ta, 0, sizeof(ta));
    memset(&tb, 0, sizeof(tb));
    for (int t = 0; t < 2; t++) {
        WuBuShellMergeTree *tt = (t == 0) ? &ta : &tb;
        tt->n_leaves = 4u;
        tt->n_nodes = 7u;
        tt->root = 6;
        for (int i = 0; i < 7; i++) {
            tt->nodes[i].left = -1;
            tt->nodes[i].right = -1;
            tt->nodes[i].parent = -1;
            tt->nodes[i].leaves = (i < 4) ? 1u : 0u;
            tt->nodes[i].height = 0.0;
        }
    }
    ta.nodes[4].left = 0; ta.nodes[4].right = 1;
    ta.nodes[4].leaves = 2u; ta.nodes[4].height = 0.2;
    ta.nodes[5].left = 2; ta.nodes[5].right = 3;
    ta.nodes[5].leaves = 2u; ta.nodes[5].height = 0.8;
    ta.nodes[6].left = 4; ta.nodes[6].right = 5;
    ta.nodes[6].leaves = 4u; ta.nodes[6].height = 1.0;
    ta.nodes[0].parent = 4; ta.nodes[1].parent = 4;
    ta.nodes[2].parent = 5; ta.nodes[3].parent = 5;
    ta.nodes[4].parent = 6; ta.nodes[5].parent = 6;
    ta.merge_order[0] = 4; ta.merge_order[1] = 5; ta.merge_order[2] = 6;
    ta.leaf_rank[0] = 0; ta.leaf_rank[1] = 0;
    ta.leaf_rank[2] = 1; ta.leaf_rank[3] = 1;
    ta.dasgupta_cost = wubu_shell_dasgupta_cost(4u, sim, &ta);
    tb.nodes[4].left = 0; tb.nodes[4].right = 1;
    tb.nodes[4].leaves = 2u; tb.nodes[4].height = 0.2;
    tb.nodes[5].left = 4; tb.nodes[5].right = 2;
    tb.nodes[5].leaves = 3u; tb.nodes[5].height = 0.6;
    tb.nodes[6].left = 5; tb.nodes[6].right = 3;
    tb.nodes[6].leaves = 4u; tb.nodes[6].height = 1.0;
    tb.nodes[0].parent = 4; tb.nodes[1].parent = 4;
    tb.nodes[4].parent = 5; tb.nodes[2].parent = 5;
    tb.nodes[5].parent = 6; tb.nodes[3].parent = 6;
    tb.merge_order[0] = 4; tb.merge_order[1] = 5; tb.merge_order[2] = 6;
    tb.leaf_rank[0] = 0; tb.leaf_rank[1] = 0;
    tb.leaf_rank[2] = 1; tb.leaf_rank[3] = 2;
    tb.dasgupta_cost = wubu_shell_dasgupta_cost(4u, sim, &tb);
    CHECK(wubu_shell_merge_invariants(&ta, NULL, NULL) == 0,
          "manual tree A invariants (balanced)");
    CHECK(wubu_shell_merge_invariants(&tb, NULL, NULL) == 0,
          "manual tree B invariants (caterpillar)");
    double pa[4], pb[4], puniform[4];
    CHECK(wubu_shell_merge_root_prototype(pts, 4u, 4u, 1.0, &ta, pa) == 0,
          "tree-weighted prototype A");
    CHECK(wubu_shell_merge_root_prototype(pts, 4u, 4u, 1.0, &tb, pb) == 0,
          "tree-weighted prototype B");
    double diff_ab = 0.0, diff_uni = 0.0;
    for (int k = 0; k < 4; k++) {
        double mean = 0.0;
        for (int i = 0; i < 4; i++) mean += pts[i * 4 + k] / 4.0;
        puniform[k] = mean;
        diff_ab += fabs(pa[k] - pb[k]);
        diff_uni += fabs(pa[k] - puniform[k]);
    }
    printf("  tree_weighted_diff_ab=%.6f diff_from_uniform=%.6f\n", diff_ab, diff_uni);
    CHECK(diff_ab > 1e-6, "prototype depends on the merge tree");
    CHECK(diff_uni > 1e-6, "tree weighting differs from the uniform mean");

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

    /* Child/parent consistency: mismatched parent links must be rejected. */
    {
        WuBuShellMergeTree t = tree;
        t.nodes[0].parent = 5; /* leaf 0 belongs to node 4, not node 5 */
        CHECK(wubu_shell_merge_invariants(&t, NULL, NULL) != 0,
              "invariant gate rejects child-parent mismatch");
    }
    {
        WuBuShellMergeTree t = tree;
        t.nodes[0].parent = -1; /* unattached leaf */
        CHECK(wubu_shell_merge_invariants(&t, NULL, NULL) != 0,
              "invariant gate rejects leaf without parent");
    }
    /* merge_order must be a permutation of the internal node ids. */
    {
        WuBuShellMergeTree t = tree;
        t.merge_order[1] = t.merge_order[0]; /* duplicate, node 5 missing */
        CHECK(wubu_shell_merge_invariants(&t, NULL, NULL) != 0,
              "invariant gate rejects duplicate merge_order entry");
    }
    {
        WuBuShellMergeTree t = tree;
        t.merge_order[2] = t.merge_order[1]; /* root 6 missing */
        CHECK(wubu_shell_merge_invariants(&t, NULL, NULL) != 0,
              "invariant gate rejects missing root in merge_order");
    }
    {
        WuBuShellMergeTree t = tree;
        t.merge_order[0] = 0; /* leaf id is not an internal node */
        CHECK(wubu_shell_merge_invariants(&t, NULL, NULL) != 0,
              "invariant gate rejects non-internal merge_order entry");
    }
    /* leaf_rank must match the first merge_order node containing the leaf. */
    {
        WuBuShellMergeTree t = tree;
        t.leaf_rank[0] = 2;
        CHECK(wubu_shell_merge_invariants(&t, NULL, NULL) != 0,
              "invariant gate rejects inconsistent leaf_rank");
    }

    WuBuShellMergeOrder order = WUBU_SHELL_MERGE_GREEDY;
    CHECK(wubu_shell_merge_order_parse("dasgupta", &order) == 0 &&
          order == WUBU_SHELL_MERGE_DASGUPTA, "parse dasgupta");
    CHECK(wubu_shell_merge_order_parse("greedy", &order) == 0 &&
          order == WUBU_SHELL_MERGE_GREEDY, "parse greedy");
    CHECK(wubu_shell_merge_order_parse("bogus", &order) != 0,
          "parse rejects unknown order");
    CHECK(wubu_shell_merge_order_parse("Greedy", &order) == 0 &&
          order == WUBU_SHELL_MERGE_GREEDY, "parse Greedy (mixed case)");
    CHECK(wubu_shell_merge_order_parse("Dasgupta", &order) == 0 &&
          order == WUBU_SHELL_MERGE_DASGUPTA, "parse Dasgupta (mixed case)");
    CHECK(wubu_shell_merge_order_parse("dAsGuPtA", &order) == 0 &&
          order == WUBU_SHELL_MERGE_DASGUPTA, "parse dAsGuPtA (mixed case)");

    /* n == 64: the all-ones leaf mask must not shift a 64-bit value by 64. */
    {
        double *sim64 = (double *)malloc(64u * 64u * sizeof(double));
        WuBuShellMergeTree *tree64 =
            (WuBuShellMergeTree *)calloc(1u, sizeof(*tree64));
        CHECK(sim64 != NULL && tree64 != NULL, "allocate n=64 fixture");
        if (sim64 && tree64) {
            tight_pairs_sim(sim64, 64, 32);
            CHECK(wubu_shell_merge_tree_build(64u, sim64, tree64) == 0,
                  "tree build (n=64)");
            uint32_t internal64 = 0u;
            CHECK(wubu_shell_merge_invariants(tree64, NULL, &internal64) == 0,
                  "invariants accept full 64-leaf tree (no shift by 64)");
            printf("  n64_internal=%u n64_nodes=%u\n", internal64, tree64->n_nodes);
            CHECK(internal64 == 63u && tree64->n_nodes == 127u,
                  "n=64 has 63 internal nodes");
        }
        free(sim64);
        free(tree64);
    }

    /* Tree-rank reorder actually reorders the candidate list, and fused
     * candidates keep the legacy strongest-match-first tie-break. */
    {
        WuBuNestOrderItem items[4] = {
            { 1, 0, 0.9, 2 },
            { 0, 1, 0.2, 0 },
            { 0, 0, 0.5, 1 },
            { 1, 1, 0.7, 3 },
        };
        WuBuNestOrderItem novel[4];
        WuBuNestOrderItem fused[4];
        memcpy(novel, items, sizeof(novel));
        memcpy(fused, items, sizeof(fused));
        wubu_nest_order_items(novel, 4u, &ta, 0);
        wubu_nest_order_items(fused, 4u, &ta, 1);
        printf("  order_novel=%d,%d,%d,%d\n",
               novel[0].leaf_index, novel[1].leaf_index,
               novel[2].leaf_index, novel[3].leaf_index);
        printf("  order_fused=%d,%d,%d,%d\n",
               fused[0].leaf_index, fused[1].leaf_index,
               fused[2].leaf_index, fused[3].leaf_index);
        CHECK(novel[0].leaf_index == 0 && novel[1].leaf_index == 1 &&
              novel[2].leaf_index == 3 && novel[3].leaf_index == 2,
              "tree rank reorders novel candidates (CKA asc within rank)");
        CHECK(fused[0].leaf_index == 1 && fused[1].leaf_index == 0 &&
              fused[2].leaf_index == 2 && fused[3].leaf_index == 3,
              "tree rank keeps fused strongest-match-first tie-break");
        CHECK(novel[0].leaf_index != items[0].leaf_index,
              "reorder path changes an already CKA-sorted input");
    }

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

    /* Multi-shell wired fixture: 2 donors x 2 layers = 4 candidates, so the
     * average-linkage tree is non-trivial and the dasgupta arm must apply a
     * different order than the greedy CKA sort (same fixture, both arms). */
    {
        WuBuConfig mcfg = wubu_preset(WUBU_SCALE_TINY);
        uint64_t hash[2] = { 0, 0 };
        int rc[2] = { -1, -1 };
        for (int arm = 0; arm < 2; arm++) {
            WuBuModel recv, d0, d1;
            memset(&recv, 0, sizeof(recv));
            memset(&d0, 0, sizeof(d0));
            memset(&d1, 0, sizeof(d1));
            if (wubu_init(&recv, &mcfg, 1ULL) != 0 ||
                wubu_init(&d0, &mcfg, 2ULL) != 0 ||
                wubu_init(&d1, &mcfg, 6ULL) != 0) {
                CHECK(0, "tiny multi-donor init for wired merge");
                wubu_free(&recv); wubu_free(&d0); wubu_free(&d1);
                continue;
            }
            uint8_t anchors[1024];
            const char *seedtext = "the quick brown fox jumps over the lazy dog ";
            size_t sl = strlen(seedtext);
            for (size_t i = 0u; i < sizeof(anchors); i++)
                anchors[i] = (uint8_t)seedtext[i % sl];
            WuBuNestCfg ncfg;
            wubu_nest_default_cfg(&ncfg);
            ncfg.max_anchors = 32u;
            ncfg.anchor_chunk = 32u;
            ncfg.n_chunks = 4u;
            ncfg.merge_order = (arm == 0) ? WUBU_SHELL_MERGE_GREEDY
                                          : WUBU_SHELL_MERGE_DASGUPTA;
            WuBuNestReport rep;
            WuBuModel *donors[2] = { &d0, &d1 };
            rc[arm] = wubu_nest_merge(&recv, donors, 2u, anchors,
                                      sizeof(anchors), &ncfg, &rep);
            hash[arm] = rep.merge_order_hash;
            if (arm == 1) {
                printf("  wired_multi: rc=%d internal=%u cost=%.6f\n",
                       rc[arm], rep.merge_internal_nodes, rep.dasgupta_cost);
                CHECK(rep.merge_internal_nodes >= 3u,
                      "multi-shell dasgupta tree has >= 3 internal nodes");
                CHECK(rep.dasgupta_cost >= 0.0,
                      "multi-shell dasgupta cost non-negative");
            }
            wubu_free(&recv);
            wubu_free(&d0);
            wubu_free(&d1);
        }
        printf("  wired_hashes: greedy=%016llx dasgupta=%016llx\n",
               (unsigned long long)hash[0], (unsigned long long)hash[1]);
        CHECK(rc[0] == 0 && rc[1] == 0, "multi-donor merge succeeds both arms");
        CHECK(hash[0] != hash[1],
              "dasgupta arm actually reorders shells vs greedy");
    }

    printf("=== Results: %s (failures=%d) ===\n",
           failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}