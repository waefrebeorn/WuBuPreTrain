/*
 * wubu_shell_merge.c -- average-linkage merge tree + Dasgupta cost for
 * shell activation similarities (see include/wubu_shell_merge.h).
 *
 * Reimplements the WuBuMath test_wubu_dasgupta.c cost contract
 * (good tree cheaper than bad tree, non-negative) and the
 * test_wubu_hiermerge.c structure invariants (n-1 internal nodes,
 * well-separated pairs merge first, root on-ball) as a standalone C11
 * module used by the universal nest merge (src/wubu_nest_merge.c).
 */
#include "wubu_shell_merge.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double sm_clamp01(double x)
{
    if (!(x == x)) return 0.0;   /* NaN -> 0 */
    if (x < 0.0) return 0.0;
    if (x > 1.0) return 1.0;
    return x;
}

const char *wubu_shell_merge_order_name(WuBuShellMergeOrder order)
{
    switch (order) {
    case WUBU_SHELL_MERGE_DASGUPTA: return "dasgupta";
    case WUBU_SHELL_MERGE_GREEDY:
    default:                        return "greedy";
    }
}

static int sm_ieq(const char *a, const char *b)
{
    while (*a && *b) {
        unsigned char ca = (unsigned char)*a;
        unsigned char cb = (unsigned char)*b;
        if (ca >= 'A' && ca <= 'Z') ca = (unsigned char)(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = (unsigned char)(cb - 'A' + 'a');
        if (ca != cb) return 0;
        a++;
        b++;
    }
    return *a == 0 && *b == 0;
}

int wubu_shell_merge_order_parse(const char *name, WuBuShellMergeOrder *out)
{
    if (!name || !out) return -1;
    if (sm_ieq(name, "greedy")) {
        *out = WUBU_SHELL_MERGE_GREEDY;
        return 0;
    }
    if (sm_ieq(name, "dasgupta")) {
        *out = WUBU_SHELL_MERGE_DASGUPTA;
        return 0;
    }
    return -1;
}

int wubu_shell_merge_tree_build(uint32_t n, const double *sim,
                                WuBuShellMergeTree *out)
{
    if (!sim || !out || n < 2u || n > WUBU_SHELL_MERGE_MAX_LEAVES) return -1;

    double dist[WUBU_SHELL_MERGE_MAX_LEAVES][WUBU_SHELL_MERGE_MAX_LEAVES];
    uint32_t csize[WUBU_SHELL_MERGE_MAX_LEAVES];
    int active[WUBU_SHELL_MERGE_MAX_LEAVES];
    int node_of[WUBU_SHELL_MERGE_MAX_LEAVES];
    uint64_t nmask[WUBU_SHELL_MERGE_MAX_NODES];

    memset(out, 0, sizeof(*out));
    memset(nmask, 0, sizeof(nmask));
    out->n_leaves = n;
    out->n_nodes = 2u * n - 1u;
    out->root = (int)(out->n_nodes - 1u);
    for (uint32_t i = 0u; i < out->n_nodes; i++) {
        out->nodes[i].left = -1;
        out->nodes[i].right = -1;
        out->nodes[i].parent = -1;
        out->nodes[i].leaves = 0u;
        out->nodes[i].height = 0.0;
    }
    for (uint32_t i = 0u; i < n; i++) {
        out->nodes[i].leaves = 1u;
        out->leaf_rank[i] = -1;
        nmask[i] = (uint64_t)1u << i;
        csize[i] = 1u;
        active[i] = 1;
        node_of[i] = (int)i;
        for (uint32_t j = 0u; j < n; j++) {
            if (i == j) dist[i][j] = 2.0;   /* never selected */
            else        dist[i][j] = 1.0 - sm_clamp01(sim[(size_t)i * n + j]);
        }
    }

    for (uint32_t step = 0u; step + 1u < n; step++) {
        int best_a = -1, best_b = -1;
        double best = 0.0;
        for (uint32_t a = 0u; a < n; a++) {
            if (!active[a]) continue;
            for (uint32_t b = a + 1u; b < n; b++) {
                if (!active[b]) continue;
                double v = dist[a][b];
                if (best_a < 0 || v < best) {
                    best = v;
                    best_a = (int)a;
                    best_b = (int)b;
                }
            }
        }
        if (best_a < 0 || best_b < 0) return -1;

        int node = (int)(n + step);
        int left = node_of[best_a];
        int right = node_of[best_b];
        if (left > right) { int t = left; left = right; right = t; }
        out->nodes[node].left = left;
        out->nodes[node].right = right;
        out->nodes[node].leaves = csize[best_a] + csize[best_b];
        out->nodes[node].height = best;
        out->nodes[left].parent = node;
        out->nodes[right].parent = node;
        nmask[node] = nmask[left] | nmask[right];
        out->merge_order[step] = node;
        for (uint32_t leaf = 0u; leaf < n; leaf++) {
            if (((nmask[node] >> leaf) & 1ULL) && out->leaf_rank[leaf] < 0)
                out->leaf_rank[leaf] = (int)step;
        }

        double wa = (double)csize[best_a];
        double wb = (double)csize[best_b];
        double inv = 1.0 / (wa + wb);
        for (uint32_t x = 0u; x < n; x++) {
            if (!active[x] || (int)x == best_a || (int)x == best_b) continue;
            double nd = (wa * dist[best_a][x] + wb * dist[best_b][x]) * inv;
            dist[best_a][x] = nd;
            dist[x][best_a] = nd;
        }
        csize[best_a] += csize[best_b];
        active[best_b] = 0;
        node_of[best_a] = node;
    }

    uint64_t h = 1469598103934665603ULL;
    for (uint32_t step = 0u; step + 1u < n; step++) {
        int node = out->merge_order[step];
        uint64_t pair[2] = { (uint64_t)(uint32_t)out->nodes[node].left,
                             (uint64_t)(uint32_t)out->nodes[node].right };
        for (int k = 0; k < 2; k++) {
            h ^= pair[k] + 0x9e3779b97f4a7c15ULL;
            h *= 1099511628211ULL;
        }
    }
    out->order_hash = h;
    out->dasgupta_cost = wubu_shell_dasgupta_cost(n, sim, out);
    return 0;
}

static int sm_lca(const WuBuShellMergeTree *tree, int a, int b)
{
    int path[WUBU_SHELL_MERGE_MAX_NODES];
    int npath = 0;
    for (int x = a; x >= 0; x = tree->nodes[x].parent) {
        if (npath >= (int)WUBU_SHELL_MERGE_MAX_NODES) return -1;
        path[npath++] = x;
    }
    for (int y = b; y >= 0; y = tree->nodes[y].parent) {
        for (int k = 0; k < npath; k++)
            if (path[k] == y) return y;
    }
    return -1;
}

double wubu_shell_dasgupta_cost(uint32_t n, const double *sim,
                                const WuBuShellMergeTree *tree)
{
    if (!sim || !tree || n < 2u || n > WUBU_SHELL_MERGE_MAX_LEAVES) return 0.0;
    if (tree->n_leaves != n || tree->n_nodes != 2u * n - 1u) return 0.0;
    double cost = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = i + 1u; j < n; j++) {
            double w = sm_clamp01(sim[(size_t)i * n + j]);
            if (w <= 0.0) continue;
            int lca = sm_lca(tree, (int)i, (int)j);
            if (lca < 0) return 0.0;
            cost += w * (double)tree->nodes[lca].leaves;
        }
    }
    return cost;
}

int wubu_shell_merge_leaf_rank(const WuBuShellMergeTree *tree, uint32_t leaf)
{
    if (!tree) return -1;
    if (leaf >= tree->n_leaves) return -1;
    return tree->leaf_rank[leaf];
}

int wubu_shell_merge_invariants(const WuBuShellMergeTree *tree,
                                double *cost_out, uint32_t *n_internal_out)
{
    if (!tree) return -1;
    uint32_t n = tree->n_leaves;
    if (n < 2u || n > WUBU_SHELL_MERGE_MAX_LEAVES) return -1;
    if (tree->n_nodes != 2u * n - 1u) return -1;
    if (tree->root != (int)(tree->n_nodes - 1u)) return -1;
    if (tree->nodes[tree->root].parent != -1) return -1;

    uint32_t n_internal = 0u;
    uint64_t seen_leaves = 0ULL;
    for (uint32_t i = 0u; i < tree->n_nodes; i++) {
        const WuBuShellMergeNode *nd = &tree->nodes[i];
        int is_internal = (nd->left >= 0 || nd->right >= 0);
        if (is_internal) {
            if (nd->left < 0 || nd->right < 0) return -1;
            if ((uint32_t)nd->left >= i || (uint32_t)nd->right >= i) return -1;
            if (nd->left == nd->right) return -1;
            if (tree->nodes[nd->left].parent != (int)i) return -1;
            if (tree->nodes[nd->right].parent != (int)i) return -1;
            if (nd->leaves != tree->nodes[nd->left].leaves +
                             tree->nodes[nd->right].leaves) return -1;
            if (!(nd->height >= 0.0)) return -1;
            n_internal++;
        } else {
            if (i >= n) return -1;
            if (nd->parent < (int)n || nd->parent >= (int)tree->n_nodes) return -1;
            if (nd->leaves != 1u) return -1;
            if ((seen_leaves >> i) & 1ULL) return -1;
            seen_leaves |= (uint64_t)1u << i;
        }
    }
    if (n_internal != n - 1u) return -1;
    uint64_t all_leaves = (n == WUBU_SHELL_MERGE_MAX_LEAVES)
                              ? UINT64_MAX
                              : (((uint64_t)1u << n) - 1ULL);
    if (seen_leaves != all_leaves) return -1;

    /* merge_order must be a permutation of the n-1 internal node ids. */
    uint64_t seen_internal = 0ULL;
    double prev_h = -1.0;
    for (uint32_t step = 0u; step + 1u < n; step++) {
        int node = tree->merge_order[step];
        if (node < (int)n || node >= (int)tree->n_nodes) return -1;
        uint32_t idx = (uint32_t)node - n;
        if ((seen_internal >> idx) & 1ULL) return -1;
        seen_internal |= (uint64_t)1u << idx;
        const WuBuShellMergeNode *nd = &tree->nodes[node];
        if (node == tree->root) {
            if (nd->parent != -1) return -1;
        } else if (nd->parent <= node || nd->parent >= (int)tree->n_nodes) {
            return -1;
        }
        double h = nd->height;
        if (!(h >= 0.0)) return -1;
        if (h < prev_h - 1e-12) return -1;
        prev_h = h;
    }
    uint64_t all_internal =
        (n - 1u == WUBU_SHELL_MERGE_MAX_LEAVES)
            ? UINT64_MAX
            : (((uint64_t)1u << (n - 1u)) - 1ULL);
    if (seen_internal != all_internal) return -1;

    /* leaf_rank[l] must be the first merge_order step whose node contains l. */
    for (uint32_t leaf = 0u; leaf < n; leaf++) {
        int want = -1;
        for (uint32_t step = 0u; step + 1u < n && want < 0; step++) {
            int x = tree->nodes[leaf].parent;
            int hops = 0;
            while (x >= (int)n && hops < (int)tree->n_nodes) {
                if (x == tree->merge_order[step]) {
                    want = (int)step;
                    break;
                }
                x = tree->nodes[x].parent;
                hops++;
            }
        }
        if (want < 0 || tree->leaf_rank[leaf] != want) return -1;
    }

    double cost = tree->dasgupta_cost;
    if (!(cost >= 0.0) || !(cost < HUGE_VAL)) return -1;

    if (cost_out) *cost_out = cost;
    if (n_internal_out) *n_internal_out = n_internal;
    return 0;
}

int wubu_shell_merge_root_prototype(const double *pts, uint32_t n, uint32_t dim,
                                    double c, const WuBuShellMergeTree *tree,
                                    double *out)
{
    if (!pts || !tree || !out || dim == 0u || !(c > 0.0)) return -1;
    if (n < 2u || n > WUBU_SHELL_MERGE_MAX_LEAVES) return -1;
    if (tree->n_leaves != n) return -1;

    double *proto = (double *)calloc((size_t)tree->n_nodes * dim, sizeof(double));
    if (!proto) return -1;
    for (uint32_t i = 0u; i < n; i++)
        for (uint32_t k = 0u; k < dim; k++)
            proto[(size_t)i * dim + k] = pts[(size_t)i * dim + k];

    for (uint32_t node = n; node < tree->n_nodes; node++) {
        const WuBuShellMergeNode *nd = &tree->nodes[node];
        if (nd->left < 0 || nd->right < 0) { free(proto); return -1; }
        const WuBuShellMergeNode *lc = &tree->nodes[nd->left];
        const WuBuShellMergeNode *rc = &tree->nodes[nd->right];
        /* Weight by leaf count / (1 + subtree height): tighter clusters carry
         * more weight, so the root prototype is genuinely tree-weighted. */
        double wl = (double)lc->leaves / (1.0 + (lc->height > 0.0 ? lc->height : 0.0));
        double wr = (double)rc->leaves / (1.0 + (rc->height > 0.0 ? rc->height : 0.0));
        if (!(wl >= 0.0) || !(wr >= 0.0) || !(wl + wr > 0.0)) {
            wl = 1.0;
            wr = 1.0;
        }
        double inv = 1.0 / (wl + wr);
        for (uint32_t k = 0u; k < dim; k++) {
            proto[(size_t)node * dim + k] =
                (wl * proto[(size_t)nd->left * dim + k] +
                 wr * proto[(size_t)nd->right * dim + k]) * inv;
        }
    }
    memcpy(out, proto + (size_t)tree->root * dim, (size_t)dim * sizeof(double));
    free(proto);

    double n2 = 0.0;
    for (uint32_t k = 0u; k < dim; k++) n2 += out[k] * out[k];
    double lim = (1.0 - 1e-6) / sqrt(c);
    if (n2 > lim * lim && n2 > 0.0) {
        double s = lim / sqrt(n2);
        for (uint32_t k = 0u; k < dim; k++) out[k] *= s;
    }
    return 0;
}

int wubu_shell_merge_selftest(void)
{
    const uint32_t n = 4u;
    double sim[16];
    memset(sim, 0, sizeof(sim));
    sim[0 * 4 + 1] = sim[1 * 4 + 0] = 0.95;
    sim[2 * 4 + 3] = sim[3 * 4 + 2] = 0.95;
    for (int i = 0; i < 2; i++)
        for (int j = 2; j < 4; j++) {
            sim[i * 4 + j] = 0.10;
            sim[j * 4 + i] = 0.10;
        }

    WuBuShellMergeTree tree;
    if (wubu_shell_merge_tree_build(n, sim, &tree) != 0) {
        printf("  [FAIL] tree build failed\n");
        return 1;
    }
    double cost = -1.0;
    uint32_t n_internal = 0u;
    if (wubu_shell_merge_invariants(&tree, &cost, &n_internal) != 0) {
        printf("  [FAIL] tree invariants failed\n");
        return 1;
    }
    printf("  tree: n_internal=%u cost=%.6f hash=%016llx\n",
           n_internal, cost, (unsigned long long)tree.order_hash);
    if (n_internal != 3u || !(cost >= 0.0)) {
        printf("  [FAIL] n-1 internal nodes / non-negative cost\n");
        return 1;
    }

    for (int step = 0; step < 2; step++) {
        const WuBuShellMergeNode *first = &tree.nodes[tree.merge_order[step]];
        int a = first->left, b = first->right;
        if (!((a == 0 && b == 1) || (a == 2 && b == 3))) {
            printf("  [FAIL] tight pair did not merge first (step %d: %d,%d)\n",
                   step, a, b);
            return 1;
        }
    }

    WuBuShellMergeTree bad = tree;
    bad.nodes[4].left = 0; bad.nodes[4].right = 2;
    bad.nodes[5].left = 1; bad.nodes[5].right = 3;
    bad.nodes[0].parent = 4; bad.nodes[2].parent = 4;
    bad.nodes[1].parent = 5; bad.nodes[3].parent = 5;
    double bad_cost = wubu_shell_dasgupta_cost(n, sim, &bad);
    if (!(bad_cost > cost)) {
        printf("  [FAIL] good tree cost %.6f not cheaper than bad %.6f\n", cost, bad_cost);
        return 1;
    }

    double pts[4 * 4];
    for (uint32_t i = 0u; i < 4u; i++)
        for (uint32_t k = 0u; k < 4u; k++)
            pts[i * 4 + k] = (i < 2u ? -0.2 : 0.2) + 0.01 * (double)k;
    double proto[4];
    if (wubu_shell_merge_root_prototype(pts, n, 4u, 1.0, &tree, proto) != 0) {
        printf("  [FAIL] root prototype failed\n");
        return 1;
    }
    double bn2 = 0.0;
    for (uint32_t k = 0u; k < 4u; k++) bn2 += proto[k] * proto[k];
    if (!(bn2 < 1.0)) {
        printf("  [FAIL] root prototype off-ball bn2=%.6f\n", bn2);
        return 1;
    }
    printf("  root: bn2=%.6f on_ball=1 bad_cost=%.6f\n", bn2, bad_cost);
    return 0;
}
