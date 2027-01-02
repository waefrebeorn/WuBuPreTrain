/*
 * wubu_shell_merge.h -- average-linkage / Dasgupta shell merge ordering.
 *
 * Shell merging nests donor shells into receiver shells (wubu_nest_merge).
 * This module turns a matrix of shell activation similarities into a
 * deterministic merge tree and scores it with the Dasgupta cost:
 *
 *   C(T) = sum_{i<j} sim_ij * |leaves(LCA(i, j))|
 *
 * Similar shells that merge early produce a small LCA subtree, so a good
 * tree costs less than a bad tree.  Distances are d_ij = 1 - clamp(sim_ij).
 * Agglomeration is average linkage (UPGMA) with a deterministic tie-break
 * (minimum distance, then the minimum leaf of the pair), so the order is
 * reproducible across runs, CPU and CUDA-trained checkpoints.
 */
#ifndef WUBU_SHELL_MERGE_H
#define WUBU_SHELL_MERGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_SHELL_MERGE_MAX_LEAVES 64u
#define WUBU_SHELL_MERGE_MAX_NODES  (2u * WUBU_SHELL_MERGE_MAX_LEAVES - 1u)

typedef enum {
    WUBU_SHELL_MERGE_GREEDY = 0,    /* legacy CKA-sorted order             */
    WUBU_SHELL_MERGE_DASGUPTA = 1   /* average-linkage tree order (UPGMA)  */
} WuBuShellMergeOrder;

typedef struct {
    int      left;     /* left child node id, -1 for a leaf              */
    int      right;    /* right child node id, -1 for a leaf             */
    int      parent;   /* parent node id, -1 for the root                */
    uint32_t leaves;   /* number of leaves below this node               */
    double   height;   /* average-linkage distance at which it was formed */
} WuBuShellMergeNode;

typedef struct {
    uint32_t          n_leaves;
    uint32_t          n_nodes;   /* 2 * n_leaves - 1                       */
    int               root;      /* n_nodes - 1                            */
    WuBuShellMergeNode nodes[WUBU_SHELL_MERGE_MAX_NODES];
    int               leaf_rank[WUBU_SHELL_MERGE_MAX_LEAVES];
    int               merge_order[WUBU_SHELL_MERGE_MAX_LEAVES]; /* internal node ids */
    double            dasgupta_cost;
    uint64_t          order_hash;
} WuBuShellMergeTree;

const char *wubu_shell_merge_order_name(WuBuShellMergeOrder order);

/* Parse "greedy" or "dasgupta" (case-insensitive).  Returns 0 on success. */
int wubu_shell_merge_order_parse(const char *name, WuBuShellMergeOrder *out);

/* Build the deterministic average-linkage tree from an n x n symmetric
 * similarity matrix (row-major, values in [0,1]; the diagonal is ignored).
 * Writes exactly n-1 internal nodes.  Returns 0 on success. */
int wubu_shell_merge_tree_build(uint32_t n, const double *sim,
                                WuBuShellMergeTree *out);

/* Dasgupta cost sum_{i<j} clamp(sim_ij, 0, 1) * leaves(LCA(i,j)).  Always
 * non-negative.  Returns 0 on invalid input. */
double wubu_shell_dasgupta_cost(uint32_t n, const double *sim,
                                const WuBuShellMergeTree *tree);

/* Structure invariants: exactly n-1 internal nodes (a permutation of all
 * internal node ids in merge_order), child/parent links consistent in both
 * directions, leaf counts consistent, merge heights non-decreasing along
 * merge_order, leaf_rank consistent with merge_order and cost >= 0.
 * Returns 0 when valid, -1 when a violation is found. */
int wubu_shell_merge_invariants(const WuBuShellMergeTree *tree,
                                double *cost_out, uint32_t *n_internal_out);

/* Merge rank of a leaf (index of the internal-node merge that first absorbs
 * it; 0 merges first).  Returns -1 when invalid. */
int wubu_shell_merge_leaf_rank(const WuBuShellMergeTree *tree, uint32_t leaf);

/* Tree-weighted root prototype over leaf points on B_c^dim: each child
 * subtree is weighted by leaves/(1 + height(node)), so tighter clusters
 * carry more weight and the prototype depends on the merge tree.  The
 * result is clamped on-ball (c * ||proto||^2 < 1).  Returns 0 on success. */
int wubu_shell_merge_root_prototype(const double *pts, uint32_t n, uint32_t dim,
                                    double c, const WuBuShellMergeTree *tree,
                                    double *out);

/* Deterministic selftest of the tree invariants and the Dasgupta cost. */
int wubu_shell_merge_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_SHELL_MERGE_H */