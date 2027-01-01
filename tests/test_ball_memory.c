/*
 * test_ball_memory.c -- deterministic contract tests for the Poincare-ball
 * memory index (tree embedding, hyperbolic k-means, hyperbolic kNN, and the
 * ball index vs Euclidean flat control on a labelled recall set).
 */
#include "wubu_ball_memory.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", \
                             __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
static double rnd(void)
{
    uint64_t x = g_rng;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    g_rng = x;
    return (double)(x >> 11) * (1.0 / 9007199254740992.0);
}

static const uint32_t DIM = 16u;
static const double CURV = 1.0;

static void make_cluster_points(double *pts, uint32_t n, const double *center,
                                double spread)
{
    for (uint32_t i = 0; i < n; ++i) {
        double *p = pts + (size_t)i * DIM;
        for (uint32_t j = 0; j < DIM; ++j) p[j] = center[j] + spread * (rnd() - 0.5);
        wubu_ball_memory_exp0(p, DIM, CURV, p);
    }
}

static void test_geometry(void)
{
    double *v = (double *)calloc(DIM, sizeof(double));
    double *p = (double *)calloc(DIM, sizeof(double));
    double *zero = (double *)calloc(DIM, sizeof(double));
    v[0] = 0.3; v[1] = -0.2;
    wubu_ball_memory_exp0(v, DIM, CURV, p);
    double d0 = wubu_ball_memory_dist(p, zero, DIM, CURV);
    double expect = wubu_ball_memory_norm(v, DIM);
    CHECK(fabs(d0 - expect) < 1e-9, "exp0 radius %.6f != |v| %.6f", d0, expect);
    double *back = (double *)calloc(DIM, sizeof(double));
    wubu_ball_memory_log0(p, DIM, CURV, back);
    CHECK(fabs(back[0] - v[0]) < 1e-9 && fabs(back[1] - v[1]) < 1e-9,
          "log0(exp0(v)) != v");
    /* Triangle inequality sanity and origin distance. */
    double *q = (double *)calloc(DIM, sizeof(double));
    q[2] = 0.4;
    double *qp = (double *)calloc(DIM, sizeof(double));
    wubu_ball_memory_exp0(q, DIM, CURV, qp);
    double dpq = wubu_ball_memory_dist(p, qp, DIM, CURV);
    CHECK(dpq <= d0 + wubu_ball_memory_dist(qp, zero, DIM, CURV) + 1e-9,
          "geodesic triangle inequality violated");
    free(v); free(p); free(zero); free(back); free(q); free(qp);
}

static void test_tree(void)
{
    /* root -> 4 children -> 2 grandchildren each (13 nodes). */
    const uint32_t n = 13u;
    int32_t parent[13];
    parent[0] = -1;
    for (uint32_t i = 1; i <= 4u; ++i) parent[i] = 0;
    for (uint32_t i = 5u; i < n; ++i) parent[i] = (int32_t)(1u + (i - 5u) / 2u);
    const double tau = 0.5;
    WuBuBallTree tree;
    int rc = wubu_ball_tree_build(&tree, n, parent, DIM, CURV, tau);
    CHECK(rc == 0, "tree build failed rc=%d", rc);
    CHECK(tree.pts != NULL && tree.parent != NULL, "tree buffers missing");
    /* Root at the origin. */
    double root_norm = wubu_ball_memory_norm(tree.pts, DIM);
    CHECK(root_norm == 0.0, "root norm %.9f != 0", root_norm);
    /* All nodes strictly inside the ball. */
    CHECK(wubu_ball_tree_all_on_ball(&tree), "a tree node is outside the ball");
    /* Edge geodesic lengths approximately tau. */
    double err = wubu_ball_tree_edge_error(&tree);
    CHECK(err < 1e-9, "tree edge error %.3e exceeds tolerance", err);
    CHECK(tree.clamped_edges == 0u, "tree clamped %u edges", tree.clamped_edges);
    /* Depth is depth*tau for a tree whose edges are all tau. */
    for (uint32_t i = 0; i < n; ++i) {
        double d = wubu_ball_memory_dist(tree.pts + (size_t)i * DIM,
                                         tree.pts, DIM, CURV);
        CHECK(fabs(d - tree.depth[i]) < 1e-9,
              "node %u depth %.6f != geodesic distance %.6f", i, tree.depth[i], d);
    }
    wubu_ball_tree_free(&tree);
}

static void test_hkmeans(void)
{
    const uint32_t per = 24u;
    const uint32_t n = 3u * per;
    double centers[3][16];
    memset(centers, 0, sizeof(centers));
    for (uint32_t c = 0; c < 3u; ++c) centers[c][c] = 0.35;
    double *pts = (double *)malloc(sizeof(double) * n * DIM);
    for (uint32_t c = 0; c < 3u; ++c) {
        make_cluster_points(pts + (size_t)c * per * DIM, per, centers[c], 0.10);
    }
    WuBuBallKMeans km;
    int rc = wubu_ball_hkmeans(pts, n, DIM, 3u, CURV, 30u, &km);
    CHECK(rc == 0, "hkmeans rc=%d", rc);
    CHECK(km.k == 3u && km.centroids != NULL && km.assign != NULL,
          "hkmeans output missing");
    /* Every point assigned to a valid cluster. */
    int all_assigned = 1;
    for (uint32_t i = 0; i < n; ++i) {
        if (km.assign[i] >= km.k) all_assigned = 0;
    }
    CHECK(all_assigned, "not every point was assigned");
    /* Every centroid is on-ball. */
    int on_ball = 1;
    double max_norm = 0.0;
    for (uint32_t c = 0; c < km.k; ++c) {
        double r = wubu_ball_memory_norm(km.centroids + (size_t)c * DIM, DIM);
        if (r >= 1.0 / sqrt(CURV)) on_ball = 0;
        if (r > max_norm) max_norm = r;
    }
    CHECK(on_ball, "centroid outside ball (max norm %.6f)", max_norm);
    CHECK(km.inertia > 0.0 && isfinite(km.inertia), "inertia %.6f", km.inertia);
    /* Points from the same generating blob share a label. */
    int blob_pure = 1;
    for (uint32_t c = 0; c < 3u; ++c) {
        uint32_t first = km.assign[c * per];
        for (uint32_t i = 1u; i < per; ++i) {
            if (km.assign[c * per + i] != first) blob_pure = 0;
        }
    }
    CHECK(blob_pure, "k-means did not recover the three blobs");
    wubu_ball_hkmeans_free(&km);
    free(pts);
}

static void test_knn_ordering(void)
{
    const uint32_t n = 40u;
    double *pts = (double *)malloc(sizeof(double) * n * DIM);
    for (uint32_t i = 0; i < n; ++i) {
        double *p = pts + (size_t)i * DIM;
        for (uint32_t j = 0; j < DIM; ++j) p[j] = 0.6 * (rnd() - 0.5);
        wubu_ball_memory_project(p, DIM, CURV);
    }
    double *query = pts + (size_t)7u * DIM;
    uint32_t idx[5];
    double dist[5];
    int rc = wubu_ball_knn(pts, n, DIM, CURV, query, 5u, 1, idx, dist);
    CHECK(rc == 0, "knn rc=%d", rc);
    /* Distance-ordered output. */
    int ordered = 1;
    for (uint32_t i = 1u; i < 5u; ++i) {
        if (dist[i] < dist[i - 1u]) ordered = 0;
    }
    CHECK(ordered, "kNN output is not distance ordered");
    /* Exact nearest: the reported top-1 is the true minimum over all points
     * other than the query itself. */
    uint32_t best = UINT32_MAX;
    double best_d = INFINITY;
    for (uint32_t i = 0; i < n; ++i) {
        double d = wubu_ball_memory_dist(pts + (size_t)i * DIM, query, DIM, CURV);
        if (d <= 1e-12) continue;
        if (d < best_d) { best_d = d; best = i; }
    }
    CHECK(idx[0] == best && fabs(dist[0] - best_d) < 1e-9,
          "top-1 %u (%.6f) != exact nearest %u (%.6f)", idx[0], dist[0], best, best_d);
    /* Self excluded. */
    int self_present = 0;
    for (uint32_t i = 0; i < 5u; ++i) if (idx[i] == 7u) self_present = 1;
    CHECK(!self_present, "exclude_self returned the query itself");
    free(pts);
}

static void test_index_and_eval(void)
{
    const uint32_t n = 64u;
    double centers[4][16];
    memset(centers, 0, sizeof(centers));
    for (uint32_t c = 0; c < 4u; ++c) centers[c][c] = 0.30 + 0.05 * (double)c;
    double *pts = (double *)malloc(sizeof(double) * n * DIM);
    for (uint32_t c = 0; c < 4u; ++c) {
        make_cluster_points(pts + (size_t)c * 16u * DIM, 16u, centers[c], 0.08);
    }
    WuBuBallMemoryCfg cfg;
    wubu_ball_memory_default_cfg(&cfg, DIM);
    cfg.leaf_clusters = 4u;
    cfg.beam = 4u;
    WuBuBallMemoryIndex idx;
    int rc = wubu_ball_memory_build(&cfg, pts, n, &idx);
    CHECK(rc == 0, "memory build rc=%d", rc);
    CHECK(idx.index_bytes > 0u, "index bytes zero");
    CHECK(idx.index_bytes <= wubu_ball_memory_flat_bytes(n, DIM),
          "ball index %llu bytes > flat %llu",
          (unsigned long long)idx.index_bytes,
          (unsigned long long)wubu_ball_memory_flat_bytes(n, DIM));
    /* Tree covers root + leaves + passages and is entirely on-ball. */
    CHECK(idx.tree.n_nodes == 1u + idx.leaf_clusters + n, "tree node count %u",
          idx.tree.n_nodes);
    CHECK(wubu_ball_tree_all_on_ball(&idx.tree), "index tree off ball");
    CHECK(wubu_ball_tree_edge_error(&idx.tree) < 1e-9, "index tree edge error");

    /* Query with a near copy of passage 9 -> it must be ranked first. */
    double *query = (double *)malloc(sizeof(double) * DIM);
    memcpy(query, pts + (size_t)9u * DIM, sizeof(double) * DIM);
    query[5] += 1e-4;
    wubu_ball_memory_project(query, DIM, CURV);
    uint32_t out[5];
    double dist[5];
    rc = wubu_ball_memory_search(&idx, query, 5u, out, dist);
    CHECK(rc == 0, "memory search rc=%d", rc);
    CHECK(out[0] == 9u, "ball memory top-1 %u != 9", out[0]);
    int ordered = 1;
    for (uint32_t i = 1u; i < 5u; ++i) if (dist[i] < dist[i - 1u]) ordered = 0;
    CHECK(ordered, "ball memory distances not ordered");
    /* Determinism: a second build+search returns the identical ranking. */
    WuBuBallMemoryIndex idx2;
    WuBuBallMemoryCfg cfg2 = cfg;
    CHECK(wubu_ball_memory_build(&cfg2, pts, n, &idx2) == 0, "second build failed");
    uint32_t out2[5];
    double dist2[5];
    wubu_ball_memory_search(&idx2, query, 5u, out2, dist2);
    int same = 1;
    for (uint32_t i = 0; i < 5u; ++i) if (out[i] != out2[i]) same = 0;
    CHECK(same, "ball memory search not deterministic");

    /* Flat Euclidean control: exact nearest on the same vectors. */
    double *euc = (double *)malloc(sizeof(double) * n * DIM);
    memcpy(euc, pts, sizeof(double) * n * DIM);
    uint32_t fout[5];
    double fdist[5];
    CHECK(wubu_ball_memory_flat_search(euc, n, DIM, query, 5u, fout, fdist) == 0,
          "flat search failed");
    int ford = 1;
    for (uint32_t i = 1u; i < 5u; ++i) if (fdist[i] < fdist[i - 1u]) ford = 0;
    CHECK(ford, "flat distances not ordered");
    double best = INFINITY;
    uint32_t bid = UINT32_MAX;
    for (uint32_t i = 0; i < n; ++i) {
        double d = 0.0;
        for (uint32_t j = 0; j < DIM; ++j) {
            double diff = euc[(size_t)i * DIM + j] - query[j];
            d += diff * diff;
        }
        if (d < best) { best = d; bid = i; }
    }
    CHECK(fout[0] == bid, "flat top-1 %u != exact L2 nearest %u", fout[0], bid);

    /* Labelled recall set: 16 queries, each the exact point of a target. */
    const uint32_t nq = 16u;
    double *qball = (double *)malloc(sizeof(double) * nq * DIM);
    double *qeuc = (double *)malloc(sizeof(double) * nq * DIM);
    int32_t target[16];
    int32_t answer[16];
    for (uint32_t q = 0; q < nq; ++q) {
        uint32_t t = q * 4u;
        memcpy(qball + (size_t)q * DIM, pts + (size_t)t * DIM, sizeof(double) * DIM);
        memcpy(qeuc + (size_t)q * DIM, pts + (size_t)t * DIM, sizeof(double) * DIM);
        target[q] = (int32_t)t;
        answer[q] = (int32_t)t;
    }
    WuBuBallMemoryEvalCfg ecfg;
    wubu_ball_memory_eval_default_cfg(&ecfg, DIM);
    ecfg.k = 5u;
    ecfg.leaf_clusters = 4u;
    ecfg.beam = 4u;
    ecfg.boot = 200u;
    WuBuBallMemoryReport rep;
    rc = wubu_ball_memory_eval(&ecfg, pts, qball, euc, qeuc, n, nq, target,
                               answer, &rep);
    CHECK(rc == 0, "eval rc=%d", rc);
    CHECK(rep.recall_at_k_ball == 1.0, "ball recall@5 %.4f != 1.0", rep.recall_at_k_ball);
    CHECK(rep.recall_at_k_flat == 1.0, "flat recall@5 %.4f != 1.0", rep.recall_at_k_flat);
    CHECK(rep.exact_answer_ball == 1.0 && rep.exact_answer_flat == 1.0,
          "exact answer ball %.4f flat %.4f", rep.exact_answer_ball,
          rep.exact_answer_flat);
    CHECK(rep.index_bytes_ball <= rep.index_bytes_flat,
          "eval index bytes ball %llu > flat %llu",
          (unsigned long long)rep.index_bytes_ball,
          (unsigned long long)rep.index_bytes_flat);
    CHECK(isfinite(rep.latency_us_ball) && rep.latency_us_ball > 0.0,
          "latency ball %.6f", rep.latency_us_ball);
    CHECK(isfinite(rep.energy_j_ball) && rep.energy_j_ball >= 0.0,
          "energy ball %.9f", rep.energy_j_ball);
    CHECK(rep.nan_inf == 0u, "nan_inf %llu", (unsigned long long)rep.nan_inf);
    CHECK(rep.recall_delta_ci_low <= rep.recall_delta + 1e-12 &&
          rep.recall_delta <= rep.recall_delta_ci_high + 1e-12,
          "bootstrap CI [%.4f, %.4f] excludes delta %.4f",
          rep.recall_delta_ci_low, rep.recall_delta_ci_high, rep.recall_delta);

    free(qball);
    free(qeuc);
    free(query);
    free(pts);
    free(euc);
    wubu_ball_memory_free(&idx);
    wubu_ball_memory_free(&idx2);
}

int main(void)
{
    test_geometry();
    test_tree();
    test_hkmeans();
    test_knn_ordering();
    test_index_and_eval();
    printf("ball_memory: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
