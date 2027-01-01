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

/* Independent Poincare-ball geodesic distance via the standard cosh law:
 * cosh(sqrt(c) d) = 1 + 2c||a-b||^2 / ((1-c||a||^2)(1-c||b||^2)).
 * Used so the tree/kmeans tests do not merely re-run the module's own formula. */
static double independent_geodesic(const double *a, const double *b, uint32_t d)
{
    double na2 = 0.0, nb2 = 0.0, diff2 = 0.0;
    for (uint32_t i = 0; i < d; ++i) {
        na2 += a[i] * a[i];
        nb2 += b[i] * b[i];
        double t = a[i] - b[i];
        diff2 += t * t;
    }
    double denom = (1.0 - CURV * na2) * (1.0 - CURV * nb2);
    double arg = 1.0 + 2.0 * CURV * diff2 / denom;
    if (arg < 1.0) arg = 1.0;
    return acosh(arg) / sqrt(CURV);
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
    /* All nodes strictly inside the ball (checked independently). */
    int all_on_ball = 1;
    for (uint32_t i = 0; i < n; ++i) {
        double r2 = 0.0;
        for (uint32_t j = 0; j < DIM; ++j) {
            double v = tree.pts[(size_t)i * DIM + j];
            r2 += v * v;
        }
        if (!(r2 < 1.0 / CURV)) all_on_ball = 0;
    }
    CHECK(all_on_ball, "a tree node is outside the ball (independent check)");
    CHECK(wubu_ball_tree_all_on_ball(&tree), "a tree node is outside the ball");
    /* Edge geodesic lengths approximately tau, measured with the independent
     * cosh formula so the test does not just trust the module's own distance. */
    double worst_edge = 0.0;
    double worst_depth = 0.0;
    for (uint32_t i = 1u; i < n; ++i) {
        int32_t p = parent[i];
        double d = independent_geodesic(tree.pts + (size_t)i * DIM,
                                        tree.pts + (size_t)p * DIM, DIM);
        double e = fabs(d - tau);
        if (e > worst_edge) worst_edge = e;
        double depth_d = independent_geodesic(tree.pts + (size_t)i * DIM,
                                              tree.pts, DIM);
        double de = fabs(depth_d - tree.depth[i]);
        if (de > worst_depth) worst_depth = de;
    }
    CHECK(worst_edge < 1e-9, "independent edge error %.3e", worst_edge);
    CHECK(worst_depth < 1e-9, "independent depth error %.3e", worst_depth);
    CHECK(wubu_ball_tree_edge_error(&tree) < 1e-9, "tree edge error");
    CHECK(tree.clamped_edges == 0u, "tree clamped %u edges", tree.clamped_edges);
    /* Children sit on the parent ray (proportional coordinates), not just at
     * the right distance. */
    int on_ray = 1;
    for (uint32_t i = 1u; i < n; ++i) {
        int32_t p = parent[i];
        const double *par = tree.pts + (size_t)p * DIM;
        const double *ch = tree.pts + (size_t)i * DIM;
        if (p == 0) continue; /* root children branch on their own axis */
        double scale = ch[0] / par[0];
        for (uint32_t j = 0; j < DIM; ++j) {
            if (fabs(ch[j] - scale * par[j]) > 1e-9) on_ray = 0;
        }
    }
    CHECK(on_ray, "tree child is not on the parent ray");
    wubu_ball_tree_free(&tree);
}

static void test_barycenter(void)
{
    /* Two points with unequal radii and directions: the Frechet/Karcher
     * barycenter must be the geodesic midpoint, not exp0 of the arithmetic
     * average of log0 (the old, non-Frechet behaviour). */
    double v1[16], v2[16];
    memset(v1, 0, sizeof(v1));
    memset(v2, 0, sizeof(v2));
    v1[0] = 0.9;
    v2[1] = 0.4;
    double p1[16], p2[16], m[16], naive[16];
    wubu_ball_memory_exp0(v1, DIM, CURV, p1);
    wubu_ball_memory_exp0(v2, DIM, CURV, p2);
    double pts[32];
    memcpy(pts, p1, sizeof(p1));
    memcpy(pts + 16, p2, sizeof(p2));
    int rc = wubu_ball_memory_barycenter(pts, 2u, DIM, CURV, m);
    CHECK(rc == 0, "barycenter rc=%d", rc);
    /* Midpoint: equidistant, and on the geodesic between the two points. */
    double d1 = independent_geodesic(p1, m, DIM);
    double d2 = independent_geodesic(p2, m, DIM);
    double d12 = independent_geodesic(p1, p2, DIM);
    CHECK(fabs(d1 - d2) < 1e-8, "barycenter not equidistant: %.9f vs %.9f", d1, d2);
    CHECK(fabs((d1 + d2) - d12) < 1e-8,
          "barycenter not on the geodesic: %.9f + %.9f != %.9f", d1, d2, d12);
    /* Strictly better Fréchet objective than the tangent-space average. */
    double l1[16], l2[16];
    wubu_ball_memory_log0(p1, DIM, CURV, l1);
    wubu_ball_memory_log0(p2, DIM, CURV, l2);
    for (uint32_t j = 0; j < DIM; ++j) l1[j] = 0.5 * (l1[j] + l2[j]);
    wubu_ball_memory_exp0(l1, DIM, CURV, naive);
    double obj_m = d1 * d1 + d2 * d2;
    double n1 = independent_geodesic(p1, naive, DIM);
    double n2 = independent_geodesic(p2, naive, DIM);
    double obj_naive = n1 * n1 + n2 * n2;
    CHECK(obj_naive - obj_m > 1e-4,
          "barycenter objective %.9f is not strictly below naive %.9f",
          obj_m, obj_naive);
    /* n=1 returns the point itself. */
    double one[16];
    CHECK(wubu_ball_memory_barycenter(p2, 1u, DIM, CURV, one) == 0, "n=1 rc");
    CHECK(independent_geodesic(one, p2, DIM) < 1e-12, "n=1 barycenter changed point");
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

static void test_split_and_answer(void)
{
    /* The advertised knowledge-base line format is
     * query<TAB>answer<TAB>passage; answer is an independent field. */
    char line1[] = "capital of France\tParis\tFrance is in Europe; Paris is its capital.";
    char *q, *a, *p;
    int nf = wubu_ball_memory_split_line(line1, &q, &a, &p);
    CHECK(nf == 3, "3-field line parsed as %d fields", nf);
    CHECK(strcmp(q, "capital of France") == 0, "query field '%s'", q);
    CHECK(strcmp(a, "Paris") == 0, "answer field '%s'", a);
    CHECK(strcmp(p, "France is in Europe; Paris is its capital.") == 0,
          "passage field '%s'", p);

    char line2[] = "query text\tpassage only";
    nf = wubu_ball_memory_split_line(line2, &q, &a, &p);
    CHECK(nf == 2 && strcmp(q, "query text") == 0 && a[0] == '\0' &&
          strcmp(p, "passage only") == 0,
          "2-field line parsed as %d fields", nf);

    char line3[] = "self query passage";
    nf = wubu_ball_memory_split_line(line3, &q, &a, &p);
    CHECK(nf == 1 && strcmp(q, "self query passage") == 0 && a[0] == '\0' &&
          strcmp(p, "self query passage") == 0,
          "1-field line parsed as %d fields", nf);

    const char *passages[3] = {
        "France is in Europe; Paris is its capital.",
        "Germany is in Europe; Berlin is its capital.",
        "Paris is the capital of France.",
    };
    CHECK(wubu_ball_memory_answer_index("Berlin", passages, 3u) == 1,
          "answer index for Berlin");
    CHECK(wubu_ball_memory_answer_index("Paris", passages, 3u) == 0,
          "answer index should pick the first passage containing the answer");
    CHECK(wubu_ball_memory_answer_index("Atlantis", passages, 3u) == -1,
          "missing answer must map to -1");
    CHECK(wubu_ball_memory_answer_index("", passages, 3u) == -1,
          "empty answer must map to -1");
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
    uint32_t n_nodes = 1u + idx.leaf_clusters + n;
    uint64_t expected_bytes =
        (uint64_t)n * DIM * sizeof(double)      /* passage points */
      + (uint64_t)n * DIM * sizeof(uint8_t)     /* quantized codes */
      + (uint64_t)idx.leaf_clusters * DIM * sizeof(double) /* centroids */
      + (uint64_t)n * sizeof(uint32_t)          /* leaf assignments */
      + (uint64_t)n * sizeof(uint32_t)          /* CSR cluster_next */
      + (uint64_t)(idx.leaf_clusters + 1u) * sizeof(uint32_t) /* cluster_head */
      + (uint64_t)n_nodes * sizeof(int32_t)     /* tree parents */
      + (uint64_t)n_nodes * DIM * sizeof(double) /* tree node points */
      + (uint64_t)n_nodes * sizeof(double);     /* tree depths */
    CHECK(idx.index_bytes == expected_bytes,
          "index_bytes %llu != honest total %llu",
          (unsigned long long)idx.index_bytes,
          (unsigned long long)expected_bytes);
    CHECK(idx.total_bytes == expected_bytes, "total_bytes %llu != %llu",
          (unsigned long long)idx.total_bytes,
          (unsigned long long)expected_bytes);
    CHECK(wubu_ball_memory_flat_bytes(n, DIM) ==
          (uint64_t)n * DIM * sizeof(double),
          "flat bytes must use the same double element storage");
    CHECK(idx.index_bytes > wubu_ball_memory_flat_bytes(n, DIM),
          "ball index with full tree cannot be smaller than flat point data");

    /* Tree leaf nodes must carry the real k-means centroids and passages. */
    CHECK(idx.tree.n_nodes == n_nodes, "tree node count %u", idx.tree.n_nodes);
    CHECK(wubu_ball_tree_all_on_ball(&idx.tree), "index tree off ball");
    CHECK(wubu_ball_memory_norm(idx.tree.pts, DIM) == 0.0, "tree root not at origin");
    int leaves_match = 1, points_match = 1, parents_match = 1;
    for (uint32_t c = 0; c < idx.leaf_clusters; ++c) {
        const double *tnode = idx.tree.pts + (size_t)(1u + c) * DIM;
        const double *cent = idx.leaves.centroids + (size_t)c * DIM;
        if (independent_geodesic(tnode, cent, DIM) > 1e-12) leaves_match = 0;
        if (idx.tree.parent[1u + c] != 0) parents_match = 0;
    }
    for (uint32_t i = 0; i < n; ++i) {
        const double *tnode = idx.tree.pts + (size_t)(1u + idx.leaf_clusters + i) * DIM;
        if (independent_geodesic(tnode, idx.pts + (size_t)i * DIM, DIM) > 1e-12)
            points_match = 0;
        if (idx.tree.parent[1u + idx.leaf_clusters + i] !=
            (int32_t)(1u + idx.leaves.assign[i]))
            parents_match = 0;
    }
    CHECK(leaves_match, "tree leaf nodes are not the k-means centroids");
    CHECK(points_match, "tree passage nodes are not the passage embeddings");
    CHECK(parents_match, "tree parents do not follow k-means assignments");

    /* Held-out query: perturbed passage 9, never an exact copy. */
    double *query = (double *)malloc(sizeof(double) * DIM);
    for (uint32_t j = 0; j < DIM; ++j) query[j] = pts[(size_t)9u * DIM + j];
    query[5] += 0.01;
    query[11] -= 0.01;
    wubu_ball_memory_project(query, DIM, CURV);
    uint32_t out[5];
    double dist[5];
    rc = wubu_ball_memory_search(&idx, query, 5u, out, dist);
    CHECK(rc == 0, "memory search rc=%d", rc);

    /* Exhaustive beam (beam == leaf_clusters) must equal exact kNN over the
     * exact (non-quantized) embeddings. */
    uint32_t eidx[5];
    double edist[5];
    CHECK(wubu_ball_knn(pts, n, DIM, CURV, query, 5u, 0, eidx, edist) == 0,
          "exact knn failed");
    int exact_rank = 1, exact_dist = 1;
    for (uint32_t j = 0; j < 5u; ++j) {
        if (out[j] != eidx[j]) exact_rank = 0;
        if (fabs(dist[j] - edist[j]) > 1e-9) exact_dist = 0;
    }
    CHECK(exact_rank, "exhaustive-beam search != exact kNN ranking");
    CHECK(exact_dist, "search distances are not exact ball distances");
    /* Returned distances must match exact point distances (not uint8 codes). */
    int point_dist = 1;
    for (uint32_t j = 0; j < 5u; ++j) {
        if (out[j] == UINT32_MAX) continue;
        double d = independent_geodesic(idx.pts + (size_t)out[j] * DIM, query, DIM);
        if (fabs(d - dist[j]) > 1e-9) point_dist = 0;
    }
    CHECK(point_dist, "search scored quantized codes instead of exact points");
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

    /* Held-out labelled recall set: noisy queries, independent answer field. */
    const uint32_t nq = 16u;
    double *qball = (double *)malloc(sizeof(double) * nq * DIM);
    double *qeuc = (double *)malloc(sizeof(double) * nq * DIM);
    int32_t target[16];
    int32_t answer[16];
    for (uint32_t q = 0; q < nq; ++q) {
        uint32_t t = q * 4u;
        for (uint32_t j = 0; j < DIM; ++j)
            qball[(size_t)q * DIM + j] = pts[(size_t)t * DIM + j] + 0.01 * (rnd() - 0.5);
        wubu_ball_memory_project(qball + (size_t)q * DIM, DIM, CURV);
        memcpy(qeuc + (size_t)q * DIM, qball + (size_t)q * DIM,
               sizeof(double) * DIM);
        target[q] = (int32_t)t;
        /* Independent answer ground truth: a different passage than the
         * supporting passage, so exact-answer is not top-1 recall. */
        answer[q] = (int32_t)((t + 5u) % n);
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
    /* Manually derive recall@5 and exact-answer from exact kNN. */
    uint32_t expected_recall = 0u, expected_exact = 0u;
    for (uint32_t q = 0; q < nq; ++q) {
        uint32_t top[5];
        double td[5];
        wubu_ball_knn(pts, n, DIM, CURV, qball + (size_t)q * DIM, 5u, 0, top, td);
        int hit = 0;
        for (uint32_t j = 0; j < 5u; ++j) if (top[j] == (uint32_t)target[q]) hit = 1;
        expected_recall += (uint32_t)hit;
        if (top[0] == (uint32_t)answer[q]) expected_exact++;
    }
    CHECK(rep.queries_ball_hit == expected_recall,
          "eval recall hits %u != manual %u", rep.queries_ball_hit, expected_recall);
    CHECK(fabs(rep.recall_at_k_ball - (double)expected_recall / (double)nq) < 1e-12,
          "eval recall %.6f", rep.recall_at_k_ball);
    CHECK(fabs(rep.exact_answer_ball - (double)expected_exact / (double)nq) < 1e-12,
          "exact answer %.6f != manual %.6f (independent of recall@k)",
          rep.exact_answer_ball, (double)expected_exact / (double)nq);
    CHECK(rep.index_bytes_ball == expected_bytes,
          "eval index bytes %llu != honest %llu",
          (unsigned long long)rep.index_bytes_ball,
          (unsigned long long)expected_bytes);
    CHECK(rep.index_bytes_flat == (uint64_t)n * DIM * sizeof(double),
          "eval flat bytes %llu", (unsigned long long)rep.index_bytes_flat);
    CHECK(isfinite(rep.latency_us_ball) && rep.latency_us_ball > 0.0,
          "latency ball %.6f", rep.latency_us_ball);
    CHECK(isfinite(rep.energy_j_ball) && rep.energy_j_ball >= 0.0,
          "energy ball %.9f", rep.energy_j_ball);
    CHECK(rep.nan_inf == 0u, "nan_inf %llu", (unsigned long long)rep.nan_inf);
    CHECK(rep.recall_delta_ci_low <= rep.recall_delta + 1e-12 &&
          rep.recall_delta <= rep.recall_delta_ci_high + 1e-12,
          "bootstrap CI [%.4f, %.4f] excludes delta %.4f",
          rep.recall_delta_ci_low, rep.recall_delta_ci_high, rep.recall_delta);
    /* With no answer ground truth the exact-answer metric is undefined -> 0. */
    WuBuBallMemoryReport rep_null;
    CHECK(wubu_ball_memory_eval(&ecfg, pts, qball, euc, qeuc, n, nq, target,
                                NULL, &rep_null) == 0, "eval null answer rc");
    CHECK(rep_null.exact_answer_ball == 0.0, "null answer exact metric %.6f",
          rep_null.exact_answer_ball);

    free(qball);
    free(qeuc);
    free(query);
    free(pts);
    free(euc);
    wubu_ball_memory_free(&idx);
    wubu_ball_memory_free(&idx2);
}

static void test_beam_pruning(void)
{
    const uint32_t n = 64u;
    double centers[4][16];
    memset(centers, 0, sizeof(centers));
    for (uint32_t c = 0; c < 4u; ++c) centers[c][c] = 0.35 + 0.05 * (double)c;
    double *pts = (double *)malloc(sizeof(double) * n * DIM);
    for (uint32_t c = 0; c < 4u; ++c) {
        make_cluster_points(pts + (size_t)c * 16u * DIM, 16u, centers[c], 0.06);
    }
    WuBuBallMemoryCfg narrow;
    wubu_ball_memory_default_cfg(&narrow, DIM);
    narrow.leaf_clusters = 4u;
    narrow.beam = 1u;
    WuBuBallMemoryIndex idx;
    CHECK(wubu_ball_memory_build(&narrow, pts, n, &idx) == 0, "narrow build failed");
    CHECK(idx.beam == 1u && idx.beam < idx.leaf_clusters,
          "beam %u not below clusters %u", idx.beam, idx.leaf_clusters);
    /* Query near the first cluster. */
    double query[16];
    for (uint32_t j = 0; j < DIM; ++j) query[j] = pts[j] + 0.005;
    wubu_ball_memory_project(query, DIM, CURV);
    /* The selected leaf is the one whose centroid is nearest (read from the
     * tree's centroid nodes). */
    uint32_t nearest = 0u;
    double nd = INFINITY;
    for (uint32_t c = 0; c < idx.leaf_clusters; ++c) {
        double d = independent_geodesic(idx.tree.pts + (size_t)(1u + c) * DIM,
                                       query, DIM);
        if (d < nd) { nd = d; nearest = c; }
    }
    uint32_t out[5];
    double dist[5];
    CHECK(wubu_ball_memory_search(&idx, query, 5u, out, dist) == 0,
          "narrow search failed");
    uint32_t returned = 0u;
    int leaf_ok = 1;
    for (uint32_t j = 0; j < 5u; ++j) {
        if (out[j] == UINT32_MAX) continue;
        returned++;
        if (idx.leaves.assign[out[j]] != nearest) leaf_ok = 0;
    }
    CHECK(returned > 0u, "narrow beam returned nothing");
    CHECK(leaf_ok, "beam=1 searched a leaf other than the nearest centroid");
    CHECK(idx.cluster_head[nearest] < idx.cluster_head[nearest + 1u],
          "nearest leaf has no assigned passages");
    wubu_ball_memory_free(&idx);
    free(pts);
}

int main(void)
{
    test_geometry();
    test_tree();
    test_barycenter();
    test_hkmeans();
    test_knn_ordering();
    test_split_and_answer();
    test_index_and_eval();
    test_beam_pruning();
    printf("ball_memory: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
