/*
 * wubu_ball_memory.h -- Poincare-ball knowledge-base memory index.
 *
 * Reimplements the WuBuMath tree-embedding / hyperbolic k-means / hyperbolic
 * kNN contracts as one C11 index:
 *   - every tree node and every passage embedding lives strictly inside the
 *     Poincare ball; the tree root sits at the origin and edge geodesic
 *     lengths are approximately tau;
 *   - leaves are clustered with hyperbolic k-means (Mobius/Frechet barycenter),
 *     every point is assigned and every centroid stays on-ball;
 *   - recall is an approximate nearest-neighbour search: a beam over leaf
 *     centroids generates candidates that are reranked by exact ball distance.
 *
 * A matched Euclidean flat index (float32 L2) is provided for the control arm
 * of the G7/G6 factual-recall metric. All curvature, tau, cluster and beam
 * values are supplied by the caller; nothing is hardcoded.
 */
#ifndef WUBU_BALL_MEMORY_H
#define WUBU_BALL_MEMORY_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Poincare ball geometry, curvature c > 0, radius R = 1/sqrt(c). */
double wubu_ball_memory_dot(const double *a, const double *b, uint32_t d);
double wubu_ball_memory_norm(const double *a, uint32_t d);
double wubu_ball_memory_dist(const double *a, const double *b, uint32_t d, double c);
void   wubu_ball_memory_project(double *x, uint32_t d, double c);
void   wubu_ball_memory_exp0(const double *v, uint32_t d, double c, double *out);
void   wubu_ball_memory_log0(const double *x, uint32_t d, double c, double *out);
void   wubu_ball_memory_mobius_add(const double *a, const double *b, uint32_t d,
                                   double c, double *out);
/* Tangent-space average pulled back to the ball (Mobius barycenter). */
int    wubu_ball_memory_barycenter(const double *pts, uint32_t n, uint32_t d,
                                   double c, double *out);

/* Map a mean-pooled Euclidean text embedding into the ball (exp_0) and return
 * the raw tangent vector for the Euclidean control index. */
void wubu_ball_memory_encode_ball(const float *tangent, uint32_t d, double c,
                                  double *out_ball, double *out_euclid);

/* Hierarchical tree embedding: node 0 is the root at the origin, parent[i]
 * gives the parent of node i (-1 for the root). Children sit on the parent
 * ray at geodesic distance tau. */
typedef struct {
    uint32_t n_nodes;
    uint32_t dim;
    double   curvature;
    double   tau;
    int32_t *parent;
    double  *pts;       /* [n_nodes * dim] */
    double  *depth;     /* geodesic distance from the root, [n_nodes] */
    uint32_t clamped_edges;
} WuBuBallTree;

int    wubu_ball_tree_build(WuBuBallTree *tree, uint32_t n_nodes,
                            const int32_t *parent, uint32_t dim,
                            double curvature, double tau);
/* Build a hierarchy whose node positions are supplied by the caller (e.g. the
 * k-means leaf centroids and the passages assigned to them). Every position is
 * projected into the ball; tau is set to the mean edge geodesic length. */
int    wubu_ball_tree_build_at(WuBuBallTree *tree, uint32_t n_nodes,
                               const int32_t *parent, const double *pts,
                               uint32_t dim, double curvature);
void   wubu_ball_tree_free(WuBuBallTree *tree);
double wubu_ball_tree_edge_error(const WuBuBallTree *tree);
bool   wubu_ball_tree_all_on_ball(const WuBuBallTree *tree);

/* Hyperbolic k-means (deterministic farthest-point init, Mobius barycenter). */
typedef struct {
    uint32_t  n_points;
    uint32_t  dim;
    uint32_t  k;
    double    curvature;
    double   *centroids;   /* [k * dim], on-ball */
    uint32_t *assign;      /* [n_points], every point assigned */
    double    inertia;
    uint32_t  iterations;
} WuBuBallKMeans;

int  wubu_ball_hkmeans(const double *pts, uint32_t n_points, uint32_t dim,
                       uint32_t k, double curvature, uint32_t max_iters,
                       WuBuBallKMeans *out);
void wubu_ball_hkmeans_free(WuBuBallKMeans *km);
void wubu_ball_hkmeans_assign(const double *pts, uint32_t n_points,
                              const double *centroids, uint32_t k,
                              uint32_t dim, double c, uint32_t *assign);

/* Exact nearest neighbour and distance-ordered top-k on ball points. */
int wubu_ball_knn(const double *pts, uint32_t n_points, uint32_t dim, double c,
                  const double *query, uint32_t k, int exclude_self,
                  uint32_t *out_idx, double *out_dist);

typedef struct {
    uint32_t dim;
    double   curvature;
    double   tau;
    uint32_t leaf_clusters;
    uint32_t beam;
    uint32_t max_iters;
    uint32_t quant_levels;   /* 0 -> 256 (uint8 codes) */
    uint64_t seed;
} WuBuBallMemoryCfg;

void wubu_ball_memory_default_cfg(WuBuBallMemoryCfg *cfg, uint32_t dim);

typedef struct {
    uint32_t         n_passages;
    uint32_t         dim;
    uint32_t         leaf_clusters;
    uint32_t         beam;
    uint32_t         quant_levels;
    double           curvature;
    double           tau;
    double          *pts;          /* [n_passages * dim] ball points */
    uint8_t         *codes;        /* quantized ball codes, residual index */
    WuBuBallTree     tree;         /* hierarchy over the leaf centroids */
    WuBuBallKMeans   leaves;       /* leaf clustering of every passage */
    uint32_t        *cluster_head; /* [leaf_clusters] CSR offsets */
    uint32_t        *cluster_next; /* [n_passages] CSR links */
    uint64_t         index_bytes;  /* honest total of every owned buffer */
    uint64_t         total_bytes;  /* equals index_bytes (full index) */
} WuBuBallMemoryIndex;

int    wubu_ball_memory_build(const WuBuBallMemoryCfg *cfg,
                              const double *pts, uint32_t n_passages,
                              WuBuBallMemoryIndex *out);
void   wubu_ball_memory_free(WuBuBallMemoryIndex *idx);
int    wubu_ball_memory_search(const WuBuBallMemoryIndex *idx,
                               const double *query, uint32_t k,
                               uint32_t *out_idx, double *out_dist);
/* Euclidean flat control index: exact L2 over the same double-precision
 * tangent embeddings (same element storage as the ball arm). */
uint64_t wubu_ball_memory_flat_bytes(uint32_t n_passages, uint32_t dim);
int    wubu_ball_memory_flat_search(const double *pts, uint32_t n_passages,
                                    uint32_t dim, const double *query,
                                    uint32_t k, uint32_t *out_idx,
                                    double *out_dist);

typedef struct {
    uint32_t dim;
    uint32_t k;             /* recall@k (default 5) */
    uint32_t boot;
    uint32_t seed;
    double   curvature;
    double   tau;
    uint32_t leaf_clusters;
    uint32_t beam;
    uint32_t max_iters;
    double   watts;         /* nominal power for the energy/query estimate */
} WuBuBallMemoryEvalCfg;

typedef struct {
    double   recall_at_k_ball;
    double   recall_at_k_flat;
    double   recall_delta;
    double   recall_delta_ci_low;
    double   recall_delta_ci_high;
    double   exact_answer_ball;
    double   exact_answer_flat;
    uint64_t index_bytes_ball;
    uint64_t index_bytes_flat;
    double   latency_us_ball;
    double   latency_us_flat;
    double   energy_j_ball;
    double   energy_j_flat;
    uint32_t queries_ball_hit;
    uint32_t queries_flat_hit;
    double   max_bn2;
    uint64_t nan_inf;
    bool     win;
} WuBuBallMemoryReport;

void wubu_ball_memory_eval_default_cfg(WuBuBallMemoryEvalCfg *cfg, uint32_t dim);

/* Split a knowledge-base line in place. The advertised format is
 * `query<TAB>answer<TAB>passage`; the 2-field `query<TAB>passage` and the
 * 1-field `passage` (self query) forms are also accepted. Returns the number
 * of fields (0 for an empty line, 1..3 otherwise); missing fields map to "". */
int wubu_ball_memory_split_line(char *line, char **query, char **answer,
                                char **passage);
/* Index of the first passage containing `answer`, or -1 when none does.
 * This is the independent exact-answer ground truth (top-1 answer recall),
 * distinct from recall@k of the supporting passage. */
int wubu_ball_memory_answer_index(const char *answer,
                                  const char *const *passages,
                                  uint32_t n_passages);

/* Evaluate the ball index against the Euclidean flat index on a labelled
 * factual-recall set. `target[i]` is the passage index that answers query i;
 * `answer_passage[i]` (optional, may be NULL) is the ground-truth passage for
 * exact-answer scoring. */
int wubu_ball_memory_eval(const WuBuBallMemoryEvalCfg *cfg,
                          const double *passage_ball, const double *query_ball,
                          const double *passage_euclid, const double *query_euclid,
                          uint32_t n_passages, uint32_t n_queries,
                          const int32_t *target, const int32_t *answer_passage,
                          WuBuBallMemoryReport *out);

#endif /* WUBU_BALL_MEMORY_H */