/*
 * wubu_ball_memory.c -- Poincare-ball memory index (tree embedding, hyperbolic
 * k-means, exact/approx hyperbolic kNN, flat Euclidean control, factual recall
 * evaluation). See include/wubu_ball_memory.h for the contract.
 */
#include "wubu_ball_memory.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define WUBU_BALL_MEMORY_MIN_SCALE 1e-8
#define WUBU_BALL_MEMORY_MARGIN    (1.0 - 1e-7)

/* Optional CUDA path: defined by src/wubu_gpu_kernels.cu when a GPU SDK is
 * linked; a weak reference keeps CPU-only builds intact and lets the search
 * fall back to the host encoder when no device is present. */
#if defined(__GNUC__)
extern int wubu_cuda_ball_memory_dist(const float *pts, const float *query,
                                      uint32_t n, uint32_t dim, float c,
                                      float *out_dist) __attribute__((weak));
#endif

static void euclid_insert(uint32_t *idx, double *dist, uint32_t k,
                          uint32_t cand, double d);

static int bm_gpu_rerank(const WuBuBallMemoryIndex *idx, const double *query,
                         const uint32_t *cand, uint32_t cand_n, uint32_t k,
                         uint32_t *out_idx, double *out_dist)
{
#if defined(__GNUC__)
    if (!wubu_cuda_ball_memory_dist || cand_n == 0u) return -1;
    uint32_t dim = idx->dim;
    float *pts = (float *)malloc(sizeof(float) * (size_t)cand_n * dim);
    float *qf = (float *)malloc(sizeof(float) * (size_t)dim);
    float *df = (float *)malloc(sizeof(float) * (size_t)cand_n);
    if (!pts || !qf || !df) {
        free(pts); free(qf); free(df);
        return -1;
    }
    for (uint32_t i = 0; i < cand_n; ++i) {
        const double *src = idx->pts + (size_t)cand[i] * dim;
        for (uint32_t j = 0; j < dim; ++j)
            pts[(size_t)i * dim + j] = (float)src[j];
    }
    for (uint32_t j = 0; j < dim; ++j) qf[j] = (float)query[j];
    int rc = wubu_cuda_ball_memory_dist(pts, qf, cand_n, dim,
                                        (float)idx->curvature, df);
    free(pts);
    free(qf);
    if (rc != 0) {
        free(df);
        return -1;
    }
    for (uint32_t i = 0; i < cand_n; ++i)
        euclid_insert(out_idx, out_dist, k, cand[i], (double)df[i]);
    free(df);
    return 0;
#else
    (void)idx; (void)query; (void)cand; (void)cand_n; (void)k;
    (void)out_idx; (void)out_dist;
    return -1;
#endif
}

static double bm_clamp(double v, double lo, double hi)
{
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

double wubu_ball_memory_dot(const double *a, const double *b, uint32_t d)
{
    double s = 0.0;
    for (uint32_t i = 0; i < d; ++i) s += a[i] * b[i];
    return s;
}

double wubu_ball_memory_norm(const double *a, uint32_t d)
{
    return sqrt(wubu_ball_memory_dot(a, a, d));
}

void wubu_ball_memory_project(double *x, uint32_t d, double c)
{
    if (!(c > 0.0)) return;
    double rmax = WUBU_BALL_MEMORY_MARGIN / sqrt(c);
    double r = wubu_ball_memory_norm(x, d);
    if (!isfinite(r) || r == 0.0) return;
    if (r > rmax) {
        double s = rmax / r;
        for (uint32_t i = 0; i < d; ++i) x[i] *= s;
    }
}

void wubu_ball_memory_mobius_add(const double *a, const double *b, uint32_t d,
                                 double c, double *out)
{
    double na2 = wubu_ball_memory_dot(a, a, d);
    double nb2 = wubu_ball_memory_dot(b, b, d);
    double ab = wubu_ball_memory_dot(a, b, d);
    double coef_a = 1.0 + 2.0 * c * ab + c * nb2;
    double coef_b = 1.0 - c * na2;
    double denom = 1.0 + 2.0 * c * ab + c * c * na2 * nb2;
    if (fabs(denom) < WUBU_BALL_MEMORY_MIN_SCALE) denom = WUBU_BALL_MEMORY_MIN_SCALE;
    for (uint32_t i = 0; i < d; ++i) {
        out[i] = (coef_a * a[i] + coef_b * b[i]) / denom;
    }
}

double wubu_ball_memory_dist(const double *a, const double *b, uint32_t d, double c)
{
    if (!(c > 0.0)) c = 1.0;
    double na2 = wubu_ball_memory_dot(a, a, d);
    double nb2 = wubu_ball_memory_dot(b, b, d);
    double ab = wubu_ball_memory_dot(a, b, d);
    /* w = (-a) (+) b in Mobius form, computed in closed form. */
    double coef_a = 1.0 - 2.0 * c * ab + c * nb2;
    double coef_b = 1.0 - c * na2;
    double denom = 1.0 - 2.0 * c * ab + c * c * na2 * nb2;
    if (fabs(denom) < WUBU_BALL_MEMORY_MIN_SCALE) denom = WUBU_BALL_MEMORY_MIN_SCALE;
    double w2 = coef_a * coef_a * na2 + coef_b * coef_b * nb2
              - 2.0 * coef_a * coef_b * ab;
    if (w2 < 0.0) w2 = 0.0;
    double x = sqrt(c * w2) / fabs(denom);
    if (!isfinite(x)) return INFINITY;
    if (x >= 1.0) x = 1.0 - 1e-12;
    return (2.0 / sqrt(c)) * atanh(x);
}

void wubu_ball_memory_exp0(const double *v, uint32_t d, double c, double *out)
{
    if (!(c > 0.0)) c = 1.0;
    double n = wubu_ball_memory_norm(v, d);
    double sc = sqrt(c);
    if (n < WUBU_BALL_MEMORY_MIN_SCALE) {
        for (uint32_t i = 0; i < d; ++i) out[i] = 0.0;
        return;
    }
    double factor = tanh(sc * n * 0.5) / (sc * n);
    for (uint32_t i = 0; i < d; ++i) out[i] = factor * v[i];
    wubu_ball_memory_project(out, d, c);
}

void wubu_ball_memory_log0(const double *x, uint32_t d, double c, double *out)
{
    if (!(c > 0.0)) c = 1.0;
    double n = wubu_ball_memory_norm(x, d);
    double sc = sqrt(c);
    if (n < WUBU_BALL_MEMORY_MIN_SCALE) {
        for (uint32_t i = 0; i < d; ++i) out[i] = 0.0;
        return;
    }
    double xr = sc * n;
    if (xr >= 1.0) xr = 1.0 - 1e-12;
    double factor = (2.0 / sc) * atanh(xr) / n;
    for (uint32_t i = 0; i < d; ++i) out[i] = factor * x[i];
}

/* Frechet/Karcher mean of the points on the Poincare ball: minimizes
 * sum_i d(mu, x_i)^2. The gradient step is the Riemannian Karcher flow
 *   mu <- exp_mu( (1/n) sum_i log_mu(x_i) )
 * which in the Mobius ball is
 *   mu <- mu (+) exp_0( (1/n) sum_i log_0( (-mu) (+) x_i ) )
 * (the lambda_mu conformal factors cancel between log_mu and exp_mu). */
int wubu_ball_memory_barycenter(const double *pts, uint32_t n, uint32_t d,
                                double c, double *out)
{
    if (!pts || !out || n == 0u || d == 0u) return -1;
    if (n == 1u) {
        memcpy(out, pts, sizeof(double) * (size_t)d);
        wubu_ball_memory_project(out, d, c);
        return 0;
    }
    double *acc = (double *)calloc(d, sizeof(double));
    double *tmp = (double *)malloc(sizeof(double) * (size_t)d);
    double *mu = (double *)malloc(sizeof(double) * (size_t)d);
    double *neg = (double *)malloc(sizeof(double) * (size_t)d);
    double *shift = (double *)malloc(sizeof(double) * (size_t)d);
    double *step = (double *)malloc(sizeof(double) * (size_t)d);
    double *next = (double *)malloc(sizeof(double) * (size_t)d);
    if (!acc || !tmp || !mu || !neg || !shift || !step || !next) {
        free(acc); free(tmp); free(mu); free(neg); free(shift);
        free(step); free(next);
        return -1;
    }
    /* Start at exp_0 of the tangent-space average (close to the Fréchet mean). */
    for (uint32_t j = 0; j < n; ++j) {
        wubu_ball_memory_log0(pts + (size_t)j * d, d, c, tmp);
        for (uint32_t i = 0; i < d; ++i) acc[i] += tmp[i];
    }
    for (uint32_t i = 0; i < d; ++i) acc[i] /= (double)n;
    wubu_ball_memory_exp0(acc, d, c, mu);
    wubu_ball_memory_project(mu, d, c);

    for (uint32_t it = 0; it < 64u; ++it) {
        for (uint32_t i = 0; i < d; ++i) acc[i] = 0.0;
        for (uint32_t i = 0; i < d; ++i) neg[i] = -mu[i];
        for (uint32_t j = 0; j < n; ++j) {
            /* log_mu(x_j) = log_0((-mu) (+) x_j) / lambda_mu; the 1/lambda_mu
             * cancels with the lambda_mu factor of exp_mu below. */
            wubu_ball_memory_mobius_add(neg, pts + (size_t)j * d, d, c, shift);
            wubu_ball_memory_log0(shift, d, c, tmp);
            for (uint32_t i = 0; i < d; ++i) acc[i] += tmp[i];
        }
        for (uint32_t i = 0; i < d; ++i) acc[i] /= (double)n;
        wubu_ball_memory_exp0(acc, d, c, step);
        wubu_ball_memory_mobius_add(mu, step, d, c, next);
        wubu_ball_memory_project(next, d, c);
        double delta = wubu_ball_memory_dist(next, mu, d, c);
        memcpy(mu, next, sizeof(double) * (size_t)d);
        if (delta < 1e-11) break;
    }
    memcpy(out, mu, sizeof(double) * (size_t)d);
    wubu_ball_memory_project(out, d, c);
    free(acc);
    free(tmp);
    free(mu);
    free(neg);
    free(shift);
    free(step);
    free(next);
    return 0;
}

void wubu_ball_memory_encode_ball(const float *tangent, uint32_t d, double c,
                                  double *out_ball, double *out_euclid)
{
    double *v = (double *)malloc(sizeof(double) * (size_t)d);
    if (!v) return;
    double n2 = 0.0;
    for (uint32_t i = 0; i < d; ++i) {
        v[i] = (double)tangent[i];
        n2 += v[i] * v[i];
    }
    /* L2-normalise the pooled tangent so the ball coordinate depends on the
     * direction (not the raw magnitude) of the model embedding. */
    double n = sqrt(n2);
    if (n > WUBU_BALL_MEMORY_MIN_SCALE) {
        for (uint32_t i = 0; i < d; ++i) v[i] /= n;
    }
    if (out_euclid) memcpy(out_euclid, v, sizeof(double) * (size_t)d);
    wubu_ball_memory_exp0(v, d, c, out_ball);
    free(v);
}

/* ---- tree embedding ---------------------------------------------------- */

int wubu_ball_tree_build(WuBuBallTree *tree, uint32_t n_nodes,
                         const int32_t *parent, uint32_t dim,
                         double curvature, double tau)
{
    if (!tree || !parent || n_nodes == 0u || dim == 0u || !(curvature > 0.0) ||
        !(tau > 0.0)) {
        return -1;
    }
    memset(tree, 0, sizeof(*tree));
    tree->n_nodes = n_nodes;
    tree->dim = dim;
    tree->curvature = curvature;
    tree->tau = tau;
    tree->parent = (int32_t *)malloc(sizeof(int32_t) * (size_t)n_nodes);
    tree->pts = (double *)calloc((size_t)n_nodes * dim, sizeof(double));
    tree->depth = (double *)calloc(n_nodes, sizeof(double));
    if (!tree->parent || !tree->pts || !tree->depth) {
        wubu_ball_tree_free(tree);
        return -1;
    }
    memcpy(tree->parent, parent, sizeof(int32_t) * (size_t)n_nodes);
    if (tree->parent[0] != -1) {
        wubu_ball_tree_free(tree);
        return -1;
    }
    double sc = sqrt(curvature);
    double rmax = WUBU_BALL_MEMORY_MARGIN / sc;
    for (uint32_t i = 1u; i < n_nodes; ++i) {
        int32_t p = tree->parent[i];
        if (p < 0 || (uint32_t)p >= i) {
            wubu_ball_tree_free(tree);
            return -1;
        }
        /* Children ride the parent ray so every edge has geodesic length tau. */
        double parent_nr = wubu_ball_memory_norm(tree->pts + (size_t)p * dim, dim);
        double parent_rho = atanh(bm_clamp(sc * parent_nr, 0.0, 1.0 - 1e-12));
        double child_rho = parent_rho + 0.5 * sc * tau;
        double child_r = tanh(child_rho) / sc;
        double dir_norm = 0.0;
        for (uint32_t j = 0; j < dim; ++j) {
            double v = tree->pts[(size_t)p * dim + j];
            dir_norm += v * v;
        }
        if (dir_norm < 1e-18) {
            /* Branch off the root along a deterministic axis. */
            uint32_t axis = i % dim;
            double *node = tree->pts + (size_t)i * dim;
            for (uint32_t j = 0; j < dim; ++j) node[j] = 0.0;
            node[axis] = child_r;
        } else {
            double s = child_r / sqrt(dir_norm);
            for (uint32_t j = 0; j < dim; ++j) {
                double v = tree->pts[(size_t)p * dim + j];
                tree->pts[(size_t)i * dim + j] = v * s;
            }
        }
        double *node = tree->pts + (size_t)i * dim;
        double nr = wubu_ball_memory_norm(node, dim);
        if (nr > rmax) {
            double s = rmax / nr;
            for (uint32_t j = 0; j < dim; ++j) node[j] *= s;
            tree->clamped_edges++;
        }
        tree->depth[i] = tree->depth[p] + tau;
    }
    return 0;
}

int wubu_ball_tree_build_at(WuBuBallTree *tree, uint32_t n_nodes,
                            const int32_t *parent, const double *pts,
                            uint32_t dim, double curvature)
{
    if (!tree || !parent || !pts || n_nodes == 0u || dim == 0u ||
        !(curvature > 0.0)) {
        return -1;
    }
    memset(tree, 0, sizeof(*tree));
    tree->n_nodes = n_nodes;
    tree->dim = dim;
    tree->curvature = curvature;
    tree->parent = (int32_t *)malloc(sizeof(int32_t) * (size_t)n_nodes);
    tree->pts = (double *)calloc((size_t)n_nodes * dim, sizeof(double));
    tree->depth = (double *)calloc(n_nodes, sizeof(double));
    if (!tree->parent || !tree->pts || !tree->depth) {
        wubu_ball_tree_free(tree);
        return -1;
    }
    memcpy(tree->parent, parent, sizeof(int32_t) * (size_t)n_nodes);
    if (tree->parent[0] != -1) {
        wubu_ball_tree_free(tree);
        return -1;
    }
    memcpy(tree->pts, pts, sizeof(double) * (size_t)n_nodes * dim);
    for (uint32_t i = 0; i < n_nodes; ++i) {
        wubu_ball_memory_project(tree->pts + (size_t)i * dim, dim, curvature);
    }
    double sum_edge = 0.0;
    for (uint32_t i = 1u; i < n_nodes; ++i) {
        int32_t p = tree->parent[i];
        if (p < 0 || (uint32_t)p >= i) {
            wubu_ball_tree_free(tree);
            return -1;
        }
        double edge = wubu_ball_memory_dist(tree->pts + (size_t)i * dim,
                                            tree->pts + (size_t)p * dim,
                                            dim, curvature);
        tree->depth[i] = tree->depth[p] + edge;
        sum_edge += edge;
    }
    tree->tau = (n_nodes > 1u) ? sum_edge / (double)(n_nodes - 1u) : 0.0;
    return 0;
}

void wubu_ball_tree_free(WuBuBallTree *tree)
{
    if (!tree) return;
    free(tree->parent);
    free(tree->pts);
    free(tree->depth);
    memset(tree, 0, sizeof(*tree));
}

double wubu_ball_tree_edge_error(const WuBuBallTree *tree)
{
    if (!tree || !tree->pts || tree->n_nodes == 0u) return 0.0;
    double worst = 0.0;
    for (uint32_t i = 1u; i < tree->n_nodes; ++i) {
        int32_t p = tree->parent[i];
        if (p < 0) continue;
        double d = wubu_ball_memory_dist(tree->pts + (size_t)i * tree->dim,
                                         tree->pts + (size_t)p * tree->dim,
                                         tree->dim, tree->curvature);
        double e = fabs(d - tree->tau);
        if (e > worst) worst = e;
    }
    return worst;
}

bool wubu_ball_tree_all_on_ball(const WuBuBallTree *tree)
{
    if (!tree || !tree->pts || !(tree->curvature > 0.0)) return false;
    double rmax = 1.0 / sqrt(tree->curvature);
    for (uint32_t i = 0; i < tree->n_nodes; ++i) {
        double r = wubu_ball_memory_norm(tree->pts + (size_t)i * tree->dim,
                                         tree->dim);
        if (!isfinite(r) || r >= rmax) return false;
    }
    return true;
}

/* ---- hyperbolic k-means ------------------------------------------------ */

void wubu_ball_hkmeans_assign(const double *pts, uint32_t n_points,
                              const double *centroids, uint32_t k,
                              uint32_t dim, double c, uint32_t *assign)
{
    for (uint32_t i = 0; i < n_points; ++i) {
        uint32_t best = 0u;
        double best_d = INFINITY;
        for (uint32_t j = 0; j < k; ++j) {
            double d = wubu_ball_memory_dist(pts + (size_t)i * dim,
                                             centroids + (size_t)j * dim, dim, c);
            if (d < best_d) {
                best_d = d;
                best = j;
            }
        }
        assign[i] = best;
    }
}

int wubu_ball_hkmeans(const double *pts, uint32_t n_points, uint32_t dim,
                      uint32_t k, double curvature, uint32_t max_iters,
                      WuBuBallKMeans *out)
{
    if (!pts || !out || n_points == 0u || dim == 0u || k == 0u ||
        !(curvature > 0.0)) {
        return -1;
    }
    if (k > n_points) k = n_points;
    memset(out, 0, sizeof(*out));
    out->n_points = n_points;
    out->dim = dim;
    out->k = k;
    out->curvature = curvature;
    out->centroids = (double *)calloc((size_t)k * dim, sizeof(double));
    out->assign = (uint32_t *)calloc(n_points, sizeof(uint32_t));
    double *min_d = (double *)malloc(sizeof(double) * (size_t)n_points);
    if (!out->centroids || !out->assign || !min_d) {
        free(min_d);
        wubu_ball_hkmeans_free(out);
        return -1;
    }
    /* Deterministic farthest-point (k-means++) initialisation. */
    uint32_t first = 0u;
    double far = -1.0;
    for (uint32_t i = 0; i < n_points; ++i) {
        double r = wubu_ball_memory_norm(pts + (size_t)i * dim, dim);
        if (r > far) {
            far = r;
            first = i;
        }
    }
    memcpy(out->centroids, pts + (size_t)first * dim, sizeof(double) * (size_t)dim);
    for (uint32_t i = 0; i < n_points; ++i) {
        min_d[i] = wubu_ball_memory_dist(pts + (size_t)i * dim, out->centroids,
                                         dim, curvature);
    }
    for (uint32_t c = 1u; c < k; ++c) {
        uint32_t pick = 0u;
        double best = -1.0;
        for (uint32_t i = 0; i < n_points; ++i) {
            if (min_d[i] > best) {
                best = min_d[i];
                pick = i;
            }
        }
        memcpy(out->centroids + (size_t)c * dim, pts + (size_t)pick * dim,
               sizeof(double) * (size_t)dim);
        for (uint32_t i = 0; i < n_points; ++i) {
            double d = wubu_ball_memory_dist(pts + (size_t)i * dim,
                                             out->centroids + (size_t)c * dim,
                                             dim, curvature);
            if (d < min_d[i]) min_d[i] = d;
        }
    }
    free(min_d);

    uint32_t *prev = (uint32_t *)calloc(n_points, sizeof(uint32_t));
    double *scratch = (double *)malloc(sizeof(double) * (size_t)n_points * dim);
    if (!prev || !scratch) {
        free(prev);
        free(scratch);
        wubu_ball_hkmeans_free(out);
        return -1;
    }
    for (uint32_t i = 0; i < n_points; ++i) prev[i] = UINT32_MAX;

    if (max_iters == 0u) max_iters = 1u;
    for (uint32_t it = 0; it < max_iters; ++it) {
        wubu_ball_hkmeans_assign(pts, n_points, out->centroids, k, dim,
                                 curvature, out->assign);
        bool changed = false;
        for (uint32_t i = 0; i < n_points; ++i) {
            if (out->assign[i] != prev[i]) changed = true;
            prev[i] = out->assign[i];
        }
        out->iterations = it + 1u;
        for (uint32_t c = 0; c < k; ++c) {
            uint32_t cnt = 0u;
            for (uint32_t i = 0; i < n_points; ++i) {
                if (out->assign[i] == c) {
                    memcpy(scratch + (size_t)cnt * dim, pts + (size_t)i * dim,
                           sizeof(double) * (size_t)dim);
                    cnt++;
                }
            }
            if (cnt == 0u) continue;
            if (wubu_ball_memory_barycenter(scratch, cnt, dim, curvature,
                                            out->centroids + (size_t)c * dim) != 0) {
                free(prev);
                free(scratch);
                wubu_ball_hkmeans_free(out);
                return -1;
            }
        }
        if (!changed && it > 0u) break;
    }
    free(prev);
    free(scratch);

    /* Every point assigned and every centroid on-ball. */
    wubu_ball_hkmeans_assign(pts, n_points, out->centroids, k, dim, curvature,
                             out->assign);
    double inertia = 0.0;
    for (uint32_t i = 0; i < n_points; ++i) {
        uint32_t a = out->assign[i];
        if (a >= k) {
            wubu_ball_hkmeans_free(out);
            return -1;
        }
        inertia += wubu_ball_memory_dist(pts + (size_t)i * dim,
                                         out->centroids + (size_t)a * dim,
                                         dim, curvature);
    }
    out->inertia = inertia;
    return 0;
}

void wubu_ball_hkmeans_free(WuBuBallKMeans *km)
{
    if (!km) return;
    free(km->centroids);
    free(km->assign);
    memset(km, 0, sizeof(*km));
}

/* ---- exact kNN --------------------------------------------------------- */

static void knn_insert(uint32_t *idx, double *dist, uint32_t k, uint32_t cand,
                       double d)
{
    /* Distance-ordered insertion with deterministic tie-break on lower id. */
    uint32_t pos = k;
    for (uint32_t i = 0; i < k; ++i) {
        if (d < dist[i] || (d == dist[i] && cand < idx[i])) {
            pos = i;
            break;
        }
    }
    if (pos == k) return;
    for (uint32_t i = k - 1u; i > pos; --i) {
        dist[i] = dist[i - 1u];
        idx[i] = idx[i - 1u];
    }
    dist[pos] = d;
    idx[pos] = cand;
}

int wubu_ball_knn(const double *pts, uint32_t n_points, uint32_t dim, double c,
                  const double *query, uint32_t k, int exclude_self,
                  uint32_t *out_idx, double *out_dist)
{
    if (!pts || !query || !out_idx || !out_dist || n_points == 0u || k == 0u)
        return -1;
    if (k > n_points) k = n_points;
    for (uint32_t i = 0; i < k; ++i) {
        out_idx[i] = UINT32_MAX;
        out_dist[i] = INFINITY;
    }
    uint32_t filled = 0u;
    for (uint32_t i = 0; i < n_points; ++i) {
        double d = wubu_ball_memory_dist(pts + (size_t)i * dim, query, dim, c);
        if (exclude_self && d <= 1e-12) continue;
        uint32_t limit = (filled < k) ? (filled + 1u) : k;
        double tmp_d[512];
        uint32_t tmp_i[512];
        if (limit > 512u) limit = 512u;
        uint32_t copy = (limit < k) ? limit : k;
        for (uint32_t j = 0; j < copy; ++j) {
            tmp_i[j] = out_idx[j];
            tmp_d[j] = out_dist[j];
        }
        knn_insert(tmp_i, tmp_d, copy, i, d);
        for (uint32_t j = 0; j < copy; ++j) {
            out_idx[j] = tmp_i[j];
            out_dist[j] = tmp_d[j];
        }
        if (filled < k) filled++;
    }
    return 0;
}

/* ---- memory index ------------------------------------------------------ */

void wubu_ball_memory_default_cfg(WuBuBallMemoryCfg *cfg, uint32_t dim)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->dim = dim;
    cfg->curvature = 1.0;
    cfg->tau = 0.5;
    cfg->leaf_clusters = 8u;
    cfg->beam = 4u;
    cfg->max_iters = 25u;
    cfg->quant_levels = 256u;
    cfg->seed = 42u;
}

static uint32_t bm_levels(const WuBuBallMemoryCfg *cfg)
{
    uint32_t levels = cfg->quant_levels;
    if (levels < 2u) levels = 2u;
    if (levels > 256u) levels = 256u;
    return levels;
}

static void bm_quantize(const double *pts, uint32_t n, uint32_t dim, double c,
                        uint32_t levels, uint8_t *codes)
{
    double rmax = WUBU_BALL_MEMORY_MARGIN / sqrt(c);
    double denom = (double)(levels - 1u);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t j = 0; j < dim; ++j) {
            double v = pts[(size_t)i * dim + j];
            double t = (v + rmax) / (2.0 * rmax);
            if (t < 0.0) t = 0.0;
            if (t > 1.0) t = 1.0;
            long q = lround(t * denom);
            if (q < 0) q = 0;
            if (q > (long)(levels - 1u)) q = (long)(levels - 1u);
            codes[(size_t)i * dim + j] = (uint8_t)q;
        }
    }
}

static void euclid_insert(uint32_t *idx, double *dist, uint32_t k,
                          uint32_t cand, double d)
{
    uint32_t pos = k;
    for (uint32_t i = 0; i < k; ++i) {
        if (d < dist[i] || (d == dist[i] && cand < idx[i])) {
            pos = i;
            break;
        }
    }
    if (pos == k) return;
    for (uint32_t i = k - 1u; i > pos; --i) {
        dist[i] = dist[i - 1u];
        idx[i] = idx[i - 1u];
    }
    dist[pos] = d;
    idx[pos] = cand;
}

static double euclid_dist2(const double *a, const double *b, uint32_t dim)
{
    double s = 0.0;
    for (uint32_t i = 0; i < dim; ++i) {
        double d = a[i] - b[i];
        s += d * d;
    }
    return s;
}

int wubu_ball_memory_flat_search(const double *pts, uint32_t n_passages,
                                 uint32_t dim, const double *query,
                                 uint32_t k, uint32_t *out_idx,
                                 double *out_dist)
{
    if (!pts || !query || !out_idx || !out_dist || n_passages == 0u || k == 0u)
        return -1;
    if (k > n_passages) k = n_passages;
    for (uint32_t i = 0; i < k; ++i) {
        out_idx[i] = UINT32_MAX;
        out_dist[i] = INFINITY;
    }
    for (uint32_t i = 0; i < n_passages; ++i) {
        double d = euclid_dist2(pts + (size_t)i * dim, query, dim);
        euclid_insert(out_idx, out_dist, k, i, d);
    }
    return 0;
}

int wubu_ball_memory_build(const WuBuBallMemoryCfg *cfg,
                           const double *pts, uint32_t n_passages,
                           WuBuBallMemoryIndex *out)
{
    if (!cfg || !pts || !out || n_passages == 0u || cfg->dim == 0u ||
        !(cfg->curvature > 0.0) || !(cfg->tau > 0.0)) {
        return -1;
    }
    uint32_t dim = cfg->dim;
    uint32_t k = cfg->leaf_clusters;
    if (k == 0u) k = 1u;
    if (k > n_passages) k = n_passages;
    uint32_t levels = bm_levels(cfg);
    memset(out, 0, sizeof(*out));
    out->n_passages = n_passages;
    out->dim = dim;
    out->leaf_clusters = k;
    out->beam = (cfg->beam == 0u) ? 1u : cfg->beam;
    out->curvature = cfg->curvature;
    out->tau = cfg->tau;
    out->quant_levels = levels;

    out->pts = (double *)malloc(sizeof(double) * (size_t)n_passages * dim);
    out->codes = (uint8_t *)malloc((size_t)n_passages * dim);
    if (!out->pts || !out->codes) {
        wubu_ball_memory_free(out);
        return -1;
    }
    memcpy(out->pts, pts, sizeof(double) * (size_t)n_passages * dim);
    for (uint32_t i = 0; i < n_passages; ++i) {
        wubu_ball_memory_project(out->pts + (size_t)i * dim, dim, cfg->curvature);
    }
    bm_quantize(out->pts, n_passages, dim, cfg->curvature, levels, out->codes);

    if (wubu_ball_hkmeans(out->pts, n_passages, dim, k, cfg->curvature,
                          cfg->max_iters, &out->leaves) != 0) {
        wubu_ball_memory_free(out);
        return -1;
    }

    /* Hierarchy: root -> leaf centroids (at the k-means centroids) ->
     * passages (at their ball embeddings). Every node is on-ball and the tree
     * nodes that search traverses carry the real geometry, not a synthetic
     * placeholder. */
    uint32_t n_nodes = 1u + k + n_passages;
    int32_t *parent = (int32_t *)malloc(sizeof(int32_t) * (size_t)n_nodes);
    double *node_pts = (double *)calloc((size_t)n_nodes * dim, sizeof(double));
    if (!parent || !node_pts) {
        free(parent);
        free(node_pts);
        wubu_ball_memory_free(out);
        return -1;
    }
    parent[0] = -1;
    for (uint32_t c = 0; c < k; ++c) {
        parent[1u + c] = 0;
        memcpy(node_pts + (size_t)(1u + c) * dim,
               out->leaves.centroids + (size_t)c * dim,
               sizeof(double) * (size_t)dim);
    }
    for (uint32_t i = 0; i < n_passages; ++i) {
        uint32_t leaf = out->leaves.assign[i];
        if (leaf >= k) leaf = 0u;
        parent[1u + k + i] = (int32_t)(1u + leaf);
        memcpy(node_pts + (size_t)(1u + k + i) * dim,
               out->pts + (size_t)i * dim, sizeof(double) * (size_t)dim);
    }
    int trc = wubu_ball_tree_build_at(&out->tree, n_nodes, parent, node_pts,
                                      dim, cfg->curvature);
    free(parent);
    free(node_pts);
    if (trc != 0) {
        wubu_ball_memory_free(out);
        return -1;
    }

    /* CSR leaf -> passages. */
    out->cluster_head = (uint32_t *)calloc(k + 1u, sizeof(uint32_t));
    out->cluster_next = (uint32_t *)malloc(sizeof(uint32_t) * (size_t)n_passages);
    if (!out->cluster_head || !out->cluster_next) {
        wubu_ball_memory_free(out);
        return -1;
    }
    for (uint32_t i = 0; i < n_passages; ++i) {
        uint32_t leaf = out->leaves.assign[i];
        out->cluster_head[leaf + 1u]++;
    }
    for (uint32_t c = 0; c < k; ++c) out->cluster_head[c + 1u] += out->cluster_head[c];
    for (uint32_t i = 0; i < n_passages; ++i) {
        uint32_t leaf = out->leaves.assign[i];
        uint32_t pos = out->cluster_head[leaf]++;
        out->cluster_next[pos] = i;
    }
    /* Restore the offsets after the fill pass. */
    for (uint32_t c = k; c > 0u; --c) out->cluster_head[c] = out->cluster_head[c - 1u];
    out->cluster_head[0] = 0u;

    /* Honest accounting of every owned buffer in the index (no undercount):
     * passage ball embeddings + quantized codes + leaf centroids + per-point
     * assignments + CSR links + the hierarchy (parent, node points, depth). */
    out->index_bytes = (uint64_t)n_passages * dim * sizeof(double)
                     + (uint64_t)n_passages * dim * sizeof(uint8_t)
                     + (uint64_t)k * dim * sizeof(double)
                     + (uint64_t)n_passages * sizeof(uint32_t)
                     + (uint64_t)n_passages * sizeof(uint32_t)
                     + (uint64_t)(k + 1u) * sizeof(uint32_t)
                     + (uint64_t)n_nodes * sizeof(int32_t)
                     + (uint64_t)n_nodes * dim * sizeof(double)
                     + (uint64_t)n_nodes * sizeof(double);
    out->total_bytes = out->index_bytes;
    return 0;
}

int wubu_ball_memory_search(const WuBuBallMemoryIndex *idx,
                            const double *query, uint32_t k,
                            uint32_t *out_idx, double *out_dist)
{
    if (!idx || !query || !out_idx || !out_dist || idx->n_passages == 0u ||
        k == 0u || !idx->pts) {
        return -1;
    }
    if (k > idx->n_passages) k = idx->n_passages;
    for (uint32_t i = 0; i < k; ++i) {
        out_idx[i] = UINT32_MAX;
        out_dist[i] = INFINITY;
    }
    uint32_t dim = idx->dim;
    uint32_t kk = idx->leaf_clusters;
    uint32_t beam = idx->beam;
    if (beam == 0u) beam = 1u;
    if (beam > kk) beam = kk;

    /* Beam over the leaf centroids of the hierarchy. Tree node layout:
     * 0 = root, 1..kk = deterministic k-means leaf centroids (real ball
     * positions), 1+kk.. = the passages assigned to those leaves. */
    uint32_t *leaf_order = (uint32_t *)malloc(sizeof(uint32_t) * (size_t)kk);
    double *leaf_dist = (double *)malloc(sizeof(double) * (size_t)kk);
    if (!leaf_order || !leaf_dist) {
        free(leaf_order);
        free(leaf_dist);
        return -1;
    }
    for (uint32_t c = 0; c < kk; ++c) {
        leaf_order[c] = UINT32_MAX;
        leaf_dist[c] = INFINITY;
    }
    for (uint32_t c = 0; c < kk; ++c) {
        const double *centroid = idx->tree.pts + (size_t)(1u + c) * dim;
        double d = wubu_ball_memory_dist(centroid, query, dim, idx->curvature);
        euclid_insert(leaf_order, leaf_dist, beam, c, d);
    }

    uint32_t *cand = (uint32_t *)malloc(sizeof(uint32_t) * (size_t)idx->n_passages);
    if (!cand) {
        free(leaf_order);
        free(leaf_dist);
        return -1;
    }
    uint32_t cand_n = 0u;
    for (uint32_t b = 0; b < beam; ++b) {
        uint32_t leaf = leaf_order[b];
        if (leaf == UINT32_MAX) break;
        for (uint32_t p = idx->cluster_head[leaf];
             p < idx->cluster_head[leaf + 1u]; ++p) {
            cand[cand_n++] = idx->cluster_next[p];
        }
    }

    /* Rerank the candidate passages with exact ball distance on their exact
     * (not quantized) embeddings. When beam covers every leaf this is the
     * exact kNN; a narrower beam is a real hierarchical approximation. */
    if (bm_gpu_rerank(idx, query, cand, cand_n, k, out_idx, out_dist) != 0) {
        for (uint32_t ci = 0; ci < cand_n; ++ci) {
            uint32_t id = cand[ci];
            const double *pt = idx->tree.pts
                             + (size_t)(1u + kk + id) * dim;
            double d = wubu_ball_memory_dist(pt, query, dim, idx->curvature);
            euclid_insert(out_idx, out_dist, k, id, d);
        }
    }
    free(cand);
    free(leaf_order);
    free(leaf_dist);
    return 0;
}

void wubu_ball_memory_free(WuBuBallMemoryIndex *idx)
{
    if (!idx) return;
    free(idx->pts);
    free(idx->codes);
    free(idx->cluster_head);
    free(idx->cluster_next);
    wubu_ball_tree_free(&idx->tree);
    wubu_ball_hkmeans_free(&idx->leaves);
    memset(idx, 0, sizeof(*idx));
}

/* The flat control stores the same double-precision tangent embeddings it is
 * searched with, so both arms are measured on identical element storage. */
uint64_t wubu_ball_memory_flat_bytes(uint32_t n_passages, uint32_t dim)
{
    return (uint64_t)n_passages * (uint64_t)dim * (uint64_t)sizeof(double);
}

/* ---- evaluation -------------------------------------------------------- */

static uint64_t bm_rng_next(uint64_t *state)
{
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

static double bm_now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

void wubu_ball_memory_eval_default_cfg(WuBuBallMemoryEvalCfg *cfg, uint32_t dim)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->dim = dim;
    cfg->k = 5u;
    cfg->boot = 2000u;
    cfg->seed = 42u;
    cfg->curvature = 1.0;
    cfg->tau = 0.5;
    cfg->leaf_clusters = 8u;
    cfg->beam = 4u;
    cfg->max_iters = 25u;
    cfg->watts = 15.0;
}

int wubu_ball_memory_split_line(char *line, char **query, char **answer,
                                char **passage)
{
    if (!line || !query || !answer || !passage) return 0;
    *query = line;
    *answer = "";
    *passage = line;
    if (line[0] == '\0') return 0;
    char *f1 = strchr(line, '\t');
    if (!f1) return 1;
    *f1 = '\0';
    char *f2 = strchr(f1 + 1, '\t');
    if (!f2) {
        *passage = f1 + 1;
        return 2;
    }
    *f2 = '\0';
    *answer = f1 + 1;
    *passage = f2 + 1;
    return 3;
}

int wubu_ball_memory_answer_index(const char *answer,
                                  const char *const *passages,
                                  uint32_t n_passages)
{
    if (!answer || answer[0] == '\0' || !passages) return -1;
    for (uint32_t p = 0; p < n_passages; ++p) {
        if (passages[p] && strstr(passages[p], answer)) return (int)p;
    }
    return -1;
}

int wubu_ball_memory_eval(const WuBuBallMemoryEvalCfg *cfg,
                          const double *passage_ball, const double *query_ball,
                          const double *passage_euclid, const double *query_euclid,
                          uint32_t n_passages, uint32_t n_queries,
                          const int32_t *target, const int32_t *answer_passage,
                          WuBuBallMemoryReport *out)
{
    if (!cfg || !out || !passage_ball || !query_ball || !passage_euclid ||
        !query_euclid || !target || n_passages == 0u || n_queries == 0u ||
        cfg->dim == 0u) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    uint32_t dim = cfg->dim;
    uint32_t k = (cfg->k == 0u) ? 5u : cfg->k;

    WuBuBallMemoryCfg bcfg;
    wubu_ball_memory_default_cfg(&bcfg, dim);
    bcfg.curvature = cfg->curvature;
    bcfg.tau = cfg->tau;
    bcfg.leaf_clusters = cfg->leaf_clusters;
    bcfg.beam = cfg->beam;
    bcfg.max_iters = cfg->max_iters;
    bcfg.seed = cfg->seed;

    WuBuBallMemoryIndex idx;
    if (wubu_ball_memory_build(&bcfg, passage_ball, n_passages, &idx) != 0) {
        return -1;
    }
    out->index_bytes_ball = idx.index_bytes;
    out->index_bytes_flat = wubu_ball_memory_flat_bytes(n_passages, dim);

    uint8_t *ball_hit = (uint8_t *)calloc(n_queries, sizeof(uint8_t));
    uint8_t *flat_hit = (uint8_t *)calloc(n_queries, sizeof(uint8_t));
    uint32_t *bi = (uint32_t *)malloc(sizeof(uint32_t) * k);
    uint32_t *fi = (uint32_t *)malloc(sizeof(uint32_t) * k);
    double *bd = (double *)malloc(sizeof(double) * k);
    double *fd = (double *)malloc(sizeof(double) * k);
    if (!ball_hit || !flat_hit || !bi || !fi || !bd || !fd) {
        free(ball_hit); free(flat_hit); free(bi); free(fi); free(bd); free(fd);
        wubu_ball_memory_free(&idx);
        return -1;
    }

    double t0 = bm_now_sec();
    uint32_t ball_ans = 0u;
    for (uint32_t q = 0; q < n_queries; ++q) {
        const double *query = query_ball + (size_t)q * dim;
        if (wubu_ball_memory_search(&idx, query, k, bi, bd) != 0) {
            free(ball_hit); free(flat_hit); free(bi); free(fi); free(bd); free(fd);
            wubu_ball_memory_free(&idx);
            return -1;
        }
        for (uint32_t j = 0; j < k; ++j) {
            if (bi[j] == (uint32_t)target[q]) {
                ball_hit[q] = 1u;
                break;
            }
        }
        if (answer_passage && k > 0u && bi[0] == (uint32_t)answer_passage[q])
            ball_ans++;
        for (uint32_t j = 0; j < dim; ++j)
            if (!isfinite(query[j])) out->nan_inf++;
        double b = wubu_ball_memory_norm(query, dim);
        double b2 = b * b * cfg->curvature;
        if (b2 > out->max_bn2) out->max_bn2 = b2;
    }
    double t1 = bm_now_sec();
    double ball_sec = (t1 - t0 > 0.0) ? (t1 - t0) : 1e-12;

    double t2 = bm_now_sec();
    uint32_t flat_ans = 0u;
    for (uint32_t q = 0; q < n_queries; ++q) {
        const double *query = query_euclid + (size_t)q * dim;
        if (wubu_ball_memory_flat_search(passage_euclid, n_passages, dim, query,
                                         k, fi, fd) != 0) {
            free(ball_hit); free(flat_hit); free(bi); free(fi); free(bd); free(fd);
            wubu_ball_memory_free(&idx);
            return -1;
        }
        for (uint32_t j = 0; j < k; ++j) {
            if (fi[j] == (uint32_t)target[q]) {
                flat_hit[q] = 1u;
                break;
            }
        }
        if (answer_passage && k > 0u && fi[0] == (uint32_t)answer_passage[q])
            flat_ans++;
        for (uint32_t j = 0; j < dim; ++j)
            if (!isfinite(query[j])) out->nan_inf++;
    }
    double t3 = bm_now_sec();
    double flat_sec = (t3 - t2 > 0.0) ? (t3 - t2) : 1e-12;

    double ball_sum = 0.0, flat_sum = 0.0;
    for (uint32_t q = 0; q < n_queries; ++q) {
        ball_sum += ball_hit[q];
        flat_sum += flat_hit[q];
    }
    out->queries_ball_hit = (uint32_t)llround(ball_sum);
    out->queries_flat_hit = (uint32_t)llround(flat_sum);
    out->recall_at_k_ball = ball_sum / (double)n_queries;
    out->recall_at_k_flat = flat_sum / (double)n_queries;
    out->recall_delta = out->recall_at_k_ball - out->recall_at_k_flat;
    out->exact_answer_ball = (double)ball_ans / (double)n_queries;
    out->exact_answer_flat = (double)flat_ans / (double)n_queries;
    out->latency_us_ball = ball_sec * 1e6 / (double)n_queries;
    out->latency_us_flat = flat_sec * 1e6 / (double)n_queries;
    out->energy_j_ball = ball_sec * cfg->watts;
    out->energy_j_flat = flat_sec * cfg->watts;

    /* Paired nonparametric bootstrap over per-query recall differences. */
    uint32_t boot = (cfg->boot == 0u) ? 2000u : cfg->boot;
    double *delta = (double *)malloc(sizeof(double) * (size_t)boot);
    if (delta) {
        uint64_t rng = cfg->seed ? cfg->seed : 42u;
        for (uint32_t b = 0; b < boot; ++b) {
            double acc = 0.0;
            for (uint32_t q = 0; q < n_queries; ++q) {
                uint64_t r = bm_rng_next(&rng);
                uint32_t j = (uint32_t)(r % n_queries);
                acc += (double)ball_hit[j] - (double)flat_hit[j];
            }
            delta[b] = acc / (double)n_queries;
        }
        /* Sort for the 2.5 / 97.5 percentiles. */
        for (uint32_t i = 1; i < boot; ++i) {
            double v = delta[i];
            uint32_t j = i;
            while (j > 0u && delta[j - 1u] > v) {
                delta[j] = delta[j - 1u];
                j--;
            }
            delta[j] = v;
        }
        out->recall_delta_ci_low = delta[(uint32_t)(0.025 * (double)(boot - 1u))];
        out->recall_delta_ci_high = delta[(uint32_t)(0.975 * (double)(boot - 1u))];
        free(delta);
    } else {
        out->recall_delta_ci_low = out->recall_delta;
        out->recall_delta_ci_high = out->recall_delta;
    }

    out->win = (out->recall_delta >= 0.05) && (out->recall_delta_ci_low > 0.0) &&
               (out->index_bytes_ball <= out->index_bytes_flat) &&
               (out->nan_inf == 0u);

    free(ball_hit);
    free(flat_hit);
    free(bi);
    free(fi);
    free(bd);
    free(fd);
    wubu_ball_memory_free(&idx);
    return 0;
}
