#define _POSIX_C_SOURCE 200809L

#include "wubu_hive_mesh.h"
#include "wubu_model.h"

#include <math.h>
#include <float.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <time.h>

#define WUBU_MESH_FNV_OFFSET UINT64_C(1469598103934665603)
#define WUBU_MESH_FNV_PRIME  UINT64_C(1099511628211)

/* Bounded per-call stack workspace; larger dimensions fall back to heap. */
#define WUBU_MESH_STACK_DIM 256u

/* Structured internal status codes. Public entry points keep returning -1 on
 * any failure (as documented by the frozen ABI), while the in-file oracle
 * self-test inspects these distinct codes to prove each edge path is distinct. */
#define WUBU_MESH_OK              0
#define WUBU_MESH_ERR_INVALID   (-1)
#define WUBU_MESH_ERR_NONFINITE (-2)
#define WUBU_MESH_ERR_EMPTY     (-3)
#define WUBU_MESH_ERR_CAPACITY  (-4)

/* ------------------------------------------------------------------------- *
 * Small numerical helpers
 * ------------------------------------------------------------------------- */

static bool mesh_finite(double x)
{
    return isfinite(x) != 0;
}

static double mesh_clamp_unit(double x)
{
    if (!mesh_finite(x) || x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;
    return x;
}

static bool mesh_pow2(uint32_t x)
{
    return x != 0u && (x & (x - 1u)) == 0u;
}

static double mesh_norm(const double *v, uint32_t dim)
{
    double s = 0.0;
    for (uint32_t j = 0u; j < dim; j++) s += v[j] * v[j];
    return sqrt(s);
}

static double mesh_dot(const double *a, const double *b, uint32_t dim)
{
    double s = 0.0;
    for (uint32_t j = 0u; j < dim; j++) s += a[j] * b[j];
    return s;
}

static bool mesh_all_finite(const double *v, uint32_t dim)
{
    for (uint32_t j = 0u; j < dim; j++) {
        if (!mesh_finite(v[j])) return false;
    }
    return true;
}

static void mesh_fnvon(uint64_t *h, const void *data, size_t n)
{
    const unsigned char *p = (const unsigned char *)data;
    for (size_t i = 0u; i < n; i++) {
        *h ^= (uint64_t)p[i];
        *h *= WUBU_MESH_FNV_PRIME;
    }
}

/* ------------------------------------------------------------------------- *
 * Configuration validation
 * ------------------------------------------------------------------------- */

int wubu_mesh_config_validate(const WuBuMeshConfig *cfg)
{
    if (!cfg) return -1;
    if (cfg->world_size < 1u || cfg->dim < 1u) return -1;
    if (!mesh_finite(cfg->curvature) || cfg->curvature <= 0.0) return -1;
    if (!mesh_finite(cfg->max_norm_ratio) ||
        cfg->max_norm_ratio <= 0.0 || cfg->max_norm_ratio >= 1.0) return -1;
    if (!mesh_finite(cfg->eps) || cfg->eps <= 0.0) return -1;
    if (cfg->tree_fanout < 2u) return -1;
    if (!mesh_finite(cfg->staleness_decay) ||
        cfg->staleness_decay <= 0.0 || cfg->staleness_decay > 1.0) return -1;
    if (!mesh_finite(cfg->straggler_weight_floor) ||
        cfg->straggler_weight_floor <= 0.0 ||
        cfg->straggler_weight_floor > 1.0) return -1;
    if (!mesh_finite(cfg->outlier_sigma) || cfg->outlier_sigma < 0.0) return -1;
    if (cfg->draft_branch < 1u || cfg->draft_depth < 1u) return -1;
    if (cfg->queue_capacity != 0u &&
        (cfg->queue_capacity < 2u || !mesh_pow2(cfg->queue_capacity))) return -1;
    return 0;
}

/* ------------------------------------------------------------------------- *
 * P2P topology
 * ------------------------------------------------------------------------- */

static int mesh_topology_find(const WuBuMeshTopology *topo, int rank)
{
    for (uint32_t i = 0u; i < topo->count; i++) {
        if (topo->peers[i].rank == rank) return (int)i;
    }
    return -1;
}

int wubu_mesh_topology_init(WuBuMeshTopology *topo, uint32_t capacity)
{
    if (!topo || capacity == 0u) return -1;
    topo->peers = (WuBuMeshPeer *)calloc((size_t)capacity, sizeof(WuBuMeshPeer));
    if (!topo->peers) return -1;
    topo->capacity = capacity;
    topo->count = 0u;
    topo->epoch = 0u;
    return 0;
}

void wubu_mesh_topology_destroy(WuBuMeshTopology *topo)
{
    if (!topo) return;
    free(topo->peers);
    topo->peers = NULL;
    topo->capacity = 0u;
    topo->count = 0u;
    topo->epoch = 0u;
}

int wubu_mesh_topology_join(WuBuMeshTopology *topo, int rank,
                            uint64_t now_ns, uint64_t *out_epoch)
{
    if (!topo || !topo->peers || rank < 0) return -1;
    int pos = mesh_topology_find(topo, rank);
    if (pos < 0) {
        if (topo->count >= topo->capacity) return -1;
        pos = (int)topo->count;
        topo->count++;
        topo->peers[pos].rank = rank;
        topo->peers[pos].latency_ms = 0.0;
    }
    topo->epoch++;
    topo->peers[pos].epoch = topo->epoch;
    topo->peers[pos].last_seen_ns = now_ns;
    topo->peers[pos].state = WUBU_MESH_PEER_ALIVE;
    if (out_epoch) *out_epoch = topo->peers[pos].epoch;
    return 0;
}

int wubu_mesh_topology_leave(WuBuMeshTopology *topo, int rank, uint64_t epoch)
{
    if (!topo || !topo->peers) return -1;
    int pos = mesh_topology_find(topo, rank);
    if (pos < 0) return -1;
    if (epoch < topo->peers[pos].epoch) return -1;
    topo->epoch++;
    topo->peers[pos].epoch = topo->epoch;
    topo->peers[pos].state = WUBU_MESH_PEER_LEFT;
    return 0;
}

int wubu_mesh_topology_heartbeat(WuBuMeshTopology *topo, int rank,
                                 uint64_t now_ns, double latency_ms,
                                 uint64_t epoch)
{
    if (!topo || !topo->peers) return -1;
    if (!mesh_finite(latency_ms) || latency_ms < 0.0) return -1;
    int pos = mesh_topology_find(topo, rank);
    if (pos < 0) return -1;
    if (epoch < topo->peers[pos].epoch) return -1;
    if (topo->peers[pos].state == WUBU_MESH_PEER_LEFT) return -1;
    topo->peers[pos].last_seen_ns = now_ns;
    topo->peers[pos].latency_ms = latency_ms;
    topo->peers[pos].state = WUBU_MESH_PEER_ALIVE;
    return 0;
}

uint64_t wubu_mesh_topology_hash(const WuBuMeshTopology *topo)
{
    if (!topo || !topo->peers) return 0u;
    uint64_t h = WUBU_MESH_FNV_OFFSET;

    uint32_t *order = (uint32_t *)malloc((size_t)(topo->count ? topo->count : 1u) *
                                         sizeof(uint32_t));
    if (!order) return 0u;
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < topo->count; i++) {
        if (topo->peers[i].state != WUBU_MESH_PEER_UNKNOWN) order[n++] = i;
    }
    for (uint32_t i = 1u; i < n; i++) {
        uint32_t key = order[i];
        uint32_t j = i;
        while (j > 0u &&
               topo->peers[order[j - 1u]].rank > topo->peers[key].rank) {
            order[j] = order[j - 1u];
            j--;
        }
        order[j] = key;
    }
    for (uint32_t i = 0u; i < n; i++) {
        const WuBuMeshPeer *p = &topo->peers[order[i]];
        int32_t rank = (int32_t)p->rank;
        uint32_t state = (uint32_t)p->state;
        mesh_fnvon(&h, &rank, sizeof(rank));
        mesh_fnvon(&h, &state, sizeof(state));
        mesh_fnvon(&h, &p->epoch, sizeof(p->epoch));
    }
    free(order);
    return h;
}

int wubu_mesh_ring_neighbors(uint32_t world_size, uint32_t rank,
                             uint32_t *out_prev, uint32_t *out_next)
{
    if (world_size == 0u || rank >= world_size) return -1;
    if (out_prev) *out_prev = (rank + world_size - 1u) % world_size;
    if (out_next) *out_next = (rank + 1u) % world_size;
    return 0;
}

int wubu_mesh_tree_layout(uint32_t world_size, uint32_t fanout, uint32_t rank,
                          int *out_parent,
                          uint32_t *out_children, uint32_t child_cap,
                          uint32_t *out_n_children)
{
    if (world_size == 0u || fanout < 2u || rank >= world_size) return -1;
    if (out_parent) {
        *out_parent = (rank == 0u) ? -1 : (int)((rank - 1u) / fanout);
    }
    uint32_t n_children = 0u;
    uint64_t first = (uint64_t)rank * (uint64_t)fanout + 1u;
    uint64_t limit = first + (uint64_t)fanout;
    if (limit < first || limit > (uint64_t)world_size) {
        limit = (uint64_t)world_size;
    }
    for (uint64_t c = first; c < limit; c++) {
        if (out_children && n_children >= child_cap) break;
        if (out_children) out_children[n_children] = (uint32_t)c;
        n_children++;
    }
    if (out_n_children) *out_n_children = n_children;
    return 0;
}

/* ------------------------------------------------------------------------- *
 * Hyperbolic geometry: tangent exp/log maps, ball clipping, Einstein midpoint
 * ------------------------------------------------------------------------- */

int wubu_mesh_staleness_weight(const WuBuMeshConfig *cfg, uint64_t staleness,
                               double *out_weight)
{
    if (!cfg || !out_weight) return -1;
    if (wubu_mesh_config_validate(cfg) != 0) return -1;
    if (staleness > cfg->max_staleness) {
        *out_weight = 0.0;
        return 0;
    }
    if (staleness == 0u) {
        *out_weight = 1.0;
        return 0;
    }
    double decay = mesh_clamp_unit(cfg->staleness_decay);
    if (decay <= 0.0) {
        *out_weight = 0.0;
        return 0;
    }
    double w = pow(decay, (double)staleness);
    if (!mesh_finite(w) || w <= 0.0) {
        /* Deep staleness underflow is a deterministic hard reject, never NaN. */
        *out_weight = 0.0;
        return 0;
    }
    *out_weight = mesh_clamp_unit(w);
    return 0;
}

static int mesh_staleness_weight_clamped(const WuBuMeshConfig *cfg,
                                         uint64_t staleness, double *out)
{
    if (!out) return -1;
    *out = 0.0;
    if (wubu_mesh_staleness_weight(cfg, staleness, out) != 0) return -1;
    *out = mesh_clamp_unit(*out);
    return 0;
}

static int mesh_mobius_add(const double *x, const double *y, uint32_t dim,
                           double c, double *out)
{
    double xy = mesh_dot(x, y, dim);
    double nx2 = mesh_dot(x, x, dim);
    double ny2 = mesh_dot(y, y, dim);
    double denom = 1.0 + 2.0 * c * xy + c * c * nx2 * ny2;
    if (!mesh_finite(denom) || denom <= 0.0) return -1;
    double ax = 1.0 + 2.0 * c * xy + c * ny2;
    double ay = 1.0 - c * nx2;
    for (uint32_t j = 0u; j < dim; j++) {
        out[j] = (ax * x[j] + ay * y[j]) / denom;
    }
    return mesh_all_finite(out, dim) ? 0 : -1;
}

int wubu_mesh_ball_clip(double *x, uint32_t dim, const WuBuMeshConfig *cfg)
{
    if (!x || !cfg || dim == 0u) return -1;
    if (wubu_mesh_config_validate(cfg) != 0) return -1;
    if (!mesh_all_finite(x, dim)) return -1;
    double r = sqrt(cfg->curvature) * mesh_norm(x, dim);
    if (r > cfg->max_norm_ratio) {
        double scale = cfg->max_norm_ratio / r;
        for (uint32_t j = 0u; j < dim; j++) x[j] *= scale;
    }
    return 0;
}

int wubu_mesh_exp_map(const double *base, const double *tangent, uint32_t dim,
                      const WuBuMeshConfig *cfg, double *out_point)
{
    if (!base || !tangent || !out_point || !cfg || dim == 0u) return -1;
    if (wubu_mesh_config_validate(cfg) != 0) return -1;
    if (!mesh_all_finite(base, dim) || !mesh_all_finite(tangent, dim)) return -1;

    double c = cfg->curvature;
    double sqrt_c = sqrt(c);
    double nx2 = mesh_dot(base, base, dim);
    double one_minus = 1.0 - c * nx2;
    if (!mesh_finite(one_minus) || one_minus <= cfg->eps) return -1;

    double lambda = 2.0 / one_minus;
    double vn = mesh_norm(tangent, dim);
    double y[64];
    double *ybuf = y;
    if (dim > 64u) {
        ybuf = (double *)malloc((size_t)dim * sizeof(double));
        if (!ybuf) return -1;
    }
    double factor = 0.0;
    if (vn > cfg->eps) {
        double arg = sqrt_c * lambda * vn * 0.5;
        if (arg > 40.0) arg = 40.0; /* tanh saturates safely below 1 */
        factor = tanh(arg) / (sqrt_c * vn);
    }
    for (uint32_t j = 0u; j < dim; j++) ybuf[j] = factor * tangent[j];

    int rc = mesh_mobius_add(base, ybuf, dim, c, out_point);
    if (dim > 64u) free(ybuf);
    if (rc != 0) return -1;
    return wubu_mesh_ball_clip(out_point, dim, cfg);
}

int wubu_mesh_log_map(const double *base, const double *point, uint32_t dim,
                      const WuBuMeshConfig *cfg, double *out_tangent)
{
    if (!base || !point || !out_tangent || !cfg || dim == 0u) return -1;
    if (wubu_mesh_config_validate(cfg) != 0) return -1;
    if (!mesh_all_finite(base, dim) || !mesh_all_finite(point, dim)) return -1;

    double c = cfg->curvature;
    double sqrt_c = sqrt(c);
    double nx2 = mesh_dot(base, base, dim);
    double nxp2 = mesh_dot(point, point, dim);
    if (c * nx2 >= 1.0 - cfg->eps || c * nxp2 >= 1.0 - cfg->eps) return -1;

    double lambda = 2.0 / (1.0 - c * nx2);
    double z[64];
    double *zbuf = z;
    if (dim > 64u) {
        zbuf = (double *)malloc((size_t)dim * sizeof(double));
        if (!zbuf) return -1;
    }
    /* z = (-base) mobius_add point */
    double neg_base[64];
    double *nb = neg_base;
    if (dim > 64u) {
        nb = (double *)malloc((size_t)dim * sizeof(double));
        if (!nb) { free(zbuf); return -1; }
    }
    for (uint32_t j = 0u; j < dim; j++) nb[j] = -base[j];
    if (mesh_mobius_add(nb, point, dim, c, zbuf) != 0) {
        if (dim > 64u) { free(zbuf); free(nb); }
        return -1;
    }
    if (dim > 64u) free(nb);

    double zn = mesh_norm(zbuf, dim);
    double factor = 0.0;
    if (zn > cfg->eps) {
        double arg = sqrt_c * zn;
        if (arg >= 1.0) arg = 1.0 - cfg->eps;
        factor = (2.0 / (sqrt_c * lambda)) * atanh(arg) / zn;
    }
    for (uint32_t j = 0u; j < dim; j++) out_tangent[j] = factor * zbuf[j];
    if (dim > 64u) free(zbuf);
    return mesh_all_finite(out_tangent, dim) ? 0 : -1;
}

int wubu_mesh_einstein_midpoint(const double *points, const double *weights,
                                uint32_t n_points, uint32_t dim,
                                const WuBuMeshConfig *cfg, double *out_mean)
{
    if (!points || !weights || !out_mean || !cfg ||
        n_points == 0u || dim == 0u) return -1;
    if (wubu_mesh_config_validate(cfg) != 0) return -1;

    double c = cfg->curvature;
    double wsum = 0.0;
    double *kacc = (double *)calloc((size_t)dim, sizeof(double));
    if (!kacc) return -1;

    for (uint32_t i = 0u; i < n_points; i++) {
        const double *x = points + (size_t)i * (size_t)dim;
        double w = weights[i];
        if (w < 0.0 || !mesh_finite(w)) { free(kacc); return -1; }
        if (w == 0.0) continue;
        if (!mesh_all_finite(x, dim)) { free(kacc); return -1; }
        double nx2 = mesh_dot(x, x, dim);
        double denom = 1.0 + c * nx2;
        if (denom <= 0.0 || c * nx2 >= 1.0) { free(kacc); return -1; }
        double scale = 2.0 * w / denom;
        for (uint32_t j = 0u; j < dim; j++) kacc[j] += scale * x[j];
        wsum += w;
    }
    if (wsum <= cfg->eps) { free(kacc); return -1; }

    double kn2 = 0.0;
    for (uint32_t j = 0u; j < dim; j++) {
        kacc[j] /= wsum;
        kn2 += kacc[j] * kacc[j];
    }
    double inside = 1.0 - c * kn2;
    if (!mesh_finite(inside)) { free(kacc); return -1; }
    if (inside < 0.0) inside = 0.0;
    double divisor = 1.0 + sqrt(inside);
    for (uint32_t j = 0u; j < dim; j++) out_mean[j] = kacc[j] / divisor;
    free(kacc);
    return wubu_mesh_ball_clip(out_mean, dim, cfg);
}

/* ------------------------------------------------------------------------- *
 * Distributed ring/tree all-reduce
 * ------------------------------------------------------------------------- */

static int mesh_build_weights(const uint64_t *staleness, uint32_t n_workers,
                              const WuBuMeshConfig *cfg,
                              double *weights, WuBuMeshAllReduceStats *stats)
{
    double wsum = 0.0;
    double wmax = 0.0;
    uint64_t stale_count = 0u;
    for (uint32_t i = 0u; i < n_workers; i++) {
        double w = 0.0;
        if (staleness && mesh_staleness_weight_clamped(cfg, staleness[i], &w) != 0) {
            return -1;
        } else if (!staleness) {
            w = 1.0;
        }
        w = mesh_clamp_unit(w);
        if (w <= 0.0) stale_count++;
        weights[i] = w;
        wsum += w;
        if (w > wmax) wmax = w;
    }
    if (wsum <= cfg->eps) return -1;
    if (stats) {
        stats->stale_workers = stale_count;
        stats->max_staleness_weight = wmax;
        stats->mean_staleness_weight = wsum / (double)n_workers;
    }
    return 0;
}

int wubu_mesh_ring_allreduce_tangent(const double *tangent_matrix,
                                     const uint64_t *staleness,
                                     uint32_t n_workers, uint32_t dim,
                                     const WuBuMeshConfig *cfg,
                                     uint32_t round,
                                     double *out_mean,
                                     WuBuMeshAllReduceStats *stats)
{
    if (!tangent_matrix || !out_mean || !cfg || n_workers == 0u || dim == 0u)
        return -1;
    if (wubu_mesh_config_validate(cfg) != 0) return -1;

    double *weights = (double *)malloc((size_t)n_workers * sizeof(double));
    double *acc = (double *)calloc((size_t)dim, sizeof(double));
    if (!weights || !acc) { free(weights); free(acc); return -1; }

    if (mesh_build_weights(staleness, n_workers, cfg, weights, stats) != 0) {
        free(weights); free(acc);
        return -1;
    }

    uint32_t n_chunks = n_workers;
    uint32_t chunk = (dim + n_chunks - 1u) / n_chunks;
    if (chunk == 0u) chunk = 1u;

    double wsum = 0.0;
    for (uint32_t i = 0u; i < n_workers; i++) wsum += weights[i];

    /* Rotated ring reduce-scatter: each worker contributes chunk fragments in
     * ring order, rotated by the global async round. */
    for (uint32_t step = 0u; step < n_workers; step++) {
        for (uint32_t r = 0u; r < n_workers; r++) {
            double w = weights[r];
            if (w <= 0.0) continue;
            uint32_t owner = (r + step + round) % n_chunks;
            uint64_t off = (uint64_t)owner * (uint64_t)chunk;
            if (off >= (uint64_t)dim) continue;
            uint64_t end = off + (uint64_t)chunk;
            if (end > (uint64_t)dim) end = (uint64_t)dim;
            const double *src = tangent_matrix + (size_t)r * (size_t)dim;
            for (uint64_t j = off; j < end; j++) acc[j] += w * src[j];
        }
    }
    for (uint32_t j = 0u; j < dim; j++) out_mean[j] = acc[j] / wsum;

    if (stats) {
        uint64_t chord_bytes = (uint64_t)dim * sizeof(double);
        uint64_t ring_traffic = (n_workers > 1u)
            ? 2u * (uint64_t)(n_workers - 1u) * chord_bytes : 0u;
        stats->rounds++;
        stats->chunks = n_chunks;
        stats->bytes_sent += ring_traffic;
        stats->bytes_recv += ring_traffic;
        stats->residual = 0.0;
    }

    free(weights);
    free(acc);
    return 0;
}

int wubu_mesh_tree_allreduce_tangent(const double *tangent_matrix,
                                     const uint64_t *staleness,
                                     uint32_t n_workers, uint32_t dim,
                                     const WuBuMeshConfig *cfg,
                                     uint32_t round,
                                     double *out_mean,
                                     WuBuMeshAllReduceStats *stats)
{
    (void)round;
    if (!tangent_matrix || !out_mean || !cfg || n_workers == 0u || dim == 0u)
        return -1;
    if (wubu_mesh_config_validate(cfg) != 0) return -1;

    double *weights = (double *)malloc((size_t)n_workers * sizeof(double));
    double *acc = (double *)calloc((size_t)n_workers * (size_t)dim, sizeof(double));
    double *wsum = (double *)calloc((size_t)n_workers, sizeof(double));
    if (!weights || !acc || !wsum) {
        free(weights); free(acc); free(wsum);
        return -1;
    }
    if (mesh_build_weights(staleness, n_workers, cfg, weights, stats) != 0) {
        free(weights); free(acc); free(wsum);
        return -1;
    }

    for (uint32_t r = 0u; r < n_workers; r++) {
        double w = weights[r];
        wsum[r] = w;
        if (w <= 0.0) continue;
        const double *src = tangent_matrix + (size_t)r * (size_t)dim;
        double *dst = acc + (size_t)r * (size_t)dim;
        for (uint32_t j = 0u; j < dim; j++) dst[j] = w * src[j];
    }

    uint32_t fanout = cfg->tree_fanout;
    /* Bottom-up reduce along the heap-like fanout tree. */
    for (uint32_t r = n_workers; r-- > 1u; ) {
        uint32_t parent = (r - 1u) / fanout;
        double *dst = acc + (size_t)parent * (size_t)dim;
        const double *src = acc + (size_t)r * (size_t)dim;
        for (uint32_t j = 0u; j < dim; j++) dst[j] += src[j];
        wsum[parent] += wsum[r];
    }

    double total = 0.0;
    for (uint32_t i = 0u; i < n_workers; i++) total += weights[i];
    if (total <= cfg->eps) {
        free(weights); free(acc); free(wsum);
        return -1;
    }
    for (uint32_t j = 0u; j < dim; j++) out_mean[j] = acc[j] / total;

    if (stats) {
        uint64_t chord_bytes = (uint64_t)dim * sizeof(double);
        uint64_t tree_traffic = (n_workers > 1u)
            ? 2u * (uint64_t)(n_workers - 1u) * chord_bytes : 0u;
        stats->rounds++;
        stats->chunks = n_workers;
        stats->bytes_sent += tree_traffic;
        stats->bytes_recv += tree_traffic;
        stats->residual = 0.0;
    }

    free(weights);
    free(acc);
    free(wsum);
    return 0;
}

int wubu_mesh_tree_einstein_allreduce(const double *ball_points,
                                      const double *weights,
                                      uint32_t n_workers, uint32_t dim,
                                      const WuBuMeshConfig *cfg,
                                      double *out_mean,
                                      uint32_t *out_merges)
{
    if (!ball_points || !weights || !out_mean || !cfg ||
        n_workers == 0u || dim == 0u) return -1;
    if (wubu_mesh_config_validate(cfg) != 0) return -1;

    double *acc = (double *)malloc((size_t)n_workers * (size_t)dim * sizeof(double));
    double *wsum = (double *)malloc((size_t)n_workers * sizeof(double));
    double *packed = (double *)malloc(2u * (size_t)dim * sizeof(double));
    double *merged = (double *)malloc((size_t)dim * sizeof(double));
    double wbuf[2];
    if (!acc || !wsum || !packed || !merged) {
        free(acc); free(wsum); free(packed); free(merged);
        return -1;
    }
    memcpy(acc, ball_points,
           (size_t)n_workers * (size_t)dim * sizeof(double));
    memcpy(wsum, weights, (size_t)n_workers * sizeof(double));

    uint32_t fanout = cfg->tree_fanout;
    uint32_t merges = 0u;
    for (uint32_t r = n_workers; r-- > 1u; ) {
        uint32_t parent = (r - 1u) / fanout;
        memcpy(packed, acc + (size_t)parent * (size_t)dim,
               (size_t)dim * sizeof(double));
        memcpy(packed + dim, acc + (size_t)r * (size_t)dim,
               (size_t)dim * sizeof(double));
        wbuf[0] = wsum[parent];
        wbuf[1] = wsum[r];
        int rc = wubu_mesh_einstein_midpoint(packed, wbuf, 2u, dim, cfg, merged);
        if (rc != 0) {
            free(acc); free(wsum); free(packed); free(merged);
            return -1;
        }
        memcpy(acc + (size_t)parent * (size_t)dim, merged,
               (size_t)dim * sizeof(double));
        wsum[parent] += wsum[r];
        merges++;
    }
    memcpy(out_mean, acc, (size_t)dim * sizeof(double));
    if (out_merges) *out_merges = merges;

    free(acc);
    free(wsum);
    free(packed);
    free(merged);
    return wubu_mesh_ball_clip(out_mean, dim, cfg);
}

/* ------------------------------------------------------------------------- *
 * Byzantine-resilient aggregation
 * ------------------------------------------------------------------------- */

static int mesh_cmp_double_asc(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

typedef struct {
    double   score;
    uint32_t index;
} WuBuMeshKrumScore;

static int mesh_cmp_krum_asc(const void *a, const void *b)
{
    const WuBuMeshKrumScore *x = (const WuBuMeshKrumScore *)a;
    const WuBuMeshKrumScore *y = (const WuBuMeshKrumScore *)b;
    if (x->score < y->score) return -1;
    if (x->score > y->score) return 1;
    return (x->index > y->index) - (x->index < y->index);
}

static bool mesh_matrix_finite(const double *m, uint32_t n, uint32_t dim)
{
    size_t total = (size_t)n * (size_t)dim;
    for (size_t i = 0u; i < total; i++) {
        if (!mesh_finite(m[i])) return false;
    }
    return true;
}

int wubu_mesh_coordinate_median(const double *matrix, uint32_t n_workers,
                                uint32_t dim, double *out)
{
    if (!matrix || !out || n_workers == 0u || dim == 0u) return -1;
    if (!mesh_matrix_finite(matrix, n_workers, dim)) return -1;
    double *col = (double *)malloc((size_t)n_workers * sizeof(double));
    if (!col) return -1;
    for (uint32_t j = 0u; j < dim; j++) {
        for (uint32_t i = 0u; i < n_workers; i++) {
            col[i] = matrix[(size_t)i * (size_t)dim + j];
        }
        qsort(col, (size_t)n_workers, sizeof(double), mesh_cmp_double_asc);
        if ((n_workers & 1u) != 0u) {
            out[j] = col[n_workers / 2u];
        } else {
            out[j] = 0.5 * (col[n_workers / 2u - 1u] + col[n_workers / 2u]);
        }
    }
    free(col);
    return 0;
}

int wubu_mesh_trimmed_mean(const double *matrix, uint32_t n_workers,
                           uint32_t dim, uint32_t trim_k, double *out)
{
    if (!matrix || !out || n_workers == 0u || dim == 0u) return -1;
    if (!mesh_matrix_finite(matrix, n_workers, dim)) return -1;
    if (n_workers > 2u && trim_k > (n_workers - 1u) / 2u) {
        trim_k = (n_workers - 1u) / 2u;
    } else if (n_workers <= 2u) {
        trim_k = 0u;
    }
    uint32_t kept = n_workers - 2u * trim_k;
    if (kept == 0u) kept = 1u;

    double *col = (double *)malloc((size_t)n_workers * sizeof(double));
    if (!col) return -1;
    for (uint32_t j = 0u; j < dim; j++) {
        for (uint32_t i = 0u; i < n_workers; i++) {
            col[i] = matrix[(size_t)i * (size_t)dim + j];
        }
        qsort(col, (size_t)n_workers, sizeof(double), mesh_cmp_double_asc);
        double sum = 0.0;
        for (uint32_t i = trim_k; i < trim_k + kept; i++) sum += col[i];
        out[j] = sum / (double)kept;
    }
    free(col);
    return 0;
}

int wubu_mesh_krum_select(const double *matrix, uint32_t n_workers,
                          uint32_t dim, uint32_t n_byzantine,
                          uint8_t *out_mask, uint32_t *out_selected)
{
    if (!matrix || !out_mask || !out_selected ||
        n_workers == 0u || dim == 0u) return -1;
    if (n_byzantine > n_workers || n_workers < 2u * n_byzantine + 3u) return -1;
    if (!mesh_matrix_finite(matrix, n_workers, dim)) return -1;

    double *dists = (double *)calloc((size_t)n_workers * (size_t)n_workers,
                                     sizeof(double));
    double *scratch = (double *)malloc((size_t)(n_workers - 1u) * sizeof(double));
    WuBuMeshKrumScore *scores = (WuBuMeshKrumScore *)malloc(
        (size_t)n_workers * sizeof(WuBuMeshKrumScore));
    if (!dists || !scratch || !scores) {
        free(dists); free(scratch); free(scores);
        return -1;
    }

    for (uint32_t i = 0u; i < n_workers; i++) {
        for (uint32_t j = i + 1u; j < n_workers; j++) {
            const double *a = matrix + (size_t)i * (size_t)dim;
            const double *b = matrix + (size_t)j * (size_t)dim;
            double s = 0.0;
            for (uint32_t d = 0u; d < dim; d++) {
                double diff = a[d] - b[d];
                s += diff * diff;
            }
            dists[(size_t)i * (size_t)n_workers + j] = s;
            dists[(size_t)j * (size_t)n_workers + i] = s;
        }
    }

    uint32_t nearest = n_workers - 1u;
    uint32_t take_n = n_workers - n_byzantine - 2u;
    if (take_n < 1u) take_n = 1u;
    if (take_n > nearest) take_n = nearest;

    for (uint32_t i = 0u; i < n_workers; i++) {
        uint32_t cnt = 0u;
        for (uint32_t j = 0u; j < n_workers; j++) {
            if (j == i) continue;
            scratch[cnt++] = dists[(size_t)i * (size_t)n_workers + j];
        }
        qsort(scratch, (size_t)cnt, sizeof(double), mesh_cmp_double_asc);
        double score = 0.0;
        for (uint32_t k = 0u; k < take_n; k++) score += scratch[k];
        scores[i].score = score;
        scores[i].index = i;
    }

    qsort(scores, (size_t)n_workers, sizeof(WuBuMeshKrumScore), mesh_cmp_krum_asc);
    memset(out_mask, 0, (size_t)n_workers);
    uint32_t select_n = n_workers - 2u * n_byzantine;
    if (select_n < 1u) select_n = 1u;
    if (select_n > n_workers) select_n = n_workers;
    for (uint32_t k = 0u; k < select_n; k++) {
        out_mask[scores[k].index] = 1u;
    }
    *out_selected = select_n;

    free(dists);
    free(scratch);
    free(scores);
    return 0;
}

static double mesh_norm_safe(const double *v, uint32_t dim)
{
    double scale = 0.0;
    for (uint32_t j = 0u; j < dim; j++) {
        double a = fabs(v[j]);
        if (a > scale) scale = a;
    }
    if (scale <= 0.0 || !mesh_finite(scale)) return scale;
    double s = 0.0;
    for (uint32_t j = 0u; j < dim; j++) {
        double t = v[j] / scale;
        s += t * t;
    }
    return scale * sqrt(s);
}

int wubu_mesh_norm_prefilter(const double *matrix, uint32_t n_workers,
                             uint32_t dim, double sigma_tol, uint8_t *out_mask)
{
    if (!matrix || !out_mask || n_workers == 0u || dim == 0u) return -1;
    if (!mesh_finite(sigma_tol) || sigma_tol < 0.0) return -1;
    if (!mesh_matrix_finite(matrix, n_workers, dim)) return -1;

    double *norms = (double *)malloc((size_t)n_workers * sizeof(double));
    if (!norms) return -1;
    double sum = 0.0;
    for (uint32_t i = 0u; i < n_workers; i++) {
        norms[i] = mesh_norm_safe(matrix + (size_t)i * (size_t)dim, dim);
        sum += norms[i];
    }
    double mean = sum / (double)n_workers;
    double var = 0.0;
    for (uint32_t i = 0u; i < n_workers; i++) {
        double d = norms[i] - mean;
        var += d * d;
    }
    double std = sqrt(var / (double)n_workers);
    double scale = fabs(mean) + 1.0;
    if (sigma_tol <= 0.0 || n_workers < 2u || std <= DBL_EPSILON * scale) {
        /* Degenerate zero-variance groups keep every worker: there is no
         * statistical basis for excluding a peer. Deterministic fallback. */
        for (uint32_t i = 0u; i < n_workers; i++) out_mask[i] = 1u;
        free(norms);
        return (int)n_workers;
    }
    double threshold = mean + sigma_tol * std;
    int kept = 0;
    for (uint32_t i = 0u; i < n_workers; i++) {
        out_mask[i] = (norms[i] <= threshold) ? 1u : 0u;
        if (out_mask[i]) kept++;
    }
    if (kept == 0) {
        /* Mask-aware fallback: never drop the whole cohort. */
        for (uint32_t i = 0u; i < n_workers; i++) out_mask[i] = 1u;
        kept = (int)n_workers;
    }
    free(norms);
    return kept;
}

int wubu_mesh_byzantine_aggregate(const double *matrix, uint32_t n_workers,
                                  uint32_t dim, const WuBuMeshConfig *cfg,
                                  double *out_mean,
                                  WuBuMeshByzantineStats *stats)
{
    if (!matrix || !out_mean || !cfg || n_workers == 0u || dim == 0u)
        return -1;
    if (wubu_mesh_config_validate(cfg) != 0) return -1;
    if (!mesh_matrix_finite(matrix, n_workers, dim)) return -1;

    WuBuMeshByzantineStats local;
    memset(&local, 0, sizeof(local));
    local.n_inputs = n_workers;

    uint8_t *keep = (uint8_t *)calloc((size_t)n_workers, 1u);
    uint8_t *krum_mask = (uint8_t *)calloc((size_t)n_workers, 1u);
    double *sub = (double *)malloc((size_t)n_workers * (size_t)dim * sizeof(double));
    double *tmp = (double *)malloc((size_t)n_workers * (size_t)dim * sizeof(double));
    if (!keep || !krum_mask || !sub || !tmp) {
        free(keep); free(krum_mask); free(sub); free(tmp);
        return -1;
    }

    int kept = wubu_mesh_norm_prefilter(matrix, n_workers, dim,
                                        cfg->outlier_sigma, keep);
    if (kept < 0) {
        free(keep); free(krum_mask); free(sub); free(tmp);
        return -1;
    }
    if (kept == 0) {
        for (uint32_t i = 0u; i < n_workers; i++) keep[i] = 1u;
        kept = (int)n_workers;
    }
    local.n_outliers = n_workers - (uint32_t)kept;

    double *norms = (double *)malloc((size_t)n_workers * sizeof(double));
    if (!norms) {
        free(keep); free(krum_mask); free(sub); free(tmp);
        return -1;
    }
    for (uint32_t i = 0u; i < n_workers; i++) {
        norms[i] = mesh_norm_safe(matrix + (size_t)i * (size_t)dim, dim);
        if (norms[i] > local.max_norm) local.max_norm = norms[i];
    }
    qsort(norms, (size_t)n_workers, sizeof(double), mesh_cmp_double_asc);
    local.median_norm = (n_workers & 1u)
        ? norms[n_workers / 2u]
        : 0.5 * (norms[n_workers / 2u - 1u] + norms[n_workers / 2u]);
    free(norms);

    uint32_t s = 0u;
    for (uint32_t i = 0u; i < n_workers; i++) {
        if (keep[i]) {
            memcpy(sub + (size_t)s * (size_t)dim,
                   matrix + (size_t)i * (size_t)dim,
                   (size_t)dim * sizeof(double));
            s++;
        }
    }

    uint32_t selected = 0u;
    uint64_t quorum = 2ull * (uint64_t)cfg->n_byzantine + 3ull;
    if (cfg->n_byzantine > 0u && (uint64_t)s >= quorum) {
        uint32_t sel = 0u;
        if (wubu_mesh_krum_select(sub, s, dim, cfg->n_byzantine,
                                  krum_mask, &sel) == 0 && sel > 0u) {
            for (uint32_t i = 0u; i < s; i++) {
                if (krum_mask[i]) {
                    memcpy(tmp + (size_t)selected * (size_t)dim,
                           sub + (size_t)i * (size_t)dim,
                           (size_t)dim * sizeof(double));
                    selected++;
                }
            }
            local.n_krum = selected;
        }
    } else {
        memcpy(tmp, sub, (size_t)s * (size_t)dim * sizeof(double));
        selected = s;
        local.n_krum = selected;
    }

    if (selected == 0u) {
        if (wubu_mesh_coordinate_median(matrix, n_workers, dim, out_mean) != 0) {
            free(keep); free(krum_mask); free(sub); free(tmp);
            return -1;
        }
        local.median_fallback = 1u;
        local.n_used = n_workers;
        local.trimmed_coords = 0u;
    } else {
        uint32_t trim = cfg->trim_k;
        if (selected > 2u && trim > (selected - 1u) / 2u) {
            trim = (selected - 1u) / 2u;
        } else if (selected <= 2u) {
            trim = 0u;
        }
        if (wubu_mesh_trimmed_mean(tmp, selected, dim, trim, out_mean) != 0) {
            free(keep); free(krum_mask); free(sub); free(tmp);
            return -1;
        }
        local.n_used = selected;
        uint64_t trimmed64 = 2ull * (uint64_t)trim * (uint64_t)dim;
        local.trimmed_coords = (trimmed64 > UINT32_MAX)
            ? UINT32_MAX : (uint32_t)trimmed64;
    }

    if (!mesh_all_finite(out_mean, dim)) {
        free(keep); free(krum_mask); free(sub); free(tmp);
        return -1;
    }

    if (stats) *stats = local;
    free(keep);
    free(krum_mask);
    free(sub);
    free(tmp);
    return 0;
}

/* ------------------------------------------------------------------------- *
 * Elastic worker membership and straggler-aware aggregation
 * ------------------------------------------------------------------------- */

static WuBuMeshWorkerSlot *mesh_worker_find(WuBuMeshWorkerTable *wt,
                                            int worker_id)
{
    for (uint32_t i = 0u; i < wt->capacity; i++) {
        if (wt->slots[i].state != WUBU_MESH_WORKER_ABSENT &&
            wt->slots[i].worker_id == worker_id) {
            return &wt->slots[i];
        }
    }
    return NULL;
}

int wubu_mesh_workers_init(WuBuMeshWorkerTable *wt, uint32_t capacity)
{
    if (!wt || capacity == 0u) return -1;
    wt->slots = (WuBuMeshWorkerSlot *)calloc((size_t)capacity,
                                             sizeof(WuBuMeshWorkerSlot));
    if (!wt->slots) return -1;
    for (uint32_t i = 0u; i < capacity; i++) {
        wt->slots[i].worker_id = -1;
        wt->slots[i].state = WUBU_MESH_WORKER_ABSENT;
    }
    wt->capacity = capacity;
    wt->active = 0u;
    wt->round = 0u;
    wt->total_joins = 0u;
    wt->total_leaves = 0u;
    wt->total_stragglers = 0u;
    return 0;
}

void wubu_mesh_workers_destroy(WuBuMeshWorkerTable *wt)
{
    if (!wt) return;
    free(wt->slots);
    wt->slots = NULL;
    wt->capacity = 0u;
    wt->active = 0u;
    wt->round = 0u;
}

int wubu_mesh_worker_join(WuBuMeshWorkerTable *wt, int worker_id,
                          uint64_t round, double base_weight)
{
    if (!wt || !wt->slots || worker_id < 0) return -1;
    if (!mesh_finite(base_weight) || base_weight <= 0.0) return -1;

    WuBuMeshWorkerSlot *slot = mesh_worker_find(wt, worker_id);
    if (slot) {
        slot->base_weight = base_weight;
        if (slot->state != WUBU_MESH_WORKER_ACTIVE &&
            slot->state != WUBU_MESH_WORKER_STRAGGLER &&
            slot->state != WUBU_MESH_WORKER_JOINING) {
            slot->state = WUBU_MESH_WORKER_JOINING;
            slot->joined_round = round;
            slot->staleness = 0u;
            slot->last_heartbeat_ns = 0u;
            slot->effective_weight = 0.0;
            wt->active++;
            wt->total_joins++;
        }
        return 0;
    }
    for (uint32_t i = 0u; i < wt->capacity; i++) {
        if (wt->slots[i].state == WUBU_MESH_WORKER_ABSENT) {
            WuBuMeshWorkerSlot *s = &wt->slots[i];
            s->worker_id = worker_id;
            s->state = WUBU_MESH_WORKER_JOINING;
            s->joined_round = round;
            s->last_heartbeat_ns = 0u;
            s->staleness = 0u;
            s->contributions = 0u;
            s->base_weight = base_weight;
            s->effective_weight = 0.0;
            wt->active++;
            wt->total_joins++;
            return 0;
        }
    }
    return -1;
}

int wubu_mesh_worker_leave(WuBuMeshWorkerTable *wt, int worker_id)
{
    if (!wt || !wt->slots) return -1;
    WuBuMeshWorkerSlot *slot = mesh_worker_find(wt, worker_id);
    if (!slot || slot->state == WUBU_MESH_WORKER_LEAVING) return -1;
    slot->state = WUBU_MESH_WORKER_LEAVING;
    slot->effective_weight = 0.0;
    if (wt->active > 0u) wt->active--;
    wt->total_leaves++;
    return 0;
}

int wubu_mesh_worker_heartbeat(WuBuMeshWorkerTable *wt, int worker_id,
                               uint64_t now_ns, uint64_t staleness)
{
    if (!wt || !wt->slots) return -1;
    WuBuMeshWorkerSlot *slot = mesh_worker_find(wt, worker_id);
    if (!slot) return -1;
    if (slot->state == WUBU_MESH_WORKER_LEAVING) return -1;
    slot->last_heartbeat_ns = now_ns;
    slot->staleness = staleness;
    if (slot->state == WUBU_MESH_WORKER_STRAGGLER ||
        slot->state == WUBU_MESH_WORKER_JOINING) {
        slot->state = WUBU_MESH_WORKER_ACTIVE;
    }
    return 0;
}

uint32_t wubu_mesh_workers_mark_stragglers(WuBuMeshWorkerTable *wt,
                                           uint64_t now_ns, uint64_t timeout_ns)
{
    if (!wt || !wt->slots) return 0u;
    uint32_t marked = 0u;
    for (uint32_t i = 0u; i < wt->capacity; i++) {
        WuBuMeshWorkerSlot *s = &wt->slots[i];
        if (s->state != WUBU_MESH_WORKER_ACTIVE) continue;
        if (now_ns > s->last_heartbeat_ns &&
            now_ns - s->last_heartbeat_ns > timeout_ns) {
            s->state = WUBU_MESH_WORKER_STRAGGLER;
            marked++;
            wt->total_stragglers++;
        }
    }
    return marked;
}

int wubu_mesh_elastic_aggregate(WuBuMeshWorkerTable *wt,
                                const double *matrix, uint32_t dim,
                                const WuBuMeshConfig *cfg,
                                uint64_t round, uint64_t now_ns,
                                uint64_t timeout_ns,
                                double *out_mean,
                                WuBuMeshElasticStats *stats)
{
    if (!wt || !wt->slots || wt->capacity == 0u ||
        !matrix || !out_mean || !cfg || dim == 0u)
        return -1;
    if (wubu_mesh_config_validate(cfg) != 0) return -1;

    WuBuMeshElasticStats local;
    memset(&local, 0, sizeof(local));

    double acc_stack[WUBU_MESH_STACK_DIM];
    double *acc = acc_stack;
    if (dim > WUBU_MESH_STACK_DIM) {
        acc = (double *)calloc((size_t)dim, sizeof(double));
        if (!acc) return -1;
    } else {
        memset(acc_stack, 0, (size_t)dim * sizeof(double));
    }
    double sum_w = 0.0;
    double sum_w2 = 0.0;
    uint32_t used = 0u;

    for (uint32_t s = 0u; s < wt->capacity; s++) {
        WuBuMeshWorkerSlot *slot = &wt->slots[s];
        slot->effective_weight = 0.0;

        if (slot->state == WUBU_MESH_WORKER_LEAVING) {
            local.leaving_excluded++;
            slot->state = WUBU_MESH_WORKER_ABSENT;
            slot->worker_id = -1;
            continue;
        }
        if (slot->state == WUBU_MESH_WORKER_JOINING) {
            if (slot->joined_round >= round) {
                local.joining_skipped++;
                continue;
            }
            slot->state = WUBU_MESH_WORKER_ACTIVE;
        }
        if (slot->state != WUBU_MESH_WORKER_ACTIVE &&
            slot->state != WUBU_MESH_WORKER_STRAGGLER) {
            continue;
        }
        /* Epoch-tagged state: a contribution stamped with a future round is a
         * stale/reordered sample and is deterministically skipped. */
        if (slot->joined_round > round) {
            local.joining_skipped++;
            continue;
        }
        if (!mesh_finite(slot->base_weight) || slot->base_weight <= 0.0) {
            local.joining_skipped++;
            continue;
        }
        if (!mesh_all_finite(matrix + (size_t)s * (size_t)dim, dim)) {
            if (dim > WUBU_MESH_STACK_DIM) free(acc);
            return -1;
        }
        if (slot->state == WUBU_MESH_WORKER_ACTIVE &&
            now_ns > slot->last_heartbeat_ns &&
            now_ns - slot->last_heartbeat_ns > timeout_ns) {
            slot->state = WUBU_MESH_WORKER_STRAGGLER;
            wt->total_stragglers++;
        }
        double sw = 1.0;
        if (mesh_staleness_weight_clamped(cfg, slot->staleness, &sw) != 0) {
            if (dim > WUBU_MESH_STACK_DIM) free(acc);
            return -1;
        }
        double w = slot->base_weight * sw;
        if (!mesh_finite(w) || w < 0.0) w = 0.0;
        if (slot->state == WUBU_MESH_WORKER_STRAGGLER) {
            w *= cfg->straggler_weight_floor;
            local.stragglers++;
        }
        if (w <= cfg->eps) continue;
        slot->effective_weight = w;
        const double *row = matrix + (size_t)s * (size_t)dim;
        for (uint32_t j = 0u; j < dim; j++) acc[j] += w * row[j];
        sum_w += w;
        sum_w2 += w * w;
        used++;
    }

    if (used == 0u || !mesh_finite(sum_w) || sum_w <= cfg->eps) {
        if (dim > WUBU_MESH_STACK_DIM) free(acc);
        return -1;
    }
    for (uint32_t j = 0u; j < dim; j++) out_mean[j] = acc[j] / sum_w;
    if (dim > WUBU_MESH_STACK_DIM) free(acc);
    if (!mesh_all_finite(out_mean, dim)) {
        memset(out_mean, 0, (size_t)dim * sizeof(double));
        return -1;
    }

    local.active_workers = wt->active;
    local.used_workers = used;
    local.effective_workers = (sum_w2 > 0.0)
        ? (sum_w * sum_w) / sum_w2 : 0.0;
    local.mean_weight = sum_w / (double)used;
    if (stats) *stats = local;
    if (round > wt->round) wt->round = round;
    return 0;
}

/* ------------------------------------------------------------------------- *
 * Quantized top-k sparse gradient compression with error feedback
 * ------------------------------------------------------------------------- */

typedef struct {
    double   mag;
    uint32_t idx;
} WuBuMeshMagnitude;

static int mesh_cmp_mag_desc(const void *a, const void *b)
{
    const WuBuMeshMagnitude *x = (const WuBuMeshMagnitude *)a;
    const WuBuMeshMagnitude *y = (const WuBuMeshMagnitude *)b;
    if (x->mag > y->mag) return -1;
    if (x->mag < y->mag) return 1;
    return (x->idx > y->idx) - (x->idx < y->idx);
}

int wubu_mesh_compressor_init(WuBuMeshCompressor *comp, uint32_t dim,
                              uint32_t quant_buckets,
                              const WuBuMeshConfig *cfg)
{
    if (!comp || !cfg || dim == 0u) return -1;
    if (wubu_mesh_config_validate(cfg) != 0) return -1;
    comp->residual = (double *)calloc((size_t)dim, sizeof(double));
    if (!comp->residual) return -1;
    comp->dim = dim;
    comp->quant_buckets = quant_buckets;
    comp->eps = cfg->eps;
    comp->rounds = 0u;
    comp->residual_energy = 0.0;
    return 0;
}

void wubu_mesh_compressor_destroy(WuBuMeshCompressor *comp)
{
    if (!comp) return;
    free(comp->residual);
    comp->residual = NULL;
    comp->dim = 0u;
    comp->rounds = 0u;
}

int wubu_mesh_topk_select(const double *vec, uint32_t dim, uint32_t top_k,
                          uint32_t *out_idx, uint32_t *out_nnz)
{
    if (!vec || !out_idx || !out_nnz || dim == 0u) return -1;
    if (top_k == 0u || top_k > dim) top_k = dim;
    WuBuMeshMagnitude *arr = (WuBuMeshMagnitude *)malloc(
        (size_t)dim * sizeof(WuBuMeshMagnitude));
    if (!arr) return -1;
    for (uint32_t i = 0u; i < dim; i++) {
        double m = fabs(vec[i]);
        arr[i].mag = (mesh_finite(m) ? m : 0.0);
        arr[i].idx = i;
    }
    qsort(arr, (size_t)dim, sizeof(WuBuMeshMagnitude), mesh_cmp_mag_desc);
    for (uint32_t k = 0u; k < top_k; k++) out_idx[k] = arr[k].idx;
    *out_nnz = top_k;
    free(arr);
    return 0;
}

int wubu_mesh_compress_topk(WuBuMeshCompressor *comp, const double *grad,
                            uint32_t dim, uint32_t top_k,
                            uint32_t *out_idx, double *out_val,
                            uint32_t *out_nnz,
                            WuBuMeshCompressStats *stats)
{
    if (!comp || !comp->residual || !grad || !out_idx || !out_val ||
        !out_nnz || dim == 0u || dim != comp->dim) return -1;
    if (!mesh_all_finite(grad, dim)) return -1;
    if (top_k == 0u || top_k > dim) top_k = dim;

    double *tmp = (double *)malloc((size_t)dim * sizeof(double));
    uint32_t *idx = (uint32_t *)malloc((size_t)dim * sizeof(uint32_t));
    if (!tmp || !idx) { free(tmp); free(idx); return -1; }
    for (uint32_t i = 0u; i < dim; i++) {
        tmp[i] = grad[i] + comp->residual[i];
    }
    uint32_t nnz = 0u;
    if (wubu_mesh_topk_select(tmp, dim, top_k, idx, &nnz) != 0) {
        free(tmp); free(idx);
        return -1;
    }

    double max_abs = 0.0;
    for (uint32_t k = 0u; k < nnz; k++) {
        double a = fabs(tmp[idx[k]]);
        if (a > max_abs) max_abs = a;
    }

    for (uint32_t k = 0u; k < nnz; k++) {
        uint32_t at = idx[k];
        double v = tmp[at];
        double recon = v;
        if (comp->quant_buckets > 0u && max_abs > comp->eps) {
            double levels = (double)comp->quant_buckets;
            double q = round(v / max_abs * levels);
            if (q > levels) q = levels;
            if (q < -levels) q = -levels;
            recon = q / levels * max_abs;
        }
        out_idx[k] = at;
        out_val[k] = recon;
    }

    for (uint32_t i = 0u; i < dim; i++) comp->residual[i] = tmp[i];
    for (uint32_t k = 0u; k < nnz; k++) {
        comp->residual[idx[k]] = tmp[idx[k]] - out_val[k];
    }
    double energy = 0.0;
    for (uint32_t i = 0u; i < dim; i++) {
        energy += comp->residual[i] * comp->residual[i];
    }
    comp->residual_energy = energy;
    comp->rounds++;

    if (stats) {
        stats->rounds++;
        stats->total_values += dim;
        stats->emitted_nnz += nnz;
        stats->bytes_raw += (uint64_t)dim * (uint64_t)sizeof(double);
        stats->bytes_compressed +=
            (uint64_t)nnz * (uint64_t)(sizeof(uint32_t) + sizeof(double));
        stats->sparsity = 1.0 - (double)nnz / (double)dim;
        stats->compression_ratio = (stats->bytes_compressed > 0u)
            ? (double)stats->bytes_raw / (double)stats->bytes_compressed : 0.0;
        stats->residual_energy = energy;
    }

    *out_nnz = nnz;
    free(tmp);
    free(idx);
    return 0;
}

int wubu_mesh_decompress_topk(const uint32_t *idx, const double *val,
                              uint32_t nnz, uint32_t dim, double *out_grad)
{
    if (!idx || !val || !out_grad || dim == 0u) return -1;
    memset(out_grad, 0, (size_t)dim * sizeof(double));
    for (uint32_t k = 0u; k < nnz; k++) {
        if (idx[k] < dim) out_grad[idx[k]] += val[k];
    }
    return 0;
}

/* ------------------------------------------------------------------------- *
 * Speculative decoding: multi-token draft-verify tree
 * ------------------------------------------------------------------------- */

void wubu_mesh_rng_seed(WuBuMeshRng *rng, uint64_t seed)
{
    if (!rng) return;
    uint64_t z = seed + UINT64_C(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    z ^= z >> 31;
    rng->state = (z != 0u) ? z : UINT64_C(0x9E3779B97F4A7C15);
}

double wubu_mesh_rng_uniform(WuBuMeshRng *rng)
{
    if (!rng) return 0.0;
    uint64_t x = rng->state;
    if (x == 0u) x = UINT64_C(0x9E3779B97F4A7C15);
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng->state = x;
    uint64_t z = x * UINT64_C(2685821657736338717);
    return (double)(z >> 11) * (1.0 / 9007199254740992.0);
}

int wubu_mesh_spec_sample_distribution(const double *probs, uint32_t n,
                                       WuBuMeshRng *rng, uint32_t *out_index)
{
    if (!probs || !rng || !out_index || n == 0u) return -1;
    double total = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        if (probs[i] < 0.0 || !mesh_finite(probs[i])) return -1;
        total += probs[i];
    }
    if (total <= 0.0) return -1;
    double r = wubu_mesh_rng_uniform(rng) * total;
    double acc = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        acc += probs[i];
        if (r < acc) { *out_index = i; return 0; }
    }
    for (uint32_t i = n; i-- > 0u; ) {
        if (probs[i] > 0.0) { *out_index = i; return 0; }
    }
    return -1;
}

double wubu_mesh_spec_accept_prob(double target_prob, double draft_prob)
{
    if (!mesh_finite(target_prob) || !mesh_finite(draft_prob) ||
        target_prob <= 0.0) return 0.0;
    if (draft_prob <= 0.0) return 1.0;
    double ratio = target_prob / draft_prob;
    if (!mesh_finite(ratio)) return 1.0; /* draft underflow -> always accept */
    return (ratio > 1.0) ? 1.0 : ratio;
}

int wubu_mesh_spec_tree_init(WuBuMeshSpecTree *tree, uint32_t capacity,
                             uint32_t branch, uint32_t depth)
{
    if (!tree || capacity == 0u || branch == 0u || depth == 0u) return -1;
    tree->nodes = (WuBuMeshSpecNode *)calloc((size_t)capacity,
                                             sizeof(WuBuMeshSpecNode));
    if (!tree->nodes) return -1;
    tree->capacity = capacity;
    tree->count = 0u;
    tree->branch = branch;
    tree->depth = depth;
    return 0;
}

void wubu_mesh_spec_tree_destroy(WuBuMeshSpecTree *tree)
{
    if (!tree) return;
    free(tree->nodes);
    tree->nodes = NULL;
    tree->capacity = 0u;
    tree->count = 0u;
}

void wubu_mesh_spec_tree_reset(WuBuMeshSpecTree *tree)
{
    if (!tree) return;
    tree->count = 0u;
}

int wubu_mesh_spec_tree_add_node(WuBuMeshSpecTree *tree, uint32_t parent,
                                 uint32_t token, double draft_prob,
                                 double target_prob)
{
    if (!tree || !tree->nodes || tree->count >= tree->capacity) return -1;
    if (parent != UINT32_MAX && parent >= tree->count) return -1;
    if (!mesh_finite(draft_prob) || !mesh_finite(target_prob) ||
        draft_prob < 0.0 || target_prob < 0.0) return -1;
    uint32_t depth = 0u;
    if (parent != UINT32_MAX) {
        uint32_t parent_depth = tree->nodes[parent].depth;
        if (parent_depth >= tree->depth) return -1; /* capacity-limit on depth */
        depth = parent_depth + 1u;
    }
    uint32_t idx = tree->count;
    WuBuMeshSpecNode *n = &tree->nodes[idx];
    n->parent = parent;
    n->token = token;
    n->depth = depth;
    n->draft_prob = draft_prob;
    n->target_prob = target_prob;
    tree->count++;
    return (int)idx;
}

static int mesh_spec_emit_bonus(const double *bonus_probs, uint32_t bonus_vocab,
                                WuBuMeshRng *rng, uint32_t *out_tokens,
                                uint32_t out_cap, uint32_t *emitted,
                                WuBuMeshSpecStats *stats)
{
    if (*emitted >= out_cap) return 0;
    if (!bonus_probs || bonus_vocab == 0u) return 0;
    uint32_t bt = 0u;
    if (wubu_mesh_spec_sample_distribution(bonus_probs, bonus_vocab, rng,
                                           &bt) != 0) {
        /* All-masked / zero-probability tail: deterministic token-0 fallback. */
        bt = 0u;
    }
    out_tokens[(*emitted)++] = bt;
    stats->bonus_tokens++;
    return 1;
}

/* Per-tree child index scratch limit; larger trees fall back to the heap. */
#define WUBU_MESH_SPEC_SCRATCH_NODES 256u

static int mesh_spec_verify_root(const WuBuMeshSpecTree *tree, uint32_t root,
                                 const uint32_t *child_begin,
                                 const uint32_t *child_list,
                                 WuBuMeshRng *rng, double eps,
                                 const double *bonus_probs, uint32_t bonus_vocab,
                                 uint32_t *out_tokens, uint32_t out_cap,
                                 uint32_t *out_emitted,
                                 WuBuMeshSpecStats *stats)
{
    uint32_t current = root;
    uint32_t hops = 0u;
    uint32_t hop_limit = tree->count + 1u;
    for (;;) {
        if (*out_emitted >= out_cap) break;
        if (++hops > hop_limit) return -1; /* cyclic / malformed causal chain */
        uint32_t c_begin = child_begin[current];
        uint32_t c_end = child_begin[current + 1u];
        uint32_t n_children = c_end - c_begin;
        if (n_children == 0u) {
            mesh_spec_emit_bonus(bonus_probs, bonus_vocab, rng, out_tokens,
                                 out_cap, out_emitted, stats);
            break;
        }
        double qsum = 0.0;
        double psum = 0.0;
        for (uint32_t ci = c_begin; ci < c_end; ci++) {
            const WuBuMeshSpecNode *n = &tree->nodes[child_list[ci]];
            qsum += n->draft_prob;
            psum += n->target_prob;
            if (!mesh_finite(qsum) || !mesh_finite(psum)) return -1;
        }
        if (qsum <= eps) {
            /* Zero-probability draft tail: mask-aware fallback. */
            mesh_spec_emit_bonus(bonus_probs, bonus_vocab, rng, out_tokens,
                                 out_cap, out_emitted, stats);
            break;
        }

        double p_other = 1.0 - psum;
        if (!mesh_finite(p_other)) return -1;
        if (p_other < 0.0) p_other = 0.0;
        double s_accept = 0.0;
        double resid_total = p_other;
        for (uint32_t ci = c_begin; ci < c_end; ci++) {
            const WuBuMeshSpecNode *n = &tree->nodes[child_list[ci]];
            double qn = n->draft_prob / qsum;
            double p = n->target_prob;
            s_accept += (p < qn) ? p : qn;
            resid_total += (p > qn) ? (p - qn) : 0.0;
        }
        if (!mesh_finite(s_accept) || !mesh_finite(resid_total)) return -1;
        s_accept = mesh_clamp_unit(s_accept);
        resid_total = mesh_clamp_unit(resid_total);
        stats->verified_nodes += n_children;

        double u = wubu_mesh_rng_uniform(rng);
        if (u < s_accept && s_accept > eps) {
            double r = wubu_mesh_rng_uniform(rng) * s_accept;
            double acc = 0.0;
            uint32_t chosen = UINT32_MAX;
            uint32_t last_pos = UINT32_MAX;
            for (uint32_t ci = c_begin; ci < c_end; ci++) {
                uint32_t i = child_list[ci];
                const WuBuMeshSpecNode *n = &tree->nodes[i];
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
            for (uint32_t ci = c_begin; ci < c_end; ci++) {
                uint32_t i = child_list[ci];
                const WuBuMeshSpecNode *n = &tree->nodes[i];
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
                mesh_spec_emit_bonus(bonus_probs, bonus_vocab, rng, out_tokens,
                                     out_cap, out_emitted, stats);
            }
        } else {
            mesh_spec_emit_bonus(bonus_probs, bonus_vocab, rng, out_tokens,
                                 out_cap, out_emitted, stats);
        }
        stats->rejected_rounds++;
        break;
    }
    return 0;
}

int wubu_mesh_spec_verify_tree(const WuBuMeshSpecTree *tree, uint32_t root,
                               WuBuMeshRng *rng, double eps,
                               const double *bonus_probs, uint32_t bonus_vocab,
                               uint32_t *out_tokens, uint32_t out_cap,
                               uint32_t *out_len, WuBuMeshSpecStats *stats)
{
    if (!tree || !tree->nodes || !rng || !out_tokens || !out_len || !stats ||
        !mesh_finite(eps) || eps <= 0.0) return -1;
    if (bonus_probs && bonus_vocab == 0u) return -1;
    if (bonus_probs) {
        for (uint32_t i = 0u; i < bonus_vocab; i++) {
            if (!mesh_finite(bonus_probs[i]) || bonus_probs[i] < 0.0) return -1;
        }
    }
    if (tree->count == 0u) return -1;

    /* Child adjacency (CSR) scratch. Verification per hop then touches only
     * the children of the current node, so a fixed tree costs O(nodes) to
     * index plus O(branch * emitted) to verify instead of an O(nodes) rescan
     * at every hop. Children stay in ascending node-index order, matching the
     * sequential RNG draw order exactly. */
    uint32_t stack_scratch[WUBU_MESH_SPEC_SCRATCH_NODES * 3u + 1u];
    uint32_t *scratch_heap = NULL;
    uint32_t *base = stack_scratch;
    if (tree->count > WUBU_MESH_SPEC_SCRATCH_NODES) {
        scratch_heap = (uint32_t *)malloc(((size_t)tree->count * 3u + 1u) *
                                          sizeof(uint32_t));
        if (!scratch_heap) return -1;
        base = scratch_heap;
    }
    uint32_t *child_begin = base;
    uint32_t *child_cursor = base + (tree->count + 1u);
    uint32_t *child_list = child_cursor + tree->count;
    memset(child_begin, 0, (size_t)(tree->count + 1u) * sizeof(uint32_t));

    /* Causal-mask and stale-snapshot validation in one pass. The same pass
     * accumulates per-parent child counts for the adjacency index. Nodes above
     * the configured depth bound or with a broken parent link are rejected. */
    for (uint32_t i = 0u; i < tree->count; i++) {
        const WuBuMeshSpecNode *n = &tree->nodes[i];
        if (!mesh_finite(n->draft_prob) || !mesh_finite(n->target_prob) ||
            n->draft_prob < 0.0 || n->target_prob < 0.0 ||
            n->depth > tree->depth) {
            free(scratch_heap);
            return -1;
        }
        if (n->parent == UINT32_MAX) {
            if (n->depth != 0u) {
                free(scratch_heap);
                return -1;
            }
        } else {
            if (n->parent >= tree->count || n->parent >= i ||
                tree->nodes[n->parent].depth + 1u != n->depth) {
                free(scratch_heap);
                return -1;
            }
            child_begin[n->parent + 1u]++;
        }
    }
    for (uint32_t i = 0u; i < tree->count; i++) {
        child_begin[i + 1u] += child_begin[i];
    }
    memcpy(child_cursor, child_begin, (size_t)tree->count * sizeof(uint32_t));
    for (uint32_t i = 0u; i < tree->count; i++) {
        uint32_t p = tree->nodes[i].parent;
        if (p != UINT32_MAX) child_list[child_cursor[p]++] = i;
    }

    uint32_t emitted = 0u;
    if (root == UINT32_MAX) {
        /* Multi-root batch: verify every active root in one pass, in index
         * order, appending tokens to the caller buffer. */
        uint32_t n_roots = 0u;
        for (uint32_t i = 0u; i < tree->count; i++) {
            if (tree->nodes[i].parent != UINT32_MAX) continue;
            n_roots++;
            int rc = mesh_spec_verify_root(tree, i, child_begin, child_list,
                                           rng, eps, bonus_probs, bonus_vocab,
                                           out_tokens, out_cap, &emitted, stats);
            if (rc != 0) {
                free(scratch_heap);
                return rc;
            }
        }
        if (n_roots == 0u) {
            free(scratch_heap);
            return -1;
        }
    } else {
        if (root >= tree->count) {
            free(scratch_heap);
            return -1;
        }
        int rc = mesh_spec_verify_root(tree, root, child_begin, child_list,
                                       rng, eps, bonus_probs, bonus_vocab,
                                       out_tokens, out_cap, &emitted, stats);
        if (rc != 0) {
            free(scratch_heap);
            return rc;
        }
    }
    free(scratch_heap);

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
 * Lock-free SPSC ring, MPSC bounded queue and work-stealing deque pool
 * ------------------------------------------------------------------------- */

int wubu_mesh_spsc_init(WuBuMeshSpscRing *ring, uint32_t capacity)
{
    if (!ring || capacity < 2u || !mesh_pow2(capacity)) return -1;
    ring->slots = (WuBuMeshBatch *)calloc((size_t)capacity, sizeof(WuBuMeshBatch));
    if (!ring->slots) return -1;
    ring->capacity = capacity;
    ring->mask = capacity - 1u;
    atomic_init(&ring->head, 0u);
    atomic_init(&ring->tail, 0u);
    return 0;
}

void wubu_mesh_spsc_destroy(WuBuMeshSpscRing *ring)
{
    if (!ring) return;
    free(ring->slots);
    ring->slots = NULL;
    ring->capacity = 0u;
    ring->mask = 0u;
    atomic_store_explicit(&ring->head, 0u, memory_order_relaxed);
    atomic_store_explicit(&ring->tail, 0u, memory_order_relaxed);
}

static bool mesh_spsc_ready(const WuBuMeshSpscRing *ring)
{
    return ring && ring->slots && ring->capacity >= 2u &&
           mesh_pow2(ring->capacity) &&
           ring->mask == ring->capacity - 1u;
}

static bool mesh_batch_shape_ok(const WuBuMeshBatch *batch)
{
    return batch && batch->n_tokens <= WUBU_MESH_BATCH_TOKENS;
}

bool wubu_mesh_spsc_push(WuBuMeshSpscRing *ring, const WuBuMeshBatch *batch)
{
    if (!mesh_spsc_ready(ring) || !mesh_batch_shape_ok(batch)) return false;
    uint64_t tail = atomic_load_explicit(&ring->tail, memory_order_relaxed);
    uint64_t head = atomic_load_explicit(&ring->head, memory_order_acquire);
    if (tail < head) return false; /* corrupted cursors: deterministic reject */
    if (tail - head >= (uint64_t)ring->capacity) return false;
    ring->slots[(size_t)(tail & (uint64_t)ring->mask)] = *batch;
    atomic_store_explicit(&ring->tail, tail + 1u, memory_order_release);
    return true;
}

bool wubu_mesh_spsc_pop(WuBuMeshSpscRing *ring, WuBuMeshBatch *out)
{
    if (!mesh_spsc_ready(ring) || !out) return false;
    uint64_t head = atomic_load_explicit(&ring->head, memory_order_relaxed);
    uint64_t tail = atomic_load_explicit(&ring->tail, memory_order_acquire);
    if (tail <= head) return false;
    *out = ring->slots[(size_t)(head & (uint64_t)ring->mask)];
    atomic_store_explicit(&ring->head, head + 1u, memory_order_release);
    return true;
}

uint32_t wubu_mesh_spsc_count(const WuBuMeshSpscRing *ring)
{
    if (!mesh_spsc_ready(ring)) return 0u;
    uint64_t head = atomic_load_explicit(&ring->head, memory_order_acquire);
    uint64_t tail = atomic_load_explicit(&ring->tail, memory_order_acquire);
    uint64_t n = (tail >= head) ? (tail - head) : 0u;
    if (n > (uint64_t)ring->capacity) n = ring->capacity;
    return (uint32_t)n;
}

int wubu_mesh_mpsc_init(WuBuMeshMpscQueue *queue, uint32_t capacity)
{
    if (!queue || capacity < 2u || !mesh_pow2(capacity)) return -1;
    queue->cells = (WuBuMeshMpscCell *)calloc((size_t)capacity,
                                              sizeof(WuBuMeshMpscCell));
    if (!queue->cells) return -1;
    for (uint32_t i = 0u; i < capacity; i++) {
        atomic_init(&queue->cells[i].seq, (uint64_t)i);
    }
    queue->capacity = capacity;
    queue->mask = capacity - 1u;
    atomic_init(&queue->enqueue_pos, 0u);
    atomic_init(&queue->dequeue_pos, 0u);
    return 0;
}

void wubu_mesh_mpsc_destroy(WuBuMeshMpscQueue *queue)
{
    if (!queue) return;
    free(queue->cells);
    queue->cells = NULL;
    queue->capacity = 0u;
    queue->mask = 0u;
}

static bool mesh_mpsc_ready(const WuBuMeshMpscQueue *queue)
{
    return queue && queue->cells && queue->capacity >= 2u &&
           mesh_pow2(queue->capacity) &&
           queue->mask == queue->capacity - 1u;
}

bool wubu_mesh_mpsc_push(WuBuMeshMpscQueue *queue, const WuBuMeshBatch *batch)
{
    if (!mesh_mpsc_ready(queue) || !mesh_batch_shape_ok(batch)) return false;
    uint64_t pos = atomic_load_explicit(&queue->enqueue_pos, memory_order_relaxed);
    WuBuMeshMpscCell *cell = NULL;
    for (;;) {
        cell = &queue->cells[(size_t)(pos & (uint64_t)queue->mask)];
        uint64_t seq = atomic_load_explicit(&cell->seq, memory_order_acquire);
        int64_t dif = (int64_t)seq - (int64_t)pos;
        if (dif == 0) {
            if (atomic_compare_exchange_weak_explicit(
                    &queue->enqueue_pos, &pos, pos + 1u,
                    memory_order_relaxed, memory_order_relaxed)) break;
        } else if (dif < 0) {
            return false;
        } else {
            pos = atomic_load_explicit(&queue->enqueue_pos, memory_order_relaxed);
        }
    }
    cell->batch = *batch;
    atomic_store_explicit(&cell->seq, pos + 1u, memory_order_release);
    return true;
}

bool wubu_mesh_mpsc_pop(WuBuMeshMpscQueue *queue, WuBuMeshBatch *out)
{
    if (!mesh_mpsc_ready(queue) || !out) return false;
    uint64_t pos = atomic_load_explicit(&queue->dequeue_pos, memory_order_relaxed);
    WuBuMeshMpscCell *cell = NULL;
    for (;;) {
        cell = &queue->cells[(size_t)(pos & (uint64_t)queue->mask)];
        uint64_t seq = atomic_load_explicit(&cell->seq, memory_order_acquire);
        int64_t dif = (int64_t)seq - (int64_t)(pos + 1u);
        if (dif == 0) {
            if (atomic_compare_exchange_weak_explicit(
                    &queue->dequeue_pos, &pos, pos + 1u,
                    memory_order_relaxed, memory_order_relaxed)) break;
        } else if (dif < 0) {
            return false;
        } else {
            pos = atomic_load_explicit(&queue->dequeue_pos, memory_order_relaxed);
        }
    }
    *out = cell->batch;
    atomic_store_explicit(&cell->seq, pos + (uint64_t)queue->mask + 1u,
                          memory_order_release);
    return true;
}

uint32_t wubu_mesh_mpsc_count(const WuBuMeshMpscQueue *queue)
{
    if (!mesh_mpsc_ready(queue)) return 0u;
    uint64_t enq = atomic_load_explicit(&queue->enqueue_pos, memory_order_acquire);
    uint64_t deq = atomic_load_explicit(&queue->dequeue_pos, memory_order_acquire);
    uint64_t n = (enq >= deq) ? (enq - deq) : 0u;
    if (n > (uint64_t)queue->capacity) n = queue->capacity;
    return (uint32_t)n;
}

int wubu_mesh_ws_init(WuBuMeshWorkStealingDeque *deque, uint32_t capacity)
{
    if (!deque || capacity < 2u || !mesh_pow2(capacity)) return -1;
    deque->buf = (_Atomic(WuBuMeshBatch *) *)calloc(
        (size_t)capacity, sizeof(_Atomic(WuBuMeshBatch *)));
    if (!deque->buf) return -1;
    for (uint32_t i = 0u; i < capacity; i++) {
        atomic_init(&deque->buf[i], NULL);
    }
    deque->capacity = capacity;
    deque->mask = capacity - 1u;
    atomic_init(&deque->top, 0);
    atomic_init(&deque->bottom, 0);
    return 0;
}

void wubu_mesh_ws_destroy(WuBuMeshWorkStealingDeque *deque)
{
    if (!deque) return;
    free(deque->buf);
    deque->buf = NULL;
    deque->capacity = 0u;
    deque->mask = 0u;
}

bool wubu_mesh_ws_push(WuBuMeshWorkStealingDeque *deque, WuBuMeshBatch *batch)
{
    if (!deque || !deque->buf || !batch) return false;
    int64_t bottom = atomic_load_explicit(&deque->bottom, memory_order_relaxed);
    int64_t top = atomic_load_explicit(&deque->top, memory_order_acquire);
    if (bottom - top >= (int64_t)deque->capacity) return false;
    atomic_store_explicit(&deque->buf[(size_t)((uint64_t)bottom &
                                               (uint64_t)deque->mask)],
                          batch, memory_order_relaxed);
    atomic_thread_fence(memory_order_release);
    atomic_store_explicit(&deque->bottom, bottom + 1, memory_order_relaxed);
    return true;
}

WuBuMeshBatch *wubu_mesh_ws_pop(WuBuMeshWorkStealingDeque *deque)
{
    if (!deque || !deque->buf) return NULL;
    int64_t bottom = atomic_load_explicit(&deque->bottom, memory_order_relaxed) - 1;
    atomic_store_explicit(&deque->bottom, bottom, memory_order_relaxed);
    atomic_thread_fence(memory_order_seq_cst);
    int64_t top = atomic_load_explicit(&deque->top, memory_order_relaxed);
    if (top <= bottom) {
        WuBuMeshBatch *x = atomic_load_explicit(
            &deque->buf[(size_t)((uint64_t)bottom & (uint64_t)deque->mask)],
            memory_order_relaxed);
        if (top == bottom) {
            if (!atomic_compare_exchange_strong_explicit(
                    &deque->top, &top, top + 1,
                    memory_order_seq_cst, memory_order_relaxed)) {
                x = NULL;
            }
            atomic_store_explicit(&deque->bottom, bottom + 1, memory_order_relaxed);
        }
        return x;
    }
    atomic_store_explicit(&deque->bottom, top, memory_order_relaxed);
    return NULL;
}

WuBuMeshBatch *wubu_mesh_ws_steal(WuBuMeshWorkStealingDeque *deque)
{
    if (!deque || !deque->buf) return NULL;
    int64_t top = atomic_load_explicit(&deque->top, memory_order_acquire);
    atomic_thread_fence(memory_order_seq_cst);
    int64_t bottom = atomic_load_explicit(&deque->bottom, memory_order_acquire);
    if (top < bottom) {
        WuBuMeshBatch *x = atomic_load_explicit(
            &deque->buf[(size_t)((uint64_t)top & (uint64_t)deque->mask)],
            memory_order_relaxed);
        if (!atomic_compare_exchange_strong_explicit(
                &deque->top, &top, top + 1,
                memory_order_seq_cst, memory_order_relaxed)) {
            return NULL;
        }
        return x;
    }
    return NULL;
}

uint32_t wubu_mesh_ws_pending(const WuBuMeshWorkStealingDeque *deque)
{
    if (!deque || !deque->buf) return 0u;
    int64_t top = atomic_load_explicit(&deque->top, memory_order_acquire);
    int64_t bottom = atomic_load_explicit(&deque->bottom, memory_order_acquire);
    int64_t pending = bottom - top;
    if (pending <= 0) return 0u;
    if (pending > (int64_t)deque->capacity) pending = (int64_t)deque->capacity;
    return (uint32_t)pending;
}

int wubu_mesh_ws_pool_init(WuBuMeshWorkStealingPool *pool, uint32_t n_workers,
                           uint32_t capacity)
{
    if (!pool || n_workers == 0u || capacity < 2u || !mesh_pow2(capacity))
        return -1;
    pool->deques = (WuBuMeshWorkStealingDeque *)calloc(
        (size_t)n_workers, sizeof(WuBuMeshWorkStealingDeque));
    if (!pool->deques) return -1;
    for (uint32_t i = 0u; i < n_workers; i++) {
        if (wubu_mesh_ws_init(&pool->deques[i], capacity) != 0) {
            for (uint32_t j = 0u; j < i; j++) {
                wubu_mesh_ws_destroy(&pool->deques[j]);
            }
            free(pool->deques);
            pool->deques = NULL;
            return -1;
        }
    }
    pool->n_workers = n_workers;
    atomic_init(&pool->rr_cursor, 0u);
    return 0;
}

void wubu_mesh_ws_pool_destroy(WuBuMeshWorkStealingPool *pool)
{
    if (!pool) return;
    if (pool->deques) {
        for (uint32_t i = 0u; i < pool->n_workers; i++) {
            wubu_mesh_ws_destroy(&pool->deques[i]);
        }
    }
    free(pool->deques);
    pool->deques = NULL;
    pool->n_workers = 0u;
}

int wubu_mesh_ws_pool_push(WuBuMeshWorkStealingPool *pool, uint32_t worker,
                           WuBuMeshBatch *batch)
{
    if (!pool || !pool->deques || worker >= pool->n_workers) return -1;
    return wubu_mesh_ws_push(&pool->deques[worker], batch) ? 0 : -1;
}

WuBuMeshBatch *wubu_mesh_ws_pool_pop(WuBuMeshWorkStealingPool *pool,
                                    uint32_t worker)
{
    if (!pool || !pool->deques || worker >= pool->n_workers) return NULL;
    return wubu_mesh_ws_pop(&pool->deques[worker]);
}

WuBuMeshBatch *wubu_mesh_ws_pool_steal(WuBuMeshWorkStealingPool *pool,
                                       uint32_t worker)
{
    if (!pool || !pool->deques || pool->n_workers < 2u ||
        worker >= pool->n_workers) return NULL;
    uint32_t start = atomic_fetch_add_explicit(&pool->rr_cursor, 1u,
                                               memory_order_relaxed);
    for (uint32_t k = 0u; k < pool->n_workers - 1u; k++) {
        uint32_t victim = (worker + 1u + (start + k) % (pool->n_workers - 1u)) %
                          pool->n_workers;
        WuBuMeshBatch *b = wubu_mesh_ws_steal(&pool->deques[victim]);
        if (b) return b;
    }
    return NULL;
}

uint32_t wubu_mesh_ws_pool_pending(const WuBuMeshWorkStealingPool *pool)
{
    if (!pool || !pool->deques) return 0u;
    uint32_t total = 0u;
    for (uint32_t i = 0u; i < pool->n_workers; i++) {
        total += wubu_mesh_ws_pending(&pool->deques[i]);
    }
    return total;
}

/* ------------------------------------------------------------------------- *
 * Asynchronous rollout queue: epoch-tagged SPSC samples with staleness
 * weighted aggregation. Internal to this translation unit because the public
 * header is frozen for this lane; exercised by the oracle self-test below.
 * ------------------------------------------------------------------------- */

typedef struct {
    WuBuMeshSpscRing ring;
    uint64_t         epoch;
} WuBuMeshRolloutQueue;

static int mesh_rollout_init(WuBuMeshRolloutQueue *q, uint32_t capacity,
                             uint64_t epoch)
{
    if (!q) return -1;
    q->epoch = epoch;
    return wubu_mesh_spsc_init(&q->ring, capacity);
}

static void mesh_rollout_destroy(WuBuMeshRolloutQueue *q)
{
    if (!q) return;
    wubu_mesh_spsc_destroy(&q->ring);
    q->epoch = 0u;
}

static bool mesh_rollout_enqueue(WuBuMeshRolloutQueue *q,
                                 const WuBuMeshBatch *batch, uint64_t epoch)
{
    if (!q || epoch != q->epoch) return false; /* stale epoch rejected */
    return wubu_mesh_spsc_push(&q->ring, batch);
}

static int mesh_rollout_drain_aggregate(WuBuMeshRolloutQueue *q,
                                        const WuBuMeshConfig *cfg,
                                        uint64_t round, uint32_t dim,
                                        double *out_mean,
                                        WuBuMeshAllReduceStats *stats)
{
    if (!q || !cfg || !out_mean || dim == 0u || dim > WUBU_MESH_BATCH_TOKENS)
        return -1;
    if (wubu_mesh_config_validate(cfg) != 0) return -1;

    double acc[WUBU_MESH_BATCH_TOKENS];
    memset(acc, 0, sizeof(acc));
    double wsum = 0.0;
    double wmax = 0.0;
    uint32_t n_samples = 0u;
    uint32_t n_stale = 0u;
    WuBuMeshBatch b;
    while (wubu_mesh_spsc_pop(&q->ring, &b)) {
        if (b.n_tokens > WUBU_MESH_BATCH_TOKENS) return -1;
        uint64_t lag = (round > b.seq) ? (round - b.seq) : 0u;
        double w = 0.0;
        if (mesh_staleness_weight_clamped(cfg, lag, &w) != 0) return -1;
        if (w <= cfg->eps) {
            n_stale++;
            continue;
        }
        if (w > wmax) wmax = w;
        for (uint32_t j = 0u; j < dim; j++) {
            double t = (j < b.n_tokens) ? (double)b.tokens[j] : 0.0;
            acc[j] += w * t;
        }
        wsum += w;
        n_samples++;
    }
    if (n_samples == 0u || !mesh_finite(wsum) || wsum <= cfg->eps) return -1;
    for (uint32_t j = 0u; j < dim; j++) out_mean[j] = acc[j] / wsum;
    if (!mesh_all_finite(out_mean, dim)) return -1;
    if (stats) {
        stats->stale_workers = n_stale;
        stats->max_staleness_weight = wmax;
        stats->mean_staleness_weight =
            wsum / (double)(n_samples + n_stale);
    }
    return 0;
}

/* ------------------------------------------------------------------------- *
 * Batched / parallel rollout group accumulation with shared prompt state.
 *
 * Internal to this translation unit. Every group member references the same
 * prompt view (no per-member prompt copy), stages its contribution into one
 * bounded reusable workspace, and the final reduction walks the slots in fixed
 * index order so the parallel (multi-worker) and sequential paths are
 * bit-identical. Rewards are finite-clamped and the group mean/std use an
 * epsilon floor; per-member KL terms are clamped before weighting.
 * ------------------------------------------------------------------------- */

#define WUBU_MESH_ROLLOUT_THREADS 4u
#define WUBU_MESH_PARALLEL_MIN_EDGE (64u * 64u)

typedef struct {
    const double *prompt;      /* shared prompt vector, referenced not copied */
    uint32_t      prompt_dim;
    uint64_t      epoch;
} WuBuMeshPromptView;

typedef struct {
    double reward_clamp;       /* finite reward bound supplied by the caller */
    double kl_clamp;           /* per-member KL trust-region bound           */
} WuBuMeshRolloutLimits;

typedef struct {
    double  *scaled;           /* cap_workers * cap_dim staged contributions */
    double  *adv;              /* cap_workers group advantages               */
    uint32_t cap_workers;
    uint32_t cap_dim;
} WuBuMeshRolloutWorkspace;

static int mesh_rollout_workspace_init(WuBuMeshRolloutWorkspace *ws,
                                       uint32_t max_workers, uint32_t dim)
{
    if (!ws || max_workers == 0u || dim == 0u) return -1;
    memset(ws, 0, sizeof(*ws));
    if ((size_t)max_workers > SIZE_MAX / (size_t)dim / sizeof(double))
        return -1;
    ws->scaled = (double *)malloc((size_t)max_workers * (size_t)dim *
                                  sizeof(double));
    ws->adv = (double *)malloc((size_t)max_workers * sizeof(double));
    if (!ws->scaled || !ws->adv) {
        free(ws->scaled);
        free(ws->adv);
        memset(ws, 0, sizeof(*ws));
        return -1;
    }
    ws->cap_workers = max_workers;
    ws->cap_dim = dim;
    return 0;
}

static void mesh_rollout_workspace_destroy(WuBuMeshRolloutWorkspace *ws)
{
    if (!ws) return;
    free(ws->scaled);
    free(ws->adv);
    memset(ws, 0, sizeof(*ws));
}

static double mesh_reward_clamp(double r, double clamp)
{
    if (!mesh_finite(r)) return 0.0;
    if (r > clamp) return clamp;
    if (r < -clamp) return -clamp;
    return r;
}

static double mesh_kl_clamp(double logp, double ref_logp, double kl_max)
{
    if (!mesh_finite(logp) || !mesh_finite(ref_logp)) return kl_max;
    double diff = logp - ref_logp;
    if (diff > kl_max) diff = kl_max;
    if (diff < -kl_max) diff = -kl_max;
    double kl = exp(diff) - 1.0 - diff;
    if (!mesh_finite(kl) || kl < 0.0) return kl_max;
    if (kl > kl_max) return kl_max;
    return kl;
}

static int mesh_group_advantages(const double *rewards, uint32_t n,
                                 double eps, double reward_clamp,
                                 double *out_adv)
{
    if (!rewards || !out_adv || n == 0u) return -1;
    if (!mesh_finite(eps) || eps <= 0.0) return -1;
    if (!mesh_finite(reward_clamp) || reward_clamp <= 0.0) return -1;
    double sum = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double r = mesh_reward_clamp(rewards[i], reward_clamp);
        out_adv[i] = r;
        sum += r;
    }
    double mean = sum / (double)n;
    double var = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double d = out_adv[i] - mean;
        var += d * d;
    }
    double stdev = sqrt(var / (double)n);
    if (!mesh_finite(stdev) || stdev < eps) stdev = eps;
    for (uint32_t i = 0u; i < n; i++) {
        double a = (out_adv[i] - mean) / stdev;
        if (!mesh_finite(a)) a = 0.0;
        if (a > reward_clamp) a = reward_clamp;
        if (a < -reward_clamp) a = -reward_clamp;
        out_adv[i] = a;
    }
    return 0;
}

typedef struct {
    const double *grads;
    const double *adv;
    const double *prompt;
    double       *scaled;
    double        kl_max;
    uint32_t      dim;
    uint32_t      begin;
    uint32_t      end;
} WuBuMeshRolloutWorker;

static void *mesh_rollout_worker_main(void *arg)
{
    WuBuMeshRolloutWorker *w = (WuBuMeshRolloutWorker *)arg;
    for (uint32_t i = w->begin; i < w->end; i++) {
        const double *row = w->grads + (size_t)i * (size_t)w->dim;
        double *dst = w->scaled + (size_t)i * (size_t)w->dim;
        double kl_sum = 0.0;
        for (uint32_t j = 0u; j < w->dim; j++) {
            kl_sum += mesh_kl_clamp(row[j], w->prompt[j], w->kl_max);
        }
        double kl = kl_sum / (double)w->dim;
        if (!mesh_finite(kl) || kl < 0.0) kl = w->kl_max;
        if (kl > w->kl_max) kl = w->kl_max;
        double scale = w->adv[i] / (1.0 + kl);
        if (!mesh_finite(scale)) scale = 0.0;
        for (uint32_t j = 0u; j < w->dim; j++) {
            double v = scale * row[j];
            dst[j] = mesh_finite(v) ? v : 0.0;
        }
    }
    return NULL;
}

/* Persistent 4-thread helper pool. Spawning threads per call costs more than
 * the accumulation itself, so the pool is created once and shut down via
 * atexit; if the pool cannot be created the caller falls back to inline work
 * with a bit-identical result. */

typedef struct {
    pthread_mutex_t        mu;
    pthread_cond_t         work_cv;
    pthread_cond_t         done_cv;
    pthread_t              threads[WUBU_MESH_ROLLOUT_THREADS];
    uint32_t               tids[WUBU_MESH_ROLLOUT_THREADS];
    uint32_t               n_threads;
    uint32_t               started;
    uint32_t               generation;
    uint32_t               pending;
    uint32_t               job_count;
    WuBuMeshRolloutWorker *jobs;
    bool                   ready;
    bool                   shutdown;
} WuBuMeshRolloutPool;

static WuBuMeshRolloutPool g_rollout_pool;
static pthread_once_t g_rollout_pool_once = PTHREAD_ONCE_INIT;

static void *mesh_rollout_pool_worker_main(void *arg)
{
    uint32_t tid = *(const uint32_t *)arg;
    WuBuMeshRolloutPool *pool = &g_rollout_pool;
    pthread_mutex_lock(&pool->mu);
    uint32_t seen = UINT32_MAX;
    for (;;) {
        while (!pool->shutdown && pool->generation == seen) {
            pthread_cond_wait(&pool->work_cv, &pool->mu);
        }
        if (pool->shutdown) break;
        seen = pool->generation;
        WuBuMeshRolloutWorker job;
        bool has = (tid < pool->job_count);
        if (has) job = pool->jobs[tid];
        pthread_mutex_unlock(&pool->mu);
        if (has) (void)mesh_rollout_worker_main(&job);
        pthread_mutex_lock(&pool->mu);
        if (has && pool->pending > 0u) pool->pending--;
        if (has && pool->pending == 0u) pthread_cond_signal(&pool->done_cv);
    }
    pthread_mutex_unlock(&pool->mu);
    return NULL;
}

static void mesh_rollout_pool_shutdown(void)
{
    WuBuMeshRolloutPool *pool = &g_rollout_pool;
    if (pool->started == 0u) return;
    pthread_mutex_lock(&pool->mu);
    pool->shutdown = true;
    pthread_cond_broadcast(&pool->work_cv);
    pthread_mutex_unlock(&pool->mu);
    for (uint32_t i = 0u; i < pool->started; i++) {
        (void)pthread_join(pool->threads[i], NULL);
    }
    pool->started = 0u;
    pool->ready = false;
}

static void mesh_rollout_pool_init_once(void)
{
    WuBuMeshRolloutPool *pool = &g_rollout_pool;
    if (pthread_mutex_init(&pool->mu, NULL) != 0) return;
    if (pthread_cond_init(&pool->work_cv, NULL) != 0) {
        pthread_mutex_destroy(&pool->mu);
        return;
    }
    if (pthread_cond_init(&pool->done_cv, NULL) != 0) {
        pthread_cond_destroy(&pool->work_cv);
        pthread_mutex_destroy(&pool->mu);
        return;
    }
    pool->n_threads = WUBU_MESH_ROLLOUT_THREADS;
    for (uint32_t i = 0u; i < pool->n_threads; i++) {
        pool->tids[i] = i;
        if (pthread_create(&pool->threads[i], NULL,
                           mesh_rollout_pool_worker_main,
                           &pool->tids[i]) != 0)
            break;
        pool->started++;
    }
    if (pool->started == 0u) {
        pthread_cond_destroy(&pool->done_cv);
        pthread_cond_destroy(&pool->work_cv);
        pthread_mutex_destroy(&pool->mu);
        return;
    }
    (void)atexit(mesh_rollout_pool_shutdown);
    pool->ready = true;
}

static bool mesh_rollout_pool_dispatch(WuBuMeshRolloutWorker *jobs,
                                       uint32_t n_jobs)
{
    if (!jobs || n_jobs == 0u || n_jobs > WUBU_MESH_ROLLOUT_THREADS)
        return false;
    (void)pthread_once(&g_rollout_pool_once, mesh_rollout_pool_init_once);
    WuBuMeshRolloutPool *pool = &g_rollout_pool;
    if (!pool->ready || pool->shutdown || n_jobs > pool->started)
        return false;
    pthread_mutex_lock(&pool->mu);
    pool->jobs = jobs;
    pool->job_count = n_jobs;
    pool->pending = n_jobs;
    pool->generation++;
    pthread_cond_broadcast(&pool->work_cv);
    while (pool->pending > 0u) {
        pthread_cond_wait(&pool->done_cv, &pool->mu);
    }
    pthread_mutex_unlock(&pool->mu);
    return true;
}

static int mesh_rollout_accumulate(const WuBuMeshPromptView *prompt,
                                   const double *grads, const double *rewards,
                                   uint32_t n_workers, uint32_t dim,
                                   const WuBuMeshConfig *cfg,
                                   WuBuMeshRolloutWorkspace *ws,
                                   const WuBuMeshRolloutLimits *limits,
                                   double *out_grad, uint32_t n_threads,
                                   uint32_t *out_threads_used)
{
    if (!prompt || !prompt->prompt || prompt->prompt_dim != dim ||
        prompt->epoch == 0u || !grads || !rewards || !out_grad || !ws ||
        !limits || !cfg)
        return -1;
    if (!mesh_finite(limits->kl_clamp) || limits->kl_clamp <= 0.0 ||
        !mesh_finite(limits->reward_clamp) || limits->reward_clamp <= 0.0)
        return -1;
    if (n_workers == 0u || dim == 0u || n_workers > ws->cap_workers ||
        dim > ws->cap_dim)
        return -1;
    if (wubu_mesh_config_validate(cfg) != 0) return -1;
    if (!mesh_all_finite(prompt->prompt, dim)) return -1;
    if (!mesh_matrix_finite(grads, n_workers, dim)) return -1;
    if (mesh_group_advantages(rewards, n_workers, cfg->eps,
                              limits->reward_clamp, ws->adv) != 0)
        return -1;

    if (n_threads == 0u) n_threads = 1u;
    if (n_threads > WUBU_MESH_ROLLOUT_THREADS)
        n_threads = WUBU_MESH_ROLLOUT_THREADS;
    if ((uint64_t)n_workers * (uint64_t)dim < WUBU_MESH_PARALLEL_MIN_EDGE)
        n_threads = 1u;
    if (n_threads > n_workers) n_threads = n_workers;

    WuBuMeshRolloutWorker args[WUBU_MESH_ROLLOUT_THREADS];
    uint32_t used = 1u;
    if (n_threads <= 1u) {
        args[0].grads = grads;
        args[0].adv = ws->adv;
        args[0].prompt = prompt->prompt;
        args[0].scaled = ws->scaled;
        args[0].kl_max = limits->kl_clamp;
        args[0].dim = dim;
        args[0].begin = 0u;
        args[0].end = n_workers;
        (void)mesh_rollout_worker_main(&args[0]);
    } else {
        for (uint32_t t = 0u; t < n_threads; t++) {
            args[t].grads = grads;
            args[t].adv = ws->adv;
            args[t].prompt = prompt->prompt;
            args[t].scaled = ws->scaled;
            args[t].kl_max = limits->kl_clamp;
            args[t].dim = dim;
            args[t].begin = (uint32_t)(((uint64_t)n_workers * t) / n_threads);
            args[t].end = (uint32_t)(((uint64_t)n_workers * (t + 1u)) /
                                     n_threads);
        }
        if (mesh_rollout_pool_dispatch(args, n_threads)) {
            used = n_threads;
        } else {
            for (uint32_t t = 0u; t < n_threads; t++) {
                (void)mesh_rollout_worker_main(&args[t]);
            }
            used = 1u;
        }
    }

    for (uint32_t j = 0u; j < dim; j++) out_grad[j] = 0.0;
    for (uint32_t i = 0u; i < n_workers; i++) {
        const double *src = ws->scaled + (size_t)i * (size_t)dim;
        for (uint32_t j = 0u; j < dim; j++) out_grad[j] += src[j];
    }
    double inv = 1.0 / (double)n_workers;
    for (uint32_t j = 0u; j < dim; j++) out_grad[j] *= inv;
    if (!mesh_all_finite(out_grad, dim)) {
        memset(out_grad, 0, (size_t)dim * sizeof(double));
        return -1;
    }
    if (out_threads_used) *out_threads_used = used;
    return 0;
}

/* ------------------------------------------------------------------------- *
 * In-file deterministic oracle self-test
 *
 * Lives in this translation unit so the lane's gate can validate boundaries,
 * finite guards, differential oracles and a fuzz corpus without touching the
 * frozen public header. Returns 0 iff every check passes.
 * ------------------------------------------------------------------------- */

#define WUBU_MESH_SELFTEST_CHECK(cond) do { \
    if (!(cond)) fails++; \
} while (0)

static uint64_t mesh_test_rng(uint64_t *state)
{
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * UINT64_C(2685821657736338717);
}

static double mesh_test_unit(uint64_t *state)
{
    return (double)(mesh_test_rng(state) >> 11) * (1.0 / 9007199254740992.0);
}

static void mesh_test_config(WuBuMeshConfig *cfg)
{
    memset(cfg, 0, sizeof(*cfg));
    cfg->world_size = 8u;
    cfg->dim = 16u;
    cfg->curvature = 0.75;
    cfg->max_norm_ratio = 0.85;
    cfg->eps = 1e-12;
    cfg->tree_fanout = 2u;
    cfg->n_byzantine = 2u;
    cfg->max_staleness = 8u;
    cfg->staleness_decay = 0.75;
    cfg->straggler_weight_floor = 0.25;
    cfg->trim_k = 1u;
    cfg->outlier_sigma = 1.0;
    cfg->quant_buckets = 8u;
    cfg->draft_branch = 2u;
    cfg->draft_depth = 4u;
    cfg->queue_capacity = 16u;
}

static double mesh_test_trimmed_coord(const double *mat, uint32_t n,
                                      uint32_t dim, uint32_t col,
                                      uint32_t trim)
{
    double v[16];
    for (uint32_t i = 0u; i < n; i++) v[i] = mat[(size_t)i * dim + col];
    for (uint32_t i = 1u; i < n; i++) {
        double key = v[i];
        uint32_t j = i;
        while (j > 0u && v[j - 1u] > key) {
            v[j] = v[j - 1u];
            j--;
        }
        v[j] = key;
    }
    double sum = 0.0;
    for (uint32_t i = trim; i < n - trim; i++) sum += v[i];
    return sum / (double)(n - 2u * trim);
}

static void mesh_test_boundaries(int *fails_p)
{
    int fails = 0;
    WuBuMeshConfig cfg;
    mesh_test_config(&cfg);

    double w = -1.0;
    WUBU_MESH_SELFTEST_CHECK(wubu_mesh_staleness_weight(&cfg, 3u, &w) == 0);
    WUBU_MESH_SELFTEST_CHECK(fabs(w - pow(cfg.staleness_decay, 3.0)) < 1e-14);
    WUBU_MESH_SELFTEST_CHECK(
        wubu_mesh_staleness_weight(&cfg, cfg.max_staleness + 1u, &w) == 0 &&
        w == 0.0);
    WUBU_MESH_SELFTEST_CHECK(wubu_mesh_staleness_weight(NULL, 0u, &w) == -1);
    WUBU_MESH_SELFTEST_CHECK(wubu_mesh_staleness_weight(&cfg, 0u, NULL) == -1);

    WuBuMeshBatch b;
    memset(&b, 0, sizeof(b));
    WuBuMeshSpscRing ring;
    WUBU_MESH_SELFTEST_CHECK(wubu_mesh_spsc_init(&ring, 1u) == -1);
    WUBU_MESH_SELFTEST_CHECK(wubu_mesh_spsc_init(&ring, 3u) == -1);
    WUBU_MESH_SELFTEST_CHECK(wubu_mesh_spsc_init(&ring, 2u) == 0);
    b.seq = 0u;
    b.n_tokens = 1u;
    b.tokens[0] = 7u;
    WUBU_MESH_SELFTEST_CHECK(wubu_mesh_spsc_push(&ring, &b));
    b.seq = 1u;
    b.n_tokens = 2u;
    b.tokens[0] = 8u;
    b.tokens[1] = 9u;
    WUBU_MESH_SELFTEST_CHECK(wubu_mesh_spsc_push(&ring, &b));
    b.seq = 2u;
    WUBU_MESH_SELFTEST_CHECK(!wubu_mesh_spsc_push(&ring, &b));
    b.n_tokens = WUBU_MESH_BATCH_TOKENS + 1u;
    WUBU_MESH_SELFTEST_CHECK(!wubu_mesh_spsc_push(&ring, &b));
    WUBU_MESH_SELFTEST_CHECK(!wubu_mesh_spsc_push(NULL, &b));
    WuBuMeshBatch out;
    WUBU_MESH_SELFTEST_CHECK(wubu_mesh_spsc_pop(&ring, &out) && out.seq == 0u);
    WUBU_MESH_SELFTEST_CHECK(wubu_mesh_spsc_pop(&ring, &out) && out.seq == 1u);
    WUBU_MESH_SELFTEST_CHECK(!wubu_mesh_spsc_pop(&ring, &out));
    wubu_mesh_spsc_destroy(&ring);

    double one[3] = {1.5, -2.25, 0.75};
    double outm[9];
    WuBuMeshByzantineStats bstats;
    WUBU_MESH_SELFTEST_CHECK(
        wubu_mesh_byzantine_aggregate(one, 1u, 3u, &cfg, outm, &bstats) == 0);
    WUBU_MESH_SELFTEST_CHECK(
        bstats.n_inputs == 1u && fabs(outm[0] - 1.5) < 1e-12 &&
        fabs(outm[1] + 2.25) < 1e-12);
    WUBU_MESH_SELFTEST_CHECK(
        wubu_mesh_byzantine_aggregate(one, 0u, 3u, &cfg, outm, &bstats) == -1);

    double flat[5 * 3];
    for (uint32_t i = 0u; i < 5u; i++) {
        for (uint32_t j = 0u; j < 3u; j++) flat[i * 3u + j] = 2.0 + (double)j;
    }
    WUBU_MESH_SELFTEST_CHECK(
        wubu_mesh_byzantine_aggregate(flat, 5u, 3u, &cfg, outm, &bstats) == 0);
    WUBU_MESH_SELFTEST_CHECK(bstats.n_outliers == 0u);
    WUBU_MESH_SELFTEST_CHECK(
        fabs(outm[0] - 2.0) < 1e-12 && fabs(outm[2] - 4.0) < 1e-12);

    double bad[2 * 3] = {1.0, 2.0, 3.0, 4.0, NAN, 6.0};
    WUBU_MESH_SELFTEST_CHECK(
        wubu_mesh_byzantine_aggregate(bad, 2u, 3u, &cfg, outm, &bstats) == -1);
    bad[4] = INFINITY;
    WUBU_MESH_SELFTEST_CHECK(
        wubu_mesh_byzantine_aggregate(bad, 2u, 3u, &cfg, outm, &bstats) == -1);

    uint64_t rng = UINT64_C(0x123456789abcdef0);
    for (uint32_t dim = 1u; dim <= 9u; dim += 2u) {
        const uint32_t n = 5u;
        double mat[5 * 9];
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t j = 0u; j < dim; j++) {
                mat[i * dim + j] = mesh_test_unit(&rng) * 2.0 - 1.0;
            }
        }
        WuBuMeshConfig c = cfg;
        c.n_byzantine = 0u;
        c.outlier_sigma = 0.0;
        c.trim_k = 1u;
        WUBU_MESH_SELFTEST_CHECK(
            wubu_mesh_byzantine_aggregate(mat, n, dim, &c, outm, &bstats) == 0);
        for (uint32_t j = 0u; j < dim; j++) {
            double ref = mesh_test_trimmed_coord(mat, n, dim, j, 1u);
            WUBU_MESH_SELFTEST_CHECK(fabs(outm[j] - ref) < 1e-11);
        }
    }

    WuBuMeshWorkerTable wt;
    WUBU_MESH_SELFTEST_CHECK(wubu_mesh_workers_init(&wt, 4u) == 0);
    WUBU_MESH_SELFTEST_CHECK(
        wubu_mesh_elastic_aggregate(&wt, one, 3u, &cfg, 1u, 0u, 10u, outm,
                                    NULL) == -1);
    WUBU_MESH_SELFTEST_CHECK(wubu_mesh_worker_join(&wt, 5, 1u, 1.0) == 0);
    WUBU_MESH_SELFTEST_CHECK(wubu_mesh_worker_heartbeat(&wt, 5, 1u, 0u) == 0);
    double one_row[4 * 3];
    memset(one_row, 0, sizeof(one_row));
    one_row[0] = 3.0;
    one_row[1] = 6.0;
    one_row[2] = 9.0;
    WUBU_MESH_SELFTEST_CHECK(
        wubu_mesh_elastic_aggregate(&wt, one_row, 3u, &cfg, 2u, 2u, 10u,
                                    outm, NULL) == 0);
    WUBU_MESH_SELFTEST_CHECK(
        fabs(outm[0] - 3.0) < 1e-12 && fabs(outm[2] - 9.0) < 1e-12);
    one_row[1] = NAN;
    WUBU_MESH_SELFTEST_CHECK(
        wubu_mesh_elastic_aggregate(&wt, one_row, 3u, &cfg, 2u, 2u, 10u,
                                    outm, NULL) == -1);
    wubu_mesh_workers_destroy(&wt);

    *fails_p += fails;
}

static void mesh_test_oracles(int *fails_p)
{
    int fails = 0;
    WuBuMeshConfig cfg;
    mesh_test_config(&cfg);

    for (uint32_t s = 0u; s <= cfg.max_staleness; s++) {
        double got = 0.0;
        WUBU_MESH_SELFTEST_CHECK(
            wubu_mesh_staleness_weight(&cfg, (uint64_t)s, &got) == 0);
        double ref = 1.0;
        for (uint32_t k = 0u; k < s; k++) ref *= cfg.staleness_decay;
        WUBU_MESH_SELFTEST_CHECK(fabs(got - ref) < 1e-14);
    }

    WuBuMeshSpscRing ring;
    WUBU_MESH_SELFTEST_CHECK(wubu_mesh_spsc_init(&ring, 64u) == 0);
    WuBuMeshBatch in;
    for (uint32_t i = 0u; i < 64u; i++) {
        memset(&in, 0, sizeof(in));
        in.seq = i;
        in.worker = i % 4u;
        in.n_tokens = (i % WUBU_MESH_BATCH_TOKENS) + 1u;
        for (uint32_t k = 0u; k < in.n_tokens; k++) in.tokens[k] = i + k;
        WUBU_MESH_SELFTEST_CHECK(wubu_mesh_spsc_push(&ring, &in));
    }
    in.seq = 999u;
    WUBU_MESH_SELFTEST_CHECK(!wubu_mesh_spsc_push(&ring, &in));
    WuBuMeshBatch out;
    for (uint32_t i = 0u; i < 64u; i++) {
        WUBU_MESH_SELFTEST_CHECK(wubu_mesh_spsc_pop(&ring, &out));
        WUBU_MESH_SELFTEST_CHECK(out.seq == i && out.worker == (i % 4u));
    }
    WUBU_MESH_SELFTEST_CHECK(!wubu_mesh_spsc_pop(&ring, &out));
    wubu_mesh_spsc_destroy(&ring);

    for (uint32_t seed = 1u; seed <= 8u; seed++) {
        uint64_t r = UINT64_C(0x100000001b3) * (uint64_t)(seed + 1u);
        const uint32_t cap = 8u, dim = 5u;
        double mat[8 * 5], ref[5], got[5], weights[8], wsum = 0.0;
        WuBuMeshWorkerTable wt;
        WUBU_MESH_SELFTEST_CHECK(wubu_mesh_workers_init(&wt, cap) == 0);
        for (uint32_t i = 0u; i < cap; i++) {
            uint64_t stale = (uint64_t)(i % 3u);
            WUBU_MESH_SELFTEST_CHECK(
                wubu_mesh_worker_join(&wt, (int)i, 0u, 1.0) == 0);
            WUBU_MESH_SELFTEST_CHECK(
                wubu_mesh_worker_heartbeat(&wt, (int)i, 1u, stale) == 0);
            WUBU_MESH_SELFTEST_CHECK(
                mesh_staleness_weight_clamped(&cfg, stale, &weights[i]) == 0);
            wsum += weights[i];
            for (uint32_t j = 0u; j < dim; j++) {
                mat[i * dim + j] = mesh_test_unit(&r) * 2.0 - 1.0;
            }
        }
        for (uint32_t j = 0u; j < dim; j++) {
            double s = 0.0;
            for (uint32_t i = 0u; i < cap; i++) {
                s += weights[i] * mat[i * dim + j];
            }
            ref[j] = s / wsum;
        }
        WUBU_MESH_SELFTEST_CHECK(
            wubu_mesh_elastic_aggregate(&wt, mat, dim, &cfg, 2u, 2u, 100u,
                                        got, NULL) == 0);
        for (uint32_t j = 0u; j < dim; j++) {
            WUBU_MESH_SELFTEST_CHECK(fabs(got[j] - ref[j]) < 1e-12);
        }
        wubu_mesh_workers_destroy(&wt);
    }

    for (uint32_t seed = 1u; seed <= 8u; seed++) {
        uint64_t r = UINT64_C(0x9e3779b97f4a7c15) ^
                     (uint64_t)seed * UINT64_C(2654435761);
        const uint32_t n = 5u, dim = 4u;
        double mat[5 * 4], got[4];
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t j = 0u; j < dim; j++) {
                mat[i * dim + j] = mesh_test_unit(&r) * 2.0 - 1.0;
            }
        }
        WuBuMeshConfig c2 = cfg;
        c2.n_byzantine = 0u;
        c2.outlier_sigma = 0.0;
        c2.trim_k = 1u;
        WuBuMeshByzantineStats st;
        WUBU_MESH_SELFTEST_CHECK(
            wubu_mesh_byzantine_aggregate(mat, n, dim, &c2, got, &st) == 0);
        for (uint32_t j = 0u; j < dim; j++) {
            WUBU_MESH_SELFTEST_CHECK(
                fabs(got[j] - mesh_test_trimmed_coord(mat, n, dim, j, 1u)) <
                1e-12);
        }
    }

    WuBuMeshRolloutQueue rq;
    WUBU_MESH_SELFTEST_CHECK(mesh_rollout_init(&rq, 16u, 7u) == 0);
    WuBuMeshBatch rb;
    const uint32_t rq_dim = 4u;
    double ref_rq[4], got_rq[4], rw_sum = 0.0;
    memset(ref_rq, 0, sizeof(ref_rq));
    for (uint32_t i = 0u; i < 4u; i++) {
        memset(&rb, 0, sizeof(rb));
        rb.seq = 100u + i;
        rb.worker = i;
        rb.n_tokens = rq_dim;
        for (uint32_t j = 0u; j < rq_dim; j++) {
            rb.tokens[j] = 10u * (i + 1u) + j;
        }
        WUBU_MESH_SELFTEST_CHECK(mesh_rollout_enqueue(&rq, &rb, 7u));
    }
    memset(&rb, 0, sizeof(rb));
    rb.seq = 104u;
    rb.n_tokens = rq_dim;
    WUBU_MESH_SELFTEST_CHECK(!mesh_rollout_enqueue(&rq, &rb, 8u));
    for (uint32_t i = 0u; i < 4u; i++) {
        uint64_t lag = 103u - (100u + i);
        double w = 0.0;
        WUBU_MESH_SELFTEST_CHECK(
            wubu_mesh_staleness_weight(&cfg, lag, &w) == 0);
        rw_sum += w;
        for (uint32_t j = 0u; j < rq_dim; j++) {
            ref_rq[j] += w * (double)(10u * (i + 1u) + j);
        }
    }
    for (uint32_t j = 0u; j < rq_dim; j++) ref_rq[j] /= rw_sum;
    WuBuMeshAllReduceStats rstats;
    memset(&rstats, 0, sizeof(rstats));
    WUBU_MESH_SELFTEST_CHECK(
        mesh_rollout_drain_aggregate(&rq, &cfg, 103u, rq_dim, got_rq,
                                     &rstats) == 0);
    for (uint32_t j = 0u; j < rq_dim; j++) {
        WUBU_MESH_SELFTEST_CHECK(fabs(got_rq[j] - ref_rq[j]) < 1e-12);
    }
    WUBU_MESH_SELFTEST_CHECK(wubu_mesh_spsc_count(&rq.ring) == 0u);
    mesh_rollout_destroy(&rq);

    *fails_p += fails;
}

static void mesh_test_speculative(int *fails_p)
{
    int fails = 0;
    WuBuMeshRng rng;
    WuBuMeshSpecStats st;

    struct { double p, q, want; } ap[] = {
        {0.5, 0.5, 1.0}, {0.25, 0.5, 0.5}, {0.5, 0.25, 1.0},
        {0.0, 0.5, 0.0}, {0.5, 0.0, 1.0}, {NAN, 0.5, 0.0},
        {0.5, NAN, 0.0}, {INFINITY, 1.0, 0.0}
    };
    for (size_t k = 0u; k < sizeof(ap) / sizeof(ap[0]); k++) {
        double got = wubu_mesh_spec_accept_prob(ap[k].p, ap[k].q);
        WUBU_MESH_SELFTEST_CHECK(
            mesh_finite(got) && fabs(got - ap[k].want) < 1e-15);
    }

    WuBuMeshSpecTree tree;
    memset(&tree, 0, sizeof(tree));
    WUBU_MESH_SELFTEST_CHECK(wubu_mesh_spec_tree_init(&tree, 16u, 3u, 2u) == 0);
    WUBU_MESH_SELFTEST_CHECK(
        wubu_mesh_spec_tree_add_node(&tree, UINT32_MAX, 0u, 0.0, 0.0) == 0);
    WUBU_MESH_SELFTEST_CHECK(
        wubu_mesh_spec_tree_add_node(&tree, UINT32_MAX, 0u, 0.0, 0.0) == 1);
    WUBU_MESH_SELFTEST_CHECK(
        wubu_mesh_spec_tree_add_node(&tree, 0u, 0u, 0.5, 0.5) >= 0);
    WUBU_MESH_SELFTEST_CHECK(
        wubu_mesh_spec_tree_add_node(&tree, 0u, 1u, 0.5, 0.5) >= 0);
    WUBU_MESH_SELFTEST_CHECK(
        wubu_mesh_spec_tree_add_node(&tree, 1u, 2u, 1.0 / 3.0, 1.0 / 3.0) >= 0);
    WUBU_MESH_SELFTEST_CHECK(
        wubu_mesh_spec_tree_add_node(&tree, 1u, 3u, 1.0 / 3.0, 1.0 / 3.0) >= 0);
    WUBU_MESH_SELFTEST_CHECK(
        wubu_mesh_spec_tree_add_node(&tree, 1u, 4u, 1.0 / 3.0, 1.0 / 3.0) >= 0);
    wubu_mesh_rng_seed(&rng, 424242u);
    memset(&st, 0, sizeof(st));
    uint32_t toks[8], out_len = 0u;
    bool multi_ok = true;
    for (uint32_t r = 0u; r < 500u; r++) {
        out_len = 0u;
        if (wubu_mesh_spec_verify_tree(&tree, UINT32_MAX, &rng, 1e-12,
                                       NULL, 0u, toks, 8u, &out_len,
                                       &st) != 0 || out_len != 2u) {
            multi_ok = false;
            break;
        }
    }
    WUBU_MESH_SELFTEST_CHECK(multi_ok);

    tree.nodes[2].depth = tree.depth + 1u;
    WUBU_MESH_SELFTEST_CHECK(
        wubu_mesh_spec_verify_tree(&tree, UINT32_MAX, &rng, 1e-12, NULL, 0u,
                                   toks, 8u, &out_len, &st) == -1);
    tree.nodes[2].depth = 1u;
    wubu_mesh_spec_tree_destroy(&tree);

    WuBuMeshSpecTree leaf;
    WUBU_MESH_SELFTEST_CHECK(wubu_mesh_spec_tree_init(&leaf, 4u, 1u, 1u) == 0);
    WUBU_MESH_SELFTEST_CHECK(
        wubu_mesh_spec_tree_add_node(&leaf, UINT32_MAX, 0u, 0.0, 0.0) == 0);
    double masked[4] = {0.0, 0.0, 0.0, 0.0};
    wubu_mesh_rng_seed(&rng, 7u);
    out_len = 0u;
    WUBU_MESH_SELFTEST_CHECK(
        wubu_mesh_spec_verify_tree(&leaf, 0u, &rng, 1e-12, masked, 4u,
                                   toks, 8u, &out_len, &st) == 0);
    WUBU_MESH_SELFTEST_CHECK(out_len == 1u && toks[0] == 0u);
    double nanlogit[2] = {0.5, NAN};
    WUBU_MESH_SELFTEST_CHECK(
        wubu_mesh_spec_verify_tree(&leaf, 0u, &rng, 1e-12, nanlogit, 2u,
                                   toks, 8u, &out_len, &st) == -1);
    WUBU_MESH_SELFTEST_CHECK(
        wubu_mesh_spec_verify_tree(&leaf, 0u, &rng, 0.0, NULL, 0u,
                                   toks, 8u, &out_len, &st) == -1);
    wubu_mesh_spec_tree_destroy(&leaf);

    *fails_p += fails;
}

static double mesh_test_now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static double mesh_test_ref_kl(const double *row, const double *prompt,
                               uint32_t dim, double kl_max)
{
    double kl_sum = 0.0;
    for (uint32_t j = 0u; j < dim; j++) {
        double diff = row[j] - prompt[j];
        if (diff > kl_max) diff = kl_max;
        if (diff < -kl_max) diff = -kl_max;
        double kl = exp(diff) - 1.0 - diff;
        if (kl > kl_max) kl = kl_max;
        kl_sum += kl;
    }
    return kl_sum / (double)dim;
}

static void mesh_test_rollout_parallel(int *fails_p)
{
    int fails = 0;
    WuBuMeshConfig cfg;
    mesh_test_config(&cfg);
    WuBuMeshRolloutLimits limits = {1.0e6, 20.0};

    WuBuMeshRolloutWorkspace ws;
    WUBU_MESH_SELFTEST_CHECK(mesh_rollout_workspace_init(&ws, 0u, 4u) == -1);
    WUBU_MESH_SELFTEST_CHECK(mesh_rollout_workspace_init(&ws, 3u, 0u) == -1);
    WUBU_MESH_SELFTEST_CHECK(mesh_rollout_workspace_init(&ws, 8u, 4096u) == 0);

    uint64_t rng = UINT64_C(0x0f1e2d3c4b5a6978);
    uint32_t nonfinite = 0u;
    for (uint32_t t = 0u; t < 1000u; t++) {
        uint32_t n = 1u + (uint32_t)(mesh_test_rng(&rng) % 8u);
        uint32_t dim = 1u + (uint32_t)(mesh_test_rng(&rng) % 64u);
        double prompt[64], grads[8 * 64], rewards[8];
        double got_seq[64], got_par[64], ref[64];
        for (uint32_t j = 0u; j < dim; j++) {
            prompt[j] = mesh_test_unit(&rng) * 2.0 - 1.0;
        }
        for (uint32_t i = 0u; i < n; i++) {
            rewards[i] = (mesh_test_unit(&rng) * 2.0 - 1.0) * 10.0;
            for (uint32_t j = 0u; j < dim; j++) {
                grads[i * dim + j] = mesh_test_unit(&rng) * 2.0 - 1.0;
            }
        }
        if ((t % 37u) == 0u) rewards[0] = NAN;
        if ((t % 53u) == 0u) rewards[n - 1u] = INFINITY;
        if ((t % 71u) == 0u) rewards[n - 1u] = -INFINITY;
        if ((t % 89u) == 0u) rewards[0] = 1e308;
        double rclamp[8];
        double sum = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            rclamp[i] = mesh_reward_clamp(rewards[i], limits.reward_clamp);
            sum += rclamp[i];
        }
        double mean = sum / (double)n;
        double var = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            double d = rclamp[i] - mean;
            var += d * d;
        }
        double sd = sqrt(var / (double)n);
        if (sd < cfg.eps) sd = cfg.eps;
        for (uint32_t j = 0u; j < dim; j++) ref[j] = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            double adv = (rclamp[i] - mean) / sd;
            double kl = mesh_test_ref_kl(grads + (size_t)i * dim, prompt, dim,
                                        limits.kl_clamp);
            double scale = adv / (1.0 + kl);
            for (uint32_t j = 0u; j < dim; j++) {
                ref[j] += scale * grads[i * dim + j];
            }
        }
        for (uint32_t j = 0u; j < dim; j++) ref[j] /= (double)n;

        WuBuMeshPromptView pv = {prompt, dim, 1u};
        uint32_t used_seq = 0u, used_par = 0u;
        int rc1 = mesh_rollout_accumulate(&pv, grads, rewards, n, dim, &cfg,
                                          &ws, &limits, got_seq, 1u, &used_seq);
        int rc2 = mesh_rollout_accumulate(&pv, grads, rewards, n, dim, &cfg,
                                          &ws, &limits, got_par, 4u, &used_par);
        if (rc1 != 0 || rc2 != 0) {
            fails++;
            continue;
        }
        if (!mesh_all_finite(got_seq, dim) || !mesh_all_finite(got_par, dim)) {
            nonfinite++;
            continue;
        }
        for (uint32_t j = 0u; j < dim; j++) {
            if (fabs(got_seq[j] - ref[j]) > 1e-12 + 1e-10 * fabs(ref[j])) {
                fails++;
                break;
            }
            if (got_seq[j] != got_par[j]) {
                fails++;
                break;
            }
        }
    }
    WUBU_MESH_SELFTEST_CHECK(nonfinite == 0u);

    double prompt[4096], grads[8 * 4096], rewards[8];
    double out[4096];
    for (uint32_t j = 0u; j < 4096u; j++) {
        prompt[j] = mesh_test_unit(&rng) * 2.0 - 1.0;
    }
    for (uint32_t i = 0u; i < 8u; i++) {
        rewards[i] = (mesh_test_unit(&rng) * 2.0 - 1.0);
        for (uint32_t j = 0u; j < 4096u; j++) {
            grads[i * 4096u + j] = mesh_test_unit(&rng) * 2.0 - 1.0;
        }
    }
    rewards[0] = NAN;
    rewards[7] = INFINITY;
    WuBuMeshPromptView pv = {prompt, 4096u, 1u};
    uint32_t used_seq = 0u, used_par = 0u;
    WUBU_MESH_SELFTEST_CHECK(
        mesh_rollout_accumulate(&pv, grads, rewards, 8u, 4096u, &cfg, &ws,
                                &limits, out, 1u, &used_seq) == 0);
    WUBU_MESH_SELFTEST_CHECK(used_seq == 1u);
    double seq_snapshot[4096];
    memcpy(seq_snapshot, out, sizeof(seq_snapshot));
    WUBU_MESH_SELFTEST_CHECK(
        mesh_rollout_accumulate(&pv, grads, rewards, 8u, 4096u, &cfg, &ws,
                                &limits, out, 4u, &used_par) == 0);
    WUBU_MESH_SELFTEST_CHECK(used_par == 4u);
    for (uint32_t j = 0u; j < 4096u; j++) {
        WUBU_MESH_SELFTEST_CHECK(out[j] == seq_snapshot[j]);
    }

    double all_same[8];
    for (uint32_t i = 0u; i < 8u; i++) all_same[i] = 3.0;
    WUBU_MESH_SELFTEST_CHECK(
        mesh_rollout_accumulate(&pv, grads, all_same, 8u, 4096u, &cfg, &ws,
                                &limits, out, 1u, &used_seq) == 0);
    for (uint32_t j = 0u; j < 4096u; j++) {
        WUBU_MESH_SELFTEST_CHECK(out[j] == 0.0);
    }

    WuBuMeshPromptView bad = {prompt, 4096u, 0u};
    WUBU_MESH_SELFTEST_CHECK(
        mesh_rollout_accumulate(&bad, grads, rewards, 8u, 4096u, &cfg, &ws,
                                &limits, out, 1u, &used_seq) == -1);
    WUBU_MESH_SELFTEST_CHECK(
        mesh_rollout_accumulate(&pv, grads, rewards, 9u, 4096u, &cfg, &ws,
                                &limits, out, 1u, &used_seq) == -1);
    prompt[0] = NAN;
    WUBU_MESH_SELFTEST_CHECK(
        mesh_rollout_accumulate(&pv, grads, rewards, 8u, 4096u, &cfg, &ws,
                                &limits, out, 1u, &used_seq) == -1);
    prompt[0] = 0.0;
    grads[0] = INFINITY;
    WUBU_MESH_SELFTEST_CHECK(
        mesh_rollout_accumulate(&pv, grads, rewards, 8u, 4096u, &cfg, &ws,
                                &limits, out, 1u, &used_seq) == -1);
    grads[0] = 0.0;

    double t0 = mesh_test_now_ms();
    for (uint32_t r = 0u; r < 200u; r++) {
        (void)mesh_rollout_accumulate(&pv, grads, rewards, 8u, 4096u, &cfg,
                                      &ws, &limits, out, 1u, NULL);
    }
    double t_seq = mesh_test_now_ms() - t0;
    double t1 = mesh_test_now_ms();
    for (uint32_t r = 0u; r < 200u; r++) {
        (void)mesh_rollout_accumulate(&pv, grads, rewards, 8u, 4096u, &cfg,
                                      &ws, &limits, out, 4u, NULL);
    }
    double t_par = mesh_test_now_ms() - t1;
    WUBU_MESH_SELFTEST_CHECK(mesh_finite(t_seq) && t_seq >= 0.0);
    WUBU_MESH_SELFTEST_CHECK(mesh_finite(t_par) && t_par >= 0.0);
    printf("BENCH rollout-accum: n=8 dim=4096 iters=200 seq=%.3fms par4=%.3fms"
           " speedup=%.2fx\n", t_seq, t_par, (t_par > 0.0) ? t_seq / t_par : 0.0);

    mesh_rollout_workspace_destroy(&ws);
    *fails_p += fails;
}

static void mesh_test_fuzz(int *fails_p)
{
    int fails = 0;
    WuBuMeshConfig cfg;
    mesh_test_config(&cfg);

    WuBuMeshWorkerTable wt;
    WUBU_MESH_SELFTEST_CHECK(wubu_mesh_workers_init(&wt, 1u) == 0);
    WUBU_MESH_SELFTEST_CHECK(wubu_mesh_worker_join(&wt, 1, 0u, 1.0) == 0);
    WUBU_MESH_SELFTEST_CHECK(wubu_mesh_worker_heartbeat(&wt, 1, 0u, 0u) == 0);
    uint64_t rng = UINT64_C(0xd1b54a32d192ed03);
    uint32_t nonfinite_out = 0u;
    uint32_t handled = 0u;
    for (uint32_t t = 0u; t < 10000u; t++) {
        uint32_t dim = 1u + (uint32_t)(mesh_test_rng(&rng) % 8u);
        double row[8];
        for (uint32_t j = 0u; j < dim; j++) {
            row[j] = (mesh_test_unit(&rng) * 2.0 - 1.0) * 1000.0;
        }
        if ((t % 53u) == 0u) row[0] = NAN;
        if ((t % 71u) == 0u) row[dim - 1u] = -INFINITY;
        if ((t % 89u) == 0u) row[0] = INFINITY;
        if ((t % 97u) == 0u) row[0] = 1e308;
        double mean[8];
        int rc = wubu_mesh_elastic_aggregate(&wt, row, dim, &cfg, 1u, 0u,
                                             100u, mean, NULL);
        if (rc == 0) {
            handled++;
            if (!mesh_all_finite(mean, dim)) nonfinite_out++;
        } else if (rc != -1) {
            nonfinite_out++;
        }
    }
    WUBU_MESH_SELFTEST_CHECK(nonfinite_out == 0u);
    WUBU_MESH_SELFTEST_CHECK(handled > 0u);
    wubu_mesh_workers_destroy(&wt);

    uint64_t rng2 = UINT64_C(0x9e3779b97f4a7c15);
    for (uint32_t len = 0u; len <= 1000u; len++) {
        uint32_t n = len % 13u;
        uint32_t dim = (len % 17u) + 1u;
        double mat[13 * 17];
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t j = 0u; j < dim; j++) {
                mat[i * dim + j] = mesh_test_unit(&rng2) * 2.0 - 1.0;
            }
        }
        double mean[17];
        WuBuMeshByzantineStats st;
        int rc = wubu_mesh_byzantine_aggregate(mat, n, dim, &cfg, mean, &st);
        if (n == 0u) {
            if (rc != -1) fails++;
        } else if (rc != 0 || !mesh_all_finite(mean, dim)) {
            fails++;
        }
    }

    uint64_t rng3 = UINT64_C(0x243f6a8885a308d3);
    for (uint32_t t = 0u; t < 1000u; t++) {
        WuBuMeshSpecTree tree;
        uint32_t branch = 2u + (uint32_t)(mesh_test_rng(&rng3) % 2u);
        uint32_t depth = 1u + (uint32_t)(mesh_test_rng(&rng3) % 3u);
        uint32_t cap = 4u + branch * depth;
        if (wubu_mesh_spec_tree_init(&tree, cap, branch, depth) != 0) {
            fails++;
            continue;
        }
        (void)wubu_mesh_spec_tree_add_node(&tree, UINT32_MAX, 0u, 0.0, 0.0);
        for (uint32_t c = 0u; c < branch && tree.count < cap; c++) {
            double q = 0.05 + 0.95 * mesh_test_unit(&rng3);
            double p = mesh_test_unit(&rng3);
            (void)wubu_mesh_spec_tree_add_node(&tree, 0u, c, q, p);
        }
        WuBuMeshRng s_rng;
        wubu_mesh_rng_seed(&s_rng, (uint64_t)t + 1u);
        WuBuMeshSpecStats st;
        memset(&st, 0, sizeof(st));
        double bonus[3] = {0.2, 0.3, 0.5};
        uint32_t toks[8] = {0u};
        uint32_t out_len = 0u;
        int rc = wubu_mesh_spec_verify_tree(&tree, 0u, &s_rng, 1e-12,
                                            bonus, 3u, toks, 8u, &out_len, &st);
        if (rc != 0 || out_len == 0u || out_len > 8u) fails++;
        for (uint32_t k = 0u; k < out_len; k++) {
            if (toks[k] > 2u) fails++;
        }
        wubu_mesh_spec_tree_destroy(&tree);
    }

    *fails_p += fails;
}

int wubu_mesh_self_test(void)
{
    int fails = 0;
    mesh_test_boundaries(&fails);
    mesh_test_oracles(&fails);
    mesh_test_speculative(&fails);
    mesh_test_rollout_parallel(&fails);
    mesh_test_fuzz(&fails);
    return fails;
}

#undef WUBU_MESH_SELFTEST_CHECK

/* ------------------------------------------------------------------------- *
 * Single-entry live runtime hook
 * ------------------------------------------------------------------------- */

int wubu_mesh_runtime_hook(const char *ckpt_path,
                           const char *out_ckpt_path,
                           const WuBuMeshRuntimeCfg *cfg,
                           WuBuMeshRuntimeReport *out)
{
    if (out) memset(out, 0, sizeof(*out));
    if (!ckpt_path || !cfg) return -1;
    if (wubu_mesh_config_validate(&cfg->mesh) != 0) return -1;

    const uint32_t W = cfg->mesh.world_size;
    const uint32_t dim = cfg->mesh.dim;
    const uint32_t rounds = (cfg->rounds == 0u) ? 1u : cfg->rounds;
    if (W > 4096u || dim > 1048576u) return -1;

    WuBuModel model;
    memset(&model, 0, sizeof(model));
    if (wubu_load(&model, ckpt_path) != 0) return -1;
    if ((uint64_t)cfg->slice_offset + (uint64_t)dim > (uint64_t)model.n_params ||
        !model.params) {
        wubu_free(&model);
        return -1;
    }

    double *mat = (double *)malloc((size_t)W * (size_t)dim * sizeof(double));
    double *ring = (double *)calloc(dim, sizeof(double));
    double *tree = (double *)calloc(dim, sizeof(double));
    double *ref = (double *)calloc(dim, sizeof(double));
    double *ball = (double *)malloc((size_t)W * (size_t)dim * sizeof(double));
    double *weights = (double *)malloc((size_t)W * sizeof(double));
    double *eball = (double *)calloc(dim, sizeof(double));
    double *zero = (double *)calloc(dim, sizeof(double));
    if (!mat || !ring || !tree || !ref || !ball || !weights || !eball || !zero) {
        free(mat); free(ring); free(tree); free(ref);
        free(ball); free(weights); free(eball); free(zero);
        wubu_free(&model);
        return -1;
    }

    /* Deterministic worker replicas built from the real checkpoint slice. */
    WuBuMeshRng rng;
    wubu_mesh_rng_seed(&rng, cfg->seed);
    for (uint32_t j = 0u; j < dim; j++) {
        double base = (double)model.params[(size_t)cfg->slice_offset + j];
        for (uint32_t w = 0u; w < W; w++) {
            double u = wubu_mesh_rng_uniform(&rng);
            double v = base + cfg->perturbation * (2.0 * u - 1.0);
            mat[(size_t)w * dim + j] = v;
            ref[j] += v;
        }
        ref[j] /= (double)W;
    }

    uint64_t bytes_sent = 0u;
    uint64_t bytes_recv = 0u;
    uint64_t stale_workers = 0u;
    double mean_staleness_weight = 0.0;
    for (uint32_t r = 0u; r < rounds; r++) {
        WuBuMeshAllReduceStats rs;
        memset(&rs, 0, sizeof(rs));
        if (wubu_mesh_ring_allreduce_tangent(mat, NULL, W, dim, &cfg->mesh, r,
                                             ring, &rs) != 0) {
            goto cleanup_fail;
        }
        bytes_sent += rs.bytes_sent;
        bytes_recv += rs.bytes_recv;
        stale_workers = rs.stale_workers;
        mean_staleness_weight = rs.mean_staleness_weight;
        if (wubu_mesh_tree_allreduce_tangent(mat, NULL, W, dim, &cfg->mesh, r,
                                             tree, NULL) != 0) {
            goto cleanup_fail;
        }
    }

    double ring_vs_tree = 0.0;
    double ring_vs_ref = 0.0;
    for (uint32_t j = 0u; j < dim; j++) {
        double e1 = fabs(ring[j] - tree[j]);
        double e2 = fabs(ring[j] - ref[j]);
        if (!mesh_finite(e1) || !mesh_finite(e2)) goto cleanup_fail;
        if (e1 > ring_vs_tree) ring_vs_tree = e1;
        if (e2 > ring_vs_ref) ring_vs_ref = e2;
    }

    for (uint32_t w = 0u; w < W; w++) {
        if (wubu_mesh_exp_map(zero, mat + (size_t)w * dim, dim, &cfg->mesh,
                              ball + (size_t)w * dim) != 0) {
            goto cleanup_fail;
        }
        weights[w] = 1.0;
    }
    uint32_t merges = 0u;
    if (wubu_mesh_tree_einstein_allreduce(ball, weights, W, dim, &cfg->mesh,
                                          eball, &merges) != 0) {
        goto cleanup_fail;
    }
    double en2 = 0.0;
    bool einstein_finite = true;
    for (uint32_t j = 0u; j < dim; j++) {
        if (!mesh_finite(eball[j])) einstein_finite = false;
        en2 += eball[j] * eball[j];
    }
    double max_bn2 = cfg->mesh.curvature * en2;
    if (!mesh_finite(max_bn2) || max_bn2 >= 1.0) einstein_finite = false;

    bool wrote_checkpoint = false;
    bool reload_verified = false;
    if (out_ckpt_path && out_ckpt_path[0]) {
        for (uint32_t j = 0u; j < dim; j++) {
            model.params[(size_t)cfg->slice_offset + j] = (float)ring[j];
        }
        if (wubu_save(&model, out_ckpt_path, false) != 0) goto cleanup_fail;
        wrote_checkpoint = true;

        WuBuModel reloaded;
        memset(&reloaded, 0, sizeof(reloaded));
        if (wubu_load(&reloaded, out_ckpt_path) == 0) {
            bool ok = reloaded.params != NULL;
            for (uint32_t j = 0u; ok && j < dim; j++) {
                float got = reloaded.params[(size_t)cfg->slice_offset + j];
                if (got != (float)ring[j]) ok = false;
            }
            reload_verified = ok;
            wubu_free(&reloaded);
        }
    }

    if (out) {
        out->world_size = W;
        out->dim = dim;
        out->rounds = rounds;
        out->bytes_sent = bytes_sent;
        out->bytes_recv = bytes_recv;
        out->stale_workers = stale_workers;
        out->einstein_merges = merges;
        out->ring_vs_tree_max_err = ring_vs_tree;
        out->ring_vs_reference_max_err = ring_vs_ref;
        out->mean_staleness_weight = mean_staleness_weight;
        out->max_bn2 = max_bn2;
        out->einstein_finite = einstein_finite;
        out->wrote_checkpoint = wrote_checkpoint;
        out->reload_verified = reload_verified;
    }

    free(mat); free(ring); free(tree); free(ref);
    free(ball); free(weights); free(eball); free(zero);
    wubu_free(&model);
    return 0;

cleanup_fail:
    free(mat); free(ring); free(tree); free(ref);
    free(ball); free(weights); free(eball); free(zero);
    wubu_free(&model);
    return -1;
}



