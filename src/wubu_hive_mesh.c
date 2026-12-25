#define _POSIX_C_SOURCE 200809L

#include "wubu_hive_mesh.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

#define WUBU_MESH_FNV_OFFSET UINT64_C(1469598103934665603)
#define WUBU_MESH_FNV_PRIME  UINT64_C(1099511628211)

/* ------------------------------------------------------------------------- *
 * Small numerical helpers
 * ------------------------------------------------------------------------- */

static bool mesh_finite(double x)
{
    return isfinite(x) != 0;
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
    *out_weight = pow(cfg->staleness_decay, (double)staleness);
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
        if (staleness && wubu_mesh_staleness_weight(cfg, staleness[i], &w) != 0) {
            return -1;
        } else if (!staleness) {
            w = 1.0;
        }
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
        norms[i] = mesh_norm(matrix + (size_t)i * (size_t)dim, dim);
        sum += norms[i];
    }
    double mean = sum / (double)n_workers;
    if (sigma_tol <= 0.0 || n_workers < 2u) {
        for (uint32_t i = 0u; i < n_workers; i++) out_mask[i] = 1u;
        free(norms);
        return (int)n_workers;
    }
    double var = 0.0;
    for (uint32_t i = 0u; i < n_workers; i++) {
        double d = norms[i] - mean;
        var += d * d;
    }
    double std = sqrt(var / (double)n_workers);
    double threshold = mean + sigma_tol * std;
    int kept = 0;
    for (uint32_t i = 0u; i < n_workers; i++) {
        out_mask[i] = (norms[i] <= threshold) ? 1u : 0u;
        if (out_mask[i]) kept++;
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
        norms[i] = mesh_norm(matrix + (size_t)i * (size_t)dim, dim);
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
    if (cfg->n_byzantine > 0u && s >= 2u * cfg->n_byzantine + 3u) {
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
        local.trimmed_coords = 2u * trim * dim;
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
    if (!wt || !wt->slots || !matrix || !out_mean || !cfg || dim == 0u)
        return -1;
    if (wubu_mesh_config_validate(cfg) != 0) return -1;

    WuBuMeshElasticStats local;
    memset(&local, 0, sizeof(local));

    double *acc = (double *)calloc((size_t)dim, sizeof(double));
    if (!acc) return -1;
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
        if (slot->state == WUBU_MESH_WORKER_ACTIVE &&
            now_ns > slot->last_heartbeat_ns &&
            now_ns - slot->last_heartbeat_ns > timeout_ns) {
            slot->state = WUBU_MESH_WORKER_STRAGGLER;
            wt->total_stragglers++;
        }
        double sw = 1.0;
        if (wubu_mesh_staleness_weight(cfg, slot->staleness, &sw) != 0) {
            free(acc);
            return -1;
        }
        double w = slot->base_weight * sw;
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

    if (used == 0u || sum_w <= cfg->eps) {
        free(acc);
        return -1;
    }
    for (uint32_t j = 0u; j < dim; j++) out_mean[j] = acc[j] / sum_w;
    free(acc);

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
    uint32_t idx = tree->count;
    WuBuMeshSpecNode *n = &tree->nodes[idx];
    n->parent = parent;
    n->token = token;
    n->depth = (parent == UINT32_MAX) ? 0u : tree->nodes[parent].depth + 1u;
    n->draft_prob = draft_prob;
    n->target_prob = target_prob;
    tree->count++;
    return (int)idx;
}

int wubu_mesh_spec_verify_tree(const WuBuMeshSpecTree *tree, uint32_t root,
                               WuBuMeshRng *rng, double eps,
                               const double *bonus_probs, uint32_t bonus_vocab,
                               uint32_t *out_tokens, uint32_t out_cap,
                               uint32_t *out_len, WuBuMeshSpecStats *stats)
{
    if (!tree || !tree->nodes || !rng || !out_tokens || !out_len || !stats ||
        root >= tree->count || !mesh_finite(eps) || eps <= 0.0) return -1;
    if (bonus_probs && bonus_vocab == 0u) return -1;

    uint32_t emitted = 0u;
    uint32_t current = root;
    for (;;) {
        if (emitted >= out_cap) break;
        uint32_t n_children = 0u;
        double qsum = 0.0;
        double psum = 0.0;
        for (uint32_t i = 0u; i < tree->count; i++) {
            if (tree->nodes[i].parent != current) continue;
            n_children++;
            qsum += tree->nodes[i].draft_prob;
            psum += tree->nodes[i].target_prob;
        }
        if (n_children == 0u) {
            if (bonus_probs && bonus_vocab > 0u && emitted < out_cap) {
                uint32_t bt = 0u;
                if (wubu_mesh_spec_sample_distribution(bonus_probs, bonus_vocab,
                                                       rng, &bt) == 0) {
                    out_tokens[emitted++] = bt;
                    stats->bonus_tokens++;
                }
            }
            break;
        }
        if (qsum <= eps) break;

        double p_other = 1.0 - psum;
        if (p_other < 0.0) p_other = 0.0;
        double s_accept = 0.0;
        double resid_total = p_other;
        for (uint32_t i = 0u; i < tree->count; i++) {
            if (tree->nodes[i].parent != current) continue;
            double qn = tree->nodes[i].draft_prob / qsum;
            double p = tree->nodes[i].target_prob;
            s_accept += (p < qn) ? p : qn;
            resid_total += (p > qn) ? (p - qn) : 0.0;
        }
        stats->verified_nodes += n_children;

        double u = wubu_mesh_rng_uniform(rng);
        if (u < s_accept && s_accept > eps) {
            double r = wubu_mesh_rng_uniform(rng) * s_accept;
            double acc = 0.0;
            uint32_t chosen = UINT32_MAX;
            uint32_t last_pos = UINT32_MAX;
            for (uint32_t i = 0u; i < tree->count; i++) {
                if (tree->nodes[i].parent != current) continue;
                double qn = tree->nodes[i].draft_prob / qsum;
                double p = tree->nodes[i].target_prob;
                double w = (p < qn) ? p : qn;
                if (w <= 0.0) continue;
                last_pos = i;
                acc += w;
                if (chosen == UINT32_MAX && r < acc) chosen = i;
            }
            if (chosen == UINT32_MAX) chosen = last_pos;
            if (chosen == UINT32_MAX) break;
            out_tokens[emitted++] = tree->nodes[chosen].token;
            stats->accepted_nodes++;
            current = chosen;
            continue;
        }

        if (resid_total > eps) {
            double r = wubu_mesh_rng_uniform(rng) * resid_total;
            double acc = 0.0;
            uint32_t chosen = UINT32_MAX;
            for (uint32_t i = 0u; i < tree->count; i++) {
                if (tree->nodes[i].parent != current) continue;
                double qn = tree->nodes[i].draft_prob / qsum;
                double p = tree->nodes[i].target_prob;
                double w = (p > qn) ? (p - qn) : 0.0;
                if (w <= 0.0) continue;
                acc += w;
                if (chosen == UINT32_MAX && r < acc) chosen = i;
            }
            if (chosen != UINT32_MAX) {
                out_tokens[emitted++] = tree->nodes[chosen].token;
            } else if (bonus_probs && bonus_vocab > 0u && emitted < out_cap) {
                uint32_t bt = 0u;
                if (wubu_mesh_spec_sample_distribution(bonus_probs, bonus_vocab,
                                                       rng, &bt) == 0) {
                    out_tokens[emitted++] = bt;
                    stats->bonus_tokens++;
                }
            }
        }
        stats->rejected_rounds++;
        break;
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
}

bool wubu_mesh_spsc_push(WuBuMeshSpscRing *ring, const WuBuMeshBatch *batch)
{
    if (!ring || !ring->slots || !batch) return false;
    uint64_t tail = atomic_load_explicit(&ring->tail, memory_order_relaxed);
    uint64_t head = atomic_load_explicit(&ring->head, memory_order_acquire);
    if (tail - head >= (uint64_t)ring->capacity) return false;
    ring->slots[(size_t)(tail & (uint64_t)ring->mask)] = *batch;
    atomic_store_explicit(&ring->tail, tail + 1u, memory_order_release);
    return true;
}

bool wubu_mesh_spsc_pop(WuBuMeshSpscRing *ring, WuBuMeshBatch *out)
{
    if (!ring || !ring->slots || !out) return false;
    uint64_t head = atomic_load_explicit(&ring->head, memory_order_relaxed);
    uint64_t tail = atomic_load_explicit(&ring->tail, memory_order_acquire);
    if (head == tail) return false;
    *out = ring->slots[(size_t)(head & (uint64_t)ring->mask)];
    atomic_store_explicit(&ring->head, head + 1u, memory_order_release);
    return true;
}

uint32_t wubu_mesh_spsc_count(const WuBuMeshSpscRing *ring)
{
    if (!ring || !ring->slots) return 0u;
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

bool wubu_mesh_mpsc_push(WuBuMeshMpscQueue *queue, const WuBuMeshBatch *batch)
{
    if (!queue || !queue->cells || !batch) return false;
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
    if (!queue || !queue->cells || !out) return false;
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
    if (!queue || !queue->cells) return 0u;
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



