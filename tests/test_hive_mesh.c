/*
 * test_hive_mesh.c -- Correctness, concurrency, statistical-exactness and
 * measured-performance tests for the Elastic WuBuHive P2P Mesh
 * (include/wubu_hive_mesh.h).
 */
#define _POSIX_C_SOURCE 200809L

#include "wubu_hive_mesh.h"

#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static WuBuMeshConfig make_cfg(void)
{
    WuBuMeshConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.world_size = 8u;
    cfg.dim = 16u;
    cfg.curvature = 0.75;
    cfg.max_norm_ratio = 0.85;
    cfg.eps = 1e-12;
    cfg.tree_fanout = 2u;
    cfg.n_byzantine = 2u;
    cfg.max_staleness = 8u;
    cfg.staleness_decay = 0.75;
    cfg.straggler_weight_floor = 0.25;
    cfg.trim_k = 1u;
    cfg.outlier_sigma = 1.0;
    cfg.quant_buckets = 8u;
    cfg.draft_branch = 2u;
    cfg.draft_depth = 4u;
    cfg.queue_capacity = 16u;
    return cfg;
}

static void fill_wave(double *v, uint32_t n, double freq, double amp, double phase)
{
    for (uint32_t i = 0u; i < n; i++) {
        v[i] = amp * sin(freq * (double)(i + 1u) + phase);
    }
}

/* ---------------- Test 1: config validation ---------------- */
static void test_config_and_validation(void)
{
    printf("[Test 1] configuration invariants\n");
    WuBuMeshConfig cfg = make_cfg();
    CHECK(wubu_mesh_config_validate(&cfg) == 0, "baseline config valid");
    CHECK(wubu_mesh_config_validate(NULL) == -1, "NULL config rejected");

    WuBuMeshConfig bad = cfg;
    bad.world_size = 0u;
    CHECK(wubu_mesh_config_validate(&bad) == -1, "world_size=0 rejected");
    bad = cfg;
    bad.dim = 0u;
    CHECK(wubu_mesh_config_validate(&bad) == -1, "dim=0 rejected");
    bad = cfg;
    bad.curvature = 0.0;
    CHECK(wubu_mesh_config_validate(&bad) == -1, "curvature=0 rejected");
    bad = cfg;
    bad.max_norm_ratio = 1.0;
    CHECK(wubu_mesh_config_validate(&bad) == -1, "max_norm_ratio=1 rejected");
    bad = cfg;
    bad.eps = 0.0;
    CHECK(wubu_mesh_config_validate(&bad) == -1, "eps=0 rejected");
    bad = cfg;
    bad.tree_fanout = 1u;
    CHECK(wubu_mesh_config_validate(&bad) == -1, "tree_fanout=1 rejected");
    bad = cfg;
    bad.staleness_decay = 1.5;
    CHECK(wubu_mesh_config_validate(&bad) == -1, "staleness_decay>1 rejected");
    bad = cfg;
    bad.straggler_weight_floor = 0.0;
    CHECK(wubu_mesh_config_validate(&bad) == -1, "straggler floor=0 rejected");
    bad = cfg;
    bad.queue_capacity = 12u;
    CHECK(wubu_mesh_config_validate(&bad) == -1, "non-pow2 queue capacity rejected");
}

/* ---------------- Test 2: topology ---------------- */
static void test_topology(void)
{
    printf("[Test 2] P2P topology, ring/tree layout, epoch fencing and hash\n");
    WuBuMeshTopology topo;
    CHECK(wubu_mesh_topology_init(&topo, 3u) == 0, "topology init");
    uint64_t e0 = 0u;
    CHECK(wubu_mesh_topology_join(&topo, 0, 100u, &e0) == 0, "join rank 0");
    uint64_t e1 = 0u;
    CHECK(wubu_mesh_topology_join(&topo, 1, 101u, &e1) == 0, "join rank 1");
    CHECK(e1 > e0, "join bumps membership epoch");
    uint64_t e2 = 0u;
    CHECK(wubu_mesh_topology_join(&topo, 2, 102u, &e2) == 0, "join rank 2");
    CHECK(wubu_mesh_topology_join(&topo, 3, 103u, &e2) == -1, "capacity enforced");

    uint64_t h1 = wubu_mesh_topology_hash(&topo);
    CHECK(h1 != 0u, "topology hash non-zero");
    CHECK(wubu_mesh_topology_heartbeat(&topo, 1, 200u, 1.5, e1) == 0,
          "heartbeat accepted");
    CHECK(wubu_mesh_topology_heartbeat(&topo, 1, 210u, 1.2, e1 - 1u) == -1,
          "stale epoch heartbeat rejected");
    CHECK(wubu_mesh_topology_leave(&topo, 2, e2 - 1u) == -1,
          "stale epoch leave rejected");
    CHECK(wubu_mesh_topology_leave(&topo, 2, e2) == 0, "fresh leave accepted");
    uint64_t h2 = wubu_mesh_topology_hash(&topo);
    CHECK(h2 != h1, "leave changes topology hash");
    CHECK(wubu_mesh_topology_heartbeat(&topo, 2, 220u, 1.0, e2) == -1,
          "heartbeat after leave rejected");
    wubu_mesh_topology_destroy(&topo);
    CHECK(topo.peers == NULL, "topology destroy clears");

    uint32_t prev = 0u, next = 0u;
    CHECK(wubu_mesh_ring_neighbors(4u, 0u, &prev, &next) == 0, "ring rank 0");
    CHECK(prev == 3u && next == 1u, "ring neighbors wrap correctly");
    CHECK(wubu_mesh_ring_neighbors(4u, 3u, &prev, &next) == 0, "ring rank 3");
    CHECK(prev == 2u && next == 0u, "ring neighbors wrap forward");
    CHECK(wubu_mesh_ring_neighbors(4u, 4u, &prev, &next) == -1,
          "ring rank out of range rejected");

    int parent = 0;
    uint32_t children[8], n_children = 0u;
    CHECK(wubu_mesh_tree_layout(7u, 2u, 0u, &parent, children, 8u,
                                &n_children) == 0, "tree root layout");
    CHECK(parent == -1 && n_children == 2u && children[0] == 1u &&
          children[1] == 2u, "tree root children");
    CHECK(wubu_mesh_tree_layout(7u, 2u, 1u, &parent, children, 8u,
                                &n_children) == 0, "tree node layout");
    CHECK(parent == 0 && n_children == 2u && children[0] == 3u &&
          children[1] == 4u, "tree node 1 parent/children");
    CHECK(wubu_mesh_tree_layout(7u, 2u, 3u, &parent, children, 8u,
                                &n_children) == 0, "tree leaf layout");
    CHECK(parent == 1 && n_children == 0u, "tree leaf has no children");
    CHECK(wubu_mesh_tree_layout(7u, 2u, 7u, &parent, children, 8u,
                                &n_children) == -1, "tree out-of-range rejected");
}

/* ---------------- Test 3: hyperbolic geometry ---------------- */
static void test_hyperbolic_geometry(void)
{
    printf("[Test 3] exp/log maps, ball clipping and Einstein midpoint\n");
    WuBuMeshConfig cfg = make_cfg();
    const uint32_t d = 6u;
    double c = cfg.curvature;
    double v[6], x[6], vb[6];
    fill_wave(v, d, 0.31, 0.12, 0.2);
    for (uint32_t j = 0u; j < d; j++) x[j] = 0.0;

    CHECK(wubu_mesh_exp_map(x, v, d, &cfg, x) == 0, "exp_map at origin");
    double bn2 = 0.0;
    for (uint32_t j = 0u; j < d; j++) bn2 += c * x[j] * x[j];
    CHECK(bn2 < cfg.max_norm_ratio * cfg.max_norm_ratio + 1e-12,
          "exp_map stays inside interior ball (bn2=%.6f)", bn2);
    double zero[6];
    for (uint32_t j = 0u; j < d; j++) zero[j] = 0.0;
    CHECK(wubu_mesh_log_map(zero, x, d, &cfg, vb) == 0, "log_map at origin");
    double err = 0.0;
    for (uint32_t j = 0u; j < d; j++) {
        double e = fabs(vb[j] - v[j]);
        if (e > err) err = e;
    }
    CHECK(err < 1e-10, "origin exp/log roundtrip (max_err=%.3e)", err);

    double base[6], base_copy[6], pt[6];
    fill_wave(base, d, 0.17, 0.08, 1.1);
    memcpy(base_copy, base, sizeof(base));
    CHECK(wubu_mesh_exp_map(base, v, d, &cfg, pt) == 0, "exp_map at base");
    CHECK(wubu_mesh_log_map(base, pt, d, &cfg, vb) == 0, "log_map at base");
    err = 0.0;
    for (uint32_t j = 0u; j < d; j++) {
        double e = fabs(vb[j] - v[j]);
        if (e > err) err = e;
    }
    CHECK(err < 1e-9, "general exp/log roundtrip (max_err=%.3e)", err);
    err = 0.0;
    for (uint32_t j = 0u; j < d; j++) {
        double e = fabs(base[j] - base_copy[j]);
        if (e > err) err = e;
    }
    CHECK(err == 0.0, "log/exp does not mutate base");

    double out_ball[6];
    fill_wave(out_ball, d, 0.4, 10.0, 0.3);
    CHECK(wubu_mesh_ball_clip(out_ball, d, &cfg) == 0, "ball clip executes");
    double r = 0.0;
    for (uint32_t j = 0u; j < d; j++) r += out_ball[j] * out_ball[j];
    r = sqrt(c * r);
    CHECK(fabs(r - cfg.max_norm_ratio) < 1e-9,
          "ball clip lands on interior boundary (r=%.9f)", r);

    double nanv[6];
    fill_wave(nanv, d, 0.2, 0.1, 0.0);
    nanv[3] = NAN;
    CHECK(wubu_mesh_log_map(zero, nanv, d, &cfg, vb) == -1, "NaN point rejected");
    CHECK(wubu_mesh_exp_map(nanv, v, d, &cfg, pt) == -1, "NaN base rejected");

    /* Einstein midpoint: identical points, equal-weight symmetry, weighted. */
    double pts[4 * 6], weights[4], mean[6];
    for (uint32_t j = 0u; j < d; j++) pts[j] = 0.12 * sin(0.5 * (double)(j + 1u));
    weights[0] = 1.0;
    CHECK(wubu_mesh_einstein_midpoint(pts, weights, 1u, d, &cfg, mean) == 0,
          "Einstein midpoint single point");
    err = 0.0;
    for (uint32_t j = 0u; j < d; j++) {
        double e = fabs(mean[j] - pts[j]);
        if (e > err) err = e;
    }
    CHECK(err < 1e-12, "single-point Einstein midpoint identity");

    for (uint32_t j = 0u; j < d; j++) {
        pts[j] = 0.2 * sin(0.3 * (double)(j + 1u));
        pts[d + j] = -pts[j];
    }
    weights[0] = 0.5;
    weights[1] = 0.5;
    CHECK(wubu_mesh_einstein_midpoint(pts, weights, 2u, d, &cfg, mean) == 0,
          "Einstein midpoint symmetric pair");
    double mnorm = 0.0;
    for (uint32_t j = 0u; j < d; j++) mnorm += mean[j] * mean[j];
    CHECK(mnorm < 1e-24, "symmetric Einstein midpoint at origin (norm2=%.3e)", mnorm);

    for (uint32_t j = 0u; j < d; j++) {
        pts[j] = 0.25 * cos(0.21 * (double)(j + 1u));
        pts[d + j] = 0.18 * sin(0.17 * (double)(j + 1u));
        pts[2u * d + j] = -0.10 * cos(0.11 * (double)(j + 1u));
    }
    weights[0] = 1.0;
    weights[1] = 2.0;
    weights[2] = 1.0;
    CHECK(wubu_mesh_einstein_midpoint(pts, weights, 3u, d, &cfg, mean) == 0,
          "weighted Einstein midpoint");
    double mn2 = 0.0;
    for (uint32_t j = 0u; j < d; j++) mn2 += c * mean[j] * mean[j];
    CHECK(mn2 < cfg.max_norm_ratio * cfg.max_norm_ratio + 1e-12,
          "weighted Einstein midpoint inside ball");
    weights[0] = 0.0;
    weights[1] = 0.0;
    weights[2] = 0.0;
    CHECK(wubu_mesh_einstein_midpoint(pts, weights, 3u, d, &cfg, mean) == -1,
          "zero total weight rejected");
    weights[0] = -1.0;
    CHECK(wubu_mesh_einstein_midpoint(pts, weights, 3u, d, &cfg, mean) == -1,
          "negative weight rejected");
}

/* ---------------- Test 4: all-reduce ---------------- */
static void test_allreduce(void)
{
    printf("[Test 4] ring/tree async all-reduce and hyperbolic tree aggregation\n");
    WuBuMeshConfig cfg = make_cfg();
    const uint32_t n = 8u, d = 12u;
    cfg.world_size = n;
    cfg.dim = d;
    double mat[8 * 12], want[12], ring_out[12], tree_out[12];
    uint64_t staleness[8] = {0u, 0u, 1u, 0u, 2u, 0u, 0u, 1u};
    double weights[8];
    for (uint32_t i = 0u; i < n; i++) {
        fill_wave(mat + (size_t)i * d, d, 0.13 * (double)(i + 1u), 0.4, 0.2 * (double)i);
        CHECK(wubu_mesh_staleness_weight(&cfg, staleness[i], &weights[i]) == 0,
              "staleness weight %u", i);
    }
    CHECK(staleness[0] == 0u && fabs(weights[0] - 1.0) < 1e-15,
          "zero staleness weight is 1");
    double w_over = 0.0;
    CHECK(wubu_mesh_staleness_weight(&cfg, cfg.max_staleness + 1u, &w_over) == 0,
          "over-limit staleness evaluates");
    CHECK(w_over == 0.0, "over-limit staleness weight is zero");
    CHECK(wubu_mesh_staleness_weight(NULL, 0u, &weights[0]) == -1,
          "NULL config rejected");

    double wsum = 0.0;
    for (uint32_t i = 0u; i < n; i++) wsum += weights[i];
    for (uint32_t j = 0u; j < d; j++) {
        double s = 0.0;
        for (uint32_t i = 0u; i < n; i++) s += weights[i] * mat[(size_t)i * d + j];
        want[j] = s / wsum;
    }

    WuBuMeshAllReduceStats rs, ts;
    memset(&rs, 0, sizeof(rs));
    memset(&ts, 0, sizeof(ts));
    CHECK(wubu_mesh_ring_allreduce_tangent(mat, staleness, n, d, &cfg, 3u,
                                           ring_out, &rs) == 0,
          "ring allreduce executes");
    CHECK(wubu_mesh_tree_allreduce_tangent(mat, staleness, n, d, &cfg, 3u,
                                           tree_out, &ts) == 0,
          "tree allreduce executes");
    double rerr = 0.0, terr = 0.0, diff = 0.0;
    for (uint32_t j = 0u; j < d; j++) {
        double e1 = fabs(ring_out[j] - want[j]);
        double e2 = fabs(tree_out[j] - want[j]);
        double e3 = fabs(ring_out[j] - tree_out[j]);
        if (e1 > rerr) rerr = e1;
        if (e2 > terr) terr = e2;
        if (e3 > diff) diff = e3;
    }
    CHECK(rerr < 1e-12, "ring allreduce matches weighted mean (err=%.3e)", rerr);
    CHECK(terr < 1e-12, "tree allreduce matches weighted mean (err=%.3e)", terr);
    CHECK(diff < 1e-12, "ring and tree agree (diff=%.3e)", diff);
    CHECK(rs.rounds == 1u && ts.rounds == 1u, "allreduce rounds telemetry");
    CHECK(rs.chunks == n && ts.chunks == n, "allreduce chunk telemetry");
    CHECK(rs.bytes_sent == 2u * (uint64_t)(n - 1u) * (uint64_t)d * sizeof(double),
          "ring traffic telemetry");
    CHECK(rs.stale_workers == 0u, "no workers excluded at tolerated staleness");
    CHECK(fabs(rs.max_staleness_weight - 1.0) < 1e-15,
          "max staleness weight recorded");
    CHECK(rs.mean_staleness_weight > 0.0 && rs.mean_staleness_weight <= 1.0,
          "mean staleness weight bounded");

    uint64_t all_stale[8];
    for (uint32_t i = 0u; i < n; i++) all_stale[i] = cfg.max_staleness + 1u;
    CHECK(wubu_mesh_ring_allreduce_tangent(mat, all_stale, n, d, &cfg, 0u,
                                           ring_out, NULL) == -1,
          "all-stale ring allreduce rejected");
    CHECK(wubu_mesh_ring_allreduce_tangent(NULL, staleness, n, d, &cfg, 0u,
                                           ring_out, NULL) == -1,
          "NULL matrix rejected");

    /* Rotating async round changes accumulation order, not the mean. */
    double ring_out2[12];
    double rerr2 = 0.0;
    CHECK(wubu_mesh_ring_allreduce_tangent(mat, staleness, n, d, &cfg, 7u,
                                           ring_out2, NULL) == 0,
          "ring allreduce round rotation");
    for (uint32_t j = 0u; j < d; j++) {
        double e = fabs(ring_out2[j] - want[j]);
        if (e > rerr2) rerr2 = e;
    }
    CHECK(rerr2 < 1e-12, "rotated ring allreduce is round-invariant");

    /* Hyperbolic tree aggregation equals direct Einstein midpoint. */
    double ball[4 * 12], hweights[4], direct[12], tree_h[12];
    for (uint32_t i = 0u; i < 4u; i++) {
        double row[12];
        fill_wave(row, d, 0.11 * (double)(i + 1u), 0.2, 0.4 * (double)i);
        for (uint32_t j = 0u; j < d; j++) {
            ball[(size_t)i * d + j] = 0.5 * row[j];
        }
        hweights[i] = 1.0 + 0.5 * (double)i;
    }
    uint32_t merges = 0u;
    CHECK(wubu_mesh_tree_einstein_allreduce(ball, hweights, 4u, d, &cfg,
                                            tree_h, &merges) == 0,
          "hyperbolic tree allreduce");
    CHECK(merges == 3u, "tree hyperbolic merges counted (%u)", merges);
    CHECK(wubu_mesh_einstein_midpoint(ball, hweights, 4u, d, &cfg, direct) == 0,
          "direct Einstein midpoint reference");
    double herr = 0.0;
    for (uint32_t j = 0u; j < d; j++) {
        double e = fabs(tree_h[j] - direct[j]);
        if (e > herr) herr = e;
    }
    CHECK(herr < 1e-10, "tree Einstein aggregation matches direct midpoint (err=%.3e)", herr);
}

/* ---------------- Test 5: Byzantine filtering ---------------- */
static void test_byzantine(void)
{
    printf("[Test 5] trimmed-mean, Krum, prefilter and Byzantine aggregate\n");
    WuBuMeshConfig cfg = make_cfg();
    const uint32_t d = 4u;

    double colmat[5 * 4];
    for (uint32_t i = 0u; i < 5u; i++) {
        for (uint32_t j = 0u; j < 4u; j++) colmat[i * 4u + j] = (double)(i + 1u) + 0.1 * j;
    }
    double med[4];
    CHECK(wubu_mesh_coordinate_median(colmat, 5u, d, med) == 0,
          "coordinate median executes");
    CHECK(fabs(med[0] - 3.0) < 1e-12 && fabs(med[3] - 3.3) < 1e-12,
          "coordinate median odd count");
    CHECK(wubu_mesh_coordinate_median(colmat, 4u, d, med) == 0,
          "coordinate median even count");
    CHECK(fabs(med[0] - 2.5) < 1e-12, "coordinate median averages two middle values");

    /* Trimmed mean removes one low and one high per coordinate. */
    double trim_in[7 * 4];
    for (uint32_t i = 0u; i < 7u; i++) {
        for (uint32_t j = 0u; j < 4u; j++) {
            trim_in[i * 4u + j] = (i == 0u) ? -100.0 + (double)j
                                 : (i == 6u) ? 100.0 + (double)j
                                 : 1.0 + 0.5 * (double)(i - 1u) + 0.1 * (double)j;
        }
    }
    double trimmed[4];
    CHECK(wubu_mesh_trimmed_mean(trim_in, 7u, d, 1u, trimmed) == 0,
          "trimmed mean executes");
    double expect0 = (1.0 + 1.5 + 2.0 + 2.5 + 3.0) / 5.0;
    CHECK(fabs(trimmed[0] - expect0) < 1e-12,
          "trimmed mean removes extremes (%.6f vs %.6f)", trimmed[0], expect0);
    CHECK(wubu_mesh_trimmed_mean(NULL, 7u, d, 1u, trimmed) == -1,
          "trimmed mean NULL rejected");

    /* Norm prefilter isolates a huge outlier. */
    double pref[5 * 4];
    for (uint32_t i = 0u; i < 5u; i++) {
        for (uint32_t j = 0u; j < 4u; j++) pref[i * 4u + j] = 1.0 + 0.01 * (double)i;
    }
    for (uint32_t j = 0u; j < 4u; j++) pref[4u * 4u + j] = 100.0;
    uint8_t pmask[5];
    int kept = wubu_mesh_norm_prefilter(pref, 5u, d, 1.0, pmask);
    CHECK(kept == 4, "norm prefilter keeps honest workers (kept=%d)", kept);
    CHECK(pmask[4] == 0u && pmask[0] == 1u, "norm prefilter rejects outlier");
    CHECK(wubu_mesh_norm_prefilter(pref, 5u, d, 0.0, pmask) == 5,
          "sigma=0 disables norm prefilter");

    /* Krum rejects two far Byzantine workers. */
    double krum_in[9 * 4];
    for (uint32_t i = 0u; i < 7u; i++) {
        for (uint32_t j = 0u; j < 4u; j++) {
            krum_in[i * 4u + j] = 1.0 + 0.02 * sin((double)(i * 4u + j) + 0.3);
        }
    }
    for (uint32_t j = 0u; j < 4u; j++) {
        krum_in[7u * 4u + j] = 100.0 + (double)j;
        krum_in[8u * 4u + j] = -100.0 - (double)j;
    }
    uint8_t kmask[9];
    uint32_t ksel = 0u;
    CHECK(wubu_mesh_krum_select(krum_in, 9u, d, 2u, kmask, &ksel) == 0,
          "Krum select executes");
    CHECK(ksel == 5u, "Krum selects n-2f candidates (%u)", ksel);
    CHECK(kmask[7] == 0u && kmask[8] == 0u, "Krum rejects both Byzantine workers");
    uint32_t honest_selected = 0u;
    for (uint32_t i = 0u; i < 7u; i++) honest_selected += kmask[i];
    CHECK(honest_selected == 5u, "Krum selected only honest workers");
    CHECK(wubu_mesh_krum_select(krum_in, 4u, d, 2u, kmask, &ksel) == -1,
          "Krum rejects insufficient quorum");

    WuBuMeshByzantineStats bstats;
    double bagg[4];
    CHECK(wubu_mesh_byzantine_aggregate(krum_in, 9u, d, &cfg, bagg, &bstats) == 0,
          "Byzantine aggregate executes");
    CHECK(bstats.n_inputs == 9u && bstats.n_outliers >= 2u,
          "Byzantine prefilter reported outliers (%u)", bstats.n_outliers);
    CHECK(bstats.median_fallback == 0u, "quorum present: no median fallback");
    CHECK(fabs(bagg[0] - 1.0) < 0.15,
          "Byzantine aggregate near honest consensus (%.6f)", bagg[0]);
    double bnorm = 0.0;
    for (uint32_t j = 0u; j < d; j++) bnorm += bagg[j] * bagg[j];
    CHECK(bnorm < 10.0, "Byzantine aggregate not dragged by outliers");

    /* Insufficient Krum quorum falls back cleanly to trimmed mean. */
    WuBuMeshConfig tight = cfg;
    tight.n_byzantine = 4u;
    tight.outlier_sigma = 0.0;
    tight.trim_k = 1u;
    double fallback[4];
    WuBuMeshByzantineStats fstats;
    CHECK(wubu_mesh_byzantine_aggregate(krum_in, 5u, d, &tight, fallback, &fstats) == 0,
          "insufficient quorum handled");
    CHECK(fstats.n_used > 0u, "fallback uses workers");
}

/* ---------------- Test 6: elastic workers and stragglers ---------------- */
static void test_elastic(void)
{
    printf("[Test 6] straggler-aware elasticity with mid-step join/leave\n");
    WuBuMeshConfig cfg = make_cfg();
    const uint32_t d = 4u;
    WuBuMeshWorkerTable wt;
    CHECK(wubu_mesh_workers_init(&wt, 8u) == 0, "worker table init");
    CHECK(wubu_mesh_worker_join(&wt, 10, 1u, 1.0) == 0, "join worker 10");
    CHECK(wubu_mesh_worker_join(&wt, 11, 1u, 1.0) == 0, "join worker 11");
    CHECK(wubu_mesh_worker_join(&wt, 12, 1u, 1.0) == 0, "join worker 12");
    CHECK(wt.active == 3u, "three workers active");

    CHECK(wubu_mesh_worker_heartbeat(&wt, 10, 1000u, 0u) == 0, "hb w10");
    CHECK(wubu_mesh_worker_heartbeat(&wt, 11, 1000u, 0u) == 0, "hb w11");
    /* worker 12 never heartbeats and is marked straggler by aggregate */
    CHECK(wubu_mesh_worker_heartbeat(&wt, 99, 1000u, 0u) == -1,
          "heartbeat unknown worker rejected");

    double mat[8 * 4];
    for (uint32_t s = 0u; s < 8u; s++) {
        double val = (wt.slots[s].worker_id == 12) ? 10.0
                   : (wt.slots[s].worker_id == 10 || wt.slots[s].worker_id == 11)
                     ? 1.0 : 0.0;
        for (uint32_t j = 0u; j < d; j++) mat[s * 4u + j] = val;
    }
    double out[4];
    WuBuMeshElasticStats es;
    CHECK(wubu_mesh_elastic_aggregate(&wt, mat, d, &cfg, 2u, 1000u, 500u,
                                      out, &es) == 0,
          "elastic aggregate executes");
    CHECK(es.stragglers == 1u, "one straggler detected (%u)", es.stragglers);
    CHECK(es.used_workers == 3u, "straggler still contributes at reduced weight");
    CHECK(fabs(out[0] - 2.0) < 1e-12,
          "straggler down-weighted to floor (%.6f)", out[0]);
    CHECK(es.effective_workers < (double)es.used_workers,
          "Kish effective workers below arithmetic count");

    /* Heartbeat recovers straggler back to full weight. */
    CHECK(wubu_mesh_worker_heartbeat(&wt, 12, 1200u, 0u) == 0,
          "straggler heartbeat recovery");
    CHECK(wubu_mesh_elastic_aggregate(&wt, mat, d, &cfg, 3u, 1200u, 500u,
                                      out, NULL) == 0,
          "aggregate after recovery");
    CHECK(fabs(out[0] - 4.0) < 1e-12,
          "recovered straggler restores weight (%.6f)", out[0]);

    uint64_t before = wt.total_stragglers;
    uint32_t marked = wubu_mesh_workers_mark_stragglers(&wt, 5000u, 500u);
    CHECK(marked == 3u && wt.total_stragglers >= before + 3u,
          "heartbeat timeout marks workers stragglers");

    /* Mid-step join: new worker excluded for its join round, active next. */
    CHECK(wubu_mesh_worker_join(&wt, 20, 5u, 1.0) == 0, "mid-step join");
    uint32_t join_slot = 8u;
    for (uint32_t s = 0u; s < wt.capacity; s++) {
        if (wt.slots[s].worker_id == 20) join_slot = s;
    }
    CHECK(join_slot < wt.capacity, "join slot located");
    for (uint32_t s = 0u; s < wt.capacity; s++) {
        for (uint32_t j = 0u; j < d; j++) {
            mat[s * 4u + j] = (s == join_slot) ? 50.0 : 1.0;
        }
    }
    WuBuMeshElasticStats es5;
    CHECK(wubu_mesh_elastic_aggregate(&wt, mat, d, &cfg, 5u, 5100u, 500u,
                                      out, &es5) == 0,
          "aggregate during join round");
    CHECK(es5.joining_skipped == 1u, "mid-step joiner skipped this round");
    CHECK(fabs(out[0] - 1.0) < 1e-12, "mid-step joiner excluded from mean");
    CHECK(wubu_mesh_elastic_aggregate(&wt, mat, d, &cfg, 6u, 5100u, 500u,
                                      out, NULL) == 0,
          "aggregate after join round");
    CHECK(out[0] > 1.0, "joiner contributes from next round");

    /* Mid-step leave: leaving worker excluded and slot reclaimed. */
    CHECK(wubu_mesh_worker_leave(&wt, 20) == 0, "mid-step leave");
    for (uint32_t s = 0u; s < wt.capacity; s++) {
        for (uint32_t j = 0u; j < d; j++) mat[s * 4u + j] = 1.0;
    }
    WuBuMeshElasticStats es7;
    CHECK(wubu_mesh_elastic_aggregate(&wt, mat, d, &cfg, 7u, 6100u, 500u,
                                      out, &es7) == 0,
          "aggregate during leave round");
    CHECK(es7.leaving_excluded == 1u, "leaving worker excluded");
    bool slot_cleared = true;
    for (uint32_t s = 0u; s < wt.capacity; s++) {
        if (wt.slots[s].worker_id == 20) slot_cleared = false;
    }
    CHECK(slot_cleared, "leaving worker slot reclaimed");
    wubu_mesh_workers_destroy(&wt);
    CHECK(wt.slots == NULL, "worker table destroy clears");

    WuBuMeshWorkerTable empty;
    CHECK(wubu_mesh_workers_init(&empty, 2u) == 0, "empty worker table init");
    CHECK(wubu_mesh_elastic_aggregate(&empty, mat, d, &cfg, 0u, 0u, 100u,
                                      out, NULL) == -1,
          "elastic aggregate with no workers rejected");
    wubu_mesh_workers_destroy(&empty);
}

/* ---------------- Test 7: sparse compression with error feedback ---------------- */
static void test_compression(void)
{
    printf("[Test 7] top-k quantized compression with error feedback\n");
    WuBuMeshConfig cfg = make_cfg();
    const uint32_t d = 64u;

    double tie[4] = {1.0, -1.0, 1.0, -1.0};
    uint32_t idx[64];
    uint32_t nnz = 0u;
    CHECK(wubu_mesh_topk_select(tie, 4u, 2u, idx, &nnz) == 0, "top-k select");
    CHECK(nnz == 2u && idx[0] == 0u && idx[1] == 1u,
          "top-k deterministic tie-break (%u,%u)", idx[0], idx[1]);
    CHECK(wubu_mesh_topk_select(tie, 4u, 99u, idx, &nnz) == 0 && nnz == 4u,
          "top-k clamps to dim");

    WuBuMeshCompressor comp;
    CHECK(wubu_mesh_compressor_init(&comp, d, 0u, &cfg) == 0,
          "compressor init exact");
    double grad[64];
    memset(grad, 0, sizeof(grad));
    uint32_t send_idx[64];
    double send_val[64];
    double decoded_sum[64];
    memset(decoded_sum, 0, sizeof(decoded_sum));
    WuBuMeshCompressStats cs;
    memset(&cs, 0, sizeof(cs));
    const uint32_t rounds = (uint32_t)d;
    for (uint32_t r = 0u; r < rounds; r++) {
        fill_wave(grad, d, 0.27, 1.0, 0.05);
        uint32_t emitted = 0u;
        CHECK(wubu_mesh_compress_topk(&comp, grad, d, 4u, send_idx, send_val,
                                      &emitted, &cs) == 0, "compress round %u", r);
        double dec[64];
        CHECK(wubu_mesh_decompress_topk(send_idx, send_val, emitted, d, dec) == 0,
              "decompress round %u", r);
        for (uint32_t i = 0u; i < d; i++) decoded_sum[i] += dec[i];
    }
    double total_error = 0.0;
    for (uint32_t i = 0u; i < d; i++) {
        double truth = (double)rounds * grad[i] - comp.residual[i];
        double e = fabs(decoded_sum[i] - truth);
        if (e > total_error) total_error = e;
    }
    CHECK(total_error < 1e-9,
          "error feedback conserves cumulative gradient (err=%.3e)", total_error);
    CHECK(cs.rounds == rounds, "compression stats rounds");
    CHECK(cs.emitted_nnz == (uint64_t)rounds * 4u, "compression stats nnz");
    CHECK(cs.sparsity > 0.9, "sparsity reported (%.4f)", cs.sparsity);
    CHECK(cs.compression_ratio > 1.0, "compression ratio reported (%.2f)", cs.compression_ratio);
    CHECK(cs.bytes_compressed < cs.bytes_raw, "compressed bytes smaller than raw");
    wubu_mesh_compressor_destroy(&comp);
    CHECK(comp.residual == NULL, "compressor destroy clears");

    /* Quantized compression: error feedback bounds cumulative error. */
    WuBuMeshCompressor qcomp;
    CHECK(wubu_mesh_compressor_init(&qcomp, d, 16u, &cfg) == 0,
          "quantized compressor init");
    WuBuMeshCompressStats qcs;
    memset(&qcs, 0, sizeof(qcs));
    double qgrad[64];
    fill_wave(qgrad, d, 0.19, 2.0, 0.7);
    double qdecoded_sum[64];
    memset(qdecoded_sum, 0, sizeof(qdecoded_sum));
    const uint32_t qrounds = 200u;
    for (uint32_t r = 0u; r < qrounds; r++) {
        uint32_t emitted = 0u;
        CHECK(wubu_mesh_compress_topk(&qcomp, qgrad, d, d, send_idx, send_val,
                                      &emitted, &qcs) == 0, "q compress round %u", r);
        double dec[64];
        CHECK(wubu_mesh_decompress_topk(send_idx, send_val, emitted, d, dec) == 0,
              "q decompress round %u", r);
        for (uint32_t i = 0u; i < d; i++) qdecoded_sum[i] += dec[i];
    }
    double max_qerr = 0.0;
    for (uint32_t i = 0u; i < d; i++) {
        double e = fabs(qdecoded_sum[i] - (double)qrounds * qgrad[i]);
        if (e > max_qerr) max_qerr = e;
    }
    CHECK(max_qerr < 0.5,
          "quantized cumulative error stays bounded (max_err=%.4f)", max_qerr);
    CHECK(qcomp.residual_energy < 1.0,
          "quantized residual energy bounded (%.3e)", qcomp.residual_energy);
    CHECK(qcs.rounds == qrounds, "quantized stats rounds");
    wubu_mesh_compressor_destroy(&qcomp);

    /* Decompression scatter. */
    uint32_t didx[2] = {1u, 3u};
    double dval[2] = {0.5, -0.25};
    double dec[5];
    CHECK(wubu_mesh_decompress_topk(didx, dval, 2u, 5u, dec) == 0,
          "decompress scatter");
    CHECK(dec[0] == 0.0 && dec[1] == 0.5 && dec[2] == 0.0 &&
          dec[3] == -0.25 && dec[4] == 0.0, "decompress places sparse values");
}

/* ---------------- Test 7b: DiLoCo periodic-sync convergence ---------------- */
static double diloco_loss_drop(uint32_t n_workers, uint32_t dim,
                               uint32_t local_steps, uint32_t rounds,
                               bool tree_sync)
{
    WuBuMeshConfig cfg = make_cfg();
    cfg.world_size = n_workers;
    cfg.dim = dim;
    const double local_lr = 0.6;
    const double outer_lr = 0.8;
    const double beta = 0.5;

    double *star = (double *)calloc(dim, sizeof(double));
    double *w = (double *)calloc(dim, sizeof(double));
    double *targets = (double *)calloc((size_t)n_workers * dim, sizeof(double));
    double *work = (double *)calloc((size_t)n_workers * dim, sizeof(double));
    double *mat = (double *)calloc((size_t)n_workers * dim, sizeof(double));
    double *g = (double *)calloc(dim, sizeof(double));
    double *vel = (double *)calloc(dim, sizeof(double));
    double *tmp = (double *)calloc(dim, sizeof(double));
    double *tmp2 = (double *)calloc(dim, sizeof(double));
    if (!star || !w || !targets || !work || !mat || !g || !vel || !tmp || !tmp2) {
        free(star); free(w); free(targets); free(work); free(mat);
        free(g); free(vel); free(tmp); free(tmp2);
        return 0.0;
    }

    fill_wave(star, dim, 0.37, 0.25, 0.3);
    for (uint32_t j = 0u; j < dim; j++) w[j] = star[j] * 2.2;
    (void)wubu_mesh_ball_clip(w, dim, &cfg);
    for (uint32_t i = 0u; i < n_workers; i++) {
        for (uint32_t j = 0u; j < dim; j++) {
            double noise = ((i % 2u) == 0u ? 1.0 : -1.0) * 0.01 *
                           sin((double)(i + 1u) * 0.7 + (double)(j + 1u) * 0.3);
            targets[(size_t)i * dim + j] = star[j] + noise;
        }
        (void)wubu_mesh_ball_clip(targets + (size_t)i * dim, dim, &cfg);
    }

    double init_loss = 0.0;
    for (uint32_t i = 0u; i < n_workers; i++) {
        if (wubu_mesh_log_map(w, targets + (size_t)i * dim, dim, &cfg, tmp) != 0) {
            init_loss = 1.0;
            break;
        }
        for (uint32_t j = 0u; j < dim; j++) {
            init_loss += tmp[j] * tmp[j] / (double)n_workers;
        }
    }

    for (uint32_t r = 0u; r < rounds && init_loss > 0.0; r++) {
        for (uint32_t i = 0u; i < n_workers; i++) {
            double *wi = work + (size_t)i * dim;
            const double *ti = targets + (size_t)i * dim;
            memcpy(wi, w, (size_t)dim * sizeof(double));
            for (uint32_t k = 0u; k < local_steps; k++) {
                if (wubu_mesh_log_map(wi, ti, dim, &cfg, tmp) != 0 ||
                    wubu_mesh_exp_map(wi, tmp, dim, &cfg, tmp2) != 0) {
                    break;
                }
                memcpy(wi, tmp2, (size_t)dim * sizeof(double));
            }
            if (wubu_mesh_log_map(w, wi, dim, &cfg, mat + (size_t)i * dim) != 0) {
                init_loss = 0.0;
                break;
            }
            for (uint32_t j = 0u; j < dim; j++) {
                mat[(size_t)i * dim + j] /= (double)local_steps * local_lr;
            }
        }
        if (init_loss <= 0.0) break;
        int rc = tree_sync
            ? wubu_mesh_tree_allreduce_tangent(mat, NULL, n_workers, dim, &cfg, r, g, NULL)
            : wubu_mesh_ring_allreduce_tangent(mat, NULL, n_workers, dim, &cfg, r, g, NULL);
        if (rc != 0) { init_loss = 0.0; break; }
        for (uint32_t j = 0u; j < dim; j++) {
            vel[j] = beta * vel[j] + g[j];
            tmp[j] = outer_lr * (g[j] + beta * vel[j]);
        }
        if (wubu_mesh_exp_map(w, tmp, dim, &cfg, tmp2) != 0) {
            init_loss = 0.0;
            break;
        }
        memcpy(w, tmp2, (size_t)dim * sizeof(double));
        (void)wubu_mesh_ball_clip(w, dim, &cfg);
    }

    double final_loss = 0.0;
    if (init_loss > 0.0) {
        for (uint32_t i = 0u; i < n_workers; i++) {
            if (wubu_mesh_log_map(w, targets + (size_t)i * dim, dim, &cfg, tmp) != 0) {
                final_loss = init_loss;
                break;
            }
            for (uint32_t j = 0u; j < dim; j++) {
                final_loss += tmp[j] * tmp[j] / (double)n_workers;
            }
        }
    }
    double drop = (init_loss > 0.0) ? (1.0 - final_loss / init_loss) : 0.0;
    printf("  DiLoCo %s sync loss drop=%.4f (%.6g -> %.6g)\n",
           tree_sync ? "tree" : "ring", drop, init_loss, final_loss);

    free(star); free(w); free(targets); free(work); free(mat);
    free(g); free(vel); free(tmp); free(tmp2);
    return drop;
}

static void test_diloco_sync_convergence(void)
{
    printf("[Test 7b] DiLoCo periodic sync convergence >= 80%% loss drop\n");
    double ring_drop = diloco_loss_drop(8u, 16u, 4u, 80u, false);
    double tree_drop = diloco_loss_drop(8u, 16u, 4u, 80u, true);
    CHECK(ring_drop >= 0.80, "DiLoCo ring sync loss drop %.4f >= 0.80", ring_drop);
    CHECK(tree_drop >= 0.80, "DiLoCo tree sync loss drop %.4f >= 0.80", tree_drop);
}

/* ---------------- Test 8: speculative draft-verify tree ---------------- */
static void test_speculative(void)
{
    printf("[Test 8] speculative draft-verify tree with exact rejection sampling\n");
    WuBuMeshRng rng;
    wubu_mesh_rng_seed(&rng, 12345u);
    double probs[3] = {0.0, 1.0, 0.0};
    uint32_t pick = 0u;
    CHECK(wubu_mesh_spec_sample_distribution(probs, 3u, &rng, &pick) == 0,
          "distribution sample");
    CHECK(pick == 1u, "distribution sample deterministic support");
    CHECK(wubu_mesh_spec_accept_prob(0.5, 0.5) == 1.0, "accept prob equal");
    CHECK(fabs(wubu_mesh_spec_accept_prob(0.25, 0.5) - 0.5) < 1e-15,
          "accept prob ratio");
    CHECK(wubu_mesh_spec_accept_prob(0.5, 0.25) == 1.0, "accept prob clamped to 1");
    CHECK(wubu_mesh_spec_accept_prob(0.0, 0.5) == 0.0, "accept prob zero target");

    /* Statistics of the verifier must match the exact target distribution. */
    WuBuMeshSpecTree tree;
    CHECK(wubu_mesh_spec_tree_init(&tree, 8u, 3u, 1u) == 0, "spec tree init");
    int root = wubu_mesh_spec_tree_add_node(&tree, UINT32_MAX, 0u, 0.0, 0.0);
    CHECK(root == 0, "spec root added");
    CHECK(wubu_mesh_spec_tree_add_node(&tree, 0u, 0u, 1.0 / 3.0, 0.5) == 1,
          "child 0 added");
    CHECK(wubu_mesh_spec_tree_add_node(&tree, 0u, 1u, 1.0 / 3.0, 0.3) == 2,
          "child 1 added");
    CHECK(wubu_mesh_spec_tree_add_node(&tree, 0u, 2u, 1.0 / 3.0, 0.2) == 3,
          "child 2 added");
    CHECK(wubu_mesh_spec_tree_add_node(&tree, 99u, 4u, 0.1, 0.1) == -1,
          "invalid parent rejected");

    WuBuMeshSpecStats sstats;
    memset(&sstats, 0, sizeof(sstats));
    uint32_t freq[3] = {0u, 0u, 0u};
    const uint32_t n_rounds = 30000u;
    uint32_t toks[8];
    uint32_t len = 0u;
    bool all_len_one = true;
    for (uint32_t r = 0u; r < n_rounds; r++) {
        if (wubu_mesh_spec_verify_tree(&tree, 0u, &rng, 1e-12, NULL, 0u,
                                       toks, 8u, &len, &sstats) != 0) {
            all_len_one = false;
            break;
        }
        if (len != 1u || toks[0] > 2u) {
            all_len_one = false;
            break;
        }
        freq[toks[0]]++;
    }
    CHECK(all_len_one, "one-token tree emits exactly one token per round");
    double f0 = (double)freq[0] / (double)n_rounds;
    double f1 = (double)freq[1] / (double)n_rounds;
    double f2 = (double)freq[2] / (double)n_rounds;
    CHECK(fabs(f0 - 0.5) < 0.02, "lossless distribution token 0 (%.4f)", f0);
    CHECK(fabs(f1 - 0.3) < 0.02, "lossless distribution token 1 (%.4f)", f1);
    CHECK(fabs(f2 - 0.2) < 0.02, "lossless distribution token 2 (%.4f)", f2);
    CHECK(sstats.acceptance_rate > 0.7 && sstats.acceptance_rate < 0.9,
          "coupled acceptance rate in expected band (%.4f)", sstats.acceptance_rate);
    CHECK(fabs(sstats.expected_tokens_per_round - 1.0) < 1e-9,
          "expected tokens per round is 1 for leaf-only tree");
    wubu_mesh_spec_tree_destroy(&tree);

    /* Multi-token tree: equal draft/target distributions accept all tokens. */
    WuBuMeshSpecTree mt;
    CHECK(wubu_mesh_spec_tree_init(&mt, 64u, 2u, 4u) == 0, "multi-token tree init");
    CHECK(wubu_mesh_spec_tree_add_node(&mt, UINT32_MAX, 0u, 0.0, 0.0) == 0,
          "multi-token root");
    {
        uint32_t frontier[64];
        uint32_t frontier_n = 1u;
        frontier[0] = 0u;
        for (uint32_t depth = 0u; depth < 4u; depth++) {
            uint32_t next_frontier[64];
            uint32_t next_n = 0u;
            for (uint32_t f = 0u; f < frontier_n; f++) {
                int c0 = wubu_mesh_spec_tree_add_node(&mt, frontier[f], 0u, 0.6, 0.6);
                int c1 = wubu_mesh_spec_tree_add_node(&mt, frontier[f], 1u, 0.4, 0.4);
                CHECK(c0 >= 0 && c1 >= 0, "multi-token node added");
                next_frontier[next_n++] = (uint32_t)c0;
                next_frontier[next_n++] = (uint32_t)c1;
            }
            memcpy(frontier, next_frontier, (size_t)next_n * sizeof(uint32_t));
            frontier_n = next_n;
        }
    }
    double bonus[2] = {0.5, 0.5};
    WuBuMeshSpecStats mstats;
    memset(&mstats, 0, sizeof(mstats));
    uint32_t mt_tokens[8];
    bool multi_ok = true;
    for (uint32_t r = 0u; r < 4000u; r++) {
        if (wubu_mesh_spec_verify_tree(&mt, 0u, &rng, 1e-12, bonus, 2u,
                                       mt_tokens, 8u, &len, &mstats) != 0) {
            multi_ok = false;
            break;
        }
        if (len != 5u) multi_ok = false;
    }
    CHECK(multi_ok, "matched draft accepts depth tokens plus bonus");
    CHECK(mstats.acceptance_rate > 0.999, "matched draft acceptance rate %.6f",
          mstats.acceptance_rate);
    CHECK(mstats.expected_tokens_per_round > 4.99,
          "matched draft tokens per round %.4f", mstats.expected_tokens_per_round);
    CHECK(mstats.bonus_tokens == 4000u, "bonus tokens counted (%llu)",
          (unsigned long long)mstats.bonus_tokens);
    wubu_mesh_spec_tree_destroy(&mt);

    /* Mismatched draft: partial acceptance, still lossless in support. */
    WuBuMeshSpecTree pt;
    CHECK(wubu_mesh_spec_tree_init(&pt, 16u, 3u, 2u) == 0, "partial tree init");
    CHECK(wubu_mesh_spec_tree_add_node(&pt, UINT32_MAX, 0u, 0.0, 0.0) == 0,
          "partial root");
    for (uint32_t d = 0u; d < 2u; d++) {
        uint32_t start = (d == 0u) ? 0u : 1u;
        uint32_t count = (d == 0u) ? 1u : 3u;
        for (uint32_t p = 0u; p < count; p++) {
            for (uint32_t c = 0u; c < 3u; c++) {
                double tp = (c == 0u) ? 0.6 : (c == 1u) ? 0.3 : 0.1;
                int node = wubu_mesh_spec_tree_add_node(
                    &pt, start + p, c, 1.0 / 3.0, tp);
                CHECK(node >= 0, "partial node added");
            }
        }
    }
    WuBuMeshSpecStats pstats;
    memset(&pstats, 0, sizeof(pstats));
    for (uint32_t r = 0u; r < 3000u; r++) {
        CHECK(wubu_mesh_spec_verify_tree(&pt, 0u, &rng, 1e-12, NULL, 0u,
                                         mt_tokens, 8u, &len, &pstats) == 0,
              "partial verification executes");
    }
    CHECK(pstats.acceptance_rate > 0.2 && pstats.acceptance_rate < 0.9,
          "mismatched draft partial acceptance %.4f", pstats.acceptance_rate);
    CHECK(pstats.expected_tokens_per_round > 1.0,
          "mismatched draft multi-token yield %.4f", pstats.expected_tokens_per_round);
    wubu_mesh_spec_tree_destroy(&pt);

    CHECK(wubu_mesh_spec_verify_tree(NULL, 0u, &rng, 1e-12, NULL, 0u,
                                     toks, 8u, &len, &sstats) == -1,
          "NULL tree rejected");
}

/* ---------------- Test 8b: exact lossless decode under mismatch ---------------- */
static void test_spec_decode_lossless_mismatch(void)
{
    printf("[Test 8b] lossless speculative distribution under mismatched draft/target\n");
    WuBuMeshSpecTree tree;
    CHECK(wubu_mesh_spec_tree_init(&tree, 16u, 3u, 2u) == 0, "mismatch tree init");
    CHECK(wubu_mesh_spec_tree_add_node(&tree, UINT32_MAX, 0u, 0.0, 0.0) == 0,
          "mismatch root");

    const double p1[3] = {0.5, 0.3, 0.2};
    const double q1[3] = {0.2, 0.5, 0.3};
    const double p2[3] = {0.0, 0.7, 0.3};
    const double q2[3] = {0.5, 0.5, 0.0};
    uint32_t child1[3];
    for (uint32_t t = 0u; t < 3u; t++) {
        int c = wubu_mesh_spec_tree_add_node(&tree, 0u, t, q1[t], p1[t]);
        CHECK(c >= 0, "mismatch level1 node %u", t);
        child1[t] = (c >= 0) ? (uint32_t)c : 0u;
    }
    for (uint32_t t1 = 0u; t1 < 3u; t1++) {
        for (uint32_t t2 = 0u; t2 < 3u; t2++) {
            int c = wubu_mesh_spec_tree_add_node(&tree, child1[t1], t2, q2[t2], p2[t2]);
            CHECK(c >= 0, "mismatch level2 node %u/%u", t1, t2);
        }
    }

    enum { MAX_ROUNDS = 300000 };
    WuBuMeshRng rng;
    wubu_mesh_rng_seed(&rng, 987654321u);
    WuBuMeshSpecStats stats;
    memset(&stats, 0, sizeof(stats));
    uint32_t len_counts[3] = {0u, 0u, 0u};
    uint32_t len1_freq[3] = {0u, 0u, 0u};
    uint32_t first_freq[3] = {0u, 0u, 0u};
    uint32_t len2_freq[3][3];
    memset(len2_freq, 0, sizeof(len2_freq));

    bool valid = true;
    uint32_t toks[4];
    uint32_t len = 0u;
    for (uint32_t r = 0u; r < MAX_ROUNDS; r++) {
        if (wubu_mesh_spec_verify_tree(&tree, 0u, &rng, 1e-12, NULL, 0u,
                                       toks, 4u, &len, &stats) != 0) {
            valid = false;
            break;
        }
        if (len < 1u || len > 2u || toks[0] >= 3u) { valid = false; break; }
        first_freq[toks[0]]++;
        if (len == 1u) {
            len_counts[1]++;
            len1_freq[toks[0]]++;
        } else {
            len_counts[2]++;
            if (toks[1] >= 3u) { valid = false; break; }
            len2_freq[toks[0]][toks[1]]++;
        }
    }
    CHECK(valid, "mismatch verifier emitted valid 1-2 token sequences");

    double N = (double)MAX_ROUNDS;
    double s1 = 0.0;
    double r1[3] = {0.0, 0.0, 0.0};
    double a1[3] = {0.0, 0.0, 0.0};
    for (uint32_t t = 0u; t < 3u; t++) {
        double mn = (p1[t] < q1[t]) ? p1[t] : q1[t];
        a1[t] = mn;
        s1 += mn;
        r1[t] = (p1[t] > q1[t]) ? (p1[t] - q1[t]) : 0.0;
    }
    double expected_len1[3] = {r1[0], r1[1], r1[2]};
    double expected_len2[3][3];
    for (uint32_t t1 = 0u; t1 < 3u; t1++) {
        for (uint32_t t2 = 0u; t2 < 3u; t2++) {
            expected_len2[t1][t2] = a1[t1] * p2[t2];
        }
    }

    double tvd_joint = 0.0;
    double max_cell_err = 0.0;
    for (uint32_t t = 0u; t < 3u; t++) {
        double emp = (double)len1_freq[t] / N;
        double ex = expected_len1[t];
        double err = fabs(emp - ex);
        if (err > max_cell_err) max_cell_err = err;
        tvd_joint += 0.5 * err;
    }
    for (uint32_t t1 = 0u; t1 < 3u; t1++) {
        for (uint32_t t2 = 0u; t2 < 3u; t2++) {
            double emp = (double)len2_freq[t1][t2] / N;
            double ex = expected_len2[t1][t2];
            double err = fabs(emp - ex);
            if (err > max_cell_err) max_cell_err = err;
            tvd_joint += 0.5 * err;
        }
    }
    double emp_len2 = (double)len_counts[2] / N;
    CHECK(fabs(emp_len2 - s1) < 0.01,
          "mismatch accept mass %.5f vs exact %.5f", emp_len2, s1);
    CHECK(fabs((double)stats.expected_tokens_per_round - (1.0 + s1)) < 0.01,
          "mismatch expected tokens/round %.5f vs %.5f",
          stats.expected_tokens_per_round, 1.0 + s1);
    printf("  mismatch joint TVD=%.5f max_cell_err=%.5f (N=%d)\n",
           tvd_joint, max_cell_err, MAX_ROUNDS);
    CHECK(tvd_joint < 0.01, "mismatch joint TVD %.5f < 0.01", tvd_joint);
    CHECK(max_cell_err < 0.006, "mismatch max cell error %.5f < 0.006", max_cell_err);
    CHECK(len2_freq[0][0] == 0u && len2_freq[1][0] == 0u && len2_freq[2][0] == 0u,
          "mismatch support preservation: zero-target token never emitted");
    CHECK(first_freq[0] > 0u && first_freq[1] > 0u && first_freq[2] > 0u,
          "mismatch target support reached");
    wubu_mesh_spec_tree_destroy(&tree);
}

/* ---------------- Test 9: lock-free queues and work stealing ---------------- */
typedef struct {
    WuBuMeshMpscQueue *queue;
    uint32_t producer_id;
    uint32_t items;
} ProducerArgs;

static void *mpsc_producer(void *arg)
{
    ProducerArgs *a = (ProducerArgs *)arg;
    for (uint32_t i = 0u; i < a->items; i++) {
        WuBuMeshBatch b;
        memset(&b, 0, sizeof(b));
        b.seq = i;
        b.worker = a->producer_id;
        b.n_tokens = 1u;
        b.tokens[0] = i;
        while (!wubu_mesh_mpsc_push(a->queue, &b)) sched_yield();
    }
    return NULL;
}

#define MPSC_PRODUCERS 4u
#define MPSC_ITEMS 4000u

typedef struct {
    WuBuMeshMpscQueue *queue;
    uint8_t *seen;
    _Atomic uint32_t *produced;
    uint32_t total;
    uint32_t bad_order;
} ConsumerArgs;

static void *mpsc_consumer(void *arg)
{
    ConsumerArgs *a = (ConsumerArgs *)arg;
    uint32_t consumed = 0u;
    uint32_t next_seq[MPSC_PRODUCERS] = {0u, 0u, 0u, 0u};
    uint32_t bad = 0u;
    while (consumed < a->total) {
        WuBuMeshBatch b;
        if (wubu_mesh_mpsc_pop(a->queue, &b)) {
            if (b.worker < MPSC_PRODUCERS && b.seq < MPSC_ITEMS) {
                if (b.seq != (uint64_t)next_seq[b.worker]) bad++;
                next_seq[b.worker]++;
                a->seen[b.worker * MPSC_ITEMS + b.seq]++;
            } else {
                bad++;
            }
            consumed++;
        } else {
            sched_yield();
        }
    }
    a->bad_order = bad;
    return NULL;
}

#define WS_WORKERS 4u
#define WS_ITEMS 64u

typedef struct {
    WuBuMeshWorkStealingPool *pool;
    uint32_t worker;
    WuBuMeshBatch *batches;
    _Atomic uint32_t *seen;
    _Atomic uint32_t *remaining;
} WsArgs;

static void *ws_worker(void *arg)
{
    WsArgs *a = (WsArgs *)arg;
    for (;;) {
        WuBuMeshBatch *b = wubu_mesh_ws_pool_pop(a->pool, a->worker);
        if (!b) b = wubu_mesh_ws_pool_steal(a->pool, a->worker);
        if (!b) {
            if (atomic_load_explicit(a->remaining, memory_order_acquire) == 0u)
                break;
            sched_yield();
            continue;
        }
        uint64_t id = b->seq;
        if (id < (uint64_t)(WS_WORKERS * WS_ITEMS)) {
            atomic_fetch_add_explicit(&a->seen[id], 1u, memory_order_relaxed);
        }
        uint32_t prev = atomic_fetch_sub_explicit(a->remaining, 1u,
                                                  memory_order_acq_rel);
        if (prev == 0u) break;
    }
    return NULL;
}

typedef struct {
    WuBuMeshSpscRing *ring;
    uint32_t items;
} SpscProducerArgs;

typedef struct {
    WuBuMeshSpscRing *ring;
    uint32_t items;
    uint32_t bad;
} SpscConsumerArgs;

static void *spsc_producer(void *arg)
{
    SpscProducerArgs *a = (SpscProducerArgs *)arg;
    for (uint32_t i = 0u; i < a->items; i++) {
        WuBuMeshBatch b;
        memset(&b, 0, sizeof(b));
        b.seq = i;
        b.worker = 7u;
        b.n_tokens = 1u;
        b.tokens[0] = i;
        while (!wubu_mesh_spsc_push(a->ring, &b)) sched_yield();
    }
    return NULL;
}

static void *spsc_consumer(void *arg)
{
    SpscConsumerArgs *a = (SpscConsumerArgs *)arg;
    uint32_t got = 0u;
    uint32_t bad = 0u;
    while (got < a->items) {
        WuBuMeshBatch b;
        if (wubu_mesh_spsc_pop(a->ring, &b)) {
            if (b.seq != (uint64_t)got || b.worker != 7u || b.tokens[0] != got) {
                bad++;
            }
            got++;
        } else {
            sched_yield();
        }
    }
    a->bad = bad;
    return NULL;
}

#define SPSC_STRESS_ITEMS 200000u

static void test_queues(void)
{
    printf("[Test 9] lock-free SPSC/MPSC rings and work-stealing deque pool\n");
    WuBuMeshSpscRing spsc;
    CHECK(wubu_mesh_spsc_init(&spsc, 8u) == 0, "SPSC init");
    WuBuMeshBatch b;
    memset(&b, 0, sizeof(b));
    for (uint32_t i = 0u; i < 8u; i++) {
        b.seq = i;
        b.worker = 1u;
        CHECK(wubu_mesh_spsc_push(&spsc, &b), "SPSC push %u", i);
    }
    b.seq = 99u;
    CHECK(!wubu_mesh_spsc_push(&spsc, &b), "SPSC full rejects push");
    CHECK(wubu_mesh_spsc_count(&spsc) == 8u, "SPSC count");
    WuBuMeshBatch out;
    for (uint32_t i = 0u; i < 8u; i++) {
        CHECK(wubu_mesh_spsc_pop(&spsc, &out) && out.seq == i,
              "SPSC FIFO order %u", i);
    }
    CHECK(!wubu_mesh_spsc_pop(&spsc, &out), "SPSC empty rejects pop");
    CHECK(wubu_mesh_spsc_count(&spsc) == 0u, "SPSC empty count");
    wubu_mesh_spsc_destroy(&spsc);

    /* Multi-threaded zero-loss SPSC FIFO stress. */
    WuBuMeshSpscRing spsc_mt;
    CHECK(wubu_mesh_spsc_init(&spsc_mt, 1024u) == 0, "SPSC stress init");
    SpscProducerArgs spa;
    spa.ring = &spsc_mt;
    spa.items = SPSC_STRESS_ITEMS;
    SpscConsumerArgs sca;
    sca.ring = &spsc_mt;
    sca.items = SPSC_STRESS_ITEMS;
    sca.bad = 0u;
    pthread_t spsc_prod, spsc_cons;
    pthread_create(&spsc_prod, NULL, spsc_producer, &spa);
    pthread_create(&spsc_cons, NULL, spsc_consumer, &sca);
    pthread_join(spsc_prod, NULL);
    pthread_join(spsc_cons, NULL);
    CHECK(sca.bad == 0u, "SPSC stress zero loss/order violations (%u)", sca.bad);
    CHECK(wubu_mesh_spsc_count(&spsc_mt) == 0u, "SPSC stress drained");
    wubu_mesh_spsc_destroy(&spsc_mt);

    WuBuMeshMpscQueue mpsc;
    CHECK(wubu_mesh_mpsc_init(&mpsc, 16u) == 0, "MPSC init");
    for (uint32_t i = 0u; i < 4u; i++) {
        b.seq = i;
        b.worker = i;
        CHECK(wubu_mesh_mpsc_push(&mpsc, &b), "MPSC push %u", i);
    }
    CHECK(wubu_mesh_mpsc_count(&mpsc) == 4u, "MPSC count");
    for (uint32_t i = 0u; i < 4u; i++) {
        CHECK(wubu_mesh_mpsc_pop(&mpsc, &out) && out.seq == i,
              "MPSC FIFO order %u", i);
    }
    wubu_mesh_mpsc_destroy(&mpsc);

    /* Multi-threaded MPSC stress test. */
    WuBuMeshMpscQueue mtq;
    CHECK(wubu_mesh_mpsc_init(&mtq, 256u) == 0, "MPSC threaded init");
    uint8_t *seen = (uint8_t *)calloc((size_t)(MPSC_PRODUCERS * MPSC_ITEMS), 1u);
    _Atomic uint32_t produced;
    atomic_init(&produced, 0u);
    pthread_t prod_threads[MPSC_PRODUCERS];
    ProducerArgs pargs[MPSC_PRODUCERS];
    for (uint32_t i = 0u; i < MPSC_PRODUCERS; i++) {
        pargs[i].queue = &mtq;
        pargs[i].producer_id = i;
        pargs[i].items = MPSC_ITEMS;
        pthread_create(&prod_threads[i], NULL, mpsc_producer, &pargs[i]);
    }
    ConsumerArgs cargs;
    cargs.queue = &mtq;
    cargs.seen = seen;
    cargs.produced = &produced;
    cargs.total = MPSC_PRODUCERS * MPSC_ITEMS;
    cargs.bad_order = 0u;
    pthread_t consumer;
    pthread_create(&consumer, NULL, mpsc_consumer, &cargs);
    for (uint32_t i = 0u; i < MPSC_PRODUCERS; i++) pthread_join(prod_threads[i], NULL);
    pthread_join(consumer, NULL);
    bool all_seen = true;
    for (uint32_t i = 0u; i < MPSC_PRODUCERS * MPSC_ITEMS; i++) {
        if (seen[i] != 1u) { all_seen = false; break; }
    }
    CHECK(all_seen, "MPSC multi-thread delivers every item exactly once");
    CHECK(cargs.bad_order == 0u,
          "MPSC per-producer FIFO order preserved (%u violations)", cargs.bad_order);
    CHECK(wubu_mesh_mpsc_count(&mtq) == 0u, "MPSC stress drained");
    free(seen);
    wubu_mesh_mpsc_destroy(&mtq);

    /* Single-thread work-stealing semantics. */
    WuBuMeshBatch batches[8];
    memset(batches, 0, sizeof(batches));
    for (uint32_t i = 0u; i < 8u; i++) batches[i].seq = i;
    WuBuMeshWorkStealingDeque wsd;
    CHECK(wubu_mesh_ws_init(&wsd, 8u) == 0, "work-stealing deque init");
    for (uint32_t i = 0u; i < 4u; i++) {
        CHECK(wubu_mesh_ws_push(&wsd, &batches[i]), "ws push %u", i);
    }
    CHECK(wubu_mesh_ws_pending(&wsd) == 4u, "ws pending count");
    WuBuMeshBatch *got = wubu_mesh_ws_pop(&wsd);
    CHECK(got == &batches[3], "ws owner pops from bottom");
    got = wubu_mesh_ws_steal(&wsd);
    CHECK(got == &batches[0], "ws thief steals from top");
    wubu_mesh_ws_destroy(&wsd);

    WuBuMeshWorkStealingPool pool;
    CHECK(wubu_mesh_ws_pool_init(&pool, 3u, 8u) == 0, "ws pool init");
    CHECK(wubu_mesh_ws_pool_push(&pool, 0u, &batches[0]) == 0, "ws pool push 0");
    CHECK(wubu_mesh_ws_pool_push(&pool, 1u, &batches[1]) == 0, "ws pool push 1");
    CHECK(wubu_mesh_ws_pool_pop(&pool, 2u) == NULL, "ws pool empty own deque");
    got = wubu_mesh_ws_pool_steal(&pool, 2u);
    CHECK(got == &batches[0] || got == &batches[1], "ws pool steals from victim");
    CHECK(wubu_mesh_ws_pool_pending(&pool) == 1u, "ws pool pending after steal");
    wubu_mesh_ws_pool_destroy(&pool);

    /* Multi-threaded work stealing. */
    WuBuMeshWorkStealingPool mtpool;
    CHECK(wubu_mesh_ws_pool_init(&mtpool, WS_WORKERS, WS_ITEMS * 2u) == 0,
          "ws threaded pool init");
    WuBuMeshBatch *ws_batches = (WuBuMeshBatch *)calloc(
        (size_t)(WS_WORKERS * WS_ITEMS), sizeof(WuBuMeshBatch));
    _Atomic uint32_t *ws_count = (_Atomic uint32_t *)calloc(
        (size_t)(WS_WORKERS * WS_ITEMS), sizeof(_Atomic uint32_t));
    for (uint32_t i = 0u; i < WS_WORKERS * WS_ITEMS; i++) {
        atomic_init(&ws_count[i], 0u);
        ws_batches[i].seq = i;
    }
    _Atomic uint32_t remaining;
    atomic_init(&remaining, WS_WORKERS * WS_ITEMS);
    for (uint32_t w = 0u; w < WS_WORKERS; w++) {
        for (uint32_t i = 0u; i < WS_ITEMS; i++) {
            uint32_t id = w * WS_ITEMS + i;
            CHECK(wubu_mesh_ws_pool_push(&mtpool, w, &ws_batches[id]) == 0,
                  "ws threaded push %u", id);
        }
    }
    pthread_t ws_threads[WS_WORKERS];
    WsArgs wargs[WS_WORKERS];
    for (uint32_t w = 0u; w < WS_WORKERS; w++) {
        wargs[w].pool = &mtpool;
        wargs[w].worker = w;
        wargs[w].batches = ws_batches;
        wargs[w].seen = ws_count;
        wargs[w].remaining = &remaining;
        pthread_create(&ws_threads[w], NULL, ws_worker, &wargs[w]);
    }
    for (uint32_t w = 0u; w < WS_WORKERS; w++) pthread_join(ws_threads[w], NULL);
    bool ws_ok = true;
    for (uint32_t i = 0u; i < WS_WORKERS * WS_ITEMS; i++) {
        if (atomic_load(&ws_count[i]) != 1u) { ws_ok = false; break; }
    }
    CHECK(ws_ok, "work-stealing pool pops every batch exactly once");
    CHECK(wubu_mesh_ws_pool_pending(&mtpool) == 0u, "ws pool drained");
    free(ws_batches);
    free((void *)ws_count);
    wubu_mesh_ws_pool_destroy(&mtpool);
}

/* ---------------- Test 10: measured benchmarks ---------------- */
static void test_benchmarks(void)
{
    printf("[Test 10] measured throughput / acceptance / compression benchmarks\n");

    const uint32_t n = 32u, d = 1024u, rounds = 100u;
    WuBuMeshConfig cfg = make_cfg();
    cfg.world_size = n;
    cfg.dim = d;
    double *mat = (double *)malloc((size_t)n * d * sizeof(double));
    double *out = (double *)malloc((size_t)d * sizeof(double));
    uint64_t *stale = (uint64_t *)calloc((size_t)n, sizeof(uint64_t));
    for (uint32_t i = 0u; i < n; i++) {
        fill_wave(mat + (size_t)i * d, d, 0.01 * (double)(i + 1u), 0.3, 0.2 * (double)i);
    }
    WuBuMeshAllReduceStats rs;
    memset(&rs, 0, sizeof(rs));
    double t0 = now_ms();
    for (uint32_t r = 0u; r < rounds; r++) {
        wubu_mesh_ring_allreduce_tangent(mat, stale, n, d, &cfg, r, out, &rs);
    }
    double t_ring = now_ms() - t0;
    double t1 = now_ms();
    for (uint32_t r = 0u; r < rounds; r++) {
        wubu_mesh_tree_allreduce_tangent(mat, stale, n, d, &cfg, r, out, NULL);
    }
    double t_tree = now_ms() - t1;
    double mb_total = (double)n * (double)d * sizeof(double) * (double)rounds /
                      (1024.0 * 1024.0);
    printf("BENCH allreduce: n=%u dim=%u rounds=%u ring=%.2fms (%.1f MB/s) "
           "tree=%.2fms (%.1f MB/s) bytes_ring=%llu\n",
           n, d, rounds, t_ring, mb_total / (t_ring / 1000.0),
           t_tree, mb_total / (t_tree / 1000.0),
           (unsigned long long)rs.bytes_sent);
    free(mat);
    free(out);
    free(stale);

    const uint32_t ed = 64u, en = 64u, eiters = 2000u;
    double *epts = (double *)malloc((size_t)en * ed * sizeof(double));
    double *ew = (double *)malloc((size_t)en * sizeof(double));
    double *em = (double *)malloc((size_t)ed * sizeof(double));
    for (uint32_t i = 0u; i < en; i++) {
        fill_wave(epts + (size_t)i * ed, ed, 0.05 * (double)(i + 1u), 0.1, 0.1 * (double)i);
        ew[i] = 1.0;
    }
    t0 = now_ms();
    for (uint32_t it = 0u; it < eiters; it++) {
        wubu_mesh_einstein_midpoint(epts, ew, en, ed, &cfg, em);
    }
    double t_ein = now_ms() - t0;
    printf("BENCH einstein_midpoint: points=%u dim=%u iters=%u %.2fms (%.0f midpoints/s)\n",
           en, ed, eiters, t_ein, (double)eiters / (t_ein / 1000.0));
    free(epts);
    free(ew);
    free(em);

    const uint32_t cd = 4096u, top_k = 410u, crounds = 100u;
    WuBuMeshCompressor comp;
    wubu_mesh_compressor_init(&comp, cd, 32u, &cfg);
    double *cg = (double *)malloc((size_t)cd * sizeof(double));
    uint32_t *cidx = (uint32_t *)malloc((size_t)cd * sizeof(uint32_t));
    double *cval = (double *)malloc((size_t)cd * sizeof(double));
    double *cdec = (double *)malloc((size_t)cd * sizeof(double));
    WuBuMeshCompressStats cstats;
    memset(&cstats, 0, sizeof(cstats));
    t0 = now_ms();
    for (uint32_t r = 0u; r < crounds; r++) {
        fill_wave(cg, cd, 0.03, 1.0, 0.1 * (double)r);
        uint32_t nnz = 0u;
        wubu_mesh_compress_topk(&comp, cg, cd, top_k, cidx, cval, &nnz, &cstats);
        wubu_mesh_decompress_topk(cidx, cval, nnz, cd, cdec);
    }
    double t_comp = now_ms() - t0;
    printf("BENCH compression: dim=%u top_k=%u rounds=%u %.2fms ratio=%.2f "
           "sparsity=%.3f residual_energy=%.3e\n",
           cd, top_k, crounds, t_comp, cstats.compression_ratio,
           cstats.sparsity, cstats.residual_energy);
    wubu_mesh_compressor_destroy(&comp);
    free(cg);
    free(cidx);
    free(cval);
    free(cdec);

    WuBuMeshSpecTree spec;
    wubu_mesh_spec_tree_init(&spec, 64u, 2u, 4u);
    wubu_mesh_spec_tree_add_node(&spec, UINT32_MAX, 0u, 0.0, 0.0);
    {
        uint32_t frontier[32];
        uint32_t fn = 1u;
        frontier[0] = 0u;
        for (uint32_t depth = 0u; depth < 4u; depth++) {
            uint32_t nf[32];
            uint32_t nn = 0u;
            for (uint32_t f = 0u; f < fn; f++) {
                int c0 = wubu_mesh_spec_tree_add_node(&spec, frontier[f], 0u, 0.6, 0.6);
                int c1 = wubu_mesh_spec_tree_add_node(&spec, frontier[f], 1u, 0.4, 0.4);
                nf[nn++] = (uint32_t)c0;
                nf[nn++] = (uint32_t)c1;
            }
            memcpy(frontier, nf, (size_t)nn * sizeof(uint32_t));
            fn = nn;
        }
    }
    WuBuMeshRng srng;
    wubu_mesh_rng_seed(&srng, 777u);
    WuBuMeshSpecStats sstats;
    memset(&sstats, 0, sizeof(sstats));
    double bonus[2] = {0.5, 0.5};
    uint32_t stoks[8];
    uint32_t slen = 0u;
    const uint32_t srounds = 5000u;
    t0 = now_ms();
    for (uint32_t r = 0u; r < srounds; r++) {
        wubu_mesh_spec_verify_tree(&spec, 0u, &srng, 1e-12, bonus, 2u,
                                   stoks, 8u, &slen, &sstats);
    }
    double t_spec = now_ms() - t0;
    printf("BENCH speculative: depth=4 branch=2 rounds=%u acceptance=%.4f "
           "tokens_per_round=%.2f %.2fms (%.0f rounds/s, %.0f tokens/s)\n",
           srounds, sstats.acceptance_rate, sstats.expected_tokens_per_round,
           t_spec, (double)srounds / (t_spec / 1000.0),
           (double)srounds * sstats.expected_tokens_per_round / (t_spec / 1000.0));
    wubu_mesh_spec_tree_destroy(&spec);

    const uint32_t qops = 500000u;
    WuBuMeshSpscRing qring;
    wubu_mesh_spsc_init(&qring, 1024u);
    WuBuMeshBatch qb;
    memset(&qb, 0, sizeof(qb));
    WuBuMeshBatch qo;
    t0 = now_ms();
    for (uint32_t i = 0u; i < qops; i++) {
        qb.seq = i;
        wubu_mesh_spsc_push(&qring, &qb);
        wubu_mesh_spsc_pop(&qring, &qo);
    }
    double t_spsc = now_ms() - t0;
    wubu_mesh_spsc_destroy(&qring);
    printf("BENCH spsc: ops=%u %.2fms (%.2f M push+pop/s)\n",
           qops, t_spsc, (double)qops / (t_spsc / 1000.0) / 1e6);

    WuBuMeshMpscQueue qmpsc;
    wubu_mesh_mpsc_init(&qmpsc, 1024u);
    t0 = now_ms();
    for (uint32_t i = 0u; i < qops; i++) {
        qb.seq = i;
        wubu_mesh_mpsc_push(&qmpsc, &qb);
        wubu_mesh_mpsc_pop(&qmpsc, &qo);
    }
    double t_mpsc = now_ms() - t0;
    wubu_mesh_mpsc_destroy(&qmpsc);
    printf("BENCH mpsc: ops=%u %.2fms (%.2f M push+pop/s)\n",
           qops, t_mpsc, (double)qops / (t_mpsc / 1000.0) / 1e6);
}

static void test_tree_layout_count_without_buffer(void)
{
    int parent = 0;
    uint32_t n_children = 0u;
    CHECK(wubu_mesh_tree_layout(7u, 2u, 0u, &parent, NULL, 0u,
                                &n_children) == 0 &&
              parent == -1 && n_children == 2u,
          "tree_layout counts root children with NULL out_children (got %u)",
          n_children);
    CHECK(wubu_mesh_tree_layout(7u, 2u, 1u, &parent, NULL, 0u,
                                &n_children) == 0 &&
              parent == 0 && n_children == 2u,
          "tree_layout counts node 1 children with NULL out_children (got %u)",
          n_children);
    CHECK(wubu_mesh_tree_layout(7u, 2u, 3u, &parent, NULL, 0u,
                                &n_children) == 0 &&
              parent == 1 && n_children == 0u,
          "tree_layout counts leaf children as zero (got %u)", n_children);
}

int main(void)
{
    test_config_and_validation();
    test_topology();
    test_hyperbolic_geometry();
    test_allreduce();
    test_byzantine();
    test_elastic();
    test_compression();
    test_diloco_sync_convergence();
    test_speculative();
    test_spec_decode_lossless_mismatch();
    test_queues();
    test_benchmarks();
    test_tree_layout_count_without_buffer();

    printf("\n=== WuBuHive Mesh Test Summary: %d passed, %d failed ===\n",
           g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
