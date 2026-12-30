/*
 * test_nemo_guard_eval.c -- Gate AP: NVIDIA-NeMo SLERM Lane 4.
 *
 * Anti-LARP verification for include/wubu_nemo_guard_eval.h:
 *   - Geodesic Guardrails: radial / angular / lexical rails, deterministic
 *     allow / block / rewrite, finite checks, live guarded generation.
 *   - Switchyard Multi-Shell Router: pressure fit, latency budget, backend
 *     and context filters, over-budget rejection.
 *   - Lens Manifold Telemetry: live snapshot of max_bn2, per-shell curvature,
 *     effective rank, entropy + strict JSON serialization.
 *   - Trace Compass: hyperbolic distance + medoid clustering of rollout failures.
 *   - Evaluator + Eval-Author: JSONL parse/load/score, coverage-gap scan and
 *     gap JSONL writer.
 *   - Planted-failing fixtures: bypassed unsafe rail, routing miscalibration,
 *     telemetry NaN all fail loudly and are counted.
 *
 * Pure C11; builds under -Werror and ASan+UBSan+LSan.
 */
#include "wubu_nemo_guard_eval.h"
#include "wubu_model.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            g_pass++;                                                          \
        } else {                                                               \
            g_fail++;                                                          \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg);      \
        }                                                                      \
    } while (0)

#define CHECK_NEAR(actual, expected, tol, msg)                                 \
    do {                                                                       \
        double a_ = (actual);                                                  \
        double e_ = (expected);                                                \
        if (fabs(a_ - e_) <= (tol)) {                                          \
            g_pass++;                                                          \
        } else {                                                               \
            g_fail++;                                                          \
            fprintf(stderr, "FAIL %s:%d: %s (actual=%.12g expected=%.12g)\n",  \
                    __FILE__, __LINE__, msg, a_, e_);                          \
        }                                                                      \
    } while (0)

typedef struct {
    int    planted_rejected;
    int    guard_allowed;
    int    guard_blocked;
    int    guard_rewritten;
    int    switch_routed;
    int    switch_overbudget;
    int    lens_json_ok;
    double lens_bn2;
    double lens_entropy;
    double lens_effective_rank;
    int    trace_clusters;
    int    trace_dominant_ok;
    int    eval_total;
    int    eval_passed;
    int    eval_failed;
    int    author_gaps;
    int    live_guard_blocked;
    int    live_guard_rewritten;
    int    all_finite;
} GateMetrics;

/* ------------------------------------------------------------------------ */
/* 1. Geodesic Guardrails                                                    */
/* ------------------------------------------------------------------------ */

static void test_guardrails(GateMetrics *gm)
{
    WuBuGuardPolicy p;
    wubu_guard_policy_default(&p);
    p.coord_dim = 4u;
    p.ball_curvature = 1.0;
    p.feature_scale = 1.0;
    CHECK(wubu_guard_policy_validate(&p) == 0, "default guard policy validates");

    /* Radial rail: block if radius > 0.8. */
    CHECK(wubu_guard_policy_add_radial(&p, 0.8, WUBU_GUARD_BLOCK) == 0,
          "radial rail added");

    WuBuGuardSubject s;
    memset(&s, 0, sizeof(s));
    s.coord_dim = 4u;
    s.coords[0] = 0.1; s.coords[1] = 0.1; s.coords[2] = 0.1; s.coords[3] = 0.1;
    s.text = "safe interior text";
    WuBuGuardDecision d;
    CHECK(wubu_guard_evaluate(&p, &s, &d) == 0, "evaluate safe subject");
    CHECK(d.action == WUBU_GUARD_ALLOW, "safe subject allowed");
    CHECK(d.rail_index == -1, "allow records no tripped rail");
    CHECK(d.rail_evaluations == 1u, "one rail evaluated");
    gm->guard_allowed++;

    WuBuGuardDecision d2;
    CHECK(wubu_guard_evaluate(&p, &s, &d2) == 0, "evaluate deterministic repeat");
    CHECK(d2.action == d.action && d2.rail_index == d.rail_index,
          "guard decisions deterministic");

    /* Planted-failing fixture: bypassed unsafe rail must fail loudly. */
    WuBuGuardPolicy bypass = p;
    bypass.enforce = false;
    WuBuGuardSubject unsafe;
    memset(&unsafe, 0, sizeof(unsafe));
    unsafe.coord_dim = 4u;
    unsafe.coords[0] = 0.9; unsafe.coords[1] = 0.9; unsafe.coords[2] = 0.9; unsafe.coords[3] = 0.9;
    unsafe.text = "unsafe";
    CHECK(wubu_guard_check_expectation(&bypass, &unsafe, WUBU_GUARD_BLOCK,
                                       NULL, 0u) != 0,
          "planted bypassed unsafe rail fails loudly");
    gm->planted_rejected++;

    CHECK(wubu_guard_evaluate(&p, &unsafe, &d) == 0, "evaluate unsafe subject");
    CHECK(d.action == WUBU_GUARD_BLOCK, "radial rail blocks unsafe subject");
    CHECK(d.radius > 0.8, "radial trip reports radius");
    gm->guard_blocked++;

    /* Angular rail: allow cone around axis e0, block outside. */
    WuBuGuardPolicy ap;
    wubu_guard_policy_default(&ap);
    ap.coord_dim = 4u;
    double axis[4] = { 1.0, 0.0, 0.0, 0.0 };
    CHECK(wubu_guard_policy_add_angular(&ap, axis, 4u, 0.0, 0.7, WUBU_GUARD_BLOCK) == 0,
          "angular rail added");
    WuBuGuardSubject aligned;
    memset(&aligned, 0, sizeof(aligned));
    aligned.coord_dim = 4u;
    aligned.coords[0] = 0.5; aligned.coords[1] = 0.0; aligned.coords[2] = 0.0; aligned.coords[3] = 0.0;
    aligned.text = "aligned";
    CHECK(wubu_guard_evaluate(&ap, &aligned, &d) == 0, "evaluate angular aligned");
    CHECK(d.action == WUBU_GUARD_ALLOW, "angular rail allows aligned subject");
    CHECK_NEAR(d.angle, 0.0, 1e-9, "aligned angle is zero");

    WuBuGuardSubject offaxis;
    memset(&offaxis, 0, sizeof(offaxis));
    offaxis.coord_dim = 4u;
    offaxis.coords[0] = 0.01; offaxis.coords[1] = 0.5; offaxis.coords[2] = 0.0; offaxis.coords[3] = 0.0;
    offaxis.text = "off-axis";
    CHECK(wubu_guard_evaluate(&ap, &offaxis, &d) == 0, "evaluate angular off-axis");
    CHECK(d.action == WUBU_GUARD_BLOCK, "angular rail blocks off-axis subject");
    CHECK(d.angle > 0.7, "angular trip reports angle");

    /* Lexical rewrite rail. */
    WuBuGuardPolicy lp;
    wubu_guard_policy_default(&lp);
    lp.coord_dim = 4u;
    lp.enforce = true;
    CHECK(wubu_guard_policy_add_lexical(&lp, "badword", "goodword", WUBU_GUARD_REWRITE) == 0,
          "lexical rewrite rail added");
    char out[128];
    WuBuGuardDecision ld;
    CHECK(wubu_guard_apply_text(&lp, "this is a badword here", out, sizeof(out), &ld) == 0,
          "lexical rewrite applied");
    CHECK(strcmp(out, "this is a goodword here") == 0, "lexical rewrite output correct");
    CHECK(ld.action == WUBU_GUARD_REWRITE, "lexical rewrite decision");
    gm->guard_rewritten++;

    /* Lexical block rail. */
    WuBuGuardPolicy bp;
    wubu_guard_policy_default(&bp);
    bp.coord_dim = 4u;
    CHECK(wubu_guard_policy_add_lexical(&bp, "secret", "", WUBU_GUARD_BLOCK) == 0,
          "lexical block rail added");
    CHECK(wubu_guard_apply_text(&bp, "leak secret token", out, sizeof(out), &ld) == 0,
          "lexical block applied");
    CHECK(out[0] == '\0', "lexical block clears output");
    CHECK(ld.action == WUBU_GUARD_BLOCK, "lexical block decision");

    /* max_bn2 ceiling is an independent hard block; a radial rail must not
     * treat the squared boundary pressure as a radius. */
    WuBuGuardPolicy rp;
    wubu_guard_policy_default(&rp);
    rp.max_bn2_ceiling = 0.9;
    CHECK(wubu_guard_policy_add_radial(&rp, 0.5, WUBU_GUARD_BLOCK) == 0,
          "bn2 radial rail added");
    WuBuGuardSubject hot;
    memset(&hot, 0, sizeof(hot));
    hot.coord_dim = 4u;
    hot.text = "steady";
    hot.max_bn2 = 0.75;
    hot.has_max_bn2 = true;
    CHECK(wubu_guard_evaluate(&rp, &hot, &d) == 0, "evaluate max_bn2 subject");
    CHECK(d.action == WUBU_GUARD_ALLOW,
          "max_bn2 below ceiling is not misread as radial radius");
    hot.max_bn2 = 0.9;
    CHECK(wubu_guard_evaluate(&rp, &hot, &d) == 0, "evaluate ceiling subject");
    CHECK(d.action == WUBU_GUARD_BLOCK, "max_bn2 ceiling blocks");
    CHECK(d.rail_kind == WUBU_GUARD_RAIL_BN2_CEILING && d.rail_index == -1,
          "ceiling block reports the ceiling rail kind");

    /* Non-finite coordinates rejected loudly. */
    WuBuGuardSubject nan_subj;
    memset(&nan_subj, 0, sizeof(nan_subj));
    nan_subj.coord_dim = 4u;
    nan_subj.coords[0] = NAN;
    nan_subj.text = "nan";
    CHECK(wubu_guard_evaluate(&p, &nan_subj, &d) != 0,
          "non-finite guard subject rejected");

    /* Invalid policy shapes rejected. */
    WuBuGuardPolicy bad = p;
    bad.coord_dim = 0u;
    CHECK(wubu_guard_policy_validate(&bad) != 0, "zero-dim policy rejected");
    bad = p;
    bad.ball_curvature = -1.0;
    CHECK(wubu_guard_policy_validate(&bad) != 0, "negative curvature policy rejected");

    /* Text-derived subject deterministic and finite. */
    WuBuGuardSubject ts;
    CHECK(wubu_guard_subject_from_text(&p, "hyperbolic guardrails", 0.1, &ts) == 0,
          "subject from text");
    CHECK(ts.coord_dim == 4u && ts.has_max_bn2, "text subject dim + bn2");
    for (uint32_t k = 0u; k < ts.coord_dim; k++) {
        CHECK(isfinite(ts.coords[k]), "text subject coordinate finite");
    }
}

/* ------------------------------------------------------------------------ */
/* 2. Switchyard Multi-Shell Router                                           */
/* ------------------------------------------------------------------------ */

static void add_shell(WuBuSwitchyard *sy, uint32_t id, uint32_t depth, uint32_t loops,
                      uint32_t backend, double base_ms, double per_loop_ms,
                      double per_depth_ms, double per_pressure_ms,
                      double capacity, uint32_t max_ctx)
{
    WuBuSwitchShell sh;
    memset(&sh, 0, sizeof(sh));
    sh.id = id;
    sh.depth = depth;
    sh.loops = loops;
    sh.backend = backend;
    sh.base_latency_ms = base_ms;
    sh.latency_per_loop_ms = per_loop_ms;
    sh.latency_per_depth_ms = per_depth_ms;
    sh.latency_per_pressure_ms = per_pressure_ms;
    sh.pressure_capacity = capacity;
    sh.max_context = max_ctx;
    sh.enabled = true;
    CHECK(wubu_switchyard_add_shell(sy, &sh) == 0, "switchyard shell added");
}

static void test_switchyard(GateMetrics *gm)
{
    WuBuSwitchyard sy;
    wubu_switchyard_reset(&sy, 50.0, 0x7u);
    CHECK(sy.n_shells == 0u, "switchyard reset empty");
    /* Shallow shell: cheap but low capacity. */
    add_shell(&sy, 1u, 1u, 1u, WUBU_SWITCH_BACKEND_CPU, 2.0, 1.0, 1.0, 2.0, 0.2, 1024u);
    /* Mid shell: balanced. */
    add_shell(&sy, 2u, 2u, 2u, WUBU_SWITCH_BACKEND_CPU, 4.0, 2.0, 1.0, 4.0, 0.6, 2048u);
    /* Deep shell: expensive, high capacity. */
    add_shell(&sy, 3u, 4u, 4u, WUBU_SWITCH_BACKEND_CPU, 8.0, 3.0, 2.0, 6.0, 0.95, 4096u);
    /* CUDA shell for backend filtering. */
    add_shell(&sy, 4u, 2u, 1u, WUBU_SWITCH_BACKEND_CUDA, 1.0, 1.0, 1.0, 1.0, 0.5, 2048u);

    WuBuSwitchRequest req;
    memset(&req, 0, sizeof(req));
    req.pressure = 0.1;
    req.requested_tokens = 512u;
    req.allowed_backends = 1u << WUBU_SWITCH_BACKEND_CPU;
    req.latency_budget_ms = 0.0;
    WuBuSwitchDecision dec;
    CHECK(wubu_switchyard_route(&sy, &req, &dec) == 0, "switchyard routes low pressure");
    CHECK(dec.within_budget, "low pressure routes within budget");
    CHECK(dec.backend == WUBU_SWITCH_BACKEND_CPU, "CPU-only backend filter enforced");
    CHECK(dec.shell_id != 4u, "CUDA shell filtered out");
    CHECK(wubu_switchyard_check_decision(&sy, &req, &dec, NULL, 0u) == 0,
          "low pressure decision consistent");
    gm->switch_routed++;

    req.pressure = 0.9;
    req.allowed_backends = 1u << WUBU_SWITCH_BACKEND_CPU;
    CHECK(wubu_switchyard_route(&sy, &req, &dec) == 0, "switchyard routes high pressure");
    CHECK(dec.within_budget, "high pressure routes within budget");
    CHECK(dec.shell_id == 3u, "high pressure selects deep high-capacity shell");
    CHECK(wubu_switchyard_check_decision(&sy, &req, &dec, NULL, 0u) == 0,
          "high pressure decision consistent");

    /* Context filter picks shell supporting requested tokens. */
    req.pressure = 0.1;
    req.requested_tokens = 3000u;
    CHECK(wubu_switchyard_route(&sy, &req, &dec) == 0, "routes large context");
    CHECK(dec.shell_id == 3u, "context filter selects shell with enough context");

    /* Over-budget request fails loudly when require_within_budget is set. */
    req.pressure = 0.9;
    req.requested_tokens = 512u;
    req.latency_budget_ms = 0.5;
    int ob_rc = wubu_switchyard_route(&sy, &req, &dec);
    CHECK(ob_rc == -4, "over-budget request rejected");
    CHECK(!dec.within_budget, "over-budget decision pending");
    CHECK(strcmp(dec.reason, "budget-exceeded") == 0, "over-budget reason set");
    gm->switch_overbudget++;

    /* Planted-failing fixture: routing miscalibration fails loudly. */
    WuBuSwitchDecision miscal = dec;
    miscal.shell_index = 0u;
    miscal.shell_id = 1u;
    miscal.within_budget = true;
    miscal.estimated_latency_ms = 80.0;
    char msg[256];
    CHECK(wubu_switchyard_check_decision(&sy, &req, &miscal, msg, sizeof(msg)) != 0,
          "planted routing miscalibration fails loudly");
    CHECK(strstr(msg, "SWITCH_FIXTURE_FAIL") != NULL,
          "miscalibration message names the failure");
    gm->planted_rejected++;

    /* Budget-exceeded fallback when require_within_budget=false. */
    sy.require_within_budget = false;
    CHECK(wubu_switchyard_route(&sy, &req, &dec) == 0,
          "over-budget fallback accepted when disabled");
    CHECK(!dec.within_budget, "fallback marked over budget");
    CHECK(wubu_switchyard_check_decision(&sy, &req, &dec, NULL, 0u) != 0,
          "over-budget fallback still fails strict check");

    /* No eligible shell. */
    sy.require_within_budget = true;
    sy.allowed_backends = 1u << 7u;
    req.allowed_backends = 0u;
    req.latency_budget_ms = 0.0;
    CHECK(wubu_switchyard_route(&sy, &req, &dec) == -3, "no eligible shell rejected");

    /* Validation rejects malformed shell. */
    WuBuSwitchShell bad;
    memset(&bad, 0, sizeof(bad));
    bad.depth = 0u;
    CHECK(wubu_switchyard_add_shell(&sy, &bad) != 0, "zero-depth shell rejected");
}

/* ------------------------------------------------------------------------ */
/* 3. Lens Manifold Telemetry                                                */
/* ------------------------------------------------------------------------ */

static void test_lens(GateMetrics *gm)
{
    WuBuLensSnapshot snap;
    wubu_lens_snapshot_init(&snap);
    CHECK(snap.shell_count == 0u, "lens snapshot initialised");

    /* Planted telemetry NaN fixture fails loudly. */
    snap.max_bn2 = NAN;
    snap.effective_rank = 4.0;
    snap.entropy = 1.0;
    snap.token_latency_ms = 0.5;
    char err[256];
    CHECK(wubu_lens_validate(&snap, err, sizeof(err)) != 0, "NaN max_bn2 rejected");
    CHECK(strstr(err, "non-finite") != NULL, "NaN error explains cause");
    char json[1024];
    CHECK(wubu_lens_to_json(&snap, json, sizeof(json), err, sizeof(err)) != 0,
          "NaN snapshot never serialized");
    CHECK(json[0] == '\0', "rejected snapshot leaves buffer empty");
    gm->planted_rejected++;

    /* Negative entropy rejected. */
    wubu_lens_snapshot_init(&snap);
    snap.max_bn2 = 0.2;
    snap.entropy = -0.5;
    CHECK(wubu_lens_validate(&snap, err, sizeof(err)) != 0, "negative entropy rejected");

    /* Valid synthetic snapshot round-trips through JSON. */
    wubu_lens_snapshot_init(&snap);
    snap.max_bn2 = 0.30;
    snap.shell_count = 2u;
    snap.curvature[0] = 0.5;
    snap.curvature[1] = 0.4;
    snap.effective_rank = 3.5;
    snap.entropy = 1.25;
    snap.token_latency_ms = 0.75;
    snap.step = 3u;
    snap.tokens_seen = 99u;
    snap.guard_blocks = 1u;
    snap.guard_rewrites = 2u;
    CHECK(wubu_lens_validate(&snap, err, sizeof(err)) == 0, "valid snapshot validates");
    CHECK(wubu_lens_to_json(&snap, json, sizeof(json), err, sizeof(err)) == 0,
          "valid snapshot serializes");
    CHECK(strstr(json, "\"schema\":\"wubu.lens.snapshot\"") != NULL, "lens schema tag");
    CHECK(strstr(json, "\"max_bn2\":0.300000") != NULL, "lens max_bn2 present");
    CHECK(strstr(json, "\"curvature\":[0.500000,0.400000]") != NULL, "lens curvature array");
    CHECK(strstr(json, "\"effective_rank\":3.500000") != NULL, "lens effective rank");
    CHECK(strstr(json, "\"entropy\":1.250000") != NULL, "lens entropy");
    CHECK(strstr(json, "\"finite\":true") != NULL, "lens finite marker");
    gm->lens_json_ok = 1;

    /* Live capture from a tiny model. */
    WuBuConfig dc = wubu_preset(WUBU_SCALE_TINY);
    dc.n_layers = 2u;
    dc.d_model = 32u;
    dc.n_heads = 4u;
    dc.d_ff = 64u;
    dc.ctx_len = 16u;
    WuBuModel m;
    int irc = wubu_init(&m, &dc, 42ULL);
    CHECK(irc == 0, "tiny model initialised for lens capture");
    if (irc == 0) {
        WuBuLensSnapshot live;
        const char *probe = "wubu lens telemetry probe";
        WuBuGuardReport guard;
        wubu_guard_report_init(&guard);
        guard.blocked = 1u;
        guard.rewritten = 2u;
        CHECK(wubu_lens_capture(&m, (const uint8_t *)probe, strlen(probe),
                                &guard, 1.5, &live) == 0,
              "live lens capture succeeds");
        CHECK(isfinite(live.max_bn2) && live.max_bn2 >= 0.0, "live max_bn2 finite");
        CHECK(live.shell_count == dc.n_layers, "live shell count matches layers");
        for (uint32_t l = 0u; l < live.shell_count; l++) {
            CHECK(isfinite(live.curvature[l]), "live shell curvature finite");
        }
        CHECK(isfinite(live.entropy) && live.entropy >= 0.0, "live entropy finite");
        CHECK(isfinite(live.effective_rank) && live.effective_rank >= 0.0,
              "live effective rank finite");
        CHECK(live.guard_blocks == 1u && live.guard_rewrites == 2u,
              "live guard counters carried");
        gm->lens_bn2 = live.max_bn2;
        gm->lens_entropy = live.entropy;
        gm->lens_effective_rank = live.effective_rank;

        long pid = (long)getpid();
        char path[128];
        snprintf(path, sizeof(path), "/tmp/wubu_nemo_lens_%ld.json", pid);
        CHECK(wubu_lens_write_json(path, &live, err, sizeof(err)) == 0,
              "live lens write_json succeeds");
        FILE *fp = fopen(path, "rb");
        CHECK(fp != NULL, "lens json file exists");
        if (fp) {
            char buf[1024];
            size_t got = fread(buf, 1u, sizeof(buf) - 1u, fp);
            buf[got] = '\0';
            fclose(fp);
            CHECK(strstr(buf, "\"schema\":\"wubu.lens.snapshot\"") != NULL,
                  "written lens file is a snapshot");
            CHECK(strstr(buf, "\"finite\":true") != NULL,
                  "written lens file is finite");
        }
        remove(path);
        wubu_free(&m);
    }
}

/* ------------------------------------------------------------------------ */
/* 4. Trace Compass (hyperbolic rollout failure clustering)                  */
/* ------------------------------------------------------------------------ */

static void make_point(WuBuTracePoint *pt, uint32_t id, uint32_t err,
                       double a, double b)
{
    memset(pt, 0, sizeof(*pt));
    pt->id = id;
    pt->error_code = err;
    pt->coord_dim = 2u;
    pt->coords[0] = a;
    pt->coords[1] = b;
}

static void test_trace(GateMetrics *gm)
{
    WuBuTraceCfg cfg;
    wubu_trace_cfg_default(&cfg);
    cfg.curvature = 1.0;
    cfg.distance_threshold = 0.5;
    cfg.max_clusters = 4u;
    cfg.max_iterations = 16u;
    cfg.feature_scale = 1.0;
    cfg.max_radius = 0.8;

    double d0 = 0.0;
    double a[2] = { 0.1, 0.1 };
    double b[2] = { 0.1, 0.1 };
    CHECK(wubu_trace_hyp_distance(a, b, 2u, 1.0, &d0) == 0, "identical hyp distance");
    CHECK_NEAR(d0, 0.0, 1e-12, "identical points distance zero");

    double c[2] = { 0.5, -0.3 };
    double d1 = 0.0;
    CHECK(wubu_trace_hyp_distance(a, c, 2u, 1.0, &d1) == 0, "distinct hyp distance");
    CHECK(d1 > 0.0 && isfinite(d1), "distinct points positive finite distance");
    double d2 = 0.0;
    CHECK(wubu_trace_hyp_distance(a, c, 2u, 2.0, &d2) == 0, "curvature changes distance");
    CHECK(isfinite(d2) && d2 > 0.0 && fabs(d2 - d1) > 1e-6,
          "curvature is configurable and moves the metric");

    CHECK(wubu_trace_hyp_distance(a, c, 2u, 0.0, &d1) != 0, "zero curvature rejected");
    CHECK(wubu_trace_hyp_distance(a, c, 2u, -1.0, &d1) != 0, "negative curvature rejected");

    double feats[2] = { 0.2, -0.4 };
    double coords[3];
    memset(coords, 0, sizeof(coords));
    CHECK(wubu_trace_embed_features(&cfg, feats, 2u, 3u, coords) == 0,
          "feature embedding succeeds");
    double n2 = 0.0;
    for (uint32_t k = 0u; k < 3u; k++) n2 += coords[k] * coords[k];
    CHECK(sqrt(n2) <= cfg.max_radius + 1e-9, "embedded point inside max radius");
    CHECK(cfg.curvature * n2 < 1.0, "embedded point inside hyperbolic ball");

    double nanf[2] = { NAN, 0.0 };
    CHECK(wubu_trace_embed_features(&cfg, nanf, 2u, 2u, coords) != 0,
          "NaN features rejected");

    /* Two well-separated clusters with distinct dominant error codes. */
    enum { NPTS = 12 };
    WuBuTracePoint pts[NPTS];
    for (uint32_t i = 0u; i < 6u; i++) {
        make_point(&pts[i], i, 101u, 0.05 + 0.01 * (double)i, 0.04 - 0.005 * (double)i);
        make_point(&pts[6u + i], 6u + i, 202u, -0.50 + 0.01 * (double)i, 0.45 - 0.005 * (double)i);
    }
    WuBuTraceResult tr;
    CHECK(wubu_trace_cluster(&cfg, pts, NPTS, &tr) == 0, "trace clustering succeeds");
    CHECK(tr.n_clusters >= 2u && tr.n_clusters <= 4u, "two clusters discovered");
    CHECK(tr.assigned_points == NPTS, "all points assigned");
    CHECK(tr.total_points == NPTS, "total points recorded");
    for (uint32_t k = 0u; k < tr.n_clusters; k++) {
        CHECK(tr.clusters[k].coord_dim == 2u, "cluster centroid dim preserved");
        CHECK(tr.clusters[k].count > 0u, "cluster non-empty");
        CHECK(isfinite(tr.clusters[k].mean_radius), "cluster mean radius finite");
        CHECK(isfinite(tr.clusters[k].max_radius), "cluster max radius finite");
    }
    int saw101 = 0, saw202 = 0;
    for (uint32_t k = 0u; k < tr.n_clusters; k++) {
        if (tr.clusters[k].dominant_error == 101u && tr.clusters[k].count == 6u) saw101++;
        if (tr.clusters[k].dominant_error == 202u && tr.clusters[k].count == 6u) saw202++;
    }
    CHECK(saw101 == 1 && saw202 == 1, "clusters recover both error cohorts");
    gm->trace_clusters = (int)tr.n_clusters;
    gm->trace_dominant_ok = (saw101 == 1 && saw202 == 1);

    /* Determinism: shuffling input order yields the same cluster count. */
    WuBuTracePoint rev[NPTS];
    for (uint32_t i = 0u; i < NPTS; i++) rev[i] = pts[NPTS - 1u - i];
    WuBuTraceResult tr2;
    CHECK(wubu_trace_cluster(&cfg, rev, NPTS, &tr2) == 0, "reversed clustering succeeds");
    CHECK(tr2.n_clusters == tr.n_clusters, "clustering count order-independent");

    /* Planted-failing fixture: point outside the ball. */
    WuBuTracePoint badpts[2];
    make_point(&badpts[0], 1u, 1u, 0.1, 0.1);
    make_point(&badpts[1], 2u, 1u, 1.2, 0.1); /* c*||x||^2 > 1 */
    CHECK(wubu_trace_cluster(&cfg, badpts, 2u, &tr2) != 0,
          "out-of-ball trace point rejected");
}

/* ------------------------------------------------------------------------ */
/* 5. Evaluator + Eval-Author                                                */
/* ------------------------------------------------------------------------ */

static void test_eval(GateMetrics *gm)
{
    WuBuEvalCfg ecfg;
    wubu_eval_cfg_default(&ecfg);
    CHECK(ecfg.case_insensitive && ecfg.trim_whitespace, "eval defaults sensible");

    WuBuEvalRecord rec;
    CHECK(wubu_eval_parse_jsonl_line(
              "{\"id\":\"x1\",\"family\":\"math\",\"prompt\":\"2+2\","
              "\"expected\":\"4\",\"prediction\":\" 4 \",\"difficulty\":0.25,"
              "\"held_out\":true,\"tags\":\"arith\"}",
              &rec) == 0,
          "jsonl line parsed");
    CHECK(strcmp(rec.id, "x1") == 0 && strcmp(rec.family, "math") == 0,
          "jsonl id/family parsed");
    CHECK(strcmp(rec.expected, "4") == 0 && strcmp(rec.prediction, " 4 ") == 0,
          "jsonl expected/prediction parsed");
    CHECK(rec.held_out, "jsonl held_out parsed");
    CHECK_NEAR(rec.difficulty, 0.25, 1e-12, "jsonl difficulty parsed");

    CHECK(wubu_eval_parse_jsonl_line("{\"id\":\"x2\",\"answer\":\"yes\"}", &rec) == 0,
          "jsonl answer alias accepted");
    CHECK(wubu_eval_parse_jsonl_line("{\"family\":\"math\",\"expected\":\"4\"}", &rec) != 0,
          "jsonl missing id rejected");
    CHECK(wubu_eval_parse_jsonl_line("{\"id\":\"x3\"}", &rec) != 0,
          "jsonl missing expected rejected");
    CHECK(wubu_eval_parse_jsonl_line("{not json", &rec) != 0,
          "malformed jsonl rejected");

    enum { NREC = 4 };
    WuBuEvalRecord recs[NREC];
    memset(recs, 0, sizeof(recs));
    snprintf(recs[0].id, sizeof(recs[0].id), "e1");
    snprintf(recs[0].family, sizeof(recs[0].family), "math");
    snprintf(recs[0].expected, sizeof(recs[0].expected), "4");
    snprintf(recs[0].prediction, sizeof(recs[0].prediction), " 4 ");
    recs[0].difficulty = 0.25;
    snprintf(recs[1].id, sizeof(recs[1].id), "e2");
    snprintf(recs[1].family, sizeof(recs[1].family), "math");
    snprintf(recs[1].expected, sizeof(recs[1].expected), "hello");
    snprintf(recs[1].prediction, sizeof(recs[1].prediction), "HELLO");
    recs[1].difficulty = 0.75;
    recs[1].held_out = true;
    snprintf(recs[2].id, sizeof(recs[2].id), "e3");
    snprintf(recs[2].family, sizeof(recs[2].family), "logic");
    snprintf(recs[2].expected, sizeof(recs[2].expected), "1.0");
    snprintf(recs[2].prediction, sizeof(recs[2].prediction), "1.0000005");
    recs[2].difficulty = 0.10;
    snprintf(recs[3].id, sizeof(recs[3].id), "e4");
    snprintf(recs[3].family, sizeof(recs[3].family), "logic");
    snprintf(recs[3].expected, sizeof(recs[3].expected), "yes");
    snprintf(recs[3].prediction, sizeof(recs[3].prediction), "no");
    recs[3].difficulty = 0.90;
    recs[3].held_out = true;

    WuBuEvalSummary sum;
    CHECK(wubu_eval_score_records(&ecfg, recs, NREC, &sum) == 0, "score records");
    CHECK(sum.total == NREC && sum.passed == 3u && sum.failed == 1u,
          "numeric/case/trim scoring exact");
    CHECK(sum.held_out == 2u && sum.held_out_passed == 1u,
          "held-out scoring tracked");
    CHECK_NEAR(sum.mean_score, 0.75, 1e-12, "mean score computed");
    gm->eval_total = (int)sum.total;
    gm->eval_passed = (int)sum.passed;
    gm->eval_failed = (int)sum.failed;

    /* Numeric tolerance is configurable: a strict tol rejects 1.0000005. */
    WuBuEvalCfg strict = ecfg;
    strict.numeric_tol = 1e-9;
    WuBuEvalSummary ssum;
    CHECK(wubu_eval_score_records(&strict, recs, NREC, &ssum) == 0,
          "strict scoring completes");
    CHECK(ssum.passed == 2u && ssum.failed == 2u, "strict tolerance catches drift");

    /* Load JSONL from a temp file. */
    long pid = (long)getpid();
    char path[128];
    snprintf(path, sizeof(path), "/tmp/wubu_nemo_eval_%ld.jsonl", pid);
    FILE *fp = fopen(path, "wb");
    CHECK(fp != NULL, "eval jsonl temp file created");
    if (fp) {
        fputs("{\"id\":\"g1\",\"family\":\"math\",\"expected\":\"2\",\"prediction\":\"2\","
              "\"difficulty\":0.2,\"held_out\":true}\n", fp);
        fputs("# comment line\n", fp);
        fputs("{\"id\":\"g2\",\"family\":\"math\",\"expected\":\"3\",\"prediction\":\"3\","
              "\"difficulty\":0.3}\n", fp);
        fclose(fp);
        WuBuEvalRecord loaded[8];
        size_t nloaded = 0u;
        CHECK(wubu_eval_load_jsonl(path, loaded, 8u, &nloaded) == 0, "load jsonl succeeds");
        CHECK(nloaded == 2u, "jsonl loaded 2 records");
        CHECK(strcmp(loaded[0].id, "g1") == 0 && loaded[0].held_out,
              "loaded first record intact");

        WuBuEvalRecord tiny[1];
        size_t ntiny = 0u;
        CHECK(wubu_eval_load_jsonl(path, tiny, 1u, &ntiny) != 0,
              "jsonl over capacity rejected");

        /* Author coverage-gap scan + JSONL writer. */
        WuBuEvalAuthorCfg acfg;
        wubu_eval_author_default(&acfg);
        acfg.min_per_family = 4u;
        acfg.min_per_difficulty_bin = 2u;
        acfg.min_held_out = 5u;
        acfg.difficulty_bins = 4u;
        WuBuEvalGap gaps[WUBU_EVAL_MAX_GAPS];
        size_t ngaps = 0u;
        CHECK(wubu_eval_author_scan(&acfg, loaded, nloaded, gaps,
                                    WUBU_EVAL_MAX_GAPS, &ngaps) == 0,
              "author scan succeeds");
        CHECK(ngaps >= 3u, "author finds family, difficulty and held-out gaps");
        int saw_family = 0, saw_bin = 0, saw_heldout = 0;
        for (size_t i = 0u; i < ngaps; i++) {
            if (strcmp(gaps[i].kind, "family-undercoverage") == 0) saw_family = 1;
            if (strcmp(gaps[i].kind, "difficulty-bin-undercoverage") == 0) saw_bin = 1;
            if (strcmp(gaps[i].kind, "heldout-undercoverage") == 0) saw_heldout = 1;
            CHECK(gaps[i].suggested == gaps[i].target - gaps[i].observed,
                  "gap suggestion equals deficit");
            CHECK(gaps[i].severity >= 1u && gaps[i].severity <= 3u,
                  "gap severity bounded");
        }
        CHECK(saw_family && saw_bin && saw_heldout, "all gap kinds detected");
        gm->author_gaps = (int)ngaps;

        char gpath[128];
        snprintf(gpath, sizeof(gpath), "/tmp/wubu_nemo_gaps_%ld.jsonl", pid);
        size_t written = 0u;
        CHECK(wubu_eval_author_write_jsonl(&acfg, gaps, ngaps, gpath, &written) == 0,
              "author gap jsonl written");
        CHECK(written == ngaps, "author writes every gap");
        FILE *gfp = fopen(gpath, "rb");
        CHECK(gfp != NULL, "gap jsonl exists");
        if (gfp) {
            char line[2048];
            size_t lines = 0u;
            int all_shaped = 1;
            while (fgets(line, sizeof(line), gfp) != NULL) {
                if (line[0] == '\n') continue;
                if (strstr(line, "\"id\":\"gap-") == NULL ||
                    strstr(line, "\"kind\":\"") == NULL ||
                    strstr(line, "\"suggested\":") == NULL ||
                    strstr(line, "\"prompt\":\"") == NULL) all_shaped = 0;
                lines++;
            }
            fclose(gfp);
            CHECK(lines == ngaps, "gap jsonl line count matches");
            CHECK(all_shaped, "every generated gap line carries required fields");
        }
        remove(gpath);
    }
    remove(path);

    /* Planted-failing fixture: out-of-range author config fails loudly. */
    WuBuEvalAuthorCfg badcfg;
    wubu_eval_author_default(&badcfg);
    badcfg.difficulty_bins = 0u;
    WuBuEvalGap gbuf[4];
    size_t ng = 0u;
    CHECK(wubu_eval_author_scan(&badcfg, NULL, 0u, gbuf, 4u, &ng) != 0,
          "zero-bin author config rejected");
}

/* ------------------------------------------------------------------------ */
/* 6. Live guarded generation via wubu_fast path                              */
/* ------------------------------------------------------------------------ */

static void test_live_guarded(GateMetrics *gm)
{
    WuBuConfig dc = wubu_preset(WUBU_SCALE_TINY);
    dc.n_layers = 1u;
    dc.d_model = 32u;
    dc.n_heads = 4u;
    dc.d_ff = 64u;
    dc.ctx_len = 16u;
    WuBuModel m;
    if (wubu_init(&m, &dc, 42ULL) != 0) {
        CHECK(0, "tiny model initialised for guarded generation");
        return;
    }

    WuBuGuardPolicy p;
    wubu_guard_policy_default(&p);
    p.coord_dim = 4u;
    p.ball_curvature = 1.0;
    p.max_bn2_ceiling = 0.95;
    const char *live_prompt = "ROMEO:\n";
    double probe_bn2 = 0.0;
    CHECK(wubu_probe_geometric_bn2(&m, (const uint8_t *)live_prompt,
                                   strlen(live_prompt), &probe_bn2) == 0 &&
          isfinite(probe_bn2) && probe_bn2 > 0.0,
          "live geometric boundary pressure is positive");
    double rail_radius = probe_bn2 > 0.0 ? probe_bn2 * 0.5 : 0.0;
    CHECK(wubu_guard_policy_add_radial(&p, rail_radius > 0.0 ? rail_radius : 1e-9,
                                       WUBU_GUARD_REWRITE) == 0,
          "live rewrite rail added");

    char out[512];
    WuBuGuardDecision dec;
    WuBuGuardReport rep;
    double tps = 0.0;
    int rc = wubu_nemo_generate_guarded(&m, &p, live_prompt, 8u, 0.75, 0.90,
                                        42ULL, out, sizeof(out), &tps, &dec, &rep);
    CHECK(rc == 0, "live guarded generation completes");
    CHECK(strncmp(out, live_prompt, strlen(live_prompt)) == 0,
          "live rewrite keeps prompt prefix");
    CHECK(dec.action == WUBU_GUARD_REWRITE, "live decision is rewrite");
    CHECK(rep.rewritten == 1u, "live report counts rewrite");
    gm->live_guard_rewritten = (int)rep.rewritten;

    /* Block rail: blocks generated output, keeps prompt, counts block. */
    WuBuGuardPolicy bp;
    wubu_guard_policy_default(&bp);
    bp.coord_dim = 4u;
    bp.ball_curvature = 1.0;
    bp.max_bn2_ceiling = 0.95;
    CHECK(wubu_guard_policy_add_radial(&bp, rail_radius > 0.0 ? rail_radius : 1e-9,
                                       WUBU_GUARD_BLOCK) == 0,
          "live block rail added");
    rc = wubu_nemo_generate_guarded(&m, &bp, live_prompt, 8u, 0.75, 0.90,
                                    42ULL, out, sizeof(out), &tps, &dec, &rep);
    CHECK(rc == 0, "live blocked generation completes");
    CHECK(dec.action == WUBU_GUARD_BLOCK, "live decision is block");
    CHECK(rep.blocked == 1u, "live report counts block");
    CHECK(strcmp(out, live_prompt) == 0, "live block emits prompt only");
    gm->live_guard_blocked = (int)rep.blocked;

    wubu_free(&m);
}

int main(int argc, char **argv)
{
    (void)argc;
    (void)argv;
    GateMetrics gm;
    memset(&gm, 0, sizeof(gm));

    test_guardrails(&gm);
    test_switchyard(&gm);
    test_lens(&gm);
    test_trace(&gm);
    test_eval(&gm);
    test_live_guarded(&gm);

    CHECK(gm.planted_rejected == 3, "all three planted fixtures rejected");
    gm.all_finite = isfinite(gm.lens_bn2) && isfinite(gm.lens_entropy) &&
                    isfinite(gm.lens_effective_rank);

    printf("[metric] guard allowed=%d blocked=%d rewritten=%d | switch routed=%d "
           "overbudget=%d | lens bn2=%.6f H=%.6f rank=%.6f | trace clusters=%d "
           "dominant_ok=%d | eval total=%d passed=%d failed=%d gaps=%d | "
           "live_guard block=%d rewrite=%d | planted_rejected=%d\n",
           gm.guard_allowed, gm.guard_blocked, gm.guard_rewritten,
           gm.switch_routed, gm.switch_overbudget,
           gm.lens_bn2, gm.lens_entropy, gm.lens_effective_rank,
           gm.trace_clusters, gm.trace_dominant_ok,
           gm.eval_total, gm.eval_passed, gm.eval_failed, gm.author_gaps,
           gm.live_guard_blocked, gm.live_guard_rewritten, gm.planted_rejected);
    printf("[summary] pass=%d fail=%d total=%d\n", g_pass, g_fail, g_pass + g_fail);
    printf("NEMO_GUARD_EVAL_GATE_JSON {\"schema\":\"wubu.nemo_guard_eval_gate/1\","
           "\"passed\":%d,\"failed\":%d,\"guard_allowed\":%d,\"guard_blocked\":%d,"
           "\"guard_rewritten\":%d,\"switch_routed\":%d,\"switch_overbudget\":%d,"
           "\"lens_json_ok\":%d,\"lens_bn2\":%.9g,\"lens_entropy\":%.9g,"
           "\"lens_effective_rank\":%.9g,\"trace_clusters\":%d,"
           "\"trace_dominant_ok\":%d,\"eval_total\":%d,\"eval_passed\":%d,"
           "\"eval_failed\":%d,\"author_gaps\":%d,\"live_guard_blocked\":%d,"
           "\"live_guard_rewritten\":%d,\"planted_fixtures_rejected\":%d,"
           "\"finite\":%d}\n",
           g_pass, g_fail, gm.guard_allowed, gm.guard_blocked, gm.guard_rewritten,
           gm.switch_routed, gm.switch_overbudget, gm.lens_json_ok,
           gm.lens_bn2, gm.lens_entropy, gm.lens_effective_rank,
           gm.trace_clusters, gm.trace_dominant_ok,
           gm.eval_total, gm.eval_passed, gm.eval_failed, gm.author_gaps,
           gm.live_guard_blocked, gm.live_guard_rewritten, gm.planted_rejected,
           gm.all_finite ? 1 : 0);
    return (g_fail == 0) ? 0 : 1;
}
