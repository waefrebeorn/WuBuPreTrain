/*
 * test_wubu_nest_merge.c -- Gate FA: universal WuBu shell nesting merge.
 *
 * Proves on this host (no training):
 *   1. nesting transition R o T preserves c*||x||^2, the conformal factor,
 *      the scale-normalized geodesic distance and c_i * s_i^2 = 1;
 *   2. the geodesic anchor-loss gradient matches finite differences;
 *   3. a tiny end-to-end merge is function-preserving at insert (logits
 *      unchanged), inserts at least one shell, and grows the parameter count;
 *   4. both merge directions (small into large, large into small) run through
 *      the same pad/truncate transition;
 *   5. the nested checkpoint round-trips through wubu_save/wubu_load.
 */
#include "wubu_nest_merge.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static uint8_t *make_anchors(size_t n)
{
    uint8_t *b = (uint8_t *)malloc(n);
    if (!b) return NULL;
    const char *seedtext = "the quick brown fox jumps over the lazy dog 0123456789 ";
    size_t sl = strlen(seedtext);
    for (size_t i = 0u; i < n; i++) b[i] = (uint8_t)seedtext[i % sl];
    return b;
}

int main(void)
{
    int failures = 0;
    double eb = 0.0, ec = 0.0, ed = 0.0, es = 0.0;
    if (wubu_nest_isometry_check(&eb, &ec, &ed, &es) != 0) {
        fprintf(stderr, "[FAIL] isometry check error\n");
        return 1;
    }
    printf("[Gate FA] isometry_bn2_err=%.3e isometry_conf_err=%.3e "
           "isometry_dist_err=%.3e isometry_scale_err=%.3e\n", eb, ec, ed, es);
    if (eb >= 1e-9 || ec >= 1e-9 || ed >= 1e-9 || es >= 1e-9) {
        fprintf(stderr, "[FAIL] isometry invariants exceeded tolerance\n");
        failures++;
    }

    double ge = 0.0;
    if (wubu_nest_gradient_check(&ge) != 0) {
        fprintf(stderr, "[FAIL] gradient check error\n");
        return 1;
    }
    printf("[Gate FA] gradient_max_abs_err=%.3e\n", ge);
    if (ge >= 1e-5) {
        fprintf(stderr, "[FAIL] gradient check exceeded tolerance\n");
        failures++;
    }

    /* Tiny end-to-end merge: tiny receiver, tiny donor. */
    WuBuConfig tcfg = wubu_preset(WUBU_SCALE_TINY);
    WuBuModel rec, don;
    memset(&rec, 0, sizeof(rec));
    memset(&don, 0, sizeof(don));
    if (wubu_init(&rec, &tcfg, 1ULL) != 0 || wubu_init(&don, &tcfg, 7ULL) != 0) {
        fprintf(stderr, "[FAIL] tiny init failed\n");
        return 1;
    }

    size_t alen = 512u;
    uint8_t *anchors = make_anchors(alen);
    if (!anchors) return 1;

    WuBuNestCfg ncfg;
    wubu_nest_default_cfg(&ncfg);
    ncfg.max_anchors = 32u;
    ncfg.anchor_chunk = 32u;
    ncfg.n_chunks = 4u;

    WuBuNestReport rep;
    WuBuModel *donors[1] = { &don };
    if (wubu_nest_merge(&rec, donors, 1u, anchors, alen, &ncfg, &rep) != 0) {
        fprintf(stderr, "[FAIL] tiny merge returned error\n");
        wubu_free(&rec); wubu_free(&don); free(anchors);
        return 1;
    }
    printf("[Gate FA] function_preserved=%d logits_delta=%.3e new_shells=%u "
           "novel=%u fused=%u skipped=%u layers=%u params=%llu->%llu\n",
           rep.function_preserved ? 1 : 0, rep.logits_max_abs_delta,
           rep.new_shells, rep.novel_shells, rep.fused_shells,
           rep.skipped_shells, rec.cfg.n_layers,
           (unsigned long long)rep.params_before,
           (unsigned long long)rep.params_after);
    if (!rep.function_preserved || rep.logits_max_abs_delta > 1e-4) {
        fprintf(stderr, "[FAIL] insert is not function-preserving\n");
        failures++;
    }
    if (rep.new_shells == 0u || rep.params_after <= rep.params_before) {
        fprintf(stderr, "[FAIL] merge inserted no shells\n");
        failures++;
    }
    if (!rep.isometry_ok || !rep.gradient_ok) {
        fprintf(stderr, "[FAIL] report invariant flags failed\n");
        failures++;
    }

    /* Checkpoint round-trip of the nested model. */
    char tmp_path[256];
    snprintf(tmp_path, sizeof(tmp_path), "/tmp/test_wubu_nest_merge_%ld.wubu",
             (long)getpid());
    if (wubu_save(&rec, tmp_path, false) != 0) {
        fprintf(stderr, "[FAIL] save failed\n");
        failures++;
    } else {
        WuBuModel reload;
        memset(&reload, 0, sizeof(reload));
        if (wubu_load(&reload, tmp_path) != 0) {
            fprintf(stderr, "[FAIL] reload failed\n");
            failures++;
        } else if (reload.n_params != rec.n_params ||
                   reload.cfg.n_layers != rec.cfg.n_layers ||
                   memcmp(reload.params, rec.params,
                          rec.n_params * sizeof(float)) != 0) {
            fprintf(stderr, "[FAIL] reloaded params differ\n");
            failures++;
        } else {
            printf("[Gate FA] checkpoint_roundtrip=ok params=%zu layers=%u\n",
                   reload.n_params, reload.cfg.n_layers);
        }
        wubu_free(&reload);
        remove(tmp_path);
    }
    wubu_free(&rec);
    wubu_free(&don);

    /* Both directions: small duplicate into larger receiver, and larger donor
     * into small receiver (inverse transition with truncation). */
    WuBuModel r2, d2;
    memset(&r2, 0, sizeof(r2));
    memset(&d2, 0, sizeof(d2));
    WuBuConfig bcfg = wubu_preset(WUBU_SCALE_BASE);
    if (wubu_init(&r2, &bcfg, 3ULL) != 0) {
        fprintf(stderr, "[FAIL] base init failed\n");
        failures++;
    } else {
        WuBuModel dsmall;
        memset(&dsmall, 0, sizeof(dsmall));
        if (wubu_init(&dsmall, &tcfg, 5ULL) != 0) {
            fprintf(stderr, "[FAIL] tiny donor init failed\n");
            failures++;
        } else {
            WuBuModel *ds[1] = { &dsmall };
            WuBuNestReport rr;
            if (wubu_nest_merge(&r2, ds, 1u, anchors, alen, &ncfg, &rr) != 0 ||
                !rr.function_preserved || rr.new_shells == 0u) {
                fprintf(stderr, "[FAIL] small-into-large merge failed\n");
                failures++;
            } else {
                printf("[Gate FA] small_into_large=ok layers=%u new=%u\n",
                       r2.cfg.n_layers, rr.new_shells);
            }
            wubu_free(&dsmall);
        }
    }

    memset(&d2, 0, sizeof(d2));
    if (wubu_init(&d2, &tcfg, 9ULL) != 0) {
        fprintf(stderr, "[FAIL] tiny receiver init failed\n");
        failures++;
    } else if (r2.cfg.n_layers > 0u) {
        WuBuModel *ds[1] = { &r2 };
        WuBuNestReport rr;
        if (wubu_nest_merge(&d2, ds, 1u, anchors, alen, &ncfg, &rr) != 0 ||
            !rr.function_preserved || rr.new_shells == 0u) {
            fprintf(stderr, "[FAIL] large-into-small merge failed\n");
            failures++;
        } else {
            printf("[Gate FA] large_into_small=ok layers=%u new=%u\n",
                   d2.cfg.n_layers, rr.new_shells);
        }
    }
    wubu_free(&r2);
    wubu_free(&d2);
    free(anchors);

    if (failures == 0) {
        printf("[Gate FA] PASS\n");
        return 0;
    }
    printf("[Gate FA] FAIL (%d)\n", failures);
    return 1;
}
