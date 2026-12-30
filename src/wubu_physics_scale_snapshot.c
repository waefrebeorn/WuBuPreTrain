/*
 * wubu_physics_scale_snapshot.c -- Whole-model snapshot and restore.
 */
#include "wubu_physics_scale_internal.h"
#include <stdlib.h>
#include <string.h>

/* =====================================================================
 * Model snapshot / restore
 * ===================================================================== */

int wubu_model_snapshot_alloc(WuBuModel *snap, const WuBuModel *src)
{
    if (!snap || !src || !src->params) return -1;
    memset(snap, 0, sizeof(*snap));
    WuBuConfig cfg = src->cfg;
    if (wubu_init(snap, &cfg, 1ULL) != 0) return -2;
    memcpy(snap->params, src->params, src->n_params * sizeof(float));
    if (snap->n_params != src->n_params) { wubu_free(snap); return -3; }
    if (src->opt_m && src->opt_v) {
        snap->opt_m = (float *)malloc(src->n_params * sizeof(float));
        snap->opt_v = (float *)malloc(src->n_params * sizeof(float));
        if (!snap->opt_m || !snap->opt_v) { wubu_free(snap); return -4; }
        memcpy(snap->opt_m, src->opt_m, src->n_params * sizeof(float));
        memcpy(snap->opt_v, src->opt_v, src->n_params * sizeof(float));
    }
    if (src->opt_muon) {
        snap->opt_muon = (float *)malloc(src->n_params * sizeof(float));
        if (!snap->opt_muon) { wubu_free(snap); return -4; }
        memcpy(snap->opt_muon, src->opt_muon, src->n_params * sizeof(float));
    }
    if (src->ema_params) {
        snap->ema_params = (float *)malloc(src->n_params * sizeof(float));
        if (!snap->ema_params) { wubu_free(snap); return -4; }
        memcpy(snap->ema_params, src->ema_params, src->n_params * sizeof(float));
    }
    scale_copy_meta(snap, src);
    return 0;
}

void wubu_model_snapshot_free(WuBuModel *snap)
{
    if (!snap) return;
    wubu_free(snap);
}
