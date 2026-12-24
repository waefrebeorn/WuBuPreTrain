#include "wubu_plato_key.h"
#include <math.h>

double wubu_golden_curvature(int level_idx)
{
    return pow(WUBU_PHI, (double)(level_idx - 2));
}

double wubu_golden_scale(int level_idx)
{
    double c = wubu_golden_curvature(level_idx);
    return 1.0 / sqrt(c);
}

WuBuScaleInvariant wubu_invariant_make(int level_idx,
                                       size_t budget_bytes,
                                       size_t active_bytes,
                                       size_t outer_units,
                                       size_t inner_units)
{
    WuBuScaleInvariant inv;
    inv.curvature_c  = wubu_golden_curvature(level_idx);
    inv.scale_s      = wubu_golden_scale(level_idx);
    inv.budget_bytes = budget_bytes;
    inv.active_bytes = active_bytes;
    inv.outer_units  = outer_units;
    inv.inner_units  = inner_units;
    return inv;
}

bool wubu_invariant_check(const WuBuScaleInvariant *inv, double tol)
{
    if (!inv) return false;
    if (!(inv->curvature_c > 0.0) || !(inv->scale_s > 0.0)) return false;
    double prod = inv->curvature_c * inv->scale_s * inv->scale_s;
    if (fabs(prod - 1.0) > tol) return false;
    if (inv->budget_bytes > 0 && inv->active_bytes > inv->budget_bytes) return false;
    return true;
}

int wubu_nest_execute(WuBuNestLevel *lvl,
                      const void *outer_in,
                      void *inner_buf,
                      size_t inner_cap,
                      void *outer_out)
{
    if (!lvl || !lvl->pack || !lvl->step || !lvl->unpack) return -1;
    int rc = lvl->pack(lvl->ctx, outer_in, inner_buf, inner_cap);
    if (rc != 0) return rc;
    rc = lvl->step(lvl->ctx, inner_buf);
    if (rc != 0) return rc;
    rc = lvl->unpack(lvl->ctx, inner_buf, outer_out);
    if (rc != 0) return rc;
    lvl->calls++;
    return 0;
}

const char *wubu_scale_name(WuBuScaleKind kind)
{
    switch (kind) {
        case WUBU_SCALE_REGISTER: return "Level 0: WuBuRegister";
        case WUBU_SCALE_TILING:   return "Level 1: WuBuTiling";
        case WUBU_SCALE_MANIFOLD: return "Level 2: WuBuSpace";
        case WUBU_SCALE_HIVE:     return "Level 3: WuBuHive";
        default:                  return "Unknown";
    }
}
