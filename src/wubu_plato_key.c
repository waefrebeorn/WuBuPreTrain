#include "wubu_plato_key.h"
#include <math.h>
#include <string.h>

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

void wubu_budget_init(WuBuBudgetSet *bs)
{
    if (!bs) return;
    memset(bs, 0, sizeof(*bs));
}

WuBuNamedBudget *wubu_budget_declare(WuBuBudgetSet *bs, const char *name, size_t limit)
{
    if (!bs || !name) return NULL;
    for (int i = 0; i < bs->count; i++) {
        if (strcmp(bs->entries[i].name, name) == 0) {
            bs->entries[i].limit = limit;
            return &bs->entries[i];
        }
    }
    if (bs->count >= WUBU_BUDGET_MAX) return NULL;
    WuBuNamedBudget *b = &bs->entries[bs->count++];
    b->name  = name;
    b->limit = limit;
    b->used  = 0;
    b->peak  = 0;
    b->over  = 0;
    return b;
}

void wubu_budget_charge(WuBuNamedBudget *b, size_t bytes)
{
    if (!b) return;
    b->used += bytes;
    if (b->used > b->peak) b->peak = b->used;
    if (b->limit > 0 && b->used > b->limit) b->over = 1;
}

void wubu_budget_release(WuBuNamedBudget *b, size_t bytes)
{
    if (!b) return;
    if (bytes >= b->used) b->used = 0;
    else b->used -= bytes;
}

bool wubu_budget_any_over(const WuBuBudgetSet *bs)
{
    if (!bs) return false;
    for (int i = 0; i < bs->count; i++) {
        if (bs->entries[i].over) return true;
    }
    return false;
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
