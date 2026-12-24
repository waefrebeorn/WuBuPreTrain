/*
 * wubu_plato_key.h -- Plato's Key v2: Unified 4-Scale Nesting + Named Byte Budgets.
 *
 * Unifies:
 *   - Plato's Key 4-scale morphism: y = T_up( F_local( T_down(x) ) )
 *   - Named byte budgets (aligned with waefrebeorn/WuBuHIVE wb_budget.h)
 *   - Golden-ratio curvature/scale invariants (c_i * s_i^2 = 1)
 */
#ifndef WUBU_PLATO_KEY_H
#define WUBU_PLATO_KEY_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#define WUBU_PHI 1.618033988749894848204586834365638118
#define WUBU_BUDGET_MAX 16

typedef enum {
    WUBU_SCALE_REGISTER = 0,
    WUBU_SCALE_TILING   = 1,
    WUBU_SCALE_MANIFOLD = 2,
    WUBU_SCALE_HIVE     = 3
} WuBuScaleKind;

typedef struct {
    double curvature_c;
    double scale_s;
    size_t budget_bytes;
    size_t active_bytes;
    size_t outer_units;
    size_t inner_units;
} WuBuScaleInvariant;

/* Named byte budget tracker (aligned with WuBuHIVE wb_budget.h) */
typedef struct {
    const char *name;
    size_t      limit;
    size_t      used;
    size_t      peak;
    int         over;
} WuBuNamedBudget;

typedef struct {
    WuBuNamedBudget entries[WUBU_BUDGET_MAX];
    int             count;
} WuBuBudgetSet;

void             wubu_budget_init(WuBuBudgetSet *bs);
WuBuNamedBudget *wubu_budget_declare(WuBuBudgetSet *bs, const char *name, size_t limit);
void             wubu_budget_charge(WuBuNamedBudget *b, size_t bytes);
void             wubu_budget_release(WuBuNamedBudget *b, size_t bytes);
bool             wubu_budget_any_over(const WuBuBudgetSet *bs);

typedef int (*wubu_pack_fn)(void *ctx, const void *outer_in, void *inner_buf, size_t inner_cap);
typedef int (*wubu_step_fn)(void *ctx, void *inner_buf);
typedef int (*wubu_unpack_fn)(void *ctx, const void *inner_buf, void *outer_out);

typedef struct WuBuNestLevel {
    const char           *name;
    WuBuScaleKind         scale;
    WuBuScaleInvariant    inv;
    void                 *ctx;
    wubu_pack_fn          pack;
    wubu_step_fn          step;
    wubu_unpack_fn        unpack;
    uint64_t              calls;
    struct WuBuNestLevel *child;
} WuBuNestLevel;

double wubu_golden_curvature(int level_idx);
double wubu_golden_scale(int level_idx);

WuBuScaleInvariant wubu_invariant_make(int level_idx,
                                       size_t budget_bytes,
                                       size_t active_bytes,
                                       size_t outer_units,
                                       size_t inner_units);

bool wubu_invariant_check(const WuBuScaleInvariant *inv, double tol);

int wubu_nest_execute(WuBuNestLevel *lvl,
                      const void *outer_in,
                      void *inner_buf,
                      size_t inner_cap,
                      void *outer_out);

const char *wubu_scale_name(WuBuScaleKind kind);

#endif /* WUBU_PLATO_KEY_H */
