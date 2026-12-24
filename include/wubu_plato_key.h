/*
 * wubu_plato_key.h -- Plato's Key: Unified 4-Scale Nesting Abstraction.
 *
 * ~ WuBu ~ is a philosophy of nested and analogous data transformation.
 * Every compute scale obeys the same structural morphism:
 *
 *     y = T_up( F_local( T_down(x) ) )
 *
 * where:
 *   - T_down (pack/embed)  maps an outer representation into a bounded inner cell
 *   - F_local (step)       transforms inside the inner cell's budget/manifold
 *   - T_up (unpack/lift)   lifts/accumulates back to the outer scale
 *   - Invariant (c_i, s_i) satisfies c_i * s_i^2 = 1 and active_bytes <= budget_bytes
 *
 * Four instantiations of this exact same interface:
 *   Level 0: WuBuRegister  (4x f16 / 8x int8 lanes inside uint64_t registers)
 *   Level 1: WuBuTiling    (Z-order / row-major tiles bounded by scratch RAM budget)
 *   Level 2: WuBuSpace     (phi-scaled nested Poincare balls B_{c_i}^{d_i})
 *   Level 3: WuBuHive      (stable-address block+skipfield hive + multi-worker swarm)
 */
#ifndef WUBU_PLATO_KEY_H
#define WUBU_PLATO_KEY_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#define WUBU_PHI 1.618033988749894848204586834365638118

typedef enum {
    WUBU_SCALE_REGISTER = 0,
    WUBU_SCALE_TILING   = 1,
    WUBU_SCALE_MANIFOLD = 2,
    WUBU_SCALE_HIVE     = 3
} WuBuScaleKind;

typedef struct {
    double curvature_c;    /* Manifold/scale curvature c_i (> 0) */
    double scale_s;        /* Characteristic scale s_i = 1 / sqrt(c_i) */
    size_t budget_bytes;   /* Hard memory budget for inner working set */
    size_t active_bytes;   /* Actual peak bytes used by inner working set */
    size_t outer_units;    /* Elements/dims/tasks at outer scale */
    size_t inner_units;    /* Elements/dims/tasks per inner cell */
} WuBuScaleInvariant;

typedef int (*wubu_pack_fn)(void *ctx, const void *outer_in, void *inner_buf, size_t inner_cap);
typedef int (*wubu_step_fn)(void *ctx, void *inner_buf);
typedef int (*wubu_unpack_fn)(void *ctx, const void *inner_buf, void *outer_out);

typedef struct WuBuNestLevel {
    const char           *name;
    WuBuScaleKind         scale;
    WuBuScaleInvariant    inv;
    void                 *ctx;
    wubu_pack_fn          pack;     /* T_down */
    wubu_step_fn          step;     /* F_local */
    wubu_unpack_fn        unpack;   /* T_up */
    uint64_t              calls;
    struct WuBuNestLevel *child;    /* Optional nested inner scale */
} WuBuNestLevel;

/* Golden-ratio curvature c_i = phi^(level_idx - 2) and scale s_i = 1 / sqrt(c_i). */
double wubu_golden_curvature(int level_idx);
double wubu_golden_scale(int level_idx);

/* Initialize a scale invariant with c_i * s_i^2 = 1. */
WuBuScaleInvariant wubu_invariant_make(int level_idx,
                                       size_t budget_bytes,
                                       size_t active_bytes,
                                       size_t outer_units,
                                       size_t inner_units);

/* Verify c_i * s_i^2 == 1 (within tol) and active_bytes <= budget_bytes. */
bool wubu_invariant_check(const WuBuScaleInvariant *inv, double tol);

/* Execute y = T_up( F_local( T_down(x) ) ) on one Plato's Key level. */
int wubu_nest_execute(WuBuNestLevel *lvl,
                      const void *outer_in,
                      void *inner_buf,
                      size_t inner_cap,
                      void *outer_out);

/* Human-readable scale name. */
const char *wubu_scale_name(WuBuScaleKind kind);

#endif /* WUBU_PLATO_KEY_H */
