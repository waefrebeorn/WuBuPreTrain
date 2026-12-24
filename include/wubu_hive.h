/*
 * wubu_hive.h -- Level 3: WuBuHive (Stable-Address Substrate + Multi-Worker Compute Hive).
 *
 * Unifies two aspects of WaefreBeorn's WuBuHIVE architecture:
 *   1. Stable-address storage (WuBuHiveStore): linked fixed-capacity blocks +
 *      1-byte skipfield + intrusive freelist. O(1) emit/drop; pointers never move.
 *   2. Multi-worker compute hive (WuBuComputeHive): pthread worker cells hosted
 *      inside a WuBuHiveStore, executing parallel tiled local steps and synchronizing
 *      via deterministic gradient averaging + hyperbolic tangent-space Frechet mean,
 *      with binary checkpoint/resume across arbitrary worker counts W = 1, 2, 4, ...
 */
#ifndef WUBU_HIVE_H
#define WUBU_HIVE_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include "wubu_plato_key.h"

/* ---------------- Part 1: WuBuHiveStore (stable-address block+skipfield+freelist) ---------------- */

typedef struct WuBuHiveBlock {
    unsigned char        *elems;      /* block_cap * elem_size inline storage */
    uint8_t              *skip;       /* 0 = live, 1 = erased/free */
    size_t                cap;
    size_t                bump;       /* high-water mark of never-used slots */
    size_t                live;
    size_t                free_head;  /* SIZE_MAX if freelist empty */
    struct WuBuHiveBlock *next;
} WuBuHiveBlock;

typedef struct {
    size_t         elem_size;
    size_t         block_cap;
    size_t         total_live;
    size_t         num_blocks;
    WuBuHiveBlock *head;
} WuBuHiveStore;

typedef struct {
    WuBuHiveBlock *block;
    size_t         index;
} WuBuHiveIter;

int   wubu_hive_store_init(WuBuHiveStore *h, size_t elem_size, size_t block_cap);
void  wubu_hive_store_destroy(WuBuHiveStore *h);
void *wubu_hive_emit(WuBuHiveStore *h);
int   wubu_hive_drop(WuBuHiveStore *h, void *ptr);
void *wubu_hive_first(const WuBuHiveStore *h, WuBuHiveIter *it);
void *wubu_hive_next(const WuBuHiveStore *h, WuBuHiveIter *it);

/* ---------------- Part 2: WuBuComputeHive (pthread multi-worker swarm) ---------------- */

typedef void (*wubu_hive_worker_fn)(int worker_id,
                                    int num_workers,
                                    void *shared_ctx,
                                    float *local_grad,
                                    size_t n_params,
                                    double *local_loss_out,
                                    size_t *local_samples_out);

typedef struct {
    int            num_workers;
    size_t         n_params;
    WuBuHiveStore  cell_store;     /* Stable-address store of worker cells */
    float         *agg_grad;       /* Deterministically aggregated gradient [n_params] */
    double         last_loss;
    size_t         last_samples;
    uint64_t       sync_rounds;
} WuBuComputeHive;

int  wubu_compute_hive_init(WuBuComputeHive *hive, int num_workers, size_t n_params);
void wubu_compute_hive_destroy(WuBuComputeHive *hive);

/* Run one parallel hive round across num_workers pthreads and deterministically
 * average local gradients in worker order 0..W-1. */
int  wubu_compute_hive_step(WuBuComputeHive *hive,
                            wubu_hive_worker_fn worker_fn,
                            void *shared_ctx,
                            double *out_avg_loss);

/* Hyperbolic tangent-space Frechet aggregation of W points x_0..x_{W-1} in B_c^d:
 *   mean = exp_0( (1/W) * sum_w log_0(x_w) )
 * Strictly preserves ball closure c * ||mean||^2 < 1. */
void wubu_hive_frechet_mean(double c,
                            const double *const *points,
                            int num_points,
                            double *out_mean,
                            size_t d);

/* Binary checkpoint save/load with magic header + FNV-1a checksum. */
int  wubu_hive_checkpoint_save(const char *path,
                               uint32_t space_id,
                               uint64_t step,
                               const float *params,
                               size_t n_params);

int  wubu_hive_checkpoint_load(const char *path,
                               uint32_t *out_space_id,
                               uint64_t *out_step,
                               float *params,
                               size_t n_params);

/* Plato's Key Level-3 context. */
typedef struct {
    WuBuComputeHive    *hive;
    wubu_hive_worker_fn worker_fn;
    void               *shared_ctx;
    double              last_loss;
} WuBuHiveCtx;

WuBuNestLevel wubu_hive_nest_level(WuBuHiveCtx *ctx);

#endif /* WUBU_HIVE_H */
