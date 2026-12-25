/*
 * wubu_hive.h -- Level 3: WuBuHive (Stable-Address Store + Elastic Multi-Worker Swarm).
 *
 * Grounded in waefrebeorn/WuBuHIVE (wb_hive.h / wb_budget.h):
 *   1. WuBuHiveStore: linked fixed-capacity blocks + 1-byte skipfield + freelist +
 *      per-slot generation counters (O(1) emit/drop, stable pointers, zero relocation).
 *   2. WuBuComputeHive: hosts ALL live worker cells directly inside WuBuHiveStore,
 *      supports O(1) elastic mid-training worker drop & join without moving surviving
 *      cells, deterministic ordered gradient aggregation, Einstein midpoint manifold
 *      synchronization, and FNV-1a checksummed binary checkpoint/resume.
 */
#ifndef WUBU_HIVE_H
#define WUBU_HIVE_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include "wubu_plato_key.h"

#define WUBU_HIVE_MAX_WORKERS 64

typedef struct WuBuHiveBlock {
    unsigned char        *elems;
    uint8_t              *skip;
    uint32_t             *gen;        /* per-slot generation counter (wb_hive.h) */
    size_t                cap;
    size_t                bump;
    size_t                live;
    size_t                free_head;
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

int      wubu_hive_store_init(WuBuHiveStore *h, size_t elem_size, size_t block_cap);
void     wubu_hive_store_destroy(WuBuHiveStore *h);
void    *wubu_hive_emit(WuBuHiveStore *h);
int      wubu_hive_drop(WuBuHiveStore *h, void *ptr);
uint32_t wubu_hive_slot_gen(const WuBuHiveStore *h, const void *ptr);
void    *wubu_hive_first(const WuBuHiveStore *h, WuBuHiveIter *it);
void    *wubu_hive_next(const WuBuHiveStore *h, WuBuHiveIter *it);

typedef void (*wubu_hive_worker_fn)(int worker_rank,
                                    int active_workers,
                                    void *shared_ctx,
                                    double *local_grad,
                                    size_t n_params,
                                    double *local_loss_out,
                                    size_t *local_samples_out);

typedef struct {
    int            active_workers;
    int            next_worker_id;
    size_t         n_params;
    WuBuHiveStore  cell_store;     /* Stable-address store hosting all live worker cells */
    double        *agg_grad;       /* Deterministically aggregated gradient [n_params] */
    double         last_loss;
    size_t         last_samples;
    uint64_t       sync_rounds;
    uint64_t       nonfinite_aborts;   /* W2500-1810: worker non-finite grad/loss aborts */
    uint64_t       zero_sample_skips;  /* W2500-1808: workers skipped due to zero samples */
    double         last_step_ms;       /* wall-clock milliseconds for last hive step */
    double         last_grad_norm;     /* W2500-1807: group-level preflight L2 gradient norm */
} WuBuComputeHive;

typedef struct {
    int      active_workers;
    uint64_t sync_rounds;
    uint64_t nonfinite_aborts;
    uint64_t zero_sample_skips;
    double   last_loss;
    double   last_step_ms;
    double   last_grad_norm;
} WuBuHiveStats;

void   wubu_compute_hive_stats(const WuBuComputeHive *hive, WuBuHiveStats *out);
double wubu_compute_hive_grad_norm(const WuBuComputeHive *hive);

int  wubu_compute_hive_init(WuBuComputeHive *hive, int num_workers, size_t n_params);
void wubu_compute_hive_destroy(WuBuComputeHive *hive);

/* Elastic O(1) worker join/drop mid-training via WuBuHiveStore freelist/skipfield */
int  wubu_compute_hive_add_worker(WuBuComputeHive *hive);
int  wubu_compute_hive_drop_worker(WuBuComputeHive *hive);

int  wubu_compute_hive_step(WuBuComputeHive *hive,
                            wubu_hive_worker_fn worker_fn,
                            void *shared_ctx,
                            double *out_avg_loss);

/* Hyperbolic Einstein midpoint aggregation across W worker manifold points */
void wubu_hive_einstein_sync(double c,
                             const double *const *points,
                             const double *weights,
                             int num_points,
                             double *out_mean,
                             size_t d);

int  wubu_hive_checkpoint_save(const char *path,
                               uint32_t space_id,
                               uint64_t step,
                               const double *params,
                               size_t n_params);

int  wubu_hive_checkpoint_load(const char *path,
                               uint32_t *out_space_id,
                               uint64_t *out_step,
                               double *params,
                               size_t n_params);

typedef struct {
    WuBuComputeHive    *hive;
    wubu_hive_worker_fn worker_fn;
    void               *shared_ctx;
    double              last_loss;
} WuBuHiveCtx;

WuBuNestLevel wubu_hive_nest_level(WuBuHiveCtx *ctx);

/* Distributed multi-node WuBuHive (WuBu) over POSIX TCP */
typedef struct {
    int      rank;
    int      world_size;
    int      listen_fd;
    int     *peer_fds;      /* rank 0: array of world_size fds (peer_fds[r] for r=1..world-1); rank>0: peer_fds[0] is fd to rank 0 */
    uint64_t sync_rounds;
    uint64_t bytes_sent;
    uint64_t bytes_recv;
} WuBuDistHive;

int  wubu_dist_hive_init(WuBuDistHive *dh, int rank, int world_size, const char *peers_csv);
void wubu_dist_hive_destroy(WuBuDistHive *dh);
int  wubu_dist_hive_allreduce_f64(WuBuDistHive *dh, double *buf, size_t n_elems, bool average);
int  wubu_dist_hive_bcast_f32(WuBuDistHive *dh, float *buf, size_t n_elems);

#endif /* WUBU_HIVE_H */
