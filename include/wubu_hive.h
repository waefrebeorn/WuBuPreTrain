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
    size_t         max_block_cap;   /* geometric growth ceiling (0 => block_cap, no growth) */
    size_t         next_cap;        /* capacity handed to the next new block */
    size_t         total_live;
    size_t         num_blocks;
    WuBuHiveBlock *head;
    WuBuHiveBlock **order;          /* blocks sorted by (uintptr_t)elems, fast index only */
    size_t         order_len;
    size_t         order_cap;
    bool           fast;            /* sorted block index + binary-search drop/scan */
} WuBuHiveStore;

typedef struct {
    WuBuHiveBlock *block;
    size_t         index;
} WuBuHiveIter;

typedef void (*wubu_hive_elem_fn)(void *elem, void *ctx);

int      wubu_hive_store_init(WuBuHiveStore *h, size_t elem_size, size_t block_cap);
int      wubu_hive_store_init_ex(WuBuHiveStore *h, size_t elem_size, size_t block_cap,
                                 size_t max_block_cap, bool fast);
void     wubu_hive_store_destroy(WuBuHiveStore *h);
void     wubu_hive_clear_with(WuBuHiveStore *h, wubu_hive_elem_fn fn, void *ctx);
int      wubu_hive_validate(const WuBuHiveStore *h);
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
    int            weight_mode;        /* W2500-1908: 0=sum/total_samples, 1=sample-weighted */
    uint64_t       outer_version;      /* W2500-1922: monotonic outer parameter version fence */
    /* Bounded one-step delayed pipeline: launch workers, overlap optimizer update, then wait. */
    bool               launch_pending;
    int                launch_count;
    wubu_hive_worker_fn launch_fn;
    void              *launch_ctx;
    double             launch_t0_ms;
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
int  wubu_compute_hive_init_ex(WuBuComputeHive *hive, int num_workers, size_t n_params,
                               size_t max_block_cap, bool store_fast);
void wubu_compute_hive_destroy(WuBuComputeHive *hive);

/* Elastic O(1) worker join/drop mid-training via WuBuHiveStore freelist/skipfield */
int  wubu_compute_hive_add_worker(WuBuComputeHive *hive);
int  wubu_compute_hive_drop_worker(WuBuComputeHive *hive);

int  wubu_compute_hive_step(WuBuComputeHive *hive,
                            wubu_hive_worker_fn worker_fn,
                            void *shared_ctx,
                            double *out_avg_loss);

/* Split launch/wait for bounded asynchronous training: launch wakes persistent
 * workers and returns immediately; wait blocks for completion and aggregates. */
int  wubu_compute_hive_launch(WuBuComputeHive *hive,
                              wubu_hive_worker_fn worker_fn,
                              void *shared_ctx);
int  wubu_compute_hive_wait(WuBuComputeHive *hive,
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


/* ============================================================================
 * Wave 6C: Hive Reduction, DiLoCo / Local-SGD, Heartbeat & Framed Codec
 * (W2500-1908, 1909, 1913, 1914, 1915, 1921, 1922, 1925, 1930)
 * ============================================================================ */

/* W2500-1908: Sample-count weighted hive reduction mode */
typedef enum {
    WUBU_HIVE_WEIGHT_SUM_AVG = 0,        /* default: sum local_grad / total_samples */
    WUBU_HIVE_WEIGHT_SAMPLE_WEIGHTED = 1 /* multiply each cell's local_grad by local_samples / total_samples */
} WuBuHiveWeightMode;

void     wubu_compute_hive_set_weight_mode(WuBuComputeHive *hive, WuBuHiveWeightMode mode);
uint64_t wubu_compute_hive_outer_version(const WuBuComputeHive *hive);
void     wubu_compute_hive_bump_outer_version(WuBuComputeHive *hive);

/* W2500-1925: Worker heartbeat liveness register check */
int wubu_compute_hive_check_heartbeats(const WuBuComputeHive *hive,
                                       uint64_t max_age_ns,
                                       int *out_stale_workers);

/* W2500-1909: Chunked parameter all-reduce primitive across worker float arrays */
int wubu_hive_allreduce_params_f32(const float *const *worker_params,
                                   int num_workers,
                                   size_t n_params,
                                   size_t chunk_elems,
                                   bool average,
                                   float *out_params);

/* W2500-1913, 1914, 1915, 1921, 1922: DiLoCo / Local-SGD + Outer Nesterov Momentum */
typedef struct {
    size_t   n_params;
    int      sync_every_local_steps;  /* W2500-1913: configurable local SGD stride K */
    double   outer_lr;                /* configurable outer step size */
    double   outer_beta;              /* W2500-1915: configurable outer Nesterov beta */
    uint64_t max_staleness;           /* W2500-1921: max tolerated version lag */
    uint64_t outer_version;           /* W2500-1922: monotonic outer parameter version fence */
    float   *outer_params;            /* outer reference theta_outer [n_params] */
    float   *outer_m;                 /* outer Nesterov momentum buffer [n_params] */
    float   *pseudo_grad;             /* averaged pseudo-gradient [n_params] */
} WuBuDiLoCoState;

int    wubu_diloco_init(WuBuDiLoCoState *ds,
                        const float *init_params,
                        size_t n_params,
                        int sync_every_local_steps,
                        double outer_lr,
                        double outer_beta,
                        uint64_t max_staleness);
void   wubu_diloco_destroy(WuBuDiLoCoState *ds);
double wubu_diloco_staleness_weight(const WuBuDiLoCoState *ds, uint64_t worker_param_version);
bool   wubu_diloco_version_fence(const WuBuDiLoCoState *ds, uint64_t worker_param_version);
int    wubu_diloco_compute_pseudo_grad(WuBuDiLoCoState *ds,
                                       const float *const *worker_local_params,
                                       const uint64_t *worker_param_versions,
                                       int num_workers,
                                       int *out_accepted_workers);
int    wubu_diloco_outer_nesterov_step(WuBuDiLoCoState *ds, float *out_broadcast_params);

/* W2500-1930: Framed TCP hive message codec ([magic, len, type, version] + payload) */
#define WUBU_HIVE_FRAME_MAGIC 0x57424846u /* 'WBHF' */
#define WUBU_HIVE_FRAME_HEADER_BYTES 20u

typedef struct {
    uint32_t magic;
    uint32_t payload_len;
    uint32_t msg_type;
    uint64_t version;
} WuBuHiveFrameHeader;

int wubu_hive_frame_encode(uint32_t msg_type,
                           uint64_t version,
                           const void *payload,
                           uint32_t payload_len,
                           uint32_t max_frame_bytes,
                           uint8_t *out_buf,
                           size_t out_cap,
                           size_t *out_written);

int wubu_hive_frame_decode(const uint8_t *in_buf,
                           size_t in_len,
                           uint32_t max_frame_bytes,
                           WuBuHiveFrameHeader *out_hdr,
                           const uint8_t **out_payload);

#endif /* WUBU_HIVE_H */
