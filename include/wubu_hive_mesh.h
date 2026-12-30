/*
 * wubu_hive_mesh.h -- Elastic WuBuHive P2P Mesh, Distributed Hyperbolic Sync
 * and Speculative Decoding primitives.
 *
 * Self-contained C11 component providing:
 *   - P2P peer topology with ring/tree layout, epoch fencing and FNV-1a hash
 *   - asynchronous ring/tree all-reduce over tangent-space gradients
 *   - Einstein midpoint aggregation of Poincare-ball worker models
 *   - Byzantine-resilient trimmed-mean / Krum worker filtering with prefilter
 *   - straggler-aware elastic worker membership with mid-step join/leave
 *   - top-k quantized sparse gradient compression with error feedback
 *   - multi-token speculative draft-verify tree with exact rejection sampling
 *   - lock-free SPSC ring, MPSC bounded queue and work-stealing deque pool
 *
 * Every manifold value, tolerance, topology parameter and algorithm size is
 * supplied through WuBuMeshConfig or per-call arguments; no manifold constants
 * or hyperparameters are compiled into this module.
 */
#ifndef WUBU_HIVE_MESH_H
#define WUBU_HIVE_MESH_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdatomic.h>

/* ------------------------------------------------------------------------- *
 * Configuration
 * ------------------------------------------------------------------------- */

typedef struct {
    uint32_t world_size;              /* number of mesh peers (>= 1)                 */
    uint32_t dim;                     /* manifold/gradient dimension (>= 1)          */
    double   curvature;               /* Poincare ball curvature ( > 0 )             */
    double   max_norm_ratio;          /* interior bound sqrt(c)*||x|| in (0, 1)      */
    double   eps;                     /* numerical floor ( > 0 )                     */
    uint32_t tree_fanout;             /* tree all-reduce fanout (>= 2)               */
    uint32_t n_byzantine;             /* assumed Byzantine workers for Krum          */
    uint64_t max_staleness;           /* max tolerated async version lag             */
    double   staleness_decay;         /* async weight decay in (0, 1]                */
    double   straggler_weight_floor;  /* floor weight factor in (0, 1]               */
    uint32_t trim_k;                  /* per-tail coordinate trim count              */
    double   outlier_sigma;           /* norm outlier threshold in std units, 0=off  */
    uint32_t quant_buckets;           /* symmetric quantization levels, 0=exact      */
    uint32_t draft_branch;            /* speculative draft tree branch factor        */
    uint32_t draft_depth;             /* speculative draft depth                     */
    uint32_t queue_capacity;          /* batch queue capacity (power of two)         */
} WuBuMeshConfig;

int wubu_mesh_config_validate(const WuBuMeshConfig *cfg);

/* ------------------------------------------------------------------------- *
 * P2P topology
 * ------------------------------------------------------------------------- */

typedef enum {
    WUBU_MESH_PEER_UNKNOWN = 0,
    WUBU_MESH_PEER_ALIVE = 1,
    WUBU_MESH_PEER_STRAGGLER = 2,
    WUBU_MESH_PEER_LEFT = 3
} WuBuMeshPeerState;

typedef struct {
    int               rank;
    uint64_t          epoch;
    uint64_t          last_seen_ns;
    double            latency_ms;
    WuBuMeshPeerState state;
} WuBuMeshPeer;

typedef struct {
    uint32_t      capacity;
    uint32_t      count;
    uint64_t      epoch;
    WuBuMeshPeer *peers;
} WuBuMeshTopology;

int      wubu_mesh_topology_init(WuBuMeshTopology *topo, uint32_t capacity);
void     wubu_mesh_topology_destroy(WuBuMeshTopology *topo);
int      wubu_mesh_topology_join(WuBuMeshTopology *topo, int rank,
                                 uint64_t now_ns, uint64_t *out_epoch);
int      wubu_mesh_topology_leave(WuBuMeshTopology *topo, int rank, uint64_t epoch);
int      wubu_mesh_topology_heartbeat(WuBuMeshTopology *topo, int rank,
                                      uint64_t now_ns, double latency_ms,
                                      uint64_t epoch);
uint64_t wubu_mesh_topology_hash(const WuBuMeshTopology *topo);
int      wubu_mesh_ring_neighbors(uint32_t world_size, uint32_t rank,
                                  uint32_t *out_prev, uint32_t *out_next);
int      wubu_mesh_tree_layout(uint32_t world_size, uint32_t fanout, uint32_t rank,
                               int *out_parent,
                               uint32_t *out_children, uint32_t child_cap,
                               uint32_t *out_n_children);

/* ------------------------------------------------------------------------- *
 * Hyperbolic geometry (Poincare ball B_c^d, Klein Einstein midpoint)
 * ------------------------------------------------------------------------- */

int    wubu_mesh_staleness_weight(const WuBuMeshConfig *cfg, uint64_t staleness,
                                  double *out_weight);
int    wubu_mesh_log_map(const double *base, const double *point, uint32_t dim,
                         const WuBuMeshConfig *cfg, double *out_tangent);
int    wubu_mesh_exp_map(const double *base, const double *tangent, uint32_t dim,
                         const WuBuMeshConfig *cfg, double *out_point);
int    wubu_mesh_ball_clip(double *x, uint32_t dim, const WuBuMeshConfig *cfg);
int    wubu_mesh_einstein_midpoint(const double *points, const double *weights,
                                   uint32_t n_points, uint32_t dim,
                                   const WuBuMeshConfig *cfg, double *out_mean);

/* ------------------------------------------------------------------------- *
 * Distributed synchronous / asynchronous all-reduce
 * ------------------------------------------------------------------------- */

typedef struct {
    uint64_t rounds;
    uint64_t chunks;
    uint64_t bytes_sent;
    uint64_t bytes_recv;
    uint64_t stale_workers;
    double   max_staleness_weight;
    double   mean_staleness_weight;
    double   residual;
} WuBuMeshAllReduceStats;

int wubu_mesh_ring_allreduce_tangent(const double *tangent_matrix,
                                     const uint64_t *staleness,
                                     uint32_t n_workers, uint32_t dim,
                                     const WuBuMeshConfig *cfg,
                                     uint32_t round,
                                     double *out_mean,
                                     WuBuMeshAllReduceStats *stats);

int wubu_mesh_tree_allreduce_tangent(const double *tangent_matrix,
                                     const uint64_t *staleness,
                                     uint32_t n_workers, uint32_t dim,
                                     const WuBuMeshConfig *cfg,
                                     uint32_t round,
                                     double *out_mean,
                                     WuBuMeshAllReduceStats *stats);

int wubu_mesh_tree_einstein_allreduce(const double *ball_points,
                                      const double *weights,
                                      uint32_t n_workers, uint32_t dim,
                                      const WuBuMeshConfig *cfg,
                                      double *out_mean,
                                      uint32_t *out_merges);

/* ------------------------------------------------------------------------- *
 * Byzantine-resilient aggregation
 * ------------------------------------------------------------------------- */

typedef struct {
    uint32_t n_inputs;
    uint32_t n_outliers;
    uint32_t n_krum;
    uint32_t n_used;
    uint32_t trimmed_coords;
    uint32_t median_fallback;
    double   max_norm;
    double   median_norm;
} WuBuMeshByzantineStats;

int wubu_mesh_coordinate_median(const double *matrix, uint32_t n_workers,
                                uint32_t dim, double *out);
int wubu_mesh_trimmed_mean(const double *matrix, uint32_t n_workers,
                           uint32_t dim, uint32_t trim_k, double *out);
int wubu_mesh_krum_select(const double *matrix, uint32_t n_workers,
                          uint32_t dim, uint32_t n_byzantine,
                          uint8_t *out_mask, uint32_t *out_selected);
int wubu_mesh_norm_prefilter(const double *matrix, uint32_t n_workers,
                             uint32_t dim, double sigma_tol, uint8_t *out_mask);
int wubu_mesh_byzantine_aggregate(const double *matrix, uint32_t n_workers,
                                  uint32_t dim, const WuBuMeshConfig *cfg,
                                  double *out_mean,
                                  WuBuMeshByzantineStats *stats);

/* ------------------------------------------------------------------------- *
 * Elastic worker membership and straggler-aware aggregation
 * ------------------------------------------------------------------------- */

typedef enum {
    WUBU_MESH_WORKER_ABSENT = 0,
    WUBU_MESH_WORKER_ACTIVE = 1,
    WUBU_MESH_WORKER_STRAGGLER = 2,
    WUBU_MESH_WORKER_JOINING = 3,
    WUBU_MESH_WORKER_LEAVING = 4
} WuBuMeshWorkerState;

typedef struct {
    int                worker_id;
    WuBuMeshWorkerState state;
    uint64_t           joined_round;
    uint64_t           last_heartbeat_ns;
    uint64_t           staleness;
    uint32_t           contributions;
    double             base_weight;
    double             effective_weight;
} WuBuMeshWorkerSlot;

typedef struct {
    WuBuMeshWorkerSlot *slots;
    uint32_t            capacity;
    uint32_t            active;
    uint64_t            round;
    uint64_t            total_joins;
    uint64_t            total_leaves;
    uint64_t            total_stragglers;
} WuBuMeshWorkerTable;

typedef struct {
    uint32_t active_workers;
    uint32_t used_workers;
    uint32_t joining_skipped;
    uint32_t leaving_excluded;
    uint32_t stragglers;
    double   effective_workers;   /* Kish effective sample size (sum w)^2/sum w^2 */
    double   mean_weight;
} WuBuMeshElasticStats;

int      wubu_mesh_workers_init(WuBuMeshWorkerTable *wt, uint32_t capacity);
void     wubu_mesh_workers_destroy(WuBuMeshWorkerTable *wt);
int      wubu_mesh_worker_join(WuBuMeshWorkerTable *wt, int worker_id,
                               uint64_t round, double base_weight);
int      wubu_mesh_worker_leave(WuBuMeshWorkerTable *wt, int worker_id);
int      wubu_mesh_worker_heartbeat(WuBuMeshWorkerTable *wt, int worker_id,
                                    uint64_t now_ns, uint64_t staleness);
uint32_t wubu_mesh_workers_mark_stragglers(WuBuMeshWorkerTable *wt,
                                           uint64_t now_ns, uint64_t timeout_ns);
int      wubu_mesh_elastic_aggregate(WuBuMeshWorkerTable *wt,
                                     const double *matrix, uint32_t dim,
                                     const WuBuMeshConfig *cfg,
                                     uint64_t round, uint64_t now_ns,
                                     uint64_t timeout_ns,
                                     double *out_mean,
                                     WuBuMeshElasticStats *stats);

/* ------------------------------------------------------------------------- *
 * Quantized top-k sparse gradient compression with error feedback
 * ------------------------------------------------------------------------- */

typedef struct {
    uint32_t  dim;
    uint32_t  quant_buckets;
    double    eps;
    double   *residual;
    uint64_t  rounds;
    double    residual_energy;
} WuBuMeshCompressor;

typedef struct {
    uint64_t rounds;
    uint64_t total_values;
    uint64_t emitted_nnz;
    uint64_t bytes_raw;
    uint64_t bytes_compressed;
    double   sparsity;
    double   compression_ratio;
    double   residual_energy;
} WuBuMeshCompressStats;

int  wubu_mesh_compressor_init(WuBuMeshCompressor *comp, uint32_t dim,
                               uint32_t quant_buckets,
                               const WuBuMeshConfig *cfg);
void wubu_mesh_compressor_destroy(WuBuMeshCompressor *comp);
int  wubu_mesh_topk_select(const double *vec, uint32_t dim, uint32_t top_k,
                           uint32_t *out_idx, uint32_t *out_nnz);
int  wubu_mesh_compress_topk(WuBuMeshCompressor *comp, const double *grad,
                             uint32_t dim, uint32_t top_k,
                             uint32_t *out_idx, double *out_val,
                             uint32_t *out_nnz,
                             WuBuMeshCompressStats *stats);
int  wubu_mesh_decompress_topk(const uint32_t *idx, const double *val,
                               uint32_t nnz, uint32_t dim, double *out_grad);

/* ------------------------------------------------------------------------- *
 * Speculative decoding: multi-token draft-verify tree
 * ------------------------------------------------------------------------- */

typedef struct {
    uint64_t state;
} WuBuMeshRng;

typedef struct {
    uint32_t parent;       /* node index, UINT32_MAX for the root                */
    uint32_t token;
    uint32_t depth;
    double   draft_prob;   /* conditional q(token | parent context)              */
    double   target_prob;  /* conditional p(token | parent context)              */
} WuBuMeshSpecNode;

typedef struct {
    WuBuMeshSpecNode *nodes;
    uint32_t          capacity;
    uint32_t          count;
    uint32_t          branch;
    uint32_t          depth;
} WuBuMeshSpecTree;

typedef struct {
    uint64_t rounds;
    uint64_t verified_nodes;
    uint64_t accepted_nodes;
    uint64_t rejected_rounds;
    uint64_t bonus_tokens;
    uint64_t emitted_tokens;
    double   acceptance_rate;
    double   expected_tokens_per_round;
} WuBuMeshSpecStats;

void   wubu_mesh_rng_seed(WuBuMeshRng *rng, uint64_t seed);
double wubu_mesh_rng_uniform(WuBuMeshRng *rng);
int    wubu_mesh_spec_sample_distribution(const double *probs, uint32_t n,
                                          WuBuMeshRng *rng, uint32_t *out_index);
double wubu_mesh_spec_accept_prob(double target_prob, double draft_prob);
int    wubu_mesh_spec_tree_init(WuBuMeshSpecTree *tree, uint32_t capacity,
                                uint32_t branch, uint32_t depth);
void   wubu_mesh_spec_tree_destroy(WuBuMeshSpecTree *tree);
void   wubu_mesh_spec_tree_reset(WuBuMeshSpecTree *tree);
int    wubu_mesh_spec_tree_add_node(WuBuMeshSpecTree *tree, uint32_t parent,
                                    uint32_t token, double draft_prob,
                                    double target_prob);
int    wubu_mesh_spec_verify_tree(const WuBuMeshSpecTree *tree, uint32_t root,
                                  WuBuMeshRng *rng, double eps,
                                  const double *bonus_probs, uint32_t bonus_vocab,
                                  uint32_t *out_tokens, uint32_t out_cap,
                                  uint32_t *out_len, WuBuMeshSpecStats *stats);

/* Deterministic in-file oracle suite: boundary sweeps, differential oracles and
 * fuzz corpus. Returns 0 iff every check passes. */
int    wubu_mesh_self_test(void);

/* ------------------------------------------------------------------------- *
 * Lock-free SPSC ring, MPSC bounded queue and work-stealing deque pool
 * ------------------------------------------------------------------------- */

#define WUBU_MESH_BATCH_TOKENS 8u

typedef struct {
    uint64_t seq;
    uint32_t worker;
    uint32_t n_tokens;
    uint32_t tokens[WUBU_MESH_BATCH_TOKENS];
} WuBuMeshBatch;

typedef struct {
    WuBuMeshBatch *slots;
    uint32_t       capacity;
    uint32_t       mask;
    _Atomic uint64_t head;
    _Atomic uint64_t tail;
} WuBuMeshSpscRing;

int      wubu_mesh_spsc_init(WuBuMeshSpscRing *ring, uint32_t capacity);
void     wubu_mesh_spsc_destroy(WuBuMeshSpscRing *ring);
bool     wubu_mesh_spsc_push(WuBuMeshSpscRing *ring, const WuBuMeshBatch *batch);
bool     wubu_mesh_spsc_pop(WuBuMeshSpscRing *ring, WuBuMeshBatch *out);
uint32_t wubu_mesh_spsc_count(const WuBuMeshSpscRing *ring);

typedef struct {
    _Atomic uint64_t seq;
    WuBuMeshBatch    batch;
} WuBuMeshMpscCell;

typedef struct {
    WuBuMeshMpscCell *cells;
    uint32_t          capacity;
    uint32_t          mask;
    _Atomic uint64_t  enqueue_pos;
    _Atomic uint64_t  dequeue_pos;
} WuBuMeshMpscQueue;

int  wubu_mesh_mpsc_init(WuBuMeshMpscQueue *queue, uint32_t capacity);
void wubu_mesh_mpsc_destroy(WuBuMeshMpscQueue *queue);
bool wubu_mesh_mpsc_push(WuBuMeshMpscQueue *queue, const WuBuMeshBatch *batch);
bool wubu_mesh_mpsc_pop(WuBuMeshMpscQueue *queue, WuBuMeshBatch *out);
uint32_t wubu_mesh_mpsc_count(const WuBuMeshMpscQueue *queue);

typedef struct {
    _Atomic(WuBuMeshBatch *) *buf;
    uint32_t                  capacity;
    uint32_t                  mask;
    _Atomic int64_t           top;
    _Atomic int64_t           bottom;
} WuBuMeshWorkStealingDeque;

typedef struct {
    uint32_t                    n_workers;
    WuBuMeshWorkStealingDeque  *deques;
    _Atomic uint32_t            rr_cursor;
} WuBuMeshWorkStealingPool;

int  wubu_mesh_ws_init(WuBuMeshWorkStealingDeque *deque, uint32_t capacity);
void wubu_mesh_ws_destroy(WuBuMeshWorkStealingDeque *deque);
bool wubu_mesh_ws_push(WuBuMeshWorkStealingDeque *deque, WuBuMeshBatch *batch);
WuBuMeshBatch *wubu_mesh_ws_pop(WuBuMeshWorkStealingDeque *deque);
WuBuMeshBatch *wubu_mesh_ws_steal(WuBuMeshWorkStealingDeque *deque);
uint32_t wubu_mesh_ws_pending(const WuBuMeshWorkStealingDeque *deque);

int  wubu_mesh_ws_pool_init(WuBuMeshWorkStealingPool *pool, uint32_t n_workers,
                            uint32_t capacity);
void wubu_mesh_ws_pool_destroy(WuBuMeshWorkStealingPool *pool);
int  wubu_mesh_ws_pool_push(WuBuMeshWorkStealingPool *pool, uint32_t worker,
                            WuBuMeshBatch *batch);
WuBuMeshBatch *wubu_mesh_ws_pool_pop(WuBuMeshWorkStealingPool *pool,
                                    uint32_t worker);
WuBuMeshBatch *wubu_mesh_ws_pool_steal(WuBuMeshWorkStealingPool *pool,
                                       uint32_t worker);
uint32_t wubu_mesh_ws_pool_pending(const WuBuMeshWorkStealingPool *pool);

/* ------------------------------------------------------------------------- *
 * Single-entry live runtime hook
 *
 * Loads a real .wubu checkpoint, builds one deterministic worker replica per
 * mesh rank from the checkpoint parameter slice, runs ring/tree tangent
 * all-reduce and an Einstein-midpoint sync, and (optionally) writes the
 * synced slice into a new checkpoint and verifies the reload.
 * ------------------------------------------------------------------------- */

typedef struct {
    WuBuMeshConfig mesh;       /* mesh policy; mesh.dim = synced slice length    */
    uint32_t       slice_offset; /* flat parameter element offset into ckpt      */
    uint32_t       rounds;       /* all-reduce rounds (0 => 1)                   */
    uint64_t       seed;         /* deterministic worker perturbation seed       */
    double         perturbation; /* deterministic per-worker offset magnitude    */
} WuBuMeshRuntimeCfg;

typedef struct {
    uint32_t world_size;
    uint32_t dim;
    uint32_t rounds;
    uint64_t bytes_sent;
    uint64_t bytes_recv;
    uint64_t stale_workers;
    uint32_t einstein_merges;
    double   ring_vs_tree_max_err;
    double   ring_vs_reference_max_err;
    double   mean_staleness_weight;
    double   max_bn2;
    bool     einstein_finite;
    bool     wrote_checkpoint;
    bool     reload_verified;
} WuBuMeshRuntimeReport;

int wubu_mesh_runtime_hook(const char *ckpt_path,
                           const char *out_ckpt_path,
                           const WuBuMeshRuntimeCfg *cfg,
                           WuBuMeshRuntimeReport *out);

#endif /* WUBU_HIVE_MESH_H */