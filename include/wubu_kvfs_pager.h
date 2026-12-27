/*
 * wubu_kvfs_pager.h -- Hierarchical Hyperbolic KVFS Pager for 1M-Context /
 *                      512K-Output streaming attention state.
 *
 * A self-contained, filesystem-backed hyperbolic KV page manager that covers
 * 35 W2500 long-context/memory improvements (see docs/WAVE7C_KVFS_PAGER.md):
 *
 *   - Hierarchical Poincare-ball landmark index with O(log N) needle descent
 *   - Asymmetric INT4 / INT8 / FP16 page quantization with per-page curvature
 *     scale (conformal factor from the landmark radius)
 *   - Heavy-hitter + recency + hyperbolic-centrality + position-aware eviction
 *   - Zero-copy mmap / aligned pread prefetch ring with hugepage hints and
 *     mincore warm-cache detection
 *   - Castagnoli CRC32C page integrity (header checksum + payload trailer)
 *   - Crash-safe atomic page journal (pending -> payload fsync -> rename ->
 *     dir fsync -> commit)
 *   - 1M-token synthetic needle-in-a-haystack benchmark and 512K generated
 *     output ring
 *
 * All manifold constants and policy hyperparameters are config driven.
 * No version numbers are embedded in any symbol, file or format identifier.
 */
#ifndef WUBU_KVFS_PAGER_H
#define WUBU_KVFS_PAGER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define WUBU_KVFS_PAGER_PATH_MAX 512u
#define WUBU_KVFS_PAGER_MAX_CTX  1048576u
#define WUBU_KVFS_PAGER_MAX_GEN  524288u
#define WUBU_KVFS_PAGER_MAGIC    "WKVFPAGR"

typedef enum {
    WUBU_KVFS_PAGER_QUANT_INT4 = 0,
    WUBU_KVFS_PAGER_QUANT_INT8 = 1,
    WUBU_KVFS_PAGER_QUANT_FP16 = 2
} WuBuKVFSPagerQuantMode;

typedef struct {
    char     dir_path[WUBU_KVFS_PAGER_PATH_MAX];
    uint32_t n_layers;
    uint32_t d_model;
    uint32_t page_tokens;          /* tokens per page file */
    uint32_t max_ctx;              /* up to WUBU_KVFS_PAGER_MAX_CTX */
    uint32_t max_gen;              /* up to WUBU_KVFS_PAGER_MAX_GEN */
    uint32_t ram_page_budget;      /* resident cache / ring slots */
    uint32_t output_ring_slots;    /* bounded generated-token ring capacity */
    uint32_t prefetch_depth;       /* pages prefetched ahead of the ring */
    uint32_t io_align_bytes;       /* aligned pread/mmap scratch alignment */
    uint32_t quant_mode;           /* WuBuKVFSPagerQuantMode */
    uint32_t top_k;                /* default retrieval fan-out */
    uint32_t search_beam;          /* hierarchical descent beam */
    uint32_t index_fanout;         /* landmark tree branching factor */
    double   curvature;            /* Poincare ball curvature c > 0 */
    double   max_norm2_ratio;      /* interior safety ratio in (0, 1) */
    double   curvature_scale_min;  /* per-page curvature scale clamp */
    double   curvature_scale_max;
    double   recency_decay;        /* per-tick recency decay coefficient */
    double   centrality_weight;    /* eviction hyperbolic-centrality weight */
    double   frequency_weight;     /* eviction heavy-hitter weight */
    double   recency_weight;       /* eviction recency weight */
    double   position_weight;      /* eviction position-aware bonus weight */
    double   norm_threshold;       /* weak-slot landmark norm threshold */
    uint64_t span_ticks;           /* slot span expiry age in ticks */
    double   retrieval_recency_weight; /* geodesic-distance recency blend */
    bool     use_mmap;             /* true = zero-copy mmap, false = pread */
    bool     use_hugepage_hint;    /* madvise(MADV_HUGEPAGE) when available */
    bool     journal_enabled;      /* crash-safe atomic page journal */
    bool     sync_on_write;        /* fsync payload + journal + directory */
    bool     recover_on_open;      /* scan directory + recover journal on open */
} WuBuKVFSPagerConfig;

typedef struct {
    char     magic[8];             /* WUBU_KVFS_PAGER_MAGIC */
    uint32_t header_bytes;
    uint32_t layer_id;
    uint32_t page_idx;
    uint32_t token_count;
    uint32_t capacity_tokens;
    uint32_t d_model;
    uint32_t quant_mode;
    uint32_t data_bytes;           /* landmark + K + V bytes */
    uint32_t payload_bytes;        /* data_bytes + CRC32C trailer bytes */
    uint32_t crc32c;               /* Castagnoli CRC32C over data_bytes */
    uint32_t flags;
    float    curvature;
    float    curvature_scale;
    float    kmin;
    float    kscale;
    float    vmin;
    float    vscale;
    float    landmark_norm2;
    uint32_t reserved;
} WuBuKVFSPagerPageHeader;

typedef struct {
    uint32_t token_count;
    uint32_t quant_mode;
    uint32_t data_bytes;
    uint32_t payload_bytes;
    uint32_t crc32c;
    float    curvature;
    float    curvature_scale;
    float    kmin;
    float    kscale;
    float    vmin;
    float    vscale;
    float    landmark_norm2;
    uint64_t use_count;
    uint64_t last_use_tick;
} WuBuKVFSPagerPageInfo;

typedef struct {
    uint32_t top_k;
    uint32_t returned;
    uint64_t nodes_visited;
    uint64_t leaf_evals;
    uint64_t search_pages;
    bool     used_hierarchical_index;
    uint32_t index_levels;
} WuBuKVFSPagerRetrieveResult;

typedef struct {
    uint64_t tokens_appended;
    uint64_t pages_written;
    uint64_t pages_read;
    uint64_t cache_hits;
    uint64_t cache_misses;
    uint64_t evictions;
    uint64_t evictions_expired;
    uint64_t evictions_weak;
    uint64_t evictions_score;
    uint64_t prefetch_issued;
    uint64_t prefetch_hits;
    uint64_t crc_errors;
    uint64_t journal_records;
    uint64_t journal_commits;
    uint64_t recoveries;
    uint64_t bytes_written;
    uint64_t bytes_read;
    double   forgotten_mass;
    uint64_t index_nodes;
    uint64_t index_queries;
    uint64_t index_nodes_visited;
    uint64_t index_leaf_evals;
    uint32_t resident_pages;
    size_t   resident_bytes;
} WuBuKVFSPagerStats;

typedef struct {
    uint32_t haystack_tokens;
    uint32_t needle_pos;           /* 0 = deterministic midpoint (single needle) */
    uint32_t needle_tokens;        /* 0 = half a page */
    uint32_t n_queries;
    uint32_t n_needles;            /* 0 or 1 = single needle; >1 = distinct needles */
    uint64_t seed;
    double   noise_amplitude;
    double   needle_amplitude;
} WuBuKVFSPagerNeedleConfig;

typedef struct {
    uint32_t haystack_tokens;
    uint32_t pages;
    uint32_t needle_page;
    uint32_t needle_pos;
    uint32_t quant_mode;
    uint32_t n_queries;
    uint32_t n_needles;
    uint32_t top1_hits;
    uint32_t topk_hits;
    uint32_t needle_top1_hits;
    uint32_t needle_topk_hits;
    uint32_t needles_payload_verified;
    double   top1_rate;
    double   topk_rate;
    bool     needle_found;
    bool     needle_payload_verified;
    uint64_t nodes_visited;
    uint64_t leaf_evals;
    uint64_t linear_evals;
    uint64_t pages_written;
    uint64_t evictions;
    uint64_t cache_hits;
    uint64_t cache_misses;
    double   elapsed_sec;
    double   tok_per_sec;
    size_t   resident_ram_bytes;
    size_t   peak_rss_bytes;
    uint32_t index_levels;
    double   mean_query_sec;
} WuBuKVFSPagerNeedleReport;

typedef struct {
    uint64_t records_scanned;
    uint64_t committed;
    uint64_t recovered_uncommitted;
    uint64_t rolled_back;
    uint64_t temp_removed;
} WuBuKVFSPagerRecoveryReport;

typedef struct WuBuKVFSPagerLayer WuBuKVFSPagerLayer;
typedef struct WuBuKVFSPagerSlot  WuBuKVFSPagerSlot;

typedef struct {
    WuBuKVFSPagerConfig  cfg;
    WuBuKVFSPagerLayer  *layers;
    WuBuKVFSPagerSlot   *slots;
    uint32_t            *output_ring;
    uint32_t             output_ring_capacity;
    uint32_t             output_ring_head;
    uint32_t             output_ring_count;
    uint64_t             output_generated;
    uint64_t             tick;
    uint64_t             max_slot_use_count;
    int                  journal_fd;
    bool                 opened;
    WuBuKVFSPagerStats   stats;
} WuBuKVFSPager;

/* Config, hashing and hyperbolic geometry helpers */
void     wubu_kvfs_pager_default_config(WuBuKVFSPagerConfig *cfg,
                                        uint32_t n_layers, uint32_t d_model);
uint32_t wubu_kvfs_pager_crc32c(const void *data, size_t len);
double   wubu_kvfs_pager_poincare_dist(const float *a, const float *b,
                                       uint32_t d, double c);

/* Lifecycle and paged I/O */
int  wubu_kvfs_pager_open(WuBuKVFSPager *p, const WuBuKVFSPagerConfig *cfg);
void wubu_kvfs_pager_close(WuBuKVFSPager *p);
int  wubu_kvfs_pager_flush(WuBuKVFSPager *p);
int  wubu_kvfs_pager_scan(WuBuKVFSPager *p);
int  wubu_kvfs_pager_recover(const WuBuKVFSPagerConfig *cfg,
                             WuBuKVFSPagerRecoveryReport *out);

/* Append and read tokens through the hierarchical pager */
int  wubu_kvfs_pager_append_tokens(WuBuKVFSPager *p, uint32_t layer,
                                   const float *k, const float *v,
                                   uint32_t n_tokens, uint64_t *out_pos);
int  wubu_kvfs_pager_append_token(WuBuKVFSPager *p, uint32_t layer,
                                  const float *k, const float *v,
                                  uint64_t *out_pos);
int  wubu_kvfs_pager_read_page(WuBuKVFSPager *p, uint32_t layer, uint32_t page_idx,
                               float *out_k, float *out_v, uint32_t *out_count);
int  wubu_kvfs_pager_page_info(const WuBuKVFSPager *p, uint32_t layer,
                               uint32_t page_idx, WuBuKVFSPagerPageInfo *out);

/* Hierarchical Poincare landmark index */
int  wubu_kvfs_pager_index_build(WuBuKVFSPager *p, uint32_t layer);
int  wubu_kvfs_pager_retrieve(WuBuKVFSPager *p, uint32_t layer, const float *query,
                              uint32_t top_k, uint32_t *out_pages,
                              float *out_dists, WuBuKVFSPagerRetrieveResult *out_meta);
size_t wubu_kvfs_pager_index_bytes(const WuBuKVFSPager *p, uint32_t layer);

/* Prefetch ring, eviction and compaction */
int  wubu_kvfs_pager_prefetch(WuBuKVFSPager *p, uint32_t layer,
                              uint32_t start_page, uint32_t depth);
int  wubu_kvfs_pager_compact(WuBuKVFSPager *p);
bool wubu_kvfs_pager_cache_contains(const WuBuKVFSPager *p, uint32_t layer,
                                    uint32_t page_idx);
bool wubu_kvfs_pager_page_resident(WuBuKVFSPager *p, uint32_t layer,
                                   uint32_t page_idx);

/* Bounded 512K generated-output ring */
int      wubu_kvfs_pager_output_push(WuBuKVFSPager *p, uint32_t token);
uint32_t wubu_kvfs_pager_output_ring_count(const WuBuKVFSPager *p);
uint64_t wubu_kvfs_pager_output_generated(const WuBuKVFSPager *p);

/* 1M-token synthetic needle-in-a-haystack benchmark */
int  wubu_kvfs_pager_bench_needle(const WuBuKVFSPagerConfig *base_cfg,
                                  const WuBuKVFSPagerNeedleConfig *ncfg,
                                  WuBuKVFSPagerNeedleReport *out);

void wubu_kvfs_pager_stats(const WuBuKVFSPager *p, WuBuKVFSPagerStats *out);

/* ------------------------------------------------------------------------- *
 * Single-entry live runtime hook
 *
 * Loads a real .wubu checkpoint, pages every layer's weight block (attention
 * K/V projections when present, otherwise the layer input/output projections)
 * through the pager, flushes, reopens/recoveries from disk, builds the
 * hierarchical Poincare index, retrieves and verifies the payload round-trip.
 * ------------------------------------------------------------------------- */

typedef struct {
    uint32_t model_layers;
    uint32_t model_d_model;
    uint32_t layers_paged;
    uint32_t tokens_paged;
    uint32_t pages_total;
    uint32_t pages_verified;
    uint32_t retrieved_pages;
    uint64_t bytes_written;
    uint64_t bytes_read;
    double   max_abs_err;
    bool     roundtrip_ok;
    bool     reopened;
} WuBuKVFSPagerRuntimeReport;

int wubu_kvfs_pager_runtime_hook(const char *ckpt_path,
                                 const WuBuKVFSPagerConfig *cfg,
                                 WuBuKVFSPagerRuntimeReport *out);

#endif /* WUBU_KVFS_PAGER_H */