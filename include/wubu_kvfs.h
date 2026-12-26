/*
 * wubu_kvfs.h -- Filesystem-Backed Paged Hyperbolic KV Cache (WuBuKVFS)
 *                + Long-Context 1M-Token Streaming Needle-in-a-Haystack Harness.
 *
 * Designed so wubuos / wizard can mount a directory (--kvfs-dir <path>) where
 * each KV page is a binary file (mmap / pread / pwrite + CRC32 integrity +
 * optional fp16/int8 hyperbolic KV quantization + hyperbolic landmark vector
 * per page for fast Poincare-distance page retrieval).
 *
 * Supports up to 1,048,576 context tokens (--max-ctx) and 524,288 generated
 * output tokens (--max-gen) with bounded O(ram_page_budget) RAM.
 */
#ifndef WUBU_KVFS_H
#define WUBU_KVFS_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#define WUBU_KVFS_MAGIC          "WUBUKVFS"
#define WUBU_KVFS_MAX_CTX_LIMIT  1048576u
#define WUBU_KVFS_MAX_GEN_LIMIT  524288u
#define WUBU_KVFS_PATH_MAX       512u

typedef enum {
    WUBU_KVFS_QUANT_F32  = 0,
    WUBU_KVFS_QUANT_FP16 = 1,
    WUBU_KVFS_QUANT_INT8 = 2
} WuBuKVFSQuantMode;

typedef struct {
    char     dir_path[WUBU_KVFS_PATH_MAX];
    uint32_t n_layers;
    uint32_t d_model;
    uint32_t max_ctx;          /* up to 1,048,576 (config-driven) */
    uint32_t max_gen;          /* up to 524,288 (config-driven) */
    uint32_t page_tokens;      /* tokens per binary page file (config-driven, e.g. 64 or 256) */
    uint32_t ram_page_budget;  /* max resident pages in RAM LRU cache (config-driven) */
    uint32_t quant_mode;       /* WuBuKVFSQuantMode: F32, FP16, or INT8 */
    double   curvature;        /* Poincare ball curvature c > 0 for landmark projection & distance */
    double   max_norm2_ratio;  /* interior safety ratio in (0, 1), e.g. 0.96 */
    bool     use_mmap;         /* true = mmap page reads, false = pread */
} WuBuKVFSConfig;

typedef struct {
    char     magic[8];         /* "WUBUKVFS" */
    uint32_t format_id;        /* 1 */
    uint32_t layer_id;
    uint32_t page_idx;
    uint32_t token_count;
    uint32_t page_tokens;
    uint32_t d_model;
    uint32_t quant_mode;
    float    curvature;
    uint32_t crc32;            /* IEEE 802.3 CRC32 over landmark + K + V payload */
    uint32_t payload_bytes;
} WuBuKVFSPageHeader;

typedef struct {
    uint64_t total_tokens_appended;
    uint64_t pages_written;
    uint64_t pages_read;
    uint64_t ram_hits;
    uint64_t disk_reads;
    uint64_t evictions;
    uint64_t crc_errors;
    uint32_t resident_ram_pages;
    size_t   resident_ram_bytes;
    uint64_t disk_bytes_written;
} WuBuKVFSStats;

/* Compact per-page metadata kept in RAM for fast O(num_pages) hyperbolic landmark retrieval */
typedef struct {
    uint32_t token_count;
    bool     on_disk;
    float    landmark_norm2;
    float   *landmark_k;       /* [d_model] hyperbolic centroid in B_c^d */
} WuBuKVFSPageMeta;

/* Resident RAM LRU slot */
typedef struct {
    bool     occupied;
    bool     dirty;
    uint32_t layer;
    uint32_t page_idx;
    uint32_t token_count;
    uint64_t last_use_tick;
    float   *k_buf;            /* [page_tokens * d_model] */
    float   *v_buf;            /* [page_tokens * d_model] */
} WuBuKVFSLruSlot;

typedef struct {
    WuBuKVFSConfig     cfg;
    uint32_t           max_pages_per_layer;
    uint64_t          *layer_tokens;       /* [n_layers] */
    uint32_t          *layer_num_pages;    /* [n_layers] */
    WuBuKVFSPageMeta **meta;               /* [n_layers][meta_cap] */
    uint32_t          *meta_cap;           /* [n_layers] */
    WuBuKVFSLruSlot   *lru;                /* [ram_page_budget] */
    uint64_t           tick;
    WuBuKVFSStats      stats;
    bool               opened;
} WuBuKVFS;

typedef struct {
    size_t   haystack_len;
    size_t   needle_pos;
    uint32_t needle_page_idx;
    uint32_t retrieved_top1_page;
    bool     needle_page_hit_topk;
    bool     crc_all_valid;
    double   needle_bpc;
    double   cold_bpc;
    double   bpc_delta;
    double   elapsed_sec;
    double   tok_per_sec;
    size_t   peak_ram_bytes;
    uint64_t pages_written;
    uint64_t evictions;
} WuBuKVFSNeedleReport;

#include "wubu_model.h"

/* Config & integrity helpers */
void     wubu_kvfs_default_config(WuBuKVFSConfig *cfg, uint32_t n_layers, uint32_t d_model);
uint32_t wubu_kvfs_crc32(const void *data, size_t len);

/* IEEE-754 FP16 pack/unpack helpers (W2500-1262) */
void     wubu_kvfs_pack_f16(const float *src, uint16_t *dst, size_t n);
void     wubu_kvfs_unpack_f16(const uint16_t *src, float *dst, size_t n);

/* Hyperbolic Poincare ball distance & interior projection */
double   wubu_kvfs_poincare_dist(const float *a, const float *b, uint32_t d, double c);

/* Lifecycle & paged I/O */
int  wubu_kvfs_open(WuBuKVFS *fs, const WuBuKVFSConfig *cfg);
void wubu_kvfs_close(WuBuKVFS *fs);
int  wubu_kvfs_flush(WuBuKVFS *fs);
int  wubu_kvfs_append_token(WuBuKVFS *fs, uint32_t layer,
                            const float *k_vec, const float *v_vec,
                            uint64_t *out_pos);
int  wubu_kvfs_read_page(WuBuKVFS *fs, uint32_t layer, uint32_t page_idx,
                         float *out_k, float *out_v, uint32_t *out_count);
int  wubu_kvfs_retrieve_topk_pages(const WuBuKVFS *fs, uint32_t layer,
                                   const float *query_k, uint32_t top_k,
                                   uint32_t *out_page_indices, float *out_dists);
void wubu_kvfs_stats(const WuBuKVFS *fs, WuBuKVFSStats *out);

/* Long-context hyperbolic memory primitives (W2500-1253, 1254, 1256, 1266, 1270) */
void   wubu_delta_error_correct_head(float *S, const float *k, const float *v,
                                     size_t rank, size_t dh, double alpha, double beta);
void   wubu_state_ema_update(float *ema_state, const float *cur_state, size_t n, double gamma);
double wubu_adaptive_curv_floor_from_state(double c_min_base, double state_norm2,
                                           double norm_target, double gain);
double wubu_hyp_state_renorm(float *state, size_t n, double c, double max_bn2);
void   wubu_three_timescale_state_update(float *s_fast, float *s_med, float *s_slow,
                                         const float *input, size_t n,
                                         double decay_fast, double decay_med, double decay_slow);

/* Streaming O(1)-RAM 1M-token needle-in-a-haystack harness */
int wubu_kvfs_eval_needle(const WuBuModel *m,
                          const char *kvfs_dir,
                          const char *needle,
                          size_t haystack_len,
                          uint32_t page_tokens,
                          uint32_t ram_pages,
                          uint32_t quant_mode,
                          WuBuKVFSNeedleReport *out);

/* Exact-recall paged needle bench: streams a haystack larger than the RAM
 * page budget into the filesystem-backed KV store, retrieves needle pages by
 * top-k hyperbolic distance, forces those pages back from disk through mmap,
 * and verifies byte-exact token payload recall. */
typedef struct {
    uint32_t haystack_tokens;
    uint32_t page_tokens;
    uint32_t pages_written;
    uint32_t n_needles;
    uint32_t top1_hits;
    uint32_t topk_hits;
    size_t   needle_tokens_total;
    size_t   needle_tokens_recalled;
    double   exact_recall;
    uint64_t disk_reads;
    uint64_t evictions;
    bool     payload_exact;
    bool     crc_all_valid;
    bool     mmap_used;
    double   elapsed_sec;
} WuBuKVFSExactNeedleReport;

int wubu_kvfs_exact_needle_bench(const WuBuKVFSConfig *cfg,
                                 uint32_t haystack_len,
                                 uint32_t n_needles,
                                 uint32_t top_k,
                                 WuBuKVFSExactNeedleReport *out);

#endif /* WUBU_KVFS_H */
