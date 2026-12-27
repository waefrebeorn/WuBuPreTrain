/*
 * wubu_kv_recall.h -- Two-regime long-context KV recall: a small resident
 *                     window attends locally while a query-key similarity gate
 *                     decides when to pull top-k evicted pages from the
 *                     hierarchical WuBuKVFS pager and blend them back in.
 *
 * Retrieval heads are routed separately from non-retrieval heads: only the
 * retrieval heads may read evicted pages, while every head still attends to
 * the resident window. All sizing and policy parameters are supplied by the
 * caller through WuBuKvRecallCfg; no manifold constant or hyperparameter is
 * baked into the module. The page store, hierarchical index, CRC32C integrity
 * and I/O path are reused from wubu_kvfs_pager, never re-implemented here.
 */
#ifndef WUBU_KV_RECALL_H
#define WUBU_KV_RECALL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "wubu_kvfs_pager.h"

#define WUBU_KV_RECALL_PATH_MAX 512u

typedef enum {
    WUBU_KV_RECALL_POLICY_GATED = 0,
    WUBU_KV_RECALL_POLICY_ALWAYS_EMIT = 1
} WuBuKvRecallPolicy;

typedef struct {
    char     dir_path[WUBU_KV_RECALL_PATH_MAX];
    uint32_t d_model;
    uint32_t n_layers;
    uint32_t page_tokens;
    uint32_t window_tokens;
    uint32_t topk_pages;
    uint32_t n_heads;
    uint32_t retrieval_heads;
    double   curvature;
    double   score_floor;
    double   max_bn2;
    uint32_t probe_bytes;
    uint32_t needles;
    uint32_t depth_buckets;
    uint32_t resident_needles;
    uint32_t needle_span;
    uint32_t heldout_queries;
    uint32_t quant_mode;
    uint32_t ram_page_budget;
    uint32_t prefetch_depth;
    uint32_t index_fanout;
    uint32_t search_beam;
    uint32_t haystack_tokens;
    uint64_t seed;
    double   haystack_noise;
    double   needle_amplitude;
    double   query_noise;
    double   blend_weight;
    double   answer_match_floor;
    double   bpc_sigma;
    double   max_depth_gap_pp;
} WuBuKvRecallCfg;

typedef struct {
    double   evicted_paged_recall;
    double   resident_recall;
    double   best_bucket_recall;
    double   worst_bucket_recall;
    double   depth_gap_pp;
    double   flip_false_positive_rate;
    double   gate_open_fraction;
    double   heldout_bpc_resident;
    double   heldout_bpc_paged;
    double   heldout_bpc_delta;
    double   max_bn2;
    uint64_t nan_inf;
    uint64_t disk_reads;
    uint64_t page_read_bytes;
    uint64_t full_kv_bytes;
    double   kv_bytes_ratio;
    uint32_t needles;
    uint32_t depth_buckets;
    uint32_t retrieval_heads;
    uint32_t nonretrieval_heads;
    uint64_t retrieval_head_hits;
    uint64_t nonretrieval_head_hits;
    bool     head_split_ok;
    bool     head_split_planted_rejected;
    bool     corrupt_page_rejected;
    bool     truncated_page_rejected;
    bool     always_emit_cheat_rejected;
    double   cheat_flip_false_positive_rate;
    uint32_t heldout_query_overlap;
    uint32_t heldout_queries;
    double   haystack_gzip_ratio;
    double   haystack_unique_5gram_ratio;
    uint32_t haystack_tokens;
    uint32_t haystack_pages;
    uint32_t probe_bytes;
    uint32_t page_read_errors;
    double   elapsed_sec;
} WuBuKvRecallReport;

void wubu_kv_recall_default_config(WuBuKvRecallCfg *cfg, uint32_t d_model);
int  wubu_kv_recall_validate_config(const WuBuKvRecallCfg *cfg);

/* Full two-regime benchmark: builds a high-entropy haystack, plants factual
 * spans across the evicted depth buckets and the resident window, runs the
 * gated recall, held-out BPC comparison, corrupt/truncated page fixtures and
 * the always-emit cheat guard. Returns 0 and fills report on success. */
int  wubu_kv_recall_run(const WuBuKvRecallCfg *cfg, WuBuKvRecallReport *out);

/* Gate/head-routing primitives exposed for tests and for callers that want to
 * drive the composition themselves. */
double wubu_kv_recall_gate_score(double landmark_distance);
bool   wubu_kv_recall_gate_open(const WuBuKvRecallCfg *cfg,
                                double landmark_distance);
bool   wubu_kv_recall_is_retrieval_head(const WuBuKvRecallCfg *cfg,
                                        uint32_t head);
bool   wubu_kv_recall_depth_flip_guard(const WuBuKvRecallCfg *cfg,
                                       double depth_gap_pp,
                                       double flip_false_positive_rate);

/* Fail-closed page reader layered on wubu_kvfs_pager_read_page: rejects
 * non-finite or short reads and accumulates the pager read counters. */
int  wubu_kv_recall_read_page(WuBuKVFSPager *pager, uint32_t layer,
                              uint32_t page_idx, const WuBuKvRecallCfg *cfg,
                              float *out_k, float *out_v, uint32_t *out_count,
                              uint64_t *io_disk_reads, uint64_t *io_bytes);

/* Per-head attention readout over a resident window plus an optional set of
 * paged candidate tokens (see wubu_kv_recall.h implementation for layout). */
int  wubu_kv_recall_attention(const WuBuKvRecallCfg *cfg, const float *query,
                              const float *window_k, const float *window_v,
                              uint32_t window_tokens, const float *paged_k,
                              const float *paged_v, uint32_t paged_tokens,
                              uint32_t head, float *out_head,
                              uint32_t *out_best_pos, bool *out_finite);

/* Small pure helpers shared with the gate harness. */
bool wubu_kv_recall_cosine(const float *a, const float *b, uint32_t n,
                           double *out);

#endif /* WUBU_KV_RECALL_H */
