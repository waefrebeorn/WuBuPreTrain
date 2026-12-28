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

    /* Hyperbolic YaRN / NTK-aware positional scaling.  All fields are
     * config/CLI driven; rope_base <= 0 disables rotary phase weighting and
     * yarn_scale / ntk_scale <= 1 leave the base frequency unscaled. */
    double   rope_base;
    double   ntk_scale;
    double   yarn_scale;
    double   yarn_extrapolation;
    double   yarn_beta_fast;
    double   yarn_beta_slow;
    uint32_t yarn_orig_ctx;
    double   pos_phase_weight;

    /* Salience-preserving paged-KV retention.  salient_pages pins the
     * high-surprise pages into the retrieval candidate set; salient_tokens
     * bounds per-page token retention (0 = retain every token). */
    uint32_t salient_pages;
    uint32_t salient_tokens;
    double   salience_floor;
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
    uint64_t retained_kv_bytes;
    double   kv_bytes_ratio;
    double   paged_kv_bytes_per_token;
    double   retained_kv_bytes_per_token;
    double   positional_scale;
    uint32_t salient_pages_retained;
    uint32_t salient_tokens_retained;
    uint32_t tokens_read;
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

/* Hyperbolic YaRN / NTK-aware positional scaling.
 *
 * wubu_kv_recall_rope_frequency mixes the NTK-aware base boost with the YaRN
 * interpolation ramp (long wavelengths interpolated by yarn_scale, short
 * wavelengths extrapolated) and returns the frequency for dimension pair
 * `pair` out of `pairs`.  wubu_kv_recall_hyperbolic_phase maps the two
 * positions into the Poincare ball, takes the geodesic radial distance, and
 * returns the resulting rotary phase.  wubu_kv_recall_position_score averages
 * the phase alignment across pairs so callers can fold it into attention
 * logits. */
double wubu_kv_recall_rope_frequency(const WuBuKvRecallCfg *cfg,
                                     uint32_t pair, uint32_t pairs);
double wubu_kv_recall_hyperbolic_phase(const WuBuKvRecallCfg *cfg,
                                       uint64_t query_pos, uint64_t key_pos,
                                       uint32_t pair, uint32_t pairs);
double wubu_kv_recall_position_score(const WuBuKvRecallCfg *cfg,
                                     uint64_t query_pos, uint64_t key_pos,
                                     uint32_t head_dim);
double wubu_kv_recall_effective_yarn_scale(const WuBuKvRecallCfg *cfg);

/* Salience-preserving paged-KV retention.
 *
 * Per-token surprise is the L2 deviation of K from the page centroid plus
 * the V norm.  wubu_kv_recall_retain_tokens selects up to `budget` highest
 * surprise tokens plus the `recent` most recent tokens, writes their indices
 * (sorted ascending, so positional order is preserved) and reports the exact
 * retained K+V bytes for the caller's quantization. */
double wubu_kv_recall_token_salience(const float *k, const float *v,
                                     const float *centroid, uint32_t d);
int    wubu_kv_recall_retain_tokens(const float *k, const float *v,
                                    uint32_t n_tokens, uint32_t d,
                                    uint32_t budget, uint32_t recent,
                                    uint32_t *out_indices,
                                    uint32_t *out_retained_count);

#endif /* WUBU_KV_RECALL_H */
