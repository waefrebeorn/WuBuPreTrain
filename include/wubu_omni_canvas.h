/*
 * wubu_omni_canvas.h — Unified canvas/codec contract for all modalities.
 *
 * One shared surface that routes each modality through the present codecs
 * (text-as-RGB, visual DCT, Zephyr audio<->RGB tile, video) and exposes
 * deterministic replay, cross-modal retrieval, loss parity, and per-modality
 * token budgets. Pure C11, libc + libm only.
 */
#ifndef WUBU_OMNI_CANVAS_H
#define WUBU_OMNI_CANVAS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Per-token loss stream used by the unified loss-parity probe. */
typedef struct {
    const double  *per_token_loss; /* [n_tokens] next-token cross-entropy */
    const uint8_t *per_token_mod;  /* [n_tokens] WuBuModalityId per token */
    size_t         n_tokens;
} WuBuOmniCanvasLossStream;

/* Roundtrip `in` (n bytes) through the modality's canonical codec into `out`
 * (out_cap >= n). `mod` is a WuBuModalityId. On success writes a roundtrip
 * quality metric in dB to `metric_out` (lossless paths report 100.0) and
 * returns 0; returns -1 on invalid arguments or codec failure. */
int wubu_omni_canvas_codec_roundtrip(int mod, const void *in, size_t n,
                                     void *out, size_t out_cap,
                                     double *metric_out);

/* Deterministically serialize a WuBuCanvas2D snapshot into `out` and compute
 * its replay hash. `out` may be NULL for hash-only use. Returns the number of
 * bytes written (0 for hash-only), or -1 on error. */
int wubu_omni_canvas_replay_snapshot(const void *canvas, void *out,
                                     size_t out_cap, uint64_t *hash_out);

/* Rank `n` candidate embeddings of dimension `dim` by cosine similarity to
 * `query`, writing the top `topk` indices and scores in descending order.
 * Returns the number of results written (<= min(n, topk)), or -1 on error. */
int wubu_omni_canvas_cross_modal_retrieve(const float *query,
                                          const float *candidates,
                                          size_t n, uint32_t dim,
                                          uint32_t topk,
                                          uint32_t *idx_out,
                                          double *score_out);

/* Compare the unified weighted loss of a token stream against its unweighted
 * mean; write the relative parity delta to `delta_out`. Returns 0 on success,
 * -1 on error. */
int wubu_omni_canvas_loss_parity(const void *stream, double *delta_out);

/* Compute the unified canvas token budget for `item` (`n` bytes) under `mod`.
 * Returns 0 on success, -1 on error. */
int wubu_omni_canvas_token_budget(int mod, const void *item, size_t n,
                                  uint32_t *tokens_out);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OMNI_CANVAS_H */
