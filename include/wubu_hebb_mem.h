/*
 * wubu_hebb_mem.h -- Bounded Hebbian fast-weight associative memory and
 * SHA-256 hash-chained continual-update provenance ledger for ~ WuBu ~.
 *
 * Mechanisms are reimplemented from first principles in WuBu math:
 *   - Hebbian fast weights (Hebb 1949; Ba et al. 2016; Schlag et al. 2021)
 *     are written in the Poincare tangent space at the origin and projected
 *     into the ball by exp_0(v) = R * tanh(||v|| / R) * v / ||v||, so every
 *     weight vector stays strictly inside the ball.
 *   - Update provenance is an append-only SHA-256 hash chain over continual
 *     learning results, so editing, removing or reordering a row breaks
 *     verification.
 *
 * Every tunable value is supplied by the caller-owned WuBuHebbCfg; no
 * manifold constant or hyperparameter is compiled in.  The module is host
 * code shared by the CPU and CUDA training paths.
 */
#ifndef WUBU_HEBB_MEM_H
#define WUBU_HEBB_MEM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_HEBB_DIGEST_BYTES 32u

typedef struct {
    uint32_t n_feat;      /* hashed context feature dimension (>= 1) */
    uint32_t vocab;       /* number of output classes (>= 1) */
    double   lr;          /* Hebbian write rate in (0, 1] */
    double   decay;       /* weight decay in [0, 1) */
    double   gate;        /* post-synaptic write gate in [0, 1] */
    double   ball_radius; /* Poincare ball radius (> 0) */
    uint64_t seed;        /* feature-hash seed */
    uint32_t ctx_window;  /* trailing context bytes hashed (0 = full context) */
} WuBuHebbCfg;

typedef struct WuBuHebbMem WuBuHebbMem;

int          wubu_hebb_default_cfg(WuBuHebbCfg *cfg);

/* Canary acceptance for a Hebbian fast-weight commit: accepts only when at
 * least one pattern was learned and the canary BPC strictly improved over a
 * finite pre-update baseline.  Equal or non-finite BPC is a rollback. */
int          wubu_hebb_canary_accepted(double bpc_before, double bpc_after,
                                       size_t learned);
WuBuHebbMem *wubu_hebb_new(const WuBuHebbCfg *cfg);
void         wubu_hebb_free(WuBuHebbMem *mem);

/* Deterministic hashed context drive, L2-normalised into `out[n_feat]`. */
int wubu_hebb_features(const WuBuHebbMem *mem, const uint8_t *ctx, size_t n,
                       double *out);
/* One bounded Hebbian write for (context -> target class).  The update is
 * applied in the tangent space at the origin and mapped back into the ball
 * so every row norm stays strictly below cfg.ball_radius. */
int wubu_hebb_learn(WuBuHebbMem *mem, const uint8_t *ctx, size_t n,
                    uint32_t target);
/* Same write with a per-call post-synaptic gate in [0, 1]. */
int wubu_hebb_learn_gated(WuBuHebbMem *mem, const uint8_t *ctx, size_t n,
                          uint32_t target, double gate);
/* Maximum and mean row norm after the ball projection (telemetry). */
int wubu_hebb_norms(const WuBuHebbMem *mem, double *out_max, double *out_mean);
/* Read the nonnegative association scores for every class. */
int wubu_hebb_read(const WuBuHebbMem *mem, const uint8_t *ctx, size_t n,
                   double *scores, uint32_t vocab);
/* Add `gain * score` to caller logits (float) after the model forward. */
int wubu_hebb_bias_logits(const WuBuHebbMem *mem, const uint8_t *ctx, size_t n,
                          double gain, float *logits, uint32_t vocab);

/* Sidecar persistence for the persisted fast weights.  Raw little-endian
 * binary with a magic/format header; caller owns the path. */
int  wubu_hebb_save(const WuBuHebbMem *mem, const char *path);
int  wubu_hebb_load(WuBuHebbMem *mem, const char *path);

/* N' = sin(gain * N + bias), bounds every finite input to [-1, 1]. */
double wubu_hebb_sin_state_step(double state, double gain, double bias);

typedef struct {
    uint64_t seq;
    uint64_t interaction_id;
    uint64_t state_before;
    uint64_t state_after;
    uint32_t admitted;
    uint32_t committed;
    uint32_t rolled_back;
    uint32_t rejected_untrusted;
    double   target_bpc_before;
    double   target_bpc_after;
    uint8_t  prev_hash[WUBU_HEBB_DIGEST_BYTES];
    uint8_t  hash[WUBU_HEBB_DIGEST_BYTES];
} WuBuChainRecord;

typedef struct WuBuChainLedger WuBuChainLedger;

WuBuChainLedger *wubu_chain_new(void);
void             wubu_chain_free(WuBuChainLedger *log);
/* Appends one row; fills seq, prev_hash and hash.  Returns 0 on success. */
int  wubu_chain_append(WuBuChainLedger *log, WuBuChainRecord *rec);
size_t wubu_chain_len(const WuBuChainLedger *log);
int  wubu_chain_get(const WuBuChainLedger *log, size_t idx, WuBuChainRecord *out);
int  wubu_chain_head(const WuBuChainLedger *log, uint8_t out[WUBU_HEBB_DIGEST_BYTES]);
/* Returns 1 when every link recomputes, 0 on tamper/corruption. */
int  wubu_chain_verify(const WuBuChainLedger *log);
int  wubu_chain_write_jsonl(const WuBuChainLedger *log, const char *path);
/* Append only rows not yet flushed to `path`; creates it when absent. */
int  wubu_chain_append_jsonl(WuBuChainLedger *log, const char *path);
/* Load a JSONL chain written by the plain write/append helpers and verify
 * every link.  Returns 0 when the file is a valid chain prefix. */
int  wubu_chain_load_jsonl(WuBuChainLedger *log, const char *path);
/* External head anchor persisted next to the ledger (`<path>.anchor`):
 * stores the row count and tip digest so a trailing truncation is rejected. */
int  wubu_chain_write_anchor(const WuBuChainLedger *log, const char *path);
/* Returns 0 when the anchor matches, 1 when no anchor exists (legacy ledger),
 * and -1 on a count/head mismatch or read error. */
int  wubu_chain_check_anchor(const WuBuChainLedger *log, const char *path);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_HEBB_MEM_H */
