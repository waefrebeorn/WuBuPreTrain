/*
 * wubu_mother_seed_live.h -- Live Streaming Dory2.0 Mother-Seed Geodesic
 * Grafting Driver.
 *
 * Streams an embedding tensor out of a safetensors shard one bounded row
 * block at a time (see WuBuShardStream), projects every block into the
 * student's interior Poincare ball through Plato's Key, optionally grafts
 * externally supplied ball rows (the rotating NVIDIA/OpenRouter teacher
 * embedding pool) geodesically, and trains a matched-budget control so the
 * checkpoint's held-out BPC drop is measured rather than assumed.
 *
 * Every curvature, interior ratio, block size, learning rate and gate
 * threshold is supplied by the caller; nothing is hardcoded.
 */
#ifndef WUBU_MOTHER_SEED_LIVE_H
#define WUBU_MOTHER_SEED_LIVE_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#include "wubu_model.h"
#include "wubu_wizard_shard.h"

typedef struct {
    /* Inputs / outputs. */
    const char *shard_path;        /* safetensors embedding shard to stream */
    const char *tensor_name;       /* 2-D embedding tensor (NULL => default) */
    const char *ball_path;         /* optional safetensors of pool ball rows */
    const char *ball_tensor;       /* tensor inside ball_path (NULL => default) */
    const char *train_path;        /* optional training corpus */
    const char *val_path;          /* optional held-out corpus (NULL => train) */
    const char *warm_start_path;   /* optional student .wubu warm start */
    const char *save_path;         /* output .wubu checkpoint (atomic save) */

    /* Student geometry overrides (0 => tiny preset). */
    uint32_t n_layers;
    uint32_t d_model;
    uint32_t n_heads;
    uint32_t d_ff;
    uint32_t vocab_size;
    uint32_t ctx_len;

    /* Streaming / grafting controls. */
    uint64_t block_rows;           /* 0 => largest block fitting shard buffer */
    uint64_t max_rows;             /* 0 => all rows */
    uint32_t target_row_offset;    /* first destination embedding row */
    uint64_t pool_row_offset;      /* destination row for pool ball rows */
    double   graft_alpha;          /* geodesic blend weight in [0, 1] */

    /* Poincare geometry. */
    double   curvature;            /* <= 0 => derive from student layer 0 */
    double   max_norm_ratio;       /* interior clamp ratio in (0, 1) */
    double   eps;
    double   bn2_max;              /* hard interior-closure ceiling */

    /* Matched-budget live training (control vs grafted). */
    size_t   steps;
    uint32_t batch_size;
    uint32_t power_iters;
    uint64_t seed;
    double   lr_max;
    double   lr_min;
    double   weight_decay;
    double   grad_clip;
    double   min_bpc_drop;         /* held-out BPC drop gate */

    /* Provenance labels recorded into the .wubu checkpoint. */
    const char *repo;
    const char *license;
} WuBuMotherSeedLiveCfg;

typedef struct {
    uint64_t blocks_streamed;
    uint64_t rows_streamed;
    uint64_t rows_grafted;
    uint64_t pool_blocks;
    uint64_t pool_rows_grafted;
    uint32_t dim_in;
    uint32_t dim_out;
    double   spectral_energy;
    double   cosine_corr_min;
    double   absorb_max_bn2;
    double   pool_max_bn2;
    double   max_bn2;              /* max over absorb + pool + training */
    double   curvature;

    double   control_bpc;          /* matched-budget training without graft */
    double   grafted_bpc;          /* matched-budget training with graft */
    double   absorbed_bpc;         /* held-out BPC right after graft */
    double   bpc_drop;             /* control_bpc - grafted_bpc */

    uint64_t reloaded_params;
    bool     reload_exact;
    bool     warm_started;         /* control + student both loaded from warm start */
    bool     rolled_back;          /* BPC gate rejected the graft; no save was kept */
    bool     interior_ok;
    bool     bpc_drop_ok;
    int      status;
} WuBuMotherSeedLiveReport;

void wubu_mother_seed_live_default_cfg(WuBuMotherSeedLiveCfg *cfg);

/* Stream-graft a 2-D safetensors embedding tensor into `model`'s embedding
 * ball one bounded row block at a time. Fails closed when any block's
 * interior closure reaches cfg->bn2_max. */
int wubu_mother_seed_graft_stream(WuBuModel *model,
                                  const char *shard_path,
                                  const char *tensor_name,
                                  const WuBuMotherSeedLiveCfg *cfg,
                                  WuBuMotherSeedLiveReport *report);

/* Geodesic graft of externally supplied ball rows: each destination row is
 * the true curvature-c geodesic interpolant exp_s(alpha * log_s(t)) =
 * s (+) (alpha (x) ((-s) (+) t)) (Mobius addition + gyrovector scaling),
 * so d(s, gamma(alpha)) = alpha * d(s, t) and the midpoint is equidistant.
 * Source width `dim` is isometrically lifted into model.cfg.d_model (leading
 * coordinates kept, rest zero-padded) and the result is clamped inside
 * max_norm_ratio. */
int wubu_mother_seed_graft_ball_rows(WuBuModel *model,
                                     const float *ball_rows, size_t n_rows,
                                     uint32_t dim, uint64_t row_offset,
                                     const WuBuMotherSeedLiveCfg *cfg,
                                     double *out_max_bn2);

/* End-to-end driver: init control + student (or, with warm_start_path, load
 * both from the same existing checkpoint), stream-graft the shard, graft pool
 * ball rows when supplied, train both with a matched budget, measure the
 * held-out BPC drop, verify interior closure and exact reload, then save.
 * save_path is only written after every gate passes; a rejected graft leaves
 * the existing checkpoint untouched and sets rolled_back. */
int wubu_mother_seed_live_run(const WuBuMotherSeedLiveCfg *cfg,
                              WuBuMotherSeedLiveReport *report);

#endif /* WUBU_MOTHER_SEED_LIVE_H */