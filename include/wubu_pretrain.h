/*
 * wubu_pretrain.h -- Unified Plato's Key v2 Pretraining Engine.
 *
 * True nested hyperbolic pretraining across 3 spaces with held-out validation splits:
 *   - Space A: Shakespeare Sequence Space (80/20 train/val split)
 *   - Space B: 2D Visual Autoencoder Space ("Goku" homage, 24 train / 8 val sprites)
 *   - Space C: Cross-Modal Joint Nested Space (80/20 train/val split)
 *
 * Model uses genuine WuBuMath primitives throughout:
 *   - WuBuTiling + micro-batch activation checkpointing + WuBuNamedBudget
 *   - WuBuRegister f16/int8 stacked weight path on Tiny-Compute tier
 *   - Mobius matvec (M (x)_c x), Mobius bias (+)_c, learnable curvatures c_0, c_1,
 *     learnable SO(d) Cayley rotation R between Shell 0 and Shell 1,
 *     Riemannian Adam with parallel transport + non-origin exp_x on hyperbolic params
 *   - Elastic WuBuHive multi-worker synchronization (with mid-run drop/join support).
 */
#ifndef WUBU_PRETRAIN_H
#define WUBU_PRETRAIN_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include "wubu_plato_key.h"
#include "wubu_register.h"
#include "wubu_tiling.h"
#include "wubu_space.h"
#include "wubu_hive.h"

typedef enum {
    WUBU_SPACE_SHAKESPEARE = 0,
    WUBU_SPACE_GOKU_2D     = 1,
    WUBU_SPACE_JOINT       = 2
} WuBuSpaceKind;

typedef enum {
    WUBU_TIER_TINY = 0,
    WUBU_TIER_MID  = 1,
    WUBU_TIER_HIVE = 2
} WuBuComputeTier;

typedef struct {
    WuBuSpaceKind space;
    int           num_workers;
    size_t        working_budget_bytes;  /* Total working-set budget (tile scratch + micro-batch acts) */
    size_t        tile_budget_bytes;     /* Tile scratch budget inside working_budget_bytes */
    WuBuTileOrder tile_order;
    bool          use_register_f16;
    bool          elastic_hive_test;     /* If true, drop & rejoin a worker mid-training */
    int           steps;
    double        learning_rate;
    double        c_min;                 /* Curvature floor added to learnable softplus(params) */
    uint32_t      seed;
} WuBuPretrainConfig;

typedef struct {
    WuBuSpaceKind space;
    int           num_workers;
    size_t        working_budget_bytes;
    size_t        peak_working_bytes;     /* tile_scratch + micro-batch activations */
    size_t        peak_tile_scratch_bytes;
    size_t        untiled_working_bytes;
    size_t        micro_batch_size;
    size_t        total_params;
    bool          budget_over;

    /* Train & held-out validation loss */
    double        init_train_loss;
    double        final_train_loss;
    double        init_val_loss;
    double        final_val_loss;

    /* Space-specific validation metric (Perplexity for A, PSNR dB for B, % drop for C) */
    double        init_val_metric;
    double        final_val_metric;

    /* Hyperbolic geometry telemetry (proving healthy interior radii, NOT clamped!) */
    double        shell0_r2_min, shell0_r2_mean, shell0_r2_max;
    double        shell1_r2_min, shell1_r2_mean, shell1_r2_max;
    double        c0_init, c0_final;
    double        c1_init, c1_final;
    double        so_orthog_err;          /* ||R^T R - I||_F */
    double        elapsed_ms;
    char          sample_text[96];
} WuBuPretrainResult;

WuBuPretrainConfig wubu_pretrain_preset(WuBuSpaceKind space, WuBuComputeTier tier);
int                wubu_pretrain_run(const WuBuPretrainConfig *cfg, WuBuPretrainResult *res_out);

const char *wubu_space_kind_name(WuBuSpaceKind s);
const char *wubu_tier_name(WuBuComputeTier t);

#endif /* WUBU_PRETRAIN_H */
