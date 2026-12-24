/*
 * wubu_pretrain.h -- Unified Plato's Key Pretraining Engine across all ~ WuBu ~ spaces.
 *
 * Pretrains three distinct spaces using the exact same 4-level nested pipeline
 * (WuBuRegister -> WuBuTiling -> WuBuSpace -> WuBuHive):
 *   - Space A: Shakespeare Sequence Space (character-level autoregressive LM)
 *   - Space B: 2D Visual Autoencoder Space ("Goku" encoder-decoder homage, 16x16 sprites)
 *   - Space C: Cross-Modal Joint Nested Space (shared phi-scaled Poincare manifold)
 *
 * Supports arbitrary compute tiers:
 *   - Tiny-Compute:  1 worker, 16 KB tile scratch, 4x f16 register packing
 *   - Mid-Compute:   2 workers, 64 KB tile scratch
 *   - Hive-Compute:  4 workers, 256 KB tile scratch, full multi-worker hive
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
    size_t        tile_budget_bytes;
    WuBuTileOrder tile_order;
    bool          use_register_f16;
    int           steps;
    float         learning_rate;
    uint32_t      seed;
} WuBuPretrainConfig;

typedef struct {
    WuBuSpaceKind space;
    int           num_workers;
    size_t        tile_budget_bytes;
    size_t        peak_tile_scratch_bytes;
    size_t        untiled_working_bytes;
    size_t        total_params;
    double        initial_loss;
    double        final_loss;
    double        initial_metric;   /* Perplexity (Space A) or PSNR dB (Space B) or Joint acc/PSNR */
    double        final_metric;
    double        max_ball_c_norm_sq; /* Must stay strictly < 1.0 */
    double        elapsed_ms;
    char          sample_text[96];  /* Generated Shakespeare snippet for Space A */
} WuBuPretrainResult;

/* Default preset configs for the 3 compute tiers. */
WuBuPretrainConfig wubu_pretrain_preset(WuBuSpaceKind space, WuBuComputeTier tier);

/* Run pretraining and fill out result metrics. Returns 0 on success. */
int wubu_pretrain_run(const WuBuPretrainConfig *cfg, WuBuPretrainResult *res_out);

/* Human-readable names. */
const char *wubu_space_kind_name(WuBuSpaceKind s);
const char *wubu_tier_name(WuBuComputeTier t);

#endif /* WUBU_PRETRAIN_H */
