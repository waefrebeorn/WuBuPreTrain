#include "wubu_pretrain.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void print_result(const char *tier_label, const WuBuPretrainResult *r)
{
    printf("  %-30s | %-32s\n", wubu_space_kind_name(r->space), tier_label);
    printf("    params=%zu | workers=%d | tile_scratch=%zu B / budget=%zu B (untiled=%zu B)\n",
           r->total_params, r->num_workers,
           r->peak_tile_scratch_bytes, r->tile_budget_bytes, r->untiled_working_bytes);
    if (r->space == WUBU_SPACE_SHAKESPEARE) {
        printf("    loss: %.4f -> %.4f | perplexity: %.2f -> %.2f | max(c*||x||^2)=%.4f | %.1f ms\n",
               r->initial_loss, r->final_loss, r->initial_metric, r->final_metric,
               r->max_ball_c_norm_sq, r->elapsed_ms);
        printf("    sample: \"%s\"\n", r->sample_text);
    } else if (r->space == WUBU_SPACE_GOKU_2D) {
        printf("    MSE:  %.5f -> %.5f | PSNR: %.2f dB -> %.2f dB | max(c*||x||^2)=%.4f | %.1f ms\n",
               r->initial_loss, r->final_loss, r->initial_metric, r->final_metric,
               r->max_ball_c_norm_sq, r->elapsed_ms);
    } else {
        printf("    joint loss: %.4f -> %.4f (%.1f%% drop) | max(c*||x||^2)=%.4f | %.1f ms\n",
               r->initial_loss, r->final_loss, r->final_metric,
               r->max_ball_c_norm_sq, r->elapsed_ms);
    }
}

static void print_usage(const char *prog)
{
    printf("WuBuPreTrain -- Plato's Key: 4-Scale Nested C11 Pretrainer\n");
    printf("Usage: %s [--demo] [--space shakespeare|goku|joint|all] [--tier tiny|mid|hive]\n", prog);
    printf("          [--workers W] [--budget-kb KB] [--steps N] [--order zorder|row] [--f16]\n");
}

int main(int argc, char **argv)
{
    bool run_demo = (argc == 1);
    int space_sel = -1; /* -1 = all */
    WuBuComputeTier tier = WUBU_TIER_HIVE;
    int override_workers = 0;
    size_t override_budget_kb = 0;
    int override_steps = 0;
    int override_order = -1;
    int override_f16 = -1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--demo") == 0) {
            run_demo = true;
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--space") == 0 && i + 1 < argc) {
            i++;
            if (strcmp(argv[i], "shakespeare") == 0) space_sel = WUBU_SPACE_SHAKESPEARE;
            else if (strcmp(argv[i], "goku") == 0)   space_sel = WUBU_SPACE_GOKU_2D;
            else if (strcmp(argv[i], "joint") == 0)  space_sel = WUBU_SPACE_JOINT;
            else space_sel = -1;
        } else if (strcmp(argv[i], "--tier") == 0 && i + 1 < argc) {
            i++;
            if (strcmp(argv[i], "tiny") == 0)      tier = WUBU_TIER_TINY;
            else if (strcmp(argv[i], "mid") == 0)  tier = WUBU_TIER_MID;
            else if (strcmp(argv[i], "hive") == 0) tier = WUBU_TIER_HIVE;
        } else if (strcmp(argv[i], "--workers") == 0 && i + 1 < argc) {
            override_workers = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--budget-kb") == 0 && i + 1 < argc) {
            override_budget_kb = (size_t)atol(argv[++i]);
        } else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) {
            override_steps = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--order") == 0 && i + 1 < argc) {
            i++;
            override_order = (strcmp(argv[i], "row") == 0) ? WUBU_TILE_ROW_MAJOR : WUBU_TILE_Z_ORDER;
        } else if (strcmp(argv[i], "--f16") == 0) {
            override_f16 = 1;
        }
    }

    printf("===========================================================================\n");
    printf("  ~ WuBuPreTrain ~  Plato's Key: Nested & Analogous Data Transformation\n");
    printf("  Level 0: WuBuRegister -> Level 1: WuBuTiling -> Level 2: WuBuSpace -> Level 3: WuBuHive\n");
    printf("===========================================================================\n");

    if (run_demo) {
        WuBuSpaceKind spaces[3] = { WUBU_SPACE_SHAKESPEARE, WUBU_SPACE_GOKU_2D, WUBU_SPACE_JOINT };
        WuBuComputeTier tiers[3] = { WUBU_TIER_TINY, WUBU_TIER_MID, WUBU_TIER_HIVE };
        for (int s = 0; s < 3; s++) {
            printf("\n--- %s ---\n", wubu_space_kind_name(spaces[s]));
            for (int t = 0; t < 3; t++) {
                WuBuPretrainConfig cfg = wubu_pretrain_preset(spaces[s], tiers[t]);
                WuBuPretrainResult res;
                if (wubu_pretrain_run(&cfg, &res) != 0) {
                    fprintf(stderr, "ERROR: pretrain failed for space=%d tier=%d\n", s, t);
                    return 1;
                }
                print_result(wubu_tier_name(tiers[t]), &res);
            }
        }
        return 0;
    }

    int s_lo = (space_sel >= 0) ? space_sel : 0;
    int s_hi = (space_sel >= 0) ? space_sel : 2;
    for (int s = s_lo; s <= s_hi; s++) {
        WuBuPretrainConfig cfg = wubu_pretrain_preset((WuBuSpaceKind)s, tier);
        if (override_workers > 0)   cfg.num_workers       = override_workers;
        if (override_budget_kb > 0) cfg.tile_budget_bytes = override_budget_kb * 1024u;
        if (override_steps > 0)     cfg.steps             = override_steps;
        if (override_order >= 0)    cfg.tile_order        = (WuBuTileOrder)override_order;
        if (override_f16 >= 0)      cfg.use_register_f16  = (override_f16 != 0);

        WuBuPretrainResult res;
        if (wubu_pretrain_run(&cfg, &res) != 0) {
            fprintf(stderr, "ERROR: pretrain failed\n");
            return 1;
        }
        print_result(wubu_tier_name(tier), &res);
    }
    return 0;
}
