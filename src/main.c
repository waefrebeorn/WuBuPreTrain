#include "wubu_pretrain.h"
#include "wubu_bench.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void print_result(const char *tier_label, const WuBuPretrainResult *r)
{
    printf("  %-30s | %-33s\n", wubu_space_kind_name(r->space), tier_label);
    printf("    params=%zu | workers=%d | micro_B=%zu | working=%zu B / %zu B (tile=%zu B, untiled=%zu B) %s\n",
           r->total_params, r->num_workers, r->micro_batch_size,
           r->peak_working_bytes, r->working_budget_bytes,
           r->peak_tile_scratch_bytes, r->untiled_working_bytes,
           r->budget_over ? "[OVER]" : "[OK]");
    if (r->space == WUBU_SPACE_SHAKESPEARE) {
        printf("    train loss: %.4f -> %.4f | val loss: %.4f -> %.4f | val PPL: %.2f -> %.2f | %.1f ms\n",
               r->init_train_loss, r->final_train_loss, r->init_val_loss, r->final_val_loss,
               r->init_val_metric, r->final_val_metric, r->elapsed_ms);
        printf("    sample: \"%s\"\n", r->sample_text);
    } else if (r->space == WUBU_SPACE_GOKU_2D) {
        printf("    train MSE: %.5f -> %.5f | val MSE: %.5f -> %.5f | val PSNR: %.2f -> %.2f dB | %.1f ms\n",
               r->init_train_loss, r->final_train_loss, r->init_val_loss, r->final_val_loss,
               r->init_val_metric, r->final_val_metric, r->elapsed_ms);
    } else {
        printf("    train loss: %.4f -> %.4f | val loss: %.4f -> %.4f (%.1f%% drop) | %.1f ms\n",
               r->init_train_loss, r->final_train_loss, r->init_val_loss, r->final_val_loss,
               r->final_val_metric, r->elapsed_ms);
    }
    printf("    Shell0 c*||x||^2 [min=%.3f mean=%.3f max=%.3f] | Shell1 [min=%.3f mean=%.3f max=%.3f]\n",
           r->shell0_r2_min, r->shell0_r2_mean, r->shell0_r2_max,
           r->shell1_r2_min, r->shell1_r2_mean, r->shell1_r2_max);
    printf("    curvatures: c0 %.4f -> %.4f, c1 %.4f -> %.4f | ||R^T R - I||_F = %.2e\n",
           r->c0_init, r->c0_final, r->c1_init, r->c1_final, r->so_orthog_err);
}

int main(int argc, char **argv)
{
    bool run_demo  = (argc == 1);
    bool run_bench = false;
    int space_sel = -1;
    WuBuComputeTier tier = WUBU_TIER_HIVE;
    int override_workers = 0;
    size_t override_budget_kb = 0;
    int override_steps = 0;
    int override_order = -1;
    int override_f16 = -1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--demo") == 0) run_demo = true;
        else if (strcmp(argv[i], "--bench") == 0) { run_bench = true; run_demo = false; }
        else if (strcmp(argv[i], "--space") == 0 && i + 1 < argc) {
            i++;
            if (strcmp(argv[i], "shakespeare") == 0) space_sel = WUBU_SPACE_SHAKESPEARE;
            else if (strcmp(argv[i], "goku") == 0)   space_sel = WUBU_SPACE_GOKU_2D;
            else if (strcmp(argv[i], "joint") == 0)  space_sel = WUBU_SPACE_JOINT;
            else {
                fprintf(stderr, "ERROR: --space must be shakespeare, goku, or joint\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--tier") == 0 && i + 1 < argc) {
            i++;
            if (strcmp(argv[i], "tiny") == 0)      tier = WUBU_TIER_TINY;
            else if (strcmp(argv[i], "mid") == 0)  tier = WUBU_TIER_MID;
            else if (strcmp(argv[i], "hive") == 0) tier = WUBU_TIER_HIVE;
            else {
                fprintf(stderr, "ERROR: --tier must be tiny, mid, or hive\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--workers") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            if (v < 1 || v > 1024) {
                fprintf(stderr, "ERROR: --workers %ld out of accepted range [1, 1024]\n", v);
                return 2;
            }
            override_workers = (int)v;
        } else if (strcmp(argv[i], "--budget-kb") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            if (v < 1 || v > (long)(SIZE_MAX / 1024u)) {
                fprintf(stderr, "ERROR: --budget-kb %ld out of accepted range\n", v);
                return 2;
            }
            override_budget_kb = (size_t)v;
        } else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) {
            long v = atol(argv[++i]);
            if (v < 1 || v > 100000000L) {
                fprintf(stderr, "ERROR: --steps %ld out of accepted range [1, 100000000]\n", v);
                return 2;
            }
            override_steps = (int)v;
        } else if (strcmp(argv[i], "--order") == 0 && i + 1 < argc) {
            i++;
            if (strcmp(argv[i], "row") == 0) override_order = WUBU_TILE_ROW_MAJOR;
            else if (strcmp(argv[i], "z") == 0) override_order = WUBU_TILE_Z_ORDER;
            else {
                fprintf(stderr, "ERROR: --order must be row or z\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--f16") == 0) override_f16 = 1;
        else {
            fprintf(stderr, "ERROR: unknown argument %s\n", argv[i]);
            return 2;
        }
    }

    if (run_bench) return wubu_bench_run_all();

    printf("================================================================================\n");
    printf("  ~ WuBuPreTrain ~  Plato's Key (AVX2+FMA + Persistent Hive + WuBuMath)\n");
    printf("================================================================================\n");

    if (run_demo) {
        WuBuSpaceKind spaces[3] = { WUBU_SPACE_SHAKESPEARE, WUBU_SPACE_GOKU_2D, WUBU_SPACE_JOINT };
        WuBuComputeTier tiers[3] = { WUBU_TIER_TINY, WUBU_TIER_MID, WUBU_TIER_HIVE };
        for (int s = 0; s < 3; s++) {
            printf("\n--- %s ---\n", wubu_space_kind_name(spaces[s]));
            for (int t = 0; t < 3; t++) {
                WuBuPretrainConfig cfg = wubu_pretrain_preset(spaces[s], tiers[t]);
                WuBuPretrainResult res;
                if (wubu_pretrain_run(&cfg, &res) != 0) { fprintf(stderr, "ERROR\n"); return 1; }
                print_result(wubu_tier_name(tiers[t]), &res);
            }
        }
        return 0;
    }

    int s_lo = (space_sel >= 0) ? space_sel : 0;
    int s_hi = (space_sel >= 0) ? space_sel : 2;
    for (int s = s_lo; s <= s_hi; s++) {
        WuBuPretrainConfig cfg = wubu_pretrain_preset((WuBuSpaceKind)s, tier);
        if (override_workers > 0)   cfg.num_workers          = override_workers;
        if (override_budget_kb > 0) cfg.working_budget_bytes = override_budget_kb * 1024u;
        if (override_steps > 0)     cfg.steps                = override_steps;
        if (override_order >= 0)    cfg.tile_order           = (WuBuTileOrder)override_order;
        if (override_f16 >= 0)      cfg.use_register_f16     = (override_f16 != 0);
        WuBuPretrainResult res;
        if (wubu_pretrain_run(&cfg, &res) != 0) { fprintf(stderr, "ERROR\n"); return 1; }
        print_result(wubu_tier_name(tier), &res);
    }
    return 0;
}
