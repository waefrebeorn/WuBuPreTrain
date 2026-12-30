#include "wubu_pretrain.h"
#include "wubu_bench.h"
#include <errno.h>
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

static void print_usage(FILE *out)
{
    fprintf(out,
        "Usage: wubu_pretrain [--demo | --bench] [options]\n"
        "  --demo                 run all 3 spaces x 3 compute tiers\n"
        "  --bench                run the standard CPU benchmark suite\n"
        "  --space <name>         shakespeare | goku | joint\n"
        "  --tier <name>          tiny | mid | hive\n"
        "  --workers <n>          worker count in [1, %d]\n"
        "  --budget-kb <kb>       total working-set budget in KiB\n"
        "  --steps <n>            training steps in [1, 100000000]\n"
        "  --order <order>        row | z tile order\n"
        "  --f16 / --no-f16       force register f16 on / off\n"
        "  --help, -h             show this help and exit\n",
        WUBU_HIVE_MAX_WORKERS);
}

/* strtol with full-string validation: reject empty, trailing junk, and overflow. */
static int parse_long_strict(const char *s, long *out)
{
    if (!s || s[0] == '\0') return -1;
    char *end = NULL;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') return -1;
    *out = v;
    return 0;
}

static bool require_value(int i, int argc, const char *flag)
{
    if (i + 1 < argc) return true;
    fprintf(stderr, "ERROR: %s requires a value\n", flag);
    return false;
}

int main(int argc, char **argv)
{
    bool run_demo  = (argc == 1);
    bool run_bench = false;
    bool demo_requested = false;
    bool bench_requested = false;
    bool tier_set = false;
    int space_sel = -1;
    WuBuComputeTier tier = WUBU_TIER_HIVE;
    int override_workers = 0;
    size_t override_budget_kb = 0;
    int override_steps = 0;
    int override_order = -1;
    int override_f16 = -1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--demo") == 0) {
            run_demo = true;
            demo_requested = true;
        } else if (strcmp(argv[i], "--bench") == 0) {
            run_bench = true;
            bench_requested = true;
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(stdout);
            return 0;
        } else if (strcmp(argv[i], "--space") == 0) {
            if (!require_value(i, argc, argv[i])) return 2;
            i++;
            if (strcmp(argv[i], "shakespeare") == 0) space_sel = WUBU_SPACE_SHAKESPEARE;
            else if (strcmp(argv[i], "goku") == 0)   space_sel = WUBU_SPACE_GOKU_2D;
            else if (strcmp(argv[i], "joint") == 0)  space_sel = WUBU_SPACE_JOINT;
            else {
                fprintf(stderr, "ERROR: --space must be shakespeare, goku, or joint\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--tier") == 0) {
            if (!require_value(i, argc, argv[i])) return 2;
            i++;
            if (strcmp(argv[i], "tiny") == 0)      tier = WUBU_TIER_TINY;
            else if (strcmp(argv[i], "mid") == 0)  tier = WUBU_TIER_MID;
            else if (strcmp(argv[i], "hive") == 0) tier = WUBU_TIER_HIVE;
            else {
                fprintf(stderr, "ERROR: --tier must be tiny, mid, or hive\n");
                return 2;
            }
            tier_set = true;
        } else if (strcmp(argv[i], "--workers") == 0) {
            if (!require_value(i, argc, argv[i])) return 2;
            long v = 0;
            if (parse_long_strict(argv[++i], &v) != 0 ||
                v < 1 || v > (long)WUBU_HIVE_MAX_WORKERS) {
                fprintf(stderr, "ERROR: --workers %s out of accepted range [1, %d]\n",
                        argv[i], WUBU_HIVE_MAX_WORKERS);
                return 2;
            }
            override_workers = (int)v;
        } else if (strcmp(argv[i], "--budget-kb") == 0) {
            if (!require_value(i, argc, argv[i])) return 2;
            long v = 0;
            if (parse_long_strict(argv[++i], &v) != 0 || v < 1 ||
                (unsigned long)v > ((unsigned long)SIZE_MAX / 1024ul)) {
                fprintf(stderr, "ERROR: --budget-kb %s out of accepted range\n", argv[i]);
                return 2;
            }
            override_budget_kb = (size_t)v;
        } else if (strcmp(argv[i], "--steps") == 0) {
            if (!require_value(i, argc, argv[i])) return 2;
            long v = 0;
            if (parse_long_strict(argv[++i], &v) != 0 || v < 1 || v > 100000000L) {
                fprintf(stderr, "ERROR: --steps %s out of accepted range [1, 100000000]\n",
                        argv[i]);
                return 2;
            }
            override_steps = (int)v;
        } else if (strcmp(argv[i], "--order") == 0) {
            if (!require_value(i, argc, argv[i])) return 2;
            i++;
            if (strcmp(argv[i], "row") == 0) override_order = WUBU_TILE_ROW_MAJOR;
            else if (strcmp(argv[i], "z") == 0) override_order = WUBU_TILE_Z_ORDER;
            else {
                fprintf(stderr, "ERROR: --order must be row or z\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--f16") == 0) {
            override_f16 = 1;
        } else if (strcmp(argv[i], "--no-f16") == 0) {
            override_f16 = 0;
        } else {
            fprintf(stderr, "ERROR: unknown argument %s (try --help)\n", argv[i]);
            return 2;
        }
    }

    if (demo_requested && bench_requested) {
        fprintf(stderr, "ERROR: --demo and --bench cannot be combined\n");
        return 2;
    }

    bool any_overrides = (space_sel >= 0) || tier_set || override_workers > 0 ||
                         override_budget_kb > 0 || override_steps > 0 ||
                         override_order >= 0 || override_f16 >= 0;

    if (run_bench) {
        if (any_overrides) {
            fprintf(stderr, "ERROR: --bench does not accept training overrides\n");
            return 2;
        }
        return wubu_bench_run_all();
    }

    if (run_demo && any_overrides) {
        fprintf(stderr, "ERROR: --demo ignores --space/--tier/--workers/--budget-kb/--steps/--order/--f16; "\
                        "drop --demo to run a single configuration\n");
        return 2;
    }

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
        if (cfg.working_budget_bytes < cfg.tile_budget_bytes) {
            fprintf(stderr,
                    "ERROR: working budget %zu B is smaller than tile scratch budget %zu B; "\
                    "raise --budget-kb to at least %zu\n",
                    cfg.working_budget_bytes, cfg.tile_budget_bytes,
                    (cfg.tile_budget_bytes + 1023u) / 1024u);
            return 2;
        }
        WuBuPretrainResult res;
        if (wubu_pretrain_run(&cfg, &res) != 0) { fprintf(stderr, "ERROR\n"); return 1; }
        print_result(wubu_tier_name(tier), &res);
    }
    return 0;
}
