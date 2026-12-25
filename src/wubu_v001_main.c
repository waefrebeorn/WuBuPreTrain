#include "wubu_v001.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint8_t *read_entire_file(const char *path, size_t *out_len)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz <= 0) { fclose(fp); return NULL; }
    rewind(fp);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(fp); return NULL; }
    if (fread(buf, 1, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    buf[sz] = 0;
    fclose(fp);
    *out_len = (size_t)sz;
    return buf;
}

static void print_usage(const char *prog)
{
    printf("WuBu v0.01 -- Live-Use, Live-Testing C11 Nested Hyperbolic Base Model\n");
    printf("Usage:\n");
    printf("  Train:  %s --train <train.txt> [--val <val.txt>] [--scale tiny|base|cluster] [--euclid]\n"
           "             [--steps N] [--max-seconds S] [--batch B] [--workers W] [--lr LR]\n"
           "             [--loops K] [--loop-alpha A] [--stoch-loops] [--contrastive-loop gamma]\n"
           "             [--lambda-conf F] [--tangent-beta F] [--c-min-base F] [--c-min-ratio F]\n"
           "             [--resume <in.wubu>] [--save <out.wubu>] [--save-opt] [--live-probes]\n", prog);
    printf("  Stream: python3 scripts/stream_parquet.py | %s --stream-stdin [--ring-kb 256]\n"
           "             [--val <val.txt>] [--steps N] [--max-seconds S] [--resume <in.wubu>] [--save <out.wubu>]\n"
           "             [--loops K] [--stoch-loops] [--contrastive-loop gamma]\n", prog);
    printf("  Eval:   %s --eval <ckpt.wubu> [--val <val.txt>] [--val-domains name:path,...] [--loops K]\n", prog);
    printf("  Infer:  %s --load <ckpt.wubu> --prompt \"...\" [--tokens N] [--temp T] [--top-p P] [--seed S]\n"
           "             [--loops K] [--contrastive-loop gamma]\n", prog);
    printf("  Live:   %s --load <ckpt.wubu> --live [--adapt-steps 3] [--adapt-lr 1e-3] [--save <out.wubu>]\n"
           "             [--loops K] [--contrastive-loop gamma]\n", prog);
}

static void print_2026_scorecard(const WuBuV001Model *m, double overall_bpc, double overall_ppl,
                                 double infer_tps)
{
    double weight_mb = (double)(m->n_params * sizeof(float)) / (1024.0 * 1024.0);
    double state_kb  = (double)(m->cfg.n_layers * m->cfg.d_model * sizeof(float)) / 1024.0;
    printf("\n=== WuBu 2026 Intelligence Standard Scorecard (Beat Qwen-Smallest -> Beat E4B) ===\n");
    printf("Model / Target             | Params     | Footprint  | Val BPC / PPL       | 2026 Intelligence Target\n");
    printf("---------------------------+------------+------------+---------------------+-----------------------------------------------\n");
    printf("WuBu v0.01 (THIS CKPT)     | %7.2f M  | %5.2f MB   | %.4f BPC / %6.2f | %.0f tok/s CPU (%.1f KB O(1) state)\n",
           (double)m->n_params / 1e6, weight_mb, overall_bpc, overall_ppl, infer_tps, state_kb);
    printf("Qwen2.5-0.5B (Base/Inst)   |  494.00 M  | ~350 MB Q4 | BPE 151k baseline   | MMLU-redux 45.1 / ARC-C 35.6 / GSM8K 49.6 / HE 35.4\n");
    printf("Qwen3-0.6B   (2025/26)     |  600.00 M  | ~420 MB Q4 | First milestone     | Beat Qwen-smallest via WuBu v0.1\n");
    printf("Gemma 3n E4B (On-Device)   | 4000.00 M* | ~3000 MB   | E4B milestone #1    | MMLU 64.9 / HellaSwag 78.6 / HE 75.0 / ARC-C 61.6\n");
    printf("Gemma 4  E4B (2026 Edge)   | 4000.00 M* | ~3200 MB   | E4B milestone #2    | MMLU 73.9 / MMLU-Pro 69.4 / HE 62.1 / AIME26 42.5\n");
    printf("* Effective active parameters (8B raw). Live Qwen/Gemma4 CPU reference engine: waefrebeorn/wubuwizard.\n");
}

int main(int argc, char **argv)
{
    const char *train_path   = NULL;
    const char *val_path     = NULL;
    const char *val_domains  = NULL;
    const char *resume_path  = NULL;
    const char *save_path    = "checkpoints/wubu_v0.01.wubu";
    const char *load_path    = NULL;
    const char *eval_path    = NULL;
    const char *prompt       = NULL;
    bool        stream_stdin = false;
    bool        interactive  = false;
    bool        live_mode    = false;
    bool        live_probes  = false;
    bool        save_opt     = false;
    bool        euclid_mode  = false;
    bool        stoch_loops  = false;
    WuBuScalePreset scale    = WUBU_SCALE_BASE;

    int    loops              = 0;
    bool   has_loop_alpha     = false;
    double loop_alpha         = 0.25;
    bool   has_contrastive    = false;
    double contrastive_gamma  = 0.0;
    bool   has_lambda_conf    = false;
    double lambda_conf        = 0.005;
    bool   has_tangent_beta   = false;
    double tangent_beta       = 0.55;
    bool   has_c_min_base     = false;
    double c_min_base         = 0.05;
    bool   has_c_min_ratio    = false;
    double c_min_ratio        = 1.6180339887498948482;

    int    steps       = 600;
    double max_seconds = 0.0;
    int    batch_size  = 8;
    int    workers     = 4;
    double lr          = 3e-3;
    size_t ring_kb     = 256u;
    int    adapt_steps = 3;
    double adapt_lr    = 1e-3;
    int    gen_tokens  = 180;
    double temp        = 0.75;
    double top_p       = 0.90;
    uint64_t seed      = 42ULL;

    for (int i = 1; i < argc; i++) {
        if      (strcmp(argv[i], "--train") == 0 && i + 1 < argc)        train_path   = argv[++i];
        else if (strcmp(argv[i], "--stream-stdin") == 0)                 stream_stdin = true;
        else if (strcmp(argv[i], "--ring-kb") == 0 && i + 1 < argc)      ring_kb      = (size_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--val") == 0 && i + 1 < argc)          val_path     = argv[++i];
        else if (strcmp(argv[i], "--val-domains") == 0 && i + 1 < argc)  val_domains  = argv[++i];
        else if (strcmp(argv[i], "--resume") == 0 && i + 1 < argc)       resume_path  = argv[++i];
        else if (strcmp(argv[i], "--save") == 0 && i + 1 < argc)         save_path    = argv[++i];
        else if (strcmp(argv[i], "--load") == 0 && i + 1 < argc)         load_path    = argv[++i];
        else if (strcmp(argv[i], "--eval") == 0 && i + 1 < argc)         eval_path    = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc)       prompt       = argv[++i];
        else if (strcmp(argv[i], "--interactive") == 0)                  interactive  = true;
        else if (strcmp(argv[i], "--live") == 0)                         live_mode    = true;
        else if (strcmp(argv[i], "--live-probes") == 0)                  live_probes  = true;
        else if (strcmp(argv[i], "--save-opt") == 0)                     save_opt     = true;
        else if (strcmp(argv[i], "--euclid") == 0)                       euclid_mode  = true;
        else if (strcmp(argv[i], "--stoch-loops") == 0)                  stoch_loops  = true;
        else if (strcmp(argv[i], "--loop-alpha") == 0 && i + 1 < argc) {
            loop_alpha = atof(argv[++i]);
            has_loop_alpha = true;
        }
        else if (strcmp(argv[i], "--loops") == 0 && i + 1 < argc) {
            loops = atoi(argv[++i]);
            if (loops < 1) loops = 1;
            if (loops > (int)WUBU_V001_MAX_LOOPS) loops = (int)WUBU_V001_MAX_LOOPS;
        }
        else if (strcmp(argv[i], "--contrastive-loop") == 0 && i + 1 < argc) {
            contrastive_gamma = atof(argv[++i]);
            if (contrastive_gamma < 0.0) contrastive_gamma = 0.0;
            has_contrastive = true;
        }
        else if (strcmp(argv[i], "--lambda-conf") == 0 && i + 1 < argc) {
            lambda_conf = atof(argv[++i]);
            if (lambda_conf < 0.0) lambda_conf = 0.0;
            has_lambda_conf = true;
        }
        else if (strcmp(argv[i], "--tangent-beta") == 0 && i + 1 < argc) {
            tangent_beta = atof(argv[++i]);
            if (tangent_beta < 0.0) tangent_beta = 0.0;
            has_tangent_beta = true;
        }
        else if (strcmp(argv[i], "--c-min-base") == 0 && i + 1 < argc) {
            c_min_base = atof(argv[++i]);
            has_c_min_base = true;
        }
        else if (strcmp(argv[i], "--c-min-ratio") == 0 && i + 1 < argc) {
            c_min_ratio = atof(argv[++i]);
            has_c_min_ratio = true;
        }
        else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc)        steps        = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-seconds") == 0 && i + 1 < argc)  max_seconds  = atof(argv[++i]);
        else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc)        batch_size   = atoi(argv[++i]);
        else if (strcmp(argv[i], "--workers") == 0 && i + 1 < argc)      workers      = atoi(argv[++i]);
        else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc)           lr           = atof(argv[++i]);
        else if (strcmp(argv[i], "--adapt-steps") == 0 && i + 1 < argc)  adapt_steps  = atoi(argv[++i]);
        else if (strcmp(argv[i], "--adapt-lr") == 0 && i + 1 < argc)     adapt_lr     = atof(argv[++i]);
        else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc)       gen_tokens   = atoi(argv[++i]);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc)         temp         = atof(argv[++i]);
        else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc)        top_p        = atof(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc)         seed         = (uint64_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--scale") == 0 && i + 1 < argc) {
            const char *sc = argv[++i];
            if      (strcmp(sc, "tiny") == 0)    scale = WUBU_SCALE_TINY;
            else if (strcmp(sc, "cluster") == 0) scale = WUBU_SCALE_CLUSTER;
            else                                 scale = WUBU_SCALE_BASE;
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        }
    }

    if (train_path || stream_stdin) {
        size_t val_len = 0;
        uint8_t *val_buf = val_path ? read_entire_file(val_path, &val_len) : NULL;

        WuBuV001Model m;
        if (resume_path) {
            if (wubu_v001_load(&m, resume_path) != 0) {
                fprintf(stderr, "ERROR: failed to resume from %s\n", resume_path);
                free(val_buf);
                return 1;
            }
            if (loops > 0) m.cfg.n_loops = (uint32_t)loops;
            if (has_loop_alpha) m.cfg.loop_alpha = (float)loop_alpha;
            if (has_contrastive) m.cfg.contrastive_gamma = (float)contrastive_gamma;
            if (has_lambda_conf) m.cfg.lambda_conf = (float)lambda_conf;
            if (has_tangent_beta) m.cfg.tangent_beta = (float)tangent_beta;
            if (has_c_min_base) m.cfg.c_min_base = (float)c_min_base;
            if (has_c_min_ratio) m.cfg.c_min_ratio = (float)c_min_ratio;
            printf("[WuBu v0.01] Resumed %s at step=%llu tokens=%llu best_bpc=%.4f\n",
                   resume_path, (unsigned long long)m.step, (unsigned long long)m.tokens_seen, m.best_val_bpc);
        } else {
            WuBuV001Config cfg = wubu_v001_preset(scale);
            cfg.euclidean_mode = euclid_mode ? 1u : 0u;
            if (loops > 0) cfg.n_loops = (uint32_t)loops;
            if (has_loop_alpha) cfg.loop_alpha = (float)loop_alpha;
            if (has_contrastive) cfg.contrastive_gamma = (float)contrastive_gamma;
            if (has_lambda_conf) cfg.lambda_conf = (float)lambda_conf;
            if (has_tangent_beta) cfg.tangent_beta = (float)tangent_beta;
            if (has_c_min_base) cfg.c_min_base = (float)c_min_base;
            if (has_c_min_ratio) cfg.c_min_ratio = (float)c_min_ratio;
            if (wubu_v001_init(&m, &cfg, seed) != 0) {
                fprintf(stderr, "ERROR: model init failed\n");
                free(val_buf);
                return 1;
            }
        }

        WuBuV001TrainConfig tc;
        memset(&tc, 0, sizeof(tc));
        tc.steps          = steps;
        tc.max_seconds    = max_seconds;
        tc.batch_size     = batch_size;
        tc.num_workers    = workers;
        tc.lr_max         = lr;
        tc.lr_min         = lr * 0.08;
        tc.warmup_steps   = (steps >= 40) ? (steps / 12) : 2;
        tc.weight_decay   = 0.01;
        tc.grad_clip      = 1.0;
        tc.hclip_riem     = 2.0;
        tc.eval_every     = (steps >= 100) ? (steps / 10) : 10;
        if (tc.eval_every < 5) tc.eval_every = 5;
        tc.eval_batches   = 48;
        tc.seed           = seed;
        tc.save_opt_state = save_opt;
        tc.live_probes    = live_probes;
        tc.stoch_loops    = stoch_loops;
        tc.save_path      = save_path;

        WuBuV001TrainStats st;
        int rc = 0;
        if (stream_stdin) {
            rc = wubu_v001_train_stream(&m, stdin, ring_kb * 1024u, val_buf, val_len, &tc, &st);
        } else {
            size_t train_len = 0;
            uint8_t *train_buf = read_entire_file(train_path, &train_len);
            if (!train_buf) {
                fprintf(stderr, "ERROR: cannot read %s\n", train_path);
                wubu_v001_free(&m);
                free(val_buf);
                return 1;
            }
            rc = wubu_v001_train(&m, train_buf, train_len, val_buf, val_len, &tc, &st);
            free(train_buf);
        }

        if (rc == 0) {
            printf("\n[WuBu v0.01] Done! steps=%llu tokens=%llu time=%.2fs (%.1f tok/s)\n",
                   (unsigned long long)st.steps_done, (unsigned long long)st.total_tokens,
                   st.elapsed_sec, st.tok_per_sec);
            if (stream_stdin) {
                printf("  streamed_bytes=%llu (%.1f KB) | ring_budget=%zu KB | disk_downloaded=0 B\n",
                       (unsigned long long)st.stream_bytes_read,
                       (double)st.stream_bytes_read / 1024.0,
                       st.ring_budget_bytes / 1024u);
            }
            printf("  final_train=%.4f | best_val=%.4f (%.4f BPC, PPL %.2f) | final_val=%.4f (%.4f BPC, PPL %.2f)\n",
                   st.final_train_loss, st.best_val_loss, st.best_val_bpc, st.best_val_ppl,
                   st.final_val_loss, st.final_val_bpc, st.final_val_ppl);
            printf("  saved checkpoint (atomic): %s\n", save_path);
        }
        wubu_v001_free(&m);
        free(val_buf);
        return rc;
    }

    if (eval_path) {
        WuBuV001Model m;
        if (wubu_v001_load(&m, eval_path) != 0) {
            fprintf(stderr, "ERROR: cannot load checkpoint %s\n", eval_path);
            return 1;
        }
        if (loops > 0) m.cfg.n_loops = (uint32_t)loops;
        if (has_loop_alpha) m.cfg.loop_alpha = (float)loop_alpha;
        if (has_contrastive) m.cfg.contrastive_gamma = (float)contrastive_gamma;
        if (has_lambda_conf) m.cfg.lambda_conf = (float)lambda_conf;
        if (has_tangent_beta) m.cfg.tangent_beta = (float)tangent_beta;
        if (has_c_min_base) m.cfg.c_min_base = (float)c_min_base;
        if (has_c_min_ratio) m.cfg.c_min_ratio = (float)c_min_ratio;
        printf("[WuBu v0.01 Eval] %s | mode=%s | params=%zu (%uL, d=%u, H=%u, ff=%u, ctx=%u) | step=%llu tokens=%llu\n",
               eval_path, m.cfg.euclidean_mode ? "EUCLID" : "POINCARE",
               m.n_params, m.cfg.n_layers, m.cfg.d_model, m.cfg.n_heads,
               m.cfg.d_ff, m.cfg.ctx_len, (unsigned long long)m.step, (unsigned long long)m.tokens_seen);
        printf("  Learned curvatures c_l: [");
        for (uint32_t l = 0; l < m.cfg.n_layers; l++) {
            printf("%s%.4f", l ? ", " : "", wubu_v001_layer_curvature(&m, l));
        }
        printf("]\n");

        double overall_bpc = m.best_val_bpc, overall_ppl = 0.0;
        if (val_path) {
            size_t vlen = 0;
            uint8_t *vbuf = read_entire_file(val_path, &vlen);
            if (vbuf) {
                WuBuV001EvalStats ev;
                if (wubu_v001_eval_bytes(&m, vbuf, vlen, 256, &ev) == 0) {
                    overall_bpc = ev.bpc;
                    overall_ppl = ev.ppl;
                    printf("  OVERALL val (%zu tok): loss=%.4f  BPC=%.4f  PPL=%.2f  max_bn2=%.5f\n",
                           ev.tokens_evaluated, ev.loss, ev.bpc, ev.ppl, ev.max_ball_norm2);
                }
                free(vbuf);
            }
        }
        if (val_domains) {
            char *copy = (char *)malloc(strlen(val_domains) + 1u);
            if (copy) {
                strcpy(copy, val_domains);
                char *tok = strtok(copy, ",");
                while (tok) {
                    char *colon = strchr(tok, ':');
                    if (colon) {
                        *colon = '\0';
                        const char *dname = tok;
                        const char *dpath = colon + 1;
                        size_t dlen = 0;
                        uint8_t *dbuf = read_entire_file(dpath, &dlen);
                        if (dbuf) {
                            WuBuV001EvalStats dev;
                            if (wubu_v001_eval_bytes(&m, dbuf, dlen, 128, &dev) == 0) {
                                printf("  domain %-16s (%zu tok): loss=%.4f  BPC=%.4f  PPL=%.2f\n",
                                       dname, dev.tokens_evaluated, dev.loss, dev.bpc, dev.ppl);
                            }
                            free(dbuf);
                        }
                    }
                    tok = strtok(NULL, ",");
                }
                free(copy);
            }
        }

        char bench_out[512];
        double infer_tps = 0.0;
        wubu_v001_generate(&m, "ROMEO:\n", 256, 0.75, 0.90, 42ULL, bench_out, sizeof(bench_out), &infer_tps);
        print_2026_scorecard(&m, overall_bpc, overall_ppl, infer_tps);
        wubu_v001_free(&m);
        return 0;
    }

    if (load_path) {
        WuBuV001Model m;
        if (wubu_v001_load(&m, load_path) != 0) {
            fprintf(stderr, "ERROR: cannot load checkpoint %s\n", load_path);
            return 1;
        }
        if (loops > 0) m.cfg.n_loops = (uint32_t)loops;
        if (has_loop_alpha) m.cfg.loop_alpha = (float)loop_alpha;
        if (has_contrastive) m.cfg.contrastive_gamma = (float)contrastive_gamma;
        if (has_lambda_conf) m.cfg.lambda_conf = (float)lambda_conf;
        if (has_tangent_beta) m.cfg.tangent_beta = (float)tangent_beta;
        if (has_c_min_base) m.cfg.c_min_base = (float)c_min_base;
        if (has_c_min_ratio) m.cfg.c_min_ratio = (float)c_min_ratio;
        if (live_mode || interactive) {
            printf("WuBu v0.01 %s REPL (type text + Enter; commands: /save, Ctrl+D to quit)\n",
                   live_mode ? "LIVE-USE + LIVE-ADAPT" : "Interactive");
            char line[1024];
            char out[4096];
            bool adapted_any = false;
            while (printf("\n> "), fflush(stdout), fgets(line, sizeof(line), stdin)) {
                size_t l = strlen(line);
                if (l > 0 && line[l - 1] == '\n') line[--l] = '\0';
                if (l == 0) continue;
                if (strcmp(line, "/save") == 0) {
                    const char *dst = (strcmp(save_path, "checkpoints/wubu_v0.01.wubu") == 0 && load_path) ? load_path : save_path;
                    if (wubu_v001_save(&m, dst, save_opt) == 0) printf("[saved atomically to %s]\n", dst);
                    continue;
                }
                double tps = 0.0;
                wubu_v001_generate(&m, line, gen_tokens, temp, top_p, seed++, out, sizeof(out), &tps);
                printf("%s\n[%.1f tok/s]", out, tps);
                if (live_mode && l >= 4u) {
                    double bpc0 = 0.0, bpc1 = 0.0, bn2 = 0.0;
                    if (wubu_v001_adapt_online(&m, (const uint8_t *)line, l, adapt_steps, adapt_lr, &bpc0, &bpc1, &bn2) == 0) {
                        printf(" [live-adapt %d steps: BPC %.4f -> %.4f | bn2=%.4f | step=%llu]",
                               adapt_steps, bpc0, bpc1, bn2, (unsigned long long)m.step);
                        adapted_any = true;
                    }
                }
                printf("\n");
            }
            if (live_mode && adapted_any && save_path) {
                wubu_v001_save(&m, save_path, save_opt);
                printf("\n[WuBu v0.01 --live] Saved adapted checkpoint atomically to %s (step=%llu)\n",
                       save_path, (unsigned long long)m.step);
            }
        } else {
            const char *p = prompt ? prompt : "ROMEO:\n";
            char *out = (char *)malloc((size_t)gen_tokens + strlen(p) + 64u);
            if (!out) { wubu_v001_free(&m); return 1; }
            double tps = 0.0;
            wubu_v001_generate(&m, p, gen_tokens, temp, top_p, seed, out, (size_t)gen_tokens + strlen(p) + 64u, &tps);
            printf("%s\n", out);
            fprintf(stderr, "[WuBu v0.01 inference: %.1f tok/s]\n", tps);
            free(out);
        }
        wubu_v001_free(&m);
        return 0;
    }

    print_usage(argv[0]);
    return 0;
}
