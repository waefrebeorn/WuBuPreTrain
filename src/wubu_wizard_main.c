/*
 * wubu_wizard_main.c -- CLI front-end for the Wizard-Native Training Loop.
 *
 * All geometry, schedule, optimizer, and gate thresholds are config/CLI
 * driven. No model hyperparameter is baked into this translation unit.
 */
#include "wubu_wizard_train.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void wizard_print_usage(FILE *out)
{
    fprintf(out,
        "Usage: wubu_wizard_train [options]\n"
        "  --teacher PATH              teacher safetensors shard (required)\n"
        "  --teacher-tensor NAME       tensor inside the shard\n"
        "  --teacher-dtype f32|f16|bf16  dtype for --make-teacher\n"
        "  --make-teacher PATH         write a deterministic synthetic shard and exit\n"
        "  --train PATH                training corpus (default: deterministic synthesis)\n"
        "  --val PATH                  held-out corpus (default: deterministic synthesis)\n"
        "  --warm-start PATH           optional student checkpoint to warm-start\n"
        "  --save PATH                 distilled student checkpoint output\n"
        "  --report PATH               write the JSON report to PATH\n"
        "  --config PATH               key=value config file (CLI overrides it)\n"
        "  --layers N --d-model N --heads N --d-ff N --vocab N --ctx N\n"
        "  --teacher-dim N             synthesized teacher tensor width\n"
        "  --steps N --batch N --teacher-steps N --warmup N --seed N\n"
        "  --lr F --lr-min F --wd F --grad-clip F\n"
        "  --curvature F --max-norm-ratio F --eps F\n"
        "  --power-iters N --max-rows N --target-row-offset N\n"
        "  --temperature F --alpha-kl F --alpha-repr F --probe-count N\n"
        "  --min-bpc-gain F --bn2-max F --max-kl F --roundtrip-max-err F\n"
        "  --help\n");
}

static int parse_u64(const char *s, uint64_t *out)
{
    if (!s || !out || !s[0]) return -1;
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno != 0 || !end || *end != '\0') return -1;
    *out = (uint64_t)v;
    return 0;
}

static int parse_double(const char *s, double *out)
{
    if (!s || !out || !s[0]) return -1;
    errno = 0;
    char *end = NULL;
    double v = strtod(s, &end);
    if (errno != 0 || !end || *end != '\0' || !isfinite(v)) return -1;
    *out = v;
    return 0;
}

static int set_cfg_kv(WuBuWizardTrainConfig *cfg, const char *key, const char *val)
{
    uint64_t u = 0u;
    double d = 0.0;
    if (strcmp(key, "teacher") == 0) { cfg->teacher_path = val; return 0; }
    if (strcmp(key, "teacher_tensor") == 0) { cfg->teacher_tensor = val; return 0; }
    if (strcmp(key, "train") == 0) { cfg->train_path = val; return 0; }
    if (strcmp(key, "val") == 0) { cfg->val_path = val; return 0; }
    if (strcmp(key, "warm_start") == 0) { cfg->warm_start_path = val; return 0; }
    if (strcmp(key, "save") == 0) { cfg->save_path = val; return 0; }
    if (strcmp(key, "n_layers") == 0 || strcmp(key, "layers") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->n_layers = (uint32_t)u; return 0;
    }
    if (strcmp(key, "d_model") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->d_model = (uint32_t)u; return 0;
    }
    if (strcmp(key, "n_heads") == 0 || strcmp(key, "heads") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->n_heads = (uint32_t)u; return 0;
    }
    if (strcmp(key, "d_ff") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->d_ff = (uint32_t)u; return 0;
    }
    if (strcmp(key, "vocab_size") == 0 || strcmp(key, "vocab") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->vocab_size = (uint32_t)u; return 0;
    }
    if (strcmp(key, "ctx_len") == 0 || strcmp(key, "ctx") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->ctx_len = (uint32_t)u; return 0;
    }
    if (strcmp(key, "teacher_dim") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->teacher_dim = (uint32_t)u; return 0;
    }
    if (strcmp(key, "steps") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->steps = (size_t)u; return 0;
    }
    if (strcmp(key, "batch_size") == 0 || strcmp(key, "batch") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->batch_size = (uint32_t)u; return 0;
    }
    if (strcmp(key, "teacher_steps") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->teacher_steps = (uint32_t)u; return 0;
    }
    if (strcmp(key, "warmup_steps") == 0 || strcmp(key, "warmup") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->warmup_steps = (size_t)u; return 0;
    }
    if (strcmp(key, "seed") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->seed = u; return 0;
    }
    if (strcmp(key, "lr_max") == 0 || strcmp(key, "lr") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->lr_max = d; return 0;
    }
    if (strcmp(key, "lr_min") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->lr_min = d; return 0;
    }
    if (strcmp(key, "weight_decay") == 0 || strcmp(key, "wd") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->weight_decay = d; return 0;
    }
    if (strcmp(key, "grad_clip") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->grad_clip = d; return 0;
    }
    if (strcmp(key, "adam_beta1") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->adam_beta1 = d; return 0;
    }
    if (strcmp(key, "adam_beta2") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->adam_beta2 = d; return 0;
    }
    if (strcmp(key, "adam_eps") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->adam_eps = d; return 0;
    }
    if (strcmp(key, "curvature") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->curvature = d; return 0;
    }
    if (strcmp(key, "max_norm_ratio") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->max_norm_ratio = d; return 0;
    }
    if (strcmp(key, "eps") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->eps = d; return 0;
    }
    if (strcmp(key, "power_iters") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->power_iters = (uint32_t)u; return 0;
    }
    if (strcmp(key, "max_rows") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->max_rows = (uint32_t)u; return 0;
    }
    if (strcmp(key, "target_row_offset") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->target_row_offset = (uint32_t)u; return 0;
    }
    if (strcmp(key, "temperature") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->temperature = d; return 0;
    }
    if (strcmp(key, "alpha_kl") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->alpha_kl = d; return 0;
    }
    if (strcmp(key, "alpha_repr") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->alpha_repr = d; return 0;
    }
    if (strcmp(key, "probe_count") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->probe_count = (size_t)u; return 0;
    }
    if (strcmp(key, "min_bpc_gain") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->min_bpc_gain = d; return 0;
    }
    if (strcmp(key, "max_bn2") == 0 || strcmp(key, "bn2_max") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->max_bn2 = d; return 0;
    }
    if (strcmp(key, "bn2_guard_margin") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->bn2_guard_margin = d; return 0;
    }
    if (strcmp(key, "max_kl") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->max_kl = d; return 0;
    }
    if (strcmp(key, "roundtrip_max_err") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->roundtrip_max_err = d; return 0;
    }
    return -1;
}

static int load_config_file(WuBuWizardTrainConfig *cfg, const char *path,
                            char *store, size_t store_cap, size_t *store_used)
{
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;
    char line[512];
    int rc = 0;
    while (fgets(line, sizeof(line), fp)) {
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '#' || *p == '\n' || *p == '\0' || *p == '\r') continue;
        char *eq = strchr(p, '=');
        if (!eq) {
            char *sp = strchr(p, ' ');
            if (!sp) continue;
            *sp = '=';
            eq = sp;
            for (char *q = eq + 1; *q == ' '; q++) {
                /* trim leading spaces in place */
                memmove(q, q + 1, strlen(q));
                q--;
            }
        }
        *eq = '\0';
        char *key = p;
        char *val = eq + 1;
        while (*val == ' ' || *val == '\t') val++;
        char *end = key + strlen(key);
        while (end > key && (end[-1] == ' ' || end[-1] == '\t')) *--end = '\0';
        end = val + strlen(val);
        while (end > val && (end[-1] == '\n' || end[-1] == '\r' ||
                             end[-1] == ' ' || end[-1] == '\t')) *--end = '\0';
        if (!key[0] || !val[0]) continue;
        size_t need = strlen(val) + 1u;
        if (*store_used + need > store_cap) { rc = -1; break; }
        char *copy = store + *store_used;
        memcpy(copy, val, need);
        *store_used += need;
        if (set_cfg_kv(cfg, key, copy) != 0) { rc = -1; break; }
    }
    fclose(fp);
    return rc;
}

static void write_json_escaped(FILE *fp, const char *s)
{
    fputc('"', fp);
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') { fputc('\\', fp); fputc((int)c, fp); }
        else if (c == '\n') fputs("\\n", fp);
        else if (c == '\r') fputs("\\r", fp);
        else if (c == '\t') fputs("\\t", fp);
        else if (c < 0x20u) fprintf(fp, "\\u%04x", (unsigned)c);
        else fputc((int)c, fp);
    }
    fputc('"', fp);
}

static int write_report_json(const char *path, const WuBuWizardTrainConfig *cfg,
                             const WuBuWizardTrainReport *r)
{
    FILE *fp = stdout;
    if (path && path[0]) {
        fp = fopen(path, "w");
        if (!fp) return -1;
    }
    fprintf(fp,
        "{\"status\":%d,\"curvature\":%.9g,\"rows_absorbed\":%llu,"
        "\"spectral_energy\":%.9g,\"cosine_corr\":%.9g,"
        "\"absorb_max_bn2\":%.9g,\"absorb_mean_norm\":%.9g,"
        "\"steps_run\":%llu,\"control_bpc\":%.9g,\"absorbed_bpc\":%.9g,"
        "\"student_bpc\":%.9g,\"bpc_gain\":%.9g,"
        "\"initial_kl\":%.9g,\"mean_kl\":%.9g,\"max_bn2\":%.9g,"
        "\"final_train_loss\":%.9g,\"roundtrip_max_err\":%.9g,"
        "\"roundtrip_exact\":%s,\"byte_exact_reload\":%s,"
        "\"reloaded_params\":%llu,\"nan_inf_count\":%llu,"
        "\"min_bpc_gain\":%.9g,\"bn2_max\":%.9g,\"max_kl\":%.9g,"
        "\"roundtrip_max_err_gate\":%.9g,\"fail_reason\":",
        r->status, r->curvature,
        (unsigned long long)r->rows_absorbed,
        r->spectral_energy, r->cosine_corr,
        r->absorb_max_bn2, r->absorb_mean_norm,
        (unsigned long long)r->steps_run, r->control_bpc, r->absorbed_bpc,
        r->student_bpc, r->bpc_gain,
        r->initial_kl, r->mean_kl, r->max_bn2,
        r->final_train_loss, r->roundtrip_max_err,
        r->roundtrip_exact ? "true" : "false",
        r->byte_exact_reload ? "true" : "false",
        (unsigned long long)r->reloaded_params,
        (unsigned long long)r->nan_inf_count,
        cfg->min_bpc_gain, cfg->max_bn2, cfg->max_kl, cfg->roundtrip_max_err);
    write_json_escaped(fp, r->fail_reason);
    fputs("}\n", fp);
    if (fp != stdout) fclose(fp);
    return 0;
}

int main(int argc, char **argv)
{
    WuBuWizardTrainConfig cfg;
    wubu_wizard_train_default_cfg(&cfg);

    static char string_store[65536];
    size_t store_used = 0u;
    const char *config_path = NULL;
    const char *make_teacher = NULL;
    const char *report_path = NULL;
    WuBuShardDtype teacher_dtype = WUBU_SHARD_DTYPE_F32;

    /* First pass: locate --config so CLI overrides still win. */
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--config") == 0 && i + 1 < argc) {
            config_path = argv[i + 1];
        } else if (strncmp(argv[i], "--config=", 9) == 0) {
            config_path = argv[i] + 9;
        }
    }
    if (config_path) {
        if (load_config_file(&cfg, config_path, string_store, sizeof(string_store),
                             &store_used) != 0) {
            fprintf(stderr, "wubu_wizard_train: failed to load config: %s\n", config_path);
            return 2;
        }
    }

    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        const char *val = NULL;
        char keybuf[128];
        const char *key = NULL;

        if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
            wizard_print_usage(stdout);
            return 0;
        }
        if (strcmp(arg, "--config") == 0) { i++; continue; }
        if (strncmp(arg, "--config=", 9) == 0) continue;

        if (strncmp(arg, "--", 2) == 0) {
            const char *eq = strchr(arg + 2, '=');
            if (eq) {
                size_t klen = (size_t)(eq - (arg + 2));
                if (klen >= sizeof(keybuf)) klen = sizeof(keybuf) - 1u;
                memcpy(keybuf, arg + 2, klen);
                keybuf[klen] = '\0';
                for (size_t k = 0u; k < klen; k++) {
                    if (keybuf[k] == '-') keybuf[k] = '_';
                }
                key = keybuf;
                val = eq + 1;
            } else if (i + 1 < argc) {
                size_t klen = strlen(arg + 2);
                if (klen >= sizeof(keybuf)) klen = sizeof(keybuf) - 1u;
                memcpy(keybuf, arg + 2, klen);
                keybuf[klen] = '\0';
                for (size_t k = 0u; k < klen; k++) {
                    if (keybuf[k] == '-') keybuf[k] = '_';
                }
                key = keybuf;
                val = argv[++i];
            } else {
                fprintf(stderr, "wubu_wizard_train: missing value for %s\n", arg);
                return 2;
            }
        } else {
            fprintf(stderr, "wubu_wizard_train: unexpected argument: %s\n", arg);
            return 2;
        }

        if (strcmp(key, "make_teacher") == 0) { make_teacher = val; continue; }
        if (strcmp(key, "teacher_dtype") == 0) {
            if (strcmp(val, "f32") == 0) teacher_dtype = WUBU_SHARD_DTYPE_F32;
            else if (strcmp(val, "f16") == 0) teacher_dtype = WUBU_SHARD_DTYPE_F16;
            else if (strcmp(val, "bf16") == 0) teacher_dtype = WUBU_SHARD_DTYPE_BF16;
            else {
                fprintf(stderr, "wubu_wizard_train: bad teacher dtype: %s\n", val);
                return 2;
            }
            continue;
        }
        if (strcmp(key, "report") == 0) { report_path = val; continue; }

        /* Copy string value for persistent pointer storage. */
        size_t need = strlen(val) + 1u;
        if (store_used + need > sizeof(string_store)) {
            fprintf(stderr, "wubu_wizard_train: string config store exhausted\n");
            return 2;
        }
        char *copy = string_store + store_used;
        memcpy(copy, val, need);
        store_used += need;

        if (set_cfg_kv(&cfg, key, copy) != 0) {
            fprintf(stderr, "wubu_wizard_train: unknown or invalid option --%s\n", key);
            return 2;
        }
    }

    if (make_teacher) {
        if (wubu_wizard_train_synthesize_shard(make_teacher, &cfg, teacher_dtype) != 0) {
            fprintf(stderr, "wubu_wizard_train: failed to synthesize teacher shard: %s\n",
                    make_teacher);
            return 1;
        }
        printf("wrote synthetic teacher shard %s\n", make_teacher);
        return 0;
    }

    if (!cfg.teacher_path || !cfg.teacher_path[0]) {
        fprintf(stderr, "wubu_wizard_train: --teacher PATH is required\n");
        return 2;
    }

    WuBuWizardTrainReport report;
    int rc = wubu_wizard_train_run(&cfg, &report);
    if (write_report_json(report_path, &cfg, &report) != 0) {
        fprintf(stderr, "wubu_wizard_train: failed to write report\n");
        return 1;
    }
    if (rc != 0) {
        fprintf(stderr,
                "wubu_wizard_train: HARD GATE FAILED "
                "(reason=%s bpc_gain=%.6f min=%.6f max_bn2=%.6f gate=%.6f "
                "mean_kl=%.6f gate=%.6f roundtrip_err=%.3e gate=%.3e "
                "byte_exact_reload=%s)\n",
                report.fail_reason[0] ? report.fail_reason : "unknown",
                report.bpc_gain, cfg.min_bpc_gain, report.max_bn2, cfg.max_bn2,
                report.mean_kl, cfg.max_kl, report.roundtrip_max_err,
                cfg.roundtrip_max_err,
                report.byte_exact_reload ? "true" : "false");
        return 1;
    }
    return 0;
}
