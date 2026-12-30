/*
 * wubu_wizard_main.c -- CLI front-end for the Wizard-Native Training Loop.
 *
 * All geometry, schedule, optimizer, and gate thresholds are config/CLI
 * driven. No model hyperparameter is baked into this translation unit.
 */
#include "wubu_wizard_train.h"
#include "wubu_wizard_distill.h"
#include "wubu_wizard_trace_ingest.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
    const char *path;
    const char *out_path;
    const char *val_out;
    const char *owner;
    const char *task;
    const char *head_hex;
    uint64_t min_step;
    uint64_t max_step;
    uint64_t max_records;
    uint64_t expected_records;
    double   val_frac;
    bool     has_min_step;
    bool     has_max_step;
    bool     has_max_records;
    bool     has_expected_records;
} WizardTraceCliOptions;

static void wizard_trace_cli_default(WizardTraceCliOptions *o)
{
    if (!o) return;
    memset(o, 0, sizeof(*o));
    o->min_step = 0u;
    o->max_step = UINT64_MAX;
    o->max_records = 1024u;
    o->val_frac = 0.2;
}

static int wizard_write_all(const char *path, const uint8_t *buf, size_t len)
{
    if (!path || path[0] == '\0') return -1;
    size_t plen = strlen(path);
    char *tmp = (char *)malloc(plen + 32u);
    if (!tmp) return -1;
    snprintf(tmp, plen + 32u, "%s.tmp.%ld", path, (long)getpid());
    FILE *fp = fopen(tmp, "wb");
    if (!fp) { free(tmp); return -1; }
    size_t put = len ? fwrite(buf, 1u, len, fp) : 0u;
    bool ok = (put == len);
    if (fflush(fp) != 0) ok = false;
    if (fclose(fp) != 0) ok = false;
    int rc = ok ? 0 : -1;
    if (rc == 0 && rename(tmp, path) != 0) rc = -1;
    if (rc != 0) (void)unlink(tmp);
    free(tmp);
    return rc;
}

/* Split the ingested corpus into a deterministic train/held-out pair at a
 * newline boundary. `frac` is the held-out fraction. */
static int wizard_split_corpus(const char *path, const char *val_path, double frac)
{
    if (!path || !val_path || !(frac > 0.0 && frac < 1.0)) return -1;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
    long sz = ftell(fp);
    if (sz <= 0) { fclose(fp); return -1; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return -1; }
    size_t len = (size_t)sz;
    uint8_t *buf = (uint8_t *)malloc(len);
    if (!buf) { fclose(fp); return -1; }
    if (fread(buf, 1u, len, fp) != len) { fclose(fp); free(buf); return -1; }
    fclose(fp);

    size_t nlines = 0u;
    for (size_t i = 0u; i < len; i++) {
        if (buf[i] == '\n') nlines++;
    }
    if (nlines < 2u) { free(buf); return -1; }
    size_t val_lines = (size_t)floor((double)nlines * frac);
    if (val_lines < 1u) val_lines = 1u;
    if (val_lines >= nlines) val_lines = nlines - 1u;
    size_t cut_line = nlines - val_lines;

    size_t off = 0u;
    size_t line = 0u;
    while (line < cut_line && off < len) {
        const uint8_t *nl = (const uint8_t *)memchr(buf + off, '\n', len - off);
        if (!nl) break;
        off = (size_t)(nl - buf) + 1u;
        line++;
    }
    if (off == 0u || off >= len) { free(buf); return -1; }

    int rc = wizard_write_all(path, buf, off);
    if (rc == 0) rc = wizard_write_all(val_path, buf + off, len - off);
    free(buf);
    return rc;
}

/* Ingest a verified trace, write the corpus, optionally split a held-out
 * validation corpus, and point the trainer config at them. */
static int wizard_apply_trace_cli(const WizardTraceCliOptions *o,
                                  WuBuWizardTrainConfig *cfg)
{
    if (!o || !o->path || !cfg) return 0;
    WuBuWizardTraceIngestConfig icfg;
    wubu_wizard_trace_default_config(&icfg);
    icfg.owner = o->owner;
    icfg.task_id = o->task;
    if (o->has_min_step) icfg.min_step = o->min_step;
    if (o->has_max_step) icfg.max_step = o->max_step;
    if (o->has_max_records) icfg.max_records = o->max_records;
    if (o->has_expected_records) icfg.expected_records = o->expected_records;

    uint8_t pinned[WUBU_OS_RESUME_SHA256_BYTES];
    if (o->head_hex) {
        if (wubu_wizard_trace_parse_hex(o->head_hex, pinned) != WUBU_WIZARD_TRACE_OK) {
            fprintf(stderr, "wubu_wizard_train: --trace-head must be 64 hex chars\n");
            return 2;
        }
        icfg.pin_head = true;
        icfg.expected_head_hash = pinned;
    }

    static char default_out[1024];
    const char *out_path = o->out_path;
    if (!out_path || out_path[0] == '\0') {
        snprintf(default_out, sizeof(default_out), "%s.corpus", o->path);
        out_path = default_out;
    }
    int rc = wubu_wizard_trace_ingest_cli(&icfg, o->path, out_path, stdout);
    if (rc != WUBU_WIZARD_TRACE_OK) {
        fprintf(stderr, "wubu_wizard_train: trace ingest rejected (%s, rc=%d)\n",
                wubu_wizard_trace_status_name(rc), rc);
        return 1;
    }
    cfg->train_path = out_path;
    if (o->val_out && o->val_out[0]) {
        double frac = o->val_frac;
        if (wizard_split_corpus(out_path, o->val_out, frac) != 0) {
            fprintf(stderr, "wubu_wizard_train: failed to split held-out corpus %s\n",
                    o->val_out);
            return 1;
        }
        if (!cfg->val_path || cfg->val_path[0] == '\0') {
            cfg->val_path = o->val_out;
        }
        fputs("{\"mode\":\"wizard_trace_split\",\"train_path\":", stdout);
        fputc('"', stdout); fputs(out_path, stdout); fputc('"', stdout);
        fputs(",\"val_path\":", stdout);
        fputc('"', stdout); fputs(o->val_out, stdout); fputc('"', stdout);
        printf(",\"val_frac\":%.6f}\n", frac);
        fflush(stdout);
    }
    return 0;
}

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
        "  --trace PATH                verified wubu_wizard_trace JSONL to ingest\n"
        "  --trace-out PATH            deterministic training corpus output\n"
        "  --trace-val-out PATH        held-out split corpus output\n"
        "  --trace-val-frac F          held-out split fraction in (0,1)\n"
        "  --trace-owner NAME          expected trace owner\n"
        "  --trace-task ID             expected trace task id\n"
        "  --trace-min-step N          minimum allowed record step\n"
        "  --trace-max-step N          maximum allowed record step\n"
        "  --trace-max-records N       maximum allowed record count\n"
        "  --trace-expect-records N    require exactly N trace records\n"
        "  --trace-head HEX            pinned 64-hex chain head\n"
        "  --warm-start PATH           optional student checkpoint to warm-start\n"
        "  --save PATH                 distilled student checkpoint output\n"
        "  --report PATH               write the JSON report to PATH\n"
        "  --receipt PATH              write a deterministic training receipt\n"
        "  --trace-head HEX            verified trace head (64 hex chars)\n"
        "  --verify-receipt PATH       verify a receipt offline (never trains)\n"
        "  --expect-train-sha256 HEX   pin the expected corpus digest while verifying\n"
        "  --expect-checkpoint-sha256 HEX  pin the expected checkpoint digest\n"
        "  --config PATH               key=value config file (CLI overrides it)\n"
        "  --layers N --d-model N --heads N --d-ff N --vocab N --ctx N\n"
        "  --teacher-dim N             synthesized teacher tensor width\n"
        "  --steps N --batch N --teacher-steps N --warmup N --seed N\n"
        "  --lr F --lr-min F --wd F --grad-clip F\n"
        "  --curvature F --max-norm-ratio F --eps F\n"
        "  --power-iters N --max-rows N --target-row-offset N\n"
        "  --temperature F --alpha-kl F --alpha-repr F --probe-count N\n"
        "  --min-bpc-gain F --min-absorb-bpc-gain F --min-retention-bpc-gain F --bn2-max F --max-kl F --roundtrip-max-err F\n"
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
    if (strcmp(key, "receipt") == 0 || strcmp(key, "receipt_path") == 0) {
        cfg->receipt_path = val; return 0;
    }
    if (strcmp(key, "trace_head") == 0) { cfg->trace_head = val; return 0; }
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
    if (strcmp(key, "min_retention_bpc_gain") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->min_retention_bpc_gain = d; return 0;
    }
    if (strcmp(key, "min_absorb_bpc_gain") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->min_absorb_bpc_gain = d; return 0;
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
        "\"steps_run\":%llu,\"control_bpc\":%.9g,\"base_bpc\":%.9g,"
        "\"absorbed_bpc\":%.9g,"
        "\"student_bpc\":%.9g,\"bpc_gain\":%.9g,"
        "\"absorb_bpc_gain\":%.9g,"
        "\"retention_bpc_gain\":%.9g,"
        "\"initial_kl\":%.9g,\"mean_kl\":%.9g,\"max_bn2\":%.9g,"
        "\"final_train_loss\":%.9g,\"roundtrip_max_err\":%.9g,"
        "\"roundtrip_exact\":%s,\"byte_exact_reload\":%s,"
        "\"reloaded_params\":%llu,\"nan_inf_count\":%llu,"
        "\"min_bpc_gain\":%.9g,\"min_absorb_bpc_gain\":%.9g,"
        "\"min_retention_bpc_gain\":%.9g,"
        "\"bn2_max\":%.9g,\"max_kl\":%.9g,"
        "\"roundtrip_max_err_gate\":%.9g,"
        "\"train_sha256\":\"%s\",\"val_sha256\":\"%s\","
        "\"teacher_sha256\":\"%s\",\"warm_start_sha256\":\"%s\","
        "\"checkpoint_sha256\":\"%s\",\"config_sha256\":\"%s\","
        "\"trace_head\":\"%s\","
        "\"train_synthetic\":%s,\"val_synthetic\":%s}\n",
        r->status, r->curvature,
        (unsigned long long)r->rows_absorbed,
        r->spectral_energy, r->cosine_corr,
        r->absorb_max_bn2, r->absorb_mean_norm,
        (unsigned long long)r->steps_run, r->control_bpc, r->base_bpc,
        r->absorbed_bpc,
        r->student_bpc, r->bpc_gain,
        r->absorb_bpc_gain,
        r->retention_bpc_gain,
        r->initial_kl, r->mean_kl, r->max_bn2,
        r->final_train_loss, r->roundtrip_max_err,
        r->roundtrip_exact ? "true" : "false",
        r->byte_exact_reload ? "true" : "false",
        (unsigned long long)r->reloaded_params,
        (unsigned long long)r->nan_inf_count,
        cfg->min_bpc_gain, cfg->min_absorb_bpc_gain,
        cfg->min_retention_bpc_gain,
        cfg->max_bn2, cfg->max_kl, cfg->roundtrip_max_err,
        r->train_sha256, r->val_sha256,
        r->teacher_sha256, r->warm_start_sha256,
        r->checkpoint_sha256, r->config_sha256,
        r->trace_head,
        r->train_synthetic ? "true" : "false",
        r->val_synthetic ? "true" : "false");
    if (fp != stdout) fclose(fp);
    return 0;
}

static void distill_print_usage(FILE *out)
{
    fprintf(out,
        "Usage: wubu_wizard_train --distill [options]\n"
        "  --donor PATH               teacher donor shard (repeatable)\n"
        "  --donor-tensor NAME        tensor inside each donor shard\n"
        "  --make-donor PATH          write a synthetic donor shard and exit\n"
        "  --donor-index N            synthetic donor index\n"
        "  --donor-dtype f32|f16|bf16 dtype for --make-donor\n"
        "  --blend-mode flat|tangent|geodesic  teacher-logit blend strategy\n"
        "  --teacher-ensemble N       number of deterministic teachers to blend\n"
        "  --blend-curvature F        blend Poincare curvature (0 => geometry)\n"
        "  --blend-max-norm-ratio F   interior radius bound for the blend\n"
        "  --blend-temperature F      blend temperature (0 => distill temp)\n"
        "  --blend-normalize N        1 => unit-sphere teacher directions\n"
        "  --layers N --d-model N --heads N --d-ff N --vocab N --ctx N\n"
        "  --donor-rows N --donor-dim N --power-iters N\n"
        "  --steps N --batch N --teacher-steps N --teacher-batch N --seed N\n"
        "  --graft-steps N --graft-lr F --eval-tokens N\n"
        "  --curvature F --max-norm-ratio F --eps F\n"
        "  --temperature F --kl-weight F --geo-weight F --lr F --lr-min F\n"
        "  --report PATH --save PATH --config PATH\n"
        "  --help\n");
}

static int distill_set_kv(WuBuWizardDistillConfig *cfg, const char *key,
                          const char *val, char *store, size_t store_cap,
                          size_t *store_used)
{
    uint64_t u = 0u;
    double d = 0.0;
    if (strcmp(key, "donor_tensor") == 0) {
        size_t need = strlen(val) + 1u;
        if (*store_used + need > store_cap) return -1;
        char *copy = store + *store_used;
        memcpy(copy, val, need);
        *store_used += need;
        cfg->donor_tensor = copy;
        return 0;
    }
    if (strcmp(key, "save") == 0 || strcmp(key, "save_path") == 0) {
        size_t need = strlen(val) + 1u;
        if (*store_used + need > store_cap) return -1;
        char *copy = store + *store_used;
        memcpy(copy, val, need);
        *store_used += need;
        cfg->save_path = copy;
        return 0;
    }
    if (strcmp(key, "train") == 0 || strcmp(key, "train_path") == 0 ||
        strcmp(key, "val") == 0 || strcmp(key, "val_path") == 0) {
        size_t need = strlen(val) + 1u;
        if (*store_used + need > store_cap) return -1;
        char *copy = store + *store_used;
        memcpy(copy, val, need);
        *store_used += need;
        if (strncmp(key, "train", 5) == 0) cfg->train_path = copy;
        else cfg->val_path = copy;
        return 0;
    }
    if (strcmp(key, "blend_mode") == 0) {
        if (strcmp(val, "flat") == 0) cfg->blend_mode = WUBU_WIZARD_BLEND_FLAT;
        else if (strcmp(val, "tangent") == 0) cfg->blend_mode = WUBU_WIZARD_BLEND_TANGENT;
        else if (strcmp(val, "geodesic") == 0) cfg->blend_mode = WUBU_WIZARD_BLEND_GEODESIC;
        else return -1;
        return 0;
    }
    if (strcmp(key, "blend_normalize") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->blend_normalize = (uint32_t)(u ? 1u : 0u);
        return 0;
    }
    if (strcmp(key, "teacher_ensemble") == 0 || strcmp(key, "teachers") == 0) {
        if (parse_u64(val, &u) != 0 || u == 0u) return -1;
        cfg->teacher_ensemble = (size_t)u;
        return 0;
    }
    if (strcmp(key, "layers") == 0 || strcmp(key, "n_layers") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->n_layers = (uint32_t)u; return 0;
    }
    if (strcmp(key, "d_model") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->d_model = (uint32_t)u; return 0;
    }
    if (strcmp(key, "heads") == 0 || strcmp(key, "n_heads") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->n_heads = (uint32_t)u; return 0;
    }
    if (strcmp(key, "d_ff") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->d_ff = (uint32_t)u; return 0;
    }
    if (strcmp(key, "vocab") == 0 || strcmp(key, "vocab_size") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->vocab_size = (uint32_t)u; return 0;
    }
    if (strcmp(key, "ctx") == 0 || strcmp(key, "ctx_len") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->ctx_len = (uint32_t)u; return 0;
    }
    if (strcmp(key, "donor_rows") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->donor_rows = (uint32_t)u; return 0;
    }
    if (strcmp(key, "donor_dim") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->donor_dim = (uint32_t)u; return 0;
    }
    if (strcmp(key, "power_iters") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->power_iters = (uint32_t)u; return 0;
    }
    if (strcmp(key, "steps") == 0 || strcmp(key, "distill_steps") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->distill_steps = (size_t)u; return 0;
    }
    if (strcmp(key, "batch") == 0 || strcmp(key, "batch_size") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->batch_size = (uint32_t)u; return 0;
    }
    if (strcmp(key, "rollout_len") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->rollout_len = (uint32_t)u; return 0;
    }
    if (strcmp(key, "sample_temperature") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->sample_temperature = d; return 0;
    }
    if (strcmp(key, "adv_scale") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->adv_scale = d; return 0;
    }
    if (strcmp(key, "teacher_steps") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->teacher_steps = (uint32_t)u; return 0;
    }
    if (strcmp(key, "teacher_batch") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->teacher_batch = (uint32_t)u; return 0;
    }
    if (strcmp(key, "graft_steps") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->graft_steps = (size_t)u; return 0;
    }
    if (strcmp(key, "eval_tokens") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->eval_tokens = (size_t)u; return 0;
    }
    if (strcmp(key, "probe_count") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->probe_count = (size_t)u; return 0;
    }
    if (strcmp(key, "sniff_items") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->sniff_items = (size_t)u; return 0;
    }
    if (strcmp(key, "cont_len") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->cont_len = (uint32_t)u; return 0;
    }
    if (strcmp(key, "seed") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->seed = u; return 0;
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
    if (strcmp(key, "temperature") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->temperature = d; return 0;
    }
    if (strcmp(key, "kl_weight") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->kl_weight = d; return 0;
    }
    if (strcmp(key, "geo_weight") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->geo_weight = d; return 0;
    }
    if (strcmp(key, "lr") == 0 || strcmp(key, "lr_max") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->lr_max = d; return 0;
    }
    if (strcmp(key, "lr_min") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->lr_min = d; return 0;
    }
    if (strcmp(key, "graft_lr") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->graft_lr = d; return 0;
    }
    if (strcmp(key, "blend_curvature") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->blend_curvature = d; return 0;
    }
    if (strcmp(key, "blend_max_norm_ratio") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->blend_max_norm_ratio = d; return 0;
    }
    if (strcmp(key, "blend_temperature") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->blend_temperature = d; return 0;
    }
    if (strcmp(key, "min_bpc_gain") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->min_bpc_gain = d; return 0;
    }
    if (strcmp(key, "max_bpc_gap") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->max_bpc_gap = d; return 0;
    }
    if (strcmp(key, "min_teacher_agreement") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->min_teacher_agreement = d; return 0;
    }
    if (strcmp(key, "min_cont_accuracy") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->min_cont_accuracy = d; return 0;
    }
    if (strcmp(key, "max_merge_bpc_delta") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->max_merge_bpc_delta = d; return 0;
    }
    if (strcmp(key, "bn2_max") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->bn2_max = d; return 0;
    }
    if (strcmp(key, "max_sniff_regress_pp") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->max_sniff_regress_pp = d; return 0;
    }
    if (strcmp(key, "rollback_bpc_tol") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->rollback_bpc_tol = d; return 0;
    }
    return -1;
}

static int distill_main(int argc, char **argv)
{
    WuBuWizardDistillConfig cfg;
    wubu_wizard_distill_default_cfg(&cfg);
    static char store[65536];
    size_t store_used = 0u;
    const char *donors[64];
    size_t n_donors = 0u;
    const char *make_donor = NULL;
    const char *report_path = NULL;
    const char *config_path = NULL;
    uint64_t donor_index = 0u;
    WuBuShardDtype donor_dtype = WUBU_SHARD_DTYPE_F32;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--config") == 0 && i + 1 < argc) {
            config_path = argv[i + 1];
        } else if (strncmp(argv[i], "--config=", 9) == 0) {
            config_path = argv[i] + 9;
        }
    }
    if (config_path) {
        FILE *fp = fopen(config_path, "r");
        if (!fp) {
            fprintf(stderr, "wubu_wizard_train: cannot open config %s\n", config_path);
            return 2;
        }
        char line[512];
        while (fgets(line, sizeof(line), fp)) {
            char *p = line;
            while (*p == ' ' || *p == '\t') p++;
            if (*p == '#' || *p == '\n' || *p == '\0' || *p == '\r') continue;
            char *eq = strchr(p, '=');
            if (!eq) continue;
            *eq = '\0';
            char *val = eq + 1;
            while (*val == ' ' || *val == '\t') val++;
            char *end = val + strlen(val);
            while (end > val && (end[-1] == '\n' || end[-1] == '\r' ||
                                 end[-1] == ' ' || end[-1] == '\t')) *--end = '\0';
            char *kend = p + strlen(p);
            while (kend > p && (kend[-1] == ' ' || kend[-1] == '\t')) *--kend = '\0';
            if (distill_set_kv(&cfg, p, val, store, sizeof(store), &store_used) != 0) {
                fprintf(stderr, "wubu_wizard_train: bad config key %s\n", p);
                fclose(fp);
                return 2;
            }
        }
        fclose(fp);
    }

    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
            distill_print_usage(stdout);
            return 0;
        }
        if (strcmp(arg, "--distill") == 0) continue;
        if (strcmp(arg, "--config") == 0) { i++; continue; }
        if (strncmp(arg, "--config=", 9) == 0) continue;

        char keybuf[128];
        const char *val = NULL;
        if (strncmp(arg, "--", 2) != 0) {
            fprintf(stderr, "wubu_wizard_train: unexpected argument: %s\n", arg);
            return 2;
        }
        const char *eq = strchr(arg + 2, '=');
        if (eq) {
            size_t klen = (size_t)(eq - (arg + 2));
            if (klen >= sizeof(keybuf)) klen = sizeof(keybuf) - 1u;
            memcpy(keybuf, arg + 2, klen);
            keybuf[klen] = '\0';
            val = eq + 1;
        } else {
            if (i + 1 >= argc) {
                fprintf(stderr, "wubu_wizard_train: missing value for %s\n", arg);
                return 2;
            }
            size_t klen = strlen(arg + 2);
            if (klen >= sizeof(keybuf)) klen = sizeof(keybuf) - 1u;
            memcpy(keybuf, arg + 2, klen);
            keybuf[klen] = '\0';
            val = argv[++i];
        }
        for (size_t k = 0u; keybuf[k]; k++) {
            if (keybuf[k] == '-') keybuf[k] = '_';
        }

        if (strcmp(keybuf, "donor") == 0) {
            if (n_donors >= 64u) {
                fprintf(stderr, "wubu_wizard_train: too many --donor paths\n");
                return 2;
            }
            size_t need = strlen(val) + 1u;
            if (store_used + need > sizeof(store)) {
                fprintf(stderr, "wubu_wizard_train: string store exhausted\n");
                return 2;
            }
            char *copy = store + store_used;
            memcpy(copy, val, need);
            store_used += need;
            donors[n_donors++] = copy;
            continue;
        }
        if (strcmp(keybuf, "make_donor") == 0) { make_donor = val; continue; }
        if (strcmp(keybuf, "report") == 0) { report_path = val; continue; }
        if (strcmp(keybuf, "donor_index") == 0) {
            if (parse_u64(val, &donor_index) != 0) {
                fprintf(stderr, "wubu_wizard_train: bad --donor-index\n");
                return 2;
            }
            continue;
        }
        if (strcmp(keybuf, "donor_dtype") == 0) {
            if (strcmp(val, "f32") == 0) donor_dtype = WUBU_SHARD_DTYPE_F32;
            else if (strcmp(val, "f16") == 0) donor_dtype = WUBU_SHARD_DTYPE_F16;
            else if (strcmp(val, "bf16") == 0) donor_dtype = WUBU_SHARD_DTYPE_BF16;
            else {
                fprintf(stderr, "wubu_wizard_train: bad donor dtype: %s\n", val);
                return 2;
            }
            continue;
        }
        if (distill_set_kv(&cfg, keybuf, val, store, sizeof(store),
                           &store_used) != 0) {
            fprintf(stderr, "wubu_wizard_train: unknown or invalid option --%s\n",
                    keybuf);
            return 2;
        }
    }

    /* Teacher-shard contract: the donor tensor is [vocab x d_model]. */
    cfg.donor_rows = cfg.vocab_size;
    cfg.donor_dim = cfg.d_model;

    if (make_donor) {
        if (wubu_wizard_distill_export_teacher_shard(make_donor, &cfg,
                                                     (uint32_t)donor_index,
                                                     donor_dtype) != 0) {
            fprintf(stderr, "wubu_wizard_train: failed to write donor shard %s\n",
                    make_donor);
            return 1;
        }
        printf("wrote synthetic donor shard %s\n", make_donor);
        return 0;
    }

    if (n_donors == 0u) {
        fprintf(stderr, "wubu_wizard_train: at least one --donor PATH is required\n");
        return 2;
    }
    cfg.donor_paths = donors;
    cfg.n_donors = n_donors;

    WuBuWizardDistillReport report;
    int rc = wubu_wizard_distill_run(&cfg, &report);
    if (wubu_wizard_distill_write_report(&cfg, &report, report_path) != 0) {
        fprintf(stderr, "wubu_wizard_train: failed to write distill report\n");
        return 1;
    }
    if (rc != 0) {
        fprintf(stderr,
                "wubu_wizard_train: DISTILL GATE FAILED status=%d "
                "agreement=%.6f bpc_gain=%.6f bpc_gap=%.6f "
                "rollback_restored=%s\n",
                report.status, report.teacher_agreement, report.bpc_gain,
                report.bpc_gap, report.rollback_restored ? "true" : "false");
        return 1;
    }
    return 0;
}

static void self_teacher_print_usage(FILE *out)
{
    fprintf(out,
        "Usage: wubu_wizard_train --self-teacher [options]\n"
        "  --warmup-steps N           plain CE warmup before the self-teacher loop\n"
        "  --warmup-lr F              LR for the CE warmup (0 => lr)\n"
        "  --lr-warmup-steps N        LR warmup over the self-teacher steps\n"
        "  --steps N                  privileged self-teacher steps\n"
        "  --batch N                  rollouts per step\n"
        "  --max-trajectory-tokens N  cap; reaching it without terminator rejects\n"
        "  --min-outcome-tokens N     answer bytes required before the terminator\n"
        "  --feedback-tokens N        privileged feedback span (teacher only)\n"
        "  --outcome-terminator C     byte that closes a complete answer\n"
        "  --privileged-marker C      teacher-view prefix marker\n"
        "  --sample-temperature F --temperature F\n"
        "  --outcome-weight-base F --outcome-weight-scale F\n"
        "  --outcome-weight-min F --outcome-weight-max F --advantage-eps F\n"
        "  --teacher-gate-margin F   required oracle-NLL gain to distill a position\n"
        "  --teacher-gate-compatibility 0|1  also require the teacher KL step to reduce oracle CE\n"
        "  --distill-empty-step-noop 0|1     skip the student update when no target was kept\n"
        "  --teacher-target-oracle 0|1       gated positions use a hard oracle-byte target\n"
        "  --oracle-target-gap F             oracle-vs-zero logit gap at temperature 1\n"
        "  --consensus-samples N      tutor rollouts per question (k; <2 disables)\n"
        "  --consensus-threshold F    required modal answer fraction in (0,1]\n"
        "  --teacher-adapt-steps N    privileged teacher adaptation updates per step\n"
        "  --teacher-adapt-lr F       teacher adaptation learning rate\n"
        "  --teacher-adapt-kl-weight F  teacher proximity KL toward frozen student\n"
        "  --drift-control 0|1        measure the matched zero-kept control run\n"
        "  --layers N --d-model N --heads N --d-ff N --vocab N --ctx N\n"
        "  --corpus-bytes N --eval-tokens N --eval-stride N\n"
        "  --lr F --lr-min F --wd F --grad-clip F\n"
        "  --curvature F --max-norm-ratio F --eps F\n"
        "  --min-bpc-gain F --bn2-max F --seed N\n"
        "  --train PATH --val PATH --save PATH --report PATH --config PATH\n"
        "  --help\n");
}

static int parse_byte_value(const char *s, uint8_t *out)
{
    if (!s || !out || !s[0]) return -1;
    if (s[1] == '\0') { *out = (uint8_t)s[0]; return 0; }
    uint64_t u = 0u;
    if (parse_u64(s, &u) != 0 || u > 255u) return -1;
    *out = (uint8_t)u;
    return 0;
}

static int self_teacher_set_kv(WuBuWizardSelfTeacherConfig *cfg,
                               const char *key, const char *val,
                               char *store, size_t store_cap,
                               size_t *store_used)
{
    uint64_t u = 0u;
    double d = 0.0;
    if (strcmp(key, "train") == 0 || strcmp(key, "train_path") == 0 ||
        strcmp(key, "val") == 0 || strcmp(key, "val_path") == 0 ||
        strcmp(key, "save") == 0 || strcmp(key, "save_path") == 0) {
        size_t need = strlen(val) + 1u;
        if (*store_used + need > store_cap) return -1;
        char *copy = store + *store_used;
        memcpy(copy, val, need);
        *store_used += need;
        if (strncmp(key, "train", 5) == 0) cfg->train_path = copy;
        else if (strncmp(key, "val", 3) == 0) cfg->val_path = copy;
        else cfg->save_path = copy;
        return 0;
    }
    if (strcmp(key, "layers") == 0 || strcmp(key, "n_layers") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->n_layers = (uint32_t)u; return 0;
    }
    if (strcmp(key, "d_model") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->d_model = (uint32_t)u; return 0;
    }
    if (strcmp(key, "heads") == 0 || strcmp(key, "n_heads") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->n_heads = (uint32_t)u; return 0;
    }
    if (strcmp(key, "d_ff") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->d_ff = (uint32_t)u; return 0;
    }
    if (strcmp(key, "vocab") == 0 || strcmp(key, "vocab_size") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->vocab_size = (uint32_t)u; return 0;
    }
    if (strcmp(key, "ctx") == 0 || strcmp(key, "ctx_len") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->ctx_len = (uint32_t)u; return 0;
    }
    if (strcmp(key, "corpus_bytes") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->corpus_bytes = (size_t)u; return 0;
    }
    if (strcmp(key, "eval_tokens") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->eval_tokens = (size_t)u; return 0;
    }
    if (strcmp(key, "eval_stride") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->eval_stride = (size_t)u; return 0;
    }
    if (strcmp(key, "warmup_steps") == 0 || strcmp(key, "ce_warmup_steps") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->ce_warmup_steps = (size_t)u; return 0;
    }
    if (strcmp(key, "lr_warmup_steps") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->lr_warmup_steps = (size_t)u; return 0;
    }
    if (strcmp(key, "steps") == 0 || strcmp(key, "distill_steps") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->distill_steps = (size_t)u; return 0;
    }
    if (strcmp(key, "batch") == 0 || strcmp(key, "batch_size") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->batch_size = (uint32_t)u; return 0;
    }
    if (strcmp(key, "max_trajectory_tokens") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->max_trajectory_tokens = (uint32_t)u; return 0;
    }
    if (strcmp(key, "min_outcome_tokens") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->min_outcome_tokens = (uint32_t)u; return 0;
    }
    if (strcmp(key, "feedback_tokens") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->feedback_tokens = (uint32_t)u; return 0;
    }
    if (strcmp(key, "outcome_terminator") == 0) {
        return parse_byte_value(val, &cfg->outcome_terminator);
    }
    if (strcmp(key, "privileged_marker") == 0) {
        return parse_byte_value(val, &cfg->privileged_marker);
    }
    if (strcmp(key, "sample_temperature") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->sample_temperature = d; return 0;
    }
    if (strcmp(key, "temperature") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->temperature = d; return 0;
    }
    if (strcmp(key, "lr") == 0 || strcmp(key, "lr_max") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->lr_max = d; return 0;
    }
    if (strcmp(key, "warmup_lr") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->warmup_lr = d; return 0;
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
    if (strcmp(key, "advantage_eps") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->advantage_eps = d; return 0;
    }
    if (strcmp(key, "outcome_weight_base") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->outcome_weight_base = d; return 0;
    }
    if (strcmp(key, "outcome_weight_scale") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->outcome_weight_scale = d; return 0;
    }
    if (strcmp(key, "outcome_weight_min") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->outcome_weight_min = d; return 0;
    }
    if (strcmp(key, "outcome_weight_max") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->outcome_weight_max = d; return 0;
    }
    if (strcmp(key, "teacher_gate_margin") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->teacher_gate_margin = d; return 0;
    }
    if (strcmp(key, "teacher_gate_compatibility") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->teacher_gate_compatibility = (uint32_t)(u != 0u); return 0;
    }
    if (strcmp(key, "distill_empty_step_noop") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->distill_empty_step_noop = (uint32_t)(u != 0u); return 0;
    }
    if (strcmp(key, "teacher_target_oracle") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->teacher_target_oracle = (uint32_t)(u != 0u); return 0;
    }
    if (strcmp(key, "oracle_target_gap") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->oracle_target_gap = d; return 0;
    }
    if (strcmp(key, "consensus_samples") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->consensus_samples = (uint32_t)u; return 0;
    }
    if (strcmp(key, "consensus_threshold") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->consensus_threshold = d; return 0;
    }
    if (strcmp(key, "teacher_adapt_steps") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->teacher_adapt_steps = (uint32_t)u; return 0;
    }
    if (strcmp(key, "teacher_adapt_lr") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->teacher_adapt_lr = d; return 0;
    }
    if (strcmp(key, "teacher_adapt_kl_weight") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->teacher_adapt_kl_weight = d; return 0;
    }
    if (strcmp(key, "drift_control") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->drift_control = (u != 0u); return 0;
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
    if (strcmp(key, "min_bpc_gain") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->min_bpc_gain = d; return 0;
    }
    if (strcmp(key, "bn2_max") == 0) {
        if (parse_double(val, &d) != 0) return -1;
        cfg->bn2_max = d; return 0;
    }
    if (strcmp(key, "seed") == 0) {
        if (parse_u64(val, &u) != 0) return -1;
        cfg->seed = u; return 0;
    }
    return -1;
}

static int self_teacher_main(int argc, char **argv)
{
    WuBuWizardSelfTeacherConfig cfg;
    wubu_wizard_self_teacher_default_cfg(&cfg);
    static char store[65536];
    size_t store_used = 0u;
    const char *report_path = NULL;
    const char *config_path = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--config") == 0 && i + 1 < argc) {
            config_path = argv[i + 1];
        } else if (strncmp(argv[i], "--config=", 9) == 0) {
            config_path = argv[i] + 9;
        }
    }
    if (config_path) {
        FILE *fp = fopen(config_path, "r");
        if (!fp) {
            fprintf(stderr, "wubu_wizard_train: cannot open config %s\n",
                    config_path);
            return 2;
        }
        char line[512];
        while (fgets(line, sizeof(line), fp)) {
            char *p = line;
            while (*p == ' ' || *p == '\t') p++;
            if (*p == '#' || *p == '\n' || *p == '\0' || *p == '\r') continue;
            char *eq = strchr(p, '=');
            if (!eq) continue;
            *eq = '\0';
            char *val = eq + 1;
            while (*val == ' ' || *val == '\t') val++;
            char *end = val + strlen(val);
            while (end > val && (end[-1] == '\n' || end[-1] == '\r' ||
                                 end[-1] == ' ' || end[-1] == '\t')) *--end = '\0';
            char *kend = p + strlen(p);
            while (kend > p && (kend[-1] == ' ' || kend[-1] == '\t')) *--kend = '\0';
            if (self_teacher_set_kv(&cfg, p, val, store, sizeof(store),
                                    &store_used) != 0) {
                fprintf(stderr, "wubu_wizard_train: bad config key %s\n", p);
                fclose(fp);
                return 2;
            }
        }
        fclose(fp);
    }

    uint32_t self_teacher_flags = 0u;
    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
            self_teacher_print_usage(stdout);
            return 0;
        }
        if (strcmp(arg, "--self-teacher") == 0) {
            self_teacher_flags++;
            continue;
        }
        if (strcmp(arg, "--config") == 0) { i++; continue; }
        if (strncmp(arg, "--config=", 9) == 0) continue;

        char keybuf[128];
        const char *val = NULL;
        if (strncmp(arg, "--", 2) != 0) {
            fprintf(stderr, "wubu_wizard_train: unexpected argument: %s\n", arg);
            return 2;
        }
        const char *eq = strchr(arg + 2, '=');
        if (eq) {
            size_t klen = (size_t)(eq - (arg + 2));
            if (klen >= sizeof(keybuf)) klen = sizeof(keybuf) - 1u;
            memcpy(keybuf, arg + 2, klen);
            keybuf[klen] = '\0';
            val = eq + 1;
        } else {
            if (i + 1 >= argc) {
                fprintf(stderr, "wubu_wizard_train: missing value for %s\n", arg);
                return 2;
            }
            size_t klen = strlen(arg + 2);
            if (klen >= sizeof(keybuf)) klen = sizeof(keybuf) - 1u;
            memcpy(keybuf, arg + 2, klen);
            keybuf[klen] = '\0';
            val = argv[++i];
        }
        for (size_t k = 0u; keybuf[k]; k++) {
            if (keybuf[k] == '-') keybuf[k] = '_';
        }
        if (strcmp(keybuf, "report") == 0) { report_path = val; continue; }
        if (self_teacher_set_kv(&cfg, keybuf, val, store, sizeof(store),
                                &store_used) != 0) {
            fprintf(stderr, "wubu_wizard_train: unknown or invalid option --%s\n",
                    keybuf);
            return 2;
        }
    }

    if (self_teacher_flags > 1u) {
        fprintf(stderr, "wubu_wizard_train: duplicate --self-teacher flag\n");
        return 2;
    }

    WuBuWizardSelfTeacherReport report;
    int rc = wubu_wizard_self_teacher_run(&cfg, &report);
    if (wubu_wizard_self_teacher_write_report(&cfg, &report, report_path) != 0) {
        fprintf(stderr, "wubu_wizard_train: failed to write self-teacher report\n");
        return 1;
    }
    if (rc != 0) {
        fprintf(stderr,
                "wubu_wizard_train: SELF-TEACHER GATE FAILED status=%d "
                "baseline_bpc=%.6f student_bpc=%.6f gain=%.6f "
                "accepted=%zu truncated=%zu reasoning_only=%zu leak=%llu\n",
                report.status, report.baseline_bpc, report.student_bpc,
                report.bpc_gain, report.trajectories_accepted,
                report.truncated_rejected, report.reasoning_only_rejected,
                (unsigned long long)report.feedback_leak_count);
        return 1;
    }
    return 0;
}

int main(int argc, char **argv)
{
    int cli_mode = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--self-teacher") == 0) { cli_mode = 1; break; }
        if (strcmp(argv[i], "--distill") == 0) { cli_mode = 2; break; }
    }
    if (cli_mode == 1) return self_teacher_main(argc, argv);
    if (cli_mode == 2) return distill_main(argc, argv);

    WuBuWizardTrainConfig cfg;
    wubu_wizard_train_default_cfg(&cfg);
    WizardTraceCliOptions tcli;
    wizard_trace_cli_default(&tcli);

    static char string_store[65536];
    size_t store_used = 0u;
    const char *config_path = NULL;
    const char *make_teacher = NULL;
    const char *report_path = NULL;
    const char *verify_receipt_path = NULL;
    const char *expect_train_sha256 = NULL;
    const char *expect_checkpoint_sha256 = NULL;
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
        if (strcmp(key, "verify_receipt") == 0) { verify_receipt_path = val; continue; }
        if (strcmp(key, "expect_train_sha256") == 0) { expect_train_sha256 = val; continue; }
        if (strcmp(key, "expect_checkpoint_sha256") == 0) {
            expect_checkpoint_sha256 = val; continue;
        }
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
        if (strcmp(key, "trace") == 0) { tcli.path = val; continue; }
        if (strcmp(key, "trace_out") == 0) { tcli.out_path = val; continue; }
        if (strcmp(key, "trace_val_out") == 0) { tcli.val_out = val; continue; }
        if (strcmp(key, "trace_owner") == 0) { tcli.owner = val; continue; }
        if (strcmp(key, "trace_task") == 0) { tcli.task = val; continue; }
        if (strcmp(key, "trace_head") == 0) { tcli.head_hex = val; }
        if (strcmp(key, "trace_min_step") == 0) {
            if (parse_u64(val, &tcli.min_step) != 0) return 2;
            tcli.has_min_step = true;
            continue;
        }
        if (strcmp(key, "trace_max_step") == 0) {
            if (parse_u64(val, &tcli.max_step) != 0) return 2;
            tcli.has_max_step = true;
            continue;
        }
        if (strcmp(key, "trace_max_records") == 0) {
            if (parse_u64(val, &tcli.max_records) != 0) return 2;
            tcli.has_max_records = true;
            continue;
        }
        if (strcmp(key, "trace_expect_records") == 0) {
            if (parse_u64(val, &tcli.expected_records) != 0) return 2;
            tcli.has_expected_records = true;
            continue;
        }
        if (strcmp(key, "trace_val_frac") == 0) {
            if (parse_double(val, &tcli.val_frac) != 0) return 2;
            continue;
        }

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

    if (verify_receipt_path) {
        int vrc = wubu_wizard_train_verify_receipt(verify_receipt_path, &cfg,
                                                   expect_train_sha256,
                                                   expect_checkpoint_sha256);
        if (vrc != 0) {
            fprintf(stderr, "wubu_wizard_train: RECEIPT MISMATCH (%s)\n",
                    verify_receipt_path);
            return 1;
        }
        printf("MATCH %s\n", verify_receipt_path);
        return 0;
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

    if (tcli.path) {
        int trc = wizard_apply_trace_cli(&tcli, &cfg);
        if (trc != 0) return trc;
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
                "(bpc_gain=%.6f min=%.6f absorb_gain=%.6f absorb_min=%.6f "
                "retention_gain=%.6f retention_min=%.6f "
                "max_bn2=%.6f gate=%.6f "
                "mean_kl=%.6f gate=%.6f roundtrip_err=%.3e gate=%.3e "
                "byte_exact_reload=%s)\n",
                report.bpc_gain, cfg.min_bpc_gain,
                report.absorb_bpc_gain, cfg.min_absorb_bpc_gain,
                report.retention_bpc_gain, cfg.min_retention_bpc_gain,
                report.max_bn2, cfg.max_bn2,
                report.mean_kl, cfg.max_kl, report.roundtrip_max_err,
                cfg.roundtrip_max_err,
                report.byte_exact_reload ? "true" : "false");
        return 1;
    }
    if (cfg.receipt_path && cfg.receipt_path[0]) {
        if (wubu_wizard_train_write_receipt(&cfg, &report,
                                            cfg.receipt_path) != 0) {
            fprintf(stderr, "wubu_wizard_train: failed to write receipt: %s\n",
                    cfg.receipt_path);
            return 1;
        }
    }
    return 0;
}
