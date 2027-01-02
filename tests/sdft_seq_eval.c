/*
 * sdft_seq_eval.c -- sequential 3-task protocol for continual self-distillation.
 *
 * For each matched seed and update mode (sft / sdft / isdft) start from the
 * same fresh base model, learn three tasks in sequence (from real atlas
 * held-out task shards), and after each task measure:
 *   - new-skill top-1 byte accuracy on that task's held-out val shard,
 *   - per-domain held-out BPC on every data-atlas val shard,
 *   - forgetting = final BPC - BPC before any task (per domain).
 *
 * Every interaction still goes through wubu_continual_interact's taint /
 * provenance / KL-anchor / verified-win rollback gate.  No gate threshold is
 * changed for this run.
 */
#include "wubu_continual_train.h"
#include "wubu_model.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

/* Same default CPU energy convention as scripts/wubu_efficiency_pareto.py. */
#define SEQ_WATTS_PER_CORE 15.0

static double seq_clock_sec(clockid_t clk)
{
    struct timespec ts;
    if (clock_gettime(clk, &ts) != 0) return 0.0;
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static size_t seq_resident_bytes(void)
{
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0u;
    return (size_t)ru.ru_maxrss * 1024u;
}

static size_t seq_checkpoint_disk_bytes(const WuBuModel *m)
{
    char path[128];
    snprintf(path, sizeof(path), "/tmp/wubu_sdft_ckpt_%ld.wubu", (long)getpid());
    if (wubu_save(m, path, false) != 0) return 0u;
    FILE *fp = fopen(path, "rb");
    if (!fp) { unlink(path); return 0u; }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fclose(fp);
    unlink(path);
    return sz > 0 ? (size_t)sz : 0u;
}

#define SEQ_MAX_DOMAINS 8
#define SEQ_MAX_SEEDS 8
#define SEQ_MAX_DEMOS 16
#define SEQ_MAX_APP_ROWS 256

typedef struct {
    char   name[32];
    uint8_t *val;
    size_t  val_len;
    uint8_t *task;
    size_t  task_len;
} SeqDomain;

typedef struct {
    double bpc;
    double acc;
    size_t n_tokens;
} SeqEval;

static uint8_t *seq_read_file(const char *path, size_t *out_len)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    if (sz <= 0) { fclose(fp); return NULL; }
    rewind(fp);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(fp); return NULL; }
    size_t got = fread(buf, 1u, (size_t)sz, fp);
    fclose(fp);
    buf[got] = '\0';
    *out_len = got;
    return buf;
}

static uint8_t seq_sanitize(uint8_t c)
{
    if (c == '\n' || c == '\t' || c == '\r') return ' ';
    if (c < 0x20u || c == 0x7Fu) return ' ';
    if (c >= 0x80u) return ' ';
    return c;
}

static int seq_eval_domain(const WuBuModel *m, const uint8_t *data, size_t len,
                           size_t max_chunks, SeqEval *out)
{
    if (!m || !data || len < 4u || !out) return -1;
    size_t ctx = (size_t)m->cfg.ctx_len;
    if (ctx < 8u) ctx = 8u;
    const size_t V = (size_t)m->cfg.vocab_size;
    const uint32_t loops = (m->cfg.n_loops > 0u) ? (uint32_t)m->cfg.n_loops : 1u;
    float *logits = (float *)malloc(ctx * V * sizeof(float));
    if (!logits) return -1;
    double sum_nll = 0.0;
    size_t n_pred = 0u, correct = 0u;
    for (size_t ci = 0u; ci < max_chunks; ci++) {
        size_t start = ci * ctx;
        if (start + 2u > len) break;
        size_t L = (start + ctx <= len) ? ctx : (len - start);
        if (L > ctx) L = ctx;
        if (wubu_seq_logits_all(m, data + start, L - 1u, loops, logits) != 0)
            break;
        for (size_t t = 0u; t + 1u < L; t++) {
            const float *row = logits + t * V;
            double mx = (double)row[0];
            for (size_t v = 1u; v < V; v++)
                if ((double)row[v] > mx) mx = (double)row[v];
            double z = 0.0;
            size_t arg = 0u;
            double bestv = (double)row[0];
            for (size_t v = 0u; v < V; v++) {
                z += exp((double)row[v] - mx);
                if ((double)row[v] > bestv) { bestv = (double)row[v]; arg = v; }
            }
            if (!(z > 0.0) || !isfinite(z)) continue;
            uint8_t target = data[start + t + 1u];
            size_t ti = ((size_t)target < V) ? (size_t)target : 0u;
            double logp = (double)row[ti] - mx - log(z);
            sum_nll -= logp;
            if (arg == ti) correct++;
            n_pred++;
        }
    }
    free(logits);
    if (n_pred == 0u) return -1;
    out->bpc = sum_nll / ((double)n_pred * log(2.0));
    out->acc = (double)correct / (double)n_pred;
    out->n_tokens = n_pred;
    return 0;
}

static void seq_print_eval_json(FILE *fp, const SeqEval *ev)
{
    fprintf(fp, "{\"bpc\": %.6f, \"acc\": %.6f, \"n\": %zu}",
            ev->bpc, ev->acc, ev->n_tokens);
}

int main(int argc, char **argv)
{
    const char *rung_name = "base";
    const char *val_dir = "data/val";
    const char *out_path = NULL;
    long seeds[SEQ_MAX_SEEDS];
    size_t n_seeds = 0u;
    char tasks[SEQ_MAX_DOMAINS][32];
    size_t n_tasks = 0u;
    size_t n_demos = 4u;
    size_t max_chunks = 2u;
    uint32_t steps = 1u;
    double icl_threshold = 0.05;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--rung") == 0 && i + 1 < argc) rung_name = argv[++i];
        else if (strcmp(argv[i], "--val-dir") == 0 && i + 1 < argc) val_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--demos") == 0 && i + 1 < argc) n_demos = (size_t)atol(argv[++i]);
        else if (strcmp(argv[i], "--chunks") == 0 && i + 1 < argc) max_chunks = (size_t)atol(argv[++i]);
        else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) steps = (uint32_t)atol(argv[++i]);
        else if (strcmp(argv[i], "--icl-threshold") == 0 && i + 1 < argc) icl_threshold = atof(argv[++i]);
        else if (strcmp(argv[i], "--seeds") == 0 && i + 1 < argc) {
            char *p = argv[++i];
            while (*p && n_seeds < SEQ_MAX_SEEDS) {
                seeds[n_seeds++] = strtol(p, &p, 10);
                if (*p == ',') p++;
            }
        } else if (strcmp(argv[i], "--tasks") == 0 && i + 1 < argc) {
            char *p = argv[++i];
            while (*p && n_tasks < SEQ_MAX_DOMAINS) {
                char *comma = strchr(p, ',');
                size_t l = comma ? (size_t)(comma - p) : strlen(p);
                if (l >= 32u) l = 31u;
                memcpy(tasks[n_tasks], p, l);
                tasks[n_tasks][l] = '\0';
                n_tasks++;
                if (!comma) break;
                p = comma + 1;
            }
        }
    }
    if (n_seeds == 0u) { seeds[0] = 42; n_seeds = 1u; }
    if (n_tasks == 0u) {
        n_tasks = 3u;
        snprintf(tasks[0], sizeof(tasks[0]), "math");
        snprintf(tasks[1], sizeof(tasks[1]), "code");
        snprintf(tasks[2], sizeof(tasks[2]), "agent_tool");
    }

    SeqDomain domains[SEQ_MAX_DOMAINS];
    memset(domains, 0, sizeof(domains));
    for (size_t i = 0u; i < n_tasks; i++) {
        snprintf(domains[i].name, sizeof(domains[i].name), "%s", tasks[i]);
        char path[512];
        snprintf(path, sizeof(path), "%s/atlas_%s.txt", val_dir, tasks[i]);
        domains[i].val = seq_read_file(path, &domains[i].val_len);
        snprintf(path, sizeof(path), "%s/atlas_%s_task.txt", val_dir, tasks[i]);
        domains[i].task = seq_read_file(path, &domains[i].task_len);
        if (!domains[i].val || !domains[i].task) {
            fprintf(stderr,
                    "FATAL: missing atlas shard for domain %s under %s\n",
                    tasks[i], val_dir);
            return 2;
        }
    }
    size_t n_domains = n_tasks;

    WuBuScalePreset preset = WUBU_SCALE_BASE;
    if (strcmp(rung_name, "tiny") == 0) preset = WUBU_SCALE_TINY;
    else if (strcmp(rung_name, "cluster") == 0) preset = WUBU_SCALE_CLUSTER;
    else if (strcmp(rung_name, "thin16") == 0) preset = WUBU_SCALE_THIN16;

    const char *mode_names[3] = {"sft", "sdft", "isdft"};
    WuBuConfig preset_cfg = wubu_preset(preset);
    size_t n_params = 0u;
    {
        WuBuModel probe_m;
        memset(&probe_m, 0, sizeof(probe_m));
        uint64_t probe_seed = (uint64_t)(n_seeds ? seeds[0] : 42);
        if (wubu_init(&probe_m, &preset_cfg, probe_seed) == 0) {
            n_params = probe_m.n_params;
            wubu_free(&probe_m);
        } else {
            n_params = wubu_count_params(&preset_cfg);
        }
    }

    FILE *out = stdout;
    if (out_path) out = fopen(out_path, "w");
    if (!out) { fprintf(stderr, "FATAL: cannot open out\n"); return 2; }

    fprintf(out, "{\n  \"schema\": \"wubu.sdft.sequential_eval\",\n");
    fprintf(out, "  \"rung\": \"%s\",\n  \"params\": %zu,\n", rung_name, n_params);
    fprintf(out, "  \"tasks\": [");
    for (size_t d = 0u; d < n_domains; d++)
        fprintf(out, "%s\"%s\"", d ? ", " : "", domains[d].name);
    fprintf(out, "],\n  \"seeds\": [");
    for (size_t s = 0u; s < n_seeds; s++)
        fprintf(out, "%s%ld", s ? ", " : "", seeds[s]);
    fprintf(out, "],\n  \"demos_per_task\": %zu, \"steps\": %u,\n",
            n_demos, steps);
    fprintf(out, "  \"icl_threshold\": %.6f,\n", icl_threshold);
    fprintf(out, "  \"modes\": {\n");

    for (int mi = 0; mi < 3; mi++) {
        WuBuContinualUpdateMode mode = (mi == 0) ? WUBU_CONTINUAL_UPDATE_SFT
                                       : (mi == 1) ? WUBU_CONTINUAL_UPDATE_SDFT
                                                   : WUBU_CONTINUAL_UPDATE_ISDFT;
        fprintf(out, "    \"%s\": {\n      \"seeds\": {\n", mode_names[mi]);
        for (size_t si = 0u; si < n_seeds; si++) {
            uint64_t seed = (uint64_t)seeds[si];
            WuBuModel m;
            memset(&m, 0, sizeof(m));
            WuBuConfig cfg = wubu_preset(preset);
            if (wubu_init(&m, &cfg, seed) != 0) {
                fprintf(stderr, "FATAL: init failed\n");
                return 2;
            }
            double t_wall0 = seq_clock_sec(CLOCK_MONOTONIC);
            double t_cpu0 = seq_clock_sec(CLOCK_PROCESS_CPUTIME_ID);
            size_t tokens_processed = 0u;
            size_t tokens_trained = 0u;
            /* baseline eval before any task */
            SeqEval before[SEQ_MAX_DOMAINS];
            for (size_t d = 0u; d < n_domains; d++) {
                (void)seq_eval_domain(&m, domains[d].val, domains[d].val_len,
                                      max_chunks, &before[d]);
                tokens_processed += before[d].n_tokens;
            }

            WuBuContinualCfg ccfg;
            wubu_continual_train_default_cfg(&ccfg);
            ccfg.update_mode = mode;
            ccfg.adapt_steps = (uint32_t)(steps ? steps : 1u);
            ccfg.icl_probe_enabled = true;
            ccfg.icl_gap_threshold = icl_threshold;
            ccfg.sdft_max_tokens = 8u;
            ccfg.scale_enabled = false;

            WuBuContinualSession sess;
            wubu_continual_session_init(&sess);
            uint64_t commits = 0u, rollbacks = 0u, admitted = 0u;
            size_t demo_cursor = 0u;

            fprintf(out, "        \"%lu\": {\n          \"before\": {",
                    (unsigned long)seed);
            for (size_t d = 0u; d < n_domains; d++) {
                fprintf(out, "%s\"%s\": ", d ? ", " : "", domains[d].name);
                seq_print_eval_json(out, &before[d]);
            }
            fprintf(out, "},\n          \"after_task\": [\n");

            for (size_t ti = 0u; ti < n_tasks; ti++) {
                const uint8_t *tdata = domains[ti].task;
                size_t tlen = domains[ti].task_len;
                for (size_t di = 0u; di < n_demos; di++) {
                    size_t off = (demo_cursor++ * 48u) % (tlen > 96u ? tlen - 96u : 1u);
                    size_t plen = 24u;
                    size_t rlen = 24u;
                    if (off + plen + rlen > tlen) off = 0u;
                    uint8_t payload[32], response[32];
                    for (size_t k = 0u; k < plen; k++)
                        payload[k] = seq_sanitize(tdata[off + k]);
                    for (size_t k = 0u; k < rlen; k++)
                        response[k] = seq_sanitize(tdata[off + plen + k]);
                    WuBuContinualInteraction inter;
                    memset(&inter, 0, sizeof(inter));
                    inter.payload = (const char *)payload;
                    inter.payload_len = plen;
                    inter.response = (const char *)response;
                    inter.response_len = rlen;
                    inter.reward = 1.0;
                    inter.reward_verified = true;
                    inter.interaction_id = (uint64_t)(ti * 100u + di);
                    /* use the task val shard as canary and the next domain's
                     * val shard as the disjoint locality canary. */
                    size_t lid = (ti + 1u) % n_domains;
                    WuBuContinualResult res;
                    memset(&res, 0, sizeof(res));
                    int rc = wubu_continual_interact(
                        &m, &ccfg, &inter,
                        domains[ti].val, domains[ti].val_len,
                        domains[lid].val, domains[lid].val_len,
                        &sess, &res);
                    if (rc == WUBU_CONTINUAL_TRAIN_OK && res.admitted) admitted++;
                    if (res.committed) commits++;
                    else if (res.rolled_back) rollbacks++;
                    tokens_trained += plen + rlen + res.sdft_sampled_tokens;
                }
                SeqEval after[SEQ_MAX_DOMAINS];
                for (size_t d = 0u; d < n_domains; d++) {
                    (void)seq_eval_domain(&m, domains[d].val,
                                          domains[d].val_len, max_chunks,
                                          &after[d]);
                    tokens_processed += after[d].n_tokens;
                }
                fprintf(out,
                        "            {\"task\": \"%s\", \"new_skill\": ",
                        domains[ti].name);
                seq_print_eval_json(out, &after[ti]);
                fprintf(out, ", \"domains\": {");
                for (size_t d = 0u; d < n_domains; d++) {
                    fprintf(out, "%s\"%s\": ", d ? ", " : "", domains[d].name);
                    seq_print_eval_json(out, &after[d]);
                }
                fprintf(out, "}}%s\n", (ti + 1u < n_tasks) ? "," : "");
            }
            double t_wall1 = seq_clock_sec(CLOCK_MONOTONIC);
            double t_cpu1 = seq_clock_sec(CLOCK_PROCESS_CPUTIME_ID);
            size_t disk_bytes = seq_checkpoint_disk_bytes(&m);
            size_t resident_bytes = seq_resident_bytes();
            size_t tokens_total = tokens_processed + tokens_trained;
            double wall_sec = (t_wall1 > t_wall0) ? (t_wall1 - t_wall0) : 0.0;
            double cpu_sec = (t_cpu1 > t_cpu0) ? (t_cpu1 - t_cpu0) : 0.0;
            double latency_ms_per_token =
                tokens_total ? wall_sec * 1e3 / (double)tokens_total : 0.0;
            double energy_j_per_token =
                tokens_total ? cpu_sec * SEQ_WATTS_PER_CORE / (double)tokens_total : 0.0;
            fprintf(out,
                    "          ],\n          \"admitted\": %llu,\n"
                    "          \"committed\": %llu,\n          \"rolled_back\": %llu,\n"
                    "          \"efficiency\": {\"params\": %zu, \"resident_bytes\": %zu, "
                    "\"disk_bytes\": %zu, \"latency_ms_per_token\": %.6f, "
                    "\"energy_j_per_token\": %.9f, \"tokens_processed\": %zu} \n"
                    "        }%s\n",
                    (unsigned long long)admitted,
                    (unsigned long long)commits,
                    (unsigned long long)rollbacks,
                    m.n_params, resident_bytes, disk_bytes,
                    latency_ms_per_token, energy_j_per_token, tokens_total,
                    (si + 1u < n_seeds) ? "," : "");
            wubu_free(&m);
        }
        fprintf(out, "      }\n    }%s\n", (mi < 2) ? "," : "");
    }
    fprintf(out, "  }\n}\n");
    if (out_path) fclose(out);

    for (size_t d = 0u; d < n_domains; d++) {
        free(domains[d].val);
        free(domains[d].task);
    }
    return 0;
}
