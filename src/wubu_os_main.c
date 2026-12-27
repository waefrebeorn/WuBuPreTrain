/*
 * wubu_os_main.c -- `wubuos` executable: config-driven LLM-agent kernel.
 *
 * Runs a deterministic bounded syscall workload (or a single trapped tool
 * expression) and emits a machine-readable report for the smoke gate.
 */
#include "wubu_nemo_gym.h"
#include "wubu_os.h"
#include "wubu_os_fs_journal.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void print_usage(FILE *f)
{
    fprintf(f,
        "Usage:\n"
        "  wubuos --smoke [options]\n"
        "  wubuos --tool-eval EXPR [--tool-max-depth N]\n"
        "  wubuos --gym-eval [gym options]\n"
        "  wubuos --auto-experiment [gym options]\n"
        "  wubuos --gym-harden [gym options]\n"
        "  wubuos --fs-journal [--fs-op OP] [fs-journal options]\n"
        "\n"
        "Options:\n"
        "  --queue-depth N            bounded scheduler queue (power of two)\n"
        "  --workers N                worker lanes\n"
        "  --policy NAME              round_robin | least_loaded | affinity\n"
        "  --kv-budget-kb N           retained KV budget in KiB\n"
        "  --kv-dir PATH              KV page mount directory\n"
        "  --kv-layers N              KV layer count\n"
        "  --kv-d-model N             KV hidden dimension\n"
        "  --kv-page-tokens N         tokens per KV page\n"
        "  --kv-ram-pages N           resident KV page budget\n"
        "  --kv-quant NAME            int4 | int8 | fp16\n"
        "  --kv-max-ctx N             KV context capacity\n"
        "  --kv-max-gen N             generated output capacity\n"
        "  --kv-top-k N               KV retrieval fan-out\n"
        "  --kv-search-beam N         KV index search beam\n"
        "  --kv-index-fanout N        KV landmark index fan-out\n"
        "  --kv-prefetch-depth N      KV prefetch depth\n"
        "  --kv-output-ring N         generated-token ring slots\n"
        "  --curvature F              Poincare ball curvature\n"
        "  --max-norm2-ratio F        interior safety ratio\n"
        "  --recency-decay F          KV recency decay coefficient\n"
        "  --centrality-weight F      KV eviction centrality weight\n"
        "  --frequency-weight F       KV eviction frequency weight\n"
        "  --recency-weight F         KV eviction recency weight\n"
        "  --position-weight F        KV eviction position weight\n"
        "  --retrieval-recency-weight F  KV retrieval recency blend\n"
        "  --norm-threshold F         KV weak-slot threshold\n"
        "  --tool-max-depth N         trapped tool nesting cap\n"
        "  --tool-max-expr-len N      trapped tool expression length cap\n"
        "  --seed N                   deterministic generator seed\n"
        "  --syscalls N               syscalls to schedule in --smoke\n"
        "  --max-sched-overhead-us F  max average dispatch microseconds\n"
        "  --max-fairness-skew F      max worker share skew\n"
        "  --min-tool-reject-rate F   min malformed-tool reject rate\n"
        "  --kv-journal               enable KVFS page journal\n"
        "  --kv-sync                  fsync on KVFS writes\n"
        "  --no-kv-recover            disable KVFS recovery on open\n"
        "  --json                     emit JSON (default for --smoke)\n"
        "  --gym-eval                 evaluate a solver policy on held-out tasks\n"
        "  --auto-experiment          held-out ProRL auto-experimenter loop\n"
        "  --gym-harden               adversarial agent hardener docket\n"
        "  --gym-curvature F          Poincare curvature for the gym\n"
        "  --gym-max-bn2 F            interior ball boundary for the gym\n"
        "  --gym-potential-scale F    geodesic potential / policy radius fraction\n"
        "  --gym-adv-temperature F    angular fraction of the policy point\n"
        "  --gym-train-tasks N        train task count (never scored in eval)\n"
        "  --gym-heldout-tasks N      held-out task count\n"
        "  --gym-rounds N             auto-experiment mutation rounds\n"
        "  --gym-step F               auto-experiment mutation step\n"
        "  --gym-alpha F              sign-test significance alpha\n"
        "  --gym-min-gain F           minimum accepted gain per experiment\n"
        "  --gym-rollout-turns N      multi-turn rollout sandbox budget\n"
        "  --gym-tool-timeout-ms N    tool timeout threshold in ms\n"
        "  --gym-harden-episodes N    hardener episodes per perturbation\n"
        "  --gym-seed N               train seed (held-out seed is derived)\n"
        "  --fs-journal               enable the agent-native filesystem journal\n"
        "  --fs-op OP                 stage-write | stage-delete | read | snapshot |\n"
        "                             undo | commit | abort | status | contract\n"
        "  --fs-root PATH             workspace root for the journal\n"
        "  --fs-journal-dir PATH      durable journal directory\n"
        "  --fs-path PATH             workspace-relative path for the operation\n"
        "  --fs-content STR           bytes to stage for stage-write\n"
        "  --fs-snapshot N            snapshot id for undo\n"
        "  --fs-allow PATH            exact allow rule, or prefix if PATH ends in '/'\n"
        "  --fs-secret-pattern PAT    override secret-path patterns (repeatable)\n"
        "  --fs-fault-after N         simulate a crash after N commit applies\n"
        "  --help                     show this help\n");
}

static int parse_u32(const char *s, uint32_t *out)
{
    if (!s || !*s) return -1;
    errno = 0;
    char *end = NULL;
    unsigned long v = strtoul(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v > 0xFFFFFFFFul) return -1;
    *out = (uint32_t)v;
    return 0;
}

static int parse_u64(const char *s, uint64_t *out)
{
    if (!s || !*s) return -1;
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') return -1;
    *out = (uint64_t)v;
    return 0;
}

static int parse_size(const char *s, size_t *out)
{
    uint64_t v = 0u;
    if (parse_u64(s, &v) != 0) return -1;
    if (v > (uint64_t)SIZE_MAX) return -1;
    *out = (size_t)v;
    return 0;
}

static int parse_double(const char *s, double *out)
{
    if (!s || !*s) return -1;
    errno = 0;
    char *end = NULL;
    double v = strtod(s, &end);
    if (errno != 0 || end == s || *end != '\0') return -1;
    *out = v;
    return 0;
}

static int parse_policy(const char *s, uint32_t *out)
{
    if (strcmp(s, "round_robin") == 0 || strcmp(s, "rr") == 0) {
        *out = WUBU_OS_POLICY_ROUND_ROBIN;
        return 0;
    }
    if (strcmp(s, "least_loaded") == 0) {
        *out = WUBU_OS_POLICY_LEAST_LOADED;
        return 0;
    }
    if (strcmp(s, "affinity") == 0) {
        *out = WUBU_OS_POLICY_AFFINITY;
        return 0;
    }
    return -1;
}

static int parse_quant(const char *s, uint32_t *out)
{
    if (strcmp(s, "int4") == 0) {
        *out = WUBU_KVFS_PAGER_QUANT_INT4;
        return 0;
    }
    if (strcmp(s, "int8") == 0) {
        *out = WUBU_KVFS_PAGER_QUANT_INT8;
        return 0;
    }
    if (strcmp(s, "fp16") == 0) {
        *out = WUBU_KVFS_PAGER_QUANT_FP16;
        return 0;
    }
    return -1;
}

static void json_escape(FILE *f, const char *s)
{
    if (!s) return;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        switch (*p) {
        case '"':  fputs("\\\"", f); break;
        case '\\': fputs("\\\\", f); break;
        case '\n': fputs("\\n", f); break;
        case '\r': fputs("\\r", f); break;
        case '\t': fputs("\\t", f); break;
        default:
            if (*p < 0x20u) fprintf(f, "\\u%04x", (unsigned)*p);
            else fputc((int)*p, f);
            break;
        }
    }
}

#define FS_CLI_MAX_RULES 16
#define FS_CLI_MAX_SECRETS 16

typedef struct {
    bool enabled;
    const char *op;
    const char *root;
    const char *journal_dir;
    const char *path;
    const char *content;
    uint64_t snapshot_id;
    uint32_t fault_after;
    const char *allow[FS_CLI_MAX_RULES];
    uint32_t allow_count;
    const char *secret[FS_CLI_MAX_SECRETS];
    uint32_t secret_count;
} WuBuOSFsCli;

static void fs_print_stats(FILE *f, const WuBuOSFsJournal *j)
{
    WuBuOSFsStats st;
    wubu_os_fs_journal_stats(j, &st);
    fprintf(f, "{\"staged_writes\":%llu,\"staged_deletes\":%llu,"
               "\"commits\":%llu,\"aborts\":%llu,\"undos\":%llu,"
               "\"snapshots\":%llu,\"denied_accesses\":%llu,"
               "\"denied_escapes\":%llu,\"redacted_entries\":%llu,"
               "\"recovered_crashes\":%llu,\"commit_rollbacks\":%llu}",
            (unsigned long long)st.staged_writes,
            (unsigned long long)st.staged_deletes,
            (unsigned long long)st.commits,
            (unsigned long long)st.aborts,
            (unsigned long long)st.undos,
            (unsigned long long)st.snapshots,
            (unsigned long long)st.denied_accesses,
            (unsigned long long)st.denied_escapes,
            (unsigned long long)st.redacted_entries,
            (unsigned long long)st.recovered_crashes,
            (unsigned long long)st.commit_rollbacks);
}

static void fs_print_op(const char *op, int rc, const WuBuOSFsJournal *j)
{
    printf("{\"op\":\"%s\",\"ok\":%s,\"rc\":%d,\"stats\":",
           op, rc == WUBU_OS_FS_OK ? "true" : "false", rc);
    fs_print_stats(stdout, j);
    printf("}\n");
}

static int run_fs_journal_mode(const WuBuOSFsCli *fs)
{
    const char *op = fs->op ? fs->op : "contract";
    if (strcmp(op, "contract") == 0) {
        WuBuOSFsContractReport rep;
        int rc = wubu_os_fs_journal_run_contract(fs->root, &rep);
        double pct = rep.contract_cases_total > 0u
            ? 100.0 * (double)rep.contract_cases_passed / (double)rep.contract_cases_total
            : 0.0;
        printf("{\"schema\":\"wubu.os_fs_journal_contract/1\",\"ok\":%s,"
               "\"denied_escape_count\":%llu,"
               "\"undo_mismatch_count\":%llu,"
               "\"partial_commit_count\":%llu,"
               "\"secret_redaction_failures\":%llu,"
               "\"contract_cases_passed\":%llu,"
               "\"contract_cases_total\":%llu,"
               "\"contract_cases_pct\":%.1f}\n",
               (rc == WUBU_OS_FS_OK && rep.all_passed) ? "true" : "false",
               (unsigned long long)rep.denied_escape_count,
               (unsigned long long)rep.undo_mismatch_count,
               (unsigned long long)rep.partial_commit_count,
               (unsigned long long)rep.secret_redaction_failures,
               (unsigned long long)rep.contract_cases_passed,
               (unsigned long long)rep.contract_cases_total, pct);
        return (rc == WUBU_OS_FS_OK && rep.all_passed) ? 0 : 1;
    }

    if (!fs->root) {
        fprintf(stderr, "wubuos: --fs-root is required for --fs-op %s\n", op);
        return 2;
    }
    WuBuOSFsConfig cfg;
    wubu_os_fs_journal_default_config(&cfg);
    snprintf(cfg.workspace_root, sizeof(cfg.workspace_root), "%s", fs->root);
    if (fs->journal_dir) {
        snprintf(cfg.journal_dir, sizeof(cfg.journal_dir), "%s", fs->journal_dir);
    } else if (snprintf(cfg.journal_dir, sizeof(cfg.journal_dir),
                        "%s/.wubuos_journal", fs->root) >= (int)sizeof(cfg.journal_dir)) {
        fprintf(stderr, "wubuos: journal path too long\n");
        return 2;
    }
    if (fs->secret_count > 0u) {
        cfg.secret_pattern_count = 0u;
        for (uint32_t i = 0u;
             i < fs->secret_count && i < WUBU_OS_FS_MAX_SECRET_PATTERNS; i++) {
            snprintf(cfg.secret_patterns[cfg.secret_pattern_count],
                     WUBU_OS_FS_SECRET_MAX, "%s", fs->secret[i]);
            cfg.secret_pattern_count++;
        }
    }

    WuBuOSFsJournal j;
    int rc = wubu_os_fs_journal_init(&j, &cfg);
    if (rc != WUBU_OS_FS_OK) {
        fprintf(stderr, "wubuos: fs journal init failed rc=%d\n", rc);
        return 3;
    }
    for (uint32_t i = 0u; i < fs->allow_count; i++) {
        const char *pat = fs->allow[i];
        size_t len = strlen(pat);
        bool prefix = len > 0u && pat[len - 1u] == '/';
        char rule_path[WUBU_OS_FS_PATH_MAX];
        if (len >= sizeof(rule_path)) {
            rc = WUBU_OS_FS_EBOUND;
            break;
        }
        memcpy(rule_path, pat, len + 1u);
        if (prefix) rule_path[len - 1u] = '\0';
        rc = wubu_os_fs_journal_add_rule(&j, rule_path, prefix,
                                         WUBU_OS_FS_ACCESS_ALL_BITS,
                                         WUBU_OS_FS_PERM_ALLOW);
        if (rc != WUBU_OS_FS_OK) break;
    }
    if (rc != WUBU_OS_FS_OK) {
        fprintf(stderr, "wubuos: fs journal rule error rc=%d\n", rc);
        wubu_os_fs_journal_destroy(&j);
        return 1;
    }

    int out_rc = WUBU_OS_FS_EINVAL;
    if (strcmp(op, "stage-write") == 0) {
        if (!fs->path || !fs->content) {
            fprintf(stderr, "wubuos: --fs-path and --fs-content required\n");
            wubu_os_fs_journal_destroy(&j);
            return 2;
        }
        out_rc = wubu_os_fs_journal_stage_write(&j, fs->path, fs->content,
                                                strlen(fs->content));
        fs_print_op(op, out_rc, &j);
    } else if (strcmp(op, "stage-delete") == 0) {
        if (!fs->path) {
            fprintf(stderr, "wubuos: --fs-path required\n");
            wubu_os_fs_journal_destroy(&j);
            return 2;
        }
        out_rc = wubu_os_fs_journal_stage_delete(&j, fs->path);
        fs_print_op(op, out_rc, &j);
    } else if (strcmp(op, "read") == 0) {
        if (!fs->path) {
            fprintf(stderr, "wubuos: --fs-path required\n");
            wubu_os_fs_journal_destroy(&j);
            return 2;
        }
        size_t cap = cfg.max_value_bytes;
        unsigned char *buf = malloc(cap > 0u ? cap : 1u);
        if (!buf) {
            wubu_os_fs_journal_destroy(&j);
            return 3;
        }
        size_t len = 0u;
        out_rc = wubu_os_fs_journal_view_read(&j, fs->path, buf, cap, &len);
        bool secret = wubu_os_fs_journal_path_is_secret(&j, fs->path);
        printf("{\"op\":\"read\",\"ok\":%s,\"rc\":%d,\"bytes\":%zu,\"content\":",
               out_rc == WUBU_OS_FS_OK ? "true" : "false", out_rc, len);
        if (out_rc != WUBU_OS_FS_OK) {
            printf("null");
        } else if (secret) {
            printf("\"<redacted>\"");
        } else {
            putchar('"');
            json_escape(stdout, (const char *)buf);
            putchar('"');
        }
        printf(",\"stats\":");
        fs_print_stats(stdout, &j);
        printf("}\n");
        free(buf);
    } else if (strcmp(op, "snapshot") == 0) {
        uint64_t id = 0u;
        const char *label = fs->content ? fs->content : "cli";
        out_rc = wubu_os_fs_journal_snapshot(&j, label, &id);
        printf("{\"op\":\"snapshot\",\"ok\":%s,\"rc\":%d,\"snapshot_id\":%llu,"
               "\"stats\":",
               out_rc == WUBU_OS_FS_OK ? "true" : "false", out_rc,
               (unsigned long long)id);
        fs_print_stats(stdout, &j);
        printf("}\n");
    } else if (strcmp(op, "undo") == 0) {
        out_rc = wubu_os_fs_journal_undo(&j, fs->snapshot_id);
        fs_print_op(op, out_rc, &j);
    } else if (strcmp(op, "commit") == 0) {
        out_rc = wubu_os_fs_journal_commit_ex(&j, fs->fault_after);
        fs_print_op(op, out_rc, &j);
    } else if (strcmp(op, "abort") == 0) {
        out_rc = wubu_os_fs_journal_abort(&j);
        fs_print_op(op, out_rc, &j);
    } else if (strcmp(op, "status") == 0) {
        out_rc = wubu_os_fs_journal_status_json(stdout, &j);
    } else {
        fprintf(stderr, "wubuos: unknown --fs-op '%s'\n", op);
        wubu_os_fs_journal_destroy(&j);
        return 2;
    }

    wubu_os_fs_journal_destroy(&j);
    return out_rc == WUBU_OS_FS_OK ? 0 : 1;
}

enum {
    GYM_MODE_NONE = 0,
    GYM_MODE_EVAL = 1,
    GYM_MODE_EXPERIMENT = 2,
    GYM_MODE_HARDEN = 3
};

static void gym_scale_nesting(WuBuNemoGymConfig *gcfg)
{
    static const double fractions[WUBU_GYM_NEST_MAX] = {0.25, 0.50, 0.75, 0.90};
    for (uint32_t i = 0u; i < WUBU_GYM_NEST_MAX; i++) {
        gcfg->nesting[i] = gcfg->max_bn2 * fractions[i];
    }
    if (gcfg->nesting_depth == 0u) gcfg->nesting_depth = 1u;
    if (gcfg->nesting_depth > WUBU_GYM_NEST_MAX) {
        gcfg->nesting_depth = WUBU_GYM_NEST_MAX;
    }
}

static int parse_cli(int argc, char **argv, WuBuOSConfig *cfg,
                     WuBuNemoGymConfig *gcfg, int *gym_mode,
                     bool *run_smoke, const char **tool_eval,
                     uint64_t *syscalls, bool *json_out,
                     WuBuOSFsCli *fs)
{
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0) {
            print_usage(stdout);
            exit(0);
        } else if (strcmp(a, "--smoke") == 0) {
            *run_smoke = true;
        } else if (strcmp(a, "--json") == 0) {
            *json_out = true;
        } else if (strcmp(a, "--kv-journal") == 0) {
            cfg->kv_journal = true;
        } else if (strcmp(a, "--kv-sync") == 0) {
            cfg->kv_sync = true;
        } else if (strcmp(a, "--no-kv-recover") == 0) {
            cfg->kv_recover = false;
        } else if (strcmp(a, "--tool-eval") == 0) {
            if (i + 1 >= argc) return -1;
            *tool_eval = argv[++i];
        } else if (strcmp(a, "--queue-depth") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &cfg->queue_depth) != 0) return -1;
        } else if (strcmp(a, "--workers") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &cfg->workers) != 0) return -1;
        } else if (strcmp(a, "--policy") == 0) {
            if (i + 1 >= argc || parse_policy(argv[++i], &cfg->policy) != 0) return -1;
        } else if (strcmp(a, "--kv-budget-kb") == 0) {
            uint64_t kb = 0u;
            if (i + 1 >= argc || parse_u64(argv[++i], &kb) != 0 || kb > (uint64_t)SIZE_MAX / 1024u) return -1;
            cfg->kv_budget_bytes = (size_t)kb * 1024u;
        } else if (strcmp(a, "--kv-dir") == 0) {
            if (i + 1 >= argc) return -1;
            snprintf(cfg->kv_dir, sizeof(cfg->kv_dir), "%s", argv[++i]);
        } else if (strcmp(a, "--kv-layers") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &cfg->kv_layers) != 0) return -1;
        } else if (strcmp(a, "--kv-d-model") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &cfg->kv_d_model) != 0) return -1;
        } else if (strcmp(a, "--kv-page-tokens") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &cfg->kv_page_tokens) != 0) return -1;
        } else if (strcmp(a, "--kv-ram-pages") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &cfg->kv_ram_pages) != 0) return -1;
        } else if (strcmp(a, "--kv-quant") == 0) {
            if (i + 1 >= argc || parse_quant(argv[++i], &cfg->kv_quant_mode) != 0) return -1;
        } else if (strcmp(a, "--kv-max-ctx") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &cfg->kv_max_ctx) != 0) return -1;
        } else if (strcmp(a, "--kv-max-gen") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &cfg->kv_max_gen) != 0) return -1;
        } else if (strcmp(a, "--kv-top-k") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &cfg->kv_top_k) != 0) return -1;
        } else if (strcmp(a, "--kv-search-beam") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &cfg->kv_search_beam) != 0) return -1;
        } else if (strcmp(a, "--kv-index-fanout") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &cfg->kv_index_fanout) != 0) return -1;
        } else if (strcmp(a, "--kv-prefetch-depth") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &cfg->kv_prefetch_depth) != 0) return -1;
        } else if (strcmp(a, "--kv-output-ring") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &cfg->kv_output_ring) != 0) return -1;
        } else if (strcmp(a, "--curvature") == 0) {
            if (i + 1 >= argc || parse_double(argv[++i], &cfg->curvature) != 0) return -1;
        } else if (strcmp(a, "--max-norm2-ratio") == 0) {
            if (i + 1 >= argc || parse_double(argv[++i], &cfg->max_norm2_ratio) != 0) return -1;
        } else if (strcmp(a, "--recency-decay") == 0) {
            if (i + 1 >= argc || parse_double(argv[++i], &cfg->recency_decay) != 0) return -1;
        } else if (strcmp(a, "--centrality-weight") == 0) {
            if (i + 1 >= argc || parse_double(argv[++i], &cfg->centrality_weight) != 0) return -1;
        } else if (strcmp(a, "--frequency-weight") == 0) {
            if (i + 1 >= argc || parse_double(argv[++i], &cfg->frequency_weight) != 0) return -1;
        } else if (strcmp(a, "--recency-weight") == 0) {
            if (i + 1 >= argc || parse_double(argv[++i], &cfg->recency_weight) != 0) return -1;
        } else if (strcmp(a, "--position-weight") == 0) {
            if (i + 1 >= argc || parse_double(argv[++i], &cfg->position_weight) != 0) return -1;
        } else if (strcmp(a, "--retrieval-recency-weight") == 0) {
            if (i + 1 >= argc || parse_double(argv[++i], &cfg->retrieval_recency_weight) != 0) return -1;
        } else if (strcmp(a, "--norm-threshold") == 0) {
            if (i + 1 >= argc || parse_double(argv[++i], &cfg->norm_threshold) != 0) return -1;
        } else if (strcmp(a, "--tool-max-depth") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &cfg->tool_max_depth) != 0) return -1;
        } else if (strcmp(a, "--tool-max-expr-len") == 0) {
            if (i + 1 >= argc || parse_size(argv[++i], &cfg->tool_max_expr_len) != 0) return -1;
        } else if (strcmp(a, "--seed") == 0) {
            if (i + 1 >= argc || parse_u64(argv[++i], &cfg->seed) != 0) return -1;
        } else if (strcmp(a, "--syscalls") == 0) {
            if (i + 1 >= argc || parse_u64(argv[++i], syscalls) != 0) return -1;
        } else if (strcmp(a, "--max-sched-overhead-us") == 0) {
            if (i + 1 >= argc || parse_double(argv[++i], &cfg->max_dispatch_us) != 0) return -1;
        } else if (strcmp(a, "--max-fairness-skew") == 0) {
            if (i + 1 >= argc || parse_double(argv[++i], &cfg->max_fairness_skew) != 0) return -1;
        } else if (strcmp(a, "--min-tool-reject-rate") == 0) {
            if (i + 1 >= argc || parse_double(argv[++i], &cfg->min_tool_reject_rate) != 0) return -1;
        } else if (strcmp(a, "--gym-eval") == 0) {
            *gym_mode = GYM_MODE_EVAL;
        } else if (strcmp(a, "--auto-experiment") == 0) {
            *gym_mode = GYM_MODE_EXPERIMENT;
        } else if (strcmp(a, "--gym-harden") == 0) {
            *gym_mode = GYM_MODE_HARDEN;
        } else if (strcmp(a, "--gym-curvature") == 0) {
            if (i + 1 >= argc || parse_double(argv[++i], &gcfg->curvature) != 0) return -1;
        } else if (strcmp(a, "--gym-max-bn2") == 0) {
            if (i + 1 >= argc || parse_double(argv[++i], &gcfg->max_bn2) != 0) return -1;
            gym_scale_nesting(gcfg);
        } else if (strcmp(a, "--gym-potential-scale") == 0) {
            if (i + 1 >= argc || parse_double(argv[++i], &gcfg->potential_scale) != 0) return -1;
        } else if (strcmp(a, "--gym-adv-temperature") == 0) {
            if (i + 1 >= argc || parse_double(argv[++i], &gcfg->adv_temperature) != 0) return -1;
        } else if (strcmp(a, "--gym-train-tasks") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &gcfg->train_tasks) != 0) return -1;
        } else if (strcmp(a, "--gym-heldout-tasks") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &gcfg->heldout_tasks) != 0) return -1;
        } else if (strcmp(a, "--gym-rounds") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &gcfg->experiment_rounds) != 0) return -1;
        } else if (strcmp(a, "--gym-step") == 0) {
            if (i + 1 >= argc || parse_double(argv[++i], &gcfg->experiment_step) != 0) return -1;
        } else if (strcmp(a, "--gym-alpha") == 0) {
            if (i + 1 >= argc || parse_double(argv[++i], &gcfg->significance_alpha) != 0) return -1;
        } else if (strcmp(a, "--gym-min-gain") == 0) {
            if (i + 1 >= argc || parse_double(argv[++i], &gcfg->min_gain) != 0) return -1;
        } else if (strcmp(a, "--gym-rollout-turns") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &gcfg->rollout_turns) != 0) return -1;
        } else if (strcmp(a, "--gym-tool-timeout-ms") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &gcfg->tool_timeout_ms) != 0) return -1;
        } else if (strcmp(a, "--gym-harden-episodes") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &gcfg->harden_episodes) != 0) return -1;
        } else if (strcmp(a, "--gym-seed") == 0) {
            uint64_t seed = 0u;
            if (i + 1 >= argc || parse_u64(argv[++i], &seed) != 0) return -1;
            gcfg->train_seed = seed;
            gcfg->heldout_seed = seed + 1u;
            gcfg->harden_seed = seed ^ 0x5DEECE66Dull;
        } else if (strcmp(a, "--fs-journal") == 0) {
            fs->enabled = true;
        } else if (strcmp(a, "--fs-op") == 0) {
            if (i + 1 >= argc) return -1;
            fs->op = argv[++i];
        } else if (strcmp(a, "--fs-root") == 0) {
            if (i + 1 >= argc) return -1;
            fs->root = argv[++i];
        } else if (strcmp(a, "--fs-journal-dir") == 0) {
            if (i + 1 >= argc) return -1;
            fs->journal_dir = argv[++i];
        } else if (strcmp(a, "--fs-path") == 0) {
            if (i + 1 >= argc) return -1;
            fs->path = argv[++i];
        } else if (strcmp(a, "--fs-content") == 0) {
            if (i + 1 >= argc) return -1;
            fs->content = argv[++i];
        } else if (strcmp(a, "--fs-snapshot") == 0) {
            if (i + 1 >= argc || parse_u64(argv[++i], &fs->snapshot_id) != 0) return -1;
        } else if (strcmp(a, "--fs-fault-after") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &fs->fault_after) != 0) return -1;
        } else if (strcmp(a, "--fs-allow") == 0) {
            if (i + 1 >= argc || fs->allow_count >= FS_CLI_MAX_RULES) return -1;
            fs->allow[fs->allow_count++] = argv[++i];
        } else if (strcmp(a, "--fs-secret-pattern") == 0) {
            if (i + 1 >= argc || fs->secret_count >= FS_CLI_MAX_SECRETS) return -1;
            fs->secret[fs->secret_count++] = argv[++i];
        } else {
            fprintf(stderr, "wubuos: unknown option '%s'\n", a);
            return -1;
        }
    }
    return 0;
}

static WuBuGymPolicy gym_solver_policy(const WuBuNemoGymConfig *gcfg)
{
    WuBuGymPolicy pol;
    memset(&pol, 0, sizeof(pol));
    pol.name = "solver";
    wubu_gym_knobs_from_config(gcfg, &pol.knobs);
    pol.skill = 1u;
    pol.resilience = WUBU_GYM_RESILIENT_ALL;
    pol.perturb = WUBU_GYM_PERTURB_NONE;
    return pol;
}

static int run_gym_mode(int gym_mode, const WuBuNemoGymConfig *gcfg)
{
    char err[WUBU_GYM_ERRBUF];
    int rc = wubu_nemo_gym_validate_config(gcfg, err, sizeof(err));
    if (rc != WUBU_GYM_OK) {
        fprintf(stderr, "wubuos: invalid gym config: %s\n", err);
        return 3;
    }

    WuBuGymTaskSet train, heldout;
    rc = wubu_gym_task_set_generate(&train, gcfg, gcfg->train_seed, gcfg->train_tasks);
    if (rc != WUBU_GYM_OK) {
        fprintf(stderr, "wubuos: train task generation failed rc=%d\n", rc);
        return 3;
    }
    rc = wubu_gym_task_set_generate(&heldout, gcfg, gcfg->heldout_seed,
                                    gcfg->heldout_tasks);
    if (rc != WUBU_GYM_OK) {
        fprintf(stderr, "wubuos: held-out task generation failed rc=%d\n", rc);
        return 3;
    }
    size_t overlap = 0u;
    rc = wubu_gym_task_sets_disjoint(&train, &heldout, &overlap);
    if (rc != WUBU_GYM_OK) {
        fprintf(stderr, "wubuos: gym leakage: %zu overlapping task ids\n", overlap);
        return 1;
    }

    WuBuGymKnobs knobs;
    wubu_gym_knobs_from_config(gcfg, &knobs);
    switch (gym_mode) {
    case GYM_MODE_EVAL: {
        WuBuGymPolicy pol = gym_solver_policy(gcfg);
        WuBuGymEvalReport rep;
        rc = wubu_gym_eval_policy(gcfg, &pol, &heldout, NULL, &rep);
        (void)wubu_gym_write_eval_json(stdout, gcfg, &rep);
        return rc == WUBU_GYM_OK ? 0 : 1;
    }
    case GYM_MODE_EXPERIMENT: {
        WuBuGymExperimentReport rep;
        rc = wubu_gym_auto_experiment(gcfg, &train, &heldout, &rep);
        (void)wubu_gym_write_experiment_json(stdout, gcfg, &rep);
        return (rc == WUBU_GYM_OK && rep.verified_gain) ? 0 : 1;
    }
    case GYM_MODE_HARDEN: {
        WuBuGymHardenReport rep;
        rc = wubu_gym_harden(gcfg, &knobs, &rep);
        (void)wubu_gym_write_harden_json(stdout, &rep);
        return rc == WUBU_GYM_OK ? 0 : 1;
    }
    default:
        break;
    }
    return 2;
}

int main(int argc, char **argv)
{
    WuBuOSConfig cfg;
    wubu_os_default_config(&cfg);
    WuBuNemoGymConfig gcfg;
    wubu_nemo_gym_default_config(&gcfg);
    int gym_mode = GYM_MODE_NONE;
    bool run_smoke = false;
    bool json_out = false;
    const char *tool_eval = NULL;
    uint64_t syscalls = 0u;
    WuBuOSFsCli fs_cli;
    memset(&fs_cli, 0, sizeof(fs_cli));

    if (parse_cli(argc, argv, &cfg, &gcfg, &gym_mode, &run_smoke, &tool_eval,
                  &syscalls, &json_out, &fs_cli) != 0) {
        print_usage(stderr);
        return 2;
    }

    if (fs_cli.enabled) {
        return run_fs_journal_mode(&fs_cli);
    }

    if (gym_mode != GYM_MODE_NONE) {
        return run_gym_mode(gym_mode, &gcfg);
    }

    if (tool_eval) {
        WuBuOSToolResult tr;
        int rc = wubu_os_tool_eval(&cfg, tool_eval, strlen(tool_eval), &tr);
        if (json_out) {
            printf("{\"valid\":%s,\"value\":%lld,\"error\":\"",
                   (rc == WUBU_OS_OK && tr.valid) ? "true" : "false",
                   (long long)tr.value);
            json_escape(stdout, tr.error);
            printf("\"}\n");
        } else if (rc == WUBU_OS_OK && tr.valid) {
            printf("%lld\n", (long long)tr.value);
        } else {
            fprintf(stderr, "rejected: %s\n", tr.error);
        }
        return (rc == WUBU_OS_OK && tr.valid) ? 0 : 1;
    }

    if (!run_smoke) {
        print_usage(stderr);
        return 2;
    }

    if (syscalls == 0u) syscalls = cfg.smoke_syscalls;

    WuBuOS os;
    int irc = wubu_os_init(&os, &cfg);
    if (irc != WUBU_OS_OK) {
        fprintf(stderr, "wubuos: init failed rc=%d (%s)\n", irc,
                irc == WUBU_OS_EBUDGET ? "kv budget below resident page capacity" :
                irc == WUBU_OS_EINVAL ? "invalid configuration" : "io error");
        return 3;
    }

    WuBuOSSmokeReport rep;
    int rc = wubu_os_smoke(&os, syscalls, &rep);

    printf("{\n");
    printf("  \"ok\": %s,\n", rep.ok ? "true" : "false");
    printf("  \"failures\": %llu,\n", (unsigned long long)rep.failures);
    printf("  \"syscalls\": %llu,\n", (unsigned long long)rep.syscalls);
    printf("  \"dispatched\": %llu,\n", (unsigned long long)rep.dispatched);
    printf("  \"queue_depth\": %u,\n", cfg.queue_depth);
    printf("  \"queue_max_depth\": %llu,\n", (unsigned long long)rep.queue_max_depth);
    printf("  \"queue_overflows\": %llu,\n", (unsigned long long)rep.queue_overflows);
    printf("  \"queue_violations\": %llu,\n", (unsigned long long)rep.queue_violations);
    printf("  \"workers\": %u,\n", cfg.workers);
    printf("  \"policy\": \"%s\",\n", wubu_os_policy_name(cfg.policy));
    printf("  \"avg_dispatch_us\": %.6f,\n", rep.avg_dispatch_us);
    printf("  \"max_dispatch_us\": %.6f,\n", cfg.max_dispatch_us);
    printf("  \"fairness_skew\": %.6f,\n", rep.fairness_skew);
    printf("  \"max_fairness_skew\": %.6f,\n", cfg.max_fairness_skew);
    printf("  \"fairness_violations\": %llu,\n", (unsigned long long)rep.fairness_violations);
    printf("  \"retained_kv_bytes\": %llu,\n", (unsigned long long)rep.retained_kv_bytes);
    printf("  \"peak_kv_bytes\": %llu,\n", (unsigned long long)rep.peak_kv_bytes);
    printf("  \"kv_budget_bytes\": %llu,\n", (unsigned long long)cfg.kv_budget_bytes);
    printf("  \"kv_budget_violations\": %llu,\n", (unsigned long long)rep.kv_budget_violations);
    printf("  \"kv_crc_errors\": %llu,\n", (unsigned long long)rep.kv_crc_errors);
    printf("  \"tool_malformed_total\": %llu,\n", (unsigned long long)rep.tool_malformed_total);
    printf("  \"tool_malformed_rejected\": %llu,\n", (unsigned long long)rep.tool_malformed_rejected);
    printf("  \"tool_reject_rate\": %.6f,\n", rep.tool_reject_rate);
    printf("  \"min_tool_reject_rate\": %.6f,\n", cfg.min_tool_reject_rate);
    printf("  \"result_digest\": \"%016llx\",\n", (unsigned long long)rep.result_digest);
    printf("  \"elapsed_sec\": %.6f\n", rep.elapsed_sec);
    printf("}\n");

    wubu_os_destroy(&os);
    return (rc == WUBU_OS_OK) ? 0 : 1;
}