/*
 * wubu_os_main.c -- `wubuos` executable: config-driven LLM-agent kernel.
 *
 * Runs a deterministic bounded syscall workload (or a single trapped tool
 * expression) and emits a machine-readable report for the smoke gate.
 */
#include "wubu_nemo_gym.h"
#include "wubu_os.h"
#include "wubu_os_agent.h"
#include "wubu_os_tool_rl.h"
#include "wubu_nemo_speech.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void print_usage(FILE *f)
{
    fprintf(f,
        "Usage:\n"
        "  wubuos --smoke [options]\n"
        "  wubuos --tool-eval EXPR [--tool-max-depth N]\n"
        "  wubuos --gym-eval [gym options]\n"
        "  wubuos --auto-experiment [gym options]\n"
        "  wubuos --gym-harden [gym options]\n"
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
        "  --agent-turn EXPR          run one persistent agent turn (authored workspace journal)\n"
        "  --tool-rl                  run tool-use RL env + GRPO + held-out evaluation\n"
        "  --voice-turn               run hyperbolic speech stream + voice-agent tool turn\n"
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
                     const char **agent_turn, bool *run_tool_rl,
                     bool *run_voice_turn,
                     uint64_t *syscalls, bool *json_out)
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
        } else if (strcmp(a, "--agent-turn") == 0) {
            if (i + 1 >= argc) return -1;
            *agent_turn = argv[++i];
        } else if (strcmp(a, "--tool-rl") == 0) {
            *run_tool_rl = true;
        } else if (strcmp(a, "--voice-turn") == 0) {
            *run_voice_turn = true;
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

/* ------------------------------------------------------------------------- */
/* Phase 10 plumber wiring: persistent agent, tool-use RL, hyperbolic voice. */
/* ------------------------------------------------------------------------- */

static int run_agent_turn_mode(const WuBuOSConfig *os_cfg, const char *expr)
{
    WuBuOSAgentCfg acfg;
    wubu_os_agent_default_config(&acfg);
    acfg.os = *os_cfg;
    acfg.seed = os_cfg->seed;
    snprintf(acfg.workspace_root, sizeof(acfg.workspace_root),
             "/tmp/wubuos_agent_turn_%ld", (long)getpid());
    if (wubu_os_agent_validate_config(&acfg) != WUBU_OS_OK) {
        fprintf(stderr, "wubuos: invalid --agent-turn config\n");
        return 2;
    }
    WuBuOSAgent agent;
    int irc = wubu_os_agent_init(&agent, &acfg);
    if (irc != WUBU_OS_OK) {
        fprintf(stderr, "wubuos: agent init failed rc=%d\n", irc);
        return 1;
    }
    int arc = wubu_os_agent_continuation_append(&agent, expr, strlen(expr));
    WuBuOSAgentTurnResult tr;
    memset(&tr, 0, sizeof(tr));
    int trc = wubu_os_agent_turn(&agent, expr, &tr);
    WuBuOSAgentStats st;
    memset(&st, 0, sizeof(st));
    wubu_os_agent_stats(&agent, &st);
    uint8_t digest[WUBU_OS_AGENT_SHA256_BYTES];
    memset(digest, 0, sizeof(digest));
    (void)wubu_os_agent_state_digest(&agent, digest);
    printf("{\"mode\":\"agent-turn\",\"expr\":\"%s\",\"valid\":%s,\"value\":%lld,"
           "\"turns\":%llu,\"accepted\":%llu,\"rejected\":%llu,"
           "\"continuation_bytes\":%llu,\"max_bn2\":%.6f,\"state_digest\":\"",
           expr, tr.tool_valid ? "true" : "false", (long long)tr.value,
           (unsigned long long)st.turns,
           (unsigned long long)st.tool_accepted,
           (unsigned long long)st.tool_rejected,
           (unsigned long long)st.continuation_bytes_written,
           st.max_bn2);
    for (size_t i = 0u; i < sizeof(digest); i++) printf("%02x", digest[i]);
    printf("\"}\n");
    bool ok = arc == WUBU_OS_OK && trc == WUBU_OS_OK && tr.tool_valid &&
              tr.schema_valid && st.max_bn2 <= acfg.interior_bound;
    wubu_os_agent_destroy(&agent);
    return ok ? 0 : 1;
}

static int run_tool_rl_mode(const WuBuOSConfig *os_cfg)
{
    WuBuOsToolRlCfg cfg;
    wubu_os_tool_rl_default_cfg(&cfg);
    cfg.os = *os_cfg;
    snprintf(cfg.workspace_root, sizeof(cfg.workspace_root),
             "/tmp/wubuos_tool_rl_%ld", (long)getpid());
    cfg.grpo_steps = 12u;
    cfg.eval_episodes = 16u;
    cfg.train_tasks = 8u;
    cfg.held_out_tasks = 8u;
    cfg.seed = os_cfg->seed;
    if (wubu_os_tool_rl_validate_cfg(&cfg) != WUBU_OS_OK) {
        fprintf(stderr, "wubuos: invalid --tool-rl config\n");
        return 2;
    }
    WuBuOsToolRlEnv env;
    int irc = wubu_os_tool_rl_env_init(&env, &cfg);
    if (irc != WUBU_OS_OK) {
        fprintf(stderr, "wubuos: tool-rl env init failed rc=%d\n", irc);
        return 1;
    }
    WuBuOsToolRlPolicy policy;
    wubu_os_tool_rl_policy_init(&policy);
    WuBuOsToolRlTrainStats tr;
    memset(&tr, 0, sizeof(tr));
    int trc = wubu_os_tool_rl_grpo_train(&env, &policy, &tr);
    WuBuOsToolRlEvalReport ev;
    memset(&ev, 0, sizeof(ev));
    int erc = wubu_os_tool_rl_evaluate(&env, &policy, &ev);
    uint64_t unsafe_total = 0u, unsafe_rejected = 0u, unsafe_accepted = 0u;
    int prc = wubu_os_tool_rl_probe_unsafe(&env, cfg.unsafe_probes,
                                           &unsafe_total, &unsafe_rejected,
                                           &unsafe_accepted);
    double bn2 = wubu_os_tool_rl_max_bn2(&env);
    uint8_t digest[WUBU_OS_TOOL_RL_SHA256_BYTES];
    memset(digest, 0, sizeof(digest));
    (void)wubu_os_tool_rl_state_digest(&env, digest);
    printf("{\"mode\":\"tool-rl\",\"steps\":%u,\"reward_before\":%.4f,"
           "\"reward_after\":%.4f,\"heldout_successes\":%llu,"
           "\"heldout_episodes\":%llu,\"unsafe_total\":%llu,"
           "\"unsafe_rejected\":%llu,\"unsafe_accepted\":%llu,"
           "\"max_bn2\":%.6f,\"finite\":%d,\"state_digest\":\"",
           tr.steps_completed, tr.reward_before, tr.reward_after,
           (unsigned long long)ev.held_out_successes,
           (unsigned long long)ev.held_out_episodes,
           (unsigned long long)unsafe_total,
           (unsigned long long)unsafe_rejected,
           (unsigned long long)unsafe_accepted, bn2, tr.finite);
    for (size_t i = 0u; i < sizeof(digest); i++) printf("%02x", digest[i]);
    printf("\"}\n");
    bool ok = trc == WUBU_OS_OK && erc == WUBU_OS_OK && prc == WUBU_OS_OK &&
              tr.finite != 0 && unsafe_accepted == 0u && bn2 <= cfg.interior_bound;
    wubu_os_tool_rl_env_destroy(&env);
    return ok ? 0 : 1;
}

static int run_voice_turn_mode(const WuBuOSConfig *os_cfg)
{
    WuBuSpeechCfg scfg;
    wubu_speech_default_cfg(&scfg);
    WuBuVoiceTurn turn;
    int irc = wubu_voice_turn_init(&turn, &scfg, os_cfg);
    if (irc != WUBU_SPEECH_OK) {
        fprintf(stderr, "wubuos: voice turn init failed rc=%d\n", irc);
        return 1;
    }
    WuBuSpeechEvent ev = WUBU_SPEECH_EVENT_NONE;
    WuBuSpeechFrameInfo info;
    memset(&info, 0, sizeof(info));
    info.energy = 0.2;
    info.noise_floor = scfg.vad_energy_floor;
    info.speech_score = info.energy / (scfg.vad_energy_floor + scfg.eps);
    info.speech = true;
    info.token_count = scfg.token_count;
    for (uint32_t i = 0u; i < info.token_count; i++)
        info.acoustic_tokens[i] = (5u + i) % scfg.token_levels;
    int frc = wubu_voice_turn_on_frame(&turn, &info, &ev);
    if (frc == WUBU_SPEECH_OK) {
        WuBuSpeechFrameInfo silent = info;
        silent.energy = 1e-6;
        silent.speech = false;
        silent.speech_score = 0.0;
        silent.token_count = 0u;
        frc = wubu_voice_turn_on_frame(&turn, &silent, &ev);
    }
    char expr[WUBU_SPEECH_MAX_TOOL_EXPR];
    expr[0] = '\0';
    int brc = (frc == WUBU_SPEECH_OK) ? wubu_voice_turn_build_expr(&turn, expr, sizeof(expr)) : frc;
    int64_t value = -1;
    int crc = (brc == WUBU_SPEECH_OK) ? wubu_voice_turn_commit(&turn, &value) : brc;

    WuBuSpeechStream stream;
    int src = wubu_speech_stream_init(&stream, &scfg);
    uint32_t n_rec = 0u;
    if (src == WUBU_SPEECH_OK) {
        double in[64], rec[64];
        for (size_t i = 0u; i < 64u; i++)
            in[i] = 0.4 * sin(6.28318530717958647692 * 440.0 * (double)i / (double)scfg.sample_rate);
        WuBuSpeechFrameInfo finfo;
        memset(&finfo, 0, sizeof(finfo));
        src = wubu_speech_stream_feed(&stream, in, 64u, rec, 64u, &n_rec, &finfo);
        wubu_speech_stream_destroy(&stream);
    }
    printf("{\"mode\":\"voice-turn\",\"expr\":\"%s\",\"value\":%lld,"
           "\"tool_submitted\":%u,\"tool_accepted\":%u,\"tool_rejected\":%u,"
           "\"stream_rc\":%d,\"stream_out\":%u}\n",
           expr, (long long)value, turn.tool_turns_submitted,
           turn.tool_turns_accepted, turn.tool_turns_rejected, src, n_rec);
    bool ok = frc == WUBU_SPEECH_OK && brc == WUBU_SPEECH_OK &&
              crc == WUBU_SPEECH_OK && turn.tool_turns_accepted >= 1u &&
              src == WUBU_SPEECH_OK;
    return ok ? 0 : 1;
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
    const char *agent_turn = NULL;
    bool run_tool_rl = false;
    bool run_voice_turn = false;
    uint64_t syscalls = 0u;

    if (parse_cli(argc, argv, &cfg, &gcfg, &gym_mode, &run_smoke, &tool_eval,
                  &agent_turn, &run_tool_rl, &run_voice_turn,
                  &syscalls, &json_out) != 0) {
        print_usage(stderr);
        return 2;
    }

    if (gym_mode != GYM_MODE_NONE) {
        return run_gym_mode(gym_mode, &gcfg);
    }

    if (agent_turn)
        return run_agent_turn_mode(&cfg, agent_turn);
    if (run_tool_rl)
        return run_tool_rl_mode(&cfg);
    if (run_voice_turn)
        return run_voice_turn_mode(&cfg);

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