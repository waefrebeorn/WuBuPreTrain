/*
 * wubu_os_main.c -- `wubuos` executable: config-driven LLM-agent kernel.
 *
 * Runs a deterministic bounded syscall workload (or a single trapped tool
 * expression) and emits a machine-readable report for the smoke gate.
 */
#include "wubu_json_util.h"
#include "wubu_nemo_gym.h"
#include "wubu_nemo_guard_eval.h"
#include "wubu_nemo_data.h"
#include "wubu_nemo_speech.h"
#include "wubu_cli_wiring.h"
#include "wubu_os.h"
#include "wubu_os_agent.h"
#include "wubu_os_exec_allow.h"
#include "wubu_os_landlock.h"
#include "wubu_os_proc_group.h"
#include "wubu_os_seccomp.h"
#include "wubu_os_tool_rl.h"
#include "wubu_os_shell.h"
#include "wubu_os_fs_journal.h"
#include "wubu_os_step_perm.h"
#include "wubu_os_resume.h"
#include "wubu_os_train_wiring.h"
#include "wubu_wizard_trace_ingest.h"

#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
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
        "  wubuos --nemo-gym [gym options]\n"
        "  wubuos --nemo-guard --guard-text S [guard options]\n"
        "  wubuos --nemo-speech [speech options]\n"
        "  wubuos --nemo-curator --curator-in P [--curator-out P]\n"
        "  wubuos --teacher-pool status|doctor|ecosystem [--teacher-pool-json F]\n"
        "  wubuos --shell-cmd CMD [shell options]\n"
        "  wubuos --shell-replay [shell options]\n"
        "  wubuos --fs-journal [--fs-op OP] [fs-journal options]\n"
        "  wubuos --step-perm [--step-perm-steps N] [--step-perm-journal PATH]\n"
        "  wubuos --resume-demo [--resume-path PATH]\n"
        "  wubuos --effect-outbox | --cap-delegate | --fetched-content | --taint-log\n"
        "  wubuos --vmem | --note-prov | --fd-table | --mediate | --schedule-restore\n"
        "  wubuos --trusted-clock | --task-stop | --error-channel | --perm-monitor\n"
        "  wubuos --skill-admit | --egress | --token-quota\n"
        "  wubuos --config-integrity | --sender-auth | --effect-txn | --principal\n"
        "  wubuos --driver-desc | --schema-contract | --audit-log | --secret-isolation\n"
        "  wubuos --approval-bind | --resource-quota | --path-revalidate | --namespace\n"
        "  wubuos --env-sanitize | --resolved-egress | --fd-inherit | --temp-create\n"
        "  wubuos --create-mode | --hardlink | --core-dump | --symlink | --rename\n"
        "  wubuos --unlink | --mkdir | --truncate | --chmod | --rmdir | --cwd | --umask\n"
        "  wubuos --core-safety       run the integrated tool/effect policy boundary\n"
        "  wubuos --restricted-view [--restricted-root DIR] [--restricted-path PATH]\n"
        "  wubuos --wizard-trace-ingest PATH [--wizard-trace-out PATH]\n"
        "          [--wizard-trace-policy keep-all|allow-only|partition]\n"
        "          [--wizard-trace-deny-out PATH]\n"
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
        "  --agent-workspace DIR      replay and continue a persistent agent episode in DIR\n"
        "  --agent-max-turns N        bounded multi-turn tool budget for the episode\n"
        "  --agent-trace-out PATH     export the agent turn as a verified wizard trace JSONL\n"
        "  --agent-trace-owner ID     owner identity for the exported agent trace\n"
        "  --agent-trace-task ID      task identity for the exported agent trace\n"
        "  --agent-audit-log PATH     recorder-owned append-only audit log\n"
        "  --agent-audit-anchor PATH  recorder-owned count/head audit anchor\n"
        "  --agent-audit-key PATH     recorder-only 32-byte or 64-hex authority key\n"
        "  --agent-audit-recorder ID  recorder identity recorded in the audit header\n"
        "  --agent-audit-agent ID     audited agent identity\n"
        "  --agent-audit-principal ID authorizing principal identity\n"
        "  --agent-audit-kind N       non-zero audit event kind (required)\n"
        "  --agent-audit-target N     audit event target id (default 0)\n"
        "  --agent-audit-max-records N audit record bound\n"
        "  --agent-audit-sync         fsync each audit append\n"
        "  --agent-audit-pin HEAD_HEX external expected audit chain head (64 hex)\n"
        "  --agent-audit-pin-records N external expected audit record count\n"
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
        "  --nemo-gym                 alias for --gym-eval\n"
        "  --guard-text S             text evaluated by --nemo-guard\n"
        "  --guard-curvature F        guardrail Poincare curvature\n"
        "  --guard-max-radius F       radial guardrail block radius\n"
        "  --guard-max-bn2 F          guardrail interior ceiling\n"
        "  --guard-block-pattern S    lexical block pattern\n"
        "  --guard-rewrite-from S     lexical rewrite pattern\n"
        "  --guard-rewrite-to S       lexical rewrite replacement\n"
        "  --speech-frames N          number of hops to synthesise\n"
        "  --speech-seed N            speech fixture seed\n"
        "  --speech-snr-min F         minimum reconstruction SNR dB\n"
        "  --speech-max-rtf F         maximum real-time factor\n"
        "  --speech-max-bn2 F         interior ball boundary\n"
        "  --curator-in P             curator input path ('-' for stdin)\n"
        "  --curator-out P            curator output path ('-' for stdout)\n"
        "  --nemo-curate-curvature C  curator Poincare curvature\n"
        "  --nemo-curate-threshold F  curator hyperbolic dedup threshold\n"
        "  --nemo-curate-quality-min F  curator quality floor\n"
        "  --nemo-curate-dim D        curator embedding dimension\n"
        "  --nemo-curate-max-bn2 F    curator interior boundary\n"
        "  --teacher-pool W           run the teacher-pool workflow\n"
        "  --teacher-pool-json F      teacher-pool report path\n"
        "  --teacher-pool-script P    teacher-pool script path\n"
        "  --teacher-pool-secrets-file P  secrets file for the pool\n"
        "  --teacher-pool-no-secrets-file  use process environment only\n"
        "  --shell-cmd CMD            execute one command in a persistent sandboxed session\n"
        "  --shell-replay             replay the committed session journal (no execution)\n"
        "  --shell-root PATH          sandbox command root (default /tmp/wubuos_shell_sandbox)\n"
        "  --shell-state PATH         host-owned session state directory\n"
        "  --shell-id ID              persistent session identifier\n"
        "  --shell-timeout-ms N       per-command wall-clock timeout\n"
        "  --shell-poll-ms N          cancellation/timeout poll slice\n"
        "  --shell-max-output N       captured stdout+stderr byte cap\n"
        "  --shell-max-commands N     session command cap\n"
        "  --shell-max-rss-kb N       child RLIMIT_AS ceiling in KiB\n"
        "  --shell-max-procs N        child RLIMIT_NPROC ceiling\n"
        "  --shell-max-cpu-sec N      child RLIMIT_CPU ceiling in seconds\n"
        "  --shell-allow-network      enable the network capability\n"
        "  --shell-allow-env          enable $ / backtick / backslash expansion\n"
        "  --shell-no-background      deny & background jobs\n"
        "  --shell-no-compound        deny ; && || | chains\n"
        "  --shell-no-redirect        deny < > redirections\n"
        "  --shell-journal-sync       fsync every journal/telemetry write\n"
        "  --shell-no-telemetry       disable NDJSON telemetry events\n"
        "  --shell-deny-cmd NAME      add a command name to the deny list\n"
        "  --exec-root PATH           exec-allow confined view root (merge-train hook)\n"
        "  --exec-allow REL           repeatable exec-allow entry inside --exec-root\n"
        "  --exec-interpreter PATH    in-view allow-listed shell interpreter\n"
        "  --seccomp                  install default-deny seccomp-BPF in shell children\n"
        "  --seccomp-allow NAME       repeatable allow-list syscall name\n"
        "  --seccomp-deny NAME        repeatable deny-list syscall name\n"
        "  --seccomp-default-action A errno | kill_process | kill_thread | trap | allow\n"
        "  --seccomp-errno N          errno returned by ERRNO denials\n"
        "  --no-seccomp-baseline      omit the FILE/PROCESS/IO allow baseline\n"
        "  --landlock-root P[:rw][:exec]\n"
        "                             repeatable Landlock anchor root for shell\n"
        "                             children (fail closed if unsupported)\n"
        "  --proc-group               enroll shell child process groups and route\n"
        "                             manager cleanup signals through the module\n"
        "  --proc-group-task N        task id used with --proc-group (default 1)\n"
        "  --shell-unconfined         legacy compat: allow host PATH when no\n"
        "                             exec-allow policy is attached (NOT confined)\n"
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
        "  --step-perm                run the step-bounded least-privilege permission demo\n"
        "  --step-perm-steps N        number of workflow steps in the permission demo\n"
        "  --step-perm-journal PATH   write the permission decision trace as NDJSON\n"
        "  --resume-demo              append, seal, verify and replay a demo provenance chain\n"
        "  --resume-path PATH         checkpoint path for the resume provenance demo\n"
        "  --effect-outbox            run the irreversible-effect outbox CLI hook\n"
        "  --cap-delegate             run the shrinking capability delegation hook\n"
        "  --fetched-content          run the fetched-content lifecycle hook\n"
        "  --taint-log                run the pre-effect hash-chained taint log hook\n"
        "  --vmem                     run the versioned-memory hook\n"
        "  --note-prov                run the reviewed note provenance hook\n"
        "  --restricted-view          resolve a path through the rooted restricted view\n"
        "  --restricted-root DIR      allowed root directory for --restricted-view\n"
        "  --restricted-path PATH     target path resolved by --restricted-view\n"
        "  --fd-table                 run the per-task descriptor-table hook\n"
        "  --mediate                  run the process-level effect mediation hook\n"
        "  --schedule-restore         run the verified schedule-restore hook\n"
        "  --trusted-clock            run the trusted host clock hook\n"
        "  --task-stop                run the process-bound task stop hook\n"
        "  --error-channel            run the structured error channel hook\n"
        "  --perm-monitor             run the structured-field permission monitor hook\n"
        "  --skill-admit              run the signed skill admission hook\n"
        "  --egress                   run the process-boundary egress policy hook\n"
        "  --token-quota              run the per-task token quota hook\n"
        "  --core-safety              run the integrated core policy boundary\n"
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

typedef struct {
    bool step_perm;
    uint32_t step_perm_steps;
    const char *step_perm_journal;
    bool resume_demo;
    const char *resume_path;
    WuBuOSTrainMode wiring_mode;
    int64_t trusted_clock_max_skew_ns;
    const char *restricted_root;
    const char *restricted_path;
    const char *wizard_trace_ingest;
    const char *wizard_trace_out;
    const char *wizard_trace_deny_out;
    const char *wizard_trace_policy;
    const char *wizard_trace_owner;
    const char *wizard_trace_task;
    const char *wizard_trace_head;
    uint64_t wizard_trace_min_step;
    uint64_t wizard_trace_max_step;
    uint64_t wizard_trace_max_records;
    uint64_t wizard_trace_expect_records;
    bool wizard_trace_has_owner;
    bool wizard_trace_has_task;
    bool wizard_trace_has_min_step;
    bool wizard_trace_has_max_step;
    bool wizard_trace_has_max_records;
    bool wizard_trace_has_expect_records;
    const char *agent_trace_out;
    const char *agent_trace_owner;
    const char *agent_trace_task;
    const char *agent_workspace;
    uint32_t agent_max_turns;
    bool agent_has_max_turns;
    const char *agent_audit_log;
    const char *agent_audit_anchor;
    const char *agent_audit_key;
    const char *agent_audit_recorder;
    const char *agent_audit_agent;
    const char *agent_audit_principal;
    uint32_t agent_audit_kind;
    uint64_t agent_audit_target;
    uint64_t agent_audit_max_records;
    bool agent_audit_has_kind;
    bool agent_audit_has_target;
    bool agent_audit_has_max_records;
    bool agent_audit_sync;
    const char *agent_audit_pin;
    uint64_t agent_audit_pin_records;
    bool agent_audit_has_pin_records;
} WuBuOSTrainCli;

#define SHELL_CLI_MAX_EXEC_ALLOWS 64u
#define SHELL_CLI_MAX_LANDLOCK_ROOTS 32u

typedef struct {
    char path[WUBU_OS_LANDLOCK_PATH_MAX];
    uint32_t access;
} WuBuOSLandlockCliRoot;

typedef struct {
    const char *exec_root;
    const char *exec_interpreter;
    char exec_allows[SHELL_CLI_MAX_EXEC_ALLOWS][WUBU_OS_SHELL_PATH_MAX];
    uint32_t exec_allow_count;
    char seccomp_allows[WUBU_OS_SECCOMP_MAX_ALLOW][WUBU_OS_SECCOMP_NAME_MAX];
    uint32_t seccomp_allow_count;
    char seccomp_denies[WUBU_OS_SECCOMP_MAX_DENY][WUBU_OS_SECCOMP_NAME_MAX];
    uint32_t seccomp_deny_count;
    bool seccomp_requested;
    bool seccomp_no_baseline;
    bool seccomp_default_action_set;
    uint32_t seccomp_default_action;
    bool seccomp_errno_set;
    uint32_t seccomp_errno;
    WuBuOSLandlockCliRoot landlock_roots[SHELL_CLI_MAX_LANDLOCK_ROOTS];
    uint32_t landlock_root_count;
    bool proc_group_enabled;
    uint64_t proc_group_task_id;
} WuBuOSShellConfinementCli;

static int parse_seccomp_action_name(const char *name, uint32_t *out)
{
    if (!name || !out) return -1;
    if (strcmp(name, "allow") == 0) { *out = WUBU_OS_SECCOMP_ACTION_ALLOW; return 0; }
    if (strcmp(name, "errno") == 0) { *out = WUBU_OS_SECCOMP_ACTION_ERRNO; return 0; }
    if (strcmp(name, "kill_process") == 0) {
        *out = WUBU_OS_SECCOMP_ACTION_KILL_PROCESS;
        return 0;
    }
    if (strcmp(name, "kill_thread") == 0) {
        *out = WUBU_OS_SECCOMP_ACTION_KILL_THREAD;
        return 0;
    }
    if (strcmp(name, "trap") == 0) { *out = WUBU_OS_SECCOMP_ACTION_TRAP; return 0; }
    return -1;
}

static int shell_build_exec_policy(const WuBuOSShellConfinementCli *conf,
                                   WuBuOSExecAllow *exec)
{
    WuBuOSExecAllowCfg ecfg;
    wubu_os_exec_allow_default_config(&ecfg);
    if (strlen(conf->exec_root) >= sizeof(ecfg.root)) return -1;
    snprintf(ecfg.root, sizeof(ecfg.root), "%s", conf->exec_root);
    if (wubu_os_exec_allow_init(exec, &ecfg) != WUBU_OS_EXEC_ALLOW_OK) return -1;
    for (uint32_t i = 0u; i < conf->exec_allow_count; i++) {
        if (wubu_os_exec_allow_add(exec, conf->exec_allows[i]) !=
                WUBU_OS_EXEC_ALLOW_OK) {
            wubu_os_exec_allow_destroy(exec);
            return -1;
        }
    }
    return 0;
}

static int parse_landlock_root_spec(const char *spec,
                                    WuBuOSLandlockCliRoot *out)
{
    if (!spec || !*spec || !out) return -1;
    const char *colon = strchr(spec, ':');
    size_t plen = colon ? (size_t)(colon - spec) : strlen(spec);
    if (plen == 0u || plen >= sizeof(out->path) || spec[0] != '/') return -1;
    memcpy(out->path, spec, plen);
    out->path[plen] = '\0';
    out->access = 0u;
    if (!colon) {
        out->access = WUBU_OS_LANDLOCK_ACCESS_READ;
        return 0;
    }
    const char *p = colon + 1;
    while (*p) {
        const char *end = strchr(p, ':');
        size_t tlen = end ? (size_t)(end - p) : strlen(p);
        if (tlen == 0u) return -1;
#define LANDLOCK_TOK(s) (tlen == sizeof(s) - 1u && memcmp(p, (s), tlen) == 0)
        if (LANDLOCK_TOK("ro") || LANDLOCK_TOK("r") ||
            LANDLOCK_TOK("read")) {
            out->access |= WUBU_OS_LANDLOCK_ACCESS_READ;
        } else if (LANDLOCK_TOK("rw")) {
            out->access |= WUBU_OS_LANDLOCK_ACCESS_READ |
                           WUBU_OS_LANDLOCK_ACCESS_WRITE;
        } else if (LANDLOCK_TOK("w") || LANDLOCK_TOK("write")) {
            out->access |= WUBU_OS_LANDLOCK_ACCESS_WRITE;
        } else if (LANDLOCK_TOK("x") || LANDLOCK_TOK("exec") ||
                   LANDLOCK_TOK("execute")) {
            out->access |= WUBU_OS_LANDLOCK_ACCESS_EXECUTE;
        } else if (LANDLOCK_TOK("all")) {
            out->access |= WUBU_OS_LANDLOCK_ACCESS_READ |
                           WUBU_OS_LANDLOCK_ACCESS_WRITE |
                           WUBU_OS_LANDLOCK_ACCESS_EXECUTE;
        } else {
            return -1;
        }
#undef LANDLOCK_TOK
        if (!end) break;
        p = end + 1;
    }
    if (out->access == 0u) out->access = WUBU_OS_LANDLOCK_ACCESS_READ;
    return 0;
}

static WuBuOSLandlockDomain *shell_build_landlock_domain(
    const WuBuOSShellConfinementCli *conf)
{
    WuBuOSLandlockCfg cfg;
    wubu_os_landlock_default_config(&cfg);
    if (conf->landlock_root_count > cfg.max_roots) {
        cfg.max_roots = conf->landlock_root_count;
    }
    WuBuOSLandlockDomain *domain = wubu_os_landlock_create(&cfg);
    if (domain == NULL) return NULL;
    for (uint32_t i = 0u; i < conf->landlock_root_count; i++) {
        if (wubu_os_landlock_add_root(domain, conf->landlock_roots[i].path,
                                      conf->landlock_roots[i].access) !=
            WUBU_OS_LANDLOCK_OK) {
            wubu_os_landlock_destroy(domain);
            return NULL;
        }
    }
    return domain;
}

static int shell_build_proc_group(WuBuOSProcGroup *group)
{
    WuBuOSProcGroupCfg cfg;
    wubu_os_proc_group_default_config(&cfg);
    return wubu_os_proc_group_init(group, &cfg) == WUBU_OS_PROC_GROUP_OK ? 0 : -1;
}

static void shell_release_cli_confinement(WuBuOSExecAllow *exec_allow,
                                          bool exec_ready,
                                          WuBuOSLandlockDomain *landlock,
                                          bool landlock_ready,
                                          WuBuOSProcGroup *proc_group,
                                          bool proc_group_ready)
{
    if (exec_ready) wubu_os_exec_allow_destroy(exec_allow);
    if (landlock_ready) wubu_os_landlock_destroy(landlock);
    if (proc_group_ready) wubu_os_proc_group_destroy(proc_group);
}

static int shell_build_seccomp_policy(const WuBuOSShellConfinementCli *conf,
                                      WuBuOSSeccompPolicy *policy)
{
    WuBuOSSeccompCfg cfg;
    wubu_os_seccomp_default_config(&cfg);
    if (conf->seccomp_no_baseline) {
        cfg.include_file = false;
        cfg.include_process = false;
        cfg.include_io = false;
    }
    if (conf->seccomp_default_action_set) {
        cfg.default_action = conf->seccomp_default_action;
    }
    if (conf->seccomp_errno_set) cfg.deny_errno = conf->seccomp_errno;
    if (wubu_os_seccomp_init(policy, &cfg) != WUBU_OS_SECCOMP_OK) return -1;
    for (uint32_t i = 0u; i < conf->seccomp_allow_count; i++) {
        if (wubu_os_seccomp_allow_name(policy, conf->seccomp_allows[i]) !=
                WUBU_OS_SECCOMP_OK) {
            return -1;
        }
    }
    for (uint32_t i = 0u; i < conf->seccomp_deny_count; i++) {
        if (wubu_os_seccomp_deny_name(policy, conf->seccomp_denies[i]) !=
                WUBU_OS_SECCOMP_OK) {
            return -1;
        }
    }
    return 0;
}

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
            wubu_json_escape_fp(stdout, (const char *)buf);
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

enum {
    SHELL_MODE_NONE = 0,
    SHELL_MODE_RUN = 1,
    SHELL_MODE_REPLAY = 2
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

typedef struct {
    bool     nemo_guard;
    const char *guard_text;
    double   guard_curvature;
    double   guard_max_radius;
    double   guard_max_bn2;
    const char *guard_block_pattern;
    const char *guard_rewrite_from;
    const char *guard_rewrite_to;

    bool     nemo_speech;
    uint32_t speech_frames;
    uint64_t speech_seed;
    bool     speech_seed_set;
    double   speech_snr_min;
    double   speech_max_rtf;
    double   speech_max_bn2;
    uint32_t speech_vad_attack;
    uint32_t speech_vad_hangover;
    uint32_t speech_barge_confirm;
    uint32_t speech_barge_timeout;
    uint32_t speech_sample_rate;
    uint32_t speech_frame_len;
    uint32_t speech_hop_len;

    bool     nemo_curate;
    const char *curator_in;
    const char *curator_out;
    double   curate_curvature;
    double   curate_threshold;
    double   curate_quality_min;
    double   curate_max_bn2;
    uint32_t curate_dim;

    const char *teacher_pool_workflow;
    const char *teacher_pool_json;
    const char *teacher_pool_script;
    const char *teacher_pool_secrets_file;
    bool     teacher_pool_no_secrets_file;
} Phase8Cli;

static int run_step_perm_mode(uint32_t steps, const char *journal_path)
{
    WuBuOSStepPermCfg cfg;
    wubu_os_step_perm_default_cfg(&cfg);
    if (steps == 0u) steps = 2u;
    if (steps > 16u) steps = 16u;
    if (journal_path && journal_path[0]) {
        snprintf(cfg.journal_path, sizeof(cfg.journal_path), "%s", journal_path);
        cfg.journal_enabled = true;
    }
    if (wubu_os_step_perm_validate_cfg(&cfg) != WUBU_OS_STEP_PERM_OK) {
        fprintf(stderr, "wubuos: invalid --step-perm config\n");
        return 2;
    }
    WuBuOSStepPermGrant grants[16];
    memset(grants, 0, sizeof(grants));
    for (uint32_t s = 0u; s < steps; s++) {
        grants[s].step = s;
        grants[s].resource = s + 1u;
        grants[s].action = 1u;
        snprintf(grants[s].label, sizeof(grants[s].label),
                 "step%u.res%u.act1", s, s + 1u);
    }
    WuBuOSStepPermPolicySpec spec;
    memset(&spec, 0, sizeof(spec));
    spec.step_count = steps;
    spec.grants = grants;
    spec.grant_count = steps;

    WuBuOSStepPermPlan plan;
    memset(&plan, 0, sizeof(plan));
    int rc = wubu_os_step_perm_plan_compile(&cfg, &spec, &plan);
    if (rc != WUBU_OS_STEP_PERM_OK) {
        fprintf(stderr, "wubuos: step-perm plan compile failed rc=%d\n", rc);
        return 1;
    }
    WuBuOSStepPermEngine engine;
    memset(&engine, 0, sizeof(engine));
    rc = wubu_os_step_perm_init(&engine, &plan, &cfg);
    if (rc != WUBU_OS_STEP_PERM_OK) {
        fprintf(stderr, "wubuos: step-perm init failed rc=%d\n", rc);
        wubu_os_step_perm_plan_free(&plan);
        return 1;
    }

    uint64_t allowed = 0u, cross_denied = 0u;
    bool ok = true;
    for (uint32_t s = 0u; s < steps && ok; s++) {
        rc = (s == 0u) ? wubu_os_step_perm_begin_step(&engine, 0u)
                       : wubu_os_step_perm_advance(&engine, s);
        if (rc != WUBU_OS_STEP_PERM_OK) { ok = false; break; }
        WuBuOSStepPermDecision dec;
        memset(&dec, 0, sizeof(dec));
        if (wubu_os_step_perm_authorize(&engine, s + 1u, 1u, &dec) ==
            WUBU_OS_STEP_PERM_OK) {
            allowed++;
        } else {
            ok = false;
        }
        uint32_t other = (s + 1u < steps) ? (s + 2u) : 1u;
        if (wubu_os_step_perm_authorize(&engine, other, 1u, &dec) !=
            WUBU_OS_STEP_PERM_OK) {
            cross_denied++;
        } else {
            ok = false;
        }
    }
    (void)wubu_os_step_perm_end_step(&engine);

    WuBuOSStepPermStats st;
    memset(&st, 0, sizeof(st));
    wubu_os_step_perm_stats(&engine, &st);
    uint64_t digest = wubu_os_step_perm_trace_digest(&engine);
    printf("{\"mode\":\"step-perm\",\"steps\":%u,\"allowed\":%llu,"
           "\"cross_step_denied\":%llu,\"denied\":%llu,\"order_violations\":%llu,"
           "\"trace_digest\":\"%016llx\",\"ok\":%s}\n",
           steps, (unsigned long long)allowed,
           (unsigned long long)cross_denied,
           (unsigned long long)st.denied,
           (unsigned long long)st.order_violations,
           (unsigned long long)digest, ok ? "true" : "false");
    wubu_os_step_perm_destroy(&engine);
    wubu_os_step_perm_plan_free(&plan);
    return ok ? 0 : 1;
}

static int run_wizard_trace_ingest_mode(const WuBuOSTrainCli *t)
{
    if (!t || !t->wizard_trace_ingest || t->wizard_trace_ingest[0] == '\0') return 2;
    WuBuWizardTraceIngestConfig cfg;
    wubu_wizard_trace_default_config(&cfg);
    if (t->wizard_trace_has_owner) cfg.owner = t->wizard_trace_owner;
    if (t->wizard_trace_has_task) cfg.task_id = t->wizard_trace_task;
    if (t->wizard_trace_has_min_step) cfg.min_step = t->wizard_trace_min_step;
    if (t->wizard_trace_has_max_step) cfg.max_step = t->wizard_trace_max_step;
    if (t->wizard_trace_has_max_records) cfg.max_records = t->wizard_trace_max_records;
    if (t->wizard_trace_has_expect_records) {
        cfg.expected_records = t->wizard_trace_expect_records;
    }
    if (t->wizard_trace_policy && t->wizard_trace_policy[0]) {
        WuBuWizardTraceOutcomePolicy policy;
        if (wubu_wizard_trace_outcome_policy_parse(t->wizard_trace_policy,
                                                   &policy) !=
            WUBU_WIZARD_TRACE_OK) {
            fprintf(stderr,
                    "wubuos: --wizard-trace-policy must be "
                    "keep-all|allow-only|partition\n");
            return 2;
        }
        cfg.outcome_policy = policy;
    }
    if (t->wizard_trace_deny_out && t->wizard_trace_deny_out[0] &&
        cfg.outcome_policy != WUBU_WIZARD_TRACE_OUTCOME_PARTITION) {
        fprintf(stderr,
                "wubuos: --wizard-trace-deny-out requires "
                "--wizard-trace-policy partition\n");
        return 2;
    }
    uint8_t pinned[WUBU_OS_RESUME_SHA256_BYTES];
    if (t->wizard_trace_head && t->wizard_trace_head[0]) {
        if (wubu_wizard_trace_parse_hex(t->wizard_trace_head, pinned) !=
            WUBU_WIZARD_TRACE_OK) {
            fprintf(stderr, "wubuos: --wizard-trace-head must be 64 hex chars\n");
            return 2;
        }
        cfg.pin_head = true;
        cfg.expected_head_hash = pinned;
    }
    char default_out[600];
    const char *out = (t->wizard_trace_out && t->wizard_trace_out[0])
                          ? t->wizard_trace_out : default_out;
    if (!t->wizard_trace_out || t->wizard_trace_out[0] == '\0') {
        snprintf(default_out, sizeof(default_out), "%s.corpus",
                 t->wizard_trace_ingest);
    }
    int rc;
    if (cfg.outcome_policy == WUBU_WIZARD_TRACE_OUTCOME_PARTITION) {
        if (!t->wizard_trace_deny_out || t->wizard_trace_deny_out[0] == '\0') {
            fprintf(stderr,
                    "wubuos: --wizard-trace-policy partition requires "
                    "--wizard-trace-deny-out\n");
            return 2;
        }
        rc = wubu_wizard_trace_ingest_cli_partition(&cfg, t->wizard_trace_ingest,
                                                    out, t->wizard_trace_deny_out,
                                                    stdout);
    } else {
        rc = wubu_wizard_trace_ingest_cli(&cfg, t->wizard_trace_ingest, out,
                                          stdout);
    }
    if (rc != WUBU_WIZARD_TRACE_OK) {
        fprintf(stderr, "wubuos: wizard trace ingest rejected (%s, rc=%d)\n",
                wubu_wizard_trace_status_name(rc), rc);
        return 1;
    }
    return 0;
}

static int run_resume_mode(const char *path_in)
{
    char path[512];
    char jsonl[520];
    snprintf(path, sizeof(path), "%s",
             (path_in && path_in[0]) ? path_in
                                     : "/tmp/wubuos_resume_demo.wubures");
    snprintf(jsonl, sizeof(jsonl), "%s.jsonl", path);

    WuBuOSResumeConfig cfg;
    wubu_os_resume_default_config(&cfg);
    cfg.owner = "wubuos-cli";
    cfg.task_id = "cli-resume-demo";
    cfg.min_step = 0u;
    cfg.max_step = 16u;
    cfg.max_records = 16u;
    cfg.require_sealed = true;

    WuBuOSResumeLog log;
    memset(&log, 0, sizeof(log));
    int rc = wubu_os_resume_init(&log, &cfg);
    if (rc != WUBU_OS_RESUME_OK) {
        fprintf(stderr, "wubuos: resume init failed rc=%d\n", rc);
        return 1;
    }
    WuBuOSProvenanceRecord rec;
    memset(&rec, 0, sizeof(rec));
    rec.step = 1u;
    rec.kind = WUBU_OS_PROV_TOOL_STEP;
    rec.outcome = WUBU_OS_PROV_ALLOW;
    rec.value = 1u;
    rec.latency_us = 10u;
    snprintf(rec.tool, sizeof(rec.tool), "shell.exec");
    snprintf(rec.detail, sizeof(rec.detail), "cli demo tool step");
    rc = wubu_os_resume_append(&log, &rec);
    if (rc == WUBU_OS_RESUME_OK) {
        rec.step = 2u;
        rec.kind = WUBU_OS_PROV_PERMISSION;
        rec.outcome = WUBU_OS_PROV_DENY;
        snprintf(rec.tool, sizeof(rec.tool), "fs.write");
        snprintf(rec.detail, sizeof(rec.detail), "cli demo permission deny");
        rc = wubu_os_resume_append(&log, &rec);
    }
    if (rc == WUBU_OS_RESUME_OK) rc = wubu_os_resume_save(&log, path);
    if (rc != WUBU_OS_RESUME_OK) {
        fprintf(stderr, "wubuos: resume demo build/save failed rc=%d\n", rc);
        wubu_os_resume_destroy(&log);
        return 1;
    }

    WuBuOSResumeConfig vcfg = cfg;
    vcfg.pin_head = true;
    vcfg.expected_head_hash = log.head_hash;
    WuBuOSResumeLog loaded;
    memset(&loaded, 0, sizeof(loaded));
    WuBuOSResumeInfo info;
    memset(&info, 0, sizeof(info));
    rc = wubu_os_resume_load(&loaded, &vcfg, path, &info);
    if (rc != WUBU_OS_RESUME_OK) {
        fprintf(stderr, "wubuos: resume verify failed rc=%d\n", rc);
        wubu_os_resume_destroy(&loaded);
        wubu_os_resume_destroy(&log);
        unlink(path);
        return 1;
    }
    WuBuOSResumeReplayStats rs;
    memset(&rs, 0, sizeof(rs));
    int rrc = wubu_os_resume_replay(&loaded, &rs);
    int erc = wubu_os_resume_export_jsonl(&loaded, jsonl);
    char hex[WUBU_OS_RESUME_HASH_HEX];
    wubu_os_resume_hex(info.chain_head, WUBU_OS_RESUME_SHA256_BYTES,
                       hex, sizeof(hex));
    bool ok = rrc == WUBU_OS_RESUME_OK && erc == WUBU_OS_RESUME_OK &&
              rs.records == loaded.record_count && info.record_count >= 1u;
    printf("{\"mode\":\"resume\",\"records\":%llu,\"step\":%llu,"
           "\"allow\":%llu,\"deny\":%llu,\"sealed\":%s,\"head\":\"%s\","
           "\"exported\":%s,\"ok\":%s}\n",
           (unsigned long long)rs.records,
           (unsigned long long)rs.last_step,
           (unsigned long long)rs.allow_count,
           (unsigned long long)rs.deny_count,
           info.sealed ? "true" : "false", hex,
           erc == WUBU_OS_RESUME_OK ? "true" : "false",
           ok ? "true" : "false");
    wubu_os_resume_destroy(&loaded);
    wubu_os_resume_destroy(&log);
    unlink(path);
    unlink(jsonl);
    return ok ? 0 : 1;
}

static int parse_cli(int argc, char **argv, WuBuOSConfig *cfg,
                     WuBuNemoGymConfig *gcfg, int *gym_mode,
                     bool *run_smoke, const char **tool_eval,
                     const char **agent_turn, bool *run_tool_rl,
                     bool *run_voice_turn,
                     uint64_t *syscalls, bool *json_out, Phase8Cli *p8,
                     WuBuOSShellConfig *scfg, int *shell_mode,
                     const char **shell_cmd,
                     WuBuOSShellConfinementCli *shell_conf,
                     WuBuOSFsCli *fs,
                     WuBuOSTrainCli *train)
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
        } else if (strcmp(a, "--nemo-gym") == 0) {
            *gym_mode = GYM_MODE_EVAL;
        } else if (strcmp(a, "--nemo-guard") == 0) {
            p8->nemo_guard = true;
        } else if (strcmp(a, "--guard-text") == 0) {
            if (i + 1 >= argc) return -1;
            p8->guard_text = argv[++i];
        } else if (strcmp(a, "--guard-curvature") == 0) {
            if (i + 1 >= argc || parse_double(argv[++i], &p8->guard_curvature) != 0) return -1;
        } else if (strcmp(a, "--guard-max-radius") == 0) {
            if (i + 1 >= argc || parse_double(argv[++i], &p8->guard_max_radius) != 0) return -1;
        } else if (strcmp(a, "--guard-max-bn2") == 0) {
            if (i + 1 >= argc || parse_double(argv[++i], &p8->guard_max_bn2) != 0) return -1;
        } else if (strcmp(a, "--guard-block-pattern") == 0) {
            if (i + 1 >= argc) return -1;
            p8->guard_block_pattern = argv[++i];
        } else if (strcmp(a, "--guard-rewrite-from") == 0) {
            if (i + 1 >= argc) return -1;
            p8->guard_rewrite_from = argv[++i];
        } else if (strcmp(a, "--guard-rewrite-to") == 0) {
            if (i + 1 >= argc) return -1;
            p8->guard_rewrite_to = argv[++i];
        } else if (strcmp(a, "--nemo-speech") == 0) {
            p8->nemo_speech = true;
        } else if (strcmp(a, "--speech-frames") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &p8->speech_frames) != 0)
                return -1;
        } else if (strcmp(a, "--speech-seed") == 0) {
            if (i + 1 >= argc || parse_u64(argv[++i], &p8->speech_seed) != 0)
                return -1;
            p8->speech_seed_set = true;
        } else if (strcmp(a, "--speech-snr-min") == 0) {
            if (i + 1 >= argc || parse_double(argv[++i], &p8->speech_snr_min) != 0) return -1;
        } else if (strcmp(a, "--speech-max-rtf") == 0) {
            if (i + 1 >= argc || parse_double(argv[++i], &p8->speech_max_rtf) != 0) return -1;
        } else if (strcmp(a, "--speech-max-bn2") == 0) {
            if (i + 1 >= argc || parse_double(argv[++i], &p8->speech_max_bn2) != 0) return -1;
        } else if (strcmp(a, "--speech-vad-attack") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &p8->speech_vad_attack) != 0) return -1;
        } else if (strcmp(a, "--speech-vad-hangover") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &p8->speech_vad_hangover) != 0) return -1;
        } else if (strcmp(a, "--speech-barge-confirm") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &p8->speech_barge_confirm) != 0) return -1;
        } else if (strcmp(a, "--speech-barge-timeout") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &p8->speech_barge_timeout) != 0) return -1;
        } else if (strcmp(a, "--speech-sample-rate") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &p8->speech_sample_rate) != 0) return -1;
        } else if (strcmp(a, "--speech-frame-len") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &p8->speech_frame_len) != 0) return -1;
        } else if (strcmp(a, "--speech-hop-len") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &p8->speech_hop_len) != 0) return -1;
        } else if (strcmp(a, "--nemo-curator") == 0) {
            p8->nemo_curate = true;
        } else if (strcmp(a, "--curator-in") == 0) {
            if (i + 1 >= argc) return -1;
            p8->curator_in = argv[++i];
        } else if (strcmp(a, "--curator-out") == 0) {
            if (i + 1 >= argc) return -1;
            p8->curator_out = argv[++i];
        } else if (strcmp(a, "--nemo-curate-curvature") == 0) {
            if (i + 1 >= argc || parse_double(argv[++i], &p8->curate_curvature) != 0) return -1;
        } else if (strcmp(a, "--nemo-curate-threshold") == 0) {
            if (i + 1 >= argc || parse_double(argv[++i], &p8->curate_threshold) != 0) return -1;
        } else if (strcmp(a, "--nemo-curate-quality-min") == 0) {
            if (i + 1 >= argc || parse_double(argv[++i], &p8->curate_quality_min) != 0) return -1;
        } else if (strcmp(a, "--nemo-curate-max-bn2") == 0) {
            if (i + 1 >= argc || parse_double(argv[++i], &p8->curate_max_bn2) != 0) return -1;
        } else if (strcmp(a, "--nemo-curate-dim") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &p8->curate_dim) != 0) return -1;
        } else if (strcmp(a, "--teacher-pool") == 0) {
            if (i + 1 >= argc) return -1;
            p8->teacher_pool_workflow = argv[++i];
        } else if (strcmp(a, "--teacher-pool-json") == 0) {
            if (i + 1 >= argc) return -1;
            p8->teacher_pool_json = argv[++i];
        } else if (strcmp(a, "--teacher-pool-script") == 0) {
            if (i + 1 >= argc) return -1;
            p8->teacher_pool_script = argv[++i];
        } else if (strcmp(a, "--teacher-pool-secrets-file") == 0) {
            if (i + 1 >= argc) return -1;
            p8->teacher_pool_secrets_file = argv[++i];
        } else if (strcmp(a, "--teacher-pool-no-secrets-file") == 0) {
            p8->teacher_pool_no_secrets_file = true;
        } else if (strcmp(a, "--shell-cmd") == 0) {
            if (i + 1 >= argc) return -1;
            *shell_cmd = argv[++i];
            *shell_mode = SHELL_MODE_RUN;
        } else if (strcmp(a, "--shell-replay") == 0) {
            *shell_mode = SHELL_MODE_REPLAY;
        } else if (strcmp(a, "--shell-root") == 0) {
            if (i + 1 >= argc) return -1;
            snprintf(scfg->sandbox_root, sizeof(scfg->sandbox_root), "%s", argv[++i]);
        } else if (strcmp(a, "--shell-state") == 0) {
            if (i + 1 >= argc) return -1;
            snprintf(scfg->state_dir, sizeof(scfg->state_dir), "%s", argv[++i]);
        } else if (strcmp(a, "--shell-id") == 0) {
            if (i + 1 >= argc) return -1;
            snprintf(scfg->session_id, sizeof(scfg->session_id), "%s", argv[++i]);
        } else if (strcmp(a, "--shell-timeout-ms") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &scfg->timeout_ms) != 0) return -1;
        } else if (strcmp(a, "--shell-poll-ms") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &scfg->poll_slice_ms) != 0) return -1;
        } else if (strcmp(a, "--shell-max-output") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &scfg->max_output_bytes) != 0) return -1;
        } else if (strcmp(a, "--shell-max-commands") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &scfg->max_commands) != 0) return -1;
        } else if (strcmp(a, "--shell-max-journal") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &scfg->max_journal_records) != 0) return -1;
        } else if (strcmp(a, "--shell-max-telemetry") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &scfg->max_telemetry_records) != 0) return -1;
        } else if (strcmp(a, "--shell-max-rss-kb") == 0) {
            if (i + 1 >= argc || parse_u64(argv[++i], &scfg->max_rss_kb) != 0) return -1;
        } else if (strcmp(a, "--shell-max-procs") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &scfg->max_procs) != 0) return -1;
        } else if (strcmp(a, "--shell-max-cpu-sec") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &scfg->max_cpu_seconds) != 0) return -1;
        } else if (strcmp(a, "--shell-allow-network") == 0) {
            scfg->allow_network = true;
        } else if (strcmp(a, "--shell-allow-env") == 0) {
            scfg->allow_env_expansion = true;
        } else if (strcmp(a, "--shell-no-background") == 0) {
            scfg->allow_background = false;
        } else if (strcmp(a, "--shell-no-compound") == 0) {
            scfg->allow_compound = false;
        } else if (strcmp(a, "--shell-no-redirect") == 0) {
            scfg->allow_redirect = false;
        } else if (strcmp(a, "--shell-journal-sync") == 0) {
            scfg->journal_sync = true;
        } else if (strcmp(a, "--shell-no-telemetry") == 0) {
            scfg->telemetry_enabled = false;
        } else if (strcmp(a, "--shell-unconfined") == 0) {
            scfg->allow_unconfined_exec = true;
        } else if (strcmp(a, "--shell-deny-cmd") == 0) {
            if (i + 1 >= argc) return -1;
            if (scfg->deny_command_count >= WUBU_OS_SHELL_DENY_MAX) return -1;
            snprintf(scfg->deny_commands[scfg->deny_command_count],
                     WUBU_OS_SHELL_DENY_LEN, "%s", argv[++i]);
            scfg->deny_command_count++;
        } else if (strcmp(a, "--exec-root") == 0) {
            if (i + 1 >= argc) return -1;
            shell_conf->exec_root = argv[++i];
        } else if (strcmp(a, "--exec-allow") == 0) {
            if (i + 1 >= argc ||
                shell_conf->exec_allow_count >= SHELL_CLI_MAX_EXEC_ALLOWS) {
                return -1;
            }
            snprintf(shell_conf->exec_allows[shell_conf->exec_allow_count++],
                     WUBU_OS_SHELL_PATH_MAX, "%s", argv[++i]);
        } else if (strcmp(a, "--exec-interpreter") == 0) {
            if (i + 1 >= argc) return -1;
            shell_conf->exec_interpreter = argv[++i];
        } else if (strcmp(a, "--seccomp") == 0) {
            shell_conf->seccomp_requested = true;
        } else if (strcmp(a, "--seccomp-allow") == 0) {
            if (i + 1 >= argc ||
                shell_conf->seccomp_allow_count >= WUBU_OS_SECCOMP_MAX_ALLOW) {
                return -1;
            }
            shell_conf->seccomp_requested = true;
            snprintf(shell_conf->seccomp_allows[
                         shell_conf->seccomp_allow_count++],
                     WUBU_OS_SECCOMP_NAME_MAX, "%s", argv[++i]);
        } else if (strcmp(a, "--seccomp-deny") == 0) {
            if (i + 1 >= argc ||
                shell_conf->seccomp_deny_count >= WUBU_OS_SECCOMP_MAX_DENY) {
                return -1;
            }
            shell_conf->seccomp_requested = true;
            snprintf(shell_conf->seccomp_denies[
                         shell_conf->seccomp_deny_count++],
                     WUBU_OS_SECCOMP_NAME_MAX, "%s", argv[++i]);
        } else if (strcmp(a, "--seccomp-default-action") == 0) {
            if (i + 1 >= argc ||
                parse_seccomp_action_name(argv[++i],
                    &shell_conf->seccomp_default_action) != 0) {
                return -1;
            }
            shell_conf->seccomp_requested = true;
            shell_conf->seccomp_default_action_set = true;
        } else if (strcmp(a, "--seccomp-errno") == 0) {
            if (i + 1 >= argc ||
                parse_u32(argv[++i], &shell_conf->seccomp_errno) != 0) {
                return -1;
            }
            shell_conf->seccomp_requested = true;
            shell_conf->seccomp_errno_set = true;
        } else if (strcmp(a, "--no-seccomp-baseline") == 0) {
            shell_conf->seccomp_requested = true;
            shell_conf->seccomp_no_baseline = true;
        } else if (strcmp(a, "--landlock-root") == 0) {
            if (i + 1 >= argc ||
                shell_conf->landlock_root_count >= SHELL_CLI_MAX_LANDLOCK_ROOTS ||
                parse_landlock_root_spec(
                    argv[++i],
                    &shell_conf->landlock_roots[
                        shell_conf->landlock_root_count]) != 0) {
                return -1;
            }
            shell_conf->landlock_root_count++;
        } else if (strcmp(a, "--proc-group") == 0) {
            shell_conf->proc_group_enabled = true;
            if (shell_conf->proc_group_task_id == 0u) {
                shell_conf->proc_group_task_id = 1u;
            }
        } else if (strcmp(a, "--proc-group-task") == 0) {
            if (i + 1 >= argc ||
                parse_u64(argv[++i],
                    &shell_conf->proc_group_task_id) != 0 ||
                shell_conf->proc_group_task_id == 0u) {
                return -1;
            }
            shell_conf->proc_group_enabled = true;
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
        } else if (strcmp(a, "--step-perm") == 0) {
            train->step_perm = true;
        } else if (strcmp(a, "--step-perm-steps") == 0) {
            if (i + 1 >= argc || parse_u32(argv[++i], &train->step_perm_steps) != 0)
                return -1;
        } else if (strcmp(a, "--step-perm-journal") == 0) {
            if (i + 1 >= argc) return -1;
            train->step_perm_journal = argv[++i];
        } else if (strcmp(a, "--resume-demo") == 0) {
            train->resume_demo = true;
        } else if (strcmp(a, "--resume-path") == 0) {
            if (i + 1 >= argc) return -1;
            train->resume_path = argv[++i];
        } else if (strcmp(a, "--effect-outbox") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_EFFECT_OUTBOX;
        } else if (strcmp(a, "--cap-delegate") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_CAP_DELEGATE;
        } else if (strcmp(a, "--fetched-content") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_FETCHED_CONTENT;
        } else if (strcmp(a, "--taint-log") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_TAINT_LOG;
        } else if (strcmp(a, "--vmem") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_VERSIONED_MEMORY;
        } else if (strcmp(a, "--note-prov") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_NOTE_PROVENANCE;
        } else if (strcmp(a, "--restricted-view") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_RESTRICTED_VIEW;
        } else if (strcmp(a, "--restricted-root") == 0) {
            if (i + 1 >= argc) return -1;
            train->restricted_root = argv[++i];
        } else if (strcmp(a, "--restricted-path") == 0) {
            if (i + 1 >= argc) return -1;
            train->restricted_path = argv[++i];
        } else if (strcmp(a, "--fd-table") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_FD_TABLE;
        } else if (strcmp(a, "--mediate") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_PROCESS_MEDIATION;
        } else if (strcmp(a, "--schedule-restore") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_SCHEDULE_RESTORE;
        } else if (strcmp(a, "--trusted-clock") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_TRUSTED_CLOCK;
        } else if (strcmp(a, "--trusted-clock-max-skew-ns") == 0) {
            uint64_t ns = 0u;
            if (i + 1 >= argc || parse_u64(argv[++i], &ns) != 0 ||
                ns > (uint64_t)INT64_MAX) {
                return -1;
            }
            train->trusted_clock_max_skew_ns = (int64_t)ns;
        } else if (strcmp(a, "--task-stop") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_TASK_STOP;
        } else if (strcmp(a, "--error-channel") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_ERROR_CHANNEL;
        } else if (strcmp(a, "--perm-monitor") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_PERM_MONITOR;
        } else if (strcmp(a, "--skill-admit") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_SKILL_ADMIT;
        } else if (strcmp(a, "--egress") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_EGRESS_POLICY;
        } else if (strcmp(a, "--config-integrity") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_CONFIG_INTEGRITY;        } else if (strcmp(a, "--sender-auth") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_SENDER_AUTH;        } else if (strcmp(a, "--effect-txn") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_EFFECT_TXN;        } else if (strcmp(a, "--principal") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_PRINCIPAL;        } else if (strcmp(a, "--driver-desc") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_DRIVER_DESC;        } else if (strcmp(a, "--schema-contract") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_SCHEMA_CONTRACT;        } else if (strcmp(a, "--audit-log") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_AUDIT_LOG;        } else if (strcmp(a, "--secret-isolation") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_SECRET_ISOLATION;        } else if (strcmp(a, "--approval-bind") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_APPROVAL_BIND;        } else if (strcmp(a, "--resource-quota") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_RESOURCE_QUOTA;        } else if (strcmp(a, "--path-revalidate") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_PATH_REVALIDATE;        } else if (strcmp(a, "--namespace") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_NAMESPACE;        } else if (strcmp(a, "--env-sanitize") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_ENV_SANITIZE;        } else if (strcmp(a, "--resolved-egress") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_RESOLVED_EGRESS;        } else if (strcmp(a, "--fd-inherit") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_FD_INHERIT;        } else if (strcmp(a, "--temp-create") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_TEMP_CREATE;        } else if (strcmp(a, "--create-mode") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_CREATE_MODE;        } else if (strcmp(a, "--hardlink") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_HARDLINK;        } else if (strcmp(a, "--core-dump") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_CORE_DUMP;        } else if (strcmp(a, "--symlink") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_SYMLINK;        } else if (strcmp(a, "--rename") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_RENAME;        } else if (strcmp(a, "--unlink") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_UNLINK;        } else if (strcmp(a, "--mkdir") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_MKDIR;        } else if (strcmp(a, "--truncate") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_TRUNCATE;        } else if (strcmp(a, "--chmod") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_CHMOD;        } else if (strcmp(a, "--rmdir") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_RMDIR;        } else if (strcmp(a, "--cwd") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_CWD;        } else if (strcmp(a, "--umask") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_UMASK;
        } else if (strcmp(a, "--core-safety") == 0) {
            train->wiring_mode = WUBU_OS_TRAIN_MODE_CORE_SAFETY;
        } else if (strcmp(a, "--wizard-trace-ingest") == 0) {
            if (i + 1 >= argc) return -1;
            train->wizard_trace_ingest = argv[++i];
        } else if (strcmp(a, "--wizard-trace-out") == 0) {
            if (i + 1 >= argc) return -1;
            train->wizard_trace_out = argv[++i];
        } else if (strcmp(a, "--wizard-trace-deny-out") == 0) {
            if (i + 1 >= argc) return -1;
            train->wizard_trace_deny_out = argv[++i];
        } else if (strcmp(a, "--wizard-trace-policy") == 0) {
            if (i + 1 >= argc) return -1;
            train->wizard_trace_policy = argv[++i];
        } else if (strcmp(a, "--wizard-trace-owner") == 0) {
            if (i + 1 >= argc) return -1;
            train->wizard_trace_owner = argv[++i];
            train->wizard_trace_has_owner = true;
        } else if (strcmp(a, "--wizard-trace-task") == 0) {
            if (i + 1 >= argc) return -1;
            train->wizard_trace_task = argv[++i];
            train->wizard_trace_has_task = true;
        } else if (strcmp(a, "--wizard-trace-head") == 0) {
            if (i + 1 >= argc) return -1;
            train->wizard_trace_head = argv[++i];
        } else if (strcmp(a, "--wizard-trace-min-step") == 0) {
            if (i + 1 >= argc || parse_u64(argv[++i], &train->wizard_trace_min_step) != 0)
                return -1;
            train->wizard_trace_has_min_step = true;
        } else if (strcmp(a, "--wizard-trace-max-step") == 0) {
            if (i + 1 >= argc || parse_u64(argv[++i], &train->wizard_trace_max_step) != 0)
                return -1;
            train->wizard_trace_has_max_step = true;
        } else if (strcmp(a, "--wizard-trace-max-records") == 0) {
            if (i + 1 >= argc || parse_u64(argv[++i], &train->wizard_trace_max_records) != 0)
                return -1;
            train->wizard_trace_has_max_records = true;
        } else if (strcmp(a, "--wizard-trace-expect-records") == 0) {
            if (i + 1 >= argc || parse_u64(argv[++i], &train->wizard_trace_expect_records) != 0)
                return -1;
            train->wizard_trace_has_expect_records = true;
        } else if (strcmp(a, "--agent-trace-out") == 0) {
            if (i + 1 >= argc) return -1;
            train->agent_trace_out = argv[++i];
        } else if (strcmp(a, "--agent-trace-owner") == 0) {
            if (i + 1 >= argc) return -1;
            train->agent_trace_owner = argv[++i];
        } else if (strcmp(a, "--agent-trace-task") == 0) {
            if (i + 1 >= argc) return -1;
            train->agent_trace_task = argv[++i];
        } else if (strcmp(a, "--agent-workspace") == 0) {
            if (i + 1 >= argc) return -1;
            train->agent_workspace = argv[++i];
        } else if (strcmp(a, "--agent-max-turns") == 0) {
            if (i + 1 >= argc ||
                parse_u32(argv[++i], &train->agent_max_turns) != 0)
                return -1;
            train->agent_has_max_turns = true;
        } else if (strcmp(a, "--agent-audit-log") == 0) {
            if (i + 1 >= argc) return -1;
            train->agent_audit_log = argv[++i];
        } else if (strcmp(a, "--agent-audit-anchor") == 0) {
            if (i + 1 >= argc) return -1;
            train->agent_audit_anchor = argv[++i];
        } else if (strcmp(a, "--agent-audit-key") == 0) {
            if (i + 1 >= argc) return -1;
            train->agent_audit_key = argv[++i];
        } else if (strcmp(a, "--agent-audit-recorder") == 0) {
            if (i + 1 >= argc) return -1;
            train->agent_audit_recorder = argv[++i];
        } else if (strcmp(a, "--agent-audit-agent") == 0) {
            if (i + 1 >= argc) return -1;
            train->agent_audit_agent = argv[++i];
        } else if (strcmp(a, "--agent-audit-principal") == 0) {
            if (i + 1 >= argc) return -1;
            train->agent_audit_principal = argv[++i];
        } else if (strcmp(a, "--agent-audit-kind") == 0) {
            if (i + 1 >= argc ||
                parse_u32(argv[++i], &train->agent_audit_kind) != 0)
                return -1;
            train->agent_audit_has_kind = true;
        } else if (strcmp(a, "--agent-audit-target") == 0) {
            if (i + 1 >= argc ||
                parse_u64(argv[++i], &train->agent_audit_target) != 0)
                return -1;
            train->agent_audit_has_target = true;
        } else if (strcmp(a, "--agent-audit-max-records") == 0) {
            if (i + 1 >= argc ||
                parse_u64(argv[++i], &train->agent_audit_max_records) != 0)
                return -1;
            train->agent_audit_has_max_records = true;
        } else if (strcmp(a, "--agent-audit-sync") == 0) {
            train->agent_audit_sync = true;
        } else if (strcmp(a, "--agent-audit-pin") == 0) {
            if (i + 1 >= argc) return -1;
            train->agent_audit_pin = argv[++i];
        } else if (strcmp(a, "--agent-audit-pin-records") == 0) {
            if (i + 1 >= argc ||
                parse_u64(argv[++i], &train->agent_audit_pin_records) != 0)
                return -1;
            train->agent_audit_has_pin_records = true;
        } else {
            fprintf(stderr, "wubuos: unknown option '%s'\n", a);
            return -1;
        }
    }
    return 0;
}

static int run_gym_mode(int gym_mode, const WuBuNemoGymConfig *gcfg)
{
    int mode = WUBU_CLI_GYM_MODE_EVAL;
    if (gym_mode == GYM_MODE_EXPERIMENT) mode = WUBU_CLI_GYM_MODE_EXPERIMENT;
    else if (gym_mode == GYM_MODE_HARDEN) mode = WUBU_CLI_GYM_MODE_HARDEN;
    return wubu_cli_run_nemo_gym(gcfg, mode, stdout);
}

/* ------------------------------------------------------------------------- */
/* Phase 10 plumber wiring: persistent agent, tool-use RL, hyperbolic voice. */
/* ------------------------------------------------------------------------- */

static int validate_agent_workspace_path(const char *path)
{
    if (!path || path[0] == '\0') return -1;
    if (strlen(path) >= (size_t)WUBU_OS_AGENT_PATH_MAX) return -1;
    struct stat st;
    if (stat(path, &st) == 0) {
        if (!S_ISDIR(st.st_mode)) return -1;
    } else if (errno != ENOENT) {
        return -1;
    }
    return 0;
}

static void remove_agent_workspace_tree(const char *path)
{
    struct stat st;
    if (!path || path[0] == '\0') return;
    if (lstat(path, &st) != 0) return;
    if (S_ISDIR(st.st_mode)) {
        DIR *dir = opendir(path);
        if (dir) {
            struct dirent *ent;
            while ((ent = readdir(dir)) != NULL) {
                if (strcmp(ent->d_name, ".") == 0 ||
                    strcmp(ent->d_name, "..") == 0) continue;
                char child[WUBU_OS_AGENT_PATH_MAX + 256];
                int n = snprintf(child, sizeof(child), "%s/%s",
                                 path, ent->d_name);
                if (n > 0 && (size_t)n < sizeof(child)) {
                    remove_agent_workspace_tree(child);
                }
            }
            (void)closedir(dir);
        }
        (void)rmdir(path);
    } else {
        (void)unlink(path);
    }
}

typedef struct {
    bool     enabled;
    bool     verified;
    uint64_t records;
    char     head_hex[WUBU_OS_AUDIT_HASH_HEX];
    uint64_t appended;
    bool     pin_checked;
    bool     pin_ok;
} AgentAuditReport;

static void audit_report_set_head(AgentAuditReport *rep, const uint8_t *head)
{
    if (!rep) return;
    rep->head_hex[0] = '\0';
    if (head) {
        wubu_os_audit_hex(head, WUBU_OS_AUDIT_SHA256_BYTES,
                          rep->head_hex, sizeof(rep->head_hex));
    }
}

static bool agent_audit_has_any_option(const WuBuOSTrainCli *opt)
{
    if (!opt) return false;
    return (opt->agent_audit_anchor && opt->agent_audit_anchor[0] != '\0') ||
           (opt->agent_audit_key && opt->agent_audit_key[0] != '\0') ||
           (opt->agent_audit_recorder && opt->agent_audit_recorder[0] != '\0') ||
           (opt->agent_audit_agent && opt->agent_audit_agent[0] != '\0') ||
           (opt->agent_audit_principal &&
            opt->agent_audit_principal[0] != '\0') ||
           opt->agent_audit_has_kind || opt->agent_audit_has_target ||
           opt->agent_audit_has_max_records || opt->agent_audit_sync ||
           (opt->agent_audit_pin && opt->agent_audit_pin[0] != '\0') ||
           opt->agent_audit_has_pin_records;
}

static bool cli_path_within_root(const char *root, const char *path)
{
    if (!root || !path || root[0] == '\0' || path[0] == '\0') return false;
    size_t rlen = strlen(root);
    while (rlen > 1u && root[rlen - 1u] == '/') rlen--;
    if (strncmp(root, path, rlen) != 0) return false;
    return path[rlen] == '\0' || path[rlen] == '/';
}

static int audit_hex_nibble(int c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int audit_decode_hex_exact(const char *hex, size_t hex_len,
                                  uint8_t *out, size_t out_len)
{
    if (!hex || !out || hex_len != out_len * 2u) return -1;
    for (size_t i = 0u; i < out_len; i++) {
        int hi = audit_hex_nibble((unsigned char)hex[i * 2u]);
        int lo = audit_hex_nibble((unsigned char)hex[i * 2u + 1u]);
        if (hi < 0 || lo < 0) return -1;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return 0;
}

static int read_agent_audit_key(const char *path,
                                uint8_t out[WUBU_OS_AUDIT_KEY_BYTES])
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    unsigned char buf[256];
    size_t got = fread(buf, 1u, sizeof(buf), fp);
    bool read_err = ferror(fp) != 0;
    (void)fclose(fp);
    if (read_err) return -1;
    if (got == (size_t)WUBU_OS_AUDIT_KEY_BYTES) {
        memcpy(out, buf, WUBU_OS_AUDIT_KEY_BYTES);
        return 0;
    }
    size_t n = got;
    while (n > 0u && (buf[n - 1u] == '\n' || buf[n - 1u] == '\r')) n--;
    return audit_decode_hex_exact((const char *)buf, n, out,
                                  WUBU_OS_AUDIT_KEY_BYTES);
}

static int build_agent_audit_config(const WuBuOSTrainCli *opt,
                                    const char *workspace_root,
                                    WuBuOSAgentCfg *acfg,
                                    WuBuOSAuditConfig *out_cfg,
                                    uint8_t pin_head[WUBU_OS_AUDIT_SHA256_BYTES],
                                    bool *has_pin_out)
{
    WuBuOSAuditConfig audit;
    wubu_os_audit_default_config(&audit);

    if (!opt->agent_audit_log || opt->agent_audit_log[0] == '\0' ||
        !opt->agent_audit_anchor || opt->agent_audit_anchor[0] == '\0') {
        fprintf(stderr,
                "wubuos: --agent-audit-log and --agent-audit-anchor are required\n");
        return -1;
    }
    if (!opt->agent_audit_key || opt->agent_audit_key[0] == '\0') {
        fprintf(stderr, "wubuos: --agent-audit-key is required\n");
        return -1;
    }
    if (!opt->agent_audit_recorder || opt->agent_audit_recorder[0] == '\0' ||
        !opt->agent_audit_agent || opt->agent_audit_agent[0] == '\0' ||
        !opt->agent_audit_principal || opt->agent_audit_principal[0] == '\0') {
        fprintf(stderr,
                "wubuos: --agent-audit-recorder, --agent-audit-agent and "
                "--agent-audit-principal are required\n");
        return -1;
    }
    if (strlen(opt->agent_audit_log) >= sizeof(audit.log_path) ||
        strlen(opt->agent_audit_anchor) >= sizeof(audit.anchor_path) ||
        strlen(opt->agent_audit_recorder) >= sizeof(audit.recorder_id) ||
        strlen(opt->agent_audit_agent) >= sizeof(audit.agent_id) ||
        strlen(opt->agent_audit_principal) >= sizeof(audit.principal)) {
        fprintf(stderr, "wubuos: --agent-audit path or identity too long\n");
        return -1;
    }
    if (!opt->agent_audit_has_kind || opt->agent_audit_kind == 0u) {
        fprintf(stderr,
                "wubuos: --agent-audit-kind must be a non-zero event kind\n");
        return -1;
    }
    if (cli_path_within_root(workspace_root, opt->agent_audit_key)) {
        fprintf(stderr,
                "wubuos: --agent-audit-key must live outside the agent workspace\n");
        return -1;
    }
    if (read_agent_audit_key(opt->agent_audit_key, audit.authority_key) != 0) {
        fprintf(stderr,
                "wubuos: --agent-audit-key must be 32 raw bytes or 64 hex chars\n");
        return -1;
    }
    audit.has_authority_key = true;

    bool has_pin = (opt->agent_audit_pin && opt->agent_audit_pin[0] != '\0');
    bool has_pin_records = opt->agent_audit_has_pin_records;
    if (has_pin != has_pin_records) {
        fprintf(stderr,
                "wubuos: --agent-audit-pin and --agent-audit-pin-records must "
                "be supplied together\n");
        return -1;
    }
    if (has_pin) {
        if (audit_decode_hex_exact(opt->agent_audit_pin,
                                   strlen(opt->agent_audit_pin), pin_head,
                                   WUBU_OS_AUDIT_SHA256_BYTES) != 0) {
            fprintf(stderr,
                    "wubuos: --agent-audit-pin must be 64 hex characters\n");
            return -1;
        }
    }
    *has_pin_out = has_pin;

    snprintf(audit.log_path, sizeof(audit.log_path), "%s", opt->agent_audit_log);
    snprintf(audit.anchor_path, sizeof(audit.anchor_path), "%s",
             opt->agent_audit_anchor);
    snprintf(audit.agent_root, sizeof(audit.agent_root), "%s", workspace_root);
    snprintf(audit.recorder_id, sizeof(audit.recorder_id), "%s",
             opt->agent_audit_recorder);
    snprintf(audit.agent_id, sizeof(audit.agent_id), "%s",
             opt->agent_audit_agent);
    snprintf(audit.principal, sizeof(audit.principal), "%s",
             opt->agent_audit_principal);
    if (opt->agent_audit_has_max_records) {
        audit.max_records = opt->agent_audit_max_records;
    }
    audit.sync_on_write = opt->agent_audit_sync;

    int vrc = wubu_os_audit_validate_config(&audit);
    if (vrc != WUBU_OS_AUDIT_OK) {
        fprintf(stderr, "wubuos: invalid --agent-audit config rc=%d\n", vrc);
        return -1;
    }
    if (has_pin) {
        WuBuOSAuditConfig pinned = audit;
        pinned.pin_head = true;
        pinned.expected_head_hash = pin_head;
        pinned.expected_count = opt->agent_audit_pin_records;
        int prc = wubu_os_audit_validate_config(&pinned);
        if (prc != WUBU_OS_AUDIT_OK) {
            fprintf(stderr, "wubuos: invalid --agent-audit pin rc=%d\n", prc);
            return -1;
        }
    }

    acfg->audit = audit;
    acfg->audit_enabled = true;
    acfg->audit_kind = opt->agent_audit_kind;
    acfg->audit_target = opt->agent_audit_has_target
                             ? opt->agent_audit_target
                             : 0u;
    *out_cfg = audit;
    return 0;
}

static void emit_agent_turn_json(const char *expr,
                                 const WuBuOSTrainCli *train,
                                 const char *workspace,
                                 const WuBuOSAgentTurnResult *tr,
                                 const WuBuOSAgentStats *st,
                                 const WuBuOSAgentRecoveryReport *rec,
                                 uint64_t journal_records,
                                 bool recovered,
                                 bool trace_ok,
                                 const WuBuOSAgentTraceStats *tstats,
                                 const char *trace_head_hex,
                                 const uint8_t *digest,
                                 const AgentAuditReport *audit)
{
    printf("{\"mode\":\"agent-turn\",\"expr\":\"%s\",\"valid\":%s,\"value\":%lld,"
           "\"turns\":%llu,\"accepted\":%llu,\"rejected\":%llu,"
           "\"continuation_bytes\":%llu,\"max_bn2\":%.6f,\"state_digest\":\"",
           expr, tr->tool_valid ? "true" : "false", (long long)tr->value,
           (unsigned long long)st->turns,
           (unsigned long long)st->tool_accepted,
           (unsigned long long)st->tool_rejected,
           (unsigned long long)st->continuation_bytes_written,
           st->max_bn2);
    for (size_t i = 0u; i < WUBU_OS_AGENT_SHA256_BYTES; i++)
        printf("%02x", digest[i]);
    fputs("\",\"trace_written\":", stdout);
    fputs(trace_ok ? "true" : "false", stdout);
    fprintf(stdout, ",\"trace_records\":%llu,\"trace_head\":\"%s\"",
            (unsigned long long)tstats->records, trace_head_hex);
    if (train && train->agent_trace_out && train->agent_trace_out[0] != '\0') {
        fputs(",\"trace_out\":\"", stdout);
        wubu_json_escape_fp(stdout, train->agent_trace_out);
        fputc('"', stdout);
    }
    fprintf(stdout,
            ",\"recovered\":%s,\"journal_records\":%llu,"
            "\"journal_replayed\":%llu,\"journal_rollbacks\":%llu,"
            "\"truncated_bytes\":%llu,\"corruption_detected\":%s,"
            "\"workspace\":\"",
            recovered ? "true" : "false",
            (unsigned long long)journal_records,
            (unsigned long long)rec->committed_replayed,
            (unsigned long long)rec->rolled_back,
            (unsigned long long)rec->truncated_bytes,
            rec->corruption_detected ? "true" : "false");
    if (workspace) wubu_json_escape_fp(stdout, workspace);
    fputc('"', stdout);
    fprintf(stdout,
            ",\"audit_enabled\":%s,\"audit_verified\":%s,"
            "\"audit_records\":%llu,\"audit_head\":\"%s\","
            "\"audit_appended\":%llu,\"audit_pin_checked\":%s,"
            "\"audit_pin_ok\":%s}\n",
            (audit && audit->enabled) ? "true" : "false",
            (audit && audit->verified) ? "true" : "false",
            (unsigned long long)(audit ? audit->records : 0ull),
            (audit && audit->head_hex[0] != '\0') ? audit->head_hex : "",
            (unsigned long long)(audit ? audit->appended : 0ull),
            (audit && audit->pin_checked) ? "true" : "false",
            (audit && audit->pin_ok) ? "true" : "false");
}

static int run_agent_turn_mode(const WuBuOSConfig *os_cfg, const char *expr,
                               const WuBuOSTrainCli *trace_opt)
{
    WuBuOSAgentCfg acfg;
    wubu_os_agent_default_config(&acfg);
    acfg.os = *os_cfg;
    acfg.seed = os_cfg->seed;

    const char *explicit_workspace = NULL;
    if (trace_opt && trace_opt->agent_workspace) {
        if (trace_opt->agent_workspace[0] == '\0') {
            fprintf(stderr, "wubuos: empty --agent-workspace path\n");
            return 2;
        }
        if (validate_agent_workspace_path(trace_opt->agent_workspace) != 0) {
            fprintf(stderr, "wubuos: invalid --agent-workspace path '%s'\n",
                    trace_opt->agent_workspace);
            return 2;
        }
        explicit_workspace = trace_opt->agent_workspace;
    }
    if (trace_opt && trace_opt->agent_has_max_turns) {
        acfg.max_turns = trace_opt->agent_max_turns;
    }

    char temp_workspace[WUBU_OS_AGENT_PATH_MAX];
    memset(temp_workspace, 0, sizeof(temp_workspace));
    if (explicit_workspace) {
        snprintf(acfg.workspace_root, sizeof(acfg.workspace_root), "%s",
                 explicit_workspace);
    } else {
        snprintf(temp_workspace, sizeof(temp_workspace),
                 "/tmp/wubuos_agent_turn_XXXXXX");
        if (!mkdtemp(temp_workspace)) {
            fprintf(stderr, "wubuos: cannot create temporary agent workspace\n");
            return 1;
        }
        snprintf(acfg.workspace_root, sizeof(acfg.workspace_root), "%s",
                 temp_workspace);
    }

    bool audit_enabled = false;
    bool has_pin = false;
    WuBuOSAuditConfig audit_cfg;
    memset(&audit_cfg, 0, sizeof(audit_cfg));
    uint8_t pin_head[WUBU_OS_AUDIT_SHA256_BYTES];
    memset(pin_head, 0, sizeof(pin_head));
    bool audit_requested = trace_opt && trace_opt->agent_audit_log &&
                           trace_opt->agent_audit_log[0] != '\0';
    if (audit_requested) {
        if (build_agent_audit_config(trace_opt, acfg.workspace_root, &acfg,
                                     &audit_cfg, pin_head, &has_pin) != 0) {
            if (temp_workspace[0] != '\0')
                remove_agent_workspace_tree(temp_workspace);
            return 2;
        }
        audit_enabled = true;
    } else if (trace_opt && agent_audit_has_any_option(trace_opt)) {
        fprintf(stderr,
                "wubuos: --agent-audit-* options require --agent-audit-log\n");
        if (temp_workspace[0] != '\0')
            remove_agent_workspace_tree(temp_workspace);
        return 2;
    }

    AgentAuditReport arep;
    memset(&arep, 0, sizeof(arep));
    arep.enabled = audit_enabled;

    if (wubu_os_agent_validate_config(&acfg) != WUBU_OS_OK) {
        fprintf(stderr, "wubuos: invalid --agent-turn config\n");
        if (temp_workspace[0] != '\0')
            remove_agent_workspace_tree(temp_workspace);
        return 2;
    }

    WuBuOSAgent agent;
    int irc = wubu_os_agent_init(&agent, &acfg);
    if (irc != WUBU_OS_OK) {
        fprintf(stderr, "wubuos: agent init failed rc=%d\n", irc);
        if (audit_enabled) {
            WuBuOSAgentStats ist;
            memset(&ist, 0, sizeof(ist));
            WuBuOSAgentRecoveryReport irec;
            memset(&irec, 0, sizeof(irec));
            WuBuOSAgentTurnResult empty_tr;
            memset(&empty_tr, 0, sizeof(empty_tr));
            WuBuOSAgentTraceStats empty_ts;
            memset(&empty_ts, 0, sizeof(empty_ts));
            uint8_t idigest[WUBU_OS_AGENT_SHA256_BYTES];
            memset(idigest, 0, sizeof(idigest));
            arep.verified = false;
            arep.pin_checked = has_pin;
            arep.pin_ok = false;
            emit_agent_turn_json(expr, trace_opt, acfg.workspace_root,
                                 &empty_tr, &ist, &irec, 0u, false, false,
                                 &empty_ts, "", idigest, &arep);
        }
        if (temp_workspace[0] != '\0')
            remove_agent_workspace_tree(temp_workspace);
        return 1;
    }

    WuBuOSAgentRecoveryReport rec;
    memset(&rec, 0, sizeof(rec));
    int recovery_rc = WUBU_OS_OK;
    if (explicit_workspace) {
        recovery_rc = wubu_os_agent_recover(&agent, &rec);
        if (recovery_rc != WUBU_OS_OK || rec.corruption_detected) {
            WuBuOSAgentStats cst;
            memset(&cst, 0, sizeof(cst));
            wubu_os_agent_stats(&agent, &cst);
            uint8_t cdigest[WUBU_OS_AGENT_SHA256_BYTES];
            memset(cdigest, 0, sizeof(cdigest));
            (void)wubu_os_agent_state_digest(&agent, cdigest);
            WuBuOSAgentTurnResult empty_tr;
            memset(&empty_tr, 0, sizeof(empty_tr));
            WuBuOSAgentTraceStats empty_ts;
            memset(&empty_ts, 0, sizeof(empty_ts));
            AgentAuditReport rrep;
            memset(&rrep, 0, sizeof(rrep));
            if (audit_enabled) {
                rrep.enabled = true;
                rrep.verified = rec.audit_verified;
                rrep.records = rec.audit_records;
                audit_report_set_head(&rrep, rec.audit_head);
                rrep.appended = 0;
                rrep.pin_checked = has_pin;
                rrep.pin_ok = false;
            }
            emit_agent_turn_json(expr, trace_opt, acfg.workspace_root,
                                 &empty_tr, &cst, &rec,
                                 rec.committed_replayed + cst.journal_records,
                                 false, false, &empty_ts, "", cdigest, &rrep);
            fprintf(stderr,
                    "wubuos: agent journal recovery failed rc=%d corruption=%d\n",
                    recovery_rc, rec.corruption_detected ? 1 : 0);
            wubu_os_agent_destroy(&agent);
            return 1;
        }
    }

    bool pin_checked = false;
    bool pin_ok = false;
    bool pre_audit_verified = true;
    if (audit_enabled) {
        uint64_t pre_records = 0u;
        uint8_t pre_head[WUBU_OS_AUDIT_SHA256_BYTES];
        memset(pre_head, 0, sizeof(pre_head));
        if (explicit_workspace) {
            pre_records = rec.audit_records;
            memcpy(pre_head, rec.audit_head, sizeof(pre_head));
            pre_audit_verified = rec.audit_verified;
        } else {
            WuBuOSAuditInfo pre_info;
            memset(&pre_info, 0, sizeof(pre_info));
            int av = wubu_os_audit_verify_file(&audit_cfg,
                                               audit_cfg.log_path, &pre_info);
            pre_audit_verified = (av == WUBU_OS_AUDIT_OK);
            pre_records = pre_info.record_count;
            memcpy(pre_head, pre_info.head_hash, sizeof(pre_head));
        }
        if (has_pin) {
            pin_checked = true;
            pin_ok = pre_audit_verified &&
                     pre_records == trace_opt->agent_audit_pin_records &&
                     memcmp(pre_head, pin_head, sizeof(pre_head)) == 0;
        } else {
            pin_ok = true;
        }
        if (!pre_audit_verified || (has_pin && !pin_ok)) {
            WuBuOSAgentStats pst;
            memset(&pst, 0, sizeof(pst));
            wubu_os_agent_stats(&agent, &pst);
            uint8_t pdigest[WUBU_OS_AGENT_SHA256_BYTES];
            memset(pdigest, 0, sizeof(pdigest));
            (void)wubu_os_agent_state_digest(&agent, pdigest);
            WuBuOSAgentTurnResult empty_tr;
            memset(&empty_tr, 0, sizeof(empty_tr));
            WuBuOSAgentTraceStats empty_ts;
            memset(&empty_ts, 0, sizeof(empty_ts));
            AgentAuditReport prep;
            memset(&prep, 0, sizeof(prep));
            prep.enabled = true;
            prep.verified = false;
            prep.records = pre_records;
            audit_report_set_head(&prep, pre_head);
            prep.appended = 0;
            prep.pin_checked = pin_checked;
            prep.pin_ok = pin_checked && pin_ok;
            emit_agent_turn_json(expr, trace_opt, acfg.workspace_root,
                                 &empty_tr, &pst, &rec,
                                 rec.committed_replayed + pst.journal_records,
                                 false, false, &empty_ts, "", pdigest, &prep);
            if (has_pin && !pin_ok) {
                fprintf(stderr,
                        "wubuos: external audit pin mismatch; turn not executed\n");
            } else {
                fprintf(stderr,
                        "wubuos: pre-turn audit chain verification failed\n");
            }
            wubu_os_agent_destroy(&agent);
            return 1;
        }
    }

    WuBuOSAgentTurnResult tr;
    memset(&tr, 0, sizeof(tr));
    int arc = WUBU_OS_OK;
    int trc = WUBU_OS_OK;
    if (agent.turn >= acfg.max_turns) {
        trc = WUBU_OS_EBOUND;
    } else {
        arc = wubu_os_agent_continuation_append(&agent, expr, strlen(expr));
        trc = wubu_os_agent_turn(&agent, expr, &tr);
    }

    bool trace_ok = true;
    WuBuOSAgentTraceStats tstats;
    memset(&tstats, 0, sizeof(tstats));
    char trace_head_hex[WUBU_OS_RESUME_HASH_HEX];
    trace_head_hex[0] = '\0';
    if (trace_opt && trace_opt->agent_trace_out &&
        trace_opt->agent_trace_out[0] != '\0') {
        WuBuOSAgentTraceConfig tcfg;
        wubu_os_agent_trace_default_config(&tcfg);
        tcfg.owner = (trace_opt->agent_trace_owner &&
                      trace_opt->agent_trace_owner[0] != '\0')
                         ? trace_opt->agent_trace_owner
                         : "wubuos-cli";
        tcfg.task_id = (trace_opt->agent_trace_task &&
                        trace_opt->agent_trace_task[0] != '\0')
                           ? trace_opt->agent_trace_task
                           : "agent-turn";
        int erc2 = wubu_os_agent_export_wizard_trace(
            &agent, &tcfg, trace_opt->agent_trace_out, &tstats);
        if (erc2 != WUBU_OS_OK) {
            fprintf(stderr, "wubuos: agent trace export failed (%d)\n", erc2);
            trace_ok = false;
        } else {
            wubu_os_resume_hex(tstats.chain_head, WUBU_OS_RESUME_SHA256_BYTES,
                               trace_head_hex, sizeof(trace_head_hex));
        }
    }

    WuBuOSAgentStats st;
    memset(&st, 0, sizeof(st));
    wubu_os_agent_stats(&agent, &st);
    uint8_t digest[WUBU_OS_AGENT_SHA256_BYTES];
    memset(digest, 0, sizeof(digest));
    (void)wubu_os_agent_state_digest(&agent, digest);
    uint64_t journal_records = rec.committed_replayed + st.journal_records;
    bool recovered = (explicit_workspace != NULL) ? st.recovered : false;

    bool audit_verified = false;
    bool audit_ok = true;
    if (audit_enabled) {
        WuBuOSAuditInfo post_info;
        memset(&post_info, 0, sizeof(post_info));
        int av = wubu_os_audit_verify_file(&audit_cfg, audit_cfg.log_path,
                                           &post_info);
        audit_verified = (av == WUBU_OS_AUDIT_OK);
        arep.enabled = true;
        arep.verified = audit_verified;
        arep.records = audit_verified ? post_info.record_count : 0u;
        audit_report_set_head(&arep,
                              audit_verified ? post_info.head_hash : NULL);
        arep.appended = st.audit_appended;
        arep.pin_checked = pin_checked;
        arep.pin_ok = pin_checked && pin_ok;
        audit_ok = audit_verified && pin_ok;
        if (arc == WUBU_OS_OK && trc != WUBU_OS_EBOUND &&
            st.audit_appended == 0u) {
            audit_ok = false;
        }
        if (!audit_verified) {
            fprintf(stderr, "wubuos: post-turn audit chain verification failed\n");
        }
    }

    emit_agent_turn_json(expr, trace_opt, acfg.workspace_root, &tr, &st, &rec,
                         journal_records, recovered, trace_ok, &tstats,
                         trace_head_hex, digest, &arep);
    bool ok = arc == WUBU_OS_OK && trc == WUBU_OS_OK && tr.tool_valid &&
              tr.schema_valid && st.max_bn2 <= acfg.interior_bound && trace_ok &&
              recovery_rc == WUBU_OS_OK && !rec.corruption_detected &&
              audit_ok;
    wubu_os_agent_destroy(&agent);
    if (temp_workspace[0] != '\0')
        remove_agent_workspace_tree(temp_workspace);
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

static int run_shell_mode(int shell_mode, const WuBuOSShellConfig *scfg,
                          const char *cmd,
                          const WuBuOSShellConfinementCli *conf)
{
    int vrc = wubu_os_shell_validate_config(scfg);
    if (vrc != WUBU_OS_SHELL_OK) {
        fprintf(stderr, "wubuos: invalid shell config rc=%d\n", vrc);
        return 3;
    }
    WuBuOSExecAllow exec_allow;
    bool exec_ready = false;
    WuBuOSLandlockDomain *landlock = NULL;
    bool landlock_ready = false;
    WuBuOSProcGroup proc_group;
    bool proc_group_ready = false;
    WuBuOSSeccompPolicy seccomp;
    bool seccomp_ready = false;

    if (conf->exec_root) {
        if (shell_build_exec_policy(conf, &exec_allow) != 0) {
            fprintf(stderr, "wubuos: invalid exec-allow policy\n");
            return 3;
        }
        exec_ready = true;
    }
    if (conf->landlock_root_count > 0u) {
        landlock = shell_build_landlock_domain(conf);
        if (landlock == NULL) {
            shell_release_cli_confinement(&exec_allow, exec_ready,
                                          landlock, false,
                                          &proc_group, false);
            fprintf(stderr, "wubuos: invalid landlock roots\n");
            return 3;
        }
        landlock_ready = true;
    }
    if (conf->proc_group_enabled) {
        if (shell_build_proc_group(&proc_group) != 0) {
            shell_release_cli_confinement(&exec_allow, exec_ready,
                                          landlock, landlock_ready,
                                          &proc_group, false);
            fprintf(stderr, "wubuos: invalid proc-group config\n");
            return 3;
        }
        proc_group_ready = true;
    }
    if (conf->seccomp_requested) {
        if (shell_build_seccomp_policy(conf, &seccomp) != 0) {
            shell_release_cli_confinement(&exec_allow, exec_ready,
                                          landlock, landlock_ready,
                                          &proc_group, proc_group_ready);
            fprintf(stderr, "wubuos: invalid seccomp policy\n");
            return 3;
        }
        seccomp_ready = true;
    }
    WuBuOSShellSession *session = NULL;
    int rc = wubu_os_shell_session_create(&session, scfg);
    if (rc != WUBU_OS_SHELL_OK) {
        shell_release_cli_confinement(&exec_allow, exec_ready,
                                      landlock, landlock_ready,
                                      &proc_group, proc_group_ready);
        fprintf(stderr, "wubuos: shell session open failed rc=%d\n", rc);
        return 3;
    }
    if (exec_ready) {
        rc = wubu_os_shell_session_attach_exec_allow(session, &exec_allow);
        if (rc != WUBU_OS_SHELL_OK) {
            (void)wubu_os_shell_session_destroy(session);
            shell_release_cli_confinement(&exec_allow, exec_ready,
                                          landlock, landlock_ready,
                                          &proc_group, proc_group_ready);
            fprintf(stderr, "wubuos: exec-allow attach failed rc=%d\n", rc);
            return 3;
        }
    }
    if (seccomp_ready) {
        rc = wubu_os_shell_session_attach_seccomp(session, &seccomp);
        if (rc != WUBU_OS_SHELL_OK) {
            (void)wubu_os_shell_session_destroy(session);
            shell_release_cli_confinement(&exec_allow, exec_ready,
                                          landlock, landlock_ready,
                                          &proc_group, proc_group_ready);
            fprintf(stderr, "wubuos: seccomp attach failed rc=%d\n", rc);
            return 3;
        }
    }
    if (landlock_ready) {
        rc = wubu_os_shell_session_attach_landlock(session, landlock);
        if (rc != WUBU_OS_SHELL_OK) {
            (void)wubu_os_shell_session_destroy(session);
            shell_release_cli_confinement(&exec_allow, exec_ready,
                                          landlock, landlock_ready,
                                          &proc_group, proc_group_ready);
            fprintf(stderr, "wubuos: landlock attach failed rc=%d\n", rc);
            return 3;
        }
    }
    if (proc_group_ready) {
        rc = wubu_os_shell_session_attach_proc_group(
            session, &proc_group, conf->proc_group_task_id);
        if (rc != WUBU_OS_SHELL_OK) {
            (void)wubu_os_shell_session_destroy(session);
            shell_release_cli_confinement(&exec_allow, exec_ready,
                                          landlock, landlock_ready,
                                          &proc_group, proc_group_ready);
            fprintf(stderr, "wubuos: proc-group attach failed rc=%d\n", rc);
            return 3;
        }
    }

    if (shell_mode == SHELL_MODE_REPLAY) {
        WuBuOSShellReplayReport rep;
        rc = wubu_os_shell_session_replay(session, &rep);
        printf("{\n");
        printf("  \"ok\": %s,\n", (rc == WUBU_OS_SHELL_OK && rep.ok) ? "true" : "false");
        printf("  \"mode\": \"replay\",\n");
        printf("  \"session_id\": \"%s\",\n", scfg->session_id);
        printf("  \"records\": %llu,\n", (unsigned long long)rep.records);
        printf("  \"last_seq\": %llu,\n", (unsigned long long)rep.last_seq);
        printf("  \"mismatches\": %llu,\n", (unsigned long long)rep.mismatches);
        printf("  \"torn_tail_bytes\": %llu,\n", (unsigned long long)rep.torn_tail_bytes);
        printf("  \"corruption_detected\": %s,\n",
               rep.corruption_detected ? "true" : "false");
        printf("  \"cwd\": \"");
        wubu_json_escape_fp(stdout, rep.cwd_rel);
        printf("\",\n");
        printf("  \"state_hash\": \"%016llx\"\n",
               (unsigned long long)rep.state_hash);
        printf("}\n");
        (void)wubu_os_shell_session_destroy(session);
        shell_release_cli_confinement(&exec_allow, exec_ready,
                                      landlock, landlock_ready,
                                      &proc_group, proc_group_ready);
        return (rc == WUBU_OS_SHELL_OK && rep.ok) ? 0 : 1;
    }

    WuBuOSShellResult res;
    memset(&res, 0, sizeof(res));
    rc = wubu_os_shell_session_run(session, cmd, &res);
    WuBuOSShellStats st;
    wubu_os_shell_stats(session, &st);

    printf("{\n");
    printf("  \"ok\": %s,\n", (rc == WUBU_OS_SHELL_OK && res.exit_code == 0) ? "true" : "false");
    printf("  \"mode\": \"exec\",\n");
    printf("  \"session_id\": \"%s\",\n", scfg->session_id);
    printf("  \"seq\": %llu,\n", (unsigned long long)res.seq);
    printf("  \"policy\": \"%s\",\n", wubu_os_shell_policy_name(res.policy));
    printf("  \"denied\": %s,\n", res.denied ? "true" : "false");
    printf("  \"escape_attempt\": %s,\n", res.escape_attempt ? "true" : "false");
    printf("  \"exit_code\": %d,\n", res.exit_code);
    printf("  \"term_signal\": %d,\n", res.term_signal);
    printf("  \"timed_out\": %s,\n", res.timed_out ? "true" : "false");
    printf("  \"cancelled\": %s,\n", res.cancelled ? "true" : "false");
    printf("  \"duration_us\": %llu,\n", (unsigned long long)res.duration_us);
    printf("  \"cpu_us\": %llu,\n", (unsigned long long)res.cpu_us);
    printf("  \"max_rss_kb\": %llu,\n", (unsigned long long)res.max_rss_kb);
    printf("  \"output_bytes\": %u,\n", res.output_bytes);
    printf("  \"output_truncated\": %s,\n", res.output_truncated ? "true" : "false");
    printf("  \"orphan_reaped\": %llu,\n", (unsigned long long)res.orphan_reaped);
    printf("  \"orphan_process_count\": %llu,\n",
           (unsigned long long)st.orphan_process_count);
    printf("  \"sandbox_escapes_blocked\": %llu,\n",
           (unsigned long long)st.sandbox_escapes);
    printf("  \"journal_records\": %llu,\n", (unsigned long long)st.journal_records);
    printf("  \"telemetry_events\": %llu,\n", (unsigned long long)st.telemetry_events);
    printf("  \"landlock_roots\": %u,\n", conf->landlock_root_count);
    printf("  \"proc_group\": %s,\n",
           conf->proc_group_enabled ? "true" : "false");
    printf("  \"artifact_path\": \"");
    wubu_json_escape_fp(stdout, res.artifact_path);
    printf("\",\n");
    printf("  \"output_preview\": \"");
    wubu_json_escape_fp(stdout, res.output);
    printf("\"\n}\n");

    (void)wubu_os_shell_session_destroy(session);
    shell_release_cli_confinement(&exec_allow, exec_ready,
                                  landlock, landlock_ready,
                                  &proc_group, proc_group_ready);
    if (rc == WUBU_OS_SHELL_OK && res.exit_code == 0) return 0;
    return 1;
}

int main(int argc, char **argv)
{
    WuBuOSConfig cfg;
    wubu_os_default_config(&cfg);
    WuBuNemoGymConfig gcfg;
    wubu_nemo_gym_default_config(&gcfg);
    WuBuOSShellConfig scfg;
    wubu_os_shell_default_config(&scfg);
    WuBuOSShellConfinementCli shell_cli;
    memset(&shell_cli, 0, sizeof(shell_cli));
    int gym_mode = GYM_MODE_NONE;
    int shell_mode = SHELL_MODE_NONE;
    bool run_smoke = false;
    bool json_out = false;
    const char *tool_eval = NULL;
    const char *agent_turn = NULL;
    bool run_tool_rl = false;
    bool run_voice_turn = false;
    const char *shell_cmd = NULL;
    uint64_t syscalls = 0u;
    Phase8Cli p8;
    memset(&p8, 0, sizeof(p8));
    p8.speech_frames = 64u;
    p8.speech_snr_min = -1.0;
    p8.speech_max_rtf = -1.0;
    p8.speech_max_bn2 = -1.0;
    p8.curate_quality_min = -1.0;
    p8.teacher_pool_script = "scripts/wubu_teacher_pool.py";

    WuBuOSFsCli fs_cli;
    memset(&fs_cli, 0, sizeof(fs_cli));
    WuBuOSTrainCli train_cli;
    memset(&train_cli, 0, sizeof(train_cli));
    train_cli.step_perm_steps = 2u;

    if (parse_cli(argc, argv, &cfg, &gcfg, &gym_mode, &run_smoke, &tool_eval,
                  &agent_turn, &run_tool_rl, &run_voice_turn,
                  &syscalls, &json_out, &p8,
                  &scfg, &shell_mode, &shell_cmd, &shell_cli,
                  &fs_cli, &train_cli) != 0) {
        print_usage(stderr);
        return 2;
    }
    if (shell_cli.exec_interpreter) {
        snprintf(scfg.exec_interpreter, sizeof(scfg.exec_interpreter), "%s",
                 shell_cli.exec_interpreter);
    }

    if (shell_mode != SHELL_MODE_NONE) {
        return run_shell_mode(shell_mode, &scfg,
                              shell_cmd ? shell_cmd : "", &shell_cli);
    }
    if (fs_cli.enabled) {
        return run_fs_journal_mode(&fs_cli);
    }
    if (train_cli.step_perm) {
        return run_step_perm_mode(train_cli.step_perm_steps,
                                  train_cli.step_perm_journal);
    }
    if (train_cli.resume_demo) {
        return run_resume_mode(train_cli.resume_path);
    }
    if (train_cli.wiring_mode == WUBU_OS_TRAIN_MODE_TRUSTED_CLOCK) {
        return wubu_os_train_wiring_run_trusted_clock(
            train_cli.trusted_clock_max_skew_ns);
    }
    if (train_cli.wiring_mode != WUBU_OS_TRAIN_MODE_NONE) {
        return wubu_os_train_wiring_run(train_cli.wiring_mode,
                                        train_cli.restricted_root,
                                        train_cli.restricted_path);
    }
    if (train_cli.wizard_trace_ingest) {
        return run_wizard_trace_ingest_mode(&train_cli);
    }

    if (gym_mode != GYM_MODE_NONE) {
        return run_gym_mode(gym_mode, &gcfg);
    }

    if (agent_turn)
        return run_agent_turn_mode(&cfg, agent_turn, &train_cli);
    if (run_tool_rl)
        return run_tool_rl_mode(&cfg);
    if (run_voice_turn)
        return run_voice_turn_mode(&cfg);

    if (p8.nemo_guard) {
        WuBuGuardPolicy gpolicy;
        wubu_guard_policy_default(&gpolicy);
        if (p8.guard_curvature > 0.0) gpolicy.ball_curvature = p8.guard_curvature;
        if (p8.guard_max_bn2 > 0.0) gpolicy.max_bn2_ceiling = p8.guard_max_bn2;
        if (p8.guard_max_radius > 0.0) {
            (void)wubu_guard_policy_add_radial(&gpolicy, p8.guard_max_radius,
                                               WUBU_GUARD_BLOCK);
        }
        if (p8.guard_block_pattern && p8.guard_block_pattern[0]) {
            (void)wubu_guard_policy_add_lexical(&gpolicy, p8.guard_block_pattern,
                                                "", WUBU_GUARD_BLOCK);
        }
        if (p8.guard_rewrite_from && p8.guard_rewrite_from[0]) {
            (void)wubu_guard_policy_add_lexical(&gpolicy, p8.guard_rewrite_from,
                                                p8.guard_rewrite_to ? p8.guard_rewrite_to : "",
                                                WUBU_GUARD_REWRITE);
        }
        return wubu_cli_run_nemo_guard(&gpolicy,
                                       p8.guard_text ? p8.guard_text : "",
                                       stdout);
    }

    if (p8.nemo_speech) {
        WuBuSpeechCfg scfg;
        wubu_speech_default_cfg(&scfg);
        if (p8.speech_seed_set) scfg.seed = p8.speech_seed;
        if (p8.speech_snr_min >= 0.0) scfg.min_snr_db = p8.speech_snr_min;
        if (p8.speech_max_rtf >= 0.0) scfg.max_rtf = p8.speech_max_rtf;
        if (p8.speech_max_bn2 > 0.0) scfg.max_bn2 = p8.speech_max_bn2;
        if (p8.speech_vad_attack > 0u) scfg.vad_attack_frames = p8.speech_vad_attack;
        if (p8.speech_vad_hangover > 0u) scfg.vad_hangover_frames = p8.speech_vad_hangover;
        if (p8.speech_barge_confirm > 0u) scfg.barge_in_confirm_frames = p8.speech_barge_confirm;
        if (p8.speech_barge_timeout > 0u) scfg.barge_in_timeout_frames = p8.speech_barge_timeout;
        if (p8.speech_sample_rate > 0u) scfg.sample_rate = p8.speech_sample_rate;
        if (p8.speech_frame_len > 0u) scfg.frame_len = p8.speech_frame_len;
        if (p8.speech_hop_len > 0u) scfg.hop_len = p8.speech_hop_len;
        return wubu_cli_run_nemo_speech(&scfg, p8.speech_frames, stdout);
    }

    if (p8.nemo_curate) {
        if (!p8.curator_in && !p8.curator_out) {
            fprintf(stderr, "ERROR: --nemo-curator requires --curator-in or --curator-out\n");
            return 2;
        }
        WuBuNemoConfig curcfg;
        wubu_nemo_config_init(&curcfg);
        if (p8.curate_curvature > 0.0) curcfg.curvature = p8.curate_curvature;
        if (p8.curate_threshold > 0.0) curcfg.dedup_threshold = p8.curate_threshold;
        if (p8.curate_quality_min >= 0.0) curcfg.quality_min = p8.curate_quality_min;
        if (p8.curate_dim > 0u) curcfg.dim = p8.curate_dim;
        if (p8.curate_max_bn2 > 0.0) curcfg.max_bn2 = p8.curate_max_bn2;
        curcfg.seed = cfg.seed;
        FILE *cin = stdin;
        FILE *cout = stdout;
        if (p8.curator_in && strcmp(p8.curator_in, "-") != 0) {
            cin = fopen(p8.curator_in, "r");
            if (!cin) {
                fprintf(stderr, "ERROR: cannot open --curator-in %s\n", p8.curator_in);
                return 1;
            }
        }
        if (p8.curator_out && strcmp(p8.curator_out, "-") != 0) {
            cout = fopen(p8.curator_out, "w");
            if (!cout) {
                fprintf(stderr, "ERROR: cannot open --curator-out %s\n", p8.curator_out);
                if (cin != stdin) fclose(cin);
                return 1;
            }
        }
        int crc = wubu_cli_run_nemo_curator(&curcfg, cin, cout, stderr);
        if (cin != stdin) fclose(cin);
        if (cout != stdout) fclose(cout);
        return crc;
    }

    if (p8.teacher_pool_workflow) {
        return wubu_cli_run_teacher_pool(p8.teacher_pool_script,
                                         p8.teacher_pool_workflow,
                                         p8.teacher_pool_json,
                                         p8.teacher_pool_secrets_file,
                                         p8.teacher_pool_no_secrets_file,
                                         stdout);
    }

    if (tool_eval) {
        WuBuOSToolResult tr;
        int rc = wubu_os_tool_eval(&cfg, tool_eval, strlen(tool_eval), &tr);
        if (json_out) {
            printf("{\"valid\":%s,\"value\":%lld,\"error\":\"",
                   (rc == WUBU_OS_OK && tr.valid) ? "true" : "false",
                   (long long)tr.value);
            wubu_json_escape_fp(stdout, tr.error);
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