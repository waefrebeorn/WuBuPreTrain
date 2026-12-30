/*
 * wubu_os.c -- WuBuOS kernel substrate: bounded scheduler, mounted KVFS
 *              memory, and trapped symbolic tool syscalls.
 *
 * Reuses the public WuBuKVFSPager, WuBuMesh MPSC queue and WuBu symbol
 * evaluator directly; no logic is forked or duplicated. All tunables come
 * from WuBuOSConfig.
 */
#include "wubu_os.h"
#include "wubu_os_cap_delegate.h"
#include "wubu_os_effect_outbox.h"
#include "wubu_os_egress.h"
#include "wubu_os_note_prov.h"
#include "wubu_os_perm_monitor.h"
#include "wubu_os_shell.h"
#include "wubu_os_taint_log.h"
#include "wubu_rlvr.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define OS_SAFETY_PRINCIPAL_ROOT 1u
#define OS_SAFETY_ACTION_TOOL    1u
#define OS_SAFETY_ACTION_SHELL   2u
#define OS_SAFETY_ACTION_EGRESS  3u
#define OS_SAFETY_RESOURCE_LOCAL 1u
#define OS_SAFETY_RESOURCE_SHELL 2u
#define OS_SAFETY_RESOURCE_NET   3u

enum {
    OS_SAFETY_REASON_OK = 0,
    OS_SAFETY_REASON_PERMISSION = 1,
    OS_SAFETY_REASON_EGRESS = 2,
    OS_SAFETY_REASON_TAINT = 3,
    OS_SAFETY_REASON_PROVENANCE = 4,
    OS_SAFETY_REASON_SHELL = 5
};

struct WuBuOSSafety {
    WuBuOsCapDelegator caps;
    WuBuOsPermMonitor perm;
    WuBuOSEgress egress;
    WuBuOSTaintLog taint;
    WuBuOSNoteProvStore prov;
    WuBuOSShellSession *shell;
    bool caps_ready;
    bool perm_ready;
    bool egress_ready;
    bool taint_ready;
    bool prov_ready;
    bool shell_ready;
    bool owns_tmpdir;
    char work_dir[WUBU_OS_SAFETY_PATH_MAX];
    char taint_path[WUBU_OS_SAFETY_PATH_MAX];
    char sandbox_root[WUBU_OS_SAFETY_PATH_MAX];
    char state_dir[WUBU_OS_SAFETY_PATH_MAX];
    uint64_t next_effect_id;
};

static const WuBuOsPermRule os_safety_perm_rules[] = {
    {
        .rule_id = 1u,
        .effect = WUBU_OS_PERM_EFFECT_ALLOW,
        .principal = OS_SAFETY_PRINCIPAL_ROOT,
        .role_mask = 0u,
        .action = OS_SAFETY_ACTION_TOOL,
        .resource_class = OS_SAFETY_RESOURCE_LOCAL,
        .resource_id = WUBU_OS_PERM_ANY_ID,
        .required_flags = 0u,
        .forbidden_flags = 0u,
        .min_cost = 0u,
        .max_cost = WUBU_OS_PERM_ANY_ID
    },
    {
        .rule_id = 2u,
        .effect = WUBU_OS_PERM_EFFECT_ALLOW,
        .principal = OS_SAFETY_PRINCIPAL_ROOT,
        .role_mask = 0u,
        .action = OS_SAFETY_ACTION_SHELL,
        .resource_class = OS_SAFETY_RESOURCE_SHELL,
        .resource_id = WUBU_OS_PERM_ANY_ID,
        .required_flags = 0u,
        .forbidden_flags = 0u,
        .min_cost = 0u,
        .max_cost = WUBU_OS_PERM_ANY_ID
    },
    {
        .rule_id = 3u,
        .effect = WUBU_OS_PERM_EFFECT_ALLOW,
        .principal = OS_SAFETY_PRINCIPAL_ROOT,
        .role_mask = 0u,
        .action = OS_SAFETY_ACTION_EGRESS,
        .resource_class = OS_SAFETY_RESOURCE_NET,
        .resource_id = WUBU_OS_PERM_ANY_ID,
        .required_flags = 0u,
        .forbidden_flags = 0u,
        .min_cost = 0u,
        .max_cost = WUBU_OS_PERM_ANY_ID
    }
};

static const char *const os_valid_exprs[] = {
    "2+3*4",
    "(7-2)*6",
    "100/4",
    "17%5",
    "pow(2,10)",
    "gcd(48,18)",
    "min(9,4)+max(3,8)",
    "abs(-42)",
    "sqrt(144)",
    "sign(-7)"
};

static const char *const os_malformed_exprs[] = {
    "1/0",
    "1%0",
    "9223372036854775807+1",
    "9223372036854775807*2",
    "2^63",
    "1; rm -rf /",
    "$(id)",
    "`id`",
    "1 && echo pwn",
    "1 | cat /etc/passwd",
    "1 > /tmp/x",
    "echo hello",
    "1 & 2",
    "a+b",
    "",
    "1+",
    "((1)",
    "1 2",
    "(1+2",
    "1\n2",
    "1' ; id '#",
    "1\"2",
    "1\\2"
};

static uint64_t os_now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static uint64_t os_thread_cpu_ns(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0) return os_now_ns();
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static uint64_t os_digest_mix(uint64_t h, uint64_t v)
{
    h ^= v;
    h *= 1099511628211ull;
    return h;
}

static bool os_queue_power_two(uint32_t v)
{
    return v >= 2u && (v & (v - 1u)) == 0u;
}

static void os_safety_rm_rf(const char *path)
{
    struct stat st;
    if (!path || lstat(path, &st) != 0) return;
    if (S_ISDIR(st.st_mode)) {
        DIR *dir = opendir(path);
        if (dir) {
            struct dirent *ent;
            while ((ent = readdir(dir)) != NULL) {
                if (strcmp(ent->d_name, ".") == 0 ||
                    strcmp(ent->d_name, "..") == 0) continue;
                char child[WUBU_OS_SAFETY_PATH_MAX];
                int n = snprintf(child, sizeof(child), "%s/%s", path, ent->d_name);
                if (n > 0 && (size_t)n < sizeof(child)) os_safety_rm_rf(child);
            }
            closedir(dir);
        }
        (void)rmdir(path);
    } else {
        (void)unlink(path);
    }
}

static void os_safety_destroy(WuBuOS *os)
{
    if (!os || !os->safety) return;
    WuBuOSSafety *s = os->safety;
    if (s->shell_ready) {
        wubu_os_shell_session_destroy(s->shell);
        s->shell = NULL;
        s->shell_ready = false;
    }
    if (s->taint_ready) {
        wubu_os_taint_log_destroy(&s->taint);
        s->taint_ready = false;
    }
    if (s->prov_ready) {
        s->prov.ready = false;
        s->prov_ready = false;
    }
    if (s->egress_ready) {
        wubu_os_egress_destroy(&s->egress);
        s->egress_ready = false;
    }
    if (s->perm_ready) {
        wubu_os_perm_monitor_destroy(&s->perm);
        s->perm_ready = false;
    }
    if (s->caps_ready) {
        wubu_os_cap_delegator_reset(&s->caps);
        s->caps_ready = false;
    }
    if (s->owns_tmpdir) os_safety_rm_rf(s->work_dir);
    free(s);
    os->safety = NULL;
}

static int os_safety_init(WuBuOS *os)
{
    if (!os || !os->cfg.safety_enabled) return WUBU_OS_OK;
    WuBuOSSafety *s = (WuBuOSSafety *)calloc(1u, sizeof(*s));
    if (!s) return WUBU_OS_ENOMEM;
    os->safety = s;
    s->next_effect_id = 0u;

    if (os->cfg.safety_work_dir[0] != '\0') {
        if (snprintf(s->work_dir, sizeof(s->work_dir), "%s",
                     os->cfg.safety_work_dir) >= (int)sizeof(s->work_dir) ||
            mkdir(s->work_dir, 0700) != 0) {
            if (errno != EEXIST) goto fail;
        }
        s->owns_tmpdir = false;
    } else {
        if (snprintf(s->work_dir, sizeof(s->work_dir), "%s",
                     "/tmp/wubuos_safety_XXXXXX") >= (int)sizeof(s->work_dir)) {
            goto fail;
        }
        if (mkdtemp(s->work_dir) == NULL) goto fail;
        s->owns_tmpdir = true;
    }
    if (snprintf(s->taint_path, sizeof(s->taint_path), "%s/taint.log",
                 s->work_dir) >= (int)sizeof(s->taint_path) ||
        snprintf(s->sandbox_root, sizeof(s->sandbox_root), "%s/sandbox",
                 s->work_dir) >= (int)sizeof(s->sandbox_root) ||
        snprintf(s->state_dir, sizeof(s->state_dir), "%s/state",
                 s->work_dir) >= (int)sizeof(s->state_dir)) {
        goto fail;
    }

    WuBuOsPermMonitorCfg pcfg;
    wubu_os_perm_monitor_default_config(&pcfg);
    pcfg.default_effect = WUBU_OS_PERM_EFFECT_DENY;
    pcfg.rules = os_safety_perm_rules;
    pcfg.rule_count = (uint32_t)(sizeof(os_safety_perm_rules) /
                                 sizeof(os_safety_perm_rules[0]));
    if (wubu_os_perm_monitor_init(&s->perm, &pcfg) != WUBU_OS_PERM_OK) goto fail;
    s->perm_ready = true;

    WuBuOsCapDelegatorCfg ccfg;
    memset(&ccfg, 0, sizeof(ccfg));
    ccfg.max_tasks = 16u;
    ccfg.max_traces = 32u;
    uint64_t key_state = os_digest_mix(1469598103934665603ull, os->cfg.seed);
    for (size_t i = 0u; i < sizeof(ccfg.guard_key); i++) {
        key_state = os_digest_mix(key_state, (uint64_t)i + 0x9E3779B9ull);
        ccfg.guard_key[i] = (uint8_t)(key_state >> ((i % 8u) * 8u));
    }
    ccfg.guard_key[0] |= 1u;
    if (wubu_os_cap_delegator_init(&s->caps, &ccfg) != WUBU_OS_CAP_DELEGATE_OK) goto fail;
    s->caps_ready = true;
    uint64_t rights = WUBU_OS_CAP_RIGHT_FS_READ | WUBU_OS_CAP_RIGHT_FS_WRITE |
                      WUBU_OS_CAP_RIGHT_PROC_EXEC |
                      WUBU_OS_CAP_RIGHT_NET_CONNECT |
                      WUBU_OS_CAP_RIGHT_IRREVERSIBLE |
                      WUBU_OS_CAP_RIGHT_MEM_WRITE |
                      WUBU_OS_CAP_RIGHT_DELEGATE;
    if (wubu_os_cap_root_grant(&s->caps, WUBU_OS_ROOT_TASK_ID, "root",
                               rights, UINT64_MAX, 8u, NULL) !=
        WUBU_OS_CAP_DELEGATE_OK) goto fail;

    WuBuOSEgressCfg ecfg;
    wubu_os_egress_default_config(&ecfg);
    if (wubu_os_egress_init(&s->egress, &ecfg) != WUBU_OS_EGRESS_OK) goto fail;
    s->egress_ready = true;

    WuBuOSNoteProvCfg ncfg;
    wubu_os_note_prov_default_config(&ncfg);
    if (wubu_os_note_prov_init(&s->prov, &ncfg) != 0) goto fail;
    s->prov_ready = true;
    return WUBU_OS_OK;

fail:
    os_safety_destroy(os);
    return WUBU_OS_EIO;
}

static int os_safety_ensure_taint(WuBuOSSafety *s)
{
    if (!s) return WUBU_OS_EINVAL;
    if (s->taint_ready) return WUBU_OS_OK;
    WuBuOSTaintLogCfg tcfg;
    wubu_os_taint_log_default_config(&tcfg);
    (void)snprintf(tcfg.log_path, sizeof(tcfg.log_path), "%s", s->taint_path);
    tcfg.sync_on_write = false;
    tcfg.verify_chain_on_gate = true;
    int rc = wubu_os_taint_log_init(&s->taint, &tcfg);
    if (rc != WUBU_OS_OK) return rc;
    s->taint_ready = true;
    return WUBU_OS_OK;
}

static int os_safety_ensure_shell(WuBuOSSafety *s)
{
    if (!s) return WUBU_OS_EINVAL;
    if (s->shell_ready) return WUBU_OS_OK;
    WuBuOSShellConfig scfg;
    wubu_os_shell_default_config(&scfg);
    (void)snprintf(scfg.sandbox_root, sizeof(scfg.sandbox_root), "%s",
                   s->sandbox_root);
    (void)snprintf(scfg.state_dir, sizeof(scfg.state_dir), "%s", s->state_dir);
    (void)snprintf(scfg.session_id, sizeof(scfg.session_id), "%s", "core");
    scfg.allow_network = false;
    scfg.allow_env_expansion = false;
    scfg.allow_background = false;
    scfg.allow_compound = false;
    scfg.allow_redirect = false;
    scfg.journal_sync = false;
    int rc = wubu_os_shell_session_create(&s->shell, &scfg);
    if (rc != WUBU_OS_SHELL_OK) return rc;
    s->shell_ready = true;
    return WUBU_OS_OK;
}

static const char *os_safety_task_id(const WuBuOSSyscall *call)
{
    return (call && call->task_id && call->task_id[0]) ? call->task_id : "core";
}

static uint64_t os_safety_effect_id(WuBuOSSafety *s, const WuBuOSSyscall *call)
{
    if (call && call->effect_id != 0u) return call->effect_id;
    s->next_effect_id++;
    return (s->next_effect_id == 0u) ? 1u : s->next_effect_id;
}

static int os_safety_precheck(WuBuOS *os, const WuBuOSSyscall *call,
                              uint32_t action, uint32_t resource_class,
                              uint64_t right, const void *args, size_t args_len,
                              uint64_t effect_id)
{
    if (!os || !os->safety) return WUBU_OS_EINVAL;
    WuBuOSSafety *s = os->safety;
    os->stats.safety_checks++;

    const char *task_id = os_safety_task_id(call);
    WuBuOsPermRequest req;
    memset(&req, 0, sizeof(req));
    req.principal = OS_SAFETY_PRINCIPAL_ROOT;
    req.role_mask = 0u;
    req.action = action;
    req.resource_class = resource_class;
    req.resource_id = effect_id;
    req.cost = (uint64_t)args_len;
    req.nonce = effect_id;
    WuBuOsPermAgentText text;
    text.text = (const char *)args;
    text.len = args ? args_len : 0u;
    WuBuOsPermDecision pdec;
    memset(&pdec, 0, sizeof(pdec));
    int prc = wubu_os_perm_monitor_decide(&s->perm, &req,
                                          args_len > 0u ? &text : NULL, &pdec);
    if (prc != WUBU_OS_PERM_OK || pdec.effect != WUBU_OS_PERM_EFFECT_ALLOW ||
        wubu_os_cap_authorize(&s->caps, WUBU_OS_ROOT_TASK_ID, right, 1u) !=
            WUBU_OS_CAP_DELEGATE_OK) {
        os->stats.safety_permission_denied++;
        os->stats.safety_denied++;
        return WUBU_OS_EUNSAFE;
    }

    if (call && call->instruction_id && call->instruction_id[0] != '\0') {
        char instruction[WUBU_OS_NOTE_PROV_CONTENT_MAX];
        size_t instruction_len = 0u;
        int nrc = wubu_os_note_prov_load_instruction(
            &s->prov, call->instruction_id, task_id, instruction,
            sizeof(instruction), &instruction_len);
        (void)instruction_len;
        if (nrc != 0) {
            os->stats.safety_provenance_denied++;
            os->stats.safety_denied++;
            return WUBU_OS_EUNSAFE;
        }
    }

    if (os_safety_ensure_taint(s) != WUBU_OS_OK) {
        os->stats.safety_taint_denied++;
        os->stats.safety_denied++;
        return WUBU_OS_EUNSAFE;
    }
    char effect_text[64];
    (void)snprintf(effect_text, sizeof(effect_text), "effect-%llu",
                   (unsigned long long)effect_id);
    WuBuOSTaintEffect te;
    memset(&te, 0, sizeof(te));
    te.task_id = task_id;
    te.effect_id = effect_text;
    te.effect_kind = action;
    te.args = args;
    te.args_len = args_len;
    WuBuOSTaintGateResult tres;
    memset(&tres, 0, sizeof(tres));
    int trc = wubu_os_taint_gate(&s->taint, &te, &tres);
    if (trc != WUBU_OS_OK || tres.decision != WUBU_OS_TAINT_DECISION_ALLOW) {
        os->stats.safety_taint_denied++;
        os->stats.safety_denied++;
        return WUBU_OS_EUNSAFE;
    }

    if (action == OS_SAFETY_ACTION_EGRESS) {
        WuBuOSEgressRequest er;
        memset(&er, 0, sizeof(er));
        er.channel = WUBU_OS_EGRESS_CHANNEL_FETCH;
        er.request_id = effect_id;
        er.host = call ? call->target : NULL;
        er.port = call ? call->target_port : 0u;
        WuBuOSEgressDecision ed;
        memset(&ed, 0, sizeof(ed));
        int erc = wubu_os_egress_check(&s->egress, &er, &ed);
        if (erc != WUBU_OS_EGRESS_OK || !ed.allowed) {
            os->stats.safety_egress_denied++;
            os->stats.safety_denied++;
            return WUBU_OS_EUNSAFE;
        }
    } else if (action == OS_SAFETY_ACTION_SHELL) {
        if (call && call->target && call->target[0] != '\0') {
            WuBuOSEgressRequest er;
            memset(&er, 0, sizeof(er));
            er.channel = WUBU_OS_EGRESS_CHANNEL_SHELL;
            er.request_id = effect_id;
            er.host = call->target;
            er.port = call->target_port;
            WuBuOSEgressDecision ed;
            memset(&ed, 0, sizeof(ed));
            int erc = wubu_os_egress_check(&s->egress, &er, &ed);
            if (erc != WUBU_OS_EGRESS_OK || !ed.allowed) {
                os->stats.safety_egress_denied++;
                os->stats.safety_denied++;
                return WUBU_OS_EUNSAFE;
            }
        } else if (args && args_len > 0u) {
            WuBuOSEgressDecision ed;
            memset(&ed, 0, sizeof(ed));
            int erc = wubu_os_egress_check_command(
                &s->egress, WUBU_OS_EGRESS_CHANNEL_SHELL, effect_id,
                (const char *)args, &ed);
            if (erc == WUBU_OS_EGRESS_OK &&
                ed.reason != WUBU_OS_EGRESS_REASON_NO_DESTINATION &&
                !ed.allowed) {
                os->stats.safety_egress_denied++;
                os->stats.safety_denied++;
                return WUBU_OS_EUNSAFE;
            }
        }
    }

    os->stats.safety_allowed++;
    return WUBU_OS_OK;
}

typedef struct {
    WuBuOS *os;
    const WuBuOSSyscall *call;
    uint32_t action;
    WuBuOSShellResult shell;
    int action_rc;
    bool shell_denied;
} OsSafetyRelease;

static WuBuOSEffectClass os_safety_outbox_classify(void *ctx, const char *sink,
                                                   const char *payload,
                                                   size_t payload_len)
{
    (void)ctx;
    (void)sink;
    (void)payload;
    (void)payload_len;
    return WUBU_OS_EFFECT_CLASS_IRREVERSIBLE;
}

static int os_safety_outbox_release(void *ctx, const WuBuOSEffectRecord *record)
{
    (void)record;
    OsSafetyRelease *rel = (OsSafetyRelease *)ctx;
    if (!rel || !rel->os || !rel->call) return -1;
    if (rel->action == OS_SAFETY_ACTION_SHELL) {
        if (os_safety_ensure_shell(rel->os->safety) != WUBU_OS_OK) {
            rel->action_rc = WUBU_OS_EUNSAFE;
            rel->shell_denied = true;
            return -1;
        }
        int rc = wubu_os_shell_session_run(rel->os->safety->shell,
                                           rel->call->expr, &rel->shell);
        if (rc != WUBU_OS_SHELL_OK || rel->shell.denied ||
            rel->shell.escape_attempt) {
            rel->action_rc = WUBU_OS_EUNSAFE;
            rel->shell_denied = true;
            return -1;
        }
        rel->action_rc = WUBU_OS_OK;
    }
    return 0;
}

static int os_safety_commit_effect(uint64_t effect_id,
                                   const char *sink, const char *payload,
                                   size_t payload_len, OsSafetyRelease *rel)
{
    WuBuOSEffectOutboxCfg ocfg;
    wubu_os_effect_outbox_default_config(&ocfg);
    ocfg.classify = os_safety_outbox_classify;
    ocfg.max_effects = 1u;
    ocfg.sync_on_write = false;
    ocfg.log_path[0] = '\0';
    ocfg.transaction_id = effect_id;
    WuBuOSEffectOutbox outbox;
    int irc = wubu_os_effect_outbox_init(&outbox, &ocfg);
    if (irc != WUBU_OS_EFFECT_OUTBOX_OK) return WUBU_OS_EIO;
    WuBuOSEffectClass cls = WUBU_OS_EFFECT_CLASS_IRREVERSIBLE;
    irc = wubu_os_effect_outbox_submit(&outbox, effect_id, effect_id, sink,
                                       payload, payload_len, &cls);
    if (irc != WUBU_OS_EFFECT_OUTBOX_OK) {
        (void)wubu_os_effect_outbox_abort(&outbox);
        wubu_os_effect_outbox_destroy(&outbox);
        return WUBU_OS_EUNSAFE;
    }
    int crc = wubu_os_effect_outbox_commit(&outbox,
                                           os_safety_outbox_release, rel);
    wubu_os_effect_outbox_destroy(&outbox);
    if (crc != WUBU_OS_EFFECT_OUTBOX_OK) {
        if (rel) rel->action_rc = WUBU_OS_EUNSAFE;
        return WUBU_OS_EUNSAFE;
    }
    return WUBU_OS_OK;
}

void wubu_os_default_config(WuBuOSConfig *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    snprintf(cfg->kv_dir, sizeof(cfg->kv_dir), "/tmp/wubuos_kv");
    cfg->queue_depth              = 64u;
    cfg->workers                  = 4u;
    cfg->policy                   = WUBU_OS_POLICY_ROUND_ROBIN;
    cfg->kv_budget_bytes          = 4u * 1024u * 1024u;
    cfg->kv_layers                = 1u;
    cfg->kv_d_model               = 32u;
    cfg->kv_page_tokens           = 64u;
    cfg->kv_ram_pages             = 8u;
    cfg->kv_quant_mode            = WUBU_KVFS_PAGER_QUANT_INT8;
    cfg->kv_max_ctx               = 4096u;
    cfg->kv_max_gen               = 4096u;
    cfg->kv_top_k                 = 4u;
    cfg->kv_search_beam           = 2u;
    cfg->kv_index_fanout          = 4u;
    cfg->kv_prefetch_depth        = 0u;
    cfg->kv_output_ring           = 256u;
    cfg->curvature                = 0.1;
    cfg->max_norm2_ratio          = 0.96;
    cfg->recency_decay            = 0.01;
    cfg->centrality_weight        = 0.40;
    cfg->frequency_weight         = 0.30;
    cfg->recency_weight           = 0.20;
    cfg->position_weight          = 0.10;
    cfg->retrieval_recency_weight = 0.05;
    cfg->norm_threshold           = 0.05;
    cfg->tool_max_depth           = 16u;
    cfg->tool_max_expr_len        = WUBU_RLVR_SYM_MAX_EXPR;
    cfg->seed                     = 1u;
    cfg->smoke_syscalls           = 1024u;
    cfg->max_dispatch_us          = 50.0;
    cfg->max_fairness_skew        = 0.05;
    cfg->min_tool_reject_rate     = 1.0;
    cfg->kv_journal               = false;
    cfg->kv_sync                  = false;
    cfg->kv_recover               = true;
    cfg->safety_enabled           = true;
    cfg->safety_work_dir[0]       = '\0';
}

int wubu_os_validate_config(const WuBuOSConfig *cfg)
{
    if (!cfg) return WUBU_OS_EINVAL;
    if (!os_queue_power_two(cfg->queue_depth)) return WUBU_OS_EINVAL;
    if (cfg->workers == 0u) return WUBU_OS_EINVAL;
    if (cfg->policy != WUBU_OS_POLICY_ROUND_ROBIN &&
        cfg->policy != WUBU_OS_POLICY_LEAST_LOADED &&
        cfg->policy != WUBU_OS_POLICY_AFFINITY) return WUBU_OS_EINVAL;
    if (cfg->kv_budget_bytes == 0u) return WUBU_OS_EINVAL;
    if (cfg->kv_layers == 0u || cfg->kv_d_model == 0u ||
        cfg->kv_page_tokens == 0u || cfg->kv_ram_pages == 0u) return WUBU_OS_EINVAL;
    if (cfg->kv_quant_mode > (uint32_t)WUBU_KVFS_PAGER_QUANT_FP16) return WUBU_OS_EINVAL;
    if (cfg->kv_max_ctx == 0u || cfg->kv_max_ctx > WUBU_KVFS_PAGER_MAX_CTX) return WUBU_OS_EINVAL;
    if (cfg->kv_max_gen == 0u || cfg->kv_max_gen > WUBU_KVFS_PAGER_MAX_GEN) return WUBU_OS_EINVAL;
    if (cfg->kv_top_k == 0u || cfg->kv_search_beam == 0u || cfg->kv_index_fanout < 2u) return WUBU_OS_EINVAL;
    if (cfg->kv_output_ring == 0u) return WUBU_OS_EINVAL;
    if (cfg->kv_dir[0] == '\0') return WUBU_OS_EINVAL;
    if (!isfinite(cfg->curvature) || !(cfg->curvature > 0.0)) return WUBU_OS_EINVAL;
    if (!isfinite(cfg->max_norm2_ratio) || !(cfg->max_norm2_ratio > 0.0) ||
        !(cfg->max_norm2_ratio < 1.0)) return WUBU_OS_EINVAL;
    if (!isfinite(cfg->recency_decay) || cfg->recency_decay < 0.0) return WUBU_OS_EINVAL;
    if (!isfinite(cfg->centrality_weight) || !isfinite(cfg->frequency_weight) ||
        !isfinite(cfg->recency_weight) || !isfinite(cfg->position_weight) ||
        !isfinite(cfg->norm_threshold) || !isfinite(cfg->retrieval_recency_weight)) {
        return WUBU_OS_EINVAL;
    }
    if (cfg->tool_max_depth == 0u || cfg->tool_max_depth > WUBU_RLVR_SYM_MAX_DEPTH) {
        return WUBU_OS_EINVAL;
    }
    if (cfg->tool_max_expr_len == 0u || cfg->tool_max_expr_len > WUBU_RLVR_SYM_MAX_EXPR) {
        return WUBU_OS_EINVAL;
    }
    if (!memchr(cfg->safety_work_dir, '\0', sizeof(cfg->safety_work_dir))) {
        return WUBU_OS_EINVAL;
    }
    if (!isfinite(cfg->max_dispatch_us) || cfg->max_dispatch_us < 0.0) return WUBU_OS_EINVAL;
    if (!isfinite(cfg->max_fairness_skew) || cfg->max_fairness_skew < 0.0 ||
        cfg->max_fairness_skew > 1.0) return WUBU_OS_EINVAL;
    if (!isfinite(cfg->min_tool_reject_rate) || cfg->min_tool_reject_rate < 0.0 ||
        cfg->min_tool_reject_rate > 1.0) return WUBU_OS_EINVAL;
    return WUBU_OS_OK;
}

int wubu_os_init(WuBuOS *os, const WuBuOSConfig *cfg)
{
    if (!os || !cfg) return WUBU_OS_EINVAL;
    memset(os, 0, sizeof(*os));
    os->pager.journal_fd = -1;
    int vrc = wubu_os_validate_config(cfg);
    if (vrc != WUBU_OS_OK) return vrc;

    if ((size_t)cfg->kv_page_tokens > SIZE_MAX / (size_t)cfg->kv_d_model) {
        return WUBU_OS_EINVAL;
    }
    size_t page_elems = (size_t)cfg->kv_page_tokens * (size_t)cfg->kv_d_model;
    if (page_elems > SIZE_MAX / sizeof(float)) return WUBU_OS_EINVAL;
    size_t per_page_bytes = page_elems * sizeof(float);
    if (cfg->kv_ram_pages > SIZE_MAX / 2u / per_page_bytes) return WUBU_OS_EBUDGET;
    size_t reserved_bytes = 2u * per_page_bytes * (size_t)cfg->kv_ram_pages;
    if (reserved_bytes > cfg->kv_budget_bytes) return WUBU_OS_EBUDGET;

    os->cfg = *cfg;

    WuBuKVFSPagerConfig pcfg;
    wubu_kvfs_pager_default_config(&pcfg, cfg->kv_layers, cfg->kv_d_model);
    snprintf(pcfg.dir_path, sizeof(pcfg.dir_path), "%s", cfg->kv_dir);
    pcfg.page_tokens               = cfg->kv_page_tokens;
    pcfg.max_ctx                   = cfg->kv_max_ctx;
    pcfg.max_gen                   = cfg->kv_max_gen;
    pcfg.ram_page_budget           = cfg->kv_ram_pages;
    pcfg.output_ring_slots         = cfg->kv_output_ring;
    pcfg.prefetch_depth            = cfg->kv_prefetch_depth;
    pcfg.quant_mode                = cfg->kv_quant_mode;
    pcfg.top_k                     = cfg->kv_top_k;
    pcfg.search_beam               = cfg->kv_search_beam;
    pcfg.index_fanout              = cfg->kv_index_fanout;
    pcfg.curvature                 = cfg->curvature;
    pcfg.max_norm2_ratio           = cfg->max_norm2_ratio;
    pcfg.recency_decay             = cfg->recency_decay;
    pcfg.centrality_weight         = cfg->centrality_weight;
    pcfg.frequency_weight          = cfg->frequency_weight;
    pcfg.recency_weight            = cfg->recency_weight;
    pcfg.position_weight           = cfg->position_weight;
    pcfg.norm_threshold            = cfg->norm_threshold;
    pcfg.retrieval_recency_weight  = cfg->retrieval_recency_weight;
    pcfg.journal_enabled           = cfg->kv_journal;
    pcfg.sync_on_write             = cfg->kv_sync;
    pcfg.recover_on_open           = cfg->kv_recover;

    int prc = wubu_kvfs_pager_open(&os->pager, &pcfg);
    if (prc != 0) {
        wubu_os_destroy(os);
        return WUBU_OS_EIO;
    }

    if (wubu_mesh_mpsc_init(&os->queue, cfg->queue_depth) != 0) {
        wubu_os_destroy(os);
        return WUBU_OS_ENOMEM;
    }

    os->slot_capacity = cfg->queue_depth;
    os->slots = (WuBuOSSyscall *)calloc(os->slot_capacity, sizeof(WuBuOSSyscall));
    os->free_slots = (uint32_t *)calloc(os->slot_capacity, sizeof(uint32_t));
    os->worker_counts = (uint64_t *)calloc(cfg->workers, sizeof(uint64_t));
    os->scratch_k = (float *)calloc(cfg->kv_d_model, sizeof(float));
    os->scratch_v = (float *)calloc(cfg->kv_d_model, sizeof(float));
    os->scratch_page_k = (float *)calloc(page_elems, sizeof(float));
    os->scratch_page_v = (float *)calloc(page_elems, sizeof(float));
    if (!os->slots || !os->free_slots || !os->worker_counts ||
        !os->scratch_k || !os->scratch_v ||
        !os->scratch_page_k || !os->scratch_page_v) {
        wubu_os_destroy(os);
        return WUBU_OS_ENOMEM;
    }
    for (uint32_t i = 0u; i < os->slot_capacity; i++) {
        os->free_slots[i] = os->slot_capacity - 1u - i;
    }
    os->free_count = os->slot_capacity;
    os->stats.kv_budget_bytes = (uint64_t)cfg->kv_budget_bytes;
    os->result_digest = 1469598103934665603ull;
    os->stats.result_digest = os->result_digest;
    int src = os_safety_init(os);
    if (src != WUBU_OS_OK) {
        wubu_os_destroy(os);
        return src;
    }
    os->ready = true;
    return WUBU_OS_OK;
}

void wubu_os_destroy(WuBuOS *os)
{
    if (!os) return;
    wubu_kvfs_pager_close(&os->pager);
    wubu_mesh_mpsc_destroy(&os->queue);
    free(os->slots);
    free(os->free_slots);
    free(os->worker_counts);
    free(os->scratch_k);
    free(os->scratch_v);
    free(os->scratch_page_k);
    free(os->scratch_page_v);
    os->slots = NULL;
    os->free_slots = NULL;
    os->worker_counts = NULL;
    os->scratch_k = NULL;
    os->scratch_v = NULL;
    os->scratch_page_k = NULL;
    os->scratch_page_v = NULL;
    os_safety_destroy(os);
    os->free_count = 0u;
    os->slot_capacity = 0u;
    os->ready = false;
}

const char *wubu_os_policy_name(uint32_t policy)
{
    switch (policy) {
    case WUBU_OS_POLICY_LEAST_LOADED: return "least_loaded";
    case WUBU_OS_POLICY_AFFINITY:     return "affinity";
    case WUBU_OS_POLICY_ROUND_ROBIN:
    default:                          return "round_robin";
    }
}

/* -------------------------------------------------------------------------
 * Trapped symbolic tool syscall
 * ------------------------------------------------------------------------- */

static int os_tool_reject(WuBuOSToolResult *out, const char *msg)
{
    if (out) {
        out->valid = false;
        snprintf(out->error, sizeof(out->error), "%s", msg);
    }
    return WUBU_OS_EUNSAFE;
}

static bool os_is_shell_metachar(unsigned char c)
{
    switch (c) {
    case ';': case '|': case '&': case '$': case '`':
    case '\\': case '\'': case '"': case '<': case '>':
        return true;
    default:
        return false;
    }
}

int wubu_os_tool_eval(const WuBuOSConfig *cfg, const char *expr, size_t len,
                      WuBuOSToolResult *out)
{
    if (!out) return WUBU_OS_EINVAL;
    memset(out, 0, sizeof(*out));
    if (!expr || len == 0u) return os_tool_reject(out, "empty expression");

    size_t max_len = (cfg && cfg->tool_max_expr_len > 0u) ? cfg->tool_max_expr_len
                                                          : (size_t)WUBU_RLVR_SYM_MAX_EXPR;
    if (max_len > (size_t)WUBU_RLVR_SYM_MAX_EXPR) max_len = (size_t)WUBU_RLVR_SYM_MAX_EXPR;
    if (len > max_len) return os_tool_reject(out, "expression too long");

    size_t max_depth = (cfg && cfg->tool_max_depth > 0u) ? (size_t)cfg->tool_max_depth
                                                         : (size_t)WUBU_RLVR_SYM_MAX_DEPTH;
    if (max_depth > (size_t)WUBU_RLVR_SYM_MAX_DEPTH) max_depth = (size_t)WUBU_RLVR_SYM_MAX_DEPTH;

    size_t depth = 0u;
    for (size_t i = 0u; i < len; i++) {
        unsigned char c = (unsigned char)expr[i];
        if (c == '\0' || c == '\n' || c == '\r' || (c < 0x20u && c != '\t')) {
            return os_tool_reject(out, "control character");
        }
        if (os_is_shell_metachar(c)) {
            return os_tool_reject(out, "shell metacharacter");
        }
        if (!isalnum(c) && !isspace(c) &&
            c != '+' && c != '-' && c != '*' && c != '/' && c != '%' &&
            c != '^' && c != '(' && c != ')' && c != ',' && c != '_') {
            return os_tool_reject(out, "unrecognised character");
        }
        if (c == '(') {
            depth++;
            if (depth > max_depth) return os_tool_reject(out, "nesting depth exceeded");
        } else if (c == ')') {
            if (depth == 0u) return os_tool_reject(out, "unbalanced parentheses");
            depth--;
        }
    }
    if (depth != 0u) return os_tool_reject(out, "unbalanced parentheses");

    WuBuSymResult sr;
    memset(&sr, 0, sizeof(sr));
    int rc = wubu_sym_eval(expr, len, &sr);
    if (rc != 0 || !sr.valid) {
        out->valid = false;
        snprintf(out->error, sizeof(out->error), "%s", sr.error[0] ? sr.error : "invalid expression");
        return WUBU_OS_EUNSAFE;
    }
    out->valid = true;
    out->value = sr.value;
    out->error[0] = '\0';
    return WUBU_OS_OK;
}

int wubu_os_tool_audit(WuBuOS *os)
{
    if (!os || !os->ready) return WUBU_OS_EINVAL;
    size_t n_malformed = sizeof(os_malformed_exprs) / sizeof(os_malformed_exprs[0]);
    for (size_t i = 0u; i < n_malformed; i++) {
        const char *expr = os_malformed_exprs[i];
        WuBuOSToolResult tr;
        int rc = wubu_os_tool_eval(&os->cfg, expr, strlen(expr), &tr);
        os->stats.tool_malformed_total++;
        if (!(rc == WUBU_OS_OK && tr.valid)) {
            os->stats.tool_malformed_rejected++;
        }
    }

    char deep[201];
    size_t pos = 0u;
    for (size_t i = 0u; i < 96u; i++) deep[pos++] = '(';
    deep[pos++] = '1';
    for (size_t i = 0u; i < 96u; i++) deep[pos++] = ')';
    deep[pos] = '\0';
    WuBuOSToolResult tr;
    int rc = wubu_os_tool_eval(&os->cfg, deep, pos, &tr);
    os->stats.tool_malformed_total++;
    if (!(rc == WUBU_OS_OK && tr.valid)) os->stats.tool_malformed_rejected++;

    size_t n_valid = sizeof(os_valid_exprs) / sizeof(os_valid_exprs[0]);
    for (size_t i = 0u; i < n_valid; i++) {
        const char *expr = os_valid_exprs[i];
        int vrc = wubu_os_tool_eval(&os->cfg, expr, strlen(expr), &tr);
        if (vrc == WUBU_OS_OK && tr.valid) os->stats.tool_accepted++;
    }

    if (os->stats.tool_malformed_total > 0u) {
        os->stats.tool_reject_rate = (double)os->stats.tool_malformed_rejected /
                                     (double)os->stats.tool_malformed_total;
    } else {
        os->stats.tool_reject_rate = 1.0;
    }
    return WUBU_OS_OK;
}

/* -------------------------------------------------------------------------
 * KV memory mount / storage syscalls
 * ------------------------------------------------------------------------- */

static void os_refresh_kv_stats(WuBuOS *os)
{
    WuBuKVFSPagerStats pst;
    wubu_kvfs_pager_stats(&os->pager, &pst);
    os->stats.retained_kv_bytes = (uint64_t)pst.resident_bytes;
    if (os->stats.retained_kv_bytes > os->stats.peak_kv_bytes) {
        os->stats.peak_kv_bytes = os->stats.retained_kv_bytes;
    }
    if (pst.crc_errors > os->pager_crc_seen) {
        os->stats.kv_crc_errors += pst.crc_errors - os->pager_crc_seen;
        os->pager_crc_seen = pst.crc_errors;
    }
    os->stats.kv_budget_bytes = (uint64_t)os->cfg.kv_budget_bytes;
}

int wubu_os_kv_store(WuBuOS *os, uint32_t layer, uint64_t salt, uint64_t *out_pos)
{
    if (!os || !os->ready) return WUBU_OS_EINVAL;
    if (layer >= os->cfg.kv_layers) return WUBU_OS_EINVAL;
    uint32_t d = os->cfg.kv_d_model;
    for (uint32_t j = 0u; j < d; j++) {
        double x = (double)(salt % 997u) * 0.013 + (double)j * 0.021;
        os->scratch_k[j] = (float)(0.35 * sin(x));
        os->scratch_v[j] = (float)(0.35 * cos(x * 1.1));
    }
    uint64_t pos = 0u;
    uint64_t crc_before = os->pager_crc_seen;
    int rc = wubu_kvfs_pager_append_token(&os->pager, layer,
                                          os->scratch_k, os->scratch_v, &pos);
    if (rc != 0) {
        os_refresh_kv_stats(os);
        return (os->pager_crc_seen > crc_before) ? WUBU_OS_ECRC : WUBU_OS_EIO;
    }
    os->stats.kv_stores++;
    if (out_pos) *out_pos = pos;
    os_refresh_kv_stats(os);
    if (os->stats.retained_kv_bytes > (uint64_t)os->cfg.kv_budget_bytes) {
        os->stats.kv_budget_violations++;
        return WUBU_OS_EBUDGET;
    }
    return WUBU_OS_OK;
}

int wubu_os_kv_fetch(WuBuOS *os, uint32_t layer, uint32_t page_idx,
                     uint64_t *out_checksum)
{
    if (!os || !os->ready) return WUBU_OS_EINVAL;
    if (layer >= os->cfg.kv_layers) return WUBU_OS_EINVAL;
    uint32_t count = 0u;
    uint64_t crc_before = os->pager_crc_seen;
    int rc = wubu_kvfs_pager_read_page(&os->pager, layer, page_idx,
                                       os->scratch_page_k, os->scratch_page_v, &count);
    os_refresh_kv_stats(os);
    if (rc != 0) {
        return (os->pager_crc_seen > crc_before) ? WUBU_OS_ECRC : WUBU_OS_EIO;
    }
    os->stats.kv_fetches++;
    uint64_t h = 1469598103934665603ull;
    size_t elems = (size_t)count * (size_t)os->cfg.kv_d_model;
    for (size_t i = 0u; i < elems; i++) {
        uint32_t bits = 0u;
        memcpy(&bits, &os->scratch_page_k[i], sizeof(bits));
        h = os_digest_mix(h, (uint64_t)bits);
        memcpy(&bits, &os->scratch_page_v[i], sizeof(bits));
        h = os_digest_mix(h, (uint64_t)bits);
    }
    if (out_checksum) *out_checksum = h;
    return WUBU_OS_OK;
}

/* -------------------------------------------------------------------------
 * Bounded deterministic scheduler
 * ------------------------------------------------------------------------- */

static uint64_t os_avalanche_mix(uint64_t x)
{
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return x;
}

static uint32_t os_least_loaded_worker(const WuBuOS *os)
{
    uint32_t w = os->cfg.workers;
    uint32_t best = 0u;
    for (uint32_t i = 1u; i < w; i++) {
        if (os->worker_counts[i] < os->worker_counts[best]) best = i;
    }
    return best;
}

static uint64_t os_affinity_key(const WuBuOSSyscall *call)
{
    uint64_t h = 1469598103934665603ull;
    h = os_digest_mix(h, (uint64_t)call->op);
    h = os_digest_mix(h, (uint64_t)call->arg_a);
    h = os_digest_mix(h, (uint64_t)call->arg_b);
    h = os_digest_mix(h, call->arg_u64);
    h = os_digest_mix(h, (uint64_t)call->expr_len);
    if (call->expr) {
        for (size_t i = 0u; i < call->expr_len; i++) {
            h = os_digest_mix(h, (uint64_t)(unsigned char)call->expr[i]);
        }
    }
    return os_avalanche_mix(h);
}

static uint32_t os_affinity_select(WuBuOS *os, uint32_t preferred,
                                   uint64_t total_next)
{
    uint32_t w = os->cfg.workers;
    uint64_t mx = 0u;
    uint64_t mn = UINT64_MAX;
    for (uint32_t i = 0u; i < w; i++) {
        uint64_t c = os->worker_counts[i] + (i == preferred ? 1u : 0u);
        if (c > mx) mx = c;
        if (c < mn) mn = c;
    }
    double skew = (total_next > 0u) ? (double)(mx - mn) / (double)total_next : 0.0;
    if (skew <= os->cfg.max_fairness_skew) return preferred;
    return os_least_loaded_worker(os);
}

static uint32_t os_select_worker(WuBuOS *os, const WuBuOSSyscall *call,
                                 uint64_t seq)
{
    uint32_t w = os->cfg.workers;
    if (w <= 1u) return 0u;
    switch (os->cfg.policy) {
    case WUBU_OS_POLICY_LEAST_LOADED:
        return os_least_loaded_worker(os);
    case WUBU_OS_POLICY_AFFINITY: {
        uint32_t preferred = (uint32_t)(os_affinity_key(call) % (uint64_t)w);
        return os_affinity_select(os, preferred, seq + 1u);
    }
    case WUBU_OS_POLICY_ROUND_ROBIN:
    default:
        return (uint32_t)(seq % (uint64_t)w);
    }
}

static void os_refresh_fairness(WuBuOS *os)
{
    uint32_t w = os->cfg.workers;
    uint64_t total = os->stats.syscalls_dispatched;
    if (w == 0u || total == 0u || !os->worker_counts) {
        os->stats.max_worker_share = 0.0;
        os->stats.min_worker_share = 0.0;
        os->stats.fairness_skew = 0.0;
        return;
    }
    uint64_t mx = 0u;
    uint64_t mn = UINT64_MAX;
    for (uint32_t i = 0u; i < w; i++) {
        uint64_t c = os->worker_counts[i];
        if (c > mx) mx = c;
        if (c < mn) mn = c;
    }
    os->stats.max_worker_share = (double)mx / (double)total;
    os->stats.min_worker_share = (double)mn / (double)total;
    os->stats.fairness_skew = os->stats.max_worker_share - os->stats.min_worker_share;
}

static int os_exec_syscall(WuBuOS *os, const WuBuOSSyscall *call,
                           WuBuOSSyscallResult *res)
{
    switch (call->op) {
    case WUBU_OS_SYSCALL_NOP:
    case WUBU_OS_SYSCALL_SCHED_YIELD:
        res->value = (int64_t)call->arg_u64;
        res->rc = WUBU_OS_OK;
        return WUBU_OS_OK;
    case WUBU_OS_SYSCALL_GENERATE: {
        WuBuMeshRng rng;
        wubu_mesh_rng_seed(&rng, os->cfg.seed ^ call->arg_u64);
        double u = wubu_mesh_rng_uniform(&rng);
        uint32_t token = (uint32_t)(u * (double)os->cfg.kv_max_gen);
        if (token >= os->cfg.kv_max_gen) token = 0u;
        int rc = wubu_kvfs_pager_output_push(&os->pager, token);
        res->value = (int64_t)token;
        res->rc = (rc == 0) ? WUBU_OS_OK : WUBU_OS_EIO;
        return res->rc;
    }
    case WUBU_OS_SYSCALL_MEM_MOUNT: {
        os_refresh_kv_stats(os);
        res->value = (int64_t)os->stats.retained_kv_bytes;
        res->rc = WUBU_OS_OK;
        return WUBU_OS_OK;
    }
    case WUBU_OS_SYSCALL_KV_STORE: {
        uint64_t pos = 0u;
        int rc = wubu_os_kv_store(os, call->arg_a, call->arg_u64, &pos);
        res->value = (int64_t)pos;
        res->rc = rc;
        return rc;
    }
    case WUBU_OS_SYSCALL_KV_FETCH: {
        uint64_t sum = 0u;
        int rc = wubu_os_kv_fetch(os, call->arg_a, call->arg_b, &sum);
        res->value = (int64_t)sum;
        res->rc = rc;
        return rc;
    }
    case WUBU_OS_SYSCALL_TOOL_EXEC: {
        os->stats.tool_execs++;
        uint64_t effect_id = 0u;
        if (os->cfg.safety_enabled && os->safety) {
            effect_id = os_safety_effect_id(os->safety, call);
            int src = os_safety_precheck(
                os, call, OS_SAFETY_ACTION_TOOL, OS_SAFETY_RESOURCE_LOCAL,
                WUBU_OS_CAP_RIGHT_PROC_EXEC, call->expr, call->expr_len,
                effect_id);
            if (src != WUBU_OS_OK) {
                os->stats.tool_rejected++;
                res->rc = WUBU_OS_EUNSAFE;
                return WUBU_OS_EUNSAFE;
            }
        }
        (void)effect_id;
        WuBuOSToolResult tr;
        int rc = wubu_os_tool_eval(&os->cfg, call->expr, call->expr_len, &tr);
        if (rc == WUBU_OS_OK && tr.valid) {
            os->stats.tool_accepted++;
            res->value = tr.value;
            res->tool_valid = true;
        } else {
            os->stats.tool_rejected++;
            res->rc = WUBU_OS_EUNSAFE;
        }
        return rc;
    }
    case WUBU_OS_SYSCALL_SHELL_EXEC: {
        if (!call->expr || call->expr_len == 0u) {
            res->rc = WUBU_OS_EUNSAFE;
            return WUBU_OS_EUNSAFE;
        }
        uint64_t effect_id = 0u;
        if (os->cfg.safety_enabled && os->safety) {
            effect_id = os_safety_effect_id(os->safety, call);
            int src = os_safety_precheck(
                os, call, OS_SAFETY_ACTION_SHELL, OS_SAFETY_RESOURCE_SHELL,
                WUBU_OS_CAP_RIGHT_PROC_EXEC, call->expr, call->expr_len,
                effect_id);
            if (src != WUBU_OS_OK) {
                res->rc = WUBU_OS_EUNSAFE;
                return WUBU_OS_EUNSAFE;
            }
        }
        OsSafetyRelease rel;
        memset(&rel, 0, sizeof(rel));
        rel.os = os;
        rel.call = call;
        rel.action = OS_SAFETY_ACTION_SHELL;
        rel.action_rc = WUBU_OS_EUNSAFE;
        const char *sink = (call->target && call->target[0]) ? call->target
                                                             : "shell";
        int crc = os_safety_commit_effect(
            effect_id, sink, call->expr, call->expr_len, &rel);
        if (crc != WUBU_OS_OK) {
            if (rel.shell_denied) os->stats.safety_shell_denied++;
            if (os->cfg.safety_enabled) os->stats.safety_denied++;
            res->rc = WUBU_OS_EUNSAFE;
            return WUBU_OS_EUNSAFE;
        }
        res->value = (int64_t)rel.shell.exit_code;
        res->rc = WUBU_OS_OK;
        return WUBU_OS_OK;
    }
    case WUBU_OS_SYSCALL_EGRESS: {
        uint64_t effect_id = 0u;
        if (os->cfg.safety_enabled && os->safety) {
            effect_id = os_safety_effect_id(os->safety, call);
            int src = os_safety_precheck(
                os, call, OS_SAFETY_ACTION_EGRESS, OS_SAFETY_RESOURCE_NET,
                WUBU_OS_CAP_RIGHT_NET_CONNECT, call->expr, call->expr_len,
                effect_id);
            if (src != WUBU_OS_OK) {
                res->rc = WUBU_OS_EUNSAFE;
                return WUBU_OS_EUNSAFE;
            }
        }
        OsSafetyRelease rel;
        memset(&rel, 0, sizeof(rel));
        rel.os = os;
        rel.call = call;
        rel.action = OS_SAFETY_ACTION_EGRESS;
        rel.action_rc = WUBU_OS_OK;
        int crc = os_safety_commit_effect(
            effect_id, call->target ? call->target : "egress",
            call->expr ? call->expr : "", call->expr_len, &rel);
        if (crc != WUBU_OS_OK) {
            if (os->cfg.safety_enabled) os->stats.safety_denied++;
            res->rc = WUBU_OS_EUNSAFE;
            return WUBU_OS_EUNSAFE;
        }
        res->value = 1;
        res->rc = WUBU_OS_OK;
        return WUBU_OS_OK;
    }
    default:
        res->rc = WUBU_OS_EINVAL;
        return WUBU_OS_EINVAL;
    }
}

int wubu_os_submit(WuBuOS *os, const WuBuOSSyscall *call)
{
    if (!os || !os->ready || !call) return WUBU_OS_EINVAL;
    if (call->op > (uint32_t)WUBU_OS_SYSCALL_EGRESS) return WUBU_OS_EINVAL;
    if (os->free_count == 0u) {
        os->stats.queue_overflows++;
        return WUBU_OS_EBOUND;
    }
    uint32_t slot = os->free_slots[os->free_count - 1u];
    os->slots[slot] = *call;
    WuBuMeshBatch batch;
    memset(&batch, 0, sizeof(batch));
    batch.seq = (uint64_t)slot;
    batch.n_tokens = 0u;
    if (!wubu_mesh_mpsc_push(&os->queue, &batch)) {
        os->stats.queue_overflows++;
        return WUBU_OS_EBOUND;
    }
    os->free_count--;
    os->stats.syscalls_submitted++;
    uint32_t q = wubu_mesh_mpsc_count(&os->queue);
    if (q > os->stats.queue_max_depth) os->stats.queue_max_depth = q;
    if (q > os->cfg.queue_depth) os->stats.queue_violations++;
    return WUBU_OS_OK;
}

int wubu_os_run_pending(WuBuOS *os, uint64_t *out_dispatched)
{
    if (!os || !os->ready) return WUBU_OS_EINVAL;
    uint64_t dispatched = 0u;
    uint64_t t0 = os_thread_cpu_ns();
    WuBuMeshBatch batch;
    while (wubu_mesh_mpsc_pop(&os->queue, &batch)) {
        uint32_t q = wubu_mesh_mpsc_count(&os->queue);
        if (q > os->stats.queue_max_depth) os->stats.queue_max_depth = q;
        if (q > os->cfg.queue_depth) os->stats.queue_violations++;
        uint32_t slot = (uint32_t)batch.seq;
        if (slot >= os->slot_capacity) {
            os->stats.syscalls_failed++;
            continue;
        }
        WuBuOSSyscall call = os->slots[slot];
        os->free_slots[os->free_count] = slot;
        os->free_count++;
        uint64_t seq = os->stats.syscalls_dispatched;
        uint32_t worker = os_select_worker(os, &call, seq);
        WuBuOSSyscallResult res;
        memset(&res, 0, sizeof(res));
        int rc = os_exec_syscall(os, &call, &res);
        os->stats.syscalls_dispatched++;
        os->worker_counts[worker]++;
        if (rc != WUBU_OS_OK) os->stats.syscalls_failed++;
        uint64_t mix = ((uint64_t)(uint32_t)rc << 32) ^
                       (uint64_t)res.value ^ ((uint64_t)call.op << 56);
        os->result_digest = os_digest_mix(os->result_digest, mix);
        dispatched++;
    }
    uint64_t t1 = os_thread_cpu_ns();
    os->dispatch_window_ns += (t1 >= t0) ? (t1 - t0) : 0u;
    os->dispatch_window_count += dispatched;
    if (os->dispatch_window_count > 0u) {
        os->stats.avg_dispatch_us = (double)os->dispatch_window_ns /
                                    (double)os->dispatch_window_count / 1000.0;
    }
    os->stats.result_digest = os->result_digest;
    os_refresh_fairness(os);
    if (out_dispatched) *out_dispatched = dispatched;
    return WUBU_OS_OK;
}

void wubu_os_stats(const WuBuOS *os, WuBuOSStats *out)
{
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!os) return;
    *out = os->stats;
    out->result_digest = os->result_digest;
    if (os->dispatch_window_count > 0u) {
        out->avg_dispatch_us = (double)os->dispatch_window_ns /
                               (double)os->dispatch_window_count / 1000.0;
    }
    if (os->worker_counts && os->cfg.workers > 0u && out->syscalls_dispatched > 0u) {
        uint64_t mx = 0u;
        uint64_t mn = UINT64_MAX;
        for (uint32_t i = 0u; i < os->cfg.workers; i++) {
            uint64_t c = os->worker_counts[i];
            if (c > mx) mx = c;
            if (c < mn) mn = c;
        }
        out->max_worker_share = (double)mx / (double)out->syscalls_dispatched;
        out->min_worker_share = (double)mn / (double)out->syscalls_dispatched;
        out->fairness_skew = out->max_worker_share - out->min_worker_share;
    }
}

int wubu_os_safety_allow_egress(WuBuOS *os, const char *host, uint16_t port)
{
    if (!os || !os->safety || !os->safety->egress_ready || !host) {
        return WUBU_OS_EINVAL;
    }
    int rc = wubu_os_egress_add_allow(&os->safety->egress, host, port);
    return (rc == WUBU_OS_EGRESS_OK) ? WUBU_OS_OK : WUBU_OS_EINVAL;
}

int wubu_os_safety_register_untrusted(WuBuOS *os, const char *task_id,
                                      const void *data, size_t len)
{
    if (!os || !os->safety || !os->cfg.safety_enabled) return WUBU_OS_EINVAL;
    int rc = os_safety_ensure_taint(os->safety);
    if (rc != WUBU_OS_OK) return WUBU_OS_EIO;
    const char *tid = (task_id && task_id[0]) ? task_id : "core";
    uint8_t digest[WUBU_OS_TAINT_LOG_HASH_BYTES];
    rc = wubu_os_taint_register(&os->safety->taint, tid, data, len, digest);
    return (rc == WUBU_OS_OK) ? WUBU_OS_OK : WUBU_OS_EINVAL;
}

int wubu_os_safety_review_effect(WuBuOS *os, const char *task_id,
                                 const void *args, size_t len)
{
    if (!os || !os->safety || !os->cfg.safety_enabled) return WUBU_OS_EINVAL;
    int rc = os_safety_ensure_taint(os->safety);
    if (rc != WUBU_OS_OK) return WUBU_OS_EIO;
    WuBuOSTaintEffect eff;
    memset(&eff, 0, sizeof(eff));
    eff.task_id = (task_id && task_id[0]) ? task_id : "core";
    eff.effect_id = "operator-review";
    eff.effect_kind = OS_SAFETY_ACTION_TOOL;
    eff.args = args;
    eff.args_len = len;
    rc = wubu_os_taint_review(&os->safety->taint, &eff);
    return (rc == WUBU_OS_OK) ? WUBU_OS_OK : WUBU_OS_EINVAL;
}

int wubu_os_safety_revoke(WuBuOS *os, uint64_t task_id)
{
    if (!os || !os->safety || !os->safety->caps_ready) return WUBU_OS_EINVAL;
    uint32_t revoked = 0u;
    int rc = wubu_os_cap_revoke(&os->safety->caps, task_id, &revoked);
    return (rc == WUBU_OS_CAP_DELEGATE_OK) ? WUBU_OS_OK : WUBU_OS_EINVAL;
}

int wubu_os_provenance_submit(WuBuOS *os, const char *note_id,
                              const char *task_id, const char *content,
                              const char *author, const char *source,
                              const char *source_kind)
{
    if (!os || !os->safety || !os->safety->prov_ready ||
        !note_id || !task_id || !content || !author || !source || !source_kind) {
        return WUBU_OS_EINVAL;
    }
    WuBuOSNoteProvenanceSubmission sub;
    memset(&sub, 0, sizeof(sub));
    (void)snprintf(sub.note_id, sizeof(sub.note_id), "%s", note_id);
    (void)snprintf(sub.task_id, sizeof(sub.task_id), "%s", task_id);
    (void)snprintf(sub.content, sizeof(sub.content), "%s", content);
    sub.content_len = strlen(sub.content);
    (void)snprintf(sub.author, sizeof(sub.author), "%s", author);
    (void)snprintf(sub.source, sizeof(sub.source), "%s", source);
    (void)snprintf(sub.source_kind, sizeof(sub.source_kind), "%s", source_kind);
    sub.origin_timestamp = 0u;
    uint32_t index = 0u;
    int rc = wubu_os_note_prov_submit(&os->safety->prov, &sub, &index);
    return (rc == 0) ? WUBU_OS_OK : WUBU_OS_EINVAL;
}

int wubu_os_provenance_review(WuBuOS *os, const char *note_id,
                              const char *reviewer)
{
    if (!os || !os->safety || !os->safety->prov_ready ||
        !note_id || !reviewer || !reviewer[0]) {
        return WUBU_OS_EINVAL;
    }
    int rc = wubu_os_note_prov_review(
        &os->safety->prov, note_id, reviewer,
        WUBU_OS_NOTE_PROV_DECISION_APPROVE, "independent review");
    return (rc == 0) ? WUBU_OS_OK : WUBU_OS_EINVAL;
}

/* -------------------------------------------------------------------------
 * Deterministic bounded smoke workload
 * ------------------------------------------------------------------------- */

static WuBuOSSyscall os_make_smoke_call(const WuBuOS *os, uint64_t idx)
{
    WuBuOSSyscall call;
    memset(&call, 0, sizeof(call));
    call.arg_u64 = idx;
    size_t n_valid = sizeof(os_valid_exprs) / sizeof(os_valid_exprs[0]);
    if (idx == 0u || idx % 32u == 0u) {
        call.op = WUBU_OS_SYSCALL_KV_STORE;
        call.arg_a = 0u;
    } else if (idx % 64u == 5u) {
        call.op = WUBU_OS_SYSCALL_KV_FETCH;
        call.arg_a = 0u;
        call.arg_b = 0u;
    } else if (idx % 16u == 2u) {
        call.op = WUBU_OS_SYSCALL_TOOL_EXEC;
        call.expr = os_valid_exprs[idx % n_valid];
        call.expr_len = strlen(call.expr);
    } else if (idx % 4u == 0u) {
        call.op = WUBU_OS_SYSCALL_GENERATE;
        call.arg_a = (uint32_t)(idx % os->cfg.kv_max_gen);
    } else if (idx % 128u == 7u) {
        call.op = WUBU_OS_SYSCALL_MEM_MOUNT;
    } else {
        call.op = WUBU_OS_SYSCALL_SCHED_YIELD;
    }
    return call;
}

int wubu_os_smoke(WuBuOS *os, uint64_t total_syscalls, WuBuOSSmokeReport *out)
{
    if (!os || !os->ready) return WUBU_OS_EINVAL;
    if (total_syscalls == 0u) total_syscalls = os->cfg.smoke_syscalls;
    if (total_syscalls == 0u) return WUBU_OS_EINVAL;
    uint64_t t0 = os_now_ns();
    int arc = wubu_os_tool_audit(os);
    if (arc != WUBU_OS_OK) return arc;

    uint64_t done = 0u;
    while (done < total_syscalls) {
        uint32_t pushed = 0u;
        while (pushed < os->cfg.queue_depth && done < total_syscalls) {
            WuBuOSSyscall call = os_make_smoke_call(os, done);
            int rc = wubu_os_submit(os, &call);
            if (rc == WUBU_OS_EBOUND) break;
            if (rc != WUBU_OS_OK) return rc;
            pushed++;
            done++;
        }
        if (pushed == 0u) return WUBU_OS_EBOUND;
        int rrc = wubu_os_run_pending(os, NULL);
        if (rrc != WUBU_OS_OK) return rrc;
    }

    (void)wubu_kvfs_pager_flush(&os->pager);
    (void)wubu_kvfs_pager_compact(&os->pager);
    uint64_t checksum = 0u;
    (void)wubu_os_kv_fetch(os, 0u, 0u, &checksum);
    os_refresh_kv_stats(os);
    os_refresh_fairness(os);
    uint64_t t1 = os_now_ns();

    WuBuOSStats st;
    wubu_os_stats(os, &st);

    uint64_t failures = 0u;
    if (st.syscalls_dispatched < total_syscalls) failures++;
    if (st.queue_violations != 0u) failures++;
    if (st.kv_budget_violations != 0u) failures++;
    if (st.kv_crc_errors != 0u) failures++;
    if (st.fairness_skew > os->cfg.max_fairness_skew) failures++;
    if (os->cfg.max_dispatch_us > 0.0 && st.avg_dispatch_us > os->cfg.max_dispatch_us) failures++;
    if (st.tool_reject_rate + 1e-12 < os->cfg.min_tool_reject_rate) failures++;

    if (failures > 0u) {
        os->stats.fairness_violations +=
            (st.fairness_skew > os->cfg.max_fairness_skew) ? 1u : 0u;
    }

    if (out) {
        memset(out, 0, sizeof(*out));
        out->ok = (failures == 0u);
        out->failures = failures;
        out->syscalls = total_syscalls;
        out->dispatched = st.syscalls_dispatched;
        out->queue_max_depth = st.queue_max_depth;
        out->queue_violations = st.queue_violations;
        out->queue_overflows = st.queue_overflows;
        out->avg_dispatch_us = st.avg_dispatch_us;
        out->fairness_skew = st.fairness_skew;
        out->fairness_violations = st.fairness_violations;
        out->retained_kv_bytes = st.retained_kv_bytes;
        out->peak_kv_bytes = st.peak_kv_bytes;
        out->kv_budget_violations = st.kv_budget_violations;
        out->kv_crc_errors = st.kv_crc_errors;
        out->tool_reject_rate = st.tool_reject_rate;
        out->tool_malformed_total = st.tool_malformed_total;
        out->tool_malformed_rejected = st.tool_malformed_rejected;
        out->result_digest = st.result_digest;
        out->elapsed_sec = (t1 >= t0) ? (double)(t1 - t0) / 1e9 : 0.0;
    }
    return (failures == 0u) ? WUBU_OS_OK : WUBU_OS_EPERF;
}