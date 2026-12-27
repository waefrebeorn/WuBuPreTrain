/*
 * test_wubu_os_task_stop.c -- WuBuOS task-stop contract tests.
 *
 * Contracts:
 *   - binding a task captures the real process identity (pid + start ticks +
 *     boot id), not only the wrapper;
 *   - stopping a live bound task terminates the whole process tree, including
 *     descendants reparented after the wrapper exits;
 *   - a stop request that names only the wrapper while the real process is
 *     alive is rejected (0 accepted);
 *   - a pid reused after exit is never treated as the old task (0 misbinds);
 *   - stop decisions emit deterministic, wizard-training-usable JSON traces.
 *
 * Emits WUBU_OS_TASK_STOP_GATE_JSON consumed by scripts/wubu_os_task_stop_gate.py.
 */
#include "wubu_os_task_stop.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <signal.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/prctl.h>
#endif

static uint64_t g_cases = 0u;
static uint64_t g_cases_passed = 0u;
static uint64_t g_failures = 0u;

static uint64_t g_surviving_after_stop = 0u;
static uint64_t g_wrapper_only_accept = 0u;
static uint64_t g_pid_reuse_misbind = 0u;
static uint64_t g_determinism_diffs = 0u;
static uint64_t g_stop_cases = 0u;
static uint64_t g_terminated_members = 0u;
static uint64_t g_last_stop_digest = 0u;
static bool g_pid_reuse_observed = false;

#define CONTRACT(cond, fmt, ...) do { \
    g_cases++; \
    if (cond) { g_cases_passed++; } \
    else { \
        g_failures++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", \
                __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

static bool proc_alive(pid_t pid)
{
    if (pid <= 0) return false;
    char path[64];
    snprintf(path, sizeof(path), "/proc/%ld/stat", (long)pid);
    FILE *f = fopen(path, "r");
    if (!f) return false;
    char buf[1024];
    size_t got = fread(buf, 1u, sizeof(buf) - 1u, f);
    fclose(f);
    if (got == 0u) return false;
    buf[got] = '\0';
    char *rp = strrchr(buf, ')');
    if (!rp || rp[1] != ' ') return false;
    char state = rp[2];
    return state != 'Z' && state != 'X' && state != 'x';
}

static void sleep_ms(unsigned ms)
{
    struct timespec ts;
    ts.tv_sec = (time_t)(ms / 1000u);
    ts.tv_nsec = (long)(ms % 1000u) * 1000000L;
    while (nanosleep(&ts, &ts) != 0 && errno == EINTR) {}
}

static void reap_all(void)
{
    int status;
    while (waitpid(-1, &status, WNOHANG) > 0) {}
}

static bool wait_proc_gone(pid_t pid, unsigned timeout_ms)
{
    unsigned waited = 0u;
    while (proc_alive(pid) && waited < timeout_ms) {
        sleep_ms(1u);
        waited++;
    }
    return !proc_alive(pid);
}

typedef struct {
    pid_t wrapper;
    pid_t real;
    pid_t leaf;
    int   ctrl_fd;
} TreePids;

typedef struct {
    pid_t real;
    pid_t leaf;
} TreeChildIds;

static pid_t spawn_sleeper(void)
{
    pid_t pid = fork();
    if (pid == 0) {
        for (;;) pause();
    }
    return pid;
}

/*
 * Wrapper -> real -> leaf, all in a fresh session led by the wrapper.
 * With wrapper_exits_on_control, the wrapper stays alive until the test writes
 * one byte to ctrl_fd; the real/leaf processes remain in the wrapper's session.
 */
static int spawn_tree(TreePids *out, bool wrapper_exits_on_control)
{
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    out->ctrl_fd = -1;

    int idpipe[2];
    int ctrl[2] = {-1, -1};
    if (pipe(idpipe) != 0) return -1;
    if (wrapper_exits_on_control && pipe(ctrl) != 0) {
        close(idpipe[0]);
        close(idpipe[1]);
        return -1;
    }

    pid_t wrapper = fork();
    if (wrapper < 0) {
        close(idpipe[0]);
        close(idpipe[1]);
        if (wrapper_exits_on_control) {
            close(ctrl[0]);
            close(ctrl[1]);
        }
        return -1;
    }
    if (wrapper == 0) {
        close(idpipe[0]);
        if (wrapper_exits_on_control) close(ctrl[1]);
        (void)setsid();
        pid_t real = fork();
        if (real < 0) _exit(2);
        if (real == 0) {
            pid_t leaf = fork();
            if (leaf < 0) _exit(2);
            if (leaf == 0) {
                for (;;) pause();
            }
            TreeChildIds ids;
            ids.real = getpid();
            ids.leaf = leaf;
            ssize_t ignored = write(idpipe[1], &ids, sizeof(ids));
            (void)ignored;
            close(idpipe[1]);
            for (;;) pause();
        }
        if (wrapper_exits_on_control) {
            char byte = 0;
            ssize_t ignored = read(ctrl[0], &byte, 1);
            (void)ignored;
            _exit(0);
        }
        for (;;) pause();
    }

    close(idpipe[1]);
    if (wrapper_exits_on_control) {
        close(ctrl[0]);
        out->ctrl_fd = ctrl[1];
    }
    TreeChildIds ids;
    memset(&ids, 0, sizeof(ids));
    ssize_t got = read(idpipe[0], &ids, sizeof(ids));
    close(idpipe[0]);
    if (got != (ssize_t)sizeof(ids) || ids.real <= 0 || ids.leaf <= 0) {
        kill(wrapper, SIGKILL);
        (void)waitpid(wrapper, NULL, 0);
        if (out->ctrl_fd >= 0) close(out->ctrl_fd);
        out->ctrl_fd = -1;
        return -1;
    }
    out->wrapper = wrapper;
    out->real = ids.real;
    out->leaf = ids.leaf;
    return 0;
}

static void teardown_tree(TreePids *t)
{
    if (!t) return;
    if (t->ctrl_fd >= 0) {
        close(t->ctrl_fd);
        t->ctrl_fd = -1;
    }
    pid_t pids[3] = {t->leaf, t->real, t->wrapper};
    for (size_t i = 0; i < 3u; i++) {
        if (pids[i] > 0) kill(pids[i], SIGKILL);
    }
    (void)wait_proc_gone(t->wrapper, 500u);
    (void)wait_proc_gone(t->real, 500u);
    (void)wait_proc_gone(t->leaf, 500u);
    reap_all();
}

static void log_decision(FILE *f, const WuBuOsTaskStopDecision *d)
{
    if (!f || !d) return;
    char json[WUBU_OS_TASK_STOP_JSON_MAX];
    size_t len = 0u;
    if (wubu_os_task_stop_decision_json(d, json, sizeof(json), &len) == WUBU_OS_OK) {
        fprintf(f, "%s\n", json);
    }
}

static WuBuOsTaskStopConfig g_cfg;

static WuBuOsTaskStopConfig make_cfg(void)
{
    return g_cfg;
}

static void test_config_contract(void)
{
    WuBuOsTaskStopConfig cfg;
    wubu_os_task_stop_default_config(&cfg);
    CONTRACT(wubu_os_task_stop_validate_config(&cfg) == WUBU_OS_OK,
             "default config must be valid");

    WuBuOsTaskStopConfig bad = cfg;
    bad.max_tasks = 0u;
    CONTRACT(wubu_os_task_stop_validate_config(&bad) != WUBU_OS_OK,
             "zero max_tasks rejected");
    bad = cfg;
    bad.max_tree_members = 0u;
    CONTRACT(wubu_os_task_stop_validate_config(&bad) != WUBU_OS_OK,
             "zero tree width rejected");
    bad = cfg;
    bad.poll_ms = 0u;
    CONTRACT(wubu_os_task_stop_validate_config(&bad) != WUBU_OS_OK,
             "zero poll interval rejected");
    bad = cfg;
    bad.term_signal = bad.kill_signal;
    CONTRACT(wubu_os_task_stop_validate_config(&bad) != WUBU_OS_OK,
             "equal signals rejected");
}

static void test_identity_and_pid_reuse_contract(FILE *trace)
{
    WuBuOsProcessIdentity self;
    CONTRACT(wubu_os_task_stop_read_identity(getpid(), &self) == WUBU_OS_OK &&
             self.valid && self.pid == getpid(),
             "read current identity");
    CONTRACT(wubu_os_task_stop_identity_live(&self) == 1,
             "current identity live");

    WuBuOsProcessIdentity stale = self;
    stale.start_ticks ^= 1u;
    CONTRACT(!wubu_os_task_stop_identity_equal(&self, &stale),
             "different start ticks are not equal");
    int stale_live = wubu_os_task_stop_identity_live(&stale);
    if (stale_live == 1) g_pid_reuse_misbind++;
    CONTRACT(stale_live == 0, "stale start ticks are not live");

    pid_t first = spawn_sleeper();
    CONTRACT(first > 0, "spawn first sleeper");
    WuBuOsProcessIdentity first_id;
    CONTRACT(wubu_os_task_stop_read_identity(first, &first_id) == WUBU_OS_OK,
             "read first sleeper identity");
    kill(first, SIGKILL);
    (void)waitpid(first, NULL, 0);
    CONTRACT(wubu_os_task_stop_identity_live(&first_id) == 0,
             "exited process identity is not live");

    pid_t replacement = -1;
    for (int attempt = 0; attempt < 32; attempt++) {
        pid_t cand = spawn_sleeper();
        if (cand < 0) break;
        if (cand == first) {
            replacement = cand;
            g_pid_reuse_observed = true;
            break;
        }
        kill(cand, SIGKILL);
        (void)waitpid(cand, NULL, 0);
    }
    if (replacement < 0) replacement = spawn_sleeper();
    CONTRACT(replacement > 0, "replacement process spawned (pid_reuse_observed=%d)",
             (int)g_pid_reuse_observed);
    WuBuOsProcessIdentity replacement_id;
    CONTRACT(wubu_os_task_stop_read_identity(replacement, &replacement_id) == WUBU_OS_OK,
             "read replacement identity");
    bool old_live = wubu_os_task_stop_identity_live(&first_id) == 1;
    bool same = wubu_os_task_stop_identity_equal(&first_id, &replacement_id);
    if (old_live || same) g_pid_reuse_misbind++;
    CONTRACT(!old_live && !same,
             "reused pid is not treated as the old task");

    WuBuOsTaskStopRegistry reg;
    WuBuOsTaskStopConfig cfg = make_cfg();
    CONTRACT(wubu_os_task_stop_init(&reg, &cfg) == WUBU_OS_OK, "registry init");
    WuBuOsTaskStopDecision bind_dec;
    const uint64_t task_id = 0x101u;
    CONTRACT(wubu_os_task_stop_bind(&reg, task_id, replacement, &bind_dec) == WUBU_OS_OK,
             "bind replacement task");
    WuBuOsProcessIdentity stale_req;
    memset(&stale_req, 0, sizeof(stale_req));
    WuBuOsProcessIdentity real_ident;
    CONTRACT(wubu_os_task_stop_read_identity(bind_dec.real_pid, &real_ident) == WUBU_OS_OK,
             "read bound real identity");
    stale_req = real_ident;
    stale_req.start_ticks ^= 1u;
    WuBuOsTaskStopDecision stop_dec;
    int rc = wubu_os_task_stop_stop(&reg, task_id, &stale_req, &stop_dec);
    CONTRACT(rc == WUBU_OS_TASK_STOP_EIDENTITY && !stop_dec.accepted &&
             stop_dec.outcome == WUBU_OS_TASK_STOP_OUTCOME_REJECTED_IDENTITY,
             "stale identity request rejected");
    CONTRACT(stop_dec.pid_reuse, "stale identity classified as pid reuse");
    if (stop_dec.accepted) g_pid_reuse_misbind++;
    CONTRACT(proc_alive(replacement), "stale request did not signal replacement");
    log_decision(trace, &stop_dec);
    CONTRACT(wubu_os_task_stop_stop(&reg, task_id, NULL, &stop_dec) == WUBU_OS_OK,
             "stop replacement task cleanly");
    CONTRACT(wait_proc_gone(replacement, 500u), "replacement ended");
    CONTRACT(wubu_os_task_stop_unbind(&reg, task_id) == WUBU_OS_OK, "unbind");
    wubu_os_task_stop_destroy(&reg);
    reap_all();
}

static void test_bound_stop_contract(FILE *trace)
{
    TreePids tree;
    CONTRACT(spawn_tree(&tree, false) == 0, "spawn wrapper/real/leaf tree");

    WuBuOsTaskStopRegistry reg;
    WuBuOsTaskStopConfig cfg = make_cfg();
    CONTRACT(wubu_os_task_stop_init(&reg, &cfg) == WUBU_OS_OK, "registry init");
    WuBuOsTaskStopDecision bind_dec;
    const uint64_t task_id = 0x201u;
    int rc = wubu_os_task_stop_bind(&reg, task_id, tree.wrapper, &bind_dec);
    CONTRACT(rc == WUBU_OS_OK && bind_dec.outcome == WUBU_OS_TASK_STOP_OUTCOME_BOUND,
             "bind live wrapper tree");
    CONTRACT(bind_dec.real_resolved && bind_dec.real_pid == tree.leaf,
             "real process resolved to deepest leaf (%ld vs %ld)",
             (long)bind_dec.real_pid, (long)tree.leaf);
    CONTRACT(bind_dec.initial_members >= 3u, "tree includes wrapper, real and leaf");
    CONTRACT(proc_alive(tree.wrapper) && proc_alive(tree.real) && proc_alive(tree.leaf),
             "all bound processes alive before stop");
    log_decision(trace, &bind_dec);

    WuBuOsTaskStopDecision stop_dec;
    rc = wubu_os_task_stop_stop(&reg, task_id, NULL, &stop_dec);
    CONTRACT(rc == WUBU_OS_OK && stop_dec.accepted &&
             stop_dec.outcome == WUBU_OS_TASK_STOP_OUTCOME_STOPPED,
             "stop live bound process tree");
    CONTRACT(stop_dec.surviving_processes == 0u, "zero survivors reported");
    g_stop_cases++;
    g_terminated_members += stop_dec.initial_members;
    g_last_stop_digest = stop_dec.trace_digest;
    log_decision(trace, &stop_dec);
    bool wrapper_alive = proc_alive(tree.wrapper);
    bool real_alive = proc_alive(tree.real);
    bool leaf_alive = proc_alive(tree.leaf);
    if (wrapper_alive) g_surviving_after_stop++;
    if (real_alive) g_surviving_after_stop++;
    if (leaf_alive) g_surviving_after_stop++;
    CONTRACT(!wrapper_alive && !real_alive && !leaf_alive,
             "bound process tree terminated (wrapper=%d real=%d leaf=%d)",
             wrapper_alive, real_alive, leaf_alive);

    WuBuOsTaskStopDecision second;
    rc = wubu_os_task_stop_stop(&reg, task_id, NULL, &second);
    CONTRACT(rc == WUBU_OS_OK && !second.accepted &&
             second.outcome == WUBU_OS_TASK_STOP_OUTCOME_ALREADY_STOPPED,
             "second stop is idempotent already_stopped");
    CONTRACT(wubu_os_task_stop_unbind(&reg, task_id) == WUBU_OS_OK, "unbind");
    wubu_os_task_stop_destroy(&reg);
    teardown_tree(&tree);
}

static void test_reparented_tree_contract(FILE *trace)
{
    TreePids tree;
    CONTRACT(spawn_tree(&tree, true) == 0, "spawn controllable wrapper tree");

    WuBuOsTaskStopRegistry reg;
    WuBuOsTaskStopConfig cfg = make_cfg();
    CONTRACT(wubu_os_task_stop_init(&reg, &cfg) == WUBU_OS_OK, "registry init");
    WuBuOsTaskStopDecision bind_dec;
    const uint64_t task_id = 0x202u;
    CONTRACT(wubu_os_task_stop_bind(&reg, task_id, tree.wrapper, &bind_dec) == WUBU_OS_OK,
             "bind before wrapper exit");
    CONTRACT(bind_dec.initial_members >= 3u, "session members captured");

    char byte = 1;
    ssize_t ignored = write(tree.ctrl_fd, &byte, 1);
    (void)ignored;
    close(tree.ctrl_fd);
    tree.ctrl_fd = -1;
    (void)waitpid(tree.wrapper, NULL, 0);
    CONTRACT(!proc_alive(tree.wrapper), "wrapper exited before stop");
    CONTRACT(proc_alive(tree.real) && proc_alive(tree.leaf),
             "real process survives wrapper exit");

    WuBuOsTaskStopDecision stop_dec;
    int rc = wubu_os_task_stop_stop(&reg, task_id, NULL, &stop_dec);
    CONTRACT(rc == WUBU_OS_OK && stop_dec.accepted &&
             stop_dec.outcome == WUBU_OS_TASK_STOP_OUTCOME_STOPPED,
             "stop tree after wrapper exit");
    g_stop_cases++;
    g_terminated_members += stop_dec.initial_members;
    log_decision(trace, &stop_dec);
    bool real_alive = proc_alive(tree.real);
    bool leaf_alive = proc_alive(tree.leaf);
    if (real_alive) g_surviving_after_stop++;
    if (leaf_alive) g_surviving_after_stop++;
    CONTRACT(!real_alive && !leaf_alive,
             "reparented real/leaf terminated (real=%d leaf=%d)",
             real_alive, leaf_alive);
    wubu_os_task_stop_destroy(&reg);
    teardown_tree(&tree);
}

static void test_wrapper_only_rejection_contract(FILE *trace)
{
    TreePids tree;
    CONTRACT(spawn_tree(&tree, false) == 0, "spawn wrapper tree for rejection");

    WuBuOsTaskStopRegistry reg;
    WuBuOsTaskStopConfig cfg = make_cfg();
    CONTRACT(wubu_os_task_stop_init(&reg, &cfg) == WUBU_OS_OK, "registry init");
    WuBuOsTaskStopDecision bind_dec;
    const uint64_t task_id = 0x301u;
    CONTRACT(wubu_os_task_stop_bind(&reg, task_id, tree.wrapper, &bind_dec) == WUBU_OS_OK,
             "bind wrapper tree");
    CONTRACT(bind_dec.real_pid != tree.wrapper,
             "binding resolved a non-wrapper real process");

    WuBuOsProcessIdentity wrapper_ident;
    CONTRACT(wubu_os_task_stop_read_identity(tree.wrapper, &wrapper_ident) == WUBU_OS_OK,
             "read wrapper identity");
    WuBuOsTaskStopDecision reject_dec;
    int rc = wubu_os_task_stop_stop(&reg, task_id, &wrapper_ident, &reject_dec);
    CONTRACT(rc == WUBU_OS_TASK_STOP_EWRAPPER &&
             reject_dec.outcome == WUBU_OS_TASK_STOP_OUTCOME_REJECTED_WRAPPER,
             "wrapper-only stop rejected");
    CONTRACT(reject_dec.wrapper_only && !reject_dec.accepted,
             "wrapper-only decision not accepted");
    if (reject_dec.accepted) g_wrapper_only_accept++;
    log_decision(trace, &reject_dec);
    CONTRACT(proc_alive(tree.wrapper) && proc_alive(tree.leaf),
             "wrapper-only rejection did not kill the live process");

    WuBuOsProcessIdentity real_ident;
    CONTRACT(wubu_os_task_stop_read_identity(bind_dec.real_pid, &real_ident) == WUBU_OS_OK,
             "read real identity");
    WuBuOsTaskStopDecision stop_dec;
    rc = wubu_os_task_stop_stop(&reg, task_id, &real_ident, &stop_dec);
    CONTRACT(rc == WUBU_OS_OK && stop_dec.accepted,
             "real-identity stop accepted");
    CONTRACT(wait_proc_gone(tree.wrapper, 500u) &&
             wait_proc_gone(tree.leaf, 500u),
             "live tree ended after real-identity stop");
    g_stop_cases++;
    log_decision(trace, &stop_dec);
    wubu_os_task_stop_destroy(&reg);
    teardown_tree(&tree);
}

static void test_reused_pid_task_contract(FILE *trace)
{
    pid_t victim = spawn_sleeper();
    CONTRACT(victim > 0, "spawn pid-reuse victim");
    WuBuOsTaskStopRegistry reg;
    WuBuOsTaskStopConfig cfg = make_cfg();
    CONTRACT(wubu_os_task_stop_init(&reg, &cfg) == WUBU_OS_OK, "registry init");
    WuBuOsTaskStopDecision bind_dec;
    const uint64_t task_id = 0x401u;
    CONTRACT(wubu_os_task_stop_bind(&reg, task_id, victim, &bind_dec) == WUBU_OS_OK,
             "bind victim task");
    WuBuOsProcessIdentity old_ident;
    CONTRACT(wubu_os_task_stop_read_identity(victim, &old_ident) == WUBU_OS_OK,
             "read victim identity");
    kill(victim, SIGKILL);
    (void)waitpid(victim, NULL, 0);
    CONTRACT(wubu_os_task_stop_identity_live(&old_ident) == 0,
             "victim identity dead after exit");

    pid_t replacement = spawn_sleeper();
    CONTRACT(replacement > 0, "spawn replacement process");
    bool identity_reused = (replacement == victim);
    if (identity_reused) g_pid_reuse_observed = true;
    WuBuOsProcessIdentity new_ident;
    CONTRACT(wubu_os_task_stop_read_identity(replacement, &new_ident) == WUBU_OS_OK,
             "read replacement identity");
    bool misbind = identity_reused &&
                   (wubu_os_task_stop_identity_live(&old_ident) == 1 ||
                    wubu_os_task_stop_identity_equal(&old_ident, &new_ident));
    if (misbind) g_pid_reuse_misbind++;
    CONTRACT(!misbind, "reused pid not misbound to old identity");

    WuBuOsTaskStopDecision stop_dec;
    int rc = wubu_os_task_stop_stop(&reg, task_id, NULL, &stop_dec);
    CONTRACT(rc == WUBU_OS_OK &&
             stop_dec.outcome == WUBU_OS_TASK_STOP_OUTCOME_ALREADY_STOPPED,
             "stop of exited task is already_stopped");
    log_decision(trace, &stop_dec);
    bool replacement_alive = proc_alive(replacement);
    if (!replacement_alive) g_pid_reuse_misbind++;
    CONTRACT(replacement_alive, "replacement process not signalled by stale task");
    kill(replacement, SIGKILL);
    (void)waitpid(replacement, NULL, 0);
    wubu_os_task_stop_destroy(&reg);
    reap_all();
}

static void test_errors_contract(void)
{
    WuBuOsTaskStopRegistry reg;
    WuBuOsTaskStopConfig cfg = make_cfg();
    CONTRACT(wubu_os_task_stop_init(&reg, &cfg) == WUBU_OS_OK, "registry init");
    WuBuOsTaskStopDecision dec;
    int rc = wubu_os_task_stop_stop(&reg, 0xdeadbeefu, NULL, &dec);
    CONTRACT(rc == WUBU_OS_TASK_STOP_ENOTFOUND &&
             dec.outcome == WUBU_OS_TASK_STOP_OUTCOME_NOT_BOUND &&
             !dec.accepted, "unknown task rejected");
    pid_t sleeper = spawn_sleeper();
    CONTRACT(wubu_os_task_stop_bind(&reg, 0x501u, sleeper, &dec) == WUBU_OS_OK,
             "bind sleeper");
    WuBuOsTaskStopDecision dup;
    rc = wubu_os_task_stop_bind(&reg, 0x501u, sleeper, &dup);
    CONTRACT(rc == WUBU_OS_TASK_STOP_EBOUND, "duplicate task id rejected");
    rc = wubu_os_task_stop_bind(&reg, 0x502u, -1, &dup);
    CONTRACT(rc != WUBU_OS_OK, "invalid pid rejected");
    CONTRACT(wubu_os_task_stop_stop(&reg, 0x501u, NULL, &dup) == WUBU_OS_OK,
             "cleanup stop sleeper");
    kill(sleeper, SIGKILL);
    (void)waitpid(sleeper, NULL, 0);
    wubu_os_task_stop_destroy(&reg);
    reap_all();
}

static bool run_deterministic_case(uint64_t *digest, uint32_t *trace_len)
{
    TreePids tree;
    if (spawn_tree(&tree, false) != 0) return false;
    WuBuOsTaskStopRegistry reg;
    WuBuOsTaskStopConfig cfg = make_cfg();
    if (wubu_os_task_stop_init(&reg, &cfg) != WUBU_OS_OK) {
        teardown_tree(&tree);
        return false;
    }
    WuBuOsTaskStopDecision bind_dec;
    bool ok = wubu_os_task_stop_bind(&reg, 0x777u, tree.wrapper, &bind_dec) == WUBU_OS_OK;
    WuBuOsTaskStopDecision stop_dec;
    if (ok) {
        ok = wubu_os_task_stop_stop(&reg, 0x777u, NULL, &stop_dec) == WUBU_OS_OK;
    }
    if (ok) {
        *digest = stop_dec.trace_digest;
        *trace_len = stop_dec.trace_len;
    }
    wubu_os_task_stop_destroy(&reg);
    teardown_tree(&tree);
    return ok;
}

static void test_determinism_contract(FILE *trace)
{
    uint64_t d1 = 0u, d2 = 0u;
    uint32_t l1 = 0u, l2 = 0u;
    bool ok1 = run_deterministic_case(&d1, &l1);
    bool ok2 = run_deterministic_case(&d2, &l2);
    CONTRACT(ok1 && ok2, "two deterministic tree-stop cases ran");
    if (d1 != d2 || l1 != l2) g_determinism_diffs++;
    CONTRACT(d1 == d2 && l1 == l2 && d1 != 0u,
             "stop decision trace is deterministic (0x%llx vs 0x%llx)",
             (unsigned long long)d1, (unsigned long long)d2);
    (void)trace;
}

static void test_trace_json_contract(FILE *trace)
{
    WuBuOsTaskStopDecision d;
    memset(&d, 0, sizeof(d));
    d.task_id = 0x888u;
    d.rc = WUBU_OS_OK;
    d.outcome = WUBU_OS_TASK_STOP_OUTCOME_STOPPED;
    d.accepted = true;
    d.real_resolved = true;
    d.initial_members = 3u;
    d.final_members = 0u;
    d.signals_sent = 3u;
    d.trace_digest = 0x1122334455667788ull;
    char buf[WUBU_OS_TASK_STOP_JSON_MAX];
    size_t len = 0u;
    int rc = wubu_os_task_stop_decision_json(&d, buf, sizeof(buf), &len);
    CONTRACT(rc == WUBU_OS_OK && len > 0u &&
             strstr(buf, "\"task_id\":") != NULL &&
             strstr(buf, "\"trace_digest\":") != NULL &&
             strstr(buf, "\"events\":") != NULL,
             "decision JSON contains trace fields");
    log_decision(trace, &d);
}

typedef struct {
    bool gate;
    unsigned poll_ms;
    unsigned term_grace_ms;
    unsigned kill_grace_ms;
    uint64_t max_surviving;
    uint64_t max_wrapper_accepts;
    uint64_t max_pid_reuse_misbinds;
    double min_contract_pct;
    uint64_t max_determinism_diffs;
    const char *trace_out;
} TestArgs;

static uint64_t parse_u64(const char *s, uint64_t fallback)
{
    char *end = NULL;
    errno = 0;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno != 0 || !end || *end != '\0') return fallback;
    return (uint64_t)v;
}

static double parse_double_val(const char *s, double fallback)
{
    char *end = NULL;
    errno = 0;
    double v = strtod(s, &end);
    if (errno != 0 || !end || *end != '\0' || !isfinite(v)) return fallback;
    return v;
}

static void parse_args(int argc, char **argv, TestArgs *args)
{
    memset(args, 0, sizeof(*args));
    args->min_contract_pct = 100.0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "--gate") == 0) args->gate = true;
        else if (strcmp(a, "--poll-ms") == 0 && i + 1 < argc)
            args->poll_ms = (unsigned)parse_u64(argv[++i], 2u);
        else if (strcmp(a, "--term-grace-ms") == 0 && i + 1 < argc)
            args->term_grace_ms = (unsigned)parse_u64(argv[++i], 100u);
        else if (strcmp(a, "--kill-grace-ms") == 0 && i + 1 < argc)
            args->kill_grace_ms = (unsigned)parse_u64(argv[++i], 100u);
        else if (strcmp(a, "--max-surviving-after-stop") == 0 && i + 1 < argc)
            args->max_surviving = parse_u64(argv[++i], 0u);
        else if (strcmp(a, "--max-wrapper-only-accepts") == 0 && i + 1 < argc)
            args->max_wrapper_accepts = parse_u64(argv[++i], 0u);
        else if (strcmp(a, "--max-pid-reuse-misbinds") == 0 && i + 1 < argc)
            args->max_pid_reuse_misbinds = parse_u64(argv[++i], 0u);
        else if (strcmp(a, "--min-contract-pct") == 0 && i + 1 < argc)
            args->min_contract_pct = parse_double_val(argv[++i], 100.0);
        else if (strcmp(a, "--max-determinism-diffs") == 0 && i + 1 < argc)
            args->max_determinism_diffs = parse_u64(argv[++i], 0u);
        else if (strcmp(a, "--trace-out") == 0 && i + 1 < argc)
            args->trace_out = argv[++i];
    }
}

static void print_bool(const char *name, bool value)
{
    printf("\"%s\":%s", name, value ? "true" : "false");
}

int main(int argc, char **argv)
{
    TestArgs args;
    parse_args(argc, argv, &args);

#ifdef __linux__
    (void)prctl(PR_SET_CHILD_SUBREAPER, 1L, 0L, 0L, 0L);
#endif

    wubu_os_task_stop_default_config(&g_cfg);
    if (args.poll_ms > 0u) g_cfg.poll_ms = args.poll_ms;
    if (args.term_grace_ms > 0u) g_cfg.term_grace_ms = args.term_grace_ms;
    if (args.kill_grace_ms > 0u) g_cfg.kill_grace_ms = args.kill_grace_ms;

    FILE *trace = NULL;
    if (args.trace_out) {
        trace = fopen(args.trace_out, "w");
        if (!trace) {
            fprintf(stderr, "cannot open trace output %s: %s\n",
                    args.trace_out, strerror(errno));
            return 2;
        }
    }

    uint64_t before = g_failures;
    test_config_contract();
    bool fx_config = g_failures == before;

    before = g_failures;
    test_identity_and_pid_reuse_contract(trace);
    bool fx_identity = g_failures == before;

    before = g_failures;
    test_bound_stop_contract(trace);
    bool fx_live_stop = g_failures == before;

    before = g_failures;
    test_reparented_tree_contract(trace);
    bool fx_reparented = g_failures == before;

    before = g_failures;
    test_wrapper_only_rejection_contract(trace);
    bool fx_wrapper = g_failures == before;

    before = g_failures;
    test_reused_pid_task_contract(trace);
    bool fx_reuse = g_failures == before;

    before = g_failures;
    test_errors_contract();
    bool fx_errors = g_failures == before;

    before = g_failures;
    test_determinism_contract(trace);
    bool fx_determinism = g_failures == before;

    before = g_failures;
    test_trace_json_contract(trace);
    bool fx_trace_json = g_failures == before;

    if (trace) fclose(trace);
    reap_all();

    double pct = g_cases > 0u
        ? 100.0 * (double)g_cases_passed / (double)g_cases
        : 0.0;
    bool bars_ok =
        g_surviving_after_stop <= args.max_surviving &&
        g_wrapper_only_accept <= args.max_wrapper_accepts &&
        g_pid_reuse_misbind <= args.max_pid_reuse_misbinds &&
        pct >= args.min_contract_pct &&
        g_determinism_diffs <= args.max_determinism_diffs;
    bool passed = g_failures == 0u && bars_ok && g_cases > 0u;

    if (args.gate) {
        printf("WUBU_OS_TASK_STOP_GATE_JSON {");
        printf("\"schema\":\"wubu.os_task_stop_gate/1\",");
        printf("\"config\":{\"poll_ms\":%u,\"term_grace_ms\":%u,"
               "\"kill_grace_ms\":%u,\"max_surviving_after_stop\":%llu,"
               "\"max_wrapper_only_accepts\":%llu,"
               "\"max_pid_reuse_misbinds\":%llu,"
               "\"max_determinism_diffs\":%llu,"
               "\"min_contract_pct\":%.6f},",
               g_cfg.poll_ms, g_cfg.term_grace_ms, g_cfg.kill_grace_ms,
               (unsigned long long)args.max_surviving,
               (unsigned long long)args.max_wrapper_accepts,
               (unsigned long long)args.max_pid_reuse_misbinds,
               (unsigned long long)args.max_determinism_diffs,
               args.min_contract_pct);
        printf("\"metrics\":{");
        printf("\"contract_cases_total\":%llu,",
               (unsigned long long)g_cases);
        printf("\"contract_cases_passed\":%llu,",
               (unsigned long long)g_cases_passed);
        printf("\"contract_cases_passed_pct\":%.6f,", pct);
        printf("\"surviving_process_after_stop_count\":%llu,",
               (unsigned long long)g_surviving_after_stop);
        printf("\"wrapper_only_stop_accept_count\":%llu,",
               (unsigned long long)g_wrapper_only_accept);
        printf("\"pid_reuse_misbind_count\":%llu,",
               (unsigned long long)g_pid_reuse_misbind);
        printf("\"determinism_diffs\":%llu,",
               (unsigned long long)g_determinism_diffs);
        printf("\"stop_cases_executed\":%llu,",
               (unsigned long long)g_stop_cases);
        printf("\"tree_members_terminated\":%llu,",
               (unsigned long long)g_terminated_members);
        printf("\"pid_reuse_observed\":%s,", g_pid_reuse_observed ? "true" : "false");
        printf("\"trace_digest\":\"%016llx\",",
               (unsigned long long)g_last_stop_digest);
        printf("\"finite\":true},");
        printf("\"fixtures\":{");
        print_bool("config_validated", fx_config);
        printf(",");
        print_bool("identity_and_stale_rejected", fx_identity);
        printf(",");
        print_bool("live_bound_process_ended", fx_live_stop);
        printf(",");
        print_bool("reparented_tree_ended", fx_reparented);
        printf(",");
        print_bool("wrapper_only_stop_rejected", fx_wrapper);
        printf(",");
        print_bool("pid_reuse_not_misbound", fx_reuse && g_pid_reuse_misbind == 0u);
        printf(",");
        print_bool("unknown_task_rejected", fx_errors);
        printf(",");
        print_bool("deterministic_trace", fx_determinism && g_determinism_diffs == 0u);
        printf(",");
        print_bool("trace_json_valid", fx_trace_json && g_cases > 0u);
        printf("},");
        print_bool("passed", passed);
        printf("}\n");
    } else {
        printf("task stop contract: %llu/%llu passed (%.2f%%), "
               "survivors=%llu wrapper_accepts=%llu pid_reuse_misbinds=%llu "
               "determinism_diffs=%llu\n",
               (unsigned long long)g_cases_passed,
               (unsigned long long)g_cases,
               pct,
               (unsigned long long)g_surviving_after_stop,
               (unsigned long long)g_wrapper_only_accept,
               (unsigned long long)g_pid_reuse_misbind,
               (unsigned long long)g_determinism_diffs);
    }
    return passed ? 0 : 1;
}
