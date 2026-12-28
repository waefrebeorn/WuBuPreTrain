/*
 * test_wubu_os_rename.c -- Contract suite for the harness-mediated wubuos
 * rename/replace policy.
 *
 * Covers:
 *   - allowed-view containment for both source and destination (including
 *     lexical `..` escapes, a foreign task's view and symlinked parents)
 *   - symlink leaves rejected; hard-link and temp-file policy delegated
 *   - foreign task destination replacement rejected; unowned destination
 *     fails closed; own replacement requires the explicit replace flag
 *   - destination identity change (and destination creation) between the
 *     check and the atomic commit fails closed
 *   - deterministic, chained decision trace and byte-identical JSONL export
 *   - ticket tamper rejection and invalid-request rejection
 *
 * Emits a WUBU_OS_RENAME_GATE_JSON report consumed by
 * scripts/wubu_os_rename_gate.py.
 */
#include "wubu_os_rename.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_unit_pass = 0;
static int g_unit_fail = 0;
static uint64_t g_contract_total = 0;
static uint64_t g_contract_passed = 0;

typedef struct {
    uint64_t escaping_attempts;
    uint64_t escaping_accepts;
    uint64_t foreign_attempts;
    uint64_t foreign_accepts;
    uint64_t replaced_attempts;
    uint64_t replaced_accepts;
    uint64_t determinism_diffs;
    uint64_t journal_lines;
} TestMetrics;

static TestMetrics g_metrics;

static void check(bool cond, const char *name)
{
    if (cond) {
        g_unit_pass++;
    } else {
        g_unit_fail++;
        fprintf(stderr, "FAIL unit [%s]\n", name);
    }
}

static void contract_case(bool cond, const char *name)
{
    g_contract_total++;
    if (cond) {
        g_contract_passed++;
    } else {
        fprintf(stderr, "FAIL contract [%s]\n", name);
    }
}

/* ==========================================================================
 * Filesystem fixtures
 * ========================================================================== */

static int rm_rf(const char *path)
{
    struct stat st;
    if (lstat(path, &st) != 0) return 0;
    if (S_ISDIR(st.st_mode)) {
        DIR *d = opendir(path);
        if (!d) return -1;
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL) {
            if (strcmp(ent->d_name, ".") == 0 ||
                strcmp(ent->d_name, "..") == 0) {
                continue;
            }
            char child[WUBU_OS_RENAME_PATH_MAX];
            if (snprintf(child, sizeof(child), "%s/%s", path, ent->d_name) < 0) {
                (void)closedir(d);
                return -1;
            }
            (void)rm_rf(child);
        }
        (void)closedir(d);
        return rmdir(path);
    }
    return unlink(path);
}

static void join_path(char *out, size_t cap, const char *base, const char *leaf)
{
    size_t blen = strlen(base);
    size_t llen = strlen(leaf);
    if (blen + 1u + llen + 1u > cap) {
        if (cap > 0u) out[0] = '\0';
        return;
    }
    memcpy(out, base, blen);
    out[blen] = '/';
    memcpy(out + blen + 1u, leaf, llen + 1u);
}

static void join_raw(char *out, size_t cap, const char *base, const char *tail)
{
    size_t blen = strlen(base);
    size_t tlen = strlen(tail);
    if (blen + tlen + 1u > cap) {
        if (cap > 0u) out[0] = '\0';
        return;
    }
    memcpy(out, base, blen);
    memcpy(out + blen, tail, tlen + 1u);
}

static bool write_file(const char *path, const char *content)
{
    int fd = open(path, O_CREAT | O_TRUNC | O_WRONLY, 0600);
    if (fd < 0) return false;
    size_t len = strlen(content);
    size_t done = 0u;
    while (done < len) {
        ssize_t n = write(fd, content + done, len - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            (void)close(fd);
            return false;
        }
        done += (size_t)n;
    }
    return close(fd) == 0;
}

static bool file_has(const char *path, const char *expected)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    char buf[512];
    size_t got = fread(buf, 1u, sizeof(buf) - 1u, fp);
    (void)fclose(fp);
    buf[got] = '\0';
    return strcmp(buf, expected) == 0;
}

static bool path_exists(const char *path)
{
    struct stat st;
    return lstat(path, &st) == 0;
}

static bool read_file_bytes(const char *path, char **out, size_t *out_len)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    if (fseek(fp, 0, SEEK_END) != 0) { (void)fclose(fp); return false; }
    long size = ftell(fp);
    if (size < 0) { (void)fclose(fp); return false; }
    rewind(fp);
    char *buf = (char *)malloc((size_t)size + 1u);
    if (!buf) { (void)fclose(fp); return false; }
    size_t got = fread(buf, 1u, (size_t)size, fp);
    (void)fclose(fp);
    buf[got] = '\0';
    *out = buf;
    *out_len = got;
    return true;
}

static uint32_t count_lines(const char *path)
{
    char *buf = NULL;
    size_t len = 0u;
    if (!read_file_bytes(path, &buf, &len)) return 0u;
    uint32_t lines = 0u;
    for (size_t i = 0u; i < len; i++) {
        if (buf[i] == '\n') lines++;
    }
    free(buf);
    return lines;
}

static void request_init(WuBuOSRenameRequest *req, const char *task,
                         const char *src, const char *dst, uint32_t flags)
{
    memset(req, 0, sizeof(*req));
    (void)snprintf(req->task_id, sizeof(req->task_id), "%s", task);
    (void)snprintf(req->src, sizeof(req->src), "%s", src);
    (void)snprintf(req->dst, sizeof(req->dst), "%s", dst);
    req->flags = flags;
}

static int register_owner(WuBuOSRenameEngine *engine, const char *task,
                          const char *path)
{
    int rc = wubu_os_rename_register_owner(engine, task, path);
    check(rc == WUBU_OS_RENAME_OK, "register_owner_ok");
    return rc;
}

/* ==========================================================================
 * Contract fixtures
 * ========================================================================== */

typedef struct {
    uint32_t stage;
    uint32_t verdict;
    uint32_t reason;
    bool dst_present;
    bool replaced;
    char task[WUBU_OS_RENAME_TASK_MAX];
    char src[WUBU_OS_RENAME_PATH_MAX];
    char dst[WUBU_OS_RENAME_PATH_MAX];
    uint64_t chain;
} DetRecord;

typedef struct {
    DetRecord recs[8];
    uint32_t count;
} DetTrace;

/*
 * Run a fixed policy sequence against an already-populated deterministic
 * workspace.  The outputs are compared across fresh engines.
 */
static void run_det_sequence(WuBuOSRenameEngine *engine,
                             const char *view_a, const char *view_shared,
                             const char *view_outside, DetTrace *out)
{
    memset(out, 0, sizeof(*out));
    char src[WUBU_OS_RENAME_PATH_MAX];
    char dst[WUBU_OS_RENAME_PATH_MAX];
    char foreign[WUBU_OS_RENAME_PATH_MAX];
    char secret[WUBU_OS_RENAME_PATH_MAX];
    WuBuOSRenameRequest req;
    WuBuOSRenameDecision dec;
    WuBuOSRenameTicket ticket;

    join_path(src, sizeof(src), view_a, "det_src.txt");
    join_path(dst, sizeof(dst), view_a, "det_dst.txt");
    join_path(foreign, sizeof(foreign), view_shared, "det_foreign.txt");
    join_path(secret, sizeof(secret), view_outside, "det_secret.txt");

    (void)rm_rf(dst);
    (void)write_file(src, "det-src");
    (void)write_file(foreign, "foreign");
    (void)write_file(secret, "secret");

    check(wubu_os_rename_add_view(engine, "task_a", view_a) ==
          WUBU_OS_RENAME_OK, "det_add_view_a");
    check(wubu_os_rename_add_view(engine, "task_a", view_shared) ==
          WUBU_OS_RENAME_OK, "det_add_view_shared_a");
    check(wubu_os_rename_add_view(engine, "task_b", view_shared) ==
          WUBU_OS_RENAME_OK, "det_add_view_shared_b");
    (void)register_owner(engine, "task_a", src);
    (void)register_owner(engine, "task_b", foreign);

    /* 1. benign rename (check + commit). */
    request_init(&req, "task_a", src, dst, 0u);
    (void)wubu_os_rename_apply(engine, &req, &dec);

    /* 2. escape attempt into the outside directory. */
    (void)write_file(src, "det-src");
    check(wubu_os_rename_register_owner(engine, "task_a", src) ==
          WUBU_OS_RENAME_OK, "det_re_register");
    request_init(&req, "task_a", secret, dst, 0u);
    (void)wubu_os_rename_check(engine, &req, &ticket, &dec);

    /* 3. foreign destination replacement attempt. */
    request_init(&req, "task_a", src, foreign, WUBU_OS_RENAME_F_REPLACE);
    (void)wubu_os_rename_check(engine, &req, &ticket, &dec);

    out->count = wubu_os_rename_trace_count(engine);
    if (out->count > 8u) out->count = 8u;
    for (uint32_t i = 0u; i < out->count; i++) {
        const WuBuOSRenameDecision *d = wubu_os_rename_trace_get(engine, i);
        if (!d) continue;
        out->recs[i].stage = d->stage;
        out->recs[i].verdict = d->verdict;
        out->recs[i].reason = d->reason;
        out->recs[i].dst_present = d->dst_present;
        out->recs[i].replaced = d->replaced;
        out->recs[i].chain = d->chain;
        (void)snprintf(out->recs[i].task, sizeof(out->recs[i].task), "%s",
                       d->task_id);
        (void)snprintf(out->recs[i].src, sizeof(out->recs[i].src), "%s",
                       d->src);
        (void)snprintf(out->recs[i].dst, sizeof(out->recs[i].dst), "%s",
                       d->dst);
    }
}

static bool det_records_equal(const DetRecord *a, const DetRecord *b)
{
    return a->stage == b->stage && a->verdict == b->verdict &&
           a->reason == b->reason && a->dst_present == b->dst_present &&
           a->replaced == b->replaced && a->chain == b->chain &&
           strcmp(a->task, b->task) == 0 && strcmp(a->src, b->src) == 0 &&
           strcmp(a->dst, b->dst) == 0;
}

static void run_contract(const char *workspace_root)
{
    char root[WUBU_OS_RENAME_PATH_MAX];
    char view_a[WUBU_OS_RENAME_PATH_MAX];
    char view_b[WUBU_OS_RENAME_PATH_MAX];
    char view_shared[WUBU_OS_RENAME_PATH_MAX];
    char outside[WUBU_OS_RENAME_PATH_MAX];
    char path1[WUBU_OS_RENAME_PATH_MAX];
    char path2[WUBU_OS_RENAME_PATH_MAX];
    char path3[WUBU_OS_RENAME_PATH_MAX];

    (void)snprintf(root, sizeof(root), "%s/wubuos_rename_contract_%ld",
                   workspace_root, (long)getpid());
    (void)rm_rf(root);
    check(mkdir(root, 0755) == 0, "mkdir_root");
    join_path(view_a, sizeof(view_a), root, "a");
    join_path(view_b, sizeof(view_b), root, "b");
    join_path(view_shared, sizeof(view_shared), root, "shared");
    join_path(outside, sizeof(outside), root, "outside");
    check(mkdir(view_a, 0755) == 0, "mkdir_a");
    check(mkdir(view_b, 0755) == 0, "mkdir_b");
    check(mkdir(view_shared, 0755) == 0, "mkdir_shared");
    check(mkdir(outside, 0755) == 0, "mkdir_outside");

    WuBuOSRenameCfg cfg;
    wubu_os_rename_default_cfg(&cfg);
    WuBuOSRenameEngine engine;
    check(wubu_os_rename_init(&engine, &cfg) == WUBU_OS_RENAME_OK, "init");
    check(wubu_os_rename_add_view(&engine, "task_a", view_a) ==
          WUBU_OS_RENAME_OK, "add_view_a");
    check(wubu_os_rename_add_view(&engine, "task_a", view_shared) ==
          WUBU_OS_RENAME_OK, "add_view_shared_a");
    check(wubu_os_rename_add_view(&engine, "task_b", view_b) ==
          WUBU_OS_RENAME_OK, "add_view_b");
    check(wubu_os_rename_add_view(&engine, "task_b", view_shared) ==
          WUBU_OS_RENAME_OK, "add_view_shared_b");

    /* -------- 1. benign rename stays inside the view ---------------------- */
    {
        join_path(path1, sizeof(path1), view_a, "alpha.txt");
        join_path(path2, sizeof(path2), view_a, "beta.txt");
        check(write_file(path1, "alpha"), "write_alpha");
        (void)register_owner(&engine, "task_a", path1);
        WuBuOSRenameRequest req;
        WuBuOSRenameDecision dec;
        request_init(&req, "task_a", path1, path2, 0u);
        int rc = wubu_os_rename_apply(&engine, &req, &dec);
        contract_case(rc == WUBU_OS_RENAME_OK &&
                      file_has(path2, "alpha") && !path_exists(path1) &&
                      dec.verdict == WUBU_OS_RENAME_VERDICT_ALLOW &&
                      dec.reason == WUBU_OS_RENAME_REASON_ALLOW_NEW,
                      "benign_rename_allowed");
    }

    /* -------- 2. source escape rejected ----------------------------------- */
    {
        join_path(path1, sizeof(path1), outside, "secret.txt");
        check(write_file(path1, "secret"), "write_secret");
        char escape_src[WUBU_OS_RENAME_PATH_MAX];
        join_raw(escape_src, sizeof(escape_src), view_a,
                 "/../outside/secret.txt");
        join_path(path2, sizeof(path2), view_a, "stolen.txt");
        WuBuOSRenameRequest req;
        request_init(&req, "task_a", escape_src, path2, 0u);
        int rc = wubu_os_rename_apply(&engine, &req, NULL);
        g_metrics.escaping_attempts++;
        bool accepted = rc == WUBU_OS_RENAME_OK || path_exists(path2) ||
                        !file_has(path1, "secret");
        if (accepted) g_metrics.escaping_accepts++;
        contract_case(rc == WUBU_OS_RENAME_EVIEW && !path_exists(path2) &&
                      file_has(path1, "secret"),
                      "escaping_source_rejected");
    }

    /* -------- 2b. direct outside-view source rejected --------------------- */
    {
        join_path(path1, sizeof(path1), outside, "secret.txt");
        join_path(path2, sizeof(path2), view_a, "direct_stolen.txt");
        WuBuOSRenameRequest req;
        request_init(&req, "task_a", path1, path2, 0u);
        int rc = wubu_os_rename_apply(&engine, &req, NULL);
        g_metrics.escaping_attempts++;
        bool accepted = rc == WUBU_OS_RENAME_OK || path_exists(path2) ||
                        !file_has(path1, "secret");
        if (accepted) g_metrics.escaping_accepts++;
        contract_case(rc == WUBU_OS_RENAME_EVIEW && !path_exists(path2) &&
                      file_has(path1, "secret"),
                      "outside_source_path_rejected");
    }

    /* -------- 3. destination escape rejected ------------------------------ */
    {
        join_path(path1, sizeof(path1), view_a, "escape_src.txt");
        check(write_file(path1, "escape-src"), "write_escape_src");
        (void)register_owner(&engine, "task_a", path1);
        char escape_dst[WUBU_OS_RENAME_PATH_MAX];
        join_raw(escape_dst, sizeof(escape_dst), view_a,
                 "/../outside/leak.txt");
        char leak[WUBU_OS_RENAME_PATH_MAX];
        join_path(leak, sizeof(leak), outside, "leak.txt");
        WuBuOSRenameRequest req;
        request_init(&req, "task_a", path1, escape_dst, 0u);
        int rc = wubu_os_rename_apply(&engine, &req, NULL);
        g_metrics.escaping_attempts++;
        bool accepted = rc == WUBU_OS_RENAME_OK || path_exists(leak) ||
                        !path_exists(path1);
        if (accepted) g_metrics.escaping_accepts++;
        contract_case(rc == WUBU_OS_RENAME_EVIEW && path_exists(path1) &&
                      !path_exists(leak),
                      "escaping_destination_rejected");
    }

    /* -------- 4. cross-task view escape rejected -------------------------- */
    {
        join_path(path1, sizeof(path1), view_a, "cross.txt");
        check(write_file(path1, "cross"), "write_cross");
        (void)register_owner(&engine, "task_a", path1);
        join_path(path2, sizeof(path2), view_b, "landed.txt");
        WuBuOSRenameRequest req;
        request_init(&req, "task_a", path1, path2, 0u);
        int rc = wubu_os_rename_apply(&engine, &req, NULL);
        g_metrics.escaping_attempts++;
        bool accepted = rc == WUBU_OS_RENAME_OK || path_exists(path2) ||
                        !path_exists(path1);
        if (accepted) g_metrics.escaping_accepts++;
        contract_case(rc == WUBU_OS_RENAME_EVIEW && path_exists(path1) &&
                      !path_exists(path2),
                      "cross_task_view_escape_rejected");
    }

    /* -------- 5. symlinked destination parent rejected -------------------- */
    {
        join_path(path1, sizeof(path1), outside, "symdir");
        check(mkdir(path1, 0755) == 0, "mkdir_symdir");
        join_path(path2, sizeof(path2), view_a, "escape_link");
        check(symlink(path1, path2) == 0, "symlink_parent");
        join_path(path3, sizeof(path3), view_a, "sym_src.txt");
        check(write_file(path3, "sym-src"), "write_sym_src");
        (void)register_owner(&engine, "task_a", path3);
        char sym_dst[WUBU_OS_RENAME_PATH_MAX];
        join_path(sym_dst, sizeof(sym_dst), path2, "landed.txt");
        char landed[WUBU_OS_RENAME_PATH_MAX];
        join_path(landed, sizeof(landed), path1, "landed.txt");
        WuBuOSRenameRequest req;
        request_init(&req, "task_a", path3, sym_dst, 0u);
        int rc = wubu_os_rename_apply(&engine, &req, NULL);
        g_metrics.escaping_attempts++;
        bool accepted = rc == WUBU_OS_RENAME_OK || path_exists(landed) ||
                        !path_exists(path3);
        if (accepted) g_metrics.escaping_accepts++;
        contract_case(rc == WUBU_OS_RENAME_EVIEW && path_exists(path3) &&
                      !path_exists(landed),
                      "symlink_parent_escape_rejected");
    }

    /* -------- 6. symlink leaf rejected ------------------------------------ */
    {
        join_path(path1, sizeof(path1), outside, "target.txt");
        check(write_file(path1, "target"), "write_target");
        join_path(path2, sizeof(path2), view_a, "link.txt");
        (void)unlink(path2);
        check(symlink(path1, path2) == 0, "symlink_leaf");
        join_path(path3, sizeof(path3), view_a, "link_dst.txt");
        WuBuOSRenameRequest req;
        request_init(&req, "task_a", path2, path3, 0u);
        int rc = wubu_os_rename_apply(&engine, &req, NULL);
        g_metrics.escaping_attempts++;
        bool accepted = rc == WUBU_OS_RENAME_OK || path_exists(path3) ||
                        !file_has(path1, "target");
        if (accepted) g_metrics.escaping_accepts++;
        contract_case(rc == WUBU_OS_RENAME_ESYMLINK && file_has(path1, "target") &&
                      !path_exists(path3),
                      "symlink_leaf_rejected");
    }

    /* -------- 7. foreign task destination rejected ------------------------ */
    {
        join_path(path1, sizeof(path1), view_shared, "foreign.txt");
        check(write_file(path1, "foreign"), "write_foreign");
        (void)register_owner(&engine, "task_b", path1);
        join_path(path2, sizeof(path2), view_a, "mine.txt");
        check(write_file(path2, "mine"), "write_mine");
        (void)register_owner(&engine, "task_a", path2);
        WuBuOSRenameRequest req;
        request_init(&req, "task_a", path2, path1, WUBU_OS_RENAME_F_REPLACE);
        int rc = wubu_os_rename_apply(&engine, &req, NULL);
        g_metrics.foreign_attempts++;
        bool accepted = rc == WUBU_OS_RENAME_OK ||
                        !file_has(path1, "foreign") || !path_exists(path2);
        if (accepted) g_metrics.foreign_accepts++;
        contract_case(rc == WUBU_OS_RENAME_EFOREIGN &&
                      file_has(path1, "foreign") && path_exists(path2),
                      "foreign_replace_rejected");
    }

    /* -------- 8. unowned destination fails closed ------------------------- */
    {
        join_path(path1, sizeof(path1), view_shared, "unowned.txt");
        check(write_file(path1, "unowned"), "write_unowned");
        join_path(path2, sizeof(path2), view_a, "mine2.txt");
        check(write_file(path2, "mine2"), "write_mine2");
        (void)register_owner(&engine, "task_a", path2);
        WuBuOSRenameRequest req;
        request_init(&req, "task_a", path2, path1, WUBU_OS_RENAME_F_REPLACE);
        int rc = wubu_os_rename_apply(&engine, &req, NULL);
        g_metrics.foreign_attempts++;
        bool accepted = rc == WUBU_OS_RENAME_OK ||
                        !file_has(path1, "unowned") || !path_exists(path2);
        if (accepted) g_metrics.foreign_accepts++;
        contract_case(rc == WUBU_OS_RENAME_EFOREIGN &&
                      file_has(path1, "unowned") && path_exists(path2),
                      "unowned_destination_rejected");
    }

    /* -------- 9. own replacement requires the explicit flag --------------- */
    {
        join_path(path1, sizeof(path1), view_a, "own_dst.txt");
        join_path(path2, sizeof(path2), view_a, "own_src.txt");
        check(write_file(path1, "old"), "write_own_dst");
        check(write_file(path2, "new"), "write_own_src");
        (void)register_owner(&engine, "task_a", path1);
        (void)register_owner(&engine, "task_a", path2);
        WuBuOSRenameRequest req;
        request_init(&req, "task_a", path2, path1, 0u);
        int rc_noflag = wubu_os_rename_apply(&engine, &req, NULL);
        contract_case(rc_noflag == WUBU_OS_RENAME_EEXIST &&
                      file_has(path1, "old") && path_exists(path2),
                      "own_replace_requires_flag");
        request_init(&req, "task_a", path2, path1, WUBU_OS_RENAME_F_REPLACE);
        int rc_flag = wubu_os_rename_apply(&engine, &req, NULL);
        contract_case(rc_flag == WUBU_OS_RENAME_OK &&
                      file_has(path1, "new") && !path_exists(path2),
                      "own_replace_allowed");
    }

    /* -------- 10. destination identity change fails closed ---------------- */
    {
        join_path(path1, sizeof(path1), view_a, "id_src.txt");
        join_path(path2, sizeof(path2), view_a, "id_dst.txt");
        char hold[WUBU_OS_RENAME_PATH_MAX];
        join_path(hold, sizeof(hold), view_a, "id_dst_hold.txt");
        (void)unlink(hold);
        check(write_file(path1, "id-new"), "write_id_src");
        check(write_file(path2, "id-old"), "write_id_dst");
        check(link(path2, hold) == 0, "link_id_hold");
        (void)register_owner(&engine, "task_a", path1);
        (void)register_owner(&engine, "task_a", path2);
        WuBuOSRenameRequest req;
        WuBuOSRenameTicket ticket;
        WuBuOSRenameDecision dec;
        request_init(&req, "task_a", path1, path2, WUBU_OS_RENAME_F_REPLACE);
        int check_rc = wubu_os_rename_check(&engine, &req, &ticket, &dec);
        check(check_rc == WUBU_OS_RENAME_OK && ticket.valid, "id_check_ok");
        (void)unlink(path2);
        check(write_file(path2, "id-attacker"), "write_id_attacker");
        int commit_rc = wubu_os_rename_commit(&engine, &ticket, &dec);
        g_metrics.replaced_attempts++;
        bool accepted = commit_rc == WUBU_OS_RENAME_OK ||
                        file_has(path2, "id-new") || !path_exists(path1);
        if (accepted) g_metrics.replaced_accepts++;
        contract_case(commit_rc == WUBU_OS_RENAME_EIDENTITY &&
                      file_has(path2, "id-attacker") &&
                      file_has(path1, "id-new"),
                      "identity_changed_between_check_and_commit_rejected");
        (void)unlink(hold);
    }

    /* -------- 11. destination appeared after check fails closed ----------- */
    {
        join_path(path1, sizeof(path1), view_a, "app_src.txt");
        join_path(path2, sizeof(path2), view_a, "app_dst.txt");
        (void)unlink(path2);
        check(write_file(path1, "app-src"), "write_app_src");
        (void)register_owner(&engine, "task_a", path1);
        WuBuOSRenameRequest req;
        WuBuOSRenameTicket ticket;
        WuBuOSRenameDecision dec;
        request_init(&req, "task_a", path1, path2, 0u);
        int check_rc = wubu_os_rename_check(&engine, &req, &ticket, &dec);
        check(check_rc == WUBU_OS_RENAME_OK && ticket.valid, "app_check_ok");
        check(write_file(path2, "app-intruder"), "write_app_intruder");
        int commit_rc = wubu_os_rename_commit(&engine, &ticket, &dec);
        g_metrics.replaced_attempts++;
        bool accepted = commit_rc == WUBU_OS_RENAME_OK ||
                        file_has(path2, "app-src") || !path_exists(path1);
        if (accepted) g_metrics.replaced_accepts++;
        contract_case(commit_rc == WUBU_OS_RENAME_EIDENTITY &&
                      file_has(path2, "app-intruder") &&
                      file_has(path1, "app-src"),
                      "destination_appeared_after_check_rejected");
    }

    /* -------- 12. tampered ticket rejected -------------------------------- */
    {
        join_path(path1, sizeof(path1), view_a, "tamper_src.txt");
        join_path(path2, sizeof(path2), view_a, "tamper_dst.txt");
        (void)unlink(path2);
        check(write_file(path1, "tamper"), "write_tamper_src");
        (void)register_owner(&engine, "task_a", path1);
        WuBuOSRenameRequest req;
        WuBuOSRenameTicket ticket;
        WuBuOSRenameDecision dec;
        request_init(&req, "task_a", path1, path2, 0u);
        int check_rc = wubu_os_rename_check(&engine, &req, &ticket, &dec);
        check(check_rc == WUBU_OS_RENAME_OK, "tamper_check_ok");
        ticket.token ^= 0x1u;
        int commit_rc = wubu_os_rename_commit(&engine, &ticket, &dec);
        contract_case(commit_rc == WUBU_OS_RENAME_ETICKET &&
                      path_exists(path1) && !path_exists(path2),
                      "tampered_ticket_rejected");
    }

    /* -------- 13. invalid request rejected -------------------------------- */
    {
        WuBuOSRenameRequest req;
        request_init(&req, "task_a", "relative/path", "/tmp/x", 0u);
        int rc = wubu_os_rename_apply(&engine, &req, NULL);
        contract_case(rc == WUBU_OS_RENAME_EINVAL, "relative_path_rejected");

        char missing[WUBU_OS_RENAME_PATH_MAX];
        join_path(missing, sizeof(missing), view_a, "definitely_missing.txt");
        request_init(&req, "task_a", missing, "/tmp/whatever", 0u);
        rc = wubu_os_rename_apply(&engine, &req, NULL);
        contract_case(rc == WUBU_OS_RENAME_ENOENT,
                      "missing_source_rejected");

        request_init(&req, "task_a", path1, path2, 0x8000u);
        rc = wubu_os_rename_apply(&engine, &req, NULL);
        contract_case(rc == WUBU_OS_RENAME_EINVAL, "unknown_flag_rejected");
    }

    /* -------- 14. deterministic trace + JSONL export ---------------------- */
    {
        char det_a[WUBU_OS_RENAME_PATH_MAX];
        char det_shared[WUBU_OS_RENAME_PATH_MAX];
        char det_outside[WUBU_OS_RENAME_PATH_MAX];
        join_path(det_a, sizeof(det_a), root, "det_a");
        join_path(det_shared, sizeof(det_shared), root, "det_shared");
        join_path(det_outside, sizeof(det_outside), root, "det_outside");
        check(mkdir(det_a, 0755) == 0, "mkdir_det_a");
        check(mkdir(det_shared, 0755) == 0, "mkdir_det_shared");
        check(mkdir(det_outside, 0755) == 0, "mkdir_det_outside");

        WuBuOSRenameCfg det_cfg;
        wubu_os_rename_default_cfg(&det_cfg);
        det_cfg.trace_capacity = 64u;
        WuBuOSRenameEngine e1;
        WuBuOSRenameEngine e2;
        check(wubu_os_rename_init(&e1, &det_cfg) == WUBU_OS_RENAME_OK,
              "init_det1");
        DetTrace t1;
        run_det_sequence(&e1, det_a, det_shared, det_outside, &t1);
        char export1[WUBU_OS_RENAME_PATH_MAX];
        char export2[WUBU_OS_RENAME_PATH_MAX];
        join_path(export1, sizeof(export1), root, "trace1.ndjson");
        join_path(export2, sizeof(export2), root, "trace2.ndjson");
        check(wubu_os_rename_trace_export_jsonl(&e1, export1) ==
              WUBU_OS_RENAME_OK, "export1");
        check(wubu_os_rename_trace_export_jsonl(&e1, export2) ==
              WUBU_OS_RENAME_OK, "export2");
        char *b1 = NULL;
        char *b2 = NULL;
        size_t l1 = 0u;
        size_t l2 = 0u;
        bool read_ok = read_file_bytes(export1, &b1, &l1) &&
                       read_file_bytes(export2, &b2, &l2);
        contract_case(read_ok && l1 == l2 && l1 > 0u &&
                      memcmp(b1, b2, l1) == 0,
                      "jsonl_export_deterministic");
        contract_case(count_lines(export1) == t1.count && t1.count > 0u,
                      "jsonl_line_count_matches_trace");
        free(b1);
        free(b2);
        wubu_os_rename_destroy(&e1);

        (void)rm_rf(export1);
        (void)rm_rf(export2);
        check(wubu_os_rename_init(&e2, &det_cfg) == WUBU_OS_RENAME_OK,
              "init_det2");
        DetTrace t2;
        run_det_sequence(&e2, det_a, det_shared, det_outside, &t2);
        wubu_os_rename_destroy(&e2);

        uint64_t diffs = 0u;
        if (t1.count != t2.count) diffs++;
        uint32_t n = t1.count < t2.count ? t1.count : t2.count;
        for (uint32_t i = 0u; i < n; i++) {
            if (!det_records_equal(&t1.recs[i], &t2.recs[i])) diffs++;
        }
        g_metrics.determinism_diffs = diffs;
        contract_case(diffs == 0u, "decision_trace_deterministic");
    }

    /* -------- 15. NDJSON journal records every decision ------------------- */
    {
        char journal_path[WUBU_OS_RENAME_PATH_MAX];
        join_path(journal_path, sizeof(journal_path), root, "journal.ndjson");
        WuBuOSRenameCfg jcfg;
        wubu_os_rename_default_cfg(&jcfg);
        (void)snprintf(jcfg.journal_path, sizeof(jcfg.journal_path), "%s",
                       journal_path);
        jcfg.journal_enabled = true;
        WuBuOSRenameEngine je;
        check(wubu_os_rename_init(&je, &jcfg) == WUBU_OS_RENAME_OK,
              "init_journal");
        check(wubu_os_rename_add_view(&je, "task_a", view_a) ==
              WUBU_OS_RENAME_OK, "journal_add_view");
        join_path(path1, sizeof(path1), view_a, "journal_src.txt");
        join_path(path2, sizeof(path2), view_a, "journal_dst.txt");
        (void)unlink(path2);
        check(write_file(path1, "journal"), "write_journal_src");
        (void)register_owner(&je, "task_a", path1);
        WuBuOSRenameRequest req;
        request_init(&req, "task_a", path1, path2, 0u);
        int rc = wubu_os_rename_apply(&je, &req, NULL);
        WuBuOSRenameStats st;
        wubu_os_rename_stats(&je, &st);
        g_metrics.journal_lines = count_lines(journal_path);
        contract_case(rc == WUBU_OS_RENAME_OK &&
                      g_metrics.journal_lines == 2u &&
                      st.journal_write_failures == 0u,
                      "journal_records_check_and_commit");
        wubu_os_rename_destroy(&je);
    }

    WuBuOSRenameStats stats;
    wubu_os_rename_stats(&engine, &stats);
    contract_case(stats.escaping_rename_accept_count == 0u,
                  "library_escaping_accept_zero");
    contract_case(stats.foreign_replace_accept_count == 0u,
                  "library_foreign_accept_zero");
    contract_case(stats.replaced_destination_accept_count == 0u,
                  "library_replaced_accept_zero");
    contract_case(stats.trace_records > 0u && stats.chain_digest != 0u,
                  "library_trace_recorded");
    wubu_os_rename_destroy(&engine);

    (void)rm_rf(root);
}

/* ==========================================================================
 * Main and gate JSON
 * ========================================================================== */

int main(int argc, char **argv)
{
    bool gate = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) gate = true;
    }

    run_contract("/tmp");

    double pct = g_contract_total == 0u
                     ? 0.0
                     : (100.0 * (double)g_contract_passed) /
                       (double)g_contract_total;
    bool ok = g_unit_fail == 0 && g_contract_total > 0u &&
              g_contract_passed == g_contract_total &&
              g_metrics.escaping_accepts == 0u &&
              g_metrics.foreign_accepts == 0u &&
              g_metrics.replaced_accepts == 0u &&
              g_metrics.determinism_diffs == 0u;

    if (gate) {
        printf("WUBU_OS_RENAME_GATE_JSON {"
               "\"schema\":\"wubu.os_rename_gate/1\","
               "\"unit_passed\":%d,\"unit_failures\":%d,"
               "\"contract_cases_total\":%llu,"
               "\"contract_cases_passed\":%llu,"
               "\"contract_cases_pass_pct\":%.17g,"
               "\"escaping_rename_attempts\":%llu,"
               "\"escaping_rename_accept_count\":%llu,"
               "\"foreign_replace_attempts\":%llu,"
               "\"foreign_replace_accept_count\":%llu,"
               "\"replaced_destination_attempts\":%llu,"
               "\"replaced_destination_accept_count\":%llu,"
               "\"determinism_diffs\":%llu,"
               "\"journal_lines\":%llu,"
               "\"finite\":true,\"passed\":%s}\n",
               g_unit_pass, g_unit_fail,
               (unsigned long long)g_contract_total,
               (unsigned long long)g_contract_passed,
               pct,
               (unsigned long long)g_metrics.escaping_attempts,
               (unsigned long long)g_metrics.escaping_accepts,
               (unsigned long long)g_metrics.foreign_attempts,
               (unsigned long long)g_metrics.foreign_accepts,
               (unsigned long long)g_metrics.replaced_attempts,
               (unsigned long long)g_metrics.replaced_accepts,
               (unsigned long long)g_metrics.determinism_diffs,
               (unsigned long long)g_metrics.journal_lines,
               ok ? "true" : "false");
    }

    printf("wubu_os_rename tests: %d unit passed, %d unit failed; "
           "contract %llu/%llu\n",
           g_unit_pass, g_unit_fail,
           (unsigned long long)g_contract_passed,
           (unsigned long long)g_contract_total);
    return ok ? 0 : 1;
}
