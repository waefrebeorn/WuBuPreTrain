/*
 * test_wubu_os_fs_journal.c -- Contract and unit tests for the agent-native
 * WuBuOS filesystem journal: staging, snapshot/undo, fail-closed permission
 * gating, crash-atomic commit, and secret redaction.
 */
#include "wubu_os_fs_journal.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

static int rm_rf(const char *path)
{
    struct stat st;
    if (lstat(path, &st) != 0) return 0;
    if (S_ISDIR(st.st_mode)) {
        DIR *d = opendir(path);
        if (!d) return -1;
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL) {
            if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
            char child[WUBU_OS_FS_PATH_MAX];
            snprintf(child, sizeof(child), "%s/%s", path, ent->d_name);
            (void)rm_rf(child);
        }
        (void)closedir(d);
        return rmdir(path);
    }
    return unlink(path);
}

static void make_test_dir(char *buf, size_t cap, const char *tag)
{
    snprintf(buf, cap, "/tmp/wubuos_fs_journal_%ld_%s", (long)getpid(), tag);
    (void)rm_rf(buf);
    (void)mkdir(buf, 0755);
}

static void join_path(char *out, size_t cap, const char *dir, const char *leaf)
{
    size_t dl = strlen(dir);
    size_t ll = strlen(leaf);
    if (dl + 1u + ll + 1u > cap) {
        if (cap > 0u) out[0] = '\0';
        return;
    }
    memcpy(out, dir, dl);
    out[dl] = '/';
    memcpy(out + dl + 1u, leaf, ll + 1u);
}

static int write_file(const char *path, const void *data, size_t len)
{
    int fd = open(path, O_CREAT | O_TRUNC | O_WRONLY, 0600);
    if (fd < 0) return -1;
    const unsigned char *p = (const unsigned char *)data;
    size_t done = 0u;
    while (done < len) {
        ssize_t n = write(fd, p + done, len - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            (void)close(fd);
            return -1;
        }
        done += (size_t)n;
    }
    return close(fd);
}

static int read_file(const char *path, unsigned char *buf, size_t cap, size_t *out_len)
{
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    size_t done = 0u;
    for (;;) {
        ssize_t n = read(fd, buf + done, cap - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            (void)close(fd);
            return -1;
        }
        if (n == 0) break;
        done += (size_t)n;
        if (done >= cap) break;
    }
    (void)close(fd);
    *out_len = done;
    return 0;
}

static bool file_equals(const char *path, const void *want, size_t want_len)
{
    unsigned char buf[4096];
    size_t len = 0u;
    if (read_file(path, buf, sizeof(buf), &len) != 0) return false;
    return len == want_len && (len == 0u || memcmp(buf, want, len) == 0);
}

static void base_cfg(WuBuOSFsConfig *cfg, const char *root, const char *tag)
{
    char journal_leaf[64];
    wubu_os_fs_journal_default_config(cfg);
    snprintf(cfg->workspace_root, sizeof(cfg->workspace_root), "%s", root);
    snprintf(journal_leaf, sizeof(journal_leaf), "%s_journal", tag);
    join_path(cfg->journal_dir, sizeof(cfg->journal_dir), root, journal_leaf);
    cfg->max_value_bytes = 1024u * 1024u;
}

static void test_config_and_gate(void)
{
    printf("[Test 1] config validation + fail-closed gate\n");
    char root[WUBU_OS_FS_PATH_MAX];
    make_test_dir(root, sizeof(root), "gate");
    char alpha[WUBU_OS_FS_PATH_MAX];
    join_path(alpha, sizeof(alpha), root, "alpha.txt");
    (void)write_file(alpha, "alpha", 5u);
    char subdir[WUBU_OS_FS_PATH_MAX];
    join_path(subdir, sizeof(subdir), root, "dir");
    (void)mkdir(subdir, 0755);
    char subfile[WUBU_OS_FS_PATH_MAX];
    join_path(subfile, sizeof(subfile), root, "dir/file.txt");
    (void)write_file(subfile, "sub", 3u);

    WuBuOSFsConfig cfg;
    base_cfg(&cfg, root, "gate");
    WuBuOSFsJournal j;
    CHECK(wubu_os_fs_journal_init(&j, &cfg) == WUBU_OS_FS_OK, "init ok");

    WuBuOSFsPermission perm = WUBU_OS_FS_PERM_ALLOW;
    CHECK(wubu_os_fs_journal_check(&j, "alpha.txt", WUBU_OS_FS_ACCESS_READ, &perm)
          == WUBU_OS_FS_EPERM && perm == WUBU_OS_FS_PERM_DENY,
          "unmatched read denied");
    CHECK(wubu_os_fs_journal_check(&j, "alpha.txt", WUBU_OS_FS_ACCESS_WRITE, &perm)
          == WUBU_OS_FS_EPERM, "unmatched write denied");
    CHECK(wubu_os_fs_journal_check(&j, "alpha.txt", WUBU_OS_FS_ACCESS_DELETE, &perm)
          == WUBU_OS_FS_EPERM, "unmatched delete denied");

    CHECK(wubu_os_fs_journal_add_rule(&j, "dir", true, WUBU_OS_FS_ACCESS_ALL_BITS,
                                      WUBU_OS_FS_PERM_ALLOW) == WUBU_OS_FS_OK,
          "add allow prefix rule");
    CHECK(wubu_os_fs_journal_check(&j, "dir/file.txt", WUBU_OS_FS_ACCESS_READ, &perm)
          == WUBU_OS_FS_OK, "prefix allow matches nested path");
    CHECK(wubu_os_fs_journal_check(&j, "directory/file.txt", WUBU_OS_FS_ACCESS_READ,
                                   &perm) == WUBU_OS_FS_EPERM,
          "prefix allow respects component boundary");
    CHECK(wubu_os_fs_journal_add_rule(&j, "dir/ask.txt", false,
                                      WUBU_OS_FS_ACCESS_ALL_BITS,
                                      WUBU_OS_FS_PERM_ASK) == WUBU_OS_FS_OK,
          "add ask exact rule");
    CHECK(wubu_os_fs_journal_check(&j, "dir/ask.txt", WUBU_OS_FS_ACCESS_READ, &perm)
          == WUBU_OS_FS_EPERM, "ask fails closed even under prefix allow");
    CHECK(wubu_os_fs_journal_add_rule(&j, "dir/file.txt", false,
                                      WUBU_OS_FS_ACCESS_ALL_BITS,
                                      WUBU_OS_FS_PERM_DENY) == WUBU_OS_FS_OK,
          "add deny exact rule");
    CHECK(wubu_os_fs_journal_check(&j, "dir/file.txt", WUBU_OS_FS_ACCESS_READ, &perm)
          == WUBU_OS_FS_EPERM, "explicit deny wins over prefix allow");

    char outside[WUBU_OS_FS_PATH_MAX];
    snprintf(outside, sizeof(outside), "/tmp/wubuos_fs_journal_outside_%ld", (long)getpid());
    (void)write_file(outside, "outside", 7u);
    char escape[WUBU_OS_FS_PATH_MAX];
    join_path(escape, sizeof(escape), root, "escape_link");
    int wubu_fsj_sym_ = symlink(outside, escape);
    (void)wubu_fsj_sym_;

    uint64_t before_denies = j.stats.denied_escapes;
    CHECK(wubu_os_fs_journal_check(&j, "../outside", WUBU_OS_FS_ACCESS_READ, &perm)
          == WUBU_OS_FS_EPERM, "dotdot escape denied");
    CHECK(wubu_os_fs_journal_check(&j, outside, WUBU_OS_FS_ACCESS_READ, &perm)
          == WUBU_OS_FS_EPERM, "absolute outside path denied");
    CHECK(wubu_os_fs_journal_check(&j, "escape_link", WUBU_OS_FS_ACCESS_READ, &perm)
          == WUBU_OS_FS_EPERM, "symlink escape denied");
    CHECK(j.stats.denied_escapes == before_denies + 3u, "three escapes counted");

    WuBuOSFsConfig bad = cfg;
    bad.workspace_root[0] = '\0';
    CHECK(wubu_os_fs_journal_validate_config(&bad) == WUBU_OS_FS_EINVAL,
          "empty root rejected");
    bad = cfg;
    bad.max_value_bytes = 0u;
    CHECK(wubu_os_fs_journal_validate_config(&bad) == WUBU_OS_FS_EINVAL,
          "zero max bytes rejected");
    bad = cfg;
    bad.rule_count = 1u;
    bad.rules[0].access_mask = 0u;
    (void)strcpy(bad.rules[0].pattern, "x");
    CHECK(wubu_os_fs_journal_validate_config(&bad) == WUBU_OS_FS_EINVAL,
          "zero access mask rejected");

    wubu_os_fs_journal_destroy(&j);
    (void)rm_rf(root);
    (void)unlink(outside);
}

static void test_staging_commit_delete(void)
{
    printf("[Test 2] staged invisibility, commit, delete, bounds\n");
    char root[WUBU_OS_FS_PATH_MAX];
    make_test_dir(root, sizeof(root), "stage");
    char beta[WUBU_OS_FS_PATH_MAX];
    join_path(beta, sizeof(beta), root, "beta.txt");
    (void)write_file(beta, "beta", 4u);

    WuBuOSFsConfig cfg;
    base_cfg(&cfg, root, "stage");
    cfg.max_value_bytes = 64u;
    WuBuOSFsJournal j;
    CHECK(wubu_os_fs_journal_init(&j, &cfg) == WUBU_OS_FS_OK, "init ok");
    CHECK(wubu_os_fs_journal_add_rule(&j, "beta.txt", false,
                                      WUBU_OS_FS_ACCESS_ALL_BITS,
                                      WUBU_OS_FS_PERM_ALLOW) == WUBU_OS_FS_OK,
          "allow beta");
    CHECK(wubu_os_fs_journal_add_rule(&j, "gamma.txt", false,
                                      WUBU_OS_FS_ACCESS_ALL_BITS,
                                      WUBU_OS_FS_PERM_ALLOW) == WUBU_OS_FS_OK,
          "allow gamma");

    CHECK(wubu_os_fs_journal_stage_write(&j, "beta.txt", "STAGED", 6u) == WUBU_OS_FS_OK,
          "stage write");
    CHECK(file_equals(beta, "beta", 4u), "base unchanged while staged");
    unsigned char view[64];
    size_t vlen = 0u;
    CHECK(wubu_os_fs_journal_view_read(&j, "beta.txt", view, sizeof(view), &vlen)
          == WUBU_OS_FS_OK && vlen == 6u && memcmp(view, "STAGED", 6u) == 0,
          "overlay view sees staged write");

    CHECK(wubu_os_fs_journal_stage_write(&j, "beta.txt", "FINAL", 5u) == WUBU_OS_FS_OK,
          "overwrite staged");
    CHECK(wubu_os_fs_journal_commit(&j) == WUBU_OS_FS_OK, "commit ok");
    CHECK(file_equals(beta, "FINAL", 5u), "commit materialized final bytes");

    CHECK(wubu_os_fs_journal_stage_write(&j, "gamma.txt", "new-file", 8u) == WUBU_OS_FS_OK,
          "stage new file");
    CHECK(wubu_os_fs_journal_commit(&j) == WUBU_OS_FS_OK, "commit new file");
    char gamma[WUBU_OS_FS_PATH_MAX];
    join_path(gamma, sizeof(gamma), root, "gamma.txt");
    CHECK(file_equals(gamma, "new-file", 8u), "new file created exactly");

    CHECK(wubu_os_fs_journal_stage_delete(&j, "beta.txt") == WUBU_OS_FS_OK,
          "stage delete");
    CHECK(file_equals(beta, "FINAL", 5u), "base still present before commit");
    CHECK(wubu_os_fs_journal_commit(&j) == WUBU_OS_FS_OK, "commit delete");
    struct stat st;
    CHECK(lstat(beta, &st) != 0 && errno == ENOENT, "delete applied on commit");

    char big[128];
    memset(big, 'x', sizeof(big));
    CHECK(wubu_os_fs_journal_stage_write(&j, "gamma.txt", big, 100u)
          == WUBU_OS_FS_EBOUND, "max value bytes enforced");

    wubu_os_fs_journal_destroy(&j);
    (void)rm_rf(root);
}

static void test_snapshot_undo_exact(void)
{
    printf("[Test 3] snapshot and byte-exact undo\n");
    char root[WUBU_OS_FS_PATH_MAX];
    make_test_dir(root, sizeof(root), "undo");
    char delta[WUBU_OS_FS_PATH_MAX];
    join_path(delta, sizeof(delta), root, "delta.bin");
    unsigned char base_bytes[] = {0x00u, 0x01u, 0x7fu, 0x80u, 0xffu, 0x42u};
    (void)write_file(delta, base_bytes, sizeof(base_bytes));

    WuBuOSFsConfig cfg;
    base_cfg(&cfg, root, "undo");
    WuBuOSFsJournal j;
    CHECK(wubu_os_fs_journal_init(&j, &cfg) == WUBU_OS_FS_OK, "init ok");
    CHECK(wubu_os_fs_journal_add_rule(&j, "delta.bin", false,
                                      WUBU_OS_FS_ACCESS_ALL_BITS,
                                      WUBU_OS_FS_PERM_ALLOW) == WUBU_OS_FS_OK,
          "allow delta");

    unsigned char a_bytes[] = {0x00u, 0xaa, 0xbb, 0x00u, 0xcc};
    unsigned char b_bytes[] = {0x01u, 0x02u, 0x03u, 0x04u, 0x05u, 0x06u, 0x07u};
    uint64_t empty_id = 0u, a_id = 0u, b_id = 0u;
    CHECK(wubu_os_fs_journal_snapshot(&j, "empty", &empty_id) == WUBU_OS_FS_OK,
          "empty snapshot");
    CHECK(wubu_os_fs_journal_stage_write(&j, "delta.bin", a_bytes, sizeof(a_bytes))
          == WUBU_OS_FS_OK, "stage A");
    CHECK(wubu_os_fs_journal_snapshot(&j, "A", &a_id) == WUBU_OS_FS_OK, "snapshot A");
    CHECK(wubu_os_fs_journal_stage_write(&j, "delta.bin", b_bytes, sizeof(b_bytes))
          == WUBU_OS_FS_OK, "stage B");
    CHECK(wubu_os_fs_journal_snapshot(&j, "B", &b_id) == WUBU_OS_FS_OK, "snapshot B");

    unsigned char view[64];
    size_t vlen = 0u;
    CHECK(wubu_os_fs_journal_undo(&j, a_id) == WUBU_OS_FS_OK, "undo to A");
    CHECK(wubu_os_fs_journal_view_read(&j, "delta.bin", view, sizeof(view), &vlen)
          == WUBU_OS_FS_OK && vlen == sizeof(a_bytes) &&
          memcmp(view, a_bytes, sizeof(a_bytes)) == 0, "undo restored A exactly");
    CHECK(wubu_os_fs_journal_undo(&j, empty_id) == WUBU_OS_FS_OK, "undo to empty");
    CHECK(wubu_os_fs_journal_view_read(&j, "delta.bin", view, sizeof(view), &vlen)
          == WUBU_OS_FS_OK && vlen == sizeof(base_bytes) &&
          memcmp(view, base_bytes, sizeof(base_bytes)) == 0, "undo restored base exactly");
    CHECK(wubu_os_fs_journal_undo(&j, b_id) == WUBU_OS_FS_OK, "travel forward to B");
    CHECK(wubu_os_fs_journal_view_read(&j, "delta.bin", view, sizeof(view), &vlen)
          == WUBU_OS_FS_OK && vlen == sizeof(b_bytes) &&
          memcmp(view, b_bytes, sizeof(b_bytes)) == 0, "travel forward restored B");
    CHECK(wubu_os_fs_journal_commit(&j) == WUBU_OS_FS_OK, "commit B");
    CHECK(file_equals(delta, b_bytes, sizeof(b_bytes)), "base is B exactly");

    CHECK(wubu_os_fs_journal_undo(&j, 999999u) == WUBU_OS_FS_EINVAL,
          "unknown snapshot rejected");

    wubu_os_fs_journal_destroy(&j);
    (void)rm_rf(root);
}

static void test_crash_atomicity(void)
{
    printf("[Test 4] simulated crash leaves no partial commit\n");
    char root[WUBU_OS_FS_PATH_MAX];
    make_test_dir(root, sizeof(root), "crash");
    char fa[WUBU_OS_FS_PATH_MAX], fb[WUBU_OS_FS_PATH_MAX];
    join_path(fa, sizeof(fa), root, "crash_a.txt");
    join_path(fb, sizeof(fb), root, "crash_b.txt");
    (void)write_file(fa, "old-a", 5u);
    (void)write_file(fb, "old-b", 5u);

    WuBuOSFsConfig cfg;
    base_cfg(&cfg, root, "crash");
    WuBuOSFsJournal j;
    CHECK(wubu_os_fs_journal_init(&j, &cfg) == WUBU_OS_FS_OK, "init ok");
    CHECK(wubu_os_fs_journal_add_rule(&j, "crash_a.txt", false,
                                      WUBU_OS_FS_ACCESS_ALL_BITS,
                                      WUBU_OS_FS_PERM_ALLOW) == WUBU_OS_FS_OK,
          "allow a");
    CHECK(wubu_os_fs_journal_add_rule(&j, "crash_b.txt", false,
                                      WUBU_OS_FS_ACCESS_ALL_BITS,
                                      WUBU_OS_FS_PERM_ALLOW) == WUBU_OS_FS_OK,
          "allow b");
    CHECK(wubu_os_fs_journal_stage_write(&j, "crash_a.txt", "new-a", 5u) == WUBU_OS_FS_OK,
          "stage a");
    CHECK(wubu_os_fs_journal_stage_write(&j, "crash_b.txt", "new-b", 5u) == WUBU_OS_FS_OK,
          "stage b");
    CHECK(wubu_os_fs_journal_commit_ex(&j, 1u) == WUBU_OS_FS_ECRASH,
          "fault injected after first apply");
    bool mixed_before_recover = (file_equals(fa, "new-a", 5u) &&
                                 file_equals(fb, "old-b", 5u));
    CHECK(mixed_before_recover, "fault actually exposed a torn state");
    wubu_os_fs_journal_destroy(&j);

    CHECK(wubu_os_fs_journal_init(&j, &cfg) == WUBU_OS_FS_OK, "recovery init ok");
    CHECK(j.stats.recovered_crashes >= 1u, "recovery recorded");
    CHECK(file_equals(fa, "old-a", 5u) && file_equals(fb, "old-b", 5u),
          "crash recovery restored both files (no partial commit)");
    wubu_os_fs_journal_destroy(&j);
    (void)rm_rf(root);
}

static void test_secret_redaction(void)
{
    printf("[Test 5] secret paths redacted in journal\n");
    char root[WUBU_OS_FS_PATH_MAX];
    make_test_dir(root, sizeof(root), "secret");
    char ssh_dir[WUBU_OS_FS_PATH_MAX], key_path[WUBU_OS_FS_PATH_MAX];
    join_path(ssh_dir, sizeof(ssh_dir), root, ".ssh");
    join_path(key_path, sizeof(key_path), root, ".ssh/id_rsa");
    (void)mkdir(ssh_dir, 0700);
    const char *secret_text = "TOP_SECRET_PRIVATE_KEY_BYTES";
    (void)write_file(key_path, secret_text, strlen(secret_text));

    WuBuOSFsConfig cfg;
    base_cfg(&cfg, root, "secret");
    WuBuOSFsJournal j;
    CHECK(wubu_os_fs_journal_init(&j, &cfg) == WUBU_OS_FS_OK, "init ok");
    unsigned char view[256];
    size_t vlen = 0u;
    CHECK(wubu_os_fs_journal_view_read(&j, ".ssh/id_rsa", view, sizeof(view), &vlen)
          == WUBU_OS_FS_EPERM, "secret access denied by default");
    CHECK(wubu_os_fs_journal_add_rule(&j, ".ssh/id_rsa", false,
                                      WUBU_OS_FS_ACCESS_READ_BIT,
                                      WUBU_OS_FS_PERM_ALLOW) == WUBU_OS_FS_OK,
          "explicit exact secret read allow");
    CHECK(wubu_os_fs_journal_view_read(&j, ".ssh/id_rsa", view, sizeof(view), &vlen)
          == WUBU_OS_FS_OK && vlen == strlen(secret_text) &&
          memcmp(view, secret_text, vlen) == 0, "explicit allow returns secret bytes");

    char log_path[WUBU_OS_FS_PATH_MAX];
    join_path(log_path, sizeof(log_path), cfg.journal_dir, "journal.log");
    unsigned char log_data[65536];
    size_t log_len = 0u;
    CHECK(read_file(log_path, log_data, sizeof(log_data) - 1u, &log_len) == 0,
          "read journal log");
    log_data[log_len] = '\0';
    const char *text = (const char *)log_data;
    CHECK(strstr(text, "id_rsa") == NULL, "secret basename not in journal");
    CHECK(strstr(text, ".ssh") == NULL, "secret directory not in journal");
    CHECK(strstr(text, secret_text) == NULL, "secret bytes not in journal");
    CHECK(j.stats.redacted_entries >= 2u, "redacted entries counted");

    wubu_os_fs_journal_destroy(&j);
    (void)rm_rf(root);
}

static void test_recovery_rejects_untrusted_plan(void)
{
    printf("[Test 7] recovery rejects untrusted commit.plan paths\n");
    char base[WUBU_OS_FS_PATH_MAX];
    make_test_dir(base, sizeof(base), "plan");
    char root[WUBU_OS_FS_PATH_MAX];
    join_path(root, sizeof(root), base, "workspace");
    CHECK(mkdir(root, 0755) == 0, "make workspace root");
    char outside[WUBU_OS_FS_PATH_MAX];
    join_path(outside, sizeof(outside), base, "outside.txt");
    const char *outside_text = "outside-do-not-touch";
    CHECK(write_file(outside, outside_text, strlen(outside_text)) == 0,
          "seed outside file");

    WuBuOSFsConfig cfg;
    base_cfg(&cfg, root, "plan");
    cfg.recover_on_open = false;
    WuBuOSFsJournal j;
    CHECK(wubu_os_fs_journal_init(&j, &cfg) == WUBU_OS_FS_OK, "init without recovery");

    char plan_path[WUBU_OS_FS_PATH_MAX];
    join_path(plan_path, sizeof(plan_path), cfg.journal_dir, "commit.plan");
    char marker_path[WUBU_OS_FS_PATH_MAX];
    join_path(marker_path, sizeof(marker_path), cfg.journal_dir, "commit.marker");
    char plan_text[512];
    snprintf(plan_text, sizeof(plan_text),
             "0\t0\t../outside.txt\toutside.txt\n");
    CHECK(write_file(plan_path, plan_text, strlen(plan_text)) == 0,
          "write tampered plan");
    CHECK(write_file(marker_path, "PREPARED\n", 9u) == 0, "write prepared marker");

    uint64_t rolled = 0u;
    int rc = wubu_os_fs_journal_recover(&j, &rolled);
    CHECK(rc == WUBU_OS_FS_EIO, "recovery refuses escaped plan (got %d)", rc);
    CHECK(rolled == 0u, "no rollback performed on rejected plan");
    CHECK(j.stats.recovery_rejections == 1u, "recovery rejection counted");
    CHECK(file_equals(outside, outside_text, strlen(outside_text)),
          "outside file untouched by tampered plan");
    CHECK(access(plan_path, F_OK) == 0, "poisoned plan left in place");

    /* Symlinked component inside the root must also be refused on recovery. */
    char link_path[WUBU_OS_FS_PATH_MAX];
    join_path(link_path, sizeof(link_path), root, "escape_dir");
    CHECK(symlink(base, link_path) == 0, "make symlinked component");
    snprintf(plan_text, sizeof(plan_text),
             "0\t0\tescape_dir/outside.txt\ttmpname\n");
    CHECK(write_file(plan_path, plan_text, strlen(plan_text)) == 0,
          "write symlink plan");
    CHECK(write_file(marker_path, "PREPARED\n", 9u) == 0, "rewrite marker");
    rolled = 0u;
    rc = wubu_os_fs_journal_recover(&j, &rolled);
    CHECK(rc == WUBU_OS_FS_EIO, "recovery refuses symlinked component (got %d)", rc);
    CHECK(j.stats.recovery_rejections == 2u, "second rejection counted");
    CHECK(file_equals(outside, outside_text, strlen(outside_text)),
          "outside file untouched by symlink plan");

    wubu_os_fs_journal_destroy(&j);
    (void)rm_rf(base);
}

static void test_builtin_contract(void)
{
    printf("[Test 6] built-in contract runner\n");
    WuBuOSFsContractReport rep;
    int rc = wubu_os_fs_journal_run_contract("/tmp", &rep);
    CHECK(rc == WUBU_OS_FS_OK && rep.all_passed, "contract runner passes");
    CHECK(rep.denied_escape_count == 0u, "denied_escape_count == 0");
    CHECK(rep.undo_mismatch_count == 0u, "undo_mismatch_count == 0");
    CHECK(rep.partial_commit_count == 0u, "partial_commit_count == 0");
    CHECK(rep.secret_redaction_failures == 0u, "secret_redaction_failures == 0");
    CHECK(rep.contract_cases_total > 0u &&
          rep.contract_cases_passed == rep.contract_cases_total,
          "contract cases 100%%");
}

int main(void)
{
    test_config_and_gate();
    test_staging_commit_delete();
    test_snapshot_undo_exact();
    test_crash_atomicity();
    test_secret_redaction();
    test_recovery_rejects_untrusted_plan();
    test_builtin_contract();

    WuBuOSFsContractReport rep;
    int rc = wubu_os_fs_journal_run_contract("/tmp", &rep);
    unsigned long long passed = (rc == WUBU_OS_FS_OK) ? rep.contract_cases_passed : 0u;

    printf("WUBU_OS_FS_JOURNAL_GATE_JSON {"
           "\"schema\":\"wubu.os_fs_journal_gate/1\","
           "\"unit_passed\":%d,\"unit_failures\":%d,"
           "\"denied_escape_count\":%llu,"
           "\"undo_mismatch_count\":%llu,"
           "\"partial_commit_count\":%llu,"
           "\"secret_redaction_failures\":%llu,"
           "\"contract_cases_passed\":%llu,"
           "\"contract_cases_total\":%llu}\n",
           g_pass, g_fail,
           (unsigned long long)rep.denied_escape_count,
           (unsigned long long)rep.undo_mismatch_count,
           (unsigned long long)rep.partial_commit_count,
           (unsigned long long)rep.secret_redaction_failures,
           passed,
           (unsigned long long)rep.contract_cases_total);

    printf("wubu_os_fs_journal tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}