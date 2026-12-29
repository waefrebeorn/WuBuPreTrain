/*
 * test_wubu_os_temp_create.c -- Contract suite for exclusive WuBuOS temporary
 * file creation: O_EXCL/O_NOFOLLOW creation, symlink planting, cross-task
 * open denial, deterministic decision trace/journal, and bound enforcement.
 */
#include "wubu_os_temp_create.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_cases_total = 0;
static int g_cases_passed = 0;
static int g_checks_failed = 0;

static int g_preexisting_accept = 0;
static int g_symlink_accept = 0;
static int g_cross_task_accept = 0;
static int g_preexisting_reject = 0;
static int g_symlink_reject = 0;
static int g_cross_task_reject = 0;
static int g_created_ok = 0;
static int g_replaced_reject = 0;
static int g_bounds_enforced = 0;
static int g_trace_deterministic = 0;
static int g_journal_written = 0;

/* Every contract case is a single boolean. */
#define CHECK(cond, fmt, ...) do { \
    g_cases_total++; \
    if (cond) { \
        g_cases_passed++; \
    } else { \
        g_checks_failed++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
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
            char child[WUBU_OS_TEMP_PATH_MAX];
            snprintf(child, sizeof(child), "%s/%s", path, ent->d_name);
            (void)rm_rf(child);
        }
        (void)closedir(d);
        return rmdir(path);
    }
    return unlink(path);
}

static void make_dir(char *buf, size_t cap, const char *tag)
{
    snprintf(buf, cap, "/tmp/wubuos_temp_create_%ld_%s", (long)getpid(), tag);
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

static int read_fd_equals(int fd, const void *want, size_t want_len)
{
    unsigned char buf[4096];
    size_t done = 0u;
    for (;;) {
        ssize_t n = read(fd, buf + done, sizeof(buf) - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (n == 0) break;
        done += (size_t)n;
        if (done >= sizeof(buf)) break;
    }
    return done == want_len && (want_len == 0u || memcmp(buf, want, done) == 0);
}

static int file_equals(const char *path, const void *want, size_t want_len)
{
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0;
    int ok = read_fd_equals(fd, want, want_len);
    (void)close(fd);
    return ok;
}

static void base_cfg(WuBuOSTempCfg *cfg, const char *root)
{
    wubu_os_temp_default_cfg(cfg);
    snprintf(cfg->root_dir, sizeof(cfg->root_dir), "%s", root);
    snprintf(cfg->name_prefix, sizeof(cfg->name_prefix), "wubu-tmp-");
}

static void test_config_and_lifecycle(void)
{
    WuBuOSTempCfg cfg;
    wubu_os_temp_default_cfg(&cfg);
    CHECK(wubu_os_temp_validate_cfg(&cfg) == WUBU_OS_TEMP_EINVAL,
         "default cfg has empty root and must be invalid");

    char root[WUBU_OS_TEMP_PATH_MAX];
    make_dir(root, sizeof(root), "cfg");
    base_cfg(&cfg, root);
    CHECK(wubu_os_temp_validate_cfg(&cfg) == WUBU_OS_TEMP_OK, "valid cfg accepted");

    WuBuOSTempCfg bad = cfg;
    bad.max_files = 0u;
    CHECK(wubu_os_temp_validate_cfg(&bad) == WUBU_OS_TEMP_EBOUND, "max_files=0 rejected");
    bad = cfg;
    bad.file_mode = 040000u;
    CHECK(wubu_os_temp_validate_cfg(&bad) == WUBU_OS_TEMP_EINVAL,
         "non-permission mode bits rejected");
    bad = cfg;
    bad.journal_enabled = true;
    CHECK(wubu_os_temp_validate_cfg(&bad) == WUBU_OS_TEMP_EINVAL,
         "journal enabled without path rejected");

    WuBuOSTempCreator c;
    CHECK(wubu_os_temp_init(&c, &cfg) == WUBU_OS_TEMP_OK, "init ok");
    wubu_os_temp_destroy(&c);

    bad = cfg;
    join_path(bad.root_dir, sizeof(bad.root_dir), root, "missing");
    CHECK(wubu_os_temp_init(&c, &bad) == WUBU_OS_TEMP_EIO, "missing root fails closed");
    (void)rm_rf(root);
}

static void test_basic_create_and_bind(void)
{
    char root[WUBU_OS_TEMP_PATH_MAX];
    make_dir(root, sizeof(root), "basic");
    WuBuOSTempCfg cfg;
    base_cfg(&cfg, root);
    WuBuOSTempCreator c;
    CHECK(wubu_os_temp_init(&c, &cfg) == WUBU_OS_TEMP_OK, "init ok");

    int fd = -1;
    WuBuOSTempDecision d;
    int rc = wubu_os_temp_create(&c, "task-a", "alpha.tmp", &fd, &d);
    CHECK(rc == WUBU_OS_TEMP_OK && fd >= 0, "exclusive create succeeds");
    if (rc == WUBU_OS_TEMP_OK) g_created_ok++;
    CHECK(d.verdict == WUBU_OS_TEMP_VERDICT_ALLOW &&
         d.reason == WUBU_OS_TEMP_REASON_CREATED &&
         d.seq == 1u, "allow decision recorded");
    CHECK(d.dev != 0u && d.ino != 0u, "identity bound into decision");

    char path[WUBU_OS_TEMP_PATH_MAX];
    join_path(path, sizeof(path), root, "alpha.tmp");
    struct stat st;
    CHECK(stat(path, &st) == 0 && S_ISREG(st.st_mode), "created file is regular");
    CHECK((st.st_mode & 0777u) == 0600u, "creation mode honored");
    CHECK((uint64_t)st.st_ino == d.ino, "bound inode matches file");
    CHECK(write(fd, "hello", 5u) == 5, "write through returned fd");
    (void)close(fd);
    CHECK(file_equals(path, "hello", 5u), "content round-trips");

    CHECK(wubu_os_temp_bind_check(&c, "task-a", "alpha.tmp") == WUBU_OS_TEMP_OK,
         "owner check accepts creating task");
    CHECK(wubu_os_temp_bind_check(&c, "task-b", "alpha.tmp") == WUBU_OS_TEMP_EDENIED,
         "owner check refuses another task");
    CHECK(wubu_os_temp_trace_count(&c) == 1u, "one decision in trace");
    CHECK(wubu_os_temp_trace_get(&c, 0u) != NULL &&
         wubu_os_temp_trace_get(&c, 0u)->seq == 1u, "trace accessor returns record");
    WuBuOSTempStats s;
    wubu_os_temp_stats(&c, &s);
    CHECK(s.created == 1u && s.active_files == 1u, "created/active stats");

    wubu_os_temp_destroy(&c);
    (void)rm_rf(root);
}

static void test_preexisting_path(void)
{
    char root[WUBU_OS_TEMP_PATH_MAX];
    make_dir(root, sizeof(root), "preexist");
    char path[WUBU_OS_TEMP_PATH_MAX];
    join_path(path, sizeof(path), root, "occupied.tmp");
    CHECK(write_file(path, "sentinel", 8u) == 0, "seed pre-existing file");

    WuBuOSTempCfg cfg;
    base_cfg(&cfg, root);
    WuBuOSTempCreator c;
    CHECK(wubu_os_temp_init(&c, &cfg) == WUBU_OS_TEMP_OK, "init ok");

    int fd = -1;
    WuBuOSTempDecision d;
    int rc = wubu_os_temp_create(&c, "task-a", "occupied.tmp", &fd, &d);
    CHECK(rc == WUBU_OS_TEMP_EPREEXIST, "pre-existing path refused");
    if (rc == WUBU_OS_TEMP_EPREEXIST) g_preexisting_reject++;
    CHECK(fd == -1, "no descriptor returned for refused path");
    CHECK(d.verdict == WUBU_OS_TEMP_VERDICT_DENY &&
         d.reason == WUBU_OS_TEMP_REASON_PREEXISTING, "decision reason preexisting");
    CHECK(file_equals(path, "sentinel", 8u), "pre-existing content untouched");
    CHECK(wubu_os_temp_bind_check(&c, "task-a", "occupied.tmp") == WUBU_OS_TEMP_EDENIED,
         "refused path is not bound");
    if (rc == WUBU_OS_TEMP_OK) g_preexisting_accept++;

    /* Same name twice: the second create must also fail closed. */
    fd = -1;
    rc = wubu_os_temp_create(&c, "task-a", "fresh.tmp", &fd, &d);
    CHECK(rc == WUBU_OS_TEMP_OK && fd >= 0, "first create of fresh name ok");
    if (fd >= 0) (void)close(fd);
    fd = -1;
    rc = wubu_os_temp_create(&c, "task-a", "fresh.tmp", &fd, &d);
    CHECK(rc == WUBU_OS_TEMP_EPREEXIST, "second create of same name refused");
    if (rc == WUBU_OS_TEMP_EPREEXIST) g_preexisting_reject++;
    if (rc == WUBU_OS_TEMP_OK) g_preexisting_accept++;

    WuBuOSTempStats s;
    wubu_os_temp_stats(&c, &s);
    CHECK(s.preexisting_rejected == 2u, "both preexisting refusals counted");
    CHECK(s.created == 1u, "only the fresh create accepted");

    wubu_os_temp_destroy(&c);
    (void)rm_rf(root);
}

static void test_planted_symlink(void)
{
    char root[WUBU_OS_TEMP_PATH_MAX];
    make_dir(root, sizeof(root), "symlink");
    char victim[WUBU_OS_TEMP_PATH_MAX];
    char trap[WUBU_OS_TEMP_PATH_MAX];
    join_path(victim, sizeof(victim), root, "victim.txt");
    join_path(trap, sizeof(trap), root, "trap.tmp");
    CHECK(write_file(victim, "secret-victim", 13u) == 0, "seed symlink victim");
    CHECK(symlink(victim, trap) == 0, "plant symlink at temp name");

    WuBuOSTempCfg cfg;
    base_cfg(&cfg, root);
    WuBuOSTempCreator c;
    CHECK(wubu_os_temp_init(&c, &cfg) == WUBU_OS_TEMP_OK, "init ok");

    int fd = -1;
    WuBuOSTempDecision d;
    int rc = wubu_os_temp_create(&c, "task-a", "trap.tmp", &fd, &d);
    CHECK(rc == WUBU_OS_TEMP_ESYMLINK, "planted symlink refused");
    if (rc == WUBU_OS_TEMP_ESYMLINK) g_symlink_reject++;
    CHECK(fd == -1, "no descriptor for symlink trap");
    CHECK(d.verdict == WUBU_OS_TEMP_VERDICT_DENY &&
         d.reason == WUBU_OS_TEMP_REASON_SYMLINK, "decision reason symlink");
    CHECK(file_equals(victim, "secret-victim", 13u), "symlink target untouched");
    struct stat st;
    CHECK(lstat(trap, &st) == 0 && S_ISLNK(st.st_mode), "trap remains a symlink");
    CHECK(wubu_os_temp_bind_check(&c, "task-a", "trap.tmp") == WUBU_OS_TEMP_EDENIED,
         "symlink trap is not bound");
    if (rc == WUBU_OS_TEMP_OK) g_symlink_accept++;

    WuBuOSTempStats s;
    wubu_os_temp_stats(&c, &s);
    CHECK(s.symlink_rejected == 1u && s.created == 0u, "symlink refusal counted");
    CHECK(s.preexisting_rejected == 0u, "symlink not misclassified as regular");

    wubu_os_temp_destroy(&c);
    (void)rm_rf(root);
}

static void test_cross_task_open_and_replacement(void)
{
    char root[WUBU_OS_TEMP_PATH_MAX];
    make_dir(root, sizeof(root), "cross");
    WuBuOSTempCfg cfg;
    base_cfg(&cfg, root);
    WuBuOSTempCreator c;
    CHECK(wubu_os_temp_init(&c, &cfg) == WUBU_OS_TEMP_OK, "init ok");

    int fd = -1;
    WuBuOSTempDecision d;
    int rc = wubu_os_temp_create(&c, "task-a", "shared.tmp", &fd, &d);
    CHECK(rc == WUBU_OS_TEMP_OK && fd >= 0, "owner creates shared temp");
    int keep_fd = fd;
    if (fd >= 0) {
        ssize_t wubu_temp_io_ = write(fd, "owned", 5u);
        (void)wubu_temp_io_;
    }

    fd = -1;
    rc = wubu_os_temp_open(&c, "task-b", "shared.tmp", &fd, &d);
    CHECK(rc == WUBU_OS_TEMP_EDENIED, "cross-task open refused");
    CHECK(fd == -1, "cross-task open returns no descriptor");
    CHECK(d.verdict == WUBU_OS_TEMP_VERDICT_DENY &&
         d.reason == WUBU_OS_TEMP_REASON_CROSS_TASK, "cross-task reason recorded");
    if (rc == WUBU_OS_TEMP_EDENIED) g_cross_task_reject++;
    if (rc == WUBU_OS_TEMP_OK) g_cross_task_accept++;

    fd = -1;
    rc = wubu_os_temp_open(&c, "task-a", "shared.tmp", &fd, &d);
    CHECK(rc == WUBU_OS_TEMP_OK && fd >= 0, "same-task open allowed");
    if (fd >= 0) {
        CHECK(read_fd_equals(fd, "owned", 5u), "same-task open reads content");
        (void)close(fd);
    }

    fd = -1;
    rc = wubu_os_temp_open(&c, "task-a", "never-created.tmp", &fd, &d);
    CHECK(rc == WUBU_OS_TEMP_EDENIED &&
         d.reason == WUBU_OS_TEMP_REASON_UNKNOWN, "unknown name refused");

    /* Replace the tracked file with a symlink to a victim. */
    char shared[WUBU_OS_TEMP_PATH_MAX];
    char victim[WUBU_OS_TEMP_PATH_MAX];
    join_path(shared, sizeof(shared), root, "shared.tmp");
    join_path(victim, sizeof(victim), root, "victim.txt");
    CHECK(write_file(victim, "do-not-touch", 12u) == 0, "seed victim");
    CHECK(unlink(shared) == 0 && symlink(victim, shared) == 0, "swap in symlink");

    fd = -1;
    rc = wubu_os_temp_open(&c, "task-a", "shared.tmp", &fd, &d);
    CHECK(rc == WUBU_OS_TEMP_EDENIED && fd == -1, "symlink replacement refused");
    CHECK(d.reason == WUBU_OS_TEMP_REASON_SYMLINK, "replacement reason symlink");
    if (rc == WUBU_OS_TEMP_ESYMLINK || d.reason == WUBU_OS_TEMP_REASON_SYMLINK) {
        g_symlink_reject++;
    }
    CHECK(file_equals(victim, "do-not-touch", 12u), "victim untouched on reopen");
    if (rc == WUBU_OS_TEMP_OK) g_symlink_accept++;

    /* Replace the tracked file with a different regular file. */
    CHECK(unlink(shared) == 0 && write_file(shared, "imposter", 8u) == 0,
         "swap in different regular file");
    fd = -1;
    rc = wubu_os_temp_open(&c, "task-a", "shared.tmp", &fd, &d);
    CHECK(rc == WUBU_OS_TEMP_EDENIED && fd == -1, "inode replacement refused");
    CHECK(d.reason == WUBU_OS_TEMP_REASON_REPLACED, "replacement reason inode");
    if (d.reason == WUBU_OS_TEMP_REASON_REPLACED) g_replaced_reject++;

    WuBuOSTempStats s;
    wubu_os_temp_stats(&c, &s);
    CHECK(s.cross_task_rejected == 1u, "cross-task refusal counted");
    CHECK(s.opened == 1u, "only the same-task open accepted");

    if (keep_fd >= 0) (void)close(keep_fd);
    wubu_os_temp_destroy(&c);
    (void)rm_rf(root);
}

static void test_invalid_names_and_bounds(void)
{
    char root[WUBU_OS_TEMP_PATH_MAX];
    make_dir(root, sizeof(root), "bounds");
    WuBuOSTempCfg cfg;
    base_cfg(&cfg, root);
    cfg.max_files = 2u;
    cfg.trace_capacity = 2u;
    WuBuOSTempCreator c;
    CHECK(wubu_os_temp_init(&c, &cfg) == WUBU_OS_TEMP_OK, "init ok");

    int fd = -1;
    int rc = 0;
    WuBuOSTempDecision d;
    CHECK(wubu_os_temp_create(&c, "task-a", "../escape.tmp", &fd, &d) == WUBU_OS_TEMP_EINVAL,
         "parent traversal name rejected");
    CHECK(fd == -1, "traversal yields no descriptor");
    CHECK(wubu_os_temp_create(&c, "task-a", "sub/leaf.tmp", &fd, &d) == WUBU_OS_TEMP_EINVAL,
         "nested name rejected");
    CHECK(wubu_os_temp_create(&c, "task-a", "..", &fd, &d) == WUBU_OS_TEMP_EINVAL,
         "dot-dot name rejected");
    CHECK(wubu_os_temp_create(&c, "", "valid.tmp", &fd, &d) == WUBU_OS_TEMP_EINVAL,
         "empty task id rejected");

    CHECK(wubu_os_temp_create(&c, "task-a", "one.tmp", &fd, &d) == WUBU_OS_TEMP_OK,
         "first file ok");
    if (fd >= 0) (void)close(fd);
    CHECK(wubu_os_temp_create(&c, "task-a", "two.tmp", &fd, &d) == WUBU_OS_TEMP_OK,
         "second file ok");
    if (fd >= 0) (void)close(fd);
    fd = -1;
    rc = wubu_os_temp_create(&c, "task-a", "three.tmp", &fd, &d);
    CHECK(rc == WUBU_OS_TEMP_EBOUND, "record bound enforced");
    if (rc == WUBU_OS_TEMP_EBOUND) g_bounds_enforced = 1;
    char three[WUBU_OS_TEMP_PATH_MAX];
    join_path(three, sizeof(three), root, "three.tmp");
    struct stat st;
    CHECK(lstat(three, &st) != 0, "bound refusal created no file");

    CHECK(wubu_os_temp_trace_count(&c) == cfg.trace_capacity, "trace ring bounded");
    WuBuOSTempStats s;
    wubu_os_temp_stats(&c, &s);
    CHECK(s.trace_dropped > 0u, "dropped trace records counted");
    CHECK(s.denied >= 5u, "all refusals counted as denied");

    wubu_os_temp_destroy(&c);
    (void)rm_rf(root);
}

static void test_auto_names_and_collisions(void)
{
    char root_a[WUBU_OS_TEMP_PATH_MAX];
    char root_b[WUBU_OS_TEMP_PATH_MAX];
    make_dir(root_a, sizeof(root_a), "auto_a");
    make_dir(root_b, sizeof(root_b), "auto_b");

    WuBuOSTempCfg cfg_a;
    base_cfg(&cfg_a, root_a);
    WuBuOSTempCfg cfg_b;
    base_cfg(&cfg_b, root_b);
    WuBuOSTempCreator a;
    WuBuOSTempCreator b;
    CHECK(wubu_os_temp_init(&a, &cfg_a) == WUBU_OS_TEMP_OK, "init a");
    CHECK(wubu_os_temp_init(&b, &cfg_b) == WUBU_OS_TEMP_OK, "init b");

    char preview_a[WUBU_OS_TEMP_NAME_MAX];
    char preview_b[WUBU_OS_TEMP_NAME_MAX];
    CHECK(wubu_os_temp_name_preview(&a, "task-a", 0u, preview_a, sizeof(preview_a)) ==
         WUBU_OS_TEMP_OK, "preview ok");
    CHECK(wubu_os_temp_name_preview(&b, "task-a", 0u, preview_b, sizeof(preview_b)) ==
         WUBU_OS_TEMP_OK, "preview ok");
    CHECK(strcmp(preview_a, preview_b) == 0 && preview_a[0] != '\0',
         "auto name deterministic across engines");
    CHECK(strstr(preview_a, "..") == NULL && strchr(preview_a, '/') == NULL,
         "auto name is a single safe component");

    /* Plant a regular file at the next deterministic name; auto create must
     * skip it and record the pre-existing refusal. */
    char planted[WUBU_OS_TEMP_PATH_MAX];
    join_path(planted, sizeof(planted), root_a, preview_a);
    CHECK(write_file(planted, "planted", 7u) == 0, "plant file at next auto name");

    char name[WUBU_OS_TEMP_NAME_MAX];
    int fd = -1;
    WuBuOSTempDecision d;
    int rc = wubu_os_temp_create_auto(&a, "task-a", name, sizeof(name), &fd, &d);
    CHECK(rc == WUBU_OS_TEMP_OK && fd >= 0, "auto create skips occupied name");
    if (rc == WUBU_OS_TEMP_OK) g_created_ok++;
    CHECK(strcmp(name, preview_a) != 0, "auto name advanced past occupied slot");
    CHECK(d.attempts == 2u, "collision attempt count recorded");
    if (fd >= 0) (void)close(fd);
    CHECK(file_equals(planted, "planted", 7u), "planted file untouched");
    WuBuOSTempStats sa;
    wubu_os_temp_stats(&a, &sa);
    CHECK(sa.preexisting_rejected == 1u, "auto collision counted as preexisting");
    if (sa.preexisting_rejected == 1u) g_preexisting_reject++;

    /* Exhaust the attempt budget with planted files at every candidate. */
    WuBuOSTempCfg tight = cfg_a;
    tight.max_name_attempts = 2u;
    WuBuOSTempCreator t;
    CHECK(wubu_os_temp_init(&t, &tight) == WUBU_OS_TEMP_OK, "init tight");
    for (uint64_t ord = 0u; ord < 2u; ord++) {
        char cand[WUBU_OS_TEMP_NAME_MAX];
        char path[WUBU_OS_TEMP_PATH_MAX];
        CHECK(wubu_os_temp_name_preview(&t, "task-t", ord, cand, sizeof(cand)) ==
             WUBU_OS_TEMP_OK, "preview tight candidate");
        join_path(path, sizeof(path), root_a, cand);
        CHECK(write_file(path, "x", 1u) == 0, "plant tight candidate");
    }
    fd = -1;
    rc = wubu_os_temp_create_auto(&t, "task-t", name, sizeof(name), &fd, &d);
    CHECK(rc == WUBU_OS_TEMP_EBOUND, "auto create fails closed when budget exhausted");
    if (rc == WUBU_OS_TEMP_EBOUND) g_bounds_enforced = 1;
    CHECK(fd == -1, "exhausted auto create returns no fd");
    if (rc == WUBU_OS_TEMP_OK) g_preexisting_accept++;

    wubu_os_temp_destroy(&t);
    wubu_os_temp_destroy(&a);
    wubu_os_temp_destroy(&b);
    (void)rm_rf(root_a);
    (void)rm_rf(root_b);
}

static void run_scripted_trace(WuBuOSTempCreator *c)
{
    int fd = -1;
    WuBuOSTempDecision d;
    (void)wubu_os_temp_create(c, "task-a", "trace-a.tmp", &fd, &d);
    if (fd >= 0) (void)close(fd);
    (void)wubu_os_temp_create(c, "task-a", "trace-a.tmp", &fd, &d);
    fd = -1;
    (void)wubu_os_temp_create(c, "task-b", "trace-b.tmp", &fd, &d);
    if (fd >= 0) (void)close(fd);
    fd = -1;
    (void)wubu_os_temp_open(c, "task-b", "trace-a.tmp", &fd, &d);
    if (fd >= 0) (void)close(fd);
    fd = -1;
    (void)wubu_os_temp_open(c, "task-b", "trace-b.tmp", &fd, &d);
    if (fd >= 0) (void)close(fd);
}

static void test_trace_determinism_and_journal(void)
{
    char root_a[WUBU_OS_TEMP_PATH_MAX];
    char root_b[WUBU_OS_TEMP_PATH_MAX];
    char journal[WUBU_OS_TEMP_PATH_MAX];
    make_dir(root_a, sizeof(root_a), "trace_a");
    make_dir(root_b, sizeof(root_b), "trace_b");
    join_path(journal, sizeof(journal), root_a, "decisions.ndjson");

    WuBuOSTempCfg cfg_a;
    base_cfg(&cfg_a, root_a);
    cfg_a.journal_enabled = true;
    snprintf(cfg_a.journal_path, sizeof(cfg_a.journal_path), "%s", journal);
    WuBuOSTempCfg cfg_b;
    base_cfg(&cfg_b, root_b);
    WuBuOSTempCreator a;
    WuBuOSTempCreator b;
    CHECK(wubu_os_temp_init(&a, &cfg_a) == WUBU_OS_TEMP_OK, "init journaled creator");
    CHECK(wubu_os_temp_init(&b, &cfg_b) == WUBU_OS_TEMP_OK, "init comparison creator");

    run_scripted_trace(&a);
    run_scripted_trace(&b);
    CHECK(wubu_os_temp_trace_count(&a) == 5u, "scripted trace has five records");
    CHECK(wubu_os_temp_trace_digest(&a) == wubu_os_temp_trace_digest(&b),
         "decision trace digest deterministic across directories");
    if (wubu_os_temp_trace_digest(&a) == wubu_os_temp_trace_digest(&b)) {
        g_trace_deterministic = 1;
    }

    WuBuOSTempStats sa;
    WuBuOSTempStats sb;
    wubu_os_temp_stats(&a, &sa);
    wubu_os_temp_stats(&b, &sb);
    CHECK(sa.trace_records == sb.trace_records && sa.trace_digest == sb.trace_digest,
         "stats digest deterministic");

    /* Every journal line carries the monotonic sequence + reason. */
    FILE *fp = fopen(journal, "r");
    CHECK(fp != NULL, "journal file exists");
    if (fp) {
        unsigned lines = 0u;
        int saw_cross = 0;
        int saw_created = 0;
        char buf[2048];
        while (fgets(buf, sizeof(buf), fp) != NULL) {
            lines++;
            if (strstr(buf, "\"reason\":\"cross_task\"") != NULL) saw_cross = 1;
            if (strstr(buf, "\"reason\":\"created\"") != NULL) saw_created = 1;
        }
        (void)fclose(fp);
        CHECK(lines == 5u, "journal rows match trace");
        CHECK(saw_cross && saw_created, "journal carries labeled decisions");
        if (lines == 5u && saw_cross && saw_created) g_journal_written = 1;
    }

    /* Determinism with a changed input must change the digest. */
    WuBuOSTempCfg cfg_c;
    base_cfg(&cfg_c, root_b);
    WuBuOSTempCreator c2;
    CHECK(wubu_os_temp_init(&c2, &cfg_c) == WUBU_OS_TEMP_OK, "init changed creator");
    int fd = -1;
    WuBuOSTempDecision d;
    (void)wubu_os_temp_create(&c2, "task-z", "other.tmp", &fd, &d);
    if (fd >= 0) (void)close(fd);
    CHECK(wubu_os_temp_trace_digest(&c2) != wubu_os_temp_trace_digest(&b),
         "trace digest changes with different decisions");

    wubu_os_temp_destroy(&c2);
    wubu_os_temp_destroy(&a);
    wubu_os_temp_destroy(&b);
    (void)rm_rf(root_a);
    (void)rm_rf(root_b);
}

static bool all_fixtures_ok(void)
{
    return g_cases_total > 0 && g_cases_passed == g_cases_total &&
           g_preexisting_accept == 0 && g_symlink_accept == 0 &&
           g_cross_task_accept == 0 &&
           g_preexisting_reject > 0 && g_symlink_reject > 0 &&
           g_cross_task_reject > 0 && g_created_ok > 0 &&
           g_replaced_reject > 0 && g_bounds_enforced > 0 &&
           g_trace_deterministic > 0 && g_journal_written > 0;
}

static void emit_gate_json(void)
{
    double pct = g_cases_total > 0
                     ? 100.0 * (double)g_cases_passed / (double)g_cases_total
                     : 0.0;
    printf("WUBU_OS_TEMP_CREATE_GATE_JSON {\"schema\":\"wubu.os_temp_create_gate/1\","
           "\"passed\":%s,\"metrics\":{"
           "\"contract_cases_total\":%d,"
           "\"contract_cases_passed\":%d,"
           "\"contract_cases_pass_pct\":%.4f,"
           "\"preexisting_path_accept_count\":%d,"
           "\"planted_symlink_accept_count\":%d,"
           "\"cross_task_open_accept_count\":%d,"
           "\"preexisting_path_reject_count\":%d,"
           "\"planted_symlink_reject_count\":%d,"
           "\"cross_task_open_reject_count\":%d,"
           "\"exclusive_create_accept_count\":%d,"
           "\"replacement_reject_count\":%d,"
           "\"bounds_enforced\":%d,"
           "\"finite\":true},"
           "\"fixtures\":{"
           "\"config_validation\":%s,"
           "\"exclusive_create\":%s,"
           "\"preexisting_path_rejected\":%s,"
           "\"planted_symlink_rejected\":%s,"
           "\"cross_task_open_rejected\":%s,"
           "\"replacement_rejected\":%s,"
           "\"trace_deterministic\":%s,"
           "\"journal_written\":%s,"
           "\"bounds_enforced\":%s},"
           "\"failures\":%d}\n",
           all_fixtures_ok() ? "true" : "false",
           g_cases_total, g_cases_passed, pct,
           g_preexisting_accept, g_symlink_accept, g_cross_task_accept,
           g_preexisting_reject, g_symlink_reject, g_cross_task_reject,
           g_created_ok, g_replaced_reject, g_bounds_enforced,
           g_cases_total > 0 ? "true" : "false",
           g_created_ok > 0 ? "true" : "false",
           g_preexisting_reject > 0 && g_preexisting_accept == 0 ? "true" : "false",
           g_symlink_reject > 0 && g_symlink_accept == 0 ? "true" : "false",
           g_cross_task_reject > 0 && g_cross_task_accept == 0 ? "true" : "false",
           g_replaced_reject > 0 ? "true" : "false",
           g_trace_deterministic > 0 ? "true" : "false",
           g_journal_written > 0 ? "true" : "false",
           g_bounds_enforced > 0 ? "true" : "false",
           g_checks_failed);
}

int main(int argc, char **argv)
{
    bool gate = (argc > 1 && strcmp(argv[1], "--gate") == 0);

    test_config_and_lifecycle();
    test_basic_create_and_bind();
    test_preexisting_path();
    test_planted_symlink();
    test_cross_task_open_and_replacement();
    test_invalid_names_and_bounds();
    test_auto_names_and_collisions();
    test_trace_determinism_and_journal();

    if (gate) {
        emit_gate_json();
        return all_fixtures_ok() ? 0 : 1;
    }

    printf("wubu_os_temp_create: %d/%d contract cases passed\n",
           g_cases_passed, g_cases_total);
    if (!all_fixtures_ok()) {
        fprintf(stderr, "wubu_os_temp_create: %d failed checks\n", g_checks_failed);
        return 1;
    }
    return 0;
}