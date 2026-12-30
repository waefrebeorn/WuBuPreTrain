/*
 * test_wubu_os_temp_create_bind.c -- Regression suite for same-name temp-file
 * rebinding after an external unlink, sticky record-capacity accounting, and
 * journal fidelity for maximum-length escaped task/name fields.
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

static int g_rebind_create_accepts = 0;
static int g_rebind_stale_owner_accepts = 0;
static int g_rebind_new_owner_accepts = 0;
static int g_rebind_new_owner_open_accepts = 0;
static int g_rebind_old_owner_open_accepts = 0;
static int g_capacity_reuse_accepts = 0;
static int g_capacity_overflow_accepts = 0;
static int g_special_file_open_accepts = 0;
static int g_journal_long_losses = 0;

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
            if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) {
                continue;
            }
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
    snprintf(buf, cap, "/tmp/wubuos_temp_create_bind_%ld_%s", (long)getpid(), tag);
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

static void base_cfg(WuBuOSTempCfg *cfg, const char *root)
{
    wubu_os_temp_default_cfg(cfg);
    snprintf(cfg->root_dir, sizeof(cfg->root_dir), "%s", root);
    snprintf(cfg->name_prefix, sizeof(cfg->name_prefix), "wubu-bind-");
}

static int read_fd_equals(int fd, const void *want, size_t want_len)
{
    unsigned char buf[64];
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

static void test_external_unlink_rebind(void)
{
    char root[WUBU_OS_TEMP_PATH_MAX];
    make_dir(root, sizeof(root), "rebind");
    WuBuOSTempCfg cfg;
    base_cfg(&cfg, root);
    WuBuOSTempCreator c;
    CHECK(wubu_os_temp_init(&c, &cfg) == WUBU_OS_TEMP_OK, "init ok");

    int fd = -1;
    WuBuOSTempDecision d;
    int rc = wubu_os_temp_create(&c, "task-a", "rebound.tmp", &fd, &d);
    CHECK(rc == WUBU_OS_TEMP_OK && fd >= 0, "task-a creates temp");
    if (fd >= 0) {
        CHECK(write(fd, "first", 5u) == 5, "write first generation");
        (void)close(fd);
    }

    char path[WUBU_OS_TEMP_PATH_MAX];
    join_path(path, sizeof(path), root, "rebound.tmp");
    CHECK(unlink(path) == 0, "external unlink removes first generation");

    fd = -1;
    rc = wubu_os_temp_create(&c, "task-b", "rebound.tmp", &fd, &d);
    CHECK(rc == WUBU_OS_TEMP_OK && fd >= 0, "task-b recreates same name");
    if (rc == WUBU_OS_TEMP_OK) g_rebind_create_accepts++;
    if (fd >= 0) {
        CHECK(write(fd, "second", 6u) == 6, "write second generation");
        (void)close(fd);
    }

    int stale = wubu_os_temp_bind_check(&c, "task-a", "rebound.tmp");
    int fresh = wubu_os_temp_bind_check(&c, "task-b", "rebound.tmp");
    CHECK(fresh == WUBU_OS_TEMP_OK, "new owner is bound to recreated name");
    if (fresh == WUBU_OS_TEMP_OK) g_rebind_new_owner_accepts++;
    CHECK(stale == WUBU_OS_TEMP_EDENIED, "old owner is no longer bound");
    if (stale == WUBU_OS_TEMP_OK) g_rebind_stale_owner_accepts++;

    fd = -1;
    rc = wubu_os_temp_open(&c, "task-b", "rebound.tmp", &fd, &d);
    CHECK(rc == WUBU_OS_TEMP_OK && fd >= 0, "new owner reopens recreated name");
    if (rc == WUBU_OS_TEMP_OK) g_rebind_new_owner_open_accepts++;
    if (fd >= 0) {
        CHECK(read_fd_equals(fd, "second", 6u), "reopened file is second generation");
        (void)close(fd);
    }

    fd = -1;
    rc = wubu_os_temp_open(&c, "task-a", "rebound.tmp", &fd, &d);
    CHECK(rc == WUBU_OS_TEMP_EDENIED && fd == -1, "old owner reopen denied");
    if (rc == WUBU_OS_TEMP_OK) g_rebind_old_owner_open_accepts++;

    WuBuOSTempStats s;
    wubu_os_temp_stats(&c, &s);
    CHECK(s.active_files == 1u, "rebind reuses one record slot");

    wubu_os_temp_destroy(&c);
    (void)rm_rf(root);
}

static void test_capacity_reuses_rebound_slot(void)
{
    char root[WUBU_OS_TEMP_PATH_MAX];
    make_dir(root, sizeof(root), "capacity");
    WuBuOSTempCfg cfg;
    base_cfg(&cfg, root);
    cfg.max_files = 1u;
    WuBuOSTempCreator c;
    CHECK(wubu_os_temp_init(&c, &cfg) == WUBU_OS_TEMP_OK, "init bounded creator");

    char path[WUBU_OS_TEMP_PATH_MAX];
    join_path(path, sizeof(path), root, "slot.tmp");
    int fd = -1;
    WuBuOSTempDecision d;
    for (uint32_t i = 0; i < 4u; i++) {
        char owner[32];
        snprintf(owner, sizeof(owner), "task-%u", (unsigned)i);
        int rc = wubu_os_temp_create(&c, owner, "slot.tmp", &fd, &d);
        CHECK(rc == WUBU_OS_TEMP_OK && fd >= 0, "recreated slot accepted at bound");
        if (rc == WUBU_OS_TEMP_OK) g_capacity_reuse_accepts++;
        if (fd >= 0) (void)close(fd);
        CHECK(wubu_os_temp_bind_check(&c, owner, "slot.tmp") == WUBU_OS_TEMP_OK,
             "latest creator owns the slot");
        CHECK(unlink(path) == 0, "remove slot for next generation");
    }

    int rc = wubu_os_temp_create(&c, "task-overflow", "slot.tmp", &fd, &d);
    CHECK(rc == WUBU_OS_TEMP_OK, "reuse still allowed after cycles");
    if (rc == WUBU_OS_TEMP_OK) g_capacity_reuse_accepts++;
    if (fd >= 0) (void)close(fd);

    fd = -1;
    rc = wubu_os_temp_create(&c, "task-overflow", "other.tmp", &fd, &d);
    CHECK(rc == WUBU_OS_TEMP_EBOUND && fd == -1, "distinct name still bounded");
    if (rc == WUBU_OS_TEMP_OK) g_capacity_overflow_accepts++;

    WuBuOSTempStats s;
    wubu_os_temp_stats(&c, &s);
    CHECK(s.active_files == 1u, "capacity never exceeds configured bound");

    wubu_os_temp_destroy(&c);
    (void)rm_rf(root);
}

static void test_special_file_replacement_denied(void)
{
    char root[WUBU_OS_TEMP_PATH_MAX];
    make_dir(root, sizeof(root), "special");
    WuBuOSTempCfg cfg;
    base_cfg(&cfg, root);
    WuBuOSTempCreator c;
    CHECK(wubu_os_temp_init(&c, &cfg) == WUBU_OS_TEMP_OK, "init ok");

    int fd = -1;
    WuBuOSTempDecision d;
    CHECK(wubu_os_temp_create(&c, "task-a", "fifo.tmp", &fd, &d) ==
         WUBU_OS_TEMP_OK && fd >= 0, "create tracked temp");
    if (fd >= 0) (void)close(fd);

    char path[WUBU_OS_TEMP_PATH_MAX];
    join_path(path, sizeof(path), root, "fifo.tmp");
    CHECK(unlink(path) == 0 && mkfifo(path, 0600) == 0, "replace with FIFO");

    fd = -1;
    int rc = wubu_os_temp_open(&c, "task-a", "fifo.tmp", &fd, &d);
    CHECK(rc == WUBU_OS_TEMP_EDENIED && fd == -1, "FIFO replacement refused");
    CHECK(d.reason == WUBU_OS_TEMP_REASON_REPLACED, "FIFO classified as replaced");
    if (rc == WUBU_OS_TEMP_OK) g_special_file_open_accepts++;

    struct stat st;
    CHECK(lstat(path, &st) == 0 && S_ISFIFO(st.st_mode), "FIFO left untouched");

    wubu_os_temp_destroy(&c);
    (void)rm_rf(root);
}

static void fill_control_bytes(char *buf, size_t len)
{
    memset(buf, 0x01, len);
    buf[len] = '\0';
}

static int count_lines(const char *path)
{
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;
    int lines = 0;
    char buf[4096];
    while (fgets(buf, sizeof(buf), fp) != NULL) {
        if (strchr(buf, '\n') != NULL) lines++;
    }
    (void)fclose(fp);
    return lines;
}

static void test_journal_long_escaped_fields(void)
{
    char root[WUBU_OS_TEMP_PATH_MAX];
    make_dir(root, sizeof(root), "journal");
    char journal[WUBU_OS_TEMP_PATH_MAX];
    join_path(journal, sizeof(journal), root, "decisions.ndjson");

    WuBuOSTempCfg cfg;
    base_cfg(&cfg, root);
    cfg.journal_enabled = true;
    snprintf(cfg.journal_path, sizeof(cfg.journal_path), "%s", journal);
    WuBuOSTempCreator c;
    CHECK(wubu_os_temp_init(&c, &cfg) == WUBU_OS_TEMP_OK, "init journaled creator");

    char task[WUBU_OS_TEMP_TASK_MAX];
    char name[WUBU_OS_TEMP_NAME_MAX];
    fill_control_bytes(task, WUBU_OS_TEMP_TASK_MAX - 1u);
    fill_control_bytes(name, WUBU_OS_TEMP_NAME_MAX - 1u);

    int fd = -1;
    WuBuOSTempDecision d;
    int rc = wubu_os_temp_create(&c, task, name, &fd, &d);
    CHECK(rc == WUBU_OS_TEMP_OK && fd >= 0, "valid long escaped fields create");
    if (fd >= 0) (void)close(fd);

    WuBuOSTempStats s;
    wubu_os_temp_stats(&c, &s);
    CHECK(s.journal_records == 1u && s.journal_write_failures == 0u,
         "long journal row is written without loss");

    int lines = count_lines(journal);
    CHECK(lines == 1, "journal contains the escaped decision line");
    if (lines != 1) g_journal_long_losses++;

    wubu_os_temp_destroy(&c);
    (void)rm_rf(root);
}

static bool all_ok(void)
{
    return g_cases_total > 0 && g_cases_passed == g_cases_total &&
           g_rebind_create_accepts == 1 &&
           g_rebind_stale_owner_accepts == 0 &&
           g_rebind_new_owner_accepts == 1 &&
           g_rebind_new_owner_open_accepts == 1 &&
           g_rebind_old_owner_open_accepts == 0 &&
           g_capacity_reuse_accepts == 5 &&
           g_capacity_overflow_accepts == 0 &&
           g_special_file_open_accepts == 0 &&
           g_journal_long_losses == 0;
}

static void emit_gate_json(void)
{
    printf("WUBU_OS_TEMP_CREATE_BIND_GATE_JSON {\"schema\":"
           "\"wubu.os_temp_create_bind_gate/1\",\"passed\":%s,\"metrics\":{"
           "\"contract_cases_total\":%d,\"contract_cases_passed\":%d,"
           "\"rebind_create_accept_count\":%d,"
           "\"rebind_stale_owner_accept_count\":%d,"
           "\"rebind_new_owner_accept_count\":%d,"
           "\"rebind_new_owner_open_accept_count\":%d,"
           "\"rebind_old_owner_open_accept_count\":%d,"
           "\"capacity_reuse_accept_count\":%d,"
           "\"capacity_overflow_accept_count\":%d,"
           "\"special_file_open_accept_count\":%d,"
           "\"journal_long_loss_count\":%d,\"failures\":%d}}\n",
           all_ok() ? "true" : "false",
           g_cases_total, g_cases_passed,
           g_rebind_create_accepts, g_rebind_stale_owner_accepts,
           g_rebind_new_owner_accepts, g_rebind_new_owner_open_accepts,
           g_rebind_old_owner_open_accepts, g_capacity_reuse_accepts,
           g_capacity_overflow_accepts, g_special_file_open_accepts,
           g_journal_long_losses, g_checks_failed);
}

int main(int argc, char **argv)
{
    bool gate = (argc > 1 && strcmp(argv[1], "--gate") == 0);

    test_external_unlink_rebind();
    test_capacity_reuses_rebound_slot();
    test_special_file_replacement_denied();
    test_journal_long_escaped_fields();

    if (gate) {
        emit_gate_json();
        return all_ok() ? 0 : 1;
    }
    printf("wubu_os_temp_create_bind: %d/%d contract cases passed\n",
           g_cases_passed, g_cases_total);
    return all_ok() ? 0 : 1;
}
