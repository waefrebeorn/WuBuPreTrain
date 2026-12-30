/*
 * test_wubu_os_audit_log_hardening.c -- Numeric regressions for the wubuos
 * audit log write path.
 *
 * The recorder is the trust root of the audit log, so its own writes must not
 * be redirectable by whoever can create entries in the recorder directory:
 *
 *   symlink_redirect  an append must not follow a symlink left at log_path
 *                     (the classic check-then-open race on a predictable path).
 *   tmp_clobber       the atomic anchor replace must not follow a symlink
 *                     planted at the predictable temporary anchor name.
 *   pin_detach        the head pin is captured when the log opens; reusing the
 *                     caller's expected_head_hash buffer must not change what
 *                     verification compares against.
 *
 * Every counter is printed; the process exits non-zero if any is non-zero.
 */
#define _XOPEN_SOURCE 700

#include "wubu_os_audit_log.h"

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", \
                             __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

static const char kSentinel[] = "WUBU-AUDIT-SENTINEL";

static void harden_config(WuBuOSAuditConfig *cfg, const char *rec_dir,
                          const char *agent_dir, const char *log_name,
                          const char *anchor_name)
{
    wubu_os_audit_default_config(cfg);
    for (size_t i = 0u; i < sizeof(cfg->authority_key); i++) {
        cfg->authority_key[i] = (uint8_t)(0x5Au + (unsigned)i * 7u);
    }
    cfg->has_authority_key = true;
    cfg->sync_on_write = false;
    cfg->max_records = 64u;
    snprintf(cfg->recorder_id, sizeof(cfg->recorder_id), "recorder");
    snprintf(cfg->agent_id, sizeof(cfg->agent_id), "agent");
    snprintf(cfg->principal, sizeof(cfg->principal), "principal");
    snprintf(cfg->agent_root, sizeof(cfg->agent_root), "%s", agent_dir);
    snprintf(cfg->log_path, sizeof(cfg->log_path), "%s/%s", rec_dir, log_name);
    snprintf(cfg->anchor_path, sizeof(cfg->anchor_path), "%s/%s", rec_dir,
             anchor_name);
}

static void make_event(WuBuOSAuditEvent *ev, uint64_t tick, uint64_t target)
{
    memset(ev, 0, sizeof(*ev));
    ev->tick = tick;
    ev->kind = 1u;
    ev->verdict = WUBU_OS_AUDIT_VERDICT_ALLOW;
    ev->target = target;
    snprintf(ev->tool, sizeof(ev->tool), "kv.fetch");
    snprintf(ev->detail, sizeof(ev->detail), "hardening probe");
}

static long file_size(const char *path)
{
    struct stat st;
    if (stat(path, &st) != 0) return -1;
    return (long)st.st_size;
}

static bool file_is_sentinel(const char *path)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    char buf[64];
    size_t n = fread(buf, 1u, sizeof(buf), fp);
    fclose(fp);
    return n == strlen(kSentinel) &&
           memcmp(buf, kSentinel, n) == 0;
}

/*
 * Probe: an append must not be redirected through a symlink left at the
 * configured log path.  The real artifact is moved aside and a link to it is
 * planted in its place; a recorder that opens by path (following the link)
 * silently writes into the moved file.
 */
static uint64_t probe_symlink_redirect(const char *top, uint64_t *probes)
{
    char rec_dir[WUBU_OS_AUDIT_PATH_MAX];
    char agent_dir[WUBU_OS_AUDIT_PATH_MAX];
    snprintf(rec_dir, sizeof(rec_dir), "%s/symrec", top);
    snprintf(agent_dir, sizeof(agent_dir), "%s/workspace", top);
    (void)mkdir(rec_dir, 0700);
    (void)mkdir(agent_dir, 0700);

    WuBuOSAuditConfig cfg;
    harden_config(&cfg, rec_dir, agent_dir, "sym.log", "sym.anchor");

    WuBuOSAuditLog log;
    memset(&log, 0, sizeof(log));
    uint64_t accepted = 0u;
    *probes = 0u;
    if (wubu_os_audit_init(&log, &cfg) != WUBU_OS_AUDIT_OK) return 0u;

    WuBuOSAuditEvent ev;
    make_event(&ev, 7u, 1u);
    if (wubu_os_audit_append(&log, &ev) != WUBU_OS_AUDIT_OK) {
        wubu_os_audit_destroy(&log);
        return 0u;
    }

    char victim[WUBU_OS_AUDIT_PATH_MAX + 64u];
    snprintf(victim, sizeof(victim), "%s/sym.victim", rec_dir);
    (void)unlink(victim);
    if (rename(cfg.log_path, victim) == 0 &&
        symlink("sym.victim", cfg.log_path) == 0) {
        long before = file_size(victim);
        make_event(&ev, 8u, 2u);
        *probes = 1u;
        int rc = wubu_os_audit_append(&log, &ev);
        long after = file_size(victim);
        if (rc == WUBU_OS_AUDIT_OK || after != before) accepted++;
    }
    wubu_os_audit_destroy(&log);
    return accepted;
}

/*
 * Probe: the recorder's atomic replace must not follow a symlink planted at
 * the temporary anchor name.  A recorder that opens the temp name with plain
 * O_CREAT|O_TRUNC overwrites whatever the link points at.
 */
static uint64_t probe_tmp_clobber(const char *top, uint64_t *probes)
{
    char rec_dir[WUBU_OS_AUDIT_PATH_MAX];
    char agent_dir[WUBU_OS_AUDIT_PATH_MAX];
    snprintf(rec_dir, sizeof(rec_dir), "%s/tmprec", top);
    snprintf(agent_dir, sizeof(agent_dir), "%s/workspace", top);
    (void)mkdir(rec_dir, 0700);
    (void)mkdir(agent_dir, 0700);

    WuBuOSAuditConfig cfg;
    harden_config(&cfg, rec_dir, agent_dir, "tmp.log", "tmp.anchor");

    char victim[WUBU_OS_AUDIT_PATH_MAX + 64u];
    snprintf(victim, sizeof(victim), "%s/tmp.victim", rec_dir);
    FILE *fp = fopen(victim, "wb");
    if (!fp) return 0u;
    fwrite(kSentinel, 1u, strlen(kSentinel), fp);
    fclose(fp);

    char link_path[WUBU_OS_AUDIT_PATH_MAX + 64u];
    snprintf(link_path, sizeof(link_path), "%s.tmp.%ld", cfg.anchor_path,
             (long)getpid());
    (void)unlink(link_path);
    if (symlink("tmp.victim", link_path) != 0) {
        (void)unlink(victim);
        return 0u;
    }

    WuBuOSAuditLog log;
    memset(&log, 0, sizeof(log));
    *probes = 1u;
    int rc = wubu_os_audit_init(&log, &cfg);
    uint64_t accepted = 0u;
    if (!file_is_sentinel(victim)) accepted++;
    CHECK(rc == WUBU_OS_AUDIT_OK, "init behind a temp symlink rc=%d", rc);
    if (rc == WUBU_OS_AUDIT_OK) wubu_os_audit_destroy(&log);

    (void)unlink(link_path);
    (void)unlink(victim);
    return accepted;
}

/*
 * Probe: the pinned head is captured at open time.  After the caller reuses
 * the buffer it passed as expected_head_hash, verification must still compare
 * against the head captured at init.
 */
static uint64_t probe_pin_detach(const char *top, uint64_t *probes)
{
    char rec_dir[WUBU_OS_AUDIT_PATH_MAX];
    char agent_dir[WUBU_OS_AUDIT_PATH_MAX];
    snprintf(rec_dir, sizeof(rec_dir), "%s/pinrec", top);
    snprintf(agent_dir, sizeof(agent_dir), "%s/workspace", top);
    (void)mkdir(rec_dir, 0700);
    (void)mkdir(agent_dir, 0700);

    WuBuOSAuditConfig cfg;
    harden_config(&cfg, rec_dir, agent_dir, "pin.log", "pin.anchor");

    WuBuOSAuditLog seed;
    memset(&seed, 0, sizeof(seed));
    if (wubu_os_audit_init(&seed, &cfg) != WUBU_OS_AUDIT_OK) return 0u;
    WuBuOSAuditEvent ev;
    make_event(&ev, 3u, 5u);
    if (wubu_os_audit_append(&seed, &ev) != WUBU_OS_AUDIT_OK) {
        wubu_os_audit_destroy(&seed);
        return 0u;
    }
    WuBuOSAuditInfo info;
    memset(&info, 0, sizeof(info));
    if (wubu_os_audit_verify(&seed, &info) != WUBU_OS_AUDIT_OK) {
        wubu_os_audit_destroy(&seed);
        return 0u;
    }
    wubu_os_audit_destroy(&seed);

    uint8_t *pin = (uint8_t *)malloc(WUBU_OS_AUDIT_SHA256_BYTES);
    if (!pin) return 0u;
    memcpy(pin, info.head_hash, WUBU_OS_AUDIT_SHA256_BYTES);

    WuBuOSAuditConfig pinned = cfg;
    pinned.pin_head = true;
    pinned.expected_head_hash = pin;
    pinned.expected_count = 1u;

    WuBuOSAuditLog log;
    memset(&log, 0, sizeof(log));
    if (wubu_os_audit_init(&log, &pinned) != WUBU_OS_AUDIT_OK) {
        free(pin);
        return 0u;
    }

    uint64_t rejected = 0u;
    *probes = 1u;
    memset(pin, 0xAA, WUBU_OS_AUDIT_SHA256_BYTES);
    WuBuOSAuditInfo again;
    memset(&again, 0, sizeof(again));
    if (wubu_os_audit_verify(&log, &again) != WUBU_OS_AUDIT_OK) rejected++;
    wubu_os_audit_destroy(&log);

    uint8_t wrong[WUBU_OS_AUDIT_SHA256_BYTES];
    memcpy(wrong, info.head_hash, sizeof(wrong));
    wrong[0] ^= 0xFFu;
    pinned.expected_head_hash = wrong;
    WuBuOSAuditLog bad;
    memset(&bad, 0, sizeof(bad));
    if (wubu_os_audit_init(&bad, &pinned) == WUBU_OS_AUDIT_OK) {
        wubu_os_audit_destroy(&bad);
        rejected++;
    }
    free(pin);
    return rejected;
}

static void cleanup_probe_dir(const char *top, const char *sub,
                              const char *names[], size_t count)
{
    char path[WUBU_OS_AUDIT_PATH_MAX + 64u];
    for (size_t i = 0u; i < count; i++) {
        snprintf(path, sizeof(path), "%s/%s/%s", top, sub, names[i]);
        (void)unlink(path);
    }
    snprintf(path, sizeof(path), "%s/%s", top, sub);
    (void)rmdir(path);
}

static void cleanup_top(const char *top)
{
    static const char *sym_files[] = {"sym.log", "sym.anchor", "sym.victim"};
    static const char *tmp_files[] = {"tmp.log", "tmp.anchor", "tmp.victim"};
    static const char *pin_files[] = {"pin.log", "pin.anchor"};
    char path[WUBU_OS_AUDIT_PATH_MAX + 64u];
    cleanup_probe_dir(top, "symrec", sym_files,
                      sizeof(sym_files) / sizeof(sym_files[0]));
    cleanup_probe_dir(top, "tmprec", tmp_files,
                      sizeof(tmp_files) / sizeof(tmp_files[0]));
    cleanup_probe_dir(top, "pinrec", pin_files,
                      sizeof(pin_files) / sizeof(pin_files[0]));
    snprintf(path, sizeof(path), "%s/workspace", top);
    (void)rmdir(path);
}

int main(void)
{
    char top[WUBU_OS_AUDIT_PATH_MAX];
    snprintf(top, sizeof(top), "/tmp/wubuos_audit_hardening_%ld",
             (long)getpid());
    (void)mkdir(top, 0700);

    uint64_t p1 = 0u, p2 = 0u, p3 = 0u;
    uint64_t symlink_redirect = probe_symlink_redirect(top, &p1);
    uint64_t tmp_clobber = probe_tmp_clobber(top, &p2);
    uint64_t pin_detach = probe_pin_detach(top, &p3);
    cleanup_top(top);
    (void)rmdir(top);

    printf("wubuos_audit_log_hardening: symlink_redirect_accept=%llu/%llu "
           "tmp_symlink_clobber_accept=%llu/%llu "
           "pin_detach_false_reject=%llu/%llu\n",
           (unsigned long long)symlink_redirect, (unsigned long long)p1,
           (unsigned long long)tmp_clobber, (unsigned long long)p2,
           (unsigned long long)pin_detach, (unsigned long long)p3);

    CHECK(p1 > 0u && symlink_redirect == 0u, "symlink redirect accepted");
    CHECK(p2 > 0u && tmp_clobber == 0u, "temp symlink clobbered a victim");
    CHECK(p3 > 0u && pin_detach == 0u, "pin aliased the caller buffer");
    printf("wubuos_audit_log_hardening tests: %d passed, %d failed\n",
           g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
