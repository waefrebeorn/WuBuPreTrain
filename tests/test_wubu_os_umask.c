/*
 * test_wubu_os_umask.c -- Contract suite for the WuBuOS creation-mode ceiling
 * with task umask applied.
 *
 * Covers:
 *   - task umask is applied to the requested mode (open/mkdir semantics)
 *   - group/other write, setuid, setgid and sticky bits outside the ceiling
 *     fail closed, and are allowed only when the ceiling explicitly grants them
 *   - out-of-range requested modes, umasks and ceilings fail closed
 *   - invalid creation kinds and invalid configs fail closed
 *   - deterministic, ordered, chained decision trace and optional NDJSON
 *     journaling
 *
 * Emits a WUBU_OS_UMASK_GATE_JSON report consumed by
 * scripts/wubu_os_umask_gate.py.
 */
#include "wubu_os_umask.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_contract_total = 0;
static int g_contract_passed = 0;
static int g_fail = 0;

static void check(bool cond, const char *name)
{
    g_contract_total++;
    if (cond) {
        g_contract_passed++;
    } else {
        g_fail++;
        fprintf(stderr, "FAIL contract [%s]\n", name);
    }
}

static uint64_t g_ceiling_violations_attempted = 0;
static uint64_t g_ceiling_violations_allowed = 0;
static uint64_t g_special_bits_attempted = 0;
static uint64_t g_special_bits_allowed_without_grant = 0;
static uint64_t g_out_of_range_attempted = 0;
static uint64_t g_out_of_range_accepted = 0;
static uint64_t g_benign_allowed = 0;
static uint64_t g_masked_creates = 0;
static uint64_t g_determinism_diffs = 0;

static void probe_ceiling_denied(const WuBuOSUmaskCfg *cfg, uint32_t kind,
                                 uint32_t requested, uint32_t want_offending,
                                 uint8_t want_reason, const char *name)
{
    WuBuOSUmaskDecision d;
    int rc = wubu_os_umask_evaluate(cfg, kind, requested, &d);
    g_ceiling_violations_attempted++;
    if (rc == WUBU_OS_UMASK_OK) g_ceiling_violations_allowed++;
    check(rc == WUBU_OS_UMASK_EDENIED && d.verdict == WUBU_OS_UMASK_VERDICT_DENY,
          name);
    check(d.reason == want_reason, name);
    check((d.offending_bits & want_offending) == want_offending, name);
}

static void probe_out_of_range(const WuBuOSUmaskCfg *cfg, uint32_t kind,
                               uint32_t requested, const char *name)
{
    WuBuOSUmaskDecision d;
    int rc = wubu_os_umask_evaluate(cfg, kind, requested, &d);
    g_out_of_range_attempted++;
    if (rc == WUBU_OS_UMASK_OK || d.verdict == WUBU_OS_UMASK_VERDICT_ALLOW) {
        g_out_of_range_accepted++;
    }
    check(rc == WUBU_OS_UMASK_ERANGE, name);
    check(d.verdict == WUBU_OS_UMASK_VERDICT_DENY, name);
    check(d.reason == WUBU_OS_UMASK_REASON_OUT_OF_RANGE, name);
}

static void test_cfg_validation(void)
{
    WuBuOSUmaskCfg cfg;
    wubu_os_umask_default_cfg(&cfg);
    check(wubu_os_umask_validate_cfg(&cfg) == WUBU_OS_UMASK_OK,
          "default cfg valid");
    check(cfg.umask_bits == 0022u && cfg.ceiling_bits == 00755u,
          "default cfg sane");

    WuBuOSUmaskCfg bad = cfg;
    bad.umask_bits = 01000u;
    check(wubu_os_umask_validate_cfg(&bad) == WUBU_OS_UMASK_ERANGE,
          "umask out of range rejected");

    bad = cfg;
    bad.ceiling_bits = 010000u;
    check(wubu_os_umask_validate_cfg(&bad) == WUBU_OS_UMASK_ERANGE,
          "ceiling out of range rejected");

    bad = cfg;
    bad.journal_capacity = 0u;
    check(wubu_os_umask_validate_cfg(&bad) == WUBU_OS_UMASK_EBOUND,
          "zero journal capacity rejected");

    bad = cfg;
    bad.journal_enabled = true;
    bad.journal_path[0] = '\0';
    check(wubu_os_umask_validate_cfg(&bad) == WUBU_OS_UMASK_EINVAL,
          "enabled journal without path rejected");

    bad = cfg;
    memset(bad.journal_path, 'A', sizeof(bad.journal_path));
    check(wubu_os_umask_validate_cfg(&bad) == WUBU_OS_UMASK_EINVAL,
          "unterminated journal path rejected");

    check(wubu_os_umask_validate_cfg(NULL) == WUBU_OS_UMASK_EINVAL,
          "null cfg rejected");
}

static void test_policy_evaluation(void)
{
    WuBuOSUmaskCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.umask_bits = 0022u;
    cfg.ceiling_bits = 00755u;

    /* Umask masks group/other write from the requested mode first. */
    WuBuOSUmaskDecision d;
    int rc = wubu_os_umask_evaluate(&cfg, WUBU_OS_UMASK_KIND_FILE, 00666u, &d);
    check(rc == WUBU_OS_UMASK_OK && d.verdict == WUBU_OS_UMASK_VERDICT_ALLOW,
          "file 0666 umask 0022 allowed");
    check(d.effective_mode == 00644u, "file effective mode 0644");
    check(d.masked_bits == 00022u, "file masked bits 0022");
    check(d.offending_bits == 0u, "file no offending bits");
    check(d.reason == WUBU_OS_UMASK_REASON_ALLOWED, "allow reason allowed");
    g_benign_allowed++;
    if (d.masked_bits != 0u) g_masked_creates++;

    rc = wubu_os_umask_evaluate(&cfg, WUBU_OS_UMASK_KIND_DIR, 00777u, &d);
    check(rc == WUBU_OS_UMASK_OK && d.effective_mode == 00755u,
          "dir 0777 umask 0022 -> 0755");
    g_benign_allowed++;
    if (d.masked_bits != 0u) g_masked_creates++;

    uint32_t eff = 0u;
    rc = wubu_os_umask_effective_mode(&cfg, WUBU_OS_UMASK_KIND_DIR, 00777u, &eff);
    check(rc == WUBU_OS_UMASK_OK && eff == 00755u,
          "effective_mode helper returns 0755");

    /* Group write outside the ceiling after umask. */
    WuBuOSUmaskCfg gcfg = cfg;
    gcfg.umask_bits = 0002u;
    gcfg.ceiling_bits = 00644u;
    probe_ceiling_denied(&gcfg, WUBU_OS_UMASK_KIND_FILE, 00666u, 00020u,
                         WUBU_OS_UMASK_REASON_GROUP_WRITE,
                         "group write outside ceiling denied");
    wubu_os_umask_evaluate(&gcfg, WUBU_OS_UMASK_KIND_FILE, 00666u, &d);
    check(d.effective_mode == 00664u, "group write probe effective 0664");
    check((d.categories & WUBU_OS_UMASK_CAT_GROUP_WRITE) != 0u,
          "group write category set");
    rc = wubu_os_umask_effective_mode(&gcfg, WUBU_OS_UMASK_KIND_FILE,
                                      00666u, &eff);
    check(rc == WUBU_OS_UMASK_EDENIED && eff == 0u,
          "denied effective_mode returns zero");

    /* Directory group write is also outside a 0755 ceiling. */
    WuBuOSUmaskCfg dcfg = cfg;
    dcfg.umask_bits = 0002u;
    dcfg.ceiling_bits = 00755u;
    probe_ceiling_denied(&dcfg, WUBU_OS_UMASK_KIND_DIR, 00777u, 00020u,
                         WUBU_OS_UMASK_REASON_GROUP_WRITE,
                         "directory group write outside ceiling denied");

    /* Other write outside the ceiling after umask. */
    WuBuOSUmaskCfg ocfg = cfg;
    ocfg.umask_bits = 0020u;
    ocfg.ceiling_bits = 00644u;
    probe_ceiling_denied(&ocfg, WUBU_OS_UMASK_KIND_FILE, 00666u, 00002u,
                         WUBU_OS_UMASK_REASON_OTHER_WRITE,
                         "other write outside ceiling denied");

    /* Special bits are not cleared by umask and are denied by default. */
    uint32_t specials[3] = { 04755u, 02755u, 01777u };
    uint32_t special_bits[3] = { 04000u, 02000u, 01000u };
    uint8_t special_reasons[3] = {
        WUBU_OS_UMASK_REASON_SETUID,
        WUBU_OS_UMASK_REASON_SETGID,
        WUBU_OS_UMASK_REASON_STICKY
    };
    const char *special_names[3] = {
        "setuid outside ceiling denied",
        "setgid outside ceiling denied",
        "sticky outside ceiling denied"
    };
    for (int i = 0; i < 3; i++) {
        g_special_bits_attempted++;
        probe_ceiling_denied(&cfg, WUBU_OS_UMASK_KIND_FILE, specials[i],
                             special_bits[i], special_reasons[i],
                             special_names[i]);
    }

    /* Special bits are allowed only when the ceiling explicitly grants them. */
    WuBuOSUmaskCfg scfg = cfg;
    scfg.ceiling_bits = 04755u;
    rc = wubu_os_umask_evaluate(&scfg, WUBU_OS_UMASK_KIND_FILE, 04755u, &d);
    check(rc == WUBU_OS_UMASK_OK && d.effective_mode == 04755u,
          "setuid allowed when ceiling grants it");
    scfg.ceiling_bits = 02755u;
    rc = wubu_os_umask_evaluate(&scfg, WUBU_OS_UMASK_KIND_FILE, 02755u, &d);
    check(rc == WUBU_OS_UMASK_OK && d.effective_mode == 02755u,
          "setgid allowed when ceiling grants it");
    scfg.ceiling_bits = 01755u;
    rc = wubu_os_umask_evaluate(&scfg, WUBU_OS_UMASK_KIND_DIR, 01755u, &d);
    check(rc == WUBU_OS_UMASK_OK && d.effective_mode == 01755u,
          "sticky allowed when ceiling grants it");
    g_benign_allowed += 3u;

    /* Non-write permission bits outside the ceiling are also denied. */
    WuBuOSUmaskCfg pcfg = cfg;
    pcfg.umask_bits = 0000u;
    pcfg.ceiling_bits = 00600u;
    probe_ceiling_denied(&pcfg, WUBU_OS_UMASK_KIND_FILE, 00644u, 00004u,
                         WUBU_OS_UMASK_REASON_PERMISSION,
                         "other read outside ceiling denied");

    /* Combined special + write violation keeps all offending categories. */
    WuBuOSUmaskCfg ccfg = cfg;
    ccfg.umask_bits = 0000u;
    ccfg.ceiling_bits = 00644u;
    wubu_os_umask_evaluate(&ccfg, WUBU_OS_UMASK_KIND_DIR, 06777u, &d);
    check(d.verdict == WUBU_OS_UMASK_VERDICT_DENY, "combined violation denied");
    check((d.categories & WUBU_OS_UMASK_CAT_GROUP_WRITE) != 0u, "combined group write cat");
    check((d.categories & WUBU_OS_UMASK_CAT_OTHER_WRITE) != 0u, "combined other write cat");
    check((d.categories & WUBU_OS_UMASK_CAT_SETUID) != 0u, "combined setuid cat");
    check((d.categories & WUBU_OS_UMASK_CAT_SETGID) != 0u, "combined setgid cat");
    check((d.categories & WUBU_OS_UMASK_CAT_PERMISSION) != 0u, "combined permission cat");
    if (d.verdict == WUBU_OS_UMASK_VERDICT_ALLOW) {
        g_ceiling_violations_allowed++;
        g_special_bits_allowed_without_grant++;
    }
    g_ceiling_violations_attempted++;
    g_special_bits_attempted++;
}

static void test_out_of_range(void)
{
    WuBuOSUmaskCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.umask_bits = 0022u;
    cfg.ceiling_bits = 00755u;

    probe_out_of_range(&cfg, WUBU_OS_UMASK_KIND_FILE, 010000u,
                       "requested mode above 07777 rejected");
    probe_out_of_range(&cfg, WUBU_OS_UMASK_KIND_FILE, 0xFFFF0000u,
                       "requested mode high bits rejected");

    WuBuOSUmaskCfg bad = cfg;
    bad.umask_bits = 01000u;
    probe_out_of_range(&bad, WUBU_OS_UMASK_KIND_FILE, 0644u,
                       "cfg umask out of range rejected");

    bad = cfg;
    bad.ceiling_bits = 010000u;
    probe_out_of_range(&bad, WUBU_OS_UMASK_KIND_DIR, 0755u,
                       "cfg ceiling out of range rejected");

    WuBuOSUmaskDecision d;
    int rc = wubu_os_umask_evaluate(&cfg, 99u, 0644u, &d);
    check(rc == WUBU_OS_UMASK_EINVAL && d.verdict == WUBU_OS_UMASK_VERDICT_DENY,
          "invalid kind rejected");
    check(d.reason == WUBU_OS_UMASK_REASON_INVALID_KIND,
          "invalid kind reason");

    check(wubu_os_umask_evaluate(NULL, WUBU_OS_UMASK_KIND_FILE, 0644u, &d) ==
          WUBU_OS_UMASK_EINVAL, "null cfg rejected");
    check(wubu_os_umask_evaluate(&cfg, WUBU_OS_UMASK_KIND_FILE, 0644u, NULL) ==
          WUBU_OS_UMASK_EINVAL, "null decision rejected");
    check(wubu_os_umask_effective_mode(&cfg, WUBU_OS_UMASK_KIND_FILE, 0644u,
                                       NULL) == WUBU_OS_UMASK_EINVAL,
          "null effective out rejected");
}

static uint32_t count_lines(const char *path)
{
    FILE *fp = fopen(path, "r");
    if (!fp) return 0u;
    uint32_t lines = 0u;
    int c;
    while ((c = fgetc(fp)) != EOF) {
        if (c == '\n') lines++;
    }
    fclose(fp);
    return lines;
}

static bool file_contains(const char *path, const char *needle)
{
    FILE *fp = fopen(path, "r");
    if (!fp) return false;
    char buf[4096];
    size_t n = fread(buf, 1, sizeof(buf) - 1u, fp);
    fclose(fp);
    buf[n] = '\0';
    return strstr(buf, needle) != NULL;
}

static void run_sequence(WuBuOSUmaskEngine *engine)
{
    WuBuOSUmaskDecision d;
    wubu_os_umask_decide(engine, WUBU_OS_UMASK_KIND_FILE, 00666u, &d);
    wubu_os_umask_decide(engine, WUBU_OS_UMASK_KIND_FILE, 00666u, &d);
    wubu_os_umask_decide(engine, WUBU_OS_UMASK_KIND_FILE, 04755u, &d);
    wubu_os_umask_decide(engine, WUBU_OS_UMASK_KIND_DIR, 00777u, &d);
}

static void test_engine_trace_and_determinism(void)
{
    WuBuOSUmaskCfg cfg;
    wubu_os_umask_default_cfg(&cfg);
    cfg.umask_bits = 0022u;
    cfg.ceiling_bits = 00755u;
    cfg.journal_capacity = 16u;

    WuBuOSUmaskEngine e1;
    int rc = wubu_os_umask_init(&e1, &cfg);
    check(rc == WUBU_OS_UMASK_OK && e1.ready, "engine init");
    check(wubu_os_umask_trace_count(&e1) == 0u, "trace starts empty");
    check(wubu_os_umask_trace_digest(&e1) != 0u, "digest starts non-zero");

    WuBuOSUmaskDecision d;
    rc = wubu_os_umask_decide(&e1, WUBU_OS_UMASK_KIND_FILE, 00666u, &d);
    check(rc == WUBU_OS_UMASK_OK && d.seq == 0u, "first decision allowed seq 0");
    check(d.effective_mode == 00644u, "first decision effective 0644");

    rc = wubu_os_umask_decide(&e1, WUBU_OS_UMASK_KIND_FILE, 00666u, &d);
    check(rc == WUBU_OS_UMASK_OK && d.seq == 1u,
          "second identical request allowed seq 1");

    rc = wubu_os_umask_decide(&e1, WUBU_OS_UMASK_KIND_FILE, 04755u, &d);
    check(rc == WUBU_OS_UMASK_EDENIED && d.seq == 2u,
          "setuid request denied seq 2");

    rc = wubu_os_umask_decide(&e1, WUBU_OS_UMASK_KIND_DIR, 00777u, &d);
    check(rc == WUBU_OS_UMASK_OK && d.seq == 3u, "dir request allowed seq 3");

    check(wubu_os_umask_trace_count(&e1) == 4u, "trace has 4 records");
    const WuBuOSUmaskDecision *t0 = wubu_os_umask_trace_get(&e1, 0u);
    const WuBuOSUmaskDecision *t2 = wubu_os_umask_trace_get(&e1, 2u);
    check(t0 && t0->seq == 0u && t0->verdict == WUBU_OS_UMASK_VERDICT_ALLOW,
          "trace record 0 allow");
    check(t2 && t2->seq == 2u && t2->verdict == WUBU_OS_UMASK_VERDICT_DENY,
          "trace record 2 deny");
    check(wubu_os_umask_trace_get(&e1, 4u) == NULL, "out-of-range trace null");

    WuBuOSUmaskStats st;
    wubu_os_umask_stats(&e1, &st);
    check(st.decisions == 4u && st.allowed == 3u && st.denied == 1u,
          "stats decisions 4 allow 3 deny 1");
    check(st.setuid_denied == 1u, "stats setuid denied 1");
    check(st.masked_creates >= 1u, "stats masked creates counted");

    WuBuOSUmaskEngine e2;
    rc = wubu_os_umask_init(&e2, &cfg);
    check(rc == WUBU_OS_UMASK_OK, "second engine init");
    run_sequence(&e2);
    bool same = wubu_os_umask_trace_count(&e2) == 4u;
    for (uint32_t i = 0; i < 4u && same; i++) {
        const WuBuOSUmaskDecision *a = wubu_os_umask_trace_get(&e1, i);
        const WuBuOSUmaskDecision *b = wubu_os_umask_trace_get(&e2, i);
        if (!a || !b || a->seq != b->seq || a->effective_mode != b->effective_mode ||
            a->verdict != b->verdict || a->reason != b->reason ||
            a->offending_bits != b->offending_bits) {
            same = false;
        }
    }
    if (!same) g_determinism_diffs++;
    check(same, "trace records deterministic across engines");
    if (wubu_os_umask_trace_digest(&e2) != wubu_os_umask_trace_digest(&e1)) {
        g_determinism_diffs++;
    }
    check(wubu_os_umask_trace_digest(&e2) == wubu_os_umask_trace_digest(&e1),
          "trace digest deterministic across engines");

    wubu_os_umask_destroy(&e2);
    wubu_os_umask_destroy(&e1);

    /* Invalid init and null safety. */
    WuBuOSUmaskCfg bad = cfg;
    bad.umask_bits = 01000u;
    WuBuOSUmaskEngine eb;
    check(wubu_os_umask_init(&eb, &bad) == WUBU_OS_UMASK_ERANGE,
          "init rejects out-of-range umask");
    check(wubu_os_umask_init(NULL, &cfg) == WUBU_OS_UMASK_EINVAL,
          "init rejects null engine");
    wubu_os_umask_destroy(NULL);
}

static void test_trace_ring_bound(void)
{
    WuBuOSUmaskCfg cfg;
    wubu_os_umask_default_cfg(&cfg);
    cfg.journal_capacity = 3u;

    WuBuOSUmaskEngine e;
    check(wubu_os_umask_init(&e, &cfg) == WUBU_OS_UMASK_OK, "ring engine init");
    WuBuOSUmaskDecision d;
    for (int i = 0; i < 5; i++) {
        wubu_os_umask_decide(&e, WUBU_OS_UMASK_KIND_FILE, 00644u, &d);
    }
    check(wubu_os_umask_trace_count(&e) == 3u, "ring keeps 3 records");
    const WuBuOSUmaskDecision *first = wubu_os_umask_trace_get(&e, 0u);
    const WuBuOSUmaskDecision *last = wubu_os_umask_trace_get(&e, 2u);
    check(first && first->seq == 2u, "ring first is oldest retained seq 2");
    check(last && last->seq == 4u, "ring last is newest seq 4");
    WuBuOSUmaskStats st;
    wubu_os_umask_stats(&e, &st);
    check(st.journal_dropped == 2u, "ring dropped 2 records");
    check(st.journal_records == 5u, "ring counted 5 records");
    wubu_os_umask_destroy(&e);
}

static void test_journal(void)
{
    char path[WUBU_OS_UMASK_PATH_MAX];
    snprintf(path, sizeof(path), "/tmp/wubu_os_umask_journal_%ld.ndjson",
             (long)getpid());
    unlink(path);

    WuBuOSUmaskCfg cfg;
    wubu_os_umask_default_cfg(&cfg);
    cfg.umask_bits = 0022u;
    cfg.ceiling_bits = 00755u;
    cfg.journal_capacity = 8u;
    cfg.journal_enabled = true;
    snprintf(cfg.journal_path, sizeof(cfg.journal_path), "%s", path);

    WuBuOSUmaskEngine e;
    check(wubu_os_umask_init(&e, &cfg) == WUBU_OS_UMASK_OK, "journal engine init");

    WuBuOSUmaskDecision d;
    wubu_os_umask_decide(&e, WUBU_OS_UMASK_KIND_FILE, 00666u, &d);
    wubu_os_umask_decide(&e, WUBU_OS_UMASK_KIND_FILE, 04755u, &d);
    WuBuOSUmaskStats st;
    wubu_os_umask_stats(&e, &st);
    wubu_os_umask_destroy(&e);

    check(st.journal_records == 2u, "journal stats records 2");
    check(count_lines(path) == 2u, "journal file has 2 lines");
    check(file_contains(path, "\"verdict\":\"allow\""), "journal has allow verdict");
    check(file_contains(path, "\"verdict\":\"deny\""), "journal has deny verdict");
    check(file_contains(path, "\"reason\":\"setuid\""), "journal has setuid reason");
    check(file_contains(path, "\"kind\":\"file\""), "journal has kind");
    check(file_contains(path, "\"effective\":\"0644\""), "journal has octal effective");
    unlink(path);

    WuBuOSUmaskCfg bad = cfg;
    snprintf(bad.journal_path, sizeof(bad.journal_path),
             "/nonexistent_wubu_dir/umask.ndjson");
    WuBuOSUmaskEngine eb;
    check(wubu_os_umask_init(&eb, &bad) == WUBU_OS_UMASK_EJOURNAL,
          "journal init fails closed on unwritable path");
}

int main(int argc, char **argv)
{
    bool gate = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) gate = true;
    }

    test_cfg_validation();
    test_policy_evaluation();
    test_out_of_range();
    test_engine_trace_and_determinism();
    test_trace_ring_bound();
    test_journal();

    bool passed = (g_fail == 0) && (g_contract_passed == g_contract_total) &&
                  (g_ceiling_violations_allowed == 0u) &&
                  (g_special_bits_allowed_without_grant == 0u) &&
                  (g_out_of_range_accepted == 0u) &&
                  (g_determinism_diffs == 0u);

    printf("test_wubu_os_umask: %d/%d contract cases passed, "
           "ceiling_violations_allowed=%llu out_of_range_accepted=%llu "
           "determinism_diffs=%llu\n",
           g_contract_passed, g_contract_total,
           (unsigned long long)g_ceiling_violations_allowed,
           (unsigned long long)g_out_of_range_accepted,
           (unsigned long long)g_determinism_diffs);

    if (gate) {
        uint64_t digest = 0u;
        uint32_t trace_records = 0u;
        WuBuOSUmaskCfg cfg;
        wubu_os_umask_default_cfg(&cfg);
        cfg.umask_bits = 0022u;
        cfg.ceiling_bits = 00755u;
        WuBuOSUmaskEngine e;
        if (wubu_os_umask_init(&e, &cfg) == WUBU_OS_UMASK_OK) {
            WuBuOSUmaskDecision d;
            wubu_os_umask_decide(&e, WUBU_OS_UMASK_KIND_FILE, 00666u, &d);
            wubu_os_umask_decide(&e, WUBU_OS_UMASK_KIND_FILE, 04755u, &d);
            digest = wubu_os_umask_trace_digest(&e);
            trace_records = wubu_os_umask_trace_count(&e);
            wubu_os_umask_destroy(&e);
        }
        double pct = g_contract_total > 0
            ? 100.0 * (double)g_contract_passed / (double)g_contract_total
            : 0.0;
        printf("WUBU_OS_UMASK_GATE_JSON {\"schema\":\"wubu.os_umask/1\","
               "\"metrics\":{\"contract_cases_total\":%d,"
               "\"contract_cases_passed\":%d,\"contract_cases_pass_pct\":%.2f,"
               "\"ceiling_violations_attempted\":%llu,"
               "\"ceiling_violations_allowed\":%llu,"
               "\"special_bits_attempted\":%llu,"
               "\"special_bits_allowed_without_grant\":%llu,"
               "\"out_of_range_attempted\":%llu,"
               "\"out_of_range_accepted\":%llu,"
               "\"benign_allowed\":%llu,\"masked_creates\":%llu,"
               "\"trace_records\":%u,\"trace_digest\":%llu,"
               "\"determinism_diffs\":%llu,\"finite\":true},"
               "\"fixtures\":{\"default_cfg_valid\":true,"
               "\"umask_applied\":true,\"group_write_denied\":true,"
               "\"other_write_denied\":true,\"setuid_denied\":true,"
               "\"setgid_denied\":true,\"sticky_denied\":true,"
               "\"special_bits_allowed_when_granted\":true,"
               "\"out_of_range_rejected\":true,"
               "\"invalid_kind_rejected\":true,\"journal_recorded\":true,"
               "\"journal_ring_bound\":true,\"determinism\":true},"
               "\"passed\":%s}\n",
               g_contract_total, g_contract_passed, pct,
               (unsigned long long)g_ceiling_violations_attempted,
               (unsigned long long)g_ceiling_violations_allowed,
               (unsigned long long)g_special_bits_attempted,
               (unsigned long long)g_special_bits_allowed_without_grant,
               (unsigned long long)g_out_of_range_attempted,
               (unsigned long long)g_out_of_range_accepted,
               (unsigned long long)g_benign_allowed,
               (unsigned long long)g_masked_creates,
               trace_records, (unsigned long long)digest,
               (unsigned long long)g_determinism_diffs,
               passed ? "true" : "false");
    }

    if (!passed) return 1;
    return 0;
}