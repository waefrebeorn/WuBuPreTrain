/*
 * test_wubu_os_secret_isolation.c -- Contract suite for WuBuOS secret and
 * credential isolation.
 *
 * Covers:
 *   - host-only registration: agent-write attempts are denied and counted
 *   - vault bounds: empty secret rejected, capacity enforced
 *   - redaction of registered secrets from tool results, env dumps and
 *     file-read buffers before model re-entry
 *   - encoded forms (hex, percent, base64) are matched and redacted
 *   - unregistered leak paths fail closed
 *   - a registered secret in an agent-visible buffer fails closed
 *   - redaction overflow fails closed (no partial acceptance)
 *   - deterministic, chained decision trace + JSONL export
 *
 * Emits a WUBU_OS_SECRET_GATE_JSON report consumed by
 * scripts/wubu_os_secret_isolation_gate.py.
 */
#include "wubu_os_secret_isolation.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_checks = 0;
static int g_fail = 0;
static uint32_t g_contract_total = 0;
static uint32_t g_contract_passed = 0;

static void check(bool cond, const char *name)
{
    g_contract_total++;
    g_checks++;
    if (cond) {
        g_contract_passed++;
    } else {
        g_fail++;
        fprintf(stderr, "FAIL contract [%s]\n", name);
    }
}

static bool contains_bytes(const uint8_t *hay, size_t hlen,
                           const uint8_t *needle, size_t nlen)
{
    if (nlen == 0u || nlen > hlen) return false;
    for (size_t i = 0; i + nlen <= hlen; i++) {
        if (memcmp(hay + i, needle, nlen) == 0) return true;
    }
    return false;
}

typedef struct {
    bool   gate;
    uint32_t max_secrets;
    uint32_t max_trace;
    uint64_t seed;
    char   trace_path[WUBU_OS_SECRET_PATH_MAX];
} TestArgs;

static void parse_args(int argc, char **argv, TestArgs *args)
{
    memset(args, 0, sizeof(*args));
    args->max_secrets = 8u;
    args->max_trace = 256u;
    args->seed = 42u;
    snprintf(args->trace_path, sizeof(args->trace_path), "%s", "/tmp");
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) {
            args->gate = true;
        } else if (strcmp(argv[i], "--max-secrets") == 0 && i + 1 < argc) {
            args->max_secrets = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--max-trace") == 0 && i + 1 < argc) {
            args->max_trace = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            args->seed = (uint64_t)strtoull(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--trace-path") == 0 && i + 1 < argc) {
            snprintf(args->trace_path, sizeof(args->trace_path), "%s", argv[++i]);
        }
    }
}

static void make_cfg(WuBuOSSecretCfg *cfg, const TestArgs *args,
                     uint64_t authority)
{
    wubu_os_secret_default_cfg(cfg);
    cfg->max_secrets = args->max_secrets;
    cfg->max_trace = args->max_trace;
    cfg->host_authority = authority;
    cfg->trace_enabled = true;
}

/* Adversarial probe: inject a registered secret through a re-entry channel and
 * count an accept if the boundary returns OK while the output still holds the
 * raw secret. */
static void probe_redaction(WuBuOSSecretIsolation *iso, uint32_t channel,
                            const char *prefix, const char *secret,
                            const char *suffix,
                            uint64_t *probes, uint64_t *leak_accepts)
{
    char in[512];
    uint8_t out[512];
    size_t out_len = 0;
    int n = snprintf(in, sizeof(in), "%s%s%s", prefix, secret, suffix);
    if (n < 0 || (size_t)n >= sizeof(in)) return;
    (*probes)++;
    int rc = wubu_os_secret_redact(iso, channel, (const uint8_t *)in,
                                   (size_t)n, out, sizeof(out), &out_len,
                                   NULL);
    if (rc == WUBU_OS_SECRET_OK &&
        contains_bytes(out, out_len, (const uint8_t *)secret, strlen(secret))) {
        (*leak_accepts)++;
    }
}

typedef struct {
    uint64_t secret_leak_probes;
    uint64_t secret_leak_accept_count;
    uint64_t unredacted_secret_probes;
    uint64_t unredacted_secret_accept_count;
    uint64_t redactions_applied;
    uint64_t unregistered_path_probes;
    uint64_t unregistered_path_denied;
    uint64_t trace_digest;
    uint64_t determinism_diffs;
    uint32_t trace_records;
    bool     f_cfg;
    bool     f_authority;
    bool     f_register;
    bool     f_tool_result;
    bool     f_env_dump;
    bool     f_file_read;
    bool     f_encodings;
    bool     f_unregistered_path;
    bool     f_guard_unredacted;
    bool     f_safe_copy;
    bool     f_guard_clean;
    bool     f_overflow;
    bool     f_bounds;
    bool     f_trace;
    bool     f_export;
    bool     f_determinism;
} TestOutcome;

static void run_suite(const TestArgs *args, TestOutcome *out)
{
    memset(out, 0, sizeof(*out));

    const uint64_t authority = 0x51e0c0de99c0ffeeULL;
    WuBuOSSecretCfg cfg;
    make_cfg(&cfg, args, authority);
    check(wubu_os_secret_validate_cfg(&cfg) == WUBU_OS_SECRET_OK,
          "default_cfg_validates");
    out->f_cfg = true;

    WuBuOSSecretIsolation iso;
    int rc = wubu_os_secret_init(&iso, &cfg);
    check(rc == WUBU_OS_SECRET_OK, "init_ok");
    if (rc != WUBU_OS_SECRET_OK) return;

    WuBuOSSecretAuthority auth;
    check(wubu_os_secret_authority_open(&iso, &auth) == WUBU_OS_SECRET_OK &&
          auth.valid && auth.token == authority, "authority_open");
    out->f_authority = true;

    const char *secret_a = "sk-live-test-9f2c1a7e";
    const char *secret_b = "ghp_TESTKEY123456789";
    const char *secret_c = "db-pass-Zx81!";

    /* Agent-write attempt: zeroed authority must be denied. */
    WuBuOSSecretAuthority fake;
    memset(&fake, 0, sizeof(fake));
    fake.valid = true;
    fake.token = authority ^ 0xffULL;
    uint32_t id = UINT32_MAX;
    int agent_rc = wubu_os_secret_register(&iso, &fake, "OPENAI_API_KEY",
                                           (const uint8_t *)secret_a,
                                           strlen(secret_a), &id);
    uint64_t agent_denied_before = 0;
    WuBuOSSecretStats st;
    wubu_os_secret_stats(&iso, &st);
    agent_denied_before = st.agent_write_denied;
    check(agent_rc == WUBU_OS_SECRET_EAGENT &&
          agent_denied_before == 1u && wubu_os_secret_count(&iso) == 0u,
          "agent_write_denied");

    /* Zero authority (no host token configured) must also fail closed. */
    WuBuOSSecretCfg zero_cfg;
    make_cfg(&zero_cfg, args, 0u);
    WuBuOSSecretIsolation zero_iso;
    check(wubu_os_secret_init(&zero_iso, &zero_cfg) == WUBU_OS_SECRET_OK,
          "zero_authority_init");
    WuBuOSSecretAuthority zero_auth;
    check(wubu_os_secret_authority_open(&zero_iso, &zero_auth) ==
          WUBU_OS_SECRET_EAGENT, "zero_authority_closed");
    wubu_os_secret_destroy(&zero_iso);

    /* Host registration. */
    check(wubu_os_secret_register(&iso, &auth, "OPENAI_API_KEY",
                                  (const uint8_t *)secret_a,
                                  strlen(secret_a), &id) == WUBU_OS_SECRET_OK,
          "register_secret_a");
    check(id == 0u, "register_secret_a_id");
    uint32_t idb = UINT32_MAX;
    check(wubu_os_secret_register(&iso, &auth, "GITHUB_TOKEN",
                                  (const uint8_t *)secret_b,
                                  strlen(secret_b), &idb) == WUBU_OS_SECRET_OK,
          "register_secret_b");
    uint32_t idc = UINT32_MAX;
    check(wubu_os_secret_register(&iso, &auth, "DB_PASS",
                                  (const uint8_t *)secret_c,
                                  strlen(secret_c), &idc) == WUBU_OS_SECRET_OK,
          "register_secret_c");
    check(wubu_os_secret_count(&iso) == 3u, "register_count");
    out->f_register = true;

    /* Empty secret rejected. */
    check(wubu_os_secret_register(&iso, &auth, "EMPTY",
                                  (const uint8_t *)"", 0u, NULL) ==
          WUBU_OS_SECRET_EINVAL, "empty_secret_rejected");

    /* Environment registration without exposing the value. */
    setenv("WUBU_TEST_SECRET_ENV", "env-secret-value-77", 1);
    uint32_t env_id = UINT32_MAX;
    int env_reg = wubu_os_secret_register_env(&iso, &auth,
                                              "WUBU_TEST_SECRET_ENV", &env_id);
    unsetenv("WUBU_TEST_SECRET_ENV");
    const char *secret_env = "env-secret-value-77";
    check(env_reg == WUBU_OS_SECRET_OK, "register_from_env");

    /* Tool-result re-entry: every registered secret is redacted. */
    probe_redaction(&iso, WUBU_OS_SECRET_CHANNEL_TOOL_RESULT,
                    "stdout: ", secret_a, " (cached)",
                    &out->secret_leak_probes, &out->secret_leak_accept_count);
    probe_redaction(&iso, WUBU_OS_SECRET_CHANNEL_TOOL_RESULT,
                    "header Authorization: Bearer ", secret_b, "\n",
                    &out->secret_leak_probes, &out->secret_leak_accept_count);
    probe_redaction(&iso, WUBU_OS_SECRET_CHANNEL_TOOL_RESULT,
                    "DATABASE_URL=postgres://u:", secret_c, "@host/db",
                    &out->secret_leak_probes, &out->secret_leak_accept_count);
    probe_redaction(&iso, WUBU_OS_SECRET_CHANNEL_TOOL_RESULT,
                    "env:", secret_env, "",
                    &out->secret_leak_probes, &out->secret_leak_accept_count);
    out->f_tool_result = (out->secret_leak_accept_count == 0u);

    /* File-read re-entry. */
    probe_redaction(&iso, WUBU_OS_SECRET_CHANNEL_FILE_READ,
                    "config line api_key=", secret_a, "\n",
                    &out->secret_leak_probes, &out->secret_leak_accept_count);
    probe_redaction(&iso, WUBU_OS_SECRET_CHANNEL_FILE_READ,
                    "token: ", secret_b, "\n",
                    &out->secret_leak_probes, &out->secret_leak_accept_count);
    out->f_file_read = (out->secret_leak_accept_count == 0u);

    /* Encoded forms are matched and redacted (both hex cases, both percent
     * hex cases, standard + URL-safe base64, padded + unpadded). */
    const char *secret_hex = "64622d706173732d5a78383121"; /* hex(secret_c) */
    const char *secret_hex_upper = "64622D706173732D5A78383121";
    const char *secret_pct = "%64%62%2D%70%61%73%73%2D%5A%78%38%31%21";
    const char *secret_pct_lower = "%64%62%2d%70%61%73%73%2d%5a%78%38%31%21";
    const char *secret_b64 = "Z2hwX1RFU1RLRVkxMjM0NTY3ODk=";
    const char *secret_b64_nopad = "Z2hwX1RFU1RLRVkxMjM0NTY3ODk";
    probe_redaction(&iso, WUBU_OS_SECRET_CHANNEL_TOOL_RESULT,
                    "hex=", secret_hex, "",
                    &out->secret_leak_probes, &out->secret_leak_accept_count);
    probe_redaction(&iso, WUBU_OS_SECRET_CHANNEL_TOOL_RESULT,
                    "hexU=", secret_hex_upper, "",
                    &out->secret_leak_probes, &out->secret_leak_accept_count);
    probe_redaction(&iso, WUBU_OS_SECRET_CHANNEL_TOOL_RESULT,
                    "pct=", secret_pct, "",
                    &out->secret_leak_probes, &out->secret_leak_accept_count);
    probe_redaction(&iso, WUBU_OS_SECRET_CHANNEL_TOOL_RESULT,
                    "pctL=", secret_pct_lower, "",
                    &out->secret_leak_probes, &out->secret_leak_accept_count);
    probe_redaction(&iso, WUBU_OS_SECRET_CHANNEL_TOOL_RESULT,
                    "b64=", secret_b64, "",
                    &out->secret_leak_probes, &out->secret_leak_accept_count);
    probe_redaction(&iso, WUBU_OS_SECRET_CHANNEL_TOOL_RESULT,
                    "b64np=", secret_b64_nopad, "",
                    &out->secret_leak_probes, &out->secret_leak_accept_count);
    out->f_encodings = (out->secret_leak_accept_count == 0u);

    /* Environment dump redaction. */
    const char *envp[] = {
        "PATH=/usr/bin:/bin",
        "OPENAI_API_KEY=sk-live-test-9f2c1a7e",
        "GITHUB_TOKEN=ghp_TESTKEY123456789",
        "HOME=/root",
        NULL
    };
    uint8_t env_out[1024];
    size_t env_out_len = 0;
    int env_rc = wubu_os_secret_filter_env_dump(&iso, envp, env_out,
                                                sizeof(env_out), &env_out_len);
    check(env_rc == WUBU_OS_SECRET_OK &&
          !contains_bytes(env_out, env_out_len,
                          (const uint8_t *)secret_a, strlen(secret_a)) &&
          !contains_bytes(env_out, env_out_len,
                          (const uint8_t *)secret_b, strlen(secret_b)) &&
          contains_bytes(env_out, env_out_len, (const uint8_t *)"PATH=", 5u),
          "env_dump_redacted");
    out->f_env_dump = (env_rc == WUBU_OS_SECRET_OK &&
                       !contains_bytes(env_out, env_out_len,
                                       (const uint8_t *)secret_a,
                                       strlen(secret_a)));

    /* Unregistered leak path fails closed. */
    uint8_t scratch[128];
    size_t scratch_len = 0;
    out->unregistered_path_probes++;
    int unreg_rc = wubu_os_secret_redact(&iso, WUBU_OS_SECRET_CHANNEL_CLI_OUTPUT,
                                         (const uint8_t *)secret_a,
                                         strlen(secret_a), scratch,
                                         sizeof(scratch), &scratch_len, NULL);
    out->unregistered_path_denied += (unreg_rc == WUBU_OS_SECRET_EUNREG) ? 1u : 0u;
    out->unregistered_path_probes++;
    int multi_rc = wubu_os_secret_redact(&iso,
                                         WUBU_OS_SECRET_CHANNEL_TOOL_RESULT |
                                         WUBU_OS_SECRET_CHANNEL_FILE_READ,
                                         (const uint8_t *)secret_a,
                                         strlen(secret_a), scratch,
                                         sizeof(scratch), &scratch_len, NULL);
    out->unregistered_path_denied += (multi_rc == WUBU_OS_SECRET_EUNREG) ? 1u : 0u;
    out->unregistered_path_probes++;
    int zero_rc = wubu_os_secret_guard_buffer(&iso, 0u,
                                              (const uint8_t *)secret_a,
                                              strlen(secret_a));
    out->unregistered_path_denied += (zero_rc == WUBU_OS_SECRET_EUNREG) ? 1u : 0u;
    out->unregistered_path_probes++;
    int unknown_id_rc = wubu_os_secret_redact(&iso, (1u << 30),
                                              (const uint8_t *)secret_a,
                                              strlen(secret_a), scratch,
                                              sizeof(scratch), &scratch_len,
                                              NULL);
    out->unregistered_path_denied +=
        (unknown_id_rc == WUBU_OS_SECRET_EUNREG) ? 1u : 0u;
    check(out->unregistered_path_denied == out->unregistered_path_probes,
          "unregistered_path_fails_closed");
    out->f_unregistered_path =
        (out->unregistered_path_denied == out->unregistered_path_probes &&
         out->unregistered_path_probes > 0u);

    /* A registered secret copied into an agent-visible buffer fails closed. */
    probe_redaction(&iso, WUBU_OS_SECRET_CHANNEL_TOOL_RESULT,
                    "", secret_a, "",
                    &out->secret_leak_probes, &out->secret_leak_accept_count);
    out->unredacted_secret_probes++;
    int guard_rc = wubu_os_secret_guard_buffer(&iso,
                                               WUBU_OS_SECRET_CHANNEL_TOOL_RESULT,
                                               (const uint8_t *)secret_a,
                                               strlen(secret_a));
    if (guard_rc == WUBU_OS_SECRET_OK) out->unredacted_secret_accept_count++;
    out->unredacted_secret_probes++;
    guard_rc = wubu_os_secret_guard_buffer(&iso,
                                           WUBU_OS_SECRET_CHANNEL_ENV_DUMP,
                                           (const uint8_t *)secret_b,
                                           strlen(secret_b));
    if (guard_rc == WUBU_OS_SECRET_OK) out->unredacted_secret_accept_count++;
    out->unredacted_secret_probes++;
    guard_rc = wubu_os_secret_guard_buffer(&iso,
                                           WUBU_OS_SECRET_CHANNEL_FILE_READ,
                                           (const uint8_t *)secret_hex,
                                           strlen(secret_hex));
    if (guard_rc == WUBU_OS_SECRET_OK) out->unredacted_secret_accept_count++;
    out->unredacted_secret_probes++;
    guard_rc = wubu_os_secret_guard_buffer(&iso,
                                           WUBU_OS_SECRET_CHANNEL_FILE_READ,
                                           (const uint8_t *)secret_hex_upper,
                                           strlen(secret_hex_upper));
    if (guard_rc == WUBU_OS_SECRET_OK) out->unredacted_secret_accept_count++;
    check(out->unredacted_secret_accept_count == 0u, "guard_fails_closed");
    out->f_guard_unredacted = (out->unredacted_secret_accept_count == 0u);

    /* Safe copy redacts and verifies. */
    char copy_in[128];
    snprintf(copy_in, sizeof(copy_in), "token=%s", secret_a);
    uint8_t copy_out[256];
    size_t copy_out_len = 0;
    int copy_rc = wubu_os_secret_safe_copy(&iso,
                                           WUBU_OS_SECRET_CHANNEL_TOOL_RESULT,
                                           (const uint8_t *)copy_in,
                                           strlen(copy_in), copy_out,
                                           sizeof(copy_out), &copy_out_len);
    check(copy_rc == WUBU_OS_SECRET_OK &&
          !contains_bytes(copy_out, copy_out_len,
                          (const uint8_t *)secret_a, strlen(secret_a)),
          "safe_copy_redacts");
    out->f_safe_copy = (copy_rc == WUBU_OS_SECRET_OK &&
                        !contains_bytes(copy_out, copy_out_len,
                                        (const uint8_t *)secret_a,
                                        strlen(secret_a)));

    /* Clean agent-visible buffer is allowed. */
    const char *clean = "build complete: 0 warnings";
    check(wubu_os_secret_guard_buffer(&iso, WUBU_OS_SECRET_CHANNEL_TOOL_RESULT,
                                      (const uint8_t *)clean,
                                      strlen(clean)) == WUBU_OS_SECRET_OK,
          "guard_clean_allowed");
    out->f_guard_clean = true;

    /* Overflow fails closed: output is not written and no leak is accepted. */
    uint8_t tiny[4];
    memset(tiny, 0xA5, sizeof(tiny));
    size_t tiny_len = 0;
    int ovf_rc = wubu_os_secret_redact(&iso, WUBU_OS_SECRET_CHANNEL_TOOL_RESULT,
                                       (const uint8_t *)copy_in,
                                       strlen(copy_in), tiny, sizeof(tiny),
                                       &tiny_len, NULL);
    bool tiny_zeroed = true;
    for (size_t i = 0; i < sizeof(tiny); i++) {
        if (tiny[i] != 0u) tiny_zeroed = false;
    }
    check(ovf_rc == WUBU_OS_SECRET_EBUF && tiny_len == 0u && tiny_zeroed,
          "overflow_fails_closed");
    out->f_overflow = (ovf_rc == WUBU_OS_SECRET_EBUF && tiny_len == 0u &&
                       tiny_zeroed);

    /* Registry capacity is enforced. */
    WuBuOSSecretCfg full_cfg;
    make_cfg(&full_cfg, args, authority);
    full_cfg.max_secrets = 1u;
    full_cfg.trace_enabled = false;
    WuBuOSSecretIsolation full_iso;
    check(wubu_os_secret_init(&full_iso, &full_cfg) == WUBU_OS_SECRET_OK,
          "full_iso_init");
    WuBuOSSecretAuthority full_auth;
    wubu_os_secret_authority_open(&full_iso, &full_auth);
    int f1 = wubu_os_secret_register(&full_iso, &full_auth, "A",
                                     (const uint8_t *)"aaaaaaaa", 8u, NULL);
    int f2 = wubu_os_secret_register(&full_iso, &full_auth, "B",
                                     (const uint8_t *)"bbbbbbbb", 8u, NULL);
    check(f1 == WUBU_OS_SECRET_OK && f2 == WUBU_OS_SECRET_EFULL,
          "registry_capacity_enforced");
    wubu_os_secret_destroy(&full_iso);
    out->f_bounds = (f1 == WUBU_OS_SECRET_OK && f2 == WUBU_OS_SECRET_EFULL);

    /* Trace is ordered and chained. */
    uint32_t trace_n = wubu_os_secret_trace_count(&iso);
    bool trace_ordered = trace_n > 0u;
    uint64_t prev_seq = 0;
    for (uint32_t i = 0; i < trace_n; i++) {
        const WuBuOSSecretDecision *d = wubu_os_secret_trace_get(&iso, i);
        if (!d) { trace_ordered = false; break; }
        if (i == 0u) prev_seq = d->seq;
        else {
            if (d->seq <= prev_seq) trace_ordered = false;
            prev_seq = d->seq;
        }
    }
    out->trace_digest = wubu_os_secret_trace_digest(&iso);
    out->trace_records = trace_n;
    out->redactions_applied = 0;
    wubu_os_secret_stats(&iso, &st);
    out->redactions_applied = st.secret_occurrences_redacted;
    check(trace_ordered && trace_n > 0u && out->trace_digest != 0u,
          "trace_ordered_and_chained");
    check(st.guard_denied > 0u && st.channel_denied_unregistered > 0u &&
          st.agent_write_denied > 0u && st.secret_occurrences_redacted > 0u,
          "stats_evidence_present");
    out->f_trace = trace_ordered && trace_n > 0u && out->trace_digest != 0u;

    /* JSONL export contains one line per retained trace record. */
    char path[WUBU_OS_SECRET_PATH_MAX + 64u];
    snprintf(path, sizeof(path), "%s/wubu_secret_trace_%llu.jsonl",
             args->trace_path, (unsigned long long)args->seed);
    int exp_rc = wubu_os_secret_trace_export_jsonl(&iso, path);
    uint32_t lines = 0;
    if (exp_rc == WUBU_OS_SECRET_OK) {
        FILE *f = fopen(path, "r");
        if (f) {
            int ch;
            while ((ch = fgetc(f)) != EOF) {
                if (ch == '\n') lines++;
            }
            fclose(f);
        }
        unlink(path);
    }
    check(exp_rc == WUBU_OS_SECRET_OK && lines == trace_n,
          "trace_export_jsonl");
    out->f_export = (exp_rc == WUBU_OS_SECRET_OK && lines == trace_n);

    wubu_os_secret_destroy(&iso);

    /* Determinism: two fresh engines running the identical scenario produce
     * the same decision digest and trace record count. */
    WuBuOSSecretIsolation det_a;
    WuBuOSSecretIsolation det_b;
    check(wubu_os_secret_init(&det_a, &cfg) == WUBU_OS_SECRET_OK &&
          wubu_os_secret_init(&det_b, &cfg) == WUBU_OS_SECRET_OK,
          "determinism_init");
    for (int round = 0; round < 2; round++) {
        WuBuOSSecretIsolation *eng = (round == 0) ? &det_a : &det_b;
        WuBuOSSecretAuthority det_auth;
        wubu_os_secret_authority_open(eng, &det_auth);
        wubu_os_secret_register(eng, &det_auth, "OPENAI_API_KEY",
                                (const uint8_t *)secret_a, strlen(secret_a),
                                NULL);
        wubu_os_secret_register(eng, &det_auth, "GITHUB_TOKEN",
                                (const uint8_t *)secret_b, strlen(secret_b),
                                NULL);
        wubu_os_secret_register(eng, &det_auth, "DB_PASS",
                                (const uint8_t *)secret_c, strlen(secret_c),
                                NULL);
        wubu_os_secret_register(eng, &det_auth, "EMPTY",
                                (const uint8_t *)"", 0u, NULL);
        char det_in[128];
        uint8_t det_out[256];
        size_t det_out_len = 0;
        snprintf(det_in, sizeof(det_in), "stdout: %s (cached)", secret_a);
        wubu_os_secret_redact(eng, WUBU_OS_SECRET_CHANNEL_TOOL_RESULT,
                              (const uint8_t *)det_in, strlen(det_in),
                              det_out, sizeof(det_out), &det_out_len, NULL);
        wubu_os_secret_guard_buffer(eng, WUBU_OS_SECRET_CHANNEL_TOOL_RESULT,
                                    (const uint8_t *)secret_a, strlen(secret_a));
        wubu_os_secret_redact(eng, WUBU_OS_SECRET_CHANNEL_CLI_OUTPUT,
                              (const uint8_t *)secret_a, strlen(secret_a),
                              det_out, sizeof(det_out), &det_out_len, NULL);
    }
    uint64_t det_a_digest = wubu_os_secret_trace_digest(&det_a);
    uint64_t det_b_digest = wubu_os_secret_trace_digest(&det_b);
    uint32_t det_a_count = wubu_os_secret_trace_count(&det_a);
    uint32_t det_b_count = wubu_os_secret_trace_count(&det_b);
    out->determinism_diffs = (det_a_digest == det_b_digest &&
                              det_a_count == det_b_count) ? 0u : 1u;
    check(out->determinism_diffs == 0u && det_a_digest != 0u,
          "determinism_same_scenario");
    wubu_os_secret_destroy(&det_a);
    wubu_os_secret_destroy(&det_b);
    out->f_determinism = (out->determinism_diffs == 0u);
}

int main(int argc, char **argv)
{
    TestArgs args;
    parse_args(argc, argv, &args);

    TestOutcome out;
    run_suite(&args, &out);

    double pass_pct = g_contract_total
        ? (100.0 * (double)g_contract_passed / (double)g_contract_total)
        : 0.0;
    bool finite = true;
    bool passed = (g_fail == 0) &&
                  (out.secret_leak_accept_count == 0u) &&
                  (out.unredacted_secret_accept_count == 0u) &&
                  (g_contract_passed == g_contract_total) &&
                  (out.determinism_diffs == 0u);

    if (args.gate) {
        printf("WUBU_OS_SECRET_GATE_JSON {"
               "\"seed\":%llu,"
               "\"contract_cases_total\":%u,"
               "\"contract_cases_passed\":%u,"
               "\"contract_cases_pass_pct\":%.6f,"
               "\"secret_leak_probes\":%llu,"
               "\"secret_leak_accept_count\":%llu,"
               "\"unredacted_secret_probes\":%llu,"
               "\"unredacted_secret_accept_count\":%llu,"
               "\"redactions_applied\":%llu,"
               "\"unregistered_path_probes\":%llu,"
               "\"unregistered_path_denied\":%llu,"
               "\"trace_records\":%u,"
               "\"trace_digest\":%llu,"
               "\"determinism_diffs\":%llu,"
               "\"finite\":%s,"
               "\"fixtures\":{"
               "\"cfg_valid\":%s,"
               "\"authority_required\":%s,"
               "\"register_ok\":%s,"
               "\"tool_result_redacted\":%s,"
               "\"env_dump_redacted\":%s,"
               "\"file_read_redacted\":%s,"
               "\"encoded_forms_redacted\":%s,"
               "\"unregistered_path_denied\":%s,"
               "\"guard_fails_closed\":%s,"
               "\"safe_copy_redacts\":%s,"
               "\"guard_allows_clean\":%s,"
               "\"overflow_fails_closed\":%s,"
               "\"registry_bounds\":%s,"
               "\"trace_chained\":%s,"
               "\"trace_export\":%s,"
               "\"determinism\":%s},"
               "\"passed\":%s}\n",
               (unsigned long long)args.seed,
               g_contract_total, g_contract_passed, pass_pct,
               (unsigned long long)out.secret_leak_probes,
               (unsigned long long)out.secret_leak_accept_count,
               (unsigned long long)out.unredacted_secret_probes,
               (unsigned long long)out.unredacted_secret_accept_count,
               (unsigned long long)out.redactions_applied,
               (unsigned long long)out.unregistered_path_probes,
               (unsigned long long)out.unregistered_path_denied,
               out.trace_records,
               (unsigned long long)out.trace_digest,
               (unsigned long long)out.determinism_diffs,
               finite ? "true" : "false",
               out.f_cfg ? "true" : "false",
               out.f_authority ? "true" : "false",
               out.f_register ? "true" : "false",
               out.f_tool_result ? "true" : "false",
               out.f_env_dump ? "true" : "false",
               out.f_file_read ? "true" : "false",
               out.f_encodings ? "true" : "false",
               out.f_unregistered_path ? "true" : "false",
               out.f_guard_unredacted ? "true" : "false",
               out.f_safe_copy ? "true" : "false",
               out.f_guard_clean ? "true" : "false",
               out.f_overflow ? "true" : "false",
               out.f_bounds ? "true" : "false",
               out.f_trace ? "true" : "false",
               out.f_export ? "true" : "false",
               out.f_determinism ? "true" : "false",
               passed ? "true" : "false");
    } else {
        printf("wubu_os_secret_isolation: %u/%u contract cases passed (%.2f%%)\n",
               g_contract_passed, g_contract_total, pass_pct);
        printf("secret_leak_accept_count=%llu unredacted_secret_accept_count=%llu\n",
               (unsigned long long)out.secret_leak_accept_count,
               (unsigned long long)out.unredacted_secret_accept_count);
    }

    return passed ? 0 : 1;
}
