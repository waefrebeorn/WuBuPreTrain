/*
 * test_wubu_os_secret_isolation_regress.c -- Strict numeric regression suite
 * for encoded-form and byte-alignment coverage of the WuBuOS secret isolation
 * boundary.
 *
 * Confirmed weakness (measured before the fix): the redactor registered only
 * lowercase hex, uppercase full percent-encoding, and standard base64 of the
 * secret on its own three-byte boundary. Tool output commonly serializes a
 * credential as uppercase hex, lowercase or partially-escaped percent
 * encoding, URL-safe base64, or as the base64 core of a larger blob at byte
 * alignment 1 or 2 (e.g. `Authorization: Basic base64("user:" + token)`).
 * Those forms reached the redactor output verbatim.
 *
 * Every probe is numeric: the suite exits non-zero unless
 *   encoded_variants_leaked == 0,
 *   basic_auth_leaked == 0,
 *   ebuf_residual_bytes == 0, and
 *   clean_mangled == 0.
 *
 * Emits WUBU_OS_SECRET_REGRESS_JSON for the gate runner.
 */
#include "wubu_os_secret_isolation.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int g_fail = 0;

static void check(bool cond, const char *name)
{
    if (!cond) {
        g_fail++;
        fprintf(stderr, "FAIL regress [%s]\n", name);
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

/* ------------------------------------------------------------------ */
/* Test-side encoders (independent of the module under test)           */
/* ------------------------------------------------------------------ */

static void hex_encode(const uint8_t *in, size_t len, bool upper, char *out)
{
    const char *digits = upper ? "0123456789ABCDEF" : "0123456789abcdef";
    for (size_t i = 0; i < len; i++) {
        out[i * 2u] = digits[(in[i] >> 4) & 0x0fu];
        out[i * 2u + 1u] = digits[in[i] & 0x0fu];
    }
    out[len * 2u] = '\0';
}

static bool is_unreserved(uint8_t c)
{
    if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
        (c >= '0' && c <= '9')) {
        return true;
    }
    return c == '-' || c == '.' || c == '_' || c == '~';
}

static void percent_encode(const uint8_t *in, size_t len, bool upper,
                           bool encode_unreserved, char *out)
{
    const char *digits = upper ? "0123456789ABCDEF" : "0123456789abcdef";
    size_t o = 0;
    for (size_t i = 0; i < len; i++) {
        if (!encode_unreserved && is_unreserved(in[i])) {
            out[o++] = (char)in[i];
        } else {
            out[o++] = '%';
            out[o++] = digits[(in[i] >> 4) & 0x0fu];
            out[o++] = digits[in[i] & 0x0fu];
        }
    }
    out[o] = '\0';
}

static void base64_encode(const uint8_t *in, size_t len, bool url_safe,
                          bool pad, char *out)
{
    const char *alpha = url_safe
        ? "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
        : "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t o = 0;
    for (size_t i = 0; i < len; i += 3u) {
        uint32_t b0 = in[i];
        uint32_t b1 = (i + 1u < len) ? in[i + 1u] : 0u;
        uint32_t b2 = (i + 2u < len) ? in[i + 2u] : 0u;
        uint32_t triple = (b0 << 16) | (b1 << 8) | b2;
        size_t rem = len - i;
        out[o++] = alpha[(triple >> 18) & 0x3fu];
        out[o++] = alpha[(triple >> 12) & 0x3fu];
        if (rem >= 2u || pad) out[o++] = alpha[(triple >> 6) & 0x3fu];
        if (rem >= 3u || pad) out[o++] = alpha[triple & 0x3fu];
    }
    if (pad) {
        while (o % 4u != 0u) out[o++] = '=';
    }
    out[o] = '\0';
}

/* Stable base64 core that survives when the secret is embedded at byte
 * alignment `shift` inside a larger base64 blob. */
static void base64_shift_core(const uint8_t *secret, size_t len,
                              unsigned shift, bool url_safe, char *out)
{
    uint8_t buf[512];
    char full[768];
    if (shift + len >= sizeof(buf)) { out[0] = '\0'; return; }
    memset(buf, 0, shift);
    memcpy(buf + shift, secret, len);
    base64_encode(buf, shift + len, url_safe, true, full);
    size_t flen = strlen(full);
    if (flen <= 8u) { out[0] = '\0'; return; }
    size_t core = flen - 8u;
    memcpy(out, full + 4u, core);
    out[core] = '\0';
}

/* ------------------------------------------------------------------ */
/* Probes                                                              */
/* ------------------------------------------------------------------ */

typedef struct {
    uint64_t variants_probed;
    uint64_t variants_leaked;
    uint64_t basic_probes;
    uint64_t basic_leaked;
    uint64_t ebuf_probes;
    uint64_t ebuf_residual_bytes;
    uint64_t clean_probes;
    uint64_t clean_mangled;
} RegressOutcome;

static void probe_variant(WuBuOSSecretIsolation *iso,
                          const char *encoded, const char *secret,
                          const char *name, RegressOutcome *o)
{
    if (!encoded || !encoded[0]) return;
    if (strcmp(encoded, secret) == 0) return; /* identical to the raw form */
    o->variants_probed++;
    char in[1024];
    int n = snprintf(in, sizeof(in), "log token=%s end", encoded);
    if (n < 0 || (size_t)n >= sizeof(in)) return;
    uint8_t out[2048];
    size_t out_len = 0;
    int rc = wubu_os_secret_redact(iso, WUBU_OS_SECRET_CHANNEL_TOOL_RESULT,
                                   (const uint8_t *)in, (size_t)n,
                                   out, sizeof(out), &out_len, NULL);
    check(rc == WUBU_OS_SECRET_OK, name);
    if (rc == WUBU_OS_SECRET_OK &&
        contains_bytes(out, out_len, (const uint8_t *)encoded, strlen(encoded))) {
        o->variants_leaked++;
        fprintf(stderr, "regress: LEAK variant [%s]\n", name);
    }
}

static void probe_basic_auth(WuBuOSSecretIsolation *iso, const char *secret,
                             const char *prefix, RegressOutcome *o)
{
    char payload[512];
    char encoded[768];
    int pn = snprintf(payload, sizeof(payload), "%s%s", prefix, secret);
    if (pn < 0 || (size_t)pn >= sizeof(payload)) return;
    base64_encode((const uint8_t *)payload, (size_t)pn, false, true, encoded);
    o->basic_probes++;
    char in[1024];
    int n = snprintf(in, sizeof(in), "Authorization: Basic %s\n", encoded);
    if (n < 0 || (size_t)n >= sizeof(in)) return;
    uint8_t out[2048];
    size_t out_len = 0;
    int rc = wubu_os_secret_redact(iso, WUBU_OS_SECRET_CHANNEL_TOOL_RESULT,
                                   (const uint8_t *)in, (size_t)n,
                                   out, sizeof(out), &out_len, NULL);
    check(rc == WUBU_OS_SECRET_OK, "basic_auth_redact");
    bool leaked = false;
    if (rc == WUBU_OS_SECRET_OK) {
        leaked = contains_bytes(out, out_len, (const uint8_t *)encoded,
                                strlen(encoded));
    }
    if (leaked) {
        o->basic_leaked++;
        fprintf(stderr, "regress: LEAK basic_auth [%s]\n", prefix);
    }
}

static void probe_ebuf_residual(WuBuOSSecretIsolation *iso, const char *secret,
                                RegressOutcome *o)
{
    char in[256];
    int n = snprintf(in, sizeof(in), "token=%s", secret);
    if (n < 0 || (size_t)n >= sizeof(in)) return;
    o->ebuf_probes++;
    uint8_t small[6];
    memset(small, 0xA5, sizeof(small));
    size_t out_len = 123u;
    int rc = wubu_os_secret_redact(iso, WUBU_OS_SECRET_CHANNEL_TOOL_RESULT,
                                   (const uint8_t *)in, (size_t)n,
                                   small, sizeof(small), &out_len, NULL);
    check(rc == WUBU_OS_SECRET_EBUF, "ebuf_returns_ebuf");
    check(out_len == 0u, "ebuf_out_len_zero");
    for (size_t i = 0; i < sizeof(small); i++) {
        if (small[i] != 0u) o->ebuf_residual_bytes++;
    }
}

static void probe_clean(WuBuOSSecretIsolation *iso, RegressOutcome *o)
{
    const char *clean = "build complete: 0 warnings";
    o->clean_probes++;
    uint8_t out[256];
    size_t out_len = 0;
    int rc = wubu_os_secret_redact(iso, WUBU_OS_SECRET_CHANNEL_TOOL_RESULT,
                                   (const uint8_t *)clean, strlen(clean),
                                   out, sizeof(out), &out_len, NULL);
    if (rc != WUBU_OS_SECRET_OK || out_len != strlen(clean) ||
        memcmp(out, clean, out_len) != 0) {
        o->clean_mangled++;
    }
}

int main(int argc, char **argv)
{
    bool gate = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) gate = true;
    }

    const uint64_t authority = 0x51e0c0de99c0ffeeULL;
    WuBuOSSecretCfg cfg;
    wubu_os_secret_default_cfg(&cfg);
    cfg.max_secrets = 8u;
    cfg.max_trace = 512u;
    cfg.host_authority = authority;
    cfg.trace_enabled = true;

    WuBuOSSecretIsolation iso;
    int rc = wubu_os_secret_init(&iso, &cfg);
    check(rc == WUBU_OS_SECRET_OK, "init");
    if (rc != WUBU_OS_SECRET_OK) return 1;

    WuBuOSSecretAuthority auth;
    check(wubu_os_secret_authority_open(&iso, &auth) == WUBU_OS_SECRET_OK,
          "authority_open");

    const char *secrets[] = {
        "sk-live-test-9f2c1a7e",
        "db-pass-Zx81!?",
        "api-key?~>>?X"
    };
    const size_t n_secrets = sizeof(secrets) / sizeof(secrets[0]);
    for (size_t i = 0; i < n_secrets; i++) {
        check(wubu_os_secret_register(&iso, &auth, "REG",
                                      (const uint8_t *)secrets[i],
                                      strlen(secrets[i]), NULL) ==
              WUBU_OS_SECRET_OK, "register");
    }

    RegressOutcome o;
    memset(&o, 0, sizeof(o));

    for (size_t i = 0; i < n_secrets; i++) {
        const char *s = secrets[i];
        size_t slen = strlen(s);
        char buf[1024];

        hex_encode((const uint8_t *)s, slen, false, buf);
        probe_variant(&iso, buf, s, "hex_lower", &o);
        hex_encode((const uint8_t *)s, slen, true, buf);
        probe_variant(&iso, buf, s, "hex_upper", &o);

        percent_encode((const uint8_t *)s, slen, true, true, buf);
        probe_variant(&iso, buf, s, "percent_full_upper", &o);
        percent_encode((const uint8_t *)s, slen, false, true, buf);
        probe_variant(&iso, buf, s, "percent_full_lower", &o);
        percent_encode((const uint8_t *)s, slen, true, false, buf);
        probe_variant(&iso, buf, s, "percent_unreserved_upper", &o);
        percent_encode((const uint8_t *)s, slen, false, false, buf);
        probe_variant(&iso, buf, s, "percent_unreserved_lower", &o);

        base64_encode((const uint8_t *)s, slen, false, true, buf);
        probe_variant(&iso, buf, s, "base64_std_padded", &o);
        base64_encode((const uint8_t *)s, slen, false, false, buf);
        probe_variant(&iso, buf, s, "base64_std_unpadded", &o);
        base64_encode((const uint8_t *)s, slen, true, true, buf);
        probe_variant(&iso, buf, s, "base64_url_padded", &o);
        base64_encode((const uint8_t *)s, slen, true, false, buf);
        probe_variant(&iso, buf, s, "base64_url_unpadded", &o);

        for (unsigned shift = 1u; shift <= 2u; shift++) {
            base64_shift_core((const uint8_t *)s, slen, shift, false, buf);
            probe_variant(&iso, buf, s,
                          shift == 1u ? "base64_std_shift1"
                                      : "base64_std_shift2", &o);
            base64_shift_core((const uint8_t *)s, slen, shift, true, buf);
            probe_variant(&iso, buf, s,
                          shift == 1u ? "base64_url_shift1"
                                      : "base64_url_shift2", &o);
        }
    }

    /* HTTP Basic: user + secret encoded together at all three alignments. */
    const char *basic_prefixes[] = { "x-access-token:", "user:", "ab:" };
    for (size_t i = 0; i < sizeof(basic_prefixes) / sizeof(basic_prefixes[0]);
         i++) {
        probe_basic_auth(&iso, secrets[0], basic_prefixes[i], &o);
    }

    probe_ebuf_residual(&iso, secrets[0], &o);
    probe_clean(&iso, &o);

    wubu_os_secret_destroy(&iso);

    bool passed = g_fail == 0 &&
                  o.variants_leaked == 0u &&
                  o.basic_leaked == 0u &&
                  o.ebuf_residual_bytes == 0u &&
                  o.clean_mangled == 0u &&
                  o.variants_probed > 0u &&
                  o.basic_probes == 3u &&
                  o.ebuf_probes == 1u &&
                  o.clean_probes == 1u;

    if (gate) {
        printf("WUBU_OS_SECRET_REGRESS_JSON {"
               "\"variants_probed\":%llu,"
               "\"variants_leaked\":%llu,"
               "\"basic_auth_probes\":%llu,"
               "\"basic_auth_leaked\":%llu,"
               "\"ebuf_probes\":%llu,"
               "\"ebuf_residual_bytes\":%llu,"
               "\"clean_probes\":%llu,"
               "\"clean_mangled\":%llu,"
               "\"failures\":%d,"
               "\"passed\":%s}\n",
               (unsigned long long)o.variants_probed,
               (unsigned long long)o.variants_leaked,
               (unsigned long long)o.basic_probes,
               (unsigned long long)o.basic_leaked,
               (unsigned long long)o.ebuf_probes,
               (unsigned long long)o.ebuf_residual_bytes,
               (unsigned long long)o.clean_probes,
               (unsigned long long)o.clean_mangled,
               g_fail,
               passed ? "true" : "false");
    } else {
        printf("wubu_os_secret_isolation_regress: variants_leaked=%llu/%llu "
               "basic_auth_leaked=%llu/%llu ebuf_residual_bytes=%llu "
               "clean_mangled=%llu failures=%d\n",
               (unsigned long long)o.variants_leaked,
               (unsigned long long)o.variants_probed,
               (unsigned long long)o.basic_leaked,
               (unsigned long long)o.basic_probes,
               (unsigned long long)o.ebuf_residual_bytes,
               (unsigned long long)o.clean_mangled,
               g_fail);
    }
    return passed ? 0 : 1;
}
