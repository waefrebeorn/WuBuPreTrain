/*
 * wubu_os_secret_isolation.c -- Secret and credential isolation for WuBuOS.
 *
 * See include/wubu_os_secret_isolation.h and
 * docs/WUBUOS_SECRET_ISOLATION.md.
 */
#include "wubu_os_secret_isolation.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ==========================================================================
 * Private vault (opaque to agent-facing code)
 * ========================================================================== */

typedef struct {
    uint8_t *bytes;
    size_t   len;
} SecretForm;

typedef struct {
    uint32_t   id;
    char       label[WUBU_OS_SECRET_LABEL_MAX];
    uint8_t   *raw;
    size_t     raw_len;
    SecretForm *forms;
    size_t     form_count;
} SecretEntry;

typedef struct {
    SecretEntry *entries;
    uint32_t     count;
    uint32_t     capacity;
    uint32_t     next_id;
    uint64_t     first_byte_bits[4]; /* 256-bit set of first bytes of all forms */
} SecretVault;

static void wipe_bytes(uint8_t *p, size_t n)
{
    if (!p) return;
    volatile uint8_t *v = (volatile uint8_t *)p;
    for (size_t i = 0; i < n; i++) v[i] = 0;
}

static void wipe_free(uint8_t *p, size_t n)
{
    if (!p) return;
    wipe_bytes(p, n);
    free(p);
}

static void secret_entry_free(SecretEntry *e)
{
    if (!e) return;
    if (e->raw) wipe_free(e->raw, e->raw_len);
    if (e->forms) {
        for (size_t i = 0; i < e->form_count; i++) {
            if (e->forms[i].bytes) wipe_free(e->forms[i].bytes, e->forms[i].len);
        }
        free(e->forms);
    }
    memset(e, 0, sizeof(*e));
}

/* ==========================================================================
 * FNV-1a 64-bit digest helpers (deterministic decision chain)
 * ========================================================================== */

#define SECRET_FNV_OFFSET 1469598103934665603ULL
#define SECRET_FNV_PRIME  1099511628211ULL

static uint64_t fnv1a_u64(uint64_t h, uint64_t v)
{
    for (unsigned i = 0; i < 8u; i++) {
        h ^= (v >> (i * 8u)) & 0xffu;
        h *= SECRET_FNV_PRIME;
    }
    return h;
}

/* ==========================================================================
 * Encoding variants of a registered secret
 * ========================================================================== */

static uint8_t *encode_hex(const uint8_t *in, size_t len, bool upper,
                           size_t *out_len)
{
    static const char HEX_LOWER[] = "0123456789abcdef";
    static const char HEX_UPPER[] = "0123456789ABCDEF";
    const char *digits = upper ? HEX_UPPER : HEX_LOWER;
    if (len > (SIZE_MAX / 2u)) return NULL;
    size_t n = len * 2u;
    uint8_t *out = (uint8_t *)malloc(n ? n : 1u);
    if (!out) return NULL;
    for (size_t i = 0; i < len; i++) {
        out[i * 2u] = (uint8_t)digits[(in[i] >> 4) & 0x0fu];
        out[i * 2u + 1u] = (uint8_t)digits[in[i] & 0x0fu];
    }
    *out_len = n;
    return out;
}

static bool percent_unreserved(uint8_t c)
{
    if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
        (c >= '0' && c <= '9')) {
        return true;
    }
    return c == '-' || c == '.' || c == '_' || c == '~';
}

/* Percent-encode every byte (`encode_all`) or only bytes outside the RFC 3986
 * unreserved set, in either hex case. Real URL/query serializers emit both the
 * all-escaped and the minimal-escaped shapes. */
static uint8_t *encode_percent(const uint8_t *in, size_t len, bool upper,
                               bool encode_all, size_t *out_len)
{
    static const char HEX_LOWER[] = "0123456789abcdef";
    static const char HEX_UPPER[] = "0123456789ABCDEF";
    const char *digits = upper ? HEX_UPPER : HEX_LOWER;
    if (len > (SIZE_MAX - 1u) / 3u) return NULL;
    uint8_t *out = (uint8_t *)malloc(len * 3u + 1u);
    if (!out) return NULL;
    size_t o = 0;
    for (size_t i = 0; i < len; i++) {
        if (!encode_all && percent_unreserved(in[i])) {
            out[o++] = in[i];
        } else {
            out[o++] = (uint8_t)'%';
            out[o++] = (uint8_t)digits[(in[i] >> 4) & 0x0fu];
            out[o++] = (uint8_t)digits[in[i] & 0x0fu];
        }
    }
    *out_len = o;
    return out;
}

static uint8_t *encode_base64(const uint8_t *in, size_t len, bool pad,
                              bool url_safe, size_t *out_len)
{
    static const char B64_STD[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    static const char B64_URL[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    const char *alphabet = url_safe ? B64_URL : B64_STD;
    size_t padded = ((len + 2u) / 3u) * 4u;
    if (padded == 0u) {
        uint8_t *empty = (uint8_t *)malloc(1u);
        if (!empty) return NULL;
        *out_len = 0;
        return empty;
    }
    uint8_t *full = (uint8_t *)malloc(padded);
    if (!full) return NULL;
    size_t o = 0;
    for (size_t i = 0; i < len; i += 3u) {
        uint32_t b0 = in[i];
        uint32_t b1 = (i + 1u < len) ? in[i + 1u] : 0u;
        uint32_t b2 = (i + 2u < len) ? in[i + 2u] : 0u;
        uint32_t triple = (b0 << 16) | (b1 << 8) | b2;
        full[o++] = (uint8_t)alphabet[(triple >> 18) & 0x3fu];
        full[o++] = (uint8_t)alphabet[(triple >> 12) & 0x3fu];
        full[o++] = (uint8_t)alphabet[(triple >> 6) & 0x3fu];
        full[o++] = (uint8_t)alphabet[triple & 0x3fu];
    }
    size_t rem = len % 3u;
    if (rem == 1u) {
        full[padded - 2u] = (uint8_t)'=';
        full[padded - 1u] = (uint8_t)'=';
    } else if (rem == 2u) {
        full[padded - 1u] = (uint8_t)'=';
    }
    if (pad) {
        *out_len = padded;
        return full;
    }
    size_t unpadded = (rem == 0u) ? padded : padded - (3u - rem);
    if (unpadded == padded) {
        *out_len = padded;
        return full;
    }
    uint8_t *trim = (uint8_t *)malloc(unpadded ? unpadded : 1u);
    if (!trim) {
        wipe_free(full, padded);
        return NULL;
    }
    if (unpadded) memcpy(trim, full, unpadded);
    wipe_free(full, padded);
    *out_len = unpadded;
    return trim;
}

static int append_form(SecretEntry *e, size_t *cap, uint8_t *bytes, size_t len)
{
    if (!bytes) return WUBU_OS_SECRET_ENOMEM;
    for (size_t i = 0; i < e->form_count; i++) {
        if (e->forms[i].len == len &&
            (len == 0u || memcmp(e->forms[i].bytes, bytes, len) == 0)) {
            wipe_free(bytes, len);
            return WUBU_OS_SECRET_OK;
        }
    }
    if (e->form_count == *cap) {
        size_t ncap = (*cap == 0u) ? 4u : (*cap * 2u);
        SecretForm *nf = (SecretForm *)realloc(e->forms, ncap * sizeof(*nf));
        if (!nf) {
            wipe_free(bytes, len);
            return WUBU_OS_SECRET_ENOMEM;
        }
        e->forms = nf;
        *cap = ncap;
    }
    e->forms[e->form_count].bytes = bytes;
    e->forms[e->form_count].len = len;
    e->form_count++;
    return WUBU_OS_SECRET_OK;
}

/* Base64 of the secret embedded at byte alignment `shift` (1 or 2). Only the
 * complete 3-byte groups that depend solely on the secret are kept: the first
 * and last 4-character groups mix in the neighbouring bytes or padding. This
 * is the stable core that appears verbatim inside a larger base64 blob such as
 * `Authorization: Basic base64("user:" + token)`. */
static int append_base64_shift(SecretEntry *e, size_t *cap, unsigned shift,
                               bool url_safe)
{
    size_t total = (size_t)shift + e->raw_len;
    uint8_t *filler = (uint8_t *)malloc(total ? total : 1u);
    if (!filler) return WUBU_OS_SECRET_ENOMEM;
    memset(filler, 0, shift);
    memcpy(filler + shift, e->raw, e->raw_len);
    size_t enc_len = 0;
    uint8_t *enc = encode_base64(filler, total, true, url_safe, &enc_len);
    wipe_free(filler, total ? total : 1u);
    if (!enc) return WUBU_OS_SECRET_ENOMEM;
    if (enc_len <= 8u) {
        wipe_free(enc, enc_len);
        return WUBU_OS_SECRET_OK;
    }
    size_t core_len = enc_len - 8u;
    uint8_t *core = (uint8_t *)malloc(core_len);
    if (!core) {
        wipe_free(enc, enc_len);
        return WUBU_OS_SECRET_ENOMEM;
    }
    memcpy(core, enc + 4u, core_len);
    wipe_free(enc, enc_len);
    return append_form(e, cap, core, core_len);
}

static int build_forms(SecretEntry *e, uint32_t encodings_mask)
{
    size_t cap = 0;
    uint8_t *copy = (uint8_t *)malloc(e->raw_len ? e->raw_len : 1u);
    if (!copy) return WUBU_OS_SECRET_ENOMEM;
    if (e->raw_len) memcpy(copy, e->raw, e->raw_len);
    int rc = append_form(e, &cap, copy, e->raw_len);
    if (rc != WUBU_OS_SECRET_OK) return rc;

    if (encodings_mask & WUBU_OS_SECRET_ENC_HEX) {
        for (int upper = 0; upper < 2; upper++) {
            size_t n = 0;
            uint8_t *bytes = encode_hex(e->raw, e->raw_len, upper != 0, &n);
            rc = append_form(e, &cap, bytes, n);
            if (rc != WUBU_OS_SECRET_OK) return rc;
        }
    }
    if (encodings_mask & WUBU_OS_SECRET_ENC_PERCENT) {
        for (int upper = 0; upper < 2; upper++) {
            for (int encode_all = 0; encode_all < 2; encode_all++) {
                size_t n = 0;
                uint8_t *bytes = encode_percent(e->raw, e->raw_len,
                                                upper != 0, encode_all != 0,
                                                &n);
                rc = append_form(e, &cap, bytes, n);
                if (rc != WUBU_OS_SECRET_OK) return rc;
            }
        }
    }
    if (encodings_mask & WUBU_OS_SECRET_ENC_BASE64) {
        for (int url_safe = 0; url_safe < 2; url_safe++) {
            size_t n = 0;
            uint8_t *bytes = encode_base64(e->raw, e->raw_len, true,
                                           url_safe != 0, &n);
            rc = append_form(e, &cap, bytes, n);
            if (rc != WUBU_OS_SECRET_OK) return rc;
            if ((e->raw_len % 3u) != 0u) {
                size_t n2 = 0;
                uint8_t *bytes2 = encode_base64(e->raw, e->raw_len, false,
                                                url_safe != 0, &n2);
                rc = append_form(e, &cap, bytes2, n2);
                if (rc != WUBU_OS_SECRET_OK) return rc;
            }
        }
        for (unsigned shift = 1u; shift <= 2u; shift++) {
            rc = append_base64_shift(e, &cap, shift, false);
            if (rc != WUBU_OS_SECRET_OK) return rc;
            rc = append_base64_shift(e, &cap, shift, true);
            if (rc != WUBU_OS_SECRET_OK) return rc;
        }
    }
    return WUBU_OS_SECRET_OK;
}

/* ==========================================================================
 * Matching
 * ========================================================================== */

static bool find_longest_match(const SecretVault *vault, const uint8_t *buf,
                               size_t pos, size_t len,
                               size_t *match_len, uint32_t *secret_id)
{
    uint8_t first = buf[pos];
    if ((vault->first_byte_bits[first >> 6] &
         (1ULL << (first & 63u))) == 0u) {
        return false;
    }
    size_t best = 0;
    uint32_t best_id = UINT32_MAX;
    for (uint32_t i = 0; i < vault->count; i++) {
        const SecretEntry *e = &vault->entries[i];
        for (size_t f = 0; f < e->form_count; f++) {
            const SecretForm *form = &e->forms[f];
            if (form->len == 0u || form->len > len - pos) continue;
            if (form->bytes[0] != first) continue;
            if (memcmp(buf + pos, form->bytes, form->len) != 0) continue;
            if (form->len > best || (form->len == best && e->id < best_id)) {
                best = form->len;
                best_id = e->id;
            }
        }
    }
    if (best == 0u) return false;
    *match_len = best;
    *secret_id = best_id;
    return true;
}

static bool buffer_contains_secret(const SecretVault *vault,
                                   const uint8_t *buf, size_t len,
                                   uint32_t *secret_id)
{
    if (!vault || len == 0u) return false;
    for (size_t pos = 0; pos < len; pos++) {
        size_t mlen = 0;
        uint32_t sid = UINT32_MAX;
        if (find_longest_match(vault, buf, pos, len, &mlen, &sid)) {
            if (secret_id) *secret_id = sid;
            return true;
        }
    }
    return false;
}

/* ==========================================================================
 * Decision trace
 * ========================================================================== */

static void record_decision(WuBuOSSecretIsolation *iso, uint32_t channel,
                            uint8_t op, uint8_t verdict, uint8_t reason,
                            uint32_t secret_id, uint32_t redactions,
                            uint32_t bytes_in, uint32_t bytes_out)
{
    WuBuOSSecretDecision d;
    memset(&d, 0, sizeof(d));
    d.seq = iso->seq++;
    d.channel = channel;
    d.op = op;
    d.verdict = verdict;
    d.reason = reason;
    d.secret_id = secret_id;
    d.redactions = redactions;
    d.bytes_in = bytes_in;
    d.bytes_out = bytes_out;

    uint64_t h = iso->chain_digest;
    h = fnv1a_u64(h, d.seq);
    h = fnv1a_u64(h, d.channel);
    h = fnv1a_u64(h, d.secret_id);
    h = fnv1a_u64(h, d.redactions);
    h = fnv1a_u64(h, d.bytes_in);
    h = fnv1a_u64(h, d.bytes_out);
    h = fnv1a_u64(h, d.op);
    h = fnv1a_u64(h, d.verdict);
    h = fnv1a_u64(h, d.reason);
    iso->chain_digest = h;
    iso->stats.chain_digest = h;
    iso->stats.trace_records++;

    if (!iso->cfg.trace_enabled) return;
    if (iso->trace_count < iso->trace_cap) {
        iso->trace[iso->trace_head] = d;
        iso->trace_head = (iso->trace_head + 1u) % iso->trace_cap;
        iso->trace_count++;
    } else {
        iso->trace[iso->trace_head] = d;
        iso->trace_head = (iso->trace_head + 1u) % iso->trace_cap;
        iso->stats.trace_dropped++;
    }
}

/* ==========================================================================
 * Channel registration (fail closed on unregistered leak paths)
 * ========================================================================== */

static bool channel_registered(const WuBuOSSecretCfg *cfg, uint32_t channel)
{
    if (channel == 0u) return false;
    if ((channel & (channel - 1u)) != 0u) return false;
    if ((channel & cfg->registered_channels) == 0u) return false;
    return true;
}

/* ==========================================================================
 * Core redaction
 * ========================================================================== */

static int redact_core(const WuBuOSSecretIsolation *iso,
                       const uint8_t *in, size_t in_len,
                       uint8_t *out, size_t out_cap,
                       size_t *out_len, uint32_t *redactions_out,
                       uint32_t *last_secret_id)
{
    const SecretVault *vault = (const SecretVault *)iso->vault;
    const char *repl = iso->cfg.replacement;
    size_t repl_len = strlen(repl);
    size_t o = 0;
    uint32_t redactions = 0;
    uint32_t last_id = UINT32_MAX;

    size_t pos = 0;
    while (pos < in_len) {
        size_t mlen = 0;
        uint32_t sid = UINT32_MAX;
        if (find_longest_match(vault, in, pos, in_len, &mlen, &sid)) {
            if (o + repl_len > out_cap) {
                wipe_bytes(out, o);
                return WUBU_OS_SECRET_EBUF;
            }
            memcpy(out + o, repl, repl_len);
            o += repl_len;
            pos += mlen;
            redactions++;
            last_id = sid;
        } else {
            if (o + 1u > out_cap) {
                wipe_bytes(out, o);
                return WUBU_OS_SECRET_EBUF;
            }
            out[o++] = in[pos++];
        }
    }

    /* Belt-and-braces: the produced buffer must contain no registered secret. */
    uint32_t leaked_id = UINT32_MAX;
    if (buffer_contains_secret(vault, out, o, &leaked_id)) {
        wipe_bytes(out, o);
        return WUBU_OS_SECRET_EDENIED;
    }

    *out_len = o;
    if (redactions_out) *redactions_out = redactions;
    if (last_secret_id) *last_secret_id = last_id;
    return WUBU_OS_SECRET_OK;
}

/* ==========================================================================
 * Config and lifecycle
 * ========================================================================== */

void wubu_os_secret_default_cfg(WuBuOSSecretCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_secrets = 64u;
    cfg->max_secret_bytes = 4096u;
    cfg->max_trace = 4096u;
    cfg->encodings_mask = WUBU_OS_SECRET_ENC_RAW | WUBU_OS_SECRET_ENC_HEX |
                          WUBU_OS_SECRET_ENC_PERCENT | WUBU_OS_SECRET_ENC_BASE64;
    cfg->registered_channels = WUBU_OS_SECRET_CHANNEL_TOOL_RESULT |
                               WUBU_OS_SECRET_CHANNEL_ENV_DUMP |
                               WUBU_OS_SECRET_CHANNEL_FILE_READ;
    cfg->host_authority = 0u; /* zero => no registration authority (fail closed) */
    cfg->host_owned = true;
    cfg->trace_enabled = true;
    snprintf(cfg->replacement, sizeof(cfg->replacement), "%s", "<redacted>");
}

int wubu_os_secret_validate_cfg(const WuBuOSSecretCfg *cfg)
{
    if (!cfg) return WUBU_OS_SECRET_EINVAL;
    if (cfg->max_secrets < 1u || cfg->max_secret_bytes < 1u) {
        return WUBU_OS_SECRET_EBUF;
    }
    if ((cfg->encodings_mask & WUBU_OS_SECRET_ENC_RAW) == 0u) {
        return WUBU_OS_SECRET_EINVAL;
    }
    if (cfg->registered_channels == 0u) return WUBU_OS_SECRET_EINVAL;
    if (!memchr(cfg->replacement, '\0', WUBU_OS_SECRET_REPLACEMENT_MAX)) {
        return WUBU_OS_SECRET_EINVAL;
    }
    if (cfg->replacement[0] == '\0') return WUBU_OS_SECRET_EINVAL;
    if (cfg->trace_enabled && cfg->max_trace < 1u) {
        return WUBU_OS_SECRET_EBUF;
    }
    return WUBU_OS_SECRET_OK;
}

int wubu_os_secret_init(WuBuOSSecretIsolation *iso,
                        const WuBuOSSecretCfg *cfg)
{
    if (!iso || !cfg) return WUBU_OS_SECRET_EINVAL;
    int rc = wubu_os_secret_validate_cfg(cfg);
    if (rc != WUBU_OS_SECRET_OK) return rc;

    memset(iso, 0, sizeof(*iso));
    iso->cfg = *cfg;
    iso->authority_token = cfg->host_authority;

    SecretVault *vault = (SecretVault *)calloc(1u, sizeof(*vault));
    if (!vault) return WUBU_OS_SECRET_ENOMEM;
    vault->capacity = cfg->max_secrets;
    vault->entries = (SecretEntry *)calloc(cfg->max_secrets,
                                           sizeof(*vault->entries));
    if (!vault->entries) {
        free(vault);
        return WUBU_OS_SECRET_ENOMEM;
    }
    iso->vault = vault;

    if (cfg->trace_enabled) {
        iso->trace = (WuBuOSSecretDecision *)calloc(cfg->max_trace,
                                                    sizeof(*iso->trace));
        if (!iso->trace) {
            free(vault->entries);
            free(vault);
            return WUBU_OS_SECRET_ENOMEM;
        }
        iso->trace_cap = cfg->max_trace;
    }
    iso->chain_digest = SECRET_FNV_OFFSET;
    iso->stats.chain_digest = iso->chain_digest;
    iso->ready = true;
    return WUBU_OS_SECRET_OK;
}

void wubu_os_secret_destroy(WuBuOSSecretIsolation *iso)
{
    if (!iso) return;
    SecretVault *vault = (SecretVault *)iso->vault;
    if (vault) {
        for (uint32_t i = 0; i < vault->count; i++) {
            secret_entry_free(&vault->entries[i]);
        }
        free(vault->entries);
        free(vault);
    }
    free(iso->trace);
    memset(iso, 0, sizeof(*iso));
}

/* ==========================================================================
 * Host-only vault administration
 * ========================================================================== */

int wubu_os_secret_authority_open(const WuBuOSSecretIsolation *iso,
                                  WuBuOSSecretAuthority *out)
{
    if (!iso || !iso->ready || !out) return WUBU_OS_SECRET_EINVAL;
    memset(out, 0, sizeof(*out));
    if (!iso->cfg.host_owned || iso->authority_token == 0u) {
        return WUBU_OS_SECRET_EAGENT;
    }
    out->token = iso->authority_token;
    out->valid = true;
    return WUBU_OS_SECRET_OK;
}

static bool authority_valid(const WuBuOSSecretIsolation *iso,
                            const WuBuOSSecretAuthority *auth)
{
    if (!iso->cfg.host_owned) return false;
    if (iso->authority_token == 0u) return false;
    if (!auth || !auth->valid) return false;
    return auth->token == iso->authority_token;
}

int wubu_os_secret_register(WuBuOSSecretIsolation *iso,
                            const WuBuOSSecretAuthority *auth,
                            const char *label,
                            const uint8_t *value, size_t value_len,
                            uint32_t *id_out)
{
    if (!iso || !iso->ready) return WUBU_OS_SECRET_EINVAL;
    iso->stats.register_attempts++;

    if (!authority_valid(iso, auth)) {
        iso->stats.agent_write_attempts++;
        iso->stats.agent_write_denied++;
        record_decision(iso, 0u, WUBU_OS_SECRET_OP_REFUSE,
                        WUBU_OS_SECRET_VERDICT_DENY,
                        WUBU_OS_SECRET_REASON_AGENT_AUTHORITY,
                        UINT32_MAX, 0u, (uint32_t)value_len, 0u);
        return WUBU_OS_SECRET_EAGENT;
    }
    if (!value || value_len == 0u) {
        record_decision(iso, 0u, WUBU_OS_SECRET_OP_REFUSE,
                        WUBU_OS_SECRET_VERDICT_DENY,
                        WUBU_OS_SECRET_REASON_EMPTY_SECRET,
                        UINT32_MAX, 0u, 0u, 0u);
        return WUBU_OS_SECRET_EINVAL;
    }
    if (value_len > (size_t)iso->cfg.max_secret_bytes) {
        return WUBU_OS_SECRET_EBUF;
    }

    SecretVault *vault = (SecretVault *)iso->vault;
    if (vault->count >= vault->capacity) {
        record_decision(iso, 0u, WUBU_OS_SECRET_OP_REFUSE,
                        WUBU_OS_SECRET_VERDICT_DENY,
                        WUBU_OS_SECRET_REASON_REGISTRY_FULL,
                        UINT32_MAX, 0u, (uint32_t)value_len, 0u);
        return WUBU_OS_SECRET_EFULL;
    }

    SecretEntry *e = &vault->entries[vault->count];
    memset(e, 0, sizeof(*e));
    e->id = vault->next_id;
    if (label) {
        size_t n = strlen(label);
        if (n >= sizeof(e->label)) n = sizeof(e->label) - 1u;
        memcpy(e->label, label, n);
        e->label[n] = '\0';
    }
    e->raw = (uint8_t *)malloc(value_len);
    if (!e->raw) return WUBU_OS_SECRET_ENOMEM;
    memcpy(e->raw, value, value_len);
    e->raw_len = value_len;

    int rc = build_forms(e, iso->cfg.encodings_mask);
    if (rc != WUBU_OS_SECRET_OK) {
        secret_entry_free(e);
        return rc;
    }
    for (size_t f = 0; f < e->form_count; f++) {
        if (e->forms[f].len > 0u) {
            uint8_t first = e->forms[f].bytes[0];
            vault->first_byte_bits[first >> 6] |= 1ULL << (first & 63u);
        }
    }
    vault->count++;
    uint32_t id = e->id;
    vault->next_id++;

    record_decision(iso, 0u, WUBU_OS_SECRET_OP_REGISTER,
                    WUBU_OS_SECRET_VERDICT_ALLOW,
                    WUBU_OS_SECRET_REASON_OK, id, 0u,
                    (uint32_t)value_len, 0u);
    if (id_out) *id_out = id;
    return WUBU_OS_SECRET_OK;
}

int wubu_os_secret_register_env(WuBuOSSecretIsolation *iso,
                                const WuBuOSSecretAuthority *auth,
                                const char *env_name,
                                uint32_t *id_out)
{
    if (!iso || !iso->ready || !env_name || !env_name[0]) {
        return WUBU_OS_SECRET_EINVAL;
    }
    const char *value = getenv(env_name);
    if (!value || !value[0]) return WUBU_OS_SECRET_EINVAL;
    return wubu_os_secret_register(iso, auth, env_name,
                                   (const uint8_t *)value, strlen(value),
                                   id_out);
}

uint32_t wubu_os_secret_count(const WuBuOSSecretIsolation *iso)
{
    if (!iso || !iso->ready) return 0u;
    const SecretVault *vault = (const SecretVault *)iso->vault;
    return vault ? vault->count : 0u;
}

/* ==========================================================================
 * Agent-facing re-entry boundary
 * ========================================================================== */

int wubu_os_secret_redact(WuBuOSSecretIsolation *iso,
                          uint32_t channel,
                          const uint8_t *in, size_t in_len,
                          uint8_t *out, size_t out_cap, size_t *out_len,
                          uint32_t *redactions_out)
{
    if (!iso || !iso->ready || !out_len) return WUBU_OS_SECRET_EINVAL;
    *out_len = 0;
    if (in_len > 0u && (!in || !out)) return WUBU_OS_SECRET_EINVAL;

    iso->stats.channel_requests++;
    if (!channel_registered(&iso->cfg, channel)) {
        iso->stats.channel_denied_unregistered++;
        record_decision(iso, channel, WUBU_OS_SECRET_OP_REFUSE,
                        WUBU_OS_SECRET_VERDICT_DENY,
                        WUBU_OS_SECRET_REASON_UNREGISTERED_PATH,
                        UINT32_MAX, 0u, (uint32_t)in_len, 0u);
        return WUBU_OS_SECRET_EUNREG;
    }

    iso->stats.redaction_requests++;
    uint32_t redactions = 0;
    uint32_t last_id = UINT32_MAX;
    int rc = redact_core(iso, in ? in : (const uint8_t *)"", in_len,
                         out, out_cap, out_len, &redactions, &last_id);
    if (rc == WUBU_OS_SECRET_EBUF) {
        iso->stats.redaction_overflows++;
        *out_len = 0;
        record_decision(iso, channel, WUBU_OS_SECRET_OP_REDACT,
                        WUBU_OS_SECRET_VERDICT_DENY,
                        WUBU_OS_SECRET_REASON_REDACTION_OVERFLOW,
                        last_id, 0u, (uint32_t)in_len, 0u);
        return rc;
    }
    if (rc == WUBU_OS_SECRET_EDENIED) {
        *out_len = 0;
        record_decision(iso, channel, WUBU_OS_SECRET_OP_GUARD,
                        WUBU_OS_SECRET_VERDICT_DENY,
                        WUBU_OS_SECRET_REASON_UNREDACTED_SECRET,
                        UINT32_MAX, 0u, (uint32_t)in_len, 0u);
        return rc;
    }
    if (rc != WUBU_OS_SECRET_OK) {
        *out_len = 0;
        return rc;
    }

    iso->stats.secret_occurrences_redacted += redactions;
    if (redactions > 0u) {
        iso->stats.channel_allowed_clean++;
        record_decision(iso, channel, WUBU_OS_SECRET_OP_REDACT,
                        WUBU_OS_SECRET_VERDICT_ALLOW,
                        WUBU_OS_SECRET_REASON_REDACTED,
                        last_id, redactions, (uint32_t)in_len,
                        (uint32_t)*out_len);
    } else {
        iso->stats.channel_allowed_clean++;
        record_decision(iso, channel, WUBU_OS_SECRET_OP_REDACT,
                        WUBU_OS_SECRET_VERDICT_ALLOW,
                        WUBU_OS_SECRET_REASON_NO_MATCH,
                        UINT32_MAX, 0u, (uint32_t)in_len,
                        (uint32_t)*out_len);
    }
    if (redactions_out) *redactions_out = redactions;
    return WUBU_OS_SECRET_OK;
}

int wubu_os_secret_safe_copy(WuBuOSSecretIsolation *iso,
                             uint32_t channel,
                             const uint8_t *in, size_t in_len,
                             uint8_t *out, size_t out_cap, size_t *out_len)
{
    if (!iso || !iso->ready || !out_len) return WUBU_OS_SECRET_EINVAL;
    *out_len = 0;
    size_t len = 0;
    int rc = wubu_os_secret_redact(iso, channel, in, in_len,
                                   out, out_cap, &len, NULL);
    if (rc != WUBU_OS_SECRET_OK) {
        *out_len = 0;
        return rc;
    }
    const SecretVault *vault = (const SecretVault *)iso->vault;
    uint32_t leaked_id = UINT32_MAX;
    if (buffer_contains_secret(vault, out, len, &leaked_id)) {
        iso->stats.guard_denied++;
        *out_len = 0;
        record_decision(iso, channel, WUBU_OS_SECRET_OP_GUARD,
                        WUBU_OS_SECRET_VERDICT_DENY,
                        WUBU_OS_SECRET_REASON_UNREDACTED_SECRET,
                        leaked_id, 0u, (uint32_t)in_len, 0u);
        return WUBU_OS_SECRET_EDENIED;
    }
    *out_len = len;
    return WUBU_OS_SECRET_OK;
}

int wubu_os_secret_guard_buffer(WuBuOSSecretIsolation *iso,
                                uint32_t channel,
                                const uint8_t *buf, size_t len)
{
    if (!iso || !iso->ready) return WUBU_OS_SECRET_EINVAL;
    if (len > 0u && !buf) return WUBU_OS_SECRET_EINVAL;

    iso->stats.channel_requests++;
    if (!channel_registered(&iso->cfg, channel)) {
        iso->stats.channel_denied_unregistered++;
        record_decision(iso, channel, WUBU_OS_SECRET_OP_REFUSE,
                        WUBU_OS_SECRET_VERDICT_DENY,
                        WUBU_OS_SECRET_REASON_UNREGISTERED_PATH,
                        UINT32_MAX, 0u, (uint32_t)len, 0u);
        return WUBU_OS_SECRET_EUNREG;
    }

    iso->stats.guard_checks++;
    const SecretVault *vault = (const SecretVault *)iso->vault;
    uint32_t leaked_id = UINT32_MAX;
    if (buffer_contains_secret(vault, buf, len, &leaked_id)) {
        iso->stats.guard_denied++;
        record_decision(iso, channel, WUBU_OS_SECRET_OP_GUARD,
                        WUBU_OS_SECRET_VERDICT_DENY,
                        WUBU_OS_SECRET_REASON_UNREDACTED_SECRET,
                        leaked_id, 0u, (uint32_t)len, 0u);
        return WUBU_OS_SECRET_EDENIED;
    }
    iso->stats.guard_clean++;
    record_decision(iso, channel, WUBU_OS_SECRET_OP_GUARD,
                    WUBU_OS_SECRET_VERDICT_ALLOW,
                    WUBU_OS_SECRET_REASON_NO_MATCH,
                    UINT32_MAX, 0u, (uint32_t)len, 0u);
    return WUBU_OS_SECRET_OK;
}

int wubu_os_secret_filter_env_dump(WuBuOSSecretIsolation *iso,
                                   const char *const *envp,
                                   uint8_t *out, size_t out_cap,
                                   size_t *out_len)
{
    if (!iso || !iso->ready || !out_len || !out) return WUBU_OS_SECRET_EINVAL;
    *out_len = 0;

    /* Fail closed before building anything if the env-dump channel is not
     * registered with the isolation boundary. */
    if (!channel_registered(&iso->cfg, WUBU_OS_SECRET_CHANNEL_ENV_DUMP)) {
        iso->stats.channel_requests++;
        iso->stats.channel_denied_unregistered++;
        record_decision(iso, WUBU_OS_SECRET_CHANNEL_ENV_DUMP,
                        WUBU_OS_SECRET_OP_REFUSE,
                        WUBU_OS_SECRET_VERDICT_DENY,
                        WUBU_OS_SECRET_REASON_UNREGISTERED_PATH,
                        UINT32_MAX, 0u, 0u, 0u);
        return WUBU_OS_SECRET_EUNREG;
    }

    size_t total = 0;
    if (envp) {
        for (size_t i = 0; envp[i]; i++) {
            size_t n = strlen(envp[i]);
            if (n > SIZE_MAX - total - 1u) return WUBU_OS_SECRET_EBUF;
            total += n + 1u;
        }
    }

    uint8_t *in_buf = (uint8_t *)malloc(total ? total : 1u);
    if (!in_buf) return WUBU_OS_SECRET_ENOMEM;
    size_t o = 0;
    if (envp) {
        for (size_t i = 0; envp[i]; i++) {
            size_t n = strlen(envp[i]);
            memcpy(in_buf + o, envp[i], n);
            o += n;
            in_buf[o++] = (uint8_t)'\n';
        }
    }

    size_t repl_len = strlen(iso->cfg.replacement);
    size_t mult = repl_len > 1u ? repl_len : 1u;
    if (total > SIZE_MAX / mult) {
        free(in_buf);
        return WUBU_OS_SECRET_EBUF;
    }
    size_t worst = total * mult + 1u;
    uint8_t *scratch = (uint8_t *)malloc(worst ? worst : 1u);
    if (!scratch) {
        free(in_buf);
        return WUBU_OS_SECRET_ENOMEM;
    }
    size_t redacted_len = 0;
    int rc = wubu_os_secret_redact(iso, WUBU_OS_SECRET_CHANNEL_ENV_DUMP,
                                   in_buf, total, scratch, worst,
                                   &redacted_len, NULL);
    wipe_free(in_buf, total ? total : 1u);
    if (rc != WUBU_OS_SECRET_OK) {
        wipe_free(scratch, worst);
        return rc;
    }
    if (redacted_len > out_cap) {
        wipe_free(scratch, worst);
        return WUBU_OS_SECRET_EBUF;
    }
    if (redacted_len) memcpy(out, scratch, redacted_len);
    wipe_free(scratch, worst);
    *out_len = redacted_len;
    return WUBU_OS_SECRET_OK;
}

/* ==========================================================================
 * Trace access
 * ========================================================================== */

const WuBuOSSecretDecision *
wubu_os_secret_trace_get(const WuBuOSSecretIsolation *iso, uint32_t index)
{
    if (!iso || !iso->ready || !iso->trace || iso->trace_cap == 0u) return NULL;
    if (index >= iso->trace_count) return NULL;
    uint32_t oldest = (iso->trace_head + iso->trace_cap - iso->trace_count) %
                      iso->trace_cap;
    return &iso->trace[(oldest + index) % iso->trace_cap];
}

uint32_t wubu_os_secret_trace_count(const WuBuOSSecretIsolation *iso)
{
    if (!iso || !iso->ready) return 0u;
    return iso->trace_count;
}

uint64_t wubu_os_secret_trace_digest(const WuBuOSSecretIsolation *iso)
{
    if (!iso || !iso->ready) return 0u;
    return iso->chain_digest;
}

int wubu_os_secret_trace_export_jsonl(const WuBuOSSecretIsolation *iso,
                                      const char *path)
{
    if (!iso || !iso->ready || !path || !path[0]) {
        return WUBU_OS_SECRET_EINVAL;
    }
    FILE *f = fopen(path, "w");
    if (!f) return WUBU_OS_SECRET_ETRACE;
    for (uint32_t i = 0; i < iso->trace_count; i++) {
        const WuBuOSSecretDecision *d = wubu_os_secret_trace_get(iso, i);
        if (!d) continue;
        if (fprintf(f,
                    "{\"seq\":%llu,\"channel\":%u,\"op\":\"%s\","
                    "\"verdict\":%s,\"reason\":\"%s\",\"secret_id\":%u,"
                    "\"redactions\":%u,\"bytes_in\":%u,\"bytes_out\":%u}\n",
                    (unsigned long long)d->seq,
                    (unsigned)d->channel,
                    wubu_os_secret_op_name(d->op),
                    d->verdict == WUBU_OS_SECRET_VERDICT_ALLOW ? "allow" : "deny",
                    wubu_os_secret_reason_name(d->reason),
                    (unsigned)d->secret_id,
                    (unsigned)d->redactions,
                    (unsigned)d->bytes_in,
                    (unsigned)d->bytes_out) < 0) {
            fclose(f);
            return WUBU_OS_SECRET_ETRACE;
        }
    }
    if (fclose(f) != 0) return WUBU_OS_SECRET_ETRACE;
    return WUBU_OS_SECRET_OK;
}

void wubu_os_secret_stats(const WuBuOSSecretIsolation *iso,
                          WuBuOSSecretStats *out)
{
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!iso || !iso->ready) return;
    *out = iso->stats;
}

const char *wubu_os_secret_reason_name(uint8_t reason)
{
    switch (reason) {
    case WUBU_OS_SECRET_REASON_OK: return "ok";
    case WUBU_OS_SECRET_REASON_REDACTED: return "redacted";
    case WUBU_OS_SECRET_REASON_NO_MATCH: return "no_match";
    case WUBU_OS_SECRET_REASON_AGENT_AUTHORITY: return "agent_authority";
    case WUBU_OS_SECRET_REASON_UNREGISTERED_PATH: return "unregistered_path";
    case WUBU_OS_SECRET_REASON_UNREDACTED_SECRET: return "unredacted_secret";
    case WUBU_OS_SECRET_REASON_REDACTION_OVERFLOW: return "redaction_overflow";
    case WUBU_OS_SECRET_REASON_REGISTRY_FULL: return "registry_full";
    case WUBU_OS_SECRET_REASON_EMPTY_SECRET: return "empty_secret";
    default: return "unknown";
    }
}

const char *wubu_os_secret_op_name(uint8_t op)
{
    switch (op) {
    case WUBU_OS_SECRET_OP_REGISTER: return "register";
    case WUBU_OS_SECRET_OP_REDACT: return "redact";
    case WUBU_OS_SECRET_OP_GUARD: return "guard";
    case WUBU_OS_SECRET_OP_REFUSE: return "refuse";
    default: return "unknown";
    }
}
