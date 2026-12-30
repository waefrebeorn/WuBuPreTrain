/*
 * wubu_wizard_trace_ingest.c -- Verified WuBuOS wizard-trace ingestion.
 *
 * Reads the canonical JSON Lines export produced by
 * wubu_os_resume_export_jsonl(), re-derives every per-record SHA-256 digest
 * and the prev_hash chain, enforces the schema / identity / step bounds, and
 * renders the accepted chain into a deterministic plain-text corpus that the
 * wizard trainers can read as raw bytes.
 *
 * The record digest is byte-for-byte the same construction used by
 * src/wubu_os_resume.c:
 *
 *   hash = SHA-256("wubu.os.resume.record" || prev_hash[32] || body[296])
 *
 * where body[296] is the little-endian canonical packing of
 * seq, step, kind, outcome, value, latency_us, tool[64], detail[192].
 */
#include "wubu_wizard_trace_ingest.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define TRACE_RECORD_BODY_BYTES 296u
#define TRACE_NUM_KEYS          13u

/* Must stay byte-identical to resume_record_tag in src/wubu_os_resume.c. */
static const char trace_record_tag[] = "wubu.os.resume.record";

/* ------------------------------------------------------------------------- */
/* Report helpers                                                            */
/* ------------------------------------------------------------------------- */

void wubu_wizard_trace_default_config(WuBuWizardTraceIngestConfig *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->min_step = 0u;
    cfg->max_step = UINT64_MAX;
    cfg->max_records = 1024u;
    cfg->pin_head = false;
    cfg->expected_head_hash = NULL;
    cfg->expected_records = 0u;
    cfg->outcome_policy = WUBU_WIZARD_TRACE_OUTCOME_KEEP_ALL;
}

int wubu_wizard_trace_validate_config(const WuBuWizardTraceIngestConfig *cfg)
{
    if (!cfg) return WUBU_WIZARD_TRACE_EINVAL;
    if (cfg->min_step > cfg->max_step) return WUBU_WIZARD_TRACE_EBOUND;
    if (cfg->max_records == 0u) return WUBU_WIZARD_TRACE_EINVAL;
    if (cfg->pin_head && !cfg->expected_head_hash) {
        return WUBU_WIZARD_TRACE_EINVAL;
    }
    if (cfg->outcome_policy != WUBU_WIZARD_TRACE_OUTCOME_KEEP_ALL &&
        cfg->outcome_policy != WUBU_WIZARD_TRACE_OUTCOME_ALLOW_ONLY &&
        cfg->outcome_policy != WUBU_WIZARD_TRACE_OUTCOME_PARTITION) {
        return WUBU_WIZARD_TRACE_EINVAL;
    }
    if (cfg->owner) {
        size_t n = strlen(cfg->owner);
        if (n >= WUBU_OS_RESUME_OWNER_MAX) return WUBU_WIZARD_TRACE_EINVAL;
    }
    if (cfg->task_id) {
        size_t n = strlen(cfg->task_id);
        if (n >= WUBU_OS_RESUME_TASK_MAX) return WUBU_WIZARD_TRACE_EINVAL;
    }
    return WUBU_WIZARD_TRACE_OK;
}

const char *wubu_wizard_trace_status_name(int status)
{
    switch (status) {
    case WUBU_WIZARD_TRACE_OK:      return "ok";
    case WUBU_WIZARD_TRACE_EINVAL:  return "invalid_argument";
    case WUBU_WIZARD_TRACE_EFORMAT: return "bad_format";
    case WUBU_WIZARD_TRACE_EHASH:   return "hash_mismatch";
    case WUBU_WIZARD_TRACE_EOWNER:  return "owner_mismatch";
    case WUBU_WIZARD_TRACE_ETASK:   return "task_mismatch";
    case WUBU_WIZARD_TRACE_EBOUND:  return "bound_violation";
    case WUBU_WIZARD_TRACE_ETORN:   return "torn_trace";
    case WUBU_WIZARD_TRACE_ENOMEM:  return "out_of_memory";
    case WUBU_WIZARD_TRACE_EIO:     return "io_error";
    case WUBU_WIZARD_TRACE_ESCHEMA: return "schema_mismatch";
    case WUBU_WIZARD_TRACE_EEMPTY:  return "empty_result";
    default:                        return "unknown";
    }
}

const char *wubu_wizard_trace_outcome_policy_name(
        WuBuWizardTraceOutcomePolicy policy)
{
    switch (policy) {
    case WUBU_WIZARD_TRACE_OUTCOME_KEEP_ALL:   return "keep-all";
    case WUBU_WIZARD_TRACE_OUTCOME_ALLOW_ONLY: return "allow-only";
    case WUBU_WIZARD_TRACE_OUTCOME_PARTITION:  return "partition";
    default:                                   return "unknown";
    }
}

int wubu_wizard_trace_outcome_policy_parse(
        const char *text, WuBuWizardTraceOutcomePolicy *out)
{
    if (!text || !out) return WUBU_WIZARD_TRACE_EINVAL;
    if (strcmp(text, "keep-all") == 0) {
        *out = WUBU_WIZARD_TRACE_OUTCOME_KEEP_ALL;
        return WUBU_WIZARD_TRACE_OK;
    }
    if (strcmp(text, "allow-only") == 0) {
        *out = WUBU_WIZARD_TRACE_OUTCOME_ALLOW_ONLY;
        return WUBU_WIZARD_TRACE_OK;
    }
    if (strcmp(text, "partition") == 0) {
        *out = WUBU_WIZARD_TRACE_OUTCOME_PARTITION;
        return WUBU_WIZARD_TRACE_OK;
    }
    return WUBU_WIZARD_TRACE_EINVAL;
}

/* ------------------------------------------------------------------------- */
/* Hex + little-endian helpers                                               */
/* ------------------------------------------------------------------------- */

static int trace_hex_nibble(char c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

int wubu_wizard_trace_parse_hex(const char *hex,
                                uint8_t out[WUBU_OS_RESUME_SHA256_BYTES])
{
    if (!hex || !out) return WUBU_WIZARD_TRACE_EINVAL;
    for (size_t i = 0u; i < WUBU_OS_RESUME_SHA256_BYTES; i++) {
        int hi = trace_hex_nibble(hex[i * 2u]);
        int lo = trace_hex_nibble(hex[i * 2u + 1u]);
        if (hi < 0 || lo < 0) return WUBU_WIZARD_TRACE_EFORMAT;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    if (hex[WUBU_OS_RESUME_SHA256_BYTES * 2u] != '\0') {
        return WUBU_WIZARD_TRACE_EFORMAT;
    }
    return WUBU_WIZARD_TRACE_OK;
}

void wubu_wizard_trace_format_hex(const uint8_t in[WUBU_OS_RESUME_SHA256_BYTES],
                                  char out[WUBU_OS_RESUME_HASH_HEX])
{
    static const char digits[] = "0123456789abcdef";
    if (!out) return;
    if (!in) {
        out[0] = '\0';
        return;
    }
    for (size_t i = 0u; i < WUBU_OS_RESUME_SHA256_BYTES; i++) {
        out[i * 2u] = digits[(in[i] >> 4) & 0x0Fu];
        out[i * 2u + 1u] = digits[in[i] & 0x0Fu];
    }
    out[WUBU_OS_RESUME_SHA256_BYTES * 2u] = '\0';
}

static void trace_put_u32(uint8_t *p, uint32_t v)
{
    for (unsigned i = 0u; i < 4u; i++) {
        p[i] = (uint8_t)((v >> (8u * i)) & 0xFFu);
    }
}

static void trace_put_u64(uint8_t *p, uint64_t v)
{
    for (unsigned i = 0u; i < 8u; i++) {
        p[i] = (uint8_t)((v >> (8u * i)) & 0xFFu);
    }
}

/* ------------------------------------------------------------------------- */
/* Strict single-line JSON object parser                                     */
/* ------------------------------------------------------------------------- */

typedef enum {
    TRACE_KEY_SCHEMA = 0,
    TRACE_KEY_OWNER,
    TRACE_KEY_TASK,
    TRACE_KEY_TOOL,
    TRACE_KEY_DETAIL,
    TRACE_KEY_PREV_HASH,
    TRACE_KEY_HASH,
    TRACE_KEY_SEQ,
    TRACE_KEY_STEP,
    TRACE_KEY_VALUE,
    TRACE_KEY_LATENCY,
    TRACE_KEY_KIND,
    TRACE_KEY_OUTCOME
} TraceKey;

typedef struct {
    bool     seen[TRACE_NUM_KEYS];
    char     schema[sizeof(WUBU_WIZARD_TRACE_SCHEMA) + 32u];
    char     owner[WUBU_OS_RESUME_OWNER_MAX];
    char     task_id[WUBU_OS_RESUME_TASK_MAX];
    char     tool[WUBU_OS_RESUME_TOOL_MAX];
    char     detail[WUBU_OS_RESUME_DETAIL_MAX];
    char     prev_hex[WUBU_OS_RESUME_HASH_HEX];
    char     hash_hex[WUBU_OS_RESUME_HASH_HEX];
    uint64_t seq;
    uint64_t step;
    uint64_t value;
    uint64_t latency_us;
    uint32_t kind;
    uint32_t outcome;
} TraceLine;

static int trace_key_from_slice(const char *s, size_t n)
{
    struct { const char *name; TraceKey key; } table[] = {
        { "schema",     TRACE_KEY_SCHEMA },
        { "owner",      TRACE_KEY_OWNER },
        { "task_id",    TRACE_KEY_TASK },
        { "tool",       TRACE_KEY_TOOL },
        { "detail",     TRACE_KEY_DETAIL },
        { "prev_hash",  TRACE_KEY_PREV_HASH },
        { "hash",       TRACE_KEY_HASH },
        { "seq",        TRACE_KEY_SEQ },
        { "step",       TRACE_KEY_STEP },
        { "value",      TRACE_KEY_VALUE },
        { "latency_us", TRACE_KEY_LATENCY },
        { "kind",       TRACE_KEY_KIND },
        { "outcome",    TRACE_KEY_OUTCOME }
    };
    for (size_t i = 0u; i < sizeof(table) / sizeof(table[0]); i++) {
        size_t len = strlen(table[i].name);
        if (len == n && memcmp(table[i].name, s, n) == 0) return (int)table[i].key;
    }
    return -1;
}

static int trace_utf8_emit(uint32_t cp, char *dst, size_t cap, size_t *pos)
{
    if (cp == 0u) return WUBU_WIZARD_TRACE_EFORMAT;
    unsigned char bytes[4];
    size_t n;
    if (cp <= 0x7Fu) {
        bytes[0] = (unsigned char)cp; n = 1u;
    } else if (cp <= 0x7FFu) {
        bytes[0] = (unsigned char)(0xC0u | (cp >> 6));
        bytes[1] = (unsigned char)(0x80u | (cp & 0x3Fu));
        n = 2u;
    } else if (cp <= 0xFFFFu) {
        bytes[0] = (unsigned char)(0xE0u | (cp >> 12));
        bytes[1] = (unsigned char)(0x80u | ((cp >> 6) & 0x3Fu));
        bytes[2] = (unsigned char)(0x80u | (cp & 0x3Fu));
        n = 3u;
    } else {
        bytes[0] = (unsigned char)(0xF0u | (cp >> 18));
        bytes[1] = (unsigned char)(0x80u | ((cp >> 12) & 0x3Fu));
        bytes[2] = (unsigned char)(0x80u | ((cp >> 6) & 0x3Fu));
        bytes[3] = (unsigned char)(0x80u | (cp & 0x3Fu));
        n = 4u;
    }
    if (*pos + n >= cap) return WUBU_WIZARD_TRACE_EFORMAT;
    memcpy(dst + *pos, bytes, n);
    *pos += n;
    return WUBU_WIZARD_TRACE_OK;
}

static int trace_hex4(const char *p, uint32_t *out)
{
    uint32_t v = 0u;
    for (size_t i = 0u; i < 4u; i++) {
        int nib = trace_hex_nibble(p[i]);
        if (nib < 0) return WUBU_WIZARD_TRACE_EFORMAT;
        v = (v << 4) | (uint32_t)nib;
    }
    *out = v;
    return WUBU_WIZARD_TRACE_OK;
}

/* Parse one JSON string at *pp (which points at the opening quote). */
static int trace_parse_string(const char **pp, char *dst, size_t cap)
{
    if (!pp || !*pp || !dst || cap == 0u) return WUBU_WIZARD_TRACE_EINVAL;
    const char *p = *pp;
    if (*p != '"') return WUBU_WIZARD_TRACE_EFORMAT;
    p++;
    size_t pos = 0u;
    while (*p != '\0') {
        unsigned char c = (unsigned char)*p;
        if (c == '"') {
            dst[pos] = '\0';
            *pp = p + 1;
            return WUBU_WIZARD_TRACE_OK;
        }
        if (c < 0x20u) return WUBU_WIZARD_TRACE_EFORMAT;
        if (c == '\\') {
            p++;
            char esc = *p++;
            if (esc == '\0') return WUBU_WIZARD_TRACE_EFORMAT;
            char out = '\0';
            switch (esc) {
            case '"': out = '"'; break;
            case '\\': out = '\\'; break;
            case '/': out = '/'; break;
            case 'b': out = '\b'; break;
            case 'f': out = '\f'; break;
            case 'n': out = '\n'; break;
            case 'r': out = '\r'; break;
            case 't': out = '\t'; break;
            case 'u': {
                uint32_t cp = 0u;
                int rc = trace_hex4(p, &cp);
                if (rc != WUBU_WIZARD_TRACE_OK) return rc;
                p += 4;
                if (cp >= 0xD800u && cp <= 0xDBFFu) {
                    if (p[0] != '\\' || p[1] != 'u') return WUBU_WIZARD_TRACE_EFORMAT;
                    uint32_t lo = 0u;
                    rc = trace_hex4(p + 2, &lo);
                    if (rc != WUBU_WIZARD_TRACE_OK) return rc;
                    if (lo < 0xDC00u || lo > 0xDFFFu) {
                        return WUBU_WIZARD_TRACE_EFORMAT;
                    }
                    p += 6;
                    cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                    return WUBU_WIZARD_TRACE_EFORMAT;
                }
                rc = trace_utf8_emit(cp, dst, cap, &pos);
                if (rc != WUBU_WIZARD_TRACE_OK) return rc;
                continue;
            }
            default:
                return WUBU_WIZARD_TRACE_EFORMAT;
            }
            if (pos + 1u >= cap) return WUBU_WIZARD_TRACE_EFORMAT;
            dst[pos++] = out;
            continue;
        }
        if (pos + 1u >= cap) return WUBU_WIZARD_TRACE_EFORMAT;
        dst[pos++] = (char)c;
        p++;
    }
    return WUBU_WIZARD_TRACE_EFORMAT; /* unterminated string */
}

static int trace_parse_u64(const char **pp, uint64_t *out)
{
    const char *p = *pp;
    if (*p < '0' || *p > '9') return WUBU_WIZARD_TRACE_EFORMAT;
    if (*p == '0' && p[1] >= '0' && p[1] <= '9') return WUBU_WIZARD_TRACE_EFORMAT;
    uint64_t v = 0u;
    size_t digits = 0u;
    while (*p >= '0' && *p <= '9') {
        uint64_t d = (uint64_t)(*p - '0');
        if (v > (UINT64_MAX - d) / 10u) return WUBU_WIZARD_TRACE_EFORMAT;
        v = v * 10u + d;
        digits++;
        p++;
    }
    if (digits == 0u) return WUBU_WIZARD_TRACE_EFORMAT;
    *out = v;
    *pp = p;
    return WUBU_WIZARD_TRACE_OK;
}

static void trace_skip_ws(const char **pp)
{
    const char *p = *pp;
    while (*p == ' ' || *p == '\t') p++;
    *pp = p;
}

static int trace_resolve_kind(const char *s, uint32_t *out)
{
    if (strcmp(s, "tool_step") == 0) { *out = WUBU_OS_PROV_TOOL_STEP; return 0; }
    if (strcmp(s, "permission") == 0) { *out = WUBU_OS_PROV_PERMISSION; return 0; }
    return -1;
}

static int trace_resolve_outcome(const char *s, uint32_t *out)
{
    if (strcmp(s, "allow") == 0) { *out = WUBU_OS_PROV_ALLOW; return 0; }
    if (strcmp(s, "deny") == 0) { *out = WUBU_OS_PROV_DENY; return 0; }
    return -1;
}

/* Parse one complete JSONL record line (newline already stripped). */
static int trace_parse_line(const char *line, size_t len, TraceLine *out)
{
    if (!line || !out) return WUBU_WIZARD_TRACE_EINVAL;
    if (len == 0u || len > WUBU_WIZARD_TRACE_LINE_MAX) {
        return WUBU_WIZARD_TRACE_EFORMAT;
    }
    memset(out, 0, sizeof(*out));

    const char *p = line;
    const char *end = line + len;
    trace_skip_ws(&p);
    if (p >= end || *p != '{') return WUBU_WIZARD_TRACE_EFORMAT;
    p++;

    bool first = true;
    for (;;) {
        trace_skip_ws(&p);
        if (p >= end) return WUBU_WIZARD_TRACE_EFORMAT;
        if (*p == '}') {
            p++;
            break;
        }
        if (!first) {
            if (*p != ',') return WUBU_WIZARD_TRACE_EFORMAT;
            p++;
            trace_skip_ws(&p);
        }
        first = false;
        if (p >= end || *p != '"') return WUBU_WIZARD_TRACE_EFORMAT;
        char keybuf[64];
        int rc = trace_parse_string(&p, keybuf, sizeof(keybuf));
        if (rc != WUBU_WIZARD_TRACE_OK) return rc;
        trace_skip_ws(&p);
        if (p >= end || *p != ':') return WUBU_WIZARD_TRACE_EFORMAT;
        p++;
        trace_skip_ws(&p);
        if (p >= end) return WUBU_WIZARD_TRACE_EFORMAT;

        int key = trace_key_from_slice(keybuf, strlen(keybuf));
        if (key < 0) return WUBU_WIZARD_TRACE_EFORMAT;
        if (out->seen[key]) return WUBU_WIZARD_TRACE_EFORMAT;
        out->seen[key] = true;

        if (key == TRACE_KEY_SEQ || key == TRACE_KEY_STEP ||
            key == TRACE_KEY_VALUE || key == TRACE_KEY_LATENCY) {
            uint64_t v = 0u;
            rc = trace_parse_u64(&p, &v);
            if (rc != WUBU_WIZARD_TRACE_OK) return rc;
            if (key == TRACE_KEY_SEQ) out->seq = v;
            else if (key == TRACE_KEY_STEP) out->step = v;
            else if (key == TRACE_KEY_VALUE) out->value = v;
            else out->latency_us = v;
        } else {
            char *dst = NULL;
            size_t cap = 0u;
            switch (key) {
            case TRACE_KEY_SCHEMA:    dst = out->schema;   cap = sizeof(out->schema); break;
            case TRACE_KEY_OWNER:     dst = out->owner;    cap = sizeof(out->owner); break;
            case TRACE_KEY_TASK:      dst = out->task_id;  cap = sizeof(out->task_id); break;
            case TRACE_KEY_TOOL:      dst = out->tool;     cap = sizeof(out->tool); break;
            case TRACE_KEY_DETAIL:    dst = out->detail;   cap = sizeof(out->detail); break;
            case TRACE_KEY_PREV_HASH: dst = out->prev_hex; cap = sizeof(out->prev_hex); break;
            case TRACE_KEY_HASH:      dst = out->hash_hex; cap = sizeof(out->hash_hex); break;
            case TRACE_KEY_KIND:
            case TRACE_KEY_OUTCOME: {
                char tmp[32];
                rc = trace_parse_string(&p, tmp, sizeof(tmp));
                if (rc != WUBU_WIZARD_TRACE_OK) return rc;
                if (key == TRACE_KEY_KIND) {
                    if (trace_resolve_kind(tmp, &out->kind) != 0) {
                        return WUBU_WIZARD_TRACE_EFORMAT;
                    }
                } else {
                    if (trace_resolve_outcome(tmp, &out->outcome) != 0) {
                        return WUBU_WIZARD_TRACE_EFORMAT;
                    }
                }
                continue;
            }
            default:
                return WUBU_WIZARD_TRACE_EFORMAT;
            }
            rc = trace_parse_string(&p, dst, cap);
            if (rc != WUBU_WIZARD_TRACE_OK) return rc;
        }
        trace_skip_ws(&p);
    }
    trace_skip_ws(&p);
    if (p != end) return WUBU_WIZARD_TRACE_EFORMAT;

    for (size_t i = 0u; i < TRACE_NUM_KEYS; i++) {
        if (!out->seen[i]) return WUBU_WIZARD_TRACE_EFORMAT;
    }
    if (strcmp(out->schema, WUBU_WIZARD_TRACE_SCHEMA) != 0) {
        return WUBU_WIZARD_TRACE_ESCHEMA;
    }
    if (out->kind != WUBU_OS_PROV_TOOL_STEP &&
        out->kind != WUBU_OS_PROV_PERMISSION) {
        return WUBU_WIZARD_TRACE_EFORMAT;
    }
    if (out->outcome != WUBU_OS_PROV_ALLOW &&
        out->outcome != WUBU_OS_PROV_DENY) {
        return WUBU_WIZARD_TRACE_EFORMAT;
    }
    if (out->owner[0] == '\0' || out->task_id[0] == '\0') {
        return WUBU_WIZARD_TRACE_EFORMAT;
    }
    if (strlen(out->prev_hex) != WUBU_OS_RESUME_SHA256_BYTES * 2u ||
        strlen(out->hash_hex) != WUBU_OS_RESUME_SHA256_BYTES * 2u) {
        return WUBU_WIZARD_TRACE_EFORMAT;
    }
    return WUBU_WIZARD_TRACE_OK;
}

/* ------------------------------------------------------------------------- */
/* Record digest verification                                                */
/* ------------------------------------------------------------------------- */

static void trace_encode_body(const TraceLine *rec,
                              uint8_t body[TRACE_RECORD_BODY_BYTES])
{
    memset(body, 0, TRACE_RECORD_BODY_BYTES);
    trace_put_u64(body + 0, rec->seq);
    trace_put_u64(body + 8, rec->step);
    trace_put_u32(body + 16, rec->kind);
    trace_put_u32(body + 20, rec->outcome);
    trace_put_u64(body + 24, rec->value);
    trace_put_u64(body + 32, rec->latency_us);
    memcpy(body + 40, rec->tool, WUBU_OS_RESUME_TOOL_MAX);
    memcpy(body + 104, rec->detail, WUBU_OS_RESUME_DETAIL_MAX);
}

static int trace_recompute_hash(const uint8_t prev[WUBU_OS_RESUME_SHA256_BYTES],
                                const TraceLine *rec,
                                uint8_t out[WUBU_OS_RESUME_SHA256_BYTES])
{
    uint8_t body[TRACE_RECORD_BODY_BYTES];
    trace_encode_body(rec, body);
    uint8_t msg[sizeof(trace_record_tag) - 1u +
                WUBU_OS_RESUME_SHA256_BYTES + TRACE_RECORD_BODY_BYTES];
    size_t pos = 0u;
    memcpy(msg + pos, trace_record_tag, sizeof(trace_record_tag) - 1u);
    pos += sizeof(trace_record_tag) - 1u;
    memcpy(msg + pos, prev, WUBU_OS_RESUME_SHA256_BYTES);
    pos += WUBU_OS_RESUME_SHA256_BYTES;
    memcpy(msg + pos, body, TRACE_RECORD_BODY_BYTES);
    pos += TRACE_RECORD_BODY_BYTES;
    if (wubu_os_resume_sha256(msg, pos, out) != WUBU_OS_RESUME_OK) {
        return WUBU_WIZARD_TRACE_EINVAL;
    }
    return WUBU_WIZARD_TRACE_OK;
}

/* ------------------------------------------------------------------------- */
/* Deterministic corpus builder                                              */
/* ------------------------------------------------------------------------- */

typedef struct {
    uint8_t *data;
    size_t   len;
    size_t   cap;
} TraceBuf;

static int trace_buf_reserve(TraceBuf *b, size_t extra)
{
    if (!b) return WUBU_WIZARD_TRACE_EINVAL;
    if (extra > SIZE_MAX - b->len) return WUBU_WIZARD_TRACE_ENOMEM;
    size_t need = b->len + extra;
    if (need <= b->cap) return WUBU_WIZARD_TRACE_OK;
    size_t cap = b->cap ? b->cap : 256u;
    while (cap < need) {
        if (cap > SIZE_MAX / 2u) { cap = need; break; }
        cap *= 2u;
    }
    uint8_t *p = (uint8_t *)realloc(b->data, cap);
    if (!p) return WUBU_WIZARD_TRACE_ENOMEM;
    b->data = p;
    b->cap = cap;
    return WUBU_WIZARD_TRACE_OK;
}

static int trace_buf_append(TraceBuf *b, const void *p, size_t n)
{
    int rc = trace_buf_reserve(b, n);
    if (rc != WUBU_WIZARD_TRACE_OK) return rc;
    if (n > 0u) memcpy(b->data + b->len, p, n);
    b->len += n;
    return WUBU_WIZARD_TRACE_OK;
}

static int trace_buf_puts(TraceBuf *b, const char *s)
{
    return trace_buf_append(b, s, strlen(s));
}

/* Render arbitrary record bytes as deterministic printable ASCII. */
static int trace_buf_append_escaped(TraceBuf *b, const char *s)
{
    static const char digits[] = "0123456789abcdef";
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        char tmp[4];
        if (*p == '\n') {
            if (trace_buf_puts(b, "\\n") != WUBU_WIZARD_TRACE_OK) return WUBU_WIZARD_TRACE_ENOMEM;
        } else if (*p == '\r') {
            if (trace_buf_puts(b, "\\r") != WUBU_WIZARD_TRACE_OK) return WUBU_WIZARD_TRACE_ENOMEM;
        } else if (*p == '\t') {
            if (trace_buf_puts(b, "\\t") != WUBU_WIZARD_TRACE_OK) return WUBU_WIZARD_TRACE_ENOMEM;
        } else if (*p == '\\') {
            if (trace_buf_puts(b, "\\\\") != WUBU_WIZARD_TRACE_OK) return WUBU_WIZARD_TRACE_ENOMEM;
        } else if (*p < 0x20u || *p >= 0x7Fu) {
            tmp[0] = '\\'; tmp[1] = 'x';
            tmp[2] = digits[(*p >> 4) & 0x0Fu];
            tmp[3] = digits[*p & 0x0Fu];
            int rc = trace_buf_append(b, tmp, sizeof(tmp));
            if (rc != WUBU_WIZARD_TRACE_OK) return rc;
        } else {
            char c = (char)*p;
            int rc = trace_buf_append(b, &c, 1u);
            if (rc != WUBU_WIZARD_TRACE_OK) return rc;
        }
    }
    return WUBU_WIZARD_TRACE_OK;
}

static int trace_buf_append_u64(TraceBuf *b, uint64_t v)
{
    char tmp[32];
    int n = snprintf(tmp, sizeof(tmp), "%llu", (unsigned long long)v);
    if (n < 0 || (size_t)n >= sizeof(tmp)) return WUBU_WIZARD_TRACE_EINVAL;
    return trace_buf_append(b, tmp, (size_t)n);
}

static int trace_append_record_line(TraceBuf *b, const TraceLine *rec)
{
    int rc = trace_buf_puts(b, "seq=");
    if (rc == WUBU_WIZARD_TRACE_OK) rc = trace_buf_append_u64(b, rec->seq);
    if (rc == WUBU_WIZARD_TRACE_OK) rc = trace_buf_puts(b, " step=");
    if (rc == WUBU_WIZARD_TRACE_OK) rc = trace_buf_append_u64(b, rec->step);
    if (rc == WUBU_WIZARD_TRACE_OK) rc = trace_buf_puts(b, " kind=");
    if (rc == WUBU_WIZARD_TRACE_OK) {
        rc = trace_buf_puts(b, wubu_os_resume_kind_name(rec->kind));
    }
    if (rc == WUBU_WIZARD_TRACE_OK) rc = trace_buf_puts(b, " outcome=");
    if (rc == WUBU_WIZARD_TRACE_OK) {
        rc = trace_buf_puts(b, wubu_os_resume_outcome_name(rec->outcome));
    }
    if (rc == WUBU_WIZARD_TRACE_OK) rc = trace_buf_puts(b, " tool=");
    if (rc == WUBU_WIZARD_TRACE_OK) rc = trace_buf_append_escaped(b, rec->tool);
    if (rc == WUBU_WIZARD_TRACE_OK) rc = trace_buf_puts(b, " value=");
    if (rc == WUBU_WIZARD_TRACE_OK) rc = trace_buf_append_u64(b, rec->value);
    if (rc == WUBU_WIZARD_TRACE_OK) rc = trace_buf_puts(b, " latency_us=");
    if (rc == WUBU_WIZARD_TRACE_OK) rc = trace_buf_append_u64(b, rec->latency_us);
    if (rc == WUBU_WIZARD_TRACE_OK) rc = trace_buf_puts(b, " detail=");
    if (rc == WUBU_WIZARD_TRACE_OK) rc = trace_buf_append_escaped(b, rec->detail);
    if (rc == WUBU_WIZARD_TRACE_OK) rc = trace_buf_puts(b, "\n");
    return rc;
}

/* ------------------------------------------------------------------------- */
/* Core ingestion                                                            */
/* ------------------------------------------------------------------------- */

/* Render one deterministic corpus from already-verified record lines. */
static int trace_build_corpus(const char *owner_pin, const char *task_pin,
                              uint64_t record_count,
                              const TraceBuf *record_block,
                              const uint8_t chain_head[WUBU_OS_RESUME_SHA256_BYTES],
                              TraceBuf *out)
{
    memset(out, 0, sizeof(*out));
    int rc = trace_buf_puts(out, WUBU_WIZARD_TRACE_SCHEMA);
    if (rc == WUBU_WIZARD_TRACE_OK) rc = trace_buf_puts(out, " owner=");
    if (rc == WUBU_WIZARD_TRACE_OK) rc = trace_buf_append_escaped(out, owner_pin);
    if (rc == WUBU_WIZARD_TRACE_OK) rc = trace_buf_puts(out, " task=");
    if (rc == WUBU_WIZARD_TRACE_OK) rc = trace_buf_append_escaped(out, task_pin);
    if (rc == WUBU_WIZARD_TRACE_OK) rc = trace_buf_puts(out, " records=");
    if (rc == WUBU_WIZARD_TRACE_OK) rc = trace_buf_append_u64(out, record_count);
    if (rc == WUBU_WIZARD_TRACE_OK) rc = trace_buf_puts(out, "\n");
    if (rc == WUBU_WIZARD_TRACE_OK && record_block && record_block->len > 0u) {
        rc = trace_buf_append(out, record_block->data, record_block->len);
    }
    if (rc == WUBU_WIZARD_TRACE_OK) rc = trace_buf_puts(out, "trace_head=");
    char head_hex[WUBU_OS_RESUME_HASH_HEX];
    wubu_wizard_trace_format_hex(chain_head, head_hex);
    if (rc == WUBU_WIZARD_TRACE_OK) rc = trace_buf_puts(out, head_hex);
    if (rc == WUBU_WIZARD_TRACE_OK) rc = trace_buf_puts(out, "\n");
    return rc;
}

typedef struct {
    TraceBuf full;
    TraceBuf allow;
    TraceBuf deny;
} TraceCorpora;

static void trace_corpora_free(TraceCorpora *c)
{
    if (!c) return;
    free(c->full.data);
    free(c->allow.data);
    free(c->deny.data);
    memset(c, 0, sizeof(*c));
}

static int trace_digest_buf(const TraceBuf *b,
                            uint8_t out[WUBU_OS_RESUME_SHA256_BYTES],
                            size_t *bytes_out)
{
    if (wubu_os_resume_sha256(b->data ? b->data : (const uint8_t *)"",
                              b->len, out) != WUBU_OS_RESUME_OK) {
        return WUBU_WIZARD_TRACE_EINVAL;
    }
    if (bytes_out) *bytes_out = b->len;
    return WUBU_WIZARD_TRACE_OK;
}

/*
 * Verify the entire trace and build all three deterministic corpora (full,
 * allow-only, deny-only).  Every record is verified before any policy is
 * applied; a policy can never hide a tampered record.  Emptiness for the
 * selected policy fails closed with WUBU_WIZARD_TRACE_EEMPTY.
 */
static int trace_ingest_core(const WuBuWizardTraceIngestConfig *cfg,
                             const char *jsonl, size_t len,
                             TraceCorpora *corpora,
                             WuBuWizardTraceIngestReport *report)
{
    WuBuWizardTraceIngestReport local;
    memset(&local, 0, sizeof(local));
    local.status = WUBU_WIZARD_TRACE_EINVAL;
    if (corpora) memset(corpora, 0, sizeof(*corpora));

    if (!cfg || !jsonl || !corpora) {
        if (report) *report = local;
        return WUBU_WIZARD_TRACE_EINVAL;
    }
    int rc = wubu_wizard_trace_validate_config(cfg);
    if (rc != WUBU_WIZARD_TRACE_OK) {
        local.status = rc;
        if (report) *report = local;
        return rc;
    }
    if (len == 0u) {
        local.status = WUBU_WIZARD_TRACE_ETORN;
        if (report) *report = local;
        return local.status;
    }

    TraceBuf record_block;
    TraceBuf allow_block;
    TraceBuf deny_block;
    memset(&record_block, 0, sizeof(record_block));
    memset(&allow_block, 0, sizeof(allow_block));
    memset(&deny_block, 0, sizeof(deny_block));

    uint8_t running[WUBU_OS_RESUME_SHA256_BYTES];
    memset(running, 0, sizeof(running));

    char owner_pin[WUBU_OS_RESUME_OWNER_MAX];
    char task_pin[WUBU_OS_RESUME_TASK_MAX];
    owner_pin[0] = '\0';
    task_pin[0] = '\0';
    if (cfg->owner && cfg->owner[0]) snprintf(owner_pin, sizeof(owner_pin), "%s", cfg->owner);
    if (cfg->task_id && cfg->task_id[0]) snprintf(task_pin, sizeof(task_pin), "%s", cfg->task_id);

    uint64_t prev_step = 0u;
    bool have_step = false;

    size_t pos = 0u;
    uint64_t index = 0u;
    rc = WUBU_WIZARD_TRACE_OK;
    while (pos < len) {
        const char *nl = (const char *)memchr(jsonl + pos, '\n', len - pos);
        if (!nl) {
            rc = WUBU_WIZARD_TRACE_ETORN;
            break;
        }
        size_t line_len = (size_t)(nl - (jsonl + pos));
        if (line_len > WUBU_WIZARD_TRACE_LINE_MAX) {
            rc = WUBU_WIZARD_TRACE_EFORMAT;
            break;
        }
        if (line_len > 0u && jsonl[pos + line_len - 1u] == '\r') {
            rc = WUBU_WIZARD_TRACE_EFORMAT;
            break;
        }
        if (line_len == 0u) {
            rc = WUBU_WIZARD_TRACE_EFORMAT;
            break;
        }
        if (index >= cfg->max_records) {
            rc = WUBU_WIZARD_TRACE_EBOUND;
            break;
        }

        char linebuf[WUBU_WIZARD_TRACE_LINE_MAX + 1u];
        memcpy(linebuf, jsonl + pos, line_len);
        linebuf[line_len] = '\0';

        TraceLine rec;
        int lrc = trace_parse_line(linebuf, line_len, &rec);
        if (lrc != WUBU_WIZARD_TRACE_OK) {
            rc = lrc;
            break;
        }

        if (owner_pin[0] == '\0') {
            snprintf(owner_pin, sizeof(owner_pin), "%s", rec.owner);
        } else if (strcmp(owner_pin, rec.owner) != 0) {
            rc = WUBU_WIZARD_TRACE_EOWNER;
            break;
        }
        if (task_pin[0] == '\0') {
            snprintf(task_pin, sizeof(task_pin), "%s", rec.task_id);
        } else if (strcmp(task_pin, rec.task_id) != 0) {
            rc = WUBU_WIZARD_TRACE_ETASK;
            break;
        }
        if (rec.seq != index) {
            rc = WUBU_WIZARD_TRACE_EFORMAT;
            break;
        }
        if (rec.step < cfg->min_step || rec.step > cfg->max_step ||
            (have_step && rec.step < prev_step)) {
            rc = WUBU_WIZARD_TRACE_EBOUND;
            break;
        }

        uint8_t prev_bytes[WUBU_OS_RESUME_SHA256_BYTES];
        int hrc = wubu_wizard_trace_parse_hex(rec.prev_hex, prev_bytes);
        if (hrc != WUBU_WIZARD_TRACE_OK) {
            rc = hrc;
            break;
        }
        if (memcmp(prev_bytes, running, WUBU_OS_RESUME_SHA256_BYTES) != 0) {
            rc = WUBU_WIZARD_TRACE_EHASH;
            break;
        }
        uint8_t declared[WUBU_OS_RESUME_SHA256_BYTES];
        hrc = wubu_wizard_trace_parse_hex(rec.hash_hex, declared);
        if (hrc != WUBU_WIZARD_TRACE_OK) {
            rc = hrc;
            break;
        }
        uint8_t recomputed[WUBU_OS_RESUME_SHA256_BYTES];
        hrc = trace_recompute_hash(prev_bytes, &rec, recomputed);
        if (hrc != WUBU_WIZARD_TRACE_OK) {
            rc = hrc;
            break;
        }
        if (memcmp(recomputed, declared, WUBU_OS_RESUME_SHA256_BYTES) != 0) {
            rc = WUBU_WIZARD_TRACE_EHASH;
            break;
        }

        /* Record is fully verified: render it into the full block and into
         * the per-outcome block that matches its verified outcome. */
        int brc = trace_append_record_line(&record_block, &rec);
        if (brc == WUBU_WIZARD_TRACE_OK) {
            if (rec.outcome == WUBU_OS_PROV_ALLOW) {
                brc = trace_append_record_line(&allow_block, &rec);
            } else {
                brc = trace_append_record_line(&deny_block, &rec);
            }
        }
        if (brc != WUBU_WIZARD_TRACE_OK) {
            rc = brc;
            break;
        }

        memcpy(running, recomputed, WUBU_OS_RESUME_SHA256_BYTES);
        prev_step = rec.step;
        have_step = true;
        local.accepted++;
        if (rec.outcome == WUBU_OS_PROV_ALLOW) local.allow_count++;
        if (rec.outcome == WUBU_OS_PROV_DENY) local.deny_count++;
        if (rec.kind == WUBU_OS_PROV_TOOL_STEP) local.tool_step_count++;
        if (rec.kind == WUBU_OS_PROV_PERMISSION) local.permission_count++;
        local.last_step = rec.step;
        index++;
        pos += line_len + 1u;
    }

    if (rc == WUBU_WIZARD_TRACE_OK && pos != len) {
        rc = WUBU_WIZARD_TRACE_ETORN;
    }
    if (rc == WUBU_WIZARD_TRACE_OK && local.accepted == 0u) {
        rc = WUBU_WIZARD_TRACE_ETORN;
    }
    if (rc == WUBU_WIZARD_TRACE_OK && cfg->pin_head) {
        if (memcmp(running, cfg->expected_head_hash,
                   WUBU_OS_RESUME_SHA256_BYTES) != 0) {
            rc = WUBU_WIZARD_TRACE_EHASH;
        }
    }
    if (rc == WUBU_WIZARD_TRACE_OK && cfg->expected_records > 0u &&
        local.accepted != cfg->expected_records) {
        rc = WUBU_WIZARD_TRACE_ETORN;
    }

    if (rc == WUBU_WIZARD_TRACE_OK) {
        /* Apply the outcome policy only after the whole chain verified. */
        switch (cfg->outcome_policy) {
        case WUBU_WIZARD_TRACE_OUTCOME_KEEP_ALL:
            local.records_kept = local.accepted;
            local.records_filtered = 0u;
            break;
        case WUBU_WIZARD_TRACE_OUTCOME_ALLOW_ONLY:
            local.records_kept = local.allow_count;
            local.records_filtered = local.deny_count;
            if (local.records_kept == 0u) {
                rc = WUBU_WIZARD_TRACE_EEMPTY;
            }
            break;
        case WUBU_WIZARD_TRACE_OUTCOME_PARTITION:
            local.records_kept = local.allow_count;
            local.records_filtered = local.deny_count;
            if (local.allow_count == 0u || local.deny_count == 0u) {
                rc = WUBU_WIZARD_TRACE_EEMPTY;
            }
            break;
        default:
            rc = WUBU_WIZARD_TRACE_EINVAL;
            break;
        }
    }

    if (rc != WUBU_WIZARD_TRACE_OK) {
        local.rejected++;
        local.status = rc;
        free(record_block.data);
        free(allow_block.data);
        free(deny_block.data);
        if (report) *report = local;
        return rc;
    }

    trace_corpora_free(corpora);
    rc = trace_build_corpus(owner_pin, task_pin, local.accepted, &record_block,
                            running, &corpora->full);
    if (rc == WUBU_WIZARD_TRACE_OK) {
        rc = trace_build_corpus(owner_pin, task_pin, local.allow_count,
                                &allow_block, running, &corpora->allow);
    }
    if (rc == WUBU_WIZARD_TRACE_OK) {
        rc = trace_build_corpus(owner_pin, task_pin, local.deny_count,
                                &deny_block, running, &corpora->deny);
    }
    free(record_block.data);
    free(allow_block.data);
    free(deny_block.data);
    if (rc != WUBU_WIZARD_TRACE_OK) {
        trace_corpora_free(corpora);
        local.rejected++;
        local.status = rc;
        if (report) *report = local;
        return rc;
    }

    memcpy(local.chain_head, running, WUBU_OS_RESUME_SHA256_BYTES);
    if (trace_digest_buf(&corpora->full, local.corpus_digest, NULL) !=
            WUBU_WIZARD_TRACE_OK ||
        trace_digest_buf(&corpora->allow, local.allow_corpus_digest,
                         &local.allow_corpus_bytes) != WUBU_WIZARD_TRACE_OK ||
        trace_digest_buf(&corpora->deny, local.deny_corpus_digest,
                         &local.deny_corpus_bytes) != WUBU_WIZARD_TRACE_OK) {
        trace_corpora_free(corpora);
        local.rejected++;
        local.status = WUBU_WIZARD_TRACE_EINVAL;
        if (report) *report = local;
        return local.status;
    }
    local.corpus_bytes = corpora->full.len;
    if (cfg->outcome_policy == WUBU_WIZARD_TRACE_OUTCOME_ALLOW_ONLY ||
        cfg->outcome_policy == WUBU_WIZARD_TRACE_OUTCOME_PARTITION) {
        memcpy(local.corpus_digest, local.allow_corpus_digest,
               WUBU_OS_RESUME_SHA256_BYTES);
        local.corpus_bytes = local.allow_corpus_bytes;
    }
    local.status = WUBU_WIZARD_TRACE_OK;
    if (report) *report = local;
    return WUBU_WIZARD_TRACE_OK;
}

int wubu_wizard_trace_ingest_buffer(const WuBuWizardTraceIngestConfig *cfg,
                                    const char *jsonl, size_t len,
                                    uint8_t **corpus_out, size_t *corpus_len,
                                    WuBuWizardTraceIngestReport *report)
{
    if (corpus_out) *corpus_out = NULL;
    if (corpus_len) *corpus_len = 0u;
    if (!cfg || !jsonl || !corpus_out || !corpus_len) {
        WuBuWizardTraceIngestReport local;
        memset(&local, 0, sizeof(local));
        local.status = WUBU_WIZARD_TRACE_EINVAL;
        if (report) *report = local;
        return WUBU_WIZARD_TRACE_EINVAL;
    }
    if (cfg->outcome_policy == WUBU_WIZARD_TRACE_OUTCOME_PARTITION) {
        WuBuWizardTraceIngestReport local;
        memset(&local, 0, sizeof(local));
        local.status = WUBU_WIZARD_TRACE_EINVAL;
        if (report) *report = local;
        return WUBU_WIZARD_TRACE_EINVAL;
    }

    TraceCorpora corpora;
    WuBuWizardTraceIngestReport local;
    memset(&local, 0, sizeof(local));
    int rc = trace_ingest_core(cfg, jsonl, len, &corpora, &local);
    if (rc != WUBU_WIZARD_TRACE_OK) {
        if (report) *report = local;
        return rc;
    }
    TraceBuf *chosen = (cfg->outcome_policy == WUBU_WIZARD_TRACE_OUTCOME_ALLOW_ONLY)
                           ? &corpora.allow : &corpora.full;
    *corpus_out = chosen->data;
    *corpus_len = chosen->len;
    chosen->data = NULL;
    chosen->len = 0u;
    trace_corpora_free(&corpora);
    if (report) *report = local;
    return WUBU_WIZARD_TRACE_OK;
}

int wubu_wizard_trace_ingest_partition_buffer(
        const WuBuWizardTraceIngestConfig *cfg,
        const char *jsonl, size_t len,
        uint8_t **allow_out, size_t *allow_len,
        uint8_t **deny_out, size_t *deny_len,
        WuBuWizardTraceIngestReport *report)
{
    if (allow_out) *allow_out = NULL;
    if (allow_len) *allow_len = 0u;
    if (deny_out) *deny_out = NULL;
    if (deny_len) *deny_len = 0u;
    WuBuWizardTraceIngestReport local;
    memset(&local, 0, sizeof(local));
    if (!cfg || !jsonl || !allow_out || !allow_len || !deny_out || !deny_len ||
        cfg->outcome_policy != WUBU_WIZARD_TRACE_OUTCOME_PARTITION) {
        local.status = WUBU_WIZARD_TRACE_EINVAL;
        if (report) *report = local;
        return WUBU_WIZARD_TRACE_EINVAL;
    }

    TraceCorpora corpora;
    int rc = trace_ingest_core(cfg, jsonl, len, &corpora, &local);
    if (rc != WUBU_WIZARD_TRACE_OK) {
        if (report) *report = local;
        return rc;
    }
    *allow_out = corpora.allow.data;
    *allow_len = corpora.allow.len;
    *deny_out = corpora.deny.data;
    *deny_len = corpora.deny.len;
    corpora.allow.data = NULL;
    corpora.allow.len = 0u;
    corpora.deny.data = NULL;
    corpora.deny.len = 0u;
    trace_corpora_free(&corpora);
    if (report) *report = local;
    return WUBU_WIZARD_TRACE_OK;
}

/* ------------------------------------------------------------------------- */
/* File I/O                                                                  */
/* ------------------------------------------------------------------------- */

static int trace_read_file(const char *path, char **out, size_t *out_len)
{
    if (!path || !out || !out_len) return WUBU_WIZARD_TRACE_EINVAL;
    FILE *fp = fopen(path, "rb");
    if (!fp) return WUBU_WIZARD_TRACE_EIO;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return WUBU_WIZARD_TRACE_EIO; }
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); return WUBU_WIZARD_TRACE_EIO; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return WUBU_WIZARD_TRACE_EIO; }
    size_t n = (size_t)sz;
    char *buf = (char *)malloc(n ? n : 1u);
    if (!buf) { fclose(fp); return WUBU_WIZARD_TRACE_ENOMEM; }
    size_t got = n ? fread(buf, 1u, n, fp) : 0u;
    fclose(fp);
    if (got != n) { free(buf); return WUBU_WIZARD_TRACE_ETORN; }
    *out = buf;
    *out_len = n;
    return WUBU_WIZARD_TRACE_OK;
}

int wubu_wizard_trace_ingest_file(const WuBuWizardTraceIngestConfig *cfg,
                                  const char *path,
                                  uint8_t **corpus_out, size_t *corpus_len,
                                  WuBuWizardTraceIngestReport *report)
{
    if (corpus_out) *corpus_out = NULL;
    if (corpus_len) *corpus_len = 0u;
    char *buf = NULL;
    size_t len = 0u;
    int rc = trace_read_file(path, &buf, &len);
    if (rc != WUBU_WIZARD_TRACE_OK) {
        WuBuWizardTraceIngestReport local;
        memset(&local, 0, sizeof(local));
        local.status = rc;
        local.rejected = 1u;
        if (report) *report = local;
        return rc;
    }
    rc = wubu_wizard_trace_ingest_buffer(cfg, buf, len, corpus_out, corpus_len, report);
    free(buf);
    return rc;
}

static int trace_write_file_atomic(const char *path, const uint8_t *buf, size_t len)
{
    if (!path || path[0] == '\0') return WUBU_WIZARD_TRACE_EINVAL;
    size_t plen = strlen(path);
    /* Suffix room for ".tmp." + pid + optional ".<attempt>" + NUL. */
    char *tmp = (char *)malloc(plen + 64u);
    if (!tmp) return WUBU_WIZARD_TRACE_ENOMEM;

    /*
     * Stage through an exclusive, non-following temp file in the target
     * directory.  A predictable "<path>.tmp.<pid>" alone is unsafe: a
     * pre-planted symlink there would be followed by fopen(), and a
     * pre-existing regular file would be truncated before rename().  O_EXCL
     * refuses to reuse any existing name (symlink or not); on collision we
     * advance to the next suffix instead of clobbering another writer.
     */
    int fd = -1;
    for (unsigned attempt = 0u; attempt < 1024u; attempt++) {
        if (attempt == 0u) {
            snprintf(tmp, plen + 64u, "%s.tmp.%ld", path, (long)getpid());
        } else {
            snprintf(tmp, plen + 64u, "%s.tmp.%ld.%u", path,
                     (long)getpid(), attempt);
        }
        fd = open(tmp, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC,
                  0600);
        if (fd >= 0) break;
        if (errno != EEXIST) {
            free(tmp);
            return WUBU_WIZARD_TRACE_EIO;
        }
    }
    if (fd < 0) {
        free(tmp);
        return WUBU_WIZARD_TRACE_EIO;
    }

    int rc = WUBU_WIZARD_TRACE_OK;
    size_t off = 0u;
    while (off < len) {
        ssize_t n = write(fd, buf + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            rc = WUBU_WIZARD_TRACE_EIO;
            break;
        }
        if (n == 0) {
            rc = WUBU_WIZARD_TRACE_EIO;
            break;
        }
        off += (size_t)n;
    }
    if (rc == WUBU_WIZARD_TRACE_OK && fsync(fd) != 0) {
        rc = WUBU_WIZARD_TRACE_EIO;
    }
    if (close(fd) != 0 && rc == WUBU_WIZARD_TRACE_OK) {
        rc = WUBU_WIZARD_TRACE_EIO;
    }
    if (rc == WUBU_WIZARD_TRACE_OK) {
        if (rename(tmp, path) != 0) rc = WUBU_WIZARD_TRACE_EIO;
    }
    if (rc != WUBU_WIZARD_TRACE_OK) (void)unlink(tmp);
    free(tmp);
    return rc;
}

int wubu_wizard_trace_ingest_to_file(const WuBuWizardTraceIngestConfig *cfg,
                                     const char *jsonl_path,
                                     const char *corpus_path,
                                     WuBuWizardTraceIngestReport *report)
{
    if (!corpus_path || corpus_path[0] == '\0') {
        return WUBU_WIZARD_TRACE_EINVAL;
    }
    uint8_t *corpus = NULL;
    size_t corpus_len = 0u;
    int rc = wubu_wizard_trace_ingest_file(cfg, jsonl_path, &corpus, &corpus_len,
                                           report);
    if (rc != WUBU_WIZARD_TRACE_OK) return rc;
    rc = trace_write_file_atomic(corpus_path, corpus, corpus_len);
    free(corpus);
    if (rc != WUBU_WIZARD_TRACE_OK && report) report->status = rc;
    return rc;
}

int wubu_wizard_trace_ingest_partition_files(
        const WuBuWizardTraceIngestConfig *cfg,
        const char *jsonl_path,
        const char *allow_path,
        const char *deny_path,
        WuBuWizardTraceIngestReport *report)
{
    if (!allow_path || allow_path[0] == '\0' ||
        !deny_path || deny_path[0] == '\0') {
        return WUBU_WIZARD_TRACE_EINVAL;
    }
    char *buf = NULL;
    size_t len = 0u;
    int rc = trace_read_file(jsonl_path, &buf, &len);
    if (rc != WUBU_WIZARD_TRACE_OK) {
        WuBuWizardTraceIngestReport local;
        memset(&local, 0, sizeof(local));
        local.status = rc;
        local.rejected = 1u;
        if (report) *report = local;
        return rc;
    }
    uint8_t *allow = NULL;
    size_t allow_len = 0u;
    uint8_t *deny = NULL;
    size_t deny_len = 0u;
    rc = wubu_wizard_trace_ingest_partition_buffer(cfg, buf, len,
                                                   &allow, &allow_len,
                                                   &deny, &deny_len, report);
    free(buf);
    if (rc != WUBU_WIZARD_TRACE_OK) return rc;
    rc = trace_write_file_atomic(allow_path, allow, allow_len);
    if (rc == WUBU_WIZARD_TRACE_OK) {
        rc = trace_write_file_atomic(deny_path, deny, deny_len);
        if (rc != WUBU_WIZARD_TRACE_OK) (void)unlink(allow_path);
    }
    free(allow);
    free(deny);
    if (rc != WUBU_WIZARD_TRACE_OK && report) report->status = rc;
    return rc;
}

void wubu_wizard_trace_free(uint8_t *corpus)
{
    free(corpus);
}

static void trace_json_puts(FILE *fp, const char *s)
{
    fputc('"', fp);
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
            if (*p == '"' || *p == '\\') {
                fputc('\\', fp);
                fputc((int)*p, fp);
            } else if (*p == '\n') {
                fputs("\\n", fp);
            } else if (*p == '\r') {
                fputs("\\r", fp);
            } else if (*p == '\t') {
                fputs("\\t", fp);
            } else if (*p < 0x20u) {
                fprintf(fp, "\\u%04x", (unsigned)*p);
            } else {
                fputc((int)*p, fp);
            }
        }
    }
    fputc('"', fp);
}

int wubu_wizard_trace_ingest_cli(const WuBuWizardTraceIngestConfig *cfg,
                                 const char *jsonl_path,
                                 const char *corpus_path,
                                 FILE *out)
{
    WuBuWizardTraceIngestReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_wizard_trace_ingest_to_file(cfg, jsonl_path, corpus_path, &rep);
    if (out) {
        char head_hex[WUBU_OS_RESUME_HASH_HEX];
        char digest_hex[WUBU_OS_RESUME_HASH_HEX];
        char allow_hex[WUBU_OS_RESUME_HASH_HEX];
        char deny_hex[WUBU_OS_RESUME_HASH_HEX];
        wubu_wizard_trace_format_hex(rep.chain_head, head_hex);
        wubu_wizard_trace_format_hex(rep.corpus_digest, digest_hex);
        wubu_wizard_trace_format_hex(rep.allow_corpus_digest, allow_hex);
        wubu_wizard_trace_format_hex(rep.deny_corpus_digest, deny_hex);
        fprintf(out,
                "{\"mode\":\"wizard_trace_ingest\",\"status\":%d,"
                "\"status_name\":\"%s\",\"policy\":\"%s\","
                "\"accepted\":%llu,\"rejected\":%llu,"
                "\"allow\":%llu,\"deny\":%llu,\"tool_step\":%llu,"
                "\"permission\":%llu,\"last_step\":%llu,"
                "\"records_kept\":%llu,\"records_filtered\":%llu,"
                "\"corpus_bytes\":%llu,\"corpus_sha256\":\"%s\","
                "\"allow_corpus_bytes\":%llu,\"allow_corpus_sha256\":\"%s\","
                "\"deny_corpus_bytes\":%llu,\"deny_corpus_sha256\":\"%s\","
                "\"chain_head\":\"%s\",\"corpus_path\":",
                rc, wubu_wizard_trace_status_name(rc),
                cfg ? wubu_wizard_trace_outcome_policy_name(cfg->outcome_policy)
                    : "unknown",
                (unsigned long long)rep.accepted,
                (unsigned long long)rep.rejected,
                (unsigned long long)rep.allow_count,
                (unsigned long long)rep.deny_count,
                (unsigned long long)rep.tool_step_count,
                (unsigned long long)rep.permission_count,
                (unsigned long long)rep.last_step,
                (unsigned long long)rep.records_kept,
                (unsigned long long)rep.records_filtered,
                (unsigned long long)rep.corpus_bytes,
                digest_hex,
                (unsigned long long)rep.allow_corpus_bytes, allow_hex,
                (unsigned long long)rep.deny_corpus_bytes, deny_hex,
                head_hex);
        trace_json_puts(out, corpus_path);
        fputs(",\"ok\":", out);
        fputs(rc == WUBU_WIZARD_TRACE_OK ? "true" : "false", out);
        fputs("}\n", out);
        fflush(out);
    }
    return rc;
}

int wubu_wizard_trace_ingest_cli_partition(
        const WuBuWizardTraceIngestConfig *cfg,
        const char *jsonl_path,
        const char *allow_path,
        const char *deny_path,
        FILE *out)
{
    WuBuWizardTraceIngestReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_wizard_trace_ingest_partition_files(cfg, jsonl_path,
                                                      allow_path, deny_path, &rep);
    if (out) {
        char head_hex[WUBU_OS_RESUME_HASH_HEX];
        char allow_hex[WUBU_OS_RESUME_HASH_HEX];
        char deny_hex[WUBU_OS_RESUME_HASH_HEX];
        wubu_wizard_trace_format_hex(rep.chain_head, head_hex);
        wubu_wizard_trace_format_hex(rep.allow_corpus_digest, allow_hex);
        wubu_wizard_trace_format_hex(rep.deny_corpus_digest, deny_hex);
        fprintf(out,
                "{\"mode\":\"wizard_trace_ingest_partition\",\"status\":%d,"
                "\"status_name\":\"%s\",\"policy\":\"partition\","
                "\"accepted\":%llu,\"rejected\":%llu,"
                "\"allow\":%llu,\"deny\":%llu,\"tool_step\":%llu,"
                "\"permission\":%llu,\"last_step\":%llu,"
                "\"records_kept\":%llu,\"records_filtered\":%llu,"
                "\"corpus_bytes\":%llu,\"corpus_sha256\":\"%s\","
                "\"allow_corpus_bytes\":%llu,\"allow_corpus_sha256\":\"%s\","
                "\"deny_corpus_bytes\":%llu,\"deny_corpus_sha256\":\"%s\","
                "\"chain_head\":\"%s\",\"corpus_path\":",
                rc, wubu_wizard_trace_status_name(rc),
                (unsigned long long)rep.accepted,
                (unsigned long long)rep.rejected,
                (unsigned long long)rep.allow_count,
                (unsigned long long)rep.deny_count,
                (unsigned long long)rep.tool_step_count,
                (unsigned long long)rep.permission_count,
                (unsigned long long)rep.last_step,
                (unsigned long long)rep.records_kept,
                (unsigned long long)rep.records_filtered,
                (unsigned long long)rep.allow_corpus_bytes, allow_hex,
                (unsigned long long)rep.allow_corpus_bytes, allow_hex,
                (unsigned long long)rep.deny_corpus_bytes, deny_hex,
                head_hex);
        trace_json_puts(out, allow_path);
        fputs(",\"allow_corpus_path\":", out);
        trace_json_puts(out, allow_path);
        fputs(",\"deny_corpus_path\":", out);
        trace_json_puts(out, deny_path);
        fputs(",\"ok\":", out);
        fputs(rc == WUBU_WIZARD_TRACE_OK ? "true" : "false", out);
        fputs("}\n", out);
        fflush(out);
    }
    return rc;
}
