/*
 * wubu_wizard_shard.c -- Pure C11 CPU Shard Ripper + Safetensors Header/Slice
 * Reader + Plato's Key Mother-Seed Projector for WuBu.
 *
 * No GPU, no full-model download. Every tensor is sliced from the shard with
 * a bounded read buffer (<= 16 MiB) and projected into the interior of the
 * target Poincare ball via a deterministic randomized-SVD spectral projection
 * followed by the geodesic exponential map exp_0.
 */
#include "wubu_wizard_shard.h"
#include "wubu_register.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>

#define WUBU_SHARD_PI 3.14159265358979323846264338327950288

/* ------------------------------------------------------------------------- *
 * dtype helpers
 * ------------------------------------------------------------------------- */

uint32_t wubu_shard_dtype_size(WuBuShardDtype dt)
{
    switch (dt) {
        case WUBU_SHARD_DTYPE_BF16: return 2u;
        case WUBU_SHARD_DTYPE_F16:  return 2u;
        case WUBU_SHARD_DTYPE_F32:  return 4u;
        default: return 0u;
    }
}

const char *wubu_shard_dtype_name(WuBuShardDtype dt)
{
    switch (dt) {
        case WUBU_SHARD_DTYPE_BF16: return "BF16";
        case WUBU_SHARD_DTYPE_F16:  return "F16";
        case WUBU_SHARD_DTYPE_F32:  return "F32";
        default: return "UNKNOWN";
    }
}

float wubu_bf16_to_f32(uint16_t bits)
{
    uint32_t u = ((uint32_t)bits) << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t wubu_f32_to_bf16(float f)
{
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        uint16_t out = (uint16_t)(u >> 16);
        if ((u & 0x007FFFFFu) != 0u) out |= 0x0040u;
        return out;
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

/* f16 conversions are shared with WuBuRegister (wubu_f16_to_f32 /
 * wubu_f32_to_f16) in src/wubu_register.c. */

/* ------------------------------------------------------------------------- *
 * Minimal strict JSON scanner for the safetensors tensor table
 * ------------------------------------------------------------------------- */

typedef struct { const char *p; const char *end; } JCur;

static void j_ws(JCur *c)
{
    while (c->p < c->end && (*c->p == ' ' || *c->p == '\t' ||
                             *c->p == '\n' || *c->p == '\r')) c->p++;
}

static int j_peek(JCur *c, char ch)
{
    j_ws(c);
    if (c->p >= c->end || *c->p != ch) return 0;
    c->p++;
    return 1;
}

static int j_string(JCur *c, char *out, size_t cap)
{
    j_ws(c);
    if (c->p >= c->end || *c->p != '"') return -1;
    c->p++;
    size_t n = 0u;
    while (c->p < c->end) {
        char ch = *c->p++;
        if (ch == '"') {
            if (out && cap) out[n < cap ? n : cap - 1u] = '\0';
            return 0;
        }
        if (ch == '\\') {
            if (c->p >= c->end) return -1;
            char e = *c->p++;
            switch (e) {
                case '"':  ch = '"';  break;
                case '\\': ch = '\\'; break;
                case '/':  ch = '/';  break;
                case 'b':  ch = '\b'; break;
                case 'f':  ch = '\f'; break;
                case 'n':  ch = '\n'; break;
                case 'r':  ch = '\r'; break;
                case 't':  ch = '\t'; break;
                case 'u':
                    if (c->end - c->p < 4) return -1;
                    c->p += 4;
                    ch = '?';
                    break;
                default: return -1;
            }
        }
        if (out && n + 1u < cap) out[n++] = ch;
    }
    return -1;
}

static int j_u64(JCur *c, uint64_t *out)
{
    j_ws(c);
    if (c->p >= c->end) return -1;
    if (*c->p == '-' || *c->p < '0' || *c->p > '9') return -1;
    uint64_t v = 0u;
    while (c->p < c->end && *c->p >= '0' && *c->p <= '9') {
        uint64_t d = (uint64_t)(*c->p - '0');
        if (v > (UINT64_MAX - d) / 10u) return -1;
        v = v * 10u + d;
        c->p++;
    }
    *out = v;
    return 0;
}

static int j_skip(JCur *c)
{
    j_ws(c);
    if (c->p >= c->end) return -1;
    char ch = *c->p;
    if (ch == '"') { char tmp[8]; return j_string(c, tmp, sizeof(tmp)); }
    if (ch == '{' || ch == '[') {
        char stack[64];
        int depth = 0;
        while (c->p < c->end) {
            char d = *c->p;
            if (d == '"') {
                char tmp[8];
                if (j_string(c, tmp, sizeof(tmp)) != 0) return -1;
                continue;
            }
            c->p++;
            if (d == '{' || d == '[') {
                if (depth >= (int)sizeof(stack)) return -1;
                stack[depth++] = (d == '{') ? '}' : ']';
            } else if (d == '}' || d == ']') {
                if (depth <= 0 || stack[--depth] != d) return -1;
                if (depth == 0) return 0;
            }
        }
        return -1;
    }
    while (c->p < c->end && *c->p != ',' && *c->p != '}' &&
           *c->p != ']' && *c->p != ' ' && *c->p != '\t' &&
           *c->p != '\n' && *c->p != '\r') c->p++;
    return 0;
}

static int parse_tensor_obj(JCur *c, WuBuShardTensorInfo *t)
{
    if (!j_peek(c, '{')) return -1;
    int have_dtype = 0, have_shape = 0, have_offsets = 0;
    for (;;) {
        j_ws(c);
        if (c->p < c->end && *c->p == '}') { c->p++; break; }
        char key[64];
        if (j_string(c, key, sizeof(key)) != 0) return -1;
        j_ws(c);
        if (c->p >= c->end || *c->p != ':') return -1;
        c->p++;
        if (strcmp(key, "dtype") == 0) {
            char ds[16];
            if (j_string(c, ds, sizeof(ds)) != 0) return -1;
            if      (strcmp(ds, "BF16") == 0) t->dtype = WUBU_SHARD_DTYPE_BF16;
            else if (strcmp(ds, "F16")  == 0) t->dtype = WUBU_SHARD_DTYPE_F16;
            else if (strcmp(ds, "F32")  == 0) t->dtype = WUBU_SHARD_DTYPE_F32;
            else return -1;
            have_dtype = 1;
        } else if (strcmp(key, "shape") == 0) {
            if (!j_peek(c, '[')) return -1;
            t->rank = 0u;
            for (;;) {
                j_ws(c);
                if (c->p < c->end && *c->p == ']') { c->p++; break; }
                if (t->rank >= WUBU_SHARD_MAX_RANK) return -1;
                uint64_t dim = 0u;
                if (j_u64(c, &dim) != 0) return -1;
                t->shape[t->rank++] = dim;
                j_ws(c);
                if (c->p < c->end && *c->p == ',') c->p++;
            }
            have_shape = 1;
        } else if (strcmp(key, "data_offsets") == 0) {
            if (!j_peek(c, '[')) return -1;
            for (int i = 0; i < 2; i++) {
                if (j_u64(c, &t->data_offsets[i]) != 0) return -1;
                j_ws(c);
                if (i == 0) {
                    if (c->p >= c->end || *c->p != ',') return -1;
                    c->p++;
                }
            }
            j_ws(c);
            if (c->p >= c->end || *c->p != ']') return -1;
            c->p++;
            have_offsets = 1;
        } else {
            if (j_skip(c) != 0) return -1;
        }
        j_ws(c);
        if (c->p < c->end && *c->p == ',') c->p++;
    }
    if (!have_dtype || !have_shape || !have_offsets) return -1;
    uint64_t numel = 1u;
    for (uint32_t i = 0u; i < t->rank; i++) {
        if (t->shape[i] != 0u && numel > UINT64_MAX / t->shape[i]) return -1;
        numel *= t->shape[i];
    }
    t->numel = numel;
    uint64_t esz = wubu_shard_dtype_size(t->dtype);
    if (esz == 0u || t->data_offsets[1] < t->data_offsets[0]) return -1;
    if (numel > UINT64_MAX / esz) return -1;
    if (t->data_offsets[1] - t->data_offsets[0] != numel * esz) return -1;
    return 0;
}

void wubu_shard_free(WuBuShard *s)
{
    if (!s) return;
    free(s->tensors);
    memset(s, 0, sizeof(*s));
}

void wubu_shard_validation_default_cfg(WuBuShardValidationCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_header_bytes = 64ULL * 1024ULL * 1024ULL;
    cfg->max_values_scan = 0u;
    cfg->require_finite = true;
    cfg->reject_duplicate_names = true;
    cfg->reject_overlapping_spans = true;
    cfg->reject_out_of_bounds = true;
}

void wubu_shard_validation_report_init(WuBuShardValidationReport *report)
{
    if (!report) return;
    memset(report, 0, sizeof(*report));
    report->ok = true;
}

static int validate_tensor_table(const WuBuShard *shard,
                                 const WuBuShardValidationCfg *cfg,
                                 WuBuShardValidationReport *report)
{
    int rc = 0;
    for (size_t i = 0u; i < shard->count; i++) {
        const WuBuShardTensorInfo *a = &shard->tensors[i];
        for (size_t j = 0u; j < i; j++) {
            const WuBuShardTensorInfo *b = &shard->tensors[j];
            if (strcmp(a->name, b->name) == 0) {
                report->duplicate_names++;
                if (cfg->reject_duplicate_names) rc = -1;
                break;
            }
        }
        if (a->data_offsets[1] < a->data_offsets[0]) continue;
        for (size_t j = 0u; j < i; j++) {
            const WuBuShardTensorInfo *b = &shard->tensors[j];
            if (b->data_offsets[1] < b->data_offsets[0]) continue;
            if (a->data_offsets[0] < a->data_offsets[1] &&
                b->data_offsets[0] < b->data_offsets[1] &&
                a->data_offsets[0] < b->data_offsets[1] &&
                b->data_offsets[0] < a->data_offsets[1]) {
                report->overlapping_spans++;
                if (cfg->reject_overlapping_spans) rc = -1;
                break;
            }
        }
    }
    return rc;
}

static int validate_bounds(const WuBuShard *shard, uint64_t file_size,
                           const WuBuShardValidationCfg *cfg,
                           WuBuShardValidationReport *report)
{
    int rc = 0;
    for (size_t i = 0u; i < shard->count; i++) {
        const WuBuShardTensorInfo *t = &shard->tensors[i];
        bool oob = false;
        if (t->data_offsets[1] < t->data_offsets[0]) {
            oob = true;
        } else if (shard->data_base > UINT64_MAX - t->data_offsets[1]) {
            oob = true;
        } else if (shard->data_base + t->data_offsets[1] > file_size) {
            oob = true;
        }
        if (t->data_len > UINT64_MAX - t->data_begin ||
            t->data_begin + t->data_len > file_size) {
            oob = true;
        }
        if (oob) {
            report->out_of_bounds_spans++;
            if (cfg->reject_out_of_bounds) rc = -1;
        }
    }
    return rc;
}

static int parse_header_buf_raw(const uint8_t *buf, size_t len, WuBuShard *out)
{
    if (!buf || !out || len < 8u) return -1;
    memset(out, 0, sizeof(*out));
    uint64_t hlen = 0u;
    for (int i = 0; i < 8; i++) hlen |= ((uint64_t)buf[i]) << (8 * i);
    if (hlen > (uint64_t)(len - 8u)) return -1;
    out->header_len = hlen;
    out->data_base = 8u + hlen;
    out->file_size = (uint64_t)len;

    JCur c;
    c.p = (const char *)(buf + 8);
    c.end = c.p + hlen;
    if (!j_peek(&c, '{')) { wubu_shard_free(out); return -1; }

    bool have_metadata = false;
    size_t cap = 0u;
    for (;;) {
        j_ws(&c);
        if (c.p < c.end && *c.p == '}') { c.p++; break; }
        char key[128];
        if (j_string(&c, key, sizeof(key)) != 0) { wubu_shard_free(out); return -1; }
        j_ws(&c);
        if (c.p >= c.end || *c.p != ':') { wubu_shard_free(out); return -1; }
        c.p++;
        if (strcmp(key, "__metadata__") == 0) {
            if (have_metadata) { wubu_shard_free(out); return -1; }
            j_ws(&c);
            if (c.p >= c.end || *c.p != '{') { wubu_shard_free(out); return -1; }
            if (j_skip(&c) != 0) { wubu_shard_free(out); return -1; }
            have_metadata = true;
        } else {
            WuBuShardTensorInfo t;
            memset(&t, 0, sizeof(t));
            snprintf(t.name, sizeof(t.name), "%s", key);
            if (parse_tensor_obj(&c, &t) != 0) { wubu_shard_free(out); return -1; }
            if (out->data_base > UINT64_MAX - t.data_offsets[0]) {
                wubu_shard_free(out); return -1;
            }
            t.data_begin = out->data_base + t.data_offsets[0];
            t.data_len   = t.data_offsets[1] - t.data_offsets[0];
            if (t.data_len > UINT64_MAX - t.data_begin) {
                wubu_shard_free(out); return -1;
            }
            if (out->count == cap) {
                size_t ncap = cap ? cap * 2u : 16u;
                WuBuShardTensorInfo *nt = (WuBuShardTensorInfo *)realloc(
                    out->tensors, ncap * sizeof(WuBuShardTensorInfo));
                if (!nt) { wubu_shard_free(out); return -1; }
                out->tensors = nt;
                cap = ncap;
            }
            out->tensors[out->count++] = t;
        }
        j_ws(&c);
        if (c.p < c.end && *c.p == ',') { c.p++; continue; }
        if (c.p < c.end && *c.p == '}') { c.p++; break; }
        wubu_shard_free(out);
        return -1;
    }
    j_ws(&c);
    if (c.p != c.end) { wubu_shard_free(out); return -1; }
    return 0;
}

int wubu_shard_parse_header_buf(const uint8_t *buf, size_t len, WuBuShard *out)
{
    if (parse_header_buf_raw(buf, len, out) != 0) return -1;
    WuBuShardValidationCfg cfg;
    wubu_shard_validation_default_cfg(&cfg);
    WuBuShardValidationReport report;
    wubu_shard_validation_report_init(&report);
    if (validate_tensor_table(out, &cfg, &report) != 0 || !report.ok) {
        wubu_shard_free(out);
        return -1;
    }
    return 0;
}

int wubu_shard_validate_manifest(const WuBuShard *shard, uint64_t file_size,
                                 const WuBuShardValidationCfg *cfg,
                                 WuBuShardValidationReport *report)
{
    if (!shard) return -1;
    WuBuShardValidationCfg def;
    if (!cfg) {
        wubu_shard_validation_default_cfg(&def);
        cfg = &def;
    }
    WuBuShardValidationReport local;
    if (!report) {
        wubu_shard_validation_report_init(&local);
        report = &local;
    }
    report->header_bytes = shard->header_len;
    report->tensors_checked = shard->count;
    int rc = 0;
    if (cfg->max_header_bytes > 0u && shard->header_len > cfg->max_header_bytes) rc = -1;
    if (validate_tensor_table(shard, cfg, report) != 0) rc = -1;
    if (validate_bounds(shard, file_size, cfg, report) != 0) rc = -1;
    if (rc != 0) report->ok = false;
    return (rc == 0 && report->ok) ? 0 : -1;
}

int wubu_shard_load_header_cfg(const char *path,
                               const WuBuShardValidationCfg *cfg,
                               WuBuShard *out,
                               WuBuShardValidationReport *report)
{
    if (!path || !out) return -1;
    WuBuShardValidationCfg def;
    if (!cfg) {
        wubu_shard_validation_default_cfg(&def);
        cfg = &def;
    }
    WuBuShardValidationReport local;
    if (!report) {
        wubu_shard_validation_report_init(&local);
        report = &local;
    }
    memset(out, 0, sizeof(*out));

    FILE *fp = fopen(path, "rb");
    if (!fp) { report->ok = false; return -1; }
    if (fseeko(fp, 0, SEEK_END) != 0) { fclose(fp); report->ok = false; return -1; }
    off_t fsz_off = ftello(fp);
    if (fsz_off < 0) { fclose(fp); report->ok = false; return -1; }
    uint64_t file_size = (uint64_t)fsz_off;
    if (file_size < 8u) { fclose(fp); report->ok = false; return -1; }
    if (fseeko(fp, 0, SEEK_SET) != 0) { fclose(fp); report->ok = false; return -1; }

    uint8_t lenb[8];
    if (fread(lenb, 1u, 8u, fp) != 8u) { fclose(fp); report->ok = false; return -1; }
    uint64_t hlen = 0u;
    for (int i = 0; i < 8; i++) hlen |= ((uint64_t)lenb[i]) << (8 * i);
    report->header_bytes = hlen;
    if (cfg->max_header_bytes > 0u && hlen > cfg->max_header_bytes) {
        fclose(fp); report->ok = false; return -1;
    }
    if (hlen > file_size - 8u) { fclose(fp); report->ok = false; return -1; }
    if (hlen > (uint64_t)(SIZE_MAX - 8u)) { fclose(fp); report->ok = false; return -1; }

    size_t total = (size_t)(8u + hlen);
    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) { fclose(fp); report->ok = false; return -1; }
    memcpy(buf, lenb, 8u);
    if (fread(buf + 8u, 1u, (size_t)hlen, fp) != (size_t)hlen) {
        free(buf); fclose(fp); report->ok = false; return -1;
    }
    fclose(fp);

    int rc = parse_header_buf_raw(buf, total, out);
    free(buf);
    if (rc != 0) { report->ok = false; return rc; }
    out->file_size = file_size;
    if (wubu_shard_validate_manifest(out, file_size, cfg, report) != 0) {
        wubu_shard_free(out);
        return -1;
    }
    return 0;
}

int wubu_shard_load_header(const char *path, WuBuShard *out)
{
    return wubu_shard_load_header_cfg(path, NULL, out, NULL);
}

const WuBuShardTensorInfo *wubu_shard_find(const WuBuShard *s, const char *name)
{
    if (!s || !name) return NULL;
    for (size_t i = 0u; i < s->count; i++) {
        if (strcmp(s->tensors[i].name, name) == 0) return &s->tensors[i];
    }
    return NULL;
}

/* ------------------------------------------------------------------------- *
 * Bounded streaming slice reader
 * ------------------------------------------------------------------------- */

static int file_read_at(FILE *fp, uint64_t off, void *dst, size_t n)
{
    if (n == 0u) return 0;
    if (fseeko(fp, (off_t)off, SEEK_SET) != 0) return -1;
    if (fread(dst, 1u, n, fp) != n) return -1;
    return 0;
}

static void decode_raw_to_f32(WuBuShardDtype dt, const uint8_t *raw,
                              size_t n_elems, float *dst)
{
    if (dt == WUBU_SHARD_DTYPE_F32) {
        for (size_t i = 0u; i < n_elems; i++) {
            uint32_t u = (uint32_t)raw[4u * i] |
                         ((uint32_t)raw[4u * i + 1u] << 8) |
                         ((uint32_t)raw[4u * i + 2u] << 16) |
                         ((uint32_t)raw[4u * i + 3u] << 24);
            float f = 0.0f;
            memcpy(&f, &u, sizeof(f));
            dst[i] = f;
        }
    } else {
        for (size_t i = 0u; i < n_elems; i++) {
            uint16_t h = (uint16_t)raw[2u * i] | ((uint16_t)raw[2u * i + 1u] << 8);
            dst[i] = (dt == WUBU_SHARD_DTYPE_BF16) ? wubu_bf16_to_f32(h)
                                                   : wubu_f16_to_f32(h);
        }
    }
}

int wubu_shard_read_tensor_slice(const char *path, const WuBuShard *shard,
                                 const WuBuShardTensorInfo *tensor,
                                 const uint64_t *start, const uint64_t *count,
                                 float *out, size_t out_cap, size_t *out_count)
{
    if (!path || !tensor || !out) return -1;
    uint64_t esz64 = wubu_shard_dtype_size(tensor->dtype);
    if (esz64 == 0u) return -1;
    if (tensor->numel > UINT64_MAX / esz64) return -1;
    if (tensor->numel * esz64 != tensor->data_len) return -1;
    if (tensor->data_len > UINT64_MAX - tensor->data_begin) return -1;
    uint64_t data_end = tensor->data_begin + tensor->data_len;
    if (shard && data_end > shard->file_size) return -1;
    size_t esz = (size_t)esz64;
    uint32_t rank = tensor->rank;

    if (rank == 0u) {
        if (out_cap < 1u) return -1;
        FILE *fp = fopen(path, "rb");
        if (!fp) return -1;
        uint8_t raw[8];
        if (file_read_at(fp, tensor->data_begin, raw, esz) != 0) { fclose(fp); return -1; }
        fclose(fp);
        decode_raw_to_f32(tensor->dtype, raw, 1u, out);
        if (out_count) *out_count = 1u;
        return 0;
    }
    if (!start || !count) return -1;

    size_t total = 1u;
    for (uint32_t i = 0u; i < rank; i++) {
        if (start[i] > tensor->shape[i] || count[i] > tensor->shape[i] - start[i]) return -1;
        if (count[i] != 0u && total > out_cap / (size_t)count[i]) return -1;
        total *= (size_t)count[i];
    }
    if (total > out_cap) return -1;
    if (total == 0u) { if (out_count) *out_count = 0u; return 0; }

    size_t inner = (size_t)count[rank - 1u];
    size_t outer_total = total / inner;

    uint64_t stride[WUBU_SHARD_MAX_RANK];
    stride[rank - 1u] = 1u;
    for (int i = (int)rank - 2; i >= 0; i--) {
        stride[i] = stride[i + 1] * tensor->shape[i + 1];
    }

    size_t max_chunk = (size_t)(WUBU_SHARD_SLICE_BUF_BYTES / esz64);
    if (max_chunk == 0u) max_chunk = 1u;
    size_t chunk_elems = (inner < max_chunk) ? inner : max_chunk;
    uint8_t *raw = (uint8_t *)malloc(chunk_elems * esz);
    if (!raw) return -1;

    FILE *fp = fopen(path, "rb");
    if (!fp) { free(raw); return -1; }

    for (size_t o = 0u; o < outer_total; o++) {
        size_t rem = o;
        uint64_t lin = 0u;
        for (int i = (int)rank - 2; i >= 0; i--) {
            size_t ci = rem % (size_t)count[i];
            rem /= (size_t)count[i];
            lin += ((uint64_t)start[i] + (uint64_t)ci) * stride[i];
        }
        lin += (uint64_t)start[rank - 1u];
        uint64_t base_byte = tensor->data_begin + lin * esz64;
        for (size_t off = 0u; off < inner; off += chunk_elems) {
            size_t n = inner - off;
            if (n > chunk_elems) n = chunk_elems;
            if (file_read_at(fp, base_byte + (uint64_t)off * esz64, raw, n * esz) != 0) {
                free(raw); fclose(fp); return -1;
            }
            decode_raw_to_f32(tensor->dtype, raw, n, out + o * inner + off);
        }
    }
    free(raw);
    fclose(fp);
    if (out_count) *out_count = total;
    return 0;
}

int wubu_shard_read_tensor_full(const char *path, const WuBuShard *shard,
                                const WuBuShardTensorInfo *tensor,
                                float *out, size_t out_cap, size_t *out_count)
{
    if (!tensor) return -1;
    uint64_t start[WUBU_SHARD_MAX_RANK];
    uint64_t count[WUBU_SHARD_MAX_RANK];
    for (uint32_t i = 0u; i < WUBU_SHARD_MAX_RANK; i++) {
        start[i] = 0u;
        count[i] = (i < tensor->rank) ? tensor->shape[i] : 1u;
    }
    return wubu_shard_read_tensor_slice(path, shard, tensor, start, count,
                                        out, out_cap, out_count);
}

static void count_nonfinite_f32(const float *buf, size_t n,
                                uint64_t *nan_count, uint64_t *inf_count)
{
    for (size_t i = 0u; i < n; i++) {
        if (isnan(buf[i])) (*nan_count)++;
        else if (isinf(buf[i])) (*inf_count)++;
    }
}

static int scan_tensor_values(const char *path, const WuBuShard *shard,
                              const WuBuShardTensorInfo *tensor,
                              float *buf, size_t scan_cap,
                              WuBuShardValidationReport *report)
{
    if (tensor->numel == 0u) return 0;
    if (tensor->rank == 0u) {
        size_t got = 0u;
        if (wubu_shard_read_tensor_slice(path, shard, tensor, NULL, NULL,
                                         buf, 1u, &got) != 0 || got != 1u) {
            return -1;
        }
        report->values_scanned += (uint64_t)got;
        count_nonfinite_f32(buf, got, &report->nan_values, &report->inf_values);
        return 0;
    }

    uint64_t last = tensor->shape[tensor->rank - 1u];
    if (last == 0u) return 0;
    uint64_t rows_dim = (tensor->rank >= 2u) ? tensor->shape[tensor->rank - 2u] : 1u;
    if (rows_dim == 0u) return 0;
    if (rows_dim > UINT64_MAX / last) return -1;
    uint64_t row_block = rows_dim * last;
    uint64_t lead_total = tensor->numel / row_block;
    if (lead_total * row_block != tensor->numel) return -1;

    uint64_t start[WUBU_SHARD_MAX_RANK];
    uint64_t count[WUBU_SHARD_MAX_RANK];

    for (uint64_t lead = 0u; lead < lead_total; lead++) {
        for (uint32_t i = 0u; i < WUBU_SHARD_MAX_RANK; i++) {
            start[i] = 0u;
            count[i] = 1u;
        }
        uint64_t rem = lead;
        for (int i = (int)tensor->rank - 3; i >= 0; i--) {
            uint64_t dim = tensor->shape[i];
            if (dim == 0u) return -1;
            start[i] = rem % dim;
            rem /= dim;
        }
        if (rem != 0u) return -1;

        if (tensor->rank == 1u) {
            for (uint64_t off = 0u; off < last; ) {
                uint64_t remain = last - off;
                size_t n = (remain < (uint64_t)scan_cap) ? (size_t)remain : scan_cap;
                start[0] = off;
                count[0] = (uint64_t)n;
                size_t got = 0u;
                if (wubu_shard_read_tensor_slice(path, shard, tensor, start, count,
                                                 buf, scan_cap, &got) != 0 ||
                    got != n) {
                    return -1;
                }
                report->values_scanned += (uint64_t)got;
                count_nonfinite_f32(buf, got, &report->nan_values, &report->inf_values);
                off += (uint64_t)n;
            }
            continue;
        }

        if (last <= (uint64_t)scan_cap) {
            uint64_t max_rows = (uint64_t)scan_cap / last;
            if (max_rows == 0u) max_rows = 1u;
            for (uint64_t row = 0u; row < rows_dim; ) {
                uint64_t take = rows_dim - row;
                if (take > max_rows) take = max_rows;
                start[tensor->rank - 2u] = row;
                start[tensor->rank - 1u] = 0u;
                count[tensor->rank - 2u] = take;
                count[tensor->rank - 1u] = last;
                uint64_t need = take * last;
                size_t got = 0u;
                if (wubu_shard_read_tensor_slice(path, shard, tensor, start, count,
                                                 buf, scan_cap, &got) != 0 ||
                    (uint64_t)got != need) {
                    return -1;
                }
                report->values_scanned += (uint64_t)got;
                count_nonfinite_f32(buf, got, &report->nan_values, &report->inf_values);
                row += take;
            }
        } else {
            for (uint64_t row = 0u; row < rows_dim; row++) {
                start[tensor->rank - 2u] = row;
                count[tensor->rank - 2u] = 1u;
                for (uint64_t off = 0u; off < last; ) {
                    uint64_t remain = last - off;
                    size_t n = (remain < (uint64_t)scan_cap) ? (size_t)remain : scan_cap;
                    start[tensor->rank - 1u] = off;
                    count[tensor->rank - 1u] = (uint64_t)n;
                    size_t got = 0u;
                    if (wubu_shard_read_tensor_slice(path, shard, tensor, start, count,
                                                     buf, scan_cap, &got) != 0 ||
                        got != n) {
                        return -1;
                    }
                    report->values_scanned += (uint64_t)got;
                    count_nonfinite_f32(buf, got, &report->nan_values, &report->inf_values);
                    off += (uint64_t)n;
                }
            }
        }
    }
    return 0;
}

int wubu_shard_validate_values(const char *path,
                               const WuBuShard *shard,
                               const WuBuShardTensorInfo *tensor,
                               const WuBuShardValidationCfg *cfg,
                               WuBuShardValidationReport *report)
{
    if (!path || !shard) return -1;
    WuBuShardValidationCfg def;
    if (!cfg) {
        wubu_shard_validation_default_cfg(&def);
        cfg = &def;
    }
    WuBuShardValidationReport local;
    if (!report) {
        wubu_shard_validation_report_init(&local);
        report = &local;
    }

    if (tensor) {
        if (report->tensors_checked == 0u) report->tensors_checked = 1u;
    } else if (report->tensors_checked < shard->count) {
        report->tensors_checked = shard->count;
    }
    if (report->header_bytes == 0u) report->header_bytes = shard->header_len;

    size_t scan_cap = (size_t)(WUBU_SHARD_SLICE_BUF_BYTES / sizeof(float));
    if (scan_cap == 0u) scan_cap = 1u;
    float *buf = (float *)malloc(scan_cap * sizeof(float));
    if (!buf) { report->ok = false; return -1; }

    int rc = 0;
    if (tensor) {
        if (cfg->max_values_scan > 0u && tensor->numel > cfg->max_values_scan) {
            rc = -1;
        } else if (scan_tensor_values(path, shard, tensor, buf, scan_cap, report) != 0) {
            rc = -1;
        }
    } else {
        for (size_t i = 0u; i < shard->count; i++) {
            const WuBuShardTensorInfo *t = &shard->tensors[i];
            if (cfg->max_values_scan > 0u && t->numel > cfg->max_values_scan) {
                rc = -1;
                break;
            }
            if (scan_tensor_values(path, shard, t, buf, scan_cap, report) != 0) {
                rc = -1;
                break;
            }
        }
    }
    free(buf);
    if (rc != 0) report->ok = false;
    if (cfg->require_finite && (report->nan_values > 0u || report->inf_values > 0u)) {
        report->ok = false;
        rc = -1;
    }
    return (rc == 0 && report->ok) ? 0 : -1;
}

/* ------------------------------------------------------------------------- *
 * Bounded-memory row-block streaming iterator
 * ------------------------------------------------------------------------- */

int wubu_shard_stream_open(WuBuShardStream *st,
                           const char *path,
                           const WuBuShard *shard,
                           const WuBuShardTensorInfo *tensor,
                           uint64_t block_rows)
{
    (void)shard;
    if (!st || !path || !path[0] || !tensor) return -1;
    if (tensor->rank != 2u) return -1;
    if (tensor->shape[0] == 0u || tensor->shape[1] == 0u) return -1;
    uint64_t rows = tensor->shape[0];
    uint64_t cols = tensor->shape[1];
    if (cols > (uint64_t)UINT32_MAX || rows > (uint64_t)UINT32_MAX) return -1;
    uint32_t elem = wubu_shard_dtype_size(tensor->dtype);
    if (elem == 0u) return -1;

    uint64_t max_fit;
    if (cols > (WUBU_SHARD_SLICE_BUF_BYTES / (uint64_t)elem)) {
        max_fit = 1u;
    } else {
        max_fit = WUBU_SHARD_SLICE_BUF_BYTES / (cols * (uint64_t)elem);
        if (max_fit == 0u) max_fit = 1u;
    }
    if (block_rows == 0u || block_rows > max_fit) block_rows = max_fit;

    memset(st, 0, sizeof(*st));
    if (snprintf(st->path, sizeof(st->path), "%s", path) < 0) return -1;
    st->tensor = *tensor;
    st->cols = cols;
    st->first_row = 0u;
    st->next_row = 0u;
    st->end_row = rows;
    st->block_rows = block_rows;
    st->blocks_read = 0u;
    st->block_elems = (uint64_t)block_rows * cols;
    if (st->block_elems > (uint64_t)SIZE_MAX) return -1;
    return 0;
}

int wubu_shard_stream_next(WuBuShardStream *st,
                           float *out, size_t out_cap,
                           uint64_t *out_row_offset,
                           uint32_t *out_rows)
{
    if (!st || !out) return -1;
    if (out_row_offset) *out_row_offset = st->next_row;
    if (out_rows) *out_rows = 0u;
    if (st->next_row >= st->end_row) return 1;

    uint64_t remaining = st->end_row - st->next_row;
    uint64_t take = (remaining < st->block_rows) ? remaining : st->block_rows;
    uint64_t need = take * st->cols;
    if (need == 0u || need > (uint64_t)out_cap) return -1;

    uint64_t start[2] = { st->next_row, 0u };
    uint64_t count[2] = { take, st->cols };
    if (wubu_shard_read_tensor_slice(st->path, NULL, &st->tensor, start, count,
                                     out, out_cap, NULL) != 0) {
        return -1;
    }
    if (out_row_offset) *out_row_offset = st->next_row;
    if (out_rows) *out_rows = (uint32_t)take;
    st->next_row += take;
    st->blocks_read += 1u;
    return 0;
}

int wubu_shard_stream_rewind(WuBuShardStream *st)
{
    if (!st) return -1;
    st->next_row = st->first_row;
    st->blocks_read = 0u;
    return 0;
}

void wubu_shard_stream_close(WuBuShardStream *st)
{
    if (!st) return;
    memset(st, 0, sizeof(*st));
}

int wubu_shard_write(const char *path, const char *name, WuBuShardDtype dtype,
                     const uint64_t *shape, uint32_t rank,
                     const float *data, size_t numel)
{
    if (!path || !name || !shape || !data) return -1;
    uint32_t esz = wubu_shard_dtype_size(dtype);
    if (esz == 0u || rank > WUBU_SHARD_MAX_RANK) return -1;
    uint64_t nbytes = (uint64_t)numel * (uint64_t)esz;

    char json[1024];
    int n = snprintf(json, sizeof(json), "{\"%s\":{\"dtype\":\"%s\",\"shape\":[",
                     name, wubu_shard_dtype_name(dtype));
    if (n < 0 || (size_t)n >= sizeof(json)) return -1;
    size_t off = (size_t)n;
    for (uint32_t i = 0u; i < rank; i++) {
        int m = snprintf(json + off, sizeof(json) - off, "%s%llu",
                         i ? "," : "", (unsigned long long)shape[i]);
        if (m < 0 || (size_t)m >= sizeof(json) - off) return -1;
        off += (size_t)m;
    }
    int m = snprintf(json + off, sizeof(json) - off,
                     "],\"data_offsets\":[0,%llu]}}", (unsigned long long)nbytes);
    if (m < 0 || (size_t)m >= sizeof(json) - off) return -1;
    off += (size_t)m;
    uint64_t hlen = (uint64_t)off;

    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    uint8_t lenb[8];
    for (int i = 0; i < 8; i++) lenb[i] = (uint8_t)((hlen >> (8 * i)) & 0xFFu);
    if (fwrite(lenb, 1u, 8u, fp) != 8u || fwrite(json, 1u, (size_t)hlen, fp) != (size_t)hlen) {
        fclose(fp); return -1;
    }
    if (dtype == WUBU_SHARD_DTYPE_F32) {
        if (numel > 0u && fwrite(data, sizeof(float), numel, fp) != numel) { fclose(fp); return -1; }
    } else {
        for (size_t i = 0u; i < numel; i++) {
            uint16_t h = (dtype == WUBU_SHARD_DTYPE_BF16) ? wubu_f32_to_bf16(data[i])
                                                          : wubu_f32_to_f16(data[i]);
            uint8_t b[2] = { (uint8_t)(h & 0xFFu), (uint8_t)((h >> 8) & 0xFFu) };
            if (fwrite(b, 1u, 2u, fp) != 2u) { fclose(fp); return -1; }
        }
    }
    fclose(fp);
    return 0;
}

/* ------------------------------------------------------------------------- *
 * Deterministic RNG + linear algebra helpers for the projector
 * ------------------------------------------------------------------------- */

static uint64_t sm64(uint64_t *s)
{
    uint64_t z = (*s += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static double rng_unit(uint64_t *s)
{
    return (double)(sm64(s) >> 11) * (1.0 / 9007199254740992.0);
}

static double rng_gauss(uint64_t *s)
{
    double u1 = rng_unit(s);
    if (u1 < 1e-12) u1 = 1e-12;
    double u2 = rng_unit(s);
    return sqrt(-2.0 * log(u1)) * cos(2.0 * WUBU_SHARD_PI * u2);
}

static double dot_d(const double *a, const double *b, size_t n)
{
    double s = 0.0;
    for (size_t i = 0u; i < n; i++) s += a[i] * b[i];
    return s;
}

static double norm_d(const double *a, size_t n)
{
    return sqrt(dot_d(a, a, n));
}

/* Column-major Gram-Schmidt. Returns number of retained orthonormal columns. */
static size_t orthonormalize_cols(double *m, size_t rows, size_t cols)
{
    size_t kept = 0u;
    for (size_t c = 0u; c < cols; c++) {
        double *col = m + c * rows;
        for (size_t k = 0u; k < kept; k++) {
            const double *p = m + k * rows;
            double d = dot_d(col, p, rows);
            for (size_t i = 0u; i < rows; i++) col[i] -= d * p[i];
        }
        double nr = norm_d(col, rows);
        if (nr > 1e-9) {
            for (size_t i = 0u; i < rows; i++) col[i] /= nr;
            if (kept != c) memcpy(m + kept * rows, col, rows * sizeof(double));
            kept++;
        }
    }
    return kept;
}

/* Cyclic Jacobi eigensolver for a symmetric n x n matrix (row-major). */
static void jacobi_sym_eigen(const double *a_in, int n, double *eig, double *vec)
{
    double *a = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
    if (!a) return;
    memcpy(a, a_in, (size_t)n * (size_t)n * sizeof(double));
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) vec[i * n + j] = (i == j) ? 1.0 : 0.0;
    }
    for (int sweep = 0; sweep < 60; sweep++) {
        double off = 0.0;
        for (int p = 0; p < n; p++) {
            for (int q = p + 1; q < n; q++) off += a[p * n + q] * a[p * n + q];
        }
        if (off < 1e-28) break;
        for (int p = 0; p < n; p++) {
            for (int q = p + 1; q < n; q++) {
                double apq = a[p * n + q];
                if (fabs(apq) < 1e-18) continue;
                double app = a[p * n + p];
                double aqq = a[q * n + q];
                double theta = (aqq - app) / (2.0 * apq);
                double t = ((theta >= 0.0) ? 1.0 : -1.0) /
                           (fabs(theta) + sqrt(theta * theta + 1.0));
                double cth = 1.0 / sqrt(t * t + 1.0);
                double sth = t * cth;
                for (int r = 0; r < n; r++) {
                    double arp = a[r * n + p], arq = a[r * n + q];
                    a[r * n + p] = cth * arp - sth * arq;
                    a[r * n + q] = sth * arp + cth * arq;
                }
                for (int r = 0; r < n; r++) {
                    double apr = a[p * n + r], aqr = a[q * n + r];
                    a[p * n + r] = cth * apr - sth * aqr;
                    a[q * n + r] = sth * apr + cth * aqr;
                }
                for (int r = 0; r < n; r++) {
                    double vrp = vec[r * n + p], vrq = vec[r * n + q];
                    vec[r * n + p] = cth * vrp - sth * vrq;
                    vec[r * n + q] = sth * vrp + cth * vrq;
                }
            }
        }
    }
    for (int i = 0; i < n; i++) eig[i] = a[i * n + i];
    free(a);
}

/* Randomized-SVD spectral basis V [dim x k] (column-major, orthonormal).
 * Returns 0 on success. */
static int spectral_basis(const double *x, size_t n, uint32_t dim,
                          uint32_t k, uint32_t power_iters, uint64_t seed,
                          double *v_out, double *z_out, double *spec_energy_out)
{
    if (k == 0u || n == 0u || dim == 0u) return -1;
    size_t k0 = (size_t)k;
    if (k0 > n) k0 = n;
    if (k0 > (size_t)dim) k0 = (size_t)dim;

    double *omega = (double *)malloc((size_t)dim * k0 * sizeof(double));
    double *z     = (double *)malloc(n * k0 * sizeof(double));
    double *y     = (double *)malloc((size_t)dim * k0 * sizeof(double));
    double *q     = (double *)malloc(n * k0 * sizeof(double));
    double *b     = (double *)malloc(k0 * (size_t)dim * sizeof(double));
    double *cmat  = (double *)malloc(k0 * k0 * sizeof(double));
    double *eig   = (double *)malloc(k0 * sizeof(double));
    double *uvec  = (double *)malloc(k0 * k0 * sizeof(double));
    if (!omega || !z || !y || !q || !b || !cmat || !eig || !uvec) {
        free(omega); free(z); free(y); free(q); free(b); free(cmat); free(eig); free(uvec);
        return -1;
    }

    uint64_t rng = seed ? (uint64_t)seed : UINT64_C(0x5755425553485244);
    for (size_t i = 0u; i < (size_t)dim * k0; i++) omega[i] = rng_gauss(&rng);

    /* z = x @ omega (row-major x, col-major omega) */
    for (size_t c = 0u; c < k0; c++) {
        const double *oc = omega + c * dim;
        double *zc = z + c * n;
        for (size_t i = 0u; i < n; i++) zc[i] = dot_d(x + i * dim, oc, dim);
    }

    for (uint32_t it = 0u; it < power_iters; it++) {
        /* y = x^T @ z */
        for (size_t c = 0u; c < k0; c++) {
            const double *zc = z + c * n;
            double *yc = y + c * dim;
            for (uint32_t j = 0u; j < dim; j++) yc[j] = 0.0;
            for (size_t i = 0u; i < n; i++) {
                double zi = zc[i];
                const double *xi = x + i * dim;
                for (uint32_t j = 0u; j < dim; j++) yc[j] += xi[j] * zi;
            }
        }
        /* z = x @ y */
        for (size_t c = 0u; c < k0; c++) {
            const double *yc = y + c * dim;
            double *zc = z + c * n;
            for (size_t i = 0u; i < n; i++) zc[i] = dot_d(x + i * dim, yc, dim);
        }
    }

    memcpy(q, z, n * k0 * sizeof(double));
    size_t kq = orthonormalize_cols(q, n, k0);
    if (kq == 0u) {
        free(omega); free(z); free(y); free(q); free(b); free(cmat); free(eig); free(uvec);
        return -1;
    }

    /* b = q^T @ x : kq x dim */
    for (size_t p = 0u; p < kq; p++) {
        const double *qp = q + p * n;
        double *bp = b + p * dim;
        for (uint32_t j = 0u; j < dim; j++) bp[j] = 0.0;
        for (size_t i = 0u; i < n; i++) {
            double qi = qp[i];
            const double *xi = x + i * dim;
            for (uint32_t j = 0u; j < dim; j++) bp[j] += qi * xi[j];
        }
    }
    /* cmat = b @ b^T */
    for (size_t p = 0u; p < kq; p++) {
        for (size_t r = 0u; r < kq; r++) {
            cmat[p * kq + r] = dot_d(b + p * dim, b + r * dim, dim);
        }
    }
    jacobi_sym_eigen(cmat, (int)kq, eig, uvec);

    size_t *order = (size_t *)malloc(kq * sizeof(size_t));
    if (!order) {
        free(omega); free(z); free(y); free(q); free(b); free(cmat); free(eig); free(uvec);
        return -1;
    }
    for (size_t i = 0u; i < kq; i++) order[i] = i;
    for (size_t i = 0u; i < kq; i++) {
        for (size_t j = i + 1u; j < kq; j++) {
            if (eig[order[j]] > eig[order[i]]) {
                size_t tmp = order[i]; order[i] = order[j]; order[j] = tmp;
            }
        }
    }

    /* Build V [dim x k] column-major from B^T u, sorted descending. */
    memset(v_out, 0, (size_t)dim * k * sizeof(double));
    size_t vcols = 0u;
    for (size_t s = 0u; s < kq && vcols < (size_t)k; s++) {
        size_t idx = order[s];
        if (eig[idx] <= 1e-14) break;
        double *vc = v_out + vcols * dim;
        for (uint32_t j = 0u; j < dim; j++) vc[j] = 0.0;
        for (size_t p = 0u; p < kq; p++) {
            double up = uvec[p * kq + idx];
            const double *bp = b + p * dim;
            for (uint32_t j = 0u; j < dim; j++) vc[j] += bp[j] * up;
        }
        double nr = norm_d(vc, dim);
        if (nr > 1e-12) {
            for (uint32_t j = 0u; j < dim; j++) vc[j] /= nr;
            vcols++;
        }
    }
    /* Extend with deterministic random directions (zero contribution when the
     * teacher row space is already fully covered). */
    for (size_t c = vcols; c < (size_t)k; c++) {
        double *vc = v_out + c * dim;
        for (uint32_t j = 0u; j < dim; j++) vc[j] = rng_gauss(&rng);
    }
    orthonormalize_cols(v_out, dim, k);

    /* z = x @ v (col-major) and spectral energy ratio. */
    double energy_x = 0.0, energy_z = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double *xi = x + i * dim;
        energy_x += dot_d(xi, xi, dim);
        for (size_t c = 0u; c < (size_t)k; c++) {
            double val = dot_d(xi, v_out + c * dim, dim);
            z_out[c * n + i] = val;
            energy_z += val * val;
        }
    }
    if (spec_energy_out) {
        *spec_energy_out = (energy_x > 1e-30) ? (energy_z / energy_x) : 0.0;
    }
    free(order);
    free(omega); free(z); free(y); free(q); free(b); free(cmat); free(eig); free(uvec);
    return 0;
}

/* ------------------------------------------------------------------------- *
 * Plato's Key Mother-Seed Projector
 * ------------------------------------------------------------------------- */

void wubu_mother_seed_default_cfg(WuBuMotherSeedCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->repo = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16";
    cfg->license = "OpenMDW 1.1";
    cfg->curvature = 0.0;
    cfg->max_norm_ratio = 0.85;
    cfg->seed = 0x57554255u;
    cfg->power_iters = 2u;
    cfg->graft_alpha = 1.0;
}

static double pairwise_cosine_corr(const double *a, size_t n, uint32_t dim_a,
                                   const double *b, uint32_t dim_b)
{
    if (n < 2u) return 1.0;
    double *na = (double *)malloc(n * sizeof(double));
    double *nb = (double *)malloc(n * sizeof(double));
    if (!na || !nb) { free(na); free(nb); return -1.0; }
    for (size_t i = 0u; i < n; i++) {
        na[i] = norm_d(a + i * dim_a, dim_a);
        nb[i] = norm_d(b + i * dim_b, dim_b);
    }
    double sum_a = 0.0, sum_b = 0.0, sum_aa = 0.0, sum_bb = 0.0, sum_ab = 0.0;
    size_t cnt = 0u;
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = i + 1u; j < n; j++) {
            if (na[i] < 1e-12 || na[j] < 1e-12 || nb[i] < 1e-12 || nb[j] < 1e-12) continue;
            double ca = dot_d(a + i * dim_a, a + j * dim_a, dim_a) / (na[i] * na[j]);
            double cb = dot_d(b + i * dim_b, b + j * dim_b, dim_b) / (nb[i] * nb[j]);
            sum_a += ca; sum_b += cb;
            sum_aa += ca * ca; sum_bb += cb * cb; sum_ab += ca * cb;
            cnt++;
        }
    }
    free(na); free(nb);
    if (cnt < 2u) return 1.0;
    double mean_a = sum_a / (double)cnt;
    double mean_b = sum_b / (double)cnt;
    double cov = sum_ab / (double)cnt - mean_a * mean_b;
    double va = sum_aa / (double)cnt - mean_a * mean_a;
    double vb = sum_bb / (double)cnt - mean_b * mean_b;
    if (va <= 1e-18 || vb <= 1e-18) return 0.0;
    double corr = cov / sqrt(va * vb);
    if (corr > 1.0) corr = 1.0;
    if (corr < -1.0) corr = -1.0;
    return corr;
}

int wubu_plato_absorb_mother_seed_slice(WuBuModel *model,
                                        const char *source_path,
                                        const WuBuShard *shard,
                                        const WuBuShardTensorInfo *tensor,
                                        uint64_t row_start, uint64_t row_count,
                                        const WuBuMotherSeedCfg *cfg,
                                        WuBuMotherSeedReport *report)
{
    if (!model || !model->params || !source_path || !shard || !tensor) return -1;
    if (tensor->rank == 0u || tensor->numel == 0u) return -1;
    WuBuMotherSeedCfg defc;
    if (!cfg) { wubu_mother_seed_default_cfg(&defc); cfg = &defc; }

    uint32_t d_out = model->cfg.d_model;
    uint64_t V = (uint64_t)model->cfg.vocab_size;
    if (d_out == 0u || V == 0u) return -1;

    uint64_t rows_total, dim_in64;
    if (tensor->rank == 1u) {
        rows_total = 1u;
        dim_in64 = tensor->shape[0];
    } else {
        rows_total = tensor->shape[0];
        dim_in64 = tensor->numel / (rows_total ? rows_total : 1u);
    }
    if (dim_in64 == 0u || dim_in64 > (uint64_t)UINT32_MAX) return -1;
    uint32_t dim_in = (uint32_t)dim_in64;
    if (rows_total == 0u) return -1;

    if (tensor->rank == 1u) {
        row_start = 0u;
        row_count = 1u;
    } else {
        if (row_count == 0u || row_count > rows_total - row_start) {
            row_count = (row_start < rows_total) ? (rows_total - row_start) : 0u;
        }
    }
    if (row_count == 0u) return -1;

    uint64_t n = row_count;
    if (cfg->max_rows > 0u && n > (uint64_t)cfg->max_rows) n = (uint64_t)cfg->max_rows;
    uint64_t target_off = (uint64_t)cfg->target_row_offset;
    if (target_off >= V) return -1;
    if (n > V - target_off) n = V - target_off;
    if (n == 0u) return -1;

    /* Read slice into float buffer. */
    float *xf = (float *)malloc((size_t)n * dim_in * sizeof(float));
    if (!xf) return -1;
    int rc;
    if (tensor->rank == 1u) {
        uint64_t start[1] = { 0u };
        uint64_t count[1] = { tensor->shape[0] };
        rc = wubu_shard_read_tensor_slice(source_path, shard, tensor, start, count,
                                          xf, (size_t)n * dim_in, NULL);
    } else if (tensor->rank == 2u) {
        uint64_t start[2] = { row_start, 0u };
        uint64_t count[2] = { n, tensor->shape[1] };
        rc = wubu_shard_read_tensor_slice(source_path, shard, tensor, start, count,
                                          xf, (size_t)n * dim_in, NULL);
    } else {
        /* Read whole flat rows by addressing the first two dimensions and
         * flattening the rest. */
        uint64_t start[WUBU_SHARD_MAX_RANK];
        uint64_t count[WUBU_SHARD_MAX_RANK];
        for (uint32_t i = 0u; i < tensor->rank; i++) {
            start[i] = 0u;
            count[i] = tensor->shape[i];
        }
        start[0] = row_start;
        count[0] = n;
        rc = wubu_shard_read_tensor_slice(source_path, shard, tensor, start, count,
                                          xf, (size_t)n * dim_in, NULL);
    }
    if (rc != 0) { free(xf); return -1; }

    double *x = (double *)malloc((size_t)n * dim_in * sizeof(double));
    if (!x) { free(xf); return -1; }
    for (size_t i = 0u; i < (size_t)n * dim_in; i++) x[i] = (double)xf[i];
    free(xf);

    uint32_t k = d_out;
    if (k > (uint32_t)n) k = (uint32_t)n;
    if (k > dim_in) k = dim_in;
    if (k == 0u) { free(x); return -1; }

    double curvature = cfg->curvature;
    if (!(curvature > 0.0)) {
        curvature = wubu_layer_curvature(model, 0u);
        if (!(curvature > 0.0) || !isfinite(curvature)) curvature = 1.0;
    }
    double rmax = cfg->max_norm_ratio;
    if (!(rmax > 0.0) || !(rmax < 1.0)) rmax = 0.85;

    double *v = (double *)malloc((size_t)dim_in * k * sizeof(double));
    double *z = (double *)malloc((size_t)n * k * sizeof(double));
    if (!v || !z) { free(x); free(v); free(z); return -1; }

    double spec_energy = 0.0;
    if (spectral_basis(x, (size_t)n, dim_in, k, cfg->power_iters,
                       cfg->seed, v, z, &spec_energy) != 0) {
        free(x); free(v); free(z); return -1;
    }

    /* Scale tangent rows so the max radius lands at `rmax`.
     * z is column-major [k x n] (z[c*n + i] = coordinate c of row i). */
    double max_zn = 0.0;
    for (size_t i = 0u; i < (size_t)n; i++) {
        double nr2 = 0.0;
        for (uint32_t c = 0u; c < k; c++) {
            double v = z[(size_t)c * n + i];
            nr2 += v * v;
        }
        double nr = sqrt(nr2);
        if (nr > max_zn) max_zn = nr;
    }
    double sc = sqrt(curvature);
    double scale = 1.0;
    if (max_zn > 1e-30) {
        scale = (atanh(rmax) / sc) / max_zn;
    }

    double *ball = (double *)malloc((size_t)n * d_out * sizeof(double));
    if (!ball) { free(x); free(v); free(z); return -1; }
    for (size_t i = 0u; i < (size_t)n; i++) {
        memset(ball + i * d_out, 0, (size_t)d_out * sizeof(double));
        double nr2 = 0.0;
        for (uint32_t c = 0u; c < k; c++) {
            double v = z[(size_t)c * n + i] * scale;
            nr2 += v * v;
        }
        double nr = sqrt(nr2);
        double factor = (nr > 1e-14) ? (tanh(sc * nr) / (sc * nr)) : 1.0;
        for (uint32_t c = 0u; c < k; c++) {
            ball[i * d_out + c] = z[(size_t)c * n + i] * scale * factor;
        }
    }

    double max_bn2 = 0.0, sum_rad = 0.0;
    for (size_t i = 0u; i < (size_t)n; i++) {
        double r2 = dot_d(ball + i * d_out, ball + i * d_out, d_out);
        double r = sqrt(r2);
        if (curvature * r2 > max_bn2) max_bn2 = curvature * r2;
        sum_rad += sc * r;
    }
    double cos_corr = pairwise_cosine_corr(x, (size_t)n, dim_in, ball, d_out);

    /* Write into the target embedding table. When graft_alpha < 1 the
     * projected rows are blended with the existing rows instead of replacing
     * them, preserving the shared readout geometry (e.g. the geodesic shared
     * vocabulary table) while still absorbing the teacher direction. */
    float *emb = model->params + model->off_emb;
    double alpha = cfg->graft_alpha;
    if (!(alpha >= 0.0) || !(alpha <= 1.0) || !isfinite(alpha)) alpha = 1.0;
    for (size_t i = 0u; i < (size_t)n; i++) {
        for (uint32_t j = 0u; j < d_out; j++) {
            double oldv = (double)emb[(target_off + i) * d_out + j];
            double newv = ball[i * d_out + j];
            emb[(target_off + i) * d_out + j] =
                (float)((1.0 - alpha) * oldv + alpha * newv);
        }
    }

    /* Record provenance (running mean spectral energy across tensors). */
    if (cfg->repo && cfg->repo[0]) snprintf(model->mother_seed_repo, sizeof(model->mother_seed_repo), "%s", cfg->repo);
    if (cfg->license && cfg->license[0]) snprintf(model->mother_seed_license, sizeof(model->mother_seed_license), "%s", cfg->license);
    uint32_t prev_n = model->mother_seed_tensors_absorbed;
    float prev_e = model->mother_seed_spectral_energy;
    float new_e = (float)spec_energy;
    model->mother_seed_tensors_absorbed = prev_n + 1u;
    model->mother_seed_spectral_energy = (float)(((double)prev_e * (double)prev_n + (double)new_e) /
                                                 (double)(prev_n + 1u));

    if (report) {
        memset(report, 0, sizeof(*report));
        report->rows_in = n;
        report->dim_in = dim_in;
        report->dim_out = d_out;
        report->rows_written = n;
        report->spectral_energy = spec_energy;
        report->cosine_corr = cos_corr;
        report->max_bn2 = max_bn2;
        report->mean_norm = sum_rad / (double)n;
        report->curvature = curvature;
    }

    free(x); free(v); free(z); free(ball);
    return 0;
}