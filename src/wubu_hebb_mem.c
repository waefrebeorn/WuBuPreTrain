/*
 * wubu_hebb_mem.c -- Bounded Hebbian fast-weight associative memory and
 * SHA-256 hash-chained continual-update provenance ledger for ~ WuBu ~.
 *
 * Hebbian fast weights are updated in the Poincare tangent space at the
 * origin and mapped into the ball with exp_0, so the stored association
 * rows are bounded by the ball radius regardless of update count.
 */
#include "wubu_hebb_mem.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "wubu_os_resume.h"

#define WUBU_HEBB_MAGIC "WUBUHEBB"
#define WUBU_HEBB_FORMAT 2u

struct WuBuHebbMem {
    WuBuHebbCfg cfg;
    double *w;       /* [vocab * n_feat], association rows inside the ball */
    double *feat;    /* [n_feat] scratch */
    double *tangent; /* [n_feat] scratch */
    uint64_t updates;
};

static double hebb_vec_norm(const double *v, size_t n)
{
    double s = 0.0;
    for (size_t i = 0; i < n; i++) s += v[i] * v[i];
    return sqrt(s);
}

/* exp_0(u) = R * tanh(||u|| / R) * u / ||u||; maps any tangent vector into
 * the open Poincare ball of radius R. */
static void hebb_ball_exp0(const double *u, size_t n, double R, double *p)
{
    double nrm = hebb_vec_norm(u, n);
    if (nrm <= 1e-15) {
        memcpy(p, u, n * sizeof(double));
        return;
    }
    double scale = R * tanh(nrm / R) / nrm;
    for (size_t i = 0; i < n; i++) p[i] = u[i] * scale;
}

/* Inverse of exp_0 on the radial line through the origin. */
static void hebb_ball_log0(const double *p, size_t n, double R, double *u)
{
    double nrm = hebb_vec_norm(p, n);
    double limit = R * (1.0 - 1e-9);
    if (nrm <= 1e-15) {
        memset(u, 0, n * sizeof(double));
        return;
    }
    double r = (nrm >= limit) ? limit : nrm;
    double scale = atanh(r / R) / nrm;
    for (size_t i = 0; i < n; i++) u[i] = p[i] * scale;
}

static uint64_t hebb_fnv1a(uint64_t h, const void *data, size_t n)
{
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static bool hebb_cfg_valid(const WuBuHebbCfg *cfg)
{
    if (!cfg) return false;
    if (cfg->n_feat == 0u || cfg->vocab == 0u) return false;
    if (!(cfg->lr > 0.0) || cfg->lr > 1.0) return false;
    if (!(cfg->decay >= 0.0) || cfg->decay >= 1.0) return false;
    if (!(cfg->gate >= 0.0) || cfg->gate > 1.0) return false;
    if (!(cfg->ball_radius > 0.0) || !isfinite(cfg->ball_radius)) return false;
    return true;
}

int wubu_hebb_default_cfg(WuBuHebbCfg *cfg)
{
    if (!cfg) return -1;
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_feat = 64u;
    cfg->vocab = 256u;
    cfg->lr = 0.25;
    cfg->decay = 0.01;
    cfg->gate = 1.0;
    cfg->ball_radius = 0.95;
    cfg->seed = 1u;
    cfg->ctx_window = 8u;
    return 0;
}

int wubu_hebb_canary_accepted(double bpc_before, double bpc_after, size_t learned)
{
    if (learned == 0u) return 0;
    if (!isfinite(bpc_before) || !isfinite(bpc_after)) return 0;
    return bpc_after < bpc_before - 1e-12;
}

WuBuHebbMem *wubu_hebb_new(const WuBuHebbCfg *cfg)
{
    if (!hebb_cfg_valid(cfg)) return NULL;
    WuBuHebbMem *mem = (WuBuHebbMem *)calloc(1, sizeof(*mem));
    if (!mem) return NULL;
    mem->cfg = *cfg;
    size_t nw = (size_t)cfg->vocab * (size_t)cfg->n_feat;
    mem->w = (double *)calloc(nw, sizeof(double));
    mem->feat = (double *)calloc((size_t)cfg->n_feat, sizeof(double));
    mem->tangent = (double *)calloc((size_t)cfg->n_feat, sizeof(double));
    if (!mem->w || !mem->feat || !mem->tangent) {
        wubu_hebb_free(mem);
        return NULL;
    }
    return mem;
}

void wubu_hebb_free(WuBuHebbMem *mem)
{
    if (!mem) return;
    free(mem->w);
    free(mem->feat);
    free(mem->tangent);
    free(mem);
}

int wubu_hebb_features(const WuBuHebbMem *mem, const uint8_t *ctx, size_t n,
                       double *out)
{
    if (!mem || !out || (n > 0u && !ctx)) return -1;
    const uint32_t F = mem->cfg.n_feat;
    for (uint32_t j = 0; j < F; j++) out[j] = 0.0;
    if (mem->cfg.ctx_window > 0u && n > mem->cfg.ctx_window) {
        ctx += n - mem->cfg.ctx_window;
        n = mem->cfg.ctx_window;
    }
    if (n == 0u) {
        out[0] = 1.0;
        return 0;
    }
    uint32_t picks = (F < 8u) ? F : 8u;
    for (uint32_t p = 0; p < picks; p++) {
        uint64_t h = 14695981039346656037ULL;
        h = hebb_fnv1a(h, &mem->cfg.seed, sizeof(mem->cfg.seed));
        h = hebb_fnv1a(h, &p, sizeof(p));
        h = hebb_fnv1a(h, ctx, n);
        uint32_t idx = (uint32_t)(h % (uint64_t)F);
        double sign = ((h >> 33) & 1ULL) ? 1.0 : -1.0;
        out[idx] += sign;
    }
    double nrm = 0.0;
    for (uint32_t j = 0; j < F; j++) nrm += out[j] * out[j];
    if (nrm <= 0.0) {
        out[0] = 1.0;
        return 0;
    }
    double inv = 1.0 / sqrt(nrm);
    for (uint32_t j = 0; j < F; j++) out[j] *= inv;
    return 0;
}

double wubu_hebb_sin_state_step(double state, double gain, double bias)
{
    if (!isfinite(state) || !isfinite(gain) || !isfinite(bias)) return 0.0;
    return sin(gain * state + bias);
}

int wubu_hebb_learn_gated(WuBuHebbMem *mem, const uint8_t *ctx, size_t n,
                          uint32_t target, double gate)
{
    if (!mem || target >= mem->cfg.vocab) return -1;
    if (!isfinite(gate)) return -1;
    if (gate < 0.0) gate = 0.0;
    if (gate > 1.0) gate = 1.0;
    if (wubu_hebb_features(mem, ctx, n, mem->feat) != 0) return -1;
    const uint32_t F = mem->cfg.n_feat;
    const double R = mem->cfg.ball_radius;
    const double *x = mem->feat;
    double *row = mem->w + (size_t)target * (size_t)F;
    hebb_ball_log0(row, F, R, mem->tangent);
    const double rate = mem->cfg.lr * gate;
    for (uint32_t j = 0; j < F; j++) {
        const double u = mem->tangent[j];
        mem->tangent[j] = (1.0 - mem->cfg.decay) * u
                        + rate * (x[j] - mem->cfg.decay * u);
    }
    hebb_ball_exp0(mem->tangent, F, R, row);
    mem->updates++;
    return 0;
}

int wubu_hebb_learn(WuBuHebbMem *mem, const uint8_t *ctx, size_t n,
                    uint32_t target)
{
    if (!mem) return -1;
    return wubu_hebb_learn_gated(mem, ctx, n, target, mem->cfg.gate);
}

int wubu_hebb_norms(const WuBuHebbMem *mem, double *out_max, double *out_mean)
{
    if (!mem) return -1;
    const size_t F = (size_t)mem->cfg.n_feat;
    double mx = 0.0, sum = 0.0;
    for (uint32_t v = 0u; v < mem->cfg.vocab; v++) {
        double nrm = hebb_vec_norm(mem->w + (size_t)v * F, F);
        if (nrm > mx) mx = nrm;
        sum += nrm;
    }
    if (out_max) *out_max = mx;
    if (out_mean) *out_mean = mem->cfg.vocab ? sum / (double)mem->cfg.vocab : 0.0;
    return 0;
}

static int hebb_scores(const WuBuHebbMem *mem, const uint8_t *ctx, size_t n,
                       double *scores, uint32_t vocab)
{
    if (!mem || !scores || vocab == 0u || vocab > mem->cfg.vocab) return -1;
    WuBuHebbMem *m = (WuBuHebbMem *)mem; /* scratch reuse; const contract kept */
    if (wubu_hebb_features(mem, ctx, n, m->feat) != 0) return -1;
    const uint32_t F = mem->cfg.n_feat;
    const double R = mem->cfg.ball_radius;
    const double *x = m->feat;
    for (uint32_t v = 0; v < vocab; v++) {
        const double *row = mem->w + (size_t)v * (size_t)F;
        hebb_ball_log0(row, F, R, m->tangent);
        double dot = 0.0;
        for (uint32_t j = 0; j < F; j++) dot += m->tangent[j] * x[j];
        scores[v] = dot;
    }
    return 0;
}

int wubu_hebb_read(const WuBuHebbMem *mem, const uint8_t *ctx, size_t n,
                   double *scores, uint32_t vocab)
{
    return hebb_scores(mem, ctx, n, scores, vocab);
}

int wubu_hebb_bias_logits(const WuBuHebbMem *mem, const uint8_t *ctx, size_t n,
                          double gain, float *logits, uint32_t vocab)
{
    if (!mem || !logits || vocab == 0u) return -1;
    if (!isfinite(gain)) return -1;
    double *scores = (double *)calloc((size_t)vocab, sizeof(double));
    if (!scores) return -1;
    int rc = wubu_hebb_read(mem, ctx, n, scores, vocab);
    if (rc == 0) {
        for (uint32_t v = 0; v < vocab; v++) {
            double z = (double)logits[v] + gain * scores[v];
            logits[v] = (float)z;
        }
    }
    free(scores);
    return rc;
}

int wubu_hebb_save(const WuBuHebbMem *mem, const char *path)
{
    if (!mem || !path || path[0] == '\0') return -1;
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    uint32_t fmt = WUBU_HEBB_FORMAT;
    int ok = (fwrite(WUBU_HEBB_MAGIC, 1, 8, fp) == 8) &&
             (fwrite(&fmt, sizeof(fmt), 1, fp) == 1) &&
             (fwrite(&mem->cfg, sizeof(mem->cfg), 1, fp) == 1) &&
             (fwrite(&mem->updates, sizeof(mem->updates), 1, fp) == 1);
    size_t nw = (size_t)mem->cfg.vocab * (size_t)mem->cfg.n_feat;
    if (ok) ok = (fwrite(mem->w, sizeof(double), nw, fp) == nw);
    fclose(fp);
    return ok ? 0 : -1;
}

int wubu_hebb_load(WuBuHebbMem *mem, const char *path)
{
    if (!mem || !path || path[0] == '\0') return -1;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    char magic[8];
    uint32_t fmt = 0u;
    WuBuHebbCfg cfg;
    uint64_t updates = 0u;
    int ok = (fread(magic, 1, 8, fp) == 8) && memcmp(magic, WUBU_HEBB_MAGIC, 8) == 0 &&
             (fread(&fmt, sizeof(fmt), 1, fp) == 1) && fmt == WUBU_HEBB_FORMAT &&
             (fread(&cfg, sizeof(cfg), 1, fp) == 1) &&
             (fread(&updates, sizeof(updates), 1, fp) == 1) &&
             hebb_cfg_valid(&cfg) && cfg.n_feat == mem->cfg.n_feat &&
             cfg.vocab == mem->cfg.vocab;
    size_t nw = (size_t)mem->cfg.vocab * (size_t)mem->cfg.n_feat;
    if (ok) ok = (fread(mem->w, sizeof(double), nw, fp) == nw);
    fclose(fp);
    if (ok) {
        for (size_t i = 0; i < nw; i++) {
            if (!isfinite(mem->w[i])) { ok = 0; break; }
        }
        if (ok && (size_t)cfg.vocab * (size_t)cfg.n_feat == nw) {
            for (uint32_t v = 0u; v < cfg.vocab && ok; v++) {
                double nrm = hebb_vec_norm(mem->w + (size_t)v * cfg.n_feat,
                                           cfg.n_feat);
                if (!(nrm < cfg.ball_radius)) ok = 0;
            }
        }
    }
    if (ok) {
        mem->cfg = cfg;
        mem->updates = updates;
        return 0;
    }
    memset(mem->w, 0, nw * sizeof(double));
    mem->updates = 0u;
    return -1;
}

/* ---------------------------------------------------------------- ledger */

struct WuBuChainLedger {
    WuBuChainRecord *rows;
    size_t len;
    size_t cap;
    size_t flushed;
};

WuBuChainLedger *wubu_chain_new(void)
{
    return (WuBuChainLedger *)calloc(1, sizeof(WuBuChainLedger));
}

void wubu_chain_free(WuBuChainLedger *log)
{
    if (!log) return;
    free(log->rows);
    free(log);
}

static int chain_hash_record(const WuBuChainRecord *rec,
                             uint8_t out[WUBU_HEBB_DIGEST_BYTES])
{
    uint8_t buf[256];
    size_t off = 0u;
    const char tag[16] = "wubu-chain\0";
    memcpy(buf + off, tag, sizeof(tag)); off += sizeof(tag);
    memcpy(buf + off, &rec->seq, 8u); off += 8u;
    memcpy(buf + off, &rec->interaction_id, 8u); off += 8u;
    memcpy(buf + off, &rec->state_before, 8u); off += 8u;
    memcpy(buf + off, &rec->state_after, 8u); off += 8u;
    memcpy(buf + off, &rec->admitted, 4u); off += 4u;
    memcpy(buf + off, &rec->committed, 4u); off += 4u;
    memcpy(buf + off, &rec->rolled_back, 4u); off += 4u;
    memcpy(buf + off, &rec->rejected_untrusted, 4u); off += 4u;
    memcpy(buf + off, &rec->target_bpc_before, 8u); off += 8u;
    memcpy(buf + off, &rec->target_bpc_after, 8u); off += 8u;
    memcpy(buf + off, rec->prev_hash, WUBU_HEBB_DIGEST_BYTES);
    off += WUBU_HEBB_DIGEST_BYTES;
    return wubu_os_resume_sha256(buf, off, out);
}

int wubu_chain_append(WuBuChainLedger *log, WuBuChainRecord *rec)
{
    if (!log || !rec) return -1;
    if (log->len == log->cap) {
        size_t ncap = log->cap ? log->cap * 2u : 16u;
        WuBuChainRecord *nr = (WuBuChainRecord *)realloc(
            log->rows, ncap * sizeof(WuBuChainRecord));
        if (!nr) return -1;
        log->rows = nr;
        log->cap = ncap;
    }
    WuBuChainRecord row = *rec;
    row.seq = (uint64_t)log->len;
    if (log->len == 0u) {
        memset(row.prev_hash, 0, WUBU_HEBB_DIGEST_BYTES);
    } else {
        memcpy(row.prev_hash, log->rows[log->len - 1u].hash,
               WUBU_HEBB_DIGEST_BYTES);
    }
    if (chain_hash_record(&row, row.hash) != WUBU_OS_RESUME_OK) return -1;
    log->rows[log->len++] = row;
    *rec = row;
    return 0;
}

size_t wubu_chain_len(const WuBuChainLedger *log)
{
    return log ? log->len : 0u;
}

int wubu_chain_get(const WuBuChainLedger *log, size_t idx, WuBuChainRecord *out)
{
    if (!log || !out || idx >= log->len) return -1;
    *out = log->rows[idx];
    return 0;
}

int wubu_chain_head(const WuBuChainLedger *log, uint8_t out[WUBU_HEBB_DIGEST_BYTES])
{
    if (!out) return -1;
    memset(out, 0, WUBU_HEBB_DIGEST_BYTES);
    if (!log || log->len == 0u) return 0;
    memcpy(out, log->rows[log->len - 1u].hash, WUBU_HEBB_DIGEST_BYTES);
    return 0;
}

int wubu_chain_verify(const WuBuChainLedger *log)
{
    if (!log) return 0;
    uint8_t expect_prev[WUBU_HEBB_DIGEST_BYTES];
    memset(expect_prev, 0, sizeof(expect_prev));
    for (size_t i = 0; i < log->len; i++) {
        WuBuChainRecord row = log->rows[i];
        uint8_t want[WUBU_HEBB_DIGEST_BYTES];
        if (row.seq != (uint64_t)i) return 0;
        if (memcmp(row.prev_hash, expect_prev, WUBU_HEBB_DIGEST_BYTES) != 0)
            return 0;
        if (chain_hash_record(&row, want) != WUBU_OS_RESUME_OK) return 0;
        if (memcmp(want, row.hash, WUBU_HEBB_DIGEST_BYTES) != 0) return 0;
        memcpy(expect_prev, row.hash, WUBU_HEBB_DIGEST_BYTES);
    }
    return 1;
}

static int hebb_write_jsonl_row(FILE *fp, const WuBuChainRecord *r)
{
    char prev_hex[2u * WUBU_HEBB_DIGEST_BYTES + 1u];
    char hash_hex[2u * WUBU_HEBB_DIGEST_BYTES + 1u];
    char before[48], after[48];
    wubu_os_resume_hex(r->prev_hash, WUBU_HEBB_DIGEST_BYTES,
                       prev_hex, sizeof(prev_hex));
    wubu_os_resume_hex(r->hash, WUBU_HEBB_DIGEST_BYTES,
                       hash_hex, sizeof(hash_hex));
    if (isfinite(r->target_bpc_before)) snprintf(before, sizeof(before), "%.17g", r->target_bpc_before);
    else snprintf(before, sizeof(before), "null");
    if (isfinite(r->target_bpc_after)) snprintf(after, sizeof(after), "%.17g", r->target_bpc_after);
    else snprintf(after, sizeof(after), "null");
    return fprintf(fp,
                   "{\"seq\":%llu,\"interaction_id\":%llu,"
                   "\"admitted\":%u,\"committed\":%u,\"rolled_back\":%u,"
                   "\"rejected_untrusted\":%u,\"state_before\":%llu,"
                   "\"state_after\":%llu,\"target_bpc_before\":%s,"
                   "\"target_bpc_after\":%s,\"prev_hash\":\"%s\","
                   "\"hash\":\"%s\"}\n",
                   (unsigned long long)r->seq,
                   (unsigned long long)r->interaction_id,
                   r->admitted, r->committed, r->rolled_back,
                   r->rejected_untrusted,
                   (unsigned long long)r->state_before,
                   (unsigned long long)r->state_after,
                   before, after, prev_hex, hash_hex) < 0 ? -1 : 0;
}

int wubu_chain_write_jsonl(const WuBuChainLedger *log, const char *path)
{
    if (!log || !path || path[0] == '\0') return -1;
    FILE *fp = fopen(path, "w");
    if (!fp) return -1;
    for (size_t i = 0; i < log->len; i++) {
        if (hebb_write_jsonl_row(fp, &log->rows[i]) != 0) {
            fclose(fp);
            return -1;
        }
    }
    fclose(fp);
    return 0;
}

int wubu_chain_append_jsonl(WuBuChainLedger *log, const char *path)
{
    if (!log || !path || path[0] == '\0') return -1;
    FILE *fp = fopen(path, "a");
    if (!fp) return -1;
    for (size_t i = log->flushed; i < log->len; i++) {
        if (hebb_write_jsonl_row(fp, &log->rows[i]) != 0) {
            fclose(fp);
            return -1;
        }
    }
    fclose(fp);
    log->flushed = log->len;
    return 0;
}

static int hebb_hex_decode(const char *hex, uint8_t *out, size_t n)
{
    if (!hex || !out) return -1;
    for (size_t i = 0; i < n; i++) {
        int hi = -1, lo = -1;
        char a = hex[2u * i], b = hex[2u * i + 1u];
        if (a >= '0' && a <= '9') hi = a - '0';
        else if (a >= 'a' && a <= 'f') hi = a - 'a' + 10;
        else if (a >= 'A' && a <= 'F') hi = a - 'A' + 10;
        if (b >= '0' && b <= '9') lo = b - '0';
        else if (b >= 'a' && b <= 'f') lo = b - 'a' + 10;
        else if (b >= 'A' && b <= 'F') lo = b - 'A' + 10;
        if (hi < 0 || lo < 0) return -1;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return 0;
}

static const char *hebb_json_field(const char *line, const char *key)
{
    char pat[48];
    snprintf(pat, sizeof(pat), "\"%s\":", key);
    const char *p = strstr(line, pat);
    if (!p) return NULL;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t') p++;
    return p;
}

static int hebb_json_u64(const char *line, const char *key, uint64_t *out)
{
    const char *p = hebb_json_field(line, key);
    if (!p || !out) return -1;
    char *end = NULL;
    unsigned long long v = strtoull(p, &end, 10);
    if (end == p) return -1;
    *out = (uint64_t)v;
    return 0;
}

static int hebb_json_double(const char *line, const char *key, double *out)
{
    const char *p = hebb_json_field(line, key);
    if (!p || !out) return -1;
    if (strncmp(p, "null", 4) == 0) { *out = (double)NAN; return 0; }
    char *end = NULL;
    double v = strtod(p, &end);
    if (end == p) return -1;
    *out = v;
    return 0;
}

static int hebb_json_digest(const char *line, const char *key,
                            uint8_t out[WUBU_HEBB_DIGEST_BYTES])
{
    const char *p = hebb_json_field(line, key);
    if (!p || *p != '"') return -1;
    p++;
    char hex[2u * WUBU_HEBB_DIGEST_BYTES + 1u];
    memcpy(hex, p, 2u * WUBU_HEBB_DIGEST_BYTES);
    hex[2u * WUBU_HEBB_DIGEST_BYTES] = '\0';
    return hebb_hex_decode(hex, out, WUBU_HEBB_DIGEST_BYTES);
}

int wubu_chain_load_jsonl(WuBuChainLedger *log, const char *path)
{
    if (!log || !path || path[0] == '\0') return -1;
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;
    WuBuChainLedger tmp;
    memset(&tmp, 0, sizeof(tmp));
    char line[1024];
    int ok = 1;
    while (ok && fgets(line, sizeof(line), fp)) {
        if (line[0] == '\n' || line[0] == '\r' || line[0] == '\0') continue;
        WuBuChainRecord rec;
        memset(&rec, 0, sizeof(rec));
        uint64_t seq = 0, iid = 0, sb = 0, sa = 0;
        uint64_t admitted = 0, committed = 0, rolled = 0, untrusted = 0;
        double bpc_before = 0.0, bpc_after = 0.0;
        if (hebb_json_u64(line, "seq", &seq) != 0 ||
            hebb_json_u64(line, "interaction_id", &iid) != 0 ||
            hebb_json_u64(line, "admitted", &admitted) != 0 ||
            hebb_json_u64(line, "committed", &committed) != 0 ||
            hebb_json_u64(line, "rolled_back", &rolled) != 0 ||
            hebb_json_u64(line, "rejected_untrusted", &untrusted) != 0 ||
            hebb_json_u64(line, "state_before", &sb) != 0 ||
            hebb_json_u64(line, "state_after", &sa) != 0 ||
            hebb_json_double(line, "target_bpc_before", &bpc_before) != 0 ||
            hebb_json_double(line, "target_bpc_after", &bpc_after) != 0 ||
            hebb_json_digest(line, "prev_hash", rec.prev_hash) != 0 ||
            hebb_json_digest(line, "hash", rec.hash) != 0) {
            ok = 0;
            break;
        }
        rec.seq = seq;
        rec.interaction_id = iid;
        rec.state_before = sb;
        rec.state_after = sa;
        rec.admitted = (uint32_t)admitted;
        rec.committed = (uint32_t)committed;
        rec.rolled_back = (uint32_t)rolled;
        rec.rejected_untrusted = (uint32_t)untrusted;
        rec.target_bpc_before = bpc_before;
        rec.target_bpc_after = bpc_after;
        if (seq != (uint64_t)tmp.len) { ok = 0; break; }
        uint8_t want[WUBU_HEBB_DIGEST_BYTES];
        if (chain_hash_record(&rec, want) != WUBU_OS_RESUME_OK ||
            memcmp(want, rec.hash, WUBU_HEBB_DIGEST_BYTES) != 0) {
            ok = 0;
            break;
        }
        if (wubu_chain_append(&tmp, &rec) != 0 ||
            memcmp(rec.hash, want, WUBU_HEBB_DIGEST_BYTES) != 0) {
            ok = 0;
            break;
        }
    }
    fclose(fp);
    if (!ok) {
        free(tmp.rows);
        return -1;
    }
    free(log->rows);
    *log = tmp;
    log->flushed = log->len;
    return 0;
}

#define WUBU_CHAIN_ANCHOR_MAGIC "WUBUCHA1"
#define WUBU_CHAIN_ANCHOR_BYTES (8u + 8u + WUBU_HEBB_DIGEST_BYTES)

static int chain_anchor_path(char *out, size_t cap, const char *path)
{
    if (!out || !path || !path[0]) return -1;
    int n = snprintf(out, cap, "%s.anchor", path);
    return (n > 0 && (size_t)n < cap) ? 0 : -1;
}

int wubu_chain_write_anchor(const WuBuChainLedger *log, const char *path)
{
    if (!log || !path || !path[0]) return -1;
    char apath[1024];
    char tpath[1040];
    if (chain_anchor_path(apath, sizeof(apath), path) != 0) return -1;
    int tn = snprintf(tpath, sizeof(tpath), "%s.tmp", apath);
    if (tn <= 0 || (size_t)tn >= sizeof(tpath)) return -1;
    FILE *fp = fopen(tpath, "wb");
    if (!fp) return -1;
    uint8_t head[WUBU_HEBB_DIGEST_BYTES];
    memset(head, 0, sizeof(head));
    uint64_t count = (uint64_t)wubu_chain_len(log);
    if (wubu_chain_head(log, head) != 0) {
        fclose(fp);
        remove(tpath);
        return -1;
    }
    uint8_t buf[WUBU_CHAIN_ANCHOR_BYTES];
    memcpy(buf, WUBU_CHAIN_ANCHOR_MAGIC, 8u);
    memcpy(buf + 8u, &count, 8u);
    memcpy(buf + 16u, head, WUBU_HEBB_DIGEST_BYTES);
    int ok = fwrite(buf, 1, sizeof(buf), fp) == sizeof(buf);
    if (fclose(fp) != 0) ok = 0;
    if (!ok) {
        remove(tpath);
        return -1;
    }
    if (rename(tpath, apath) != 0) {
        remove(tpath);
        return -1;
    }
    return 0;
}

int wubu_chain_check_anchor(const WuBuChainLedger *log, const char *path)
{
    if (!log || !path || !path[0]) return -1;
    char apath[1024];
    if (chain_anchor_path(apath, sizeof(apath), path) != 0) return -1;
    FILE *fp = fopen(apath, "rb");
    if (!fp) return (errno == ENOENT) ? 1 : -1;
    uint8_t buf[WUBU_CHAIN_ANCHOR_BYTES];
    int ok = fread(buf, 1, sizeof(buf), fp) == sizeof(buf);
    int extra = fgetc(fp);
    fclose(fp);
    if (!ok || extra != EOF) return -1;
    if (memcmp(buf, WUBU_CHAIN_ANCHOR_MAGIC, 8u) != 0) return -1;
    uint64_t count = 0u;
    memcpy(&count, buf + 8u, 8u);
    if (count != (uint64_t)wubu_chain_len(log)) return -1;
    uint8_t head[WUBU_HEBB_DIGEST_BYTES];
    memset(head, 0, sizeof(head));
    if (wubu_chain_head(log, head) != 0) return -1;
    if (memcmp(head, buf + 16u, WUBU_HEBB_DIGEST_BYTES) != 0) return -1;
    return 0;
}
