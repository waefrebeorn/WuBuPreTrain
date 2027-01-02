/*
 * wubu_ckpt_shard.c -- fixed-size checkpoint shards, binary Merkle root and
 * leaf proofs (ARCHITECTURE.md "Model Shard Distribution").
 *
 * SHA-256 follows the owner's WuBuCore wubusha256.c (clean-room FIPS 180-4)
 * and the Merkle tree follows WuBuCore PennyChain pennychain.c: pair hashes
 * concatenate two hex strings and hash them, odd nodes promote, empty roots
 * to sha256("empty").
 */
#include "wubu_ckpt_shard.h"

#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------------- */
/* SHA-256 (bit-identical to WuBuCore wubusha256.c)                          */
/* ------------------------------------------------------------------------- */

static const uint32_t WUBU_SHARD_K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
    0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
    0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
    0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
    0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};

#define WUBU_SHARD_ROTR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))

static void shard_sha256_block(uint32_t h[8], const uint8_t *p)
{
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)p[i * 4] << 24) | ((uint32_t)p[i * 4 + 1] << 16) |
               ((uint32_t)p[i * 4 + 2] << 8) | (uint32_t)p[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = WUBU_SHARD_ROTR(w[i - 15], 7) ^ WUBU_SHARD_ROTR(w[i - 15], 18) ^
                      (w[i - 15] >> 3);
        uint32_t s1 = WUBU_SHARD_ROTR(w[i - 2], 17) ^ WUBU_SHARD_ROTR(w[i - 2], 19) ^
                      (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = WUBU_SHARD_ROTR(e, 6) ^ WUBU_SHARD_ROTR(e, 11) ^ WUBU_SHARD_ROTR(e, 25);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t t1 = hh + S1 + ch + WUBU_SHARD_K[i] + w[i];
        uint32_t S0 = WUBU_SHARD_ROTR(a, 2) ^ WUBU_SHARD_ROTR(a, 13) ^ WUBU_SHARD_ROTR(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        hh = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

typedef struct {
    uint32_t h[8];
    uint64_t total_bytes;
    uint8_t  buf[64];
    size_t   used;
} WuBuShardShaCtx;

static void shard_sha_init(WuBuShardShaCtx *ctx)
{
    static const uint32_t iv[8] = {
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    };
    memcpy(ctx->h, iv, sizeof(iv));
    ctx->total_bytes = 0;
    ctx->used = 0;
}

static void shard_sha_update(WuBuShardShaCtx *ctx, const uint8_t *data, size_t len)
{
    ctx->total_bytes += (uint64_t)len;
    if (ctx->used > 0) {
        size_t take = sizeof(ctx->buf) - ctx->used;
        if (take > len) take = len;
        memcpy(ctx->buf + ctx->used, data, take);
        ctx->used += take;
        data += take;
        len -= take;
        if (ctx->used == sizeof(ctx->buf)) {
            shard_sha256_block(ctx->h, ctx->buf);
            ctx->used = 0;
        }
    }
    while (len >= 64) {
        shard_sha256_block(ctx->h, data);
        data += 64;
        len -= 64;
    }
    if (len > 0) {
        memcpy(ctx->buf, data, len);
        ctx->used = len;
    }
}

static void shard_sha_final_hex(WuBuShardShaCtx *ctx, char out[WUBU_CKPT_SHARD_SHA256_HEX])
{
    uint64_t bitlen = ctx->total_bytes * 8u;
    uint8_t pad[128];
    size_t rem = ctx->used;
    size_t total_pad = (rem < 56) ? 64 : 128;
    memset(pad, 0, sizeof(pad));
    if (rem > 0) memcpy(pad, ctx->buf, rem);
    pad[rem] = 0x80;
    for (int i = 0; i < 8; i++) {
        pad[total_pad - 1 - (size_t)i] = (uint8_t)(bitlen >> (8 * i));
    }
    size_t nblocks = total_pad / 64;
    for (size_t i = 0; i < nblocks; i++) {
        shard_sha256_block(ctx->h, pad + i * 64);
    }
    static const char *HEX = "0123456789abcdef";
    for (int i = 0; i < 8; i++) {
        out[i * 8 + 0] = HEX[(ctx->h[i] >> 28) & 0xf];
        out[i * 8 + 1] = HEX[(ctx->h[i] >> 24) & 0xf];
        out[i * 8 + 2] = HEX[(ctx->h[i] >> 20) & 0xf];
        out[i * 8 + 3] = HEX[(ctx->h[i] >> 16) & 0xf];
        out[i * 8 + 4] = HEX[(ctx->h[i] >> 12) & 0xf];
        out[i * 8 + 5] = HEX[(ctx->h[i] >> 8) & 0xf];
        out[i * 8 + 6] = HEX[(ctx->h[i] >> 4) & 0xf];
        out[i * 8 + 7] = HEX[ctx->h[i] & 0xf];
    }
    out[64] = '\0';
}

void wubu_ckpt_shard_sha256_hex(const uint8_t *data, size_t len,
                                char out[WUBU_CKPT_SHARD_SHA256_HEX])
{
    WuBuShardShaCtx ctx;
    shard_sha_init(&ctx);
    if (data && len > 0) shard_sha_update(&ctx, data, len);
    shard_sha_final_hex(&ctx, out);
}

bool wubu_ckpt_shard_hex_valid(const char *hex)
{
    if (!hex) return false;
    for (size_t i = 0; i < 64; i++) {
        if (!isxdigit((unsigned char)hex[i])) return false;
    }
    return hex[64] == '\0';
}

/* ------------------------------------------------------------------------- */
/* PennyChain binary Merkle tree                                             */
/* ------------------------------------------------------------------------- */

static void merkle_hash_pair(const char *a, const char *b,
                             char out[WUBU_CKPT_SHARD_SHA256_HEX])
{
    char buf[2 * WUBU_CKPT_SHARD_SHA256_HEX];
    memcpy(buf, a, 64);
    memcpy(buf + 64, b, 64);
    wubu_ckpt_shard_sha256_hex((const uint8_t *)buf, 128, out);
}

int wubu_ckpt_shard_merkle_root(const char *const *leaf_hex, uint64_t count,
                                char out_root[WUBU_CKPT_SHARD_SHA256_HEX])
{
    if (!out_root) return -1;
    if (count == 0) {
        wubu_ckpt_shard_sha256_hex((const uint8_t *)"empty", 5, out_root);
        return 0;
    }
    if (!leaf_hex) return -1;
    char (*level)[WUBU_CKPT_SHARD_SHA256_HEX] =
        (char (*)[WUBU_CKPT_SHARD_SHA256_HEX])malloc(
            (size_t)count * WUBU_CKPT_SHARD_SHA256_HEX);
    if (!level) return -1;
    for (uint64_t i = 0; i < count; i++) {
        if (!leaf_hex[i] || !wubu_ckpt_shard_hex_valid(leaf_hex[i])) {
            free(level);
            return -1;
        }
        memcpy(level[i], leaf_hex[i], WUBU_CKPT_SHARD_SHA256_HEX);
    }
    uint64_t n = count;
    while (n > 1) {
        uint64_t next = 0;
        for (uint64_t i = 0; i < n; i += 2) {
            if (i + 1 < n) {
                char tmp[WUBU_CKPT_SHARD_SHA256_HEX];
                merkle_hash_pair(level[i], level[i + 1], tmp);
                memcpy(level[next], tmp, WUBU_CKPT_SHARD_SHA256_HEX);
            } else {
                memcpy(level[next], level[i], WUBU_CKPT_SHARD_SHA256_HEX);
            }
            next++;
        }
        n = next;
    }
    memcpy(out_root, level[0], WUBU_CKPT_SHARD_SHA256_HEX);
    free(level);
    return 0;
}

int wubu_ckpt_shard_merkle_proof(const char *const *leaf_hex, uint64_t count,
                                 uint64_t index,
                                 char siblings[][WUBU_CKPT_SHARD_SHA256_HEX],
                                 char *out_sides, uint64_t cap,
                                 uint64_t *out_len)
{
    if (!out_len || count == 0 || index >= count || !leaf_hex) return -1;
    if (cap > 0 && (!siblings || !out_sides)) return -1;
    char (*level)[WUBU_CKPT_SHARD_SHA256_HEX] =
        (char (*)[WUBU_CKPT_SHARD_SHA256_HEX])malloc(
            (size_t)count * WUBU_CKPT_SHARD_SHA256_HEX);
    if (!level) return -1;
    for (uint64_t i = 0; i < count; i++) {
        if (!leaf_hex[i] || !wubu_ckpt_shard_hex_valid(leaf_hex[i])) {
            free(level);
            return -1;
        }
        memcpy(level[i], leaf_hex[i], WUBU_CKPT_SHARD_SHA256_HEX);
    }
    uint64_t n = count;
    uint64_t idx = index;
    uint64_t used = 0;
    while (n > 1) {
        int has_sibling = (idx % 2u == 0u) ? (idx + 1u < n) : 1;
        if (has_sibling) {
            if (used >= cap) {
                free(level);
                return -1;
            }
            uint64_t sib = idx ^ 1u;
            memcpy(siblings[used], level[sib], WUBU_CKPT_SHARD_SHA256_HEX);
            out_sides[used] = (idx % 2u == 0u) ? 'R' : 'L';
            used++;
        }
        uint64_t next = 0;
        for (uint64_t i = 0; i < n; i += 2) {
            if (i + 1 < n) {
                char tmp[WUBU_CKPT_SHARD_SHA256_HEX];
                merkle_hash_pair(level[i], level[i + 1], tmp);
                memcpy(level[next], tmp, WUBU_CKPT_SHARD_SHA256_HEX);
            } else {
                memcpy(level[next], level[i], WUBU_CKPT_SHARD_SHA256_HEX);
            }
            next++;
        }
        n = next;
        idx /= 2u;
    }
    free(level);
    *out_len = used;
    return 0;
}

int wubu_ckpt_shard_verify_proof(const char *leaf_hex, uint64_t index,
                                 uint64_t count,
                                 const char *const *siblings,
                                 const char *sides, uint64_t proof_len,
                                 const char *root_hex)
{
    if (!leaf_hex || !root_hex || count == 0 || index >= count) return -1;
    if (!wubu_ckpt_shard_hex_valid(leaf_hex)) return -1;
    char cur[WUBU_CKPT_SHARD_SHA256_HEX];
    memcpy(cur, leaf_hex, WUBU_CKPT_SHARD_SHA256_HEX);
    uint64_t n = count;
    uint64_t idx = index;
    uint64_t used = 0;
    while (n > 1) {
        int has_sibling = (idx % 2u == 0u) ? (idx + 1u < n) : 1;
        if (has_sibling) {
            if (used >= proof_len || !siblings || !sides) return 0;
            if (!wubu_ckpt_shard_hex_valid(siblings[used])) return 0;
            char pair[2 * WUBU_CKPT_SHARD_SHA256_HEX];
            if (sides[used] == 'R') {
                memcpy(pair, cur, 64);
                memcpy(pair + 64, siblings[used], 64);
            } else if (sides[used] == 'L') {
                memcpy(pair, siblings[used], 64);
                memcpy(pair + 64, cur, 64);
            } else {
                return -1;
            }
            wubu_ckpt_shard_sha256_hex((const uint8_t *)pair, 128, cur);
            used++;
        }
        n = (n + 1u) / 2u;
        idx /= 2u;
    }
    if (used != proof_len) return 0;
    return strcmp(cur, root_hex) == 0 ? 1 : 0;
}

/* ------------------------------------------------------------------------- */
/* File splitting / hashing                                                  */
/* ------------------------------------------------------------------------- */

static const char *path_basename(const char *path)
{
    const char *slash = strrchr(path, '/');
    return slash ? slash + 1 : path;
}

static void shard_file_name(const char *basename, uint64_t index,
                            char out[WUBU_CKPT_SHARD_NAME_MAX])
{
    if (index < 10000u) {
        snprintf(out, WUBU_CKPT_SHARD_NAME_MAX, "%s.%04llu", basename,
                 (unsigned long long)index);
    } else {
        snprintf(out, WUBU_CKPT_SHARD_NAME_MAX, "%s.%llu", basename,
                 (unsigned long long)index);
    }
}

void wubu_ckpt_shard_plan_free(WuBuCkptShardPlan *plan)
{
    if (!plan) return;
    free(plan->leaves);
    memset(plan, 0, sizeof(*plan));
}

static int file_size_bytes(FILE *fp, uint64_t *out)
{
    if (fseek(fp, 0, SEEK_END) != 0) return -1;
    long end = ftell(fp);
    if (end < 0) return -1;
    if (fseek(fp, 0, SEEK_SET) != 0) return -1;
    *out = (uint64_t)end;
    return 0;
}

static uint64_t min_u64(uint64_t a, uint64_t b) { return a < b ? a : b; }

int wubu_ckpt_shard_split_file(const char *path, uint64_t shard_bytes,
                               const char *out_dir, WuBuCkptShardPlan *out_plan)
{
    if (!path || !out_plan || shard_bytes == 0) return -1;
    memset(out_plan, 0, sizeof(*out_plan));
    out_plan->shard_bytes = shard_bytes;
    FILE *in = fopen(path, "rb");
    if (!in) return -1;

    uint64_t file_size = 0;
    if (file_size_bytes(in, &file_size) != 0) {
        fclose(in);
        return -1;
    }
    const char *base = path_basename(path);
    snprintf(out_plan->file_name, sizeof(out_plan->file_name), "%s", base);
    out_plan->file_bytes = file_size;
    uint64_t count = (file_size + shard_bytes - 1u) / shard_bytes;
    out_plan->count = count;
    if (count > 0) {
        out_plan->leaves =
            (WuBuCkptShardLeaf *)calloc((size_t)count, sizeof(WuBuCkptShardLeaf));
        if (!out_plan->leaves) {
            fclose(in);
            return -1;
        }
    }

    uint8_t *buf = (uint8_t *)malloc((size_t)min_u64(shard_bytes, 1ULL << 20));
    if (!buf) {
        fclose(in);
        wubu_ckpt_shard_plan_free(out_plan);
        return -1;
    }
    size_t buf_cap = (size_t)min_u64(shard_bytes, 1ULL << 20);
    WuBuShardShaCtx whole;
    shard_sha_init(&whole);

    uint64_t offset = 0;
    int rc = 0;
    for (uint64_t i = 0; i < count && rc == 0; i++) {
        WuBuCkptShardLeaf *leaf = &out_plan->leaves[i];
        leaf->index = i;
        leaf->offset = offset;
        leaf->bytes = min_u64(shard_bytes, file_size - offset);
        shard_file_name(base, i, leaf->name);

        FILE *out = NULL;
        if (out_dir && out_dir[0]) {
            char out_path[1024];
            int n = snprintf(out_path, sizeof(out_path), "%s/%s", out_dir, leaf->name);
            if (n <= 0 || (size_t)n >= sizeof(out_path)) {
                rc = -1;
                break;
            }
            out = fopen(out_path, "wb");
            if (!out) {
                rc = -1;
                break;
            }
        }
        WuBuShardShaCtx leaf_ctx;
        shard_sha_init(&leaf_ctx);
        uint64_t remaining = leaf->bytes;
        while (remaining > 0) {
            size_t want = (size_t)min_u64(remaining, (uint64_t)buf_cap);
            size_t got = fread(buf, 1, want, in);
            if (got != want) {
                rc = -1;
                break;
            }
            shard_sha_update(&leaf_ctx, buf, got);
            shard_sha_update(&whole, buf, got);
            if (out && fwrite(buf, 1, got, out) != got) {
                rc = -1;
                break;
            }
            remaining -= (uint64_t)got;
        }
        if (out) {
            if (fclose(out) != 0) rc = -1;
        }
        if (rc != 0) break;
        shard_sha_final_hex(&leaf_ctx, leaf->sha256);
        offset += leaf->bytes;
    }
    free(buf);
    fclose(in);
    if (rc != 0) {
        wubu_ckpt_shard_plan_free(out_plan);
        return -1;
    }
    shard_sha_final_hex(&whole, out_plan->file_sha256);

    const char **leaf_hex = NULL;
    if (count > 0) {
        leaf_hex = (const char **)malloc((size_t)count * sizeof(char *));
        if (!leaf_hex) {
            wubu_ckpt_shard_plan_free(out_plan);
            return -1;
        }
        for (uint64_t i = 0; i < count; i++) leaf_hex[i] = out_plan->leaves[i].sha256;
    }
    int mrc = wubu_ckpt_shard_merkle_root(leaf_hex, count, out_plan->merkle_root);
    free(leaf_hex);
    if (mrc != 0) {
        wubu_ckpt_shard_plan_free(out_plan);
        return -1;
    }
    return 0;
}

int wubu_ckpt_shard_plan_file(const char *path, uint64_t shard_bytes,
                              WuBuCkptShardPlan *out_plan)
{
    return wubu_ckpt_shard_split_file(path, shard_bytes, NULL, out_plan);
}

/* ------------------------------------------------------------------------- */
/* Manifest JSON                                                             */
/* ------------------------------------------------------------------------- */

int wubu_ckpt_shard_write_manifest(const char *path,
                                   const WuBuCkptShardPlan *plan)
{
    if (!path || !plan) return -1;
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    int ok = 1;
    fprintf(fp, "{\n");
    fprintf(fp, "  \"schema\": \"wubu.ckpt.shard.manifest\",\n");
    fprintf(fp, "  \"hash\": \"sha256\",\n");
    fprintf(fp, "  \"merkle\": \"pennychain-binary\",\n");
    fprintf(fp, "  \"file\": \"%s\",\n", plan->file_name);
    fprintf(fp, "  \"file_bytes\": %llu,\n", (unsigned long long)plan->file_bytes);
    fprintf(fp, "  \"file_sha256\": \"%s\",\n", plan->file_sha256);
    fprintf(fp, "  \"shard_bytes\": %llu,\n", (unsigned long long)plan->shard_bytes);
    fprintf(fp, "  \"shard_count\": %llu,\n", (unsigned long long)plan->count);
    fprintf(fp, "  \"shard_merkle_root\": \"%s\",\n", plan->merkle_root);
    fprintf(fp, "  \"shards\": [");
    const char **leaf_hex = NULL;
    if (plan->count > 0) {
        leaf_hex = (const char **)malloc((size_t)plan->count * sizeof(char *));
        if (!leaf_hex) {
            fclose(fp);
            return -1;
        }
        for (uint64_t i = 0; i < plan->count; i++) leaf_hex[i] = plan->leaves[i].sha256;
    }
    for (uint64_t i = 0; i < plan->count && ok; i++) {
        const WuBuCkptShardLeaf *leaf = &plan->leaves[i];
        char siblings[WUBU_CKPT_SHARD_MAX_PROOF][WUBU_CKPT_SHARD_SHA256_HEX];
        char sides[WUBU_CKPT_SHARD_MAX_PROOF];
        uint64_t proof_len = 0;
        if (wubu_ckpt_shard_merkle_proof(leaf_hex, plan->count, i, siblings, sides,
                                         WUBU_CKPT_SHARD_MAX_PROOF, &proof_len) != 0) {
            ok = 0;
            break;
        }
        fprintf(fp, "%s\n    {\n", i ? "," : "");
        fprintf(fp, "      \"index\": %llu,\n", (unsigned long long)leaf->index);
        fprintf(fp, "      \"name\": \"%s\",\n", leaf->name);
        fprintf(fp, "      \"bytes\": %llu,\n", (unsigned long long)leaf->bytes);
        fprintf(fp, "      \"sha256\": \"%s\",\n", leaf->sha256);
        fprintf(fp, "      \"proof\": [");
        for (uint64_t p = 0; p < proof_len; p++) {
            fprintf(fp, "%s{\"side\": \"%c\", \"hash\": \"%s\"}",
                    p ? ", " : "", sides[p], siblings[p]);
        }
        fprintf(fp, "]\n    }");
    }
    free(leaf_hex);
    fprintf(fp, "\n  ]\n}\n");
    if (fclose(fp) != 0) ok = 0;
    return ok ? 0 : -1;
}

/* Minimal JSON readers tailored to our own manifest documents. */
static const char *json_skip_ws(const char *p)
{
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    return p;
}

static int json_find_string(const char *start, const char *end, const char *key,
                            char *out, size_t cap)
{
    if (!start || !end || !key || !out || cap == 0) return -1;
    char pat[96];
    int n = snprintf(pat, sizeof(pat), "\"%s\"", key);
    if (n <= 0 || (size_t)n >= sizeof(pat)) return -1;
    size_t pat_len = (size_t)n;
    for (const char *p = start; p + pat_len <= end; p++) {
        if (memcmp(p, pat, pat_len) != 0) continue;
        const char *q = json_skip_ws(p + pat_len);
        if (q >= end || *q != ':') continue;
        q = json_skip_ws(q + 1);
        if (q >= end || *q != '"') continue;
        q++;
        size_t k = 0;
        while (q < end && *q != '"') {
            if (*q == '\\' && q + 1 < end) q++;
            if (k + 1 < cap) out[k++] = *q;
            q++;
        }
        if (q >= end) return -1;
        out[k] = '\0';
        return 0;
    }
    return -1;
}

static int json_find_u64(const char *start, const char *end, const char *key,
                         uint64_t *out)
{
    if (!start || !end || !key || !out) return -1;
    char pat[96];
    int n = snprintf(pat, sizeof(pat), "\"%s\"", key);
    if (n <= 0 || (size_t)n >= sizeof(pat)) return -1;
    size_t pat_len = (size_t)n;
    for (const char *p = start; p + pat_len <= end; p++) {
        if (memcmp(p, pat, pat_len) != 0) continue;
        const char *q = json_skip_ws(p + pat_len);
        if (q >= end || *q != ':') continue;
        q = json_skip_ws(q + 1);
        if (q >= end || !isdigit((unsigned char)*q)) continue;
        errno = 0;
        char *endp = NULL;
        unsigned long long v = strtoull(q, &endp, 10);
        if (errno != 0 || endp == q || endp > end) return -1;
        *out = (uint64_t)v;
        return 0;
    }
    return -1;
}

static const char *json_object_end(const char *p, const char *end)
{
    if (p >= end || *p != '{') return NULL;
    int depth = 0;
    int in_str = 0;
    for (const char *q = p; q < end; q++) {
        if (in_str) {
            if (*q == '\\' && q + 1 < end) { q++; continue; }
            if (*q == '"') in_str = 0;
            continue;
        }
        if (*q == '"') { in_str = 1; continue; }
        if (*q == '{') depth++;
        else if (*q == '}') {
            depth--;
            if (depth == 0) return q + 1;
        }
    }
    return NULL;
}

int wubu_ckpt_shard_read_manifest(const char *path, WuBuCkptShardPlan *out_plan)
{
    if (!path || !out_plan) return -1;
    memset(out_plan, 0, sizeof(*out_plan));
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
    long sz = ftell(fp);
    if (sz <= 0) { fclose(fp); return -1; }
    rewind(fp);
    char *text = (char *)malloc((size_t)sz + 1);
    if (!text) { fclose(fp); return -1; }
    size_t got = fread(text, 1, (size_t)sz, fp);
    fclose(fp);
    text[got] = '\0';
    const char *end = text + got;

    char file_sha[WUBU_CKPT_SHARD_SHA256_HEX];
    char root[WUBU_CKPT_SHARD_SHA256_HEX];
    if (json_find_string(text, end, "file_sha256", file_sha, sizeof(file_sha)) != 0 ||
        json_find_string(text, end, "shard_merkle_root", root, sizeof(root)) != 0 ||
        json_find_u64(text, end, "shard_bytes", &out_plan->shard_bytes) != 0 ||
        json_find_u64(text, end, "shard_count", &out_plan->count) != 0) {
        free(text);
        return -1;
    }
    if (!wubu_ckpt_shard_hex_valid(file_sha) || !wubu_ckpt_shard_hex_valid(root)) {
        free(text);
        return -1;
    }
    memcpy(out_plan->file_sha256, file_sha, sizeof(file_sha));
    memcpy(out_plan->merkle_root, root, sizeof(root));
    if (json_find_u64(text, end, "file_bytes", &out_plan->file_bytes) != 0) {
        out_plan->file_bytes = 0;
    }
    (void)json_find_string(text, end, "file", out_plan->file_name,
                           sizeof(out_plan->file_name));

    const char *shards_key = strstr(text, "\"shards\"");
    if (!shards_key || shards_key >= end) { free(text); return -1; }
    const char *arr = strchr(shards_key, '[');
    if (!arr || arr >= end) { free(text); return -1; }
    uint64_t count = out_plan->count;
    if (count > 0) {
        out_plan->leaves = (WuBuCkptShardLeaf *)calloc((size_t)count,
                                                       sizeof(WuBuCkptShardLeaf));
        if (!out_plan->leaves) { free(text); return -1; }
    }
    const char *p = arr + 1;
    uint64_t parsed = 0;
    while (parsed < count && p < end) {
        p = json_skip_ws(p);
        while (p < end && *p != '{' && *p != ']') p++;
        if (p >= end || *p == ']') break;
        const char *obj_end = json_object_end(p, end);
        if (!obj_end) { wubu_ckpt_shard_plan_free(out_plan); free(text); return -1; }
        WuBuCkptShardLeaf *leaf = &out_plan->leaves[parsed];
        uint64_t idx = 0, bytes = 0;
        char sha[WUBU_CKPT_SHARD_SHA256_HEX];
        if (json_find_u64(p, obj_end, "index", &idx) != 0 ||
            json_find_u64(p, obj_end, "bytes", &bytes) != 0 ||
            json_find_string(p, obj_end, "sha256", sha, sizeof(sha)) != 0 ||
            !wubu_ckpt_shard_hex_valid(sha)) {
            wubu_ckpt_shard_plan_free(out_plan);
            free(text);
            return -1;
        }
        if (idx != parsed) {
            wubu_ckpt_shard_plan_free(out_plan);
            free(text);
            return -1;
        }
        leaf->index = idx;
        leaf->bytes = bytes;
        memcpy(leaf->sha256, sha, sizeof(sha));
        if (json_find_string(p, obj_end, "name", leaf->name, sizeof(leaf->name)) != 0) {
            snprintf(leaf->name, sizeof(leaf->name), "shard.%04llu",
                     (unsigned long long)idx);
        }
        if (parsed == 0) leaf->offset = 0;
        else leaf->offset = out_plan->leaves[parsed - 1].offset +
                            out_plan->leaves[parsed - 1].bytes;
        parsed++;
        p = obj_end;
    }
    if (parsed != count) {
        wubu_ckpt_shard_plan_free(out_plan);
        free(text);
        return -1;
    }
    /* Recompute the root from the ordered leaves; never trust it blindly. */
    const char **leaf_hex = NULL;
    if (count > 0) {
        leaf_hex = (const char **)malloc((size_t)count * sizeof(char *));
        if (!leaf_hex) { wubu_ckpt_shard_plan_free(out_plan); free(text); return -1; }
        for (uint64_t i = 0; i < count; i++) leaf_hex[i] = out_plan->leaves[i].sha256;
    }
    char recomputed[WUBU_CKPT_SHARD_SHA256_HEX];
    int mrc = wubu_ckpt_shard_merkle_root(leaf_hex, count, recomputed);
    free(leaf_hex);
    free(text);
    if (mrc != 0 || strcmp(recomputed, out_plan->merkle_root) != 0) {
        wubu_ckpt_shard_plan_free(out_plan);
        return -1;
    }
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Verification                                                              */
/* ------------------------------------------------------------------------- */

static int sha256_file_stream(FILE *fp, uint64_t limit, uint64_t *out_bytes,
                              char out_hex[WUBU_CKPT_SHARD_SHA256_HEX])
{
    uint8_t buf[65536];
    WuBuShardShaCtx ctx;
    shard_sha_init(&ctx);
    uint64_t total = 0;
    while (1) {
        if (limit && total >= limit) break;
        size_t want = sizeof(buf);
        if (limit && (uint64_t)want > limit - total) {
            want = (size_t)(limit - total);
        }
        size_t got = fread(buf, 1, want, fp);
        if (got > 0) {
            shard_sha_update(&ctx, buf, got);
            total += (uint64_t)got;
        }
        if (got < want) break;
    }
    if (out_bytes) *out_bytes = total;
    shard_sha_final_hex(&ctx, out_hex);
    return 0;
}

int wubu_ckpt_shard_verify_dir(const char *shard_dir,
                               const WuBuCkptShardPlan *plan,
                               const char *out_path)
{
    if (!plan || !shard_dir) return -1;
    const char **leaf_hex = NULL;
    if (plan->count > 0) {
        leaf_hex = (const char **)malloc((size_t)plan->count * sizeof(char *));
        if (!leaf_hex) return -1;
        for (uint64_t i = 0; i < plan->count; i++) leaf_hex[i] = plan->leaves[i].sha256;
    }
    char root[WUBU_CKPT_SHARD_SHA256_HEX];
    int mrc = wubu_ckpt_shard_merkle_root(leaf_hex, plan->count, root);
    if (mrc != 0 || strcmp(root, plan->merkle_root) != 0) {
        free(leaf_hex);
        return -1;
    }
    FILE *out = NULL;
    if (out_path && out_path[0]) {
        out = fopen(out_path, "wb");
        if (!out) { free(leaf_hex); return -1; }
    }
    WuBuShardShaCtx whole;
    shard_sha_init(&whole);
    uint64_t total = 0;
    int rc = 0;
    for (uint64_t i = 0; i < plan->count && rc == 0; i++) {
        const WuBuCkptShardLeaf *leaf = &plan->leaves[i];
        char spath[1024];
        int n = snprintf(spath, sizeof(spath), "%s/%s", shard_dir, leaf->name);
        if (n <= 0 || (size_t)n >= sizeof(spath)) { rc = -1; break; }
        FILE *in = fopen(spath, "rb");
        if (!in) { rc = -1; break; }
        uint64_t size = 0;
        char hex[WUBU_CKPT_SHARD_SHA256_HEX];
        if (fseek(in, 0, SEEK_END) != 0) { fclose(in); rc = -1; break; }
        long end = ftell(in);
        if (end < 0) { fclose(in); rc = -1; break; }
        rewind(in);
        size = (uint64_t)end;
        if (size != leaf->bytes) { fclose(in); rc = -1; break; }
        sha256_file_stream(in, 0, NULL, hex);
        if (strcmp(hex, leaf->sha256) != 0) { fclose(in); rc = -1; break; }
        rewind(in);
        uint8_t buf[65536];
        uint64_t remaining = size;
        while (remaining > 0) {
            size_t want = (size_t)min_u64(remaining, sizeof(buf));
            size_t got = fread(buf, 1, want, in);
            if (got != want) { rc = -1; break; }
            shard_sha_update(&whole, buf, got);
            if (out && fwrite(buf, 1, got, out) != got) { rc = -1; break; }
            remaining -= (uint64_t)got;
        }
        fclose(in);
        total += size;
        /* Check the manifest leaf proof against the recomputed root. */
        char siblings[WUBU_CKPT_SHARD_MAX_PROOF][WUBU_CKPT_SHARD_SHA256_HEX];
        char sides[WUBU_CKPT_SHARD_MAX_PROOF];
        uint64_t proof_len = 0;
        if (rc == 0) {
            if (wubu_ckpt_shard_merkle_proof(leaf_hex, plan->count, i, siblings,
                                             sides, WUBU_CKPT_SHARD_MAX_PROOF,
                                             &proof_len) != 0) {
                rc = -1;
            } else {
                const char *sib_ptrs[WUBU_CKPT_SHARD_MAX_PROOF];
                for (uint64_t p = 0; p < proof_len; p++) sib_ptrs[p] = siblings[p];
                if (wubu_ckpt_shard_verify_proof(leaf->sha256, i, plan->count,
                                                 sib_ptrs, sides, proof_len,
                                                 plan->merkle_root) != 1) {
                    rc = -1;
                }
            }
        }
    }
    free(leaf_hex);
    if (out && fclose(out) != 0) rc = -1;
    if (rc != 0) {
        if (out_path && out_path[0]) remove(out_path);
        return -1;
    }
    if (plan->file_bytes && total != plan->file_bytes) {
        if (out_path && out_path[0]) remove(out_path);
        return -1;
    }
    char whole_hex[WUBU_CKPT_SHARD_SHA256_HEX];
    shard_sha_final_hex(&whole, whole_hex);
    if (strcmp(whole_hex, plan->file_sha256) != 0) {
        if (out_path && out_path[0]) remove(out_path);
        return -1;
    }
    return 0;
}