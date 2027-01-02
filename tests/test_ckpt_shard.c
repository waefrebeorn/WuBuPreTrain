/*
 * test_ckpt_shard.c -- checkpoint shard transport gate (G2).
 *
 * Covers the WuBuCore SHA-256 parity vectors, the PennyChain binary Merkle
 * root (including odd-node promotion and the empty tree), leaf proofs, an
 * on-disk split -> verify -> reassemble round trip, corruption rejection,
 * missing-shard rejection and whole-file sha mismatch rejection.
 */
#include "wubu_ckpt_shard.h"

#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static uint64_t g_checks = 0u;
static uint64_t g_failures = 0u;

#define CHECK(cond, fmt, ...) do { \
    g_checks++; \
    if (!(cond)) { \
        g_failures++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

static const char *TMP_DIR = NULL;

static void write_bytes(const char *path, const uint8_t *data, size_t len)
{
    FILE *fp = fopen(path, "wb");
    if (!fp) return;
    if (len > 0) fwrite(data, 1, len, fp);
    fclose(fp);
}

static uint64_t splitmix(uint64_t *s)
{
    uint64_t z = (*s += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static void fill_bytes(uint8_t *buf, size_t len, uint64_t seed)
{
    for (size_t i = 0; i < len; i++) {
        if (i % 8u == 0u) {
            uint64_t v = splitmix(&seed);
            for (size_t j = 0; j < 8u && i + j < len; j++) {
                buf[i + j] = (uint8_t)(v >> (8u * j));
            }
        }
    }
}

static void ref_merkle_root(const char **leaves, uint64_t count, char *out)
{
    if (count == 0) {
        wubu_ckpt_shard_sha256_hex((const uint8_t *)"empty", 5, out);
        return;
    }
    char cur[64][WUBU_CKPT_SHARD_SHA256_HEX];
    uint64_t n = count;
    for (uint64_t i = 0; i < n && i < 64; i++) {
        strcpy(cur[i], leaves[i]);
    }
    while (n > 1) {
        uint64_t next = 0;
        for (uint64_t i = 0; i < n; i += 2) {
            if (i + 1 < n) {
                char pair[130];
                snprintf(pair, sizeof(pair), "%s%s", cur[i], cur[i + 1]);
                wubu_ckpt_shard_sha256_hex((const uint8_t *)pair, 128, cur[next]);
            } else {
                strcpy(cur[next], cur[i]);
            }
            next++;
        }
        n = next;
    }
    strcpy(out, cur[0]);
}

static void test_sha256_vectors(void)
{
    char hex[WUBU_CKPT_SHARD_SHA256_HEX];
    wubu_ckpt_shard_sha256_hex((const uint8_t *)"", 0, hex);
    CHECK(strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0,
          "sha256('') mismatch: %s", hex);
    wubu_ckpt_shard_sha256_hex((const uint8_t *)"abc", 3, hex);
    CHECK(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0,
          "sha256('abc') mismatch: %s", hex);
    uint8_t big[1000];
    for (size_t i = 0; i < sizeof(big); i++) big[i] = (uint8_t)('a' + (i % 26));
    wubu_ckpt_shard_sha256_hex(big, sizeof(big), hex);
    CHECK(wubu_ckpt_shard_hex_valid(hex), "sha256 hex invalid");
}

static void test_merkle_and_proofs(void)
{
    char leaves_storage[5][WUBU_CKPT_SHARD_SHA256_HEX];
    const char *leaves[5];
    for (int i = 0; i < 5; i++) {
        char msg[32];
        snprintf(msg, sizeof(msg), "leaf-%d", i);
        wubu_ckpt_shard_sha256_hex((const uint8_t *)msg, strlen(msg), leaves_storage[i]);
        leaves[i] = leaves_storage[i];
    }
    char empty_root[WUBU_CKPT_SHARD_SHA256_HEX];
    char expected_empty[WUBU_CKPT_SHARD_SHA256_HEX];
    CHECK(wubu_ckpt_shard_merkle_root(NULL, 0, empty_root) == 0, "empty root failed");
    wubu_ckpt_shard_sha256_hex((const uint8_t *)"empty", 5, expected_empty);
    CHECK(strcmp(empty_root, expected_empty) == 0, "empty root != sha256(empty)");

    for (uint64_t count = 1; count <= 5; count++) {
        char root[WUBU_CKPT_SHARD_SHA256_HEX];
        char ref[WUBU_CKPT_SHARD_SHA256_HEX];
        CHECK(wubu_ckpt_shard_merkle_root(leaves, count, root) == 0, "root failed n=%llu",
              (unsigned long long)count);
        ref_merkle_root(leaves, count, ref);
        CHECK(strcmp(root, ref) == 0, "root mismatch n=%llu", (unsigned long long)count);
        for (uint64_t idx = 0; idx < count; idx++) {
            char siblings[WUBU_CKPT_SHARD_MAX_PROOF][WUBU_CKPT_SHARD_SHA256_HEX];
            char sides[WUBU_CKPT_SHARD_MAX_PROOF];
            uint64_t plen = 0;
            CHECK(wubu_ckpt_shard_merkle_proof(leaves, count, idx, siblings, sides,
                                               WUBU_CKPT_SHARD_MAX_PROOF, &plen) == 0,
                  "proof build failed n=%llu idx=%llu",
                  (unsigned long long)count, (unsigned long long)idx);
            const char *sib_ptrs[WUBU_CKPT_SHARD_MAX_PROOF];
            for (uint64_t p = 0; p < plen; p++) sib_ptrs[p] = siblings[p];
            CHECK(wubu_ckpt_shard_verify_proof(leaves[idx], idx, count, sib_ptrs,
                                               sides, plen, root) == 1,
                  "proof verify failed n=%llu idx=%llu",
                  (unsigned long long)count, (unsigned long long)idx);
            /* Tampered leaf must fail. */
            char bad_leaf[WUBU_CKPT_SHARD_SHA256_HEX];
            strcpy(bad_leaf, leaves[idx]);
            bad_leaf[0] = (bad_leaf[0] == '0') ? '1' : '0';
            CHECK(wubu_ckpt_shard_verify_proof(bad_leaf, idx, count, sib_ptrs,
                                               sides, plen, root) == 0,
                  "tampered leaf accepted n=%llu idx=%llu",
                  (unsigned long long)count, (unsigned long long)idx);
            if (plen > 0) {
                CHECK(wubu_ckpt_shard_verify_proof(leaves[idx], idx, count, sib_ptrs,
                                                   sides, plen - 1, root) == 0,
                      "short proof accepted");
            }
        }
    }
}

static void test_file_roundtrip(void)
{
    char src_path[512], shard_dir[512], manifest_path[512], out_path[512];
    snprintf(src_path, sizeof(src_path), "%s/blob.bin", TMP_DIR);
    snprintf(shard_dir, sizeof(shard_dir), "%s/shards", TMP_DIR);
    snprintf(manifest_path, sizeof(manifest_path), "%s/shards.json", TMP_DIR);
    snprintf(out_path, sizeof(out_path), "%s/reassembled.bin", TMP_DIR);
    char cmd[600];
    snprintf(cmd, sizeof(cmd), "mkdir -p '%s'", shard_dir);
    if (system(cmd) != 0) { CHECK(false, "mkdir failed"); return; }

    const size_t total = 100000u;
    uint8_t *src = (uint8_t *)malloc(total);
    uint8_t *out = (uint8_t *)malloc(total);
    if (!src || !out) { CHECK(false, "alloc failed"); free(src); free(out); return; }
    fill_bytes(src, total, 12345u);
    write_bytes(src_path, src, total);

    WuBuCkptShardPlan plan;
    CHECK(wubu_ckpt_shard_split_file(src_path, 30000u, shard_dir, &plan) == 0,
          "split failed");
    CHECK(plan.count == 4u, "expected 4 shards, got %llu",
          (unsigned long long)plan.count);
    CHECK(plan.file_bytes == total, "file_bytes mismatch");
    CHECK(wubu_ckpt_shard_write_manifest(manifest_path, &plan) == 0,
          "manifest write failed");

    WuBuCkptShardPlan read_plan;
    CHECK(wubu_ckpt_shard_read_manifest(manifest_path, &read_plan) == 0,
          "manifest read failed");
    CHECK(read_plan.count == plan.count, "read count mismatch");
    CHECK(strcmp(read_plan.merkle_root, plan.merkle_root) == 0, "read root mismatch");
    CHECK(strcmp(read_plan.file_sha256, plan.file_sha256) == 0, "read file sha mismatch");

    CHECK(wubu_ckpt_shard_verify_dir(shard_dir, &read_plan, out_path) == 0,
          "verify/reassemble failed");
    FILE *fp = fopen(out_path, "rb");
    size_t got = fp ? fread(out, 1, total, fp) : 0;
    if (fp) fclose(fp);
    CHECK(got == total && memcmp(src, out, total) == 0,
          "reassembled bytes differ (got=%zu)", got);

    /* Corrupt one shard byte: verification must fail closed. */
    char victim[700];
    snprintf(victim, sizeof(victim), "%s/%s", shard_dir, plan.leaves[1].name);
    FILE *vf = fopen(victim, "r+b");
    CHECK(vf != NULL, "cannot open victim shard");
    if (vf) {
        int ch = fgetc(vf);
        fseek(vf, 0, SEEK_SET);
        fputc(ch ^ 0x40, vf);
        fclose(vf);
    }
    CHECK(wubu_ckpt_shard_verify_dir(shard_dir, &read_plan, NULL) != 0,
          "corrupted shard accepted");

    /* Repair the shard by re-splitting, then corrupt the whole-file sha. */
    WuBuCkptShardPlan plan2;
    CHECK(wubu_ckpt_shard_split_file(src_path, 30000u, shard_dir, &plan2) == 0,
          "resplit failed");
    WuBuCkptShardPlan bad_plan = plan2;
    bad_plan.file_sha256[0] = (bad_plan.file_sha256[0] == '0') ? '1' : '0';
    CHECK(wubu_ckpt_shard_verify_dir(shard_dir, &bad_plan, NULL) != 0,
          "whole-file sha mismatch accepted");

    /* Missing shard must fail. */
    char missing[700];
    snprintf(missing, sizeof(missing), "%s/%s", shard_dir, plan2.leaves[0].name);
    if (unlink(missing) != 0) { /* ignore */ }
    CHECK(wubu_ckpt_shard_verify_dir(shard_dir, &plan2, NULL) != 0,
          "missing shard accepted");

    wubu_ckpt_shard_plan_free(&plan);
    wubu_ckpt_shard_plan_free(&read_plan);
    wubu_ckpt_shard_plan_free(&plan2);
    free(src);
    free(out);
}

int main(void)
{
    char tmpl[] = "/tmp/wubu_ckpt_shard_XXXXXX";
    TMP_DIR = mkdtemp(tmpl);
    if (!TMP_DIR) {
        fprintf(stderr, "FAIL: mkdtemp failed\n");
        return 1;
    }
    test_sha256_vectors();
    test_merkle_and_proofs();
    test_file_roundtrip();
    printf("[ckpt-shard] checks %" PRIu64 "/%" PRIu64 " failures=%" PRIu64 "\n",
           g_checks - g_failures, g_checks, g_failures);
    return g_failures == 0u ? 0 : 1;
}