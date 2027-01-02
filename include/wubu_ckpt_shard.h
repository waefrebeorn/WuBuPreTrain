/*
 * wubu_ckpt_shard.h -- fixed-size checkpoint shards with a binary Merkle root
 * and per-leaf proofs.
 *
 * The SHA-256 is bit-identical to WuBuCore wubusha256.c (FIPS 180-4) and the
 * Merkle math is the WuBuCore PennyChain scheme: leaf hashes are lowercase hex,
 * a pair is sha256(hex_left || hex_right), odd nodes promote, and an empty
 * tree roots to sha256("empty").  This is the shard transport described in
 * ARCHITECTURE.md ("Model Shard Distribution").
 */
#ifndef WUBU_CKPT_SHARD_H
#define WUBU_CKPT_SHARD_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define WUBU_CKPT_SHARD_SHA256_HEX 65
#define WUBU_CKPT_SHARD_DEFAULT_BYTES (64ULL * 1024ULL * 1024ULL)
#define WUBU_CKPT_SHARD_MAX_PROOF 64u
#define WUBU_CKPT_SHARD_NAME_MAX 128u

typedef struct {
    uint64_t index;
    uint64_t offset;
    uint64_t bytes;
    char     sha256[WUBU_CKPT_SHARD_SHA256_HEX];
    char     name[WUBU_CKPT_SHARD_NAME_MAX];
} WuBuCkptShardLeaf;

typedef struct {
    uint64_t           shard_bytes;
    uint64_t           file_bytes;
    char               file_name[WUBU_CKPT_SHARD_NAME_MAX];
    char               file_sha256[WUBU_CKPT_SHARD_SHA256_HEX];
    char               merkle_root[WUBU_CKPT_SHARD_SHA256_HEX];
    uint64_t           count;
    WuBuCkptShardLeaf *leaves;
} WuBuCkptShardPlan;

/* SHA-256 of data, lowercase hex. Identical to WuBuCore wubu_sha256_hex. */
void wubu_ckpt_shard_sha256_hex(const uint8_t *data, size_t len,
                                char out[WUBU_CKPT_SHARD_SHA256_HEX]);

/* PennyChain binary Merkle root over count leaf hex strings. */
int wubu_ckpt_shard_merkle_root(const char *const *leaf_hex, uint64_t count,
                                char out_root[WUBU_CKPT_SHARD_SHA256_HEX]);

/* Build the sibling proof for leaves[index]. out_sides is filled with 'L' or
 * 'R'. Returns 0 on success, -1 on bad input or insufficient capacity. */
int wubu_ckpt_shard_merkle_proof(const char *const *leaf_hex, uint64_t count,
                                 uint64_t index,
                                 char siblings[][WUBU_CKPT_SHARD_SHA256_HEX],
                                 char *out_sides, uint64_t cap,
                                 uint64_t *out_len);

/* Verify a leaf proof against root_hex. Returns 1 valid, 0 invalid, -1 error. */
int wubu_ckpt_shard_verify_proof(const char *leaf_hex, uint64_t index,
                                 uint64_t count,
                                 const char *const *siblings,
                                 const char *sides, uint64_t proof_len,
                                 const char *root_hex);

/* Split `path` into fixed-size shards. When out_dir is non-NULL the shard
 * files are written there (names: <basename>.<index>, zero-padded to 4).
 * The plan carries the ordered leaves, file sha256 and Merkle root. */
int wubu_ckpt_shard_split_file(const char *path, uint64_t shard_bytes,
                               const char *out_dir, WuBuCkptShardPlan *out_plan);

/* Plan-only hash of `path` (no shard files written). */
int wubu_ckpt_shard_plan_file(const char *path, uint64_t shard_bytes,
                              WuBuCkptShardPlan *out_plan);

void wubu_ckpt_shard_plan_free(WuBuCkptShardPlan *plan);

/* Write a wubu.ckpt.shard.manifest JSON document (ordered shard list, root,
 * per-leaf proofs). */
int wubu_ckpt_shard_write_manifest(const char *path,
                                   const WuBuCkptShardPlan *plan);

/* Read a shard manifest (standalone or the hive peer manifest with shards).
 * Returns 0 on success. */
int wubu_ckpt_shard_read_manifest(const char *path, WuBuCkptShardPlan *out_plan);

/* Verify every shard file in shard_dir against plan (bytes + leaf sha256),
 * recompute the merkle root, and verify the whole-file sha256. When out_path
 * is non-NULL the verified shards are concatenated there and the result must
 * match plan->file_sha256. Returns 0 only when every check passes. */
int wubu_ckpt_shard_verify_dir(const char *shard_dir,
                               const WuBuCkptShardPlan *plan,
                               const char *out_path);

bool wubu_ckpt_shard_hex_valid(const char *hex);

#endif /* WUBU_CKPT_SHARD_H */