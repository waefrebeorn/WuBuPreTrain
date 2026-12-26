/*
 * wubu_wizard_shard.h -- Pure C11 CPU Shard Ripper + Safetensors Header/Slice
 * Reader + Plato's Key Mother-Seed Projector for WuBu.
 *
 * Reads individual tensors/slices from a local .safetensors shard (or a
 * range-fetched slice file) with bounded memory, decodes BF16/F16/F32 to F32
 * and projects teacher tensors into WuBu's interior Poincare ball via a
 * deterministic randomized-SVD spectral projection followed by the geodesic
 * exponential map exp_0.
 *
 * Every curvature / clamp / rank / seed is supplied by the caller through
 * configuration; nothing is hardcoded.
 */
#ifndef WUBU_WIZARD_SHARD_H
#define WUBU_WIZARD_SHARD_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#include "wubu_model.h"

#define WUBU_SHARD_MAX_RANK 8u
#define WUBU_SHARD_SLICE_BUF_BYTES (16ULL * 1024ULL * 1024ULL)

typedef enum {
    WUBU_SHARD_DTYPE_UNKNOWN = 0,
    WUBU_SHARD_DTYPE_BF16    = 1,
    WUBU_SHARD_DTYPE_F16     = 2,
    WUBU_SHARD_DTYPE_F32     = 3
} WuBuShardDtype;

typedef struct {
    char           name[128];
    WuBuShardDtype dtype;
    uint32_t       rank;
    uint64_t       shape[WUBU_SHARD_MAX_RANK];
    uint64_t       numel;
    uint64_t       data_offsets[2];
    uint64_t       data_begin; /* absolute byte offset in file */
    uint64_t       data_len;   /* byte span of the tensor payload */
} WuBuShardTensorInfo;

typedef struct {
    WuBuShardTensorInfo *tensors;
    size_t               count;
    uint64_t             header_len;
    uint64_t             data_base; /* 8 + header_len */
    uint64_t             file_size;
} WuBuShard;

uint32_t    wubu_shard_dtype_size(WuBuShardDtype dt);
const char *wubu_shard_dtype_name(WuBuShardDtype dt);

/* Exact BF16/F16 <-> F32 conversions (round-to-nearest-even encode). */
float    wubu_bf16_to_f32(uint16_t bits);
uint16_t wubu_f32_to_bf16(float f);
float    wubu_f16_to_f32(uint16_t bits);
uint16_t wubu_f32_to_f16(float f);

/* Parse a safetensors header (8-byte LE header_len + JSON tensor table). */
int  wubu_shard_parse_header_buf(const uint8_t *buf, size_t len, WuBuShard *out);
int  wubu_shard_load_header(const char *path, WuBuShard *out);
void wubu_shard_free(WuBuShard *s);
const WuBuShardTensorInfo *wubu_shard_find(const WuBuShard *s, const char *name);

/* Read an arbitrary N-D block of a tensor into a float32 row-major buffer.
 * The reader streams in <= 16 MiB chunks (bounded memory). Returns 0 and sets
 * *out_count on success. */
int wubu_shard_read_tensor_slice(const char *path, const WuBuShard *shard,
                                 const WuBuShardTensorInfo *tensor,
                                 const uint64_t *start, const uint64_t *count,
                                 float *out, size_t out_cap, size_t *out_count);

/* Convenience: read every element of a tensor. */
int wubu_shard_read_tensor_full(const char *path, const WuBuShard *shard,
                                const WuBuShardTensorInfo *tensor,
                                float *out, size_t out_cap, size_t *out_count);

/* Write a single-tensor safetensors file (used by tests and offline self-test). */
int wubu_shard_write(const char *path, const char *name, WuBuShardDtype dtype,
                     const uint64_t *shape, uint32_t rank,
                     const float *data, size_t numel);

/* ------------------------------------------------------------------------- *
 * Plato's Key Mother-Seed Projector
 * ------------------------------------------------------------------------- */

typedef struct {
    const char *repo;             /* provenance repo id */
    const char *license;          /* provenance license id */
    double      curvature;        /* <= 0 => derive from target model */
    double      max_norm_ratio;   /* interior bound on sqrt(c)*||x|| in (0,1) */
    uint32_t    seed;             /* deterministic randomized-SVD seed */
    uint32_t    power_iters;      /* randomized-SVD power iterations */
    uint32_t    target_row_offset;/* first target embedding row to overwrite */
    uint32_t    max_rows;         /* 0 => all rows */
} WuBuMotherSeedCfg;

typedef struct {
    uint64_t rows_in;
    uint32_t dim_in;
    uint32_t dim_out;
    uint64_t rows_written;
    double   spectral_energy; /* captured Frobenius energy fraction in [0,1] */
    double   cosine_corr;     /* Pearson correlation of pairwise cosine matrices */
    double   max_bn2;         /* max c * ||x||^2 over the absorbed ball vectors */
    double   mean_norm;       /* mean sqrt(c) * ||x|| */
    double   curvature;       /* curvature used for the geodesic exp map */
} WuBuMotherSeedReport;

void wubu_mother_seed_default_cfg(WuBuMotherSeedCfg *cfg);

/* Project a 2D row slice (or full vector for rank-1 tensors) of a teacher
 * tensor into the target model's token-embedding Poincare ball. */
int wubu_plato_absorb_mother_seed_slice(WuBuModel *model,
                                        const char *source_path,
                                        const WuBuShard *shard,
                                        const WuBuShardTensorInfo *tensor,
                                        uint64_t row_start, uint64_t row_count,
                                        const WuBuMotherSeedCfg *cfg,
                                        WuBuMotherSeedReport *report);

#endif /* WUBU_WIZARD_SHARD_H */