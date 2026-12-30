/*
 * test_wizard_shard.c -- fail-closed safetensors teacher-shard validation.
 *
 * Covers the structural manifest invariants (clean round-trip, duplicate
 * names, overlapping spans, truncated/out-of-bounds spans, header-size cap,
 * malformed shape/offset arithmetic) and the streaming finite-value scan
 * (NaN, +Inf, -Inf, clean control).
 *
 * `--validate <path>` drives the same checks from a shard file and emits a
 * WUBU_WIZARD_SHARD_VALIDATE_JSON line for scripts/wubu_wizard_shard_gate.py.
 */
#include "wubu_wizard_shard.h"

#include <inttypes.h>
#include <math.h>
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

static void make_path(char *dst, size_t cap, const char *dir, const char *name)
{
    snprintf(dst, cap, "%s/%s_%ld.safetensors", dir, name, (long)getpid());
}

static int write_raw_shard(const char *path, const char *header,
                           const void *payload, size_t payload_len)
{
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    uint64_t hlen = (uint64_t)strlen(header);
    uint8_t lenb[8];
    for (int i = 0; i < 8; i++) lenb[i] = (uint8_t)((hlen >> (8 * i)) & 0xFFu);
    bool ok = fwrite(lenb, 1u, 8u, fp) == 8u &&
              fwrite(header, 1u, (size_t)hlen, fp) == (size_t)hlen;
    if (ok && payload_len > 0u) {
        ok = fwrite(payload, 1u, payload_len, fp) == payload_len;
    }
    fclose(fp);
    return ok ? 0 : -1;
}

static int parse_header_json(const char *header, WuBuShard *out)
{
    size_t hlen = strlen(header);
    size_t total = 8u + hlen;
    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) return -2;
    for (int i = 0; i < 8; i++) buf[i] = (uint8_t)(((uint64_t)hlen >> (8 * i)) & 0xFFu);
    memcpy(buf + 8u, header, hlen);
    int rc = wubu_shard_parse_header_buf(buf, total, out);
    free(buf);
    return rc;
}

static void default_cfg_and_report(WuBuShardValidationCfg *cfg,
                                   WuBuShardValidationReport *rep)
{
    wubu_shard_validation_default_cfg(cfg);
    wubu_shard_validation_report_init(rep);
}

static void test_clean_roundtrip(const char *dir)
{
    printf("[1] clean shard write/load/round-trip + manifest/value scan\n");
    const uint64_t shape[2] = {3u, 4u};
    const size_t n = 12u;
    float src[12];
    for (size_t i = 0u; i < n; i++) {
        src[i] = (float)((int)i * 3 - 5);
    }
    const WuBuShardDtype dtypes[3] = {
        WUBU_SHARD_DTYPE_F32,
        WUBU_SHARD_DTYPE_BF16,
        WUBU_SHARD_DTYPE_F16
    };
    const char *names[3] = { "clean_f32", "clean_bf16", "clean_f16" };
    for (int di = 0; di < 3; di++) {
        char path[512];
        make_path(path, sizeof(path), dir, names[di]);
        remove(path);
        CHECK(wubu_shard_write(path, "model.embed_tokens.weight", dtypes[di],
                               shape, 2u, src, n) == 0,
              "write clean %s shard", names[di]);

        WuBuShard sh;
        memset(&sh, 0, sizeof(sh));
        int rc = wubu_shard_load_header(path, &sh);
        CHECK(rc == 0, "load clean %s header", names[di]);
        if (rc == 0) {
            uint64_t nbytes = (uint64_t)n * (uint64_t)wubu_shard_dtype_size(dtypes[di]);
            CHECK(sh.count == 1u, "clean %s has one tensor", names[di]);
            CHECK(sh.file_size == sh.data_base + nbytes,
                  "clean %s file_size=%" PRIu64 " data_base=%" PRIu64 " nbytes=%" PRIu64,
                  names[di], sh.file_size, sh.data_base, nbytes);
            const WuBuShardTensorInfo *ti =
                wubu_shard_find(&sh, "model.embed_tokens.weight");
            CHECK(ti != NULL, "clean %s tensor found", names[di]);
            if (ti) {
                WuBuShardValidationCfg cfg;
                WuBuShardValidationReport rep;
                default_cfg_and_report(&cfg, &rep);
                CHECK(wubu_shard_validate_manifest(&sh, sh.file_size, &cfg, &rep) == 0,
                      "clean %s manifest valid", names[di]);
                CHECK(rep.ok && rep.tensors_checked == 1u &&
                      rep.duplicate_names == 0u && rep.overlapping_spans == 0u &&
                      rep.out_of_bounds_spans == 0u,
                      "clean %s manifest counters", names[di]);

                float out[12];
                memset(out, 0, sizeof(out));
                size_t got = 0u;
                rc = wubu_shard_read_tensor_full(path, &sh, ti, out, n, &got);
                CHECK(rc == 0 && got == n, "clean %s full read", names[di]);
                if (rc == 0 && got == n) {
                    for (size_t i = 0u; i < n; i++) {
                        float expected = src[i];
                        if (dtypes[di] == WUBU_SHARD_DTYPE_BF16) {
                            expected = wubu_bf16_to_f32(wubu_f32_to_bf16(src[i]));
                        } else if (dtypes[di] == WUBU_SHARD_DTYPE_F16) {
                            expected = wubu_f16_to_f32(wubu_f32_to_f16(src[i]));
                        }
                        CHECK(out[i] == expected,
                              "clean %s round-trip[%zu]=%.9g expected=%.9g",
                              names[di], i, out[i], expected);
                    }
                }

                WuBuShardValidationReport vrep;
                wubu_shard_validation_report_init(&vrep);
                rc = wubu_shard_validate_values(path, &sh, ti, &cfg, &vrep);
                CHECK(rc == 0, "clean %s finite scan passes", names[di]);
                CHECK(vrep.ok && vrep.values_scanned == n &&
                      vrep.nan_values == 0u && vrep.inf_values == 0u,
                      "clean %s finite counters", names[di]);

                wubu_shard_validation_report_init(&vrep);
                rc = wubu_shard_validate_values(path, &sh, NULL, &cfg, &vrep);
                CHECK(rc == 0 && vrep.values_scanned == n,
                      "clean %s all-tensor scan passes", names[di]);
            }
            wubu_shard_free(&sh);
        }
        remove(path);
    }
}

static void test_duplicate_names(const char *dir)
{
    printf("[2] duplicate tensor names rejected\n");
    const char *hdr_nonoverlap =
        "{\"a\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]},"
        "\"a\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[16,32]}}";
    WuBuShard sh;
    memset(&sh, 0, sizeof(sh));
    CHECK(parse_header_json(hdr_nonoverlap, &sh) == -1,
          "parse_header_buf rejects duplicate names");
    wubu_shard_free(&sh);

    char path[512];
    make_path(path, sizeof(path), dir, "dup_name");
    remove(path);
    unsigned char payload[32];
    memset(payload, 0, sizeof(payload));
    CHECK(write_raw_shard(path, hdr_nonoverlap, payload, sizeof(payload)) == 0,
          "write duplicate-name shard");
    WuBuShardValidationCfg cfg;
    WuBuShardValidationReport rep;
    default_cfg_and_report(&cfg, &rep);
    int rc = wubu_shard_load_header_cfg(path, &cfg, &sh, &rep);
    CHECK(rc == -1, "load_header_cfg rejects duplicate names");
    CHECK(!rep.ok && rep.duplicate_names == 1u,
          "duplicate counter=%" PRIu64, rep.duplicate_names);
    CHECK(rep.overlapping_spans == 0u && rep.out_of_bounds_spans == 0u,
          "duplicate case isolates counters: overlap=%" PRIu64 " oob=%" PRIu64,
          rep.overlapping_spans, rep.out_of_bounds_spans);
    wubu_shard_free(&sh);

    cfg.reject_duplicate_names = false;
    wubu_shard_validation_report_init(&rep);
    rc = wubu_shard_load_header_cfg(path, &cfg, &sh, &rep);
    CHECK(rc == 0 && rep.ok && rep.duplicate_names == 1u,
          "duplicate-name switch can opt out while still counting");
    wubu_shard_free(&sh);
    remove(path);

    const char *hdr_both =
        "{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]},"
        "\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}";
    memset(&sh, 0, sizeof(sh));
    CHECK(parse_header_json(hdr_both, &sh) == -1,
          "parse_header_buf rejects duplicate+overlapping header");
    wubu_shard_free(&sh);
}

static void test_overlapping_spans(const char *dir)
{
    printf("[3] overlapping tensor spans rejected\n");
    const char *hdr =
        "{\"a\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]},"
        "\"b\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}}";
    WuBuShard sh;
    memset(&sh, 0, sizeof(sh));
    CHECK(parse_header_json(hdr, &sh) == -1,
          "parse_header_buf rejects overlapping spans");
    wubu_shard_free(&sh);

    char path[512];
    make_path(path, sizeof(path), dir, "overlap");
    remove(path);
    unsigned char payload[16];
    memset(payload, 0, sizeof(payload));
    CHECK(write_raw_shard(path, hdr, payload, sizeof(payload)) == 0,
          "write overlap shard");
    WuBuShardValidationCfg cfg;
    WuBuShardValidationReport rep;
    default_cfg_and_report(&cfg, &rep);
    int rc = wubu_shard_load_header_cfg(path, &cfg, &sh, &rep);
    CHECK(rc == -1, "load_header_cfg rejects overlapping spans");
    CHECK(!rep.ok && rep.overlapping_spans == 1u,
          "overlap counter=%" PRIu64, rep.overlapping_spans);
    CHECK(rep.duplicate_names == 0u && rep.out_of_bounds_spans == 0u,
          "overlap case isolates counters");
    wubu_shard_free(&sh);
    remove(path);
}

static void test_truncated_payload(const char *dir)
{
    printf("[4] truncated payload / span past EOF rejected\n");
    const char *hdr =
        "{\"a\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}}";
    char path[512];
    make_path(path, sizeof(path), dir, "truncated");
    remove(path);
    CHECK(write_raw_shard(path, hdr, NULL, 0u) == 0, "write header-only truncated shard");

    WuBuShard sh;
    memset(&sh, 0, sizeof(sh));
    WuBuShardValidationCfg cfg;
    WuBuShardValidationReport rep;
    default_cfg_and_report(&cfg, &rep);
    int rc = wubu_shard_load_header_cfg(path, &cfg, &sh, &rep);
    CHECK(rc == -1, "header-only shard rejected (span past EOF)");
    CHECK(!rep.ok && rep.out_of_bounds_spans == 1u,
          "truncated oob counter=%" PRIu64, rep.out_of_bounds_spans);
    wubu_shard_free(&sh);

    unsigned char half[8];
    memset(half, 0, sizeof(half));
    CHECK(write_raw_shard(path, hdr, half, sizeof(half)) == 0, "write half-payload shard");
    wubu_shard_validation_report_init(&rep);
    rc = wubu_shard_load_header_cfg(path, &cfg, &sh, &rep);
    CHECK(rc == -1 && rep.out_of_bounds_spans == 1u,
          "partially truncated payload rejected");
    wubu_shard_free(&sh);

    float vals[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const uint64_t shape[1] = {4u};
    CHECK(wubu_shard_write(path, "a", WUBU_SHARD_DTYPE_F32, shape, 1u, vals, 4u) == 0,
          "write full valid payload shard");
    rc = wubu_shard_load_header(path, &sh);
    CHECK(rc == 0, "full payload shard loads");
    if (rc == 0) {
        const WuBuShardTensorInfo *ti = wubu_shard_find(&sh, "a");
        CHECK(ti != NULL, "find valid tensor");
        if (ti) {
            WuBuShard truncated = sh;
            truncated.file_size = sh.data_base + 4u;
            float out[4];
            size_t got = 0u;
            uint64_t start[1] = {0u};
            uint64_t count[1] = {4u};
            rc = wubu_shard_read_tensor_slice(path, &truncated, ti, start, count,
                                              out, 4u, &got);
            CHECK(rc == -1, "read_tensor_slice rejects file_size out-of-bounds");
            rc = wubu_shard_read_tensor_slice(path, NULL, ti, start, count,
                                              out, 4u, &got);
            CHECK(rc == 0 && got == 4u,
                  "read_tensor_slice keeps raw semantics when shard is NULL");
        }
        wubu_shard_free(&sh);
    }
    remove(path);
}

static void test_header_limit(const char *dir)
{
    printf("[5] header larger than max_header_bytes rejected\n");
    const uint64_t shape[1] = {4u};
    float vals[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    char path[512];
    make_path(path, sizeof(path), dir, "header_limit");
    remove(path);
    CHECK(wubu_shard_write(path, "a", WUBU_SHARD_DTYPE_F32, shape, 1u, vals, 4u) == 0,
          "write header-limit shard");

    WuBuShard sh;
    memset(&sh, 0, sizeof(sh));
    int rc = wubu_shard_load_header(path, &sh);
    CHECK(rc == 0, "load header-limit shard for measurement");
    if (rc == 0) {
        uint64_t hlen = sh.header_len;
        wubu_shard_free(&sh);

        WuBuShardValidationCfg cfg;
        WuBuShardValidationReport rep;
        default_cfg_and_report(&cfg, &rep);
        cfg.max_header_bytes = hlen - 1u;
        memset(&sh, 0, sizeof(sh));
        rc = wubu_shard_load_header_cfg(path, &cfg, &sh, &rep);
        CHECK(rc == -1, "header over cap rejected");
        CHECK(!rep.ok && rep.header_bytes == hlen,
              "reported header_bytes=%" PRIu64 " expected=%" PRIu64,
              rep.header_bytes, hlen);
        wubu_shard_free(&sh);

        cfg.max_header_bytes = hlen;
        wubu_shard_validation_report_init(&rep);
        memset(&sh, 0, sizeof(sh));
        rc = wubu_shard_load_header_cfg(path, &cfg, &sh, &rep);
        CHECK(rc == 0 && rep.ok && rep.header_bytes == hlen,
              "header at cap accepted");
        wubu_shard_free(&sh);
    }
    remove(path);
}

static void test_finite_values(const char *dir)
{
    printf("[6] NaN / +Inf / -Inf counted and rejected under require_finite\n");
    const uint64_t shape[2] = {2u, 2u};
    const float clean[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float nanvals[4] = {1.0f, NAN, 3.0f, 4.0f};
    const float posinf[4] = {1.0f, INFINITY, 3.0f, 4.0f};
    const float neginf[4] = {1.0f, -INFINITY, 3.0f, 4.0f};
    const float *cases[3] = { nanvals, posinf, neginf };
    const char *names[3] = { "finite_nan", "finite_posinf", "finite_neginf" };
    const uint64_t exp_nan[3] = { 1u, 0u, 0u };
    const uint64_t exp_inf[3] = { 0u, 1u, 1u };

    char path[512];
    make_path(path, sizeof(path), dir, "finite_clean");
    remove(path);
    CHECK(wubu_shard_write(path, "a", WUBU_SHARD_DTYPE_F32, shape, 2u, clean, 4u) == 0,
          "write clean finite shard");
    WuBuShard sh;
    memset(&sh, 0, sizeof(sh));
    int rc = wubu_shard_load_header(path, &sh);
    CHECK(rc == 0, "clean finite shard loads");
    if (rc == 0) {
        const WuBuShardTensorInfo *ti = wubu_shard_find(&sh, "a");
        CHECK(ti != NULL, "clean finite tensor found");
        if (ti) {
            WuBuShardValidationCfg cfg;
            WuBuShardValidationReport rep;
            default_cfg_and_report(&cfg, &rep);
            rc = wubu_shard_validate_values(path, &sh, ti, &cfg, &rep);
            CHECK(rc == 0, "clean control passes finite scan");
            CHECK(rep.ok && rep.values_scanned == 4u &&
                  rep.nan_values == 0u && rep.inf_values == 0u,
                  "clean control counters");

            cfg.max_values_scan = 3u;
            wubu_shard_validation_report_init(&rep);
            rc = wubu_shard_validate_values(path, &sh, ti, &cfg, &rep);
            CHECK(rc == -1 && !rep.ok && rep.values_scanned == 0u,
                  "max_values_scan budget fails closed");
        }
        wubu_shard_free(&sh);
    }
    remove(path);

    for (int ci = 0; ci < 3; ci++) {
        make_path(path, sizeof(path), dir, names[ci]);
        remove(path);
        CHECK(wubu_shard_write(path, "a", WUBU_SHARD_DTYPE_F32, shape, 2u,
                               cases[ci], 4u) == 0,
              "write %s shard", names[ci]);
        memset(&sh, 0, sizeof(sh));
        rc = wubu_shard_load_header(path, &sh);
        CHECK(rc == 0, "%s shard is structurally valid", names[ci]);
        if (rc == 0) {
            const WuBuShardTensorInfo *ti = wubu_shard_find(&sh, "a");
            CHECK(ti != NULL, "%s tensor found", names[ci]);
            if (ti) {
                WuBuShardValidationCfg cfg;
                WuBuShardValidationReport rep;
                default_cfg_and_report(&cfg, &rep);
                rc = wubu_shard_validate_values(path, &sh, ti, &cfg, &rep);
                CHECK(rc == -1 && !rep.ok, "%s rejected under require_finite", names[ci]);
                CHECK(rep.values_scanned == 4u, "%s scanned all values", names[ci]);
                CHECK(rep.nan_values == exp_nan[ci] && rep.inf_values == exp_inf[ci],
                      "%s counters nan=%" PRIu64 " inf=%" PRIu64,
                      names[ci], rep.nan_values, rep.inf_values);

                cfg.require_finite = false;
                wubu_shard_validation_report_init(&rep);
                rc = wubu_shard_validate_values(path, &sh, ti, &cfg, &rep);
                CHECK(rc == 0 && rep.ok, "%s allowed when require_finite is off",
                      names[ci]);
                CHECK(rep.nan_values == exp_nan[ci] && rep.inf_values == exp_inf[ci],
                      "%s counters still recorded when not enforcing", names[ci]);
            }
            wubu_shard_free(&sh);
        }
        remove(path);
    }
}

static void test_malformed_arithmetic(const char *dir)
{
    printf("[7] malformed shape/offset arithmetic rejected without crashing\n");
    (void)dir;
    struct {
        const char *header;
        int expect;
        const char *label;
    } cases[] = {
        { "{\"a\":{\"dtype\":\"BF16\",\"shape\":[3],\"data_offsets\":[0,4]}}",
          -1, "dtype size mismatch" },
        { "{\"a\":{\"dtype\":\"F32\",\"shape\":[4611686018427387904],"
          "\"data_offsets\":[0,0]}}",
          -1, "numel*dtype_size overflow" },
        { "{\"a\":{\"dtype\":\"F32\",\"shape\":[18446744073709551615,2],"
          "\"data_offsets\":[0,8]}}",
          -1, "shape product overflow" },
        { "{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[8,0]}}",
          -1, "descending offsets" },
        { "{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}",
          0, "valid control" },
        { "{\"__metadata__\":{\"format\":\"pt\"},"
          "\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}",
          0, "metadata object accepted" },
        { "{\"__metadata__\":\"not-an-object\","
          "\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}",
          -1, "non-object metadata rejected" },
        { "{\"__metadata__\":{},\"__metadata__\":{},"
          "\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}",
          -1, "duplicate metadata rejected" },
        { "{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]},"
          "\"b\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[8,16]}}",
          0, "adjacent non-overlapping spans accepted" }
    };
    for (size_t i = 0u; i < sizeof(cases) / sizeof(cases[0]); i++) {
        WuBuShard sh;
        memset(&sh, 0, sizeof(sh));
        int rc = parse_header_json(cases[i].header, &sh);
        CHECK(rc == cases[i].expect, "%s: rc=%d expected=%d",
              cases[i].label, rc, cases[i].expect);
        wubu_shard_free(&sh);
    }
}

static int validate_cli(int argc, char **argv)
{
    const char *path = NULL;
    WuBuShardValidationCfg cfg;
    wubu_shard_validation_default_cfg(&cfg);
    bool require_finite = false;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--require-finite") == 0) {
            require_finite = true;
        } else if (strcmp(argv[i], "--max-header-bytes") == 0 && i + 1 < argc) {
            cfg.max_header_bytes = strtoull(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--max-values-scan") == 0 && i + 1 < argc) {
            cfg.max_values_scan = strtoull(argv[++i], NULL, 10);
        } else if (argv[i][0] == '-') {
            fprintf(stderr, "wubu_wizard_shard_test: unknown option %s\n", argv[i]);
            return 2;
        } else if (!path) {
            path = argv[i];
        } else {
            fprintf(stderr, "wubu_wizard_shard_test: extra argument %s\n", argv[i]);
            return 2;
        }
    }
    if (!path) {
        fprintf(stderr, "usage: test_wizard_shard --validate PATH "
                        "[--require-finite] [--max-header-bytes N] "
                        "[--max-values-scan N]\n");
        return 2;
    }

    WuBuShard sh;
    memset(&sh, 0, sizeof(sh));
    WuBuShardValidationReport rep;
    wubu_shard_validation_report_init(&rep);
    int rc = wubu_shard_load_header_cfg(path, &cfg, &sh, &rep);
    if (rc == 0 && require_finite) {
        int vrc = wubu_shard_validate_values(path, &sh, NULL, &cfg, &rep);
        if (vrc != 0) rc = vrc;
    }
    bool accepted = (rc == 0 && rep.ok);
    printf("WUBU_WIZARD_SHARD_VALIDATE_JSON {"
           "\"schema\":\"wubu.wizard_shard.validate\","
           "\"accepted\":%s,"
           "\"tensors_checked\":%" PRIu64 ","
           "\"duplicate_names\":%" PRIu64 ","
           "\"overlapping_spans\":%" PRIu64 ","
           "\"out_of_bounds_spans\":%" PRIu64 ","
           "\"values_scanned\":%" PRIu64 ","
           "\"nan_values\":%" PRIu64 ","
           "\"inf_values\":%" PRIu64 ","
           "\"header_bytes\":%" PRIu64 ","
           "\"ok\":%s}\n",
           accepted ? "true" : "false",
           rep.tensors_checked,
           rep.duplicate_names,
           rep.overlapping_spans,
           rep.out_of_bounds_spans,
           rep.values_scanned,
           rep.nan_values,
           rep.inf_values,
           rep.header_bytes,
           rep.ok ? "true" : "false");
    wubu_shard_free(&sh);
    return accepted ? 0 : 1;
}

int main(int argc, char **argv)
{
    if (argc >= 2 && strcmp(argv[1], "--validate") == 0) {
        return validate_cli(argc, argv);
    }

    char tmpdir[] = "/tmp/wubu_wizard_shard_XXXXXX";
    if (!mkdtemp(tmpdir)) {
        fprintf(stderr, "wubu_wizard_shard_test: mkdtemp failed\n");
        return 1;
    }

    uint64_t before;
    bool clean_ok, duplicate_ok, overlap_ok, truncated_ok;
    bool header_ok, finite_ok, arithmetic_ok;

    before = g_failures;
    test_clean_roundtrip(tmpdir);
    clean_ok = (g_failures == before);

    before = g_failures;
    test_duplicate_names(tmpdir);
    duplicate_ok = (g_failures == before);

    before = g_failures;
    test_overlapping_spans(tmpdir);
    overlap_ok = (g_failures == before);

    before = g_failures;
    test_truncated_payload(tmpdir);
    truncated_ok = (g_failures == before);

    before = g_failures;
    test_header_limit(tmpdir);
    header_ok = (g_failures == before);

    before = g_failures;
    test_finite_values(tmpdir);
    finite_ok = (g_failures == before);

    before = g_failures;
    test_malformed_arithmetic(tmpdir);
    arithmetic_ok = (g_failures == before);

    rmdir(tmpdir);

    uint64_t passed = g_checks - g_failures;
    printf("WUBU_WIZARD_SHARD_GATE_JSON {"
           "\"schema\":\"wubu.wizard_shard_gate\","
           "\"checks_total\":%" PRIu64 ","
           "\"checks_passed\":%" PRIu64 ","
           "\"checks_failed\":%" PRIu64 ","
           "\"clean_roundtrip_ok\":%s,"
           "\"duplicate_names_rejected\":%s,"
           "\"overlapping_spans_rejected\":%s,"
           "\"truncated_payload_rejected\":%s,"
           "\"oversized_header_rejected\":%s,"
           "\"nonfinite_values_rejected\":%s,"
           "\"malformed_arithmetic_rejected\":%s}\n",
           g_checks, passed, g_failures,
           clean_ok ? "true" : "false",
           duplicate_ok ? "true" : "false",
           overlap_ok ? "true" : "false",
           truncated_ok ? "true" : "false",
           header_ok ? "true" : "false",
           finite_ok ? "true" : "false",
           arithmetic_ok ? "true" : "false");
    printf("[wizard-shard] checks %" PRIu64 "/%" PRIu64 " failures=%" PRIu64 "\n",
           passed, g_checks, g_failures);
    return g_failures == 0u ? 0 : 1;
}