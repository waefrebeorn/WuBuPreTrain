/*
 * test_ingest.c -- Strict numeric regression suite for the unified ingest core:
 * SHA-256 provenance vectors, policy gate (license/PII/decontam/dedup/quality/
 * language), bounded blocking queue backpressure, resumable checkpoints, local
 * streaming adapters and WIBF frame round-trips.
 */
#define _POSIX_C_SOURCE 200809L

#include "wubu_ingest.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { \
        g_pass++; \
    } else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", \
                __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

static void test_sha256_vectors(void)
{
    printf("[1] SHA-256 provenance vectors\n");
    uint8_t digest[32];
    char hex[65];
    wubu_ingest_sha256((const uint8_t *)"", 0, digest);
    wubu_ingest_sha256_hex((const uint8_t *)"", 0, hex);
    CHECK(strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0,
          "sha256 empty = %s", hex);
    wubu_ingest_sha256_hex((const uint8_t *)"abc", 3, hex);
    CHECK(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0,
          "sha256 abc = %s", hex);
    uint8_t probe[32];
    memcpy(probe, digest, 32);
    CHECK(probe[0] == 0xe3 && probe[31] == 0x55, "sha256 raw bytes match");
}

static void test_modalities(void)
{
    printf("[2] modality names\n");
    WuBuIngestModality m = WUBU_INGEST_MOD_COUNT;
    CHECK(wubu_ingest_modality_from_name("audio", &m) && m == WUBU_INGEST_MOD_AUDIO,
          "audio name");
    CHECK(wubu_ingest_modality_from_name("video", &m) && m == WUBU_INGEST_MOD_VIDEO,
          "video name");
    CHECK(!wubu_ingest_modality_from_name("nope", &m), "unknown name rejected");
    CHECK(strcmp(wubu_ingest_modality_name(WUBU_INGEST_MOD_IMAGE), "image") == 0,
          "image name");
}

static WuBuIngestRecord make_record(WuBuIngestModality mod, const char *payload,
                                    const char *license)
{
    WuBuIngestRecord rec;
    memset(&rec, 0, sizeof(rec));
    rec.modality = mod;
    rec.payload_len = strlen(payload);
    rec.payload = (uint8_t *)malloc(rec.payload_len + 1u);
    memcpy(rec.payload, payload, rec.payload_len + 1u);
    snprintf(rec.license, sizeof(rec.license), "%s", license ? license : "");
    snprintf(rec.source_id, sizeof(rec.source_id), "test-src");
    wubu_ingest_sha256(rec.payload, rec.payload_len, rec.provenance);
    rec.has_provenance = true;
    return rec;
}

static void test_policy_gate(void)
{
    printf("[3] policy: provenance, license, PII, decontam, dedup, quality, lang\n");
    WuBuIngestConfig cfg;
    wubu_ingest_config_init(&cfg);
    cfg.min_quality = 0.0;
    cfg.enable_dedup = false;
    WuBuIngestPolicy *policy = wubu_ingest_policy_new(&cfg);
    CHECK(policy != NULL, "policy alloc");
    WuBuIngestStats stats;
    memset(&stats, 0, sizeof(stats));

    WuBuIngestRecord missing = make_record(WUBU_INGEST_MOD_TEXT,
        "a normal sentence with enough words to look alive", "mit");
    missing.has_provenance = false;
    CHECK(wubu_ingest_policy_apply(policy, &missing, &stats) == 0,
          "missing provenance rejected");
    CHECK(stats.rejected_missing_provenance == 1, "missing provenance counted");
    wubu_ingest_record_free(&missing);

    WuBuIngestRecord bad = make_record(WUBU_INGEST_MOD_TEXT,
        "another ordinary sentence of moderate length", "mit");
    bad.provenance[0] ^= 0xFFu;
    CHECK(wubu_ingest_policy_apply(policy, &bad, &stats) == 0,
          "bad provenance rejected");
    CHECK(stats.rejected_bad_provenance == 1, "bad provenance counted");
    wubu_ingest_record_free(&bad);

    WuBuIngestRecord gated = make_record(WUBU_INGEST_MOD_TEXT,
        "a sentence whose license is not permissive", "unknown");
    CHECK(wubu_ingest_policy_apply(policy, &gated, &stats) == 0,
          "gated license rejected");
    CHECK(stats.rejected_license == 1, "license reject counted");
    wubu_ingest_record_free(&gated);
    WuBuIngestRecord gpl = make_record(WUBU_INGEST_MOD_TEXT,
        "a sentence under the GPL license", "gpl-3.0");
    CHECK(wubu_ingest_policy_apply(policy, &gpl, &stats) == 0,
          "GPL rejected");
    wubu_ingest_record_free(&gpl);

    WuBuIngestRecord ok = make_record(WUBU_INGEST_MOD_TEXT,
        "This is a clean permissive sentence with normal prose words and "
        "some variety so the quality score stays comfortably positive.",
        "apache-2.0");
    CHECK(wubu_ingest_policy_apply(policy, &ok, &stats) == 1,
          "permissive text accepted");
    CHECK(ok.lang[0] != '\0', "language filled");
    CHECK(ok.quality > 0.0, "quality filled");
    wubu_ingest_record_free(&ok);

    WuBuIngestRecord pii = make_record(WUBU_INGEST_MOD_TEXT,
        "Contact alice@example.com or call +1 555 123 4567 for details about "
        "the dataset release and its provenance.", "mit");
    CHECK(wubu_ingest_policy_apply(policy, &pii, &stats) == 1,
          "PII record accepted after redaction");
    CHECK(stats.pii_redactions == 2, "two PII redactions recorded (%llu)",
          (unsigned long long)stats.pii_redactions);
    CHECK(strstr((const char *)pii.payload, "[EMAIL]") != NULL, "email redacted");
    CHECK(strstr((const char *)pii.payload, "alice@example.com") == NULL,
          "email text removed");
    CHECK(strstr((const char *)pii.payload, "[PHONE]") != NULL, "phone redacted");
    wubu_ingest_record_free(&pii);

    for (int i = 0; i < 10; i++) {
        char text[256];
        snprintf(text, sizeof(text),
                 "continuation %d of a long novel about the sea and the moon "
                 "and the ships that cross it at night.", i);
        int rc = wubu_ingest_policy_add_decontam_text(
            policy, (const uint8_t *)text, strlen(text));
        CHECK(rc > 0, "decontam ngrams added");
        if (i == 0) {
            WuBuIngestRecord val = make_record(WUBU_INGEST_MOD_TEXT, text, "mit");
            CHECK(wubu_ingest_policy_apply(policy, &val, &stats) == 0,
                  "13-gram decontaminated record rejected");
            CHECK(stats.rejected_decontam == 1, "decontam reject counted");
            wubu_ingest_record_free(&val);
        }
    }
    wubu_ingest_policy_free(policy);

    /* Dedup gate */
    cfg.enable_dedup = true;
    cfg.dedup_jaccard = 0.85;
    cfg.dedup_capacity = 16;
    WuBuIngestPolicy *dedup_policy = wubu_ingest_policy_new(&cfg);
    CHECK(dedup_policy != NULL, "dedup policy alloc");
    WuBuIngestStats d2;
    memset(&d2, 0, sizeof(d2));
    WuBuIngestRecord a = make_record(WUBU_INGEST_MOD_TEXT,
        "The quick brown fox jumps over the lazy dog near the river bank "
        "under a quiet morning sky.", "mit");
    WuBuIngestRecord b = make_record(WUBU_INGEST_MOD_TEXT,
        "The quick brown fox jumps over the lazy dog near the river bank "
        "under a quiet morning sky.", "mit");
    CHECK(wubu_ingest_policy_apply(dedup_policy, &a, &d2) == 1, "first copy accepted");
    CHECK(wubu_ingest_policy_apply(dedup_policy, &b, &d2) == 0, "duplicate rejected");
    CHECK(d2.rejected_dup == 1, "dup counted");
    wubu_ingest_record_free(&a);
    wubu_ingest_record_free(&b);

    /* Language allow list */
    WuBuIngestConfig lcfg;
    wubu_ingest_config_init(&lcfg);
    lcfg.min_quality = 0.0;
    lcfg.enable_dedup = false;
    lcfg.enable_decontam = false;
    snprintf(lcfg.allow_langs, sizeof(lcfg.allow_langs), "ru");
    WuBuIngestPolicy *lang_policy = wubu_ingest_policy_new(&lcfg);
    WuBuIngestStats lstats;
    memset(&lstats, 0, sizeof(lstats));
    WuBuIngestRecord en = make_record(WUBU_INGEST_MOD_TEXT,
        "An English sentence that should be rejected by the ru filter.", "mit");
    CHECK(wubu_ingest_policy_apply(lang_policy, &en, &lstats) == 0,
          "English rejected when ru only");
    CHECK(lstats.rejected_lang == 1, "language reject counted");
    wubu_ingest_record_free(&en);
    WuBuIngestRecord ru = make_record(WUBU_INGEST_MOD_TEXT,
        "Привет мир это русское предложение для проверки фильтра языка.", "mit");
    CHECK(wubu_ingest_policy_apply(lang_policy, &ru, &lstats) == 1,
          "Russian accepted when ru only");
    wubu_ingest_record_free(&ru);
    wubu_ingest_policy_free(lang_policy);
    wubu_ingest_policy_free(dedup_policy);
}

static void *producer_thread(void *arg)
{
    WuBuIngestQueue *q = (WuBuIngestQueue *)arg;
    for (int i = 0; i < 8; i++) {
        char text[64];
        snprintf(text, sizeof(text), "queue record number %d", i);
        WuBuIngestRecord rec = make_record(WUBU_INGEST_MOD_TEXT, text, "mit");
        if (wubu_ingest_queue_push(q, &rec) != 0) break;
    }
    wubu_ingest_queue_close(q);
    return NULL;
}

static void test_queue_backpressure(void)
{
    printf("[4] bounded queue with blocking backpressure\n");
    WuBuIngestQueue *q = wubu_ingest_queue_new(2, 1024);
    CHECK(q != NULL, "queue alloc");
    WuBuIngestRecord first = make_record(WUBU_INGEST_MOD_TEXT,
        "first queued record payload", "mit");
    size_t first_len = first.payload_len;
    CHECK(wubu_ingest_queue_push(q, &first) == 0, "first push");
    CHECK(wubu_ingest_queue_len(q) == 1, "queue len 1");
    CHECK(wubu_ingest_queue_bytes(q) == first_len, "queue bytes counted");
    WuBuIngestRecord second = make_record(WUBU_INGEST_MOD_TEXT,
        "second queued record payload", "mit");
    CHECK(wubu_ingest_queue_push(q, &second) == 0, "second push");
    CHECK(wubu_ingest_queue_len(q) == 2, "queue len 2");

    pthread_t th;
    pthread_create(&th, NULL, producer_thread, q);
    WuBuIngestRecord got;
    memset(&got, 0, sizeof(got));
    CHECK(wubu_ingest_queue_pop(q, &got) == 1, "pop frees a slot");
    CHECK(got.payload && strstr((const char *)got.payload, "first queued") != NULL,
          "FIFO order preserved");
    wubu_ingest_record_free(&got);
    int drained = 0;
    while (wubu_ingest_queue_pop(q, &got) == 1) {
        drained++;
        wubu_ingest_record_free(&got);
    }
    pthread_join(th, NULL);
    CHECK(drained + 1 == 10, "producer persisted 10 records under backpressure (%d)",
          drained + 1);
    wubu_ingest_queue_free(q);
}

static void test_checkpoint_roundtrip(void)
{
    printf("[5] resumable checkpoint round-trip\n");
    char path[] = "/tmp/wubu_ingest_ckpt_XXXXXX";
    int fd = mkstemp(path);
    CHECK(fd >= 0, "mkstemp");
    if (fd >= 0) close(fd);
    WuBuIngestCheckpoint cp;
    memset(&cp, 0, sizeof(cp));
    snprintf(cp.source_id, sizeof(cp.source_id), "hf:dataset:split");
    cp.offset = 123456;
    cp.seq = 42;
    cp.bytes = 9999;
    cp.rejects = 3;
    CHECK(wubu_ingest_checkpoint_save(path, &cp) == 0, "checkpoint save");
    WuBuIngestCheckpoint loaded;
    memset(&loaded, 0, sizeof(loaded));
    CHECK(wubu_ingest_checkpoint_load(path, cp.source_id, &loaded) == 1,
          "checkpoint load finds source");
    CHECK(loaded.offset == cp.offset && loaded.seq == cp.seq &&
          loaded.bytes == cp.bytes && loaded.rejects == cp.rejects,
          "checkpoint fields round-trip");
    WuBuIngestCheckpoint missing;
    CHECK(wubu_ingest_checkpoint_load(path, "other/source", &missing) == 0,
          "missing source not found");
    remove(path);
}

static void write_tmp(const char *path, const char *text)
{
    FILE *fp = fopen(path, "wb");
    if (!fp) return;
    fwrite(text, 1, strlen(text), fp);
    fclose(fp);
}

static void test_adapters(void)
{
    printf("[6] local streaming adapters (text, csv, jsonl, html)\n");
    char path[] = "/tmp/wubu_ingest_adapter_XXXXXX";
    int fd = mkstemp(path);
    CHECK(fd >= 0, "mkstemp adapter");
    if (fd < 0) return;
    close(fd);

    WuBuIngestConfig cfg;
    wubu_ingest_config_init(&cfg);

    write_tmp(path, "alpha line\n\nbeta line\n");
    WuBuIngestSource *src = wubu_ingest_source_text_open(path, &cfg);
    CHECK(src != NULL && strcmp(wubu_ingest_source_adapter(src), "text") == 0,
          "text adapter opens");
    WuBuIngestRecord rec;
    int count = 0;
    while (wubu_ingest_source_next(src, &rec) == 1) {
        CHECK(rec.has_provenance, "text record has provenance");
        CHECK(rec.modality == WUBU_INGEST_MOD_TEXT, "text modality");
        CHECK(rec.offset > 0, "resumable offset recorded");
        count++;
        wubu_ingest_record_free(&rec);
    }
    CHECK(count == 2, "text adapter yields 2 non-empty lines (%d)", count);
    wubu_ingest_source_close(src);

    write_tmp(path, "{\"text\": \"json line one\", \"id\": 1}\n"
                    "{\"text\": \"json line two\", \"id\": 2}\n");
    src = wubu_ingest_source_jsonl_open(path, &cfg);
    count = 0;
    while (wubu_ingest_source_next(src, &rec) == 1) {
        CHECK(rec.modality == WUBU_INGEST_MOD_TEXT, "jsonl modality");
        CHECK(strstr((const char *)rec.payload, "json line") != NULL,
              "jsonl text field extracted");
        count++;
        wubu_ingest_record_free(&rec);
    }
    CHECK(count == 2, "jsonl adapter yields 2 records (%d)", count);
    wubu_ingest_source_close(src);

    write_tmp(path, "name,value\nalpha,1\nbeta,2\n");
    src = wubu_ingest_source_csv_open(path, ',', true, &cfg);
    count = 0;
    while (wubu_ingest_source_next(src, &rec) == 1) {
        CHECK(rec.metadata && strstr(rec.metadata, "name,value") != NULL,
              "csv header attached as metadata");
        count++;
        wubu_ingest_record_free(&rec);
    }
    CHECK(count == 2, "csv adapter yields 2 rows (%d)", count);
    wubu_ingest_source_close(src);

    write_tmp(path, "<html><body><p>Hello <b>world</b></p>"
                    "<script>var x = 1;</script></body></html>\n");
    src = wubu_ingest_source_html_open(path, &cfg);
    count = 0;
    while (wubu_ingest_source_next(src, &rec) == 1) {
        CHECK(strstr((const char *)rec.payload, "<") == NULL,
              "html tags stripped");
        CHECK(strstr((const char *)rec.payload, "Hello") != NULL,
              "html text retained");
        CHECK(strstr((const char *)rec.payload, "var x") == NULL,
              "script content removed");
        count++;
        wubu_ingest_record_free(&rec);
    }
    CHECK(count == 1, "html adapter yields 1 record (%d)", count);
    wubu_ingest_source_close(src);
    remove(path);
}

static void test_frames_and_stats(void)
{
    printf("[7] WIBF frame round-trip and stats JSON\n");
    WuBuIngestRecord rec = make_record(WUBU_INGEST_MOD_AUDIO,
        "RIFF....WAVEfakeaudio", "cc-by-4.0");
    rec.width = 32;
    rec.height = 48;
    rec.sample_rate = 16000;
    rec.n_frames = 7;
    rec.offset = 4096;
    rec.seq = 12;
    rec.metadata = strdup("{\"column\":\"audio\",\"codec\":\"wav\"}");
    rec.metadata_len = strlen(rec.metadata);

    FILE *fp = tmpfile();
    CHECK(fp != NULL, "tmpfile");
    CHECK(wubu_ingest_frame_write(fp, &rec) == 0, "frame write");
    rewind(fp);
    WuBuIngestRecord out;
    memset(&out, 0, sizeof(out));
    CHECK(wubu_ingest_frame_read(fp, &out) == 1, "frame read");
    CHECK(out.modality == WUBU_INGEST_MOD_AUDIO, "frame modality");
    CHECK(out.payload_len == rec.payload_len &&
          memcmp(out.payload, rec.payload, rec.payload_len) == 0,
          "frame payload round-trip");
    CHECK(out.metadata && strcmp(out.metadata, rec.metadata) == 0,
          "frame metadata round-trip");
    CHECK(out.width == 32 && out.height == 48 && out.sample_rate == 16000,
          "frame dimensions round-trip");
    CHECK(out.offset == 4096 && out.seq == 12, "frame offset/seq round-trip");
    CHECK(memcmp(out.provenance, rec.provenance, 32) == 0, "frame provenance");
    CHECK(strcmp(out.source_id, rec.source_id) == 0, "frame source");
    CHECK(strcmp(out.license, rec.license) == 0, "frame license");
    CHECK(wubu_ingest_frame_read(fp, &out) == 0, "frame stream EOF");
    fclose(fp);
    wubu_ingest_record_free(&out);
    wubu_ingest_record_free(&rec);

    WuBuIngestStats stats;
    memset(&stats, 0, sizeof(stats));
    stats.records_in = 10;
    stats.records_out = 8;
    stats.rejected_dup = 1;
    stats.rejected_license = 1;
    char json[1024];
    int n = wubu_ingest_stats_json(&stats, "dataset-a", json, sizeof(json));
    CHECK(n > 0, "stats json written");
    CHECK(strstr(json, "\"source\":\"dataset-a\"") != NULL, "stats source field");
    CHECK(strstr(json, "\"rejected_dup\":1") != NULL, "stats reject count");
    CHECK(strstr(json, "\"records_out\":8") != NULL, "stats out count");
}

static void test_record_copy(void)
{
    printf("[8] record copy/free ownership\n");
    WuBuIngestRecord src = make_record(WUBU_INGEST_MOD_IMAGE, "image-bytes", "mit");
    src.metadata = strdup("{\"column\":\"image\"}");
    src.metadata_len = strlen(src.metadata);
    WuBuIngestRecord dst;
    CHECK(wubu_ingest_record_copy(&dst, &src) == 0, "record copy");
    CHECK(dst.payload != src.payload && dst.payload_len == src.payload_len,
          "deep-copied payload");
    CHECK(strcmp(dst.metadata, src.metadata) == 0, "deep-copied metadata");
    wubu_ingest_record_free(&src);
    CHECK(dst.payload_len == 11 && memcmp(dst.payload, "image-bytes", 11) == 0,
          "copy survives source free");
    wubu_ingest_record_free(&dst);
}

static void put_u32_le(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void test_frame_header_bounds(void)
{
    printf("[9] WIBF frame string bounds reject crafted lengths\n");
    uint8_t buf[WUBU_INGEST_FRAME_HDR_BYTES + 512];
    FILE *fp = tmpfile();
    CHECK(fp != NULL, "tmpfile for crafted frame");
    if (!fp) return;
    for (int field = 0; field < 3; field++) {
        memset(buf, 'A', sizeof(buf));
        put_u32_le(buf + 0, WUBU_INGEST_FRAME_MAGIC);
        put_u32_le(buf + 4, WUBU_INGEST_FRAME_VER);
        put_u32_le(buf + 8, (uint32_t)WUBU_INGEST_MOD_TEXT);
        put_u32_le(buf + 12, 1u);
        put_u32_le(buf + 16, 0u);
        put_u32_le(buf + 20, 0u);
        put_u32_le(buf + 24, 0u);
        put_u32_le(buf + 28, 0u);
        buf[40] = 0;
        buf[41] = 0;
        buf[42] = 0;
        buf[40 + field] = 255;
        rewind(fp);
        if (fwrite(buf, 1, sizeof(buf), fp) != sizeof(buf)) {
            CHECK(0, "crafted frame fwrite");
            break;
        }
        rewind(fp);
        WuBuIngestRecord out;
        memset(&out, 0, sizeof(out));
        int rc = wubu_ingest_frame_read(fp, &out);
        CHECK(rc == -1, "oversize header field %d rejected (rc=%d)", field, rc);
        if (rc == 1) wubu_ingest_record_free(&out);
    }
    fclose(fp);

    WuBuIngestRecord rec = make_record(WUBU_INGEST_MOD_TEXT,
        "bounded-string-test", "mit");
    memset(rec.source_id, 'S', sizeof(rec.source_id));
    rec.source_id[sizeof(rec.source_id) - 1u] = '\0';
    memset(rec.license, 'L', sizeof(rec.license));
    rec.license[sizeof(rec.license) - 1u] = '\0';
    memset(rec.lang, 'g', sizeof(rec.lang));
    rec.lang[sizeof(rec.lang) - 1u] = '\0';
    fp = tmpfile();
    CHECK(fp != NULL, "tmpfile for max strings");
    if (fp) {
        CHECK(wubu_ingest_frame_write(fp, &rec) == 0, "max strings frame write");
        rewind(fp);
        WuBuIngestRecord out;
        memset(&out, 0, sizeof(out));
        CHECK(wubu_ingest_frame_read(fp, &out) == 1, "max strings frame read");
        CHECK(strlen(out.source_id) == sizeof(out.source_id) - 1u,
              "source_id capped to buffer");
        CHECK(strlen(out.license) == sizeof(out.license) - 1u,
              "license capped to buffer");
        CHECK(strlen(out.lang) == sizeof(out.lang) - 1u,
              "lang capped to buffer");
        wubu_ingest_record_free(&out);
        fclose(fp);
    }
    wubu_ingest_record_free(&rec);
}

static void test_frame_provenance_flag(void)
{
    printf("[10] WIBF provenance presence round-trips\n");
    WuBuIngestRecord rec = make_record(WUBU_INGEST_MOD_TEXT,
        "provenance-presence", "mit");
    rec.has_provenance = false;
    memset(rec.provenance, 0, sizeof(rec.provenance));
    FILE *fp = tmpfile();
    CHECK(fp != NULL, "tmpfile provenance");
    if (!fp) {
        wubu_ingest_record_free(&rec);
        return;
    }
    CHECK(wubu_ingest_frame_write(fp, &rec) == 0, "no-provenance write");
    rewind(fp);
    WuBuIngestRecord out;
    memset(&out, 0, sizeof(out));
    CHECK(wubu_ingest_frame_read(fp, &out) == 1, "no-provenance read");
    CHECK(out.has_provenance == false,
          "record without provenance reads back without it");
    wubu_ingest_record_free(&out);
    fclose(fp);

    rec.has_provenance = true;
    wubu_ingest_sha256(rec.payload, rec.payload_len, rec.provenance);
    fp = tmpfile();
    CHECK(fp != NULL, "tmpfile provenance true");
    if (fp) {
        CHECK(wubu_ingest_frame_write(fp, &rec) == 0, "provenance write");
        rewind(fp);
        memset(&out, 0, sizeof(out));
        CHECK(wubu_ingest_frame_read(fp, &out) == 1, "provenance read");
        CHECK(out.has_provenance == true, "provenance presence preserved");
        CHECK(memcmp(out.provenance, rec.provenance, 32) == 0,
              "provenance digest preserved");
        wubu_ingest_record_free(&out);
        fclose(fp);
    }
    wubu_ingest_record_free(&rec);
}

static void test_checkpoint_resume(void)
{
    printf("[11] resumable adapter ingestion uses checkpoints\n");
    char data_path[] = "/tmp/wubu_ingest_resume_data_XXXXXX";
    char ckpt_path[] = "/tmp/wubu_ingest_resume_ckpt_XXXXXX";
    int fd = mkstemp(data_path);
    CHECK(fd >= 0, "mkstemp resume data");
    if (fd < 0) return;
    close(fd);
    fd = mkstemp(ckpt_path);
    CHECK(fd >= 0, "mkstemp resume checkpoint");
    if (fd < 0) {
        remove(data_path);
        return;
    }
    close(fd);
    remove(ckpt_path);

    write_tmp(data_path, "line one\nline two\nline three\n");
    WuBuIngestConfig cfg;
    wubu_ingest_config_init(&cfg);
    snprintf(cfg.checkpoint_path, sizeof(cfg.checkpoint_path), "%s", ckpt_path);
    WuBuIngestSource *src = wubu_ingest_source_text_open(data_path, &cfg);
    CHECK(src != NULL, "first resume open");
    WuBuIngestRecord rec;
    CHECK(wubu_ingest_source_next(src, &rec) == 1, "first record before resume");
    CHECK(strcmp((const char *)rec.payload, "line one") == 0,
          "first record payload");
    CHECK(rec.seq == 0, "first record seq 0");
    wubu_ingest_record_free(&rec);
    wubu_ingest_source_close(src);
    CHECK(access(ckpt_path, F_OK) == 0, "checkpoint file written on close");

    src = wubu_ingest_source_text_open(data_path, &cfg);
    CHECK(src != NULL, "resumed open");
    int count = 0;
    while (wubu_ingest_source_next(src, &rec) == 1) {
        if (count == 0) {
            CHECK(strcmp((const char *)rec.payload, "line two") == 0,
                  "resume starts at line two (%s)", (const char *)rec.payload);
            CHECK(rec.seq == 1, "resumed seq is 1 (%llu)",
                  (unsigned long long)rec.seq);
        } else if (count == 1) {
            CHECK(strcmp((const char *)rec.payload, "line three") == 0,
                  "resume continues with line three");
            CHECK(rec.seq == 2, "resumed seq is 2 (%llu)",
                  (unsigned long long)rec.seq);
        }
        count++;
        wubu_ingest_record_free(&rec);
    }
    CHECK(count == 2, "resume yields exactly the 2 remaining records (%d)", count);
    wubu_ingest_source_close(src);

    src = wubu_ingest_source_text_open(data_path, &cfg);
    CHECK(src != NULL, "EOF reopen");
    CHECK(wubu_ingest_source_next(src, &rec) == 0,
          "fully drained source resumes at EOF without duplicates");
    wubu_ingest_source_close(src);
    remove(data_path);
    remove(ckpt_path);
}

static void put_u32le(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void test_wibf_rejects_oversized_header_strings(void)
{
    printf("[9] WIBF rejects header-controlled strings longer than fields\n");
    const size_t bad_slen[3] = {200u, 100u, 16u};
    const int offsets[3] = {40, 41, 42};
    for (int i = 0; i < 3; i++) {
        FILE *fp = tmpfile();
        CHECK(fp != NULL, "tmpfile oversized %d", i);
        if (!fp) continue;
        uint8_t hdr[WUBU_INGEST_FRAME_HDR_BYTES];
        memset(hdr, 0, sizeof(hdr));
        put_u32le(hdr + 0, WUBU_INGEST_FRAME_MAGIC);
        put_u32le(hdr + 4, WUBU_INGEST_FRAME_VER);
        put_u32le(hdr + 12, 1u);
        put_u32le(hdr + 16, 5u);
        put_u32le(hdr + 20, 0u);
        hdr[offsets[i]] = (uint8_t)bad_slen[i];
        CHECK(fwrite(hdr, 1, sizeof(hdr), fp) == sizeof(hdr), "write hdr");
        size_t n = bad_slen[i];
        for (size_t j = 0; j < n; j++) fputc('A', fp);
        CHECK(fwrite("hello", 1, 5, fp) == 5, "write payload");
        rewind(fp);
        WuBuIngestRecord *out = (WuBuIngestRecord *)calloc(1, sizeof(*out));
        CHECK(out != NULL, "alloc record");
        if (out) {
            int rc = wubu_ingest_frame_read(fp, out);
            CHECK(rc == -1, "oversized field %d rejected (rc=%d)", offsets[i], rc);
            wubu_ingest_record_free(out);
            free(out);
        }
        fclose(fp);
    }
}

static void test_wibf_provenance_presence(void)
{
    printf("[10] WIBF provenance presence round-trips\n");
    WuBuIngestRecord rec = make_record(WUBU_INGEST_MOD_TEXT, "no-prov", "mit");
    rec.has_provenance = false;
    memset(rec.provenance, 0, sizeof(rec.provenance));
    FILE *fp = tmpfile();
    CHECK(fp != NULL, "tmpfile provenance");
    CHECK(wubu_ingest_frame_write(fp, &rec) == 0, "write no-provenance frame");
    rewind(fp);
    WuBuIngestRecord out;
    memset(&out, 0, sizeof(out));
    CHECK(wubu_ingest_frame_read(fp, &out) == 1, "read no-provenance frame");
    CHECK(!out.has_provenance, "absent provenance stays absent");
    fclose(fp);
    wubu_ingest_record_free(&out);
    wubu_ingest_record_free(&rec);

    WuBuIngestRecord with_prov = make_record(WUBU_INGEST_MOD_TEXT, "prov", "mit");
    fp = tmpfile();
    CHECK(fp != NULL, "tmpfile provenance true");
    CHECK(wubu_ingest_frame_write(fp, &with_prov) == 0, "write provenance frame");
    rewind(fp);
    memset(&out, 0, sizeof(out));
    CHECK(wubu_ingest_frame_read(fp, &out) == 1, "read provenance frame");
    CHECK(out.has_provenance, "present provenance stays present");
    CHECK(memcmp(out.provenance, with_prov.provenance, 32) == 0,
          "provenance digest round-trips");
    fclose(fp);
    wubu_ingest_record_free(&out);
    wubu_ingest_record_free(&with_prov);
}

static void test_adapter_resumes_from_checkpoint(void)
{
    printf("[11] adapter resumes from per-source checkpoint\n");
    char path[] = "/tmp/wubu_ingest_resume_XXXXXX";
    int fd = mkstemp(path);
    CHECK(fd >= 0, "mkstemp resume");
    if (fd < 0) return;
    close(fd);
    write_tmp(path, "alpha line\nbeta line\ngamma line\ndelta line\n");

    char ckpt[] = "/tmp/wubu_ingest_resume_ckpt_XXXXXX";
    int cfd = mkstemp(ckpt);
    CHECK(cfd >= 0, "mkstemp resume ckpt");
    if (cfd >= 0) close(cfd);
    remove(ckpt);

    WuBuIngestConfig cfg;
    wubu_ingest_config_init(&cfg);
    snprintf(cfg.checkpoint_path, sizeof(cfg.checkpoint_path), "%s", ckpt);

    WuBuIngestSource *src = wubu_ingest_source_text_open(path, &cfg);
    CHECK(src != NULL, "first open");
    WuBuIngestRecord rec;
    int first = 0;
    while (first < 2 && wubu_ingest_source_next(src, &rec) == 1) {
        first++;
        CHECK(rec.seq == (uint64_t)(first - 1), "first pass seq %d", first);
        wubu_ingest_record_free(&rec);
    }
    CHECK(first == 2, "first pass read 2 records (%d)", first);
    wubu_ingest_source_close(src);

    src = wubu_ingest_source_text_open(path, &cfg);
    CHECK(src != NULL, "reopen from checkpoint");
    int seen = 0;
    uint64_t expected_seq = 2;
    while (wubu_ingest_source_next(src, &rec) == 1) {
        CHECK(rec.seq == expected_seq, "resumed seq %llu",
              (unsigned long long)rec.seq);
        CHECK(expected_seq < 4 && strstr((const char *)rec.payload,
              expected_seq == 2 ? "gamma" : "delta") != NULL,
              "resumed record is the next unseen line");
        expected_seq++;
        seen++;
        wubu_ingest_record_free(&rec);
    }
    CHECK(seen == 2, "resume yields remaining 2 records (%d)", seen);
    CHECK(expected_seq == 4, "no duplicate or lost records");
    wubu_ingest_source_close(src);
    remove(path);
    remove(ckpt);
}

static void test_row_copy_preserves_provenance(void)
{
    printf("[12] record copy preserves provenance presence\n");
    WuBuIngestRecord src = make_record(WUBU_INGEST_MOD_TEXT, "x", "mit");
    src.has_provenance = false;
    WuBuIngestRecord dst;
    CHECK(wubu_ingest_record_copy(&dst, &src) == 0, "copy");
    CHECK(!dst.has_provenance, "copy keeps absent provenance");
    wubu_ingest_record_free(&src);
    wubu_ingest_record_free(&dst);
}
int main(void)
{
    test_sha256_vectors();
    test_modalities();
    test_policy_gate();
    test_queue_backpressure();
    test_checkpoint_roundtrip();
    test_adapters();
    test_frames_and_stats();
    test_record_copy();
    test_frame_header_bounds();
    test_frame_provenance_flag();
    test_checkpoint_resume();
    test_wibf_rejects_oversized_header_strings();
    test_wibf_provenance_presence();
    test_adapter_resumes_from_checkpoint();
    test_row_copy_preserves_provenance();
    printf("test_ingest: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
