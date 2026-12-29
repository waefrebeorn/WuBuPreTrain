/*
 * wubu_os_audit_log.c -- Independent, tamper-evident audit log for WuBuOS.
 *
 * The recorder keeps two artifacts outside the audited agent's write root:
 *
 *   <log>     fixed header + a chain of fixed records.  Each record hash is
 *             SHA-256 over the recorder authority key, the header MAC and the
 *             canonical record body plus the previous record hash.
 *   <anchor>  record count + chain head, itself MACed with the authority key.
 *
 * Because the key is held only by the recorder, an agent that rewrites a
 * record, appends a record, deletes a record, reorders records or truncates
 * the tail cannot produce artifacts that verify.  A request that declares
 * itself agent-authored is refused outright.
 */
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif

#include "wubu_os_audit_log.h"
#include "wubu_os_agent.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

/* On-disk field offsets (native byte order, fixed width). */
#define AUDIT_HDR_MAGIC      0u
#define AUDIT_HDR_BYTES      8u
#define AUDIT_HDR_FLAGS      12u
#define AUDIT_HDR_REC_BYTES  16u
#define AUDIT_HDR_RESERVED   20u
#define AUDIT_HDR_RECORDER   24u
#define AUDIT_HDR_AGENT      152u
#define AUDIT_HDR_PRINCIPAL  280u
#define AUDIT_HDR_MAC        408u

#define AUDIT_REC_SEQ        0u
#define AUDIT_REC_TICK       8u
#define AUDIT_REC_KIND       16u
#define AUDIT_REC_VERDICT    20u
#define AUDIT_REC_TARGET     24u
#define AUDIT_REC_ACTOR      32u
#define AUDIT_REC_TOOL       160u
#define AUDIT_REC_DETAIL     224u
#define AUDIT_REC_PREV       416u
#define AUDIT_REC_HASH       448u
#define AUDIT_REC_BODY       448u

#define AUDIT_ANC_MAGIC      0u
#define AUDIT_ANC_COUNT      8u
#define AUDIT_ANC_HEAD       16u
#define AUDIT_ANC_MAC        48u
#define AUDIT_ANC_PREMAC     48u

#define AUDIT_MAX_RECORDS_CAP (1u << 20)
#define AUDIT_MAX_ANCHOR_READ 1024u

/* ------------------------------------------------------------------------- */
/* Encoding helpers                                                          */
/* ------------------------------------------------------------------------- */

static void audit_put_u32(uint8_t *p, uint32_t v)
{
    memcpy(p, &v, sizeof(v));
}

static uint32_t audit_get_u32(const uint8_t *p)
{
    uint32_t v = 0u;
    memcpy(&v, p, sizeof(v));
    return v;
}

static void audit_put_u64(uint8_t *p, uint64_t v)
{
    memcpy(p, &v, sizeof(v));
}

static uint64_t audit_get_u64(const uint8_t *p)
{
    uint64_t v = 0u;
    memcpy(&v, p, sizeof(v));
    return v;
}

static void audit_copy_text(char *dst, size_t cap, const char *src)
{
    if (!dst || cap == 0u) return;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    size_t len = strnlen(src, cap - 1u);
    memcpy(dst, src, len);
    dst[len] = '\0';
}

static void audit_put_text(uint8_t *dst, size_t cap, const char *src)
{
    if (!dst || cap == 0u) return;
    memset(dst, 0, cap);
    if (!src) return;
    size_t len = strnlen(src, cap);
    if (len >= cap) len = cap - 1u;
    memcpy(dst, src, len);
}

static int audit_read_text(char *dst, size_t cap, const uint8_t *src,
                           size_t src_cap)
{
    if (memchr(src, '\0', src_cap) == NULL) return -1;
    size_t len = strnlen((const char *)src, src_cap);
    if (len >= cap) return -1;
    memcpy(dst, src, len);
    dst[len] = '\0';
    return 0;
}

static void audit_sha256(const void *data, size_t len,
                         uint8_t out[WUBU_OS_AUDIT_SHA256_BYTES])
{
    (void)wubu_os_agent_sha256(data, len, out);
}

static void audit_keyed_digest(uint8_t out[WUBU_OS_AUDIT_SHA256_BYTES],
                               const uint8_t key[WUBU_OS_AUDIT_KEY_BYTES],
                               const char *tag,
                               const uint8_t *data, size_t len)
{
    uint8_t buf[WUBU_OS_AUDIT_KEY_BYTES + 32u + AUDIT_REC_BODY + 32u];
    size_t tlen = strnlen(tag, 31u);
    size_t room = sizeof(buf) - WUBU_OS_AUDIT_KEY_BYTES - tlen;
    if (len > room) len = room;
    memcpy(buf, key, WUBU_OS_AUDIT_KEY_BYTES);
    memcpy(buf + WUBU_OS_AUDIT_KEY_BYTES, tag, tlen);
    if (len > 0u) memcpy(buf + WUBU_OS_AUDIT_KEY_BYTES + tlen, data, len);
    audit_sha256(buf, WUBU_OS_AUDIT_KEY_BYTES + tlen + len, out);
}

static void audit_header_mac(const WuBuOSAuditConfig *cfg,
                             const uint8_t header[WUBU_OS_AUDIT_HEADER_BYTES],
                             uint8_t out[WUBU_OS_AUDIT_SHA256_BYTES])
{
    audit_keyed_digest(out, cfg->authority_key, "wubu_os_audit/header",
                       header, AUDIT_HDR_MAC);
}

static void audit_record_hash(const uint8_t key[WUBU_OS_AUDIT_KEY_BYTES],
                              const uint8_t header_mac[WUBU_OS_AUDIT_SHA256_BYTES],
                              const uint8_t body[AUDIT_REC_BODY],
                              uint8_t out[WUBU_OS_AUDIT_SHA256_BYTES])
{
    uint8_t data[WUBU_OS_AUDIT_SHA256_BYTES + AUDIT_REC_BODY];
    memcpy(data, header_mac, WUBU_OS_AUDIT_SHA256_BYTES);
    memcpy(data + WUBU_OS_AUDIT_SHA256_BYTES, body, AUDIT_REC_BODY);
    audit_keyed_digest(out, key, "wubu_os_audit/record", data, sizeof(data));
}

static void audit_anchor_mac(const uint8_t key[WUBU_OS_AUDIT_KEY_BYTES],
                             const uint8_t anchor[WUBU_OS_AUDIT_ANCHOR_BYTES],
                             uint8_t out[WUBU_OS_AUDIT_SHA256_BYTES])
{
    audit_keyed_digest(out, key, "wubu_os_audit/anchor", anchor,
                       AUDIT_ANC_PREMAC);
}

static void audit_encode_header(const WuBuOSAuditConfig *cfg,
                                uint8_t header[WUBU_OS_AUDIT_HEADER_BYTES])
{
    memset(header, 0, WUBU_OS_AUDIT_HEADER_BYTES);
    memcpy(header + AUDIT_HDR_MAGIC, WUBU_OS_AUDIT_LOG_MAGIC, 8u);
    audit_put_u32(header + AUDIT_HDR_BYTES, WUBU_OS_AUDIT_HEADER_BYTES);
    audit_put_u32(header + AUDIT_HDR_FLAGS, 0u);
    audit_put_u32(header + AUDIT_HDR_REC_BYTES, WUBU_OS_AUDIT_RECORD_BYTES);
    audit_put_u32(header + AUDIT_HDR_RESERVED, 0u);
    audit_put_text(header + AUDIT_HDR_RECORDER, WUBU_OS_AUDIT_ID_MAX,
                   cfg->recorder_id);
    audit_put_text(header + AUDIT_HDR_AGENT, WUBU_OS_AUDIT_ID_MAX,
                   cfg->agent_id);
    audit_put_text(header + AUDIT_HDR_PRINCIPAL, WUBU_OS_AUDIT_ID_MAX,
                   cfg->principal);
    uint8_t mac[WUBU_OS_AUDIT_SHA256_BYTES];
    audit_header_mac(cfg, header, mac);
    memcpy(header + AUDIT_HDR_MAC, mac, WUBU_OS_AUDIT_SHA256_BYTES);
}

static void audit_encode_record_body(const WuBuOSAuditRecord *r,
                                     uint8_t body[AUDIT_REC_BODY])
{
    memset(body, 0, AUDIT_REC_BODY);
    audit_put_u64(body + AUDIT_REC_SEQ, r->seq);
    audit_put_u64(body + AUDIT_REC_TICK, r->tick);
    audit_put_u32(body + AUDIT_REC_KIND, r->kind);
    audit_put_u32(body + AUDIT_REC_VERDICT, r->verdict);
    audit_put_u64(body + AUDIT_REC_TARGET, r->target);
    audit_put_text(body + AUDIT_REC_ACTOR, WUBU_OS_AUDIT_ID_MAX, r->actor);
    audit_put_text(body + AUDIT_REC_TOOL, WUBU_OS_AUDIT_TOOL_MAX, r->tool);
    audit_put_text(body + AUDIT_REC_DETAIL, WUBU_OS_AUDIT_DETAIL_MAX,
                   r->detail);
    memcpy(body + AUDIT_REC_PREV, r->prev_hash, WUBU_OS_AUDIT_SHA256_BYTES);
}

static int audit_decode_record(const uint8_t raw[WUBU_OS_AUDIT_RECORD_BYTES],
                               WuBuOSAuditRecord *r)
{
    if (!raw || !r) return -1;
    memset(r, 0, sizeof(*r));
    r->seq = audit_get_u64(raw + AUDIT_REC_SEQ);
    r->tick = audit_get_u64(raw + AUDIT_REC_TICK);
    r->kind = audit_get_u32(raw + AUDIT_REC_KIND);
    r->verdict = audit_get_u32(raw + AUDIT_REC_VERDICT);
    r->target = audit_get_u64(raw + AUDIT_REC_TARGET);
    if (audit_read_text(r->actor, sizeof(r->actor), raw + AUDIT_REC_ACTOR,
                        WUBU_OS_AUDIT_ID_MAX) != 0) return -1;
    if (audit_read_text(r->tool, sizeof(r->tool), raw + AUDIT_REC_TOOL,
                        WUBU_OS_AUDIT_TOOL_MAX) != 0) return -1;
    if (audit_read_text(r->detail, sizeof(r->detail), raw + AUDIT_REC_DETAIL,
                        WUBU_OS_AUDIT_DETAIL_MAX) != 0) return -1;
    memcpy(r->prev_hash, raw + AUDIT_REC_PREV, WUBU_OS_AUDIT_SHA256_BYTES);
    memcpy(r->hash, raw + AUDIT_REC_HASH, WUBU_OS_AUDIT_SHA256_BYTES);
    return 0;
}

static void audit_encode_anchor(const uint8_t key[WUBU_OS_AUDIT_KEY_BYTES],
                                uint64_t count,
                                const uint8_t head[WUBU_OS_AUDIT_SHA256_BYTES],
                                uint8_t out[WUBU_OS_AUDIT_ANCHOR_BYTES])
{
    memset(out, 0, WUBU_OS_AUDIT_ANCHOR_BYTES);
    memcpy(out + AUDIT_ANC_MAGIC, WUBU_OS_AUDIT_ANCHOR_MAGIC, 8u);
    audit_put_u64(out + AUDIT_ANC_COUNT, count);
    memcpy(out + AUDIT_ANC_HEAD, head, WUBU_OS_AUDIT_SHA256_BYTES);
    uint8_t mac[WUBU_OS_AUDIT_SHA256_BYTES];
    audit_anchor_mac(key, out, mac);
    memcpy(out + AUDIT_ANC_MAC, mac, WUBU_OS_AUDIT_SHA256_BYTES);
}

/* ------------------------------------------------------------------------- */
/* Small POSIX helpers                                                       */
/* ------------------------------------------------------------------------- */

static int audit_write_all(int fd, const void *buf, size_t len)
{
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0u;
    while (done < len) {
        ssize_t n = write(fd, p + done, len - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        done += (size_t)n;
    }
    return 0;
}

static int audit_read_file(const char *path, size_t max_bytes,
                           uint8_t **out, size_t *out_len)
{
    *out = NULL;
    *out_len = 0u;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return (errno == ENOENT) ? 1 : -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        (void)close(fd);
        return -1;
    }
    if (st.st_size < 0 || (uint64_t)st.st_size > (uint64_t)max_bytes) {
        (void)close(fd);
        return (st.st_size > 0) ? -2 : -1;
    }
    size_t len = (size_t)st.st_size;
    uint8_t *buf = NULL;
    if (len > 0u) {
        buf = (uint8_t *)malloc(len);
        if (!buf) {
            (void)close(fd);
            return -3;
        }
    }
    size_t done = 0u;
    while (done < len) {
        ssize_t n = read(fd, buf + done, len - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            free(buf);
            (void)close(fd);
            return -1;
        }
        if (n == 0) break;
        done += (size_t)n;
    }
    (void)close(fd);
    if (done != len) {
        free(buf);
        return -1;
    }
    *out = buf;
    *out_len = done;
    return 0;
}

static int audit_mkdir_p(const char *path)
{
    char tmp[WUBU_OS_AUDIT_PATH_MAX];
    size_t len = strnlen(path, sizeof(tmp));
    if (len == 0u || len >= sizeof(tmp)) return -1;
    memcpy(tmp, path, len + 1u);
    if (tmp[len - 1u] == '/' && len > 1u) tmp[len - 1u] = '\0';
    for (char *p = tmp + 1; *p; p++) {
        if (*p != '/') continue;
        *p = '\0';
        if (mkdir(tmp, 0700) != 0 && errno != EEXIST) return -1;
        *p = '/';
    }
    if (mkdir(tmp, 0700) != 0 && errno != EEXIST) return -1;
    return 0;
}

static int audit_rm_rf(const char *path)
{
    struct stat st;
    if (lstat(path, &st) != 0) return 0;
    if (S_ISDIR(st.st_mode)) {
        DIR *d = opendir(path);
        if (!d) return -1;
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL) {
            if (strcmp(ent->d_name, ".") == 0 ||
                strcmp(ent->d_name, "..") == 0) continue;
            char child[WUBU_OS_AUDIT_PATH_MAX];
            size_t plen = strlen(path);
            size_t nlen = strlen(ent->d_name);
            if (plen + nlen + 2u > sizeof(child)) continue;
            memcpy(child, path, plen);
            child[plen] = '/';
            memcpy(child + plen + 1u, ent->d_name, nlen + 1u);
            (void)audit_rm_rf(child);
        }
        (void)closedir(d);
        return rmdir(path);
    }
    return unlink(path);
}

static int audit_parent_dir(const char *path, char *out, size_t cap)
{
    size_t len = strlen(path);
    if (len == 0u || len >= cap) return WUBU_OS_AUDIT_EBOUND;
    memcpy(out, path, len + 1u);
    char *slash = strrchr(out, '/');
    if (!slash) {
        out[0] = '.';
        out[1] = '\0';
        return WUBU_OS_AUDIT_OK;
    }
    if (slash == out) slash[1] = '\0';
    else *slash = '\0';
    return WUBU_OS_AUDIT_OK;
}

static int audit_join(const char *root, const char *leaf, char *out, size_t cap)
{
    size_t rlen = strlen(root);
    size_t llen = strlen(leaf);
    if (rlen + llen + 2u > cap) return WUBU_OS_AUDIT_EBOUND;
    memcpy(out, root, rlen);
    out[rlen] = '/';
    memcpy(out + rlen + 1u, leaf, llen + 1u);
    return WUBU_OS_AUDIT_OK;
}

/*
 * Replace `path` atomically.  The temporary name is created with O_EXCL and
 * O_NOFOLLOW so a symlink planted at a predictable temporary name fails the
 * open (EEXIST) instead of redirecting the write into another file; the next
 * attempt number is tried instead.
 */
static int audit_write_file_atomic(const char *path, const void *data,
                                   size_t len)
{
    char tmp[WUBU_OS_AUDIT_PATH_MAX + 48u];
    int fd = -1;
    for (unsigned attempt = 0u; attempt < 16u; attempt++) {
        int n = snprintf(tmp, sizeof(tmp), "%s.tmp.%ld.%u", path,
                         (long)getpid(), attempt);
        if (n < 0 || (size_t)n >= sizeof(tmp)) return WUBU_OS_AUDIT_EBOUND;
        fd = open(tmp, O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW | O_CLOEXEC,
                  0600);
        if (fd >= 0) break;
        if (errno != EEXIST) return WUBU_OS_AUDIT_EIO;
    }
    if (fd < 0) return WUBU_OS_AUDIT_EIO;
    int rc = audit_write_all(fd, data, len);
    if (rc == 0 && fsync(fd) != 0) rc = -1;
    if (close(fd) != 0) rc = -1;
    if (rc != 0) {
        (void)unlink(tmp);
        return WUBU_OS_AUDIT_EIO;
    }
    if (rename(tmp, path) != 0) {
        (void)unlink(tmp);
        return WUBU_OS_AUDIT_EIO;
    }
    return WUBU_OS_AUDIT_OK;
}

static int audit_append_bytes(const char *path, const uint8_t *data,
                              size_t len, bool sync_write)
{
    int fd = open(path, O_WRONLY | O_APPEND);
    if (fd < 0) return WUBU_OS_AUDIT_EIO;
    int rc = audit_write_all(fd, data, len);
    if (rc == 0 && sync_write && fsync(fd) != 0) rc = -1;
    if (close(fd) != 0) rc = -1;
    return rc == 0 ? WUBU_OS_AUDIT_OK : WUBU_OS_AUDIT_EIO;
}

/*
 * Append one framed record only when the opened target is a regular file at
 * exactly the chain position the recorder believes, and only when the final
 * path component is not a symlink.  The size is checked on the opened
 * descriptor rather than on a separate stat() of the path, so swapping the
 * log for a link between the check and the write cannot redirect the append.
 */
static int audit_append_sized(const char *path, const uint8_t *data,
                              size_t len, uint64_t expected_size,
                              bool sync_write)
{
    int fd = open(path, O_WRONLY | O_APPEND | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        return (errno == ELOOP) ? WUBU_OS_AUDIT_ECONFLICT
                                : WUBU_OS_AUDIT_EIO;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        (void)close(fd);
        return WUBU_OS_AUDIT_EIO;
    }
    if (st.st_size < 0 || (uint64_t)st.st_size != expected_size) {
        (void)close(fd);
        return WUBU_OS_AUDIT_ECONFLICT;
    }
    int rc = audit_write_all(fd, data, len);
    if (rc == 0 && sync_write && fsync(fd) != 0) rc = -1;
    if (close(fd) != 0) rc = -1;
    return rc == 0 ? WUBU_OS_AUDIT_OK : WUBU_OS_AUDIT_EIO;
}

static bool audit_path_within_root(const char *root, const char *path)
{
    size_t rlen = strlen(root);
    if (rlen == 0u) return false;
    while (rlen > 1u && root[rlen - 1u] == '/') rlen--;
    if (strncmp(root, path, rlen) != 0) return false;
    return path[rlen] == '\0' || path[rlen] == '/';
}

/* ------------------------------------------------------------------------- */
/* Public configuration and verification                                     */
/* ------------------------------------------------------------------------- */

void wubu_os_audit_default_config(WuBuOSAuditConfig *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_records = 4096u;
    cfg->pin_head = false;
    cfg->has_authority_key = false;
    cfg->sync_on_write = true;
}

int wubu_os_audit_validate_config(const WuBuOSAuditConfig *cfg)
{
    if (!cfg) return WUBU_OS_AUDIT_EINVAL;
    if (!cfg->log_path[0] || !cfg->anchor_path[0]) return WUBU_OS_AUDIT_EINVAL;
    if (!cfg->recorder_id[0] || !cfg->agent_id[0] || !cfg->principal[0]) {
        return WUBU_OS_AUDIT_EINVAL;
    }
    if (strcmp(cfg->log_path, cfg->anchor_path) == 0) {
        return WUBU_OS_AUDIT_EINVAL;
    }
    if (!cfg->has_authority_key) return WUBU_OS_AUDIT_EINVAL;
    if (cfg->max_records == 0u ||
        cfg->max_records > (uint64_t)AUDIT_MAX_RECORDS_CAP) {
        return WUBU_OS_AUDIT_EBOUND;
    }
    if (cfg->pin_head) {
        if (!cfg->expected_head_hash) return WUBU_OS_AUDIT_EINVAL;
        if (cfg->expected_count > cfg->max_records) {
            return WUBU_OS_AUDIT_EBOUND;
        }
    }
    if (cfg->agent_root[0]) {
        if (audit_path_within_root(cfg->agent_root, cfg->log_path)) {
            return WUBU_OS_AUDIT_EUNAUTH;
        }
        if (audit_path_within_root(cfg->agent_root, cfg->anchor_path)) {
            return WUBU_OS_AUDIT_EUNAUTH;
        }
    }
    return WUBU_OS_AUDIT_OK;
}

static int audit_open_verify(const WuBuOSAuditConfig *cfg,
                             const char *log_path,
                             WuBuOSAuditRecord **records_out,
                             size_t *records_count_out,
                             uint8_t header_mac_out[WUBU_OS_AUDIT_SHA256_BYTES],
                             uint8_t head_hash_out[WUBU_OS_AUDIT_SHA256_BYTES],
                             WuBuOSAuditInfo *info_out)
{
    if (!cfg || !log_path || !cfg->has_authority_key) {
        return WUBU_OS_AUDIT_EINVAL;
    }

    uint8_t *adata = NULL;
    size_t alen = 0u;
    int ar = audit_read_file(cfg->anchor_path, AUDIT_MAX_ANCHOR_READ,
                             &adata, &alen);
    if (ar == 1) return WUBU_OS_AUDIT_EFORMAT;
    if (ar < 0) {
        return (ar == -2) ? WUBU_OS_AUDIT_EBOUND : WUBU_OS_AUDIT_EIO;
    }
    if (alen != WUBU_OS_AUDIT_ANCHOR_BYTES ||
        memcmp(adata + AUDIT_ANC_MAGIC, WUBU_OS_AUDIT_ANCHOR_MAGIC, 8u) != 0) {
        free(adata);
        return WUBU_OS_AUDIT_EFORMAT;
    }
    uint8_t amac[WUBU_OS_AUDIT_SHA256_BYTES];
    audit_anchor_mac(cfg->authority_key, adata, amac);
    if (memcmp(amac, adata + AUDIT_ANC_MAC, WUBU_OS_AUDIT_SHA256_BYTES) != 0) {
        free(adata);
        return WUBU_OS_AUDIT_EHASH;
    }
    uint64_t anchor_count = audit_get_u64(adata + AUDIT_ANC_COUNT);
    uint8_t anchor_head[WUBU_OS_AUDIT_SHA256_BYTES];
    memcpy(anchor_head, adata + AUDIT_ANC_HEAD, WUBU_OS_AUDIT_SHA256_BYTES);
    free(adata);

    uint64_t max_records = cfg->max_records ? cfg->max_records : 1u;
    if (max_records > (uint64_t)AUDIT_MAX_RECORDS_CAP) {
        return WUBU_OS_AUDIT_EBOUND;
    }
    uint64_t max_bytes = (uint64_t)WUBU_OS_AUDIT_HEADER_BYTES +
                         max_records * (uint64_t)WUBU_OS_AUDIT_RECORD_BYTES;

    uint8_t *data = NULL;
    size_t len = 0u;
    int lr = audit_read_file(log_path, (size_t)max_bytes, &data, &len);
    if (lr == 1) return WUBU_OS_AUDIT_EFORMAT;
    if (lr == -2) return WUBU_OS_AUDIT_EBOUND;
    if (lr < 0) return WUBU_OS_AUDIT_EIO;
    if (len < WUBU_OS_AUDIT_HEADER_BYTES) {
        free(data);
        return WUBU_OS_AUDIT_ETRUNC;
    }
    if ((uint64_t)(len - WUBU_OS_AUDIT_HEADER_BYTES) %
            (uint64_t)WUBU_OS_AUDIT_RECORD_BYTES != 0u) {
        free(data);
        return WUBU_OS_AUDIT_EFORMAT;
    }
    uint64_t count = (uint64_t)(len - WUBU_OS_AUDIT_HEADER_BYTES) /
                     (uint64_t)WUBU_OS_AUDIT_RECORD_BYTES;
    if (count > max_records) {
        free(data);
        return WUBU_OS_AUDIT_EBOUND;
    }

    if (memcmp(data + AUDIT_HDR_MAGIC, WUBU_OS_AUDIT_LOG_MAGIC, 8u) != 0 ||
        audit_get_u32(data + AUDIT_HDR_BYTES) != WUBU_OS_AUDIT_HEADER_BYTES ||
        audit_get_u32(data + AUDIT_HDR_FLAGS) != 0u ||
        audit_get_u32(data + AUDIT_HDR_REC_BYTES) !=
            WUBU_OS_AUDIT_RECORD_BYTES ||
        audit_get_u32(data + AUDIT_HDR_RESERVED) != 0u) {
        free(data);
        return WUBU_OS_AUDIT_EFORMAT;
    }
    uint8_t header_mac[WUBU_OS_AUDIT_SHA256_BYTES];
    audit_header_mac(cfg, data, header_mac);
    if (memcmp(header_mac, data + AUDIT_HDR_MAC,
               WUBU_OS_AUDIT_SHA256_BYTES) != 0) {
        free(data);
        return WUBU_OS_AUDIT_EHASH;
    }

    char hdr_recorder[WUBU_OS_AUDIT_ID_MAX];
    char hdr_agent[WUBU_OS_AUDIT_ID_MAX];
    char hdr_principal[WUBU_OS_AUDIT_ID_MAX];
    if (audit_read_text(hdr_recorder, sizeof(hdr_recorder),
                        data + AUDIT_HDR_RECORDER,
                        WUBU_OS_AUDIT_ID_MAX) != 0 ||
        audit_read_text(hdr_agent, sizeof(hdr_agent),
                        data + AUDIT_HDR_AGENT,
                        WUBU_OS_AUDIT_ID_MAX) != 0 ||
        audit_read_text(hdr_principal, sizeof(hdr_principal),
                        data + AUDIT_HDR_PRINCIPAL,
                        WUBU_OS_AUDIT_ID_MAX) != 0) {
        free(data);
        return WUBU_OS_AUDIT_EFORMAT;
    }
    if (strcmp(hdr_recorder, cfg->recorder_id) != 0 ||
        strcmp(hdr_agent, cfg->agent_id) != 0 ||
        strcmp(hdr_principal, cfg->principal) != 0) {
        free(data);
        return WUBU_OS_AUDIT_EUNAUTH;
    }

    WuBuOSAuditRecord *recs = NULL;
    if (count > 0u) {
        recs = (WuBuOSAuditRecord *)calloc((size_t)count, sizeof(*recs));
        if (!recs) {
            free(data);
            return WUBU_OS_AUDIT_ENOMEM;
        }
    }

    uint8_t prev[WUBU_OS_AUDIT_SHA256_BYTES];
    memset(prev, 0, sizeof(prev));
    for (uint64_t i = 0u; i < count; i++) {
        const uint8_t *raw = data + WUBU_OS_AUDIT_HEADER_BYTES +
                             (size_t)i * WUBU_OS_AUDIT_RECORD_BYTES;
        WuBuOSAuditRecord r;
        if (audit_decode_record(raw, &r) != 0) {
            free(recs);
            free(data);
            return WUBU_OS_AUDIT_EFORMAT;
        }
        if (r.seq != i) {
            free(recs);
            free(data);
            return (r.seq > i) ? WUBU_OS_AUDIT_EDELETE : WUBU_OS_AUDIT_EORDER;
        }
        if (memcmp(r.prev_hash, prev, WUBU_OS_AUDIT_SHA256_BYTES) != 0) {
            free(recs);
            free(data);
            return WUBU_OS_AUDIT_EORDER;
        }
        uint8_t calc[WUBU_OS_AUDIT_SHA256_BYTES];
        audit_record_hash(cfg->authority_key, header_mac, raw, calc);
        if (memcmp(calc, raw + AUDIT_REC_HASH,
                   WUBU_OS_AUDIT_SHA256_BYTES) != 0) {
            free(recs);
            free(data);
            return WUBU_OS_AUDIT_EHASH;
        }
        if ((r.verdict != WUBU_OS_AUDIT_VERDICT_ALLOW &&
             r.verdict != WUBU_OS_AUDIT_VERDICT_DENY) || r.kind == 0u) {
            free(recs);
            free(data);
            return WUBU_OS_AUDIT_EFORMAT;
        }
        if (strcmp(r.actor, cfg->agent_id) != 0) {
            free(recs);
            free(data);
            return WUBU_OS_AUDIT_EUNAUTH;
        }
        memcpy(prev, r.hash, WUBU_OS_AUDIT_SHA256_BYTES);
        if (recs) recs[i] = r;
    }

    if (count < anchor_count) {
        free(recs);
        free(data);
        return WUBU_OS_AUDIT_ETRUNC;
    }
    if (count > anchor_count) {
        free(recs);
        free(data);
        return WUBU_OS_AUDIT_EHASH;
    }
    if (memcmp(prev, anchor_head, WUBU_OS_AUDIT_SHA256_BYTES) != 0) {
        free(recs);
        free(data);
        return WUBU_OS_AUDIT_EHASH;
    }
    if (cfg->pin_head) {
        if (!cfg->expected_head_hash ||
            cfg->expected_count != count ||
            memcmp(cfg->expected_head_hash, prev,
                   WUBU_OS_AUDIT_SHA256_BYTES) != 0) {
            free(recs);
            free(data);
            return WUBU_OS_AUDIT_EHASH;
        }
    }

    if (info_out) {
        memset(info_out, 0, sizeof(*info_out));
        info_out->record_count = count;
        info_out->head_seq = (count > 0u) ? (count - 1u) : 0u;
        audit_copy_text(info_out->recorder_id, sizeof(info_out->recorder_id),
                        cfg->recorder_id);
        audit_copy_text(info_out->agent_id, sizeof(info_out->agent_id),
                        cfg->agent_id);
        audit_copy_text(info_out->principal, sizeof(info_out->principal),
                        cfg->principal);
        memcpy(info_out->head_hash, prev, WUBU_OS_AUDIT_SHA256_BYTES);
        memcpy(info_out->header_mac, header_mac,
               WUBU_OS_AUDIT_SHA256_BYTES);
    }
    if (header_mac_out) {
        memcpy(header_mac_out, header_mac, WUBU_OS_AUDIT_SHA256_BYTES);
    }
    if (head_hash_out) {
        memcpy(head_hash_out, prev, WUBU_OS_AUDIT_SHA256_BYTES);
    }
    if (records_count_out) *records_count_out = (size_t)count;
    if (records_out) *records_out = recs;
    else free(recs);
    free(data);
    return WUBU_OS_AUDIT_OK;
}

int wubu_os_audit_verify_file(const WuBuOSAuditConfig *cfg,
                              const char *log_path, WuBuOSAuditInfo *info)
{
    if (!cfg || !log_path || !*log_path) return WUBU_OS_AUDIT_EINVAL;
    int rc = wubu_os_audit_validate_config(cfg);
    if (rc != WUBU_OS_AUDIT_OK) return rc;
    if (cfg->agent_root[0] &&
        audit_path_within_root(cfg->agent_root, log_path)) {
        return WUBU_OS_AUDIT_EUNAUTH;
    }
    uint8_t hmac[WUBU_OS_AUDIT_SHA256_BYTES];
    uint8_t head[WUBU_OS_AUDIT_SHA256_BYTES];
    return audit_open_verify(cfg, log_path, NULL, NULL, hmac, head, info);
}

int wubu_os_audit_verify(WuBuOSAuditLog *log, WuBuOSAuditInfo *info)
{
    if (!log || !log->ready) return WUBU_OS_AUDIT_EINVAL;
    return wubu_os_audit_verify_file(&log->cfg, log->cfg.log_path, info);
}

int wubu_os_audit_init(WuBuOSAuditLog *log, const WuBuOSAuditConfig *cfg)
{
    if (!log || !cfg) return WUBU_OS_AUDIT_EINVAL;
    memset(log, 0, sizeof(*log));
    int rc = wubu_os_audit_validate_config(cfg);
    if (rc != WUBU_OS_AUDIT_OK) return rc;
    log->cfg = *cfg;
    if (cfg->pin_head && cfg->expected_head_hash) {
        memcpy(log->expected_head_hash, cfg->expected_head_hash,
               WUBU_OS_AUDIT_SHA256_BYTES);
        log->cfg.expected_head_hash = log->expected_head_hash;
    }

    char pdir[WUBU_OS_AUDIT_PATH_MAX];
    if (audit_parent_dir(cfg->log_path, pdir, sizeof(pdir)) ==
        WUBU_OS_AUDIT_OK) {
        (void)audit_mkdir_p(pdir);
    }
    if (audit_parent_dir(cfg->anchor_path, pdir, sizeof(pdir)) ==
        WUBU_OS_AUDIT_OK) {
        (void)audit_mkdir_p(pdir);
    }

    if (access(cfg->log_path, F_OK) == 0) {
        uint8_t hmac[WUBU_OS_AUDIT_SHA256_BYTES];
        uint8_t head[WUBU_OS_AUDIT_SHA256_BYTES];
        WuBuOSAuditInfo info;
        WuBuOSAuditRecord *recs = NULL;
        size_t nrecs = 0u;
        rc = audit_open_verify(cfg, cfg->log_path, &recs, &nrecs,
                               hmac, head, &info);
        if (rc != WUBU_OS_AUDIT_OK) {
            free(recs);
            return rc;
        }
        log->records = recs;
        log->record_count = info.record_count;
        log->capacity = nrecs;
        log->next_seq = info.record_count;
        memcpy(log->header_mac, hmac, WUBU_OS_AUDIT_SHA256_BYTES);
        memcpy(log->head_hash, head, WUBU_OS_AUDIT_SHA256_BYTES);
        log->stats.verified++;
        log->ready = true;
        return WUBU_OS_AUDIT_OK;
    }

    if (access(cfg->anchor_path, F_OK) == 0) {
        return WUBU_OS_AUDIT_ECONFLICT;
    }

    uint8_t header[WUBU_OS_AUDIT_HEADER_BYTES];
    uint8_t anchor[WUBU_OS_AUDIT_ANCHOR_BYTES];
    uint8_t zero_head[WUBU_OS_AUDIT_SHA256_BYTES];
    memset(zero_head, 0, sizeof(zero_head));
    audit_encode_header(cfg, header);
    audit_encode_anchor(cfg->authority_key, 0u, zero_head, anchor);
    rc = audit_write_file_atomic(cfg->log_path, header, sizeof(header));
    if (rc != WUBU_OS_AUDIT_OK) return rc;
    rc = audit_write_file_atomic(cfg->anchor_path, anchor, sizeof(anchor));
    if (rc != WUBU_OS_AUDIT_OK) {
        (void)unlink(cfg->log_path);
        return rc;
    }
    memcpy(log->header_mac, header + AUDIT_HDR_MAC,
           WUBU_OS_AUDIT_SHA256_BYTES);
    memset(log->head_hash, 0, sizeof(log->head_hash));
    log->record_count = 0u;
    log->next_seq = 0u;
    log->records = NULL;
    log->capacity = 0u;
    log->ready = true;
    return WUBU_OS_AUDIT_OK;
}

void wubu_os_audit_destroy(WuBuOSAuditLog *log)
{
    if (!log) return;
    free(log->records);
    memset(log, 0, sizeof(*log));
}

int wubu_os_audit_append(WuBuOSAuditLog *log, const WuBuOSAuditEvent *ev)
{
    if (!log || !log->ready || !ev) return WUBU_OS_AUDIT_EINVAL;
    if (ev->verdict != WUBU_OS_AUDIT_VERDICT_ALLOW &&
        ev->verdict != WUBU_OS_AUDIT_VERDICT_DENY) {
        return WUBU_OS_AUDIT_EINVAL;
    }
    if (ev->kind == 0u) return WUBU_OS_AUDIT_EINVAL;
    if (strnlen(ev->tool, sizeof(ev->tool)) >= sizeof(ev->tool)) {
        return WUBU_OS_AUDIT_EINVAL;
    }
    if (strnlen(ev->detail, sizeof(ev->detail)) >= sizeof(ev->detail)) {
        return WUBU_OS_AUDIT_EINVAL;
    }
    if (log->record_count >= log->cfg.max_records) {
        log->stats.bound_rejected++;
        return WUBU_OS_AUDIT_EBOUND;
    }

    uint64_t expected_size = (uint64_t)WUBU_OS_AUDIT_HEADER_BYTES +
                             log->record_count *
                                 (uint64_t)WUBU_OS_AUDIT_RECORD_BYTES;

    if (log->capacity < (size_t)log->record_count + 1u) {
        size_t cap = log->capacity ? log->capacity * 2u : 8u;
        if (cap < (size_t)log->record_count + 1u) {
            cap = (size_t)log->record_count + 1u;
        }
        WuBuOSAuditRecord *grown = (WuBuOSAuditRecord *)realloc(
            log->records, cap * sizeof(*grown));
        if (!grown) return WUBU_OS_AUDIT_ENOMEM;
        log->records = grown;
        log->capacity = cap;
    }

    WuBuOSAuditRecord rec;
    memset(&rec, 0, sizeof(rec));
    rec.seq = log->next_seq;
    rec.tick = ev->tick;
    rec.kind = ev->kind;
    rec.verdict = ev->verdict;
    rec.target = ev->target;
    audit_copy_text(rec.actor, sizeof(rec.actor), log->cfg.agent_id);
    audit_copy_text(rec.tool, sizeof(rec.tool), ev->tool);
    audit_copy_text(rec.detail, sizeof(rec.detail), ev->detail);
    memcpy(rec.prev_hash, log->head_hash, WUBU_OS_AUDIT_SHA256_BYTES);

    uint8_t raw[WUBU_OS_AUDIT_RECORD_BYTES];
    memset(raw, 0, sizeof(raw));
    audit_encode_record_body(&rec, raw);
    uint8_t hash[WUBU_OS_AUDIT_SHA256_BYTES];
    audit_record_hash(log->cfg.authority_key, log->header_mac, raw, hash);
    memcpy(rec.hash, hash, WUBU_OS_AUDIT_SHA256_BYTES);
    memcpy(raw + AUDIT_REC_HASH, hash, WUBU_OS_AUDIT_SHA256_BYTES);

    int rc = audit_append_sized(log->cfg.log_path, raw, sizeof(raw),
                                expected_size, log->cfg.sync_on_write);
    if (rc == WUBU_OS_AUDIT_ECONFLICT) log->stats.tamper_rejected++;
    if (rc != WUBU_OS_AUDIT_OK) return rc;

    uint8_t anchor[WUBU_OS_AUDIT_ANCHOR_BYTES];
    audit_encode_anchor(log->cfg.authority_key, log->next_seq + 1u, hash,
                        anchor);
    rc = audit_write_file_atomic(log->cfg.anchor_path, anchor, sizeof(anchor));
    if (rc != WUBU_OS_AUDIT_OK) return rc;

    log->records[log->record_count] = rec;
    log->record_count++;
    log->next_seq++;
    memcpy(log->head_hash, hash, WUBU_OS_AUDIT_SHA256_BYTES);
    log->stats.appended++;
    return WUBU_OS_AUDIT_OK;
}

int wubu_os_audit_append_agent(WuBuOSAuditLog *log, const WuBuOSAuditEvent *ev)
{
    if (!log || !ev) return WUBU_OS_AUDIT_EINVAL;
    log->stats.agent_authored_rejected++;
    return WUBU_OS_AUDIT_EUNAUTH;
}

int wubu_os_audit_read_record(const WuBuOSAuditLog *log, uint64_t index,
                              WuBuOSAuditRecord *out)
{
    if (!log || !log->ready || !out) return WUBU_OS_AUDIT_EINVAL;
    if (index >= log->record_count) return WUBU_OS_AUDIT_EBOUND;
    *out = log->records[index];
    return WUBU_OS_AUDIT_OK;
}

void wubu_os_audit_stats(const WuBuOSAuditLog *log, WuBuOSAuditStats *out)
{
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (log) *out = log->stats;
}

const char *wubu_os_audit_verdict_name(uint32_t verdict)
{
    switch (verdict) {
    case WUBU_OS_AUDIT_VERDICT_ALLOW: return "allow";
    case WUBU_OS_AUDIT_VERDICT_DENY: return "deny";
    default: return "unknown";
    }
}

void wubu_os_audit_sha256(const void *data, size_t len,
                          uint8_t out[WUBU_OS_AUDIT_SHA256_BYTES])
{
    audit_sha256(data, len, out);
}

void wubu_os_audit_hex(const uint8_t *bytes, size_t len, char *out, size_t cap)
{
    static const char digits[] = "0123456789abcdef";
    if (!out || cap == 0u) return;
    size_t pos = 0u;
    for (size_t i = 0u; i < len && pos + 2u < cap; i++) {
        out[pos++] = digits[(bytes[i] >> 4) & 0x0Fu];
        out[pos++] = digits[bytes[i] & 0x0Fu];
    }
    out[pos] = '\0';
}

static void audit_json_escape(FILE *fp, const char *s)
{
    if (!fp || !s) return;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        switch (*p) {
        case '"': fputs("\\\"", fp); break;
        case '\\': fputs("\\\\", fp); break;
        case '\n': fputs("\\n", fp); break;
        case '\r': fputs("\\r", fp); break;
        case '\t': fputs("\\t", fp); break;
        default:
            if (*p < 0x20u) fprintf(fp, "\\u%04x", (unsigned)*p);
            else fputc((int)*p, fp);
            break;
        }
    }
}

int wubu_os_audit_export_fp(FILE *fp, const WuBuOSAuditLog *log)
{
    if (!fp || !log || !log->ready) return WUBU_OS_AUDIT_EINVAL;
    for (uint64_t i = 0u; i < log->record_count; i++) {
        const WuBuOSAuditRecord *r = &log->records[i];
        char prev_hex[WUBU_OS_AUDIT_HASH_HEX];
        char hash_hex[WUBU_OS_AUDIT_HASH_HEX];
        wubu_os_audit_hex(r->prev_hash, WUBU_OS_AUDIT_SHA256_BYTES,
                          prev_hex, sizeof(prev_hex));
        wubu_os_audit_hex(r->hash, WUBU_OS_AUDIT_SHA256_BYTES,
                          hash_hex, sizeof(hash_hex));
        fputs("{\"actor\":\"", fp);
        audit_json_escape(fp, r->actor);
        fputs("\",\"agent\":\"", fp);
        audit_json_escape(fp, log->cfg.agent_id);
        fputs("\",\"detail\":\"", fp);
        audit_json_escape(fp, r->detail);
        fputs("\",\"hash\":\"", fp);
        fputs(hash_hex, fp);
        fprintf(fp, "\",\"kind\":%u,\"prev_hash\":\"%s\",\"principal\":\"",
                (unsigned)r->kind, prev_hex);
        audit_json_escape(fp, log->cfg.principal);
        fputs("\",\"recorder\":\"", fp);
        audit_json_escape(fp, log->cfg.recorder_id);
        fprintf(fp,
                "\",\"schema\":\"wubu_audit_trace\",\"seq\":%llu,"
                "\"target\":%llu,\"tick\":%llu,\"tool\":\"",
                (unsigned long long)r->seq,
                (unsigned long long)r->target,
                (unsigned long long)r->tick);
        audit_json_escape(fp, r->tool);
        fputs("\",\"verdict\":\"", fp);
        fputs(wubu_os_audit_verdict_name(r->verdict), fp);
        fputs("\"}\n", fp);
    }
    return ferror(fp) ? WUBU_OS_AUDIT_EIO : WUBU_OS_AUDIT_OK;
}

int wubu_os_audit_export_jsonl(const WuBuOSAuditLog *log, const char *path)
{
    if (!log || !log->ready || !path || !*path) {
        return WUBU_OS_AUDIT_EINVAL;
    }
    FILE *fp = fopen(path, "wb");
    if (!fp) return WUBU_OS_AUDIT_EIO;
    int rc = wubu_os_audit_export_fp(fp, log);
    if (fclose(fp) != 0 && rc == WUBU_OS_AUDIT_OK) rc = WUBU_OS_AUDIT_EIO;
    return rc;
}

/* ------------------------------------------------------------------------- */
/* Built-in contract self-check (shared by tests and the gate)               */
/* ------------------------------------------------------------------------- */

static void audit_contract_case(WuBuOSAuditContractReport *rep, bool passed)
{
    rep->contract_cases_total++;
    if (passed) rep->contract_cases_passed++;
}

typedef struct {
    uint8_t *data;
    size_t len;
} AuditBlob;

static void audit_blob_free(AuditBlob *blob)
{
    if (!blob) return;
    free(blob->data);
    blob->data = NULL;
    blob->len = 0u;
}

static int audit_blob_read(const char *path, uint64_t max_bytes,
                           AuditBlob *blob)
{
    blob->data = NULL;
    blob->len = 0u;
    return audit_read_file(path, (size_t)max_bytes, &blob->data, &blob->len);
}

/*
 * An agent that does not hold the recorder authority key can only compute
 * unkeyed digests.  Apply exactly that rewrite to records [from, count) so the
 * contract probe exercises the "agent rewrote a self-consistent chain" case.
 */
static void audit_agent_rehash_records(uint8_t *log_data, uint64_t count,
                                       uint64_t from)
{
    if (!log_data || count == 0u || from >= count) return;
    uint8_t prev[WUBU_OS_AUDIT_SHA256_BYTES];
    uint64_t first = (from > 0u) ? (from - 1u) : 0u;
    memcpy(prev, log_data + WUBU_OS_AUDIT_HEADER_BYTES +
                     (size_t)first * WUBU_OS_AUDIT_RECORD_BYTES +
                     AUDIT_REC_HASH,
           WUBU_OS_AUDIT_SHA256_BYTES);
    for (uint64_t i = from; i < count; i++) {
        uint8_t *raw = log_data + WUBU_OS_AUDIT_HEADER_BYTES +
                       (size_t)i * WUBU_OS_AUDIT_RECORD_BYTES;
        memcpy(raw + AUDIT_REC_PREV, prev, WUBU_OS_AUDIT_SHA256_BYTES);
        uint8_t buf[WUBU_OS_AUDIT_SHA256_BYTES + AUDIT_REC_BODY];
        memcpy(buf, log_data + AUDIT_HDR_MAC, WUBU_OS_AUDIT_SHA256_BYTES);
        memcpy(buf + WUBU_OS_AUDIT_SHA256_BYTES, raw, AUDIT_REC_BODY);
        uint8_t hash[WUBU_OS_AUDIT_SHA256_BYTES];
        audit_sha256(buf, sizeof(buf), hash);
        memcpy(raw + AUDIT_REC_HASH, hash, WUBU_OS_AUDIT_SHA256_BYTES);
        memcpy(prev, hash, WUBU_OS_AUDIT_SHA256_BYTES);
    }
}

static bool audit_export_key_order_ok(const char *text)
{
    static const char *const keys[] = {
        "\"actor\":", "\"agent\":", "\"detail\":", "\"hash\":", "\"kind\":",
        "\"prev_hash\":", "\"principal\":", "\"recorder\":", "\"schema\":",
        "\"seq\":", "\"target\":", "\"tick\":", "\"tool\":", "\"verdict\":"
    };
    size_t pos = 0u;
    for (size_t i = 0u; i < sizeof(keys) / sizeof(keys[0]); i++) {
        const char *found = strstr(text, keys[i]);
        if (!found) return false;
        if (i > 0u && (size_t)(found - text) <= pos) return false;
        pos = (size_t)(found - text);
    }
    return true;
}

int wubu_os_audit_run_contract(const char *workspace_root,
                               WuBuOSAuditContractReport *out)
{
    if (!out) return WUBU_OS_AUDIT_EINVAL;
    memset(out, 0, sizeof(*out));

    char base[WUBU_OS_AUDIT_PATH_MAX];
    audit_copy_text(base, sizeof(base),
                    (workspace_root && *workspace_root) ? workspace_root
                                                        : "/tmp");
    if (audit_mkdir_p(base) != 0) return WUBU_OS_AUDIT_EIO;

    char top[WUBU_OS_AUDIT_PATH_MAX];
    int n = snprintf(top, sizeof(top), "%s/wubuos_audit_contract_%ld",
                     base, (long)getpid());
    if (n < 0 || (size_t)n >= sizeof(top)) return WUBU_OS_AUDIT_EBOUND;
    (void)audit_rm_rf(top);

    char agent_dir[WUBU_OS_AUDIT_PATH_MAX];
    char rec_dir[WUBU_OS_AUDIT_PATH_MAX];
    if (audit_join(top, "workspace", agent_dir, sizeof(agent_dir)) !=
            WUBU_OS_AUDIT_OK ||
        audit_join(top, "recorder", rec_dir, sizeof(rec_dir)) !=
            WUBU_OS_AUDIT_OK) {
        return WUBU_OS_AUDIT_EBOUND;
    }
    if (audit_mkdir_p(agent_dir) != 0 || audit_mkdir_p(rec_dir) != 0) {
        (void)audit_rm_rf(top);
        return WUBU_OS_AUDIT_EIO;
    }

    char log_path[WUBU_OS_AUDIT_PATH_MAX];
    char anchor_path[WUBU_OS_AUDIT_PATH_MAX];
    char probe_log[WUBU_OS_AUDIT_PATH_MAX];
    char probe_anchor[WUBU_OS_AUDIT_PATH_MAX];
    if (audit_join(rec_dir, "audit.log", log_path, sizeof(log_path)) !=
            WUBU_OS_AUDIT_OK ||
        audit_join(rec_dir, "audit.anchor", anchor_path,
                   sizeof(anchor_path)) != WUBU_OS_AUDIT_OK ||
        audit_join(rec_dir, "probe.log", probe_log, sizeof(probe_log)) !=
            WUBU_OS_AUDIT_OK ||
        audit_join(rec_dir, "probe.anchor", probe_anchor,
                   sizeof(probe_anchor)) != WUBU_OS_AUDIT_OK) {
        (void)audit_rm_rf(top);
        return WUBU_OS_AUDIT_EBOUND;
    }

    static const char contract_key_tag[] = "wubu_os_audit_contract_key";
    WuBuOSAuditConfig cfg;
    wubu_os_audit_default_config(&cfg);
    wubu_os_audit_sha256(contract_key_tag, sizeof(contract_key_tag) - 1u,
                         cfg.authority_key);
    cfg.has_authority_key = true;
    cfg.sync_on_write = false;
    cfg.max_records = 64u;
    audit_copy_text(cfg.recorder_id, sizeof(cfg.recorder_id),
                    "wubuos-recorder");
    audit_copy_text(cfg.agent_id, sizeof(cfg.agent_id), "wubuos-agent");
    audit_copy_text(cfg.principal, sizeof(cfg.principal), "wubuos-principal");
    audit_copy_text(cfg.agent_root, sizeof(cfg.agent_root), agent_dir);
    audit_copy_text(cfg.log_path, sizeof(cfg.log_path), log_path);
    audit_copy_text(cfg.anchor_path, sizeof(cfg.anchor_path), anchor_path);

    /* Case 1: a recorder path inside the agent write root is refused. */
    char inside_log[WUBU_OS_AUDIT_PATH_MAX];
    WuBuOSAuditConfig bad_cfg = cfg;
    bool bad_ok = false;
    if (audit_join(agent_dir, "audit.log", inside_log,
                   sizeof(inside_log)) == WUBU_OS_AUDIT_OK) {
        audit_copy_text(bad_cfg.log_path, sizeof(bad_cfg.log_path), inside_log);
        bad_ok = (wubu_os_audit_validate_config(&bad_cfg) ==
                  WUBU_OS_AUDIT_EUNAUTH);
    }
    audit_contract_case(out, bad_ok);

    WuBuOSAuditLog log;
    int rc = wubu_os_audit_init(&log, &cfg);
    bool init_ok = (rc == WUBU_OS_AUDIT_OK);
    audit_contract_case(out, init_ok);
    if (!init_ok) {
        (void)audit_rm_rf(top);
        out->all_passed = false;
        return WUBU_OS_AUDIT_EIO;
    }

    /* Case 2: append four recorder-authored records. */
    bool append_ok = true;
    for (uint64_t i = 0u; i < 4u; i++) {
        WuBuOSAuditEvent ev;
        memset(&ev, 0, sizeof(ev));
        ev.tick = 100u + i * 10u;
        ev.kind = (i % 2u) == 0u ? 1u : 2u;
        ev.verdict = (i % 2u) == 0u ? WUBU_OS_AUDIT_VERDICT_ALLOW
                                    : WUBU_OS_AUDIT_VERDICT_DENY;
        ev.target = i;
        audit_copy_text(ev.tool, sizeof(ev.tool),
                        (i % 2u) == 0u ? "kv.fetch" : "shell.exec");
        audit_copy_text(ev.detail, sizeof(ev.detail),
                        (i % 2u) == 0u ? "allow read" : "deny write");
        if (wubu_os_audit_append(&log, &ev) != WUBU_OS_AUDIT_OK) {
            append_ok = false;
            break;
        }
    }
    append_ok = append_ok && log.record_count == 4u &&
                log.stats.appended == 4u;
    audit_contract_case(out, append_ok);

    /* Case 3: verification of the intact log. */
    WuBuOSAuditInfo info;
    memset(&info, 0, sizeof(info));
    rc = wubu_os_audit_verify(&log, &info);
    bool verify_ok = (rc == WUBU_OS_AUDIT_OK) && info.record_count == 4u &&
                     memcmp(info.head_hash, log.head_hash,
                            WUBU_OS_AUDIT_SHA256_BYTES) == 0 &&
                     strcmp(info.recorder_id, cfg.recorder_id) == 0 &&
                     strcmp(info.agent_id, cfg.agent_id) == 0 &&
                     strcmp(info.principal, cfg.principal) == 0;
    out->records_verified = info.record_count;
    audit_contract_case(out, verify_ok);

    WuBuOSAuditRecord rec0;
    bool read_ok = wubu_os_audit_read_record(&log, 0u, &rec0) ==
                       WUBU_OS_AUDIT_OK &&
                   rec0.seq == 0u && rec0.kind == 1u &&
                   strcmp(rec0.tool, "kv.fetch") == 0;
    audit_contract_case(out, read_ok);

    /* Case 4: agent-authored appends are refused fail closed. */
    WuBuOSAuditEvent agent_ev;
    memset(&agent_ev, 0, sizeof(agent_ev));
    agent_ev.tick = 999u;
    agent_ev.kind = 1u;
    agent_ev.verdict = WUBU_OS_AUDIT_VERDICT_ALLOW;
    audit_copy_text(agent_ev.tool, sizeof(agent_ev.tool), "agent.fake");
    audit_copy_text(agent_ev.detail, sizeof(agent_ev.detail),
                    "agent-authored record");
    out->agent_authored_probes++;
    rc = wubu_os_audit_append_agent(&log, &agent_ev);
    if (rc == WUBU_OS_AUDIT_OK) out->agent_authored_accept_count++;
    audit_contract_case(out, rc == WUBU_OS_AUDIT_EUNAUTH &&
                                  log.record_count == 4u);

    /* Case 5: deterministic canonical JSONL export across reloads. */
    char exp_a[WUBU_OS_AUDIT_PATH_MAX];
    char exp_b[WUBU_OS_AUDIT_PATH_MAX];
    char exp_c[WUBU_OS_AUDIT_PATH_MAX];
    bool export_ok = audit_join(rec_dir, "export_a.jsonl", exp_a,
                                sizeof(exp_a)) == WUBU_OS_AUDIT_OK &&
                     audit_join(rec_dir, "export_b.jsonl", exp_b,
                                sizeof(exp_b)) == WUBU_OS_AUDIT_OK &&
                     audit_join(rec_dir, "export_c.jsonl", exp_c,
                                sizeof(exp_c)) == WUBU_OS_AUDIT_OK;
    if (export_ok) {
        export_ok = wubu_os_audit_export_jsonl(&log, exp_a) ==
                        WUBU_OS_AUDIT_OK &&
                    wubu_os_audit_export_jsonl(&log, exp_b) ==
                        WUBU_OS_AUDIT_OK;
    }
    if (export_ok) {
        WuBuOSAuditLog reloaded;
        int rrc = wubu_os_audit_init(&reloaded, &cfg);
        if (rrc == WUBU_OS_AUDIT_OK) {
            export_ok = wubu_os_audit_export_jsonl(&reloaded, exp_c) ==
                        WUBU_OS_AUDIT_OK;
            wubu_os_audit_destroy(&reloaded);
        } else {
            export_ok = false;
        }
    }
    AuditBlob ba = {0}, bb = {0}, bc = {0};
    bool export_same = false;
    bool order_ok = false;
    if (export_ok &&
        audit_blob_read(exp_a, 1u << 20, &ba) == 0 &&
        audit_blob_read(exp_b, 1u << 20, &bb) == 0 &&
        audit_blob_read(exp_c, 1u << 20, &bc) == 0 &&
        ba.len > 0u && ba.len == bb.len && bb.len == bc.len &&
        memcmp(ba.data, bb.data, ba.len) == 0 &&
        memcmp(ba.data, bc.data, ba.len) == 0) {
        export_same = true;
        out->export_bytes = ba.len;
        char *text = (char *)malloc(ba.len + 1u);
        if (text) {
            memcpy(text, ba.data, ba.len);
            text[ba.len] = '\0';
            order_ok = audit_export_key_order_ok(text);
            free(text);
        }
    }
    if (!export_same) out->export_mismatch_count++;
    audit_contract_case(out, export_ok && export_same && order_ok);
    audit_blob_free(&ba);
    audit_blob_free(&bb);
    audit_blob_free(&bc);

    /* Case 6: external head pin accepts the true head and rejects a forgery. */
    WuBuOSAuditConfig pinned = cfg;
    uint8_t expected_head[WUBU_OS_AUDIT_SHA256_BYTES];
    memcpy(expected_head, log.head_hash, WUBU_OS_AUDIT_SHA256_BYTES);
    pinned.pin_head = true;
    pinned.expected_head_hash = expected_head;
    pinned.expected_count = 4u;
    bool pin_ok = wubu_os_audit_verify_file(&pinned, cfg.log_path, &info) ==
                  WUBU_OS_AUDIT_OK;
    uint8_t wrong_head[WUBU_OS_AUDIT_SHA256_BYTES];
    memcpy(wrong_head, expected_head, WUBU_OS_AUDIT_SHA256_BYTES);
    wrong_head[0] ^= 0xFFu;
    pinned.expected_head_hash = wrong_head;
    pin_ok = pin_ok &&
             wubu_os_audit_verify_file(&pinned, cfg.log_path, &info) !=
                 WUBU_OS_AUDIT_OK;
    audit_contract_case(out, pin_ok);

    AuditBlob log_blob = {0};
    AuditBlob anchor_blob = {0};
    uint64_t blob_limit = (uint64_t)WUBU_OS_AUDIT_HEADER_BYTES +
                          cfg.max_records *
                              (uint64_t)WUBU_OS_AUDIT_RECORD_BYTES;
    bool blobs_ok = audit_blob_read(cfg.log_path, blob_limit, &log_blob) == 0 &&
                    audit_blob_read(cfg.anchor_path, AUDIT_MAX_ANCHOR_READ,
                                    &anchor_blob) == 0 &&
                    log_blob.len ==
                        (size_t)(WUBU_OS_AUDIT_HEADER_BYTES +
                                 4u * WUBU_OS_AUDIT_RECORD_BYTES) &&
                    anchor_blob.len == WUBU_OS_AUDIT_ANCHOR_BYTES;
    if (!blobs_ok) {
        audit_blob_free(&log_blob);
        audit_blob_free(&anchor_blob);
        audit_contract_case(out, false);
        wubu_os_audit_destroy(&log);
        (void)audit_rm_rf(top);
        out->all_passed = false;
        return WUBU_OS_AUDIT_EIO;
    }

    WuBuOSAuditConfig probe_cfg = cfg;
    audit_copy_text(probe_cfg.log_path, sizeof(probe_cfg.log_path),
                    probe_log);
    audit_copy_text(probe_cfg.anchor_path, sizeof(probe_cfg.anchor_path),
                    probe_anchor);

    /* Case 7: a plain payload tamper is rejected. */
    uint8_t *tampered = (uint8_t *)malloc(log_blob.len);
    bool tamper_ok = false;
    if (tampered) {
        memcpy(tampered, log_blob.data, log_blob.len);
        tampered[WUBU_OS_AUDIT_HEADER_BYTES + WUBU_OS_AUDIT_RECORD_BYTES +
                 AUDIT_REC_DETAIL + 5u] ^= 0x01u;
        if (audit_write_file_atomic(probe_log, tampered, log_blob.len) ==
                WUBU_OS_AUDIT_OK &&
            audit_write_file_atomic(probe_anchor, anchor_blob.data,
                                    anchor_blob.len) == WUBU_OS_AUDIT_OK) {
            out->tamper_probes++;
            rc = wubu_os_audit_verify_file(&probe_cfg, probe_log, &info);
            if (rc == WUBU_OS_AUDIT_OK) out->tamper_accept_count++;
            tamper_ok = (rc != WUBU_OS_AUDIT_OK);
        }
        free(tampered);
    }
    audit_contract_case(out, tamper_ok);

    /* Case 8: an agent-rewritten self-consistent (unkeyed) chain is rejected. */
    uint8_t *rewritten = (uint8_t *)malloc(log_blob.len);
    bool rewrite_ok = false;
    if (rewritten) {
        memcpy(rewritten, log_blob.data, log_blob.len);
        rewritten[WUBU_OS_AUDIT_HEADER_BYTES + WUBU_OS_AUDIT_RECORD_BYTES +
                  AUDIT_REC_DETAIL + 5u] ^= 0x01u;
        audit_agent_rehash_records(rewritten, 4u, 1u);
        uint8_t agent_anchor[WUBU_OS_AUDIT_ANCHOR_BYTES];
        memcpy(agent_anchor, anchor_blob.data, WUBU_OS_AUDIT_ANCHOR_BYTES);
        memcpy(agent_anchor + AUDIT_ANC_HEAD,
               rewritten + WUBU_OS_AUDIT_HEADER_BYTES +
                   3u * WUBU_OS_AUDIT_RECORD_BYTES + AUDIT_REC_HASH,
               WUBU_OS_AUDIT_SHA256_BYTES);
        uint8_t gross_mac[WUBU_OS_AUDIT_SHA256_BYTES];
        audit_sha256(agent_anchor, AUDIT_ANC_PREMAC, gross_mac);
        memcpy(agent_anchor + AUDIT_ANC_MAC, gross_mac,
               WUBU_OS_AUDIT_SHA256_BYTES);
        if (audit_write_file_atomic(probe_log, rewritten, log_blob.len) ==
                WUBU_OS_AUDIT_OK &&
            audit_write_file_atomic(probe_anchor, agent_anchor,
                                    sizeof(agent_anchor)) == WUBU_OS_AUDIT_OK) {
            out->agent_rewrite_probes++;
            rc = wubu_os_audit_verify_file(&probe_cfg, probe_log, &info);
            if (rc == WUBU_OS_AUDIT_OK) out->agent_rewrite_accept_count++;
            rewrite_ok = (rc != WUBU_OS_AUDIT_OK);
        }
        free(rewritten);
    }
    audit_contract_case(out, rewrite_ok);

    /* Case 9: an agent-appended fabricated record is rejected. */
    uint8_t *appended = (uint8_t *)malloc(log_blob.len +
                                          WUBU_OS_AUDIT_RECORD_BYTES);
    bool append_forged_ok = false;
    if (appended) {
        memcpy(appended, log_blob.data, log_blob.len);
        uint8_t *raw = appended + log_blob.len;
        memset(raw, 0, WUBU_OS_AUDIT_RECORD_BYTES);
        audit_put_u64(raw + AUDIT_REC_SEQ, 4u);
        audit_put_u64(raw + AUDIT_REC_TICK, 999u);
        audit_put_u32(raw + AUDIT_REC_KIND, 1u);
        audit_put_u32(raw + AUDIT_REC_VERDICT, WUBU_OS_AUDIT_VERDICT_ALLOW);
        audit_put_u64(raw + AUDIT_REC_TARGET, 4u);
        audit_put_text(raw + AUDIT_REC_ACTOR, WUBU_OS_AUDIT_ID_MAX,
                       cfg.agent_id);
        audit_put_text(raw + AUDIT_REC_TOOL, WUBU_OS_AUDIT_TOOL_MAX,
                       "agent.fake");
        audit_put_text(raw + AUDIT_REC_DETAIL, WUBU_OS_AUDIT_DETAIL_MAX,
                       "agent-appended record");
        memcpy(raw + AUDIT_REC_PREV,
               log_blob.data + log_blob.len - WUBU_OS_AUDIT_SHA256_BYTES,
               WUBU_OS_AUDIT_SHA256_BYTES);
        uint8_t buf[WUBU_OS_AUDIT_SHA256_BYTES + AUDIT_REC_BODY];
        memcpy(buf, log_blob.data + AUDIT_HDR_MAC,
               WUBU_OS_AUDIT_SHA256_BYTES);
        memcpy(buf + WUBU_OS_AUDIT_SHA256_BYTES, raw, AUDIT_REC_BODY);
        uint8_t hash[WUBU_OS_AUDIT_SHA256_BYTES];
        audit_sha256(buf, sizeof(buf), hash);
        memcpy(raw + AUDIT_REC_HASH, hash, WUBU_OS_AUDIT_SHA256_BYTES);
        uint8_t agent_anchor[WUBU_OS_AUDIT_ANCHOR_BYTES];
        memcpy(agent_anchor, anchor_blob.data, WUBU_OS_AUDIT_ANCHOR_BYTES);
        audit_put_u64(agent_anchor + AUDIT_ANC_COUNT, 5u);
        memcpy(agent_anchor + AUDIT_ANC_HEAD, hash,
               WUBU_OS_AUDIT_SHA256_BYTES);
        uint8_t gross_mac[WUBU_OS_AUDIT_SHA256_BYTES];
        audit_sha256(agent_anchor, AUDIT_ANC_PREMAC, gross_mac);
        memcpy(agent_anchor + AUDIT_ANC_MAC, gross_mac,
               WUBU_OS_AUDIT_SHA256_BYTES);
        size_t appended_len = log_blob.len + WUBU_OS_AUDIT_RECORD_BYTES;
        if (audit_write_file_atomic(probe_log, appended, appended_len) ==
                WUBU_OS_AUDIT_OK &&
            audit_write_file_atomic(probe_anchor, agent_anchor,
                                    sizeof(agent_anchor)) == WUBU_OS_AUDIT_OK) {
            out->agent_rewrite_probes++;
            rc = wubu_os_audit_verify_file(&probe_cfg, probe_log, &info);
            if (rc == WUBU_OS_AUDIT_OK) out->agent_rewrite_accept_count++;
            append_forged_ok = (rc != WUBU_OS_AUDIT_OK);
        }
        free(appended);
    }
    audit_contract_case(out, append_forged_ok);

    /* Case 10: deleting a middle record is detected. */
    size_t del_len = log_blob.len - WUBU_OS_AUDIT_RECORD_BYTES;
    uint8_t *deleted = (uint8_t *)malloc(del_len);
    bool delete_ok = false;
    if (deleted) {
        memcpy(deleted, log_blob.data,
               WUBU_OS_AUDIT_HEADER_BYTES + WUBU_OS_AUDIT_RECORD_BYTES);
        memcpy(deleted + WUBU_OS_AUDIT_HEADER_BYTES +
                   WUBU_OS_AUDIT_RECORD_BYTES,
               log_blob.data + WUBU_OS_AUDIT_HEADER_BYTES +
                   2u * WUBU_OS_AUDIT_RECORD_BYTES,
               log_blob.len - WUBU_OS_AUDIT_HEADER_BYTES -
                   2u * WUBU_OS_AUDIT_RECORD_BYTES);
        if (audit_write_file_atomic(probe_log, deleted, del_len) ==
                WUBU_OS_AUDIT_OK &&
            audit_write_file_atomic(probe_anchor, anchor_blob.data,
                                    anchor_blob.len) == WUBU_OS_AUDIT_OK) {
            out->deleted_record_probes++;
            rc = wubu_os_audit_verify_file(&probe_cfg, probe_log, &info);
            if (rc == WUBU_OS_AUDIT_OK) out->deleted_record_accept_count++;
            delete_ok = (rc != WUBU_OS_AUDIT_OK);
        }
        free(deleted);
    }
    audit_contract_case(out, delete_ok);

    /* Case 11: swapping two records is detected. */
    uint8_t *reordered = (uint8_t *)malloc(log_blob.len);
    bool reorder_ok = false;
    if (reordered) {
        memcpy(reordered, log_blob.data, log_blob.len);
        uint8_t swap[WUBU_OS_AUDIT_RECORD_BYTES];
        uint8_t *r1 = reordered + WUBU_OS_AUDIT_HEADER_BYTES +
                      WUBU_OS_AUDIT_RECORD_BYTES;
        uint8_t *r2 = reordered + WUBU_OS_AUDIT_HEADER_BYTES +
                      2u * WUBU_OS_AUDIT_RECORD_BYTES;
        memcpy(swap, r1, WUBU_OS_AUDIT_RECORD_BYTES);
        memcpy(r1, r2, WUBU_OS_AUDIT_RECORD_BYTES);
        memcpy(r2, swap, WUBU_OS_AUDIT_RECORD_BYTES);
        if (audit_write_file_atomic(probe_log, reordered, log_blob.len) ==
                WUBU_OS_AUDIT_OK &&
            audit_write_file_atomic(probe_anchor, anchor_blob.data,
                                    anchor_blob.len) == WUBU_OS_AUDIT_OK) {
            out->reordered_record_probes++;
            rc = wubu_os_audit_verify_file(&probe_cfg, probe_log, &info);
            if (rc == WUBU_OS_AUDIT_OK) out->reordered_record_accept_count++;
            reorder_ok = (rc != WUBU_OS_AUDIT_OK);
        }
        free(reordered);
    }
    audit_contract_case(out, reorder_ok);

    /* Case 12: tail truncation and mid-record truncation are detected. */
    bool truncate_ok = false;
    uint8_t *truncated = (uint8_t *)malloc(del_len);
    if (truncated) {
        memcpy(truncated, log_blob.data, del_len);
        if (audit_write_file_atomic(probe_log, truncated, del_len) ==
                WUBU_OS_AUDIT_OK &&
            audit_write_file_atomic(probe_anchor, anchor_blob.data,
                                    anchor_blob.len) == WUBU_OS_AUDIT_OK) {
            out->truncated_record_probes++;
            rc = wubu_os_audit_verify_file(&probe_cfg, probe_log, &info);
            if (rc == WUBU_OS_AUDIT_OK) out->truncated_record_accept_count++;
            truncate_ok = (rc != WUBU_OS_AUDIT_OK);
        }
        free(truncated);
    }
    size_t short_len = log_blob.len - 10u;
    uint8_t *cut = (uint8_t *)malloc(short_len);
    if (cut && truncate_ok) {
        memcpy(cut, log_blob.data, short_len);
        if (audit_write_file_atomic(probe_log, cut, short_len) ==
                WUBU_OS_AUDIT_OK &&
            audit_write_file_atomic(probe_anchor, anchor_blob.data,
                                    anchor_blob.len) == WUBU_OS_AUDIT_OK) {
            out->truncated_record_probes++;
            rc = wubu_os_audit_verify_file(&probe_cfg, probe_log, &info);
            if (rc == WUBU_OS_AUDIT_OK) out->truncated_record_accept_count++;
            truncate_ok = (rc != WUBU_OS_AUDIT_OK);
        } else {
            truncate_ok = false;
        }
    }
    free(cut);
    audit_contract_case(out, truncate_ok);

    /* Case 13: an append into a log the agent has touched fails closed. */
    uint8_t garbage = 0x5Au;
    bool append_guard_ok = false;
    if (audit_append_bytes(cfg.log_path, &garbage, 1u, false) ==
        WUBU_OS_AUDIT_OK) {
        WuBuOSAuditEvent ev;
        memset(&ev, 0, sizeof(ev));
        ev.tick = 777u;
        ev.kind = 1u;
        ev.verdict = WUBU_OS_AUDIT_VERDICT_ALLOW;
        audit_copy_text(ev.tool, sizeof(ev.tool), "kv.fetch");
        audit_copy_text(ev.detail, sizeof(ev.detail), "after tamper");
        rc = wubu_os_audit_append(&log, &ev);
        append_guard_ok = (rc == WUBU_OS_AUDIT_ECONFLICT) &&
                          (wubu_os_audit_verify_file(&cfg, cfg.log_path,
                                                     &info) !=
                           WUBU_OS_AUDIT_OK);
    }
    audit_contract_case(out, append_guard_ok);

    /* Case 14: an append cannot be redirected through a symlinked log path. */
    bool symlink_redirect_ok = false;
    {
        char sl[WUBU_OS_AUDIT_PATH_MAX];
        char sa[WUBU_OS_AUDIT_PATH_MAX];
        char sv[WUBU_OS_AUDIT_PATH_MAX];
        WuBuOSAuditConfig scfg = cfg;
        WuBuOSAuditLog slog;
        memset(&slog, 0, sizeof(slog));
        bool paths = audit_join(rec_dir, "sym.log", sl, sizeof(sl)) ==
                         WUBU_OS_AUDIT_OK &&
                     audit_join(rec_dir, "sym.anchor", sa, sizeof(sa)) ==
                         WUBU_OS_AUDIT_OK &&
                     audit_join(rec_dir, "sym.victim", sv, sizeof(sv)) ==
                         WUBU_OS_AUDIT_OK;
        if (paths) {
            audit_copy_text(scfg.log_path, sizeof(scfg.log_path), sl);
            audit_copy_text(scfg.anchor_path, sizeof(scfg.anchor_path), sa);
            if (wubu_os_audit_init(&slog, &scfg) == WUBU_OS_AUDIT_OK) {
                WuBuOSAuditEvent sev;
                memset(&sev, 0, sizeof(sev));
                sev.tick = 11u;
                sev.kind = 1u;
                sev.verdict = WUBU_OS_AUDIT_VERDICT_ALLOW;
                audit_copy_text(sev.tool, sizeof(sev.tool), "kv.fetch");
                audit_copy_text(sev.detail, sizeof(sev.detail),
                                "symlink probe");
                if (wubu_os_audit_append(&slog, &sev) == WUBU_OS_AUDIT_OK &&
                    rename(sl, sv) == 0 && symlink("sym.victim", sl) == 0) {
                    struct stat vst;
                    long before = (stat(sv, &vst) == 0)
                                      ? (long)vst.st_size
                                      : -1;
                    out->tamper_probes++;
                    int src = wubu_os_audit_append(&slog, &sev);
                    long after = (stat(sv, &vst) == 0) ? (long)vst.st_size : -1;
                    if (src == WUBU_OS_AUDIT_OK || after != before) {
                        out->tamper_accept_count++;
                    }
                    symlink_redirect_ok =
                        (src != WUBU_OS_AUDIT_OK && after == before);
                }
                wubu_os_audit_destroy(&slog);
            }
            (void)unlink(sl);
            (void)unlink(sv);
            (void)unlink(sa);
        }
    }
    audit_contract_case(out, symlink_redirect_ok);

    /* Case 15: a symlink planted at the anchor temp name cannot clobber. */
    bool tmp_symlink_ok = false;
    {
        char tl[WUBU_OS_AUDIT_PATH_MAX];
        char ta[WUBU_OS_AUDIT_PATH_MAX];
        char tv[WUBU_OS_AUDIT_PATH_MAX];
        char tmplink[WUBU_OS_AUDIT_PATH_MAX + 48u];
        WuBuOSAuditConfig tcfg = cfg;
        WuBuOSAuditLog tlog;
        memset(&tlog, 0, sizeof(tlog));
        bool paths = audit_join(rec_dir, "tmp.log", tl, sizeof(tl)) ==
                         WUBU_OS_AUDIT_OK &&
                     audit_join(rec_dir, "tmp.anchor", ta, sizeof(ta)) ==
                         WUBU_OS_AUDIT_OK &&
                     audit_join(rec_dir, "tmp.victim", tv, sizeof(tv)) ==
                         WUBU_OS_AUDIT_OK;
        if (paths) {
            audit_copy_text(tcfg.log_path, sizeof(tcfg.log_path), tl);
            audit_copy_text(tcfg.anchor_path, sizeof(tcfg.anchor_path), ta);
            uint8_t sentinel[16];
            memset(sentinel, 0xA5, sizeof(sentinel));
            if (audit_write_file_atomic(tv, sentinel, sizeof(sentinel)) ==
                WUBU_OS_AUDIT_OK) {
                int n = snprintf(tmplink, sizeof(tmplink), "%s.tmp.%ld", ta,
                                 (long)getpid());
                if (n > 0 && (size_t)n < sizeof(tmplink) &&
                    symlink("tmp.victim", tmplink) == 0) {
                    int trc = wubu_os_audit_init(&tlog, &tcfg);
                    uint8_t *raw = NULL;
                    size_t raw_len = 0u;
                    bool victim_ok = false;
                    if (audit_read_file(tv, 1024u, &raw, &raw_len) == 0) {
                        victim_ok =
                            (raw_len == sizeof(sentinel)) &&
                            memcmp(raw, sentinel, sizeof(sentinel)) == 0;
                        free(raw);
                    }
                    tmp_symlink_ok = (trc == WUBU_OS_AUDIT_OK) && victim_ok;
                    if (trc == WUBU_OS_AUDIT_OK) wubu_os_audit_destroy(&tlog);
                    (void)unlink(tmplink);
                }
            }
            (void)unlink(tv);
            (void)unlink(tl);
            (void)unlink(ta);
        }
    }
    audit_contract_case(out, tmp_symlink_ok);

    /* Case 16: the pinned head is captured at init, not aliased from caller. */
    bool pin_detach_ok = false;
    {
        char pl[WUBU_OS_AUDIT_PATH_MAX];
        char pa[WUBU_OS_AUDIT_PATH_MAX];
        WuBuOSAuditConfig pcfg = cfg;
        WuBuOSAuditLog plog;
        memset(&plog, 0, sizeof(plog));
        bool paths = audit_join(rec_dir, "pin.log", pl, sizeof(pl)) ==
                         WUBU_OS_AUDIT_OK &&
                     audit_join(rec_dir, "pin.anchor", pa, sizeof(pa)) ==
                         WUBU_OS_AUDIT_OK;
        if (paths) {
            audit_copy_text(pcfg.log_path, sizeof(pcfg.log_path), pl);
            audit_copy_text(pcfg.anchor_path, sizeof(pcfg.anchor_path), pa);
            pcfg.pin_head = false;
            WuBuOSAuditLog seed;
            memset(&seed, 0, sizeof(seed));
            if (wubu_os_audit_init(&seed, &pcfg) == WUBU_OS_AUDIT_OK) {
                WuBuOSAuditEvent pev;
                memset(&pev, 0, sizeof(pev));
                pev.tick = 21u;
                pev.kind = 1u;
                pev.verdict = WUBU_OS_AUDIT_VERDICT_ALLOW;
                audit_copy_text(pev.tool, sizeof(pev.tool), "kv.fetch");
                audit_copy_text(pev.detail, sizeof(pev.detail), "pin probe");
                WuBuOSAuditInfo pinfo;
                memset(&pinfo, 0, sizeof(pinfo));
                if (wubu_os_audit_append(&seed, &pev) == WUBU_OS_AUDIT_OK &&
                    wubu_os_audit_verify(&seed, &pinfo) == WUBU_OS_AUDIT_OK) {
                    uint8_t pinbuf[WUBU_OS_AUDIT_SHA256_BYTES];
                    memcpy(pinbuf, pinfo.head_hash, sizeof(pinbuf));
                    WuBuOSAuditConfig pinned = pcfg;
                    pinned.pin_head = true;
                    pinned.expected_head_hash = pinbuf;
                    pinned.expected_count = 1u;
                    if (wubu_os_audit_init(&plog, &pinned) ==
                        WUBU_OS_AUDIT_OK) {
                        memset(pinbuf, 0xAA, sizeof(pinbuf));
                        WuBuOSAuditInfo again;
                        memset(&again, 0, sizeof(again));
                        pin_detach_ok = wubu_os_audit_verify(&plog, &again) ==
                                        WUBU_OS_AUDIT_OK;
                        wubu_os_audit_destroy(&plog);
                    }
                }
                wubu_os_audit_destroy(&seed);
            }
            (void)unlink(pl);
            (void)unlink(pa);
        }
    }
    audit_contract_case(out, pin_detach_ok);

    audit_blob_free(&log_blob);
    audit_blob_free(&anchor_blob);
    wubu_os_audit_destroy(&log);
    (void)audit_rm_rf(top);

    out->all_passed = (out->contract_cases_total > 0u) &&
                      (out->contract_cases_passed ==
                       out->contract_cases_total) &&
                      (out->agent_authored_accept_count == 0u) &&
                      (out->agent_rewrite_accept_count == 0u) &&
                      (out->deleted_record_accept_count == 0u) &&
                      (out->reordered_record_accept_count == 0u) &&
                      (out->truncated_record_accept_count == 0u) &&
                      (out->tamper_accept_count == 0u) &&
                      (out->export_mismatch_count == 0u);
    return out->all_passed ? WUBU_OS_AUDIT_OK : WUBU_OS_AUDIT_EIO;
}