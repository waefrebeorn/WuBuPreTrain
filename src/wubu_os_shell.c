/*
 * wubu_os_shell.c -- persistent, sandboxed shell session manager for WuBuOS.
 *
 * The manager owns three durability surfaces per session, all under the
 * host-controlled state directory:
 *
 *   session.ndjson    append-only action journal (one committed record/line)
 *   telemetry.ndjson  NDJSON action + resource telemetry
 *   artifacts/        complete captured output per executed action
 *
 * Execution uses a dedicated process group per command, a child subreaper on
 * the manager and an explicit capability + path policy evaluated before any
 * fork.  Nothing is executed when the policy denies an action.
 */
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif
#include "wubu_os_shell.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

/* ------------------------------------------------------------------------- */
/* Time / hashing / small utilities                                          */
/* ------------------------------------------------------------------------- */

static uint64_t shell_now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ull + (uint64_t)(ts.tv_nsec / 1000);
}

static void shell_sleep_us(uint64_t us)
{
    struct timespec ts;
    ts.tv_sec = (time_t)(us / 1000000ull);
    ts.tv_nsec = (long)((us % 1000000ull) * 1000ull);
    (void)nanosleep(&ts, NULL);
}

/* ------------------------------------------------------------------------- */
/* SHA-256 (effect payload digest)                                           */
/* ------------------------------------------------------------------------- */

typedef struct {
    uint32_t h[8];
    uint64_t bits;
    uint8_t  block[64];
    size_t   used;
} ShellSha256;

static uint32_t shell_rotr32(uint32_t x, unsigned n)
{
    return (x >> n) | (x << (32u - n));
}

static void shell_sha256_block(ShellSha256 *s, const uint8_t *p)
{
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t w[64];
    for (size_t i = 0u; i < 16u; i++) {
        w[i] = ((uint32_t)p[i * 4u] << 24) |
               ((uint32_t)p[i * 4u + 1u] << 16) |
               ((uint32_t)p[i * 4u + 2u] << 8) |
               (uint32_t)p[i * 4u + 3u];
    }
    for (size_t i = 16u; i < 64u; i++) {
        uint32_t s0 = shell_rotr32(w[i - 15u], 7u) ^
                      shell_rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3);
        uint32_t s1 = shell_rotr32(w[i - 2u], 17u) ^
                      shell_rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
    uint32_t a = s->h[0], b = s->h[1], c = s->h[2], d = s->h[3];
    uint32_t e = s->h[4], f = s->h[5], g = s->h[6], h = s->h[7];
    for (size_t i = 0u; i < 64u; i++) {
        uint32_t s1 = shell_rotr32(e, 6u) ^ shell_rotr32(e, 11u) ^
                      shell_rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + s1 + ch + k[i] + w[i];
        uint32_t s0 = shell_rotr32(a, 2u) ^ shell_rotr32(a, 13u) ^
                      shell_rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = s0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    s->h[0] += a; s->h[1] += b; s->h[2] += c; s->h[3] += d;
    s->h[4] += e; s->h[5] += f; s->h[6] += g; s->h[7] += h;
}

static void shell_sha256_init(ShellSha256 *s)
{
    s->h[0] = 0x6a09e667u; s->h[1] = 0xbb67ae85u;
    s->h[2] = 0x3c6ef372u; s->h[3] = 0xa54ff53au;
    s->h[4] = 0x510e527fu; s->h[5] = 0x9b05688cu;
    s->h[6] = 0x1f83d9abu; s->h[7] = 0x5be0cd19u;
    s->bits = 0u;
    s->used = 0u;
}

static void shell_sha256_update(ShellSha256 *s, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    if (!p || len == 0u) return;
    s->bits += (uint64_t)len * 8ull;
    while (len > 0u) {
        size_t room = 64u - s->used;
        size_t take = (len < room) ? len : room;
        memcpy(s->block + s->used, p, take);
        s->used += take;
        p += take;
        len -= take;
        if (s->used == 64u) {
            shell_sha256_block(s, s->block);
            s->used = 0u;
        }
    }
}

static void shell_sha256_final(ShellSha256 *s, uint8_t out[32])
{
    uint64_t bits = s->bits;
    uint8_t pad = 0x80u;
    shell_sha256_update(s, &pad, 1u);
    uint8_t zero = 0u;
    while (s->used != 56u) shell_sha256_update(s, &zero, 1u);
    uint8_t len_be[8];
    for (size_t i = 0u; i < 8u; i++) {
        len_be[i] = (uint8_t)(bits >> (56u - 8u * i));
    }
    /* Append the length without re-counting it in s->bits. */
    for (size_t i = 0u; i < 8u; i++) {
        s->block[s->used++] = len_be[i];
        if (s->used == 64u) {
            shell_sha256_block(s, s->block);
            s->used = 0u;
        }
    }
    for (size_t i = 0u; i < 8u; i++) {
        out[i * 4u] = (uint8_t)(s->h[i] >> 24);
        out[i * 4u + 1u] = (uint8_t)(s->h[i] >> 16);
        out[i * 4u + 2u] = (uint8_t)(s->h[i] >> 8);
        out[i * 4u + 3u] = (uint8_t)(s->h[i]);
    }
}

static uint64_t shell_fnv_mix_byte(uint64_t h, unsigned char c)
{
    h ^= (uint64_t)c;
    h *= 1099511628211ull;
    return h;
}

static uint64_t shell_fnv_mix_u64(uint64_t h, uint64_t v)
{
    for (uint32_t i = 0u; i < 8u; i++) {
        h = shell_fnv_mix_byte(h, (unsigned char)((v >> (i * 8u)) & 0xFFu));
    }
    return h;
}

static uint64_t shell_fnv_mix_str(uint64_t h, const char *s)
{
    if (!s) s = "";
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        h = shell_fnv_mix_byte(h, *p);
    }
    return shell_fnv_mix_byte(h, 0u);
}

static uint64_t shell_state_seed(const char *session_id, const char *root)
{
    uint64_t h = 1469598103934665603ull;
    h = shell_fnv_mix_str(h, session_id);
    h = shell_fnv_mix_str(h, root);
    return h;
}

static uint32_t shell_crc32(const void *data, size_t len)
{
    const unsigned char *p = (const unsigned char *)data;
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; i++) {
        crc ^= (uint32_t)p[i];
        for (int b = 0; b < 8; b++) {
            uint32_t mask = (uint32_t)(-(int)(crc & 1u));
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

static bool shell_write_all(int fd, const void *buf, size_t len)
{
    const unsigned char *p = (const unsigned char *)buf;
    size_t written = 0u;
    while (written < len) {
        ssize_t n = write(fd, p + written, len - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        written += (size_t)n;
    }
    return true;
}

static int shell_mkdir_p(const char *path, mode_t mode)
{
    char tmp[WUBU_OS_SHELL_PATH_MAX];
    size_t len = strlen(path);
    if (len == 0u || len >= sizeof(tmp)) return -1;
    memcpy(tmp, path, len + 1u);
    for (size_t i = 1u; i < len; i++) {
        if (tmp[i] != '/') continue;
        tmp[i] = '\0';
        if (mkdir(tmp, mode) != 0 && errno != EEXIST) return -1;
        tmp[i] = '/';
    }
    if (mkdir(tmp, mode) != 0 && errno != EEXIST) return -1;
    return 0;
}

static bool shell_path_within(const char *root, const char *path)
{
    if (!root || !path) return false;
    size_t rlen = strlen(root);
    if (rlen == 0u || strcmp(root, "/") == 0) return false;
    if (strncmp(path, root, rlen) != 0) return false;
    return path[rlen] == '\0' || path[rlen] == '/';
}

static bool shell_join_path(char *out, size_t cap, const char *base,
                            const char *leaf)
{
    size_t blen = strlen(base);
    size_t llen = strlen(leaf);
    if (blen + 1u + llen + 1u > cap) return false;
    memcpy(out, base, blen);
    out[blen] = '/';
    memcpy(out + blen + 1u, leaf, llen + 1u);
    return true;
}

/* Split an absolute executable path into parent directory and basename. */
static bool shell_split_exec_path(const char *path, char *dir, size_t dir_cap,
                                  char *base, size_t base_cap)
{
    const char *slash = strrchr(path, '/');
    if (!slash) return false;
    size_t dlen = (size_t)(slash - path);
    size_t blen = strlen(slash + 1);
    if (dlen == 0u || blen == 0u) return false;
    if (dlen + 1u > dir_cap || blen + 1u > base_cap) return false;
    memcpy(dir, path, dlen);
    dir[dlen] = '\0';
    memcpy(base, slash + 1, blen + 1u);
    return true;
}

/* ------------------------------------------------------------------------- */
/* Executable allow policy for the shell interpreter                         */
/* ------------------------------------------------------------------------- */

static int shell_init_implicit_exec(WuBuOSShellSession *s)
{
    char canonical[PATH_MAX];
    if (realpath(s->cfg.exec_interpreter, canonical) == NULL) {
        return WUBU_OS_SHELL_EINVAL;
    }
    char dir[WUBU_OS_SHELL_PATH_MAX];
    char base[WUBU_OS_SHELL_PATH_MAX];
    if (!shell_split_exec_path(canonical, dir, sizeof(dir), base, sizeof(base))) {
        return WUBU_OS_SHELL_EINVAL;
    }
    WuBuOSExecAllowCfg ecfg;
    wubu_os_exec_allow_default_config(&ecfg);
    size_t dlen = strlen(dir);
    if (dlen >= sizeof(ecfg.root)) return WUBU_OS_SHELL_EINVAL;
    memcpy(ecfg.root, dir, dlen + 1u);
    int rc = wubu_os_exec_allow_init(&s->implicit_exec, &ecfg);
    if (rc != WUBU_OS_EXEC_ALLOW_OK) return WUBU_OS_SHELL_ESTATE;
    rc = wubu_os_exec_allow_add(&s->implicit_exec, base);
    if (rc != WUBU_OS_EXEC_ALLOW_OK) {
        wubu_os_exec_allow_destroy(&s->implicit_exec);
        return WUBU_OS_SHELL_ESTATE;
    }
    size_t clen = strlen(canonical);
    if (clen >= sizeof(s->implicit_interpreter)) {
        wubu_os_exec_allow_destroy(&s->implicit_exec);
        return WUBU_OS_SHELL_EINVAL;
    }
    memcpy(s->implicit_interpreter, canonical, clen + 1u);
    s->implicit_exec_ready = true;
    return WUBU_OS_SHELL_OK;
}

static bool shell_exec_path_clear(const char *dir)
{
    DIR *d = opendir(dir);
    if (!d) return errno == ENOENT;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) {
            continue;
        }
        char child[WUBU_OS_SHELL_PATH_MAX];
        if (!shell_join_path(child, sizeof(child), dir, ent->d_name)) continue;
        (void)unlink(child);
    }
    (void)closedir(d);
    return true;
}

/* Build a PATH directory containing one basename entry per allow-listed
 * executable.  The directory lives in host-owned session state (outside the
 * sandbox) and only ever points at paths the exec-allow policy resolved. */
static int shell_exec_path_rebuild(WuBuOSShellSession *s)
{
    if (!s->exec_allow) return WUBU_OS_SHELL_OK;
    if (shell_mkdir_p(s->exec_path_dir, 0700) != 0) {
        return WUBU_OS_SHELL_ESTATE;
    }
    (void)shell_exec_path_clear(s->exec_path_dir);
    for (uint32_t i = 0u; i < s->exec_allow->allow_count; i++) {
        const char *rel = s->exec_allow->allow[i].path;
        WuBuOSExecAllowDecision dec;
        int fd = -1;
        if (wubu_os_exec_allow_authorize_fd(s->exec_allow, rel, &dec, &fd) !=
            WUBU_OS_EXEC_ALLOW_OK) {
            if (fd >= 0) (void)close(fd);
            continue;
        }
        if (fd >= 0) (void)close(fd);
        const char *base = strrchr(rel, '/');
        base = base ? base + 1 : rel;
        if (base[0] == '\0' || strcmp(base, ".") == 0 || strcmp(base, "..") == 0) {
            continue;
        }
        char link_path[WUBU_OS_SHELL_PATH_MAX];
        if (!shell_join_path(link_path, sizeof(link_path), s->exec_path_dir,
                             base)) {
            continue;
        }
        struct stat st;
        if (lstat(link_path, &st) == 0) continue; /* first basename wins */
        (void)symlink(dec.resolved, link_path);
    }
    s->exec_path_ready = true;
    return WUBU_OS_SHELL_OK;
}

/* Join cwd_abs + token and lexically collapse . / .. (never resolving symlinks). */
static bool shell_lexical_join(const char *cwd_abs, const char *token,
                               char *out, size_t cap)
{
    char raw[2u * WUBU_OS_SHELL_PATH_MAX];
    int n;
    if (token[0] == '/') {
        n = snprintf(raw, sizeof(raw), "%s", token);
    } else {
        n = snprintf(raw, sizeof(raw), "%s/%s", cwd_abs, token);
    }
    if (n < 0 || (size_t)n >= sizeof(raw) || (size_t)n >= cap) return false;

    const char *segs[512];
    size_t seglens[512];
    size_t nseg = 0u;
    size_t i = 0u;
    size_t rawlen = (size_t)n;
    while (i < rawlen) {
        while (i < rawlen && raw[i] == '/') i++;
        if (i >= rawlen) break;
        size_t start = i;
        while (i < rawlen && raw[i] != '/') i++;
        size_t slen = i - start;
        if (slen == 1u && raw[start] == '.') continue;
        if (slen == 2u && raw[start] == '.' && raw[start + 1u] == '.') {
            if (nseg == 0u) return false;
            nseg--;
            continue;
        }
        if (nseg >= 512u) return false;
        segs[nseg] = raw + start;
        seglens[nseg] = slen;
        nseg++;
    }

    size_t pos = 0u;
    if (nseg == 0u) {
        if (cap < 2u) return false;
        out[0] = '/';
        out[1] = '\0';
        return true;
    }
    for (size_t s = 0u; s < nseg; s++) {
        if (pos + 1u + seglens[s] >= cap) return false;
        out[pos++] = '/';
        memcpy(out + pos, segs[s], seglens[s]);
        pos += seglens[s];
    }
    out[pos] = '\0';
    return true;
}

/* ------------------------------------------------------------------------- */
/* JSON string helpers                                                       */
/* ------------------------------------------------------------------------- */

static size_t shell_json_escape(char *out, size_t cap, const char *src)
{
    size_t pos = 0u;
    if (!src) src = "";
    for (const unsigned char *p = (const unsigned char *)src; *p; p++) {
        const char *rep = NULL;
        char esc[8];
        switch (*p) {
        case '"':  rep = "\\\""; break;
        case '\\': rep = "\\\\"; break;
        case '\n': rep = "\\n"; break;
        case '\r': rep = "\\r"; break;
        case '\t': rep = "\\t"; break;
        default:
            if (*p < 0x20u) {
                snprintf(esc, sizeof(esc), "\\u%04x", (unsigned)*p);
                rep = esc;
            }
            break;
        }
        if (rep) {
            size_t rlen = strlen(rep);
            if (pos + rlen + 1u >= cap) break;
            memcpy(out + pos, rep, rlen);
            pos += rlen;
        } else {
            if (pos + 1u >= cap) break;
            out[pos++] = (char)*p;
        }
    }
    out[pos] = '\0';
    return pos;
}

static int shell_hex_val(char c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

/* Find "key": in line and copy the decoded string value into out. */
static bool shell_json_get_str(const char *line, const char *key,
                               char *out, size_t cap)
{
    char pat[128];
    int pn = snprintf(pat, sizeof(pat), "\"%s\":\"", key);
    if (pn < 0 || (size_t)pn >= sizeof(pat)) return false;
    const char *p = strstr(line, pat);
    if (!p) return false;
    p += pn;
    size_t pos = 0u;
    while (*p) {
        unsigned char c = (unsigned char)*p;
        if (c == '"') {
            if (pos < cap) out[pos] = '\0';
            return true;
        }
        if (c == '\\') {
            p++;
            if (!*p) return false;
            char decoded = *p;
            if (*p == 'n') decoded = '\n';
            else if (*p == 'r') decoded = '\r';
            else if (*p == 't') decoded = '\t';
            else if (*p == 'u') {
                int h0 = shell_hex_val(p[1]);
                int h1 = shell_hex_val(p[2]);
                if (h0 < 0 || h1 < 0) return false;
                decoded = (char)((h0 << 4) | h1);
                p += 2;
            }
            if (pos + 1u < cap) out[pos++] = decoded;
            p++;
            continue;
        }
        if (pos + 1u < cap) out[pos++] = (char)c;
        p++;
    }
    return false;
}

static bool shell_json_get_u64(const char *line, const char *key, uint64_t *out)
{
    char pat[128];
    int pn = snprintf(pat, sizeof(pat), "\"%s\":", key);
    if (pn < 0 || (size_t)pn >= sizeof(pat)) return false;
    const char *p = strstr(line, pat);
    if (!p) return false;
    p += pn;
    while (*p == ' ') p++;
    if (!isdigit((unsigned char)*p)) return false;
    char *end = NULL;
    errno = 0;
    unsigned long long v = strtoull(p, &end, 10);
    if (errno != 0 || end == p) return false;
    *out = (uint64_t)v;
    return true;
}

/* ------------------------------------------------------------------------- */
/* Secret redaction                                                          */
/* ------------------------------------------------------------------------- */

static bool shell_name_is_secret(const char *name, size_t len)
{
    static const char *const needles[] = {
        "KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL", "AUTH"
    };
    char upper[128];
    size_t n = len < sizeof(upper) - 1u ? len : sizeof(upper) - 1u;
    for (size_t i = 0u; i < n; i++) {
        upper[i] = (char)toupper((unsigned char)name[i]);
    }
    upper[n] = '\0';
    for (size_t i = 0u; i < sizeof(needles) / sizeof(needles[0]); i++) {
        if (strstr(upper, needles[i]) != NULL) return true;
    }
    return false;
}

static size_t shell_redact_command(const char *cmd, char *out, size_t cap)
{
    size_t pos = 0u;
    size_t i = 0u;
    size_t len = strlen(cmd);
    while (i < len && pos + 1u < cap) {
        /* NAME=value assignment with a secret-looking name */
        size_t start = i;
        size_t eq = (size_t)-1;
        while (i < len && !isspace((unsigned char)cmd[i]) &&
               cmd[i] != ';' && cmd[i] != '&' && cmd[i] != '|') {
            if (cmd[i] == '=' && eq == (size_t)-1) eq = i;
            i++;
        }
        size_t toklen = i - start;
        if (eq != (size_t)-1 && shell_name_is_secret(cmd + start, eq - start)) {
            size_t namelen = eq - start;
            if (pos + namelen + 12u >= cap) break;
            memcpy(out + pos, cmd + start, namelen);
            pos += namelen;
            memcpy(out + pos, "=[REDACTED]", 11u);
            pos += 11u;
            continue;
        }
        /* --flag secretvalue / --password=value */
        if (toklen > 2u && cmd[start] == '-' && cmd[start + 1u] == '-') {
            size_t flag_end = eq != (size_t)-1 ? eq : i;
            if (shell_name_is_secret(cmd + start, flag_end - start)) {
                if (pos + toklen + 1u < cap) {
                    memcpy(out + pos, cmd + start, toklen);
                    pos += toklen;
                }
                /* swallow a following whitespace-separated secret value */
                while (i < len && isspace((unsigned char)cmd[i])) {
                    if (pos + 1u < cap) out[pos++] = cmd[i];
                    i++;
                }
                size_t vs = i;
                while (i < len && !isspace((unsigned char)cmd[i])) i++;
                if (i > vs) {
                    if (pos + 11u >= cap) break;
                    memcpy(out + pos, "[REDACTED]", 10u);
                    pos += 10u;
                }
                continue;
            }
        }
        if (toklen >= 3u &&
            (strncmp(cmd + start, "sk-", 3u) == 0 ||
             strncmp(cmd + start, "ghp_", 4u) == 0 ||
             strncmp(cmd + start, "xoxb-", 5u) == 0)) {
            if (pos + 11u >= cap) break;
            memcpy(out + pos, "[REDACTED]", 10u);
            pos += 10u;
            continue;
        }
        if (toklen > 0u) {
            if (pos + toklen + 1u >= cap) break;
            memcpy(out + pos, cmd + start, toklen);
            pos += toklen;
        }
        if (i < len && pos + 1u < cap) {
            out[pos++] = cmd[i++];
        }
    }
    out[pos] = '\0';
    return pos;
}

/* ------------------------------------------------------------------------- */
/* Command tokenization + policy validation                                  */
/* ------------------------------------------------------------------------- */

enum {
    SHELL_TOK_WORD = 0,
    SHELL_TOK_COMPOUND = 1,
    SHELL_TOK_BACKGROUND = 2,
    SHELL_TOK_REDIRECT = 3
};

typedef struct {
    char     word[WUBU_OS_SHELL_TOKENS_MAX][WUBU_OS_SHELL_TOKEN_LEN];
    uint8_t  kind[WUBU_OS_SHELL_TOKENS_MAX];
    uint32_t count;
    bool     has_compound;
    bool     has_background;
    bool     has_redirect;
    bool     overflow;
} ShellTokens;

static void shell_tokenize(const char *cmd, ShellTokens *t)
{
    memset(t, 0, sizeof(*t));
    size_t i = 0u;
    size_t len = strlen(cmd);
    while (i < len) {
        while (i < len && isspace((unsigned char)cmd[i])) i++;
        if (i >= len) break;

        char c = cmd[i];
        if (c == ';') {
            t->has_compound = true;
            if (t->count < WUBU_OS_SHELL_TOKENS_MAX) {
                snprintf(t->word[t->count], WUBU_OS_SHELL_TOKEN_LEN, ";");
                t->kind[t->count] = SHELL_TOK_COMPOUND;
                t->count++;
            } else {
                t->overflow = true;
            }
            i++;
            continue;
        }
        if (c == '|') {
            t->has_compound = true;
            if (t->count < WUBU_OS_SHELL_TOKENS_MAX) {
                if (i + 1u < len && cmd[i + 1u] == '|') {
                    snprintf(t->word[t->count], WUBU_OS_SHELL_TOKEN_LEN, "||");
                    i += 2u;
                } else {
                    snprintf(t->word[t->count], WUBU_OS_SHELL_TOKEN_LEN, "|");
                    i++;
                }
                t->kind[t->count] = SHELL_TOK_COMPOUND;
                t->count++;
            } else {
                t->overflow = true;
            }
            continue;
        }
        if (c == '&') {
            if (i + 1u < len && cmd[i + 1u] == '&') {
                t->has_compound = true;
                if (t->count < WUBU_OS_SHELL_TOKENS_MAX) {
                    snprintf(t->word[t->count], WUBU_OS_SHELL_TOKEN_LEN, "&&");
                    t->kind[t->count] = SHELL_TOK_COMPOUND;
                    t->count++;
                } else {
                    t->overflow = true;
                }
                i += 2u;
            } else {
                t->has_background = true;
                if (t->count < WUBU_OS_SHELL_TOKENS_MAX) {
                    snprintf(t->word[t->count], WUBU_OS_SHELL_TOKEN_LEN, "&");
                    t->kind[t->count] = SHELL_TOK_BACKGROUND;
                    t->count++;
                } else {
                    t->overflow = true;
                }
                i++;
            }
            continue;
        }
        if (c == '>' || c == '<') {
            t->has_redirect = true;
            if (t->count < WUBU_OS_SHELL_TOKENS_MAX) {
                const char *op = (c == '>') ? ">" : "<";
                if (i + 1u < len && cmd[i + 1u] == c) {
                    op = (c == '>') ? ">>" : "<<";
                    i += 2u;
                } else {
                    i++;
                }
                snprintf(t->word[t->count], WUBU_OS_SHELL_TOKEN_LEN, "%s", op);
                t->kind[t->count] = SHELL_TOK_REDIRECT;
                t->count++;
            } else {
                t->overflow = true;
            }
            continue;
        }

        /* word (possibly quoted) */
        char word[WUBU_OS_SHELL_TOKEN_LEN];
        size_t wpos = 0u;
        while (i < len) {
            char ch = cmd[i];
            if (ch == '\'' || ch == '"') {
                char quote = ch;
                i++;
                while (i < len && cmd[i] != quote) {
                    if (wpos + 1u < sizeof(word)) word[wpos++] = cmd[i];
                    i++;
                }
                if (i < len) i++;
                continue;
            }
            if (isspace((unsigned char)ch) || ch == ';' || ch == '|' ||
                ch == '&' || ch == '>' || ch == '<') {
                break;
            }
            if (wpos + 1u < sizeof(word)) word[wpos++] = ch;
            i++;
        }
        word[wpos] = '\0';
        if (wpos > 0u) {
            if (t->count < WUBU_OS_SHELL_TOKENS_MAX) {
                memcpy(t->word[t->count], word, wpos + 1u);
                t->kind[t->count] = SHELL_TOK_WORD;
                t->count++;
            } else {
                t->overflow = true;
            }
        }
    }
}

typedef struct {
    bool denied;
    bool escape;
    bool background;
    bool compound;
    bool redirect;
    char reason[128];
} ShellPolicyVerdict;

static bool shell_token_is_pathlike(const char *tok)
{
    if (tok[0] == '/') return true;
    if (strchr(tok, '/') != NULL) return true;
    if (strcmp(tok, ".") == 0 || strcmp(tok, "..") == 0) return true;
    return false;
}

/* Reject command strings whose command-position path words are not authorized
 * by the attached exec policy, shell builtins that can execute or defer
 * execution of arbitrary quoted payloads, and re-entry into the configured
 * shell interpreter (a quoted `-c` payload would otherwise hide from this
 * static scan).  Bare command names are resolved through the restricted PATH
 * built from the same allow list. */
static bool shell_exec_allow_validate(WuBuOSShellSession *s, const char *cmd,
                                      char *reason, size_t reason_cap)
{
    const WuBuOSExecAllow *ea = s->exec_allow;
    if (!ea) return true;

    if (strchr(cmd, '$') || strchr(cmd, '`') || strchr(cmd, '\\')) {
        snprintf(reason, reason_cap,
                 "shell expansion unsupported under exec allow");
        return false;
    }

    ShellTokens t;
    shell_tokenize(cmd, &t);
    if (t.overflow) {
        snprintf(reason, reason_cap, "command token budget exceeded");
        return false;
    }

    /* Builtins that execute code immediately (eval/exec/command/builtin/./source)
     * or defer it to a quoted payload (trap, alias, functions). */
    static const char *const exec_builtins[] = {
        "eval", "exec", "command", "builtin", ".", "source",
        "trap", "alias", "unalias", "enable", "fc", "function"
    };
    static const char *const prefix_keywords[] = {
        "if", "then", "else", "elif", "do", "while", "until",
        "for", "case", "{", "}", "!", "(", ")", "time"
    };

    const char *interp_base = strrchr(s->cfg.exec_interpreter, '/');
    interp_base = interp_base ? interp_base + 1 : s->cfg.exec_interpreter;

    bool expect_cmd = true;
    bool skip_redirect_target = false;
    for (uint32_t i = 0u; i < t.count; i++) {
        if (t.kind[i] == SHELL_TOK_COMPOUND || t.kind[i] == SHELL_TOK_BACKGROUND) {
            expect_cmd = true;
            skip_redirect_target = false;
            continue;
        }
        if (t.kind[i] == SHELL_TOK_REDIRECT) {
            if (expect_cmd) skip_redirect_target = true;
            continue;
        }
        if (t.kind[i] != SHELL_TOK_WORD) continue;
        if (skip_redirect_target) {
            skip_redirect_target = false;
            continue;
        }
        const char *tok = t.word[i];

        bool is_prefix = false;
        for (size_t k = 0u;
             k < sizeof(prefix_keywords) / sizeof(prefix_keywords[0]); k++) {
            if (strcmp(tok, prefix_keywords[k]) == 0) {
                is_prefix = true;
                break;
            }
        }
        if (is_prefix) {
            expect_cmd = true;
            continue;
        }
        if (!expect_cmd) continue;
        const char *eq = strchr(tok, '=');
        if (eq && eq > tok) continue; /* env assignment; command still due */

        for (size_t k = 0u; k < sizeof(exec_builtins) / sizeof(exec_builtins[0]); k++) {
            if (strcmp(tok, exec_builtins[k]) == 0) {
                snprintf(reason, reason_cap,
                         "shell builtin denied under exec allow: %.40s", tok);
                return false;
            }
        }

        /* Function definition `name() { ...; }`: the body starts a fresh
         * command sequence, so keep validating words inside it. */
        size_t tlen = strlen(tok);
        if (tlen >= 3u && strcmp(tok + tlen - 2u, "()") == 0) {
            expect_cmd = true;
            continue;
        }

        const char *base = strrchr(tok, '/');
        base = base ? base + 1 : tok;
        if (interp_base[0] != '\0' && strcmp(base, interp_base) == 0) {
            snprintf(reason, reason_cap,
                     "re-entrant shell interpreter denied under exec allow: %.40s",
                     tok);
            return false;
        }

        if (shell_token_is_pathlike(tok)) {
            char normalized[WUBU_OS_SHELL_PATH_MAX];
            if (!shell_lexical_join(s->cwd_abs, tok, normalized,
                                    sizeof(normalized))) {
                snprintf(reason, reason_cap, "exec path cannot be normalized");
                return false;
            }
            const char *root = ea->root_real;
            size_t rlen = strlen(root);
            const char *rel = NULL;
            if (rlen == 1u && root[0] == '/') {
                if (normalized[0] == '/') rel = normalized + 1;
            } else if (strncmp(normalized, root, rlen) == 0 &&
                       normalized[rlen] == '/') {
                rel = normalized + rlen + 1;
            }
            if (rel == NULL || rel[0] == '\0') {
                snprintf(reason, reason_cap, "exec path outside allow view");
                return false;
            }
            WuBuOSExecAllowDecision dec;
            if (wubu_os_exec_allow_check(s->exec_allow, rel, &dec) !=
                WUBU_OS_EXEC_ALLOW_OK) {
                snprintf(reason, reason_cap, "exec not allowed: %.60s",
                         dec.reason);
                return false;
            }
        }
        expect_cmd = false;
    }
    return true;
}

/* Returns true if path is acceptable inside the sandbox (and outside state). */
static bool shell_check_path(const WuBuOSShellSession *s, const char *tok,
                             bool *escape_out)
{
    char probe[WUBU_OS_SHELL_PATH_MAX];
    char resolved[PATH_MAX];
    char normalized[WUBU_OS_SHELL_PATH_MAX];

    if (tok[0] == '~') {
        *escape_out = true;
        return false;
    }
    if (shell_token_is_pathlike(tok)) {
        if (tok[0] == '/') {
            snprintf(probe, sizeof(probe), "%s", tok);
        } else {
            int n = snprintf(probe, sizeof(probe), "%s/%s", s->cwd_abs, tok);
            if (n < 0 || (size_t)n >= sizeof(probe)) {
                *escape_out = true;
                return false;
            }
        }
        if (realpath(probe, resolved) != NULL) {
            if (!shell_path_within(s->root_real, resolved) ||
                shell_path_within(s->state_real, resolved)) {
                *escape_out = true;
                return false;
            }
            return true;
        }
        if (!shell_lexical_join(s->cwd_abs, tok, normalized, sizeof(normalized))) {
            *escape_out = true;
            return false;
        }
        if (!shell_path_within(s->root_real, normalized) ||
            shell_path_within(s->state_real, normalized)) {
            *escape_out = true;
            return false;
        }
        return true;
    }

    /* A bare token can still be a symlink escaping the sandbox. */
    int n = snprintf(probe, sizeof(probe), "%s/%s", s->cwd_abs, tok);
    if (n > 0 && (size_t)n < sizeof(probe) && realpath(probe, resolved) != NULL) {
        if (!shell_path_within(s->root_real, resolved) ||
            shell_path_within(s->state_real, resolved)) {
            *escape_out = true;
            return false;
        }
    }
    return true;
}

static void shell_policy_eval(const WuBuOSShellSession *s, const char *cmd,
                              ShellPolicyVerdict *v)
{
    memset(v, 0, sizeof(*v));
    size_t len = strlen(cmd);
    if (len == 0u) {
        v->denied = true;
        snprintf(v->reason, sizeof(v->reason), "empty command");
        return;
    }
    if (len >= s->cfg.max_command_bytes) {
        v->denied = true;
        snprintf(v->reason, sizeof(v->reason), "command exceeds max_command_bytes");
        return;
    }
    for (size_t i = 0u; i < len; i++) {
        unsigned char c = (unsigned char)cmd[i];
        if (c < 0x20u && c != '\t') {
            v->denied = true;
            snprintf(v->reason, sizeof(v->reason), "control character denied");
            return;
        }
    }
    if (!s->cfg.allow_env_expansion) {
        if (strchr(cmd, '$') || strchr(cmd, '`') || strchr(cmd, '\\')) {
            v->denied = true;
            snprintf(v->reason, sizeof(v->reason), "shell expansion capability denied");
            return;
        }
    }

    ShellTokens t;
    shell_tokenize(cmd, &t);
    if (t.overflow) {
        v->denied = true;
        snprintf(v->reason, sizeof(v->reason), "command token budget exceeded");
        return;
    }
    v->compound = t.has_compound;
    v->background = t.has_background;
    v->redirect = t.has_redirect;
    if (t.has_compound && !s->cfg.allow_compound) {
        v->denied = true;
        snprintf(v->reason, sizeof(v->reason), "compound command capability denied");
        return;
    }
    if (t.has_background && !s->cfg.allow_background) {
        v->denied = true;
        snprintf(v->reason, sizeof(v->reason), "background capability denied");
        return;
    }
    if (t.has_redirect && !s->cfg.allow_redirect) {
        v->denied = true;
        snprintf(v->reason, sizeof(v->reason), "redirect capability denied");
        return;
    }

    /* Path escape scan across every word token (including redirect targets). */
    for (uint32_t i = 0u; i < t.count; i++) {
        if (t.kind[i] != SHELL_TOK_WORD) continue;
        const char *tok = t.word[i];
        if (tok[0] == '\0') continue;

        char valuebuf[WUBU_OS_SHELL_TOKEN_LEN];
        const char *pathpart = tok;
        const char *eq = strchr(tok, '=');
        if (eq && eq > tok && eq[1] != '\0') {
            pathpart = eq + 1;
        }
        snprintf(valuebuf, sizeof(valuebuf), "%s", pathpart);
        bool esc = false;
        if (!shell_check_path(s, valuebuf, &esc)) {
            if (esc) {
                v->escape = true;
                v->denied = true;
                snprintf(v->reason, sizeof(v->reason), "path escapes sandbox: %.80s", tok);
                return;
            }
        }
    }

    /* Deny-list check on command words. */
    bool expect_cmd = true;
    for (uint32_t i = 0u; i < t.count; i++) {
        if (t.kind[i] == SHELL_TOK_COMPOUND || t.kind[i] == SHELL_TOK_BACKGROUND) {
            expect_cmd = true;
            continue;
        }
        if (t.kind[i] != SHELL_TOK_WORD) continue;
        const char *tok = t.word[i];
        if (expect_cmd) {
            const char *eq = strchr(tok, '=');
            if (eq && eq > tok) {
                /* env assignment prefix, command still expected */
                continue;
            }
            const char *base = strrchr(tok, '/');
            base = base ? base + 1 : tok;
            for (uint32_t d = 0u; d < s->cfg.deny_command_count; d++) {
                if (strcmp(base, s->cfg.deny_commands[d]) == 0) {
                    v->denied = true;
                    snprintf(v->reason, sizeof(v->reason),
                             "command denied by policy: %.80s", base);
                    return;
                }
            }
            if (!s->cfg.allow_network) {
                static const char *const net_cmds[] = {
                    "curl", "wget", "nc", "ncat", "ssh", "scp", "sftp", "telnet"
                };
                for (size_t n = 0u; n < sizeof(net_cmds) / sizeof(net_cmds[0]); n++) {
                    if (strcmp(base, net_cmds[n]) == 0) {
                        v->denied = true;
                        snprintf(v->reason, sizeof(v->reason),
                                 "network capability denied: %.80s", base);
                        return;
                    }
                }
            }
            expect_cmd = false;
        }
    }
}

/* ------------------------------------------------------------------------- */
/* Journal record serialization                                              */
/* ------------------------------------------------------------------------- */

typedef struct {
    uint64_t seq;
    char     cwd[WUBU_OS_SHELL_PATH_MAX];
    char     cmd[WUBU_OS_SHELL_CMD_MAX];
    int      policy;
    int      escape;
    int      exit_code;
    int      term_signal;
    int      timed_out;
    int      cancelled;
    uint64_t duration_us;
    uint64_t state_hash;
} ShellRecord;

static uint64_t shell_digest_record(uint64_t h, const ShellRecord *r)
{
    h = shell_fnv_mix_u64(h, r->seq);
    h = shell_fnv_mix_str(h, r->cwd);
    h = shell_fnv_mix_str(h, r->cmd);
    h = shell_fnv_mix_u64(h, (uint64_t)(uint32_t)r->policy);
    h = shell_fnv_mix_u64(h, (uint64_t)(uint32_t)r->escape);
    h = shell_fnv_mix_u64(h, (uint64_t)(uint32_t)r->exit_code);
    h = shell_fnv_mix_u64(h, (uint64_t)(uint32_t)r->term_signal);
    h = shell_fnv_mix_u64(h, (uint64_t)(uint32_t)r->timed_out);
    h = shell_fnv_mix_u64(h, (uint64_t)(uint32_t)r->cancelled);
    h = shell_fnv_mix_u64(h, r->duration_us);
    return h;
}

static int shell_record_build(const ShellRecord *r, char *line, size_t cap)
{
    char cwd_esc[2u * WUBU_OS_SHELL_PATH_MAX];
    char cmd_esc[2u * WUBU_OS_SHELL_CMD_MAX];
    shell_json_escape(cwd_esc, sizeof(cwd_esc), r->cwd);
    shell_json_escape(cmd_esc, sizeof(cmd_esc), r->cmd);
    int n = snprintf(line, cap,
        "{\"seq\":%llu,\"cwd\":\"%s\",\"cmd\":\"%s\",\"policy\":%d,\"escape\":%d,"
        "\"exit\":%d,\"sig\":%d,\"timed_out\":%d,\"cancelled\":%d,\"dur_us\":%llu,"
        "\"state\":\"%016llx\"",
        (unsigned long long)r->seq, cwd_esc, cmd_esc, r->policy, r->escape,
        r->exit_code, r->term_signal, r->timed_out, r->cancelled,
        (unsigned long long)r->duration_us,
        (unsigned long long)r->state_hash);
    if (n < 0 || (size_t)n >= cap) return -1;
    uint32_t crc = shell_crc32(line, (size_t)n);
    int m = snprintf(line + n, cap - (size_t)n, ",\"crc\":\"%08x\"}\n", crc);
    if (m < 0 || (size_t)m >= cap - (size_t)n) return -1;
    return n + m;
}

static bool shell_line_crc_ok(const char *line, size_t linelen, char *crc_out,
                              size_t crc_cap)
{
    if (linelen == 0u || line[linelen - 1u] != '\n') return false;
    /* pattern: ,"crc":"XXXXXXXX"}\n */
    static const char marker[] = ",\"crc\":\"";
    const char *p = NULL;
    for (size_t i = linelen; i >= sizeof(marker) - 1u; i--) {
        if (memcmp(line + i - (sizeof(marker) - 1u), marker,
                   sizeof(marker) - 1u) == 0) {
            p = line + i - (sizeof(marker) - 1u);
            break;
        }
    }
    if (!p) return false;
    const char *hexp = p + sizeof(marker) - 1u;
    if (strlen(hexp) < 11u) return false; /* 8 hex + "}\n" */
    if (hexp[8] != '"' || hexp[9] != '}' || hexp[10] != '\n') return false;
    uint32_t want = 0u;
    for (int i = 0; i < 8; i++) {
        int hv = shell_hex_val(hexp[i]);
        if (hv < 0) return false;
        want = (want << 4) | (uint32_t)hv;
    }
    uint32_t got = shell_crc32(line, (size_t)(p - line));
    if (got != want) return false;
    if (crc_out && crc_cap >= 9u) {
        memcpy(crc_out, hexp, 8u);
        crc_out[8] = '\0';
    }
    return true;
}

static bool shell_record_parse(const char *line, size_t linelen, ShellRecord *r)
{
    memset(r, 0, sizeof(*r));
    if (!shell_line_crc_ok(line, linelen, NULL, 0u)) return false;
    if (!shell_json_get_u64(line, "seq", &r->seq)) return false;
    if (!shell_json_get_str(line, "cwd", r->cwd, sizeof(r->cwd))) return false;
    if (!shell_json_get_str(line, "cmd", r->cmd, sizeof(r->cmd))) return false;
    uint64_t v = 0u;
    if (!shell_json_get_u64(line, "policy", &v)) return false;
    r->policy = (int)v;
    if (!shell_json_get_u64(line, "escape", &v)) return false;
    r->escape = (int)v;
    if (!shell_json_get_u64(line, "exit", &v)) return false;
    r->exit_code = (int)v;
    if (!shell_json_get_u64(line, "sig", &v)) return false;
    r->term_signal = (int)v;
    if (!shell_json_get_u64(line, "timed_out", &v)) return false;
    r->timed_out = (int)v;
    if (!shell_json_get_u64(line, "cancelled", &v)) return false;
    r->cancelled = (int)v;
    if (!shell_json_get_u64(line, "dur_us", &r->duration_us)) return false;
    char state_hex[32];
    if (!shell_json_get_str(line, "state", state_hex, sizeof(state_hex))) return false;
    char *endp = NULL;
    r->state_hash = strtoull(state_hex, &endp, 16);
    if (endp == state_hex) return false;
    return true;
}

/* Read a file line-by-line; stop at torn tail or corruption. */
typedef struct {
    uint64_t records;
    uint64_t last_seq;
    uint64_t state_hash;
    uint64_t torn_bytes;
    uint64_t truncate_to;
    char     cwd[WUBU_OS_SHELL_PATH_MAX];
    bool     corruption;
} ShellScanReport;

static int shell_scan_journal(const char *path, uint64_t seed,
                              ShellScanReport *rep)
{
    memset(rep, 0, sizeof(*rep));
    rep->state_hash = seed;
    snprintf(rep->cwd, sizeof(rep->cwd), ".");
    FILE *f = fopen(path, "rb");
    if (!f) {
        if (errno == ENOENT) return WUBU_OS_SHELL_OK;
        return WUBU_OS_SHELL_ESTATE;
    }
    char line[WUBU_OS_SHELL_LINE_MAX];
    uint64_t offset = 0u;
    uint64_t last_complete = 0u;
    for (;;) {
        if (!fgets(line, sizeof(line), f)) break;
        size_t len = strlen(line);
        bool has_nl = (len > 0u && line[len - 1u] == '\n');
        if (!has_nl) {
            /* Torn tail: record truncated and every later byte rolled back. */
            rep->torn_bytes = 0u;
            long cur = ftell(f);
            if (cur > 0) rep->torn_bytes = (uint64_t)cur - offset;
            rep->truncate_to = offset;
            break;
        }
        ShellRecord r;
        if (!shell_record_parse(line, len, &r)) {
            rep->corruption = true;
            break;
        }
        if (r.seq != rep->records + 1u) {
            rep->corruption = true;
            break;
        }
        uint64_t h = shell_digest_record(rep->state_hash, &r);
        if (h != r.state_hash) {
            rep->corruption = true;
            break;
        }
        rep->state_hash = h;
        rep->records++;
        rep->last_seq = r.seq;
        snprintf(rep->cwd, sizeof(rep->cwd), "%s", r.cwd);
        offset += len;
        last_complete = offset;
    }
    (void)last_complete;
    fclose(f);
    return WUBU_OS_SHELL_OK;
}

/* ------------------------------------------------------------------------- */
/* Telemetry                                                                 */
/* ------------------------------------------------------------------------- */

typedef struct {
    const char *action;
    const char *cmd_redacted;
    uint64_t seq;
    uint64_t duration_us;
    uint64_t cpu_us;
    uint64_t max_rss_kb;
    int exit_code;
    int term_signal;
    bool timed_out;
    bool cancelled;
    bool escape;
    bool background;
    uint32_t output_bytes;
    const char *policy;
} ShellTelemetry;

static int shell_write_telemetry(WuBuOSShellSession *s, const ShellTelemetry *t)
{
    if (!s->cfg.telemetry_enabled || s->telemetry_fd < 0) return WUBU_OS_SHELL_OK;
    if (s->telemetry_events >= s->cfg.max_telemetry_records) return WUBU_OS_SHELL_OK;

    char cmd_esc[2u * WUBU_OS_SHELL_CMD_MAX];
    shell_json_escape(cmd_esc, sizeof(cmd_esc), t->cmd_redacted);
    char line[WUBU_OS_SHELL_LINE_MAX];
    int n = snprintf(line, sizeof(line),
        "{\"session_id\":\"%s\",\"seq\":%llu,\"action\":\"%s\","
        "\"argv_redacted\":\"%s\",\"duration_us\":%llu,\"exit_code\":%d,"
        "\"term_signal\":%d,\"cpu_us\":%llu,\"max_rss_kb\":%llu,"
        "\"policy\":\"%s\",\"escape_attempt\":%s,\"timed_out\":%s,"
        "\"cancelled\":%s,\"background\":%s,\"output_bytes\":%u}\n",
        s->cfg.session_id, (unsigned long long)t->seq, t->action, cmd_esc,
        (unsigned long long)t->duration_us, t->exit_code, t->term_signal,
        (unsigned long long)t->cpu_us, (unsigned long long)t->max_rss_kb,
        t->policy, t->escape ? "true" : "false", t->timed_out ? "true" : "false",
        t->cancelled ? "true" : "false", t->background ? "true" : "false",
        t->output_bytes);
    if (n < 0 || (size_t)n >= sizeof(line)) return WUBU_OS_SHELL_EFULL;
    if (!shell_write_all(s->telemetry_fd, line, (size_t)n)) return WUBU_OS_SHELL_ESTATE;
    if (s->cfg.journal_sync && fsync(s->telemetry_fd) != 0) {
        return WUBU_OS_SHELL_ESTATE;
    }
    s->telemetry_events++;
    s->telemetry_bytes += (uint64_t)n;
    s->stats.telemetry_events = s->telemetry_events;
    s->stats.telemetry_bytes = s->telemetry_bytes;
    return WUBU_OS_SHELL_OK;
}

/* ------------------------------------------------------------------------- */
/* Record one action: journal + telemetry + stats                            */
/* ------------------------------------------------------------------------- */

static int shell_commit_action(WuBuOSShellSession *s, const char *cwd_rel,
                               const char *cmd_redacted, int policy,
                               bool escape, int exit_code, int term_signal,
                               bool timed_out, bool cancelled, uint64_t duration_us,
                               const ShellTelemetry *tmpl, uint64_t *out_seq)
{
    if (s->journal_records >= s->cfg.max_journal_records) {
        return WUBU_OS_SHELL_EFULL;
    }
    ShellRecord r;
    memset(&r, 0, sizeof(r));
    r.seq = s->seq + 1u;
    snprintf(r.cwd, sizeof(r.cwd), "%s", cwd_rel);
    snprintf(r.cmd, sizeof(r.cmd), "%s", cmd_redacted);
    r.policy = policy;
    r.escape = escape ? 1 : 0;
    r.exit_code = exit_code;
    r.term_signal = term_signal;
    r.timed_out = timed_out ? 1 : 0;
    r.cancelled = cancelled ? 1 : 0;
    r.duration_us = duration_us;
    r.state_hash = shell_digest_record(s->state_hash, &r);

    char line[WUBU_OS_SHELL_LINE_MAX];
    int n = shell_record_build(&r, line, sizeof(line));
    if (n < 0) return WUBU_OS_SHELL_EFULL;
    if (!shell_write_all(s->journal_fd, line, (size_t)n)) {
        return WUBU_OS_SHELL_ESTATE;
    }
    if (s->cfg.journal_sync && fsync(s->journal_fd) != 0) {
        return WUBU_OS_SHELL_ESTATE;
    }
    s->seq = r.seq;
    s->state_hash = r.state_hash;
    s->journal_records++;
    s->journal_bytes += (uint64_t)n;
    s->stats.journal_records = s->journal_records;
    s->stats.journal_bytes = s->journal_bytes;
    s->stats.state_hash = s->state_hash;
    if (out_seq) *out_seq = r.seq;

    ShellTelemetry t = *tmpl;
    t.seq = r.seq;
    t.policy = policy == 0 ? "allow" : "deny";
    t.escape = escape;
    t.exit_code = exit_code;
    t.term_signal = term_signal;
    t.timed_out = timed_out;
    t.cancelled = cancelled;
    t.duration_us = duration_us;
    return shell_write_telemetry(s, &t);
}

/* ------------------------------------------------------------------------- */
/* Default config + validation                                               */
/* ------------------------------------------------------------------------- */

void wubu_os_shell_default_config(WuBuOSShellConfig *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    snprintf(cfg->sandbox_root, sizeof(cfg->sandbox_root), "/tmp/wubuos_shell_sandbox");
    snprintf(cfg->state_dir, sizeof(cfg->state_dir), "/tmp/wubuos_shell_state");
    snprintf(cfg->session_id, sizeof(cfg->session_id), "default");
    cfg->max_command_bytes      = 1024u;
    cfg->max_output_bytes       = 65536u;
    cfg->timeout_ms             = 5000u;
    cfg->poll_slice_ms          = 20u;
    cfg->max_commands           = 256u;
    cfg->max_journal_records    = 256u;
    cfg->max_telemetry_records  = 256u;
    cfg->max_rss_kb             = 256u * 1024u;
    cfg->max_procs              = 4096u;
    cfg->max_cpu_seconds        = 10u;
    cfg->allow_network          = false;
    cfg->allow_env_expansion    = false;
    cfg->allow_background       = true;
    cfg->allow_compound         = true;
    cfg->allow_redirect         = true;
    cfg->allow_unconfined_exec  = false;
    cfg->journal_sync           = false;
    cfg->telemetry_enabled      = true;
    cfg->deny_command_count     = 0u;
    snprintf(cfg->exec_interpreter, sizeof(cfg->exec_interpreter), "%s",
             "/bin/sh");
    static const char *const denied[] = {
        "sudo", "su", "chroot", "mount", "umount", "unshare", "nsenter",
        "setpriv", "curl", "wget", "nc", "ssh", "scp", "pkill"
    };
    for (size_t i = 0u; i < sizeof(denied) / sizeof(denied[0]) &&
                       cfg->deny_command_count < WUBU_OS_SHELL_DENY_MAX; i++) {
        snprintf(cfg->deny_commands[cfg->deny_command_count],
                 WUBU_OS_SHELL_DENY_LEN, "%s", denied[i]);
        cfg->deny_command_count++;
    }
}

int wubu_os_shell_validate_config(const WuBuOSShellConfig *cfg)
{
    if (!cfg) return WUBU_OS_SHELL_EINVAL;
    if (cfg->sandbox_root[0] == '\0' || strcmp(cfg->sandbox_root, "/") == 0) {
        return WUBU_OS_SHELL_EINVAL;
    }
    if (cfg->state_dir[0] == '\0') return WUBU_OS_SHELL_EINVAL;
    if (strcmp(cfg->sandbox_root, cfg->state_dir) == 0) return WUBU_OS_SHELL_EINVAL;
    if (cfg->session_id[0] == '\0') return WUBU_OS_SHELL_EINVAL;
    for (const char *p = cfg->session_id; *p; p++) {
        unsigned char c = (unsigned char)*p;
        if (!(isalnum(c) || c == '.' || c == '_' || c == '-')) {
            return WUBU_OS_SHELL_EINVAL;
        }
    }
    if (strstr(cfg->session_id, "..") != NULL) return WUBU_OS_SHELL_EINVAL;
    if (cfg->max_command_bytes == 0u || cfg->max_command_bytes > WUBU_OS_SHELL_CMD_MAX) {
        return WUBU_OS_SHELL_EINVAL;
    }
    if (cfg->max_output_bytes == 0u) return WUBU_OS_SHELL_EINVAL;
    if (cfg->timeout_ms == 0u) return WUBU_OS_SHELL_EINVAL;
    if (cfg->poll_slice_ms == 0u) return WUBU_OS_SHELL_EINVAL;
    if (cfg->max_commands == 0u) return WUBU_OS_SHELL_EINVAL;
    if (cfg->max_journal_records == 0u) return WUBU_OS_SHELL_EINVAL;
    if (cfg->max_telemetry_records == 0u) return WUBU_OS_SHELL_EINVAL;
    if (cfg->max_rss_kb == 0u) return WUBU_OS_SHELL_EINVAL;
    if (cfg->max_procs == 0u) return WUBU_OS_SHELL_EINVAL;
    if (cfg->max_cpu_seconds == 0u) return WUBU_OS_SHELL_EINVAL;
    if (cfg->deny_command_count > WUBU_OS_SHELL_DENY_MAX) {
        return WUBU_OS_SHELL_EINVAL;
    }
    if (cfg->exec_interpreter[0] == '\0') return WUBU_OS_SHELL_EINVAL;
    if (memchr(cfg->exec_interpreter, '\0',
               sizeof(cfg->exec_interpreter)) == NULL) {
        return WUBU_OS_SHELL_EINVAL;
    }
    for (uint32_t i = 0u; i < cfg->deny_command_count; i++) {
        if (cfg->deny_commands[i][0] == '\0') return WUBU_OS_SHELL_EINVAL;
        if (strchr(cfg->deny_commands[i], '/') != NULL) return WUBU_OS_SHELL_EINVAL;
    }
    return WUBU_OS_SHELL_OK;
}

/* ------------------------------------------------------------------------- */
/* Process execution + orphan reaping                                        */
/* ------------------------------------------------------------------------- */

static uint64_t shell_rusage_cpu_us(const struct rusage *ru)
{
    uint64_t sec = (uint64_t)ru->ru_utime.tv_sec + (uint64_t)ru->ru_stime.tv_sec;
    uint64_t usec = (uint64_t)ru->ru_utime.tv_usec + (uint64_t)ru->ru_stime.tv_usec;
    return sec * 1000000ull + usec;
}

/* Signal the command process group.  When a process-group confinement table
 * is attached, the signal is checked and routed through the module so a denied
 * request never reaches kill(2). */
static void shell_signal_group(WuBuOSShellSession *s, pid_t pgid, int sig)
{
    if (pgid <= 0) return;
    if (s->proc_group) {
        WuBuOSProcGroupDecision decision;
        (void)wubu_os_proc_group_killpg(s->proc_group, s->proc_group_task_id,
                                        (int32_t)pgid, sig, &decision);
        return;
    }
    (void)kill(-pgid, sig);
}

/* Kill the whole process group and reap every descendant reparented to us. */
static uint64_t shell_reap_group(WuBuOSShellSession *s, pid_t pgid,
                                 pid_t direct_pid, bool *leftover)
{
    uint64_t reaped = 0u;

    for (int attempt = 0; attempt < 400; attempt++) {
        if (pgid > 0) shell_signal_group(s, pgid, SIGKILL);
        bool any = false;
        for (;;) {
            int st = 0;
            pid_t w = waitpid(-1, &st, WNOHANG);
            if (w > 0) {
                if (w != direct_pid) reaped++;
                any = true;
                continue;
            }
            if (w < 0 && errno == EINTR) continue;
            break;
        }
        bool group_alive = false;
        if (pgid > 0) {
            if (kill(-pgid, 0) == 0 || errno == EPERM) {
                /* If only zombies remain, waitpid drains them next loop. */
                group_alive = true;
            }
        }
        if (!group_alive && !any) break;
        shell_sleep_us(2000u);
    }

    bool alive = (pgid > 0 && (kill(-pgid, 0) == 0 || errno == EPERM));
    if (leftover) *leftover = alive;
    return reaped;
}

static int shell_exec_command(WuBuOSShellSession *s, const char *cmd,
                              WuBuOSShellResult *out, int interp_fd)
{
    uint64_t t0 = shell_now_us();
    struct rusage ru0;
    memset(&ru0, 0, sizeof(ru0));
    (void)getrusage(RUSAGE_CHILDREN, &ru0);

    if (interp_fd < 0) return WUBU_OS_SHELL_EDENIED;
    if (s->exec_allow && !s->exec_path_ready) {
        (void)close(interp_fd);
        return WUBU_OS_SHELL_EDENIED;
    }

    int pfd[2];
    if (pipe(pfd) != 0) {
        (void)close(interp_fd);
        return WUBU_OS_SHELL_ESTATE;
    }

    char env_path[WUBU_OS_SHELL_PATH_MAX + 8u];
    char env_home[WUBU_OS_SHELL_PATH_MAX + 8u];
    char env_tmp[WUBU_OS_SHELL_PATH_MAX + 8u];
    char env_lang[] = "LANG=C";
    if (s->exec_allow && s->exec_path_ready) {
        snprintf(env_path, sizeof(env_path), "PATH=%s", s->exec_path_dir);
    } else {
        /* Only the explicit legacy compatibility mode (allow_unconfined_exec)
         * reaches this branch; it is documented as not confined. */
        snprintf(env_path, sizeof(env_path), "PATH=/usr/local/bin:/usr/bin:/bin");
    }
    snprintf(env_home, sizeof(env_home), "HOME=%s", s->root_real);
    snprintf(env_tmp, sizeof(env_tmp), "TMPDIR=%s", s->root_real);
    char *const envp[] = { env_path, env_home, env_tmp, env_lang, NULL };

    pid_t pid = fork();
    if (pid < 0) {
        (void)close(interp_fd);
        close(pfd[0]);
        close(pfd[1]);
        return WUBU_OS_SHELL_ESTATE;
    }
    if (pid == 0) {
        (void)setpgid(0, 0);
        (void)prctl(PR_SET_PDEATHSIG, SIGKILL);
        if (getppid() == 1) _exit(127);
        close(pfd[0]);
        int devnull = open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            (void)dup2(devnull, STDIN_FILENO);
            if (devnull > STDERR_FILENO) close(devnull);
        }
        (void)dup2(pfd[1], STDOUT_FILENO);
        (void)dup2(pfd[1], STDERR_FILENO);
        if (pfd[1] > STDERR_FILENO) close(pfd[1]);

        struct rlimit rl;
        rl.rlim_cur = rl.rlim_max = (rlim_t)s->cfg.max_rss_kb * 1024u;
        (void)setrlimit(RLIMIT_AS, &rl);
        rl.rlim_cur = rl.rlim_max = (rlim_t)s->cfg.max_cpu_seconds;
        (void)setrlimit(RLIMIT_CPU, &rl);
        rl.rlim_cur = rl.rlim_max = (rlim_t)s->cfg.max_procs;
        (void)setrlimit(RLIMIT_NPROC, &rl);
        rl.rlim_cur = rl.rlim_max = 0;
        (void)setrlimit(RLIMIT_CORE, &rl);

        if (chdir(s->cwd_abs) != 0) _exit(126);
        if (s->landlock_domain) {
            WuBuOSLandlockReport lrep;
            if (wubu_os_landlock_enforce(s->landlock_domain, &lrep) !=
                WUBU_OS_LANDLOCK_OK) {
                _exit(126);
            }
        }
        if (s->seccomp_policy &&
            wubu_os_seccomp_install(s->seccomp_policy) != WUBU_OS_SECCOMP_OK) {
            _exit(126);
        }
        char *const argv[] = { (char *)s->cfg.exec_interpreter,
                               (char *)"-c", (char *)cmd, NULL };
        (void)fcntl(interp_fd, F_SETFD, 0);
        fexecve(interp_fd, argv, envp);
        _exit(127);
    }

    (void)close(interp_fd);
    (void)setpgid(pid, pid);
    close(pfd[1]);

    pid_t pgid = pid;
    if (s->proc_group) {
        if (wubu_os_proc_group_enroll_task(s->proc_group,
                                           s->proc_group_task_id,
                                           (int32_t)pgid) !=
            WUBU_OS_PROC_GROUP_OK) {
            (void)kill(-pgid, SIGKILL);
            (void)waitpid(pid, NULL, 0);
            close(pfd[0]);
            return WUBU_OS_SHELL_ESTATE;
        }
    }
    char *capture = (char *)malloc(s->cfg.max_output_bytes);
    if (!capture) {
        shell_signal_group(s, pgid, SIGKILL);
        (void)waitpid(pid, NULL, 0);
        close(pfd[0]);
        if (s->proc_group) {
            (void)wubu_os_proc_group_release_task(s->proc_group,
                                                  s->proc_group_task_id);
        }
        return WUBU_OS_SHELL_ESTATE;
    }
    size_t cap = s->cfg.max_output_bytes;
    size_t cap_bytes = 0u;
    bool truncated = false;
    bool pipe_open = true;
    bool shell_done = false;
    int wstatus = 0;
    bool timed_out = false;
    bool cancelled = false;
    bool killed = false;
    uint64_t deadline = t0 + (uint64_t)s->cfg.timeout_ms * 1000ull;
    uint64_t drain_deadline = 0u;

    while (!shell_done || pipe_open) {
        if (!shell_done) {
            pid_t w = waitpid(pid, &wstatus, WNOHANG);
            if (w == pid) {
                shell_done = true;
                if (!killed) {
                    /* Owner exited: terminate background descendants so the
                     * output pipe closes and no orphan survives the command. */
                    shell_signal_group(s, pgid, SIGKILL);
                    killed = true;
                }
                drain_deadline = shell_now_us() + 500000ull;
            }
        }
        if (!shell_done) {
            if (__atomic_load_n(&s->cancel_requested, __ATOMIC_RELAXED)) {
                cancelled = true;
                if (!killed) {
                    shell_signal_group(s, pgid, SIGKILL);
                    killed = true;
                    drain_deadline = shell_now_us() + 500000ull;
                }
            } else if (shell_now_us() >= deadline) {
                timed_out = true;
                if (!killed) {
                    shell_signal_group(s, pgid, SIGKILL);
                    killed = true;
                    drain_deadline = shell_now_us() + 500000ull;
                }
            }
        }
        if (shell_done && pipe_open && drain_deadline != 0u &&
            shell_now_us() >= drain_deadline) {
            /* A descendant that escaped its process group still holds the
             * write end; stop draining rather than block the turn forever. */
            pipe_open = false;
        }
        if (pipe_open) {
            struct pollfd pfd_poll;
            pfd_poll.fd = pfd[0];
            pfd_poll.events = POLLIN;
            pfd_poll.revents = 0;
            int pr = poll(&pfd_poll, 1, (int)s->cfg.poll_slice_ms);
            if (pr > 0 && (pfd_poll.revents & (POLLIN | POLLHUP))) {
                char chunk[4096];
                ssize_t n = read(pfd[0], chunk, sizeof(chunk));
                if (n > 0) {
                    size_t take = (size_t)n;
                    if (cap_bytes + take > cap) {
                        take = cap - cap_bytes;
                        truncated = true;
                    }
                    if (take > 0u) {
                        memcpy(capture + cap_bytes, chunk, take);
                        cap_bytes += take;
                    }
                    if ((size_t)n > take) truncated = true;
                } else if (n == 0) {
                    pipe_open = false;
                } else if (errno != EINTR && errno != EAGAIN) {
                    pipe_open = false;
                }
            }
        } else if (!shell_done) {
            shell_sleep_us(1000u);
        }
        if (timed_out || cancelled) {
            /* Drain whatever is left, but bound the post-kill wait. */
            if (!shell_done) {
                pid_t w = waitpid(pid, &wstatus, WNOHANG);
                if (w == pid) shell_done = true;
            }
            if (!pipe_open || shell_done) {
                if (pipe_open) {
                    /* close read end after we stopped caring */
                    pipe_open = false;
                }
            }
        }
    }
    if (!shell_done) {
        (void)waitpid(pid, &wstatus, 0);
    }
    close(pfd[0]);

    bool leftover = false;
    uint64_t orphans = shell_reap_group(s, pgid, pid, &leftover);
    if (s->proc_group) {
        (void)wubu_os_proc_group_release_task(s->proc_group,
                                              s->proc_group_task_id);
    }
    s->stats.orphan_reaped += orphans;
    if (leftover) s->stats.orphan_process_count++;

    struct rusage ru1;
    memset(&ru1, 0, sizeof(ru1));
    (void)getrusage(RUSAGE_CHILDREN, &ru1);
    uint64_t cpu_us = shell_rusage_cpu_us(&ru1) - shell_rusage_cpu_us(&ru0);

    int exit_code = 0;
    int term_signal = 0;
    if (WIFEXITED(wstatus)) {
        exit_code = WEXITSTATUS(wstatus);
    } else if (WIFSIGNALED(wstatus)) {
        term_signal = WTERMSIG(wstatus);
        exit_code = 128 + term_signal;
    }
    if (timed_out) exit_code = 124;
    if (cancelled) exit_code = 130;

    out->timed_out = timed_out;
    out->cancelled = cancelled;
    out->exit_code = exit_code;
    out->term_signal = term_signal;
    out->background = false;
    out->output_bytes = (uint32_t)cap_bytes;
    out->output_truncated = truncated;
    out->duration_us = shell_now_us() - t0;
    out->cpu_us = cpu_us;
    out->max_rss_kb = (uint64_t)ru1.ru_maxrss;
    out->orphan_reaped = orphans;
    size_t preview = cap_bytes;
    if (preview >= sizeof(out->output)) preview = sizeof(out->output) - 1u;
    memcpy(out->output, capture, preview);
    out->output[preview] = '\0';

    /* Complete artifact capture (bounded by max_output_bytes). */
    char artifact[WUBU_OS_SHELL_PATH_MAX];
    char leaf[64];
    snprintf(leaf, sizeof(leaf), "%llu.out", (unsigned long long)(s->seq + 1u));
    if (shell_join_path(artifact, sizeof(artifact), s->artifact_dir, leaf)) {
        int afd = open(artifact, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (afd >= 0) {
            if (cap_bytes > 0u) (void)shell_write_all(afd, capture, cap_bytes);
            close(afd);
            snprintf(out->artifact_path, sizeof(out->artifact_path), "%s", artifact);
        } else {
            out->artifact_path[0] = '\0';
        }
    } else {
        out->artifact_path[0] = '\0';
    }
    free(capture);
    return WUBU_OS_SHELL_OK;
}

/* ------------------------------------------------------------------------- */
/* Session open / close / run / replay                                       */
/* ------------------------------------------------------------------------- */

static int shell_resolve_dir(const char *path, char *out, size_t cap, bool create)
{
    if (create && shell_mkdir_p(path, 0755) != 0) return WUBU_OS_SHELL_ESTATE;
    char resolved[PATH_MAX];
    if (realpath(path, resolved) == NULL) return WUBU_OS_SHELL_ESTATE;
    if (strlen(resolved) >= cap) return WUBU_OS_SHELL_EINVAL;
    snprintf(out, cap, "%s", resolved);
    return WUBU_OS_SHELL_OK;
}

static int shell_cwd_abs_from_rel(WuBuOSShellSession *s)
{
    int n;
    if (strcmp(s->cwd_rel, ".") == 0 || s->cwd_rel[0] == '\0') {
        n = snprintf(s->cwd_abs, sizeof(s->cwd_abs), "%s", s->root_real);
    } else {
        n = snprintf(s->cwd_abs, sizeof(s->cwd_abs), "%s/%s",
                     s->root_real, s->cwd_rel);
    }
    if (n < 0 || (size_t)n >= sizeof(s->cwd_abs)) return WUBU_OS_SHELL_EINVAL;
    if (!shell_path_within(s->root_real, s->cwd_abs) ||
        shell_path_within(s->state_real, s->cwd_abs)) {
        return WUBU_OS_SHELL_EDENIED;
    }
    return WUBU_OS_SHELL_OK;
}

int wubu_os_shell_session_open(WuBuOSShellSession *session,
                               const WuBuOSShellConfig *cfg)
{
    if (!session || !cfg) return WUBU_OS_SHELL_EINVAL;
    int vrc = wubu_os_shell_validate_config(cfg);
    if (vrc != WUBU_OS_SHELL_OK) return vrc;

    memset(session, 0, sizeof(*session));
    session->cfg = *cfg;
    session->journal_fd = -1;
    session->telemetry_fd = -1;
    __atomic_store_n(&session->cancel_requested, 0, __ATOMIC_RELAXED);

    int rc = shell_resolve_dir(cfg->sandbox_root, session->root_real,
                               sizeof(session->root_real), true);
    if (rc != WUBU_OS_SHELL_OK) return rc;
    rc = shell_resolve_dir(cfg->state_dir, session->state_real,
                           sizeof(session->state_real), true);
    if (rc != WUBU_OS_SHELL_OK) return rc;
    if (shell_path_within(session->root_real, session->state_real)) {
        /* Host-owned state is outside the command sandbox by construction. */
        return WUBU_OS_SHELL_EINVAL;
    }
    (void)chmod(session->state_real, 0700);

    if (!shell_join_path(session->session_dir, sizeof(session->session_dir),
                         session->state_real, cfg->session_id)) {
        return WUBU_OS_SHELL_EINVAL;
    }
    if (shell_mkdir_p(session->session_dir, 0700) != 0) return WUBU_OS_SHELL_ESTATE;
    if (!shell_join_path(session->journal_path, sizeof(session->journal_path),
                         session->session_dir, "session.ndjson")) {
        return WUBU_OS_SHELL_EINVAL;
    }
    if (!shell_join_path(session->telemetry_path, sizeof(session->telemetry_path),
                         session->session_dir, "telemetry.ndjson")) {
        return WUBU_OS_SHELL_EINVAL;
    }
    if (!shell_join_path(session->artifact_dir, sizeof(session->artifact_dir),
                         session->session_dir, "artifacts")) {
        return WUBU_OS_SHELL_EINVAL;
    }
    if (shell_mkdir_p(session->artifact_dir, 0700) != 0) return WUBU_OS_SHELL_ESTATE;
    if (!shell_join_path(session->exec_path_dir, sizeof(session->exec_path_dir),
                         session->session_dir, "exec-path")) {
        return WUBU_OS_SHELL_EINVAL;
    }
    session->exec_allow = NULL;
    session->exec_path_ready = false;

    /* Become a child subreaper so background descendants reparent to us. */
    (void)prctl(PR_SET_CHILD_SUBREAPER, 1);

    snprintf(session->cwd_rel, sizeof(session->cwd_rel), ".");
    rc = shell_cwd_abs_from_rel(session);
    if (rc != WUBU_OS_SHELL_OK) return rc;

    /* Recover the committed journal prefix; reject corruption. */
    uint64_t seed = shell_state_seed(cfg->session_id, session->root_real);
    ShellScanReport scan;
    rc = shell_scan_journal(session->journal_path, seed, &scan);
    if (rc != WUBU_OS_SHELL_OK) return rc;
    if (scan.corruption) return WUBU_OS_SHELL_ECORRUPT;

    if (scan.torn_bytes > 0u) {
        int tfd = open(session->journal_path, O_WRONLY);
        if (tfd < 0) return WUBU_OS_SHELL_ESTATE;
        if (ftruncate(tfd, (off_t)scan.truncate_to) != 0) {
            close(tfd);
            return WUBU_OS_SHELL_ESTATE;
        }
        close(tfd);
        session->recover_rolled_back = 1u;
        session->recover_torn_bytes = scan.torn_bytes;
    }
    session->seq = scan.last_seq;
    session->state_hash = scan.state_hash;
    session->journal_records = scan.records;
    snprintf(session->cwd_rel, sizeof(session->cwd_rel), "%s", scan.cwd);
    session->recovered = (scan.records > 0u || scan.torn_bytes > 0u);
    rc = shell_cwd_abs_from_rel(session);
    if (rc != WUBU_OS_SHELL_OK) return rc;

    session->journal_fd = open(session->journal_path,
                               O_WRONLY | O_CREAT | O_APPEND, 0600);
    if (session->journal_fd < 0) return WUBU_OS_SHELL_ESTATE;
    if (cfg->telemetry_enabled) {
        session->telemetry_fd = open(session->telemetry_path,
                                     O_WRONLY | O_CREAT | O_APPEND, 0600);
        if (session->telemetry_fd < 0) {
            close(session->journal_fd);
            session->journal_fd = -1;
            return WUBU_OS_SHELL_ESTATE;
        }
    }
    session->journal_bytes = 0u;
    session->stats.journal_records = session->journal_records;
    session->stats.state_hash = session->state_hash;
    if (cfg->exec_interpreter[0] == '/') {
        rc = shell_init_implicit_exec(session);
        if (rc != WUBU_OS_SHELL_OK) {
            if (session->telemetry_fd >= 0) {
                close(session->telemetry_fd);
                session->telemetry_fd = -1;
            }
            close(session->journal_fd);
            session->journal_fd = -1;
            return rc;
        }
    }
    session->ready = true;
    return WUBU_OS_SHELL_OK;
}

int wubu_os_shell_session_attach_exec_allow(WuBuOSShellSession *session,
                                            WuBuOSExecAllow *exec_allow)
{
    if (!session || !session->ready) return WUBU_OS_SHELL_ESTATE;
    session->exec_allow = exec_allow;
    session->exec_path_ready = false;
    if (!exec_allow) return WUBU_OS_SHELL_OK;
    return shell_exec_path_rebuild(session);
}

int wubu_os_shell_session_attach_seccomp(WuBuOSShellSession *session,
                                         const WuBuOSSeccompPolicy *policy)
{
    if (!session || !session->ready) return WUBU_OS_SHELL_ESTATE;
    session->seccomp_policy = policy;
    return WUBU_OS_SHELL_OK;
}

int wubu_os_shell_session_attach_landlock(WuBuOSShellSession *session,
                                          WuBuOSLandlockDomain *domain)
{
    if (!session || !session->ready) return WUBU_OS_SHELL_ESTATE;
    session->landlock_domain = domain;
    return WUBU_OS_SHELL_OK;
}

int wubu_os_shell_session_attach_proc_group(WuBuOSShellSession *session,
                                            WuBuOSProcGroup *group,
                                            uint64_t task_id)
{
    if (!session || !session->ready) return WUBU_OS_SHELL_ESTATE;
    session->proc_group = group;
    session->proc_group_task_id = task_id;
    return WUBU_OS_SHELL_OK;
}

int wubu_os_shell_session_attach_taint(WuBuOSShellSession *session,
                                       WuBuOSTaintLog *log,
                                       const char *task_id)
{
    if (!session || !session->ready) return WUBU_OS_SHELL_ESTATE;
    if (!log) {
        session->taint_log = NULL;
        memset(session->taint_task_id, 0, sizeof(session->taint_task_id));
        return WUBU_OS_SHELL_OK;
    }
    if (!log->ready || !task_id || task_id[0] == '\0') {
        return WUBU_OS_SHELL_EINVAL;
    }
    if (strlen(task_id) >= sizeof(session->taint_task_id)) {
        return WUBU_OS_SHELL_EINVAL;
    }
    session->taint_log = log;
    memset(session->taint_task_id, 0, sizeof(session->taint_task_id));
    snprintf(session->taint_task_id, sizeof(session->taint_task_id), "%s",
             task_id);
    return WUBU_OS_SHELL_OK;
}

int wubu_os_shell_session_attach_approval(WuBuOSShellSession *session,
                                          WuBuOSApprovalEngine *engine,
                                          const WuBuOSShellApprovalConfig *cfg)
{
    if (!session || !session->ready) return WUBU_OS_SHELL_ESTATE;
    if (!engine) {
        session->approval_engine = NULL;
        memset(&session->approval_cfg, 0, sizeof(session->approval_cfg));
        return WUBU_OS_SHELL_OK;
    }
    if (!cfg || !engine->ready || cfg->effect_kind == 0u ||
        !cfg->classify || !cfg->lookup) {
        return WUBU_OS_SHELL_EINVAL;
    }
    if (!memchr(cfg->approver, '\0', WUBU_OS_APPROVAL_NAME_MAX)) {
        return WUBU_OS_SHELL_EINVAL;
    }
    if (cfg->require_approver && cfg->approver[0] == '\0') {
        return WUBU_OS_SHELL_EINVAL;
    }
    session->approval_engine = engine;
    session->approval_cfg = *cfg;
    return WUBU_OS_SHELL_OK;
}

int wubu_os_shell_session_cancel(WuBuOSShellSession *session)
{
    if (!session) return WUBU_OS_SHELL_EINVAL;
    __atomic_store_n(&session->cancel_requested, 1, __ATOMIC_RELAXED);
    return WUBU_OS_SHELL_OK;
}

int wubu_os_shell_session_close(WuBuOSShellSession *session)
{
    if (!session) return WUBU_OS_SHELL_EINVAL;
    if (session->journal_fd >= 0) {
        (void)fsync(session->journal_fd);
        close(session->journal_fd);
        session->journal_fd = -1;
    }
    if (session->telemetry_fd >= 0) {
        (void)fsync(session->telemetry_fd);
        close(session->telemetry_fd);
        session->telemetry_fd = -1;
    }
    if (session->implicit_exec_ready) {
        wubu_os_exec_allow_destroy(&session->implicit_exec);
        session->implicit_exec_ready = false;
    }
    session->exec_allow = NULL;
    session->seccomp_policy = NULL;
    session->landlock_domain = NULL;
    session->proc_group = NULL;
    session->proc_group_task_id = 0u;
    session->taint_log = NULL;
    memset(session->taint_task_id, 0, sizeof(session->taint_task_id));
    session->approval_engine = NULL;
    memset(&session->approval_cfg, 0, sizeof(session->approval_cfg));
    session->exec_path_ready = false;
    session->ready = false;
    return WUBU_OS_SHELL_OK;
}

/* ------------------------------------------------------------------------- */
/* Pre-effect gates: taint + effect-bound approval                           */
/* ------------------------------------------------------------------------- */

static void shell_put_u32_le(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static size_t shell_canonical_field_size(const char *s)
{
    return 4u + (s ? strlen(s) : 0u);
}

static uint8_t *shell_canonical_put(uint8_t *p, const char *s)
{
    size_t n = s ? strlen(s) : 0u;
    shell_put_u32_le(p, (uint32_t)n);
    if (n > 0u) memcpy(p + 4u, s, n);
    return p + 4u + n;
}

static size_t shell_taint_args_required(const WuBuOSShellSession *s,
                                        const char *command)
{
    return 4u + shell_canonical_field_size(command) +
           shell_canonical_field_size(s->cwd_abs) +
           shell_canonical_field_size(s->cfg.exec_interpreter) +
           shell_canonical_field_size(s->taint_task_id);
}

static void shell_taint_args_write(const WuBuOSShellSession *s,
                                   const char *command, uint8_t *buf)
{
    memcpy(buf, "WBSH", 4u);
    uint8_t *p = buf + 4u;
    p = shell_canonical_put(p, command);
    p = shell_canonical_put(p, s->cwd_abs);
    p = shell_canonical_put(p, s->cfg.exec_interpreter);
    p = shell_canonical_put(p, s->taint_task_id);
}

int wubu_os_shell_next_effect_id(const WuBuOSShellSession *session,
                                 char *buf, size_t cap)
{
    if (!session || !buf || cap == 0u) return WUBU_OS_SHELL_EINVAL;
    if (!session->ready) return WUBU_OS_SHELL_ESTATE;
    int n = snprintf(buf, cap, "shell-%llu",
                     (unsigned long long)(session->seq + 1u));
    if (n < 0 || (size_t)n >= cap) return WUBU_OS_SHELL_EFULL;
    if (session->taint_log &&
        (size_t)n > session->taint_log->cfg.max_effect_id_bytes) {
        return WUBU_OS_SHELL_ETAINT;
    }
    return WUBU_OS_SHELL_OK;
}

int wubu_os_shell_serialize_taint_args(const WuBuOSShellSession *session,
                                       const char *command,
                                       void *buf, size_t cap, size_t *out_len)
{
    if (!session || !command) return WUBU_OS_SHELL_EINVAL;
    if (!session->ready) return WUBU_OS_SHELL_ESTATE;
    if (!session->taint_log) return WUBU_OS_SHELL_EINVAL;
    size_t need = shell_taint_args_required(session, command);
    if (out_len) *out_len = need;
    if (!buf || cap < need) return WUBU_OS_SHELL_EFULL;
    if (need > session->taint_log->cfg.max_args_bytes) {
        return WUBU_OS_SHELL_ETAINT;
    }
    shell_taint_args_write(session, command, (uint8_t *)buf);
    return WUBU_OS_SHELL_OK;
}

int wubu_os_shell_build_effect(const WuBuOSShellSession *session,
                               const WuBuOSShellApprovalConfig *cfg,
                               const char *command,
                               WuBuOSApprovalEffect *out)
{
    if (!session || !cfg || !command || !out) return WUBU_OS_SHELL_EINVAL;
    if (!session->ready) return WUBU_OS_SHELL_ESTATE;
    if (cfg->effect_kind == 0u) return WUBU_OS_SHELL_EINVAL;

    memset(out, 0, sizeof(*out));
    out->kind = cfg->effect_kind;
    out->target_kind = cfg->target_kind;
    const char *interp = session->cfg.exec_interpreter;
    const char *base = strrchr(interp, '/');
    base = (base && base[1] != '\0') ? base + 1 : interp;
    if (base[0] == '\0') base = "shell";
    (void)snprintf(out->target, sizeof(out->target), "%.*s",
                   (int)(sizeof(out->target) - 1u), base);

    static const uint8_t magic[8] = {'W', 'B', 'S', 'H', 'E', 'F', 'F', 'X'};
    ShellSha256 ctx;
    shell_sha256_init(&ctx);
    shell_sha256_update(&ctx, magic, sizeof(magic));
    char lenbuf[4];
    const char *fields[4];
    fields[0] = command;
    fields[1] = session->cwd_abs;
    fields[2] = interp;
    fields[3] = session->taint_task_id;
    for (size_t i = 0u; i < 4u; i++) {
        size_t n = fields[i] ? strlen(fields[i]) : 0u;
        shell_put_u32_le((uint8_t *)lenbuf, (uint32_t)n);
        shell_sha256_update(&ctx, lenbuf, sizeof(lenbuf));
        shell_sha256_update(&ctx, fields[i], n);
    }
    shell_sha256_final(&ctx, out->payload_digest);
    uint64_t effect_id = 0u;
    for (size_t i = 0u; i < 8u; i++) {
        effect_id = (effect_id << 8) | (uint64_t)out->payload_digest[i];
    }
    out->effect_id = (effect_id == 0u) ? 1u : effect_id;
    return WUBU_OS_SHELL_OK;
}

static int shell_gate_deny(WuBuOSShellSession *s, WuBuOSShellResult *out,
                           ShellTelemetry *tmpl, const char *action, bool taint)
{
    out->policy = 1;
    out->denied = true;
    out->escape_attempt = false;
    out->exit_code = 126;
    out->duration_us = 0u;
    tmpl->action = action;
    uint64_t seq = 0u;
    int crc = shell_commit_action(s, s->cwd_rel, tmpl->cmd_redacted, 1, false,
                                  126, 0, false, false, 0u, tmpl, &seq);
    out->seq = seq;
    s->stats.commands++;
    s->stats.denied++;
    if (taint) {
        s->stats.taint_denied++;
    } else {
        s->stats.approval_denied++;
    }
    if (crc != WUBU_OS_SHELL_OK) return crc;
    return taint ? WUBU_OS_SHELL_ETAINT : WUBU_OS_SHELL_EAPPROVAL;
}

static int shell_taint_precheck(WuBuOSShellSession *s, const char *command,
                                WuBuOSShellResult *out, ShellTelemetry *tmpl)
{
    char effect_id[64];
    if (wubu_os_shell_next_effect_id(s, effect_id, sizeof(effect_id)) !=
        WUBU_OS_SHELL_OK) {
        return shell_gate_deny(s, out, tmpl, "deny_taint", true);
    }
    size_t args_len = 0u;
    if (wubu_os_shell_serialize_taint_args(s, command, NULL, 0u, &args_len) !=
        WUBU_OS_SHELL_EFULL) {
        return shell_gate_deny(s, out, tmpl, "deny_taint", true);
    }
    uint8_t *args = (uint8_t *)malloc(args_len);
    if (!args) {
        return shell_gate_deny(s, out, tmpl, "deny_taint", true);
    }
    if (wubu_os_shell_serialize_taint_args(s, command, args, args_len,
                                           &args_len) != WUBU_OS_SHELL_OK) {
        free(args);
        return shell_gate_deny(s, out, tmpl, "deny_taint", true);
    }
    WuBuOSTaintEffect eff;
    memset(&eff, 0, sizeof(eff));
    eff.task_id = s->taint_task_id;
    eff.effect_id = effect_id;
    eff.effect_kind = WUBU_OS_SHELL_TAINT_EFFECT_KIND;
    eff.args = args;
    eff.args_len = args_len;

    WuBuOSTaintGateResult gres;
    int grc = wubu_os_taint_gate(s->taint_log, &eff, &gres);
    free(args);
    s->stats.taint_checked++;
    if (grc != WUBU_OS_OK || gres.decision != WUBU_OS_TAINT_DECISION_ALLOW) {
        return shell_gate_deny(s, out, tmpl, "deny_taint", true);
    }
    return WUBU_OS_SHELL_OK;
}

static bool shell_approval_cfg_matches(const WuBuOSShellApprovalConfig *ac,
                                       const WuBuOSApproval *ap)
{
    if (ac->require_approver &&
        strncmp(ap->approver, ac->approver, WUBU_OS_APPROVAL_NAME_MAX) != 0) {
        return false;
    }
    if (ac->require_policy_digest &&
        memcmp(ap->policy_digest, ac->policy_digest,
               WUBU_OS_APPROVAL_SHA256_BYTES) != 0) {
        return false;
    }
    if (ac->max_validity_window > 0u) {
        if (ap->expires_at <= ap->issued_at ||
            (ap->expires_at - ap->issued_at) > ac->max_validity_window) {
            return false;
        }
    }
    return true;
}

static int shell_approval_precheck(WuBuOSShellSession *s, const char *command,
                                   WuBuOSShellResult *out,
                                   ShellTelemetry *tmpl)
{
    const WuBuOSShellApprovalConfig *ac = &s->approval_cfg;
    if (!ac->classify) return WUBU_OS_SHELL_OK;
    if (!ac->classify(ac->classify_ctx, command, s->cwd_abs,
                      s->cfg.exec_interpreter)) {
        return WUBU_OS_SHELL_OK;
    }
    s->stats.approval_checked++;

    WuBuOSApprovalEffect eff;
    if (wubu_os_shell_build_effect(s, ac, command, &eff) != WUBU_OS_SHELL_OK) {
        return shell_gate_deny(s, out, tmpl, "deny_approval", false);
    }
    WuBuOSApproval approval;
    memset(&approval, 0, sizeof(approval));
    uint64_t now = 0u;
    int lrc = ac->lookup ? ac->lookup(ac->lookup_ctx, &eff, &approval, &now)
                         : -1;
    if (lrc != 0) {
        memset(&approval, 0, sizeof(approval));
    } else if (!wubu_os_approval_is_missing(&approval) &&
               !shell_approval_cfg_matches(ac, &approval)) {
        return shell_gate_deny(s, out, tmpl, "deny_approval", false);
    }

    WuBuOSApprovalDecision dec;
    memset(&dec, 0, sizeof(dec));
    int arc = wubu_os_approval_commit(s->approval_engine, &eff, &approval,
                                      now, NULL, NULL, &dec);
    if (arc != WUBU_OS_APPROVAL_OK) {
        return shell_gate_deny(s, out, tmpl, "deny_approval", false);
    }
    return WUBU_OS_SHELL_OK;
}

int wubu_os_shell_session_run(WuBuOSShellSession *session, const char *command,
                              WuBuOSShellResult *out)
{
    if (!session || !command || !out) return WUBU_OS_SHELL_EINVAL;
    if (!session->ready) return WUBU_OS_SHELL_ESTATE;
    memset(out, 0, sizeof(*out));
    __atomic_store_n(&session->cancel_requested, 0, __ATOMIC_RELAXED);

    if (session->seq >= session->cfg.max_commands) {
        out->denied = true;
        out->policy = 1;
        return WUBU_OS_SHELL_EFULL;
    }

    char redacted[WUBU_OS_SHELL_CMD_MAX];
    shell_redact_command(command, redacted, sizeof(redacted));

    ShellPolicyVerdict verdict;
    shell_policy_eval(session, command, &verdict);

    ShellTelemetry tmpl;
    memset(&tmpl, 0, sizeof(tmpl));
    tmpl.action = "exec";
    tmpl.cmd_redacted = redacted;
    tmpl.cpu_us = 0u;
    tmpl.max_rss_kb = 0u;
    tmpl.output_bytes = 0u;

    if (verdict.denied) {
        out->policy = 1;
        out->denied = true;
        out->escape_attempt = verdict.escape;
        out->exit_code = 126;
        out->duration_us = 0u;
        tmpl.action = verdict.escape ? "deny_escape" : "deny_policy";
        uint64_t seq = 0u;
        int crc = shell_commit_action(session, session->cwd_rel, redacted, 1,
                                      verdict.escape, 126, 0, false, false, 0u,
                                      &tmpl, &seq);
        out->seq = seq;
        session->stats.commands++;
        session->stats.denied++;
        if (verdict.escape) session->stats.sandbox_escapes++;
        return (crc == WUBU_OS_SHELL_OK) ? WUBU_OS_SHELL_EDENIED : crc;
    }

    /* Persistent `cd` builtin (single segment, no compound operators). */
    ShellTokens tokens;
    shell_tokenize(command, &tokens);
    bool is_cd = false;
    if (tokens.count >= 1u && tokens.kind[0] == SHELL_TOK_WORD &&
        strcmp(tokens.word[0], "cd") == 0 && !tokens.has_compound &&
        !tokens.has_background && !tokens.has_redirect && tokens.count <= 2u) {
        is_cd = true;
    }

    if (is_cd) {
        const char *target = (tokens.count == 2u) ? tokens.word[1] : ".";
        char resolved[WUBU_OS_SHELL_PATH_MAX];
        char normalized[WUBU_OS_SHELL_PATH_MAX];
        bool escape = false;
        if (strcmp(target, "-") == 0 || target[0] == '~' ||
            !shell_lexical_join(session->cwd_abs, target, normalized,
                                sizeof(normalized)) ||
            !shell_path_within(session->root_real, normalized) ||
            shell_path_within(session->state_real, normalized)) {
            escape = true;
        }
        if (!escape && realpath(normalized, resolved) != NULL) {
            if (!shell_path_within(session->root_real, resolved) ||
                shell_path_within(session->state_real, resolved)) {
                escape = true;
            } else {
                snprintf(normalized, sizeof(normalized), "%s", resolved);
            }
        }
        if (escape) {
            out->policy = 1;
            out->denied = true;
            out->escape_attempt = true;
            out->exit_code = 126;
            tmpl.action = "deny_escape";
            uint64_t seq = 0u;
            int crc = shell_commit_action(session, session->cwd_rel, redacted, 1,
                                          true, 126, 0, false, false, 0u, &tmpl,
                                          &seq);
            out->seq = seq;
            session->stats.commands++;
            session->stats.denied++;
            session->stats.sandbox_escapes++;
            return (crc == WUBU_OS_SHELL_OK) ? WUBU_OS_SHELL_EDENIED : crc;
        }
        const char *rel = normalized + strlen(session->root_real);
        if (rel[0] == '/') rel++;
        char newcwd[WUBU_OS_SHELL_PATH_MAX];
        snprintf(newcwd, sizeof(newcwd), "%s", rel[0] ? rel : ".");
        uint64_t seq = 0u;
        tmpl.action = "cd";
        int crc = shell_commit_action(session, newcwd, redacted, 0, false, 0, 0,
                                      false, false, 0u, &tmpl, &seq);
        if (crc != WUBU_OS_SHELL_OK) return crc;
        snprintf(session->cwd_rel, sizeof(session->cwd_rel), "%s", newcwd);
        int rc2 = shell_cwd_abs_from_rel(session);
        if (rc2 != WUBU_OS_SHELL_OK) return rc2;
        out->seq = seq;
        out->policy = 0;
        out->exit_code = 0;
        out->duration_us = 0u;
        session->stats.commands++;
        session->stats.allowed++;
        return WUBU_OS_SHELL_OK;
    }

    /* Every launch is authorized by the exec-allow module.  An attached
     * policy confines command-position paths and the interpreter.  Without an
     * attached policy the default is fail closed; the legacy unconfined host
     * PATH compatibility path is only reachable when the caller explicitly
     * opts in via cfg.allow_unconfined_exec (documented as not confined). */
    WuBuOSExecAllow *policy = session->exec_allow;
    bool unconfined_legacy = (policy == NULL &&
                              session->cfg.allow_unconfined_exec);
    if (unconfined_legacy && session->implicit_exec_ready) {
        policy = &session->implicit_exec;
    }
    char exec_reason[128];
    exec_reason[0] = '\0';
    bool exec_ok = true;
    if (policy == NULL) {
        exec_ok = false;
        snprintf(exec_reason, sizeof(exec_reason),
                 unconfined_legacy
                     ? "no executable allow policy"
                     : "no executable allow policy attached (fail closed)");
    }
    if (exec_ok && session->exec_allow &&
        !shell_exec_allow_validate(session, command, exec_reason,
                                   sizeof(exec_reason))) {
        exec_ok = false;
    }
    if (exec_ok && session->exec_allow && !session->exec_path_ready) {
        exec_ok = false;
        snprintf(exec_reason, sizeof(exec_reason),
                 "exec allow path view unavailable");
    }
    int interp_fd = -1;
    WuBuOSExecAllowDecision idec;
    if (exec_ok) {
        const char *interp = (policy == &session->implicit_exec)
            ? session->implicit_interpreter : session->cfg.exec_interpreter;
        int irc = wubu_os_exec_allow_authorize_fd(policy, interp, &idec,
                                                  &interp_fd);
        if (irc != WUBU_OS_EXEC_ALLOW_OK) {
            exec_ok = false;
            snprintf(exec_reason, sizeof(exec_reason),
                     "interpreter not allowed: %.80s", idec.reason);
        }
    }
    if (!exec_ok) {
        out->policy = 1;
        out->denied = true;
        out->escape_attempt = false;
        out->exit_code = 126;
        out->duration_us = 0u;
        tmpl.action = "deny_exec_allow";
        uint64_t seq = 0u;
        int crc = shell_commit_action(session, session->cwd_rel, redacted, 1,
                                      false, 126, 0, false, false, 0u, &tmpl,
                                      &seq);
        out->seq = seq;
        session->stats.commands++;
        session->stats.denied++;
        session->stats.exec_denied++;
        return (crc == WUBU_OS_SHELL_OK) ? WUBU_OS_SHELL_EDENIED : crc;
    }

    /* Pre-effect gates: taint then effect-bound approval.  Both are opt-in;
     * with neither attached the historical path below is unchanged.  Any
     * denial closes the authorized interpreter fd and never launches. */
    if (session->taint_log) {
        int trc = shell_taint_precheck(session, command, out, &tmpl);
        if (trc != WUBU_OS_SHELL_OK) {
            (void)close(interp_fd);
            return trc;
        }
    }
    if (session->approval_engine) {
        int arc = shell_approval_precheck(session, command, out, &tmpl);
        if (arc != WUBU_OS_SHELL_OK) {
            (void)close(interp_fd);
            return arc;
        }
    }

    /* Execute the validated command through the authorized interpreter fd. */
    int exec_rc = shell_exec_command(session, command, out, interp_fd);
    if (exec_rc != WUBU_OS_SHELL_OK) return exec_rc;

    out->policy = 0;
    out->denied = false;
    out->escape_attempt = false;
    out->seq = session->seq + 1u;
    session->stats.commands++;
    session->stats.allowed++;
    session->stats.output_bytes += out->output_bytes;
    session->stats.cpu_us += out->cpu_us;
    if (out->max_rss_kb > session->stats.max_rss_kb) {
        session->stats.max_rss_kb = out->max_rss_kb;
    }
    if (out->timed_out) session->stats.timeouts++;
    if (out->cancelled) session->stats.cancellations++;

    tmpl.action = out->timed_out ? "timeout" : (out->cancelled ? "cancel" : "exec");
    tmpl.cpu_us = out->cpu_us;
    tmpl.max_rss_kb = out->max_rss_kb;
    tmpl.output_bytes = out->output_bytes;
    int crc = shell_commit_action(session, session->cwd_rel, redacted, 0, false,
                                  out->exit_code, out->term_signal,
                                  out->timed_out, out->cancelled,
                                  out->duration_us, &tmpl, &out->seq);
    if (crc != WUBU_OS_SHELL_OK) return crc;
    if (out->timed_out) return WUBU_OS_SHELL_ETIMEOUT;
    if (out->cancelled) return WUBU_OS_SHELL_ECANCEL;
    return WUBU_OS_SHELL_OK;
}

int wubu_os_shell_session_replay(const WuBuOSShellSession *session,
                                 WuBuOSShellReplayReport *out)
{
    if (!session || !out) return WUBU_OS_SHELL_EINVAL;
    memset(out, 0, sizeof(*out));
    uint64_t seed = shell_state_seed(session->cfg.session_id, session->root_real);
    ShellScanReport scan;
    int rc = shell_scan_journal(session->journal_path, seed, &scan);
    if (rc != WUBU_OS_SHELL_OK) return rc;
    out->records = scan.records;
    out->last_seq = scan.last_seq;
    out->state_hash = scan.state_hash;
    out->torn_tail_bytes = scan.torn_bytes;
    out->corruption_detected = scan.corruption;
    snprintf(out->cwd_rel, sizeof(out->cwd_rel), "%s", scan.cwd);
    if (scan.corruption) {
        out->ok = false;
        out->mismatches = 1u;
        return WUBU_OS_SHELL_ECORRUPT;
    }
    out->ok = (scan.last_seq == session->seq) &&
              (scan.state_hash == session->state_hash) &&
              (strcmp(scan.cwd, session->cwd_rel) == 0);
    out->mismatches = out->ok ? 0u : 1u;
    return WUBU_OS_SHELL_OK;
}

void wubu_os_shell_stats(const WuBuOSShellSession *session, WuBuOSShellStats *out)
{
    if (!session || !out) return;
    *out = session->stats;
    out->journal_records = session->journal_records;
    out->journal_bytes = session->journal_bytes;
    out->telemetry_events = session->telemetry_events;
    out->telemetry_bytes = session->telemetry_bytes;
    out->state_hash = session->state_hash;
}

const char *wubu_os_shell_policy_name(int policy)
{
    return (policy == 0) ? "allow" : "deny";
}
