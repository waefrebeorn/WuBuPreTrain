/*
 * wubu_os_env_sanitize.c -- Child environment sanitization for WuBuOS.
 *
 * See include/wubu_os_env_sanitize.h and docs/WUBUOS_ENV_SANITIZE.md.
 */
#include "wubu_os_env_sanitize.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

extern char **environ;

/* ==========================================================================
 * String helpers
 * ========================================================================== */

static char ascii_lower(char c)
{
    if (c >= 'A' && c <= 'Z') return (char)(c - 'A' + 'a');
    return c;
}

static bool ci_equal(const char *a, const char *b)
{
    if (!a || !b) return false;
    while (*a && *b) {
        if (ascii_lower(*a) != ascii_lower(*b)) return false;
        a++;
        b++;
    }
    return *a == '\0' && *b == '\0';
}

static bool ci_prefix(const char *s, const char *prefix)
{
    if (!s || !prefix) return false;
    while (*prefix) {
        if (ascii_lower(*s) != ascii_lower(*prefix)) return false;
        s++;
        prefix++;
    }
    return true;
}

static bool ci_suffix(const char *s, const char *suffix)
{
    if (!s || !suffix) return false;
    size_t slen = strlen(s);
    size_t nlen = strlen(suffix);
    if (nlen > slen) return false;
    s += slen - nlen;
    return ci_equal(s, suffix);
}

static bool ci_contains(const char *s, const char *needle)
{
    if (!s || !needle) return false;
    size_t nlen = strlen(needle);
    if (nlen == 0) return true;
    for (const char *p = s; *p; p++) {
        size_t i = 0;
        while (i < nlen && p[i] &&
               ascii_lower(p[i]) == ascii_lower(needle[i])) {
            i++;
        }
        if (i == nlen) return true;
    }
    return false;
}

static bool cs_prefix(const char *s, const char *prefix)
{
    if (!s || !prefix) return false;
    return strncmp(s, prefix, strlen(prefix)) == 0;
}

static bool cs_equal(const char *a, const char *b)
{
    if (!a || !b) return false;
    return strcmp(a, b) == 0;
}

static size_t bounded_len(const char *s, size_t cap)
{
    size_t n = 0u;
    if (!s) return 0u;
    while (n < cap && s[n] != '\0') n++;
    return n;
}

/* ==========================================================================
 * Forbidden-name classification
 * ========================================================================== */

bool wubu_os_env_name_is_loader(const char *name)
{
    if (!name) return true;
    if (name[0] == '\0') return false;
    if (cs_prefix(name, "LD_") || cs_prefix(name, "DYLD_") ||
        cs_prefix(name, "_RLD_") || cs_prefix(name, "BASH_FUNC_")) {
        return true;
    }
    static const char *const exact[] = {
        "GLIBC_TUNABLES", "GCONV_PATH", "MALLOC_TRACE", "LOCPATH",
        "NLSPATH", "LOCALDOMAIN", "HOSTALIASES", "RES_OPTIONS", "NIS_PATH",
        "BASH_ENV", "ENV", "CDPATH", "GLOBIGNORE", "PROMPT_COMMAND", "IFS",
        "SHELLOPTS", "BASHOPTS",
        "PYTHONPATH", "PYTHONSTARTUP", "PYTHONHOME",
        "NODE_OPTIONS", "NODE_PATH", "NODE_REPL_EXTERNAL_MODULE",
        "PERL5OPT", "PERL5LIB", "PERLLIB",
        "RUBYOPT", "RUBYLIB", "GEM_HOME", "GEM_PATH",
        "JAVA_TOOL_OPTIONS", "_JAVA_OPTIONS", "CLASSPATH",
        "DOTNET_STARTUP_HOOKS", "GOFLAGS",
        "GIT_SSH_COMMAND", "GIT_EXTERNAL_DIFF"
    };
    for (size_t i = 0; i < sizeof(exact) / sizeof(exact[0]); i++) {
        if (cs_equal(name, exact[i])) return true;
    }
    return false;
}

bool wubu_os_env_name_is_secret(const char *name)
{
    if (!name) return true;
    if (name[0] == '\0') return false;
    static const char *const prefixes[] = {
        "AWS_", "OPENAI_", "ANTHROPIC_", "GITHUB_", "GITLAB_",
        "SSH_", "GPG_", "VAULT_", "OP_CONNECT_", "OP_SERVICE_", "OP_SESSION_"
    };
    for (size_t i = 0; i < sizeof(prefixes) / sizeof(prefixes[0]); i++) {
        if (ci_prefix(name, prefixes[i])) return true;
    }
    static const char *const suffixes[] = {
        "_TOKEN", "_SECRET", "_SECRETS", "_KEY", "_PASSWORD", "_PASSWD",
        "_CREDENTIAL", "_CREDENTIALS", "_API_KEY", "_APIKEY", "_ACCESS_KEY",
        "_PRIVATE_KEY", "_AUTH", "_AUTH_TOKEN", "_COOKIE", "_CONNECTION_STRING",
        "_DATABASE_URL", "_DSN", "_PWD"
    };
    for (size_t i = 0; i < sizeof(suffixes) / sizeof(suffixes[0]); i++) {
        if (ci_suffix(name, suffixes[i])) return true;
    }
    static const char *const exact[] = {
        "DATABASE_URL", "KUBECONFIG", "SSH_AUTH_SOCK", "NETRC"
    };
    for (size_t i = 0; i < sizeof(exact) / sizeof(exact[0]); i++) {
        if (ci_equal(name, exact[i])) return true;
    }
    static const char *const substr[] = {
        "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL", "API_KEY", "APIKEY"
    };
    for (size_t i = 0; i < sizeof(substr) / sizeof(substr[0]); i++) {
        if (ci_contains(name, substr[i])) return true;
    }
    return false;
}

bool wubu_os_env_name_is_forbidden(const char *name)
{
    if (!name) return true;
    if (wubu_os_env_name_is_loader(name)) return true;
    return wubu_os_env_name_is_secret(name);
}

const char *wubu_os_env_decision_name(uint8_t decision)
{
    switch (decision) {
    case WUBU_OS_ENV_DECISION_COPIED: return "copied";
    case WUBU_OS_ENV_DECISION_OVERRIDDEN: return "overridden";
    case WUBU_OS_ENV_DECISION_DROP_NOT_ALLOWED: return "drop_not_allowlisted";
    case WUBU_OS_ENV_DECISION_DROP_LOADER: return "drop_loader";
    case WUBU_OS_ENV_DECISION_DROP_SECRET: return "drop_secret";
    case WUBU_OS_ENV_DECISION_DROP_INVALID: return "drop_invalid";
    case WUBU_OS_ENV_DECISION_DROP_DUPLICATE: return "drop_duplicate";
    case WUBU_OS_ENV_DECISION_ABSENT_REQUIRED: return "absent_required";
    default: return "unknown";
    }
}

/* ==========================================================================
 * Config validation
 * ========================================================================== */

void wubu_os_env_sanitize_default_cfg(WuBuOSEnvSanitizeCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_inherited_entries = 4096u;
    cfg->max_env_entries = 128u;
    cfg->max_env_bytes = 65536u;
    cfg->max_value_bytes = 16384u;
    cfg->max_allow_entries = 128u;
    cfg->trace_capacity = 1024u;
    cfg->case_insensitive_allowlist = false;
    cfg->journal_enabled = false;
    cfg->sync_on_write = false;
    cfg->journal_path[0] = '\0';
}

int wubu_os_env_sanitize_validate_cfg(const WuBuOSEnvSanitizeCfg *cfg)
{
    if (!cfg) return WUBU_OS_ENV_EINVAL;
    if (cfg->max_inherited_entries < 1u) return WUBU_OS_ENV_EBOUND;
    if (cfg->max_env_entries < 1u) return WUBU_OS_ENV_EBOUND;
    if (cfg->max_env_bytes < 1u) return WUBU_OS_ENV_EBOUND;
    if (cfg->max_value_bytes < 1u) return WUBU_OS_ENV_EBOUND;
    if (cfg->max_allow_entries < 1u) return WUBU_OS_ENV_EBOUND;
    if (cfg->trace_capacity < 1u) return WUBU_OS_ENV_EBOUND;
    if (!memchr(cfg->journal_path, '\0', WUBU_OS_ENV_PATH_MAX)) {
        return WUBU_OS_ENV_EINVAL;
    }
    if (cfg->journal_enabled && cfg->journal_path[0] == '\0') {
        return WUBU_OS_ENV_EINVAL;
    }
    return WUBU_OS_ENV_OK;
}

/* ==========================================================================
 * Allowlist validation / storage
 * ========================================================================== */

static bool name_has_wildcard(const char *name)
{
    return strchr(name, '*') != NULL || strchr(name, '?') != NULL;
}

static bool name_valid_chars(const char *name)
{
    if (!name || name[0] == '\0') return false;
    if (strchr(name, '=') != NULL) return false;
    if (name_has_wildcard(name)) return false;
    return true;
}

static int allow_cmp_names(const char *a, const char *b, bool ci)
{
    if (ci) {
        while (*a && *b) {
            char la = ascii_lower(*a);
            char lb = ascii_lower(*b);
            if (la != lb) return la < lb ? -1 : 1;
            a++;
            b++;
        }
        if (*a == *b) return 0;
        return *a == '\0' ? -1 : 1;
    }
    int c = strcmp(a, b);
    return c < 0 ? -1 : (c > 0 ? 1 : 0);
}

int wubu_os_env_sanitize_allowlist_validate(const WuBuOSEnvAllowlist *spec,
                                             const WuBuOSEnvSanitizeCfg *cfg)
{
    if (!spec || !cfg) return WUBU_OS_ENV_EINVAL;
    int rc = wubu_os_env_sanitize_validate_cfg(cfg);
    if (rc != WUBU_OS_ENV_OK) return rc;
    if (spec->count > cfg->max_allow_entries) return WUBU_OS_ENV_EBOUND;
    if (spec->count > 0u && !spec->entries) return WUBU_OS_ENV_EINVAL;

    for (uint32_t i = 0; i < spec->count; i++) {
        const WuBuOSEnvAllowEntry *e = &spec->entries[i];
        if (!e->name || !name_valid_chars(e->name)) return WUBU_OS_ENV_EINVAL;
        size_t nlen = strlen(e->name);
        if (nlen >= WUBU_OS_ENV_NAME_MAX) return WUBU_OS_ENV_EBOUND;
        if (wubu_os_env_name_is_forbidden(e->name)) {
            return WUBU_OS_ENV_EFORBIDDEN;
        }
        if (e->value) {
            size_t vlen = bounded_len(e->value, (size_t)cfg->max_value_bytes + 1u);
            if (vlen > cfg->max_value_bytes) return WUBU_OS_ENV_EBOUND;
            if (e->value[vlen] != '\0') return WUBU_OS_ENV_ENOTALLOWED;
        }
        for (uint32_t j = 0; j < i; j++) {
            if (allow_cmp_names(e->name, spec->entries[j].name,
                                cfg->case_insensitive_allowlist) == 0) {
                return WUBU_OS_ENV_EDUPLICATE;
            }
        }
    }
    return WUBU_OS_ENV_OK;
}

static int allow_owned_cmp(const void *a, const void *b)
{
    const WuBuOSEnvAllowEntryOwned *ea = (const WuBuOSEnvAllowEntryOwned *)a;
    const WuBuOSEnvAllowEntryOwned *eb = (const WuBuOSEnvAllowEntryOwned *)b;
    int c = strcmp(ea->name, eb->name);
    return c < 0 ? -1 : (c > 0 ? 1 : 0);
}

static void free_owned_entries(WuBuOSEnvAllowEntryOwned *allow, uint32_t count)
{
    if (!allow) return;
    for (uint32_t i = 0; i < count; i++) {
        free(allow[i].value);
    }
    free(allow);
}

/* ==========================================================================
 * FNV-1a helpers and trace / journal
 * ========================================================================== */

static uint64_t fnv64_update(uint64_t hash, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        hash ^= (uint64_t)p[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

static uint64_t fnv64_bytes(const void *data, size_t len)
{
    return fnv64_update(1469598103934665603ULL, data, len);
}

static uint64_t fnv64_chain_decision(uint64_t hash,
                                     const WuBuOSEnvDecision *d)
{
    uint64_t fields[5];
    fields[0] = d->seq;
    fields[1] = ((uint64_t)d->decision << 32) | (uint64_t)d->allowed;
    fields[2] = ((uint64_t)d->value_bytes << 32) | 0u;
    fields[3] = d->value_digest;
    fields[4] = 0x454E5653414E4954ULL; /* "ENVSANIT" */
    hash = fnv64_update(hash, fields, sizeof(fields));
    return fnv64_update(hash, d->name, strlen(d->name));
}

static int write_all(int fd, const void *buf, size_t len)
{
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0) {
        ssize_t n = write(fd, p, len);
        if (n < 0) {
            if (errno == EINTR) continue;
            return WUBU_OS_ENV_EJOURNAL;
        }
        if (n == 0) return WUBU_OS_ENV_EJOURNAL;
        p += (size_t)n;
        len -= (size_t)n;
    }
    return WUBU_OS_ENV_OK;
}

static void json_safe_copy(char *dst, size_t cap, const char *src)
{
    size_t i = 0u;
    if (cap == 0u) return;
    if (src) {
        for (; src[i] != '\0' && i + 1u < cap; i++) {
            unsigned char c = (unsigned char)src[i];
            int ok = (c >= 0x20u && c <= 0x7eu && c != '"' && c != '\\');
            dst[i] = ok ? (char)c : '_';
        }
    }
    dst[i] = '\0';
}

static int journal_write_decision(WuBuOSEnvSanitizeEngine *engine,
                                  const WuBuOSEnvDecision *d)
{
    if (!engine->cfg.journal_enabled || engine->journal_fd < 0) {
        return WUBU_OS_ENV_OK;
    }
    char safe[WUBU_OS_ENV_NAME_MAX];
    json_safe_copy(safe, sizeof(safe), d->name);
    char line[384];
    int n = snprintf(line, sizeof(line),
                     "{\"seq\":%llu,\"name\":\"%s\",\"decision\":\"%s\","
                     "\"allowed\":%s,\"bytes\":%u,\"value_digest\":\"%016llx\","
                     "\"chain\":\"%016llx\"}\n",
                     (unsigned long long)d->seq, safe,
                     wubu_os_env_decision_name(d->decision),
                     d->allowed ? "true" : "false", d->value_bytes,
                     (unsigned long long)d->value_digest,
                     (unsigned long long)engine->chain_digest);
    if (n < 0 || (size_t)n >= sizeof(line)) {
        engine->stats.journal_write_failures++;
        return WUBU_OS_ENV_EJOURNAL;
    }
    int rc = write_all(engine->journal_fd, line, (size_t)n);
    if (rc == WUBU_OS_ENV_OK && engine->cfg.sync_on_write) {
        if (fsync(engine->journal_fd) != 0) rc = WUBU_OS_ENV_EJOURNAL;
    }
    if (rc != WUBU_OS_ENV_OK) {
        engine->stats.journal_write_failures++;
        return rc;
    }
    engine->stats.journal_records++;
    return WUBU_OS_ENV_OK;
}

static int trace_push(WuBuOSEnvSanitizeEngine *engine,
                      const WuBuOSEnvDecision *decision)
{
    if (engine->trace_cap > 0u && engine->trace) {
        if (engine->trace_count < engine->trace_cap) {
            uint32_t pos = (engine->trace_head + engine->trace_count) %
                           engine->trace_cap;
            engine->trace[pos] = *decision;
            engine->trace_count++;
        } else {
            engine->trace[engine->trace_head] = *decision;
            engine->trace_head = (engine->trace_head + 1u) % engine->trace_cap;
            engine->stats.journal_dropped++;
        }
    }
    engine->chain_digest = fnv64_chain_decision(engine->chain_digest, decision);
    engine->stats.chain_digest = engine->chain_digest;
    return journal_write_decision(engine, decision);
}

static int record_decision(WuBuOSEnvSanitizeEngine *engine,
                           const char *name,
                           size_t name_len,
                           uint8_t decision,
                           const char *value,
                           size_t value_len,
                           bool emit_value_hint)
{
    WuBuOSEnvDecision d;
    memset(&d, 0, sizeof(d));
    d.seq = engine->seq;
    size_t copy_len = name_len;
    if (copy_len >= WUBU_OS_ENV_NAME_MAX) copy_len = WUBU_OS_ENV_NAME_MAX - 1u;
    if (name && copy_len > 0u) memcpy(d.name, name, copy_len);
    d.name[copy_len] = '\0';
    d.decision = decision;
    d.allowed = (decision == WUBU_OS_ENV_DECISION_COPIED ||
                 decision == WUBU_OS_ENV_DECISION_OVERRIDDEN) ? 1u : 0u;
    if (emit_value_hint && value && d.allowed) {
        d.value_bytes = (uint32_t)value_len;
        d.value_digest = fnv64_bytes(value, value_len);
    }
    engine->seq++;
    return trace_push(engine, &d);
}

/* ==========================================================================
 * Engine lifecycle
 * ========================================================================== */

int wubu_os_env_sanitize_init(WuBuOSEnvSanitizeEngine *engine,
                               const WuBuOSEnvAllowlist *spec,
                               const WuBuOSEnvSanitizeCfg *cfg)
{
    if (!engine || !spec || !cfg) return WUBU_OS_ENV_EINVAL;
    memset(engine, 0, sizeof(*engine));
    engine->journal_fd = -1;

    int rc = wubu_os_env_sanitize_allowlist_validate(spec, cfg);
    if (rc != WUBU_OS_ENV_OK) return rc;
    engine->cfg = *cfg;

    if (spec->count > 0u) {
        engine->allow = (WuBuOSEnvAllowEntryOwned *)calloc(
            spec->count, sizeof(*engine->allow));
        if (!engine->allow) return WUBU_OS_ENV_EBOUND;
        for (uint32_t i = 0; i < spec->count; i++) {
            const WuBuOSEnvAllowEntry *src = &spec->entries[i];
            WuBuOSEnvAllowEntryOwned *dst = &engine->allow[i];
            size_t nlen = strlen(src->name);
            memcpy(dst->name, src->name, nlen);
            dst->name[nlen] = '\0';
            dst->required = src->required;
            if (src->value) {
                size_t vlen = strlen(src->value);
                dst->value = (char *)malloc(vlen + 1u);
                if (!dst->value) {
                    free_owned_entries(engine->allow, spec->count);
                    engine->allow = NULL;
                    return WUBU_OS_ENV_EBOUND;
                }
                memcpy(dst->value, src->value, vlen + 1u);
            }
        }
        if (spec->count > 1u) {
            qsort(engine->allow, spec->count, sizeof(*engine->allow),
                  allow_owned_cmp);
        }
        engine->allow_count = spec->count;
    }

    engine->trace_cap = cfg->trace_capacity;
    engine->trace = (WuBuOSEnvDecision *)calloc(engine->trace_cap,
                                                 sizeof(*engine->trace));
    if (!engine->trace) {
        free_owned_entries(engine->allow, engine->allow_count);
        engine->allow = NULL;
        engine->allow_count = 0u;
        return WUBU_OS_ENV_EBOUND;
    }

    if (cfg->journal_enabled && cfg->journal_path[0] != '\0') {
        engine->journal_fd = open(cfg->journal_path,
                                  O_WRONLY | O_CREAT | O_APPEND, 0600);
        if (engine->journal_fd < 0) {
            wubu_os_env_sanitize_destroy(engine);
            return WUBU_OS_ENV_EJOURNAL;
        }
    }
    engine->chain_digest = 1469598103934665603ULL;
    engine->stats.chain_digest = engine->chain_digest;
    engine->ready = true;
    return WUBU_OS_ENV_OK;
}

void wubu_os_env_sanitize_destroy(WuBuOSEnvSanitizeEngine *engine)
{
    if (!engine) return;
    if (engine->journal_fd >= 0) {
        (void)close(engine->journal_fd);
        engine->journal_fd = -1;
    }
    free(engine->trace);
    free_owned_entries(engine->allow, engine->allow_count);
    memset(engine, 0, sizeof(*engine));
    engine->journal_fd = -1;
}

/* ==========================================================================
 * Child environment allocation
 * ========================================================================== */

void wubu_os_env_sanitize_child_free(WuBuOSEnvChild *child)
{
    if (!child) return;
    if (child->envp) {
        for (uint32_t i = 0; i < child->count; i++) {
            free(child->envp[i]);
        }
        free(child->envp);
    }
    memset(child, 0, sizeof(*child));
}

static int child_push(WuBuOSEnvSanitizeEngine *engine,
                      WuBuOSEnvChild *child,
                      const char *name, size_t name_len,
                      const char *value, size_t value_len)
{
    if (child->count >= engine->cfg.max_env_entries) {
        return WUBU_OS_ENV_EBOUND;
    }
    if (value_len > engine->cfg.max_value_bytes) {
        return WUBU_OS_ENV_EBOUND;
    }
    size_t entry_len = name_len + 1u + value_len + 1u;
    if ((uint64_t)child->bytes + (uint64_t)entry_len >
        (uint64_t)engine->cfg.max_env_bytes) {
        return WUBU_OS_ENV_EBOUND;
    }
    char **grown = (char **)realloc(child->envp,
                                     ((size_t)child->count + 2u) *
                                     sizeof(*child->envp));
    if (!grown) return WUBU_OS_ENV_EBOUND;
    child->envp = grown;
    char *entry = (char *)malloc(entry_len);
    if (!entry) return WUBU_OS_ENV_EBOUND;
    memcpy(entry, name, name_len);
    entry[name_len] = '=';
    if (value_len > 0u) memcpy(entry + name_len + 1u, value, value_len);
    entry[name_len + 1u + value_len] = '\0';
    child->envp[child->count] = entry;
    child->count++;
    child->envp[child->count] = NULL;
    child->bytes += (uint32_t)entry_len;
    return WUBU_OS_ENV_OK;
}

static int child_finalize(WuBuOSEnvChild *child)
{
    uint64_t hash = 1469598103934665603ULL;
    for (uint32_t i = 0; i < child->count; i++) {
        const char *entry = child->envp[i];
        size_t len = strlen(entry) + 1u;
        hash = fnv64_update(hash, entry, len);
    }
    child->digest = hash;
    return WUBU_OS_ENV_OK;
}

/* ==========================================================================
 * Allowlist lookup
 * ========================================================================== */

static const WuBuOSEnvAllowEntryOwned *
allow_find(const WuBuOSEnvSanitizeEngine *engine,
           const char *name, size_t name_len)
{
    char buf[WUBU_OS_ENV_NAME_MAX];
    if (name_len >= sizeof(buf)) return NULL;
    memcpy(buf, name, name_len);
    buf[name_len] = '\0';
    for (uint32_t i = 0; i < engine->allow_count; i++) {
        const char *candidate = engine->allow[i].name;
        if (engine->cfg.case_insensitive_allowlist) {
            if (allow_cmp_names(candidate, buf, true) == 0) {
                return &engine->allow[i];
            }
        } else if (strcmp(candidate, buf) == 0) {
            return &engine->allow[i];
        }
    }
    return NULL;
}

static bool allow_name_matches(const WuBuOSEnvSanitizeCfg *cfg,
                               const char *allow_name, const char *name)
{
    return allow_cmp_names(allow_name, name, cfg->case_insensitive_allowlist) == 0;
}

/* ==========================================================================
 * Raw inherited-entry sorting
 * ========================================================================== */

typedef struct {
    const char *name;
    size_t      name_len;
    const char *value;
    size_t      value_len;
    bool        valid;
} RawEntry;

static int raw_entry_cmp(const void *a, const void *b)
{
    const RawEntry *ra = (const RawEntry *)a;
    const RawEntry *rb = (const RawEntry *)b;
    size_t min_len = ra->name_len < rb->name_len ? ra->name_len : rb->name_len;
    int c = memcmp(ra->name, rb->name, min_len);
    if (c != 0) return c < 0 ? -1 : 1;
    if (ra->name_len != rb->name_len) {
        return ra->name_len < rb->name_len ? -1 : 1;
    }
    size_t vmin = ra->value_len < rb->value_len ? ra->value_len : rb->value_len;
    c = memcmp(ra->value, rb->value, vmin);
    if (c != 0) return c < 0 ? -1 : 1;
    if (ra->value_len != rb->value_len) {
        return ra->value_len < rb->value_len ? -1 : 1;
    }
    return 0;
}

/* ==========================================================================
 * Fail-closed verification
 * ========================================================================== */

int wubu_os_env_sanitize_verify(WuBuOSEnvSanitizeEngine *engine,
                                const WuBuOSEnvChild *child)
{
    if (!engine || !engine->ready || !child) return WUBU_OS_ENV_EINVAL;
    engine->stats.verify_calls++;

    if (!child->envp) {
        if (child->count != 0u) {
            engine->stats.verify_failures++;
            return WUBU_OS_ENV_EINVAL;
        }
    }
    if (child->count > engine->cfg.max_env_entries ||
        child->bytes > engine->cfg.max_env_bytes) {
        engine->stats.verify_failures++;
        return WUBU_OS_ENV_EBOUND;
    }

    for (uint32_t i = 0; i < child->count; i++) {
        const char *entry = child->envp ? child->envp[i] : NULL;
        if (!entry) {
            engine->stats.verify_failures++;
            return WUBU_OS_ENV_EINVAL;
        }
        const char *eq = strchr(entry, '=');
        if (!eq || eq == entry) {
            engine->stats.verify_failures++;
            return WUBU_OS_ENV_EINVAL;
        }
        size_t name_len = (size_t)(eq - entry);
        if (name_len >= WUBU_OS_ENV_NAME_MAX) {
            engine->stats.verify_failures++;
            return WUBU_OS_ENV_EBOUND;
        }
        char name[WUBU_OS_ENV_NAME_MAX];
        memcpy(name, entry, name_len);
        name[name_len] = '\0';

        if (wubu_os_env_name_is_loader(name)) {
            engine->stats.verify_failures++;
            return WUBU_OS_ENV_EFORBIDDEN;
        }
        if (wubu_os_env_name_is_secret(name)) {
            engine->stats.verify_failures++;
            return WUBU_OS_ENV_EFORBIDDEN;
        }
        if (!allow_find(engine, name, name_len)) {
            engine->stats.verify_failures++;
            return WUBU_OS_ENV_ENOTALLOWED;
        }
        for (uint32_t j = 0; j < i; j++) {
            const char *other = child->envp[j];
            const char *other_eq = strchr(other, '=');
            if (other_eq && (size_t)(other_eq - other) == name_len &&
                memcmp(other, name, name_len) == 0) {
                engine->stats.verify_failures++;
                return WUBU_OS_ENV_EDUPLICATE;
            }
        }
    }

    for (uint32_t i = 0; i < engine->allow_count; i++) {
        const WuBuOSEnvAllowEntryOwned *a = &engine->allow[i];
        if (!a->required) continue;
        bool found = false;
        for (uint32_t j = 0; j < child->count; j++) {
            const char *entry = child->envp[j];
            const char *eq = strchr(entry, '=');
            if (!eq) continue;
            size_t nlen = (size_t)(eq - entry);
            char name[WUBU_OS_ENV_NAME_MAX];
            if (nlen >= sizeof(name)) continue;
            memcpy(name, entry, nlen);
            name[nlen] = '\0';
            if (allow_name_matches(&engine->cfg, a->name, name)) {
                found = true;
                break;
            }
        }
        if (!found) {
            engine->stats.verify_failures++;
            return WUBU_OS_ENV_EMISSING;
        }
    }
    return WUBU_OS_ENV_OK;
}

/* ==========================================================================
 * Build
 * ========================================================================== */

int wubu_os_env_sanitize_build_from(WuBuOSEnvSanitizeEngine *engine,
                                    char *const *inherited_env,
                                    WuBuOSEnvChild *out)
{
    if (!engine || !engine->ready || !out) return WUBU_OS_ENV_EINVAL;
    memset(out, 0, sizeof(*out));

    for (uint32_t i = 0; i < engine->allow_count; i++) {
        if (wubu_os_env_name_is_forbidden(engine->allow[i].name)) {
            return WUBU_OS_ENV_EFORBIDDEN;
        }
    }

    uint32_t raw_count = 0u;
    if (inherited_env) {
        while (inherited_env[raw_count] != NULL) {
            raw_count++;
            if (raw_count > engine->cfg.max_inherited_entries) {
                return WUBU_OS_ENV_EBOUND;
            }
        }
    }

    RawEntry *raw = NULL;
    if (raw_count > 0u) {
        raw = (RawEntry *)calloc(raw_count, sizeof(*raw));
        if (!raw) return WUBU_OS_ENV_EBOUND;
    }

    for (uint32_t i = 0; i < raw_count; i++) {
        const char *entry = inherited_env[i];
        const char *eq = entry ? strchr(entry, '=') : NULL;
        raw[i].valid = false;
        if (!entry || !eq || eq == entry) {
            raw[i].name = entry ? entry : "";
            raw[i].name_len = entry && eq ? (size_t)(eq - entry)
                                          : (entry ? strlen(entry) : 0u);
            raw[i].value = eq ? eq + 1 : "";
            raw[i].value_len = eq ? strlen(eq + 1) : 0u;
            continue;
        }
        size_t nlen = (size_t)(eq - entry);
        size_t vlen = strlen(eq + 1);
        if (nlen >= WUBU_OS_ENV_NAME_MAX ||
            vlen > engine->cfg.max_value_bytes) {
            raw[i].name = entry;
            raw[i].name_len = nlen;
            raw[i].value = eq + 1;
            raw[i].value_len = vlen;
            continue;
        }
        raw[i].name = entry;
        raw[i].name_len = nlen;
        raw[i].value = eq + 1;
        raw[i].value_len = vlen;
        raw[i].valid = true;
    }

    if (raw_count > 1u) {
        qsort(raw, raw_count, sizeof(*raw), raw_entry_cmp);
    }

    bool *allow_emitted = NULL;
    if (engine->allow_count > 0u) {
        allow_emitted = (bool *)calloc(engine->allow_count, sizeof(*allow_emitted));
        if (!allow_emitted) {
            free(raw);
            return WUBU_OS_ENV_EBOUND;
        }
    }

    int fail = WUBU_OS_ENV_OK;
    size_t prev_name_len = 0u;
    char prev_name[WUBU_OS_ENV_NAME_MAX];
    prev_name[0] = '\0';
    bool have_prev = false;

    for (uint32_t i = 0; i < raw_count && fail == WUBU_OS_ENV_OK; i++) {
        RawEntry *r = &raw[i];
        engine->stats.inherited_seen++;

        if (!r->valid) {
            engine->stats.inherited_invalid++;
            int jrc = record_decision(engine, r->name, r->name_len,
                                      WUBU_OS_ENV_DECISION_DROP_INVALID,
                                      NULL, 0u, false);
            if (jrc != WUBU_OS_ENV_OK) fail = jrc;
            have_prev = false;
            continue;
        }

        if (have_prev && prev_name_len == r->name_len &&
            memcmp(prev_name, r->name, r->name_len) == 0) {
            engine->stats.inherited_duplicates++;
            int jrc = record_decision(engine, r->name, r->name_len,
                                      WUBU_OS_ENV_DECISION_DROP_DUPLICATE,
                                      NULL, 0u, false);
            if (jrc != WUBU_OS_ENV_OK) fail = jrc;
            continue;
        }

        memcpy(prev_name, r->name, r->name_len);
        prev_name[r->name_len] = '\0';
        prev_name_len = r->name_len;
        have_prev = true;

        char name[WUBU_OS_ENV_NAME_MAX];
        memcpy(name, r->name, r->name_len);
        name[r->name_len] = '\0';

        if (wubu_os_env_name_is_loader(name)) {
            engine->stats.loader_variables_dropped++;
            int jrc = record_decision(engine, r->name, r->name_len,
                                      WUBU_OS_ENV_DECISION_DROP_LOADER,
                                      NULL, 0u, false);
            if (jrc != WUBU_OS_ENV_OK) fail = jrc;
            continue;
        }
        if (wubu_os_env_name_is_secret(name)) {
            engine->stats.inherited_secret_dropped++;
            int jrc = record_decision(engine, r->name, r->name_len,
                                      WUBU_OS_ENV_DECISION_DROP_SECRET,
                                      NULL, 0u, false);
            if (jrc != WUBU_OS_ENV_OK) fail = jrc;
            continue;
        }

        const WuBuOSEnvAllowEntryOwned *a =
            allow_find(engine, r->name, r->name_len);
        if (!a) {
            engine->stats.non_allowlisted_dropped++;
            int jrc = record_decision(engine, r->name, r->name_len,
                                      WUBU_OS_ENV_DECISION_DROP_NOT_ALLOWED,
                                      NULL, 0u, false);
            if (jrc != WUBU_OS_ENV_OK) fail = jrc;
            continue;
        }

        uint32_t aidx = (uint32_t)(a - engine->allow);
        const char *emit_name = r->name;
        size_t emit_name_len = r->name_len;
        const char *emit_value = r->value;
        size_t emit_value_len = r->value_len;
        uint8_t decision = WUBU_OS_ENV_DECISION_COPIED;
        if (a->value) {
            emit_value = a->value;
            emit_value_len = strlen(a->value);
            decision = WUBU_OS_ENV_DECISION_OVERRIDDEN;
        }
        if (wubu_os_env_name_is_forbidden(name)) {
            fail = WUBU_OS_ENV_EFORBIDDEN;
            break;
        }
        int crc = child_push(engine, out, emit_name, emit_name_len,
                             emit_value, emit_value_len);
        if (crc != WUBU_OS_ENV_OK) {
            fail = crc;
            break;
        }
        if (a->value) engine->stats.allowlisted_overridden++;
        else engine->stats.allowlisted_copied++;
        int jrc = record_decision(engine, r->name, r->name_len, decision,
                                  emit_value, emit_value_len, true);
        if (jrc != WUBU_OS_ENV_OK) {
            fail = jrc;
            break;
        }
        if (aidx < engine->allow_count) allow_emitted[aidx] = true;
    }

    for (uint32_t i = 0;
         i < engine->allow_count && fail == WUBU_OS_ENV_OK; i++) {
        if (allow_emitted[i]) continue;
        const WuBuOSEnvAllowEntryOwned *a = &engine->allow[i];
        if (a->value) {
            if (wubu_os_env_name_is_forbidden(a->name)) {
                fail = WUBU_OS_ENV_EFORBIDDEN;
                break;
            }
            size_t vlen = strlen(a->value);
            int crc = child_push(engine, out, a->name, strlen(a->name),
                                 a->value, vlen);
            if (crc != WUBU_OS_ENV_OK) {
                fail = crc;
                break;
            }
            engine->stats.allowlisted_overridden++;
            int jrc = record_decision(engine, a->name, strlen(a->name),
                                      WUBU_OS_ENV_DECISION_OVERRIDDEN,
                                      a->value, vlen, true);
            if (jrc != WUBU_OS_ENV_OK) {
                fail = jrc;
                break;
            }
        } else if (a->required) {
            int jrc = record_decision(engine, a->name, strlen(a->name),
                                      WUBU_OS_ENV_DECISION_ABSENT_REQUIRED,
                                      NULL, 0u, false);
            fail = WUBU_OS_ENV_EMISSING;
            (void)jrc;
            break;
        }
    }

    free(allow_emitted);
    free(raw);

    if (fail == WUBU_OS_ENV_OK) {
        (void)child_finalize(out);
        engine->stats.emitted_entries += out->count;
        engine->stats.emitted_bytes += out->bytes;
        int vrc = wubu_os_env_sanitize_verify(engine, out);
        if (vrc != WUBU_OS_ENV_OK) fail = vrc;
    }
    if (fail != WUBU_OS_ENV_OK) {
        wubu_os_env_sanitize_child_free(out);
        return fail;
    }
    return WUBU_OS_ENV_OK;
}

int wubu_os_env_sanitize_build(WuBuOSEnvSanitizeEngine *engine,
                               WuBuOSEnvChild *out)
{
    return wubu_os_env_sanitize_build_from(engine, environ, out);
}

int wubu_os_env_sanitize_execve(WuBuOSEnvSanitizeEngine *engine,
                                const char *path,
                                char *const argv[])
{
    if (!engine || !engine->ready || !path || !argv) {
        return WUBU_OS_ENV_EINVAL;
    }
    WuBuOSEnvChild child;
    int rc = wubu_os_env_sanitize_build(engine, &child);
    if (rc != WUBU_OS_ENV_OK) return rc;
    rc = wubu_os_env_sanitize_verify(engine, &child);
    if (rc != WUBU_OS_ENV_OK) {
        wubu_os_env_sanitize_child_free(&child);
        return rc;
    }
    (void)execve(path, argv, child.envp);
    int saved = errno;
    wubu_os_env_sanitize_child_free(&child);
    errno = saved;
    return WUBU_OS_ENV_EEXEC;
}

/* ==========================================================================
 * Trace introspection
 * ========================================================================== */

const WuBuOSEnvDecision *
wubu_os_env_sanitize_trace_get(const WuBuOSEnvSanitizeEngine *engine,
                               uint32_t index)
{
    if (!engine || !engine->trace || index >= engine->trace_count) return NULL;
    uint32_t pos = (engine->trace_head + index) % engine->trace_cap;
    return &engine->trace[pos];
}

uint32_t wubu_os_env_sanitize_trace_count(const WuBuOSEnvSanitizeEngine *engine)
{
    if (!engine) return 0u;
    return engine->trace_count;
}

uint64_t wubu_os_env_sanitize_trace_digest(const WuBuOSEnvSanitizeEngine *engine)
{
    if (!engine) return 0u;
    return engine->chain_digest;
}

void wubu_os_env_sanitize_stats(const WuBuOSEnvSanitizeEngine *engine,
                                WuBuOSEnvSanitizeStats *out)
{
    if (!out) return;
    if (!engine) {
        memset(out, 0, sizeof(*out));
        return;
    }
    *out = engine->stats;
}
