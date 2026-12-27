/*
 * wubu_os_egress.c -- Process-boundary egress policy for WuBuOS.
 *
 * One decision path serves native fetch, shell commands and child processes:
 * a destination must match the caller-supplied allow set, otherwise it is
 * denied.  Every decision is recorded in a deterministic hash-chained trace
 * (keyed by the caller's request id) that can be replayed as wizard-training
 * data.
 */
#include "wubu_os_egress.h"

#include <stdlib.h>
#include <string.h>

#define WUBU_OS_EGRESS_TOKEN_MAX 512u

static uint64_t fnv_mix_u64(uint64_t hash, uint64_t value)
{
    for (unsigned shift = 0; shift < 64u; shift += 8u) {
        hash ^= (value >> shift) & 0xffu;
        hash *= 1099511628211ull;
    }
    return hash;
}

static uint64_t fnv_mix_bytes(uint64_t hash, const void *data, size_t len)
{
    const unsigned char *bytes = (const unsigned char *)data;
    for (size_t index = 0; index < len; index++) {
        hash ^= (uint64_t)bytes[index];
        hash *= 1099511628211ull;
    }
    return hash;
}

static uint64_t fnv_offset(void)
{
    return 1469598103934665603ull;
}

static uint64_t digest_host(const char *host)
{
    uint64_t hash = fnv_offset();
    if (host) {
        hash = fnv_mix_bytes(hash, host, strlen(host));
    }
    return hash;
}

static bool host_char_ok(unsigned char ch)
{
    if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
        (ch >= '0' && ch <= '9')) {
        return true;
    }
    return ch == '.' || ch == '-' || ch == '_' || ch == ':' || ch == '[' || ch == ']';
}

static int normalize_host(const char *input, bool allow_wildcard, char *out, size_t cap)
{
    if (!input || !out || cap == 0u) {
        return WUBU_OS_EGRESS_EHOST;
    }
    size_t len = strlen(input);
    if (len == 0u) {
        return WUBU_OS_EGRESS_EHOST;
    }
    if (len > 1u && input[len - 1] == '.') {
        len--;
    }
    if (len == 0u || input[len - 1] == '.') {
        return WUBU_OS_EGRESS_EHOST;
    }

    size_t out_len = 0u;
    size_t start = 0u;
    if (allow_wildcard && len >= 3u && input[0] == '*' && input[1] == '.') {
        if (cap < 3u) {
            return WUBU_OS_EGRESS_EHOST;
        }
        out[out_len++] = '*';
        out[out_len++] = '.';
        start = 2u;
    }
    if (start >= len) {
        return WUBU_OS_EGRESS_EHOST;
    }
    size_t body_start = out_len;
    for (size_t index = start; index < len; index++) {
        unsigned char ch = (unsigned char)input[index];
        if (ch >= 'A' && ch <= 'Z') {
            ch = (unsigned char)(ch + ('a' - 'A'));
        }
        if (!host_char_ok(ch)) {
            return WUBU_OS_EGRESS_EHOST;
        }
        if (out_len + 1u >= cap) {
            return WUBU_OS_EGRESS_EHOST;
        }
        out[out_len++] = (char)ch;
    }
    out[out_len] = '\0';
    if (out_len > 253u || out[body_start] == '.') {
        return WUBU_OS_EGRESS_EHOST;
    }
    for (size_t index = 0u; index + 1u < out_len; index++) {
        if (out[index] == '.' && out[index + 1u] == '.') {
            return WUBU_OS_EGRESS_EHOST;
        }
    }
    return WUBU_OS_EGRESS_OK;
}

static bool channel_is_valid(uint32_t channel)
{
    return channel == (uint32_t)WUBU_OS_EGRESS_CHANNEL_FETCH ||
           channel == (uint32_t)WUBU_OS_EGRESS_CHANNEL_SHELL ||
           channel == (uint32_t)WUBU_OS_EGRESS_CHANNEL_CHILD;
}

static bool pattern_matches(const char *pattern, const char *host)
{
    if (pattern[0] == '*' && pattern[1] == '.') {
        const char *suffix = pattern + 1;
        size_t host_len = strlen(host);
        size_t suffix_len = strlen(suffix);
        return host_len > suffix_len &&
               strcmp(host + host_len - suffix_len, suffix) == 0;
    }
    return strcmp(pattern, host) == 0;
}

static void finalize_decision(WuBuOSEgress *egress, uint32_t channel,
                              uint64_t request_id, uint64_t host_digest,
                              uint16_t port, bool allowed, uint32_t reason,
                              WuBuOSEgressDecision *decision)
{
    uint64_t seq = egress->total_decisions;
    uint64_t chain = egress->chain;
    chain = fnv_mix_u64(chain, seq);
    chain = fnv_mix_u64(chain, request_id);
    chain = fnv_mix_u64(chain, host_digest);
    chain = fnv_mix_u64(chain, (uint64_t)channel);
    chain = fnv_mix_u64(chain, (uint64_t)port);
    chain = fnv_mix_u64(chain, (uint64_t)reason);
    chain = fnv_mix_u64(chain, allowed ? 1u : 0u);
    egress->chain = chain;

    WuBuOSEgressTraceEntry entry;
    memset(&entry, 0, sizeof(entry));
    entry.seq = seq;
    entry.request_id = request_id;
    entry.host_digest = host_digest;
    entry.chain_hash = chain;
    entry.channel = channel;
    entry.port = (uint32_t)port;
    entry.reason = reason;
    entry.allowed = allowed;
    egress->trace[egress->trace_next] = entry;
    egress->trace_next = (egress->trace_next + 1u) % egress->trace_cap;
    if (egress->trace_stored < egress->trace_cap) {
        egress->trace_stored++;
    }
    egress->total_decisions++;

    decision->allowed = allowed;
    decision->reason = reason;
    decision->seq = seq;
    decision->host_digest = host_digest;
    decision->chain_hash = chain;
}

void wubu_os_egress_default_config(WuBuOSEgressCfg *cfg)
{
    if (!cfg) {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_allowed = 64u;
    cfg->max_trace = 256u;
    cfg->seed = 0x9e3779b97f4a7c15ull;
}

int wubu_os_egress_init(WuBuOSEgress *egress, const WuBuOSEgressCfg *cfg)
{
    if (!egress || !cfg || cfg->max_allowed == 0u || cfg->max_trace == 0u) {
        return WUBU_OS_EGRESS_EINVAL;
    }
    memset(egress, 0, sizeof(*egress));
    egress->allowed = (WuBuOSEgressAllowEntry *)calloc(
        cfg->max_allowed, sizeof(*egress->allowed));
    egress->trace = (WuBuOSEgressTraceEntry *)calloc(
        cfg->max_trace, sizeof(*egress->trace));
    if (!egress->allowed || !egress->trace) {
        free(egress->allowed);
        free(egress->trace);
        memset(egress, 0, sizeof(*egress));
        return WUBU_OS_EGRESS_ENOMEM;
    }
    egress->allowed_cap = cfg->max_allowed;
    egress->trace_cap = cfg->max_trace;
    egress->seed = cfg->seed;
    egress->chain = fnv_mix_u64(fnv_offset(), cfg->seed);
    return WUBU_OS_EGRESS_OK;
}

void wubu_os_egress_destroy(WuBuOSEgress *egress)
{
    if (!egress) {
        return;
    }
    if (egress->allowed) {
        for (uint32_t index = 0u; index < egress->allowed_count; index++) {
            free(egress->allowed[index].host);
        }
        free(egress->allowed);
    }
    free(egress->trace);
    memset(egress, 0, sizeof(*egress));
}

int wubu_os_egress_add_allow(WuBuOSEgress *egress, const char *host, uint16_t port)
{
    if (!egress || !egress->allowed || !host) {
        return WUBU_OS_EGRESS_EINVAL;
    }
    char normalized[WUBU_OS_EGRESS_HOST_MAX];
    int rc = normalize_host(host, true, normalized, sizeof(normalized));
    if (rc != WUBU_OS_EGRESS_OK) {
        return rc;
    }
    if (egress->allowed_count >= egress->allowed_cap) {
        return WUBU_OS_EGRESS_EFULL;
    }
    size_t len = strlen(normalized);
    char *copy = (char *)malloc(len + 1u);
    if (!copy) {
        return WUBU_OS_EGRESS_ENOMEM;
    }
    memcpy(copy, normalized, len + 1u);
    egress->allowed[egress->allowed_count].host = copy;
    egress->allowed[egress->allowed_count].port = port;
    egress->allowed_count++;
    return WUBU_OS_EGRESS_OK;
}

int wubu_os_egress_check(WuBuOSEgress *egress, const WuBuOSEgressRequest *request,
                         WuBuOSEgressDecision *decision)
{
    if (!egress || !request || !decision || !egress->trace || !egress->allowed) {
        return WUBU_OS_EGRESS_EINVAL;
    }
    memset(decision, 0, sizeof(*decision));

    if (!channel_is_valid(request->channel)) {
        finalize_decision(egress, request->channel, request->request_id,
                          digest_host(request->host ? request->host : ""),
                          0u, false, WUBU_OS_EGRESS_REASON_INVALID_CHANNEL, decision);
        return WUBU_OS_EGRESS_OK;
    }

    char normalized[WUBU_OS_EGRESS_HOST_MAX];
    if (normalize_host(request->host, false, normalized, sizeof(normalized)) !=
        WUBU_OS_EGRESS_OK) {
        finalize_decision(egress, request->channel, request->request_id,
                          digest_host(request->host ? request->host : ""),
                          request->port, false, WUBU_OS_EGRESS_REASON_INVALID_HOST,
                          decision);
        return WUBU_OS_EGRESS_OK;
    }
    uint64_t host_digest = digest_host(normalized);

    if (egress->allowed_count == 0u) {
        finalize_decision(egress, request->channel, request->request_id, host_digest,
                          request->port, false, WUBU_OS_EGRESS_REASON_EMPTY_POLICY,
                          decision);
        return WUBU_OS_EGRESS_OK;
    }

    bool allowed = false;
    for (uint32_t index = 0u; index < egress->allowed_count; index++) {
        const WuBuOSEgressAllowEntry *entry = &egress->allowed[index];
        if (entry->port != 0u && entry->port != request->port) {
            continue;
        }
        if (pattern_matches(entry->host, normalized)) {
            allowed = true;
            break;
        }
    }
    finalize_decision(egress, request->channel, request->request_id, host_digest,
                      request->port, allowed,
                      allowed ? WUBU_OS_EGRESS_REASON_ALLOWED
                              : WUBU_OS_EGRESS_REASON_NOT_ALLOWED,
                      decision);
    return WUBU_OS_EGRESS_OK;
}

/* Parse "scheme://user@host:port/path" or "user@host:port" into host + port. */
static int parse_host_token(const char *token, size_t len, char *out_host,
                            size_t out_host_cap, uint16_t *out_port)
{
    if (!token || !out_host || !out_port || len == 0u ||
        len >= WUBU_OS_EGRESS_TOKEN_MAX) {
        return WUBU_OS_EGRESS_EHOST;
    }
    char buffer[WUBU_OS_EGRESS_TOKEN_MAX];
    memcpy(buffer, token, len);
    buffer[len] = '\0';

    const char *cursor = buffer;
    const char *scheme = strstr(cursor, "://");
    if (scheme) {
        cursor = scheme + 3;
    }
    size_t authority_len = strcspn(cursor, "/?#");
    if (authority_len == 0u) {
        return WUBU_OS_EGRESS_EHOST;
    }
    char authority[WUBU_OS_EGRESS_TOKEN_MAX];
    if (authority_len >= sizeof(authority)) {
        return WUBU_OS_EGRESS_EHOST;
    }
    memcpy(authority, cursor, authority_len);
    authority[authority_len] = '\0';

    char *at = strrchr(authority, '@');
    if (at) {
        memmove(authority, at + 1, strlen(at + 1) + 1u);
    }

    char host[WUBU_OS_EGRESS_TOKEN_MAX];
    uint16_t port = 0u;
    if (authority[0] == '[') {
        char *close = strchr(authority, ']');
        if (!close) {
            return WUBU_OS_EGRESS_EHOST;
        }
        size_t host_len = (size_t)(close - authority - 1);
        if (host_len == 0u || host_len >= sizeof(host)) {
            return WUBU_OS_EGRESS_EHOST;
        }
        memcpy(host, authority + 1, host_len);
        host[host_len] = '\0';
        if (close[1] == ':') {
            const char *port_text = close + 2;
            char *end = NULL;
            unsigned long value = strtoul(port_text, &end, 10);
            if (!end || *end != '\0' || value == 0u || value > 65535ul) {
                return WUBU_OS_EGRESS_EHOST;
            }
            port = (uint16_t)value;
        } else if (close[1] != '\0') {
            return WUBU_OS_EGRESS_EHOST;
        }
    } else {
        char *first_colon = strchr(authority, ':');
        char *last_colon = strrchr(authority, ':');
        const char *host_end = authority + strlen(authority);
        if (first_colon && first_colon == last_colon) {
            const char *port_text = first_colon + 1;
            char *end = NULL;
            unsigned long value = strtoul(port_text, &end, 10);
            if (!end || *end != '\0' || value == 0u || value > 65535ul) {
                return WUBU_OS_EGRESS_EHOST;
            }
            port = (uint16_t)value;
            host_end = first_colon;
        } else if (last_colon && last_colon != first_colon) {
            const char *port_text = last_colon + 1;
            if (*port_text >= '0' && *port_text <= '9') {
                char *end = NULL;
                unsigned long value = strtoul(port_text, &end, 10);
                if (!end || *end != '\0' || value == 0u || value > 65535ul) {
                    return WUBU_OS_EGRESS_EHOST;
                }
                port = (uint16_t)value;
                host_end = last_colon;
            }
        }
        size_t host_len = (size_t)(host_end - authority);
        if (host_len == 0u || host_len >= sizeof(host)) {
            return WUBU_OS_EGRESS_EHOST;
        }
        memcpy(host, authority, host_len);
        host[host_len] = '\0';
    }

    int rc = normalize_host(host, false, out_host, out_host_cap);
    if (rc != WUBU_OS_EGRESS_OK) {
        return rc;
    }
    *out_port = port;
    return WUBU_OS_EGRESS_OK;
}

static size_t next_token(const char *command, size_t offset, size_t *token_offset)
{
    static const char *delimiters = " \t\r\n;|&()<>'\"`";
    size_t len = strlen(command);
    while (offset < len && strchr(delimiters, command[offset]) != NULL) {
        offset++;
    }
    *token_offset = offset;
    while (offset < len && strchr(delimiters, command[offset]) == NULL) {
        offset++;
    }
    return offset;
}

static bool token_is_network_tool(const char *token, size_t len)
{
    static const char *tools[] = {
        "curl", "wget", "nc", "ncat", "netcat", "ssh", "scp", "sftp",
        "dig", "nslookup", "host", "ping", "telnet", "ftp"
    };
    size_t base = 0u;
    for (size_t index = 0u; index < len; index++) {
        if (token[index] == '/') {
            base = index + 1u;
        }
    }
    size_t base_len = len - base;
    for (size_t index = 0u; index < sizeof(tools) / sizeof(tools[0]); index++) {
        size_t tool_len = strlen(tools[index]);
        if (tool_len == base_len &&
            strncmp(token + base, tools[index], base_len) == 0) {
            return true;
        }
    }
    return false;
}

static bool token_is_digits(const char *token, size_t len)
{
    if (len == 0u) {
        return false;
    }
    for (size_t index = 0u; index < len; index++) {
        if (token[index] < '0' || token[index] > '9') {
            return false;
        }
    }
    return true;
}

static uint16_t peek_detached_port(const char *command, size_t len, size_t offset)
{
    while (offset < len) {
        size_t token_offset = 0u;
        offset = next_token(command, offset, &token_offset);
        size_t token_len = offset - token_offset;
        if (token_len == 0u) {
            continue;
        }
        const char *token = command + token_offset;
        if (!token_is_digits(token, token_len)) {
            return 0u;
        }
        unsigned long value = strtoul(token, NULL, 10);
        if (value == 0ul || value > 65535ul) {
            return 0u;
        }
        return (uint16_t)value;
    }
    return 0u;
}

static bool token_has_scheme(const char *token, size_t len)
{
    if (len < 4u) {
        return false;
    }
    for (size_t index = 0u; index + 2u < len; index++) {
        if (token[index] == ':' && token[index + 1u] == '/' &&
            token[index + 2u] == '/') {
            return true;
        }
    }
    return false;
}

int wubu_os_egress_extract_host(const char *command, char *out_host,
                                size_t out_host_cap, uint16_t *out_port)
{
    if (!command || !out_host || !out_port || out_host_cap == 0u) {
        return WUBU_OS_EGRESS_EINVAL;
    }
    size_t len = strlen(command);
    size_t offset = 0u;

    while (offset < len) {
        size_t token_offset = 0u;
        offset = next_token(command, offset, &token_offset);
        size_t token_len = offset - token_offset;
        if (token_len == 0u || !token_has_scheme(command + token_offset, token_len)) {
            continue;
        }
        if (parse_host_token(command + token_offset, token_len, out_host,
                             out_host_cap, out_port) == WUBU_OS_EGRESS_OK) {
            return WUBU_OS_EGRESS_OK;
        }
    }

    offset = 0u;
    bool saw_tool = false;
    while (offset < len) {
        size_t token_offset = 0u;
        offset = next_token(command, offset, &token_offset);
        size_t token_len = offset - token_offset;
        if (token_len == 0u) {
            continue;
        }
        const char *token = command + token_offset;
        if (token_is_network_tool(token, token_len)) {
            saw_tool = true;
            continue;
        }
        if (!saw_tool || token[0] == '-' ||
            token_is_digits(token, token_len)) {
            continue;
        }
        if (parse_host_token(token, token_len, out_host, out_host_cap,
                             out_port) == WUBU_OS_EGRESS_OK) {
            if (*out_port == 0u) {
                *out_port = peek_detached_port(command, len, offset);
            }
            return WUBU_OS_EGRESS_OK;
        }
        saw_tool = false;
    }
    return WUBU_OS_EGRESS_EHOST;
}

int wubu_os_egress_check_command(WuBuOSEgress *egress, uint32_t channel,
                                 uint64_t request_id, const char *command,
                                 WuBuOSEgressDecision *decision)
{
    if (!egress || !command || !decision || !egress->trace || !egress->allowed) {
        return WUBU_OS_EGRESS_EINVAL;
    }
    memset(decision, 0, sizeof(*decision));
    if (!channel_is_valid(channel)) {
        finalize_decision(egress, channel, request_id, digest_host(""), 0u, false,
                          WUBU_OS_EGRESS_REASON_INVALID_CHANNEL, decision);
        return WUBU_OS_EGRESS_OK;
    }

    bool found = false;
    bool all_allowed = true;
    bool have_first_deny = false;
    WuBuOSEgressDecision first_deny;
    WuBuOSEgressDecision last;
    memset(&first_deny, 0, sizeof(first_deny));
    memset(&last, 0, sizeof(last));

    size_t len = strlen(command);
    size_t offset = 0u;

    /* Pass 1: every token containing a URL scheme is an egress destination. */
    while (offset < len) {
        size_t token_offset = 0u;
        offset = next_token(command, offset, &token_offset);
        size_t token_len = offset - token_offset;
        if (token_len == 0u) {
            continue;
        }
        const char *token = command + token_offset;
        if (!token_has_scheme(token, token_len)) {
            continue;
        }
        char host[WUBU_OS_EGRESS_HOST_MAX];
        uint16_t port = 0u;
        if (parse_host_token(token, token_len, host, sizeof(host), &port) !=
            WUBU_OS_EGRESS_OK) {
            continue;
        }
        WuBuOSEgressRequest request;
        request.channel = channel;
        request.request_id = request_id;
        request.host = host;
        request.port = port;
        WuBuOSEgressDecision current;
        if (wubu_os_egress_check(egress, &request, &current) != WUBU_OS_EGRESS_OK) {
            return WUBU_OS_EGRESS_EINVAL;
        }
        found = true;
        last = current;
        if (!current.allowed) {
            if (!have_first_deny) {
                first_deny = current;
                have_first_deny = true;
            }
            all_allowed = false;
        }
    }

    /* Pass 2: bare targets following a known network tool. */
    if (!found) {
        offset = 0u;
        bool saw_tool = false;
        while (offset < len) {
            size_t token_offset = 0u;
            offset = next_token(command, offset, &token_offset);
            size_t token_len = offset - token_offset;
            if (token_len == 0u) {
                continue;
            }
            const char *token = command + token_offset;
            if (token_is_network_tool(token, token_len)) {
                saw_tool = true;
                continue;
            }
            if (!saw_tool || token[0] == '-' ||
                token_is_digits(token, token_len)) {
                continue;
            }
            char host[WUBU_OS_EGRESS_HOST_MAX];
            uint16_t port = 0u;
            if (parse_host_token(token, token_len, host, sizeof(host), &port) !=
                WUBU_OS_EGRESS_OK) {
                continue;
            }
            if (port == 0u) {
                port = peek_detached_port(command, len, offset);
            }
            WuBuOSEgressRequest request;
            request.channel = channel;
            request.request_id = request_id;
            request.host = host;
            request.port = port;
            WuBuOSEgressDecision current;
            if (wubu_os_egress_check(egress, &request, &current) !=
                WUBU_OS_EGRESS_OK) {
                return WUBU_OS_EGRESS_EINVAL;
            }
            found = true;
            last = current;
            if (!current.allowed) {
                first_deny = current;
                have_first_deny = true;
                all_allowed = false;
            }
            break;
        }
    }

    if (!found) {
        finalize_decision(egress, channel, request_id, digest_host(""), 0u, false,
                          WUBU_OS_EGRESS_REASON_NO_DESTINATION, decision);
        return WUBU_OS_EGRESS_OK;
    }
    *decision = all_allowed ? last : first_deny;
    return WUBU_OS_EGRESS_OK;
}

uint32_t wubu_os_egress_trace_len(const WuBuOSEgress *egress)
{
    if (!egress) {
        return 0u;
    }
    return egress->trace_stored;
}

int wubu_os_egress_trace_get(const WuBuOSEgress *egress, uint32_t index,
                             WuBuOSEgressTraceEntry *out)
{
    if (!egress || !out || !egress->trace || index >= egress->trace_stored) {
        return WUBU_OS_EGRESS_EINVAL;
    }
    uint32_t start = (egress->trace_next + egress->trace_cap -
                      egress->trace_stored) % egress->trace_cap;
    uint32_t position = (start + index) % egress->trace_cap;
    *out = egress->trace[position];
    return WUBU_OS_EGRESS_OK;
}

uint64_t wubu_os_egress_trace_digest(const WuBuOSEgress *egress)
{
    if (!egress) {
        return 0u;
    }
    uint64_t hash = egress->chain;
    hash = fnv_mix_u64(hash, egress->total_decisions);
    hash = fnv_mix_u64(hash, egress->trace_stored);
    return hash;
}