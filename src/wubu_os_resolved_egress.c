/*
 * wubu_os_resolved_egress.c -- Resolved-address egress guard for WuBuOS.
 *
 * The hostname egress policy decides whether a destination name is allowed.
 * This module decides whether the address that name actually resolves to is
 * safe to dial, pins the accepted address set at check time and refuses a
 * connect that lands on any other address (closing DNS rebinding).
 *
 * Every decision is appended to a deterministic hash-chained trace keyed by
 * the caller's request id, so the same trace can be replayed as wizard-
 * training data.
 */
#include "wubu_os_resolved_egress.h"

#include <arpa/inet.h>
#include <netdb.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>

static uint64_t fnv_offset(void)
{
    return 1469598103934665603ull;
}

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

static bool all_zero(const uint8_t *bytes, size_t count)
{
    for (size_t index = 0; index < count; index++) {
        if (bytes[index] != 0u) {
            return false;
        }
    }
    return true;
}

static uint64_t digest_host(const char *host)
{
    uint64_t hash = fnv_offset();
    if (host) {
        hash = fnv_mix_bytes(hash, host, strlen(host));
    }
    return hash;
}

static uint64_t digest_addresses(const WuBuOSResolvedEgressAddr *addresses,
                                 uint32_t count)
{
    uint64_t hash = fnv_offset();
    hash = fnv_mix_u64(hash, (uint64_t)count);
    for (uint32_t index = 0; index < count; index++) {
        hash = fnv_mix_u64(hash, (uint64_t)addresses[index].family);
        hash = fnv_mix_bytes(hash, addresses[index].bytes, 16u);
    }
    return hash;
}

static uint64_t pin_digest(uint64_t seed, const char *host, uint16_t port,
                           const WuBuOSResolvedEgressAddr *addresses,
                           uint32_t count)
{
    uint64_t hash = fnv_offset();
    hash = fnv_mix_u64(hash, seed);
    hash = fnv_mix_bytes(hash, host, strlen(host));
    hash = fnv_mix_u64(hash, (uint64_t)port);
    hash = fnv_mix_u64(hash, (uint64_t)count);
    for (uint32_t index = 0; index < count; index++) {
        hash = fnv_mix_u64(hash, (uint64_t)addresses[index].family);
        hash = fnv_mix_bytes(hash, addresses[index].bytes, 16u);
    }
    return hash;
}

static bool host_char_ok(unsigned char ch)
{
    if ((ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9')) {
        return true;
    }
    return ch == '.' || ch == '-' || ch == '_' || ch == ':' || ch == '[' || ch == ']';
}

static int normalize_host(const char *input, char *out, size_t cap)
{
    if (!input || !out || cap == 0u) {
        return WUBU_OS_RESOLVED_EGRESS_EINVAL;
    }
    size_t len = strlen(input);
    if (len == 0u) {
        return WUBU_OS_RESOLVED_EGRESS_EINVAL;
    }
    if (len > 1u && input[len - 1u] == '.') {
        len--;
    }
    if (len == 0u || len >= cap) {
        return WUBU_OS_RESOLVED_EGRESS_EINVAL;
    }
    for (size_t index = 0; index < len; index++) {
        unsigned char ch = (unsigned char)input[index];
        if (ch >= 'A' && ch <= 'Z') {
            ch = (unsigned char)(ch + ('a' - 'A'));
        }
        if (!host_char_ok(ch)) {
            return WUBU_OS_RESOLVED_EGRESS_EINVAL;
        }
        out[index] = (char)ch;
    }
    out[len] = '\0';
    if (out[0] == '.') {
        return WUBU_OS_RESOLVED_EGRESS_EINVAL;
    }
    for (size_t index = 0u; index + 1u < len; index++) {
        if (out[index] == '.' && out[index + 1u] == '.') {
            return WUBU_OS_RESOLVED_EGRESS_EINVAL;
        }
    }
    return WUBU_OS_RESOLVED_EGRESS_OK;
}

static uint32_t classify_v4(const uint8_t bytes[4])
{
    uint32_t value = ((uint32_t)bytes[0] << 24) |
                     ((uint32_t)bytes[1] << 16) |
                     ((uint32_t)bytes[2] << 8) |
                     (uint32_t)bytes[3];
    uint32_t mask = WUBU_OS_RESOLVED_EGRESS_CLASS_GLOBAL;
    if ((value & 0xff000000u) == 0x00000000u) {
        mask |= WUBU_OS_RESOLVED_EGRESS_CLASS_UNSPECIFIED;
    }
    if ((value & 0xff000000u) == 0x7f000000u) {
        mask |= WUBU_OS_RESOLVED_EGRESS_CLASS_LOOPBACK;
    }
    if ((value & 0xff000000u) == 0x0a000000u ||
        (value & 0xfff00000u) == 0xac100000u ||
        (value & 0xffff0000u) == 0xc0a80000u) {
        mask |= WUBU_OS_RESOLVED_EGRESS_CLASS_PRIVATE;
    }
    if ((value & 0xffff0000u) == 0xa9fe0000u) {
        mask |= WUBU_OS_RESOLVED_EGRESS_CLASS_LINK_LOCAL;
    }
    if (value == 0xa9fea9feu || value == 0xa9feaa02u) {
        mask |= WUBU_OS_RESOLVED_EGRESS_CLASS_METADATA;
    }
    if ((value & 0xffffff00u) == 0xc0000000u ||   /* 192.0.0.0/24 IETF      */
        (value & 0xffffff00u) == 0xc0000200u ||   /* 192.0.2.0/24 TEST-NET1 */
        (value & 0xffffff00u) == 0xc0586300u ||   /* 192.88.99.0/24 6to4    */
        (value & 0xfffe0000u) == 0xc6120000u ||   /* 198.18.0.0/15 bench    */
        (value & 0xffffff00u) == 0xc6336400u ||   /* 198.51.100.0/24 TEST2  */
        (value & 0xffffff00u) == 0xcb007100u ||   /* 203.0.113.0/24 TEST3   */
        (value & 0xf0000000u) == 0xf0000000u) {   /* 240.0.0.0/4 reserved   */
        mask |= WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED;
    }
    if ((value & 0xffffffc0u) == 0x64400000u) {
        mask |= WUBU_OS_RESOLVED_EGRESS_CLASS_CGNAT;
    }
    if ((value & 0xf0000000u) == 0xe0000000u) {
        mask |= WUBU_OS_RESOLVED_EGRESS_CLASS_MULTICAST;
    }
    if (value == 0xffffffffu) {
        mask |= WUBU_OS_RESOLVED_EGRESS_CLASS_BROADCAST;
    }
    return mask;
}

static uint32_t classify_v6(const uint8_t bytes[16])
{
    uint32_t mask = WUBU_OS_RESOLVED_EGRESS_CLASS_GLOBAL;
    if (all_zero(bytes, 16u)) {
        return WUBU_OS_RESOLVED_EGRESS_CLASS_UNSPECIFIED;
    }
    if (all_zero(bytes, 15u) && bytes[15] == 1u) {
        return WUBU_OS_RESOLVED_EGRESS_CLASS_LOOPBACK;
    }
    if (bytes[0] == 0xfeu && (bytes[1] & 0xc0u) == 0x80u) {
        mask |= WUBU_OS_RESOLVED_EGRESS_CLASS_LINK_LOCAL;
    }
    if ((bytes[0] & 0xfeu) == 0xfcu) {
        mask |= WUBU_OS_RESOLVED_EGRESS_CLASS_PRIVATE;
    }
    if (bytes[0] == 0xffu) {
        mask |= WUBU_OS_RESOLVED_EGRESS_CLASS_MULTICAST;
    }
    if (bytes[0] == 0xfdu && bytes[1] == 0x00u && bytes[2] == 0x0eu &&
        bytes[3] == 0xc2u && all_zero(bytes + 4, 10u) &&
        bytes[14] == 0x02u && bytes[15] == 0x54u) {
        mask |= WUBU_OS_RESOLVED_EGRESS_CLASS_METADATA;
    }
    if (bytes[0] == 0x20u && bytes[1] == 0x01u &&
        (bytes[2] & 0xfeu) == 0x00u) {                /* 2001::/23 IETF      */
        mask |= WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED;
    }
    if (bytes[0] == 0x20u && bytes[1] == 0x01u &&
        bytes[2] == 0x0du && bytes[3] == 0xb8u) {     /* 2001:db8::/32 doc   */
        mask |= WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED;
    }
    if (bytes[0] == 0x3fu && bytes[1] == 0xffu &&
        (bytes[2] & 0xf0u) == 0x00u) {                /* 3fff::/20 doc       */
        mask |= WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED;
    }
    if (bytes[0] == 0x01u && bytes[1] == 0x00u &&
        all_zero(bytes + 2, 6u)) {                    /* 100::/64 discard    */
        mask |= WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED;
    }
    if (bytes[0] == 0x20u && bytes[1] == 0x02u) {     /* 2002::/16 6to4      */
        mask |= WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED;
        mask |= classify_v4(bytes + 2);
    }
    if (bytes[0] == 0x00u && bytes[1] == 0x64u && bytes[2] == 0xffu &&
        bytes[3] == 0x9bu && bytes[4] == 0x00u && bytes[5] == 0x01u) {
        /* 64:ff9b:1::/48 local-use NAT64 embeds IPv4 in the low 32 bits. */
        mask |= WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED;
        mask |= classify_v4(bytes + 12);
    }
    return mask;
}

static void canonical_text(WuBuOSResolvedEgressAddr *addr)
{
    char buffer[WUBU_OS_RESOLVED_EGRESS_ADDR_TEXT_MAX];
    const void *source = (const void *)addr->bytes;
    int family = (addr->family == 4u) ? AF_INET : AF_INET6;
    if (inet_ntop(family, source, buffer, sizeof(buffer)) == NULL) {
        addr->text[0] = '\0';
        return;
    }
    size_t len = strlen(buffer);
    if (len >= sizeof(addr->text)) {
        len = sizeof(addr->text) - 1u;
    }
    memcpy(addr->text, buffer, len);
    addr->text[len] = '\0';
}

static void classify_addr(WuBuOSResolvedEgressAddr *addr)
{
    if (addr->family == 4u) {
        addr->class_mask = classify_v4(addr->bytes);
    } else {
        addr->class_mask = classify_v6(addr->bytes);
    }
    canonical_text(addr);
}

int wubu_os_resolved_egress_parse_address(const char *text,
                                          WuBuOSResolvedEgressAddr *out)
{
    if (!text || !out) {
        return WUBU_OS_RESOLVED_EGRESS_EINVAL;
    }
    memset(out, 0, sizeof(*out));
    size_t len = strlen(text);
    if (len == 0u || len >= 2u * WUBU_OS_RESOLVED_EGRESS_ADDR_TEXT_MAX) {
        return WUBU_OS_RESOLVED_EGRESS_EINVAL;
    }
    char buffer[2u * WUBU_OS_RESOLVED_EGRESS_ADDR_TEXT_MAX];
    memcpy(buffer, text, len + 1u);
    if (buffer[0] == '[' && buffer[len - 1u] == ']') {
        memmove(buffer, buffer + 1, len - 2u);
        buffer[len - 2u] = '\0';
        len -= 2u;
    }
    char *zone = strchr(buffer, '%');
    if (zone) {
        *zone = '\0';
    }
    if (buffer[0] == '\0') {
        return WUBU_OS_RESOLVED_EGRESS_EINVAL;
    }

    uint8_t v4[4];
    if (inet_pton(AF_INET, buffer, v4) == 1) {
        out->family = 4u;
        memcpy(out->bytes, v4, 4u);
        classify_addr(out);
        return WUBU_OS_RESOLVED_EGRESS_OK;
    }

    uint8_t v6[16];
    if (inet_pton(AF_INET6, buffer, v6) != 1) {
        return WUBU_OS_RESOLVED_EGRESS_EINVAL;
    }
    if (all_zero(v6, 16u) || (all_zero(v6, 15u) && v6[15] == 1u)) {
        out->family = 6u;
        memcpy(out->bytes, v6, 16u);
        classify_addr(out);
        return WUBU_OS_RESOLVED_EGRESS_OK;
    }
    bool mapped = all_zero(v6, 10u) && v6[10] == 0xffu && v6[11] == 0xffu;
    bool translated = all_zero(v6, 8u) && v6[8] == 0xffu && v6[9] == 0xffu &&
                      v6[10] == 0x00u && v6[11] == 0x00u;
    bool compatible = all_zero(v6, 12u);
    bool nat64 = v6[0] == 0x00u && v6[1] == 0x64u && v6[2] == 0xffu &&
                 v6[3] == 0x9bu && all_zero(v6 + 4, 8u);
    if (mapped || translated || compatible || nat64) {
        out->family = 4u;
        memcpy(out->bytes, v6 + 12, 4u);
    } else {
        out->family = 6u;
        memcpy(out->bytes, v6, 16u);
    }
    classify_addr(out);
    return WUBU_OS_RESOLVED_EGRESS_OK;
}

static bool block_matches(const WuBuOSResolvedEgressBlock *block,
                          const WuBuOSResolvedEgressAddr *addr)
{
    if (block->family != addr->family) {
        return false;
    }
    size_t full = (size_t)(block->prefix_len / 8u);
    uint8_t rem = (uint8_t)(block->prefix_len % 8u);
    if (full > 0u && memcmp(block->bytes, addr->bytes, full) != 0) {
        return false;
    }
    if (rem != 0u) {
        uint8_t mask = (uint8_t)(0xffu << (8u - rem));
        if ((block->bytes[full] & mask) != (addr->bytes[full] & mask)) {
            return false;
        }
    }
    return true;
}

int wubu_os_resolved_egress_add_block_cidr(WuBuOSResolvedEgress *re,
                                           const char *cidr)
{
    if (!re || !cidr || !re->blocks || re->block_cap == 0u) {
        return WUBU_OS_RESOLVED_EGRESS_EINVAL;
    }
    if (re->block_count >= re->block_cap) {
        return WUBU_OS_RESOLVED_EGRESS_EFULL;
    }
    size_t len = strlen(cidr);
    if (len == 0u || len >= 2u * WUBU_OS_RESOLVED_EGRESS_ADDR_TEXT_MAX) {
        return WUBU_OS_RESOLVED_EGRESS_EINVAL;
    }
    char buffer[2u * WUBU_OS_RESOLVED_EGRESS_ADDR_TEXT_MAX];
    memcpy(buffer, cidr, len + 1u);
    char *slash = strchr(buffer, '/');
    int prefix = -1;
    if (slash) {
        *slash = '\0';
        const char *digits = slash + 1;
        if (digits[0] == '\0') {
            return WUBU_OS_RESOLVED_EGRESS_EINVAL;
        }
        prefix = 0;
        for (size_t index = 0; digits[index] != '\0'; index++) {
            if (digits[index] < '0' || digits[index] > '9') {
                return WUBU_OS_RESOLVED_EGRESS_EINVAL;
            }
            prefix = prefix * 10 + (digits[index] - '0');
            if (prefix > 128) {
                return WUBU_OS_RESOLVED_EGRESS_EINVAL;
            }
        }
    }
    WuBuOSResolvedEgressBlock block;
    memset(&block, 0, sizeof(block));
    uint8_t v4[4];
    uint8_t v6[16];
    if (inet_pton(AF_INET, buffer, v4) == 1) {
        if (prefix < 0) {
            prefix = 32;
        }
        if (prefix > 32) {
            return WUBU_OS_RESOLVED_EGRESS_EINVAL;
        }
        block.family = 4u;
        memcpy(block.bytes, v4, 4u);
    } else if (inet_pton(AF_INET6, buffer, v6) == 1) {
        if (prefix < 0) {
            prefix = 128;
        }
        if (prefix > 128) {
            return WUBU_OS_RESOLVED_EGRESS_EINVAL;
        }
        block.family = 6u;
        memcpy(block.bytes, v6, 16u);
    } else {
        return WUBU_OS_RESOLVED_EGRESS_EINVAL;
    }
    block.prefix_len = (uint8_t)prefix;
    re->blocks[re->block_count++] = block;
    return WUBU_OS_RESOLVED_EGRESS_OK;
}

static uint32_t apply_extra_blocks(const WuBuOSResolvedEgress *re,
                                   WuBuOSResolvedEgressAddr *addresses,
                                   uint32_t count)
{
    uint32_t combined = 0u;
    for (uint32_t index = 0; index < count; index++) {
        for (uint32_t bidx = 0; bidx < re->block_count; bidx++) {
            if (block_matches(&re->blocks[bidx], &addresses[index])) {
                addresses[index].class_mask |= WUBU_OS_RESOLVED_EGRESS_CLASS_CUSTOM;
            }
        }
        combined |= addresses[index].class_mask;
    }
    return combined;
}

static bool addr_equal(const WuBuOSResolvedEgressAddr *lhs,
                       const WuBuOSResolvedEgressAddr *rhs)
{
    if (lhs->family != rhs->family) {
        return false;
    }
    size_t bytes = (lhs->family == 4u) ? 4u : 16u;
    return memcmp(lhs->bytes, rhs->bytes, bytes) == 0;
}

static void finalize(WuBuOSResolvedEgress *re, uint32_t phase,
                     uint64_t request_id, uint64_t host_digest,
                     uint64_t address_digest, uint16_t port,
                     uint32_t class_mask, uint32_t address_count,
                     bool allowed, uint32_t reason,
                     WuBuOSResolvedEgressDecision *decision)
{
    uint64_t seq = re->total_decisions;
    uint64_t chain = re->chain;
    chain = fnv_mix_u64(chain, seq);
    chain = fnv_mix_u64(chain, request_id);
    chain = fnv_mix_u64(chain, host_digest);
    chain = fnv_mix_u64(chain, address_digest);
    chain = fnv_mix_u64(chain, (uint64_t)phase);
    chain = fnv_mix_u64(chain, (uint64_t)port);
    chain = fnv_mix_u64(chain, (uint64_t)class_mask);
    chain = fnv_mix_u64(chain, (uint64_t)reason);
    chain = fnv_mix_u64(chain, allowed ? 1u : 0u);
    re->chain = chain;

    if (re->trace && re->trace_cap > 0u) {
        WuBuOSResolvedEgressTraceEntry entry;
        memset(&entry, 0, sizeof(entry));
        entry.seq = seq;
        entry.request_id = request_id;
        entry.host_digest = host_digest;
        entry.address_digest = address_digest;
        entry.chain_hash = chain;
        entry.phase = phase;
        entry.reason = reason;
        entry.port = (uint32_t)port;
        entry.class_mask = class_mask;
        entry.address_count = address_count;
        entry.allowed = allowed;
        re->trace[re->trace_next] = entry;
        re->trace_next = (re->trace_next + 1u) % re->trace_cap;
        if (re->trace_stored < re->trace_cap) {
            re->trace_stored++;
        }
    }
    re->total_decisions++;

    if (decision) {
        memset(decision, 0, sizeof(*decision));
        decision->allowed = allowed;
        decision->reason = reason;
        decision->phase = phase;
        decision->seq = seq;
        decision->host_digest = host_digest;
        decision->address_digest = address_digest;
        decision->chain_hash = chain;
        decision->class_mask = class_mask;
    }
}

static void store_pin(WuBuOSResolvedEgress *re,
                      const WuBuOSResolvedEgressPin *pin)
{
    if (!re->pins || re->pins_cap == 0u) {
        return;
    }
    re->pins[re->pins_next] = *pin;
    re->pins_next = (re->pins_next + 1u) % re->pins_cap;
    if (re->pins_count < re->pins_cap) {
        re->pins_count++;
    }
}

static const WuBuOSResolvedEgressPin *find_pin(const WuBuOSResolvedEgress *re,
                                               uint64_t pin_id)
{
    if (!re->pins) {
        return NULL;
    }
    for (uint32_t index = 0; index < re->pins_count; index++) {
        if (re->pins[index].valid && re->pins[index].pin_id == pin_id) {
            return &re->pins[index];
        }
    }
    return NULL;
}

static bool pin_content_matches(const WuBuOSResolvedEgressPin *lhs,
                                const WuBuOSResolvedEgressPin *rhs)
{
    if (lhs->pin_id != rhs->pin_id || lhs->port != rhs->port ||
        lhs->address_count != rhs->address_count ||
        strcmp(lhs->host, rhs->host) != 0) {
        return false;
    }
    for (uint32_t index = 0; index < lhs->address_count; index++) {
        if (!addr_equal(&lhs->addresses[index], &rhs->addresses[index])) {
            return false;
        }
    }
    return true;
}

void wubu_os_resolved_egress_default_config(WuBuOSResolvedEgressCfg *cfg)
{
    if (!cfg) {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_pins = 32u;
    cfg->max_trace = 256u;
    cfg->max_blocks = 16u;
    cfg->blocked_classes =
        WUBU_OS_RESOLVED_EGRESS_CLASS_LOOPBACK |
        WUBU_OS_RESOLVED_EGRESS_CLASS_PRIVATE |
        WUBU_OS_RESOLVED_EGRESS_CLASS_LINK_LOCAL |
        WUBU_OS_RESOLVED_EGRESS_CLASS_METADATA |
        WUBU_OS_RESOLVED_EGRESS_CLASS_UNSPECIFIED |
        WUBU_OS_RESOLVED_EGRESS_CLASS_CGNAT |
        WUBU_OS_RESOLVED_EGRESS_CLASS_MULTICAST |
        WUBU_OS_RESOLVED_EGRESS_CLASS_BROADCAST |
        WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED;
    cfg->seed = 0x9e3779b97f4a7c15ull;
}

int wubu_os_resolved_egress_validate_config(
    const WuBuOSResolvedEgressCfg *cfg)
{
    if (!cfg) {
        return WUBU_OS_RESOLVED_EGRESS_EINVAL;
    }
    if (cfg->max_pins == 0u || cfg->max_trace == 0u ||
        cfg->max_blocks == 0u) {
        return WUBU_OS_RESOLVED_EGRESS_EINVAL;
    }
    return WUBU_OS_RESOLVED_EGRESS_OK;
}

int wubu_os_resolved_egress_init(WuBuOSResolvedEgress *re,
                                 const WuBuOSResolvedEgressCfg *cfg)
{
    if (!re || wubu_os_resolved_egress_validate_config(cfg) !=
                   WUBU_OS_RESOLVED_EGRESS_OK) {
        return WUBU_OS_RESOLVED_EGRESS_EINVAL;
    }
    memset(re, 0, sizeof(*re));
    re->pins = (WuBuOSResolvedEgressPin *)calloc(
        cfg->max_pins, sizeof(*re->pins));
    re->trace = (WuBuOSResolvedEgressTraceEntry *)calloc(
        cfg->max_trace, sizeof(*re->trace));
    re->blocks = (WuBuOSResolvedEgressBlock *)calloc(
        cfg->max_blocks, sizeof(*re->blocks));
    if (!re->pins || !re->trace || !re->blocks) {
        free(re->pins);
        free(re->trace);
        free(re->blocks);
        memset(re, 0, sizeof(*re));
        return WUBU_OS_RESOLVED_EGRESS_ENOMEM;
    }
    re->resolver = cfg->resolver;
    re->resolver_user = cfg->resolver_user;
    re->max_pins = cfg->max_pins;
    re->blocked_classes = cfg->blocked_classes;
    re->seed = cfg->seed;
    re->chain = fnv_mix_u64(fnv_offset(), cfg->seed);
    re->pins_cap = cfg->max_pins;
    re->trace_cap = cfg->max_trace;
    re->block_cap = cfg->max_blocks;
    return WUBU_OS_RESOLVED_EGRESS_OK;
}

void wubu_os_resolved_egress_destroy(WuBuOSResolvedEgress *re)
{
    if (!re) {
        return;
    }
    free(re->pins);
    free(re->trace);
    free(re->blocks);
    memset(re, 0, sizeof(*re));
}

int wubu_os_resolved_egress_check(WuBuOSResolvedEgress *re,
                                  const WuBuOSResolvedEgressRequest *request,
                                  WuBuOSResolvedEgressDecision *decision,
                                  WuBuOSResolvedEgressPin *pin_out)
{
    if (!re || !request || !decision) {
        return WUBU_OS_RESOLVED_EGRESS_EINVAL;
    }
    memset(decision, 0, sizeof(*decision));
    if (pin_out) {
        memset(pin_out, 0, sizeof(*pin_out));
    }

    char host[WUBU_OS_RESOLVED_EGRESS_HOST_MAX];
    if (normalize_host(request->host, host, sizeof(host)) !=
        WUBU_OS_RESOLVED_EGRESS_OK) {
        finalize(re, WUBU_OS_RESOLVED_EGRESS_PHASE_CHECK,
                 request->request_id, digest_host(""), 0u, request->port,
                 0u, 0u, false,
                 WUBU_OS_RESOLVED_EGRESS_REASON_INVALID_HOST, decision);
        return WUBU_OS_RESOLVED_EGRESS_OK;
    }
    uint64_t host_digest = digest_host(host);
    if (!request->name_allowed) {
        finalize(re, WUBU_OS_RESOLVED_EGRESS_PHASE_CHECK,
                 request->request_id, host_digest, 0u, request->port,
                 0u, 0u, false,
                 WUBU_OS_RESOLVED_EGRESS_REASON_NAME_NOT_ALLOWED, decision);
        return WUBU_OS_RESOLVED_EGRESS_OK;
    }

    char resolved[WUBU_OS_RESOLVED_EGRESS_MAX_ADDRS]
                 [WUBU_OS_RESOLVED_EGRESS_ADDR_TEXT_MAX];
    const char *local_ptrs[WUBU_OS_RESOLVED_EGRESS_MAX_ADDRS];
    const char *const *addresses = request->addresses;
    uint32_t count = request->address_count;
    if ((!addresses || count == 0u) && re->resolver) {
        uint32_t got = 0u;
        memset(resolved, 0, sizeof(resolved));
        int rrc = re->resolver(host, re->resolver_user, resolved,
                               WUBU_OS_RESOLVED_EGRESS_MAX_ADDRS, &got);
        if (rrc != 0) {
            finalize(re, WUBU_OS_RESOLVED_EGRESS_PHASE_CHECK,
                     request->request_id, host_digest, 0u, request->port,
                     0u, 0u, false,
                     WUBU_OS_RESOLVED_EGRESS_REASON_RESOLVER_FAILED, decision);
            return WUBU_OS_RESOLVED_EGRESS_OK;
        }
        if (got > WUBU_OS_RESOLVED_EGRESS_MAX_ADDRS) {
            finalize(re, WUBU_OS_RESOLVED_EGRESS_PHASE_CHECK,
                     request->request_id, host_digest, 0u, request->port,
                     0u, got, false,
                     WUBU_OS_RESOLVED_EGRESS_REASON_TOO_MANY_ADDRESSES, decision);
            return WUBU_OS_RESOLVED_EGRESS_OK;
        }
        for (uint32_t index = 0; index < got; index++) {
            local_ptrs[index] = resolved[index];
        }
        addresses = local_ptrs;
        count = got;
    }

    if (!addresses || count == 0u) {
        finalize(re, WUBU_OS_RESOLVED_EGRESS_PHASE_CHECK,
                 request->request_id, host_digest, 0u, request->port,
                 0u, 0u, false,
                 WUBU_OS_RESOLVED_EGRESS_REASON_NO_ADDRESSES, decision);
        return WUBU_OS_RESOLVED_EGRESS_OK;
    }
    if (count > WUBU_OS_RESOLVED_EGRESS_MAX_ADDRS) {
        finalize(re, WUBU_OS_RESOLVED_EGRESS_PHASE_CHECK,
                 request->request_id, host_digest, 0u, request->port,
                 0u, count, false,
                 WUBU_OS_RESOLVED_EGRESS_REASON_TOO_MANY_ADDRESSES, decision);
        return WUBU_OS_RESOLVED_EGRESS_OK;
    }

    WuBuOSResolvedEgressAddr parsed[WUBU_OS_RESOLVED_EGRESS_MAX_ADDRS];
    memset(parsed, 0, sizeof(parsed));
    for (uint32_t index = 0; index < count; index++) {
        if (wubu_os_resolved_egress_parse_address(addresses[index],
                                                  &parsed[index]) !=
            WUBU_OS_RESOLVED_EGRESS_OK) {
            finalize(re, WUBU_OS_RESOLVED_EGRESS_PHASE_CHECK,
                     request->request_id, host_digest, 0u, request->port,
                     0u, index, false,
                     WUBU_OS_RESOLVED_EGRESS_REASON_INVALID_ADDRESS, decision);
            return WUBU_OS_RESOLVED_EGRESS_OK;
        }
    }

    uint32_t union_mask = apply_extra_blocks(re, parsed, count);
    uint64_t address_digest = digest_addresses(parsed, count);
    if ((union_mask &
         (re->blocked_classes | WUBU_OS_RESOLVED_EGRESS_CLASS_CUSTOM)) != 0u) {
        finalize(re, WUBU_OS_RESOLVED_EGRESS_PHASE_CHECK,
                 request->request_id, host_digest, address_digest,
                 request->port, union_mask, count, false,
                 WUBU_OS_RESOLVED_EGRESS_REASON_BLOCKED_ADDRESS, decision);
        return WUBU_OS_RESOLVED_EGRESS_OK;
    }

    finalize(re, WUBU_OS_RESOLVED_EGRESS_PHASE_CHECK,
             request->request_id, host_digest, address_digest,
             request->port, union_mask, count, true,
             WUBU_OS_RESOLVED_EGRESS_REASON_ALLOWED, decision);

    if (pin_out) {
        WuBuOSResolvedEgressPin pin;
        memset(&pin, 0, sizeof(pin));
        pin.pin_id = pin_digest(re->seed, host, request->port, parsed, count);
        pin.request_id = request->request_id;
        pin.chain_hash = decision->chain_hash;
        size_t host_len = strlen(host);
        memcpy(pin.host, host, host_len + 1u);
        pin.port = request->port;
        pin.address_count = count;
        pin.class_mask = union_mask;
        memcpy(pin.addresses, parsed, count * sizeof(parsed[0]));
        pin.valid = true;
        store_pin(re, &pin);
        *pin_out = pin;
    }
    return WUBU_OS_RESOLVED_EGRESS_OK;
}

int wubu_os_resolved_egress_connect(WuBuOSResolvedEgress *re,
                                    const WuBuOSResolvedEgressPin *pin,
                                    const WuBuOSResolvedEgressConnect *connect,
                                    WuBuOSResolvedEgressDecision *decision)
{
    if (!re || !pin || !connect || !decision) {
        return WUBU_OS_RESOLVED_EGRESS_EINVAL;
    }
    memset(decision, 0, sizeof(*decision));

    WuBuOSResolvedEgressAddr dialed;
    if (!connect->address ||
        wubu_os_resolved_egress_parse_address(connect->address, &dialed) !=
            WUBU_OS_RESOLVED_EGRESS_OK) {
        finalize(re, WUBU_OS_RESOLVED_EGRESS_PHASE_CONNECT,
                 connect->request_id, digest_host(pin->host), 0u, connect->port,
                 0u, 0u, false,
                 WUBU_OS_RESOLVED_EGRESS_REASON_INVALID_ADDRESS, decision);
        return WUBU_OS_RESOLVED_EGRESS_OK;
    }
    uint64_t address_digest = digest_addresses(&dialed, 1u);
    uint64_t host_digest = digest_host(pin->host);

    char connected_host[WUBU_OS_RESOLVED_EGRESS_HOST_MAX];
    if (connect->host) {
        if (normalize_host(connect->host, connected_host,
                           sizeof(connected_host)) !=
            WUBU_OS_RESOLVED_EGRESS_OK) {
            finalize(re, WUBU_OS_RESOLVED_EGRESS_PHASE_CONNECT,
                     connect->request_id, host_digest, address_digest,
                     connect->port, 0u, 1u, false,
                     WUBU_OS_RESOLVED_EGRESS_REASON_INVALID_HOST, decision);
            return WUBU_OS_RESOLVED_EGRESS_OK;
        }
        host_digest = digest_host(connected_host);
    }

    if (!pin->valid || pin->address_count == 0u ||
        pin->address_count > WUBU_OS_RESOLVED_EGRESS_MAX_ADDRS ||
        memchr(pin->host, '\0', sizeof(pin->host)) == NULL) {
        finalize(re, WUBU_OS_RESOLVED_EGRESS_PHASE_CONNECT,
                 connect->request_id, host_digest, address_digest,
                 connect->port, 0u, 1u, false,
                 WUBU_OS_RESOLVED_EGRESS_REASON_PIN_INVALID, decision);
        return WUBU_OS_RESOLVED_EGRESS_OK;
    }
    uint64_t expected_id = pin_digest(re->seed, pin->host, pin->port,
                                      pin->addresses, pin->address_count);
    if (pin->pin_id != expected_id) {
        finalize(re, WUBU_OS_RESOLVED_EGRESS_PHASE_CONNECT,
                 connect->request_id, host_digest, address_digest,
                 connect->port, 0u, 1u, false,
                 WUBU_OS_RESOLVED_EGRESS_REASON_PIN_INVALID, decision);
        return WUBU_OS_RESOLVED_EGRESS_OK;
    }
    const WuBuOSResolvedEgressPin *stored = find_pin(re, pin->pin_id);
    if (!stored) {
        finalize(re, WUBU_OS_RESOLVED_EGRESS_PHASE_CONNECT,
                 connect->request_id, host_digest, address_digest,
                 connect->port, 0u, 1u, false,
                 WUBU_OS_RESOLVED_EGRESS_REASON_PIN_UNKNOWN, decision);
        return WUBU_OS_RESOLVED_EGRESS_OK;
    }
    if (!pin_content_matches(pin, stored)) {
        finalize(re, WUBU_OS_RESOLVED_EGRESS_PHASE_CONNECT,
                 connect->request_id, host_digest, address_digest,
                 connect->port, 0u, 1u, false,
                 WUBU_OS_RESOLVED_EGRESS_REASON_PIN_INVALID, decision);
        return WUBU_OS_RESOLVED_EGRESS_OK;
    }
    if (connect->host && strcmp(connected_host, stored->host) != 0) {
        finalize(re, WUBU_OS_RESOLVED_EGRESS_PHASE_CONNECT,
                 connect->request_id, host_digest, address_digest,
                 connect->port, 0u, 1u, false,
                 WUBU_OS_RESOLVED_EGRESS_REASON_HOST_MISMATCH, decision);
        return WUBU_OS_RESOLVED_EGRESS_OK;
    }
    if (connect->port != 0u && stored->port != 0u &&
        connect->port != stored->port) {
        finalize(re, WUBU_OS_RESOLVED_EGRESS_PHASE_CONNECT,
                 connect->request_id, host_digest, address_digest,
                 connect->port, 0u, 1u, false,
                 WUBU_OS_RESOLVED_EGRESS_REASON_PORT_MISMATCH, decision);
        return WUBU_OS_RESOLVED_EGRESS_OK;
    }

    bool matched = false;
    for (uint32_t index = 0; index < stored->address_count; index++) {
        if (addr_equal(&dialed, &stored->addresses[index])) {
            matched = true;
            break;
        }
    }
    if (!matched) {
        finalize(re, WUBU_OS_RESOLVED_EGRESS_PHASE_CONNECT,
                 connect->request_id, host_digest, address_digest,
                 connect->port, dialed.class_mask, 1u, false,
                 WUBU_OS_RESOLVED_EGRESS_REASON_REBOUND_ADDRESS, decision);
        return WUBU_OS_RESOLVED_EGRESS_OK;
    }

    uint32_t blocked_mask = dialed.class_mask;
    for (uint32_t bidx = 0; bidx < re->block_count; bidx++) {
        if (block_matches(&re->blocks[bidx], &dialed)) {
            blocked_mask |= WUBU_OS_RESOLVED_EGRESS_CLASS_CUSTOM;
        }
    }
    if ((blocked_mask & re->blocked_classes) != 0u ||
        (blocked_mask & WUBU_OS_RESOLVED_EGRESS_CLASS_CUSTOM) != 0u) {
        finalize(re, WUBU_OS_RESOLVED_EGRESS_PHASE_CONNECT,
                 connect->request_id, host_digest, address_digest,
                 connect->port, blocked_mask, 1u, false,
                 WUBU_OS_RESOLVED_EGRESS_REASON_BLOCKED_ADDRESS, decision);
        return WUBU_OS_RESOLVED_EGRESS_OK;
    }

    finalize(re, WUBU_OS_RESOLVED_EGRESS_PHASE_CONNECT,
             connect->request_id, host_digest, address_digest,
             connect->port, dialed.class_mask, 1u, true,
             WUBU_OS_RESOLVED_EGRESS_REASON_ALLOWED, decision);
    return WUBU_OS_RESOLVED_EGRESS_OK;
}

int wubu_os_resolved_egress_system_resolve(
    const char *host, void *user,
    char addresses[][WUBU_OS_RESOLVED_EGRESS_ADDR_TEXT_MAX],
    uint32_t max_addresses, uint32_t *out_count)
{
    (void)user;
    if (!host || !addresses || !out_count || max_addresses == 0u) {
        return WUBU_OS_RESOLVED_EGRESS_EINVAL;
    }
    *out_count = 0u;
    struct addrinfo hints;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo *result = NULL;
    if (getaddrinfo(host, NULL, &hints, &result) != 0 || !result) {
        if (result) {
            freeaddrinfo(result);
        }
        return WUBU_OS_RESOLVED_EGRESS_EINVAL;
    }
    uint32_t count = 0u;
    for (struct addrinfo *node = result;
         node != NULL && count < max_addresses;
         node = node->ai_next) {
        char buffer[INET6_ADDRSTRLEN];
        const void *source = NULL;
        if (node->ai_family == AF_INET) {
            const struct sockaddr_in *sa =
                (const struct sockaddr_in *)node->ai_addr;
            source = &sa->sin_addr;
        } else if (node->ai_family == AF_INET6) {
            const struct sockaddr_in6 *sa =
                (const struct sockaddr_in6 *)node->ai_addr;
            source = &sa->sin6_addr;
        } else {
            continue;
        }
        if (inet_ntop(node->ai_family, source, buffer, sizeof(buffer)) == NULL) {
            continue;
        }
        bool duplicate = false;
        for (uint32_t index = 0; index < count; index++) {
            if (strcmp(addresses[index], buffer) == 0) {
                duplicate = true;
                break;
            }
        }
        if (duplicate) {
            continue;
        }
        size_t len = strlen(buffer);
        if (len >= WUBU_OS_RESOLVED_EGRESS_ADDR_TEXT_MAX) {
            continue;
        }
        memcpy(addresses[count], buffer, len + 1u);
        count++;
    }
    freeaddrinfo(result);
    *out_count = count;
    return count > 0u ? WUBU_OS_RESOLVED_EGRESS_OK
                      : WUBU_OS_RESOLVED_EGRESS_EINVAL;
}

uint32_t wubu_os_resolved_egress_trace_len(
    const WuBuOSResolvedEgress *re)
{
    if (!re) {
        return 0u;
    }
    return re->trace_stored;
}

int wubu_os_resolved_egress_trace_get(
    const WuBuOSResolvedEgress *re, uint32_t index,
    WuBuOSResolvedEgressTraceEntry *out)
{
    if (!re || !out || !re->trace || index >= re->trace_stored) {
        return WUBU_OS_RESOLVED_EGRESS_EINVAL;
    }
    uint32_t start = (re->trace_next + re->trace_cap - re->trace_stored) %
                     re->trace_cap;
    uint32_t position = (start + index) % re->trace_cap;
    *out = re->trace[position];
    return WUBU_OS_RESOLVED_EGRESS_OK;
}

uint64_t wubu_os_resolved_egress_trace_digest(
    const WuBuOSResolvedEgress *re)
{
    if (!re) {
        return 0u;
    }
    uint64_t hash = re->chain;
    hash = fnv_mix_u64(hash, re->total_decisions);
    hash = fnv_mix_u64(hash, re->trace_stored);
    return hash;
}