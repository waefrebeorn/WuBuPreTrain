/*
 * omni_tokens_rgb_fixtures.h -- Frozen, version-pinned golden fixtures for
 * WUBU-0902 (tokens-as-RGB UTF-8 byte encoder parity).
 *
 * Do not edit fixture bytes in place. Bump
 * WUBU_OMNI_TOKENS_RGB_FIXTURE_VERSION when adding, removing, or changing
 * any fixture shape so parity tests stay version-pinned.
 */
#ifndef WUBU_OMNI_TOKENS_RGB_FIXTURES_H
#define WUBU_OMNI_TOKENS_RGB_FIXTURES_H

#include <stddef.h>
#include <stdint.h>

#define WUBU_OMNI_TOKENS_RGB_FIXTURE_VERSION   1u
#define WUBU_OMNI_TOKENS_RGB_FIXTURE_MAX_BYTES 32u

typedef struct {
    const char *name;
    uint8_t     data[WUBU_OMNI_TOKENS_RGB_FIXTURE_MAX_BYTES];
    size_t      len;
} WuBuOmniRgbFixtureShape;

static const WuBuOmniRgbFixtureShape kOmniRgbFixtureShapes[] = {
    { "empty", { 0u }, 0u },
    { "1b", { 0x41u }, 1u },
    { "2b", { 0x41u, 0x42u }, 2u },
    { "3b", { 0x41u, 0x42u, 0x43u }, 3u },
    { "4b", { 0x48u, 0x65u, 0x6Cu, 0x6Cu }, 4u },
    { "5b", { 0x48u, 0x65u, 0x6Cu, 0x6Cu, 0x6Fu }, 5u },
    { "6b", { 0x00u, 0x01u, 0x02u, 0x03u, 0x04u, 0x05u }, 6u },
    { "9b", { 0x00u, 0x01u, 0x02u, 0x03u, 0x04u, 0x05u, 0x06u, 0x07u, 0x08u }, 9u },
    { "12b", { 0x20u, 0x21u, 0x22u, 0x23u, 0x24u, 0x25u, 0x26u, 0x27u,
               0x28u, 0x29u, 0x2Au, 0x2Bu }, 12u },
    { "17b", { 0x30u, 0x31u, 0x32u, 0x33u, 0x34u, 0x35u, 0x36u, 0x37u,
               0x38u, 0x39u, 0x3Au, 0x3Bu, 0x3Cu, 0x3Du, 0x3Eu, 0x3Fu,
               0x40u }, 17u },
    { "utf8_multibyte", { 0x68u, 0xC3u, 0xA9u, 0x6Cu, 0x6Cu, 0x6Fu, 0x20u,
                          0xE4u, 0xB8u, 0x96u, 0xE7u, 0x95u, 0x8Cu,
                          0x21u }, 14u },
    { "nul_tail", { 0x41u, 0x42u, 0x00u }, 3u },
    { "invalid_utf8", { 0xFFu, 0xFEu, 0x80u }, 3u }
};

#define WUBU_OMNI_TOKENS_RGB_FIXTURE_SHAPE_COUNT \
    (sizeof(kOmniRgbFixtureShapes) / sizeof(kOmniRgbFixtureShapes[0]))

#endif /* WUBU_OMNI_TOKENS_RGB_FIXTURES_H */
