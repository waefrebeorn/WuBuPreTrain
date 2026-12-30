#ifndef WUBU_JSON_UTIL_H
#define WUBU_JSON_UTIL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>

/* Writes s escaped for a JSON string body (no surrounding quotes) to fp. */
void wubu_json_escape_fp(FILE *fp, const char *s);

/* Writes s as a complete quoted JSON string to fp. */
void wubu_json_write_quoted(FILE *fp, const char *s);

/* Escapes src into dst as a NUL-terminated JSON string body.
 * Returns true when the whole input fit; on truncation dst still holds a
 * valid NUL-terminated prefix and false is returned. */
bool wubu_json_escape_buf(char *dst, size_t cap, const char *src);

#endif