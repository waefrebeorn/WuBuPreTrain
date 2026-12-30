/*
 * wubu_os_shell_tokenize.c -- command tokenizer, path-like test and deferred builtin table
 *
 * Leaf of the wubu_os_shell session manager; cross-leaf contracts
 * live in wubu_os_shell_internal.h.
 */
#include "wubu_os_shell_internal.h"

#include <stdio.h>
#include <ctype.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------------- */
/* Command tokenization + policy validation                                  */
/* ------------------------------------------------------------------------- */

void shell_tokenize(const char *cmd, ShellTokens *t)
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

bool shell_token_is_pathlike(const char *tok)
{
    if (tok[0] == '/') return true;
    if (strchr(tok, '/') != NULL) return true;
    if (strcmp(tok, ".") == 0 || strcmp(tok, "..") == 0) return true;
    return false;
}

/* Builtins that execute code immediately or defer it to a stored payload.
 * Any of these at command position defeats a static command-word scan. */
static const char *const shell_deferred_builtins[] = {
    "eval", "exec", "command", "builtin", ".", "source",
    "trap", "alias", "unalias", "enable", "fc", "function", "coproc",
    "bind", "complete", "compgen"
};

bool shell_token_is_deferred_builtin(const char *tok)
{
    for (size_t k = 0u;
         k < sizeof(shell_deferred_builtins) / sizeof(shell_deferred_builtins[0]);
         k++) {
        if (strcmp(tok, shell_deferred_builtins[k]) == 0) return true;
    }
    return false;
}
