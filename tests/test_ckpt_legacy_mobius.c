/* Checkpoint legacy-load regression gate.
 *
 * 1. Saves a freshly initialised all-on model (no training) and reloads it:
 *    every tensor must load, none newly initialised, none skipped.
 * 2. Loads the legacy form of that checkpoint (mobius_proj tensor removed,
 *    produced by tests/test_ckpt_legacy_load.py) and requires the same, with
 *    mobius_proj reconstructed as the zero identity translation.
 * 3. Optionally loads host legacy checkpoints passed as extra arguments.
 *
 * Prints one `[wubu_load]` line per load so the strict predicate can judge it.
 */
#include "wubu_model.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fail = 0;

static void reload(const char *path, const char *label, int expect_mobius_legacy)
{
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    int rc = wubu_load(&m, path);
    if (rc != 0) {
        fprintf(stderr, "FAIL %s: load rc=%d\n", label, rc);
        g_fail++;
        return;
    }
    if (expect_mobius_legacy) {
        if (m.off_mobius_proj == SIZE_MAX) {
            fprintf(stderr, "FAIL %s: mobius_proj not allocated (design must stay on)\n", label);
            g_fail++;
        } else {
            for (size_t j = 0; j < (size_t)m.cfg.d_model; j++) {
                if (m.params[m.off_mobius_proj + j] != 0.0f) {
                    fprintf(stderr, "FAIL %s: legacy mobius_proj[%zu] is not the identity zero\n", label, j);
                    g_fail++;
                    break;
                }
            }
        }
    }
    printf("ok %s\n", label);
    wubu_free(&m);
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: %s <fresh.wubu> <legacy.wubu> [host-legacy.wubu ...]\n", argv[0]);
        return 2;
    }
    if (strcmp(argv[1], "-") != 0) {
        WuBuConfig c = wubu_preset(WUBU_SCALE_TINY);
        c.mobius_proj = 1u;
        WuBuModel m;
        memset(&m, 0, sizeof(m));
        if (wubu_init(&m, &c, 7u) != 0) {
            fprintf(stderr, "FAIL init\n");
            return 1;
        }
        if (m.off_mobius_proj == SIZE_MAX) {
            fprintf(stderr, "FAIL fresh model has no mobius_proj tensor\n");
            wubu_free(&m);
            return 1;
        }
        if (wubu_save(&m, argv[1], true) != 0) {
            fprintf(stderr, "FAIL save %s\n", argv[1]);
            wubu_free(&m);
            return 1;
        }
        wubu_free(&m);
        reload(argv[1], "fresh-roundtrip", 0);
    }
    reload(argv[2], "legacy-mobius", 1);
    for (int i = 3; i < argc; i++) reload(argv[i], argv[i], 1);
    if (g_fail) {
        fprintf(stderr, "ckpt legacy mobius: %d failure(s)\n", g_fail);
        return 1;
    }
    printf("ckpt legacy mobius: all checks passed\n");
    return 0;
}
