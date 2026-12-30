/*
 * test_wubu_optimizer_handoff.c -- optimizer handoff on resume.
 *
 * The CUDA device trainer is AdamW-only. A checkpoint trained with Muon (or
 * Riemannian-Muon / MP-2S) must be convertible to AdamW on resume instead of
 * refusing to train. This gate checks the deterministic conversion:
 *   - opt_type becomes the requested optimizer,
 *   - AdamW moments are cleared (the previous optimizer never updated them),
 *   - Muon state is dropped when leaving Muon, and re-zeroed when re-entering,
 *   - a saved Muon checkpoint reloads as Muon and trains after the handoff.
 */
#include "wubu_model.h"
#include "../src/wubu_gpu_backend.h"

#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static int g_failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            g_failures++;                                                    \
        }                                                                    \
    } while (0)

static WuBuConfig tiny_cfg(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers = 1u;
    cfg.d_model = 16u;
    cfg.n_heads = 4u;
    cfg.d_ff = 32u;
    cfg.ctx_len = 32u;
    cfg.opt_type = (uint32_t)WUBU_OPT_MUON;
    cfg.muon_lr = 0.02f;
    cfg.muon_beta = 0.92f;
    return cfg;
}

static uint8_t *make_tokens(size_t n_tokens, uint64_t seed)
{
    uint8_t *tokens = (uint8_t *)malloc(n_tokens);
    if (!tokens) return NULL;
    uint64_t rng = seed;
    for (size_t i = 0u; i < n_tokens; i++) {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        tokens[i] = (uint8_t)(32u + (rng % 95u));
    }
    return tokens;
}

static int buffers_all_zero(const float *buf, size_t n)
{
    for (size_t i = 0u; i < n; i++)
        if (buf[i] != 0.0f) return 0;
    return 1;
}

static int capture_gpu_buffer_stderr(WuBuModel *m, const uint8_t *tokens,
                                     size_t n_tokens, const WuBuTrainConfig *tcfg,
                                     char *captured, size_t cap)
{
    int pipe_fds[2];
    if (pipe(pipe_fds) != 0) return -1;
    fflush(stderr);
    int saved_stderr = dup(STDERR_FILENO);
    if (saved_stderr < 0 || dup2(pipe_fds[1], STDERR_FILENO) < 0) {
        close(pipe_fds[0]);
        close(pipe_fds[1]);
        if (saved_stderr >= 0) close(saved_stderr);
        return -1;
    }
    close(pipe_fds[1]);

    WuBuTrainStats stats;
    memset(&stats, 0, sizeof(stats));
    int rc = wubu_gpu_train_buffer(m, tokens, n_tokens, NULL, 0, tcfg, &stats);

    fflush(stderr);
    dup2(saved_stderr, STDERR_FILENO);
    close(saved_stderr);
    size_t used = 0u;
    while (used + 1u < cap) {
        ssize_t got = read(pipe_fds[0], captured + used, cap - 1u - used);
        if (got <= 0) break;
        used += (size_t)got;
    }
    captured[used] = '\0';
    close(pipe_fds[0]);
    return rc;
}

static char *slurp_file(const char *path)
{
    FILE *file = fopen(path, "rb");
    if (!file) return NULL;
    if (fseek(file, 0, SEEK_END) != 0) {
        fclose(file);
        return NULL;
    }
    long size = ftell(file);
    if (size < 0) {
        fclose(file);
        return NULL;
    }
    rewind(file);
    char *buffer = (char *)calloc((size_t)size + 1u, 1u);
    if (!buffer) {
        fclose(file);
        return NULL;
    }
    size_t got = fread(buffer, 1, (size_t)size, file);
    buffer[got] = '\0';
    fclose(file);
    return buffer;
}

static int run_cli(char *const argv[], const char *stdout_path, const char *stderr_path)
{
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        int out_fd = open(stdout_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        int err_fd = open(stderr_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (out_fd < 0 || err_fd < 0) _exit(126);
        if (dup2(out_fd, STDOUT_FILENO) < 0 || dup2(err_fd, STDERR_FILENO) < 0)
            _exit(126);
        close(out_fd);
        close(err_fd);
        execv(argv[0], argv);
        _exit(127);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) return -1;
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    if (WIFSIGNALED(status)) return 128 + WTERMSIG(status);
    return -1;
}

static int write_tiny_corpus(const char *path)
{
    static const char line[] = "the quick brown fox jumps over the lazy dog. ";
    FILE *file = fopen(path, "wb");
    if (!file) return -1;
    for (int i = 0; i < 16; i++)
        if (fwrite(line, 1, sizeof(line) - 1u, file) != sizeof(line) - 1u) {
            fclose(file);
            return -1;
        }
    fclose(file);
    return 0;
}

static void test_convert_resets_state(void)
{
    WuBuConfig cfg = tiny_cfg();
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 4242ULL) == 0);
    if (!m.params) return;

    m.opt_m = (float *)calloc(m.n_params, sizeof(float));
    m.opt_v = (float *)calloc(m.n_params, sizeof(float));
    m.opt_muon = (float *)calloc(m.n_params, sizeof(float));
    CHECK(m.opt_m && m.opt_v && m.opt_muon);
    if (!m.opt_m || !m.opt_v || !m.opt_muon) { wubu_free(&m); return; }
    for (size_t i = 0u; i < m.n_params; i++) {
        m.opt_m[i] = 0.25f;
        m.opt_v[i] = 0.5f;
        m.opt_muon[i] = -0.75f;
    }

    CHECK(wubu_model_convert_optimizer(&m, WUBU_OPT_ADAMW) == 0);
    CHECK(m.cfg.opt_type == (uint32_t)WUBU_OPT_ADAMW);
    CHECK(m.opt_muon == NULL);
    CHECK(buffers_all_zero(m.opt_m, m.n_params));
    CHECK(buffers_all_zero(m.opt_v, m.n_params));

    /* Writing AdamW moments and re-entering Muon must clear them again. */
    for (size_t i = 0u; i < m.n_params; i++) {
        m.opt_m[i] = 1.0f;
        m.opt_v[i] = 2.0f;
    }
    m.opt_muon = (float *)calloc(m.n_params, sizeof(float));
    CHECK(m.opt_muon != NULL);
    if (m.opt_muon) {
        for (size_t i = 0u; i < m.n_params; i++) m.opt_muon[i] = -0.75f;
    }
    CHECK(wubu_model_convert_optimizer(&m, WUBU_OPT_MUON) == 0);
    CHECK(m.cfg.opt_type == (uint32_t)WUBU_OPT_MUON);
    CHECK(m.opt_muon != NULL);
    CHECK(buffers_all_zero(m.opt_m, m.n_params));
    CHECK(buffers_all_zero(m.opt_v, m.n_params));
    CHECK(m.opt_muon && buffers_all_zero(m.opt_muon, m.n_params));

    /* Converting to the same optimizer is a no-op that keeps state valid. */
    CHECK(wubu_model_convert_optimizer(&m, WUBU_OPT_MUON) == 0);
    CHECK(m.cfg.opt_type == (uint32_t)WUBU_OPT_MUON);

    wubu_free(&m);
}

static void test_reenter_muon_allocates_clean_state(void)
{
    WuBuConfig cfg = tiny_cfg();
    cfg.opt_type = (uint32_t)WUBU_OPT_ADAMW;
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 5151ULL) == 0);
    if (!m.params) return;

    m.opt_m = (float *)calloc(m.n_params, sizeof(float));
    m.opt_v = (float *)calloc(m.n_params, sizeof(float));
    CHECK(m.opt_m && m.opt_v && m.opt_muon == NULL);
    if (!m.opt_m || !m.opt_v) { wubu_free(&m); return; }
    for (size_t i = 0u; i < m.n_params; i++) {
        m.opt_m[i] = 0.25f;
        m.opt_v[i] = 0.5f;
    }

    CHECK(wubu_model_convert_optimizer(&m, WUBU_OPT_MUON) == 0);
    CHECK(m.cfg.opt_type == (uint32_t)WUBU_OPT_MUON);
    CHECK(m.opt_muon != NULL);
    CHECK(m.opt_muon && buffers_all_zero(m.opt_muon, m.n_params));
    CHECK(buffers_all_zero(m.opt_m, m.n_params));
    CHECK(buffers_all_zero(m.opt_v, m.n_params));

    wubu_free(&m);
}

static void test_rejects_unsupported_target(void)
{
    WuBuConfig cfg = tiny_cfg();
    cfg.opt_type = (uint32_t)WUBU_OPT_ADAMW;
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 3131ULL) == 0);
    if (!m.params) return;

    m.opt_m = (float *)calloc(m.n_params, sizeof(float));
    m.opt_v = (float *)calloc(m.n_params, sizeof(float));
    m.opt_muon = (float *)calloc(m.n_params, sizeof(float));
    CHECK(m.opt_m && m.opt_v && m.opt_muon);
    if (!m.opt_m || !m.opt_v || !m.opt_muon) { wubu_free(&m); return; }
    for (size_t i = 0u; i < m.n_params; i++) {
        m.opt_m[i] = 0.25f;
        m.opt_v[i] = 0.5f;
        m.opt_muon[i] = -0.75f;
    }

    const WuBuOptType bad_targets[] = {
        (WuBuOptType)(WUBU_OPT_MP2S + 1),
        (WuBuOptType)99,
        (WuBuOptType)1000000
    };
    for (size_t i = 0u; i < sizeof(bad_targets) / sizeof(bad_targets[0]); i++) {
        CHECK(wubu_model_convert_optimizer(&m, bad_targets[i]) != 0);
        CHECK(m.cfg.opt_type == (uint32_t)WUBU_OPT_ADAMW);
        CHECK(m.opt_muon != NULL);
        CHECK(m.opt_m[0] == 0.25f);
        CHECK(m.opt_v[0] == 0.5f);
    }

    wubu_free(&m);
}

static void test_handoff_through_gpu_train_frontdoors(void)
{
    const size_t T = 16u;
    const size_t n_tokens = 2u * T + 1u;
    uint8_t *tokens = make_tokens(n_tokens, 0x11223344ULL);
    CHECK(tokens != NULL);
    if (!tokens) return;

    for (int path = 0; path < 2; path++) {
        WuBuConfig cfg = tiny_cfg();
        cfg.opt_type = (uint32_t)WUBU_OPT_RIEMANN_MUON;
        WuBuModel m;
        CHECK(wubu_init(&m, &cfg, 9191ULL + (uint64_t)path) == 0);
        if (!m.params) { free(tokens); return; }

        m.opt_m = (float *)calloc(m.n_params, sizeof(float));
        m.opt_v = (float *)calloc(m.n_params, sizeof(float));
        m.opt_muon = (float *)calloc(m.n_params, sizeof(float));
        CHECK(m.opt_m && m.opt_v && m.opt_muon);
        if (!m.opt_m || !m.opt_v || !m.opt_muon) {
            wubu_free(&m);
            free(tokens);
            return;
        }
        for (size_t i = 0u; i < m.n_params; i++) {
            m.opt_m[i] = 0.25f;
            m.opt_v[i] = 0.5f;
            m.opt_muon[i] = -0.75f;
        }

        WuBuTrainConfig tcfg;
        memset(&tcfg, 0, sizeof(tcfg));
        tcfg.opt_type = (WuBuOptType)m.cfg.opt_type;
        tcfg.steps = 1;
        tcfg.batch_size = 1;
        tcfg.grad_clip = 1.0;

        WuBuTrainStats stats;
        memset(&stats, 0, sizeof(stats));
        int rc;
        if (path == 0) {
            rc = wubu_gpu_train_buffer(&m, tokens, n_tokens, NULL, 0, &tcfg, &stats);
        } else {
            FILE *stream = tmpfile();
            CHECK(stream != NULL);
            if (!stream) {
                wubu_free(&m);
                free(tokens);
                return;
            }
            fwrite(tokens, 1, n_tokens, stream);
            rewind(stream);
            rc = wubu_gpu_train_stream(&m, stream, 64u * 1024u, NULL, 0, &tcfg, &stats);
            fclose(stream);
        }

        CHECK(rc != 0);
        CHECK(m.cfg.opt_type == (uint32_t)WUBU_OPT_ADAMW);
        CHECK(m.opt_muon == NULL);
        CHECK(m.opt_m && buffers_all_zero(m.opt_m, m.n_params));
        CHECK(m.opt_v && buffers_all_zero(m.opt_v, m.n_params));
        wubu_free(&m);
    }
    free(tokens);
}

static void test_config_optimizer_crosscheck(void)
{
    const size_t T = 16u;
    const size_t n_tokens = 2u * T + 1u;
    uint8_t *tokens = make_tokens(n_tokens, 0x55667788ULL);
    CHECK(tokens != NULL);
    if (!tokens) return;

    for (int path = 0; path < 2; path++) {
        WuBuConfig cfg = tiny_cfg();
        cfg.opt_type = (uint32_t)(path == 0 ? WUBU_OPT_ADAMW : WUBU_OPT_MUON);
        WuBuModel m;
        CHECK(wubu_init(&m, &cfg, 7070ULL + (uint64_t)path) == 0);
        if (!m.params) { free(tokens); return; }

        WuBuTrainConfig tcfg;
        memset(&tcfg, 0, sizeof(tcfg));
        tcfg.opt_type = (path == 0) ? WUBU_OPT_MUON : WUBU_OPT_ADAMW;
        tcfg.steps = 1;
        tcfg.batch_size = 1;
        tcfg.grad_clip = 1.0;

        char captured[4096];
        captured[0] = '\0';
        int rc = capture_gpu_buffer_stderr(&m, tokens, n_tokens, &tcfg,
                                           captured, sizeof(captured));
        CHECK(rc == -3);
        CHECK(strstr(captured, "does not match model optimizer") != NULL);
        wubu_free(&m);
    }
    free(tokens);
}

static void test_cli_resume_handoff(void)
{
    if (access("./wubu_fast", X_OK) != 0) {
        fprintf(stderr, "SKIP: ./wubu_fast not present; CLI resume handoff not exercised\n");
        return;
    }

    char corpus_path[256];
    char input_ckpt[256];
    char output_ckpt[256];
    char stdout_path[256];
    char stderr_path[256];
    long pid = (long)getpid();
    snprintf(corpus_path, sizeof(corpus_path), "/tmp/wubu_opt_handoff_%ld.txt", pid);
    snprintf(input_ckpt, sizeof(input_ckpt), "/tmp/wubu_opt_handoff_%ld_muon.wubu", pid);
    snprintf(output_ckpt, sizeof(output_ckpt), "/tmp/wubu_opt_handoff_%ld_adamw.wubu", pid);
    snprintf(stdout_path, sizeof(stdout_path), "/tmp/wubu_opt_handoff_%ld.out", pid);
    snprintf(stderr_path, sizeof(stderr_path), "/tmp/wubu_opt_handoff_%ld.err", pid);

    CHECK(write_tiny_corpus(corpus_path) == 0);
    char *create_argv[] = {
        "./wubu_fast", "--train", corpus_path,
        "--steps", "1", "--batch", "1", "--workers", "1",
        "--d-model", "16", "--n-layers", "1", "--n-heads", "2", "--ff", "32",
        "--ctx-len", "16", "--opt", "muon", "--seed", "7", "--lr", "0.0008",
        "--save-opt", "--save", input_ckpt, NULL
    };
    int create_rc = run_cli(create_argv, stdout_path, stderr_path);
    CHECK(create_rc == 0);
    if (create_rc != 0) {
        char *err = slurp_file(stderr_path);
        fprintf(stderr, "create CLI stderr: %s\n", err ? err : "(none)");
        free(err);
        unlink(corpus_path);
        unlink(input_ckpt);
        unlink(stdout_path);
        unlink(stderr_path);
        return;
    }

    char *resume_argv[] = {
        "./wubu_fast", "--resume", input_ckpt, "--train", corpus_path,
        "--opt", "adamw", "--steps", "1", "--batch", "1", "--workers", "1",
        "--seed", "7", "--lr", "0.0008", "--save-opt", "--save", output_ckpt, NULL
    };
    int resume_rc = run_cli(resume_argv, stdout_path, stderr_path);
    CHECK(resume_rc == 0);
    if (resume_rc != 0) {
        char *err = slurp_file(stderr_path);
        fprintf(stderr, "resume CLI stderr: %s\n", err ? err : "(none)");
        free(err);
        unlink(corpus_path);
        unlink(input_ckpt);
        unlink(output_ckpt);
        unlink(stdout_path);
        unlink(stderr_path);
        return;
    }

    char *out_text = slurp_file(stdout_path);
    CHECK(out_text != NULL && strstr(out_text, "Optimizer handoff on resume") != NULL);
    free(out_text);

    WuBuModel loaded;
    memset(&loaded, 0, sizeof(loaded));
    CHECK(wubu_load(&loaded, output_ckpt) == 0);
    if (loaded.params) {
        CHECK(loaded.cfg.opt_type == (uint32_t)WUBU_OPT_ADAMW);
        CHECK(loaded.opt_muon == NULL);
        wubu_free(&loaded);
    }

    unlink(corpus_path);
    unlink(input_ckpt);
    unlink(output_ckpt);
    unlink(stdout_path);
    unlink(stderr_path);
}

static void test_muon_checkpoint_hands_off_to_adamw(void)
{
    WuBuConfig cfg = tiny_cfg();
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 777ULL) == 0);
    if (!m.params) return;

    const size_t T = 16u;
    const size_t n_tokens = 2u * T + 1u;
    uint8_t *tokens = make_tokens(n_tokens, 0xABCDEF12345ULL);
    CHECK(tokens != NULL);
    if (!tokens) { wubu_free(&m); return; }

    WuBuGpuModelStepResult res;
    memset(&res, 0, sizeof(res));
    WuBuAdamWConfig ac = wubu_adamw_config_default();
    int rc = wubu_gpu_model_train_step(&m, tokens, n_tokens, T, 0.02, 1.0, &ac, &res);
    CHECK(rc == 0);
    CHECK(res.finite);
    CHECK(m.cfg.opt_type == (uint32_t)WUBU_OPT_MUON);

    char path[256];
    snprintf(path, sizeof(path), "/tmp/wubu_optimizer_handoff_%ld.wubu",
             (long)getpid());
    CHECK(wubu_save(&m, path, true) == 0);
    wubu_free(&m);

    WuBuModel loaded;
    CHECK(wubu_load(&loaded, path) == 0);
    CHECK(loaded.cfg.opt_type == (uint32_t)WUBU_OPT_MUON);
    CHECK(loaded.opt_muon != NULL);

    CHECK(wubu_model_convert_optimizer(&loaded, WUBU_OPT_ADAMW) == 0);
    CHECK(loaded.cfg.opt_type == (uint32_t)WUBU_OPT_ADAMW);
    CHECK(loaded.opt_muon == NULL);
    CHECK(loaded.opt_m && loaded.opt_v);
    CHECK(buffers_all_zero(loaded.opt_m, loaded.n_params));
    CHECK(buffers_all_zero(loaded.opt_v, loaded.n_params));

    /* The converted model must take a clean AdamW step. */
    WuBuGpuModelStepResult after;
    memset(&after, 0, sizeof(after));
    rc = wubu_gpu_model_train_step(&loaded, tokens, n_tokens, T, 0.02, 1.0, &ac, &after);
    CHECK(rc == 0);
    CHECK(after.finite);
    CHECK(after.loss_after <= after.loss_before + 1e-6);

    wubu_free(&loaded);
    free(tokens);
    unlink(path);
}

int main(void)
{
    test_convert_resets_state();
    test_reenter_muon_allocates_clean_state();
    test_rejects_unsupported_target();
    test_muon_checkpoint_hands_off_to_adamw();
    test_handoff_through_gpu_train_frontdoors();
    test_config_optimizer_crosscheck();
    test_cli_resume_handoff();

    if (g_failures != 0) {
        fprintf(stderr, "test_wubu_optimizer_handoff: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("test_wubu_optimizer_handoff: ALL PASS\n");
    return 0;
}
