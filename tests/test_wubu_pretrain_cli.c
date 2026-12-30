/*
 * test_wubu_pretrain_cli.c -- Fail-closed CLI regression tests for src/main.c.
 *
 * Guards the `wubu_pretrain` front-end against silent fallbacks:
 *   - malformed/trailing-junk numeric flags must be rejected (strtol endptr),
 *   - --workers above WUBU_HIVE_MAX_WORKERS must fail at the CLI instead of
 *     letting the hive silently clamp to 1 worker,
 *   - flags ignored by --demo / --bench must be rejected, not dropped,
 *   - missing option values must report "requires a value",
 *   - a working budget smaller than the tile scratch budget is rejected,
 *   - valid overrides still reach the run and print the selected space/workers.
 */
#define _POSIX_C_SOURCE 200809L
#include "wubu_hive.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

typedef struct {
    int  exit_code;
    char out[8192];
    char err[8192];
} CliRun;

static void drain_fd(int fd, char *buf, size_t cap, size_t *len)
{
    char sink[512];
    ssize_t n;
    while ((n = read(fd, sink, sizeof(sink))) > 0) {
        if (*len + 1 < cap) {
            size_t room = cap - 1 - *len;
            size_t take = (size_t)n < room ? (size_t)n : room;
            memcpy(buf + *len, sink, take);
            *len += take;
        }
    }
    buf[*len] = '\0';
}

static int run_cli(char *const argv[], CliRun *res)
{
    int out_pipe[2], err_pipe[2];
    memset(res, 0, sizeof(*res));
    res->exit_code = -1;
    if (pipe(out_pipe) != 0) return -1;
    if (pipe(err_pipe) != 0) { close(out_pipe[0]); close(out_pipe[1]); return -1; }

    pid_t pid = fork();
    if (pid < 0) {
        close(out_pipe[0]); close(out_pipe[1]);
        close(err_pipe[0]); close(err_pipe[1]);
        return -1;
    }
    if (pid == 0) {
        if (dup2(out_pipe[1], STDOUT_FILENO) < 0) _exit(126);
        if (dup2(err_pipe[1], STDERR_FILENO) < 0) _exit(126);
        close(out_pipe[0]); close(out_pipe[1]);
        close(err_pipe[0]); close(err_pipe[1]);
        execv(argv[0], argv);
        _exit(127);
    }

    close(out_pipe[1]);
    close(err_pipe[1]);
    size_t olen = 0, elen = 0;
    drain_fd(out_pipe[0], res->out, sizeof(res->out), &olen);
    drain_fd(err_pipe[0], res->err, sizeof(res->err), &elen);
    close(out_pipe[0]);
    close(err_pipe[0]);

    int status = 0;
    if (waitpid(pid, &status, 0) < 0) return -1;
    if (WIFEXITED(status)) res->exit_code = WEXITSTATUS(status);
    else if (WIFSIGNALED(status)) res->exit_code = 128 + WTERMSIG(status);
    return 0;
}

static void test_help(void)
{
    printf("[CLI 1] --help prints usage and exits 0\n");
    char *argv[] = { "./wubu_pretrain", "--help", NULL };
    CliRun r;
    CHECK(run_cli(argv, &r) == 0, "spawn failed");
    CHECK(r.exit_code == 0, "--help exit=%d", r.exit_code);
    CHECK(strstr(r.out, "Usage:") != NULL, "--help missing Usage header");
    CHECK(strstr(r.out, "--no-f16") != NULL, "--help missing --no-f16");
    CHECK(strstr(r.out, "--workers") != NULL, "--help missing --workers");
}

static void test_rejects_junk_numbers(void)
{
    printf("[CLI 2] malformed numeric values rejected (no atol truncation)\n");
    char *argv_steps[] = { "./wubu_pretrain", "--space", "goku", "--steps", "10abc", NULL };
    CliRun r;
    CHECK(run_cli(argv_steps, &r) == 0, "spawn failed");
    CHECK(r.exit_code == 2, "--steps 10abc exit=%d (want 2)", r.exit_code);
    CHECK(strstr(r.err, "out of accepted range") != NULL, "--steps 10abc stderr=%s", r.err);

    char *argv_text[] = { "./wubu_pretrain", "--space", "goku", "--steps", "nope", NULL };
    CHECK(run_cli(argv_text, &r) == 0, "spawn failed");
    CHECK(r.exit_code == 2, "--steps nope exit=%d (want 2)", r.exit_code);

    char *argv_workers[] = { "./wubu_pretrain", "--space", "goku", "--workers", "2x", NULL };
    CHECK(run_cli(argv_workers, &r) == 0, "spawn failed");
    CHECK(r.exit_code == 2, "--workers 2x exit=%d (want 2)", r.exit_code);
}

static void test_rejects_workers_over_hive_bound(void)
{
    printf("[CLI 3] --workers above WUBU_HIVE_MAX_WORKERS rejected at CLI\n");
    char worker_arg[32];
    snprintf(worker_arg, sizeof(worker_arg), "%d", WUBU_HIVE_MAX_WORKERS + 1);
    char *argv[] = { "./wubu_pretrain", "--space", "goku", "--steps", "1",
                     "--workers", worker_arg, NULL };
    CliRun r;
    CHECK(run_cli(argv, &r) == 0, "spawn failed");
    CHECK(r.exit_code == 2, "--workers %s exit=%d (want 2)", worker_arg, r.exit_code);
    CHECK(strstr(r.err, "out of accepted range") != NULL,
          "--workers %s stderr=%s", worker_arg, r.err);
}

static void test_rejects_ignored_flags_in_modes(void)
{
    printf("[CLI 4] flags silently ignored by --demo/--bench are rejected\n");
    CliRun r;

    char *argv_demo[] = { "./wubu_pretrain", "--demo", "--space", "goku", NULL };
    CHECK(run_cli(argv_demo, &r) == 0, "spawn failed");
    CHECK(r.exit_code == 2, "--demo --space exit=%d (want 2)", r.exit_code);
    CHECK(strstr(r.err, "--demo") != NULL, "--demo --space stderr=%s", r.err);

    char *argv_bench[] = { "./wubu_pretrain", "--bench", "--steps", "1", NULL };
    CHECK(run_cli(argv_bench, &r) == 0, "spawn failed");
    CHECK(r.exit_code == 2, "--bench --steps exit=%d (want 2)", r.exit_code);
    CHECK(strstr(r.err, "--bench") != NULL, "--bench --steps stderr=%s", r.err);

    char *argv_both[] = { "./wubu_pretrain", "--demo", "--bench", NULL };
    CHECK(run_cli(argv_both, &r) == 0, "spawn failed");
    CHECK(r.exit_code == 2, "--demo --bench exit=%d (want 2)", r.exit_code);
    CHECK(strstr(r.err, "cannot be combined") != NULL,
          "--demo --bench stderr=%s", r.err);
}

static void test_missing_value_and_unknown_flag(void)
{
    printf("[CLI 5] missing values report the flag; unknown flags fail closed\n");
    CliRun r;

    char *argv_missing[] = { "./wubu_pretrain", "--space", NULL };
    CHECK(run_cli(argv_missing, &r) == 0, "spawn failed");
    CHECK(r.exit_code == 2, "--space missing exit=%d (want 2)", r.exit_code);
    CHECK(strstr(r.err, "requires a value") != NULL, "--space missing stderr=%s", r.err);

    char *argv_unknown[] = { "./wubu_pretrain", "--no-such-flag", NULL };
    CHECK(run_cli(argv_unknown, &r) == 0, "spawn failed");
    CHECK(r.exit_code == 2, "unknown flag exit=%d (want 2)", r.exit_code);
    CHECK(strstr(r.err, "unknown argument") != NULL, "unknown flag stderr=%s", r.err);
}

static void test_budget_below_tile_rejected(void)
{
    printf("[CLI 6] working budget below tile scratch budget is rejected\n");
    char *argv[] = { "./wubu_pretrain", "--space", "goku", "--steps", "1",
                     "--budget-kb", "8", NULL };
    CliRun r;
    CHECK(run_cli(argv, &r) == 0, "spawn failed");
    CHECK(r.exit_code == 2, "--budget-kb 8 exit=%d (want 2)", r.exit_code);
    CHECK(strstr(r.err, "smaller than tile scratch budget") != NULL,
          "--budget-kb 8 stderr=%s", r.err);
}

static void test_valid_override_run(void)
{
    printf("[CLI 7] valid overrides reach the run (space/workers/f16/order)\n");
    CliRun r;
    char *argv_goku[] = { "./wubu_pretrain", "--space", "goku", "--steps", "1",
                          "--workers", "2", "--no-f16", NULL };
    CHECK(run_cli(argv_goku, &r) == 0, "spawn failed");
    CHECK(r.exit_code == 0, "valid goku run exit=%d stderr=%s", r.exit_code, r.err);
    CHECK(strstr(r.out, "Space B: Goku 2D Autoencoder") != NULL,
          "valid goku run missing space header");
    CHECK(strstr(r.out, "workers=2") != NULL, "valid goku run missing workers=2");

    char *argv_joint[] = { "./wubu_pretrain", "--space", "joint", "--steps", "1",
                           "--f16", "--order", "row", NULL };
    CHECK(run_cli(argv_joint, &r) == 0, "spawn failed");
    CHECK(r.exit_code == 0, "valid joint run exit=%d stderr=%s", r.exit_code, r.err);
    CHECK(strstr(r.out, "Space C: Cross-Modal Joint") != NULL,
          "valid joint run missing space header");
}

int main(void)
{
    test_help();
    test_rejects_junk_numbers();
    test_rejects_workers_over_hive_bound();
    test_rejects_ignored_flags_in_modes();
    test_missing_value_and_unknown_flag();
    test_budget_below_tile_rejected();
    test_valid_override_run();
    printf("test_wubu_pretrain_cli: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
