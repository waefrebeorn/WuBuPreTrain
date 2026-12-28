/*
 * test_frontier_gauntlet_redteam.c -- C11 integration wrapper for the
 * Phase 20 Lane 11 red-team contract tests of the frontier gauntlet and
 * Qwen evaluation scorecard implementations.
 */
#include <stdio.h>
#include <stdlib.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s\n", msg); \
        return 1; \
    } \
} while (0)

int main(void)
{
    pid_t pid = fork();
    CHECK(pid >= 0, "fork failed");
    if (pid == 0) {
        execlp("python3", "python3",
               "tests/test_frontier_gauntlet_redteam.py", (char *)NULL);
        perror("execlp python3");
        _exit(127);
    }

    int status = 0;
    CHECK(waitpid(pid, &status, 0) >= 0, "waitpid failed");
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0,
          "frontier gauntlet red-team contract test failed");
    printf("PASS: frontier gauntlet red-team contract test\n");
    return 0;
}
