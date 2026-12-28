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

int main(void)
{
    pid_t pid = fork();
    if (pid < 0) {
        perror("fork");
        return 1;
    }
    if (pid == 0) {
        execlp("python3", "python3",
               "tests/test_frontier_gauntlet_redteam.py", (char *)NULL);
        perror("execlp python3");
        _exit(127);
    }

    int status = 0;
    if (waitpid(pid, &status, 0) < 0) {
        perror("waitpid");
        return 1;
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fprintf(stderr, "FAIL: frontier gauntlet red-team contract test failed\n");
        return 1;
    }
    printf("PASS: frontier gauntlet red-team contract test\n");
    return 0;
}
