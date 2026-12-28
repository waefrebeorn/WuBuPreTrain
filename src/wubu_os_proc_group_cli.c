/*
 * wubu_os_proc_group_cli.c -- dedicated CLI entry for wubuos process-group
 * signal confinement.
 *
 * Standalone so the running CLI lanes stay untouched; the merge train can fold
 * these same calls into `wubuos` when it wires the lane.  The tool builds a
 * confinement table from --task/--member arguments, applies --signal,
 * --killpg and --setpgid requests in order, prints one JSON decision per
 * request (for wizard-training traces) and exits 0 when every request was
 * recorded (a denied request is still a recorded decision).
 */
#define _XOPEN_SOURCE 700
#include "wubu_os_proc_group.h"

#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CLI_PAIR_MAX 64u

typedef struct {
    uint64_t task_id;
    int32_t  value;
} CliPair;

typedef struct {
    uint64_t task_id;
    int32_t  first;
    int32_t  second;
} CliTriple;

static void usage(const char *prog)
{
    fprintf(stderr,
            "usage: %s [--task ID:PGID]... [--member ID:PID]... "
            "[--signal ID:TARGET:SIG]... [--killpg ID:PGID:SIG]... "
            "[--setpgid ID:PID:PGID]... [--seed N] [--max-signal N] "
            "[--max-tasks N] [--max-members N] [--trace-capacity N]\n"
            "  builds a process-group confinement table, records each decision\n"
            "  as one JSON line, and exits 0 when every request was recorded.\n",
            prog);
}

static bool parse_u64_field(const char *text, char **end, uint64_t *out)
{
    if (!text || *text == '\0') {
        return false;
    }
    errno = 0;
    char *stop = NULL;
    unsigned long long value = strtoull(text, &stop, 10);
    if (errno != 0 || stop == text) {
        return false;
    }
    *out = (uint64_t)value;
    if (end) {
        *end = stop;
    }
    return true;
}

static bool parse_pair(const char *text, CliPair *out)
{
    uint64_t task_id = 0u;
    char *end = NULL;
    if (!parse_u64_field(text, &end, &task_id) || *end != ':') {
        return false;
    }
    uint64_t value = 0u;
    if (!parse_u64_field(end + 1, &end, &value) || *end != '\0' ||
        value > (uint64_t)INT32_MAX) {
        return false;
    }
    out->task_id = task_id;
    out->value = (int32_t)value;
    return true;
}

static bool parse_triple(const char *text, CliTriple *out)
{
    uint64_t task = 0u;
    uint64_t a = 0u;
    uint64_t b = 0u;
    char *end = NULL;
    if (!parse_u64_field(text, &end, &task) || *end != ':') {
        return false;
    }
    if (!parse_u64_field(end + 1, &end, &a) || *end != ':') {
        return false;
    }
    if (!parse_u64_field(end + 1, &end, &b) || *end != '\0') {
        return false;
    }
    if (a > (uint64_t)INT32_MAX || b > (uint64_t)INT32_MAX) {
        return false;
    }
    out->task_id = task;
    out->first = (int32_t)a;
    out->second = (int32_t)b;
    return true;
}

static void print_decision(const WuBuOSProcGroupDecision *decision)
{
    printf("{\"seq\":%llu,\"op\":\"%s\",\"actor_task_id\":%llu,"
           "\"actor_pgid\":%d,\"target\":%d,\"aux\":%d,\"target_group\":%d,"
           "\"allowed\":%s,\"reason\":\"%s\",\"digest\":%llu,"
           "\"chain_hash\":%llu}\n",
           (unsigned long long)decision->seq,
           wubu_os_proc_group_op_name(decision->op),
           (unsigned long long)decision->actor_task_id,
           (int)decision->actor_pgid, (int)decision->target,
           (int)decision->aux, (int)decision->target_group,
           decision->allowed ? "true" : "false",
           wubu_os_proc_group_reason_name(decision->reason),
           (unsigned long long)decision->digest,
           (unsigned long long)decision->chain_hash);
}

int main(int argc, char **argv)
{
    CliPair tasks[CLI_PAIR_MAX];
    CliPair members[CLI_PAIR_MAX];
    CliTriple signals[CLI_PAIR_MAX];
    CliTriple killpgs[CLI_PAIR_MAX];
    CliTriple setpgids[CLI_PAIR_MAX];
    uint32_t task_count = 0u;
    uint32_t member_count = 0u;
    uint32_t signal_count = 0u;
    uint32_t killpg_count = 0u;
    uint32_t setpgid_count = 0u;

    WuBuOSProcGroupCfg cfg;
    wubu_os_proc_group_default_config(&cfg);

    for (int index = 1; index < argc; index++) {
        const char *arg = argv[index];
        if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
            usage(argv[0]);
            return 0;
        }
        if (index + 1 >= argc) {
            fprintf(stderr, "missing value for %s\n", arg);
            return 2;
        }
        const char *value = argv[++index];
        if (strcmp(arg, "--task") == 0) {
            if (task_count >= CLI_PAIR_MAX ||
                !parse_pair(value, &tasks[task_count])) {
                fprintf(stderr, "invalid --task: %s\n", value);
                return 2;
            }
            task_count++;
        } else if (strcmp(arg, "--member") == 0) {
            if (member_count >= CLI_PAIR_MAX ||
                !parse_pair(value, &members[member_count])) {
                fprintf(stderr, "invalid --member: %s\n", value);
                return 2;
            }
            member_count++;
        } else if (strcmp(arg, "--signal") == 0) {
            if (signal_count >= CLI_PAIR_MAX ||
                !parse_triple(value, &signals[signal_count])) {
                fprintf(stderr, "invalid --signal: %s\n", value);
                return 2;
            }
            signal_count++;
        } else if (strcmp(arg, "--killpg") == 0) {
            if (killpg_count >= CLI_PAIR_MAX ||
                !parse_triple(value, &killpgs[killpg_count])) {
                fprintf(stderr, "invalid --killpg: %s\n", value);
                return 2;
            }
            killpg_count++;
        } else if (strcmp(arg, "--setpgid") == 0) {
            if (setpgid_count >= CLI_PAIR_MAX ||
                !parse_triple(value, &setpgids[setpgid_count])) {
                fprintf(stderr, "invalid --setpgid: %s\n", value);
                return 2;
            }
            setpgid_count++;
        } else if (strcmp(arg, "--seed") == 0) {
            uint64_t seed = 0u;
            if (!parse_u64_field(value, NULL, &seed)) {
                return 2;
            }
            cfg.seed = seed;
        } else if (strcmp(arg, "--max-signal") == 0) {
            uint64_t limit = 0u;
            if (!parse_u64_field(value, NULL, &limit) ||
                limit > (uint64_t)INT32_MAX) {
                return 2;
            }
            cfg.max_signal = (int32_t)limit;
        } else if (strcmp(arg, "--max-tasks") == 0) {
            uint64_t limit = 0u;
            if (!parse_u64_field(value, NULL, &limit) || limit == 0u ||
                limit > 65536u) {
                return 2;
            }
            cfg.max_tasks = (uint32_t)limit;
        } else if (strcmp(arg, "--max-members") == 0) {
            uint64_t limit = 0u;
            if (!parse_u64_field(value, NULL, &limit) || limit == 0u ||
                limit > 65536u) {
                return 2;
            }
            cfg.max_members_per_task = (uint32_t)limit;
        } else if (strcmp(arg, "--trace-capacity") == 0) {
            uint64_t limit = 0u;
            if (!parse_u64_field(value, NULL, &limit) || limit == 0u ||
                limit > (uint64_t)UINT32_MAX) {
                return 2;
            }
            cfg.trace_capacity = (uint32_t)limit;
        } else {
            fprintf(stderr, "unknown option: %s\n", arg);
            usage(argv[0]);
            return 2;
        }
    }

    WuBuOSProcGroup group;
    if (wubu_os_proc_group_init(&group, &cfg) != WUBU_OS_PROC_GROUP_OK) {
        fprintf(stderr, "ERROR: invalid configuration\n");
        return 2;
    }
    for (uint32_t index = 0u; index < task_count; index++) {
        if (wubu_os_proc_group_enroll_task(&group, tasks[index].task_id,
                                           tasks[index].value) !=
            WUBU_OS_PROC_GROUP_OK) {
            fprintf(stderr, "ERROR: cannot enroll task %llu\n",
                    (unsigned long long)tasks[index].task_id);
            wubu_os_proc_group_destroy(&group);
            return 2;
        }
    }
    for (uint32_t index = 0u; index < member_count; index++) {
        if (wubu_os_proc_group_add_member(&group, members[index].task_id,
                                          members[index].value) !=
            WUBU_OS_PROC_GROUP_OK) {
            fprintf(stderr, "ERROR: cannot add member %d to task %llu\n",
                    (int)members[index].value,
                    (unsigned long long)members[index].task_id);
            wubu_os_proc_group_destroy(&group);
            return 2;
        }
    }

    WuBuOSProcGroupDecision decision;
    bool recorded = true;
    for (uint32_t index = 0u; index < signal_count; index++) {
        if (wubu_os_proc_group_check_signal(&group, signals[index].task_id,
                                            signals[index].first,
                                            signals[index].second,
                                            &decision) !=
            WUBU_OS_PROC_GROUP_OK) {
            recorded = false;
            break;
        }
        print_decision(&decision);
    }
    for (uint32_t index = 0u; index < killpg_count && recorded; index++) {
        if (wubu_os_proc_group_check_killpg(&group, killpgs[index].task_id,
                                            killpgs[index].first,
                                            killpgs[index].second,
                                            &decision) !=
            WUBU_OS_PROC_GROUP_OK) {
            recorded = false;
            break;
        }
        print_decision(&decision);
    }
    for (uint32_t index = 0u; index < setpgid_count && recorded; index++) {
        if (wubu_os_proc_group_check_setpgid(&group, setpgids[index].task_id,
                                             setpgids[index].first,
                                             setpgids[index].second,
                                             &decision) !=
            WUBU_OS_PROC_GROUP_OK) {
            recorded = false;
            break;
        }
        print_decision(&decision);
    }

    wubu_os_proc_group_destroy(&group);
    return recorded ? 0 : 1;
}