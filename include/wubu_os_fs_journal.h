/*
 * wubu_os_fs_journal.h -- Agent-native filesystem journal for WuBuOS.
 *
 * Supplies three agent-native filesystem primitives:
 *   1. staging: mutations are held in a private overlay until explicit commit,
 *      so the base files are untouched while the agent iterates.
 *   2. snapshots and undo: intermediate staged states can be captured and
 *      traveled back to, restoring prior bytes exactly.
 *   3. fail-closed permission gate: every access is checked against config
 *      rules; unmatched, ASK, escaping, or symlink-outside accesses deny.
 *
 * Every path, rule, secret pattern, and capacity comes from WuBuOSFsConfig.
 * The audit journal never records raw secret paths or secret bytes.
 */
#ifndef WUBU_OS_FS_JOURNAL_H
#define WUBU_OS_FS_JOURNAL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_FS_PATH_MAX            1024
#define WUBU_OS_FS_LABEL_MAX           64
#define WUBU_OS_FS_SECRET_MAX          64
#define WUBU_OS_FS_MAX_RULES           128
#define WUBU_OS_FS_MAX_SECRET_PATTERNS 16
#define WUBU_OS_FS_SHA_HEX_SIZE        65

#define WUBU_OS_FS_OK       0
#define WUBU_OS_FS_EINVAL  (-1)
#define WUBU_OS_FS_ENOMEM  (-2)
#define WUBU_OS_FS_EIO     (-3)
#define WUBU_OS_FS_EPERM   (-4)
#define WUBU_OS_FS_EBOUND  (-5)
#define WUBU_OS_FS_ENOENT  (-6)
#define WUBU_OS_FS_ECONFLICT (-7)
#define WUBU_OS_FS_ECRASH  (-8)

typedef enum {
    WUBU_OS_FS_ACCESS_READ = 0,
    WUBU_OS_FS_ACCESS_WRITE = 1,
    WUBU_OS_FS_ACCESS_DELETE = 2,
    WUBU_OS_FS_ACCESS_COUNT = 3
} WuBuOSFsAccess;

#define WUBU_OS_FS_ACCESS_READ_BIT   (1u << WUBU_OS_FS_ACCESS_READ)
#define WUBU_OS_FS_ACCESS_WRITE_BIT  (1u << WUBU_OS_FS_ACCESS_WRITE)
#define WUBU_OS_FS_ACCESS_DELETE_BIT (1u << WUBU_OS_FS_ACCESS_DELETE)
#define WUBU_OS_FS_ACCESS_ALL_BITS   (WUBU_OS_FS_ACCESS_READ_BIT | \
                                      WUBU_OS_FS_ACCESS_WRITE_BIT | \
                                      WUBU_OS_FS_ACCESS_DELETE_BIT)

typedef enum {
    WUBU_OS_FS_PERM_DENY = 0,
    WUBU_OS_FS_PERM_ALLOW = 1,
    WUBU_OS_FS_PERM_ASK = 2
} WuBuOSFsPermission;

typedef enum {
    WUBU_OS_FS_MUTATION_WRITE = 0,
    WUBU_OS_FS_MUTATION_DELETE = 1
} WuBuOSFsMutationKind;

typedef struct {
    char pattern[WUBU_OS_FS_PATH_MAX];
    bool prefix;
    uint32_t access_mask;
    WuBuOSFsPermission perm;
} WuBuOSFsRule;

typedef struct {
    char workspace_root[WUBU_OS_FS_PATH_MAX];
    char journal_dir[WUBU_OS_FS_PATH_MAX];
    size_t max_value_bytes;
    uint32_t max_mutations;
    uint32_t max_snapshots;
    bool recover_on_open;
    uint32_t rule_count;
    WuBuOSFsRule rules[WUBU_OS_FS_MAX_RULES];
    uint32_t secret_pattern_count;
    char secret_patterns[WUBU_OS_FS_MAX_SECRET_PATTERNS][WUBU_OS_FS_SECRET_MAX];
} WuBuOSFsConfig;

typedef struct {
    char path[WUBU_OS_FS_PATH_MAX];
    bool secret;
    WuBuOSFsMutationKind kind;
    bool existed_before;
    bool has_after;
    bool deleted;
    unsigned char *before;
    size_t before_len;
    unsigned char *after;
    size_t after_len;
    char before_sha[WUBU_OS_FS_SHA_HEX_SIZE];
    char after_sha[WUBU_OS_FS_SHA_HEX_SIZE];
    uint64_t seq;
} WuBuOSFsMutation;

typedef struct {
    uint64_t id;
    char label[WUBU_OS_FS_LABEL_MAX];
    size_t mutation_count;
    WuBuOSFsMutation *mutations;
} WuBuOSFsSnapshot;

typedef struct {
    uint64_t staged_writes;
    uint64_t staged_deletes;
    uint64_t commits;
    uint64_t aborts;
    uint64_t undos;
    uint64_t snapshots;
    uint64_t denied_accesses;
    uint64_t denied_escapes;
    uint64_t redacted_entries;
    uint64_t recovered_crashes;
    uint64_t commit_rollbacks;
    uint64_t allowed_accesses;
    uint64_t recovery_rejections;
} WuBuOSFsStats;

typedef struct {
    WuBuOSFsConfig cfg;
    char root_real[WUBU_OS_FS_PATH_MAX];
    char journal_real[WUBU_OS_FS_PATH_MAX];
    WuBuOSFsMutation *mutations;
    size_t mutation_count;
    size_t mutation_capacity;
    WuBuOSFsSnapshot *snapshots;
    size_t snapshot_count;
    size_t snapshot_capacity;
    uint64_t next_snapshot_id;
    uint64_t next_seq;
    WuBuOSFsStats stats;
    bool ready;
} WuBuOSFsJournal;

typedef struct {
    uint64_t denied_escape_count;
    uint64_t undo_mismatch_count;
    uint64_t partial_commit_count;
    uint64_t secret_redaction_failures;
    uint64_t contract_cases_passed;
    uint64_t contract_cases_total;
    bool     all_passed;
} WuBuOSFsContractReport;

void wubu_os_fs_journal_default_config(WuBuOSFsConfig *cfg);
int  wubu_os_fs_journal_validate_config(const WuBuOSFsConfig *cfg);
int  wubu_os_fs_journal_init(WuBuOSFsJournal *j, const WuBuOSFsConfig *cfg);
void wubu_os_fs_journal_destroy(WuBuOSFsJournal *j);

int  wubu_os_fs_journal_add_rule(WuBuOSFsJournal *j, const char *pattern,
                                 bool prefix, uint32_t access_mask,
                                 WuBuOSFsPermission perm);
bool wubu_os_fs_journal_path_is_secret(const WuBuOSFsJournal *j,
                                       const char *path);
int  wubu_os_fs_journal_check(WuBuOSFsJournal *j, const char *path,
                              WuBuOSFsAccess access,
                              WuBuOSFsPermission *out_perm);

int  wubu_os_fs_journal_stage_write(WuBuOSFsJournal *j, const char *path,
                                    const void *data, size_t len);
int  wubu_os_fs_journal_stage_delete(WuBuOSFsJournal *j, const char *path);
int  wubu_os_fs_journal_view_read(WuBuOSFsJournal *j, const char *path,
                                  void *buf, size_t cap, size_t *out_len);

int  wubu_os_fs_journal_snapshot(WuBuOSFsJournal *j, const char *label,
                                 uint64_t *out_id);
int  wubu_os_fs_journal_undo(WuBuOSFsJournal *j, uint64_t snapshot_id);
int  wubu_os_fs_journal_abort(WuBuOSFsJournal *j);

int  wubu_os_fs_journal_commit(WuBuOSFsJournal *j);
int  wubu_os_fs_journal_commit_ex(WuBuOSFsJournal *j,
                                  uint32_t fault_after_applies);
int  wubu_os_fs_journal_recover(WuBuOSFsJournal *j, uint64_t *out_rolled_back);

void wubu_os_fs_journal_stats(const WuBuOSFsJournal *j, WuBuOSFsStats *out);
int  wubu_os_fs_journal_status_json(FILE *f, const WuBuOSFsJournal *j);
int  wubu_os_fs_journal_run_contract(const char *workspace_root,
                                     WuBuOSFsContractReport *out);

const char *wubu_os_fs_journal_access_name(WuBuOSFsAccess access);
const char *wubu_os_fs_journal_perm_name(WuBuOSFsPermission perm);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_FS_JOURNAL_H */