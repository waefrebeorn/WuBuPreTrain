/*
 * test_wubu_os_effect_txn.c -- Contract tests for wubuos concurrent
 * effect transactions and resource locking:
 *   - non-conflicting effects on distinct resources both commit;
 *   - conflicting concurrent commits are rejected (write/write, read/write);
 *   - an aborted transaction leaves no partial effect on any resource;
 *   - exclusive locks serialize conflicting work and release on settle;
 *   - decision traces are deterministic and exportable as JSON lines;
 *   - concurrent threads racing on one resource produce exactly one commit.
 *
 * Emits a WUBU_OS_EFFECT_TXN_GATE_JSON report consumed by
 * scripts/wubu_os_effect_txn_gate.py.
 */
#include "wubu_os_effect_txn.h"

#include <inttypes.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

static uint64_t g_conflicting_commit_accept_count = 0;
static uint64_t g_partial_abort_effect_count = 0;
static uint64_t g_contract_cases = 0;
static uint64_t g_contract_cases_passed = 0;
static uint64_t g_nonconflicting_commits = 0;
static uint64_t g_conflict_aborts = 0;
static uint64_t g_aborted_transactions = 0;
static uint64_t g_lock_contentions = 0;
static uint64_t g_trace_events = 0;
static uint64_t g_concurrent_workers = 0;
static uint64_t g_concurrent_commits = 0;
static bool g_deterministic_trace = false;
static uint64_t g_deterministic_digest = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

#define CONTRACT(cond, fmt, ...) do { \
    g_contract_cases++; \
    if (cond) { g_contract_cases_passed++; g_pass++; } \
    else { g_fail++; fprintf(stderr, "CONTRACT FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

static int init_mgr(WuBuOSEffectTxn *mgr)
{
    WuBuOSEffectTxnConfig cfg;
    wubu_os_effect_txn_default_config(&cfg);
    cfg.max_trace_entries = 512u;
    return wubu_os_effect_txn_init(mgr, &cfg);
}

static bool view_matches(const WuBuOSEffectTxn *mgr, const char *resource,
                         uint64_t version, const char *payload)
{
    WuBuOSEffectTxnResourceView view;
    if (wubu_os_effect_txn_resource_view(mgr, resource, &view) !=
        WUBU_OS_EFFECT_TXN_OK) {
        return false;
    }
    if (view.version != version) return false;
    size_t expected_len = payload ? strlen(payload) : 0u;
    if (view.payload_len != expected_len) return false;
    if (expected_len > 0u &&
        memcmp(view.payload, payload, expected_len) != 0) {
        return false;
    }
    return true;
}

static bool view_absent(const WuBuOSEffectTxn *mgr, const char *resource)
{
    WuBuOSEffectTxnResourceView view;
    return wubu_os_effect_txn_resource_view(mgr, resource, &view) ==
           WUBU_OS_EFFECT_TXN_ENOENT;
}

static void accumulate_stats(const WuBuOSEffectTxn *mgr)
{
    WuBuOSEffectTxnStats stats;
    wubu_os_effect_txn_stats(mgr, &stats);
    g_aborted_transactions += stats.transactions_aborted;
    g_lock_contentions += stats.lock_contentions;
    g_conflict_aborts += stats.conflicting_commit_rejected;
}

static void test_config_and_lifecycle(void)
{
    WuBuOSEffectTxnConfig cfg;
    wubu_os_effect_txn_default_config(&cfg);
    CONTRACT(wubu_os_effect_txn_validate_config(&cfg) == WUBU_OS_EFFECT_TXN_OK,
             "default config rejected");

    WuBuOSEffectTxnConfig bad = cfg;
    bad.max_resources = 0u;
    CONTRACT(wubu_os_effect_txn_validate_config(&bad) ==
             WUBU_OS_EFFECT_TXN_EINVAL, "zero max_resources accepted");
    bad = cfg;
    bad.max_resources = WUBU_OS_EFFECT_TXN_MAX_RESOURCES + 1u;
    CONTRACT(wubu_os_effect_txn_validate_config(&bad) ==
             WUBU_OS_EFFECT_TXN_EINVAL, "oversized max_resources accepted");
    bad = cfg;
    bad.max_name_bytes = 0u;
    CONTRACT(wubu_os_effect_txn_validate_config(&bad) ==
             WUBU_OS_EFFECT_TXN_EINVAL, "zero max_name_bytes accepted");
    bad = cfg;
    bad.max_payload_bytes = 0u;
    CONTRACT(wubu_os_effect_txn_validate_config(&bad) ==
             WUBU_OS_EFFECT_TXN_EINVAL, "zero max_payload_bytes accepted");
    bad = cfg;
    bad.max_trace_entries = 0u;
    CONTRACT(wubu_os_effect_txn_validate_config(&bad) ==
             WUBU_OS_EFFECT_TXN_EINVAL, "zero max_trace_entries accepted");
    CONTRACT(wubu_os_effect_txn_validate_config(NULL) ==
             WUBU_OS_EFFECT_TXN_EINVAL, "NULL config accepted");

    WuBuOSEffectTxn mgr;
    memset(&mgr, 0, sizeof(mgr));
    CONTRACT(init_mgr(&mgr) == WUBU_OS_EFFECT_TXN_OK, "init failed");
    CONTRACT(wubu_os_effect_txn_begin(&mgr, 1u, NULL) ==
             WUBU_OS_EFFECT_TXN_OK, "begin failed");
    wubu_os_effect_txn_destroy(&mgr);
    wubu_os_effect_txn_destroy(&mgr);
    CONTRACT(!mgr.ready, "destroy did not clear manager");
}

static void test_nonconflicting_commit(void)
{
    WuBuOSEffectTxn mgr;
    CHECK(init_mgr(&mgr) == WUBU_OS_EFFECT_TXN_OK, "init failed");
    size_t first = 0u;
    size_t second = 0u;
    int rc_a = wubu_os_effect_txn_begin(&mgr, 101u, &first);
    int rc_b = wubu_os_effect_txn_begin(&mgr, 102u, &second);
    CONTRACT(rc_a == WUBU_OS_EFFECT_TXN_OK &&
             rc_b == WUBU_OS_EFFECT_TXN_OK, "concurrent begin failed");

    rc_a = wubu_os_effect_txn_stage(&mgr, first, 11u, 1u, "alpha",
                                    "payload-a", 9u);
    rc_b = wubu_os_effect_txn_stage(&mgr, second, 22u, 2u, "beta",
                                    "payload-b", 9u);
    CONTRACT(rc_a == WUBU_OS_EFFECT_TXN_OK &&
             rc_b == WUBU_OS_EFFECT_TXN_OK, "staging distinct resources failed");

    int commit_a = wubu_os_effect_txn_commit(&mgr, first);
    int commit_b = wubu_os_effect_txn_commit(&mgr, second);
    if (commit_a == WUBU_OS_EFFECT_TXN_OK) g_nonconflicting_commits++;
    if (commit_b == WUBU_OS_EFFECT_TXN_OK) g_nonconflicting_commits++;
    CONTRACT(commit_a == WUBU_OS_EFFECT_TXN_OK &&
             commit_b == WUBU_OS_EFFECT_TXN_OK,
             "non-conflicting commits rejected (%d, %d)", commit_a, commit_b);
    CONTRACT(view_matches(&mgr, "alpha", 1u, "payload-a"),
             "alpha resource view mismatch");
    CONTRACT(view_matches(&mgr, "beta", 1u, "payload-b"),
             "beta resource view mismatch");

    WuBuOSEffectTxnState state = WUBU_OS_EFFECT_TXN_STATE_OPEN;
    WuBuOSEffectTxnDecision decision = WUBU_OS_EFFECT_TXN_DECISION_NONE;
    CONTRACT(wubu_os_effect_txn_state(&mgr, first, &state, &decision) ==
             WUBU_OS_EFFECT_TXN_OK &&
             state == WUBU_OS_EFFECT_TXN_STATE_COMMITTED &&
             decision == WUBU_OS_EFFECT_TXN_DECISION_COMMIT,
             "committed transaction state mismatch");
    accumulate_stats(&mgr);
    wubu_os_effect_txn_destroy(&mgr);
}

static void test_conflicting_commit_rejected(void)
{
    WuBuOSEffectTxn mgr;
    CHECK(init_mgr(&mgr) == WUBU_OS_EFFECT_TXN_OK, "init failed");

    size_t first = 0u;
    size_t second = 0u;
    CHECK(wubu_os_effect_txn_begin(&mgr, 201u, &first) ==
          WUBU_OS_EFFECT_TXN_OK, "begin 201 failed");
    CHECK(wubu_os_effect_txn_begin(&mgr, 202u, &second) ==
          WUBU_OS_EFFECT_TXN_OK, "begin 202 failed");
    CHECK(wubu_os_effect_txn_stage(&mgr, first, 1u, 1u, "shared",
                                   "first", 5u) == WUBU_OS_EFFECT_TXN_OK,
          "stage 201 failed");
    CHECK(wubu_os_effect_txn_stage(&mgr, second, 2u, 2u, "shared",
                                   "second", 6u) == WUBU_OS_EFFECT_TXN_OK,
          "stage 202 failed");

    int first_commit = wubu_os_effect_txn_commit(&mgr, first);
    int second_commit = wubu_os_effect_txn_commit(&mgr, second);
    if (first_commit == WUBU_OS_EFFECT_TXN_OK) g_nonconflicting_commits++;
    if (second_commit == WUBU_OS_EFFECT_TXN_OK) {
        g_conflicting_commit_accept_count++;
    }
    CONTRACT(first_commit == WUBU_OS_EFFECT_TXN_OK,
             "first write commit failed (%d)", first_commit);
    CONTRACT(second_commit == WUBU_OS_EFFECT_TXN_ECONFLICT,
             "conflicting commit not rejected (%d)", second_commit);
    CONTRACT(view_matches(&mgr, "shared", 1u, "first"),
             "conflicting commit applied a partial effect");

    WuBuOSEffectTxnState state = WUBU_OS_EFFECT_TXN_STATE_OPEN;
    WuBuOSEffectTxnDecision decision = WUBU_OS_EFFECT_TXN_DECISION_NONE;
    CHECK(wubu_os_effect_txn_state(&mgr, second, &state, &decision) ==
          WUBU_OS_EFFECT_TXN_OK, "state query failed");
    CONTRACT(state == WUBU_OS_EFFECT_TXN_STATE_ABORTED &&
             decision == WUBU_OS_EFFECT_TXN_DECISION_CONFLICT_ABORT,
             "conflict decision state mismatch");

    /* Read/write conflict: 203 reads state, 204 overwrites it, 203 must abort
     * even though its own write targets a disjoint resource. */
    size_t reader = 0u;
    size_t writer = 0u;
    CHECK(wubu_os_effect_txn_begin(&mgr, 203u, &reader) ==
          WUBU_OS_EFFECT_TXN_OK, "begin 203 failed");
    CHECK(wubu_os_effect_txn_read(&mgr, reader, "state") ==
          WUBU_OS_EFFECT_TXN_OK, "read 203 failed");
    CHECK(wubu_os_effect_txn_stage(&mgr, reader, 3u, 3u, "other",
                                   "never", 5u) == WUBU_OS_EFFECT_TXN_OK,
          "stage 203 failed");
    CHECK(wubu_os_effect_txn_begin(&mgr, 204u, &writer) ==
          WUBU_OS_EFFECT_TXN_OK, "begin 204 failed");
    CHECK(wubu_os_effect_txn_stage(&mgr, writer, 4u, 4u, "state",
                                   "changed", 7u) == WUBU_OS_EFFECT_TXN_OK,
          "stage 204 failed");
    int writer_commit = wubu_os_effect_txn_commit(&mgr, writer);
    int reader_commit = wubu_os_effect_txn_commit(&mgr, reader);
    if (reader_commit == WUBU_OS_EFFECT_TXN_OK) {
        g_conflicting_commit_accept_count++;
    }
    CONTRACT(writer_commit == WUBU_OS_EFFECT_TXN_OK,
             "writer commit failed (%d)", writer_commit);
    CONTRACT(reader_commit == WUBU_OS_EFFECT_TXN_ECONFLICT,
             "stale read commit not rejected (%d)", reader_commit);
    CONTRACT(view_absent(&mgr, "other"),
             "stale-read abort leaked its staged effect");

    /* Blind write/write conflict with no read set. */
    size_t blind_a = 0u;
    size_t blind_b = 0u;
    CHECK(wubu_os_effect_txn_begin(&mgr, 205u, &blind_a) ==
          WUBU_OS_EFFECT_TXN_OK, "begin 205 failed");
    CHECK(wubu_os_effect_txn_begin(&mgr, 206u, &blind_b) ==
          WUBU_OS_EFFECT_TXN_OK, "begin 206 failed");
    CHECK(wubu_os_effect_txn_stage(&mgr, blind_a, 5u, 5u, "blind",
                                   "a", 1u) == WUBU_OS_EFFECT_TXN_OK,
          "stage 205 failed");
    CHECK(wubu_os_effect_txn_stage(&mgr, blind_b, 6u, 6u, "blind",
                                   "b", 1u) == WUBU_OS_EFFECT_TXN_OK,
          "stage 206 failed");
    int blind_commit_a = wubu_os_effect_txn_commit(&mgr, blind_a);
    int blind_commit_b = wubu_os_effect_txn_commit(&mgr, blind_b);
    if (blind_commit_b == WUBU_OS_EFFECT_TXN_OK) {
        g_conflicting_commit_accept_count++;
    }
    CONTRACT(blind_commit_a == WUBU_OS_EFFECT_TXN_OK &&
             blind_commit_b == WUBU_OS_EFFECT_TXN_ECONFLICT,
             "blind write conflict not rejected (%d, %d)",
             blind_commit_a, blind_commit_b);
    CONTRACT(view_matches(&mgr, "blind", 1u, "a"),
             "blind conflict applied second writer");
    accumulate_stats(&mgr);
    wubu_os_effect_txn_destroy(&mgr);
}

static bool resource_snapshot_changed(const WuBuOSEffectTxn *mgr,
                                      const char *resource,
                                      uint64_t expected_version,
                                      const char *expected_payload)
{
    if (expected_version == 0u) {
        return !view_absent(mgr, resource);
    }
    return !view_matches(mgr, resource, expected_version, expected_payload);
}

static void test_abort_leaves_no_partial_effect(void)
{
    WuBuOSEffectTxn mgr;
    CHECK(init_mgr(&mgr) == WUBU_OS_EFFECT_TXN_OK, "init failed");

    /* Seed a committed baseline first. */
    size_t seed = 0u;
    CHECK(wubu_os_effect_txn_begin(&mgr, 300u, &seed) ==
          WUBU_OS_EFFECT_TXN_OK, "begin 300 failed");
    CHECK(wubu_os_effect_txn_stage(&mgr, seed, 1u, 1u, "x", "base", 4u) ==
          WUBU_OS_EFFECT_TXN_OK, "stage 300 failed");
    CHECK(wubu_os_effect_txn_commit(&mgr, seed) == WUBU_OS_EFFECT_TXN_OK,
          "commit 300 failed");
    g_nonconflicting_commits++;

    size_t explicit_abort = 0u;
    CHECK(wubu_os_effect_txn_begin(&mgr, 301u, &explicit_abort) ==
          WUBU_OS_EFFECT_TXN_OK, "begin 301 failed");
    CHECK(wubu_os_effect_txn_read(&mgr, explicit_abort, "x") ==
          WUBU_OS_EFFECT_TXN_OK, "read 301 failed");
    CHECK(wubu_os_effect_txn_stage(&mgr, explicit_abort, 2u, 2u, "x",
                                   "changed", 7u) == WUBU_OS_EFFECT_TXN_OK,
          "stage 301 x failed");
    CHECK(wubu_os_effect_txn_stage(&mgr, explicit_abort, 3u, 3u, "y",
                                   "new", 3u) == WUBU_OS_EFFECT_TXN_OK,
          "stage 301 y failed");
    int abort_rc = wubu_os_effect_txn_abort(&mgr, explicit_abort);
    CONTRACT(abort_rc == WUBU_OS_EFFECT_TXN_OK, "explicit abort failed");

    if (resource_snapshot_changed(&mgr, "x", 1u, "base")) {
        g_partial_abort_effect_count++;
    }
    if (resource_snapshot_changed(&mgr, "y", 0u, NULL)) {
        g_partial_abort_effect_count++;
    }
    CONTRACT(view_matches(&mgr, "x", 1u, "base"),
             "explicit abort mutated existing resource");
    CONTRACT(view_absent(&mgr, "y"), "explicit abort leaked staged resource");

    WuBuOSEffectTxnState state = WUBU_OS_EFFECT_TXN_STATE_OPEN;
    WuBuOSEffectTxnDecision decision = WUBU_OS_EFFECT_TXN_DECISION_NONE;
    CHECK(wubu_os_effect_txn_state(&mgr, explicit_abort, &state, &decision) ==
          WUBU_OS_EFFECT_TXN_OK, "state query 301 failed");
    CONTRACT(state == WUBU_OS_EFFECT_TXN_STATE_ABORTED &&
             decision == WUBU_OS_EFFECT_TXN_DECISION_EXPLICIT_ABORT,
             "explicit abort decision mismatch");
    CONTRACT(wubu_os_effect_txn_commit(&mgr, explicit_abort) ==
             WUBU_OS_EFFECT_TXN_ESTATE, "commit after abort accepted");

    /* Multi-effect conflict abort: the winning commit on x must not drag the
     * loser's staged y effect into the committed state. */
    size_t loser = 0u;
    size_t winner = 0u;
    CHECK(wubu_os_effect_txn_begin(&mgr, 302u, &loser) ==
          WUBU_OS_EFFECT_TXN_OK, "begin 302 failed");
    CHECK(wubu_os_effect_txn_stage(&mgr, loser, 4u, 4u, "x",
                                   "loser-x", 7u) == WUBU_OS_EFFECT_TXN_OK,
          "stage 302 x failed");
    CHECK(wubu_os_effect_txn_stage(&mgr, loser, 5u, 5u, "y",
                                   "loser-y", 7u) == WUBU_OS_EFFECT_TXN_OK,
          "stage 302 y failed");
    CHECK(wubu_os_effect_txn_begin(&mgr, 303u, &winner) ==
          WUBU_OS_EFFECT_TXN_OK, "begin 303 failed");
    CHECK(wubu_os_effect_txn_stage(&mgr, winner, 6u, 6u, "x",
                                   "winner-x", 8u) == WUBU_OS_EFFECT_TXN_OK,
          "stage 303 x failed");
    CHECK(wubu_os_effect_txn_commit(&mgr, winner) == WUBU_OS_EFFECT_TXN_OK,
          "winner commit failed");
    int loser_commit = wubu_os_effect_txn_commit(&mgr, loser);
    CONTRACT(loser_commit == WUBU_OS_EFFECT_TXN_ECONFLICT,
             "multi-effect conflict not rejected (%d)", loser_commit);
    if (loser_commit == WUBU_OS_EFFECT_TXN_OK) {
        g_conflicting_commit_accept_count++;
    }
    if (resource_snapshot_changed(&mgr, "x", 2u, "winner-x")) {
        g_partial_abort_effect_count++;
    }
    if (resource_snapshot_changed(&mgr, "y", 0u, NULL)) {
        g_partial_abort_effect_count++;
    }
    CONTRACT(view_matches(&mgr, "x", 2u, "winner-x"),
             "winner effect missing after conflict abort");
    CONTRACT(view_absent(&mgr, "y"),
             "conflict abort leaked its second staged effect");

    accumulate_stats(&mgr);
    wubu_os_effect_txn_destroy(&mgr);
}

static void test_locks_and_sealing(void)
{
    WuBuOSEffectTxn mgr;
    CHECK(init_mgr(&mgr) == WUBU_OS_EFFECT_TXN_OK, "init failed");

    size_t holder = 0u;
    size_t waiter = 0u;
    CHECK(wubu_os_effect_txn_begin(&mgr, 401u, &holder) ==
          WUBU_OS_EFFECT_TXN_OK, "begin 401 failed");
    CHECK(wubu_os_effect_txn_begin(&mgr, 402u, &waiter) ==
          WUBU_OS_EFFECT_TXN_OK, "begin 402 failed");
    CONTRACT(wubu_os_effect_txn_lock(&mgr, holder, "res") ==
             WUBU_OS_EFFECT_TXN_OK, "lock acquire failed");
    CONTRACT(wubu_os_effect_txn_lock(&mgr, waiter, "res") ==
             WUBU_OS_EFFECT_TXN_EBUSY, "contended lock accepted");
    CONTRACT(wubu_os_effect_txn_stage(&mgr, waiter, 1u, 1u, "res",
                                      "blocked", 7u) ==
             WUBU_OS_EFFECT_TXN_EBUSY, "stage on locked resource accepted");
    CHECK(wubu_os_effect_txn_commit(&mgr, holder) == WUBU_OS_EFFECT_TXN_OK,
          "holder commit failed");
    CONTRACT(wubu_os_effect_txn_lock(&mgr, waiter, "res") ==
             WUBU_OS_EFFECT_TXN_OK, "lock not released after commit");
    CONTRACT(wubu_os_effect_txn_stage(&mgr, waiter, 2u, 2u, "res",
                                      "allowed", 7u) ==
             WUBU_OS_EFFECT_TXN_OK, "stage after lock release failed");
    CONTRACT(wubu_os_effect_txn_commit(&mgr, waiter) ==
             WUBU_OS_EFFECT_TXN_OK, "waiter commit failed");
    CONTRACT(view_matches(&mgr, "res", 1u, "allowed"),
             "locked commit payload mismatch");

    /* Locks release on abort and explicit unlock. */
    size_t aborter = 0u;
    size_t next = 0u;
    CHECK(wubu_os_effect_txn_begin(&mgr, 403u, &aborter) ==
          WUBU_OS_EFFECT_TXN_OK, "begin 403 failed");
    CHECK(wubu_os_effect_txn_lock(&mgr, aborter, "res") ==
          WUBU_OS_EFFECT_TXN_OK, "lock 403 failed");
    CHECK(wubu_os_effect_txn_abort(&mgr, aborter) ==
          WUBU_OS_EFFECT_TXN_OK, "abort 403 failed");
    CONTRACT(wubu_os_effect_txn_begin(&mgr, 404u, &next) ==
             WUBU_OS_EFFECT_TXN_OK &&
             wubu_os_effect_txn_lock(&mgr, next, "res") ==
             WUBU_OS_EFFECT_TXN_OK, "lock not released after abort");
    CONTRACT(wubu_os_effect_txn_unlock(&mgr, next, "res") ==
             WUBU_OS_EFFECT_TXN_OK, "explicit unlock failed");
    CHECK(wubu_os_effect_txn_abort(&mgr, next) == WUBU_OS_EFFECT_TXN_OK,
          "abort 404 failed");

    /* Sealing freezes the footprint. */
    size_t sealed = 0u;
    CHECK(wubu_os_effect_txn_begin(&mgr, 405u, &sealed) ==
          WUBU_OS_EFFECT_TXN_OK, "begin 405 failed");
    CHECK(wubu_os_effect_txn_stage(&mgr, sealed, 3u, 3u, "seal-target",
                                   "s", 1u) == WUBU_OS_EFFECT_TXN_OK,
          "stage 405 failed");
    CONTRACT(wubu_os_effect_txn_seal(&mgr, sealed) ==
             WUBU_OS_EFFECT_TXN_OK, "seal failed");
    CONTRACT(wubu_os_effect_txn_seal(&mgr, sealed) ==
             WUBU_OS_EFFECT_TXN_ESTATE, "double seal accepted");
    CONTRACT(wubu_os_effect_txn_read(&mgr, sealed, "late") ==
             WUBU_OS_EFFECT_TXN_ESTATE, "late read after seal accepted");
    CONTRACT(wubu_os_effect_txn_stage(&mgr, sealed, 4u, 4u, "late",
                                      "x", 1u) ==
             WUBU_OS_EFFECT_TXN_ESTATE, "late stage after seal accepted");
    CONTRACT(wubu_os_effect_txn_lock(&mgr, sealed, "late") ==
             WUBU_OS_EFFECT_TXN_ESTATE, "late lock after seal accepted");
    CONTRACT(wubu_os_effect_txn_commit(&mgr, sealed) ==
             WUBU_OS_EFFECT_TXN_OK, "sealed commit failed");
    CONTRACT(wubu_os_effect_txn_commit(&mgr, sealed) ==
             WUBU_OS_EFFECT_TXN_ESTATE, "double commit accepted");
    CONTRACT(wubu_os_effect_txn_abort(&mgr, sealed) ==
             WUBU_OS_EFFECT_TXN_ESTATE, "abort after commit accepted");

    accumulate_stats(&mgr);
    wubu_os_effect_txn_destroy(&mgr);
}

static void test_bounds_and_validation(void)
{
    WuBuOSEffectTxn mgr;
    CHECK(init_mgr(&mgr) == WUBU_OS_EFFECT_TXN_OK, "init failed");

    size_t txn = 0u;
    CHECK(wubu_os_effect_txn_begin(&mgr, 501u, &txn) ==
          WUBU_OS_EFFECT_TXN_OK, "begin 501 failed");
    CONTRACT(wubu_os_effect_txn_stage(&mgr, txn, 7u, 7u, "dup",
                                      "a", 1u) == WUBU_OS_EFFECT_TXN_OK,
             "first duplicate-id stage failed");
    CONTRACT(wubu_os_effect_txn_stage(&mgr, txn, 7u, 8u, "dup",
                                      "b", 1u) == WUBU_OS_EFFECT_TXN_EINVAL,
             "duplicate effect id accepted");

    char oversized[WUBU_OS_EFFECT_TXN_PAYLOAD_MAX + 2u];
    memset(oversized, 'p', sizeof(oversized));
    CONTRACT(wubu_os_effect_txn_stage(&mgr, txn, 8u, 8u, "big",
                                      oversized,
                                      WUBU_OS_EFFECT_TXN_PAYLOAD_MAX + 1u) ==
             WUBU_OS_EFFECT_TXN_ECAP, "oversized payload accepted");
    CONTRACT(wubu_os_effect_txn_stage(&mgr, txn, 9u, 9u, "nullptr",
                                      NULL, 1u) ==
             WUBU_OS_EFFECT_TXN_EINVAL, "NULL payload accepted");

    char long_name[WUBU_OS_EFFECT_TXN_NAME_MAX + 8u];
    memset(long_name, 'n', sizeof(long_name) - 1u);
    long_name[sizeof(long_name) - 1u] = '\0';
    CONTRACT(wubu_os_effect_txn_stage(&mgr, txn, 10u, 10u, long_name,
                                      "a", 1u) ==
             WUBU_OS_EFFECT_TXN_EINVAL, "oversized name accepted");
    CONTRACT(wubu_os_effect_txn_stage(&mgr, txn, 11u, 11u, "",
                                      "a", 1u) ==
             WUBU_OS_EFFECT_TXN_EINVAL, "empty name accepted");

    CONTRACT(wubu_os_effect_txn_stage(&mgr, txn, 12u, 12u, "empty-payload",
                                      NULL, 0u) ==
             WUBU_OS_EFFECT_TXN_OK, "zero-length payload rejected");
    CHECK(wubu_os_effect_txn_commit(&mgr, txn) == WUBU_OS_EFFECT_TXN_OK,
          "commit 501 failed");
    CONTRACT(view_matches(&mgr, "empty-payload", 1u, ""),
             "zero-length payload commit mismatch");
    CONTRACT(wubu_os_effect_txn_resource_view(&mgr, "missing", NULL) ==
             WUBU_OS_EFFECT_TXN_EINVAL, "NULL view accepted");

    WuBuOSEffectTxnState state = WUBU_OS_EFFECT_TXN_STATE_OPEN;
    WuBuOSEffectTxnDecision decision = WUBU_OS_EFFECT_TXN_DECISION_NONE;
    CONTRACT(wubu_os_effect_txn_state(&mgr, 99u, &state, &decision) ==
             WUBU_OS_EFFECT_TXN_EINVAL, "out-of-range state accepted");

    WuBuOSEffectTxnConfig tight;
    wubu_os_effect_txn_default_config(&tight);
    tight.max_transactions = 1u;
    tight.max_resources = 1u;
    tight.max_reads_per_txn = 1u;
    tight.max_effects_per_txn = 1u;
    WuBuOSEffectTxn small;
    CHECK(wubu_os_effect_txn_init(&small, &tight) == WUBU_OS_EFFECT_TXN_OK,
          "small init failed");
    size_t only = 0u;
    size_t blocked = 0u;
    CHECK(wubu_os_effect_txn_begin(&small, 601u, &only) ==
          WUBU_OS_EFFECT_TXN_OK, "begin 601 failed");
    CONTRACT(wubu_os_effect_txn_begin(&small, 602u, &blocked) ==
             WUBU_OS_EFFECT_TXN_ECAP, "transaction slot overrun accepted");
    CHECK(wubu_os_effect_txn_stage(&small, only, 1u, 1u, "one",
                                   "v", 1u) == WUBU_OS_EFFECT_TXN_OK,
          "stage 601 failed");
    CONTRACT(wubu_os_effect_txn_stage(&small, only, 2u, 2u, "two",
                                      "v", 1u) == WUBU_OS_EFFECT_TXN_ECAP,
             "resource overrun accepted");
    CONTRACT(wubu_os_effect_txn_stage(&small, only, 3u, 3u, "one",
                                      "v2", 2u) == WUBU_OS_EFFECT_TXN_ECAP,
             "effect overrun accepted");
    CHECK(wubu_os_effect_txn_abort(&small, only) ==
          WUBU_OS_EFFECT_TXN_OK, "abort 601 failed");
    CONTRACT(wubu_os_effect_txn_read(&small, only, "one") ==
             WUBU_OS_EFFECT_TXN_ESTATE, "read after abort accepted");
    wubu_os_effect_txn_destroy(&small);
    wubu_os_effect_txn_destroy(&mgr);
}

static void run_trace_scenario(WuBuOSEffectTxn *mgr)
{
    size_t winner = 0u;
    size_t loser = 0u;
    size_t txn = 0u;
    CHECK(wubu_os_effect_txn_begin(mgr, 901u, &winner) ==
          WUBU_OS_EFFECT_TXN_OK, "scenario begin 901 failed");
    CHECK(wubu_os_effect_txn_begin(mgr, 902u, &loser) ==
          WUBU_OS_EFFECT_TXN_OK, "scenario begin 902 failed");
    CHECK(wubu_os_effect_txn_read(mgr, winner, "trace-r") ==
          WUBU_OS_EFFECT_TXN_OK, "scenario read 901 failed");
    CHECK(wubu_os_effect_txn_read(mgr, loser, "trace-r") ==
          WUBU_OS_EFFECT_TXN_OK, "scenario read 902 failed");
    CHECK(wubu_os_effect_txn_stage(mgr, winner, 1u, 1u, "trace-r",
                                   "one", 3u) == WUBU_OS_EFFECT_TXN_OK,
          "scenario stage 901 failed");
    CHECK(wubu_os_effect_txn_stage(mgr, loser, 2u, 2u, "trace-r",
                                   "two", 3u) == WUBU_OS_EFFECT_TXN_OK,
          "scenario stage 902 failed");
    CHECK(wubu_os_effect_txn_seal(mgr, winner) == WUBU_OS_EFFECT_TXN_OK,
          "scenario seal 901 failed");
    CHECK(wubu_os_effect_txn_commit(mgr, winner) == WUBU_OS_EFFECT_TXN_OK,
          "scenario commit 901 failed");
    CHECK(wubu_os_effect_txn_commit(mgr, loser) ==
          WUBU_OS_EFFECT_TXN_ECONFLICT, "scenario conflict 902 missing");

    CHECK(wubu_os_effect_txn_begin(mgr, 903u, &txn) ==
          WUBU_OS_EFFECT_TXN_OK, "scenario begin 903 failed");
    CHECK(wubu_os_effect_txn_stage(mgr, txn, 3u, 3u, "trace-s",
                                   "three", 5u) == WUBU_OS_EFFECT_TXN_OK,
          "scenario stage 903 failed");
    CHECK(wubu_os_effect_txn_abort(mgr, txn) == WUBU_OS_EFFECT_TXN_OK,
          "scenario abort 903 failed");

    CHECK(wubu_os_effect_txn_begin(mgr, 904u, &txn) ==
          WUBU_OS_EFFECT_TXN_OK, "scenario begin 904 failed");
    CHECK(wubu_os_effect_txn_lock(mgr, txn, "trace-l") ==
          WUBU_OS_EFFECT_TXN_OK, "scenario lock 904 failed");
    CHECK(wubu_os_effect_txn_stage(mgr, txn, 4u, 4u, "trace-l",
                                   "four", 4u) == WUBU_OS_EFFECT_TXN_OK,
          "scenario stage 904 failed");
    CHECK(wubu_os_effect_txn_commit(mgr, txn) == WUBU_OS_EFFECT_TXN_OK,
          "scenario commit 904 failed");
}

static void test_deterministic_trace(void)
{
    WuBuOSEffectTxn first;
    WuBuOSEffectTxn second;
    CHECK(init_mgr(&first) == WUBU_OS_EFFECT_TXN_OK, "init first failed");
    CHECK(init_mgr(&second) == WUBU_OS_EFFECT_TXN_OK, "init second failed");
    run_trace_scenario(&first);
    run_trace_scenario(&second);

    static char export_a[65536];
    static char export_b[65536];
    size_t len_a = 0u;
    size_t len_b = 0u;
    int rc_a = wubu_os_effect_txn_trace_export(&first, export_a,
                                               sizeof(export_a), &len_a);
    int rc_b = wubu_os_effect_txn_trace_export(&second, export_b,
                                               sizeof(export_b), &len_b);
    uint64_t digest_a = wubu_os_effect_txn_trace_digest(&first);
    uint64_t digest_b = wubu_os_effect_txn_trace_digest(&second);

    g_deterministic_trace = (rc_a == WUBU_OS_EFFECT_TXN_OK &&
                             rc_b == WUBU_OS_EFFECT_TXN_OK &&
                             len_a == len_b &&
                             strcmp(export_a, export_b) == 0 &&
                             digest_a == digest_b && digest_a != 0u);
    g_deterministic_digest = digest_a;
    g_trace_events = wubu_os_effect_txn_trace_count(&first);

    CONTRACT(g_deterministic_trace,
             "decision trace is not deterministic across identical runs");
    CONTRACT(wubu_os_effect_txn_trace_count(&first) ==
             wubu_os_effect_txn_trace_count(&second),
             "trace entry counts diverge");
    CONTRACT(strstr(export_a, "\"event\":\"conflict_abort\"") != NULL,
             "conflict_abort missing from trace export");
    CONTRACT(strstr(export_a, "\"event\":\"stage\"") != NULL,
             "stage event missing from trace export");

    char tiny[16];
    size_t tiny_len = 0u;
    CONTRACT(wubu_os_effect_txn_trace_export(&first, tiny, sizeof(tiny),
                                             &tiny_len) ==
             WUBU_OS_EFFECT_TXN_ECAP, "short trace buffer accepted");
    CONTRACT(wubu_os_effect_txn_trace_export(&first, NULL, 0u, &tiny_len) ==
             WUBU_OS_EFFECT_TXN_EINVAL, "NULL trace buffer accepted");
    CONTRACT(wubu_os_effect_txn_trace_digest(NULL) == 0u,
             "NULL manager digest accepted");

    WuBuOSEffectTxnStats stats;
    wubu_os_effect_txn_stats(&first, &stats);
    CONTRACT(stats.trace_events == g_trace_events &&
             stats.trace_overflow == 0u,
             "trace stats mismatch");

    wubu_os_effect_txn_destroy(&first);
    wubu_os_effect_txn_destroy(&second);
}

typedef struct {
    WuBuOSEffectTxn *mgr;
    pthread_barrier_t *ready;
    pthread_barrier_t *go;
    uint64_t txn_id;
    int rc;
} ConcurrentWorker;

static void *concurrent_worker_main(void *arg)
{
    ConcurrentWorker *worker = (ConcurrentWorker *)arg;
    size_t index = 0u;
    int rc = wubu_os_effect_txn_begin(worker->mgr, worker->txn_id, &index);
    if (rc == WUBU_OS_EFFECT_TXN_OK) {
        rc = wubu_os_effect_txn_stage(worker->mgr, index, 1u,
                                      worker->txn_id, "contended",
                                      "race", 4u);
    }
    pthread_barrier_wait(worker->ready);
    pthread_barrier_wait(worker->go);
    if (rc == WUBU_OS_EFFECT_TXN_OK) {
        rc = wubu_os_effect_txn_commit(worker->mgr, index);
    }
    worker->rc = rc;
    return NULL;
}

static void test_concurrent_commits(void)
{
    enum { WORKERS = 4 };
    WuBuOSEffectTxn mgr;
    CHECK(init_mgr(&mgr) == WUBU_OS_EFFECT_TXN_OK, "init failed");

    pthread_barrier_t ready;
    pthread_barrier_t go;
    CHECK(pthread_barrier_init(&ready, NULL, WORKERS) == 0,
          "ready barrier init failed");
    CHECK(pthread_barrier_init(&go, NULL, WORKERS) == 0,
          "go barrier init failed");

    pthread_t threads[WORKERS];
    ConcurrentWorker workers[WORKERS];
    for (size_t i = 0; i < WORKERS; i++) {
        workers[i].mgr = &mgr;
        workers[i].ready = &ready;
        workers[i].go = &go;
        workers[i].txn_id = 1000u + (uint64_t)i;
        workers[i].rc = WUBU_OS_EFFECT_TXN_EINVAL;
        CHECK(pthread_create(&threads[i], NULL, concurrent_worker_main,
                             &workers[i]) == 0, "thread create failed");
    }
    for (size_t i = 0; i < WORKERS; i++) {
        CHECK(pthread_join(threads[i], NULL) == 0, "thread join failed");
    }
    pthread_barrier_destroy(&ready);
    pthread_barrier_destroy(&go);

    uint64_t commits = 0u;
    uint64_t conflicts = 0u;
    for (size_t i = 0; i < WORKERS; i++) {
        if (workers[i].rc == WUBU_OS_EFFECT_TXN_OK) commits++;
        else if (workers[i].rc == WUBU_OS_EFFECT_TXN_ECONFLICT) conflicts++;
    }
    g_concurrent_workers = WORKERS;
    g_concurrent_commits = commits;
    if (commits > 1u) {
        g_conflicting_commit_accept_count += commits - 1u;
    }
    CONTRACT(commits == 1u, "expected exactly one concurrent commit, got %" PRIu64,
             commits);
    CONTRACT(conflicts == WORKERS - 1u,
             "expected %d conflicts, got %" PRIu64, WORKERS - 1, conflicts);
    CONTRACT(view_matches(&mgr, "contended", 1u, "race"),
             "contended resource state mismatch after race");
    if (commits == 1u) g_nonconflicting_commits++;

    accumulate_stats(&mgr);
    wubu_os_effect_txn_destroy(&mgr);
}

static void test_name_helpers(void)
{
    CONTRACT(strcmp(wubu_os_effect_txn_state_name(
                        WUBU_OS_EFFECT_TXN_STATE_COMMITTED),
                    "committed") == 0, "state name mismatch");
    CONTRACT(strcmp(wubu_os_effect_txn_decision_name(
                        WUBU_OS_EFFECT_TXN_DECISION_CONFLICT_ABORT),
                    "conflict_abort") == 0, "decision name mismatch");
    CONTRACT(strcmp(wubu_os_effect_txn_event_name(
                        WUBU_OS_EFFECT_TXN_EVENT_CONFLICT_ABORT),
                    "conflict_abort") == 0, "event name mismatch");
    CONTRACT(strcmp(wubu_os_effect_txn_state_name(
                        (WuBuOSEffectTxnState)999),
                    "unknown") == 0, "unknown state name mismatch");
}

int main(void)
{
    test_config_and_lifecycle();
    test_nonconflicting_commit();
    test_conflicting_commit_rejected();
    test_abort_leaves_no_partial_effect();
    test_locks_and_sealing();
    test_bounds_and_validation();
    test_deterministic_trace();
    test_concurrent_commits();
    test_name_helpers();

    double contract_percent = 0.0;
    if (g_contract_cases > 0u) {
        contract_percent =
            100.0 * (double)g_contract_cases_passed / (double)g_contract_cases;
    }

    printf("WUBU_OS_EFFECT_TXN_GATE_JSON {"
           "\"schema\":\"wubu.os_effect_txn_gate\","
           "\"conflicting_commit_accept_count\":%" PRIu64 ","
           "\"partial_abort_effect_count\":%" PRIu64 ","
           "\"contract_cases_total\":%" PRIu64 ","
           "\"contract_cases_ok\":%" PRIu64 ","
           "\"contract_cases_passed\":%.6f,"
           "\"nonconflicting_commits\":%" PRIu64 ","
           "\"conflict_aborts\":%" PRIu64 ","
           "\"aborted_transactions\":%" PRIu64 ","
           "\"lock_contentions\":%" PRIu64 ","
           "\"trace_events\":%" PRIu64 ","
           "\"concurrent_workers\":%" PRIu64 ","
           "\"concurrent_commits\":%" PRIu64 ","
           "\"deterministic_trace\":%s,"
           "\"deterministic_digest\":%" PRIu64 ","
           "\"finite\":%s"
           "}\n",
           g_conflicting_commit_accept_count,
           g_partial_abort_effect_count,
           g_contract_cases,
           g_contract_cases_passed,
           contract_percent,
           g_nonconflicting_commits,
           g_conflict_aborts,
           g_aborted_transactions,
           g_lock_contentions,
           g_trace_events,
           g_concurrent_workers,
           g_concurrent_commits,
           g_deterministic_trace ? "true" : "false",
           g_deterministic_digest,
           (g_fail == 0) ? "true" : "false");

    fprintf(stderr, "wubu_os_effect_txn: %d passed, %d failed, "
            "%" PRIu64 "/%" PRIu64 " contract cases\n",
            g_pass, g_fail, g_contract_cases_passed, g_contract_cases);
    return g_fail == 0 ? 0 : 1;
}
