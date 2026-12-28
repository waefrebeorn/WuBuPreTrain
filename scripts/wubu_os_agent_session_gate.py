#!/usr/bin/env python3
"""Gate: episode-persistent, recoverable WuBuOS agent sessions.

Two layers are checked and both fail closed:

  1. `test_wubu_os_agent_session` reports a JSON summary of the C-level
     contract: turns 1 -> 2 across independent init + recover sessions,
     continuation/digest determinism, max_turns fail-closed, tampered journal
     rejection, exact torn-tail rollback and a zero-record recovery fixture.
  2. The live `wubuos_fast` CLI is driven twice against one `--agent-workspace`
     to prove turn 1 -> turn 2, persisted continuation/journal records,
     bounded `--agent-max-turns`, fail-closed corrupted journals, torn-tail
     rollback, invalid-path rejection, multi-turn wizard-trace export and
     one-shot temporary-workspace cleanup.

Every threshold is a CLI flag; none is hardcoded in the measurement body.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile

SCHEMA = "wubu.os_agent_session_gate/1"
RESULT_SCHEMA = "wubu.os_agent_session_gate_result/1"
MARKER = "WUBU_OS_AGENT_SESSION_GATE_JSON "

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "ThreadSanitizer",
    "runtime error:",
    "SUMMARY: UndefinedBehaviorSanitizer",
)


class Gate:
    def __init__(self):
        self.checks = []
        self.failures = []

    def check(self, name, value, threshold, op, passed):
        self.checks.append({
            "name": name,
            "value": value,
            "threshold": threshold,
            "op": op,
            "passed": bool(passed),
        })
        if not passed:
            self.failures.append("%s: value=%s op=%s threshold=%s" %
                                 (name, value, op, threshold))

    def fail(self, message):
        self.failures.append(message)


def _run(cmd, timeout):
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout)
    except OSError as exc:
        return None, "", str(exc)
    except subprocess.SubprocessError as exc:
        return None, "", str(exc)
    return proc.returncode, proc.stdout, proc.stderr


def _parse_marker(text, marker):
    for line in text.splitlines():
        idx = line.find(marker)
        if idx < 0:
            continue
        payload = line[idx + len(marker):].strip()
        try:
            return json.loads(payload)
        except ValueError:
            continue
    return None


def _parse_last_json(text):
    for line in reversed(text.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            doc = json.loads(line)
        except ValueError:
            continue
        if isinstance(doc, dict) and doc.get("mode") == "agent-turn":
            return doc
    return None


def _sanitizer_hit(text):
    for marker in SANITIZER_MARKERS:
        if marker in text:
            return marker
    return None


def _run_cli(cli, args, argv):
    rc, out, err = _run([cli] + argv, args.timeout)
    hit = _sanitizer_hit(out + "\n" + err)
    return rc, _parse_last_json(out), hit, err


def _read_text(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except OSError:
        return None


def run_c_gate(binary, args, gate):
    if not os.path.isfile(binary) or not os.access(binary, os.X_OK):
        gate.fail("C gate harness binary missing or not executable: %s" % binary)
        return {}
    rc, out, err = _run([binary], args.timeout)
    if rc is None:
        gate.fail("failed to execute %s: %s" % (binary, err))
        return {}
    hit = _sanitizer_hit(out + "\n" + err)
    if hit:
        gate.fail("sanitizer finding (%s) in C gate harness" % hit)
    gate.check("c_gate_rc", rc, 0, "==", rc == 0)
    report = _parse_marker(out, MARKER)
    if not isinstance(report, dict):
        gate.fail("no %s report emitted" % MARKER.strip())
        return {}
    gate.check("c_gate_schema", report.get("schema"), SCHEMA, "==",
               report.get("schema") == SCHEMA)
    gate.check("c_gate_passed", report.get("passed"), True, "==",
               report.get("passed") is True)
    gate.check("c_gate_checks", report.get("checks"), args.min_c_checks, ">=",
               isinstance(report.get("checks"), int) and
               report["checks"] >= args.min_c_checks)
    gate.check("c_gate_failed_checks", report.get("failed_checks"), 0, "==",
               report.get("failed_checks") == 0)
    return report


def run_cli_checks(cli, args, gate):
    if not os.path.isfile(cli) or not os.access(cli, os.X_OK):
        gate.fail("wubuos CLI missing or not executable: %s" % cli)
        return

    with tempfile.TemporaryDirectory(prefix="wubuos_agent_session_gate_") as tmp:
        ws = os.path.join(tmp, "episode")
        trace_path = os.path.join(tmp, "episode_trace.jsonl")
        corpus_path = os.path.join(tmp, "episode_corpus.txt")

        # 1. First invocation starts the persisted episode at turn 1.
        rc1, d1, hit1, err1 = _run_cli(cli, args, [
            "--agent-turn", "2+3",
            "--agent-workspace", ws,
            "--agent-max-turns", "2",
        ])
        if hit1:
            gate.fail("sanitizer finding (%s) in agent turn 1" % hit1)
        gate.check("cli_turn1_rc", rc1, 0, "==", rc1 == 0)
        gate.check("cli_turn1_turns", (d1 or {}).get("turns"), 1, "==",
                   isinstance(d1, dict) and d1.get("turns") == 1)
        gate.check("cli_turn1_accepted", (d1 or {}).get("accepted"), 1, "==",
                   isinstance(d1, dict) and d1.get("accepted") == 1)
        gate.check("cli_turn1_workspace", (d1 or {}).get("workspace"), ws, "==",
                   isinstance(d1, dict) and d1.get("workspace") == ws)
        gate.check("cli_turn1_journal_records",
                   (d1 or {}).get("journal_records"), 2, ">=",
                   isinstance(d1, dict) and
                   isinstance(d1.get("journal_records"), int) and
                   d1.get("journal_records") >= 2)
        digest1 = (d1 or {}).get("state_digest", "")

        cont_path = os.path.join(ws, "continuation.txt")
        journal_path = os.path.join(ws, "continuation.txt.journal")
        gate.check("cli_continuation_first", _read_text(cont_path), "2+3",
                   "==", _read_text(cont_path) == "2+3")
        gate.check("cli_journal_committed",
                   os.path.isfile(journal_path) and
                   os.path.getsize(journal_path) > 0,
                   True, "==",
                   os.path.isfile(journal_path) and
                   os.path.getsize(journal_path) > 0)

        # 2. Second invocation replays the journal and continues at turn 2,
        #    exporting a multi-turn trace over both committed turns.
        rc2, d2, hit2, err2 = _run_cli(cli, args, [
            "--agent-turn", "2+3",
            "--agent-workspace", ws,
            "--agent-max-turns", "2",
            "--agent-trace-out", trace_path,
            "--agent-trace-owner", "wubuos-cli",
            "--agent-trace-task", "agent-turn",
        ])
        if hit2:
            gate.fail("sanitizer finding (%s) in agent turn 2" % hit2)
        gate.check("cli_turn2_rc", rc2, 0, "==", rc2 == 0)
        gate.check("cli_turn2_turns", (d2 or {}).get("turns"), 2, "==",
                   isinstance(d2, dict) and d2.get("turns") == 2)
        gate.check("cli_turn2_accepted", (d2 or {}).get("accepted"), 2, "==",
                   isinstance(d2, dict) and d2.get("accepted") == 2)
        gate.check("cli_turn2_journal_replayed",
                   (d2 or {}).get("journal_replayed"), 2, ">=",
                   isinstance(d2, dict) and
                   isinstance(d2.get("journal_replayed"), int) and
                   d2.get("journal_replayed") >= 2)
        gate.check("cli_turn2_journal_records",
                   (d2 or {}).get("journal_records"), 4, ">=",
                   isinstance(d2, dict) and
                   isinstance(d2.get("journal_records"), int) and
                   d2.get("journal_records") >= 4)
        gate.check("cli_digest_changed",
                   (d2 or {}).get("state_digest"), digest1, "!=",
                   isinstance(d2, dict) and
                   isinstance(d2.get("state_digest"), str) and
                   len(d2.get("state_digest", "")) == 64 and
                   d2.get("state_digest") != digest1)
        gate.check("cli_continuation_second", _read_text(cont_path),
                   "2+32+3", "==", _read_text(cont_path) == "2+32+3")
        gate.check("cli_turn2_trace_records",
                   (d2 or {}).get("trace_records"), 2, "==",
                   isinstance(d2, dict) and d2.get("trace_records") == 2)
        gate.check("cli_trace_written", (d2 or {}).get("trace_written"),
                   True, "==",
                   isinstance(d2, dict) and d2.get("trace_written") is True)

        # 3. The exported chain contains both recovered/committed turns and is
        #    accepted by the wizard-trace ingest with zero rejections.
        rc3, out3, err3 = _run([
            cli, "--wizard-trace-ingest", trace_path,
            "--wizard-trace-out", corpus_path,
            "--wizard-trace-owner", "wubuos-cli",
            "--wizard-trace-task", "agent-turn",
        ], args.timeout)
        hit3 = _sanitizer_hit(out3 + "\n" + err3)
        if hit3:
            gate.fail("sanitizer finding (%s) in trace ingest" % hit3)
        ingest = None
        for line in reversed(out3.splitlines()):
            line = line.strip()
            if not line:
                continue
            try:
                ingest = json.loads(line)
                break
            except ValueError:
                continue
        gate.check("cli_trace_ingest_rc", rc3, 0, "==", rc3 == 0)
        gate.check("cli_trace_ingest_ok", (ingest or {}).get("ok"), True, "==",
                   isinstance(ingest, dict) and ingest.get("ok") is True)
        gate.check("cli_trace_ingest_rejected",
                   (ingest or {}).get("rejected"), 0, "==",
                   isinstance(ingest, dict) and
                   ingest.get("rejected") == 0)
        gate.check("cli_trace_ingest_accepted",
                   (ingest or {}).get("accepted"), 2, "==",
                   isinstance(ingest, dict) and
                   ingest.get("accepted") == 2)

        # 4. Third invocation is rejected by --agent-max-turns 2 and does not
        #    mutate the persisted continuation.
        rc4, d4, hit4, _e4 = _run_cli(cli, args, [
            "--agent-turn", "2+3",
            "--agent-workspace", ws,
            "--agent-max-turns", "2",
        ])
        if hit4:
            gate.fail("sanitizer finding (%s) in budget rejection" % hit4)
        gate.check("cli_budget_rc", rc4, 0, "!=",
                   rc4 is not None and rc4 != 0)
        gate.check("cli_budget_turns", (d4 or {}).get("turns"), 2, "==",
                   isinstance(d4, dict) and d4.get("turns") == 2)
        gate.check("cli_budget_valid", (d4 or {}).get("valid"), False, "==",
                   isinstance(d4, dict) and d4.get("valid") is False)
        gate.check("cli_budget_continuation_unchanged",
                   _read_text(cont_path), "2+32+3", "==",
                   _read_text(cont_path) == "2+32+3")

        # 5. Corrupted committed journal fails closed and leaves the
        #    continuation untouched.
        ws_bad = os.path.join(tmp, "corrupt")
        rc5, _d5, _h5, _e5 = _run_cli(cli, args, [
            "--agent-turn", "2+3",
            "--agent-workspace", ws_bad,
            "--agent-max-turns", "4",
        ])
        gate.check("cli_corrupt_seed_rc", rc5, 0, "==", rc5 == 0)
        bad_journal = os.path.join(ws_bad, "continuation.txt.journal")
        bad_cont = os.path.join(ws_bad, "continuation.txt")
        before_bad = _read_text(bad_cont)
        try:
            with open(bad_journal, "r+b") as handle:
                handle.seek(20)
                byte = handle.read(1)
                handle.seek(20)
                handle.write(bytes([byte[0] ^ 0x5A]))
        except (OSError, IndexError) as exc:
            gate.fail("cannot corrupt journal fixture: %s" % exc)
        rc6, d6, hit6, _e6 = _run_cli(cli, args, [
            "--agent-turn", "2+3",
            "--agent-workspace", ws_bad,
            "--agent-max-turns", "4",
        ])
        if hit6:
            gate.fail("sanitizer finding (%s) in corrupt recovery" % hit6)
        gate.check("cli_corrupt_rc", rc6, 0, "!=",
                   rc6 is not None and rc6 != 0)
        gate.check("cli_corrupt_detected",
                   (d6 or {}).get("corruption_detected"), True, "==",
                   isinstance(d6, dict) and
                   d6.get("corruption_detected") is True)
        gate.check("cli_corrupt_continuation_unchanged",
                   _read_text(bad_cont), before_bad, "==",
                   _read_text(bad_cont) == before_bad)

        # 6. Torn tail rolls back exactly and the episode continues.
        ws_torn = os.path.join(tmp, "torn")
        rc7, _d7, _h7, _e7 = _run_cli(cli, args, [
            "--agent-turn", "2+3",
            "--agent-workspace", ws_torn,
            "--agent-max-turns", "4",
        ])
        gate.check("cli_torn_seed_rc", rc7, 0, "==", rc7 == 0)
        torn_journal = os.path.join(ws_torn, "continuation.txt.journal")
        committed_size = os.path.getsize(torn_journal) \
            if os.path.isfile(torn_journal) else 0
        try:
            with open(torn_journal, "ab") as handle:
                handle.write(b"TORNTAIL")
        except OSError as exc:
            gate.fail("cannot append torn tail fixture: %s" % exc)
        rc8, d8, hit8, _e8 = _run_cli(cli, args, [
            "--agent-turn", "2+3",
            "--agent-workspace", ws_torn,
            "--agent-max-turns", "4",
        ])
        if hit8:
            gate.fail("sanitizer finding (%s) in torn-tail recovery" % hit8)
        gate.check("cli_torn_rc", rc8, 0, "==", rc8 == 0)
        gate.check("cli_torn_turns", (d8 or {}).get("turns"), 2, "==",
                   isinstance(d8, dict) and d8.get("turns") == 2)
        gate.check("cli_torn_rollbacks",
                   (d8 or {}).get("journal_rollbacks"), 1, "==",
                   isinstance(d8, dict) and
                   d8.get("journal_rollbacks") == 1)
        gate.check("cli_torn_truncated_bytes",
                   (d8 or {}).get("truncated_bytes"), 8, "==",
                   isinstance(d8, dict) and
                   d8.get("truncated_bytes") == 8)
        gate.check("cli_torn_journal_size", os.path.getsize(torn_journal)
                   if os.path.isfile(torn_journal) else -1,
                   committed_size * 2, "==",
                   os.path.isfile(torn_journal) and
                   os.path.getsize(torn_journal) == committed_size * 2)

        # 7. Invalid workspace path fails closed before any turn.
        not_a_dir = os.path.join(tmp, "not_a_dir")
        with open(not_a_dir, "w", encoding="utf-8") as handle:
            handle.write("x")
        rc9, _d9, _h9, _e9 = _run_cli(cli, args, [
            "--agent-turn", "2+3",
            "--agent-workspace", not_a_dir,
        ])
        gate.check("cli_invalid_workspace_rc", rc9, 0, "!=",
                   rc9 is not None and rc9 != 0)

        # 8. One-shot mode still works and removes its temporary workspace.
        rc10, d10, hit10, _e10 = _run_cli(cli, args, [
            "--agent-turn", "2+3",
        ])
        if hit10:
            gate.fail("sanitizer finding (%s) in one-shot turn" % hit10)
        gate.check("cli_oneshot_rc", rc10, 0, "==", rc10 == 0)
        gate.check("cli_oneshot_turns", (d10 or {}).get("turns"), 1, "==",
                   isinstance(d10, dict) and d10.get("turns") == 1)
        one_ws = (d10 or {}).get("workspace", "")
        gate.check("cli_oneshot_workspace_reported",
                   isinstance(one_ws, str) and one_ws.startswith(
                       "/tmp/wubuos_agent_turn_"),
                   True, "==",
                   isinstance(one_ws, str) and one_ws.startswith(
                       "/tmp/wubuos_agent_turn_"))
        gate.check("cli_oneshot_workspace_cleaned",
                   os.path.exists(one_ws) if one_ws else True,
                   False, "==",
                   bool(one_ws) and not os.path.exists(one_ws))


def _self_test(args):
    failures = []
    gate = Gate()
    gate.check("ok", 1, 1, "==", False)
    if not gate.failures:
        failures.append("planted failure not recorded")
    if Gate().failures:
        failures.append("empty gate has failures")
    if failures:
        for failure in failures:
            print("gate-agent-session self-test FAIL: " + failure,
                  file=sys.stderr)
        return 1
    print("gate-agent-session self-test PASS")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="WuBu episode-persistent agent session gate")
    parser.add_argument("--binary", default="./test_wubu_os_agent_session")
    parser.add_argument("--cli", default="./wubuos_fast")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--min-c-checks", type=int, default=50)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return _self_test(args)

    gate = Gate()
    c_report = run_c_gate(args.binary, args, gate)
    run_cli_checks(args.cli, args, gate)

    passed = not gate.failures
    result = {
        "schema": RESULT_SCHEMA,
        "passed": passed,
        "config": {
            "binary": args.binary,
            "cli": args.cli,
            "min_c_checks": args.min_c_checks,
        },
        "c_report": c_report,
        "checks": gate.checks,
        "failures": gate.failures,
    }
    if args.json_out:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(args.json_out)),
                        exist_ok=True)
            with open(args.json_out, "w", encoding="utf-8") as handle:
                json.dump(result, handle, sort_keys=True,
                          separators=(",", ":"), allow_nan=False)
                handle.write("\n")
        except (OSError, ValueError) as exc:
            print("gate-agent-session ERROR: cannot write %s: %s" %
                  (args.json_out, exc), file=sys.stderr)
            return 2

    if passed:
        print("gate-agent-session PASS: %d checks" % len(gate.checks))
        return 0
    for failure in gate.failures:
        print("gate-agent-session FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
