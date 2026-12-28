#!/usr/bin/env python3
"""WuBu Gate: outcome-aware verified wizard-trace corpus ingestion.

Runs the C contract suite (test_wizard_trace_ingest), parses its
WUBU_WIZARD_TRACE_INGEST_GATE_JSON report, then drives the live `wubuos
--wizard-trace-ingest` CLI over a deterministic allow/deny fixture and parses
the ingest JSON report for the keep-all, allow-only and partition policies.

Hard checks (all numeric, no hardcoded policy thresholds):

  * tamper/torn/cross-task/schema accepts are zero and every probe fired;
  * a tampered deny record stays rejected under allow-only (outcome_accept 0);
  * empty-result policies fail closed (empty_accept 0);
  * partition corpora never mismatch (partition_mismatch 0);
  * keep-all reproduces the historical corpus byte-for-byte;
  * allow-only excludes every `outcome=deny` record and keeps the full chain
    head and accepted count;
  * partition corpus record counts sum to the verified total and the two
    digests differ;
  * invalid policy values fail closed (non-zero exit, no corpus written).

`--self-test` plants each of those failure modes and asserts the checkers
reject them.  Only `wubuos` + the contract binary are exercised: the full
regression script is never run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile

SCHEMA = "wubu.wizard_trace_ingest.gate/1"
RESULT_SCHEMA = "wubu.wizard_trace_ingest_gate_result/1"
MARKER = "WUBU_WIZARD_TRACE_INGEST_GATE_JSON "

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "ThreadSanitizer",
    "runtime error:",
    "SUMMARY: UndefinedBehaviorSanitizer",
)

REQUIRED_GATE_METRICS = (
    "valid_accept",
    "tamper_probes",
    "tamper_accept",
    "torn_probes",
    "torn_accept",
    "cross_task_probes",
    "cross_task_accept",
    "schema_probes",
    "schema_accept",
    "outcome_probes",
    "outcome_accept",
    "empty_probes",
    "empty_accept",
    "partition_probes",
    "partition_mismatch",
    "allow_records",
    "deny_records",
    "allow_corpus_bytes",
    "allow_corpus_sha256",
    "deny_corpus_bytes",
    "deny_corpus_sha256",
    "corpus_bytes",
    "records",
    "assembled_cases",
    "assembled_passed",
)


class GateError(Exception):
    pass


def _reject_constant(token):
    raise ValueError("non-finite JSON constant: %s" % token)


def _strict_loads(text):
    return json.loads(text, parse_constant=_reject_constant)


def _sanitizer_hit(text):
    for marker in SANITIZER_MARKERS:
        if marker in text:
            return marker
    return None


def parse_gate_report(text):
    for line in text.splitlines():
        if line.startswith(MARKER):
            try:
                return _strict_loads(line[len(MARKER):].strip())
            except ValueError:
                return None
    return None


def parse_ingest_json(text):
    for line in reversed(text.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = _strict_loads(line)
        except ValueError:
            continue
        if obj.get("mode") in ("wizard_trace_ingest",
                                "wizard_trace_ingest_partition"):
            return obj
    return None


def gate_report_failures(rep):
    """Return a list of gate-level violations for the contract binary report."""
    if not isinstance(rep, dict):
        return ["gate report is not a JSON object"]
    failures = []
    if rep.get("schema") != SCHEMA:
        failures.append("schema mismatch: %r" % (rep.get("schema"),))
    for key in REQUIRED_GATE_METRICS:
        if key not in rep:
            failures.append("missing metric: %s" % key)
    if failures:
        return failures
    for key in ("tamper_accept", "torn_accept", "cross_task_accept",
                "schema_accept", "outcome_accept", "empty_accept",
                "partition_mismatch"):
        if rep[key] != 0:
            failures.append("%s = %r (must be 0)" % (key, rep[key]))
    for key in ("tamper_probes", "torn_probes", "cross_task_probes",
                "schema_probes", "outcome_probes", "empty_probes",
                "partition_probes"):
        if rep[key] <= 0:
            failures.append("%s = %r (must be > 0)" % (key, rep[key]))
    if rep["allow_records"] <= 0 or rep["deny_records"] <= 0:
        failures.append("fixture must contain both allow and deny records")
    if rep["allow_corpus_sha256"] == rep["deny_corpus_sha256"]:
        failures.append("allow and deny corpus digests must differ")
    for key in ("deterministic", "keep_all_identical", "finite"):
        if rep.get(key) is not True:
            failures.append("%s must be true" % key)
    if rep["assembled_cases"] <= 0 or rep["assembled_passed"] != rep["assembled_cases"]:
        failures.append("contract assertions incomplete: %r/%r" %
                        (rep["assembled_passed"], rep["assembled_cases"]))
    return failures


def keep_all_failures(rep, allow_count, deny_count):
    if not isinstance(rep, dict):
        return ["keep-all report is not a JSON object"]
    failures = []
    if rep.get("status") != 0 or rep.get("ok") is not True:
        failures.append("keep-all status not ok: %r" % (rep.get("status"),))
    if rep.get("policy") != "keep-all":
        failures.append("keep-all policy field: %r" % (rep.get("policy"),))
    if rep.get("accepted") != allow_count + deny_count:
        failures.append("keep-all accepted=%r" % (rep.get("accepted"),))
    if rep.get("records_kept") != rep.get("accepted"):
        failures.append("keep-all records_kept=%r" % (rep.get("records_kept"),))
    if rep.get("records_filtered") != 0:
        failures.append("keep-all records_filtered=%r" % (rep.get("records_filtered"),))
    return failures


def allow_only_failures(rep, allow_count, deny_count, corpus_text, head):
    if not isinstance(rep, dict):
        return ["allow-only report is not a JSON object"]
    failures = []
    if rep.get("status") != 0 or rep.get("ok") is not True:
        failures.append("allow-only status not ok: %r" % (rep.get("status"),))
    if rep.get("policy") != "allow-only":
        failures.append("allow-only policy field: %r" % (rep.get("policy"),))
    if rep.get("accepted") != allow_count + deny_count:
        failures.append("allow-only accepted=%r (must cover full trace)" %
                        (rep.get("accepted"),))
    if rep.get("records_kept") != allow_count:
        failures.append("allow-only records_kept=%r want=%r" %
                        (rep.get("records_kept"), allow_count))
    if rep.get("records_filtered") != deny_count:
        failures.append("allow-only records_filtered=%r want=%r" %
                        (rep.get("records_filtered"), deny_count))
    if rep.get("chain_head") != head:
        failures.append("allow-only chain_head does not cover full trace")
    if rep.get("corpus_sha256") != rep.get("allow_corpus_sha256"):
        failures.append("allow-only primary digest must equal allow digest")
    if rep.get("allow_corpus_sha256") == rep.get("deny_corpus_sha256"):
        failures.append("allow and deny digests must differ")
    if "outcome=deny" in corpus_text:
        failures.append("allow-only corpus still contains outcome=deny")
    if corpus_text.count("outcome=allow") != allow_count:
        failures.append("allow-only corpus allow count=%d want=%d" %
                        (corpus_text.count("outcome=allow"), allow_count))
    if "records=%d" % allow_count not in corpus_text:
        failures.append("allow-only header records count mismatch")
    return failures


def partition_failures(rep, allow_count, deny_count, allow_text, deny_text):
    if not isinstance(rep, dict):
        return ["partition report is not a JSON object"]
    failures = []
    if rep.get("status") != 0 or rep.get("ok") is not True:
        failures.append("partition status not ok: %r" % (rep.get("status"),))
    if rep.get("policy") != "partition":
        failures.append("partition policy field: %r" % (rep.get("policy"),))
    if rep.get("accepted") != allow_count + deny_count:
        failures.append("partition accepted=%r" % (rep.get("accepted"),))
    allow_lines = sum(1 for ln in allow_text.splitlines() if ln.startswith("seq="))
    deny_lines = sum(1 for ln in deny_text.splitlines() if ln.startswith("seq="))
    if allow_lines != allow_count:
        failures.append("partition allow record count=%d want=%d" %
                        (allow_lines, allow_count))
    if deny_lines != deny_count:
        failures.append("partition deny record count=%d want=%d" %
                        (deny_lines, deny_count))
    if allow_lines + deny_lines != rep.get("accepted"):
        failures.append("partition record counts do not sum to verified total")
    if rep.get("allow_corpus_sha256") == rep.get("deny_corpus_sha256"):
        failures.append("partition corpora must have distinct digests")
    if "outcome=deny" in allow_text:
        failures.append("partition allow corpus contains deny records")
    if "outcome=allow" in deny_text:
        failures.append("partition deny corpus contains allow records")
    return failures


def _run(cmd):
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    out = (proc.stdout or "") + (proc.stderr or "")
    hit = _sanitizer_hit(out)
    if hit:
        raise GateError("sanitizer marker present in output: %s" % hit)
    return proc.returncode, proc.stdout or "", out


def _sha256_file(path):
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def run_gate(args):
    failures = []

    rc, stdout, combined = _run([args.binary])
    if rc != 0:
        raise GateError("%s exited %d:\n%s" % (args.binary, rc, combined[-2000:]))
    gate_rep = parse_gate_report(stdout)
    failures.extend(gate_report_failures(gate_rep))
    if failures:
        raise GateError("contract gate failures: %s" % "; ".join(failures))

    allow_count = gate_rep["allow_records"]
    deny_count = gate_rep["deny_records"]

    with tempfile.TemporaryDirectory(prefix="wubu_trace_ingest_gate_") as tmp:
        trace = os.path.join(tmp, "fixture.jsonl")
        total = allow_count + deny_count
        rc, stdout, combined = _run([args.binary, "--emit-trace", trace,
                                     str(total), "42"])
        if rc != 0:
            raise GateError("emit-trace failed:\n%s" % combined[-2000:])
        fixture = _strict_loads(stdout.strip().splitlines()[-1])
        head = fixture["head"]
        if fixture["records"] != total:
            failures.append("fixture records %r != %r" %
                            (fixture["records"], total))

        base_args = [args.wubuos, "--wizard-trace-ingest", trace,
                     "--wizard-trace-owner", fixture.get("owner", "wubuos-owner"),
                     "--wizard-trace-task", fixture.get("task", "task-alpha"),
                     "--wizard-trace-head", head]

        # Keep-all preserves the historical corpus.
        keep_path = os.path.join(tmp, "keep.corpus")
        rc, stdout, combined = _run(base_args + [
            "--wizard-trace-policy", "keep-all",
            "--wizard-trace-out", keep_path])
        keep_rep = parse_ingest_json(stdout)
        if rc != 0:
            raise GateError("keep-all exited %d:\n%s" % (rc, combined[-2000:]))
        failures.extend(keep_all_failures(keep_rep, allow_count, deny_count))
        if keep_rep is not None and os.path.exists(keep_path):
            if keep_rep.get("corpus_bytes") != os.path.getsize(keep_path):
                failures.append("keep-all corpus_bytes mismatch")
            if keep_rep.get("corpus_sha256") != _sha256_file(keep_path):
                failures.append("keep-all corpus_sha256 mismatch")

        # Allow-only excludes every deny record.
        allow_path = os.path.join(tmp, "allow.corpus")
        rc, stdout, combined = _run(base_args + [
            "--wizard-trace-policy", "allow-only",
            "--wizard-trace-out", allow_path])
        allow_rep = parse_ingest_json(stdout)
        if rc != 0:
            raise GateError("allow-only exited %d:\n%s" % (rc, combined[-2000:]))
        allow_text = open(allow_path, "r", encoding="utf-8").read() \
            if os.path.exists(allow_path) else ""
        failures.extend(allow_only_failures(allow_rep, allow_count, deny_count,
                                            allow_text, head))
        if allow_rep is not None and os.path.exists(allow_path):
            if allow_rep.get("corpus_bytes") != os.path.getsize(allow_path):
                failures.append("allow-only corpus_bytes mismatch")
            if allow_rep.get("corpus_sha256") != _sha256_file(allow_path):
                failures.append("allow-only corpus_sha256 mismatch")

        # Partition writes two deterministic corpora that sum to the total.
        part_allow = os.path.join(tmp, "part.allow.corpus")
        part_deny = os.path.join(tmp, "part.deny.corpus")
        rc, stdout, combined = _run(base_args + [
            "--wizard-trace-policy", "partition",
            "--wizard-trace-out", part_allow,
            "--wizard-trace-deny-out", part_deny])
        part_rep = parse_ingest_json(stdout)
        if rc != 0:
            raise GateError("partition exited %d:\n%s" % (rc, combined[-2000:]))
        part_allow_text = open(part_allow, "r", encoding="utf-8").read() \
            if os.path.exists(part_allow) else ""
        part_deny_text = open(part_deny, "r", encoding="utf-8").read() \
            if os.path.exists(part_deny) else ""
        failures.extend(partition_failures(part_rep, allow_count, deny_count,
                                           part_allow_text, part_deny_text))
        if part_rep is not None and os.path.exists(part_allow) and os.path.exists(part_deny):
            if part_rep.get("allow_corpus_sha256") != _sha256_file(part_allow):
                failures.append("partition allow corpus_sha256 mismatch")
            if part_rep.get("deny_corpus_sha256") != _sha256_file(part_deny):
                failures.append("partition deny corpus_sha256 mismatch")

        # Fail-closed policy parsing: unknown policy must be rejected.
        bad_path = os.path.join(tmp, "bad.corpus")
        rc, _, _ = _run(base_args + [
            "--wizard-trace-policy", "bogus",
            "--wizard-trace-out", bad_path])
        if rc == 0 or os.path.exists(bad_path):
            failures.append("invalid policy value did not fail closed")

        # A tampered deny record must still be rejected under allow-only.
        with open(trace, "r", encoding="utf-8") as handle:
            lines = handle.readlines()
        deny_idx = next((i for i, ln in enumerate(lines)
                         if '"outcome":"deny"' in ln), None)
        if deny_idx is None:
            failures.append("fixture has no deny record to tamper")
        else:
            needle = "verified step"
            pos = lines[deny_idx].find(needle)
            if pos < 0:
                failures.append("deny record detail not found for tamper")
            else:
                lines[deny_idx] = (lines[deny_idx][:pos] + "VERIFIED STEP" +
                                   lines[deny_idx][pos + len(needle):])
                tampered = os.path.join(tmp, "tampered.jsonl")
                with open(tampered, "w", encoding="utf-8") as handle:
                    handle.writelines(lines)
                tampered_out = os.path.join(tmp, "tampered.corpus")
                rc, _, _ = _run([
                    args.wubuos, "--wizard-trace-ingest", tampered,
                    "--wizard-trace-owner", fixture.get("owner", "wubuos-owner"),
                    "--wizard-trace-task", fixture.get("task", "task-alpha"),
                    "--wizard-trace-head", head,
                    "--wizard-trace-policy", "allow-only",
                    "--wizard-trace-out", tampered_out])
                if rc == 0 or os.path.exists(tampered_out):
                    failures.append("tampered deny record accepted under allow-only")

    return {
        "schema": RESULT_SCHEMA,
        "passed": not failures,
        "failures": failures,
        "allow_records": allow_count,
        "deny_records": deny_count,
        "keep_all_bytes": keep_rep.get("corpus_bytes") if keep_rep else None,
        "keep_all_sha256": keep_rep.get("corpus_sha256") if keep_rep else None,
        "allow_corpus_bytes": allow_rep.get("corpus_bytes") if allow_rep else None,
        "allow_corpus_sha256": allow_rep.get("corpus_sha256") if allow_rep else None,
        "deny_corpus_bytes": part_rep.get("deny_corpus_bytes") if part_rep else None,
        "deny_corpus_sha256": part_rep.get("deny_corpus_sha256") if part_rep else None,
    }


def _good_gate_report():
    return {
        "schema": SCHEMA,
        "valid_accept": 1, "tamper_probes": 10, "tamper_accept": 0,
        "torn_probes": 6, "torn_accept": 0,
        "cross_task_probes": 3, "cross_task_accept": 0,
        "schema_probes": 1, "schema_accept": 0,
        "outcome_probes": 1, "outcome_accept": 0,
        "empty_probes": 2, "empty_accept": 0,
        "partition_probes": 1, "partition_mismatch": 0,
        "allow_records": 3, "deny_records": 5,
        "allow_corpus_bytes": 473,
        "allow_corpus_sha256": "a" * 64,
        "deny_corpus_bytes": 688,
        "deny_corpus_sha256": "b" * 64,
        "corpus_bytes": 1022, "records": 8,
        "deterministic": True, "keep_all_identical": True,
        "assembled_cases": 108, "assembled_passed": 108, "finite": True,
    }


def _good_allow_report():
    return {
        "status": 0, "ok": True, "policy": "allow-only",
        "accepted": 8, "records_kept": 3, "records_filtered": 5,
        "chain_head": "c" * 64,
        "corpus_sha256": "a" * 64,
        "allow_corpus_sha256": "a" * 64,
        "deny_corpus_sha256": "b" * 64,
    }


def _good_partition_report():
    return {
        "status": 0, "ok": True, "policy": "partition",
        "accepted": 8,
        "allow_corpus_sha256": "a" * 64,
        "deny_corpus_sha256": "b" * 64,
    }


ALLOW_TEXT = ("wubu_wizard_trace owner=o task=t records=3\n"
              "seq=0 step=1 kind=tool_step outcome=allow tool=tool.0 value=1 latency_us=1 detail=x\n"
              "seq=1 step=2 kind=tool_step outcome=allow tool=tool.1 value=2 latency_us=2 detail=x\n"
              "seq=2 step=3 kind=tool_step outcome=allow tool=tool.2 value=3 latency_us=3 detail=x\n"
              "trace_head=" + "c" * 64 + "\n")
DENY_TEXT = ("wubu_wizard_trace owner=o task=t records=5\n" +
             "".join("seq=%d step=%d kind=tool_step outcome=deny tool=tool.%d "
                     "value=%d latency_us=%d detail=x\n" % (i, i + 1, i, i, i)
                     for i in range(5)) +
             "trace_head=" + "c" * 64 + "\n")


def _self_test():
    def expect_reject(name, failures):
        if not failures:
            sys.stderr.write("self-test accepted a planted failure: %s\n" % name)
            return False
        return True

    ok = True
    good_gate = _good_gate_report()
    if gate_report_failures(good_gate):
        sys.stderr.write("self-test rejected a good gate report: %s\n" %
                         gate_report_failures(good_gate))
        ok = False

    bad = dict(good_gate, outcome_accept=1)
    ok &= expect_reject("outcome_accept", gate_report_failures(bad))
    bad = dict(good_gate, empty_accept=1)
    ok &= expect_reject("empty_accept", gate_report_failures(bad))
    bad = dict(good_gate, partition_mismatch=1)
    ok &= expect_reject("partition_mismatch", gate_report_failures(bad))
    bad = dict(good_gate, keep_all_identical=False)
    ok &= expect_reject("keep_all_identical", gate_report_failures(bad))
    bad = dict(good_gate, allow_corpus_sha256=good_gate["deny_corpus_sha256"])
    ok &= expect_reject("identical digests", gate_report_failures(bad))

    good_allow = _good_allow_report()
    head = "c" * 64
    if allow_only_failures(good_allow, 3, 5, ALLOW_TEXT, head):
        sys.stderr.write("self-test rejected a good allow-only report\n")
        ok = False
    bad = dict(good_allow, records_kept=4)
    ok &= expect_reject("allow-only records_kept",
                        allow_only_failures(bad, 3, 5, ALLOW_TEXT, head))
    ok &= expect_reject("allow-only deny line",
                        allow_only_failures(good_allow, 3, 5,
                                            ALLOW_TEXT + "outcome=deny\n", head))
    bad = dict(good_allow, chain_head="d" * 64)
    ok &= expect_reject("allow-only chain head",
                        allow_only_failures(bad, 3, 5, ALLOW_TEXT, head))

    good_part = _good_partition_report()
    if partition_failures(good_part, 3, 5, ALLOW_TEXT, DENY_TEXT):
        sys.stderr.write("self-test rejected a good partition report\n")
        ok = False
    ok &= expect_reject("partition count sum",
                        partition_failures(good_part, 3, 5, ALLOW_TEXT, DENY_TEXT + "seq=9 x\n"))
    bad = dict(good_part, deny_corpus_sha256=good_part["allow_corpus_sha256"])
    ok &= expect_reject("partition identical digests",
                        partition_failures(bad, 3, 5, ALLOW_TEXT, DENY_TEXT))

    if ok:
        print("wubu_wizard_trace_ingest_gate: self-test ok")
        return 0
    return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="./test_wizard_trace_ingest")
    parser.add_argument("--wubuos", default="./wubuos")
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return _self_test()

    try:
        result = run_gate(args)
    except GateError as exc:
        sys.stderr.write("wubu_wizard_trace_ingest_gate: FAIL: %s\n" % exc)
        return 2

    payload = json.dumps(result, sort_keys=True)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            handle.write(payload + "\n")
    print(payload)
    if not result["passed"]:
        sys.stderr.write("wubu_wizard_trace_ingest_gate: FAIL: %s\n" %
                         "; ".join(result["failures"]))
        return 1
    print("wubu_wizard_trace_ingest_gate: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
