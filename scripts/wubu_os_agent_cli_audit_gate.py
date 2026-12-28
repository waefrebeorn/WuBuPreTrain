#!/usr/bin/env python3
"""Gate: recorder-authored audit chain and external head pin for `wubuos --agent-turn`.

Drives the real `wubuos` binary and fails closed on any violation:

  * with no audit flags the historical JSON fields are unchanged and the audit
    report stays disabled with no audit files written
  * a persistent audited turn produces a verified hash chain, a 64-char
    lowercase head and `audit_appended == 1`
  * a second turn extends the chain and an external count/head pin is checked
    and accepted before the new turn is appended
  * a wrong head pin, wrong record count pin, half-supplied pin and tampered
    log/anchor all fail closed without executing the turn or mutating the log
  * an audit log, anchor or key inside the agent workspace is rejected
  * missing/invalid key files, zero/unknown event kinds, out-of-range record
    bounds and missing log/anchor paths are rejected during config construction
  * the authority key never appears in the emitted JSON

Every timeout and threshold is a CLI flag; no input is hardcoded in the
measurement body except fixture expressions.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile

SCHEMA = "wubu.os_agent_cli_audit_gate/1"
RESULT_SCHEMA = "wubu.os_agent_cli_audit_gate_result/1"

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "ThreadSanitizer",
    "runtime error:",
    "SUMMARY: UndefinedBehaviorSanitizer",
)

AUDIT_HEAD_HEX_BYTES = 32
AUDIT_HEAD_HEX_LEN = AUDIT_HEAD_HEX_BYTES * 2
ZERO_HEAD = "0" * AUDIT_HEAD_HEX_LEN
KEY_HEX = "0123456789abcdef" * 4
KEY_HEX_UPPER = KEY_HEX.upper()
AUDIT_HEADER_BYTES = 440
AUDIT_RECORD_BYTES = 480
AUDIT_ANCHOR_BYTES = 80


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


def _sanitizer_hit(text):
    for marker in SANITIZER_MARKERS:
        if marker in text:
            return marker
    return None


def _parse_turn(text):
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


def _run(cmd, timeout):
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout)
    except OSError as exc:
        return None, "", str(exc)
    except subprocess.SubprocessError as exc:
        return None, "", str(exc)
    return proc.returncode, proc.stdout, proc.stderr


def _read_file(path):
    try:
        with open(path, "rb") as handle:
            return handle.read()
    except OSError:
        return None


def _validate_head(value, require_nonzero=True):
    if not isinstance(value, str) or len(value) != AUDIT_HEAD_HEX_LEN:
        return ["audit_head must be %d hex chars" % AUDIT_HEAD_HEX_LEN]
    try:
        int(value, 16)
    except ValueError:
        return ["audit_head is not hex: %r" % (value,)]
    failures = []
    if value != value.lower():
        failures.append("audit_head must be lowercase hex")
    if require_nonzero and value == ZERO_HEAD:
        failures.append("audit_head must be non-zero")
    return failures


def validate_audited_turn(doc, enabled, verified, records, appended,
                          pin_checked, pin_ok, require_nonzero_head=True):
    """Return failure strings for one agent-turn JSON document."""
    if not isinstance(doc, dict):
        return ["agent-turn JSON missing"]
    failures = []
    for key in ("audit_enabled", "audit_verified", "audit_pin_checked",
                "audit_pin_ok"):
        value = doc.get(key)
        if not isinstance(value, bool):
            failures.append("%s must be boolean, got %r" % (key, value))
    if doc.get("audit_enabled") is not enabled:
        failures.append("audit_enabled=%r expected %r" %
                        (doc.get("audit_enabled"), enabled))
    if doc.get("audit_verified") is not verified:
        failures.append("audit_verified=%r expected %r" %
                        (doc.get("audit_verified"), verified))
    if doc.get("audit_pin_checked") is not pin_checked:
        failures.append("audit_pin_checked=%r expected %r" %
                        (doc.get("audit_pin_checked"), pin_checked))
    if doc.get("audit_pin_ok") is not pin_ok:
        failures.append("audit_pin_ok=%r expected %r" %
                        (doc.get("audit_pin_ok"), pin_ok))
    if doc.get("audit_records") != records:
        failures.append("audit_records=%r expected %r" %
                        (doc.get("audit_records"), records))
    if doc.get("audit_appended") != appended:
        failures.append("audit_appended=%r expected %r" %
                        (doc.get("audit_appended"), appended))
    head = doc.get("audit_head")
    if enabled:
        failures.extend(_validate_head(head, require_nonzero_head))
    elif head != "":
        failures.append("audit_head must be empty when audit is disabled")
    return failures


def validate_rejected_pin_turn(doc, expected_records, expected_turns):
    """Validate a pin mismatch turn: no append, chain unverified, pin failed."""
    if not isinstance(doc, dict):
        return ["rejected turn JSON missing"]
    failures = []
    if doc.get("audit_enabled") is not True:
        failures.append("audit_enabled must stay true on a pin mismatch")
    if doc.get("audit_verified") is not False:
        failures.append("audit_verified must be false on a pin mismatch")
    if doc.get("audit_pin_checked") is not True:
        failures.append("audit_pin_checked must be true on a pin mismatch")
    if doc.get("audit_pin_ok") is not False:
        failures.append("audit_pin_ok must be false on a pin mismatch")
    if doc.get("audit_appended") != 0:
        failures.append("audit_appended must be 0 on a pin mismatch")
    if doc.get("audit_records") != expected_records:
        failures.append("audit_records=%r expected %r" %
                        (doc.get("audit_records"), expected_records))
    if doc.get("turns") != expected_turns:
        failures.append("turns=%r expected %r (no new turn)" %
                        (doc.get("turns"), expected_turns))
    return failures


class AuditRunner:
    def __init__(self, cli, args, gate):
        self.cli = cli
        self.args = args
        self.gate = gate

    def run_turn(self, argv, label):
        rc, out, err = _run([self.cli, "--agent-turn"] + argv, self.args.timeout)
        hit = _sanitizer_hit(out + "\n" + err)
        if hit:
            self.gate.fail("sanitizer finding (%s) in %s" % (hit, label))
        return rc, _parse_turn(out), out, err


def _write_key(path, content):
    with open(path, "wb") as handle:
        handle.write(content)


def _audit_args(ws, log, anchor, key, *, extra=None):
    argv = [
        "--agent-workspace", ws,
        "--agent-audit-log", log,
        "--agent-audit-anchor", anchor,
        "--agent-audit-key", key,
        "--agent-audit-recorder", "wubuos-recorder",
        "--agent-audit-agent", "wubuos-agent",
        "--agent-audit-principal", "wubuos-principal",
        "--agent-audit-kind", "7",
        "--agent-audit-target", "9",
    ]
    if extra:
        argv.extend(extra)
    return argv


def run_cli_checks(cli, args, gate):
    if not os.path.isfile(cli) or not os.access(cli, os.X_OK):
        gate.fail("wubuos CLI missing or not executable: %s" % cli)
        return
    runner = AuditRunner(cli, args, gate)

    with tempfile.TemporaryDirectory(prefix="wubuos_agent_cli_audit_") as tmp:
        ws_disabled = os.path.join(tmp, "disabled_ws")
        rc, doc, raw, err = runner.run_turn(
            ["2+3", "--agent-workspace", ws_disabled], "audit-disabled turn")
        gate.check("disabled_rc", rc, 0, "==", rc == 0)
        gate.check("disabled_existing_fields", doc.get("valid") if doc else None,
                   True, "==",
                   isinstance(doc, dict) and doc.get("valid") is True and
                   doc.get("value") == 5 and doc.get("turns") == 1)
        for failure in validate_audited_turn(
                doc, False, False, 0, 0, False, False):
            gate.fail("disabled: " + failure)
        gate.check("disabled_no_audit_files",
                   any(name.startswith("audit") for name in
                       (os.listdir(ws_disabled) if os.path.isdir(ws_disabled)
                        else [])),
                   False, "==",
                   not any(name.startswith("audit") for name in
                           (os.listdir(ws_disabled) if os.path.isdir(ws_disabled)
                            else [])))

        ws = os.path.join(tmp, "audit_ws")
        log = os.path.join(tmp, "recorder", "audit.log")
        anchor = os.path.join(tmp, "recorder", "audit.anchor")
        key_hex = os.path.join(tmp, "recorder", "key.hex")
        os.makedirs(os.path.dirname(log), exist_ok=True)
        _write_key(key_hex, KEY_HEX_UPPER.encode("ascii"))

        # Turn 1: audit enabled, no pin yet.
        rc, doc, raw1, err = runner.run_turn(
            ["2+3"] + _audit_args(ws, log, anchor, key_hex), "audited turn 1")
        gate.check("turn1_rc", rc, 0, "==", rc == 0)
        gate.check("turn1_existing_fields",
                   doc.get("valid") if doc else None, True, "==",
                   isinstance(doc, dict) and doc.get("valid") is True and
                   doc.get("value") == 5 and doc.get("turns") == 1)
        for failure in validate_audited_turn(
                doc, True, True, 1, 1, False, False):
            gate.fail("turn1: " + failure)
        gate.check("turn1_key_absent_upper",
                   KEY_HEX_UPPER in raw1, False, "==",
                   KEY_HEX_UPPER not in raw1 and KEY_HEX not in raw1.lower())
        gate.check("turn1_log_size",
                   os.path.getsize(log) if os.path.isfile(log) else -1,
                   AUDIT_HEADER_BYTES + AUDIT_RECORD_BYTES, "==",
                   os.path.isfile(log) and
                   os.path.getsize(log) ==
                   AUDIT_HEADER_BYTES + AUDIT_RECORD_BYTES)
        gate.check("turn1_anchor_size",
                   os.path.getsize(anchor) if os.path.isfile(anchor) else -1,
                   AUDIT_ANCHOR_BYTES, "==",
                   os.path.isfile(anchor) and
                   os.path.getsize(anchor) == AUDIT_ANCHOR_BYTES)
        head1 = (doc or {}).get("audit_head", "")
        gate.check("turn1_head_len", len(head1), AUDIT_HEAD_HEX_LEN, "==",
                   len(head1) == AUDIT_HEAD_HEX_LEN)

        # Turn 2: external pin for the recovered turn-1 head must pass.
        rc, doc, raw2, err = runner.run_turn(
            ["2+3"] + _audit_args(
                ws, log, anchor, key_hex,
                extra=["--agent-audit-sync",
                       "--agent-audit-pin", head1,
                       "--agent-audit-pin-records", "1"]),
            "approved pin turn 2")
        gate.check("pin_ok_rc", rc, 0, "==", rc == 0)
        for failure in validate_audited_turn(
                doc, True, True, 2, 1, True, True):
            gate.fail("pin_ok: " + failure)
        head2 = (doc or {}).get("audit_head", "")
        gate.check("pin_ok_chain_extends", head2 != head1, True, "==",
                   isinstance(head2, str) and len(head2) == AUDIT_HEAD_HEX_LEN
                   and head2 != head1 and head2 != ZERO_HEAD)
        gate.check("pin_ok_turns", (doc or {}).get("turns"), 2, "==",
                   isinstance(doc, dict) and doc.get("turns") == 2)
        gate.check("pin_ok_key_absent",
                   KEY_HEX in raw2.lower(), False, "==",
                   KEY_HEX not in raw2.lower())

        journal_path = os.path.join(ws, "continuation.txt.journal")
        cont_path = os.path.join(ws, "continuation.txt")
        log_before = _read_file(log)
        anchor_before = _read_file(anchor)
        journal_before = _read_file(journal_path)
        cont_before = _read_file(cont_path)

        # Wrong head pin: must fail closed and leave everything unchanged.
        rc, doc, raw, err = runner.run_turn(
            ["2+3"] + _audit_args(
                ws, log, anchor, key_hex,
                extra=["--agent-audit-pin", "f" * AUDIT_HEAD_HEX_LEN,
                       "--agent-audit-pin-records", "2"]),
            "wrong head pin")
        gate.check("wrong_head_rc", rc, 0, "!=", rc is not None and rc != 0)
        for failure in validate_rejected_pin_turn(doc, 2, 2):
            gate.fail("wrong head pin: " + failure)
        gate.check("wrong_head_unchanged",
                   (_read_file(log) == log_before and
                    _read_file(anchor) == anchor_before and
                    _read_file(journal_path) == journal_before and
                    _read_file(cont_path) == cont_before),
                   True, "==",
                   _read_file(log) == log_before and
                   _read_file(anchor) == anchor_before and
                   _read_file(journal_path) == journal_before and
                   _read_file(cont_path) == cont_before)

        # Wrong record count pin.
        rc, doc, raw, err = runner.run_turn(
            ["2+3"] + _audit_args(
                ws, log, anchor, key_hex,
                extra=["--agent-audit-pin", head2,
                       "--agent-audit-pin-records", "1"]),
            "wrong count pin")
        gate.check("wrong_count_rc", rc, 0, "!=", rc is not None and rc != 0)
        for failure in validate_rejected_pin_turn(doc, 2, 2):
            gate.fail("wrong count pin: " + failure)
        gate.check("wrong_count_unchanged",
                   _read_file(log) == log_before and
                   _read_file(anchor) == anchor_before,
                   True, "==",
                   _read_file(log) == log_before and
                   _read_file(anchor) == anchor_before)

        # Half-supplied pin: both directions must be rejected before a turn.
        rc, doc, raw, err = runner.run_turn(
            ["2+3"] + _audit_args(
                ws, log, anchor, key_hex,
                extra=["--agent-audit-pin", head2]),
            "half pin head only")
        gate.check("half_pin_head_rc", rc, 0, "!=",
                   rc is not None and rc != 0)
        rc, doc, raw, err = runner.run_turn(
            ["2+3"] + _audit_args(
                ws, log, anchor, key_hex,
                extra=["--agent-audit-pin-records", "2"]),
            "half pin count only")
        gate.check("half_pin_count_rc", rc, 0, "!=",
                   rc is not None and rc != 0)
        gate.check("half_pin_unchanged",
                   _read_file(log) == log_before and
                   _read_file(anchor) == anchor_before,
                   True, "==",
                   _read_file(log) == log_before and
                   _read_file(anchor) == anchor_before)

        # Raw 32-byte authority key is accepted on a fresh episode.
        ws_raw = os.path.join(tmp, "raw_ws")
        log_raw = os.path.join(tmp, "raw_recorder", "audit.log")
        anchor_raw = os.path.join(tmp, "raw_recorder", "audit.anchor")
        key_raw = os.path.join(tmp, "raw_recorder", "key.bin")
        os.makedirs(os.path.dirname(log_raw), exist_ok=True)
        _write_key(key_raw, bytes.fromhex(KEY_HEX))
        rc, doc, raw, err = runner.run_turn(
            ["2+3"] + _audit_args(ws_raw, log_raw, anchor_raw, key_raw),
            "raw key turn")
        gate.check("raw_key_rc", rc, 0, "==", rc == 0)
        for failure in validate_audited_turn(
                doc, True, True, 1, 1, False, False):
            gate.fail("raw key: " + failure)

        # In-workspace audit log, anchor and key are rejected fail closed.
        ws_guard = os.path.join(tmp, "guard_ws")
        guard_log = os.path.join(ws_guard, "audit.log")
        guard_anchor = os.path.join(ws_guard, "audit.anchor")
        guard_key = os.path.join(ws_guard, "key.hex")
        for path in (guard_log, guard_anchor, guard_key):
            os.makedirs(ws_guard, exist_ok=True)
            _write_key(path, KEY_HEX.encode("ascii"))
        rc, doc, raw, err = runner.run_turn(
            ["2+3"] + _audit_args(ws_guard, guard_log,
                                  os.path.join(tmp, "recorder", "g.anchor"),
                                  key_hex),
            "in-workspace log")
        gate.check("in_ws_log_rc", rc, 0, "!=", rc is not None and rc != 0)
        rc, doc, raw, err = runner.run_turn(
            ["2+3"] + _audit_args(ws_guard,
                                  os.path.join(tmp, "recorder", "g.log"),
                                  guard_anchor, key_hex),
            "in-workspace anchor")
        gate.check("in_ws_anchor_rc", rc, 0, "!=",
                   rc is not None and rc != 0)
        rc, doc, raw, err = runner.run_turn(
            ["2+3"] + _audit_args(ws_guard,
                                  os.path.join(tmp, "recorder", "g2.log"),
                                  os.path.join(tmp, "recorder", "g2.anchor"),
                                  guard_key),
            "in-workspace key")
        gate.check("in_ws_key_rc", rc, 0, "!=", rc is not None and rc != 0)
        gate.check("in_ws_guard_no_turn",
                   _read_file(os.path.join(ws_guard, "continuation.txt")),
                   None, "==",
                   _read_file(os.path.join(ws_guard, "continuation.txt"))
                   is None)

        # Missing/unreadable/invalid keys.
        bad_key_cases = [
            ("missing_key", os.path.join(tmp, "does_not_exist.hex")),
            ("short_key", os.path.join(tmp, "short.hex")),
            ("bad_hex_key", os.path.join(tmp, "bad.hex")),
            ("dir_key", os.path.join(tmp, "recorder")),
        ]
        _write_key(bad_key_cases[1][1], b"abc")
        _write_key(bad_key_cases[2][1], (b"g" * 64))
        for name, path in bad_key_cases:
            rc, doc, raw, err = runner.run_turn(
                ["2+3"] + _audit_args(ws, log, anchor, path),
                name)
            gate.check(name + "_rc", rc, 0, "!=",
                       rc is not None and rc != 0)

        # Missing log/anchor paths and inconsistent audit flags.
        no_anchor = list(_audit_args(ws, log, anchor, key_hex))
        idx = no_anchor.index("--agent-audit-anchor")
        del no_anchor[idx:idx + 2]
        rc, doc, raw, err = runner.run_turn(["2+3"] + no_anchor,
                                            "missing anchor")
        gate.check("missing_anchor_rc", rc, 0, "!=",
                   rc is not None and rc != 0)
        orphan = list(_audit_args(ws, log, anchor, key_hex))
        idx = orphan.index("--agent-audit-log")
        del orphan[idx:idx + 2]
        rc, doc, raw, err = runner.run_turn(["2+3"] + orphan,
                                            "missing log")
        gate.check("missing_log_rc", rc, 0, "!=", rc is not None and rc != 0)

        # Zero/unknown event kinds, out-of-range record bounds and pin bounds.
        rc, doc, raw, err = runner.run_turn(
            ["2+3"] + _audit_args(ws, log, anchor, key_hex) +
            ["--agent-audit-kind", "0"], "zero audit kind")
        gate.check("zero_kind_rc", rc, 0, "!=", rc is not None and rc != 0)
        rc, doc, raw, err = runner.run_turn(
            ["2+3"] + _audit_args(ws, log, anchor, key_hex) +
            ["--agent-audit-kind", "not-a-number"], "unknown audit kind")
        gate.check("unknown_kind_rc", rc, 0, "!=", rc is not None and rc != 0)
        rc, doc, raw, err = runner.run_turn(
            ["2+3"] + _audit_args(ws, log, anchor, key_hex) +
            ["--agent-audit-max-records", "0"], "zero max records")
        gate.check("zero_max_records_rc", rc, 0, "!=",
                   rc is not None and rc != 0)
        rc, doc, raw, err = runner.run_turn(
            ["2+3"] + _audit_args(ws, log, anchor, key_hex) +
            ["--agent-audit-max-records", str((1 << 20) + 1)],
            "oversized max records")
        gate.check("oversized_max_records_rc", rc, 0, "!=",
                   rc is not None and rc != 0)
        rc, doc, raw, err = runner.run_turn(
            ["2+3"] + _audit_args(ws, log, anchor, key_hex) +
            ["--agent-audit-max-records", "1",
             "--agent-audit-pin", head2,
             "--agent-audit-pin-records", "2"], "pin beyond max records")
        gate.check("pin_beyond_max_rc", rc, 0, "!=",
                   rc is not None and rc != 0)

        # Tampered log and tampered anchor must fail closed, with no turn.
        ws_tamper = os.path.join(tmp, "tamper_ws")
        log_tamper = os.path.join(tmp, "tamper_recorder", "audit.log")
        anchor_tamper = os.path.join(tmp, "tamper_recorder", "audit.anchor")
        os.makedirs(os.path.dirname(log_tamper), exist_ok=True)
        rc, doc, raw, err = runner.run_turn(
            ["2+3"] + _audit_args(ws_tamper, log_tamper, anchor_tamper,
                                  key_hex),
            "tamper seed")
        gate.check("tamper_seed_rc", rc, 0, "==", rc == 0)
        tamper_head = (doc or {}).get("audit_head", "")
        log_bytes = bytearray(_read_file(log_tamper) or b"")
        if len(log_bytes) > AUDIT_HEADER_BYTES:
            log_bytes[AUDIT_HEADER_BYTES + 200] ^= 0x5A
            _write_key(log_tamper, bytes(log_bytes))
        tampered_log = _read_file(log_tamper)
        rc, doc, raw, err = runner.run_turn(
            ["2+3"] + _audit_args(
                ws_tamper, log_tamper, anchor_tamper, key_hex,
                extra=["--agent-audit-pin", tamper_head,
                       "--agent-audit-pin-records", "1"]),
            "tampered log")
        gate.check("tampered_log_rc", rc, 0, "!=",
                   rc is not None and rc != 0)
        gate.check("tampered_log_not_verified",
                   bool(doc) and doc.get("audit_verified") is False and
                   doc.get("audit_pin_ok") is False and
                   doc.get("audit_appended") == 0 and
                   doc.get("turns") == 0,
                   True, "==",
                   isinstance(doc, dict) and
                   doc.get("audit_verified") is False and
                   doc.get("audit_pin_ok") is False and
                   doc.get("audit_appended") == 0 and
                   doc.get("turns") == 0)
        gate.check("tampered_log_unchanged",
                   _read_file(log_tamper) == tampered_log, True, "==",
                   _read_file(log_tamper) == tampered_log)

        ws_anchor = os.path.join(tmp, "anchor_tamper_ws")
        log_anchor = os.path.join(tmp, "anchor_tamper_recorder", "audit.log")
        anchor_file = os.path.join(tmp, "anchor_tamper_recorder",
                                   "audit.anchor")
        os.makedirs(os.path.dirname(log_anchor), exist_ok=True)
        rc, doc, raw, err = runner.run_turn(
            ["2+3"] + _audit_args(ws_anchor, log_anchor, anchor_file, key_hex),
            "anchor tamper seed")
        gate.check("anchor_tamper_seed_rc", rc, 0, "==", rc == 0)
        anchor_bytes = bytearray(_read_file(anchor_file) or b"")
        if anchor_bytes:
            anchor_bytes[-1] ^= 0x5A
            _write_key(anchor_file, bytes(anchor_bytes))
        rc, doc, raw, err = runner.run_turn(
            ["2+3"] + _audit_args(ws_anchor, log_anchor, anchor_file, key_hex),
            "tampered anchor")
        gate.check("tampered_anchor_rc", rc, 0, "!=",
                   rc is not None and rc != 0)


def _self_test(args):
    failures = []
    good = {
        "mode": "agent-turn",
        "audit_enabled": True,
        "audit_verified": True,
        "audit_records": 2,
        "audit_head": "ab" * AUDIT_HEAD_HEX_BYTES,
        "audit_appended": 1,
        "audit_pin_checked": True,
        "audit_pin_ok": True,
        "turns": 2,
    }
    base_failures = validate_audited_turn(
        good, True, True, 2, 1, True, True)
    if base_failures:
        failures.append("good audited turn unexpectedly failed: %s" %
                        base_failures)

    mutations = [
        ("pin mismatch accepted", {"audit_pin_ok": False},
         validate_audited_turn),
        ("wrong pin count accepted", {"audit_pin_checked": False},
         validate_audited_turn),
        ("tampered chain accepted", {"audit_verified": False},
         validate_audited_turn),
        ("tampered head accepted", {"audit_head": "zz" * AUDIT_HEAD_HEX_BYTES},
         validate_audited_turn),
        ("uppercase head accepted",
         {"audit_head": ("ab" * AUDIT_HEAD_HEX_BYTES).upper()},
         validate_audited_turn),
        ("zero head accepted", {"audit_head": ZERO_HEAD},
         validate_audited_turn),
        ("missing append accepted", {"audit_appended": 0},
         validate_audited_turn),
        ("wrong record count accepted", {"audit_records": 0},
         validate_audited_turn),
    ]
    planted = 0
    for label, patch, validator in mutations:
        doc = json.loads(json.dumps(good))
        doc.update(patch)
        result = validator(doc, True, True, 2, 1, True, True)
        if not result:
            failures.append("planted failure not rejected: " + label)
        else:
            planted += 1

    rejected = {
        "mode": "agent-turn",
        "audit_enabled": True,
        "audit_verified": False,
        "audit_records": 2,
        "audit_head": "ab" * AUDIT_HEAD_HEX_BYTES,
        "audit_appended": 0,
        "audit_pin_checked": True,
        "audit_pin_ok": False,
        "turns": 2,
    }
    if validate_rejected_pin_turn(rejected, 2, 2):
        failures.append("good rejected-pin turn unexpectedly failed")
    rejected_mutations = [
        ("rejected pin with ok flag", {"audit_pin_ok": True}),
        ("rejected pin with verified chain", {"audit_verified": True}),
        ("rejected pin appended", {"audit_appended": 1}),
        ("rejected pin advanced turns", {"turns": 3}),
    ]
    for label, patch in rejected_mutations:
        doc = json.loads(json.dumps(rejected))
        doc.update(patch)
        if not validate_rejected_pin_turn(doc, 2, 2):
            failures.append("planted rejection not rejected: " + label)
        else:
            planted += 1

    if failures:
        for failure in failures:
            print("gate-agent-cli-audit self-test FAIL: " + failure,
                  file=sys.stderr)
        return 1
    print("gate-agent-cli-audit self-test PASS: %d planted failures rejected" %
          planted)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="WuBu wubuos one-shot agent audit CLI gate")
    parser.add_argument("--cli", default="./wubuos")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return _self_test(args)

    gate = Gate()
    run_cli_checks(args.cli, args, gate)

    passed = not gate.failures
    result = {
        "schema": RESULT_SCHEMA,
        "passed": passed,
        "config": {
            "cli": args.cli,
            "timeout": args.timeout,
        },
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
            print("gate-agent-cli-audit ERROR: cannot write %s: %s" %
                  (args.json_out, exc), file=sys.stderr)
            return 2

    if passed:
        print("gate-agent-cli-audit PASS: %d checks" % len(gate.checks))
        return 0
    for failure in gate.failures:
        print("gate-agent-cli-audit FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
