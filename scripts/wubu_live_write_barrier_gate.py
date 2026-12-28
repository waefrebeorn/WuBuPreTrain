#!/usr/bin/env python3
"""Gate LW: fail-closed write barrier for bare `--live`.

Bare `--live` must be read-only: it must never print `[live-adapt ...]`, must
never mutate live weights, and must never auto-save adapted weights.  The
legacy ungated `wubu_adapt_online()` path is reachable only through the
explicit `--allow-ungated-live-adapt` opt-in, which warns loudly and cannot be
combined with `--continual-train`.  `--live --continual-train` keeps the full
admission/shadow/verified-win/rollback gate.

The fixture trains a deterministic tiny checkpoint in a temporary directory so
the gate is self-contained and does not read any shared checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile

SCHEMA = "wubu.live_write_barrier.gate"
PROBE = "alpha beta gamma delta "
CORPUS_UNIT = "alpha beta gamma delta " * 5
CORPUS_REPEATS = 40

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "ThreadSanitizer",
    "runtime error:",
    "SUMMARY: UndefinedBehaviorSanitizer",
)

LIVE_ADAPT_MARKER = "[live-adapt"
SAVE_MARKER = "Saved adapted checkpoint"
READ_ONLY_BANNER = "LIVE-USE (read-only; training requires --continual-train)"
UNGATED_WARNING = "WARNING: --allow-ungated-live-adapt"
CONTINUAL_TAG = "[WuBu interactive-continual]"


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sanitizer_hit(text: str):
    for marker in SANITIZER_MARKERS:
        if marker in text:
            return marker
    return None


def _parse_continual(output: str):
    matches = re.findall(
        r"\[WuBu interactive-continual\][^\n]*?"
        r"admitted=(\d+) committed=(\d+) rolled_back=(\d+)",
        output,
    )
    if not matches:
        return None
    admitted, committed, rolled_back = matches[-1]
    return {
        "admitted": int(admitted),
        "committed": int(committed),
        "rolled_back": int(rolled_back),
    }


def _parse_pair(output: str, label: str):
    match = re.search(label + r"=([0-9.eE+-]+)->([0-9.eE+-]+)", output)
    if not match:
        return None, None
    return float(match.group(1)), float(match.group(2))


def _run(binary: str, args, stdin_text: str, timeout: int):
    proc = subprocess.run(
        [binary] + args,
        input=stdin_text.encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
    )
    out = proc.stdout.decode("utf-8", errors="replace")
    err = proc.stderr.decode("utf-8", errors="replace")
    return proc.returncode, out, err


def _check_checkpoint(out_path: str, before_hash: str, expect_changed: bool):
    """Return the observation dict for a --save target."""
    exists = os.path.exists(out_path)
    after_hash = sha256_file(out_path) if exists else None
    return {
        "file_written": exists,
        "sha256_before": before_hash,
        "sha256_after": after_hash,
        "changed": bool(exists and after_hash != before_hash),
        "unchanged_or_absent": (not exists) or (after_hash == before_hash),
    }


def evaluate_report(report) -> list:
    """Return the failures for one parsed gate report (empty == pass)."""
    failures = []
    if not isinstance(report, dict):
        return ["report is not a JSON object"]
    if report.get("schema") != SCHEMA:
        failures.append("unexpected report schema: %r" % (report.get("schema"),))
    cases = report.get("cases")
    if not isinstance(cases, dict):
        return failures + ["missing cases object"]

    bare = cases.get("bare_live_default", {})
    if bare.get("rc") != 0:
        failures.append("bare --live exited rc=%r" % (bare.get("rc"),))
    if bare.get("live_adapt_seen") is not False:
        failures.append("bare --live printed [live-adapt]")
    if bare.get("save_marker_seen") is not False:
        failures.append("bare --live auto-saved an adapted checkpoint")
    if bare.get("banner_read_only") is not True:
        failures.append("bare --live banner does not say read-only")
    if bare.get("checkpoint", {}).get("unchanged_or_absent") is not True:
        failures.append("bare --live --save wrote a changed checkpoint")

    legacy = cases.get("legacy_opt_in", {})
    if legacy.get("rc") != 0:
        failures.append("legacy opt-in exited rc=%r" % (legacy.get("rc"),))
    if legacy.get("live_adapt_seen") is not True:
        failures.append("legacy opt-in did not print [live-adapt]")
    if legacy.get("warning_seen") is not True:
        failures.append("legacy opt-in did not print the ungated warning")
    if legacy.get("checkpoint", {}).get("changed") is not True:
        failures.append("legacy opt-in did not write a changed checkpoint")

    rejected = cases.get("gated_rejected", {})
    if rejected.get("rc") != 0:
        failures.append("gated rejected turn exited rc=%r" % (rejected.get("rc"),))
    if rejected.get("live_adapt_seen") is not False:
        failures.append("gated rejected turn printed [live-adapt]")
    if rejected.get("continual", {}).get("committed") != 0:
        failures.append("gated rejected turn committed")
    if rejected.get("checkpoint", {}).get("unchanged_or_absent") is not True:
        failures.append("gated rejected turn wrote a changed checkpoint")

    committed = cases.get("gated_committed", {})
    if committed.get("rc") != 0:
        failures.append("gated committed turn exited rc=%r" % (committed.get("rc"),))
    if committed.get("live_adapt_seen") is not False:
        failures.append("gated committed turn printed [live-adapt]")
    if committed.get("continual", {}).get("committed") != 1:
        failures.append("gated committed turn did not commit")
    if committed.get("checkpoint", {}).get("changed") is not True:
        failures.append("gated committed turn did not write a changed checkpoint")

    save_fail = cases.get("save_failure", {})
    if save_fail.get("rc") == 0:
        failures.append("save-failure path exited rc=0")
    if save_fail.get("live_adapt_seen") is not False:
        failures.append("save-failure path printed [live-adapt]")
    if save_fail.get("continual", {}).get("committed") != 1:
        failures.append("save-failure path did not reach the committed exit save")
    if save_fail.get("error_on_stderr") is not True:
        failures.append("save-failure path printed no error on stderr")
    if save_fail.get("saved_marker_on_stdout") is not False:
        failures.append("save-failure path printed 'Saved adapted checkpoint'")
    if save_fail.get("file_created") is not False:
        failures.append("save-failure path created a checkpoint file")

    contradictions = cases.get("contradictions", {})
    for name, key in (("opt_in_without_live", "--live"),
                      ("opt_in_with_continual", "--continual-train")):
        item = contradictions.get(name, {})
        if item.get("rc") != 2:
            failures.append("%s did not fail closed (rc=%r)" %
                            (name, item.get("rc")))
        if item.get("error_seen") is not True:
            failures.append("%s printed no error" % name)
        if key not in item.get("error", ""):
            failures.append("%s error does not name %s" % (name, key))

    usage = cases.get("usage", {})
    if usage.get("mentions_opt_in") is not True:
        failures.append("print_usage does not mention --allow-ungated-live-adapt")
    if usage.get("mentions_read_only") is not True:
        failures.append("print_usage does not state the read-only default")

    return failures


def _valid_report():
    return {
        "schema": SCHEMA,
        "cases": {
            "bare_live_default": {
                "rc": 0,
                "live_adapt_seen": False,
                "save_marker_seen": False,
                "banner_read_only": True,
                "checkpoint": {"unchanged_or_absent": True},
            },
            "legacy_opt_in": {
                "rc": 0,
                "live_adapt_seen": True,
                "warning_seen": True,
                "checkpoint": {"changed": True},
            },
            "gated_rejected": {
                "rc": 0,
                "live_adapt_seen": False,
                "continual": {"committed": 0},
                "checkpoint": {"unchanged_or_absent": True},
            },
            "gated_committed": {
                "rc": 0,
                "live_adapt_seen": False,
                "continual": {"committed": 1},
                "checkpoint": {"changed": True},
            },
            "save_failure": {
                "rc": 1,
                "live_adapt_seen": False,
                "continual": {"committed": 1},
                "error_on_stderr": True,
                "saved_marker_on_stdout": False,
                "file_created": False,
            },
            "contradictions": {
                "opt_in_without_live": {
                    "rc": 2, "error_seen": True,
                    "error": "--allow-ungated-live-adapt requires --live",
                },
                "opt_in_with_continual": {
                    "rc": 2, "error_seen": True,
                    "error": "--allow-ungated-live-adapt cannot be combined with --continual-train",
                },
            },
            "usage": {"mentions_opt_in": True, "mentions_read_only": True},
        },
    }


def planted_failure_self_tests() -> list:
    """Every deliberately broken report must be rejected."""
    base = _valid_report()
    errors = []
    if evaluate_report(base):
        return ["valid synthetic report unexpectedly failed: %s" %
                evaluate_report(base)]

    def mutated(fn, label):
        report = json.loads(json.dumps(base))
        fn(report)
        if not evaluate_report(report):
            errors.append("planted failure was accepted: %s" % label)

    mutated(lambda r: r["cases"]["bare_live_default"].__setitem__(
        "live_adapt_seen", True), "bare live adapt line")
    mutated(lambda r: r["cases"]["bare_live_default"]["checkpoint"].__setitem__(
        "unchanged_or_absent", False), "bare live changed save")
    mutated(lambda r: r["cases"]["bare_live_default"].__setitem__(
        "banner_read_only", False), "bare live banner")
    mutated(lambda r: r["cases"]["legacy_opt_in"].__setitem__(
        "live_adapt_seen", False), "legacy opt-in missing adapt")
    mutated(lambda r: r["cases"]["legacy_opt_in"].__setitem__(
        "warning_seen", False), "legacy opt-in missing warning")
    mutated(lambda r: r["cases"]["gated_rejected"].__setitem__(
        "checkpoint", {"unchanged_or_absent": False}),
        "gated reject wrote checkpoint")
    mutated(lambda r: r["cases"]["gated_committed"]["continual"].__setitem__(
        "committed", 0), "gated commit missing")
    mutated(lambda r: r["cases"]["save_failure"].__setitem__(
        "rc", 0), "save failure exited 0")
    mutated(lambda r: r["cases"]["save_failure"].__setitem__(
        "saved_marker_on_stdout", True), "save failure printed saved marker")
    mutated(lambda r: r["cases"]["save_failure"].__setitem__(
        "error_on_stderr", False), "save failure printed no stderr error")
    mutated(lambda r: r["cases"]["save_failure"].__setitem__(
        "file_created", True), "save failure created checkpoint")
    mutated(lambda r: r["cases"]["contradictions"]["opt_in_without_live"].__setitem__(
        "rc", 0), "contradiction accepted")
    mutated(lambda r: r["cases"]["usage"].__setitem__(
        "mentions_read_only", False), "usage missing read-only")
    return errors


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="WuBu live write-barrier gate")
    parser.add_argument("--binary", default="./wubu_fast")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-steps", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args(argv)

    self_errors = planted_failure_self_tests()
    if self_errors:
        for err in self_errors:
            print("gate-lw SELF-TEST FAIL: " + err, file=sys.stderr)
        return 2

    if not os.path.isfile(args.binary) or not os.access(args.binary, os.X_OK):
        print("gate-lw FAIL: binary missing or not executable: %s" %
              args.binary, file=sys.stderr)
        return 1

    failures = []
    sanitizer_hits = []
    cases = {}
    work_dir = tempfile.mkdtemp(prefix="wubu_live_barrier.")
    try:
        corpus = os.path.join(work_dir, "corpus.txt")
        with open(corpus, "w", encoding="utf-8") as handle:
            handle.write(CORPUS_UNIT * CORPUS_REPEATS)
        ckpt = os.path.join(work_dir, "ckpt.wubu")

        rc, out, err = _run(
            args.binary,
            ["--train", corpus, "--val", corpus, "--scale", "tiny",
             "--steps", str(args.train_steps), "--batch", "4",
             "--workers", "4", "--seed", str(args.seed), "--save", ckpt],
            "", args.timeout)
        if rc != 0 or not os.path.isfile(ckpt):
            print("gate-lw FAIL: cannot train fixture checkpoint (rc=%d)" % rc,
                  file=sys.stderr)
            print(out[-2000:], file=sys.stderr)
            print(err[-2000:], file=sys.stderr)
            return 1
        ckpt_hash = sha256_file(ckpt)

        def combined(o, e):
            return o + "\n" + e

        def note_sanitizer(name, text):
            hit = _sanitizer_hit(text)
            if hit:
                sanitizer_hits.append("sanitizer finding in %s: %s" %
                                      (name, hit))

        # 1. Bare --live is read-only by default.
        out_bare = os.path.join(work_dir, "bare.wubu")
        rc, o, e = _run(
            args.binary,
            ["--load", ckpt, "--live", "--adapt-steps", "2",
             "--adapt-lr", "1e-3", "--temp", "0", "--tokens", "8",
             "--save", out_bare],
            PROBE, args.timeout)
        text = combined(o, e)
        note_sanitizer("bare_live_default", text)
        cases["bare_live_default"] = {
            "rc": rc,
            "live_adapt_seen": LIVE_ADAPT_MARKER in text,
            "save_marker_seen": SAVE_MARKER in text,
            "banner_read_only": READ_ONLY_BANNER in text,
            "continual_seen": CONTINUAL_TAG in text,
            "checkpoint": _check_checkpoint(out_bare, ckpt_hash, False),
        }

        # 2. Explicit legacy opt-in reproduces the old ungated adapter.
        out_legacy = os.path.join(work_dir, "legacy.wubu")
        rc, o, e = _run(
            args.binary,
            ["--load", ckpt, "--live", "--allow-ungated-live-adapt",
             "--adapt-steps", "2", "--adapt-lr", "1e-3", "--temp", "0",
             "--tokens", "8", "--save", out_legacy],
            PROBE, args.timeout)
        text = combined(o, e)
        note_sanitizer("legacy_opt_in", text)
        cases["legacy_opt_in"] = {
            "rc": rc,
            "live_adapt_seen": LIVE_ADAPT_MARKER in text,
            "warning_seen": UNGATED_WARNING in text,
            "checkpoint": _check_checkpoint(out_legacy, ckpt_hash, True),
        }

        # 3. --live --continual-train with an unverified turn must reject.
        out_rej = os.path.join(work_dir, "gated_rejected.wubu")
        rc, o, e = _run(
            args.binary,
            ["--load", ckpt, "--live", "--continual-train", "--temp", "0",
             "--tokens", "8", "--save", out_rej],
            PROBE, args.timeout)
        text = combined(o, e)
        note_sanitizer("gated_rejected", text)
        cases["gated_rejected"] = {
            "rc": rc,
            "live_adapt_seen": LIVE_ADAPT_MARKER in text,
            "continual": _parse_continual(text) or {},
            "checkpoint": _check_checkpoint(out_rej, ckpt_hash, False),
        }

        # 4. Verified gated turn commits and persists only that commit.
        out_ok = os.path.join(work_dir, "gated_committed.wubu")
        rc, o, e = _run(
            args.binary,
            ["--load", ckpt, "--live", "--continual-train",
             "--continual-reward", "1.0", "--temp", "0", "--tokens", "8",
             "--save", out_ok],
            PROBE, args.timeout)
        text = combined(o, e)
        note_sanitizer("gated_committed", text)
        target_before, target_after = _parse_pair(text, "target")
        canary_before, canary_after = _parse_pair(text, "canary")
        cases["gated_committed"] = {
            "rc": rc,
            "live_adapt_seen": LIVE_ADAPT_MARKER in text,
            "continual": _parse_continual(text) or {},
            "target_before": target_before,
            "target_after": target_after,
            "canary_before": canary_before,
            "canary_after": canary_after,
            "checkpoint": _check_checkpoint(out_ok, ckpt_hash, True),
        }

        # 4b. Committed live exit save must fail closed when the parent dir is
        #     missing: non-zero exit, stderr error, no success line, no file.
        bad_parent = os.path.join(work_dir, "missing_parent")
        out_bad = os.path.join(bad_parent, "out.wubu")
        rc, o, e = _run(
            args.binary,
            ["--load", ckpt, "--live", "--continual-train", "--temp", "0",
             "--tokens", "8", "--save", out_bad],
            PROBE + "\n/accept 1.0\n", args.timeout)
        note_sanitizer("save_failure", combined(o, e))
        cases["save_failure"] = {
            "rc": rc,
            "live_adapt_seen": LIVE_ADAPT_MARKER in combined(o, e),
            "continual": _parse_continual(combined(o, e)) or {},
            "error_on_stderr": "ERROR: failed to save adapted checkpoint" in e,
            "saved_marker_on_stdout": SAVE_MARKER in o,
            "file_created": os.path.exists(out_bad),
        }

        # 5. Contradictory flag combinations fail closed.
        rc1, o1, e1 = _run(
            args.binary,
            ["--allow-ungated-live-adapt", "--infer-mode", "chat",
             "--prompt", "hi"],
            "", args.timeout)
        t1 = combined(o1, e1)
        note_sanitizer("contradiction_without_live", t1)
        rc2, o2, e2 = _run(
            args.binary,
            ["--load", ckpt, "--live", "--continual-train",
             "--allow-ungated-live-adapt"],
            "", args.timeout)
        t2 = combined(o2, e2)
        note_sanitizer("contradiction_with_continual", t2)
        cases["contradictions"] = {
            "opt_in_without_live": {
                "rc": rc1,
                "error_seen": "ERROR:" in t1,
                "error": t1.strip(),
            },
            "opt_in_with_continual": {
                "rc": rc2,
                "error_seen": "ERROR:" in t2,
                "error": t2.strip(),
            },
        }

        # 6. Usage text documents the default and the explicit opt-in.
        rc, o, e = _run(args.binary, ["--help"], "", args.timeout)
        text = combined(o, e)
        note_sanitizer("usage", text)
        cases["usage"] = {
            "rc": rc,
            "mentions_opt_in": "--allow-ungated-live-adapt" in text,
            "mentions_read_only": "read-only by default" in text,
        }

        for name, item in (("bare_live_default", cases["bare_live_default"]),
                           ("legacy_opt_in", cases["legacy_opt_in"]),
                           ("gated_rejected", cases["gated_rejected"]),
                           ("gated_committed", cases["gated_committed"])):
            if item["rc"] not in (0, 2):
                failures.append("%s exited rc=%r" % (name, item["rc"]))
        if cases["bare_live_default"].get("continual_seen"):
            failures.append("bare --live unexpectedly ran the continual gate")
        failures.extend(sanitizer_hits)
    finally:
        # Remove the temporary fixture directory and its checkpoints.
        for root, dirs, files in os.walk(work_dir, topdown=False):
            for fname in files:
                try:
                    os.unlink(os.path.join(root, fname))
                except OSError:
                    pass
            for dname in dirs:
                try:
                    os.rmdir(os.path.join(root, dname))
                except OSError:
                    pass
        try:
            os.rmdir(work_dir)
        except OSError:
            pass

    report = {
        "schema": SCHEMA,
        "passed": False,
        "config": {
            "seed": args.seed,
            "train_steps": args.train_steps,
            "probe": PROBE,
        },
        "cases": cases,
    }
    report_failures = evaluate_report(report)
    failures.extend(report_failures)
    report["passed"] = not failures
    report["failures"] = failures

    if args.json_out:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(args.json_out)),
                        exist_ok=True)
            with open(args.json_out, "w", encoding="utf-8") as handle:
                json.dump(report, handle, sort_keys=True, separators=(",", ":"),
                          allow_nan=False)
                handle.write("\n")
        except (OSError, ValueError) as exc:
            print("gate-lw ERROR: cannot write %s: %s" %
                  (args.json_out, exc), file=sys.stderr)
            return 2

    if report["passed"]:
        print("gate-lw PASS: bare_live_read_only=1 legacy_opt_in_changed=1 "
              "gated_rejected=1 gated_committed=1 save_failure_fail_closed=1 "
              "contradictions_fail_closed=1")
        return 0
    for failure in failures:
        print("gate-lw FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
