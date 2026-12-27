#!/usr/bin/env python3
"""WuBu Gate AG: long-context paged-KV evicted-recall repair.

Runs the C test binary (test_kv_recall --gate), parses its KV_RECALL_GATE_JSON
report and fails loudly (exit non-zero) on any strict numeric violation:

  * evicted_paged_recall >= --min-evicted-recall at --needles planted facts
    and a --probe-bytes haystack KV probe (evicted-collapse repair)
  * resident_recall >= --min-resident-recall
  * depth gap between best and worst evicted depth bucket <= --max-depth-gap-pp
  * >= --min-disk-reads pager page reads, with page-read bytes
    <= --max-kv-bytes-ratio of the full resident KV bytes
  * held-out BPC delta vs the resident control <= --max-bpc-delta
  * max_bn2 <= --bn2-max and 0 NaN/Inf
  * high-entropy haystack audits (gzip ratio + unique 5-gram ratio)
  * flip-control false-positive rate <= --max-flip-fp
  * planted fixtures: corrupt page rejected, truncated page rejected,
    retrieval/non-retrieval head split clean, always-emit cheat rejected

Any missing or non-finite metric in the JSON fails the gate.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

SCHEMA = "wubu.kv_recall_gate/1"
MARKER = "KV_RECALL_GATE_JSON "

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "LeakSanitizer",
    "ThreadSanitizer",
    "runtime error:",
    "SUMMARY: UndefinedBehaviorSanitizer",
)

REQUIRED_METRICS = (
    "evicted_paged_recall",
    "resident_recall",
    "best_bucket_recall",
    "worst_bucket_recall",
    "depth_gap_pp",
    "flip_false_positive_rate",
    "cheat_flip_false_positive_rate",
    "gate_open_fraction",
    "heldout_bpc_resident",
    "heldout_bpc_paged",
    "heldout_bpc_delta",
    "heldout_queries",
    "heldout_query_overlap",
    "max_bn2",
    "nan_inf",
    "disk_reads",
    "page_read_bytes",
    "full_kv_bytes",
    "kv_bytes_ratio",
    "needles",
    "depth_buckets",
    "retrieval_heads",
    "nonretrieval_heads",
    "retrieval_head_hits",
    "nonretrieval_head_hits",
    "haystack_gzip_ratio",
    "haystack_unique_5gram_ratio",
    "haystack_tokens",
    "haystack_pages",
    "probe_bytes",
    "page_read_errors",
    "elapsed_sec",
)

REQUIRED_FIXTURES = (
    "corrupt_page_rejected",
    "truncated_page_rejected",
    "head_split_ok",
    "head_split_planted_rejected",
    "always_emit_cheat_rejected",
    "pager_needle_bench_ok",
    "finite",
)


def _reject_constant(token):
    raise ValueError("non-finite JSON constant: %s" % token)


def _strict_loads(text):
    return json.loads(text, parse_constant=_reject_constant)


def _is_finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _parse_report(text):
    idx = text.find(MARKER)
    if idx < 0:
        return None
    payload = text[idx + len(MARKER):].lstrip()
    decoder = json.JSONDecoder()
    try:
        obj, _ = decoder.raw_decode(payload)
        return obj
    except ValueError:
        return None


def _sanitizer_hit(text):
    for marker in SANITIZER_MARKERS:
        if marker in text:
            return marker
    return None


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


def _run_binary(binary, args, timeout):
    cmd = [binary] + args
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except OSError as exc:
        return None, "", str(exc)
    except subprocess.SubprocessError as exc:
        return None, "", str(exc)
    return proc.returncode, proc.stdout, proc.stderr


def main(argv=None):
    parser = argparse.ArgumentParser(description="WuBu Gate AG KV recall gate")
    parser.add_argument("--binary", default="./test_kv_recall")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--needles", type=int, default=9)
    parser.add_argument("--probe-bytes", type=int, default=1048576)
    parser.add_argument("--depth-buckets", type=int, default=5)
    parser.add_argument("--page-tokens", type=int, default=128)
    parser.add_argument("--window-tokens", type=int, default=256)
    parser.add_argument("--topk-pages", type=int, default=1)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--retrieval-heads", type=int, default=3)
    parser.add_argument("--score-floor", type=float, default=0.02)
    parser.add_argument("--max-bn2", type=float, default=0.999)
    parser.add_argument("--min-evicted-recall", type=float, default=0.90)
    parser.add_argument("--min-resident-recall", type=float, default=0.90)
    parser.add_argument("--max-depth-gap-pp", type=float, default=10.0)
    parser.add_argument("--min-disk-reads", type=int, default=1)
    parser.add_argument("--max-kv-bytes-ratio", type=float, default=0.5)
    parser.add_argument("--max-bpc-delta", type=float, default=0.01)
    parser.add_argument("--min-gzip-ratio", type=float, default=0.35)
    parser.add_argument("--min-unique-5gram-ratio", type=float, default=0.95)
    parser.add_argument("--max-flip-fp", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    gate = Gate()
    binary = args.binary
    if not os.path.isfile(binary) or not os.access(binary, os.X_OK):
        gate.fail("gate harness binary missing or not executable: %s" % binary)

    report = None
    if not gate.failures:
        bin_args = [
            "--gate",
            "--needles", str(args.needles),
            "--probe-bytes", str(args.probe_bytes),
            "--depth-buckets", str(args.depth_buckets),
            "--page-tokens", str(args.page_tokens),
            "--window-tokens", str(args.window_tokens),
            "--topk-pages", str(args.topk_pages),
            "--n-heads", str(args.n_heads),
            "--retrieval-heads", str(args.retrieval_heads),
            "--score-floor", repr(args.score_floor),
            "--max-bn2", repr(args.max_bn2),
            "--max-depth-gap-pp", repr(args.max_depth_gap_pp),
            "--seed", str(args.seed),
        ]
        rc, out, err = _run_binary(binary, bin_args, args.timeout)
        if rc is None:
            gate.fail("failed to execute %s: %s" % (binary, err))
        else:
            hit = _sanitizer_hit(out + "\n" + err)
            if hit:
                gate.fail("sanitizer finding (%s) in gate harness" % hit)
            if rc != 0:
                gate.fail("gate harness exited with rc=%d" % rc)
            report = _parse_report(out)
            if report is None:
                gate.fail("no KV_RECALL_GATE_JSON report emitted")

    metrics = {}
    fixtures = {}
    if report is not None:
        if report.get("schema") != SCHEMA:
            gate.fail("unexpected report schema: %r" % (report.get("schema"),))
        metrics = report.get("metrics")
        fixtures = report.get("fixtures")
        if not isinstance(metrics, dict):
            gate.fail("missing metrics object")
            metrics = {}
        if not isinstance(fixtures, dict):
            gate.fail("missing fixtures object")
            fixtures = {}

    for key in REQUIRED_METRICS:
        if key not in metrics:
            gate.fail("missing metric: %s" % key)
        elif not _is_finite_number(metrics[key]):
            gate.fail("non-finite metric: %s=%r" % (key, metrics[key]))

    if not gate.failures:
        def val(key):
            try:
                return float(metrics.get(key))
            except (TypeError, ValueError):
                return float("nan")

        gate.check("evicted_paged_recall", metrics.get("evicted_paged_recall"),
                   args.min_evicted_recall, ">=",
                   val("evicted_paged_recall") >= args.min_evicted_recall)
        gate.check("needles", metrics.get("needles"), args.needles, "==",
                   int(val("needles")) == args.needles)
        gate.check("probe_bytes", metrics.get("probe_bytes"), args.probe_bytes, ">=",
                   int(val("probe_bytes")) >= args.probe_bytes)
        gate.check("resident_recall", metrics.get("resident_recall"),
                   args.min_resident_recall, ">=",
                   val("resident_recall") >= args.min_resident_recall)
        gate.check("depth_gap_pp", metrics.get("depth_gap_pp"),
                   args.max_depth_gap_pp, "<=",
                   val("depth_gap_pp") <= args.max_depth_gap_pp)
        gate.check("disk_reads", metrics.get("disk_reads"),
                   args.min_disk_reads, ">=",
                   val("disk_reads") >= args.min_disk_reads)
        gate.check("kv_bytes_ratio", metrics.get("kv_bytes_ratio"),
                   args.max_kv_bytes_ratio, "<=",
                   val("kv_bytes_ratio") <= args.max_kv_bytes_ratio)
        gate.check("heldout_bpc_delta", metrics.get("heldout_bpc_delta"),
                   args.max_bpc_delta, "<=",
                   val("heldout_bpc_delta") <= args.max_bpc_delta)
        gate.check("heldout_query_overlap", metrics.get("heldout_query_overlap"),
                   0, "==", val("heldout_query_overlap") == 0.0)
        gate.check("heldout_queries", metrics.get("heldout_queries"),
                   1, ">=", val("heldout_queries") >= 1.0)
        gate.check("nonretrieval_head_hits", metrics.get("nonretrieval_head_hits"),
                   0, "==", val("nonretrieval_head_hits") == 0.0)
        gate.check("retrieval_head_hits", metrics.get("retrieval_head_hits"),
                   metrics.get("needles", 0), "==",
                   val("retrieval_head_hits") == val("needles"))
        gate.check("max_bn2", metrics.get("max_bn2"), args.max_bn2, "<=",
                   val("max_bn2") <= args.max_bn2)
        gate.check("nan_inf", metrics.get("nan_inf"), 0, "==",
                   val("nan_inf") == 0.0)
        gate.check("flip_false_positive_rate",
                   metrics.get("flip_false_positive_rate"),
                   args.max_flip_fp, "<=",
                   val("flip_false_positive_rate") <= args.max_flip_fp)
        gate.check("cheat_flip_false_positive_rate",
                   metrics.get("cheat_flip_false_positive_rate"),
                   0.0, ">",
                   val("cheat_flip_false_positive_rate") > 0.0)
        gate.check("haystack_gzip_ratio", metrics.get("haystack_gzip_ratio"),
                   args.min_gzip_ratio, ">=",
                   val("haystack_gzip_ratio") >= args.min_gzip_ratio)
        gate.check("haystack_unique_5gram_ratio",
                   metrics.get("haystack_unique_5gram_ratio"),
                   args.min_unique_5gram_ratio, ">=",
                   val("haystack_unique_5gram_ratio") >=
                   args.min_unique_5gram_ratio)

    for key in REQUIRED_FIXTURES:
        if key not in fixtures:
            gate.fail("missing fixture result: %s" % key)
        elif fixtures.get(key) is not True:
            gate.fail("planted fixture not satisfied: %s=%r" % (key, fixtures.get(key)))
        else:
            gate.checks.append({
                "name": "fixture:" + key,
                "value": True,
                "threshold": True,
                "op": "==",
                "passed": True,
            })

    passed = not gate.failures
    result = {
        "schema": "wubu.kv_recall_gate_result/1",
        "passed": passed,
        "config": {
            "needles": args.needles,
            "probe_bytes": args.probe_bytes,
            "depth_buckets": args.depth_buckets,
            "page_tokens": args.page_tokens,
            "window_tokens": args.window_tokens,
            "topk_pages": args.topk_pages,
            "n_heads": args.n_heads,
            "retrieval_heads": args.retrieval_heads,
            "score_floor": args.score_floor,
            "max_bn2": args.max_bn2,
            "min_evicted_recall": args.min_evicted_recall,
            "min_resident_recall": args.min_resident_recall,
            "max_depth_gap_pp": args.max_depth_gap_pp,
            "min_disk_reads": args.min_disk_reads,
            "max_kv_bytes_ratio": args.max_kv_bytes_ratio,
            "max_bpc_delta": args.max_bpc_delta,
            "min_gzip_ratio": args.min_gzip_ratio,
            "min_unique_5gram_ratio": args.min_unique_5gram_ratio,
            "max_flip_fp": args.max_flip_fp,
            "seed": args.seed,
        },
        "metrics": metrics,
        "fixtures": fixtures,
        "checks": gate.checks,
        "failures": gate.failures,
    }
    if args.json_out:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
            with open(args.json_out, "w", encoding="utf-8") as handle:
                json.dump(result, handle, sort_keys=True, separators=(",", ":"),
                          allow_nan=False)
                handle.write("\n")
        except (OSError, ValueError) as exc:
            print("gate-ag ERROR: cannot write %s: %s" % (args.json_out, exc),
                  file=sys.stderr)
            return 2

    if passed:
        print("gate-ag PASS: evicted_recall=%.3f resident_recall=%.3f "
              "depth_gap=%.2fpp disk_reads=%s kv_ratio=%.3f bpc_delta=%+.4f "
              "max_bn2=%.4f needles=%s" % (
                  float(metrics.get("evicted_paged_recall", float("nan"))),
                  float(metrics.get("resident_recall", float("nan"))),
                  float(metrics.get("depth_gap_pp", float("nan"))),
                  metrics.get("disk_reads"),
                  float(metrics.get("kv_bytes_ratio", float("nan"))),
                  float(metrics.get("heldout_bpc_delta", float("nan"))),
                  float(metrics.get("max_bn2", float("nan"))),
                  metrics.get("needles")))
        return 0
    for failure in gate.failures:
        print("gate-ag FAIL: " + failure, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
