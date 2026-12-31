#!/usr/bin/env python3
"""Measure ingest throughput (bytes/s and records/s) per adapter on this box.

Builds a tiny C harness against src/wubu_ingest.c for the local adapters
(text, csv, jsonl, html) and times the Python schema/stream path for the
Parquet multimodal adapter.  Prints a JSON report and a small table.

Usage: python3 scripts/wubu_ingest_bench.py [--mb 8] [--parquet-rows 64]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(REPO_ROOT, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

C_HARNESS = r'''
#define _POSIX_C_SOURCE 200809L
#include "wubu_ingest.h"
#include <stdio.h>
#include <string.h>
#include <time.h>

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void bench(const char *label, WuBuIngestSource *src)
{
    if (!src) return;
    WuBuIngestRecord rec;
    unsigned long long records = 0, bytes = 0;
    double t0 = now_s();
    while (wubu_ingest_source_next(src, &rec) == 1) {
        records++;
        bytes += rec.payload_len;
        wubu_ingest_record_free(&rec);
    }
    double dt = now_s() - t0;
    printf("%s\t%llu\t%llu\t%.6f\n", label, records, bytes, dt);
    wubu_ingest_source_close(src);
}

int main(int argc, char **argv)
{
    if (argc < 6) return 2;
    WuBuIngestConfig cfg;
    wubu_ingest_config_init(&cfg);
    bench("text",  wubu_ingest_source_text_open(argv[1], &cfg));
    bench("csv",   wubu_ingest_source_csv_open(argv[2], ',', 1, &cfg));
    bench("jsonl", wubu_ingest_source_jsonl_open(argv[3], &cfg));
    bench("html",  wubu_ingest_source_html_open(argv[4], &cfg));
    (void)argv[5];
    return 0;
}
'''


def write_corpus(directory: str, mb: int) -> dict:
    target = max(1, mb) * 1024 * 1024
    paths = {k: os.path.join(directory, f"corpus.{k}") for k in
             ("txt", "csv", "jsonl", "html")}
    with open(paths["txt"], "w", encoding="utf-8") as fh:
        line = "WuBu ingest benchmark sentence about rivers mountains and math.\n"
        while fh.tell() < target:
            fh.write(line)
    with open(paths["csv"], "w", encoding="utf-8") as fh:
        fh.write("id,text,label\n")
        i = 0
        while fh.tell() < target:
            fh.write(f"{i},sample row number {i} with words,pos\n")
            i += 1
    with open(paths["jsonl"], "w", encoding="utf-8") as fh:
        i = 0
        while fh.tell() < target:
            fh.write(json.dumps({"text": f"sentence {i} with content", "id": i}) + "\n")
            i += 1
    with open(paths["html"], "w", encoding="utf-8") as fh:
        while fh.tell() < target:
            fh.write("<html><body><p>benchmark paragraph with <b>tags</b>."
                     "</p><script>x=1;</script></body></html>\n")
    return paths


def run_c_bench(paths: dict, tmpdir: str) -> list:
    harness = os.path.join(tmpdir, "bench.c")
    binary = os.path.join(tmpdir, "bench")
    with open(harness, "w", encoding="utf-8") as fh:
        fh.write(C_HARNESS)
    cmd = ["cc", "-std=c11", "-O2", "-I" + os.path.join(REPO_ROOT, "include"),
           os.path.join(REPO_ROOT, "src", "wubu_ingest.c"), harness,
           "-lpthread", "-lm", "-o", binary]
    subprocess.run(cmd, check=True)
    out = subprocess.run(
        [binary, paths["txt"], paths["csv"], paths["jsonl"], paths["html"], "1"],
        check=True, capture_output=True, text=True).stdout
    rows = []
    for line in out.strip().splitlines():
        adapter, records, nbytes, dt = line.split("\t")
        records = int(records)
        nbytes = int(nbytes)
        dt = float(dt)
        rows.append({
            "adapter": adapter,
            "records": records,
            "bytes": nbytes,
            "seconds": round(dt, 6),
            "records_per_s": round(records / dt, 1) if dt > 0 else 0.0,
            "bytes_per_s": round(nbytes / dt, 1) if dt > 0 else 0.0,
        })
    return rows


def run_parquet_bench(rows: int) -> dict:
    import hf_omni_catalog as catalog
    import stream_omni_parquet as omni
    cfg = catalog.StreamConfig(page_size=rows, queue_depth=2, workers=2,
                               max_retries=1, timeout_s=5.0).validate()
    # Deterministic synthetic multimodal rows through the real decode path.
    images = omni._synthetic_rows(rows)
    total_bytes = 0
    t0 = time.perf_counter()
    emitted = 0
    for row in images:
        frames, code = omni.decode_omni_row(row, cfg)
        if code == catalog.ERR_OK:
            emitted += 1
            total_bytes += sum(len(f[1]) for f in frames)
    dt = time.perf_counter() - t0
    return {
        "adapter": "parquet-stream",
        "records": emitted,
        "bytes": total_bytes,
        "seconds": round(dt, 6),
        "records_per_s": round(emitted / dt, 1) if dt > 0 else 0.0,
        "bytes_per_s": round(total_bytes / dt, 1) if dt > 0 else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mb", type=int, default=8)
    ap.add_argument("--parquet-rows", type=int, default=64)
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)
    started = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        paths = write_corpus(tmp, args.mb)
        results = run_c_bench(paths, tmp)
    results.append(run_parquet_bench(args.parquet_rows))
    report = {"schema": "wubu.ingest.bench", "corpus_mb": args.mb,
              "results": results,
              "elapsed_s": round(time.perf_counter() - started, 2)}
    print(f"{'adapter':<16}{'records':>10}{'bytes':>12}{'rec/s':>12}{'bytes/s':>14}")
    for row in results:
        print(f"{row['adapter']:<16}{row['records']:>10}{row['bytes']:>12}"
              f"{row['records_per_s']:>12.0f}{row['bytes_per_s']:>14.0f}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
