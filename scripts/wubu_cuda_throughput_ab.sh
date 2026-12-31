#!/usr/bin/env bash
# Matched A/B throughput harness for the batched CUDA trainer.
#
# The 52.3x figure once quoted in docs was measured on a build that is no
# longer in the tree, so it cannot be compared against a fresh run.  This
# harness measures both revisions in the same session on the same GPU and the
# same checkpoint:
#
#   * base revision: defaults to the commit before batched windows (925b451^)
#   * head revision: defaults to the current checkout
#
# Both trees are extracted with `git archive` into a temp dir (the working
# tree is never switched or modified), built with their own committed
# `scripts/wubu_cuda_probe.sh`, and run with identical checkpoint, batch,
# warmup and timed step settings.  It reports checkpoint sha256, both source
# commits, the batch, warmup, step counts and median tok/s per build.
#
# Usage:
#   WUBU_PROBE_CKPT=/path/to/model.wubu ./scripts/wubu_cuda_throughput_ab.sh
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CKPT="${WUBU_PROBE_CKPT:-}"
BASE_REV="${WUBU_AB_BASE_REV:-925b451^}"
HEAD_REV="${WUBU_AB_HEAD_REV:-HEAD}"
REPEATS="${WUBU_AB_REPEATS:-3}"
SEED_NOTE="${WUBU_AB_SEED:-deterministic-probe-tokens}"

fail() { echo "[throughput-ab] ERROR: $*" >&2; exit 1; }

[ -n "$CKPT" ] || fail "set WUBU_PROBE_CKPT to the checkpoint to benchmark"
[ -f "$CKPT" ] || fail "checkpoint not found: $CKPT"
COOKED_CKPT="$(cd "$(dirname "$CKPT")" && pwd)/$(basename "$CKPT")"
CKPT_SHA="$(sha256sum "$COOKED_CKPT" | awk '{print $1}')"
BASE_SHA="$(git rev-parse "$BASE_REV")" || fail "cannot resolve base revision $BASE_REV"
HEAD_SHA="$(git rev-parse "$HEAD_REV")" || fail "cannot resolve head revision $HEAD_REV"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/wubu_throughput_ab.XXXXXX")"
cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT

extract_rev() {
  local sha="$1" dest="$2"
  mkdir -p "$dest"
  git archive "$sha" | tar -x -C "$dest"
}

# WUBU_PROBE_MIN_TOK_S=0 disables the per-run threshold here so both builds
# always report their measurement; the speedup comparison is made below.
run_probe() {
  local tree="$1" out="$2"
  ( cd "$tree" && WUBU_PROBE_CKPT="$COOKED_CKPT" WUBU_PROBE_MIN_TOK_S=0 \
      bash scripts/wubu_cuda_probe.sh ) >"$out" 2>&1
}

extract_rev "$BASE_SHA" "$WORK/base"
extract_rev "$HEAD_SHA" "$WORK/head"

echo "[throughput-ab] checkpoint=$(basename "$COOKED_CKPT") sha256=$CKPT_SHA"
echo "[throughput-ab] base=$BASE_SHA head=$HEAD_SHA repeats=$REPEATS seed=$SEED_NOTE"
echo "[throughput-ab] batch=16 warmup=1 (probe-internal), identical tokens"

base_logs=()
head_logs=()
for i in $(seq 1 "$REPEATS"); do
  echo "[throughput-ab] base run $i/$REPEATS"
  if ! run_probe "$WORK/base" "$WORK/base_$i.log"; then
    tail -n 20 "$WORK/base_$i.log" >&2
    fail "base probe run $i failed"
  fi
  base_logs+=("$WORK/base_$i.log")
  echo "[throughput-ab] head run $i/$REPEATS"
  if ! run_probe "$WORK/head" "$WORK/head_$i.log"; then
    tail -n 20 "$WORK/head_$i.log" >&2
    fail "head probe run $i failed"
  fi
  head_logs+=("$WORK/head_$i.log")
done

python3 - "$CKPT_SHA" "$BASE_SHA" "$HEAD_SHA" "$SEED_NOTE" \
  "${base_logs[@]}" -- "${head_logs[@]}" <<'PY'
import re
import statistics
import sys

args = sys.argv[1:]
ckpt_sha, base_sha, head_sha, seed_note = args[:4]
rest = args[4:]
split = rest.index("--")
base_logs, head_logs = rest[:split], rest[split + 1:]

line_re = re.compile(
    r"^\[cuda-probe\] real-ckpt batch=(\d+) steps=(\d+) tok_s=([0-9.]+)"
)


def parse(paths):
    tps, steps, batch = [], [], None
    for path in paths:
        text = open(path, encoding="utf-8", errors="replace").read()
        match = None
        for line in text.splitlines():
            m = line_re.match(line.strip())
            if m:
                match = m
        if match is None:
            raise SystemExit(f"[throughput-ab] no real-ckpt tok_s line in {path}")
        batch = int(match.group(1))
        steps.append(int(match.group(2)))
        tps.append(float(match.group(3)))
    return batch, steps, tps


b_batch, b_steps, b_tps = parse(base_logs)
h_batch, h_steps, h_tps = parse(head_logs)
b_med = statistics.median(b_tps)
h_med = statistics.median(h_tps)
speedup = h_med / b_med if b_med > 0 else 0.0

print(f"checkpoint_sha256={ckpt_sha}")
print(f"base_commit={base_sha}")
print(f"head_commit={head_sha}")
print(f"seed={seed_note}")
print(f"base batch={b_batch} steps={b_steps} tok_s={b_tps} median={b_med:.1f}")
print(f"head batch={h_batch} steps={h_steps} tok_s={h_tps} median={h_med:.1f}")
print(f"speedup={speedup:.2f}x (matched checkpoint, batch, warmup, steps)")
PY
