#!/usr/bin/env bash
# Strict checkpoint-compatibility check for the tip wubu_fast binary.
#
# A checkpoint is compatible only when wubu_fast loads every expected tensor,
# newly initializes none, and skips none.  A bare `--eval` exit status is not
# enough: the loader returns 0 even when tensors are partially loaded or
# freshly initialized, so every load log is passed through the fail-closed
# predicate.  Prints one `ckpt_load:<basename>` line per failing checkpoint and
# exits non-zero when any checkpoint fails.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${WUBU_FAST_BIN:-$ROOT/wubu_fast}"
PRED="$ROOT/scripts/wubu_ckpt_load_predicate.py"

if [ ! -x "$BIN" ]; then
  echo "ckpt_load:missing_binary"
  exit 1
fi
if [ ! -f "$PRED" ]; then
  echo "ckpt_load:missing_predicate"
  exit 1
fi

rc=0
for ckpt in "$@"; do
  [ -f "$ckpt" ] || continue
  out="$(timeout 120 "$BIN" --eval "$ckpt" 2>&1)" || {
    echo "ckpt_load:$(basename "$ckpt")"
    rc=1
    continue
  }
  if ! printf '%s\n' "$out" | python3 "$PRED" - >/dev/null 2>&1; then
    echo "ckpt_load:$(basename "$ckpt")"
    rc=1
  fi
done
exit "$rc"
