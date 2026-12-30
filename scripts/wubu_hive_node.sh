#!/usr/bin/env bash
# WuBuHive node loop -- the one command both machines run.
#
#   bash scripts/wubu_hive_node.sh --node NAME [--repo OWNER/REPO] [--once]
#
# Every cycle: pull main and rebuild wubu_fast, score every peer checkpoint on
# the union of all validation sets, merge compatible peers, continue training
# the best checkpoint on the daemon's streaming Parquet mix with a per-node
# data offset and a RAM-resident replay store, then publish peers/NAME/wubu.wubu
# plus manifest.json after a verified BPC improvement.
set -euo pipefail

REPO_DIR="${WUBU_REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
REPO="${WUBU_HF_REPO:-}"
if [ -z "$REPO" ] && [ -r "$REPO_DIR/config/hive_hub_repo" ]; then
  REPO="$(tr -d '[:space:]' < "$REPO_DIR/config/hive_hub_repo")"
fi
NODE=""
ONCE=0
INTERVAL="${WUBU_HIVE_INTERVAL:-30}"
SKIP_PULL="${WUBU_HIVE_SKIP_PULL:-0}"
SKIP_BUILD="${WUBU_HIVE_SKIP_BUILD:-0}"
PASSTHRU=()

usage() {
  cat <<USAGE
Usage: bash scripts/wubu_hive_node.sh --node NAME [--repo OWNER/REPO] [--once]

Options handled by this wrapper:
  --node NAME        node name (published under peers/NAME/)        [required]
  --repo OWNER/REPO  Hugging Face repo acting as the hive hub       [${REPO:-unset}]
  --once             run a single cycle and exit
  --interval SEC     sleep between cycles                           [30]
  --no-pull          skip git pull main
  --no-build         skip make wubu-fast
  --local-dir DIR    local directory in place of Hugging Face (tests)
  -h, --help         show this help

Every other flag is forwarded to scripts/wubu_hive_node.py
(--no-train, --no-publish, --steps, --gpu-backend, --min-bpc-delta, ...).
USAGE
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --node)      NODE="${2:-}"; shift 2 ;;
    --repo)      REPO="${2:-}"; shift 2 ;;
    --once)      ONCE=1; shift ;;
    --interval)  INTERVAL="${2:-30}"; shift 2 ;;
    --no-pull)   SKIP_PULL=1; shift ;;
    --no-build)  SKIP_BUILD=1; shift ;;
    -h|--help)   usage; exit 0 ;;
    *)           PASSTHRU+=("$1"); shift ;;
  esac
done

if [ -z "$NODE" ]; then
  echo "[hive] --node NAME is required" >&2
  usage >&2
  exit 2
fi

cd "$REPO_DIR"
mkdir -p checkpoints/hive

pull_main() {
  if [ "$SKIP_PULL" = "1" ]; then return 0; fi
  if [ -d "$REPO_DIR/.git" ]; then
    git fetch origin main >/dev/null 2>&1 || return 0
    if ! git pull --ff-only origin main >/dev/null 2>&1; then
      echo "[hive] pull skipped (local tree diverged from main)" >&2
    fi
  fi
}

build_node() {
  if [ "$SKIP_BUILD" = "1" ]; then return 0; fi
  local jobs="${WUBU_HIVE_BUILD_JOBS:-$( (nproc 2>/dev/null || echo 2) )}"
  make -j"$jobs" wubu-fast wubu_aether_outer
}

while true; do
  pull_main
  build_node
  python3 "$REPO_DIR/scripts/wubu_hive_node.py" \
    --node "$NODE" --repo "$REPO" "${PASSTHRU[@]}"
  if [ "$ONCE" = "1" ]; then
    break
  fi
  sleep "$INTERVAL"
done