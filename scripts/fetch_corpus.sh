#!/usr/bin/env bash
# WuBu corpus fetcher with a unified per-source provenance manifest.
#
# Every source record carries revision, license, byte size, and byte-level
# SHA-256. The manifest is verified after build and can be re-verified at any
# time with --verify-manifest. All thresholds are env/CLI configurable.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CATALOG_PY="$SCRIPT_DIR/hf_omni_catalog.py"

DATA_DIR="${WUBU_DATA_DIR:-data}"
TRAIN_SPLIT_PCT="${WUBU_TRAIN_SPLIT_PCT:-95}"
MAX_CODE_BYTES="${WUBU_CODE_MATH_CAP_BYTES:-1050000}"
CURL_MAX_TIME="${WUBU_CURL_MAX_TIME:-30}"
CORPUS_REVISION="${WUBU_CORPUS_REVISION:-$(git -C "$ROOT_DIR" rev-parse --short=12 HEAD 2>/dev/null || printf 'worktree')}"
CODE_LICENSE="${WUBU_CODE_LICENSE:-unknown-repo-policy}"
MODE="fetch"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --self-test) MODE="self-test"; shift ;;
        --verify-manifest) MODE="verify"; shift ;;
        --data-dir) DATA_DIR="${2:?--data-dir requires a path}"; shift 2 ;;
        --train-split-pct) TRAIN_SPLIT_PCT="${2:?--train-split-pct requires a value}"; shift 2 ;;
        --max-code-bytes) MAX_CODE_BYTES="${2:?--max-code-bytes requires a value}"; shift 2 ;;
        --curl-max-time) CURL_MAX_TIME="${2:?--curl-max-time requires a value}"; shift 2 ;;
        --help|-h)
            printf 'usage: %s [--self-test] [--verify-manifest] [--data-dir DIR]\n' "$0"
            exit 0
            ;;
        *)
            echo "[corpus] ERR_INVALID_CONFIG: unknown argument $1" >&2
            exit 2
            ;;
    esac
done

validate_int() {
    local name="$1" value="$2" lo="$3" hi="$4"
    case "$value" in
        ''|*[!0-9]*)
            echo "[corpus] $name must be an integer in $lo..$hi" >&2
            return 1
            ;;
    esac
    if [ "$value" -lt "$lo" ] || [ "$value" -gt "$hi" ]; then
        echo "[corpus] $name out of range $lo..$hi" >&2
        return 1
    fi
}

validate_int train_split_pct "$TRAIN_SPLIT_PCT" 1 100 || exit 2
validate_int max_code_bytes "$MAX_CODE_BYTES" 1 1073741824 || exit 2
validate_int curl_max_time "$CURL_MAX_TIME" 1 600 || exit 2

verify_manifest() {
    python3 "$CATALOG_PY" --verify-corpus-manifest "$DATA_DIR"
}

if [ "$MODE" = "verify" ]; then
    verify_manifest
    exit $?
fi

strip_gutenberg() {
    local infile="$1"
    local outfile="$2"
    awk '
        BEGIN { started = 0 }
        index($0, "*** START OF THE PROJECT GUTENBERG EBOOK") > 0 { started = 1; next }
        index($0, "*** END OF THE PROJECT GUTENBERG EBOOK") > 0   { started = 0; exit }
        started { gsub(/\r/, ""); print }
    ' "$infile" > "$outfile"
    if [ ! -s "$outfile" ] && [ -s "$infile" ]; then
        tr -d '\r' < "$infile" > "$outfile"
    fi
}

detect_repo_license() {
    local candidate
    for candidate in "$ROOT_DIR/LICENSE" "$ROOT_DIR/LICENSE.md" "$ROOT_DIR/COPYING"; do
        if [ -f "$candidate" ]; then
            head -n 1 "$candidate" | tr -d '\r' | cut -c1-80
            return 0
        fi
    done
    printf '%s' "$CODE_LICENSE"
}

REPO_LICENSE="$(detect_repo_license)"
FETCH_FAILURES=0
CORPUS_ERRORS=0

fetch_file() {
    local url="$1" out="$2"
    if curl -fsSL --max-time "$CURL_MAX_TIME" "$url" -o "$out"; then
        return 0
    fi
    echo "[corpus] ERR_FETCH: $url" >&2
    FETCH_FAILURES=$((FETCH_FAILURES + 1))
    CORPUS_ERRORS=$((CORPUS_ERRORS + 1))
    rm -f "$out"
    return 1
}

append_file_with_cap() {
    local out="$1" src="$2" cap="$3"
    local current size available
    current=$(wc -c < "$out")
    if [ "$current" -ge "$cap" ]; then
        return 1
    fi
    available=$((cap - current))
    size=$(wc -c < "$src")
    if [ "$size" -gt "$available" ]; then
        head -c "$available" "$src" >> "$out"
        return 1
    fi
    cat "$src" >> "$out"
    return 0
}

reset_outputs() {
    : > "$DATA_DIR/wubu_corpus.txt"
    : > "$DATA_DIR/wubu_train.txt"
    : > "$DATA_DIR/wubu_val.txt"
    : > "$DATA_DIR/corpus_manifest.txt"
}

split_domain() {
    local name="$1"
    local src="$2"
    local val_out="$3"
    if [ ! -s "$src" ]; then
        return 0
    fi
    local total train_bytes val_bytes sha
    total=$(wc -c < "$src")
    train_bytes=$(( total * TRAIN_SPLIT_PCT / 100 ))
    val_bytes=$(( total - train_bytes ))
    if [ "$train_bytes" -gt 0 ]; then
        head -c "$train_bytes" "$src" >> "$DATA_DIR/wubu_train.txt"
        printf "\n\n" >> "$DATA_DIR/wubu_train.txt"
    fi
    if [ "$val_bytes" -gt 0 ]; then
        tail -c "$val_bytes" "$src" > "$val_out"
        cat "$val_out" >> "$DATA_DIR/wubu_val.txt"
        printf "\n\n" >> "$DATA_DIR/wubu_val.txt"
    else
        : > "$val_out"
    fi
    cat "$src" >> "$DATA_DIR/wubu_corpus.txt"
    printf "\n\n" >> "$DATA_DIR/wubu_corpus.txt"
    sha=$(sha256sum "$src" | awk '{print $1}')
    printf "%-18s total=%8d  train=%8d  val=%7d  sha256=%s\n" \
        "$name" "$total" "$train_bytes" "$val_bytes" "$sha" >> "$DATA_DIR/corpus_manifest.txt"
}

run_self_test() {
    local tmp rc=0
    tmp="$(mktemp -d "${TMPDIR:-/tmp}/wubu_corpus_selftest.XXXXXX")"
    trap 'rm -rf "$tmp"' EXIT
    DATA_DIR="$tmp"
    reset_outputs

    : > "$DATA_DIR/empty.txt"
    printf 'x' > "$DATA_DIR/singleton.txt"
    printf '1234567' > "$DATA_DIR/unaligned.txt"
    python3 - "$DATA_DIR/normal.txt" <<'PYEOF'
import sys
with open(sys.argv[1], "w", encoding="utf-8") as handle:
    handle.write("wubu hyperbolic corpus sample " * 4)
PYEOF

    split_domain "empty"     "$DATA_DIR/empty.txt"     "$DATA_DIR/val_empty.txt"
    split_domain "singleton" "$DATA_DIR/singleton.txt" "$DATA_DIR/val_singleton.txt"
    split_domain "unaligned" "$DATA_DIR/unaligned.txt" "$DATA_DIR/val_unaligned.txt"
    split_domain "normal"    "$DATA_DIR/normal.txt"    "$DATA_DIR/val_normal.txt"

    if [ -e "$DATA_DIR/val_empty.txt" ]; then
        echo "[corpus-selftest] FAIL: empty source produced split output" >&2
        rc=1
    fi
    if [ "$(wc -c < "$DATA_DIR/val_singleton.txt")" -ne 1 ]; then
        echo "[corpus-selftest] FAIL: singleton val bytes != 1" >&2
        rc=1
    fi
    if [ "$(wc -c < "$DATA_DIR/val_unaligned.txt")" -ne 1 ]; then
        echo "[corpus-selftest] FAIL: unaligned val bytes != 1" >&2
        rc=1
    fi
    if [ "$(wc -c < "$DATA_DIR/wubu_corpus.txt")" -eq 0 ]; then
        echo "[corpus-selftest] FAIL: corpus output empty" >&2
        rc=1
    fi

    : > "$DATA_DIR/capped.txt"
    python3 - "$DATA_DIR/big.txt" <<'PYEOF'
import sys
with open(sys.argv[1], "w", encoding="utf-8") as handle:
    handle.write("abcdefghij" * 10)
PYEOF
    if append_file_with_cap "$DATA_DIR/capped.txt" "$DATA_DIR/big.txt" 40; then
        echo "[corpus-selftest] FAIL: capacity cap did not clip" >&2
        rc=1
    fi
    if [ "$(wc -c < "$DATA_DIR/capped.txt")" -ne 40 ]; then
        echo "[corpus-selftest] FAIL: capacity cap bytes != 40" >&2
        rc=1
    fi

    local spec_args=()
    for spec in \
        "singleton|corpus-text|rev-singleton|public-domain|singleton.txt|https://example.invalid/singleton" \
        "unaligned|corpus-text|rev-unaligned|public-domain|unaligned.txt|https://example.invalid/unaligned" \
        "normal|corpus-text|rev-normal|public-domain|normal.txt|https://example.invalid/normal" \
        "capped|corpus-text|rev-cap|public-domain|capped.txt|https://example.invalid/capped"; do
        spec_args+=(--corpus-source "$spec")
    done
    if ! python3 "$CATALOG_PY" --write-corpus-manifest "$DATA_DIR" \
        --corpus-origin "corpus-selftest" "${spec_args[@]}"; then
        echo "[corpus-selftest] FAIL: manifest write" >&2
        rc=1
    fi
    if ! verify_manifest; then
        echo "[corpus-selftest] FAIL: manifest verify" >&2
        rc=1
    fi
    printf 'tampered' > "$DATA_DIR/normal.txt"
    if verify_manifest >/dev/null 2>&1; then
        echo "[corpus-selftest] FAIL: manifest accepted tampered source" >&2
        rc=1
    fi

    local bad_dir="$tmp/badutf8"
    mkdir -p "$bad_dir"
    python3 - "$bad_dir/malformed.txt" <<'PYEOF'
import sys
with open(sys.argv[1], "wb") as handle:
    handle.write(b"ok \xff\xfe malformed unicode")
PYEOF
    if python3 "$CATALOG_PY" --write-corpus-manifest "$bad_dir" \
        --corpus-origin "corpus-selftest" \
        --corpus-source "malformed|corpus-text|rev-bad|public-domain|malformed.txt|https://example.invalid/bad" \
        >/dev/null 2>"$bad_dir/err.log"; then
        echo "[corpus-selftest] FAIL: malformed Unicode source accepted" >&2
        rc=1
    elif ! grep -q "ERR_INVALID_UTF8" "$bad_dir/err.log"; then
        echo "[corpus-selftest] FAIL: malformed Unicode missing deterministic code" >&2
        rc=1
    fi
    if [ "$rc" -eq 0 ]; then
        echo "[corpus-selftest] PASS (boundary splits + provenance tamper detection)"
    else
        echo "[corpus-selftest] FAILED"
    fi
    exit "$rc"
}

if [ "$MODE" = "self-test" ]; then
    run_self_test
fi

mkdir -p "$DATA_DIR"
START_NS=$(date +%s%N 2>/dev/null || printf '0')

echo "[corpus] 1/4 TinyShakespeare..."
if [ ! -s "$DATA_DIR/tinyshakespeare.txt" ]; then
    if ! fetch_file "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt" \
        "$DATA_DIR/tinyshakespeare.txt"; then
        echo "[corpus] continuing without TinyShakespeare" >&2
    fi
fi

echo "[corpus] 2/4 Plato's Republic (Project Gutenberg #1497)..."
if [ ! -s "$DATA_DIR/plato_republic.txt" ]; then
    if fetch_file "https://www.gutenberg.org/cache/epub/1497/pg1497.txt" \
        "$DATA_DIR/pg1497_raw.txt"; then
        strip_gutenberg "$DATA_DIR/pg1497_raw.txt" "$DATA_DIR/plato_republic.txt"
        rm -f "$DATA_DIR/pg1497_raw.txt"
    fi
fi

echo "[corpus] 3/4 Classic Literature (Alice #11 + Frankenstein #84)..."
if [ ! -s "$DATA_DIR/literature.txt" ]; then
    : > "$DATA_DIR/literature.txt"
    if fetch_file "https://www.gutenberg.org/cache/epub/11/pg11.txt" \
        "$DATA_DIR/pg11_raw.txt"; then
        strip_gutenberg "$DATA_DIR/pg11_raw.txt" "$DATA_DIR/pg11_clean.txt"
        cat "$DATA_DIR/pg11_clean.txt" >> "$DATA_DIR/literature.txt"
        printf "\n\n" >> "$DATA_DIR/literature.txt"
        rm -f "$DATA_DIR/pg11_raw.txt" "$DATA_DIR/pg11_clean.txt"
    fi
    if fetch_file "https://www.gutenberg.org/cache/epub/84/pg84.txt" \
        "$DATA_DIR/pg84_raw.txt"; then
        strip_gutenberg "$DATA_DIR/pg84_raw.txt" "$DATA_DIR/pg84_clean.txt"
        cat "$DATA_DIR/pg84_clean.txt" >> "$DATA_DIR/literature.txt"
        printf "\n\n" >> "$DATA_DIR/literature.txt"
        rm -f "$DATA_DIR/pg84_raw.txt" "$DATA_DIR/pg84_clean.txt"
    fi
fi

echo "[corpus] 4/4 Public C11 & WuBu Math (WuBuPreTrain + clean public WuBuMath/register C11)..."
: > "$DATA_DIR/wubu_code_math.txt"
for f in include/*.h src/*.c README.md GAPS_FIXED.md BENCHMARKS.md; do
    if [ -f "$f" ]; then
        printf "/* === FILE: %s === */\n" "$f" >> "$DATA_DIR/wubu_code_math.txt"
        tr -d '\r' < "$f" >> "$DATA_DIR/wubu_code_math.txt"
        printf "\n\n" >> "$DATA_DIR/wubu_code_math.txt"
    fi
done

if [ -d /workspace/wubu-proof/WuBuMath ]; then
    for f in /workspace/wubu-proof/wubu-register-stacking/src/*.h \
             /workspace/wubu-proof/WuBuMath/include/wubu_*.h \
             /workspace/wubu-proof/WuBuMath/src/math/*.c \
             /workspace/wubu-proof/WuBuMath/src/nn/*.c \
             /workspace/wubu-proof/WuBuMath/src/train/*.c; do
        if [ -f "$f" ]; then
            if [ "$(wc -c < "$DATA_DIR/wubu_code_math.txt")" -ge "$MAX_CODE_BYTES" ]; then
                break
            fi
            printf "/* === FILE: %s === */\n" "$(basename "$f")" >> "$DATA_DIR/wubu_code_math.txt"
            if ! append_file_with_cap "$DATA_DIR/wubu_code_math.txt" "$f" "$MAX_CODE_BYTES"; then
                break
            fi
            printf "\n" >> "$DATA_DIR/wubu_code_math.txt"
        fi
    done
fi

reset_outputs
split_domain "shakespeare"    "$DATA_DIR/tinyshakespeare.txt" "$DATA_DIR/val_shakespeare.txt"
split_domain "plato_republic" "$DATA_DIR/plato_republic.txt"  "$DATA_DIR/val_plato.txt"
split_domain "literature"     "$DATA_DIR/literature.txt"      "$DATA_DIR/val_literature.txt"
split_domain "wubu_code_math" "$DATA_DIR/wubu_code_math.txt"  "$DATA_DIR/val_code.txt"

TOTAL_BYTES=$(wc -c < "$DATA_DIR/wubu_corpus.txt")
TRAIN_BYTES=$(wc -c < "$DATA_DIR/wubu_train.txt")
VAL_BYTES=$(wc -c < "$DATA_DIR/wubu_val.txt")
CORPUS_SHA=$(sha256sum "$DATA_DIR/wubu_corpus.txt" | awk '{print $1}')
printf "TOTAL              total=%8d  train=%8d  val=%7d  sha256=%s\n" \
    "$TOTAL_BYTES" "$TRAIN_BYTES" "$VAL_BYTES" "$CORPUS_SHA" >> "$DATA_DIR/corpus_manifest.txt"

source_args=()
add_source() {
    local source_id="$1" kind="$2" revision="$3" license_name="$4" relpath="$5" url="$6"
    if [ -s "$DATA_DIR/$relpath" ]; then
        source_args+=(--corpus-source "${source_id}|${kind}|${revision}|${license_name}|${relpath}|${url}")
    fi
}
add_source "shakespeare" "corpus-text" "char-rnn:master" "public-domain" \
    "tinyshakespeare.txt" "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
add_source "plato_republic" "corpus-text" "gutenberg:1497" "Project-Gutenberg-Terms" \
    "plato_republic.txt" "https://www.gutenberg.org/cache/epub/1497/pg1497.txt"
add_source "literature" "corpus-text" "gutenberg:11+84" "Project-Gutenberg-Terms" \
    "literature.txt" "https://www.gutenberg.org/cache/epub/11/pg11.txt"
add_source "wubu_code_math" "corpus-code" "$CORPUS_REVISION" "$REPO_LICENSE" \
    "wubu_code_math.txt" "repo:WuBuPreTrain"
add_source "wubu_corpus" "corpus-derived" "$CORPUS_REVISION" "$REPO_LICENSE" \
    "wubu_corpus.txt" "repo:WuBuPreTrain"
add_source "wubu_train" "corpus-derived" "$CORPUS_REVISION" "$REPO_LICENSE" \
    "wubu_train.txt" "repo:WuBuPreTrain"
add_source "wubu_val" "corpus-derived" "$CORPUS_REVISION" "$REPO_LICENSE" \
    "wubu_val.txt" "repo:WuBuPreTrain"

if [ "${#source_args[@]}" -eq 0 ]; then
    echo "[corpus] ERR_PROVENANCE_MISSING: no corpus sources available" >&2
    exit 1
fi

python3 "$CATALOG_PY" --write-corpus-manifest "$DATA_DIR" \
    --corpus-origin "fetch_corpus:${CORPUS_REVISION}" "${source_args[@]}"
if ! verify_manifest; then
    echo "[corpus] ERR_PROVENANCE_VERIFY: manifest verification failed" >&2
    exit 1
fi

END_NS=$(date +%s%N 2>/dev/null || printf '0')
ELAPSED_MS=$(( (END_NS - START_NS) / 1000000 ))
if [ "$ELAPSED_MS" -lt 0 ]; then
    ELAPSED_MS=0
fi
python3 "$CATALOG_PY" --write-corpus-stats "$DATA_DIR" \
    --corpus-origin "fetch_corpus" \
    --corpus-stat "sources=$(( ${#source_args[@]} / 2 ))" \
    --corpus-stat "fetch_failures=${FETCH_FAILURES}" \
    --corpus-stat "errors=${CORPUS_ERRORS}" \
    --corpus-stat "total_bytes=${TOTAL_BYTES}" \
    --corpus-stat "train_bytes=${TRAIN_BYTES}" \
    --corpus-stat "val_bytes=${VAL_BYTES}" \
    --corpus-stat "elapsed_ms=${ELAPSED_MS}"

cat "$DATA_DIR/corpus_manifest.txt"
