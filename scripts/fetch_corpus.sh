#!/usr/bin/env bash
set -euo pipefail

mkdir -p data

echo "[corpus] 1/4 TinyShakespeare..."
if [ ! -s data/tinyshakespeare.txt ]; then
    curl -sSL --max-time 30 https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o data/tinyshakespeare.txt || true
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

echo "[corpus] 2/4 Plato's Republic (Project Gutenberg #1497)..."
if [ ! -s data/plato_republic.txt ]; then
    if curl -sSL --max-time 30 https://www.gutenberg.org/cache/epub/1497/pg1497.txt -o data/pg1497_raw.txt; then
        strip_gutenberg data/pg1497_raw.txt data/plato_republic.txt
        rm -f data/pg1497_raw.txt
    fi
fi

echo "[corpus] 3/4 Classic Literature (Alice #11 + Frankenstein #84)..."
if [ ! -s data/literature.txt ]; then
    : > data/literature.txt
    if curl -sSL --max-time 30 https://www.gutenberg.org/cache/epub/11/pg11.txt -o data/pg11_raw.txt; then
        strip_gutenberg data/pg11_raw.txt data/pg11_clean.txt
        cat data/pg11_clean.txt >> data/literature.txt
        printf "\n\n" >> data/literature.txt
        rm -f data/pg11_raw.txt data/pg11_clean.txt
    fi
    if curl -sSL --max-time 30 https://www.gutenberg.org/cache/epub/84/pg84.txt -o data/pg84_raw.txt; then
        strip_gutenberg data/pg84_raw.txt data/pg84_clean.txt
        cat data/pg84_clean.txt >> data/literature.txt
        printf "\n\n" >> data/literature.txt
        rm -f data/pg84_raw.txt data/pg84_clean.txt
    fi
fi

echo "[corpus] 4/4 Public C11 & WuBu Math (WuBuPreTrain + clean public WuBuMath/register C11)..."
: > data/wubu_code_math.txt
for f in include/*.h src/*.c README.md GAPS_FIXED.md BENCHMARKS.md; do
    if [ -f "$f" ]; then
        printf "/* === FILE: %s === */\n" "$f" >> data/wubu_code_math.txt
        tr -d '\r' < "$f" >> data/wubu_code_math.txt
        printf "\n\n" >> data/wubu_code_math.txt
    fi
done

# Add clean public WuBuMath & wubu-register-stacking C11 sources (capped at ~1.05 MB total for domain balance)
if [ -d /workspace/wubu-proof/WuBuMath ]; then
    for f in /workspace/wubu-proof/wubu-register-stacking/src/*.h \
             /workspace/wubu-proof/WuBuMath/include/wubu_*.h \
             /workspace/wubu-proof/WuBuMath/src/math/*.c \
             /workspace/wubu-proof/WuBuMath/src/nn/*.c \
             /workspace/wubu-proof/WuBuMath/src/train/*.c; do
        if [ -f "$f" ]; then
            CUR_SZ=$(wc -c < data/wubu_code_math.txt)
            if [ "$CUR_SZ" -ge 1050000 ]; then
                break
            fi
            printf "/* === FILE: %s === */\n" "$(basename "$f")" >> data/wubu_code_math.txt
            tr -d '\r' < "$f" >> data/wubu_code_math.txt
            printf "\n\n" >> data/wubu_code_math.txt
        fi
    done
fi

: > data/wubu_v001_corpus.txt
: > data/wubu_v001_train.txt
: > data/wubu_v001_val.txt
: > data/corpus_manifest.txt

split_domain() {
    local name="$1"
    local src="$2"
    local val_out="$3"
    if [ ! -s "$src" ]; then
        return
    fi
    local total
    total=$(wc -c < "$src")
    local train_bytes=$(( total * 95 / 100 ))
    local val_bytes=$(( total - train_bytes ))
    head -c "$train_bytes" "$src" >> data/wubu_v001_train.txt
    printf "\n\n" >> data/wubu_v001_train.txt
    tail -c "$val_bytes" "$src" > "$val_out"
    cat "$val_out" >> data/wubu_v001_val.txt
    printf "\n\n" >> data/wubu_v001_val.txt
    cat "$src" >> data/wubu_v001_corpus.txt
    printf "\n\n" >> data/wubu_v001_corpus.txt
    local sha
    sha=$(sha256sum "$src" | awk '{print $1}')
    printf "%-18s total=%8d  train=%8d  val=%7d  sha256=%s\n" "$name" "$total" "$train_bytes" "$val_bytes" "$sha" >> data/corpus_manifest.txt
}

split_domain "shakespeare"    data/tinyshakespeare.txt data/val_shakespeare.txt
split_domain "plato_republic" data/plato_republic.txt  data/val_plato.txt
split_domain "literature"     data/literature.txt      data/val_literature.txt
split_domain "wubu_code_math" data/wubu_code_math.txt  data/val_code.txt

TOTAL_BYTES=$(wc -c < data/wubu_v001_corpus.txt)
TRAIN_BYTES=$(wc -c < data/wubu_v001_train.txt)
VAL_BYTES=$(wc -c < data/wubu_v001_val.txt)
CORPUS_SHA=$(sha256sum data/wubu_v001_corpus.txt | awk '{print $1}')
printf "TOTAL              total=%8d  train=%8d  val=%7d  sha256=%s\n" "$TOTAL_BYTES" "$TRAIN_BYTES" "$VAL_BYTES" "$CORPUS_SHA" >> data/corpus_manifest.txt

cat data/corpus_manifest.txt
