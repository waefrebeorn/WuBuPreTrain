#!/usr/bin/env bash
# Compile every public include/wubu_*.h together in one C11 translation unit.
# Guards against cross-header enum collisions and macro clashes.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
TU="$TMP/all_headers.c"
{
  echo '/* generated: all public WuBu headers in one TU */'
  for h in include/wubu_*.h; do
    echo "#include \"$(basename "$h")\""
  done
  echo 'int main(void) { return 0; }'
} > "$TU"

${CC:-gcc} -std=c11 -Wall -Wextra -Werror -Iinclude -fsyntax-only "$TU"
echo "[PASS] all public wubu_*.h headers compile together in a single C11 TU"
