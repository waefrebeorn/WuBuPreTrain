#!/usr/bin/env python3
"""Fail-closed parser for `[wubu_load]` checkpoint tensor lines.

A checkpoint is compatible only when every expected tensor was loaded
(numerator == denominator), nothing was newly initialised, and nothing was
skipped.  A log that merely contains "loaded <n>/<m> tensors, 0 newly
initialized" is NOT enough: it matches partial loads such as 112/114.
"""

from __future__ import annotations

import re
import sys

LOAD_RE = re.compile(
    r"^\[wubu_load\].*?loaded (\d+)/(\d+) tensors, (\d+) newly initialized"
    r"(?:, (\d+) skipped)?\s*$"
)


def evaluate(text: str) -> tuple[bool, str]:
    matches = []
    for line in text.splitlines():
        match = LOAD_RE.match(line)
        if match is not None:
            matches.append(match)
    if not matches:
        return False, "no [wubu_load] tensor line found"
    for match in matches:
        loaded = int(match.group(1))
        total = int(match.group(2))
        newly = int(match.group(3))
        skipped = int(match.group(4) or 0)
        if total <= 0:
            return False, "zero expected tensors"
        if loaded != total:
            return False, f"partial load loaded={loaded}/{total}"
        if newly != 0:
            return False, f"newly_initialized={newly}"
        if skipped != 0:
            return False, f"skipped={skipped}"
    last = matches[-1]
    return True, (
        f"loaded={last.group(1)}/{last.group(2)} newly=0 skipped=0"
    )


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        sys.stderr.write("usage: wubu_ckpt_load_predicate.py <log|->\n")
        return 2
    if argv[1] == "-":
        text = sys.stdin.read()
    else:
        with open(argv[1], encoding="utf-8", errors="replace") as handle:
            text = handle.read()
    ok, message = evaluate(text)
    print(message)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
