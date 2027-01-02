#!/usr/bin/env python3
"""Source gate: CUDA trainer allocation ledger and hop slab sizing."""
from pathlib import Path
import re
import sys

src = Path(__file__).resolve().parents[1] / "src" / "wubu_gpu_kernels.cu"
text = src.read_text(encoding="utf-8", errors="replace")
fails = 0

def check(cond, msg):
    global fails
    print(("PASS" if cond else "FAIL") + ": " + msg)
    if not cond:
        fails += 1

m = re.search(r"void \*allocs\[(\d+)\];", text)
check(m is not None, "allocation ledger declaration exists")
cap = int(m.group(1)) if m else 0
tracks = len(re.findall(r"WUBU_CUDA_TRACK_ALLOC\(allocs, n_alloc,", text))
check(cap >= tracks, f"ledger capacity {cap} covers {tracks} recorded allocations")
check("allocation ledger overflow" in text, "ledger overflow fails closed")
check("token-boundary hop input and gradient" in text, "hop buffers are included in slab size")
check(re.search(r"\+ 2u \* SD\s+/\* token-boundary hop input and gradient \*/", text) is not None,
      "float_elems reserves the two hop buffers")
sys.exit(1 if fails else 0)
