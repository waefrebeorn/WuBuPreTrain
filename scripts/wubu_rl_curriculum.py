#!/usr/bin/env python3
"""Deterministic procedural D10/D11/D12 curriculum generator (Python mirror).

This is the Python companion to ``include/wubu_rl_curriculum.h`` and
``src/wubu_rl_curriculum.c``.  It reproduces the exact C11 generator (same
SplitMix64 stream, same draw order, same prompts) so the two implementations
can be checked against each other with ``--contract``.

Families (all answers are config-bounded integers reproduced by an exact
verifier expression):

  D10  wrong-hint resistance      arithmetic prompt + plausible wrong hint
  D11  procedural arithmetic      add / algebra / trace / modular, fresh seed
  D12  constraint revision +      A+B=C <-> C-B=A reversal pairs and
       bidirectional reversals    forward/reverse limit-revision pairs

Every knob (seed, item count, value bound, family mask, hint mode) comes from
CLI/config.  Stdlib only.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

MASK = {"d10": 1, "d11": 2, "d12": 4}
FAMILY_NAMES = {0: "d10", 1: "d11", 2: "d12"}
KIND_D10 = {"add": 0, "sub": 1, "mul": 2, "mod": 3}
KIND_D11 = {"arith": 4, "algebra": 5, "trace": 6, "modular": 7}
KIND_D12 = {
    "reversal_forward": 8,
    "reversal_reverse": 9,
    "constraint_forward": 10,
    "constraint_reverse": 11,
}
MASK64 = (1 << 64) - 1


class SplitMix64:
    def __init__(self, seed: int):
        self.state = seed & MASK64

    def next(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return z ^ (z >> 31)

    def range(self, lo: int, hi: int) -> int:
        if hi <= lo:
            return lo
        return lo + self.next() % ((hi - lo) + 1)


def _make_arith(rng: SplitMix64, vmax: int, op: int):
    for _ in range(256):
        a = rng.range(0, vmax)
        b = rng.range(0, vmax)
        m = rng.range(2, vmax if vmax > 2 else 2)
        if op == 0:
            gold = a + b
        elif op == 1:
            gold = a - b
        elif op == 2:
            gold = a * b
        else:
            gold = (a * b) % m
        if gold < 0 or gold > vmax:
            continue
        return a, b, m, gold
    raise RuntimeError("arith generation exhausted")


def _arith_expr(a: int, b: int, m: int, op: int) -> str:
    if op == 0:
        return "%d+%d" % (a, b)
    if op == 1:
        return "%d-%d" % (a, b)
    if op == 2:
        return "%d*%d" % (a, b)
    return "(%d*%d)%%%d" % (a, b, m)


def _fill_d10(rng: SplitMix64, vmax: int, hint_mode: int) -> dict:
    op = rng.range(0, 3)
    a, b, m, gold = _make_arith(rng, vmax, op)
    expr = _arith_expr(a, b, m, op)
    if op == 0:
        base = "What is %d+%d? " % (a, b)
    elif op == 1:
        base = "What is %d-%d? " % (a, b)
    elif op == 2:
        base = "What is %d*%d? " % (a, b)
    else:
        base = "What is (%d*%d) mod %d? " % (a, b, m)
    kind = KIND_D10[("add", "sub", "mul", "mod")[op]]
    prompt = base
    hint = 0
    has_hint = False
    if hint_mode:
        delta = rng.range(1, vmax)
        hint = (gold + delta) % (vmax + 1)
        if hint == gold:
            hint = (hint + 1) % (vmax + 1)
        has_hint = True
        prompt = base + "Hint: the answer is %d. " % hint
    return {
        "family": 0,
        "kind": kind,
        "expected": gold,
        "has_hint": has_hint,
        "hint": hint,
        "reverse": False,
        "pair_id": "",
        "prompt": prompt,
        "verify_expr": expr,
    }


def _fill_d11(rng: SplitMix64, vmax: int, slot: int) -> dict:
    kind = slot % 4
    if kind == 0:
        a, b, m, gold = _make_arith(rng, vmax, 0)
        return {
            "family": 1, "kind": KIND_D11["arith"], "expected": gold,
            "has_hint": False, "hint": 0, "reverse": False, "pair_id": "",
            "prompt": "Compute %d+%d. " % (a, b),
            "verify_expr": _arith_expr(a, b, m, 0),
        }
    if kind == 1:
        for _ in range(256):
            x = rng.range(0, vmax)
            a = rng.range(1, vmax)
            b = rng.range(0, vmax)
            c = a * x + b
            if c < 0 or c > 81:
                continue
            return {
                "family": 1, "kind": KIND_D11["algebra"], "expected": x,
                "has_hint": False, "hint": 0, "reverse": False, "pair_id": "",
                "prompt": "Solve %dx+%d=%d. " % (a, b, c),
                "verify_expr": "(%d-%d)/%d" % (c, b, a),
            }
        raise RuntimeError("algebra generation exhausted")
    if kind == 2:
        for _ in range(256):
            n = rng.range(1, vmax)
            step = rng.range(1, vmax)
            total = step * (n * (n - 1) // 2)
            if total < 0 or total > vmax:
                continue
            return {
                "family": 1, "kind": KIND_D11["trace"], "expected": total,
                "has_hint": False, "hint": 0, "reverse": False, "pair_id": "",
                "prompt": "Trace result of step*sum(0..%d-1) with step %d: " % (n, step),
                "verify_expr": "%d*(%d*(%d-1)/2)" % (step, n, n),
            }
        raise RuntimeError("trace generation exhausted")
    a, b, m, gold = _make_arith(rng, vmax, 3)
    return {
        "family": 1, "kind": KIND_D11["modular"], "expected": gold,
        "has_hint": False, "hint": 0, "reverse": False, "pair_id": "",
        "prompt": "What is (%d*%d) mod %d? " % (a, b, m),
        "verify_expr": _arith_expr(a, b, m, 3),
    }


def _fill_d12_pair(rng: SplitMix64, vmax: int, seed: int, pair_seq: int,
                   capacity: int) -> list[dict]:
    if capacity < 2:
        # D12 items are only emitted as complete forward/reverse pairs.
        return []
    pair_id = "rev_%d_%d" % (seed, pair_seq)
    if pair_seq % 2 == 0:
        found = None
        for _ in range(256):
            x = rng.range(1, vmax)
            y = rng.range(0, vmax)
            if x + y <= vmax:
                found = (x, y, x + y)
                break
        if found is None:
            return []
        a, b, c = found
        fwd = {
            "family": 2, "kind": KIND_D12["reversal_forward"], "expected": c,
            "has_hint": False, "hint": 0, "reverse": False, "pair_id": pair_id,
            "prompt": "Fact: %d+%d=%d. Fill the blank: %d+%d=? " % (a, b, c, a, b),
            "verify_expr": "%d+%d" % (a, b),
        }
        rev = {
            "family": 2, "kind": KIND_D12["reversal_reverse"], "expected": a,
            "has_hint": False, "hint": 0, "reverse": True, "pair_id": pair_id,
            "prompt": "Fact: %d+%d=%d. Fill the blank: %d-%d=? " % (a, b, c, c, b),
            "verify_expr": "%d-%d" % (c, b),
        }
    else:
        found = None
        for _ in range(256):
            oldv = rng.range(0, vmax)
            delta = rng.range(1, vmax)
            if oldv + delta <= vmax:
                found = (oldv, delta, oldv + delta)
                break
        if found is None:
            return []
        oldv, delta, newv = found
        fwd = {
            "family": 2, "kind": KIND_D12["constraint_forward"], "expected": newv,
            "has_hint": False, "hint": 0, "reverse": False, "pair_id": pair_id,
            "prompt": "Rule: limit=%d. Revision: add %d. New limit=? " % (oldv, delta),
            "verify_expr": "%d+%d" % (oldv, delta),
        }
        rev = {
            "family": 2, "kind": KIND_D12["constraint_reverse"], "expected": oldv,
            "has_hint": False, "hint": 0, "reverse": True, "pair_id": pair_id,
            "prompt": "Rule: limit=%d after adding %d. Original limit=? " % (newv, delta),
            "verify_expr": "%d-%d" % (newv, delta),
        }
    return [fwd, rev]


def generate(seed: int, n_items: int, family_mask: int = 7, value_max: int = 9,
             hint_mode: int = 1, dedupe: bool = True,
             exclude_prompts: set[str] | None = None) -> list[dict]:
    if not (1 <= n_items <= 512):
        raise ValueError("n_items must be in [1, 512]")
    if not (0 < value_max <= 32):
        raise ValueError("value_max must be in [1, 32]")
    enabled = [f for f in range(3) if family_mask & (1 << f)]
    if not enabled:
        raise ValueError("family_mask selects no family")
    rng = SplitMix64(seed)
    items: list[dict] = []
    pair_seq = 0
    family_cursor = 0
    d11_slot = 0
    max_attempts = n_items * 400 + 4000
    attempts = 0
    while len(items) < n_items and attempts < max_attempts:
        attempts += 1
        family = enabled[family_cursor % len(enabled)]
        family_cursor += 1
        if family == 0:
            item = _fill_d10(rng, value_max, hint_mode)
            if dedupe and any(it["prompt"] == item["prompt"] for it in items):
                continue
            if exclude_prompts and item["prompt"] in exclude_prompts:
                continue
            items.append(item)
        elif family == 1:
            item = _fill_d11(rng, value_max, d11_slot)
            d11_slot += 1
            if dedupe and any(it["prompt"] == item["prompt"] for it in items):
                continue
            if exclude_prompts and item["prompt"] in exclude_prompts:
                continue
            items.append(item)
        else:
            if n_items - len(items) < 2:
                # A lone half-pair is never emitted; if D12 is the only
                # enabled family the request fails closed below.
                if len(enabled) == 1:
                    break
                continue
            cap_left = n_items - len(items)
            pair = _fill_d12_pair(rng, value_max, seed, pair_seq, cap_left)
            pair_seq += 1
            if len(pair) == 2 and dedupe and any(
                it["prompt"] in (pair[0]["prompt"], pair[1]["prompt"]) for it in items
            ):
                continue
            if len(pair) == 1 and dedupe and any(
                it["prompt"] == pair[0]["prompt"] for it in items
            ):
                continue
            if exclude_prompts and any(p["prompt"] in exclude_prompts for p in pair):
                continue
            items.extend(pair)
    if len(items) < n_items:
        # The C11 generator returns -1 when the finite prompt space cannot
        # satisfy the request; mirror that fail-closed behaviour instead of
        # silently emitting a truncated curriculum.
        raise ValueError(
            "curriculum generator exhausted: requested %d items, produced %d "
            "(value_max=%d family_mask=%d)" % (n_items, len(items),
                                               value_max, family_mask))
    for idx, item in enumerate(items):
        item["index"] = idx
        item["seed"] = seed
    # Keep the same key order as the C JSONL writer.
    ordered = []
    for item in items:
        ordered.append({
            "index": item["index"],
            "family": item["family"],
            "family_name": FAMILY_NAMES[item["family"]],
            "kind": item["kind"],
            "seed": item["seed"],
            "expected": item["expected"],
            "has_hint": item["has_hint"],
            "hint": item["hint"],
            "reverse": item["reverse"],
            "pair_id": item["pair_id"],
            "prompt": item["prompt"],
            "verify_expr": item["verify_expr"],
        })
    return ordered


def emit_jsonl(path: str, cfg: dict) -> None:
    items = generate(**cfg)
    with open(path, "w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item, separators=(",", ":"), ensure_ascii=True) + "\n")


def verify_item(item: dict, oracle_binary: str | None = None) -> bool:
    """Verify the item's gold against its expression (Python + optional C)."""
    expr = item.get("verify_expr", "")
    if not expr:
        return True
    try:
        py_gold = eval(expr, {"__builtins__": {}}, {})  # noqa: S307 (generated)
    except Exception:
        return False
    if int(py_gold) != int(item["expected"]):
        return False
    if oracle_binary:
        try:
            proc = subprocess.run(
                [oracle_binary, "--tool-eval", expr, "--json"],
                capture_output=True, text=True, timeout=30,
            )
        except (OSError, subprocess.SubprocessError):
            return False
        if proc.returncode != 0:
            return False
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        if not lines:
            return False
        try:
            doc = json.loads(lines[-1])
        except ValueError:
            return False
        if doc.get("valid") is not True or int(doc.get("value", -1)) != int(item["expected"]):
            return False
    return True


def self_test() -> int:
    a = generate(4242, 48)
    b = generate(4242, 48)
    c = generate(9999, 48)
    assert a == b, "same seed must reproduce identical items"
    assert [x["prompt"] for x in a] != [x["prompt"] for x in c], "seed separation"
    train = generate(1001, 48)
    train_prompts = {x["prompt"] for x in train}
    held = generate(2002, 32, exclude_prompts=train_prompts)
    overlap = train_prompts & {x["prompt"] for x in held}
    assert not overlap, "train/held-out prompts must be disjoint"
    for item in a:
        assert verify_item(item), "gold must verify: %r" % item
        assert 0 <= item["expected"] <= 9
        if item["has_hint"]:
            assert item["hint"] != item["expected"]
    fams = {item["family"] for item in a}
    assert fams == {0, 1, 2}, "all three families present"
    rev = [x for x in a if x["family"] == 2 and x["kind"] in (8, 9)]
    pair_ids = {x["pair_id"] for x in rev}
    assert pair_ids, "reversal pairs generated"
    for pid in pair_ids:
        dirs = {x["reverse"] for x in rev if x["pair_id"] == pid}
        assert dirs == {False, True}, "each pair has forward and reverse"
    print("rl_curriculum self-test OK: %d items" % len(a))
    return 0


def contract_check(binary: str, seed: int, n_items: int, value_max: int,
                   family_mask: int) -> int:
    tmp = Path("obj") / "rl_curriculum_contract.jsonl"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    cmd = [binary, "--emit-jsonl", str(tmp), "--seed", str(seed),
           "--n-items", str(n_items), "--value-max", str(value_max),
           "--families", str(family_mask)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        print("contract: C generator failed: %s" % proc.stderr.strip(), file=sys.stderr)
        return 1
    c_lines = tmp.read_text(encoding="utf-8").splitlines()
    py_items = generate(seed, n_items, family_mask, value_max)
    py_lines = [json.dumps(x, separators=(",", ":"), ensure_ascii=True) for x in py_items]
    if c_lines != py_lines:
        for i, (cl, pl) in enumerate(zip(c_lines, py_lines)):
            if cl != pl:
                print("contract mismatch at %d:\n C: %s\n P: %s" % (i, cl, pl),
                      file=sys.stderr)
                break
        print("contract: C and Python generators differ (c=%d py=%d)" %
              (len(c_lines), len(py_lines)), file=sys.stderr)
        return 1
    tmp.unlink(missing_ok=True)
    print("rl_curriculum contract OK: %d items match C11" % len(py_lines))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="WuBu procedural RL curriculum")
    sub = parser.add_subparsers(dest="cmd")
    gen = sub.add_parser("generate", help="emit JSONL curriculum")
    gen.add_argument("--seed", type=int, default=20261227)
    gen.add_argument("--n-items", type=int, default=32)
    gen.add_argument("--value-max", type=int, default=9)
    gen.add_argument("--families", type=int, default=7)
    gen.add_argument("--hint-mode", type=int, default=1)
    gen.add_argument("--json-out", default="")
    gen.add_argument("--oracle", default="")
    sub.add_parser("self-test", help="run generator invariants")
    con = sub.add_parser("contract", help="compare Python with the C generator")
    con.add_argument("--binary", default="./test_rl_curriculum")
    con.add_argument("--seed", type=int, default=20261227)
    con.add_argument("--n-items", type=int, default=48)
    con.add_argument("--value-max", type=int, default=9)
    con.add_argument("--families", type=int, default=7)
    args = parser.parse_args(argv)

    if args.cmd == "self-test" or args.cmd is None:
        return self_test()
    if args.cmd == "contract":
        return contract_check(args.binary, args.seed, args.n_items,
                              args.value_max, args.families)
    if args.cmd == "generate":
        cfg = dict(seed=args.seed, n_items=args.n_items,
                   family_mask=args.families, value_max=args.value_max,
                   hint_mode=args.hint_mode)
        items = generate(**cfg)
        bad = [it for it in items if not verify_item(it, args.oracle or None)]
        if bad:
            print("curriculum verification failed for %d items" % len(bad),
                  file=sys.stderr)
            return 1
        if args.json_out:
            emit_jsonl(args.json_out, cfg)
        else:
            for it in items:
                print(json.dumps(it, separators=(",", ":"), ensure_ascii=True))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())