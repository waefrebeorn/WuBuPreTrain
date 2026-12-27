#!/usr/bin/env python3
"""Gate AL unmodified third-party harness adapter for a .wubu checkpoint.

Speaks the standard lm-evaluation-harness LM protocol (loglikelihood, rolling
loglikelihood, generate_until) directly over the existing
``wubu_fast --eval-logprobs --stdin-jsonl`` and greedy generation CLI.  No
custom quiz wrapper is involved: external critics point their own harness at a
``.wubu`` checkpoint and receive byte-exact model log-probabilities.

Public entry points:
  * ``--self-test``      protocol round-trip against a real checkpoint
  * ``--serve-jsonl``    stdin/stdout JSONL protocol for any harness
  * ``--run-lm-eval``    run lm-evaluation-harness if installed
  * ``--print-command``  print the pinned-seed one-command invocation map
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile

SCHEMA = "wubu.external_adapter/1"


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) \
        and math.isfinite(float(value))


class WubuAdapter:
    """Minimal byte-level LM adapter backed by the WuBu CLI."""

    def __init__(self, binary: str, checkpoint: str, seed: int = 42,
                 max_gen_tokens: int = 32, timeout: int = 120):
        self.binary = binary
        self.checkpoint = checkpoint
        self.seed = seed
        self.max_gen_tokens = max_gen_tokens
        self.timeout = timeout
        self.calls = 0

    def batch_loglikelihood(self, pairs):
        if not pairs:
            return []
        lines = [json.dumps({"prompt": p, "continuation": c}, ensure_ascii=False)
                 for p, c in pairs]
        env = dict(os.environ)
        env.setdefault("WUBU_ADAPTER_SEED", str(self.seed))
        proc = subprocess.run(
            [self.binary, "--eval-logprobs", self.checkpoint, "--stdin-jsonl"],
            input="\n".join(lines) + "\n", capture_output=True, text=True,
            timeout=self.timeout, env=env)
        if proc.returncode != 0:
            raise RuntimeError("wubu --eval-logprobs failed: " +
                               (proc.stderr or "")[-400:])
        out = []
        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                doc = json.loads(line)
            except ValueError:
                continue
            if not isinstance(doc, dict) or "sum_logp" not in doc:
                continue
            out.append((float(doc["sum_logp"]), bool(doc.get("is_greedy", False))))
            self.calls += 1
        if len(out) != len(pairs):
            raise RuntimeError("adapter got %d/%d logprob responses" %
                               (len(out), len(pairs)))
        return out

    def loglikelihood(self, requests):
        return self.batch_loglikelihood(list(requests))

    def loglikelihood_rolling(self, requests):
        pairs = [("", str(request)) for request in requests]
        return self.batch_loglikelihood(pairs)

    def generate_until(self, requests):
        results = []
        for request in requests:
            if isinstance(request, dict):
                context = str(request.get("context", ""))
                kwargs = dict(request.get("kwargs", {}) or {})
            else:
                context, kwargs = request[0], (request[1] if len(request) > 1 else {})
            tokens = int(kwargs.get("max_gen_toks", self.max_gen_tokens))
            until = kwargs.get("until", [])
            if isinstance(until, str):
                until = [until]
            proc = subprocess.run(
                [self.binary, "--load", self.checkpoint, "--prompt", context,
                 "--tokens", str(tokens), "--temp", "0.0", "--top-p", "1.0",
                 "--seed", str(self.seed)],
                capture_output=True, timeout=self.timeout)
            if proc.returncode != 0:
                err = proc.stderr.decode("utf-8", "replace") if proc.stderr else ""
                raise RuntimeError("wubu generation failed: " + err[-400:])
            text = proc.stdout.decode("utf-8", "replace")
            if text.endswith("\n"):
                text = text[:-1]
            if text.startswith(context):
                text = text[len(context):]
            for stop in until:
                if stop and stop in text:
                    text = text.split(stop, 1)[0]
            results.append(text)
            self.calls += 1
        return results


def _make_lm_eval_class(adapter):
    """Build an lm_eval.api.model.LM subclass when lm_eval is installed."""
    from lm_eval.api.model import LM  # type: ignore

    class WubuLMEval(LM):
        def __init__(self):
            super().__init__()
            self._adapter = adapter

        def loglikelihood(self, requests):
            return self._adapter.loglikelihood(
                [(r.args[0], r.args[1]) for r in requests])

        def loglikelihood_rolling(self, requests):
            return self._adapter.loglikelihood_rolling([r.args[0] for r in requests])

        def generate_until(self, requests):
            payload = [(r.args[0], r.args[1] if len(r.args) > 1 else {})
                       for r in requests]
            return self._adapter.generate_until(payload)

    return WubuLMEval()


def _self_test(adapter: WubuAdapter) -> dict:
    pairs = [("The river is", " wide"), ("2+5=", "7")]
    ll = adapter.batch_loglikelihood(pairs)
    if len(ll) != 2 or not all(_finite(v) and v <= 1e-6 for v, _g in ll):
        return {"ok": False, "reason": "invalid loglikelihood result", "ll": ll}
    gen = adapter.generate_until([("The river is", {"max_gen_toks": 8})])
    if len(gen) != 1 or not isinstance(gen[0], str):
        return {"ok": False, "reason": "invalid generate_until result"}
    repeat = adapter.batch_loglikelihood(pairs)
    return {
        "ok": bool(repeat == ll and all(isinstance(g, bool) for _v, g in ll)),
        "loglikelihood": [round(v, 6) for v, _g in ll],
        "is_greedy": [g for _v, g in ll],
        "generation_len": len(gen[0]),
        "deterministic": repeat == ll,
    }


def _serve_jsonl(adapter: WubuAdapter) -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            print(json.dumps({"error": "bad json"}))
            continue
        op = req.get("op", "loglikelihood")
        if op == "loglikelihood":
            val = adapter.batch_loglikelihood(
                [(req.get("prompt", ""), req.get("continuation", ""))])
            print(json.dumps({"sum_logp": val[0][0],
                              "is_greedy": val[0][1]}))
        elif op == "generate":
            out = adapter.generate_until([(req.get("prompt", ""),
                                           {"max_gen_toks":
                                            int(req.get("tokens", 16))})])
            print(json.dumps({"text": out[0]}))
        else:
            print(json.dumps({"error": "unknown op"}))
        sys.stdout.flush()
    return 0


def _run_lm_eval(args, adapter: WubuAdapter) -> int:
    try:
        import lm_eval  # type: ignore
    except Exception as exc:  # pragma: no cover - optional dependency
        sys.stderr.write("lm_eval not installed: %s\n" % exc)
        return 2
    lm = _make_lm_eval_class(adapter)
    tasks = args.tasks if args.tasks else "hellaswag"
    results = lm_eval.simple_evaluate(
        model=lm, tasks=tasks.split(","), num_fewshot=args.num_fewshot,
        limit=args.limit if args.limit > 0 else None,
        seed=args.seed, random_seed=args.seed,
    )
    print(json.dumps({"schema": SCHEMA, "benchmark": "lm-evaluation-harness",
                      "tasks": tasks, "seed": args.seed,
                      "results": results.get("results", results)},
                     sort_keys=True, default=str))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="WuBu external harness adapter")
    parser.add_argument("--binary", default="./wubu_fast")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-gen-tokens", type=int, default=32)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--serve-jsonl", action="store_true")
    parser.add_argument("--run-lm-eval", action="store_true")
    parser.add_argument("--tasks", default="")
    parser.add_argument("--num-fewshot", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--print-command", action="store_true")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args(argv)

    if args.print_command:
        cmd = ("python3 scripts/wubu_external_harness_adapter.py "
               "--binary %s --checkpoint %s --seed %d --run-lm-eval "
               "--tasks <comma,separated,tasks>" %
               (args.binary, args.checkpoint or "<ckpt.wubu>", args.seed))
        print(cmd)
        return 0

    if not args.checkpoint or not os.path.isfile(args.checkpoint):
        sys.stderr.write("ERROR: --checkpoint <ckpt.wubu> is required\n")
        return 2
    if not os.path.isfile(args.binary) or not os.access(args.binary, os.X_OK):
        sys.stderr.write("ERROR: --binary %s not executable\n" % args.binary)
        return 2

    adapter = WubuAdapter(args.binary, args.checkpoint, args.seed,
                          args.max_gen_tokens)
    if args.self_test:
        result = _self_test(adapter)
        result["schema"] = SCHEMA
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as handle:
                json.dump(result, handle, sort_keys=True, indent=2)
                handle.write("\n")
        print(json.dumps(result, sort_keys=True))
        return 0 if result.get("ok") else 1
    if args.serve_jsonl:
        return _serve_jsonl(adapter)
    if args.run_lm_eval:
        return _run_lm_eval(args, adapter)
    result = _self_test(adapter)
    result["schema"] = SCHEMA
    print(json.dumps(result, sort_keys=True))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
