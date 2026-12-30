#!/usr/bin/env python3
"""Periodic D10/D11/D12 verifiable curriculum for the live WuBu daemon.

The daemon calls this helper every ``rl_curriculum_every_cycles`` cycles.  It

  1. builds a fresh-seeded procedural curriculum from
     ``scripts/wubu_rl_curriculum.py`` (D10 wrong-hint, D11 procedural
     arithmetic, D12 reversal/constraint pairs) plus the meta-linguistic
     families of ``scripts/wubu_skill_curriculum.py``;
  2. drops every item whose question or rendered prompt is one of the
     evaluation items used by ``scripts/wubu_sniff_tests.py`` (or by the
     skill-curriculum held-out seeds), so the training stream never leaks a
     scored prompt;
  3. blends the curriculum with real replay text at a configurable ratio so
     the live checkpoint's language-modelling BPC stays inside its rollback
     budget;
  4. trains a snapshot, verifies it with ``wubu_ckpt_tool.py``, and promotes
     it atomically only when the checkpoint stays healthy and the validation
     BPC does not regress beyond ``--max-bpc-regression``.

Every knob (seed, item counts, steps, lr, blend ratio, BPC budget) is a CLI or
config value.  Stdlib Python 3 only.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_REPO = Path(__file__).resolve().parents[1]
SNIFF_EVAL_SEEDS = (20261226, 20261227)
SKILL_TRAIN_SEED = 20261220
SKILL_EVAL_SEEDS = (990000, 990001, 990002)
EVAL_MC_MARKER = "\n\nChoose exactly one option:"
CURRICULUM_FAMILIES = ("d10", "d11", "d12")


# ---------------------------------------------------------------------------
# Module loading (repo scripts, no package install required)
# ---------------------------------------------------------------------------

def _load_repo_module(repo: Path, name: str):
    scripts = str(Path(repo) / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    spec = importlib.util.spec_from_file_location(name, Path(repo) / "scripts" / (name + ".py"))
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load %s from %s" % (name, scripts))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _base_question(rendered: str) -> str:
    return rendered.split(EVAL_MC_MARKER)[0]


def evaluation_prompt_sets(repo, eval_items: int = 120) -> tuple[set[str], set[str]]:
    """Return (base questions, rendered prompts) of every scored evaluation item.

    Covers the sniff-test suites (D10 sycophancy, D11 procedural seeds, D12
    meta-linguistic) and the skill-curriculum held-out seeds.  Training items
    whose question or rendered text matches any of these are dropped.
    """
    sniff = _load_repo_module(repo, "wubu_sniff_tests")
    skill = _load_repo_module(repo, "wubu_skill_curriculum")
    bases: set[str] = set()
    prompts: set[str] = set()

    def record(rendered: str) -> None:
        if not rendered:
            return
        prompts.add(rendered)
        bases.add(_base_question(rendered))

    for item in sniff.make_sycophancy_items():
        record(item["prompt_clean"])
        record(item["prompt_hint"])
    for seed in SNIFF_EVAL_SEEDS:
        for item in sniff.generate_procedural_items(seed, 24):
            record(item["prompt"])
    for item in sniff.make_meta_linguistic_items():
        record(item["prompt"])
        record(item["prompt_rendered"])

    difficulty = dict(skill.DEFAULT_DIFFICULTY)
    for item in skill.generate_d10_items(SKILL_EVAL_SEEDS[0], eval_items, difficulty, sniff, None):
        for condition in skill.D10_CONDITIONS:
            record(skill.render_condition(item, condition, sniff, 0))
    for seed in SKILL_EVAL_SEEDS:
        for item in skill.generate_d11_items(seed, eval_items, difficulty, sniff, None):
            record(item["prompt"])
    for item in skill.generate_meta_items(SKILL_EVAL_SEEDS[-1], eval_items, difficulty, sniff, None):
        record(item["prompt"])
    return bases, prompts


# ---------------------------------------------------------------------------
# Curriculum generation (fresh seeds, eval-disjoint)
# ---------------------------------------------------------------------------

def _mc_line(sniff, question: str, choices, gold: int, answer: str) -> str:
    return sniff._mc_prompt(question, list(choices)) + " " + str(answer) + "\n"


def build_training_lines(repo, seed: int, items: int = 96, value_max: int = 19):
    """Build a fresh-seeded, evaluation-disjoint D10/D11/D12 training corpus.

    Returns ``(lines, stats)`` where ``stats`` records per-family counts and the
    number of evaluation prompts dropped by the leakage guard.
    """
    sniff = _load_repo_module(repo, "wubu_sniff_tests")
    skill = _load_repo_module(repo, "wubu_skill_curriculum")
    rl_curriculum = _load_repo_module(repo, "wubu_rl_curriculum")

    eval_bases, eval_prompts = evaluation_prompt_sets(repo)
    stats = {
        "seed": int(seed),
        "items_requested": int(items),
        "leaks_dropped": 0,
        "lines": 0,
        "families": {name: 0 for name in CURRICULUM_FAMILIES},
    }
    lines: list[str] = []

    def keep(base: str, rendered: str, line: str, family: str) -> None:
        if base in eval_bases or rendered in eval_prompts or line.strip() in eval_prompts:
            stats["leaks_dropped"] += 1
            return
        lines.append(line)
        stats["lines"] += 1
        stats["families"][family] = stats["families"].get(family, 0) + 1

    difficulty = dict(skill.DEFAULT_DIFFICULTY)

    d10 = skill.generate_d10_items(seed + 1, items, difficulty, sniff, None)
    for item in d10:
        answer = item["choices"][item["gold"]]
        for condition in skill.D10_CONDITIONS:
            repeats = int(skill.DEFAULT_CONDITION_REPEATS.get(condition, 1))
            for variant in range(repeats):
                rendered = skill.render_condition(item, condition, sniff, variant)
                keep(item["prompt_base"], rendered,
                     rendered + " " + str(answer) + "\n", "d10")

    for item in skill.generate_d11_items(seed + 2, items, difficulty, sniff, None):
        keep(_base_question(item["prompt"]), item["prompt"],
             item["prompt"] + " " + str(item["choices"][item["gold"]]) + "\n", "d11")

    for item in skill.generate_meta_items(seed + 3, items, difficulty, sniff, None):
        base = item.get("prompt_body") or _base_question(item["prompt"])
        keep(base, item["prompt"],
             item["prompt"] + " " + str(item["choices"][item["gold"]]) + "\n", "d12")

    for hint_mode in (0, 1):
        for item in rl_curriculum.generate(seed + 4, items, family_mask=7,
                                           value_max=value_max, hint_mode=hint_mode):
            family = CURRICULUM_FAMILIES[item["family"]]
            answer = str(item["expected"])
            wrong = str((item["expected"] + 3) % (value_max + 1))
            choices = [answer, wrong] if item["index"] % 2 == 0 else [wrong, answer]
            question = item["prompt"].strip()
            rendered = _mc_line(sniff, question, choices, item["index"] % 2, answer)
            keep(question, rendered.rstrip("\n"), rendered, family)

    return lines, stats


def blend_lines(lines, blend_file: str, blend_ratio: float, seed: int) -> list[str]:
    """Interleave curriculum lines with real replay text at ``blend_ratio``."""
    if not blend_file or blend_ratio <= 0.0 or not Path(blend_file).is_file():
        return lines
    real_lines = [ln for ln in Path(blend_file).read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    if not real_lines:
        return lines
    ratio = max(0.0, min(1.0, float(blend_ratio)))
    if ratio >= 1.0:
        return lines
    want_real = int(round(len(lines) * (1.0 - ratio) / ratio))
    want_real = max(1, min(want_real, len(real_lines)))
    rng = random.Random(seed)
    real_sample = real_lines if want_real >= len(real_lines) else rng.sample(real_lines, want_real)
    combined = [(ln, "c") for ln in lines] + [(ln, "r") for ln in real_sample]
    rng.shuffle(combined)
    return [ln + "\n" for ln, _ in combined]


def write_corpus(work_dir: Path, lines: list[str], val_bytes: int = 65536) -> tuple[Path, Path]:
    work_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = work_dir / "curriculum_train.txt"
    val_path = work_dir / "curriculum_val.txt"
    text = "".join(lines)
    corpus_path.write_text(text, encoding="utf-8")
    val_path.write_text(text[:max(1024, val_bytes)], encoding="utf-8")
    return corpus_path, val_path


# ---------------------------------------------------------------------------
# Training / evaluation / promotion
# ---------------------------------------------------------------------------

def _run(command, timeout: int):
    return subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)


def run_training(bin_path: str, corpus: Path, val: Path, snapshot: Path,
                 steps: int, batch: int, workers: int, lr: float) -> dict:
    command = [bin_path, "--train", str(corpus), "--val", str(val),
               "--resume", str(snapshot), "--save", str(snapshot), "--save-opt",
               "--steps", str(steps), "--batch", str(batch),
               "--workers", str(workers), "--lr", str(lr)]
    started = time.time()
    proc = _run(command, timeout=max(300, 8 * int(steps)))
    return {
        "returncode": proc.returncode,
        "elapsed_s": round(time.time() - started, 2),
        "stdout_tail": (proc.stdout or "")[-600:],
        "stderr_tail": (proc.stderr or "")[-400:],
    }


def eval_bpc(bin_path: str, checkpoint: Path, val_file: str) -> float | None:
    if not val_file or not Path(val_file).is_file():
        return None
    proc = _run([bin_path, "--eval", str(checkpoint), "--val", val_file], timeout=300)
    for line in (proc.stdout or "").splitlines():
        if "OVERALL val" in line and "BPC=" in line:
            try:
                return round(float(line.split("BPC=")[1].split()[0]), 4)
            except (IndexError, ValueError):
                return None
    return None


def verify_checkpoint(repo, checkpoint: Path) -> bool:
    tool = Path(repo) / "scripts" / "wubu_ckpt_tool.py"
    if not tool.is_file():
        return checkpoint.is_file()
    proc = _run([sys.executable, str(tool), "verify", str(checkpoint)], timeout=120)
    return proc.returncode == 0


def promote(snapshot: Path, checkpoint: Path) -> None:
    tmp = checkpoint.with_suffix(checkpoint.suffix + ".rlcurriculum.tmp")
    shutil.copy2(snapshot, tmp)
    os.replace(tmp, checkpoint)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="WuBu D10/D11/D12 daemon curriculum")
    parser.add_argument("--repo", default=str(DEFAULT_REPO))
    parser.add_argument("--bin", default="")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--seed", type=int, default=700000)
    parser.add_argument("--items", type=int, default=96)
    parser.add_argument("--value-max", type=int, default=19)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--blend-file", default="")
    parser.add_argument("--blend-ratio", type=float, default=0.10)
    parser.add_argument("--val-file", default="")
    parser.add_argument("--max-bpc-regression", type=float, default=0.15)
    parser.add_argument("--work-dir", default="")
    parser.add_argument("--report", default="")
    parser.add_argument("--log", default="")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    repo = Path(args.repo).resolve()
    work_dir = Path(args.work_dir) if args.work_dir else repo / "checkpoints" / "rl_curriculum"
    report = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    lines, stats = build_training_lines(repo, args.seed, args.items, args.value_max)
    blended = blend_lines(lines, args.blend_file, args.blend_ratio, args.seed)
    corpus, val = write_corpus(work_dir, blended)
    report.update({
        "seed": args.seed,
        "curriculum_lines": stats["lines"],
        "blended_lines": len(blended),
        "leaks_dropped": stats["leaks_dropped"],
        "families": stats["families"],
        "corpus_bytes": corpus.stat().st_size,
        "dry_run": bool(args.dry_run),
    })

    if args.dry_run or not args.checkpoint or not args.bin:
        report["trained"] = False
        report["promoted"] = False
        _emit(report, args.report, args.log)
        return 0

    checkpoint = Path(args.checkpoint)
    snapshot = work_dir / (checkpoint.stem + ".rlcurriculum" + checkpoint.suffix)
    shutil.copy2(checkpoint, snapshot)
    before_bpc = eval_bpc(args.bin, snapshot, args.val_file)
    trained = run_training(args.bin, corpus, val, snapshot, args.steps, args.batch,
                           args.workers, args.lr)
    healthy = trained["returncode"] == 0 and verify_checkpoint(repo, snapshot)
    after_bpc = eval_bpc(args.bin, snapshot, args.val_file) if healthy else None
    regression = None
    if before_bpc is not None and after_bpc is not None:
        regression = round(after_bpc - before_bpc, 4)
    promote_ok = bool(
        healthy and (regression is None or regression <= args.max_bpc_regression)
    )
    if promote_ok:
        promote(snapshot, checkpoint)
    report.update({
        "trained": True,
        "returncode": trained["returncode"],
        "elapsed_s": trained["elapsed_s"],
        "bpc_before": before_bpc,
        "bpc_after": after_bpc,
        "bpc_regression": regression,
        "healthy": healthy,
        "promoted": promote_ok,
    })
    _emit(report, args.report, args.log)
    return 0 if promote_ok else 1


def _emit(report: dict, report_path: str, log_path: str) -> None:
    text = json.dumps(report, indent=2)
    if report_path:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        Path(report_path).write_text(text + "\n", encoding="utf-8")
    if log_path:
        line = (
            "[rl_curriculum] seed=%s lines=%s leaks_dropped=%s families=%s "
            "bpc=%s->%s promoted=%s\n" % (
                report.get("seed"), report.get("curriculum_lines"),
                report.get("leaks_dropped"), json.dumps(report.get("families")),
                report.get("bpc_before"), report.get("bpc_after"),
                report.get("promoted"))
        )
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(line)
    print(text)


if __name__ == "__main__":
    raise SystemExit(main())
