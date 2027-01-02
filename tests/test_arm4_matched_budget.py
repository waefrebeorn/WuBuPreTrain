#!/usr/bin/env python3
"""Strict numeric regression test for Arm-4 token/compute budget matching.

Confirmed weakness: the earlier pilot compared 116160 student tokens against
960 and quoted the result as a win.  These checks fail closed unless the
budget ledger matches exactly (token-matched) or within one training step
(compute-matched, with teacher cost counted separately), and unless small-n
verifier accuracy carries a Wilson confidence interval.

Every production-behaviour test drives ``run_seed``/``run_pilot`` end to end
against a stub ``wubu_fast`` executable, so the checks exercise the real
orchestration instead of hand-built report dictionaries.
"""
from __future__ import annotations

import atexit
import importlib.util
import json
import math
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOD_PATH = ROOT / "scripts" / "wubu_arm4_distill_first_pilot.py"

STUB_BINARY = r'''#!/usr/bin/env python3
import argparse
import json
import re
import sys
from pathlib import Path

PARAMS = 5000
SKILL_STEPS = 4


def read_ckpt(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return {"params": PARAMS, "steps": 0}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train")
    p.add_argument("--val")
    p.add_argument("--scale")
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save")
    p.add_argument("--lr", type=float, default=0.0)
    p.add_argument("--resume")
    p.add_argument("--eval")
    p.add_argument("--val-domains")
    p.add_argument("--eval-logprobs")
    p.add_argument("--load")
    p.add_argument("--rlvr-grpo", action="store_true")
    p.add_argument("--grpo-group-size", type=int, default=8)
    p.add_argument("--grpo-steps", type=int, default=1)
    p.add_argument("--grpo-lr", type=float, default=1e-6)
    p.add_argument("--grpo-tasks", type=int, default=1)
    p.add_argument("--grpo-epochs", type=int, default=1)
    args, _ = p.parse_known_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if args.train:
        prev = read_ckpt(args.resume) if args.resume else {"steps": 0}
        steps = int(prev.get("steps", 0)) + int(args.steps)
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(json.dumps(
            {"params": PARAMS, "steps": steps, "lr": args.lr}))
        tokens = int(args.steps) * 64
        print("Training %d params" % PARAMS)
        print("Done! steps=%d tokens=%d time=0.0100s" % (int(args.steps), tokens))
        print("final_val=5.0 (7.2141 BPC, 148.0 PPL)")
        return 0
    if args.eval:
        domains = [d.split(":")[0] for d in (args.val_domains or "").split(",") if d]
        for d in domains:
            print("domain %s (128 tok): loss=4.0 BPC=5.7708 PPL=32.0" % d)
        print("OVERALL val (512 tok): loss=4.0 BPC=5.7708 PPL=32.0")
        print("params=%d" % PARAMS)
        return 0
    if args.eval_logprobs:
        ckpt = read_ckpt(args.eval_logprobs)
        skilled = int(ckpt.get("steps", 0)) >= SKILL_STEPS
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            req = json.loads(line)
            prompt = str(req.get("prompt", ""))
            cont = str(req.get("continuation", ""))
            truth = None
            m = re.match(r"^(\d+)([+\-*/])(\d+)=$", prompt)
            if m:
                a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
                if op == "+":
                    truth = a + b
                elif op == "-":
                    truth = a - b
                elif op == "*":
                    truth = a * b
                elif b:
                    truth = a // b
            if skilled and truth is not None:
                logp = 0.0 if cont.strip() == str(truth) else -3.0
            else:
                logp = -1.0
            print(json.dumps({"mean_logp": logp}))
        return 0
    if args.rlvr_grpo:
        prev = read_ckpt(args.load)
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(json.dumps(
            {"params": PARAMS, "steps": int(prev.get("steps", 0)), "grpo": True}))
        print("[WuBu RLVR-GRPO] group=%d steps=%d tasks=%d epochs=%d beta=0.0400 "
              "lr=%.10f reward_before=0.1000 reward_after=0.2000 lift=0.1000 "
              "loss=0.5000 kl=0.0010 adv_abs=0.2000 max_bn2=0.3000 grad_norm=0.4000 "
              "changed=10 finite=1" % (
                  args.grpo_group_size, args.grpo_steps, args.grpo_tasks,
                  args.grpo_epochs, args.grpo_lr))
        return 0
    print("stub: nothing to do", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _load():
    spec = importlib.util.spec_from_file_location("arm4_pilot", MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


_PILOT_CACHE: dict = {}


def _stub_pilot():
    """Run the real orchestration against the stub binary once and cache it."""
    if "report" in _PILOT_CACHE:
        return _PILOT_CACHE["mod"], _PILOT_CACHE["report"]
    mod = _load()
    tmp = Path(tempfile.mkdtemp(prefix="arm4-stub-"))
    _ATEXIT.append(tmp)
    stub = tmp / "wubu_fast_stub"
    stub.write_text(STUB_BINARY)
    stub.chmod(0o755)
    argv = [
        "--root", str(ROOT), "--binary", str(stub),
        "--workdir", str(tmp / "work"),
        "--seeds", "42", "--min-seeds", "1",
        "--train-budget", str(64 * 1024), "--val-budget", str(16 * 1024),
        "--corpus-bytes", str(4096), "--chunk-bytes", "384",
        "--base-steps", "2", "--teacher-steps", "20",
        "--sft-steps", "2", "--distill-steps", "2",
        "--grpo-chunks", "1", "--grpo-steps-per-chunk", "1",
        "--sft-tasks", "24", "--distill-tasks", "24", "--hidden-tasks", "12",
        "--min-hidden-tasks", "12", "--min-trajectories", "8",
        "--timeout", "60",
        "--json-out", str(tmp / "report.json"),
        "--markdown-out", str(tmp / "report.md"),
    ]
    args = mod.build_parser().parse_args(argv)
    report = mod.run_pilot(args)
    _PILOT_CACHE["mod"] = mod
    _PILOT_CACHE["report"] = report
    return mod, report


_ATEXIT: list[Path] = []


def _cleanup():
    for path in _ATEXIT:
        shutil.rmtree(path, ignore_errors=True)


atexit.register(_cleanup)


def test_wilson_interval_small_n():
    mod = _load()
    perfect = mod.wilson_interval(30, 30)
    assert abs(perfect["low"] - 0.885) < 0.002, perfect
    assert abs(perfect["high"] - 1.0) < 1e-9, perfect
    eight_of_ten = mod.wilson_interval(8, 10)
    assert abs(eight_of_ten["low"] - 0.490) < 0.002, eight_of_ten
    assert abs(eight_of_ten["high"] - 0.943) < 0.002, eight_of_ten
    empty = mod.wilson_interval(0, 0)
    assert empty["low"] == 0.0 and empty["high"] == 1.0


def test_budget_match_fails_on_unmatched():
    mod = _load()
    exact = mod.budget_match(116160, 116160, tolerance=0, relative_tolerance=0.0)
    assert exact["matched"] and exact["delta"] == 0
    unmatched = mod.budget_match(116160, 960, tolerance=0, relative_tolerance=0.0)
    assert not unmatched["matched"]
    assert unmatched["delta"] == -115200
    off_by_step = mod.budget_match(500160, 500416, tolerance=1, relative_tolerance=0.0)
    assert not off_by_step["matched"]
    within_step = mod.budget_match(500160, 500160 + 256, tolerance=256,
                                   relative_tolerance=0.001)
    assert within_step["matched"]


def test_mean_ci_clamps_accuracy_bounds():
    mod = _load()
    ci = mod.mean_ci([0.0, 0.02], bounded=True)
    assert ci["low"] >= 0.0 and ci["high"] <= 1.0, ci
    ci = mod.mean_ci([0.99, 1.0], bounded=True)
    assert ci["low"] >= 0.0 and ci["high"] <= 1.0, ci
    plain = mod.mean_ci([0.10, 0.20, 0.30])
    assert abs(plain["mean"] - 0.20) < 1e-12
    assert plain["low"] < plain["mean"] < plain["high"]


def test_flops_ledger_is_compute_not_tokens():
    mod = _load()
    assert mod.train_flops(1000, 100) == 600000
    assert mod.infer_flops(1000, 100) == 200000
    ledger = mod.compute_ledger(1000, train_tokens=100, eval_tokens=10,
                                teacher_train_flops=6 * 1000 * 5,
                                teacher_infer_flops=2 * 1000 * 3)
    assert ledger["metric"] == "analytic_flops"
    assert ledger["student_train_flops"] == 600000
    assert ledger["eval_flops"] == 20000
    assert ledger["teacher_train_flops"] == 30000
    assert ledger["teacher_infer_flops"] == 6000
    assert ledger["total_system_flops"] == 656000
    # "Compute matched" must fail when only token counts line up.
    tokens_equal = mod.budget_match(1000, 1000, tolerance=0)
    flops_unmatched = mod.budget_match(656000, 620000, tolerance=0)
    assert tokens_equal["matched"] and not flops_unmatched["matched"]


def test_recipe_match_rejects_confounds():
    mod = _load()
    treatment = mod.recipe_signature([
        {"steps": 300, "lr": 1e-3, "data_order": "sequential"},
        {"steps": 150, "lr": 5e-4, "data_order": "sequential"},
    ])
    control = mod.recipe_signature([
        {"steps": 300, "lr": 1e-3, "data_order": "sequential"},
        {"steps": 150, "lr": 5e-4, "data_order": "sequential"},
    ])
    assert mod.recipe_match(treatment, control)["matched"]
    wrong_lr = mod.recipe_signature([
        {"steps": 300, "lr": 1e-3, "data_order": "sequential"},
        {"steps": 150, "lr": 1e-3, "data_order": "sequential"},
    ])
    assert not mod.recipe_match(treatment, wrong_lr)["matched"]
    one_stage = mod.recipe_signature([
        {"steps": 450, "lr": 1e-3, "data_order": "sequential"},
    ])
    assert not mod.recipe_match(treatment, one_stage)["matched"]
    longer = mod.recipe_signature([
        {"steps": 300, "lr": 1e-3, "data_order": "sequential"},
        {"steps": 1500, "lr": 5e-4, "data_order": "sequential"},
    ])
    assert not mod.recipe_match(treatment, longer)["matched"]
    assert mod.recipe_match(treatment, longer, allowed_steps_delta=1350)["matched"]


def test_same_seed_derived_from_records():
    mod = _load()
    assert mod.same_seed_ok([42, 42, 42], [[42], [42]])["matched"]
    mismatch = mod.same_seed_ok([42, 43], [[42], [42]])
    assert not mismatch["matched"]
    grpo_mismatch = mod.same_seed_ok([42, 42], [[42], [43]])
    assert not grpo_mismatch["matched"]


def test_fisher_exact_is_computed():
    mod = _load()
    strong = mod.fisher_exact_two_sided(10, 10, 0, 10)
    assert 0.0 < strong < 0.001, strong
    null = mod.fisher_exact_two_sided(5, 10, 5, 10)
    assert abs(null - 1.0) < 1e-9, null
    mid = mod.fisher_exact_two_sided(8, 54, 10, 54)
    assert mid > 0.05, mid


def test_production_strings_and_tokens():
    mod = _load()
    grpo = {"tasks_per_step": 2, "chunks": [
        {"steps": 15, "tasks": 12, "epochs": 1, "group_size": 8},
        {"steps": 15, "tasks": 12, "epochs": 1, "group_size": 8},
    ]}
    assert mod.grpo_student_tokens(grpo) == 480
    out, m = mod.run_subprocess_measured(["/bin/true"], timeout=30)
    assert out == ""
    assert m["energy_source"] in ("rapl", "cpu_time_estimate")
    assert math.isfinite(m["energy_j"]) and m["max_rss_bytes"] > 0


def test_run_seed_production_gate_checks():
    mod, report = _stub_pilot()
    seed_report = report["seed_reports"][0]
    checks = seed_report["checks"]
    assert checks["same_seed"] is True
    assert checks["control_recipe_matched"] is True
    assert checks["training_telemetry_present"] is True
    assert checks["eval_workload_matched"] is True
    assert checks["compute_metric_is_flops"] is True
    assert checks["token_budget_matched"] is True
    assert checks["compute_budget_matched"] is True
    assert checks["verifier_domains_present"] is True
    assert report["gate"]["checks"]["same_seed"] is True
    assert report["gate"]["checks"]["compute_budget_matched"] is True
    # Evaluation telemetry must never overwrite a training measurement.
    sft = seed_report["stages"]["cold_start_sft"]
    assert sft["measurement"]["wall_seconds"] > 0.0
    assert sft["eval_measurement"]["wall_seconds"] > 0.0
    assert "measurement" in seed_report["stages"]["base"]
    for arm_name, arm in seed_report["arms"].items():
        eff = arm["efficiency"]
        assert eff["training_energy_j"] > 0.0, arm_name
        assert eff["eval_energy_j"] > 0.0, arm_name
        assert eff["energy_per_token_j"] > 0.0, arm_name
        assert eff["latency_s_per_token"] > 0.0, arm_name
        assert eff["energy_source"] in ("rapl", "cpu_time_estimate")


def test_run_seed_compute_budget_is_flops_with_separate_teacher():
    mod, report = _stub_pilot()
    seed_report = report["seed_reports"][0]
    budgets = seed_report["budgets"]
    teacher = seed_report["teacher_cost"]
    assert teacher["train_flops"] > 0 and teacher["inference_flops"] > 0
    assert teacher["total_flops"] == teacher["train_flops"] + teacher["inference_flops"]
    compute = budgets["compute_budget"]
    assert compute["metric"] == "flops"
    assert compute["reference"] == budgets["compute_ledger"]["distill_first"]["total_system_flops"]
    assert compute["reference"] > budgets["compute_ledger"]["token_matched_control"]["total_system_flops"]
    assert budgets["teacher_cost_separate"] is True
    # Token match ignores teacher cost; compute match includes it (separately metered).
    assert budgets["token_budget"]["reference"] == seed_report["arms"]["distill_first"]["tokens"]
    assert budgets["token_budget"]["reference"] != compute["reference"]


def test_run_seed_control_recipe_matches_treatment():
    mod, report = _stub_pilot()
    seed_report = report["seed_reports"][0]
    stages = seed_report["stages"]
    treatment = [
        {"steps": stages["cold_start_sft"]["steps"], "lr": stages["cold_start_sft"]["lr"],
         "data_order": stages["cold_start_sft"]["data_order"]},
        {"steps": stages["distillation"]["steps"], "lr": stages["distillation"]["lr"],
         "data_order": stages["distillation"]["data_order"]},
    ]
    for key in ("token_matched_control_sft", "token_matched_control_distill"):
        assert seed_report["stages"][key]["lr"] in (1e-3, 5e-4)
    token_control = [
        {"steps": stages["token_matched_control_sft"]["steps"],
         "lr": stages["token_matched_control_sft"]["lr"],
         "data_order": stages["token_matched_control_sft"]["data_order"]},
        {"steps": stages["token_matched_control_distill"]["steps"],
         "lr": stages["token_matched_control_distill"]["lr"],
         "data_order": stages["token_matched_control_distill"]["data_order"]},
    ]
    assert mod.recipe_match(mod.recipe_signature(treatment),
                            mod.recipe_signature(token_control))["matched"]
    assert token_control[1]["steps"] > 0
    assert token_control[0]["steps"] == treatment[0]["steps"]
    assert token_control[1]["steps"] == treatment[1]["steps"]


def test_gate_fails_closed_on_unmatched_budget_and_recipe():
    mod, report = _stub_pilot()
    seed_report = report["seed_reports"][0]
    ok = mod.budget_gate_checks([seed_report], 1)
    assert ok["token_budget_matched"] and ok["compute_budget_matched"]
    assert ok["control_recipe_matched"] and ok["eval_workload_matched"]
    assert ok["seeds_at_least_min"]

    bad_token = json.loads(json.dumps(seed_report))
    bad_token["budgets"]["token_budget"] = mod.budget_match(116160, 960)
    assert not mod.budget_gate_checks([bad_token], 1)["token_budget_matched"]

    bad_compute = json.loads(json.dumps(seed_report))
    bad_compute["budgets"]["compute_budget"] = mod.budget_match(656000, 620000)
    assert not mod.budget_gate_checks([bad_compute], 1)["compute_budget_matched"]

    bad_recipe = json.loads(json.dumps(seed_report))
    bad_recipe["checks"]["control_recipe_matched"] = False
    assert not mod.budget_gate_checks([bad_recipe], 1)["control_recipe_matched"]

    too_few = mod.budget_gate_checks([seed_report], 3)
    assert not too_few["seeds_at_least_min"]


def test_aggregation_keeps_verifier_domains_separate():
    mod, report = _stub_pilot()
    agg = report["arms"]
    for arm_name, arm in agg.items():
        for domain in mod.DOMAINS:
            row = arm["per_domain"][domain]
            assert "verifier_total" not in row, (arm_name, domain)
            assert row["bpc_mean"] is not None, (arm_name, domain)
        assert arm["verifier_per_domain"], arm_name
        for vdom, vrow in arm["verifier_per_domain"].items():
            assert vdom not in mod.DOMAINS, (arm_name, vdom)
            assert vrow["verifier_total"] > 0, (arm_name, vdom)
        ci = arm["verifier_accuracy_ci95"]
        assert 0.0 <= ci["low"] <= ci["high"] <= 1.0, (arm_name, ci)


def test_statistical_summary_is_computed():
    mod, report = _stub_pilot()
    stats = report["honest_outcome"]["statistical_summary"]
    arm = report["arms"]["distill_first"]
    assert stats["n_per_arm"] == arm["verifier_total"]
    assert stats["n_per_arm"] > 0
    assert math.isfinite(stats["p_value"])
    assert stats["significant_at_0.05"] is False
    note = report["honest_outcome"]["statistical_note"]
    assert str(stats["n_per_arm"]) in note


if __name__ == "__main__":
    test_wilson_interval_small_n()
    test_budget_match_fails_on_unmatched()
    test_mean_ci_clamps_accuracy_bounds()
    test_flops_ledger_is_compute_not_tokens()
    test_recipe_match_rejects_confounds()
    test_same_seed_derived_from_records()
    test_fisher_exact_is_computed()
    test_production_strings_and_tokens()
    test_run_seed_production_gate_checks()
    test_run_seed_compute_budget_is_flops_with_separate_teacher()
    test_run_seed_control_recipe_matches_treatment()
    test_gate_fails_closed_on_unmatched_budget_and_recipe()
    test_aggregation_keeps_verifier_domains_separate()
    test_statistical_summary_is_computed()
    print("test_arm4_matched_budget: OK")
