#!/usr/bin/env python3
import concurrent.futures
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/workspace/WuBuPreTrain-2500")
SWARM_DIR = ROOT / "research" / "swarm_2500"
LOG_DIR = SWARM_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
AGENTASTIC = "/home/box/.agentastic/bin/agentastic"

DOMAINS = [
    ("01", "01_hyperbolic_architecture", 1, 250,
     "nested Poincare balls, Lorentz/Klein/product manifolds, curvature schedules, Mobius/gyrovectors, Einstein midpoints, atomic ball routing, looped/recurrent depth"),
    ("02", "02_tiny_slm_pretraining", 251, 500,
     "sub-1B/tiny-parameter capacity tricks (MobileLLM, SmolLM, Gemma 3n/4 E4B, Qwen3-0.6B, BitNet/ternary, weight tying, value residuals, QK-norm, SwiGLU/ReGLU, differential/linear attention, Looped Transformers)"),
    ("03", "03_optimizers_stability", 501, 750,
     "Muon/Newton-Schulz, Riemannian AdamW, SOAP/Shampoo, WSD/cosine/1-sqrt schedules, Z-loss, QK-clip, gradient clipping/norm-growth, muP/SP scaling, EMA/SWA weight averaging"),
    ("04", "04_data_curriculum_replay", 751, 1000,
     "Parquet streaming mixtures, replay buffers, domain weighting (DoReMi/RegMix), deduplication, quality filtering, synthetic textbook/code/math data, annealing/mid-training, curriculum ordering"),
    ("05", "05_byte_patch_mtp", 1001, 1250,
     "byte-level & dynamic entropy patching (BLT/H-Net), Multi-Token Prediction (MTP), n-gram/byte-conv frontends, subword-free compression, hierarchical ball nesting for variable-length patches"),
    ("06", "06_long_context_memory", 1251, 1500,
     "Gated DeltaNet / TTT / Titans / fast-weight memory, hyperbolic KV eviction, RoPE/YaRN/geodesic position encoding, O(1) recurrent state compression, sliding-window + global ball hybrids"),
    ("07", "07_cpu_simd_c11_speed", 1501, 1750,
     "AVX2/FMA/AVX-512F kernels, cache blocking (48 KiB L1d / 2 MiB L2), fused exp/log/tanh/sqrt approximations, int8/int4/ternary quantized matvec, memory alignment, prefetching, lock-free ring buffers"),
    ("08", "08_training_loop_hive", 1751, 2000,
     "hot-reloadable/resumable training loops, gradient accumulation, activation checkpointing, async data prefetching, WuBuHive multi-node AllReduce/DiLoCo/Local-SGD, fault-tolerant daemon telemetry"),
    ("09", "09_checkpoints_modularity", 2001, 2250,
     "self-describing KV + named-tensor .wubu extensions, zero-copy mmap loading, warm-start tensor surgery (width/depth/ball expansion, Net2Net, function-preserving growth), composable atomic ball plugins"),
    ("10", "10_evals_hygiene_safety", 2251, 2500,
     "2026 intelligence scorecard evals, byte-level BPC diagnostics, curvature/norm-closure probes, adversarial slop detection, history-to-eval regression gates, sanitizer/fuzzing/determinism checks"),
]

def build_prompt(num, dom_name, id_lo, id_hi, focus):
    return f"""You are a senior ML systems researcher building a concrete engineering backlog for WuBu v0.01 (a pure C11 nested Product-of-Poincare-Balls Mobius SSM pretraining engine in /workspace/WuBuPreTrain-2500).

TASK:
1. Read research/swarm_2500/sources/{dom_name}.md and skim include/wubu_v001.h plus relevant files in include/ and src/.
2. Write EXACTLY 250 unique, concrete, actionable improvements for domain "{dom_name}" ({focus}) to:
   research/swarm_2500/domain_{num}.jsonl
3. Each line MUST be a single valid JSON object with these exact keys:
   {{"id":"W2500-{id_lo:04d}","domain":"{dom_name}","title":"...","target_files":["src/wubu_v001.c"],"mechanism":"concrete C11/math/script implementation detail referencing real WuBu structs/functions","expected_win":"concrete BPC/tok_per_sec/memory/stability win","impact":"high|med|low","risk":"low|med|high","status":"queued","source":"real arXiv ID, GitHub repo, X post, or WuBuPreTrain codebase file"}}
4. IDs MUST run sequentially from W2500-{id_lo:04d} to W2500-{id_hi:04d} (250 lines total).
5. STRICT RULES:
   - ZERO duplicate titles (normalized lowercase alphanumeric) and ZERO filler/generic padding. Every single entry must describe a distinct, specific technique, kernel, config knob, math operator, or script change tailored to WuBu v0.01.
   - NEVER use version labels v0.02, v0.03, v0.04, etc. Everything stays WuBu v0.01.
   - Every target_files entry must be a real or plausible path inside WuBuPreTrain (e.g. src/wubu_v001.c, include/wubu_v001.h, src/wubu_space.c, src/wubu_tiling.c, src/wubu_opt.c, src/wubu_hive.c, src/wubu_register.c, src/wubu_bench.c, src/wubu_v001_main.c, scripts/stream_parquet.py, scripts/wubu_daemon.sh, tests/test_wubu_pretrain.c, Makefile).
   - Use a small Python generator/validator script or write directly, then run:
     python3 research/swarm_2500/verify_2500.py --domain={num}
   - Do NOT stop until verify_2500.py --domain={num} exits 0 with "DOMAIN {num} OK: 250/250 unique valid entries."
   - Do NOT modify any C source files or other domain files. Only create research/swarm_2500/domain_{num}.jsonl (and clean up any temp helper script you make).
"""

def run_one(dom_tuple):
    num, dom_name, id_lo, id_hi, focus = dom_tuple
    t0 = time.time()
    prompt = build_prompt(num, dom_name, id_lo, id_hi, focus)
    log_path = LOG_DIR / f"domain_{num}.log"
    try:
        p = subprocess.run(
            [AGENTASTIC, "exec", "--yolo", prompt],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=600
        )
        log_path.write_text(f"=== RC={p.returncode} ({time.time()-t0:.1f}s) ===\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}\n")
    except subprocess.TimeoutExpired as e:
        log_path.write_text(f"=== TIMEOUT ({time.time()-t0:.1f}s) ===\n")
    # Verify immediately
    v = subprocess.run(
        ["python3", str(SWARM_DIR / "verify_2500.py"), f"--domain={num}"],
        cwd=str(ROOT), capture_output=True, text=True
    )
    ok = (v.returncode == 0)
    return (num, dom_name, ok, round(time.time() - t0, 1), v.stdout.strip() or v.stderr.strip())

def main():
    batch = sys.argv[1] if len(sys.argv) > 1 else "all"
    if batch == "1":
        selected = DOMAINS[:5]
    elif batch == "2":
        selected = DOMAINS[5:]
    elif batch.startswith("only="):
        nums = set(batch.split("=", 1)[1].split(","))
        selected = [d for d in DOMAINS if d[0] in nums]
    else:
        selected = DOMAINS

    print(f"Launching {len(selected)} Agentastic workers (max_workers=5)...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(run_one, d) for d in selected]
        for fut in concurrent.futures.as_completed(futs):
            num, dom_name, ok, dt, msg = fut.result()
            status = "PASS" if ok else "FAIL"
            print(f"[{status}] domain_{num} ({dom_name}) in {dt}s -> {msg}", flush=True)

if __name__ == "__main__":
    main()
