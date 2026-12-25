#!/usr/bin/env python3
import concurrent.futures
import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path("/workspace/WuBuPreTrain-2500")
OUT_DIR = ROOT / "research" / "swarm_2500" / "sources"
OUT_DIR.mkdir(parents=True, exist_ok=True)

KEENABLE = "/home/box/.cargo/bin/keenable"
FXREAD = "/home/box/.local/bin/fxread"

DOMAINS = [
    ("01_hyperbolic_architecture", [
        ("x", 'site:x.com hyperbolic transformer OR "Poincare ball" OR Lorentz manifold LLM'),
        ("arxiv", 'site:arxiv.org hyperbolic neural network Poincare ball Lorentz manifold language model'),
        ("github", 'site:github.com hyperbolic transformer Poincare ball Lorentz manifold'),
    ], ["hyperbolic", "poincare", "lorentz", "manifold", "curvature", "mobius", "looped", "recursive"]),
    ("02_tiny_slm_pretraining", [
        ("x", 'site:x.com tiny LLM pretraining OR MobileLLM OR SmolLM OR Qwen3 OR BitNet OR Gemma'),
        ("arxiv", 'site:arxiv.org small language model pretraining weight tying QK-norm value residual SwiGLU'),
        ("github", 'site:github.com tiny LLM pretraining nanoGPT modded-nanogpt llama2.c'),
    ], ["tiny", "small", "slm", "bitnet", "ternary", "swiglu", "qk-norm", "value residual", "weight tying"]),
    ("03_optimizers_stability", [
        ("x", 'site:x.com Muon optimizer OR Newton-Schulz OR SOAP OR WSD schedule OR QK-clip OR Z-loss'),
        ("arxiv", 'site:arxiv.org Muon optimizer SOAP Shampoo WSD learning rate schedule Riemannian AdamW'),
        ("github", 'site:github.com Muon optimizer modded-nanogpt SOAP shampoo riemannian adam'),
    ], ["muon", "optimizer", "soap", "shampoo", "adam", "wsd", "schedule", "z-loss", "clip", "ema", "swa"]),
    ("04_data_curriculum_replay", [
        ("x", 'site:x.com pretraining data mixture OR DoReMi OR RegMix OR replay buffer OR mid-training annealing'),
        ("arxiv", 'site:arxiv.org LLM pretraining data mixture curriculum learning deduplication replay continual'),
        ("github", 'site:github.com fineweb datatrove pretraining data mixture deduplication'),
    ], ["data", "mixture", "curriculum", "replay", "dedup", "fineweb", "synthetic", "annealing", "continual"]),
    ("05_byte_patch_mtp", [
        ("x", 'site:x.com byte-level LLM OR "Byte Latent Transformer" OR H-Net OR "Multi-Token Prediction"'),
        ("arxiv", 'site:arxiv.org byte latent transformer dynamic patching multi-token prediction tokenizer-free'),
        ("github", 'site:github.com byte latent transformer H-Net multi-token prediction byte-level'),
    ], ["byte", "patch", "tokenizer", "multi-token", "mtp", "blt", "h-net", "ngram", "subword"]),
    ("06_long_context_memory", [
        ("x", 'site:x.com Gated DeltaNet OR Titans memory OR Test-Time Training TTT OR YaRN OR RoPE'),
        ("arxiv", 'site:arxiv.org Gated DeltaNet Titans test-time training linear attention recurrent state memory'),
        ("github", 'site:github.com flash-linear-attention gated-deltanet mamba ttt-lm'),
    ], ["deltanet", "titans", "ttt", "linear attention", "ssm", "mamba", "memory", "rope", "yarn", "kv"]),
    ("07_cpu_simd_c11_speed", [
        ("x", 'site:x.com AVX-512 OR AVX2 C11 GEMM OR llama.cpp quantization OR int4 ternary CPU matvec'),
        ("arxiv", 'site:arxiv.org CPU SIMD AVX-512 quantized matrix multiplication LLM inference C11 cache blocking'),
        ("github", 'site:github.com ggml llama.cpp llama2.c C11 AVX2 AVX512 GEMM quantized'),
    ], ["avx", "simd", "quantiz", "int8", "int4", "ternary", "gemm", "kernel", "cpu", "cache", "ggml"]),
    ("08_training_loop_hive", [
        ("x", 'site:x.com DiLoCo OR Local-SGD OR distributed pretraining OR activation checkpointing'),
        ("arxiv", 'site:arxiv.org DiLoCo distributed low-communication training activation checkpointing async data'),
        ("github", 'site:github.com diloco prime-intellect distributed training C pthreads ring buffer'),
    ], ["diloco", "distributed", "checkpointing", "allreduce", "sgd", "async", "streaming", "daemon"]),
    ("09_checkpoints_modularity", [
        ("x", 'site:x.com Net2Net OR model growth OR function-preserving expansion OR safetensors mmap'),
        ("arxiv", 'site:arxiv.org progressive model growth Net2Net depth width expansion warm-start checkpoint'),
        ("github", 'site:github.com safetensors gguf mmap checkpoint model-growth warm-start'),
    ], ["checkpoint", "mmap", "growth", "net2net", "expansion", "warm-start", "modular", "gguf"]),
    ("10_evals_hygiene_safety", [
        ("x", 'site:x.com LLM pretraining evals OR bits-per-byte BPC OR regression testing OR training diagnostics'),
        ("arxiv", 'site:arxiv.org bits per byte language model evaluation training diagnostics gradient norm stability'),
        ("github", 'site:github.com lm-evaluation-harness lighteval bits-per-byte sanitizer fuzzing'),
    ], ["eval", "bpc", "benchmark", "diagnostic", "probe", "regression", "sanitizer", "fuzz", "determinism"]),
]

def run_keenable(query, max_results=10):
    try:
        p = subprocess.run(
            [KEENABLE, "search", "--json", "--max-results", str(max_results), query],
            capture_output=True, text=True, timeout=45
        )
        if p.returncode != 0:
            return []
        data = json.loads(p.stdout)
        if isinstance(data, dict):
            return data.get("results", data.get("items", []))
        if isinstance(data, list):
            return data
        return []
    except Exception as e:
        return [{"error": str(e), "query": query}]

def run_fxread(url):
    try:
        p = subprocess.run([FXREAD, url, "--json"], capture_output=True, text=True, timeout=25)
        if p.returncode != 0:
            return None
        return json.loads(p.stdout)
    except Exception:
        return None

# Load local Q4 2026 verified papers for grounding
q4_top = json.loads((ROOT / "research" / "q4_2026_top250.json").read_text())

tasks = []
for dom, queries, _ in DOMAINS:
    for kind, q in queries:
        tasks.append((dom, kind, q))

results_by_dom = {d[0]: {"x": [], "arxiv": [], "github": [], "fx": []} for d in DOMAINS}

with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
    fut_map = {ex.submit(run_keenable, q, 10): (dom, kind, q) for dom, kind, q in tasks}
    for fut in concurrent.futures.as_completed(fut_map):
        dom, kind, q = fut_map[fut]
        res = fut.result()
        results_by_dom[dom][kind] = res

# Collect up to 4 X status URLs per domain for fxread
fx_tasks = []
seen_x = set()
status_re = re.compile(r"https?://(?:x.com|twitter.com)/[^/s]+/status/d+")
for dom, _, _ in DOMAINS:
    count = 0
    for item in results_by_dom[dom]["x"]:
        url = item.get("url", "") if isinstance(item, dict) else ""
        m = status_re.search(url)
        if m and m.group(0) not in seen_x and count < 4:
            seen_x.add(m.group(0))
            fx_tasks.append((dom, m.group(0)))
            count += 1

with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
    fut_map = {ex.submit(run_fxread, url): (dom, url) for dom, url in fx_tasks}
    for fut in concurrent.futures.as_completed(fut_map):
        dom, url = fut_map[fut]
        fx_data = fut.result()
        if fx_data:
            results_by_dom[dom]["fx"].append({"url": url, "data": fx_data})

summary = {}
for dom, _, kws in DOMAINS:
    md_lines = [f"# Harvested Sources for {dom}\n"]
    # Add matching Q4 2026 verified papers
    matched_q4 = []
    for p in q4_top:
        blob = (p.get("title","") + " " + p.get("category","") + " " + p.get("mechanism","") + " " + p.get("wubu_hook","")).lower()
        if any(k in blob for k in kws):
            matched_q4.append(p)
    md_lines.append(f"## Verified Q4 2026 arXiv Papers ({len(matched_q4)} matched)\n")
    for p in matched_q4[:35]:
        md_lines.append(f"- [{p.get('id')}] **{p.get('title')}** ({p.get('url')}): {p.get('mechanism')} | WuBu hook: {p.get('wubu_hook')}")

    for kind in ("x", "arxiv", "github"):
        items = results_by_dom[dom][kind]
        md_lines.append(f"\n## Live Keenable Search ({kind.upper()}: {len(items)} hits)\n")
        for it in items:
            if not isinstance(it, dict):
                continue
            title = it.get("title", "").replace("\n", " ").strip()
            url = it.get("url", "").strip()
            snip = (it.get("snippet") or it.get("content") or it.get("description") or "").replace("\n", " ").strip()[:320]
            if title or url:
                md_lines.append(f"- **{title}** ({url}): {snip}")

    fx_items = results_by_dom[dom]["fx"]
    if fx_items:
        md_lines.append(f"\n## Full X Posts via fxread ({len(fx_items)} fetched)\n")
        for fx in fx_items:
            d = fx["data"]
            tweet = d.get("tweet", d) if isinstance(d, dict) else {}
            author = tweet.get("author", {}).get("screen_name", "unknown") if isinstance(tweet.get("author"), dict) else "unknown"
            text = (tweet.get("text") or "").replace("\n", " ").strip()[:600]
            md_lines.append(f"- @{author} ({fx['url']}): {text}")

    (OUT_DIR / f"{dom}.md").write_text("\n".join(md_lines) + "\n")
    summary[dom] = {
        "q4_matched": len(matched_q4),
        "x_hits": len(results_by_dom[dom]["x"]),
        "arxiv_hits": len(results_by_dom[dom]["arxiv"]),
        "github_hits": len(results_by_dom[dom]["github"]),
        "fx_fetched": len(fx_items),
    }

(OUT_DIR / "harvest_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
