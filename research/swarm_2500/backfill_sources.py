#!/usr/bin/env python3
import json, re, subprocess, time
from pathlib import Path

ROOT = Path("/workspace/WuBuPreTrain-2500")
OUT_DIR = ROOT / "research" / "swarm_2500" / "sources"
KEENABLE = "/home/box/.cargo/bin/keenable"
FXREAD = "/home/box/.local/bin/fxread"

BACKFILL = [
    ("04_data_curriculum_replay", "arxiv", 'site:arxiv.org pretraining data mixture curriculum deduplication replay'),
    ("04_data_curriculum_replay", "github", 'site:github.com fineweb datatrove pretraining data mixture'),
    ("05_byte_patch_mtp", "x", 'site:x.com "status" byte latent transformer OR multi-token prediction'),
    ("05_byte_patch_mtp", "arxiv", 'site:arxiv.org byte latent transformer multi-token prediction tokenizer-free'),
    ("05_byte_patch_mtp", "github", 'site:github.com byte latent transformer multi-token prediction'),
    ("06_long_context_memory", "x", 'site:x.com "status" Gated DeltaNet OR Titans memory OR Test-Time Training'),
    ("06_long_context_memory", "arxiv", 'site:arxiv.org Gated DeltaNet Titans linear attention recurrent memory'),
    ("06_long_context_memory", "github", 'site:github.com flash-linear-attention mamba ttt-lm'),
    ("10_evals_hygiene_safety", "arxiv", 'site:arxiv.org bits per byte language model evaluation diagnostics'),
    ("10_evals_hygiene_safety", "github", 'site:github.com lm-evaluation-harness lighteval'),
]

X_STATUS_QUERIES = [
    ("01_hyperbolic_architecture", 'site:x.com/*/status hyperbolic transformer OR Poincare OR looped transformer'),
    ("02_tiny_slm_pretraining", 'site:x.com/*/status modded-nanogpt OR tiny LLM pretraining OR Qwen3 OR SmolLM'),
    ("03_optimizers_stability", 'site:x.com/*/status Muon optimizer OR Newton-Schulz OR WSD schedule'),
    ("07_cpu_simd_c11_speed", 'site:x.com/*/status AVX-512 OR llama.cpp quantization OR C11 SIMD'),
    ("08_training_loop_hive", 'site:x.com/*/status DiLoCo OR distributed pretraining OR activation checkpointing'),
]

def run_keenable(query, max_results=10):
    for attempt in range(2):
        try:
            p = subprocess.run(
                [KEENABLE, "search", "--json", "--max-results", str(max_results), query],
                capture_output=True, text=True, timeout=45
            )
            if p.returncode == 0:
                data = json.loads(p.stdout)
                items = data.get("results", data.get("items", [])) if isinstance(data, dict) else (data if isinstance(data, list) else [])
                if items:
                    return items
        except Exception:
            pass
        time.sleep(1.5)
    return []

def run_fxread(url):
    try:
        p = subprocess.run([FXREAD, url, "--json"], capture_output=True, text=True, timeout=20)
        if p.returncode == 0:
            return json.loads(p.stdout)
    except Exception:
        pass
    return None

status_re = re.compile(r"https?://(?:x.com|twitter.com)/[^/s]+/status/d+")
stats = {"backfill_hits": 0, "fx_fetched": 0}

for dom, kind, q in BACKFILL:
    items = run_keenable(q, 10)
    stats["backfill_hits"] += len(items)
    if items:
        p = OUT_DIR / f"{dom}.md"
        lines = [f"\n## Live Keenable Backfill ({kind.upper()}: {len(items)} hits)\n"]
        for it in items:
            if isinstance(it, dict):
                title = (it.get("title") or "").replace("\n", " ").strip()
                url = (it.get("url") or "").strip()
                snip = (it.get("snippet") or it.get("content") or it.get("description") or "").replace("\n", " ").strip()[:320]
                if title or url:
                    lines.append(f"- **{title}** ({url}): {snip}")
        with p.open("a") as f:
            f.write("\n".join(lines) + "\n")
    time.sleep(0.5)

seen = set()
for dom, q in X_STATUS_QUERIES:
    items = run_keenable(q, 8)
    fx_lines = []
    for it in items:
        if not isinstance(it, dict):
            continue
        url = it.get("url") or ""
        m = status_re.search(url)
        if m and m.group(0) not in seen and len(fx_lines) < 3:
            seen.add(m.group(0))
            data = run_fxread(m.group(0))
            if data:
                tweet = data.get("tweet", data) if isinstance(data, dict) else {}
                author = tweet.get("author", {}).get("screen_name", "unknown") if isinstance(tweet.get("author"), dict) else "unknown"
                text = (tweet.get("text") or "").replace("\n", " ").strip()[:500]
                if text:
                    fx_lines.append(f"- @{author} ({m.group(0)}): {text}")
                    stats["fx_fetched"] += 1
    if fx_lines:
        with (OUT_DIR / f"{dom}.md").open("a") as f:
            f.write(f"\n## Full X Posts via fxread ({len(fx_lines)} fetched)\n" + "\n".join(fx_lines) + "\n")
    time.sleep(0.5)

print(json.dumps(stats, indent=2))
