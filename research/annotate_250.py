#!/usr/bin/env python3
import concurrent.futures
import json
import os
import re
import subprocess
import time

os.makedirs("/workspace/WuBuPreTrain/research/batches", exist_ok=True)

with open("/workspace/WuBuPreTrain/research/selected_250_raw.json", "r", encoding="utf-8") as f:
    selected = json.load(f)

WUBU_CTX = """WuBuPreTrain (pure C11, zero dependencies, AVX2+FMA CPU):
- Universal UTF-8 byte-level tokenizer (vocab=256) + K=4 depthwise causal byte Conv1d stem
- Stacked atomic WuBuBlock shells: Nested Product-of-Poincare-Balls Mobius SSM (16 x B_{c_l}^8, 2KB recurrent state, per-layer golden-ratio curvature floors, Mobius contraction) + SwiGLU FFN + RMSNorm
- Planned --loops K weight-tied recurrence over atomic WuBu shells with x_0 injection & per-loop curvature modulation
- Zero-download Parquet streaming daemon (scripts/wubu_daemon.sh) with replay mixing & best-val protection
- Pure C11 AdamW/Muon-style optimizers, AVX2+FMA SIMD kernels, target Beat-Qwen -> Beat-E4B small-model efficiency."""

def extract_json_array(text):
    # Find the last valid JSON array of objects in stdout
    candidates = re.findall(r"\[\s*\{.*?\}\s*\]", text, re.S)
    for c in reversed(candidates):
        try:
            arr = json.loads(c)
            if isinstance(arr, list) and arr and isinstance(arr[0], dict) and "id" in arr[0]:
                return arr
        except Exception:
            pass
    # Fallback: try finding from first '[' to last ']'
    i = text.find("[")
    j = text.rfind("]")
    if i != -1 and j != -1 and j > i:
        try:
            arr = json.loads(text[i:j+1])
            if isinstance(arr, list):
                return arr
        except Exception:
            pass
    return None

def run_batch(batch_idx, items):
    out_file = f"/workspace/WuBuPreTrain/research/batches/batch_{batch_idx:02d}.json"
    if os.path.exists(out_file):
        try:
            with open(out_file, "r", encoding="utf-8") as f:
                existing = json.load(f)
            if isinstance(existing, list) and len(existing) >= len(items) - 2:
                return batch_idx, len(existing), "cached"
        except Exception:
            pass

    compact = []
    for p in items:
        abs_text = (p.get("ai_summary") or p.get("summary") or "").strip()
        if len(abs_text) > 480:
            abs_text = abs_text[:480] + "..."
        compact.append({
            "id": p["id"],
            "title": p["title"],
            "category": p["category"],
            "abstract": abs_text,
        })

    prompt = (
        "You are annotating verified Q4 2026 arXiv papers for the WuBuPreTrain C11 research catalog.\n"
        f"{WUBU_CTX}\n\n"
        "For EACH paper in the JSON input below, return an object with EXACTLY these 4 keys:\n"
        '- "id": exact arXiv ID from input\n'
        '- "mechanism": ONE concise factual sentence (max 28 words) summarizing the paper\'s actual method/finding strictly from its provided title and abstract. Do NOT invent metrics not in the abstract.\n'
        '- "wubu_tier": "S" (direct high-leverage drop-in for WuBu C11), "A" (strong architectural/training transfer), or "B" (useful reference/medium-term transfer).\n'
        '- "wubu_hook": ONE concrete 1-line note (max 24 words) naming how it maps to WuBuPreTrain C11 (e.g., src/wubu_model.c WuBuBlock, Poincare ball SSM, --loops K, Conv1d byte stem, wubu_opt.c, wubu_daemon.sh, AVX2 SIMD).\n\n'
        "Do NOT run any shell commands or edit any files. Output ONLY a valid JSON array with all "
        f"{len(compact)} objects, nothing else.\n\n"
        "INPUT PAPERS:\n" + json.dumps(compact, ensure_ascii=False)
    )

    t0 = time.time()
    try:
        proc = subprocess.run(
            ["/home/box/.agentastic/bin/agentastic", "exec", "--web-search", "disabled", "--no-read-memories", "-"],
            input=prompt,
            capture_output=True,
            text=True,
            timeout=180,
            cwd="/workspace/WuBuPreTrain/research",
        )
        arr = extract_json_array(proc.stdout)
        if not arr:
            arr = extract_json_array(proc.stderr)
        if arr:
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(arr, f, indent=2, ensure_ascii=False)
            return batch_idx, len(arr), f"ok ({time.time()-t0:.1f}s)"
        else:
            with open(f"/workspace/WuBuPreTrain/research/batches/batch_{batch_idx:02d}.raw.txt", "w", encoding="utf-8") as f:
                f.write(proc.stdout + "\n---STDERR---\n" + proc.stderr)
            return batch_idx, 0, f"parse_fail rc={proc.returncode} ({time.time()-t0:.1f}s)"
    except Exception as e:
        return batch_idx, 0, f"err: {e}"

batches = [selected[i:i+25] for i in range(0, len(selected), 25)]
print(f"Launching {len(batches)} Agentastic batches (4 workers)...")
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    futs = [ex.submit(run_batch, idx, b) for idx, b in enumerate(batches)]
    for fut in concurrent.futures.as_completed(futs):
        idx, cnt, status = fut.result()
        print(f"  Batch {idx:02d}: {cnt}/25 -> {status}", flush=True)
