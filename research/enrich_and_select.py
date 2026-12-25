#!/usr/bin/env python3
import concurrent.futures
import json
import math
import re
import subprocess
import time
import urllib.request
from collections import Counter

ARXIV_RE = re.compile(r"^26(10|11|12)\.\d{4,5}$")
URL_ARXIV_RE = re.compile(r"arxiv\.org/(?:abs|pdf|html)/(26(?:10|11|12)\.\d{4,5})")

with open("/workspace/WuBuPreTrain/research/raw_q4_2026_pool.json", "r", encoding="utf-8") as f:
    pool_list = json.load(f)
papers = {p["id"]: p for p in pool_list}

def fetch_json(url, timeout=15):
    req = urllib.request.Request(url, headers={"User-Agent": "WuBuResearchHarvester/1.0"})
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            time.sleep(0.8)
    return None

extra_queries = [
    'site:arxiv.org "2610." OR "2611." OR "2612." "hyperbolic" OR "Lorentz" OR "Poincare" neural network OR transformer',
    'site:arxiv.org "2610." OR "2611." OR "2612." "Riemannian" OR "manifold" OR "geodesic" representation learning OR attention',
    'site:arxiv.org "2610." OR "2611." OR "2612." "byte-level" OR "character-level" OR "dynamic patching" OR "subword" language model',
    'site:arxiv.org "2610." OR "2611." OR "2612." "tokenizer-free" OR "byte latent" OR "hierarchical tokenization" LLM',
]

found_ids = set()
for q in extra_queries:
    try:
        proc = subprocess.run(["/home/box/.cargo/bin/keenable", "search", q, "-p"], capture_output=True, text=True, timeout=30)
        out = proc.stdout + "\n" + proc.stderr
        for m in URL_ARXIV_RE.finditer(out):
            found_ids.add(m.group(1))
        for m in re.finditer(r"\b(26(?:10|11|12)\.\d{4,5})\b", out):
            found_ids.add(m.group(1))
    except Exception as e:
        print("Keenable extra err:", e)

missing = sorted(pid for pid in found_ids if pid not in papers and ARXIV_RE.match(pid))
print(f"Extra Keenable found {len(found_ids)} IDs ({len(missing)} new).")

def fetch_meta(pid):
    data = fetch_json(f"https://huggingface.co/api/papers/{pid}")
    if isinstance(data, dict) and data.get("title"):
        return {
            "id": pid,
            "title": (data.get("title") or "").strip().replace("\n", " "),
            "summary": (data.get("summary") or "").strip().replace("\n", " "),
            "ai_summary": (data.get("ai_summary") or "").strip().replace("\n", " "),
            "ai_keywords": data.get("ai_keywords") or [],
            "upvotes": int(data.get("upvotes") or 0),
            "publishedAt": data.get("publishedAt") or "",
            "githubRepo": data.get("githubRepo") or "",
            "githubStars": int(data.get("githubStars") or 0),
            "month": "2026-" + pid[2:4],
            "url": f"https://arxiv.org/abs/{pid}",
            "hf_url": f"https://huggingface.co/papers/{pid}",
            "source": "keenable+hf_api",
            "featured_date": "",
        }
    try:
        req = urllib.request.Request(f"https://arxiv.org/abs/{pid}", headers={"User-Agent": "WuBuResearchHarvester/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
        tm = re.search(r'<meta name="citation_title" content="([^"]+)"', html)
        am = re.search(r'<meta name="citation_abstract" content="([^"]+)"', html)
        if not am:
            am = re.search(r'<blockquote class="abstract mathjax">.*?<span class="descriptor">Abstract:</span>(.*?)</blockquote>', html, re.S)
        if tm:
            title = re.sub(r"\s+", " ", tm.group(1)).strip()
            summary = re.sub(r"<[^>]+>", "", am.group(1)) if am else ""
            summary = re.sub(r"\s+", " ", summary).strip()
            return {
                "id": pid,
                "title": title,
                "summary": summary,
                "ai_summary": "",
                "ai_keywords": [],
                "upvotes": 0,
                "publishedAt": "",
                "githubRepo": "",
                "githubStars": 0,
                "month": "2026-" + pid[2:4],
                "url": f"https://arxiv.org/abs/{pid}",
                "hf_url": f"https://huggingface.co/papers/{pid}",
                "source": "keenable+arxiv_abs",
                "featured_date": "",
            }
    except Exception:
        pass
    return None

if missing:
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for m in ex.map(fetch_meta, missing):
            if m and m["title"]:
                papers[m["id"]] = m

with open("/workspace/WuBuPreTrain/research/raw_q4_2026_pool.json", "w", encoding="utf-8") as f:
    json.dump(list(papers.values()), f, indent=2, ensure_ascii=False)

CATEGORIES = [
    "1. Looped / Recursive-Depth & Latent Reasoning",
    "2. Hyperbolic, Non-Euclidean & Geometric Manifolds",
    "3. State-Space Models, Linear Attention & O(1) Memory",
    "4. Byte-Level, Subword-Free & Multi-Scale Tokenization",
    "5. Optimizers, Norm/Curvature Stabilization & Training Dynamics",
    "6. Continual Pretraining, Replay & Streaming Data Curricula",
    "7. Quantization, Low-Precision & CPU/SIMD Kernels",
    "8. Test-Time Compute, Reasoning & Small-Model Efficiency",
    "9. Compositional Architecture, MoE, Routing & World/Memory Models",
]

QUOTAS = {
    CATEGORIES[0]: 28,
    CATEGORIES[1]: 22,
    CATEGORIES[2]: 32,
    CATEGORIES[3]: 20,
    CATEGORIES[4]: 30,
    CATEGORIES[5]: 26,
    CATEGORIES[6]: 30,
    CATEGORIES[7]: 32,
    CATEGORIES[8]: 30,
}

RULES = {
    CATEGORIES[0]: [
        (r"\bloop(?:ed|ing)?\s+(?:transformer|language model|llm|attention|model)", 12),
        (r"\brecurloop\b|\brecursive\s+(?:transformer|depth|reasoning|language model|loop)", 10),
        (r"\bweight[-\s]tied\b|\bdepth\s+recurrence\b|\blatent\s+(?:reasoning|thought|chain|recurrence)", 8),
        (r"\buniversal\s+transformer\b|\bthinking\s+in\s+latent\b|\bcontinuous\s+thought", 8),
        (r"\bdepth[-\s]adaptive\b|\bearly[-\s]exit\b|\badaptive\s+computation\s+time\b", 5),
        (r"\biterative\s+refinement\b|\bfixed[-\s]point\b.*\btransformer\b", 5),
    ],
    CATEGORIES[1]: [
        (r"\bhyperbolic\b|\bpoincar[eé]\b|\blorentz(?:ian)?\s+(?:manifold|space|geometry|embedding|attention|model)", 15),
        (r"\bm[oö]bius\b|\bgyrovector\b|\briemannian\b|\bnon[-\s]euclidean\b", 13),
        (r"\bcurvature\b.*\b(?:manifold|space|ball|geometry|representation|embedding|layer)", 9),
        (r"\bproduct\s+manifold\b|\bspherical\s+manifold\b|\bgeodesic\b|\bexp(?:onential)?\s+map\b|\blog(?:arithmic)?\s+map\b", 9),
        (r"\bgeometric\s+(?:deep\s+learning|representation|manifold|latent|attention)\b", 6),
        (r"\bhyperspher(?:e|ical)\b|\bmanifold\s+(?:learning|optimization|hypothesis|geometry|projection)", 5),
    ],
    CATEGORIES[2]: [
        (r"\bstate[-\s]space\s+model|\bssm\b|\bmamba\b|\bdeltanet\b|\bgated\s+delta\b", 12),
        (r"\blinear\s+attention\b|\brwkv\b|\bretnet\b|\bgla\b|\bttt\b|\btest[-\s]time\s+training\b", 11),
        (r"\brecurrent\s+(?:state|memory|attention|transformer)\b|\bo\(1\)\s+(?:memory|state)\b", 8),
        (r"\bsub[-\s]?quadratic\b|\bhybrid\s+(?:attention|mamba|ssm)\b|\bsliding\s+window\b", 6),
        (r"\bkv[-\s]?cache\s+(?:compression|eviction|free|constant|reduction)\b|\blong[-\s]context\s+(?:recurrent|linear|memory)", 5),
        (r"\bconvolution(?:al)?\s+(?:sequence|mixer|stem|causal)\b|\bshortconv\b|\bhyena\b", 6),
    ],
    CATEGORIES[3]: [
        (r"\bbyte[-\s]level\b|\btokenizer[-\s]free\b|\bsubword[-\s]free\b|\bcharacter[-\s]level\b", 15),
        (r"\bbyte\s+latent\s+transformer\b|\bblt\b|\bh[-\s]?net\b|\bmegabyte\b|\bpatch(?:ing|ification)\b.*\bbyte", 13),
        (r"\bdynamic\s+(?:tokenization|patching|chunking)\b|\bmulti[-\s]scale\s+token|\bhierarchical\s+token", 10),
        (r"\btokeniz(?:er|ation)\b.*\b(?:compression|efficiency|vocabulary|free|byte|utf-8|entropy)", 7),
        (r"\bnext[-\s]patch\b|\bbyte[-\s]span\b|\bsuperbpe\b|\bmerg(?:e|ing)\s+token|\bsubword\b.*\b(?:vocabulary|tokeniz)", 6),
    ],
    CATEGORIES[4]: [
        (r"\bmuon\b|\bshampoo\b|\bsoap\b|\badamw\b.*\b(?:optimizer|precondition|scaling|spectral|norm)", 12),
        (r"\brmsnorm\b|\blayernorm\b|\bqk[-\s]?norm\b|\bspectral\s+norm|\bweight\s+decay\b", 8),
        (r"\boptimizer\b.*\b(?:pretrain|llm|transformer|convergence|second[-\s]order|manifold|riemannian)", 8),
        (r"\btraining\s+(?:stability|dynamics)\b|\bloss\s+spike|\bgradient\s+(?:clipping|norm|flow|explosion)", 7),
        (r"\blearning\s+rate\s+schedule|\bwarmup\b|\bwsd\b|\bscaling\s+law|\bmup\b", 6),
        (r"\bswiglu\b|\bactivation\s+function|\bresidual\s+(?:stream|connection|scaling)\b|\bhyper[-\s]?connection", 7),
    ],
    CATEGORIES[5]: [
        (r"\bcontinual\s+(?:pretraining|learning|training)\b|\bcatastrophic\s+forgetting\b", 13),
        (r"\bexperience\s+replay\b|\breplay\s+buffer\b|\bdata\s+(?:mixing|curriculum|curation|filtering|selection)\b", 9),
        (r"\bstreaming\s+(?:pretraining|learning|data|training)\b|\bonline\s+(?:learning|adaptation|pretraining)", 8),
        (r"\bpretraining\s+(?:corpus|data|dataset|mixture|recipe)\b|\bfineweb\b|\bsynthetic\s+data\s+(?:pretrain|curriculum)", 6),
        (r"\bplasticity\b.*\b(?:forgetting|continual|retention)\b|\bdomain\s+adaptation\b.*\bpretrain", 7),
    ],
    CATEGORIES[6]: [
        (r"\bquantiz(?:ation|ed)\b|\b1[-\s]?bit\b|\b1\.58[-\s]?bit\b|\bbitnet\b|\bternary\b|\bint4\b|\bint8\b|\bfp4\b|\bfp8\b|\bnvfp4\b", 12),
        (r"\bsimd\b|\bavx(?:2|512)?\b|\bcpu\s+(?:inference|kernel|gemm|training)\b|\bedge\s+(?:inference|deployment|llm)", 11),
        (r"\blow[-\s]precision\b|\bpost[-\s]training\s+quantization\b|\bquantization[-\s]aware\b|\bweight\s+compression", 8),
        (r"\bpruning\b|\bsparsity\b|\b2:4\s+sparse\b|\bfused\s+kernel\b|\bflash\s*attention\b|\bspeculative\s+decoding\b", 6),
        (r"\btokens?/s\b|\bthroughput\b.*\b(?:inference|kernel|cpu|memory[-\s]bound)", 5),
    ],
    CATEGORIES[7]: [
        (r"\btest[-\s]time\s+(?:compute|scaling|reasoning|adaptation)\b|\binference[-\s]time\s+scaling\b", 12),
        (r"\bsmall\s+language\s+model|\bslm\b|\bparameter[-\s]efficient\b.*\breasoning|\bsub[-\s]?billion\b|\bcompact\s+llm", 10),
        (r"\bqwen\b|\bgemma\b|\bphi[-\s]?[34]\b|\bsmollm\b|\bdistill(?:ation|ed)\b.*\breasoning", 7),
        (r"\bchain[-\s]of[-\s]thought\b|\breasoning\s+(?:efficiency|compression|budget|scaling|model)\b|\brlvr\b|\bgrpo\b", 6),
        (r"\bself[-\s]improvement\b|\bverifi(?:er|able)\s+reward|\bprocess\s+reward\b", 5),
    ],
    CATEGORIES[8]: [
        (r"\bmixture\s+of\s+experts\b|\bmoe\b|\bsparse\s+routing\b|\brouter\b.*\bexpert", 11),
        (r"\bworld\s+model\b|\bepisodic\s+memory\b|\bexternal\s+memory\b|\bmemory[-\s]augmented\b|\bneural\s+memory\b", 10),
        (r"\bcompositional\b.*\b(?:architecture|generalization|representation|reasoning|modular)", 8),
        (r"\bhierarchical\s+(?:architecture|representation|memory|transformer|model)\b|\bnested\s+(?:learning|architecture|representation)", 8),
        (r"\bmulti[-\s]head\s+latent\s+attention\b|\bmla\b|\bdeep\s+seek\b|\bdeepseek\b|\bengram\b|\btitans\b", 8),
    ],
}

NEGATIVE_RE = re.compile(
    r"\b(?:3d\s+gaussian\s+splatting|text[-\s]to[-\s]video|video\s+generation|image\s+editing|diffusion\s+model.*image|protein\s+folding|radiology|pathology|clinical\s+trial|autonomous\s+driving|humanoid\s+robot|dexterous\s+manipulation|surgical|chest\s+x[-\s]ray|mri\s+segmentation|satellite\s+imagery)\b",
    re.I
)
ANCHOR_IDS = {"2612.03907", "2612.13385", "2612.21644", "2612.21667"}

scored = []
for p in papers.values():
    if not p.get("title"):
        continue
    text = f"{p['title']} {p.get('ai_summary','')} {p.get('summary','')} {' '.join(p.get('ai_keywords') or [])}".lower()
    title_l = p["title"].lower()
    cat_scores = {}
    for cat, rules in RULES.items():
        s = 0.0
        for pat, w in rules:
            if re.search(pat, title_l, re.I):
                s += w * 1.8
            elif re.search(pat, text, re.I):
                s += w
        cat_scores[cat] = s
    best_cat = max(cat_scores, key=cat_scores.get)
    best_s = cat_scores[best_cat]
    if best_s <= 0 and p["id"] not in ANCHOR_IDS:
        continue
    neg_pen = 12.0 if NEGATIVE_RE.search(title_l) else (4.0 if NEGATIVE_RE.search(text) else 0.0)
    upvotes = p.get("upvotes", 0)
    stars = p.get("githubStars", 0)
    signal_bonus = 3.5 * math.log1p(upvotes) + 1.2 * math.log1p(stars)
    if p["id"] in ANCHOR_IDS:
        signal_bonus += 50.0
        best_cat = CATEGORIES[0]
        best_s = max(best_s, 30.0)
    elif p.get("source", "").startswith("keenable"):
        signal_bonus += 6.0
    total_score = best_s + signal_bonus - neg_pen
    if total_score < 5.0 and p["id"] not in ANCHOR_IDS:
        continue
    scored.append({
        **p,
        "category": best_cat,
        "cat_score": round(best_s, 2),
        "total_score": round(total_score, 2),
    })

by_cat = {c: [] for c in CATEGORIES}
for p in scored:
    by_cat[p["category"]].append(p)
for c in CATEGORIES:
    by_cat[c].sort(key=lambda x: (x["total_score"], x["upvotes"]), reverse=True)

selected = []
selected_ids = set()
shortfall = 0
for c in CATEGORIES:
    q = QUOTAS[c]
    take = by_cat[c][:q]
    for p in take:
        selected.append(p)
        selected_ids.add(p["id"])
    if len(take) < q:
        shortfall += (q - len(take))

if shortfall > 0:
    leftovers = [p for p in scored if p["id"] not in selected_ids]
    leftovers.sort(key=lambda x: (x["total_score"], x["upvotes"]), reverse=True)
    for p in leftovers[:shortfall]:
        selected.append(p)
        selected_ids.add(p["id"])

assert len(selected) == 250, f"Expected 250, got {len(selected)}"
assert len(selected_ids) == 250, "Duplicate IDs!"

# Sort selected by total_score desc to assign rank 1..250
selected.sort(key=lambda x: (x["total_score"], x["upvotes"]), reverse=True)
for idx, p in enumerate(selected, 1):
    p["rank"] = idx

out_path = "/workspace/WuBuPreTrain/research/selected_250_raw.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(selected, f, indent=2, ensure_ascii=False)

print(f"Selected {len(selected)} unique verified Q4 2026 papers!")
print("By category:")
cat_counts = Counter(p["category"] for p in selected)
for c in CATEGORIES:
    print(f"  {c}: {cat_counts[c]}")
print("By month:", sorted(Counter(p["month"] for p in selected).items()))
