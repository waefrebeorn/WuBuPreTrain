#!/usr/bin/env python3
import json
import re
from collections import Counter

with open("/workspace/WuBuPreTrain/research/raw_q4_2026_pool.json", "r", encoding="utf-8") as f:
    pool = json.load(f)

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

# Each rule: (regex, weight)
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
        (r"\bhyperbolic\b|\bpoincar[eé]\b|\blorentz(?:ian)?\s+(?:manifold|space|geometry|embedding|attention|model)", 14),
        (r"\bm[oö]bius\b|\bgyrovector\b|\briemannian\b|\bnon[-\s]euclidean\b", 12),
        (r"\bcurvature\b.*\b(?:manifold|space|ball|geometry|representation|embedding|layer)", 8),
        (r"\bproduct\s+manifold\b|\bspherical\s+manifold\b|\bgeodesic\b|\bexp(?:onential)?\s+map\b|\blog(?:arithmic)?\s+map\b", 8),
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
        (r"\bbyte[-\s]level\b|\btokenizer[-\s]free\b|\bsubword[-\s]free\b|\bcharacter[-\s]level\b", 14),
        (r"\bbyte\s+latent\s+transformer\b|\bblt\b|\bh[-\s]?net\b|\bmegabyte\b|\bpatch(?:ing|ification)\b.*\bbyte", 12),
        (r"\bdynamic\s+(?:tokenization|patching|chunking)\b|\bmulti[-\s]scale\s+token|\bhierarchical\s+token", 9),
        (r"\btokeniz(?:er|ation)\b.*\b(?:compression|efficiency|vocabulary|free|byte|utf-8|entropy)", 6),
        (r"\bnext[-\s]patch\b|\bbyte[-\s]span\b|\bsuperbpe\b|\bmerg(?:e|ing)\s+token", 6),
    ],
    CATEGORIES[4]: [
        (r"\bmuon\b|\bshampoo\b|\bsoap\b|\badamw\b.*\b(?:optimizer|precondition|scaling|spectral|norm)", 12),
        (r"\brmsnorm\b|\blayernorm\b|\bqk[-\s]?norm\b|\bspectral\s+norm|\bweight\s+decay\b", 8),
        (r"\boptimizer\b.*\b(?:pretrain|llm|transformer|convergence|second[-\s]order|manifold|riemannian)", 8),
        (r"\btraining\s+(?:stability|dynamics)\b|\bloss\s+spike|\bgradient\s+(?:clipping|norm|flow|explosion)", 7),
        (r"\blearning\s+rate\s+schedule|\bwarmup\b|\bwsd\b|\bscaling\s+law|\bmup\b|\bmu-p\b", 6),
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

# Filter out purely non-ML / pure vision-only / medical / robotics-only papers unless they have strong architecture/WuBu signal
NEGATIVE_RE = re.compile(
    r"\b(?:3d\s+gaussian\s+splatting|text[-\s]to[-\s]video|video\s+generation|image\s+editing|diffusion\s+model.*image|protein\s+folding|radiology|pathology|clinical\s+trial|autonomous\s+driving|humanoid\s+robot|dexterous\s+manipulation|surgical|chest\s+x[-\s]ray|mri\s+segmentation|satellite\s+imagery)\b",
    re.I
)

ANCHOR_IDS = {"2612.03907", "2612.13385", "2612.21644", "2612.21667"}

scored = []
for p in pool:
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
    # Signal bonus: log-scaled upvotes + github stars + anchor boost
    import math
    signal_bonus = 3.5 * math.log1p(upvotes) + 1.2 * math.log1p(stars)
    if p["id"] in ANCHOR_IDS:
        signal_bonus += 50.0
        best_cat = CATEGORIES[0]
        best_s = max(best_s, 30.0)
    elif p.get("source", "").startswith("keenable"):
        signal_bonus += 6.0

    total_score = best_s + signal_bonus - neg_pen
    if total_score < 6.0 and p["id"] not in ANCHOR_IDS:
        continue

    scored.append({
        **p,
        "best_cat": best_cat,
        "cat_score": round(best_s, 2),
        "total_score": round(total_score, 2),
        "cat_scores": {k: round(v, 1) for k, v in cat_scores.items() if v > 0},
    })

print(f"Total relevant scored candidates: {len(scored)}")
by_cat = Counter(p["best_cat"] for p in scored)
for c in CATEGORIES:
    print(f"  {c}: {by_cat[c]} candidates")

# Check anchors
for aid in sorted(ANCHOR_IDS):
    found = [p for p in scored if p["id"] == aid]
    print(f"Anchor {aid}: {'FOUND -> ' + found[0]['title'][:70] if found else 'MISSING'}")

# Check month distribution of top 300
scored.sort(key=lambda x: x["total_score"], reverse=True)
print("Top 300 by month:", Counter(p["month"] for p in scored[:300]))
print("Top 10 overall:")
for p in scored[:10]:
    print(f"  [{p['id']}] (score={p['total_score']}, up={p['upvotes']}, cat={p['best_cat'][:22]}) {p['title'][:75]}")
