#!/usr/bin/env python3
import concurrent.futures
import datetime
import json
import re
import subprocess
import time
import urllib.request
import urllib.error

ARXIV_RE = re.compile(r"^26(10|11|12)\.\d{4,5}$")
URL_ARXIV_RE = re.compile(r"arxiv\.org/(?:abs|pdf|html)/(26(?:10|11|12)\.\d{4,5})")

def fetch_json(url, timeout=20):
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "WuBuResearchHarvester/1.0 (+https://github.com/waefrebeorn/WuBuPreTrain)"}
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            if attempt == 2:
                return None
            time.sleep(1.0 * (attempt + 1))
    return None

def fetch_hf_day(date_str):
    url = f"https://huggingface.co/api/daily_papers?date={date_str}"
    data = fetch_json(url, timeout=25)
    if not isinstance(data, list):
        return []
    return data

def main():
    start = datetime.date(2026, 10, 1)
    end = datetime.date(2026, 12, 24)
    dates = []
    cur = start
    while cur <= end:
        dates.append(cur.isoformat())
        cur += datetime.timedelta(days=1)

    papers = {}
    days_with_data = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(fetch_hf_day, dates))

    for date_str, items in zip(dates, results):
        if items:
            days_with_data += 1
        for item in items:
            p = item.get("paper") or {}
            pid = (p.get("id") or "").strip()
            if not ARXIV_RE.match(pid):
                continue
            month = "2026-" + pid[2:4]
            upvotes = int(p.get("upvotes") or item.get("upvotes") or 0)
            existing = papers.get(pid)
            if existing is None or upvotes > existing["upvotes"]:
                papers[pid] = {
                    "id": pid,
                    "title": (p.get("title") or item.get("title") or "").strip().replace("\n", " "),
                    "summary": (p.get("summary") or item.get("summary") or "").strip().replace("\n", " "),
                    "ai_summary": (p.get("ai_summary") or "").strip().replace("\n", " "),
                    "ai_keywords": p.get("ai_keywords") or [],
                    "upvotes": upvotes,
                    "publishedAt": p.get("publishedAt") or item.get("publishedAt") or "",
                    "githubRepo": p.get("githubRepo") or "",
                    "githubStars": int(p.get("githubStars") or 0),
                    "month": month,
                    "url": f"https://arxiv.org/abs/{pid}",
                    "hf_url": f"https://huggingface.co/papers/{pid}",
                    "source": "hf_daily_papers",
                    "featured_date": date_str,
                }

    print(f"HF Daily Papers: {days_with_data}/{len(dates)} days returned data, {len(papers)} unique Q4 2026 arXiv papers.")

    # Keenable targeted queries for specialized WuBu domains (especially looped transformers, hyperbolic, byte-level, etc.)
    keenable_queries = [
        'site:arxiv.org "2612." OR "2611." OR "2610." "looped transformer" OR "recursive transformer" OR "latent reasoning"',
        'site:arxiv.org "2612." OR "2611." OR "2610." "hyperbolic" OR "Poincare ball" OR "Riemannian manifold" language model',
        'site:arxiv.org "2612." OR "2611." OR "2610." "state space model" OR "linear attention" OR "Mamba" OR "DeltaNet"',
        'site:arxiv.org "2612." OR "2611." OR "2610." "byte-level" OR "tokenizer-free" OR "subword-free" language model',
        'site:arxiv.org "2612." OR "2611." OR "2610." "Muon" OR "optimizer" OR "curvature" OR "RMSNorm" pretraining',
        'site:arxiv.org "2612." OR "2611." OR "2610." "continual pretraining" OR "catastrophic forgetting" OR "experience replay"',
        'site:arxiv.org "2612." OR "2611." OR "2610." "quantization" OR "1-bit" OR "ternary" OR "AVX" OR "SIMD" CPU inference',
        'site:arxiv.org "2612." OR "2611." OR "2610." "test-time scaling" OR "small language model" OR "Qwen" reasoning',
    ]

    keenable_ids = set(["2612.03907", "2612.13385", "2612.21644", "2612.21667"])
    for q in keenable_queries:
        try:
            proc = subprocess.run(
                ["/home/box/.cargo/bin/keenable", "search", q, "-p"],
                capture_output=True, text=True, timeout=30
            )
            out = proc.stdout + "\n" + proc.stderr
            for m in URL_ARXIV_RE.finditer(out):
                keenable_ids.add(m.group(1))
            for m in re.finditer(r"\b(26(?:10|11|12)\.\d{4,5})\b", out):
                keenable_ids.add(m.group(1))
        except Exception as e:
            print("Keenable query error:", e)

    missing_ids = sorted(pid for pid in keenable_ids if pid not in papers and ARXIV_RE.match(pid))
    print(f"Keenable discovered {len(keenable_ids)} Q4 IDs ({len(missing_ids)} not yet in HF daily pool). Fetching metadata...")

    def fetch_paper_meta(pid):
        # Try HF papers API first
        data = fetch_json(f"https://huggingface.co/api/papers/{pid}", timeout=15)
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
        # Fallback: fetch arxiv.org/abs/<pid> HTML title and abstract
        try:
            req = urllib.request.Request(
                f"https://arxiv.org/abs/{pid}",
                headers={"User-Agent": "WuBuResearchHarvester/1.0"}
            )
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

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        meta_results = list(ex.map(fetch_paper_meta, missing_ids))

    added = 0
    for m in meta_results:
        if m and m["title"]:
            papers[m["id"]] = m
            added += 1
    print(f"Added {added} verified Keenable papers. Total pool: {len(papers)}")

    by_month = {}
    for p in papers.values():
        by_month[p["month"]] = by_month.get(p["month"], 0) + 1
    print("By month:", sorted(by_month.items()))

    out_path = "/workspace/WuBuPreTrain/research/raw_q4_2026_pool.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(list(papers.values()), f, indent=2, ensure_ascii=False)
    print(f"Saved raw pool to {out_path}")

if __name__ == "__main__":
    main()
