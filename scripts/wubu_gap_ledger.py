#!/usr/bin/env python3
"""WuBu gap ledger.

Aggregates every source of truth for open WuBu gaps into one ranked,
machine-readable ledger (``obj/gate/gap_ledger.json``) and a human-readable
document (``docs/GAP_LEDGER.md``), and compounds rounds via a committed state
file (``research/gap_ledger_state.json``).

Sources of truth:

* ``config/usable_targets.json`` + the ``scripts/wubu_usable_scorecard.py`` JSON
  artifact (failing and unmeasured usable-model targets),
* ``data/atlas/atlas.json`` + ``obj/gate/domain_bpc.json`` (per-domain held-out
  BPC and atlas val-shard coverage),
* ``docs/NOW.md`` / ``README.md`` CONFIRMED_WEAKNESS items (D10/D11/D12, NIAH),
* ``research/devils_advocacy_docket.json`` (Devil's Advocacy Board verdicts),
* ``scripts/wubu_qwen_eval.py`` reference table + ``checkpoints/
  qwen_baseline_report.json`` (Qwen-standard eval gaps),
* ``docs/MATH_GAP_MAP.md`` and ``docs/math/*_INVENTORY.md``,
* GPU parity / throughput evidence (``docs/GPU_KERNEL_PARITY.md``, ``docs/NOW.md``),
* ``config/data_paths.json`` (data coverage gaps),
* audit gate artifacts (``obj/gate/header_gate.json``).

Every gap records: metric, current value, target value, owner goal G1-G7,
normalized distance to target, priority (distance x goal weight) and the trend
since the previous run. Missing artifacts are ``unmeasured`` -- never estimated
and never counted as passing.

Stdlib Python 3 only.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

SCHEMA = "wubu.gap_ledger/1"

# Goal weights used for the (distance to target x goal weight) ranking. G7 is
# the current owner focus; the rest keep the ledger ordered without hiding them.
GOAL_WEIGHTS = {
    "G1": 1.0,
    "G2": 0.6,
    "G3": 0.9,
    "G4": 0.6,
    "G5": 0.9,
    "G6": 0.8,
    "G7": 1.5,
}

# Areas whose gap receives a small alignment bonus inside the same distance.
AREA_ORDER = {
    "context": 0,
    "output": 1,
    "agentic": 2,
    "knowledge": 3,
    "modality": 4,
    "capacity": 5,
}

MATH_STATUS_RE = re.compile(r"\b(PRESENT-UNWIRED|MISSING|PARTIAL|WIRED)\b")
NIAH_RE = re.compile(r"(\d+)/(\d+)\s*=\s*([0-9.]+)%")
P_RE = re.compile(r"p\s*=\s*([0-9.]+)")
TOK_S_RE = re.compile(
    r"(?:(?<![0-9A-Za-z.])([0-9]+(?:\.[0-9]+)?)\s*tok/s|tok/s\s*([0-9]+(?:\.[0-9]+)?))")
VAL_BPC_RE = re.compile(r"val BPC\s+([0-9.]+)")
FINEWEB_BPC_RE = re.compile(r"fineweb\s+([0-9.]+)")


def _last_tok_s(text):
    """Latest recorded tok/s, matched on either side of the unit only.

    Bare ``[0-9.]+ tok/s`` also matched the BPC number in lines like
    ``valBPC5.4189 tok/s2344``; require a boundary or the unit prefix.
    """
    values = []
    for left, right in TOK_S_RE.findall(text):
        value = left or right
        if value:
            values.append(float(value))
    return values[-1] if values else None


def _load_json(path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


def _read_text(path):
    try:
        return Path(path).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def _niah_evidence(text):
    """Return (recall, p_value, snippet) from NIAH-recall lines only."""
    recall = None
    p_value = None
    snippet = ""
    for line in text.splitlines():
        lowered = line.lower()
        if "niah" not in lowered and "recall" not in lowered:
            continue
        match = NIAH_RE.search(line)
        if not match:
            continue
        recall = float(match.group(3)) / 100.0
        snippet = match.group(0)
        p_match = P_RE.search(line)
        p_value = float(p_match.group(1)) if p_match else None
    return recall, p_value, snippet


def _split_md_row(line):
    """Split a markdown table row on unescaped pipes."""
    row = line.strip()
    if row.startswith("|"):
        row = row[1:]
    if row.endswith("|"):
        row = row[:-1]
    cells = []
    current = []
    index = 0
    while index < len(row):
        char = row[index]
        if char == "\\" and index + 1 < len(row):
            current.append(char)
            current.append(row[index + 1])
            index += 2
            continue
        if char == "|":
            cells.append("".join(current))
            current = []
            index += 1
            continue
        current.append(char)
        index += 1
    cells.append("".join(current))
    return [cell.strip() for cell in cells]


def _inventory_status_counts(text):
    """Count status tokens in the Status column of inventory table rows."""
    unwired = 0
    missing = 0
    status_index = None
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            status_index = None
            continue
        cells = _split_md_row(stripped)
        if status_index is None:
            lowered = [cell.lower() for cell in cells]
            if "status" in lowered:
                status_index = lowered.index("status")
            continue
        cell = cells[status_index] if status_index < len(cells) else ""
        tokens = MATH_STATUS_RE.findall(cell)
        unwired += tokens.count("PRESENT-UNWIRED")
        missing += tokens.count("MISSING")
    return unwired, missing


def normalized_distance(current, target, comparator):
    """Remaining distance to target in [0, 1]; None current => 1.0."""
    if current is None or target is None:
        return 1.0
    try:
        cur = float(current)
        tgt = float(target)
    except (TypeError, ValueError):
        return 0.0 if current == target else 1.0
    if comparator == ">=":
        if tgt == 0.0:
            return 0.0 if cur >= 0.0 else 1.0
        return min(1.0, max(0.0, (tgt - cur) / abs(tgt)))
    if comparator == "<=":
        if tgt == 0.0:
            return 0.0 if cur <= 0.0 else 1.0
        return min(1.0, max(0.0, (cur - tgt) / abs(tgt)))
    if comparator == "==":
        return 0.0 if cur == tgt else 1.0
    return 1.0


def make_gap(gap_id, source, goal, metric, current, target, comparator,
             unit="", status=None, required=False, note=""):
    distance = normalized_distance(current, target, comparator)
    if status is None:
        if current is None or target is None:
            status = "unmeasured"
        elif distance <= 0.0:
            status = "pass"
        else:
            status = "fail"
    weight = GOAL_WEIGHTS.get(goal, 1.0)
    return {
        "id": gap_id,
        "source": source,
        "goal": goal,
        "metric": metric,
        "current": current,
        "target": target,
        "comparator": comparator,
        "unit": unit,
        "status": status,
        "required": bool(required),
        "distance": round(distance, 6),
        "weight": weight,
        "priority": round(distance * weight, 6),
        "trend": "new",
        "note": note,
    }


def collect_usable_targets(root, scorecard_path):
    gaps = []
    cfg = _load_json(root / "config" / "usable_targets.json")
    if not isinstance(cfg, dict):
        return gaps
    scorecard = _load_json(scorecard_path)
    by_id = {}
    if isinstance(scorecard, dict) and isinstance(scorecard.get("targets"), list):
        for row in scorecard["targets"]:
            if isinstance(row, dict) and row.get("id"):
                by_id[row["id"]] = row
    goal = cfg.get("goal", "G7")
    for tgt in cfg.get("targets", []):
        tid = tgt.get("id")
        if not tid:
            continue
        row = by_id.get(tid)
        current = row.get("current") if row else None
        status = row.get("status") if row else "unmeasured"
        note = ""
        if row is None:
            note = "scorecard artifact missing; run scripts/wubu_usable_scorecard.py"
        elif row.get("note"):
            note = str(row.get("note"))
        gap = make_gap(
            "scorecard." + tid,
            "usable_scorecard",
            goal,
            tgt.get("title") or tid,
            current,
            tgt.get("target"),
            tgt.get("comparator", ">="),
            unit=tgt.get("unit", ""),
            status=status,
            required=tgt.get("required", False),
            note=note,
        )
        gap["area"] = tgt.get("area", "")
        gaps.append(gap)
    return gaps


def _domain_bpc_map(payload):
    if not isinstance(payload, dict):
        return {}
    src = payload.get("domains") if isinstance(payload.get("domains"), dict) else payload
    out = {}
    for domain, value in src.items():
        if isinstance(value, dict):
            value = value.get("bpc", value.get("val_bpc"))
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            out[domain] = float(value)
    return out


def collect_domain_bpc(root, domain_bpc_path):
    gaps = []
    atlas = _load_json(root / "data" / "atlas" / "atlas.json") or {}
    domains = sorted((atlas.get("domains") or {}).keys())
    bpc = _domain_bpc_map(_load_json(domain_bpc_path))
    measured = [d for d in domains if d in bpc]
    gaps.append(make_gap(
        "domain_bpc.measured_domains",
        "data_atlas",
        "G1",
        "atlas domains with a measured held-out BPC",
        len(measured),
        len(domains),
        ">=",
        unit="domains",
        note="artifact obj/gate/domain_bpc.json (scripts/data_cron.py --daily-bpc)",
    ))
    for domain in domains:
        val = bpc.get(domain)
        gaps.append(make_gap(
            "domain_bpc." + domain,
            "data_atlas",
            "G1",
            "held-out BPC (%s)" % domain,
            val,
            None,
            "<=",
            unit="BPC",
            status="unmeasured" if val is None else "measured",
            note="per-domain held-out val BPC",
        ))
    val_shards = atlas.get("val") or {}
    present = 0
    for entry in val_shards.values():
        if isinstance(entry, dict) and entry.get("path"):
            if (root / entry["path"]).is_file():
                present += 1
    gaps.append(make_gap(
        "data_atlas.val_shards_present",
        "data_atlas",
        "G1",
        "atlas held-out val shards present on disk",
        present,
        len(val_shards),
        ">=",
        unit="shards",
        note="data/val/atlas_*.txt",
    ))
    return gaps


def collect_confirmed_weakness(root):
    gaps = []
    docket = _load_json(root / "research" / "devils_advocacy_docket.json") or {}
    charges = docket.get("charges") or []
    readme = _read_text(root / "README.md")
    now = _read_text(root / "docs" / "NOW.md")
    text = readme + "\n" + now
    for charge in charges:
        if charge.get("judge_verdict") != "CONFIRMED_WEAKNESS":
            continue
        cid = str(charge.get("id", "?")).lower()
        gaps.append(make_gap(
            "weakness." + cid,
            "confirmed_weakness",
            "G1",
            "%s (%s): %s" % (
                charge.get("id", "?"),
                charge.get("category", "?"),
                str(charge.get("critic_charge", ""))[:120],
            ),
            0,
            1,
            ">=",
            unit="cleared (p<0.05)",
            status="fail",
            note=str(charge.get("recommended_fix", ""))[:200],
        ))
    niah_recall, niah_p, niah_snippet = _niah_evidence(text)
    note = "live NIAH stays CONFIRMED_WEAKNESS until recall >= 0.90 and p <= 0.05"
    if niah_snippet:
        note += "; current %s" % niah_snippet
    if niah_p is not None:
        note += " (p = %s)" % niah_p
    gaps.append(make_gap(
        "weakness.niah_live_recall",
        "confirmed_weakness",
        "G7",
        "trained multi-needle NIAH recall at 1M tokens",
        niah_recall,
        0.90,
        ">=",
        unit="fraction",
        note=note,
    ))
    gaps.append(make_gap(
        "weakness.niah_live_significance",
        "confirmed_weakness",
        "G7",
        "one-sided chance-test p-value for the live NIAH recall",
        niah_p,
        0.05,
        "<=",
        unit="p",
        note="parsed from the NIAH recall line only; must be reported on that line",
    ))
    return gaps


def collect_devils_board(root):
    gaps = []
    docket = _load_json(root / "research" / "devils_advocacy_docket.json")
    if not isinstance(docket, dict):
        return gaps
    counts = docket.get("verdict_counts") or {}
    confirmed = int(counts.get("CONFIRMED_WEAKNESS", 0))
    total = int(docket.get("n_charges", sum(
        int(v) for v in counts.values() if isinstance(v, (int, float)))))
    gaps.append(make_gap(
        "board.confirmed_weakness_charges",
        "devils_advocacy",
        "G5",
        "Devil's Advocacy Board CONFIRMED_WEAKNESS charges (of %d)" % total,
        confirmed,
        0,
        "<=",
        unit="charges",
        note=str(docket.get("board", "")),
    ))
    return gaps


def _qwen_reference_benchmarks(root):
    source = _read_text(root / "scripts" / "wubu_qwen_eval.py")
    block = re.search(r"^QWEN3_0_6B_BASE\s*=\s*\{(.*?)^\}", source, re.S | re.M)
    if not block:
        return []
    names = []
    for name, value in re.findall(r'"([A-Za-z0-9_]+)"\s*:\s*(None|[0-9.]+)', block.group(1)):
        if value != "None":
            names.append(name)
    return names


def _qwen_measured(root):
    report = _load_json(root / "checkpoints" / "qwen_baseline_report.json")
    if not isinstance(report, dict):
        return {}
    rows = report.get("benchmarks")
    out = {}
    if isinstance(rows, dict):
        for name, row in rows.items():
            if isinstance(row, dict):
                score = row.get("score")
                if isinstance(score, (int, float)):
                    out[name] = score
    elif isinstance(rows, list):
        for row in rows:
            if isinstance(row, dict):
                name = row.get("name") or row.get("benchmark") or row.get("task")
                score = row.get("score")
                if name and isinstance(score, (int, float)):
                    out[name] = score
    return out


def collect_qwen_eval(root):
    gaps = []
    reference = _qwen_reference_benchmarks(root)
    if not reference:
        return gaps
    measured = _qwen_measured(root)
    hit = [name for name in reference if name in measured]
    gaps.append(make_gap(
        "qwen_eval.measured_benchmarks",
        "qwen_eval",
        "G1",
        "Qwen3 base-standard benchmarks measured in this worktree",
        len(hit),
        len(reference),
        ">=",
        unit="benchmarks",
        note="checkpoints/qwen_baseline_report.json; reference " + ",".join(reference[:5]) + ",...",
    ))
    missing = [name for name in reference if name not in measured]
    if missing:
        gaps.append(make_gap(
            "qwen_eval.unmeasured_benchmarks",
            "qwen_eval",
            "G1",
            "Qwen3 base-standard benchmarks still unmeasured",
            len(missing),
            0,
            "<=",
            unit="benchmarks",
            note="missing: " + ", ".join(missing),
        ))
    return gaps


def collect_math_gaps(root):
    gaps = []
    math_dir = root / "docs" / "math"
    if not math_dir.is_dir():
        return gaps
    unwired = 0
    missing = 0
    per_file = {}
    for path in sorted(math_dir.glob("*_INVENTORY.md")):
        text = _read_text(path)
        w, m = _inventory_status_counts(text)
        if w or m:
            per_file[path.name] = w + m
        unwired += w
        missing += m
    total = unwired + missing
    gaps.append(make_gap(
        "math.unwired_or_missing_constructs",
        "math_gap_map",
        "G1",
        "PRESENT-UNWIRED + MISSING math constructs across docs/math/*_INVENTORY.md",
        total,
        0,
        "<=",
        unit="constructs",
        note="; ".join("%s=%d" % (k, v) for k, v in per_file.items()),
    ))
    return gaps


def collect_gpu(root):
    gaps = []
    nvcc = shutil.which("nvcc")
    hipcc = shutil.which("hipcc")
    gap = make_gap(
        "gpu.device_toolchain_available",
        "gpu_parity",
        "G2",
        "device toolchain binaries installed (nvcc/hipcc; host availability, not device execution)",
        1 if (nvcc or hipcc) else 0,
        1,
        ">=",
        unit="bool",
        status="pass" if (nvcc or hipcc) else "fail",
        note="host nvcc=%s hipcc=%s" % (bool(nvcc), bool(hipcc)),
    )
    gaps.append(gap)
    parity = _load_json(root / "obj" / "gate" / "gpu_device_parity.json")
    current = None
    status = "unmeasured"
    note = "obj/gate/gpu_device_parity.json missing; device execution not measured"
    if isinstance(parity, dict):
        executed = parity.get("device_executed")
        passed = parity.get("passed", parity.get("ok"))
        if executed is True and isinstance(passed, bool):
            current = 1 if passed else 0
            status = "pass" if passed else "fail"
            note = "device_executed=true reported by %s" % parity.get(
                "source", "obj/gate/gpu_device_parity.json")
        elif executed is False:
            current = 0
            status = "fail"
            note = "gate artifact reports device_executed=false (host-only)"
        else:
            note = "gate artifact lacks device_executed=true"
    gaps.append(make_gap(
        "gpu.device_parity_documented",
        "gpu_parity",
        "G2",
        "device parity measured on a real CUDA/HIP device with a passing parity artifact",
        current,
        1,
        ">=",
        unit="bool",
        status=status,
        note=note,
    ))
    now = _read_text(root / "docs" / "NOW.md")
    tok_s = _last_tok_s(now)
    gaps.append(make_gap(
        "gpu.recorded_tok_s",
        "gpu_parity",
        "G2",
        "latest recorded CUDA training throughput (tok/s)",
        tok_s,
        None,
        ">=",
        unit="tok/s",
        status="unmeasured" if tok_s is None else "measured",
        note="parsed from docs/NOW.md",
    ))
    return gaps


def collect_data_coverage(root):
    gaps = []
    paths = _load_json(root / "config" / "data_paths.json")
    if not isinstance(paths, dict):
        return gaps
    targets = paths.get("targets") or {}
    uncovered_targets = [k for k, v in targets.items() if isinstance(v, dict) and not v.get("covered")]
    uncovered = paths.get("uncovered") or []
    total_uncovered = len(set(uncovered_targets) | set(uncovered if isinstance(uncovered, list) else []))
    gaps.append(make_gap(
        "data.uncovered_targets",
        "data_coverage",
        "G6",
        "usable targets without a data path",
        total_uncovered,
        0,
        "<=",
        unit="targets",
        note="config/data_paths.json uncovered=%s" % (uncovered,),
    ))
    covered = sum(1 for v in targets.values() if isinstance(v, dict) and v.get("covered"))
    gaps.append(make_gap(
        "data.covered_targets",
        "data_coverage",
        "G6",
        "usable targets with a train+eval data path",
        covered,
        len(targets),
        ">=",
        unit="targets",
    ))
    return gaps


def collect_audit_gates(root):
    gaps = []
    header_gate = _load_json(root / "obj" / "gate" / "header_gate.json")
    if isinstance(header_gate, dict):
        ok = header_gate.get("ok")
        if ok is None:
            ok = header_gate.get("passed")
        if ok is None:
            code = header_gate.get("exit_code")
            ok = code == 0 if code is not None else None
        if ok is None:
            current, status = None, "unmeasured"
        else:
            current = 1 if ok else 0
            status = "pass" if ok else "fail"
    else:
        current, status = None, "unmeasured"
    gaps.append(make_gap(
        "audit.header_gate",
        "audit_gate",
        "G5",
        "public header isolation + gate manifest gate passes",
        current,
        1,
        ">=",
        unit="bool",
        status=status,
        note="obj/gate/header_gate.json (./scripts/check_all_headers.sh --json)",
    ))
    return gaps


def collect_gaps(root, scorecard_path, domain_bpc_path):
    gaps = []
    gaps.extend(collect_usable_targets(root, scorecard_path))
    gaps.extend(collect_domain_bpc(root, domain_bpc_path))
    gaps.extend(collect_confirmed_weakness(root))
    gaps.extend(collect_devils_board(root))
    gaps.extend(collect_qwen_eval(root))
    gaps.extend(collect_math_gaps(root))
    gaps.extend(collect_gpu(root))
    gaps.extend(collect_data_coverage(root))
    gaps.extend(collect_audit_gates(root))
    return gaps


def covered_gap_ids(root):
    covered = {}
    for path in sorted((root / "research").glob("math_cards*.json")):
        try:
            cards = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(cards, list):
            continue
        for card in cards:
            if not isinstance(card, dict):
                continue
            ids = []
            for key in ("gap", "gap_id"):
                if card.get(key):
                    ids.append(card[key])
            for key in ("also_fixes", "gaps"):
                extra = card.get(key)
                if isinstance(extra, list):
                    ids.extend(str(item) for item in extra if item)
            for gid in ids:
                covered[gid] = card.get("id", path.name)
    return covered


def apply_trends(gaps, prev_state):
    for gap in gaps:
        prev = prev_state.get(gap["id"]) if isinstance(prev_state, dict) else None
        if not isinstance(prev, dict) or prev.get("distance") is None:
            gap["trend"] = "new"
            continue
        delta = gap["distance"] - float(prev["distance"])
        if delta < -1e-9:
            gap["trend"] = "improved"
        elif delta > 1e-9:
            gap["trend"] = "regressed"
        else:
            gap["trend"] = "flat"


def sort_key(gap):
    return (
        -gap["priority"],
        -int(bool(gap["required"])),
        AREA_ORDER.get(gap.get("area", ""), 9),
        gap["id"],
    )


def top_uncovered_gaps(gaps, covered, limit=5):
    """Ranked uncovered gaps that already have a measurement.

    Unmeasured gaps all carry distance 1.0, so ranking them would push
    blindness to the top.  They are collected separately by
    ``measure_first_gaps`` and must be measured before they can be researched.
    """
    out = []
    for gap in sorted(gaps, key=sort_key):
        if gap["status"] not in ("fail", "measured"):
            continue
        if gap["id"] in covered:
            continue
        if gap["distance"] <= 0.0:
            continue
        out.append(gap)
        if len(out) >= limit:
            break
    return out


def measure_first_gaps(gaps, covered=None, limit=None):
    """Unmeasured gaps, highest priority first.

    Coverage by a research card never removes an unmeasured target from this
    queue: an unmeasured gap must be measured before it can be researched.
    """
    out = []
    for gap in sorted(gaps, key=sort_key):
        if gap["status"] != "unmeasured":
            continue
        out.append(gap)
        if limit is not None and len(out) >= limit:
            break
    return out


def load_rounds(root):
    data = _load_json(root / "research" / "gap_ledger_rounds.json")
    if not isinstance(data, list):
        return []
    return sorted(data, key=lambda entry: entry.get("round", 0), reverse=True)


def _card_round_key(path):
    match = re.search(r"math_cards_gaps_(\d+)\.json$", path.name)
    if not match:
        return (1, 0, path.name)
    return (0, -int(match.group(1)), path.name)


def load_gap_cards(root):
    out = []
    for path in sorted((root / "research").glob("math_cards_gaps_*.json"),
                       key=_card_round_key):
        cards = _load_json(path)
        if isinstance(cards, list):
            out.append((path.name, cards))
    return out


def _fmt(value):
    if value is None:
        return "unmeasured"
    if isinstance(value, float):
        if value == int(value) and abs(value) < 1e15:
            return str(int(value))
        return ("%g" % value)
    return str(value)


def render_markdown(payload, gaps, top_gaps, rounds, covered, card_sets=None,
                    measure_first=None):
    lines = []
    lines.append("# WuBu Gap Ledger")
    lines.append("")
    lines.append(
        "_Generated %s by `scripts/wubu_gap_ledger.py` from the live sources of "
        "truth. Rerun the script after every round; never hand-edit this file._"
        % payload["generated_at"]
    )
    lines.append("")
    lines.append("## Round history (previous rounds' cards: wins and losses)")
    lines.append("")
    if rounds:
        for entry in rounds:
            lines.append("### Round %s - %s (%s)" % (
                entry.get("round", "?"), entry.get("lane", "?"), entry.get("date", "?")))
            if entry.get("summary"):
                lines.append("")
                lines.append(str(entry["summary"]))
            lines.append("")
            for win in entry.get("wins", []) or []:
                lines.append("- WIN: %s" % win)
            for loss in entry.get("losses", []) or []:
                lines.append("- LOSS: %s" % loss)
            lines.append("")
    else:
        lines.append("No earlier gap-round cards recorded (round 1 baseline).")
        lines.append("")
    if card_sets:
        for name, cards in card_sets:
            lines.append("## Gap research cards (`research/%s`)" % name)
            lines.append("")
            lines.append("| card | goal | gap | title |")
            lines.append("|---|---|---|---|")
            for card in cards:
                lines.append("| `%s` | %s | `%s` | %s |" % (
                    card.get("id", "?"), card.get("goal", "?"), card.get("gap", "?"),
                    str(card.get("title", "")).replace("|", "/")))
            lines.append("")

    lines.append("## Summary")
    lines.append("")
    counts = payload["counts"]
    lines.append(
        "- gaps: %d total, %d fail, %d unmeasured, %d pass, %d measured"
        % (counts["total"], counts["fail"], counts["unmeasured"], counts["pass"],
           counts.get("measured", 0))
    )
    lines.append(
        "- open priorities: top gap `%s` (priority %.3f, distance %.3f x weight %.2f)"
        % (top_gaps[0]["id"], top_gaps[0]["priority"], top_gaps[0]["distance"],
           top_gaps[0]["weight"]) if top_gaps else "- no open gaps"
    )
    lines.append("")

    lines.append("## Top gaps by (distance to target x goal weight)")
    lines.append("")
    lines.append("| rank | gap | goal | metric | current | target | distance | weight | priority | trend |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    ranked = sorted(gaps, key=sort_key)[:15]
    for idx, gap in enumerate(ranked, 1):
        lines.append("| %d | `%s` | %s | %s | %s | %s%s | %.3f | %.2f | %.3f | %s |" % (
            idx, gap["id"], gap["goal"], gap["metric"].replace("|", "/"),
            _fmt(gap["current"]), gap.get("comparator", ""), _fmt(gap["target"]),
            gap["distance"], gap["weight"], gap["priority"], gap["trend"]))
    lines.append("")

    lines.append("## Research queue (top 5 uncovered measured gaps)")
    lines.append("")
    if top_gaps:
        for gap in top_gaps:
            card = covered.get(gap["id"])
            lines.append("- `%s` (%s, priority %.3f): %s%s" % (
                gap["id"], gap["goal"], gap["priority"], gap["metric"],
                "" if card else " -> open for a research card"))
    else:
        lines.append("- none")
    lines.append("")

    lines.append("## MEASURE_FIRST queue (unmeasured gaps)")
    lines.append("")
    lines.append(
        "Unmeasured targets carry distance 1.0 and are ranked by priority only "
        "after a real measurement exists; they never enter the research queue "
        "and are never counted as passing.")
    lines.append("")
    if measure_first:
        lines.append("| gap | goal | metric | target | priority |")
        lines.append("|---|---|---|---|---|")
        for gap in measure_first:
            lines.append("| `%s` | %s | %s | %s%s | %.3f |" % (
                gap["id"], gap["goal"], gap["metric"].replace("|", "/"),
                gap.get("comparator", ""), _fmt(gap["target"]), gap["priority"]))
    else:
        lines.append("- none")
    lines.append("")

    def section(title, source):
        subset = [g for g in gaps if g["source"] == source]
        if not subset:
            return
        lines.append("### " + title)
        lines.append("")
        lines.append("| gap | goal | current | target | status | trend | note |")
        lines.append("|---|---|---|---|---|---|---|")
        for gap in sorted(subset, key=sort_key):
            if gap["status"] == "pass" and source == "usable_scorecard":
                continue
            lines.append("| `%s` | %s | %s | %s%s | %s | %s | %s |" % (
                gap["id"], gap["goal"], _fmt(gap["current"]),
                gap.get("comparator", ""), _fmt(gap["target"]), gap["status"],
                gap["trend"], str(gap.get("note", "")).replace("|", "/")[:160]))
        lines.append("")

    lines.append("## Sources of truth")
    lines.append("")
    section("Usable-model scorecard (G7, failing and unmeasured)", "usable_scorecard")
    section("Per-domain held-out BPC (data atlas)", "data_atlas")
    section("CONFIRMED_WEAKNESS (D10/D11/D12, NIAH)", "confirmed_weakness")
    section("Devil's Advocacy Board", "devils_advocacy")
    section("Qwen-standard eval gaps", "qwen_eval")
    section("Math gap map", "math_gap_map")
    section("GPU parity / throughput", "gpu_parity")
    section("Data coverage", "data_coverage")
    section("Audit gates", "audit_gate")

    lines.append("## Method")
    lines.append("")
    lines.append(
        "Priority = normalized distance to target x goal weight (G7 1.5, G1 1.0, "
        "G3 0.9, G5 0.9, G6 0.8, G2 0.6, G4 0.6). Unmeasured targets carry the "
        "maximum distance 1.0 and are never counted as passing. Trend compares "
        "the distance against `research/gap_ledger_state.json` from the previous "
        "run (new/improved/flat/regressed)."
    )
    lines.append("")
    return "\n".join(lines) + "\n"


def build(root, scorecard_path, domain_bpc_path, prev_state):
    gaps = collect_gaps(root, scorecard_path, domain_bpc_path)
    apply_trends(gaps, prev_state)
    covered = covered_gap_ids(root)
    top_gaps = top_uncovered_gaps(gaps, covered, limit=5)
    measure_first = measure_first_gaps(gaps, covered)
    counts = {
        "total": len(gaps),
        "fail": sum(1 for g in gaps if g["status"] == "fail"),
        "unmeasured": sum(1 for g in gaps if g["status"] == "unmeasured"),
        "pass": sum(1 for g in gaps if g["status"] == "pass"),
        "measured": sum(1 for g in gaps if g["status"] == "measured"),
    }
    payload = {
        "schema": SCHEMA,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "goal_weights": GOAL_WEIGHTS,
        "counts": counts,
        "top_gaps": [g["id"] for g in top_gaps],
        "measure_first": [g["id"] for g in measure_first],
        "gaps": sorted(gaps, key=sort_key),
    }
    rounds = load_rounds(root)
    card_sets = load_gap_cards(root)
    markdown = render_markdown(payload, gaps, top_gaps, rounds, covered,
                               card_sets if card_sets else None,
                               measure_first=measure_first)
    return payload, markdown


def _state_from_payload(payload):
    return {
        g["id"]: {"current": g["current"], "distance": g["distance"], "status": g["status"]}
        for g in payload["gaps"]
    }


def run(root, scorecard_path, domain_bpc_path, state_path, out_md, out_json,
        write_state=True):
    prev = _load_json(state_path) or {}
    payload, markdown = build(root, scorecard_path, domain_bpc_path, prev)
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n",
                        encoding="utf-8")
    out_md = Path(out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(markdown, encoding="utf-8")
    if write_state:
        state_path = Path(state_path)
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(
            json.dumps(_state_from_payload(payload), indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
    return payload


def self_test():
    """Hermetic fixture tree: ranking, distance, trend and render."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for rel in ("config", "data/atlas", "data/val", "research", "docs/math",
                    "scripts", "obj/gate", "checkpoints"):
            (root / rel).mkdir(parents=True, exist_ok=True)
        (root / "config" / "usable_targets.json").write_text(json.dumps({
            "schema": "wubu.usable_targets/1",
            "goal": "G7",
            "targets": [
                {"id": "context.native_window_tokens", "area": "context",
                 "title": "native context", "unit": "tokens", "comparator": ">=",
                 "target": 1000, "required": True,
                 "measurement": {"type": "checkpoint_cfg", "field": "ctx_len"}},
                {"id": "output.max_generation_tokens", "area": "output",
                 "title": "max gen", "unit": "tokens", "comparator": ">=",
                 "target": 100, "required": True,
                 "measurement": {"type": "code_limit"}},
            ],
        }), encoding="utf-8")
        (root / "obj/gate/usable_scorecard.json").write_text(json.dumps({
            "targets": [
                {"id": "context.native_window_tokens", "current": 128,
                 "status": "fail", "note": "smoke"},
                {"id": "output.max_generation_tokens", "current": 500,
                 "status": "pass", "note": ""},
            ]
        }), encoding="utf-8")
        (root / "data/atlas/atlas.json").write_text(json.dumps({
            "domains": {"web_edu": {}, "code": {}},
            "val": {"web_edu": {"path": "data/val/atlas_web_edu.txt"},
                    "code": {"path": "data/val/atlas_code.txt"}},
        }), encoding="utf-8")
        (root / "data/val/atlas_web_edu.txt").write_text("x", encoding="utf-8")
        (root / "research/devils_advocacy_docket.json").write_text(json.dumps({
            "board": "test",
            "n_charges": 2,
            "verdict_counts": {"CONFIRMED_WEAKNESS": 1, "REBUTTED_WITH_PROOF": 1},
            "charges": [{"id": "D10", "category": "sycophancy",
                         "critic_charge": "x", "judge_verdict": "CONFIRMED_WEAKNESS",
                         "recommended_fix": "y"}],
        }), encoding="utf-8")
        (root / "docs/math/MATH_INVENTORY.md").write_text(
            "WIRED PARTIAL PRESENT-UNWIRED MISSING MISSING\n", encoding="utf-8")
        (root / "scripts/wubu_qwen_eval.py").write_text(
            'QWEN3_0_6B_BASE = {\n    "mmlu": 52.81,\n    "aime24": None,\n}\n',
            encoding="utf-8")
        (root / "config/data_paths.json").write_text(json.dumps({
            "targets": {"a": {"covered": True}, "b": {"covered": False}},
            "uncovered": ["b"],
        }), encoding="utf-8")
        prev = {"scorecard.context.native_window_tokens": {
            "current": 64, "distance": 0.936, "status": "fail"}}
        payload, markdown = build(
            root, root / "obj/gate/usable_scorecard.json",
            root / "obj/gate/domain_bpc.json", prev)
        by_id = {g["id"]: g for g in payload["gaps"]}
        assert by_id["scorecard.context.native_window_tokens"]["status"] == "fail"
        assert abs(by_id["scorecard.context.native_window_tokens"]["distance"] - 0.872) < 1e-3
        assert by_id["scorecard.context.native_window_tokens"]["trend"] == "improved"
        assert by_id["scorecard.output.max_generation_tokens"]["status"] == "pass"
        assert by_id["data_atlas.val_shards_present"]["current"] == 1
        assert by_id["data.uncovered_targets"]["current"] == 1
        assert "scorecard.context.native_window_tokens" in payload["top_gaps"]
        assert "weakness.niah_live_recall" in payload["measure_first"]
        assert "weakness.niah_live_recall" not in payload["top_gaps"]
        assert "MEASURE_FIRST queue" in markdown
        assert "Round history" in markdown
        assert "scorecard.context.native_window_tokens" in markdown
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--scorecard", default="obj/gate/usable_scorecard.json")
    parser.add_argument("--domain-bpc", default="obj/gate/domain_bpc.json")
    parser.add_argument("--state", default="research/gap_ledger_state.json")
    parser.add_argument("--out-md", default="docs/GAP_LEDGER.md")
    parser.add_argument("--out-json", default="obj/gate/gap_ledger.json")
    parser.add_argument("--no-state", action="store_true",
                        help="do not write the committed trend state file")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        print("gap ledger self-test OK")
        return 0
    root = Path(args.root).resolve()

    def _resolve(value):
        p = Path(value)
        return p if p.is_absolute() else root / p

    payload = run(
        root,
        _resolve(args.scorecard),
        _resolve(args.domain_bpc),
        root / args.state,
        _resolve(args.out_md),
        _resolve(args.out_json),
        write_state=not args.no_state,
    )
    c = payload["counts"]
    print("gap ledger: %d gaps (%d fail, %d unmeasured, %d pass, %d measured)" % (
        c["total"], c["fail"], c["unmeasured"], c["pass"], c.get("measured", 0)))
    print("top gaps: " + ", ".join(payload["top_gaps"]))
    print("wrote %s and %s" % (_resolve(args.out_md), _resolve(args.out_json)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
