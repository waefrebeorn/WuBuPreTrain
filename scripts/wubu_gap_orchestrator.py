#!/usr/bin/env python3
"""WuBu Swarm & Gap Accelerator.

Reads the 1,000-gap code catalog, the Devil's Advocacy docket, live git history,
and the working-tree file inventory, then:

  * reconciles gaps that are verifiably closed by recent commits on main
    (file + symbol + test evidence, never a bare commit-message match),
  * groups the remaining open P0/P1/P2 gaps into conflict-free parallel
    Agentastic swarm wave specs (disjoint file locks per lane),
  * writes ready-to-launch prompt files, the wave plan JSON, and the workflow
    masterplan document.

Pure Python 3 standard library. Run with ``--self-test`` for an offline,
hermetic verification of the reconciliation and planning rules.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

GAPS_REL = "research/next_1000_code_gaps.json"
DOCKET_REL = "research/devils_advocacy_docket.json"
PLAN_REL = "research/swarm_wave_plan.json"
PROMPT_DIR_REL = "research/swarm_wave_prompts"
MASTERPLAN_REL = "docs/WUBU_WORKFLOW_MASTERPLAN.md"

MAX_WORKERS = 5
DEFAULT_GAPS_PER_LANE = 10
STATE_ROOT_ENV = "WUBU_SWARM_STATE_ROOT"
DEFAULT_STATE_ROOT = "/tmp/wubu_swarm"
DEFAULT_WORKTREE_ROOT = "/workspace"

PRIORITY_ORDER = {"P0": 0, "P1": 1, "P2": 2}
HOT_FILES = (
    "Makefile",
    "src/wubu_main.c",
    "include/wubu_model.h",
    "scripts/wubu_regression_eval.sh",
)

SYMBOL_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

DIMENSION_RULES = (
    ("boundary", ("boundary coverage", "capacity-limit inputs", "empty, singleton")),
    ("finite_guard", ("no finite-value", "non-finite", "nan/inf", "nan logits", "all-masked logits")),
    ("differential_oracle", ("differential or brute-force oracle", "brute-force reference", "independent differential")),
    ("fuzz_regression", ("malformed-input fuzz", "deterministic fuzz", "fuzz corpus")),
    ("simd_dispatch", ("hot path remains scalar", "hot path is scalar", "no runtime avx2/avx-512 dispatch")),
    ("memory_layout", (
        "unpacked, unaligned buffers",
        "allocates scratch per call",
        "per-rollout buffers",
        "per-token workspaces",
        "allocates per-node",
    )),
    ("quantized_variant", ("only an f32 path exists", "keeps f32 logits", "no fp16 or quant", "compact-encoding variant")),
    ("config_threshold", ("literal constants with no", "thresholds in")),
    ("telemetry_counters", ("emits no structured counters", "structured counters")),
    ("serialization", ("not serialized", "crc-protected", "replay-verified")),
    ("parallel_scaling", ("synchronously and single-process", "parallel or cached execution")),
)

RESULT_MARKERS = {
    "boundary": (
        "empty", "singleton", "unaligned", "non-multiple", "non_multiple",
        "capacity", "boundary", "edge", "zero_length", "zero-length",
    ),
    "finite_guard": ("isfinite", "isnan", "isinf"),
    "differential_oracle": (
        "oracle", "reference", "brute", "finite_difference", "finite-difference",
        "rel_err", "tolerance",
    ),
    "fuzz_regression": ("fuzz", "malformed"),
    "simd_dispatch": ("__avx512f__", "__avx2__", "avx512", "avx2", "wubu_target_avx"),
    "memory_layout": ("aligned_alloc", "posix_memalign", "_mm_malloc", "aligned", "tile", "pack"),
    "quantized_variant": ("int8", "fp16", "q8", "q4", "ternary", "quant"),
    "config_threshold": ("wubuconfig", "--"),
    "telemetry_counters": ("counter", "telemetry", "jsonl", "stats", "hist"),
    "serialization": ("crc", "serialize", "checkpoint", "replay", "mmap"),
    "parallel_scaling": ("pthread", "worker", "parallel", "batch"),
}

TEXT_EXTENSIONS = {".c", ".h", ".py", ".sh", ".yml", ".yaml", ".mk", ".md", ".json"}


def run_git(root: Path, args: list, check: bool = False, timeout: int = 30):
    try:
        return subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return subprocess.CompletedProcess(args, 1, "", str(exc))


def split_gap_files(gap: dict) -> list:
    files = []
    for part in str(gap.get("file", "")).split(","):
        cleaned = part.strip().strip("`")
        if cleaned:
            files.append(cleaned)
    return files


def gap_sort_key(gap: dict):
    return (
        PRIORITY_ORDER.get(str(gap.get("priority", "P2")), 9),
        int(gap.get("wave", 99) or 99),
        str(gap.get("id", "")),
    )


def gap_symbols(gap: dict) -> list:
    text = "%s %s" % (gap.get("weakness", ""), gap.get("fix", ""))
    symbols = set()
    for match in SYMBOL_PATTERN.finditer(text):
        token = match.group(0)
        end = match.end()
        if end < len(text) and text[end] == ".":
            continue
        if not token.startswith(("wubu_", "WuBu", "WUBU_")):
            continue
        if len(token) < 8:
            continue
        symbols.add(token)
    return sorted(symbols)


def classify_dimension(gap: dict) -> str:
    lowered = ("%s %s" % (gap.get("weakness", ""), gap.get("fix", ""))).lower()
    for dimension, needles in DIMENSION_RULES:
        if any(needle in lowered for needle in needles):
            return dimension
    return "generic"


def is_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class RepoContext:
    """Cached file inventory + git history for the target repository."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self._text_cache = {}
        self._message_cache = {}
        self._symbol_index = None
        self.source_files = self._discover_files((self.root / "src", self.root / "include"))
        self.test_files = self._discover_files((self.root / "tests",))
        self.script_files = self._discover_files((self.root / "scripts",))
        self.other_files = self._discover_files((self.root / ".github",))
        self.all_files = sorted(set(
            self.source_files + self.test_files + self.script_files + self.other_files
        ))

    def _discover_files(self, roots: tuple) -> list:
        found = []
        for base in roots:
            if not base.is_dir():
                continue
            for path in base.rglob("*"):
                if not path.is_file():
                    continue
                if any(part in (".git", "__pycache__", "obj", "checkpoints") for part in path.parts):
                    continue
                if path.suffix not in TEXT_EXTENSIONS and path.name != "Makefile":
                    continue
                try:
                    if path.stat().st_size > 4 * 1024 * 1024:
                        continue
                except OSError:
                    continue
                found.append(str(path.relative_to(self.root)))
        return sorted(found)

    def text(self, relpath: str) -> str:
        if relpath not in self._text_cache:
            path = self.root / relpath
            try:
                self._text_cache[relpath] = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                self._text_cache[relpath] = ""
        return self._text_cache[relpath]

    def refresh_symbol_index(self):
        if self._symbol_index is not None:
            return self._symbol_index
        index = collections.defaultdict(set)
        for relpath in self.all_files:
            content = self.text(relpath)
            if not content:
                continue
            for match in SYMBOL_PATTERN.finditer(content):
                token = match.group(0)
                if token.startswith(("wubu_", "WuBu", "WUBU_")) and len(token) >= 8:
                    index[token].add(relpath)
        self._symbol_index = index
        return index

    def symbol_exists(self, symbol: str) -> bool:
        return symbol in self.refresh_symbol_index()

    def commit_message(self, sha: str) -> str:
        if sha not in self._message_cache:
            self._message_cache[sha] = run_git(
                self.root, ["show", "-s", "--format=%B", sha], timeout=30
            ).stdout
        return self._message_cache[sha]

    def post_catalog_commits(self) -> list:
        catalog = self.root / GAPS_REL
        if not catalog.exists():
            return []
        added_log = run_git(
            self.root, ["log", "--diff-filter=A", "--format=%H", "--", GAPS_REL]
        )
        catalog_shas = [line.strip() for line in added_log.stdout.splitlines() if line.strip()]
        if not catalog_shas:
            return []
        catalog_sha = catalog_shas[-1]
        target_ref = None
        for ref in ("main", "HEAD"):
            probe = run_git(self.root, ["rev-parse", "--verify", "--quiet", ref])
            if probe.returncode == 0:
                target_ref = ref
                break
        if target_ref is None:
            return []
        ancestor = run_git(self.root, ["merge-base", "--is-ancestor", catalog_sha, target_ref])
        if ancestor.returncode != 0:
            target_ref = "HEAD"
        log = run_git(
            self.root,
            [
                "log", "%s..%s" % (catalog_sha, target_ref),
                "--no-merges", "--format=%H%x1f%ct%x1f%s", "--name-only",
            ],
            timeout=60,
        )
        commits = []
        current = None
        for line in log.stdout.splitlines():
            if line.count("\x1f") >= 2:
                header = line.split("\x1f")
                current = {
                    "sha": header[0].strip(),
                    "timestamp": int(header[1]) if header[1].strip().isdigit() else 0,
                    "subject": header[2].strip(),
                    "files": [],
                }
                commits.append(current)
            elif line.strip() and current is not None:
                current["files"].append(line.strip())
        return commits


def windowed_markers(text: str, symbols: list, markers: tuple, window: int = 4) -> list:
    """Return markers that appear within `window` lines of a symbol reference."""
    lines = text.splitlines()
    found = set()
    for index, line in enumerate(lines):
        if not any(symbol in line for symbol in symbols):
            continue
        low = max(0, index - window)
        high = min(len(lines), index + window + 1)
        chunk = "\n".join(lines[low:high]).lower()
        for marker in markers:
            if marker in chunk:
                found.add(marker)
    return sorted(found)


def evaluate_dimension_evidence(ctx: RepoContext, gap: dict, dimension: str, symbols: list):
    if dimension in ("boundary", "differential_oracle", "fuzz_regression"):
        if dimension == "fuzz_regression":
            candidates = ctx.test_files + ["scripts/wubu_regression_eval.sh"]
        else:
            candidates = ctx.test_files
        for relpath in candidates:
            text = ctx.text(relpath)
            if not text or not any(symbol in text for symbol in symbols):
                continue
            markers = windowed_markers(text, symbols, RESULT_MARKERS[dimension])
            minimum = 2 if dimension == "boundary" else 1
            if len(markers) >= minimum:
                return {
                    "check": "test_%s" % dimension,
                    "file": relpath,
                    "symbols": [s for s in symbols if s in text][:4],
                    "markers": markers[:4],
                }
        return None

    if dimension == "config_threshold":
        if "WuBuConfig" not in ctx.text("include/wubu_model.h"):
            return None
        for relpath in split_gap_files(gap):
            text = ctx.text(relpath)
            if not text or not any(symbol in text for symbol in symbols):
                continue
            markers = windowed_markers(
                text, symbols, RESULT_MARKERS["config_threshold"], window=8
            )
            if markers:
                return {
                    "check": "config_cli_threshold",
                    "file": relpath,
                    "symbols": [s for s in symbols if s in text][:4],
                    "markers": markers[:4],
                }
        return None

    if dimension in RESULT_MARKERS:
        for relpath in split_gap_files(gap):
            text = ctx.text(relpath)
            if not text or not any(symbol in text for symbol in symbols):
                continue
            markers = windowed_markers(text, symbols, RESULT_MARKERS[dimension])
            if markers:
                return {
                    "check": "source_%s" % dimension,
                    "file": relpath,
                    "symbols": [s for s in symbols if s in text][:4],
                    "markers": markers[:4],
                }
        return None

    if dimension == "generic":
        for relpath in ctx.test_files:
            text = ctx.text(relpath)
            if not text or not any(symbol in text for symbol in symbols):
                continue
            markers = windowed_markers(text, symbols, ("check(", "assert(", "test_"))
            if markers:
                return {
                    "check": "test_symbol_coverage",
                    "file": relpath,
                    "symbols": [s for s in symbols if s in text][:4],
                    "markers": markers[:4],
                }
        return None
    return None


def verify_gap_evidence_at_head(ctx: RepoContext, gap: dict):
    gap_files = [path for path in split_gap_files(gap) if (ctx.root / path).is_file()]
    if not gap_files:
        return None
    symbols = gap_symbols(gap)
    dimension = classify_dimension(gap)
    if not symbols:
        stem = Path(gap_files[0]).stem
        for relpath in ctx.test_files + ["scripts/wubu_regression_eval.sh"]:
            if stem and stem in ctx.text(relpath):
                return {
                    "check": "target_file_with_test_reference",
                    "file": gap_files[0],
                    "symbols": [],
                    "markers": [stem],
                }
        return None
    existing_symbols = [symbol for symbol in symbols if ctx.symbol_exists(symbol)]
    if not existing_symbols:
        return None
    evidence = evaluate_dimension_evidence(ctx, gap, dimension, symbols)
    if evidence is None:
        return None
    evidence["symbols"] = [s for s in evidence.get("symbols", []) if s in existing_symbols] or existing_symbols[:3]
    return evidence


def verify_gap_closure(ctx: RepoContext, gap: dict, commits: list):
    """Close a gap only when a commit references its ID AND code evidence verifies."""
    gap_id = str(gap.get("id", ""))
    if not gap_id:
        return None
    referencing = [
        commit for commit in commits
        if gap_id in commit.get("subject", "") or gap_id in ctx.commit_message(commit["sha"])
    ]
    if not referencing:
        return None
    evidence = verify_gap_evidence_at_head(ctx, gap)
    if evidence is None:
        return None
    target_files = set(split_gap_files(gap)) | {evidence["file"]}
    for commit in referencing:
        if not (set(commit.get("files", [])) & target_files):
            continue
        return {
            "commit": commit["sha"],
            "check": evidence["check"],
            "file": evidence["file"],
            "symbols": evidence.get("symbols", [])[:4],
            "markers": evidence.get("markers", [])[:4],
        }
    return None


def reconcile_gaps(ctx: RepoContext, gaps: list, commits: list) -> list:
    """Return (gap, closure_or_None) pairs, updating gap status in place."""
    results = []
    for gap in gaps:
        closure = verify_gap_closure(ctx, gap, commits)
        if closure:
            gap["status"] = "closed"
            gap["closed_by"] = closure["commit"]
            gap["closed_evidence"] = {
                "check": closure["check"],
                "file": closure["file"],
                "symbols": closure.get("symbols", []),
                "markers": closure.get("markers", []),
            }
        else:
            gap["status"] = "open"
            gap.pop("closed_by", None)
            gap.pop("closed_evidence", None)
        results.append((gap, closure))
    return results


def summarize_gaps(gaps: list) -> dict:
    by_priority = {p: {"total": 0, "closed": 0, "open": 0} for p in ("P0", "P1", "P2")}
    by_theme = collections.OrderedDict()
    for gap in gaps:
        priority = str(gap.get("priority", "P2"))
        status = str(gap.get("status", "open"))
        theme = str(gap.get("theme", "Unknown"))
        if priority not in by_priority:
            by_priority[priority] = {"total": 0, "closed": 0, "open": 0}
        if theme not in by_theme:
            by_theme[theme] = {"total": 0, "closed": 0, "open": 0,
                               "P0": 0, "P1": 0, "P2": 0, "open_P0": 0}
        by_priority[priority]["total"] += 1
        by_priority[priority][status] = by_priority[priority].get(status, 0) + 1
        by_theme[theme]["total"] += 1
        by_theme[theme][status] = by_theme[theme].get(status, 0) + 1
        by_theme[theme][priority] = by_theme[theme].get(priority, 0) + 1
        if status == "open":
            by_theme[theme]["open_" + priority] = by_theme[theme].get("open_" + priority, 0) + 1
    return {
        "total": len(gaps),
        "closed": sum(1 for gap in gaps if gap.get("status") == "closed"),
        "open": sum(1 for gap in gaps if gap.get("status") == "open"),
        "by_priority": by_priority,
        "by_theme": by_theme,
    }


def cluster_gaps(open_gaps: list) -> list:
    parent = list(range(len(open_gaps)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first, second):
        root_first = find(first)
        root_second = find(second)
        if root_first != root_second:
            parent[root_second] = root_first

    file_owner = {}
    for index, gap in enumerate(open_gaps):
        for lock in split_gap_files(gap):
            if lock in file_owner:
                union(index, file_owner[lock])
            else:
                file_owner[lock] = index

    grouped = collections.defaultdict(list)
    for index, gap in enumerate(open_gaps):
        grouped[find(index)].append(gap)

    clusters = []
    for members in grouped.values():
        locks = sorted({lock for gap in members for lock in split_gap_files(gap)})
        members.sort(key=gap_sort_key)
        clusters.append({"locks": locks, "gaps": members, "cursor": 0})
    clusters.sort(key=lambda cluster: (
        gap_sort_key(cluster["gaps"][0])[0],
        -len(cluster["gaps"]),
        cluster["locks"][0] if cluster["locks"] else "",
    ))
    return clusters


def priority_mix(gaps: list) -> dict:
    mix = {"P0": 0, "P1": 0, "P2": 0}
    for gap in gaps:
        priority = str(gap.get("priority", "P2"))
        mix[priority] = mix.get(priority, 0) + 1
    return mix


def build_waves(open_gaps: list, max_workers: int = MAX_WORKERS,
                gaps_per_lane: int = DEFAULT_GAPS_PER_LANE) -> list:
    clusters = cluster_gaps(open_gaps)
    waves = []
    wave_number = 0
    while True:
        available = [cluster for cluster in clusters if cluster["cursor"] < len(cluster["gaps"])]
        if not available:
            break
        available.sort(key=lambda cluster: (
            gap_sort_key(cluster["gaps"][cluster["cursor"]])[0],
            -len(cluster["gaps"]) + cluster["cursor"],
            cluster["locks"][0] if cluster["locks"] else "",
        ))
        selected = available[:max_workers]
        wave_number += 1
        wave_id = "wave_%02d" % wave_number
        lanes = []
        wave_locks = set()
        for lane_number, cluster in enumerate(selected, 1):
            start = cluster["cursor"]
            batch = cluster["gaps"][start:start + gaps_per_lane]
            cluster["cursor"] += len(batch)
            overlapping = wave_locks & set(cluster["locks"])
            if overlapping:
                raise RuntimeError(
                    "internal planning error: overlapping file locks %s" % sorted(overlapping)
                )
            wave_locks |= set(cluster["locks"])
            worker_id = "%s_lane_%d" % (wave_id, lane_number)
            lanes.append({
                "worker_id": worker_id,
                "lane": lane_number,
                "gap_ids": [gap["id"] for gap in batch],
                "gap_count": len(batch),
                "priority_mix": priority_mix(batch),
                "file_locks": cluster["locks"],
                "prompt_file": "%s/%s.md" % (PROMPT_DIR_REL, worker_id),
                "branch": "feat/swarm-%s-lane-%d" % (wave_id.replace("_", "-"), lane_number),
                "worktree": "%s/WuBuPreTrain-%s-lane%d" % (
                    DEFAULT_WORKTREE_ROOT, wave_id.replace("_", ""), lane_number
                ),
                "status": "queued",
            })
        waves.append({
            "wave_id": wave_id,
            "status": "queued",
            "gap_ids": [gap_id for lane in lanes for gap_id in lane["gap_ids"]],
            "gap_count": sum(lane["gap_count"] for lane in lanes),
            "priority_mix": priority_mix([gap for gap in open_gaps if gap["id"] in {
                gap_id for lane in lanes for gap_id in lane["gap_ids"]
            }]),
            "file_locks": sorted(wave_locks),
            "lanes": lanes,
        })
    return waves


def load_docket(ctx: RepoContext) -> dict:
    path = ctx.root / DOCKET_REL
    if not path.is_file():
        return {"present": False, "n_charges": 0, "verdict_counts": {}, "unresolved": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"present": False, "n_charges": 0, "verdict_counts": {}, "unresolved": []}
    charges = data.get("charges", [])
    unresolved = [
        {
            "id": charge.get("id", ""),
            "category": charge.get("category", ""),
            "judge_verdict": charge.get("judge_verdict", ""),
            "evidence_path": charge.get("evidence_path", ""),
            "recommended_fix": charge.get("recommended_fix", ""),
        }
        for charge in charges
        if charge.get("judge_verdict") != "REBUTTED_WITH_PROOF"
    ]
    return {
        "present": True,
        "board": data.get("board", ""),
        "n_charges": data.get("n_charges", len(charges)),
        "verdict_counts": data.get("verdict_counts", {}),
        "unresolved_count": len(unresolved),
        "unresolved": unresolved,
    }


def worktree_health(root: Path) -> list:
    result = []
    proc = run_git(root, ["worktree", "list", "--porcelain"])
    if proc.returncode != 0:
        return result
    current = {}
    for line in proc.stdout.splitlines() + [""]:
        if not line.strip():
            if current.get("path"):
                path = current["path"]
                exists = Path(path).is_dir()
                dirty = []
                if exists:
                    status = run_git(Path(path), ["status", "--porcelain", "--untracked-files=no"], timeout=15)
                    dirty = [entry for entry in status.stdout.splitlines() if entry.strip()]
                result.append({
                    "path": path,
                    "branch": current.get("branch", ""),
                    "head": current.get("head", "")[:12],
                    "exists": exists,
                    "dirty_files": len(dirty),
                    "clean": exists and not dirty,
                })
            current = {}
            continue
        if line.startswith("worktree "):
            current["path"] = line[len("worktree "):].strip()
        elif line.startswith("HEAD "):
            current["head"] = line[len("HEAD "):].strip()
        elif line.startswith("branch "):
            current["branch"] = line[len("branch "):].strip().replace("refs/heads/", "")
    return result


def swarm_worker_status() -> list:
    base = Path(os.environ.get(STATE_ROOT_ENV, DEFAULT_STATE_ROOT))
    workers = []
    if not base.is_dir():
        return workers
    for entry in sorted(base.iterdir()):
        if not entry.is_dir():
            continue
        status = "UNKNOWN"
        status_file = entry / "status.txt"
        if status_file.is_file():
            status = status_file.read_text(encoding="utf-8", errors="ignore").strip() or "UNKNOWN"
        pid = None
        pid_file = entry / "worker.pid"
        if pid_file.is_file():
            raw = pid_file.read_text(encoding="utf-8", errors="ignore").strip()
            if raw.isdigit():
                pid = int(raw)
        workers.append({
            "wave_id": entry.name,
            "status": status,
            "pid": pid,
            "alive": pid is not None and is_pid_alive(pid),
        })
    return workers


def render_lane_prompt(wave: dict, lane: dict, gap_by_id: dict, docket: dict) -> str:
    gaps = [gap_by_id[gap_id] for gap_id in lane["gap_ids"] if gap_id in gap_by_id]
    docket_lines = []
    for charge in docket.get("unresolved", []):
        if charge.get("evidence_path") in lane["file_locks"]:
            docket_lines.append(
                "  - %s [%s] %s (evidence: %s)" % (
                    charge.get("id", ""), charge.get("judge_verdict", ""),
                    charge.get("recommended_fix", ""), charge.get("evidence_path", ""),
                )
            )
    lines = [
        "# WuBu Swarm Wave Lane %s" % lane["worker_id"],
        "",
        "Wave: `%s`  |  Lane: %d  |  Priority mix: %s" % (
            wave["wave_id"], lane["lane"], json.dumps(lane["priority_mix"], sort_keys=True)
        ),
        "",
        "## File locks (exclusive, conflict-free)",
        "",
        "You may ONLY modify these paths:",
        "",
    ]
    for lock in lane["file_locks"]:
        lines.append("- `%s`" % lock)
    lines += [
        "",
        "Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or",
        "`scripts/wubu_regression_eval.sh` unless that exact path is listed above.",
        "Shared integration files are reserved for the lane that owns them in this wave;",
        "cross-lane edits are the #1 cause of merge conflicts and are forbidden here.",
        "",
        "## Gaps assigned to this lane",
        "",
    ]
    for gap in gaps:
        lines += [
            "### %s (%s, original wave %s)" % (gap.get("id", ""), gap.get("priority", ""), gap.get("wave", "")),
            "",
            "- **File:** `%s`" % gap.get("file", ""),
            "- **Weakness:** %s" % gap.get("weakness", ""),
            "- **Fix:** %s" % gap.get("fix", ""),
            "- **Metric target:** %s" % gap.get("metric_target", ""),
            "",
        ]
    if docket_lines:
        lines += ["## Related Devil's Advocacy charges", ""] + docket_lines + [""]
    lines += [
        "## Required gates (run inside this worktree)",
        "",
        "- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)",
        "- `make -j4 test` (100% pass)",
        "- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)",
        "- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)",
        "- `python3 scripts/wubu_gap_orchestrator.py --self-test`",
        "",
        "Commit cleanly on your branch. Do not push. Do not rewrite history.",
        "",
    ]
    return "\n".join(lines)


def render_masterplan(summary: dict, waves: list, docket: dict,
                      worktrees: list, active_workers: int, generated_date: str) -> str:
    top_waves = waves[:5]
    lines = [
        "# WuBu Workflow Masterplan — Swarm & Gap Accelerator",
        "",
        "Generated by `scripts/wubu_gap_orchestrator.py` on %s from" % generated_date,
        "`research/next_1000_code_gaps.json`, `research/devils_advocacy_docket.json`,",
        "live `git log main`, and the working-tree file inventory.",
        "",
        "## Current state",
        "",
        "- Total gaps: **%d**" % summary["total"],
        "- Closed (verified): **%d**" % summary["closed"],
        "- Open: **%d**" % summary["open"],
        "- Open by priority: P0=%d, P1=%d, P2=%d" % (
            summary["by_priority"].get("P0", {}).get("open", 0),
            summary["by_priority"].get("P1", {}).get("open", 0),
            summary["by_priority"].get("P2", {}).get("open", 0),
        ),
        "- Devil's Advocacy docket: %d charges, %d without a rebuttal proof" % (
            docket.get("n_charges", 0), docket.get("unresolved_count", 0)
        ),
        "- Active swarm workers: %d / %d" % (active_workers, MAX_WORKERS),
        "",
        "## Closure reconciliation (zero false closures)",
        "",
        "A gap is marked `status: \"closed\"` with a `closed_by` commit SHA ONLY when",
        "every one of these checks passes:",
        "",
        "1. A non-merge commit reachable from `main` after the catalog commit explicitly",
        "   references the gap ID (`GAP-NNNN`) in its message and touches the gap's",
        "   target file or its evidence file.",
        "2. The gap's target file still exists at HEAD and one of its named symbols",
        "   still resolves in the tree (file/symbol check).",
        "3. The dimension-specific test evidence exists at HEAD: boundary cases require",
        "   a test file with the symbol within 4 lines of >= 2 boundary markers; finite",
        "   guards require `isfinite`/`isnan`/`isinf`; oracle/fuzz require matching",
        "   oracle/fuzz markers; SIMD, layout, quantization, config, telemetry, and",
        "   serialization require their evidence token in the gap's target file.",
        "",
        "Anything short of that stays `open`. A commit message alone is never enough,",
        "and unverified symmetric features do not get closed.",
        "",
        "## Conflict-free swarm wave policy",
        "",
        "- Maximum **%d** parallel Agentastic workers per wave." % MAX_WORKERS,
        "- Each lane owns a disjoint `file_locks` set; wave specs never let two lanes",
        "  touch the same file, including `Makefile`, `src/wubu_main.c`,",
        "  `include/wubu_model.h`, and `scripts/wubu_regression_eval.sh`.",
        "- Gaps sharing any file are clustered into the same lane; clusters are packed",
        "  into waves largest-first and P0-first.",
        "- A lane never edits outside its lock set. Shared integration work is handled by",
        "  the lane that owns the shared file in that wave.",
        "- Spend Agentastic's free model via `agentastic exec --subagents --yolo`; never",
        "  spend Grok Bot subagents.",
        "",
        "## Gap status by theme",
        "",
        "| Theme | Total | Closed | Open | Open P0 | Open P1 | Open P2 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for theme, stats in summary["by_theme"].items():
        lines.append("| %s | %d | %d | %d | %d | %d | %d |" % (
            theme, stats["total"], stats.get("closed", 0), stats.get("open", 0),
            stats.get("open_P0", 0), stats.get("open_P1", 0), stats.get("open_P2", 0),
        ))
    lines += [
        "",
        "## Top 5 conflict-free next waves",
        "",
        "| Wave | Gaps | P0 | P1 | P2 | Lanes | File locks | Disjoint |",
        "|---|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for wave in top_waves:
        disjoint = "yes" if lanes_disjoint(wave) else "NO"
        lines.append("| %s | %d | %d | %d | %d | %d | %d | %s |" % (
            wave["wave_id"], wave["gap_count"],
            wave["priority_mix"].get("P0", 0),
            wave["priority_mix"].get("P1", 0),
            wave["priority_mix"].get("P2", 0),
            len(wave["lanes"]), len(wave["file_locks"]), disjoint,
        ))
    lines += [
        "",
        "Prompt files live in `research/swarm_wave_prompts/` and are referenced from",
        "`research/swarm_wave_plan.json`.",
        "",
        "## Workflow",
        "",
        "```bash",
        "# 1. Reconcile gaps + rebuild plan/prompts/masterplan",
        "python3 scripts/wubu_gap_orchestrator.py",
        "",
        "# 2. Inspect the dashboard",
        "python3 scripts/wubu_gap_orchestrator.py --status",
        "",
        "# 3. Preflight the host (load, zombies, active workers, disjoint locks)",
        "scripts/agentastic_swarm_wave.sh preflight",
        "",
        "# 4. Let stale state out of the way",
        "scripts/agentastic_swarm_wave.sh clean-stale",
        "",
        "# 5. Launch the next queued conflict-free wave (or --dry-run first)",
        "scripts/agentastic_swarm_wave.sh auto-queue --wave wave_01",
        "",
        "# 6. Review + verify each lane worktree",
        "scripts/agentastic_swarm_wave.sh review <worktree_dir>",
        "scripts/agentastic_swarm_wave.sh verify <worktree_dir>",
        "```",
        "",
        "## Devil's Advocacy docket",
        "",
    ]
    if docket.get("present"):
        lines.append("Board verdicts: `%s`" % json.dumps(docket.get("verdict_counts", {}), sort_keys=True))
        lines.append("")
        lines.append("| ID | Verdict | Evidence | Recommended fix |")
        lines.append("|---|---|---|---|")
        for charge in docket.get("unresolved", [])[:20]:
            fix_text = str(charge.get("recommended_fix", "")).replace("|", "/")
            lines.append("| %s | %s | `%s` | %s |" % (
                charge.get("id", ""), charge.get("judge_verdict", ""),
                charge.get("evidence_path", ""), fix_text,
            ))
        lines.append("")
    else:
        lines += ["No docket found at `%s`." % DOCKET_REL, ""]

    lines += [
        "## Worktree health",
        "",
        "| Worktree | Branch | HEAD | Exists | Clean | Dirty files |",
        "|---|---|---|---|---|---:|",
    ]
    for tree in worktrees:
        lines.append("| `%s` | `%s` | `%s` | %s | %s | %d |" % (
            tree["path"], tree["branch"] or "-", tree["head"] or "-",
            "yes" if tree["exists"] else "no",
            "yes" if tree["clean"] else "no", tree["dirty_files"],
        ))
    lines += [
        "",
        "## Gates",
        "",
        "- `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`)",
        "- `make -j4 test` (100% pass)",
        "- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)",
        "- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)",
        "- `python3 scripts/wubu_gap_orchestrator.py --self-test`",
        "",
    ]
    return "\n".join(lines)


def lanes_disjoint(wave: dict) -> bool:
    seen = set()
    for lane in wave.get("lanes", []):
        locks = set(lane.get("file_locks", []))
        if seen & locks:
            return False
        seen |= locks
    return True


def build_status_report(summary: dict, waves: list, docket: dict,
                        worktrees: list, workers: list) -> str:
    lines = [
        "=== WuBu Swarm & Gap Accelerator Status ===",
        "Gaps: total=%d closed=%d open=%d" % (
            summary["total"], summary["closed"], summary["open"]
        ),
        "",
        "Priority    Total  Closed    Open",
        "--------  -------  ------  ------",
    ]
    for priority in ("P0", "P1", "P2"):
        stats = summary["by_priority"].get(priority, {"total": 0, "closed": 0, "open": 0})
        lines.append("%-8s  %7d  %6d  %6d" % (
            priority, stats["total"], stats.get("closed", 0), stats.get("open", 0)
        ))
    lines += [
        "",
        "Theme                                              Total  Closed    Open",
        "----------------------------------------------  -------  ------  ------",
    ]
    for theme, stats in summary["by_theme"].items():
        lines.append("%-46s  %7d  %6d  %6d" % (
            theme[:46], stats["total"], stats.get("closed", 0), stats.get("open", 0)
        ))
    lines += ["", "Devil's Advocacy docket:"]
    if docket.get("present"):
        lines.append("  charges=%d unresolved=%d verdicts=%s" % (
            docket.get("n_charges", 0), docket.get("unresolved_count", 0),
            json.dumps(docket.get("verdict_counts", {}), sort_keys=True),
        ))
    else:
        lines.append("  not present")
    lines += ["", "Top 5 conflict-free next waves:"]
    for wave in waves[:5]:
        lines.append(
            "  %s | gaps=%3d (P0=%d P1=%d P2=%d) | lanes=%d | locks=%d | disjoint=%s" % (
                wave["wave_id"], wave["gap_count"],
                wave["priority_mix"].get("P0", 0),
                wave["priority_mix"].get("P1", 0),
                wave["priority_mix"].get("P2", 0),
                len(wave["lanes"]), len(wave["file_locks"]),
                "YES" if lanes_disjoint(wave) else "NO",
            )
        )
    if not waves:
        lines.append("  none")
    active_workers = [
        worker for worker in workers
        if worker["status"].startswith("RUNNING") and worker["alive"]
    ]
    lines += [
        "",
        "Active swarm workers: %d / %d (tracked state dirs: %d)" % (
            len(active_workers), MAX_WORKERS, len(workers)
        ),
    ]
    for worker in active_workers:
        lines.append("  %s | %s | pid=%s" % (
            worker["wave_id"], worker["status"], worker["pid"]
        ))
    lines += ["", "Worktree health:"]
    for tree in worktrees:
        lines.append("  %s | branch=%s | head=%s | exists=%s | clean=%s | dirty=%d" % (
            tree["path"], tree["branch"] or "-", tree["head"] or "-",
            tree["exists"], tree["clean"], tree["dirty_files"],
        ))
    return "\n".join(lines)


def build_plan(ctx: RepoContext, data: dict, gaps: list, docket: dict,
               waves: list, max_workers: int, gaps_per_lane: int) -> dict:
    summary = summarize_gaps(gaps)
    closed_gaps = [
        {
            "id": gap["id"],
            "closed_by": gap.get("closed_by", ""),
            "closed_evidence": gap.get("closed_evidence", {}),
        }
        for gap in gaps if gap.get("status") == "closed"
    ]
    return {
        "catalog": data.get("catalog", "NEXT_1000_CODE_GAPS"),
        "generated_date": datetime.date.today().isoformat(),
        "source_repo": data.get("source_repo", "WuBuPreTrain"),
        "summary": {
            "total_gaps": summary["total"],
            "closed": summary["closed"],
            "open": summary["open"],
            "open_by_priority": {
                priority: summary["by_priority"].get(priority, {}).get("open", 0)
                for priority in ("P0", "P1", "P2")
            },
            "max_workers": max_workers,
            "gaps_per_lane": gaps_per_lane,
            "total_waves": len(waves),
        },
        "policy": {
            "max_workers": max_workers,
            "gaps_per_lane": gaps_per_lane,
            "hot_files": list(HOT_FILES),
            "conflict_free": True,
            "prompt_dir": PROMPT_DIR_REL,
        },
        "docket": {
            "present": docket.get("present", False),
            "n_charges": docket.get("n_charges", 0),
            "verdict_counts": docket.get("verdict_counts", {}),
            "unresolved_count": docket.get("unresolved_count", 0),
        },
        "closed_gaps": closed_gaps,
        "waves": waves,
        "worktree_health": worktree_health(ctx.root),
        "active_swarm_workers": swarm_worker_status(),
    }


def write_outputs(ctx: RepoContext, data: dict, gaps: list, waves: list,
                  docket: dict, max_workers: int, gaps_per_lane: int,
                  write_gap_status: bool = True):
    if write_gap_status:
        summary = summarize_gaps(gaps)
        by_status = data.setdefault("summary", {}).setdefault("by_status", {})
        by_status["open"] = summary["open"]
        by_status["closed"] = summary["closed"]
        gaps_path = ctx.root / GAPS_REL
        with open(gaps_path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)
            handle.write("\n")

    prompt_dir = ctx.root / PROMPT_DIR_REL
    prompt_dir.mkdir(parents=True, exist_ok=True)
    existing = {path.name for path in prompt_dir.glob("*.md")}
    wanted = set()
    gap_by_id = {gap["id"]: gap for gap in gaps}
    for wave in waves:
        for lane in wave["lanes"]:
            wanted.add(Path(lane["prompt_file"]).name)
            prompt_path = ctx.root / lane["prompt_file"]
            prompt_path.write_text(
                render_lane_prompt(wave, lane, gap_by_id, docket), encoding="utf-8"
            )
    for stale_name in sorted(existing - wanted):
        try:
            (prompt_dir / stale_name).unlink()
        except OSError:
            pass

    plan = build_plan(ctx, data, gaps, docket, waves, max_workers, gaps_per_lane)
    plan_path = ctx.root / PLAN_REL
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    summary = summarize_gaps(gaps)
    masterplan = render_masterplan(
        summary, waves, docket, plan["worktree_health"],
        sum(1 for worker in plan["active_swarm_workers"]
            if worker["status"].startswith("RUNNING") and worker["alive"]),
        datetime.date.today().isoformat(),
    )
    masterplan_path = ctx.root / MASTERPLAN_REL
    masterplan_path.parent.mkdir(parents=True, exist_ok=True)
    masterplan_path.write_text(masterplan, encoding="utf-8")
    return plan


def load_gap_catalog(ctx: RepoContext):
    path = ctx.root / GAPS_REL
    data = json.loads(path.read_text(encoding="utf-8"))
    gaps = data.get("gaps", [])
    return data, gaps


def build_everything(root: Path, max_workers: int = MAX_WORKERS,
                     gaps_per_lane: int = DEFAULT_GAPS_PER_LANE,
                     write: bool = True):
    ctx = RepoContext(root)
    data, gaps = load_gap_catalog(ctx)
    commits = ctx.post_catalog_commits()
    reconcile_gaps(ctx, gaps, commits)
    docket = load_docket(ctx)
    open_gaps = [gap for gap in gaps if gap.get("status") == "open"]
    waves = build_waves(open_gaps, max_workers, gaps_per_lane)
    if write:
        write_outputs(ctx, data, gaps, waves, docket, max_workers, gaps_per_lane)
    return ctx, data, gaps, docket, waves


def run_self_test() -> int:
    """Hermetic test: real temp git repo, verified closure + zero false closure."""
    failures = []

    def check(condition, label):
        if condition:
            print("[PASS] %s" % label)
        else:
            print("[FAIL] %s" % label)
            failures.append(label)

    with tempfile.TemporaryDirectory(prefix="wubu_gap_self_test_") as tmp:
        root = Path(tmp)
        run_git(root, ["init", "-q", "-b", "main"])
        env_base = ["-c", "user.name=WuBu Self Test", "-c", "user.email=selftest@wubu.local"]
        (root / "src").mkdir()
        (root / "tests").mkdir()
        (root / "research").mkdir()
        (root / "docs").mkdir()

        (root / "src/wubu_alpha.c").write_text(
            "int wubu_alpha_init(void) { return 0; }\n", encoding="utf-8"
        )
        (root / "src/wubu_beta.c").write_text(
            "#include <math.h>\n"
            "int wubu_beta_forward(float x) { return isfinite(x) ? 0 : -1; }\n",
            encoding="utf-8",
        )
        (root / "src/wubu_gamma.c").write_text(
            "int wubu_gamma_step(void) { return 0; }\n", encoding="utf-8"
        )
        (root / "tests/test_alpha.c").write_text(
            "int main(void) { return 0; }\n", encoding="utf-8"
        )
        gaps = [
            {
                "id": "GAP-0001", "theme": "Theme 1", "wave": 1, "priority": "P0",
                "file": "src/wubu_alpha.c",
                "weakness": "Alpha boundary behavior is untested. Boundary coverage for wubu_alpha_forward is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.",
                "fix": "Add explicit boundary cases and scalar fallbacks for each edge shape.",
                "metric_target": "all boundary lengths pass",
                "status": "open",
            },
            {
                "id": "GAP-0002", "theme": "Theme 1", "wave": 1, "priority": "P0",
                "file": "src/wubu_beta.c",
                "weakness": "Beta lacks guards. No finite-value, norm, or epsilon guard exists around wubu_beta_forward at curvature and scale extremes, so NaN/Inf can propagate silently.",
                "fix": "Add finite checks and epsilon floors.",
                "metric_target": "zero NaN/Inf",
                "status": "open",
            },
            {
                "id": "GAP-0003", "theme": "Theme 2", "wave": 1, "priority": "P1",
                "file": "src/wubu_gamma.c",
                "weakness": "Gamma boundary behavior is untested. Boundary coverage for wubu_gamma_step is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.",
                "fix": "Add explicit boundary cases.",
                "metric_target": "all boundary lengths pass",
                "status": "open",
            },
            {
                "id": "GAP-0004", "theme": "Theme 2", "wave": 2, "priority": "P1",
                "file": "src/wubu_alpha.c, Makefile",
                "weakness": "Alpha thresholds are hardcoded. Thresholds in wubu_alpha_init are literal constants with no WuBuConfig field, CLI parsing, or range validation.",
                "fix": "Move thresholds into WuBuConfig and parse a CLI override.",
                "metric_target": "no hardcoded thresholds",
                "status": "open",
            },
            {
                "id": "GAP-0005", "theme": "Theme 3", "wave": 2, "priority": "P2",
                "file": "Makefile",
                "weakness": "Build defaults are hardcoded. Thresholds in build rules are literal constants with no WuBuConfig field, CLI parsing, or range validation.",
                "fix": "Expose build thresholds via config.",
                "metric_target": "config roundtrip",
                "status": "open",
            },
        ]
        catalog = {
            "catalog": "SELF_TEST_GAPS",
            "generated_date": "2026-01-01",
            "source_repo": "WuBuSelfTest",
            "summary": {"total": len(gaps), "by_status": {"open": len(gaps)}},
            "gaps": gaps,
        }
        (root / GAPS_REL).write_text(json.dumps(catalog, indent=2), encoding="utf-8")
        (root / DOCKET_REL).write_text(json.dumps({
            "board": "Self Test Board",
            "n_charges": 1,
            "verdict_counts": {"CONFIRMED_WEAKNESS": 1},
            "charges": [{
                "id": "D01",
                "category": "test",
                "judge_verdict": "CONFIRMED_WEAKNESS",
                "evidence_path": "src/wubu_alpha.c",
                "recommended_fix": "Cover alpha boundary cases.",
                "critic_charge": "alpha untested",
                "defender_rebuttal": "n/a",
                "rebuttal_numbers": {},
            }],
        }, indent=2), encoding="utf-8")
        run_git(root, [*env_base, "add", "-A"])
        run_git(root, [*env_base, "commit", "-q", "-m", "catalog: add gaps"])

        # Post-catalog commit that genuinely closes GAP-0001 (symbol + boundary test).
        (root / "src/wubu_alpha.c").write_text(
            "int wubu_alpha_init(void) { return 0; }\n"
            "int wubu_alpha_forward(float *out, size_t n)\n"
            "{\n"
            "    if (!out || n == 0u) return -1;\n"
            "    for (size_t i = 0; i < n; i++) out[i] = 0.0f;\n"
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        (root / "tests/test_alpha.c").write_text(
            "int wubu_alpha_forward(float *out, size_t n);\n"
            "int main(void)\n"
            "{\n"
            "    float buf[4];\n"
            "    /* empty */ if (wubu_alpha_forward(buf, 0u) == 0) return 1;\n"
            "    /* singleton */ if (wubu_alpha_forward(buf, 1u) != 0) return 2;\n"
            "    /* capacity / unaligned */ if (wubu_alpha_forward(buf, 4u) != 0) return 3;\n"
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        run_git(root, [*env_base, "add", "-A"])
        run_git(root, [*env_base, "commit", "-q", "-m",
                       "feat(alpha): GAP-0001 boundary coverage for wubu_alpha_forward"])
        closed_sha = run_git(root, ["rev-parse", "HEAD"]).stdout.strip()

        # Post-catalog commit that only calls wubu_gamma_step (no test, no boundary evidence).
        (root / "src/wubu_gamma.c").write_text(
            "int wubu_gamma_step(void) { return 0; }\n"
            "int wubu_gamma_run(void) { return wubu_gamma_step(); }\n",
            encoding="utf-8",
        )
        run_git(root, [*env_base, "add", "-A"])
        run_git(root, [*env_base, "commit", "-q", "-m",
                       "refactor(gamma): GAP-0003 add runner only"])

        ctx, data, reconciled, docket, waves = build_everything(root, write=False)
        status_by_id = {gap["id"]: gap for gap in reconciled}

        check(status_by_id["GAP-0001"]["status"] == "closed",
              "verified boundary gap is marked closed")
        check(status_by_id["GAP-0001"].get("closed_by") == closed_sha,
              "closed gap records the exact commit SHA")
        check(status_by_id["GAP-0002"]["status"] == "open",
              "no false closure from finite guard without symbol work in a test")
        check(status_by_id["GAP-0003"]["status"] == "open",
              "no false closure from calls without boundary evidence")
        check(status_by_id["GAP-0004"]["status"] == "open",
              "multi-file gap stacks on shared locks and stays open")
        check(status_by_id["GAP-0005"]["status"] == "open",
              "shared Makefile gap stays open")

        # Reconcile with write=True into a second temp tree to verify outputs.
        build_everything(root, write=True)
        plan = json.loads((root / PLAN_REL).read_text(encoding="utf-8"))
        master = (root / MASTERPLAN_REL).read_text(encoding="utf-8")
        check(plan["summary"]["closed"] == 1 and plan["summary"]["open"] == 4,
              "plan summary reflects closed-vs-open tally")
        check(plan["docket"]["present"] and plan["docket"]["n_charges"] == 1,
              "docket is loaded into the plan")
        check(plan["summary"]["max_workers"] == MAX_WORKERS,
              "wave plan enforces max 5 parallel workers")
        disjoint = all(lanes_disjoint(wave) for wave in plan["waves"])
        check(disjoint and bool(plan["waves"]),
              "every wave has pairwise-disjoint lane file locks")
        alpha_lane = None
        for wave in plan["waves"]:
            for lane in wave["lanes"]:
                if "GAP-0004" in lane["gap_ids"]:
                    alpha_lane = lane
        check(alpha_lane is not None and "src/wubu_alpha.c" in alpha_lane["file_locks"],
              "alpha gap is assigned to a lane with its file lock")
        check(alpha_lane is not None and (root / alpha_lane["prompt_file"]).is_file(),
              "ready-to-launch prompt file is generated")
        if alpha_lane is not None:
            prompt_text = (root / alpha_lane["prompt_file"]).read_text(encoding="utf-8")
            check("GAP-0004" in prompt_text and "Makefile" in prompt_text,
                  "lane prompt lists assigned gaps and shared-lock guard")
        check("Swarm & Gap Accelerator" in master and "Closed (verified): **1**" in master,
              "masterplan records accelerator state")
        report = build_status_report(
            summarize_gaps(reconciled), waves, docket,
            worktree_health(root), swarm_worker_status(),
        )
        check("closed=1 open=4" in report and "Top 5 conflict-free next waves" in report,
              "status dashboard shows tallies and next waves")

    if failures:
        print("SELF-TEST FAILED: %d check(s)" % len(failures))
        return 1
    print("SELF-TEST PASS")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="WuBu Swarm & Gap Accelerator")
    parser.add_argument("--root", default=None, help="repository root (default: parent of scripts/)")
    parser.add_argument("--status", action="store_true", help="print the dashboard only")
    parser.add_argument("--self-test", action="store_true", help="run hermetic self-tests")
    parser.add_argument("--no-write", action="store_true", help="do not write plan/output files")
    parser.add_argument("--max-workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--gaps-per-lane", type=int, default=DEFAULT_GAPS_PER_LANE)
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parent.parent
    if not (root / GAPS_REL).is_file():
        print("ERROR: gap catalog not found at %s" % (root / GAPS_REL), file=sys.stderr)
        return 1

    if args.status:
        ctx, data, gaps, docket, waves = build_everything(
            root, args.max_workers, args.gaps_per_lane, write=False
        )
        print(build_status_report(
            summarize_gaps(gaps), waves, docket,
            worktree_health(root), swarm_worker_status(),
        ))
        return 0

    ctx, data, gaps, docket, waves = build_everything(
        root, args.max_workers, args.gaps_per_lane, write=not args.no_write
    )
    summary = summarize_gaps(gaps)
    print("WuBu Gap Orchestrator: total=%d closed=%d open=%d waves=%d" % (
        summary["total"], summary["closed"], summary["open"], len(waves)
    ))
    if not args.no_write:
        print("Wrote %s, %s, and %d prompt files under %s/" % (
            GAPS_REL, PLAN_REL,
            sum(len(wave["lanes"]) for wave in waves), PROMPT_DIR_REL,
        ))
        print("Wrote %s" % MASTERPLAN_REL)
    return 0


if __name__ == "__main__":
    sys.exit(main())
