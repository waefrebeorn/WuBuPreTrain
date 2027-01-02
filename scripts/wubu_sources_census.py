#!/usr/bin/env python3
"""Deterministic census of the owner source repositories audited by the math map.

Usage:
    wubu_sources_census.py [--root /workspace/wubu-sources] [--json]

The numbers printed here are the provenance behind the counts quoted in
docs/math/SOURCE_CENSUS.md and docs/MATH_GAP_MAP.md.
"""
import argparse
import json
import subprocess
from pathlib import Path

REPOS = (
    "WuBu",
    "WuBuCore",
    "WuBuHIVE",
    "WuBuMath",
    "wubu-nesting-gift",
    "wubu-register-stacking",
)


def head_sha(repo):
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def count_files(path):
    if not path.is_dir():
        return None
    return sum(1 for entry in path.rglob("*") if entry.is_file())


def count_glob(path, pattern):
    if not path.is_dir():
        return None
    return sum(1 for entry in path.glob(pattern) if entry.is_file())


def census(root):
    repos = {}
    for name in REPOS:
        path = root / name
        repos[name] = {
            "present": path.is_dir(),
            "files": count_files(path),
            "head": head_sha(path),
        }
    math = root / "WuBuMath"
    theory = math / "docs" / "theory"
    lean = math / "lean"
    nesting = root / "wubu-nesting-gift"
    result = {
        "root": str(root),
        "repos": repos,
        "wubumath_headers": count_glob(math / "include", "*.h"),
        "wubumath_src_math_files": count_files(math / "src" / "math"),
        "wubumath_src_tests_files": count_files(math / "src" / "tests"),
        "wubumath_lean_files": count_glob(lean, "**/*.lean"),
        "wubumath_lean_wubuproofs_files": count_files(lean / "WubuProofs"),
        "wubumath_docs_files": count_files(math / "docs"),
        "wubumath_theory_top_level_files": (
            sum(1 for entry in theory.iterdir() if entry.is_file())
            if theory.is_dir()
            else None
        ),
        "nesting_gift_lean_files": count_glob(nesting, "**/*.lean"),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="/workspace/wubu-sources")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    data = census(Path(args.root))
    if args.json:
        print(json.dumps(data, indent=2, sort_keys=True))
        return
    for name in REPOS:
        info = data["repos"][name]
        print(
            f"{name:24s} present={int(bool(info['present']))} "
            f"files={info['files']} head={info['head']}"
        )
    for key in (
        "wubumath_headers",
        "wubumath_src_math_files",
        "wubumath_src_tests_files",
        "wubumath_lean_files",
        "wubumath_lean_wubuproofs_files",
        "wubumath_docs_files",
        "wubumath_theory_top_level_files",
        "nesting_gift_lean_files",
    ):
        print(f"{key}={data[key]}")


if __name__ == "__main__":
    main()
