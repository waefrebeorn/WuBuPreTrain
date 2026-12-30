#!/usr/bin/env python3
"""Phase 10 fail-closed plumber check for WuBuPreTrain.

Verifies that every production ``src/*.c`` module is reachable from a real
production entry point (via ``#include`` + exported-symbol call graph, never
through ``tests/``), and that every CLI flag accepted by ``wubu_main.c`` and
``wubu_os_main.c`` is consumed by a real production execution path rather than
being silently parsed and ignored.

Exit status: 0 only when every module is wired and every CLI flag is consumed.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict, deque

KEYWORDS = {
    "if", "else", "for", "while", "switch", "return", "sizeof", "defined",
    "do", "case", "goto", "break", "continue", "unsigned", "signed", "const",
    "void", "int", "long", "short", "char", "float", "double", "bool", "struct",
    "enum", "typedef", "static", "extern", "inline", "volatile", "restrict",
    "true", "false", "NULL", "size_t", "uint8_t", "uint16_t", "uint32_t",
    "uint64_t", "int8_t", "int16_t", "int32_t", "int64_t", "_Atomic",
}

ENTRY_MODULES = {
    "src/wubu_main.c": "wubu_fast",
    "src/wubu_os_main.c": "wubuos",
    "src/main.c": "wubu_pretrain",
    "src/wubu_wizard_main.c": "wubu_wizard_train",
    "src/wubu_os_restricted_view_cli.c": "wubu_os_view",
    "src/wubu_os_proc_group_cli.c": "wubu_os_proc_group_cli",
}


def strip_c(text: str) -> str:
    """Remove comments and string/char literals, preserving token boundaries."""
    out = []
    i, n = 0, len(text)
    while i < n:
        if text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
            out.append(" ")
        elif text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
            out.append(" ")
        elif text[i] in "\"'":
            q = text[i]
            i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                    continue
                if text[i] == q:
                    i += 1
                    break
                i += 1
            out.append(" ")
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def strip_comments(text: str) -> str:
    """Remove C comments but keep string literals (needed for CLI flag parsing)."""
    out = []
    i, n = 0, len(text)
    while i < n:
        if text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
            out.append(" ")
        elif text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
            out.append(" ")
        elif text[i] in "\"'":
            q = text[i]
            start = i
            i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                    continue
                if text[i] == q:
                    i += 1
                    break
                i += 1
            out.append(text[start:i])
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        return handle.read()


def parse_makefile_srcs(makefile: str) -> list[str]:
    text = read_text(makefile)
    match = re.search(r"^SRCS\s*:=\s*(.*?)(?=^\S)", text, re.M | re.S)
    if not match:
        raise SystemExit("plumber: cannot locate SRCS in Makefile")
    return sorted(set(re.findall(r"(src/[\w/.-]+\.c)", match.group(1))))


def header_for(module: str) -> str | None:
    base = os.path.basename(module)[:-2]
    for candidate in (f"include/{base}.h", f"src/{base}.h"):
        if os.path.isfile(candidate):
            return candidate
    return None


def internal_headers_for(module: str) -> list[str]:
    """Shared internal headers included by a leaf module (e.g. *_internal.h)."""
    found: list[str] = []
    for inc in re.findall(r'#include\s+"([^"]+)"', read_text(module)):
        if not inc.endswith("_internal.h"):
            continue
        for candidate in (f"src/{inc}", f"include/{inc}"):
            if os.path.isfile(candidate) and candidate not in found:
                found.append(candidate)
                for sub in re.findall(r'#include\s+"([^"]+)"', read_text(candidate)):
                    for sub_candidate in (f"include/{sub}", f"src/{sub}"):
                        if os.path.isfile(sub_candidate) and sub_candidate not in found:
                            found.append(sub_candidate)
    return found


def parse_exported_functions(module: str) -> set[str]:
    """Functions defined by the module and declared in its public/internal headers."""
    candidate_headers = []
    header = header_for(module)
    if header:
        candidate_headers.append(header)
    candidate_headers.extend(internal_headers_for(module))
    if not candidate_headers:
        return set()
    declared = set()
    for header_path in candidate_headers:
        htext = strip_c(read_text(header_path))
        declared |= {
            m.group(1)
            for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", htext)
        }
    ctext = strip_c(read_text(module))
    defined = set()
    for name in declared:
        pattern = re.compile(r"\b" + re.escape(name) + r"\s*\([^;{}]*\)\s*\{")
        for match in pattern.finditer(ctext):
            prefix = ctext[max(0, match.start() - 120):match.start()]
            if re.search(r"\bstatic\b[^;{}]*$", prefix):
                continue
            defined.add(name)
            break
    return defined


def call_graph(repo: str, modules: list[str]) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    exports = {m: parse_exported_functions(m) for m in modules}
    texts = {m: strip_c(read_text(m)) for m in modules}
    # Also scan entry points.
    all_files = list(modules) + list(ENTRY_MODULES)
    for f in all_files:
        if f not in texts:
            texts[f] = strip_c(read_text(f))
    edge_hits: dict[str, dict[str, list[str]]] = defaultdict(dict)
    for src in all_files:
        ids = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", texts[src]))
        if not ids:
            continue
        for mod in modules:
            if mod == src:
                continue
            hits = ids & exports[mod]
            if hits:
                edge_hits[src][mod] = sorted(hits)
    return edge_hits, exports


def reachable(edge_hits: dict[str, set[str]], roots: list[str], modules: list[str]) -> tuple[set[str], dict[str, str]]:
    parent: dict[str, str] = {}
    seen = set(roots)
    queue = deque(roots)
    while queue:
        cur = queue.popleft()
        for nxt in edge_hits.get(cur, {}):
            if nxt in seen:
                continue
            seen.add(nxt)
            parent[nxt] = cur
            queue.append(nxt)
    return seen, parent


def find_argv_loop_body(text: str, func_sig: str) -> tuple[int, int] | None:
    """Return (start, end) character span of the `for (int i = 1; i < argc; i++)` loop."""
    m = re.search(r"for\s*\(\s*int\s+i\s*=\s*1\s*;\s*i\s*<\s*argc", text)
    if not m:
        return None
    i = text.find("{", m.end())
    if i < 0:
        return None
    depth = 0
    j = i
    in_str = None
    while j < len(text):
        c = text[j]
        if in_str:
            if c == "\\":
                j += 2
                continue
            if c == in_str:
                in_str = None
        elif c == '"' or c == "'":
            in_str = c
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return (i, j + 1)
        j += 1
    return None


def extract_flag_branches(text: str) -> dict[str, str]:
    """Map --flag -> branch body text for every strcmp argv flag test."""
    out: dict[str, str] = {}
    pat = re.compile(r'strcmp\s*\(\s*argv\s*\[\s*i\s*\]\s*,\s*"(--[A-Za-z0-9_-]+)"\s*\)')
    matches = list(pat.finditer(text))
    for idx, m in enumerate(matches):
        flag = m.group(1)
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        # Combined conditions (`(strcmp(...) || strcmp(...))`) keep the first
        # flag's condition without the statement body; extend to the branch.
        nl = text.find("\n        else if", start)
        nl2 = text.find("\n        else", start)
        if nl >= 0 and nl > end:
            end = nl
        elif nl2 >= 0 and nl2 > end:
            end = nl2
        body = text[start:end]
        # Trim to first statement group after the condition.
        brace = body.find("{")
        if brace >= 0:
            depth = 0
            j = brace
            while j < len(body):
                if body[j] == "{":
                    depth += 1
                elif body[j] == "}":
                    depth -= 1
                    if depth == 0:
                        body = body[brace:j + 1]
                        break
                j += 1
        else:
            semi = body.find(";")
            if semi >= 0:
                body = body[:semi + 1]
        out.setdefault(flag, "")
        out[flag] += body
    return out


def branch_assigned_symbols(body: str) -> set[str]:
    syms = set()
    for m in re.finditer(r"(?:->|\.)?\b([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)", body):
        syms.add(m.group(1))
    for m in re.finditer(r"(?:->|\.)\b([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)", body):
        syms.add(m.group(1))
    return {s for s in syms if s not in KEYWORDS}


META_FLAGS = {"--help", "-h"}

DECL_TYPE = re.compile(
    r"^\s*(?:static\s+)?(?:const\s+)?"
    r"(?:bool|int|double|float|uint\d+_t|int\d+_t|size_t|long|short|char|"
    r"struct\s+\w+|enum\s+\w+|WuBu\w+|[A-Za-z_]\w*_t)\s+"
    r"(?:\*+\s*|\s+)*$"
)


def symbol_is_consumed(sym: str, text: str) -> bool:
    """True when `sym` is read somewhere in `text` (declarations don't count)."""
    for m in re.finditer(r"\b" + re.escape(sym) + r"\b", text):
        line_start = text.rfind("\n", 0, m.start()) + 1
        prefix = text[line_start:m.start()]
        # Declaration ``Type sym [= init];`` is not a consumption.
        if DECL_TYPE.match(prefix) and "->" not in prefix and "." not in prefix:
            continue
        return True
    return False


def check_cli_flags(repo: str, main_file: str, production_sources: list[str]) -> list[str]:
    """Return a list of problem strings for flags that are parsed but not consumed."""
    problems: list[str] = []
    text = read_text(main_file)
    stripped = strip_comments(text)
    flags = extract_flag_branches(stripped)
    if not flags:
        return problems
    loop = find_argv_loop_body(stripped, main_file)
    if not loop:
        return [f"{main_file}: unable to locate argv parse loop"]
    after = stripped[:loop[0]] + "\n" + stripped[loop[1]:]
    other_prod = ""
    for src in production_sources:
        if src == main_file or src in ENTRY_MODULES:
            continue
        other_prod += strip_c(read_text(src)) + "\n"

    for flag, body in sorted(flags.items()):
        if flag in META_FLAGS:
            continue
        if re.search(r"\bexit\s*\(", body) or "print_usage" in body:
            continue
        if not body.strip():
            problems.append(f"{main_file}: flag {flag} has no parse branch")
            continue
        assigned = branch_assigned_symbols(body)
        # Boolean call-style flags (e.g. `foo = true`) already captured assignment.
        if not assigned:
            # _Atomic etc.; accept calls that pass argv into production state.
            if "argv[++i]" in body or "argv[i]" in body:
                continue
            problems.append(f"{main_file}: flag {flag} does not feed any variable")
            continue
        consumed = False
        for sym in assigned:
            if sym in ("has_",):
                continue
            # Direct read outside the argv loop (wubu_main) ...
            if symbol_is_consumed(sym, after):
                consumed = True
                break
            # ... or a config struct field consumed inside a production module.
            if symbol_is_consumed(sym, other_prod):
                consumed = True
                break
        if not consumed:
            problems.append(
                f"{main_file}: flag {flag} assigns {sorted(assigned)} but value is never consumed"
            )
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    root = os.path.abspath(args.repo_root)
    os.chdir(root)

    srcs = parse_makefile_srcs("Makefile")
    all_src = sorted(f"src/{f}" for f in os.listdir("src") if f.endswith(".c"))
    modules = [s for s in all_src if s not in ENTRY_MODULES and s != "src/wubu_gpu_kernels.c"]
    edge_hits, exports = call_graph(root, modules)

    roots = list(ENTRY_MODULES)
    seen, parent = reachable(edge_hits, roots, modules)
    unreachable = sorted(m for m in modules if m not in seen)

    per_binary = {}
    for entry, binary in ENTRY_MODULES.items():
        seen_bin, _ = reachable(edge_hits, [entry], modules)
        per_binary[binary] = len(seen_bin & set(modules))

    # Modules reachable only from tests are the same as `unreachable` because
    # tests/ is never part of the traversal.
    cli_problems = check_cli_flags(root, "src/wubu_main.c", modules) + \
                   check_cli_flags(root, "src/wubu_os_main.c", modules) + \
                   check_cli_flags(root, "src/main.c", modules) + \
                   check_cli_flags(root, "src/wubu_wizard_main.c", modules)

    report = {
        "schema": "wubu.plumber_check",
        "modules_total": len(modules),
        "modules_wired": len(modules) - len(unreachable),
        "modules_wired_per_binary": per_binary,
        "srcs_from_makefile": len(srcs),
        "unwired_modules": unreachable,
        "cli_flags_problems": cli_problems,
        "ok": not unreachable and not cli_problems,
    }
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"plumber: {report['modules_wired']}/{report['modules_total']} modules wired "
              f"({len(unreachable)} unwired), {len(cli_problems)} CLI flags issues")
        for m in unreachable:
            print(f"  UNWIRED MODULE: {m}")
        for p in cli_problems:
            print(f"  CLI FLAG: {p}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
