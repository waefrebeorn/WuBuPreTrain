#!/usr/bin/env python3
"""Gate AL main-loop wiring audit.

Fails when a core ``SRCS`` module or a parsed CLI flag is only reachable from a
test/side-probe binary instead of a production main loop (train / eval /
generate).  The audit is purely static over the compiled object files, so it
never depends on a model or dataset:

  1. Parse ``SRCS`` from the Makefile and build the symbol call graph from the
     production entrypoints (``wubu_main``, ``main``, ``wubu_os_main``,
     ``wubu_wizard_main``).
  2. Fail if any ``SRCS`` module outside the explicit library-only allowlist is
     unreachable from every production entrypoint.
  3. Fail if a CLI flag parsed by ``wubu_main.c`` assigns a variable that is
     never consumed outside the argument-parsing block / usage text.
  4. Fail if the GPU path is the synthetic probe only, or if the synthetic
     hyper-RL gate is wired into the production binary instead of the real
     held-out model path.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

SCHEMA = "wubu.wiring_audit/1"

DEFAULT_GATE_ONLY_MODULES = (
    "src/wubu_aether_sync.c",
    "src/wubu_fastgemm.c",
    "src/wubu_os_agent.c",
    "src/wubu_os_exec_allow.c",
    "src/wubu_os_note_prov.c",
    "src/wubu_os_restricted_view.c",
    "src/wubu_os_proc_group.c",
)


def _parse_srcs(makefile_text: str) -> list[str]:
    m = re.search(r"^SRCS\s*:=\s*((?:.*\\\n)*.*)$", makefile_text, re.M)
    if not m:
        return []
    return m.group(1).replace("\\\n", " ").split()


def _nm_symbols(path: str, flag: str) -> set[str]:
    out = subprocess.run(["nm", flag, "-P", path], capture_output=True,
                         text=True, check=False).stdout
    syms: set[str] = set()
    for line in out.splitlines():
        parts = line.split()
        if not parts:
            continue
        syms.add(parts[0].split("@")[0])
    return syms


def _module_object(src: str, obj_dir: str) -> str:
    base = os.path.basename(src)
    return os.path.join(obj_dir, "src", base.replace(".c", ".o"))


def _reachability(root: str, obj_dir: str, srcs: list[str]):
    objs: dict[str, tuple[set[str], set[str]]] = {}
    missing_objects: list[str] = []
    for src in srcs:
        obj = _module_object(src, obj_dir)
        if not os.path.isfile(obj):
            missing_objects.append(obj)
            continue
        objs[src] = (_nm_symbols(obj, "--defined-only"), _nm_symbols(obj, "-u"))
    entries = {
        "src/wubu_main.c": os.path.join(obj_dir, "src", "wubu_main.o"),
        "main.c": os.path.join(obj_dir, "src", "main.o"),
        "wubu_os_main.c": os.path.join(obj_dir, "src", "wubu_os_main.o"),
        "wubu_wizard_main.c": os.path.join(obj_dir, "src", "wubu_wizard_main.o"),
    }
    # The fast variant does not build the wizard binary; fall back to the std
    # object directory for entrypoints that only exist there.
    std_dir = os.path.join(os.path.dirname(obj_dir), "std", "src")
    starts: list[str] = []
    for name, obj in entries.items():
        if not os.path.isfile(obj):
            alt = os.path.join(std_dir, os.path.basename(obj))
            if os.path.isfile(alt):
                obj = alt
        if os.path.isfile(obj):
            objs[name] = (_nm_symbols(obj, "--defined-only"), _nm_symbols(obj, "-u"))
            starts.append(name)
    defined_by: dict[str, set[str]] = {}
    for mod, (_d, _u) in objs.items():
        for sym in _d:
            defined_by.setdefault(sym, set()).add(mod)
    reach = set(starts)
    stack = list(starts)
    while stack:
        mod = stack.pop()
        _d, u = objs[mod]
        for sym in u:
            for owner in defined_by.get(sym, ()):
                if owner not in reach:
                    reach.add(owner)
                    stack.append(owner)
    return {src for src in objs if src in srcs}, reach, missing_objects


def _strip_c_comments_and_strings(text: str) -> str:
    """Blank comments and string/char literals, preserving line structure."""
    out = []
    index = 0
    state = "code"
    length = len(text)
    while index < length:
        char = text[index]
        nxt = text[index + 1] if index + 1 < length else ""
        if state == "code":
            if char == "/" and nxt == "/":
                out.extend((" ", " "))
                index += 2
                state = "line_comment"
            elif char == "/" and nxt == "*":
                out.extend((" ", " "))
                index += 2
                state = "block_comment"
            elif char == '"':
                out.append(" ")
                index += 1
                state = "string"
            elif char == "'":
                out.append(" ")
                index += 1
                state = "char"
            else:
                out.append(char)
                index += 1
        elif state == "line_comment":
            if char == "\n":
                out.append("\n")
                state = "code"
            else:
                out.append(" ")
            index += 1
        elif state == "block_comment":
            if char == "*" and nxt == "/":
                out.extend((" ", " "))
                index += 2
                state = "code"
            else:
                out.append("\n" if char == "\n" else " ")
                index += 1
        else:
            if char == "\\" and index + 1 < length:
                out.extend((" ", "\n" if text[index + 1] == "\n" else " "))
                index += 2
            elif (state == "string" and char == '"') or (state == "char" and char == "'"):
                out.append(" ")
                index += 1
                state = "code"
            else:
                out.append("\n" if char == "\n" else " ")
                index += 1
    return "".join(out)


def _has_c_call(text: str, symbol: str) -> bool:
    return bool(re.search(r"\b%s\s*\(" % re.escape(symbol), text))


def _find_block(text: str, open_index: int) -> int:
    depth = 0
    for j in range(open_index, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return j
    return len(text)


def _audit_cli_flags(main_src: str):
    """Return (flags_total, unwired) for flags parsed by the CLI."""
    try:
        src = Path(main_src).read_text(encoding="utf-8")
    except OSError:
        return 0, ["<unreadable wubu_main.c>"]
    try:
        start = src.index("for (int i = 1; i < argc; i++)")
    except ValueError:
        return 0, ["<argument parsing loop not found>"]
    open_brace = src.index("{", start)
    close_brace = _find_block(src, open_brace)
    parse_loop = src[open_brace:close_brace + 1]
    # Remove the usage-printer function from the consumption side so a flag that
    # is only mentioned in the help text does not count as wired.
    rest = src[:open_brace] + src[close_brace + 1:]
    usage_m = re.search(r"static void [A-Za-z0-9_]*usage[A-Za-z0-9_]*\([^)]*\)\s*\{", rest)
    if usage_m:
        u_open = rest.index("{", usage_m.start())
        u_close = _find_block(rest, u_open)
        rest = rest[:usage_m.start()] + rest[u_close + 1:]
    # Comments and literals must not make a dead flag look consumed.
    rest = _strip_c_comments_and_strings(rest)

    flags: dict[str, list[str]] = {}
    matches = list(re.finditer(r'strcmp\(argv\[i\], "(--[a-z0-9-]+)"\)', parse_loop))
    for idx, m in enumerate(matches):
        flag = m.group(1)
        # A branch ends at the next `else` clause (combined strcmp conditions on
        # the same branch stay inside the segment).
        boundary = re.search(r"\n\s*else\b", parse_loop[m.end():])
        next_start = (m.end() + boundary.start()) if boundary else len(parse_loop)
        seg = parse_loop[m.end():next_start]
        if idx + 1 < len(matches) and matches[idx + 1].start() < next_start:
            seg = parse_loop[m.end():next_start]
        # Handle both plain locals (`x = ...`) and struct/member targets
        # (`opts.field = ...`, `opts.donors[opts.n++] = ...`).  Scan every
        # assignment: take the identifiers between the previous statement
        # boundary and the `=` sign so subscripts/casts do not hide the target.
        assigned: list[str] = []
        for eq in re.finditer(r"(?<![=!<>])=(?!=)", seg):
            prefix = seg[:eq.start()]
            stmt_start = max(prefix.rfind(";"), prefix.rfind("{"),
                             prefix.rfind("}")) + 1
            lhs = prefix[stmt_start:]
            ids = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", lhs)
            for ident in ids:
                if ident not in ("if", "else", "for", "while", "return"):
                    assigned.append(ident)
        has_return = "return" in seg
        flags[flag] = assigned + (["<return>"] if has_return else [])

    def _read_outside_declaration(name: str) -> bool:
        decl = re.compile(
            r"\b(?:(?:static|const)\s+)*(?:char\s*\*|double|float|long|int|"
            r"unsigned(?:\s+\w+)?|uint\w*|int\w*|size_t|bool)\s+%s\b"
            r"(?:\s*\[[^\]]*\])?\s*(?:=[^;]*)?;" % re.escape(name))
        cleaned = decl.sub("", rest)
        return bool(re.search(r"\b%s\b" % re.escape(name), cleaned))

    c_type_words = {
        "char", "double", "float", "long", "int", "unsigned", "short",
        "uint8_t", "uint16_t", "uint32_t", "uint64_t", "int8_t", "int16_t",
        "int32_t", "int64_t", "size_t", "bool", "const", "static",
    }
    unwired: list[str] = []
    for flag, names in flags.items():
        candidates = [n for n in names
                      if n not in ("argc", "i", "<return>") and n not in c_type_words]
        if not candidates:
            # Terminal flags (e.g. --help) that return directly are wired.
            if "<return>" in names:
                continue
            unwired.append(flag)
            continue
        if not any(_read_outside_declaration(v) for v in candidates):
            unwired.append(flag)
    return len(flags), unwired


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="WuBu Gate AL main-loop wiring audit")
    parser.add_argument("--root", default=".")
    parser.add_argument("--obj-dir", default="obj/fast")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--allow-library-only", action="append", default=None,
                        help="SRCS module allowed to be gate-harness only")
    args = parser.parse_args(argv)

    root = os.path.abspath(args.root)
    makefile = os.path.join(root, "Makefile")
    srcs = _parse_srcs(Path(makefile).read_text(encoding="utf-8"))
    allow = set(args.allow_library_only) if args.allow_library_only is not None \
        else set(DEFAULT_GATE_ONLY_MODULES)

    modules, reach, missing = _reachability(root, os.path.join(root, args.obj_dir), srcs)
    unreachable = sorted(src for src in srcs if src not in reach and src not in allow)
    library_only = sorted(src for src in srcs if src in allow and src not in reach)

    main_path = os.path.join(root, "src", "wubu_main.c")
    flags_total, unwired_flags = _audit_cli_flags(main_path)
    main_text = _strip_c_comments_and_strings(
        Path(main_path).read_text(encoding="utf-8"))
    gpu_real_wired = _has_c_call(main_text, "wubu_gpu_model_train_step")
    gpu_probe_only = _has_c_call(main_text, "wubu_gpu_run_step")
    hyper_real_wired = _has_c_call(main_text, "wubu_hyper_rl_model_train")
    hyper_probe_only = _has_c_call(main_text, "wubu_hyper_rl_gate_run")

    passed = (
        not missing
        and not unreachable
        and not unwired_flags
        and gpu_real_wired
        and not gpu_probe_only
        and hyper_real_wired
        and not hyper_probe_only
    )
    doc = {
        "schema": SCHEMA,
        "passed": passed,
        "modules_total": len(srcs),
        "modules_reachable": len(modules & reach),
        "unreachable_modules": unreachable,
        "library_only_modules": library_only,
        "missing_objects": sorted(missing),
        "flags_total": flags_total,
        "unwired_flags": sorted(unwired_flags),
        "gpu_real_step_wired": gpu_real_wired,
        "gpu_probe_only": gpu_probe_only,
        "hyper_rl_real_path_wired": hyper_real_wired,
        "hyper_rl_probe_only": hyper_probe_only,
    }
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(doc, handle, sort_keys=True, indent=2)
            handle.write("\n")
    print(json.dumps(doc, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
