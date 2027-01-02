#!/usr/bin/env python3
"""Regression checks for the tangent-flow A/B docs and runner input paths."""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "wubu_tangent_flow_ab.py"
NOW = ROOT / "docs" / "NOW.md"
FIELD = ROOT / "docs" / "TANGENT_FLOW_FIELD.md"


def _load():
    spec = importlib.util.spec_from_file_location("tangent_flow_ab", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _tangent_flow_line() -> str:
    text = NOW.read_text(encoding="utf-8")
    for line in text.splitlines():
        if line.startswith("- tangent-flow A/B (G1)"):
            return line
    raise AssertionError("tangent-flow A/B needs-gpu entry missing from docs/NOW.md")


def test_queued_command_uses_repo_relative_fineweb_path():
    line = _tangent_flow_line()
    assert "--domain fineweb=data/val_fineweb_edu.txt" in line
    assert "--domain fineweb=val_fineweb_edu.txt" not in line


def test_win_threshold_stays_strict():
    line = _tangent_flow_line()
    assert "<= -0.008" in line and "+0.008" in line
    assert "-0.005" not in line and "+0.010" not in line
    field = FIELD.read_text(encoding="utf-8")
    assert "<= -0.008" in field and "`+0.008`" in field
    assert "-0.005" not in field and "+0.010" not in field


def test_missing_domain_path_fails_closed(tmp_path):
    mod = _load()
    train = tmp_path / "train.txt"
    val = tmp_path / "val.txt"
    train.write_text("x", encoding="utf-8")
    val.write_text("x", encoding="utf-8")
    assert mod.missing_inputs(str(train), str(val), []) == []
    missing = mod.missing_inputs(str(train), str(val),
                                 [("fineweb", "val_fineweb_edu.txt")])
    assert missing == ["domain:fineweb=val_fineweb_edu.txt"]


if __name__ == "__main__":
    import tempfile

    test_queued_command_uses_repo_relative_fineweb_path()
    test_win_threshold_stays_strict()
    with tempfile.TemporaryDirectory() as td:
        test_missing_domain_path_fails_closed(Path(td))
    print("PASS test_tangent_flow_ab_paths")
