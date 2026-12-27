#!/usr/bin/env python3
"""Planted-fault negative tests for the Phase 3/4 red-team audit.

Every scanner in ``scripts/wubu_devils_advocate.py`` is exercised twice:

* a planted-fault fixture that must be reported (stubbed flag, tautological
  assertion, mocked score, baked manifold define, version label), and
* a clean control fixture that must stay silent.

If a scanner ever regresses to a no-op the fault fixture stops failing and the
suite fails loudly.  The real repo is also asserted to be clean so a newly
introduced Phase 3/4 weakness breaks this test.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ADVOCATE = REPO_ROOT / "scripts" / "wubu_devils_advocate.py"

if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))


def _load_advocate():
    spec = importlib.util.spec_from_file_location("wubu_devils_advocate", ADVOCATE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


advocate = _load_advocate()


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class DeadCliFlagFixtures(unittest.TestCase):
    def test_stubbed_c_flag_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "stub.c", "\n".join([
                "#include <string.h>",
                "int main(int argc, char **argv) {",
                "    int stub_flag = 0;",
                "    for (int i = 1; i < argc; i++) {",
                '        if (strcmp(argv[i], "--stub-flag") == 0) {',
                "            stub_flag = 1;",
                "        }",
                "    }",
                "    return 0;",
                "}",
            ]) + "\n")
            findings = advocate.scan_dead_cli_flags(root, ["stub.c"])
            self.assertTrue(findings, "stubbed --stub-flag was not reported")
            self.assertEqual(findings[0]["flag"], "--stub-flag")
            self.assertEqual(findings[0]["target"], "stub_flag")

    def test_wired_c_flag_is_clean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "wired.c", "\n".join([
                "#include <string.h>",
                "int main(int argc, char **argv) {",
                "    int used_flag = 0;",
                "    for (int i = 1; i < argc; i++) {",
                '        if (strcmp(argv[i], "--used-flag") == 0) {',
                "            used_flag = 1;",
                "        }",
                "    }",
                "    if (used_flag) { return 7; }",
                "    return 0;",
                "}",
            ]) + "\n")
            self.assertEqual(advocate.scan_dead_cli_flags(root, ["wired.c"]), [])

    def test_stubbed_python_argparse_flag_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "gate.py", "\n".join([
                "import argparse",
                "parser = argparse.ArgumentParser()",
                'parser.add_argument("--seed", type=int, default=1)',
                "args = parser.parse_args()",
                "print('seed ignored')",
            ]) + "\n")
            findings = advocate.scan_dead_cli_flags(root, ["gate.py"])
            self.assertTrue(findings)
            self.assertEqual(findings[0]["flag"], "--seed")


class TautologyFixtures(unittest.TestCase):
    def test_tautological_c_checks_are_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "test_stub.c", "\n".join([
                "#define CHECK(cond, fmt, ...) do { if (!(cond)) return 1; } while (0)",
                "int main(void) {",
                '    CHECK(1 == 1, "cannot fail");',
                "    int x = 3;",
                '    CHECK(x == x, "self compare");',
                "    return 0;",
                "}",
            ]) + "\n")
            findings = advocate.scan_tautological_assertions(root, ["test_stub.c"])
            self.assertGreaterEqual(len(findings), 2, findings)

    def test_value_sensitive_c_checks_are_clean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "test_ok.c", "\n".join([
                "#define CHECK(cond, fmt, ...) do { if (!(cond)) return 1; } while (0)",
                "int main(void) {",
                "    int x = 3;",
                '    CHECK(x == 3, "x is 3");',
                "    return 0;",
                "}",
            ]) + "\n")
            self.assertEqual(advocate.scan_tautological_assertions(root, ["test_ok.c"]), [])

    def test_tautological_python_asserts_are_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "test_stub.py", "\n".join([
                "import unittest",
                "class T(unittest.TestCase):",
                "    def test_a(self):",
                "        assert True",
                "        assert 1 == 1",
                "        self.assertEqual(3, 3)",
                "        self.assertTrue(True)",
            ]) + "\n")
            findings = advocate.scan_tautological_assertions(root, ["test_stub.py"])
            self.assertGreaterEqual(len(findings), 4, findings)


class MockScoreFixtures(unittest.TestCase):
    def test_mock_gate_without_execution_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "mock_gate.py", "\n".join([
                "import json",
                "def main():",
                "    report = {'passed': True, 'score': 1.0, 'accuracy_pct': 100.0}",
                "    print(json.dumps(report))",
                "    return 0",
                "if __name__ == '__main__':",
                "    raise SystemExit(main())",
            ]) + "\n")
            findings = advocate.scan_mock_gate_scores(root, ["mock_gate.py"])
            rules = {f["rule"] for f in findings}
            self.assertIn("gate_without_execution", rules)
            self.assertIn("gate_without_threshold", rules)
            self.assertIn("gate_without_failure_path", rules)

    def test_live_gate_control_is_clean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "live_gate.py", "\n".join([
                "import subprocess, sys",
                "def main():",
                "    completed = subprocess.run(['./bin', '--score'], capture_output=True, text=True)",
                "    score = float(completed.stdout.strip() or '-1')",
                "    if score < 0.5:",
                "        return 1",
                "    return 0",
                "if __name__ == '__main__':",
                "    sys.exit(main())",
            ]) + "\n")
            self.assertEqual(advocate.scan_mock_gate_scores(root, ["live_gate.py"]), [])


class ManifoldAndVersionFixtures(unittest.TestCase):
    def test_hardcoded_manifold_define_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "src/stub.c", "#define WUBU_TANGENT_BETA 0.1\n")
            findings = advocate.scan_hardcoded_manifold_constants(root, ["src/stub.c"])
            self.assertEqual(len(findings), 1)
            self.assertEqual(findings[0]["rule"], "hardcoded_manifold_define")

    def test_config_driven_source_is_clean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "src/clean.c", "double tangent_beta = cfg->tangent_beta;\n")
            self.assertEqual(
                advocate.scan_hardcoded_manifold_constants(root, ["src/clean.c"]), [])

    def test_version_label_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            label = "wubu_" + "v" + "00" + "2" + "_forward"
            _write(root, "src/v_coded.c",
                   "int %s(void) { return 0; }\n" % label)
            findings = advocate.scan_version_labels(root, ["src/v_coded.c"])
            self.assertEqual(len(findings), 1)
            self.assertEqual(findings[0]["rule"], "version_label_baked")

    def test_timeless_identifier_is_clean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "src/clean.c", "int wubu_kvfs_pager_open(void) { return 0; }\n")
            self.assertEqual(advocate.scan_version_labels(root, ["src/clean.c"]), [])


class Phase34ModuleEvidenceFixtures(unittest.TestCase):
    def test_missing_negative_test_fails_module_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "tests/test_wizard_train.c", "int main(void) { return 0; }\n")
            evidence = advocate.audit_phase34_module_evidence(root)
            self.assertFalse(evidence["wizard_train"]["negative_gate_test"])
            self.assertFalse(evidence["wizard_train"]["passed"])
            self.assertFalse(evidence["wizard_train"]["files_present"])

    def test_real_repo_phase34_audit_is_clean(self) -> None:
        audit = advocate.audit_phase34_modules(REPO_ROOT)
        self.assertTrue(audit["passed"], json.dumps(audit)[:2000])
        for key in ("dead_cli_flags", "tautological_assertions", "mock_gate_scores",
                    "hardcoded_manifold_constants", "version_labels"):
            self.assertEqual(audit[key]["n"], 0, key)
        for name, block in audit["modules"].items():
            self.assertTrue(block["passed"], name)
        self.assertTrue(audit["modules"]["wizard_train"]["negative_gate_test"])
        self.assertTrue(audit["modules"]["wubuos"]["queue_bound_enforced"])
        self.assertTrue(audit["modules"]["mtp_mla"]["exact_match_asserted"])
        self.assertTrue(audit["modules"]["sniff_live"]["require_live_fail_closed"])
        self.assertTrue(audit["modules"]["runtime_hooks"]["kvfs_pager_wired"])

    def test_real_docket_has_phase34_charges_and_is_in_sync(self) -> None:
        docket_path = REPO_ROOT / "research" / "devils_advocacy_docket.json"
        docket = json.loads(docket_path.read_text(encoding="utf-8"))
        by_id = {charge["id"]: charge for charge in docket["charges"]}
        for cid in ("D16", "D18"):
            self.assertIn(cid, by_id)
        for n in range(35, 46):
            self.assertIn("D%02d" % n, by_id)
        for n in range(35, 45):
            charge = by_id["D%02d" % n]
            self.assertEqual(charge["judge_verdict"], "REBUTTED_WITH_PROOF",
                             "phase34 charge %s regressed" % charge["id"])
        sync = advocate.report_matches_docket(REPO_ROOT)
        self.assertTrue(sync["in_sync"],
                        "report and docket charge counts drifted: %s" % sync)


if __name__ == "__main__":
    unittest.main(verbosity=2)
