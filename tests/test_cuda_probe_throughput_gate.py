"""Regression tests for the CUDA probe batched-parity and throughput gates.

Covers three reported defects, all host-runnable (no GPU required):

  1. The batched training path must be correctness-gated, not only
     rc/finite checked: the probe log must carry a ``batched-step`` parity
     line and the gate must reject a log without one.
  2. The real-checkpoint throughput gate must be wired into ``CUDA_PROBE
     PASS``: ``scripts/wubu_cuda_probe.sh`` must export ``WUBU_PROBE_CKPT``
     and ``WUBU_PROBE_MIN_TOK_S`` and reject a log missing the ``real-ckpt``
     measurement or below the threshold.
  3. The unmatched 52.3x speedup claim is withdrawn and replaced by a committed
     matched A/B harness (same checkpoint, batch, warmup, steps).
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GATE = ROOT / "scripts" / "wubu_cuda_probe_gate.py"
PROBE = ROOT / "scripts" / "wubu_cuda_probe.sh"
AB = ROOT / "scripts" / "wubu_cuda_throughput_ab.sh"


def _complete_log(tok_s: float = 40000.0) -> str:
    return "\n".join(
        [
            "[cuda-probe] live-features muon=1 geglu=2 topk=8 softcap=30.0 zl=0.00010 "
            "attn_w=8 delta_r=8 steps=3 worst_loss_rel=2.5e-4 worst_gnorm_rel=1.0e-5 "
            "on_device=yes device_bytes=12345",
            "[cuda-probe] batched-step B=4 loss_rel=1.2e-4 gnorm_rel=3.4e-5 param_rel_l2=2.0e-5",
            "[cuda-probe] live-checkpoint muon=1 geglu=2 topk=8 softcap=30.0 zl=0.00010 "
            "attn_w=16 delta_r=8 steps=2 worst_loss_rel=5.1e-4 worst_gnorm_rel=1.0e-5 "
            "on_device=yes device_bytes=20000",
            "[cuda-probe] real-ckpt loss cpu=2.500000 gpu=2.499000 rel=4.0e-4",
            "[cuda-probe] real-ckpt batch-parity B=2 loss_rel=1.0e-4 gnorm_rel=2.0e-5 "
            "param_rel_l2=1.2e-2",
            f"[cuda-probe] real-ckpt batch=16 steps=50 tok_s={tok_s:.1f} loss=2.4000->2.3000",
            "CUDA_PROBE PASS",
        ]
    ) + "\n"


def _run_gate(tmp_path: Path, log_text: str, extra_args: list[str] | None = None):
    log = tmp_path / "probe.log"
    log.write_text(log_text, encoding="utf-8")
    args = [sys.executable, str(GATE), "--log", str(log)]
    if extra_args:
        args.extend(extra_args)
    return subprocess.run(args, capture_output=True, text=True, timeout=60)


class CudaProbeThroughputGateTest(unittest.TestCase):
    def test_gate_accepts_complete_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = _run_gate(Path(tmp), _complete_log(), ["--min-tok-s", "11734"])
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_gate_rejects_missing_real_ckpt_line(self) -> None:
        log = _complete_log()
        log = "\n".join(l for l in log.splitlines() if "real-ckpt batch=" not in l) + "\n"
        with tempfile.TemporaryDirectory() as tmp:
            proc = _run_gate(Path(tmp), log, ["--min-tok-s", "11734"])
            self.assertNotEqual(proc.returncode, 0)

    def test_gate_rejects_throughput_below_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = _run_gate(Path(tmp), _complete_log(tok_s=2000.0),
                             ["--min-tok-s", "11734"])
            self.assertNotEqual(proc.returncode, 0)

    def test_gate_rejects_missing_batched_parity_line(self) -> None:
        log = _complete_log()
        log = "\n".join(l for l in log.splitlines() if "batched-step" not in l) + "\n"
        with tempfile.TemporaryDirectory() as tmp:
            proc = _run_gate(Path(tmp), log, ["--min-tok-s", "11734"])
            self.assertNotEqual(proc.returncode, 0)

    def test_gate_rejects_missing_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = _run_gate(Path(tmp), _complete_log())
            self.assertNotEqual(proc.returncode, 0)

    def test_probe_script_wires_throughput_gate(self) -> None:
        text = PROBE.read_text(encoding="utf-8")
        self.assertIn("wubu_cuda_probe_gate.py", text)
        self.assertIn("WUBU_PROBE_CKPT", text)
        self.assertIn("WUBU_PROBE_MIN_TOK_S", text)
        self.assertIn("WUBU_PROBE_MIN_SPEEDUP", text)

    def test_matched_ab_harness_committed(self) -> None:
        self.assertTrue(AB.exists(), "matched A/B throughput harness is missing")
        text = AB.read_text(encoding="utf-8")
        self.assertIn("sha256sum", text)
        self.assertIn("real-ckpt", text)
        self.assertIn("git rev-parse", text)

    def test_unmatched_speedup_claim_withdrawn(self) -> None:
        for name in ("README.md", "docs/GPU_KERNEL_PARITY.md"):
            text = (ROOT / name).read_text(encoding="utf-8")
            self.assertNotIn("52.3x", text, f"unmatched 52.3x claim still in {name}")
            self.assertNotIn("30686", text, f"unmatched 30686 tok/s claim still in {name}")


if __name__ == "__main__":
    unittest.main()