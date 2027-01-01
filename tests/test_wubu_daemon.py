#!/usr/bin/env python3
"""Regression tests for scripts/wubu_daemon.sh checkpoint-promotion/process-scope bugs.

Confirmed weaknesses (before fix):
- best_val_bpc was read straight from sitrep.json, so a stale value recorded
  for a now-missing checkpoint (1.9281) prevented the better current checkpoint
  (1.9431) from ever replacing wubu.best.wubu (freshly measured 1.9633).
- promotion was not gated on a healthy cycle or on fineweb BPC not regressing,
  and best_val_bpc was updated before the promotion gates passed.
- pkill of stream_parquet.py and pgrep of wubu_fast were host-wide, so a
  different worktree's live run was killed or made this daemon yield.
- the cycle counter always restarted at 0 instead of resuming loop_state.json.

These tests drive the real daemon script against a stub repo and assert exact
numbers.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DAEMON = ROOT / "scripts" / "wubu_daemon.sh"

STUB_WUBU_FAST = r'''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

repo = Path(__file__).resolve().parent
ckpt_dir = repo / "checkpoints"


def arg(name):
    if name in sys.argv:
        i = sys.argv.index(name)
        return sys.argv[i + 1] if i + 1 < len(sys.argv) else ""
    return ""


if "--eval" in sys.argv:
    if "--slop-gate" in sys.argv:
        sys.exit(0)
    ckpt = arg("--eval")
    val = arg("--val")
    table = json.loads((ckpt_dir / "stub_table.json").read_text())
    name = Path(ckpt).name
    kind = "fineweb" if "fineweb" in Path(val).name else "val"
    content = Path(ckpt).read_text().strip() if Path(ckpt).exists() else ""
    key = "%s|%s|%s" % (name, content, kind)
    bpc = table.get(key, table.get("%s|*|%s" % (name, kind), 9.9999))
    print("step=100 tokens=1000")
    print("  OVERALL val (100 tok): loss=1.0000  BPC=%.4f  PPL=2.72  max_bn2=0.50000" % float(bpc))
    print("Learned curvatures c_l: [0.07, 0.13, 0.18, 0.27]")
    sys.exit(0)

if "--stream-stdin" in sys.argv:
    sys.stdin.buffer.read()
    save = arg("--save")
    count_path = ckpt_dir / "train_count"
    n = int(count_path.read_text()) if count_path.exists() else 0
    n += 1
    count_path.write_text(str(n))
    Path(save).write_text("wubu%d\n" % n)
    if os.environ.get("WUBU_DAEMON_TEST_FAIL_STREAM") == "1":
        sys.stderr.write("simulated stream failure\n")
        sys.exit(3)
    sys.exit(0)

sys.exit(0)
'''

STUB_STREAM_PARQUET = r'''#!/usr/bin/env python3
import os, sys, time

if "--hang" in sys.argv:
    while True:
        time.sleep(0.2)

if os.environ.get("WUBU_DAEMON_TEST_FAIL_STREAM") == "1":
    sys.stderr.write("simulated parquet stream error\n")
    sys.exit(3)

sys.stdout.write("stream line one\nstream line two\n")
'''

STUB_CKPT_TOOL = r'''#!/usr/bin/env python3
import json, sys
from pathlib import Path

cmd = sys.argv[1] if len(sys.argv) > 1 else ""
if cmd == "verify":
    sys.exit(0)
if cmd == "manifest":
    if "--write" in sys.argv:
        out = Path(sys.argv[sys.argv.index("--write") + 1])
        out.write_text(json.dumps({"ok": True}))
    sys.exit(0)
sys.exit(0)
'''

C_WUBU_FAST = r'''
#include <stdio.h>
#include <string.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "--eval") == 0) {
        printf("step=1 tokens=1\n");
        printf("  OVERALL val (1 tok): loss=1.0000  BPC=1.5000  PPL=2.83  max_bn2=0.50000\n");
        return 0;
    }
    sleep(300);
    return 0;
}
'''


def _base_table() -> dict:
    return {
        "wubu.best.wubu|best|val": 1.9633,
        "wubu.best.wubu|best|fineweb": 2.0500,
        "wubu.wubu|wubu0|val": 1.9431,
        "wubu.wubu|wubu0|fineweb": 2.0400,
    }


def _make_repo(base: Path, table: dict) -> Path:
    repo = base / "repo"
    (repo / "scripts").mkdir(parents=True, exist_ok=True)
    (repo / "checkpoints").mkdir(parents=True, exist_ok=True)
    (repo / "data").mkdir(parents=True, exist_ok=True)
    (repo / "src").mkdir(parents=True, exist_ok=True)
    (repo / "include").mkdir(parents=True, exist_ok=True)

    fast = repo / "wubu_fast"
    fast.write_text(STUB_WUBU_FAST)
    fast.chmod(0o755)

    streamer = repo / "scripts" / "stream_parquet.py"
    streamer.write_text(STUB_STREAM_PARQUET)
    streamer.chmod(0o755)

    ckpt_tool = repo / "scripts" / "wubu_ckpt_tool.py"
    ckpt_tool.write_text(STUB_CKPT_TOOL)
    ckpt_tool.chmod(0o755)

    shutil.copy2(
        ROOT / "scripts" / "wubu_daemon_archive.py",
        repo / "scripts" / "wubu_daemon_archive.py",
    )

    (repo / "checkpoints" / "wubu.wubu").write_text("wubu0\n")
    (repo / "checkpoints" / "wubu.best.wubu").write_text("best\n")
    (repo / "checkpoints" / "stub_table.json").write_text(json.dumps(table))
    (repo / "checkpoints" / "sitrep.json").write_text(json.dumps({
        "updated_at": "2026-01-01 00:00:00 UTC",
        "status": "healthy",
        "cycle": 7,
        "val_bpc": 1.9281,
        "best_val_bpc": 1.9281,
        "fineweb_val_bpc": 1.9800,
        "best_fineweb_val_bpc": 1.9800,
        "rollback_count": 0,
        "step": 100,
        "tokens_seen": 1000,
    }))
    (repo / "checkpoints" / "loop_state.json").write_text(json.dumps({
        "updated_at": "2026-01-01 00:00:00 UTC",
        "cycle": 7,
        "step": 100,
        "tokens_seen": 1000,
        "parquet_offset": 0,
        "parquet_offsets": {},
    }))
    (repo / "checkpoints" / "loop_config.json").write_text(json.dumps({
        "chunk_steps": 1,
        "batch": 1,
        "workers": 1,
        "max_bytes": 65536,
        "row_stride": 1,
        "sleep_sec": 1,
        "replay_ratio": 0.0,
        "scorecard_every_cycles": 0,
        "qwen_eval_every_cycles": 0,
        "sample_every_cycles": 0,
    }))
    (repo / "data" / "wubu_val.txt").write_text("validation text\n" * 20)
    (repo / "data" / "val_fineweb_edu.txt").write_text("fineweb validation text\n" * 20)
    return repo


def _start_daemon(repo: Path, extra_env: dict | None = None) -> subprocess.Popen:
    env = dict(os.environ)
    env["WUBU_REPO_DIR"] = str(repo)
    if extra_env:
        env.update(extra_env)
    log = open(repo / "checkpoints" / "daemon_test.log", "wb")
    proc = subprocess.Popen(
        ["bash", str(DAEMON)], cwd=repo, env=env,
        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    proc._test_log = log  # type: ignore[attr-defined]
    return proc


def _stop_daemon(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5)
    log = getattr(proc, "_test_log", None)
    if log is not None:
        log.close()


def _wait_for(predicate, timeout: float = 30.0, interval: float = 0.05) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


def _history(repo: Path) -> list[dict]:
    path = repo / "checkpoints" / "eval_history.jsonl"
    if not path.exists():
        return []
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    records = []
    for line in lines:
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def _sitrep(repo: Path) -> dict:
    return json.loads((repo / "checkpoints" / "sitrep.json").read_text())


def test_startup_anchor_and_healthy_promotion() -> bool:
    base = Path(tempfile.mkdtemp(prefix="wubu_daemon_anchor_"))
    table = _base_table()
    table["wubu.wubu|wubu1|val"] = 1.9431
    table["wubu.wubu|wubu1|fineweb"] = 2.0400
    repo = _make_repo(base, table)
    proc = _start_daemon(repo)
    try:
        best_path = repo / "checkpoints" / "wubu.best.wubu"

        def _healthy_and_promoted() -> bool:
            if best_path.read_text().strip() != "wubu1":
                return False
            return any(h.get("status") == "healthy" for h in _history(repo))

        promoted = _wait_for(_healthy_and_promoted)
        _stop_daemon(proc)
        hist = _history(repo)
        sitrep = _sitrep(repo)
        loop_state = json.loads((repo / "checkpoints" / "loop_state.json").read_text())

        if not hist or hist[0].get("status") != "starting":
            print("FAIL: missing starting record: %r" % hist[:2])
            return False
        if abs(float(hist[0].get("best_val_bpc", 0)) - 1.9633) > 1e-9:
            print("FAIL: startup did not anchor best_val_bpc on fresh wubu.best.wubu measurement: %r" % hist[0])
            return False
        if int(hist[0].get("cycle", -1)) != 7:
            print("FAIL: startup cycle did not resume loop_state.json (expected 7): %r" % hist[0])
            return False
        healthy = [h for h in hist if h.get("status") == "healthy"]
        if not healthy:
            print("FAIL: no healthy cycle recorded: %r" % hist)
            return False
        if int(healthy[0].get("cycle", -1)) != 8:
            print("FAIL: cycle counter did not resume from loop_state.json (expected 8): %r" % healthy[0])
            return False
        if not promoted:
            print("FAIL: better wubu.wubu (1.9431) never replaced wubu.best.wubu (1.9633)")
            return False
        if abs(float(sitrep.get("best_val_bpc", 0)) - 1.9431) > 1e-9:
            print("FAIL: sitrep best_val_bpc after promotion = %r" % sitrep.get("best_val_bpc"))
            return False
        if int(loop_state.get("cycle", -1)) < 8:
            print("FAIL: loop_state cycle was not advanced: %r" % loop_state)
            return False
        print("daemon startup anchor + healthy promotion + cycle resume OK")
        return True
    finally:
        if proc.poll() is None:
            _stop_daemon(proc)
        shutil.rmtree(base, ignore_errors=True)


def test_fineweb_regression_blocks_promotion() -> bool:
    base = Path(tempfile.mkdtemp(prefix="wubu_daemon_fw_"))
    table = _base_table()
    table["wubu.wubu|wubu1|val"] = 1.9000
    table["wubu.wubu|wubu1|fineweb"] = 2.5000
    repo = _make_repo(base, table)
    proc = _start_daemon(repo)
    try:
        _wait_for(lambda: len([h for h in _history(repo) if h.get("status") == "healthy"]) >= 1)
        _stop_daemon(proc)
        best = (repo / "checkpoints" / "wubu.best.wubu").read_text().strip()
        sitrep = _sitrep(repo)
        if best != "best":
            print("FAIL: promoted a fineweb-regressing checkpoint (%s)" % best)
            return False
        if abs(float(sitrep.get("best_val_bpc", 0)) - 1.9633) > 1e-9:
            print("FAIL: best_val_bpc changed despite held promotion: %r" % sitrep.get("best_val_bpc"))
            return False
        log_md = (repo / "checkpoints" / "training_log.md").read_text()
        if "fineweb BPC regressed" not in log_md:
            print("FAIL: training_log missing fineweb hold reason: %r" % log_md)
            return False
        print("daemon fineweb regression hold OK")
        return True
    finally:
        if proc.poll() is None:
            _stop_daemon(proc)
        shutil.rmtree(base, ignore_errors=True)


def test_stream_retry_does_not_promote() -> bool:
    base = Path(tempfile.mkdtemp(prefix="wubu_daemon_retry_"))
    table = _base_table()
    table["wubu.wubu|wubu1|val"] = 1.9000
    table["wubu.wubu|wubu1|fineweb"] = 2.0000
    repo = _make_repo(base, table)
    proc = _start_daemon(repo, {"WUBU_DAEMON_TEST_FAIL_STREAM": "1"})
    try:
        _wait_for(lambda: any(h.get("status") == "stream_retry" for h in _history(repo)))
        _stop_daemon(proc)
        best = (repo / "checkpoints" / "wubu.best.wubu").read_text().strip()
        sitrep = _sitrep(repo)
        if best != "best":
            print("FAIL: promoted on a non-healthy (stream_retry) cycle (%s)" % best)
            return False
        if abs(float(sitrep.get("best_val_bpc", 0)) - 1.9633) > 1e-9:
            print("FAIL: best_val_bpc changed on stream_retry: %r" % sitrep.get("best_val_bpc"))
            return False
        print("daemon non-healthy promotion gate OK")
        return True
    finally:
        if proc.poll() is None:
            _stop_daemon(proc)
        shutil.rmtree(base, ignore_errors=True)


def test_process_scoping() -> bool:
    base = Path(tempfile.mkdtemp(prefix="wubu_daemon_scope_"))
    other = base / "other_repo"
    (other / "scripts").mkdir(parents=True, exist_ok=True)
    other_streamer = other / "scripts" / "stream_parquet.py"
    other_streamer.write_text("import time\ntime.sleep(300)\n")

    table = _base_table()
    table["wubu.wubu|wubu1|val"] = 1.9431
    table["wubu.wubu|wubu1|fineweb"] = 2.0400
    repo = _make_repo(base, table)
    repo_streamer = repo / "scripts" / "stream_parquet.py"

    sleep_bin = shutil.which("sleep") or "/bin/sleep"
    other_fast = other / "wubu_fast"
    shutil.copy2(sleep_bin, other_fast)
    other_fast.chmod(0o755)

    procs = []
    proc = None
    try:
        p_other_stream = subprocess.Popen([sys.executable, str(other_streamer)],
                                          start_new_session=True)
        p_repo_stream = subprocess.Popen([sys.executable, str(repo_streamer), "--hang"],
                                         start_new_session=True)
        p_other_fast = subprocess.Popen([str(other_fast), "300"], start_new_session=True)
        procs.extend([p_other_stream, p_repo_stream, p_other_fast])

        proc = _start_daemon(repo)
        trained = _wait_for(
            lambda: (repo / "checkpoints" / "train_count").exists()
            and int((repo / "checkpoints" / "train_count").read_text()) >= 1)
        repo_stream_dead = _wait_for(lambda: p_repo_stream.poll() is not None, timeout=5.0)
        _stop_daemon(proc)

        if not trained:
            print("FAIL: out-of-repo wubu_fast prevented this repo's daemon from training")
            return False
        if not repo_stream_dead:
            print("FAIL: in-repo stale stream_parquet.py was not killed")
            return False
        if p_other_stream.poll() is not None:
            print("FAIL: out-of-repo stream_parquet.py was killed (scoping bug)")
            return False
        if p_other_fast.poll() is not None:
            print("FAIL: out-of-repo wubu_fast was killed (scoping bug)")
            return False
        print("daemon process scoping OK")
        return True
    finally:
        if proc is not None and proc.poll() is None:
            _stop_daemon(proc)
        for p in procs:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        shutil.rmtree(base, ignore_errors=True)


def test_in_repo_wubu_fast_yields() -> bool:
    base = Path(tempfile.mkdtemp(prefix="wubu_daemon_yield_"))
    repo = _make_repo(base, _base_table())
    csrc = base / "stub_fast.c"
    csrc.write_text(C_WUBU_FAST)
    fast = repo / "wubu_fast"
    compiled = subprocess.run(
        ["gcc", "-std=c11", "-O0", "-o", str(fast), str(csrc)],
        capture_output=True, text=True)
    if compiled.returncode != 0:
        print("FAIL: could not compile in-repo wubu_fast stub: %s" % compiled.stderr)
        shutil.rmtree(base, ignore_errors=True)
        return False
    fast.chmod(0o755)

    manual = None
    proc = None
    try:
        manual = subprocess.Popen([str(fast), "--manual"], start_new_session=True)
        time.sleep(0.2)
        proc = _start_daemon(repo)
        yielded = _wait_for(
            lambda: (repo / "checkpoints" / "sitrep.json").exists()
            and _sitrep(repo).get("status") == "yielding_to_manual_run")
        _stop_daemon(proc)
        if not yielded:
            print("FAIL: in-repo wubu_fast did not make the daemon yield: %r" % _sitrep(repo))
            return False
        if (repo / "checkpoints" / "train_count").exists():
            print("FAIL: daemon trained while an in-repo wubu_fast was active")
            return False
        print("daemon in-repo wubu_fast yield OK")
        return True
    finally:
        if proc is not None and proc.poll() is None:
            _stop_daemon(proc)
        if manual is not None and manual.poll() is None:
            try:
                os.killpg(manual.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                manual.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        shutil.rmtree(base, ignore_errors=True)


def main() -> int:
    tests = [
        test_startup_anchor_and_healthy_promotion,
        test_fineweb_regression_blocks_promotion,
        test_stream_retry_does_not_promote,
        test_process_scoping,
        test_in_repo_wubu_fast_yields,
    ]
    ok = True
    for test in tests:
        ok = test() and ok
    if ok:
        print("ALL wubu_daemon regression tests passed (%d/%d)" % (len(tests), len(tests)))
        return 0
    print("wubu_daemon regression tests FAILED")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
