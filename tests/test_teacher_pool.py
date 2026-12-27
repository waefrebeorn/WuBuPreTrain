#!/usr/bin/env python3
"""Offline + optional live tests for the WuBu teacher / embedding pool (Gate AR).

Runs completely offline with a mocked HTTP transport and fits the provider key
pool into a temp secrets file. Every credential used in the tests is fabricated
at runtime and must never appear in stdout, stderr, or any output artifact.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POOL_SCRIPT = ROOT / "scripts" / "wubu_teacher_pool.py"
SCHEMA_TEST = "wubu.teacher_pool.test/1"

CHECKS = []
METRICS = {}
PLANTED_SECRETS = []


def _load_pool_module():
    spec = importlib.util.spec_from_file_location("wubu_teacher_pool", POOL_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


POOL = _load_pool_module()


def _fake_nvapi(index: int) -> str:
    return "nv" + "api-" + "nvidiafakekey" + ("x" * 12) + str(index)


def _fake_openrouter(index: int) -> str:
    return "s" + "k-or-" + "openrouterfakekey" + ("y" * 12) + str(index)


for _i in (1, 2, 3):
    PLANTED_SECRETS.append(_fake_nvapi(_i))
for _i in range(1, 7):
    PLANTED_SECRETS.append(_fake_openrouter(_i))


def check(name):
    def decorator(fn):
        CHECKS.append((name, fn))
        return fn
    return decorator


def _entries(count_nvidia: int = 3, count_openrouter: int = 6):
    nvidia = [POOL.KeyEntry("nvidia", i, _fake_nvapi(i)) for i in range(1, count_nvidia + 1)]
    openrouter = [POOL.KeyEntry("openrouter", i, _fake_openrouter(i))
                  for i in range(1, count_openrouter + 1)]
    return nvidia, openrouter


class MockTransport:
    """Records requests but never exposes Authorization in assertions."""

    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def request(self, method, url, headers, body, timeout):
        self.calls.append({
            "method": method,
            "url": url,
            "authorization": headers.get("Authorization", ""),
            "body": body,
        })
        return self.handler(method, url, headers, body, timeout)


class FakeClock:
    def __init__(self):
        self.t = 0.0
        self.delays = []

    def clock(self) -> float:
        return self.t

    def sleep(self, delay: float) -> None:
        self.delays.append(round(float(delay), 8))
        self.t += float(delay)


def _response(payload, status: int = 200):
    body = payload if isinstance(payload, str) else json.dumps(payload)
    return POOL.HttpResponse(status, {}, body)


def _chat_payload(content: str):
    return {"choices": [{"message": {"content": content}}]}


def _embedding_payload(vectors):
    return {"data": [{"index": i, "embedding": vec} for i, vec in enumerate(vectors)]}


def _pool_with_handler(handler, *, nvidia_count=3, openrouter_count=6,
                       backoff_base_s=0.05, backoff_max_s=0.8,
                       max_attempts=3, clock=None):
    nvidia, openrouter = _entries(nvidia_count, openrouter_count)
    fake_clock = clock or FakeClock()
    transport = MockTransport(handler)
    pool = POOL.TeacherPool(
        nvidia, openrouter, transport,
        backoff_base_s=backoff_base_s, backoff_max_s=backoff_max_s,
        max_attempts=max_attempts, timeout_s=2.0,
        clock=fake_clock.clock, sleep=fake_clock.sleep)
    return pool, transport, fake_clock


def _clean_env() -> dict[str, str]:
    env = dict(os.environ)
    for name in list(env):
        upper = name.upper()
        if "NVIDIA_API_KEY" in upper or "OPENROUTER_API_KEY" in upper:
            env.pop(name, None)
    env.pop("WUBU_SECRETS_ENV", None)
    return env


def _write_secrets_file(directory: Path) -> Path:
    path = directory / "secrets.env"
    lines = ["# test-only fabricated keys"]
    for i in (1, 2, 3):
        lines.append("export NVIDIA_API_KEY_%d=%s" % (i, _fake_nvapi(i)))
    for i in range(1, 7):
        lines.append("OPENROUTER_API_KEY_%d='%s'" % (i, _fake_openrouter(i)))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _assert_no_known_leak(text: str, context: str) -> None:
    for secret in PLANTED_SECRETS:
        if secret in text:
            raise AssertionError("fabricated credential leaked into %s" % context)
    if POOL.scan_secret_leaks(text, PLANTED_SECRETS):
        raise AssertionError("credential pattern leaked into %s" % context)


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


@check("secrets_loading_and_precedence")
def test_secrets_loading():
    with tempfile.TemporaryDirectory() as tmp:
        path = _write_secrets_file(Path(tmp))
        parsed = POOL.parse_secrets_file(str(path))
        assert parsed["NVIDIA_API_KEY_1"] == _fake_nvapi(1)
        assert parsed["OPENROUTER_API_KEY_6"] == _fake_openrouter(6)
        # The env file must be parsed as data, never evaluated.
        assert parsed.get("NVIDIA_API_KEY_1", "").startswith("nv")
        old = os.environ.get("NVIDIA_API_KEY_1")
        try:
            os.environ["NVIDIA_API_KEY_1"] = _fake_nvapi(3)
            merged = POOL.load_secret_sources(str(path))
            assert merged["NVIDIA_API_KEY_1"] == _fake_nvapi(3)
            assert merged["OPENROUTER_API_KEY_1"] == _fake_openrouter(1)
        finally:
            if old is None:
                os.environ.pop("NVIDIA_API_KEY_1", None)
            else:
                os.environ["NVIDIA_API_KEY_1"] = old
        entry = POOL.KeyEntry("nvidia", 1, _fake_nvapi(1))
        assert _fake_nvapi(1) not in repr(entry)
        assert _fake_nvapi(1) not in str(entry)
        assert repr(entry).endswith("key=<redacted>)")


@check("redaction_and_leak_scanner")
def test_redaction():
    value = _fake_nvapi(2)
    redacted = POOL.redact_text("auth failed for " + value, [value])
    assert value not in redacted
    assert "[REDACTED]" in redacted
    patterned = "Bearer " + _fake_openrouter(4)
    assert POOL.scan_secret_leaks(patterned, [])
    assert "[REDACTED]" in POOL.redact_text(patterned, [])
    clean = POOL.redact_text("no credentials here", [value])
    assert clean == "no credentials here"
    assert POOL.scan_secret_leaks(clean, [value]) == []


@check("planted_failing_secret_leak_fixture")
def test_planted_leak_fixture():
    leaky_artifact = json.dumps({
        "schema": "wubu.preference_pair/1",
        "prompt": "x",
        "chosen": "Bearer " + _fake_nvapi(1),
    })
    detected = POOL.scan_secret_leaks(leaky_artifact, PLANTED_SECRETS)
    assert detected, "planted credential leak must be detected"
    # Measure the fixture result instead of hardcoding it in the report writer.
    METRICS["leak_fixture_detected"] = bool(detected)
    raised = False
    try:
        POOL.assert_no_secret_leaks(leaky_artifact, PLANTED_SECRETS, context="planted")
    except POOL.SecretLeakError:
        raised = True
    assert raised, "planted leak must fail the no-leak assertion"
    # The writer must refuse to emit an unredacted leak and must not create it.
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "leak.jsonl"
        refused = False
        try:
            POOL.write_redacted(str(target), leaky_artifact, PLANTED_SECRETS, "planted")
        except POOL.SecretLeakError:
            refused = True
        assert refused
        assert not target.exists(), "leaking artifact must not be written"


@check("deterministic_round_robin_rotation")
def test_round_robin():
    pool, _transport, _clock = _pool_with_handler(
        lambda *_: _response(_chat_payload("ok")))
    nvidia_period = pool.key_count(POOL.PROVIDER_NVIDIA)
    openrouter_period = pool.key_count(POOL.PROVIDER_OPENROUTER)
    assert nvidia_period >= 1 and openrouter_period >= 1
    messages = [{"role": "user", "content": "ping"}]
    nvidia_labels = []
    for _ in range(nvidia_period * 4):
        result = pool.chat("nvidia", "model-a", messages)
        nvidia_labels.append(result.key_label)
    assert nvidia_labels == ["nvidia[%d]" % ((i % nvidia_period) + 1)
                             for i in range(nvidia_period * 4)]
    openrouter_labels = []
    for _ in range(openrouter_period * 3):
        result = pool.chat("openrouter", "model-b", messages)
        openrouter_labels.append(result.key_label)
    assert openrouter_labels == ["openrouter[%d]" % ((i % openrouter_period) + 1)
                                 for i in range(openrouter_period * 3)]
    METRICS["rotation_steps"] = len(nvidia_labels) + len(openrouter_labels)
    METRICS["nvidia_rotation_period"] = nvidia_period
    METRICS["openrouter_rotation_period"] = openrouter_period


@check("deterministic_backoff_and_key_failover")
def test_backoff_and_failover():
    # Key 1 returns 429 once, key 2 succeeds; delay is exactly the base backoff.
    state = {"seen": 0}

    def handler(method, url, headers, body, timeout):
        state["seen"] += 1
        if state["seen"] == 1:
            return _response({"error": "rate limited"}, status=429)
        return _response(_chat_payload("recovered"))

    pool, _transport, clock = _pool_with_handler(handler, backoff_base_s=0.05,
                                                 backoff_max_s=0.8, max_attempts=3)
    result = pool.chat("nvidia", "model", [{"role": "user", "content": "x"}])
    assert result.key_label == "nvidia[2]"
    assert clock.delays == [0.05], clock.delays

    # Every key fails with 500: deterministic exponential backoff, then clean error.
    def fail_all(*_):
        return _response({"error": "server error"}, status=500)

    pool2, _t2, clock2 = _pool_with_handler(fail_all, backoff_base_s=0.05,
                                            backoff_max_s=0.8, max_attempts=3)
    raised = False
    try:
        pool2.chat("nvidia", "model", [{"role": "user", "content": "x"}])
    except POOL.PoolExhaustedError as exc:
        raised = True
        for secret in PLANTED_SECRETS:
            assert secret not in str(exc)
    assert raised
    assert clock2.delays == [0.05, 0.10, 0.20], clock2.delays
    METRICS["backoff_delays_s"] = clock2.delays

    # 401 on the first key rotates instead of aborting.
    seen = {"n": 0}

    def auth_fail_once(*_):
        seen["n"] += 1
        if seen["n"] == 1:
            return _response({"error": "unauthorized"}, status=401)
        return _response(_chat_payload("rotated"))

    pool3, _t3, _c3 = _pool_with_handler(auth_fail_once, max_attempts=3)
    res3 = pool3.chat("nvidia", "model", [{"role": "user", "content": "x"}])
    assert res3.key_label == "nvidia[2]"


@check("transport_error_is_redacted")
def test_transport_error_redacted():
    secret = _fake_nvapi(1)

    def boom(method, url, headers, body, timeout):
        raise RuntimeError("Authorization: Bearer " + secret + " rejected")

    pool, _transport, _clock = _pool_with_handler(boom, nvidia_count=1,
                                                  max_attempts=1)
    raised = False
    try:
        pool.chat("nvidia", "model", [{"role": "user", "content": "x"}])
    except POOL.PoolExhaustedError as exc:
        raised = True
        message = str(exc)
        assert secret not in message
        assert "[REDACTED]" in message
    assert raised


@check("rlhf_preference_pairs_offline")
def test_rlhf_workflow():
    counter = {"n": 0}

    def handler(method, url, headers, body, timeout):
        assert url.endswith("/chat/completions")
        payload = json.loads(body.decode("utf-8"))
        if (payload.get("response_format") or {}).get("type") == "json_object":
            return _response(_chat_payload(json.dumps({
                "scores": [1.0, 5.0],
                "critique": "second candidate is more precise",
            })))
        counter["n"] += 1
        return _response(_chat_payload("candidate answer %d" % counter["n"]))

    pool, _transport, _clock = _pool_with_handler(handler)
    items = [dict(item) for item in POOL.BUILTIN_RLHF_PROMPTS]
    teachers = POOL.parse_teacher_specs(POOL.DEFAULT_TEACHER_SPECS)
    judge = POOL.parse_teacher_spec(POOL.DEFAULT_JUDGE_SPEC)
    pairs = POOL.generate_preference_pairs(
        pool, items, teachers, judge, candidates_per_prompt=2,
        temperature=0.0, max_tokens=64)
    assert len(pairs) == len(items) >= 4
    domains = {pair["domain"] for pair in pairs}
    assert {"D10", "D11", "D12"}.issubset(domains)
    assert "tool_use" in domains
    for pair in pairs:
        assert pair["schema"] == POOL.SCHEMA_PREFERENCE
        assert pair["chosen"] != pair["rejected"]
        assert pair["critique"]
        assert len(pair["scores"]) == 2
        assert len(pair["grpo_advantages"]) == 2
        assert len(pair["candidates"]) == 2
        serialized = json.dumps(pair)
        _assert_no_known_leak(serialized, "preference pair")
    # The pair must not be based on a key value.
    assert "nvidia[" in pairs[0]["candidates"][0]["key"] or \
        "openrouter[" in pairs[0]["candidates"][0]["key"]
    METRICS["preference_pairs"] = len(pairs)


@check("embedding_poincare_projection_offline")
def test_embedding_workflow():
    def handler(method, url, headers, body, timeout):
        assert url.endswith("/embeddings")
        payload = json.loads(body.decode("utf-8"))
        vectors = []
        for idx, _text in enumerate(payload["input"]):
            vectors.append([3.0 + idx, -4.0, 0.5 * (idx + 1), 2.0])
        return _response(_embedding_payload(vectors))

    pool, _transport, _clock = _pool_with_handler(handler)
    items = [dict(item) for item in POOL.BUILTIN_EMBED_TEXTS]
    records, max_bn2 = POOL.run_embedding_workflow(
        pool, items, model="embed-model", curvature=1.0,
        max_norm_ratio=0.9, eps=1e-12, bn2_max=0.85, batch_size=2)
    assert len(records) == len(items)
    assert max_bn2 < 0.85
    for record in records:
        assert record["schema"] == POOL.SCHEMA_BALL
        assert record["dim"] == 4
        assert record["bn2"] == POOL.poincare_bn2(record["ball"], 1.0)
        assert record["bn2"] < 0.85
        assert math.isclose(record["bn2"], 0.81, rel_tol=1e-9, abs_tol=1e-9)
        _assert_no_known_leak(json.dumps(record), "ball embedding")

    # Unclamped exact exp_0: c*||x||^2 == tanh(sqrt(c)||v||)^2.
    tangent = [0.01, -0.02, 0.03]
    point = POOL.poincare_exp0(tangent, 1.0, 0.9, 1e-12)
    norm = math.sqrt(sum(v * v for v in tangent))
    expected = math.tanh(math.sqrt(1.0) * norm) ** 2
    assert abs(POOL.poincare_bn2(point, 1.0) - expected) < 1e-12

    # Clamp path: huge tangent saturates at max_norm_ratio^2.
    huge = POOL.poincare_exp0([1e6, -1e6], 1.0, 0.9, 1e-12)
    assert abs(POOL.poincare_bn2(huge, 1.0) - 0.81) < 1e-9

    # Boundary verification fails closed when the interior bound is too tight.
    failed = False
    try:
        POOL.project_to_ball([[3.0, -4.0]], curvature=1.0,
                             max_norm_ratio=0.9, eps=1e-12, bn2_max=0.80)
    except ValueError:
        failed = True
    assert failed
    METRICS["max_bn2"] = round(max_bn2, 9)


@check("ecosystem_corpus_and_contract_bridge_offline")
def test_ecosystem_workflow():
    tasks = POOL.build_ecosystem_tasks()
    contracts = POOL.build_contract_bridge()
    required_repos = {
        "waefrebeorn/WuBuOS",
        "waefrebeorn/slermes",
        "waefrebeorn/wubuwizard",
        "waefrebeorn/WuBuOffice",
        "waefrebeorn/WuBuPad",
        "waefrebeorn/wubufw-tools",
    }
    assert required_repos == {repo["repo"] for repo in contracts["repos"]}
    contract_text = json.dumps(contracts)
    for needle in (".wubu", "VSL", "HolyC", "C11 agent protocol", "20_PILLARS",
                   "OOXML", "piece-table", "FAT32", "PE32+"):
        assert needle in contract_text, needle
    assert contracts["schema"] == POOL.SCHEMA_CONTRACT
    assert "TOOL_EXEC" in contracts["wubuos_syscalls"]
    assert len(tasks) >= 12
    seen_ids = set()
    for task in tasks:
        assert task["schema"] == POOL.SCHEMA_TASK
        assert task["language"] == "C11"
        assert task["repo"] in required_repos
        assert task["id"] not in seen_ids
        seen_ids.add(task["id"])
        tool = task["wubuos_tool"]
        assert tool["syscall"] == "TOOL_EXEC"
        evaluated = eval(tool["expr"], {"__builtins__": {}}, {})  # noqa: S307
        assert evaluated == tool["expected"], (tool["expr"], tool["expected"])
        _assert_no_known_leak(json.dumps(task), "ecosystem task")
    text = POOL.render_ecosystem_train_text(tasks)
    assert "[TASK " in text and "WUBUOS_TOOL:" in text
    _assert_no_known_leak(text, "ecosystem train text")
    METRICS["ecosystem_tasks"] = len(tasks)
    METRICS["ecosystem_repos"] = len(contracts["repos"])


@check("cli_ecosystem_status_doctor_zero_leak")
def test_cli_offline():
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        secrets = _write_secrets_file(tmpdir)
        env = _clean_env()
        tasks = tmpdir / "tasks.jsonl"
        contracts = tmpdir / "contracts.json"
        train = tmpdir / "train.txt"
        status_json = tmpdir / "status.json"
        doctor_json = tmpdir / "doctor.json"
        proc = subprocess.run(
            [sys.executable, str(POOL_SCRIPT), "ecosystem",
             "--secrets-file", str(secrets),
             "--tasks-out", str(tasks),
             "--contracts-out", str(contracts),
             "--train-text", str(train)],
            capture_output=True, text=True, env=env)
        assert proc.returncode == 0, proc.stderr
        _assert_no_known_leak(proc.stdout + proc.stderr, "cli ecosystem output")
        for artifact in (tasks, contracts, train):
            content = artifact.read_text(encoding="utf-8")
            assert content.strip()
            _assert_no_known_leak(content, "cli ecosystem artifact")

        proc = subprocess.run(
            [sys.executable, str(POOL_SCRIPT), "status",
             "--secrets-file", str(secrets), "--json-out", str(status_json)],
            capture_output=True, text=True, env=env)
        assert proc.returncode == 0, proc.stderr
        _assert_no_known_leak(proc.stdout + proc.stderr, "cli status output")
        doc = json.loads(status_json.read_text(encoding="utf-8"))
        assert doc["pool"]["nvidia"]["configured"] == 3
        assert doc["pool"]["openrouter"]["configured"] == 6
        _assert_no_known_leak(status_json.read_text(encoding="utf-8"), "status artifact")

        proc = subprocess.run(
            [sys.executable, str(POOL_SCRIPT), "doctor",
             "--secrets-file", str(secrets), "--json-out", str(doctor_json)],
            capture_output=True, text=True, env=env)
        assert proc.returncode == 0, proc.stderr
        _assert_no_known_leak(proc.stdout + proc.stderr, "cli doctor output")
        doctor = json.loads(doctor_json.read_text(encoding="utf-8"))
        assert doctor["mode"] == "status"
        assert doctor["probes"] == []
        _assert_no_known_leak(doctor_json.read_text(encoding="utf-8"), "doctor artifact")


@check("optional_live_pool_reachability")
def test_live_optional(live: bool):
    if not live:
        return
    secrets = POOL.load_secret_sources(
        os.environ.get(POOL.SECRETS_ENV_VAR, POOL.DEFAULT_SECRETS_PATH))
    nvidia = POOL.build_key_entries(secrets, POOL.PROVIDER_NVIDIA,
                                    POOL.DEFAULT_NVIDIA_KEY_COUNT)
    openrouter = POOL.build_key_entries(secrets, POOL.PROVIDER_OPENROUTER,
                                        POOL.DEFAULT_OPENROUTER_KEY_COUNT)
    if not nvidia and not openrouter:
        print("live check skipped: no provider keys configured")
        return
    secret_values = POOL.collect_secret_values(nvidia + openrouter, secrets)
    pool = POOL.TeacherPool(
        nvidia, openrouter, POOL.UrllibTransport(),
        backoff_base_s=0.25, backoff_max_s=4.0, max_attempts=2,
        timeout_s=15.0, secret_values=secret_values)
    probes = POOL.live_check(pool)
    for probe in probes:
        rendered = json.dumps(probe)
        _assert_no_known_leak(rendered, "live probe")
        for value in secret_values:
            assert value not in rendered
    print("live probes: " + ", ".join(
        "%s=%s" % (p["provider"], p.get("status")) for p in probes))
    assert any(p.get("ok") for p in probes), "no provider key was reachable"


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="WuBu teacher pool offline tests")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--bn2-max", type=float, default=0.85)
    ap.add_argument("--min-tasks", type=int, default=12)
    ap.add_argument("--min-pairs", type=int, default=4)
    ap.add_argument("--min-rotation-steps", type=int, default=12)
    ap.add_argument("--backoff-base-ms", type=int, default=50)
    ap.add_argument("--backoff-max-ms", type=int, default=800)
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--live", action="store_true")
    args = ap.parse_args(argv)

    failures = []
    passed = 0
    for name, fn in CHECKS:
        try:
            if fn is test_live_optional:
                fn(args.live)
            else:
                fn()
            passed += 1
            print("PASS %s" % name)
        except Exception as exc:  # noqa: BLE001 - reported as structured failure
            message = POOL.redact_text("%s: %s" % (type(exc).__name__, exc),
                                       PLANTED_SECRETS)
            failures.append({"name": name, "error": message})
            print("FAIL %s: %s" % (name, message), file=sys.stderr)

    metrics = dict(METRICS)
    threshold_failures = []
    if float(metrics.get("max_bn2", 1.0)) >= args.bn2_max:
        threshold_failures.append("max_bn2 %.6f >= %.6f"
                                  % (float(metrics.get("max_bn2", 1.0)), args.bn2_max))
    if int(metrics.get("ecosystem_tasks", 0)) < args.min_tasks:
        threshold_failures.append("ecosystem_tasks %d < %d"
                                  % (int(metrics.get("ecosystem_tasks", 0)), args.min_tasks))
    if int(metrics.get("preference_pairs", 0)) < args.min_pairs:
        threshold_failures.append("preference_pairs %d < %d"
                                  % (int(metrics.get("preference_pairs", 0)), args.min_pairs))
    if int(metrics.get("rotation_steps", 0)) < args.min_rotation_steps:
        threshold_failures.append("rotation_steps %d < %d"
                                  % (int(metrics.get("rotation_steps", 0)),
                                     args.min_rotation_steps))
    for message in threshold_failures:
        failures.append({"name": "thresholds", "error": message})
        print("FAIL thresholds: %s" % message, file=sys.stderr)

    document = {
        "schema": SCHEMA_TEST,
        "passed": not failures,
        "checks": {"total": len(CHECKS), "passed": passed,
                   "failed": len(CHECKS) - passed},
        "failures": failures,
        "metrics": {
            "rotation_steps": int(metrics.get("rotation_steps", 0)),
            "rotation_period": {
                "nvidia": int(metrics.get("nvidia_rotation_period", 0)),
                "openrouter": int(metrics.get("openrouter_rotation_period", 0)),
            },
            "backoff_delays_s": metrics.get("backoff_delays_s", []),
            "max_bn2": float(metrics.get("max_bn2", 0.0)),
            "ecosystem_tasks": int(metrics.get("ecosystem_tasks", 0)),
            "ecosystem_repos": int(metrics.get("ecosystem_repos", 0)),
            "preference_pairs": int(metrics.get("preference_pairs", 0)),
        },
        "config": {
            "bn2_max": args.bn2_max,
            "min_tasks": args.min_tasks,
            "min_pairs": args.min_pairs,
            "min_rotation_steps": args.min_rotation_steps,
            "backoff_base_ms": args.backoff_base_ms,
            "backoff_max_ms": args.backoff_max_ms,
            "max_attempts": args.max_attempts,
            "live": args.live,
        },
    }
    text = POOL.redact_text(json.dumps(document, indent=2, sort_keys=True),
                            PLANTED_SECRETS) + "\n"
    try:
        POOL.assert_no_secret_leaks(text, PLANTED_SECRETS, context="test result")
    except POOL.SecretLeakError as exc:
        print("FAIL %s" % exc, file=sys.stderr)
        return 1
    # Measure the final artifact scan instead of assuming zero leaks.
    final_leaks = POOL.scan_secret_leaks(text, PLANTED_SECRETS)
    if final_leaks:
        print("FAIL test result contains %d leak(s)" % len(final_leaks),
              file=sys.stderr)
        return 1
    document["metrics"]["secret_leaks"] = len(final_leaks)
    document["metrics"]["leak_fixture_detected"] = bool(
        METRICS.get("leak_fixture_detected", False))
    text = POOL.redact_text(json.dumps(document, indent=2, sort_keys=True),
                            PLANTED_SECRETS) + "\n"
    if args.json_out:
        Path(args.json_out).write_text(text, encoding="utf-8")
    print("teacher_pool tests: %d/%d checks passed, thresholds=%s"
          % (passed, len(CHECKS), "ok" if not threshold_failures else "fail"))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
