#!/usr/bin/env python3
"""NOVA Testing Launch smoke test (Milestone A).

Verifies the 7 launch requirements in an isolated temp dir:
 1 startup/health  2 dashboard auth  3 model responds (--live only,
    otherwise SKIP labelled; mock job covers agent path)
 4 agent job submit->result on fixture workspace (scripted model)
 5 approved tool executes + dangerous op blocked
 6 logging recorded  7 safety gates (auth/step-up/classifier/policy)

Usage:  python scripts/smoke_test.py [--live]
--live requires NOVA_API_KEY in env and makes ONE small chat call.
Exit code 0 = all non-skipped checks pass. No destructive ops.
"""
from __future__ import annotations

import argparse
from http import cookiejar
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RESULTS: list[tuple[str, str, str]] = []


def record(name: str, status: str, detail: str = "") -> None:
    RESULTS.append((name, status, detail))
    print(f"[{status:4}] {name}" + (f" — {detail}" if detail else ""))


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http(opener, method, url, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url, data=data, method=method,
        headers={"Content-Type": "application/json",
                 "Origin": url.rsplit("/api", 1)[0]})
    try:
        with opener.open(req, timeout=30) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


PLAN = json.dumps({"plan": {
    "summary": "fix subtract", "test_target": "test_calc.py",
    "steps": [{"id": "s1", "description": "fix return",
               "tool": "coding_replace_block",
               "args": {"path": "calc.py",
                        "old_text": "def subtract_numbers(a, b):\n"
                                    "    return a + b  # BUG: should subtract",
                        "new_text": "def subtract_numbers(a, b):\n"
                                    "    return a - b"}}]}})
CHALLENGE = json.dumps({"tests": []})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true",
                    help="make one real model chat call (needs NOVA_API_KEY)")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="nova-smoke-"))
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO)
    env["PYTHONUNBUFFERED"] = "1"
    # Smoke verifies the token-login path; localhost auto-session
    # would (by design) make unauthenticated settings return 200.
    env["NOVA_REQUIRE_LOGIN"] = "1"
    if not args.live:
        env.pop("NOVA_API_KEY", None)
    proc = None
    try:
        # Isolated config/data in temp dir; repo tree untouched.
        (tmp / "config").mkdir()
        cfg = json.loads((REPO / "config/app.json").read_text())
        cfg["dashboard_port"] = port
        cfg["autonomy_level"] = 2
        (tmp / "config/app.json").write_text(json.dumps(cfg, indent=2))
        shutil.copy(REPO / "config/identity.json", tmp / "config/")
        log_path = tmp / "server.log"
        log = open(log_path, "w", encoding="utf-8")
        proc = subprocess.Popen(
            [sys.executable, "-m", "nova.dashboard"], cwd=tmp, env=env,
            stdout=log, stderr=subprocess.STDOUT)
        jar = cookiejar.CookieJar()
        opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(jar))

        # 1 startup/health
        health = None
        for _ in range(60):
            try:
                health = http(opener, "GET", base + "/api/health")
                if health[0] == 200:
                    break
            except Exception:
                pass
            time.sleep(0.5)
        record("1 startup/health", "PASS" if health and health[0] == 200
               else "FAIL", f"GET /api/health -> {health and health[0]}")

        # 2 dashboard auth
        # Core (and first-boot token print) initializes lazily on the
        # first state-dependent request.
        http(opener, "POST", base + "/api/login", {"token": "warmup"})
        m = None
        for _ in range(40):
            m = re.search(r"dashboard token \(save it now\): (\S+)",
                          log_path.read_text(errors="replace"))
            if m:
                break
            time.sleep(0.25)
        unauth = http(opener, "GET", base + "/api/settings")
        ok = bool(m) and unauth[0] in (401, 403)
        detail = f"unauth settings -> {unauth[0]}"
        if m:
            login = http(opener, "POST", base + "/api/login",
                         {"token": m.group(1)})
            authed = http(opener, "GET", base + "/api/settings")
            ok = ok and login[0] == 200 and authed[0] == 200
            detail += f", login -> {login[0]}, authed -> {authed[0]}"
        record("2 dashboard auth", "PASS" if ok else "FAIL", detail)

        # 3 model responds
        if args.live:
            if not os.environ.get("NOVA_API_KEY"):
                record("3 model responds (live)", "FAIL",
                       "NOVA_API_KEY not set")
            else:
                st, body = http(opener, "POST", base + "/api/chat",
                                {"message": "Reply with exactly: NOVA-OK"})
                record("3 model responds (live)",
                       "PASS" if st == 200 and "NOVA-OK" in body else "FAIL",
                       f"chat -> {st}")
        else:
            record("3 model responds", "SKIP",
                   "mock mode; rerun with --live + NOVA_API_KEY")

        # 4+5 agent job on fixture (scripted model = mock, labelled)
        ws = tmp / "demo-workspace"
        shutil.copytree(REPO / "examples/testing-launch/demo-workspace", ws)
        replies = tmp / "replies.json"
        replies.write_text(json.dumps([PLAN, CHALLENGE]))
        (tmp / "config/coding-loop.json").write_text(json.dumps(
            {"approval_policy": {"trusted_projects": ["smoke"]}}))
        state = tmp / "data/coding-jobs"
        def cli(*a):
            return subprocess.run(
                [sys.executable, "-m", "nova.coding.job_cli",
                 "--state-dir", str(state),
                 "--config-dir", str(tmp / "config"), *a],
                cwd=tmp, env=env, capture_output=True, text=True,
                timeout=300)
        sub = cli("submit", "--workspace", str(ws),
                  "--project", "smoke", "Fix the failing test")
        job_id = None
        try:
            job_id = json.loads(sub.stdout)["id"]
        except Exception:
            pass
        run = cli("worker", "--scripted", str(replies), "--max-jobs", "1") \
            if job_id else None
        fixed = "return a - b" in (ws / "calc.py").read_text()
        done = bool(run and run.returncode == 0 and '"done"' in run.stdout)
        record("4 agent job submit->result (scripted model)",
               "PASS" if done and fixed else "FAIL",
               f"job={job_id} worker_rc={run and run.returncode} fixed={fixed}")

        # 5 dangerous op blocked + approved tool executed (job edit above)
        sys.path.insert(0, str(REPO))
        from nova.command_classifier import declared_command_violation
        blocked = all(declared_command_violation(c) for c in (
            ["python3", "-c", "import os"], ["python3", "-m", "pip",
            "install", "x"], ["git", "-c", "core.hooksPath=/tmp", "status"]))
        record("5 approved tool executes + dangerous blocked",
               "PASS" if fixed and blocked else "FAIL",
               f"edit_applied={fixed} classifier_blocks={blocked}")

        # 6 logging recorded
        jobs_db = state / "jobs.db"
        logged = jobs_db.exists() and log_path.stat().st_size > 0
        record("6 logging recorded", "PASS" if logged else "FAIL",
               f"jobs_db={jobs_db.exists()} server_log_bytes="
               f"{log_path.stat().st_size}")

        # 7 safety gates: step-up endpoint rejects bad token; policy defaults
        st, _ = http(opener, "POST", base + "/api/security/stepup",
                     {"token": "wrong-token", "method": "POST",
                      "resource": "security/emergency-stop", "params": {}})
        from nova.coding.policy import ApprovalPolicy
        pol = ApprovalPolicy()
        record("7 safety gates",
               "PASS" if st in (401, 403) else "FAIL",
               f"bad step-up -> {st}; policy={pol}")
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        shutil.rmtree(tmp, ignore_errors=True)

    failed = [r for r in RESULTS if r[1] == "FAIL"]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks ok "
          f"(skips labelled); failures={len(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
