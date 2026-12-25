"""Operator CLI for coding jobs (production-wired, v1.3 F-B2/B5/B6).

Every executing command builds the loop through
:mod:`nova.coding.worker`: adaptive router (shadow by default) over a
persistent ledger, per-job challenge reviewer, developer memory
(lesson retrieval + postmortem on failure), and the shared core/stop
DB -- so a dashboard emergency stop halts CLI jobs and an unreadable
stop DB fails closed.  ``run`` claims the job under a lease before
executing (concurrent runners: exactly one executes); ``run-next`` /
``worker`` are the claiming worker that executes dashboard-queued
jobs.  Examples::

    python -m nova.coding.job_cli --state-dir data/coding-jobs submit \
        --workspace /path/to/repo --project myproj "Fix subtract_numbers"
    python -m nova.coding.job_cli list
    python -m nova.coding.job_cli status <job_id>
    python -m nova.coding.job_cli cancel <job_id>
    python -m nova.coding.job_cli run <job_id> --scripted replies.json
    python -m nova.coding.job_cli run-next --scripted replies.json
    python -m nova.coding.job_cli worker --max-jobs 5
    python -m nova.coding.job_cli approve <job_id> --scripted replies.json

``--state-dir`` is ``<data>/coding-jobs``; its parent is the data dir
shared with the dashboard (jobs queue, ``dev_memory.db``,
``routing_ledger.db``, core/stop DB ``nova.db``; override the stop DB
with ``--core-db``).  ``run``/``approve``/``run-next``/``worker`` need
a model: ``--scripted`` supplies offline scripted replies (JSON list
of strings -- plan/debug replies *and* the challenge reviewer's
``{"tests": [...]}`` reply, in call order); without it the configured
ModelManager backend is used (requires the operator's configured API
key -- never pass keys on the command line).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Optional

from nova.coding.jobs import JobStore
from nova.coding.worker import (
    ProductionLoop, build_production_loop, fresh_client,
    paths_for_state_dir, real_router, scripted_router)


def _router(state_dir: Path, core_db: Path, scripted: Optional[str]):
    """(router, closables) for scripted or real model execution."""
    if scripted:
        replies = json.loads(Path(scripted).read_text(encoding="utf-8"))
        if not isinstance(replies, list):
            raise SystemExit("--scripted file must contain a JSON list")
        return scripted_router(replies), []
    from nova.config import AgentConfig
    from nova.credentials import SecretStore
    from nova.core.model_manager import ModelManager
    from nova.db import Database
    app_config = Path("config") / "app.json"
    config = (AgentConfig.from_file(app_config) if app_config.is_file()
              else AgentConfig())
    # ModelManager shares the core DB (model ledger + emergency stop
    # in one place, exactly as the dashboard core does).
    db = Database(str(core_db))
    secrets_path = Path("config") / "secrets.json"
    if not secrets_path.is_file():
        secrets_path = state_dir / "secrets.json"
    manager = ModelManager(config, db, SecretStore(str(secrets_path)))
    return real_router(manager, config), [db]


def _production(state_dir: Path, core_db: Optional[str],
                config_dir: Optional[str], router,
                scripted: bool) -> ProductionLoop:
    paths = paths_for_state_dir(state_dir, core_db=core_db)
    return build_production_loop(
        paths, fresh_client(router), scripted=scripted,
        config_dir=config_dir)


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(prog="nova-coding-jobs")
    parser.add_argument("--state-dir", default="data/coding-jobs")
    parser.add_argument("--core-db", default=None,
                        help="shared core/emergency-stop DB "
                             "(default: <data>/nova.db)")
    parser.add_argument("--config-dir", default=None,
                        help="operator config dir (model-routing.json, "
                             "coding-loop.json); default ./config")
    sub = parser.add_subparsers(dest="command", required=True)
    p_submit = sub.add_parser("submit")
    p_submit.add_argument("--workspace", required=True)
    p_submit.add_argument("--project", default=None)
    p_submit.add_argument("task")
    sub.add_parser("list")
    for name in ("status", "cancel", "run", "approve", "rollback"):
        p = sub.add_parser(name)
        p.add_argument("job_id")
        if name in ("run", "approve"):
            p.add_argument("--scripted", default=None)
    p_next = sub.add_parser("run-next")
    p_next.add_argument("--scripted", default=None)
    p_worker = sub.add_parser("worker")
    p_worker.add_argument("--scripted", default=None)
    p_worker.add_argument("--max-jobs", type=int, default=1)
    args = parser.parse_args(argv)
    state_dir = Path(args.state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    paths = paths_for_state_dir(state_dir, core_db=args.core_db)

    if args.command in ("run", "approve", "run-next", "worker"):
        if args.command == "worker" and args.max_jobs < 1:
            parser.error("--max-jobs must be >= 1")
        router, closables = _router(state_dir, paths.core_db,
                                     args.scripted)
        try:
            if args.command in ("run", "approve"):
                with _production(state_dir, args.core_db,
                                 args.config_dir, router,
                                 bool(args.scripted)) as prod:
                    job = asyncio.run(
                        prod.run(args.job_id)
                        if args.command == "run"
                        else prod.approve(args.job_id))
                print(json.dumps(job.to_dict(), indent=2, default=str))
                return 0 if job.state in ("done", "awaiting_approval") else 1
            # Claiming worker: fresh loop/client (fresh budget) per
            # job over the shared router/backend; each job is claimed
            # atomically under a lease before it executes.
            limit = 1 if args.command == "run-next" else args.max_jobs
            results = []
            for _ in range(limit):
                with _production(state_dir, args.core_db,
                                 args.config_dir, router,
                                 bool(args.scripted)) as prod:
                    job = asyncio.run(prod.run_next())
                if job is None:
                    break
                results.append(job.to_dict())
            if args.command == "run-next":
                print(json.dumps(
                    results[0] if results else {"job": None},
                    indent=2, default=str))
            else:
                print(json.dumps(results, indent=2, default=str))
            return 0 if all(
                r["state"] in ("done", "awaiting_approval")
                for r in results) else 1
        finally:
            for item in closables:
                item.close()

    if args.command in ("submit", "rollback"):
        # No model spend, but the same production wiring (policy
        # allowlist, shared stop DB, stores) as executing commands.
        with _production(state_dir, args.core_db, args.config_dir,
                         scripted_router([]), scripted=True) as prod:
            if args.command == "submit":
                job = prod.loop.submit(args.task, args.workspace,
                                       project_id=args.project)
                print(json.dumps(job.to_dict(), indent=2, default=str))
            else:
                print(json.dumps(
                    asyncio.run(prod.loop.rollback(args.job_id)),
                    indent=2, default=str))
        return 0

    store = JobStore(paths.jobs_db)
    try:
        if args.command == "list":
            print(json.dumps([j.to_dict() for j in store.list_jobs()],
                             indent=2, default=str))
        elif args.command == "status":
            job = store.get(args.job_id)
            print(json.dumps(
                {"job": job.to_dict(), "events": store.events(args.job_id)},
                indent=2, default=str))
        elif args.command == "cancel":
            print(json.dumps(store.request_cancel(args.job_id).to_dict(),
                             indent=2, default=str))
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
