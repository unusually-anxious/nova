"""Operator CLI for Phase 3 coding jobs.

Core API + CLI is the Phase 3 surface (dashboard job views are a later
phase).  Examples::

    python -m nova.coding.job_cli --state-dir data/coding-jobs submit \
        --workspace /path/to/repo --project myproj "Fix subtract_numbers"
    python -m nova.coding.job_cli list
    python -m nova.coding.job_cli status <job_id>
    python -m nova.coding.job_cli cancel <job_id>
    python -m nova.coding.job_cli run <job_id> --scripted replies.json
    python -m nova.coding.job_cli approve <job_id> --scripted replies.json

``run``/``approve`` need a model: ``--scripted`` supplies offline
scripted replies (JSON list of strings); without it the configured
ModelManager backend is used (requires NOVA_API_KEY in the operator's
environment -- never pass keys on the command line).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Optional

from nova.coding.jobs import JobStore
from nova.coding.loop import CodingLoop
from nova.coding.model_client import JobBudget, StructuredModelClient
from nova.coding.policy import ApprovalPolicy
from nova.core.inference_backend import (
    FakeInferenceBackend, InferenceRouter, ModelAssignment,
    ModelManagerBackend)


def _loop(state_dir: Path, scripted: Optional[str]) -> CodingLoop:
    store = JobStore(state_dir / "jobs.db")
    if scripted:
        replies = json.loads(Path(scripted).read_text(encoding="utf-8"))
        if not isinstance(replies, list):
            raise SystemExit("--scripted file must contain a JSON list")
        backend = FakeInferenceBackend(replies=[str(r) for r in replies],
                                       default_reply=None)
        router = InferenceRouter()
        router.add_backend(backend)
        for role in ("planning", "coding", "debugging", "review",
                     "structured", "generation", "reasoning"):
            router.assign(ModelAssignment(role=role, provider="fake",
                                          model="fake-model"))
        client = StructuredModelClient(router, budget=JobBudget())
    else:
        from nova.config import AgentConfig
        from nova.credentials import SecretStore
        from nova.core.model_manager import ModelManager
        from nova.db import Database
        config = AgentConfig()
        manager = ModelManager(
            config, Database(str(state_dir / "model.db")),
            SecretStore(str(state_dir / "secrets.json")))
        router = InferenceRouter()
        router.add_backend(ModelManagerBackend(manager))
        for role, model in (("planning", config.fallback_model),
                            ("coding", config.fallback_model),
                            ("debugging", config.fallback_model),
                            ("review", config.fallback_model),
                            ("structured", config.fallback_model),
                            ("generation", config.fallback_model),
                            ("reasoning", config.primary_model)):
            router.assign(ModelAssignment(role=role,
                                          provider="model-manager",
                                          model=model))
        client = StructuredModelClient(router, budget=JobBudget())
    return CodingLoop(store, client, policy=ApprovalPolicy(),
                      state_root=state_dir / "jobs")


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(prog="nova-coding-jobs")
    parser.add_argument("--state-dir", default="data/coding-jobs")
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
    args = parser.parse_args(argv)
    state_dir = Path(args.state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)

    if args.command in ("run", "approve"):
        loop = _loop(state_dir, args.scripted)
        if args.command == "run":
            job = asyncio.run(loop.run(args.job_id))
        else:
            job = asyncio.run(loop.approve(args.job_id))
        print(json.dumps(job.to_dict(), indent=2, default=str))
        return 0 if job.state in ("done", "awaiting_approval") else 1

    store = JobStore(state_dir / "jobs.db")
    try:
        if args.command == "submit":
            loop = CodingLoop(
                store,
                StructuredModelClient(
                    FakeInferenceBackend(default_reply=None)),
                policy=ApprovalPolicy(), state_root=state_dir / "jobs")
            job = loop.submit(args.task, args.workspace,
                              project_id=args.project)
            print(json.dumps(job.to_dict(), indent=2, default=str))
        elif args.command == "list":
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
        elif args.command == "rollback":
            loop = CodingLoop(
                store,
                StructuredModelClient(
                    FakeInferenceBackend(default_reply=None)),
                policy=ApprovalPolicy(), state_root=state_dir / "jobs")
            print(json.dumps(asyncio.run(loop.rollback(args.job_id)),
                             indent=2, default=str))
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
