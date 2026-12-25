"""Developer-memory curation CLI (v1.2 Phase 5).

Operator surface until dashboard views land (documented deferral):
list / queue / show / approve / reject / delete / disable / pin /
search / inventory / export / import / migrate / prune.  Curation
commands act as actor='user' -- running this CLI is the operator
step-up; the store enforces it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from nova.coding.dev_memory import DeveloperMemoryStore


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, sort_keys=True, default=str))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="nova-devmem")
    parser.add_argument("--db", default="dev_memory.db",
                        help="path to dev_memory.db")
    parser.add_argument("--project", default="default")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("inventory")
    sub.add_parser("queue")
    p_list = sub.add_parser("list")
    p_list.add_argument("--state", default=None)
    p_list.add_argument("--category", default=None)
    p_show = sub.add_parser("show")
    p_show.add_argument("entry_id")
    for name in ("approve", "reject", "delete", "disable", "enable",
                 "pin", "unpin"):
        p = sub.add_parser(name)
        p.add_argument("entry_id")
    p_search = sub.add_parser("search")
    p_search.add_argument("task")
    p_search.add_argument("--error", default="")
    sub.add_parser("export")
    p_import = sub.add_parser("import")
    p_import.add_argument("path")
    p_migrate = sub.add_parser("migrate")
    p_migrate.add_argument("failures_jsonl")
    p_prune = sub.add_parser("prune")
    p_prune.add_argument("--older-than-days", type=float, required=True)
    p_prune.add_argument("--apply", action="store_true",
                         help="actually delete (default: dry-run)")
    args = parser.parse_args(argv)

    store = DeveloperMemoryStore(args.db)
    try:
        if args.command == "inventory":
            _print(store.inventory(args.project))
        elif args.command == "queue":
            _print([{"id": e.id, "category": e.category,
                     "title": e.title, "flagged": e.flagged,
                     "verification_state": e.verification_state}
                    for e in store.review_queue(args.project)])
        elif args.command == "list":
            _print([{"id": e.id, "category": e.category,
                     "state": e.state, "title": e.title}
                    for e in store.list_entries(
                        args.project, state=args.state,
                        category=args.category)])
        elif args.command == "show":
            entry = store.get(args.entry_id)
            if entry is None:
                print("no such entry", file=sys.stderr)
                return 1
            _print(entry.to_dict())
        elif args.command == "approve":
            _print({"id": store.approve(args.entry_id).id,
                    "state": "active"})
        elif args.command == "reject":
            _print({"id": store.reject(args.entry_id).id,
                    "state": "deleted"})
        elif args.command == "delete":
            _print({"id": store.delete(args.entry_id).id,
                    "state": "deleted"})
        elif args.command == "disable":
            _print({"id": store.set_disabled(args.entry_id, True).id,
                    "disabled": True})
        elif args.command == "enable":
            _print({"id": store.set_disabled(args.entry_id, False).id,
                    "disabled": False})
        elif args.command == "pin":
            _print({"id": store.set_pinned(args.entry_id, True).id,
                    "pinned": True})
        elif args.command == "unpin":
            _print({"id": store.set_pinned(args.entry_id, False).id,
                    "pinned": False})
        elif args.command == "search":
            results = store.retrieve(args.project, task=args.task,
                                     error_text=args.error)
            _print([{"citation": r["citation"], "score": r["score"],
                     "title": r["entry"].title, "reasons": r["reasons"]}
                    for r in results])
        elif args.command == "export":
            print(store.export_json(args.project))
        elif args.command == "import":
            _print(store.import_json(
                Path(args.path).read_text(encoding="utf-8")))
        elif args.command == "migrate":
            _print(store.migrate_failure_records(
                args.failures_jsonl, project_id=args.project))
        elif args.command == "prune":
            _print(store.prune(older_than_days=args.older_than_days,
                               dry_run=not args.apply))
        return 0
    except Exception as exc:  # noqa: BLE001 -- CLI surface
        print("error: %s" % exc, file=sys.stderr)
        return 1
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
