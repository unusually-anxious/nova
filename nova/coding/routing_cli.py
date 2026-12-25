"""Model-routing operator CLI (v1.2 Phase 6).

stats / decide / explain / calibration / verify-chain over the
performance ledger.  Read-mostly: ``decide`` records a decision
(shadow by default); nothing here spends money or calls a model.
"""
from __future__ import annotations

import argparse
import json
import sys

from nova.coding.routing import (
    AdaptiveRouter, PerformanceLedger, RoutingConfig, RoutingError,
    calibration, default_candidates)


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, sort_keys=True, default=str))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="nova-routing")
    parser.add_argument("--db", default="routing_ledger.db",
                        help="path to routing ledger SQLite file")
    parser.add_argument("--config", default=None,
                        help="routing config JSON (default: shadow mode)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("stats")
    sub.add_parser("calibration")
    sub.add_parser("verify-chain")
    p_decide = sub.add_parser("decide")
    p_decide.add_argument("task", nargs="?", default="")
    p_decide.add_argument("--task-type", default=None)
    p_decide.add_argument("--risk", default="normal")
    p_decide.add_argument("--privacy", default="standard")
    p_decide.add_argument("--structured", action="store_true")
    p_decide.add_argument("--pin", default=None)
    p_explain = sub.add_parser("explain")
    p_explain.add_argument("decision_id")
    args = parser.parse_args(argv)

    config = RoutingConfig()
    if args.config:
        with open(args.config, encoding="utf-8") as fh:
            config = RoutingConfig.from_dict(json.load(fh))
    ledger = PerformanceLedger(args.db)
    router = AdaptiveRouter(ledger, default_candidates(), config)
    try:
        if args.command == "stats":
            _print(router.stats_report())
        elif args.command == "calibration":
            _print(calibration(ledger))
        elif args.command == "verify-chain":
            _print(ledger.verify_chain())
        elif args.command == "decide":
            decision = router.decide(
                task_type=args.task_type, task_text=args.task,
                risk=args.risk, privacy_class=args.privacy,
                require_structured=args.structured, pin=args.pin)
            print(decision.explain())
        elif args.command == "explain":
            print(router.explain(args.decision_id))
    except RoutingError as exc:
        print(f"routing refused: {exc}", file=sys.stderr)
        return 2
    finally:
        ledger.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
