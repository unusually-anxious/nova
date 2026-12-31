#!/usr/bin/env python3
"""Run NOVA live evals.

  python3 scripts/live_evals.py --mock          # scripted, no spend
  python3 scripts/live_evals.py --live          # real model, Kai's key

Live mode uses the configured endpoint/models and the API key from
$NOVA_API_KEY or config/secrets.json. Never paste the key in chat.
Results: JSON + markdown written to --out dir (default eval-results/).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nova.core.live_evals import TASKS, render_markdown, run_evals


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mock", action="store_true",
                      help="scripted ideal model; proves plumbing only")
    mode.add_argument("--live", action="store_true",
                      help="real model via configured endpoint/key")
    ap.add_argument("--category", action="append",
                    help="only this category (repeatable)")
    ap.add_argument("--out", default="eval-results")
    ap.add_argument("--list", action="store_true", help="list tasks")
    args = ap.parse_args()

    if args.list:
        for t in TASKS:
            print(f"{t.category:18} {t.id}")
        return 0

    report = asyncio.run(run_evals(
        "live" if args.live else "mock",
        set(args.category) if args.category else None))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "live-evals.json").write_text(json.dumps(report, indent=2))
    md = render_markdown(report)
    (out / "live-evals.md").write_text(md)
    print(md)
    print(f"Wrote {out}/live-evals.{{json,md}}")
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
