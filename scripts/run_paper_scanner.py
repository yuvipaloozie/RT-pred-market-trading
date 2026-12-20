"""CLI runner for the Phase 4 Live Paper-Trading Scanner & Logger.

Usage:
    python scripts/run_paper_scanner.py
    python scripts/run_paper_scanner.py --dry-run
    python scripts/run_paper_scanner.py --settle-only
    python scripts/run_paper_scanner.py --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".pylibs"))
sys.path.insert(0, str(ROOT / "src"))

from rt_quant.execution.scanner import run_live_scan


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Kalshi RT S3 live paper-trading scanner.")
    parser.add_argument("--dry-run", action="store_true", help="Score markets without writing orders/snapshots.")
    parser.add_argument("--settle-only", action="store_true", help="Only check OPEN orders for settlement.")
    parser.add_argument("--skip-youtube", action="store_true", help="Skip YouTube trailer PIT lookups.")
    parser.add_argument("--no-orderbooks", action="store_true", help="Skip per-strike orderbook depth calls.")
    parser.add_argument("--force-retrain", action="store_true", help="Force retraining the S3 Regime A bundle.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print machine-readable JSON output.")
    args = parser.parse_args()

    result = run_live_scan(
        dry_run=args.dry_run,
        settle_only=args.settle_only,
        skip_youtube=args.skip_youtube,
        with_orderbooks=not args.no_orderbooks,
        force_retrain=args.force_retrain,
    )

    if args.as_json:
        print(json.dumps(result, indent=2, default=str))
        return

    print(f"Scan {result['scan_id']} at {result['scanned_at']}")
    if args.settle_only:
        print(f"Settled orders: {len(result['settled_orders'])}")
    else:
        print(
            f"Events: {result['n_events']} | Strikes: {result['n_markets']} | "
            f"S3 Signals: {result['n_signals']} | New Paper Orders: {result['n_orders_logged']} | "
            f"YouTube PIT: {result['youtube_snapshots']}"
        )
        for o in result["orders_logged"]:
            print(
                f"  ORDER {o['order_id']}: {o['movie_title']} {o['ticker']} {o['best_side']} "
                f"taker={o['taker_cost']*100:.1f}c (edge +{o['taker_edge']*100:.1f}c) "
                f"maker={o['maker_cost']*100:.1f}c (edge +{o['maker_edge']*100:.1f}c) "
                f"stake=${o['kelly_stake_usd']:.2f}"
            )
    p = result["portfolio"]
    print(
        f"Paper Bankroll (Taker): ${p['current_bankroll_taker']:.2f} | "
        f"Open Risk: ${p['open_risk_usd']:.2f} | Open: {p['open_orders']} | Settled: {p['settled_orders']}"
    )


if __name__ == "__main__":
    main()
