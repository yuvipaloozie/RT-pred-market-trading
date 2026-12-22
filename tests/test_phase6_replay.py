"""Phase 6 event replay invariants on synthetic, network-free fixtures."""
from types import SimpleNamespace
import unittest

from rt_quant.backtest.phase6 import order, paired, replay
from rt_quant.execution.paper_ledger import compute_depth_fill


def quote(event, entry=1, label=50, bid=.50, ask=.54, strike=60, outcome=0):
    return SimpleNamespace(
        event_id=event, movie_id=event, ticker=f"{event}-{strike}", title=event,
        entry_ts=entry, close_ts=label-1, label_ts=label, strike=strike,
        yes_bid=bid, yes_ask=ask, mid_price=(bid+ask)/2, outcome_yes=outcome,
        p_m2=.30, p_m3=.30,
    )


class TestPhase6Replay(unittest.TestCase):
    def test_ladder_reserves_one_movie_cap_across_strikes(self):
        rows = [quote("A",strike=k) for k in [60,61,62]]
        stats, trades = replay(rows, "M3", strikes=2, depth=500)
        self.assertEqual(len(trades),2)
        self.assertEqual(stats["films"],1)
        self.assertLessEqual(sum(t["stake"] for t in trades),75)
        self.assertEqual(stats["peak_locked"],sum(t["stake"] for t in trades))
        self.assertAlmostEqual(2500+sum(t["pnl"] for t in trades),stats["ending_equity"])

    def test_live_cost_parity(self):
        for cents in range(35, 93):
            for depth in (None, 0, 1, 25, 500):
                for budget in (75, 1500, 3000, 7500):
                    qty, fee = order(budget, cents, depth)
                    live = compute_depth_fill(budget/100, cents/100, depth)
                    self.assertEqual(qty, live["executable_qty"])
                    self.assertEqual(fee, round(live["fee_usd"]*100))
                    self.assertEqual(cents*qty+fee, round(live["stake_usd"]*100))
                    self.assertLessEqual(cents*qty+fee, budget)

    def test_no_cash_reuse_until_settlement(self):
        rows = [quote(f"e{i}", outcome=1) for i in range(45)]
        stats, trades = replay(rows, "NO", depth=500)
        self.assertLessEqual(stats["peak_locked"], 2500)
        self.assertLess(stats["n_trades"], len(rows))
        self.assertEqual(stats["max_open"], len(trades))
        self.assertAlmostEqual(stats["ending_equity"], 2500-sum(t["stake"] for t in trades))
        self.assertTrue(all(t["stake"] <= 75 for t in trades))
        self.assertAlmostEqual(stats["max_dd_pct"], -stats["return_pct"])

    def test_past_entry_size_invariant_to_later_outcome(self):
        def quantities(outcome):
            rows = [quote("A", label=60, outcome=outcome), quote("B", entry=10, label=30)]
            _, trades = replay(rows, "M3", depth=500)
            self.assertEqual([t["event_id"] for t in trades], ["B", "A"])
            return [t["qty"] for t in trades]
        self.assertEqual(quantities(0), quantities(1))

    def test_missing_depth_and_locked_or_crossed_quotes(self):
        for depth in (None, 0):
            stats, trades = replay([quote("A")], "M2", depth=depth)
            self.assertFalse(trades)
            self.assertEqual(stats["ending_equity"], 2500)
        for ask in (.49, .50, .58):
            self.assertFalse(replay([quote("A", ask=ask)], "M2")[1])

    def test_no_ranks_by_executable_price(self):
        rows = [quote("A", bid=.47, ask=.53), quote("A", bid=.50, ask=.54, strike=61)]
        _, trades = replay(rows, "NO")
        self.assertEqual([t["strike"] for t in trades], [61])

    def test_duplicate_entry_gate(self):
        with self.assertRaises(ValueError):
            replay([quote("A"), quote("A", entry=2, strike=61)], "M3")

    def test_capital_scenario_is_fee_inclusive(self):
        _, trades = replay([quote("A")], "NO", capital=2500, depth=500)
        fill = trades[0]
        self.assertEqual(fill["qty"], 144)
        self.assertEqual(fill["stake"], 74.52)
        self.assertEqual(fill["pnl"], 69.48)
        self.assertEqual(fill["equity"], 2569.48)

    def test_rounded_fee_invalidates_marginal_signal(self):
        row = quote("A")
        row.p_m3 = .452  # NO 54.8%, quoted edge 3.05c, one-contract net edge 2.8c
        self.assertFalse(replay([row], "M3", depth=1)[1])

    def test_clustered_difference_counts_abstentions_once(self):
        rows = [quote("A"), quote("A", strike=61), quote("B")]
        result = paired(rows, [{"event_id":"A", "pnl":10}], [])
        self.assertEqual(result["weeks"], 1)
        self.assertEqual(result["mean"], 5)
        self.assertEqual(result["ci"], [5, 5])


if __name__ == "__main__":
    unittest.main()
