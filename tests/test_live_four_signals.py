"""Signals are stateless. These checks never fetch data or place orders."""
import unittest
from pathlib import Path

import duckdb
from unittest.mock import patch

import numpy as np

from scripts import live_four_signals as live


class FourSignalTests(unittest.TestCase):
    def test_rejects_late_quote(self):
        with self.assertRaises(ValueError):
            live.signals([dict(event_id="e",ticker="t",entry_ts=100,snapshot_ts=101,
                               close_ts=100+10*86400,yes_bid=.48,yes_ask=.51)],allow_fetch=False)

    def test_s3_rank_and_split(self):
        rows = [live.SimpleNamespace(ticker=str(k),strike=k,yes_bid=.51,yes_ask=.53,
                                     p_s3=p,embargo_proxy_ok=True,entry_ts=100,snapshot_ts=99)
                for k,p in zip([50,55,60],[.1,.2,.9])]
        choices = live._legs(live._rank(rows,False))
        self.assertEqual([l["ticker"] for l in choices],["50","55"])
        self.assertEqual([l["fraction"] for l in choices],[.015,.015])

    def test_release_year_and_offline(self):
        rev = [{"slots":{"main":{"content":"{{Infobox film\n| released = {{Film date|2026|12|4}}\n}}"}}}]
        self.assertTrue(live._verified(rev,2026))
        self.assertFalse(live._verified(rev,2025))
        with patch.object(live, "_revision", side_effect=AssertionError("Unexpected network")):
            self.assertIsNone(live.resolve_article("Not a Movie 999999",1799999999,allow_fetch=False))

    def test_frozen_replay(self):
        if live.early.PANEL.exists():
            self.check_replay()
            return

        # Replace only archive reads. Refit the actual estimators from prior films.
        root = Path(__file__).parent / "fixtures/replay"
        def table(name):
            return duckdb.read_parquet(str(root / (name + ".parquet"))).df()

        meta = live.early.read(root / "features.json")
        self.assertEqual(meta["run"], live.early.read(Path("data/early.json"))["run_id"])
        frozen = table("panel"), table("training"), meta["run"]
        history = table("history"), meta["wiki"], meta["production"]
        live._film_fit.cache_clear()
        self.addCleanup(live._film_fit.cache_clear)
        with patch.object(live, "_frozen", return_value=frozen), patch.object(live, "_history", return_value=history):
            self.check_replay()

    def check_replay(self):
        panel, training, _ = live._frozen()
        t = training[training.horizon_days==10].iloc[-1]
        group = panel[(panel.event_id==t.event_id)&(panel.entry_ts==t.entry_ts)]
        fixed = training[(training.event_id==t.event_id)&(training.entry_ts==t.entry_ts)]
        self.assertGreaterEqual(training.loc[training.label_ts < t.entry_ts, "event_id"].nunique(), live.early.MIN_FILMS)
        self.assertFalse(group.empty)
        feature = live.early.read(live.early.FEATURES)[t.movie_id]["21"]
        actual = live._ridge(training,t.entry_ts,list(fixed.itertuples()),feature)
        np.testing.assert_allclose(actual[["Price","T21"]],fixed[["Price","T21"]],atol=1e-12,rtol=0)
        rows = [live.SimpleNamespace(**r) for r in group.to_dict("records")]
        _,w,p = live._history()
        live._s3(panel,rows,10,{7:w.get(t.movie_id),14:p.get(t.movie_id)})
        np.testing.assert_allclose([r.p_s3 for r in rows],group.p_s3,atol=1e-12,rtol=0)
        decision = live.signals(group.to_dict("records"),allow_fetch=False)
        self.assertTrue(decision["A2"])
        self.assertFalse(decision["T21"])
        self.assertIn("verified",decision.reasons["T21"])
