"""Time boundaries for the independent film prior."""
import json
from pathlib import Path
import unittest

import pandas as pd

from scripts.fundamental_pit import PRODUCTION, eligible, features


class TestFilmPrior(unittest.TestCase):
    def test_whole_wiki_day_must_finish(self):
        revision = dict(status="ok", latest_rev_ts="2024-01-02T03:00:00Z",
                        cutoff_date="2024-01-02", wiki_edits_30d=5, wiki_bytes_pre=100,
                        trouble_nlp_count=1)
        end = int(pd.Timestamp("2024-01-03T00:00:00Z").timestamp())
        self.assertEqual(features("Film", end, revision), features("Film", end))
        self.assertEqual(features("Film", end+1, revision)["wiki_ts"], end)

    def test_production_information_timing(self):
        end = int(pd.Timestamp("2024-01-03T00:00:00Z").timestamp())
        production = dict.fromkeys(PRODUCTION, 1.)
        production.update(status="ok", t14_rev_ts="2024-01-02T10:00:00Z", cutoff_t14="2024-01-02")
        self.assertEqual(features("Film", end, production=production), features("Film", end))
        self.assertEqual(features("Film", end+1, production=production)["t14_delay_count"], 1.)
        production["t14_rev_ts"] = "2024-01-03T12:00:00Z"
        self.assertEqual(features("Film", end+1, production=production)["production"], 0)

    def test_settlement_strictly_before_decision(self):
        frame = pd.DataFrame(dict(entry_ts=[1, 2, 3], label_ts=[9, 10, 11]))
        self.assertEqual(list(eligible(frame, 10).index), [0])

    def test_generated_artifact(self):
        path = Path("data/fundamental_pit.json")
        if not path.exists():
            self.skipTest("No local predictions")
        rows = json.loads(path.read_text(encoding="utf8"))
        self.assertEqual(len(rows), len({(r["event_id"], r["horizon"]) for r in rows}))
        for r in rows:
            self.assertLess(r["coverage"]["wiki_cutoff_ts"], r["entry_ts"])
            self.assertLess(r["coverage"]["production_cutoff_ts"], r["entry_ts"])
            self.assertLess(r["coverage"]["production_rev_ts"], r["entry_ts"])
            self.assertEqual(r["lag365"]["model"], "lag365")
            self.assertEqual(set(r["p_yes"]), set(r["lag365"]["p_yes"]))
            for model in (r, r["lag365"]):
                self.assertLess(model["max_train_ts"], r["entry_ts"])
                self.assertTrue(0 < model["score"] < 100)
                self.assertTrue(all(0 <= p <= 1 for p in model["p_yes"].values()))
