from datetime import datetime, timezone
import unittest

from scripts.early_features import record


class EarlyFeaturesTests(unittest.TestCase):
    def setUp(self):
        self.args = ("kalshi:TEST","Test",datetime(2026,3,1,tzinfo=timezone.utc),21)
        self.rev = dict(revid=22, timestamp="2026-02-08T23:59:59Z",size=300,
                        slots={"main":{"content":"== Production ==\nFilming began."}})

    def test_no_late_revision_or_edit(self):
        history = [dict(revid=23,timestamp="2026-02-09T00:00:00Z"), self.rev,
                   dict(revid=21,timestamp="2026-01-09T23:59:59Z")]
        output = record(*self.args,history,[self.rev])
        self.assertEqual(output["wiki_edits_30d"],1)
        self.assertEqual(output["wiki_edits_pre_100"],2)
        self.assertEqual(output["cutoff_date"],"2026-02-08")
        late = dict(self.rev,timestamp="2026-02-09T00:00:00Z")
        with self.assertRaises(ValueError):
            record(*self.args, history, [late])

    def test_mismatched_revision_identity(self):
        output = record(*self.args,[dict(self.rev,revid=24)],[self.rev])
        self.assertEqual(output["status"],"incomplete_history")
        self.assertNotIn("t14_delay_count", output)
