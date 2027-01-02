import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import four_scanner as scanner


class ScannerTests(unittest.TestCase):
    def test_require_matching_year_title_and_explicit_count(self):
        page = ('<title>Pendulum (2027) | Rotten Tomatoes</title>"dateCreated":"2027-01-01"'
                '<script id="media-scorecard-json">'+json.dumps({"criticsScore":{"reviewCount":0}})+'</script>')
        close = scanner.k._parse_iso_ts('2027-01-04T15:00:00Z')
        self.assertEqual(scanner.review_count(page,'Pendulum',close),0)
        self.assertIsNone(scanner.review_count(page,'Other',close))
        self.assertIsNone(scanner.review_count(page,'Pendulum',close-365*scanner.DAY))
        self.assertIsNone(scanner.review_count(page.replace('reviewCount','other'),'Pendulum',close))

    def test_previous_year_release_can_only_block(self):
        page = ('<title>Artificial (2026) | Rotten Tomatoes</title>"dateCreated":"2026-10-05"'
                '<script id="media-scorecard-json">{"criticsScore":{"reviewCount":107}}</script>'
                '<script data-json="rateAndReviewModule">{"title":"Artificial",'
                '"mediaType":"movie","releaseDate":"Dec 25, 2026"}</script>')
        close = scanner.k._parse_iso_ts("2027-01-11T15:00:00Z")
        with patch.object(scanner,"TMDBCollector"), patch.object(scanner.rt_live,"_fetch_html") as fetch:
            fetch.side_effect = lambda url: page if url.endswith("artificial_2026") else None
            meta = scanner.check(("Artificial",close,[]))
            self.assertEqual(meta["reviews"],107)
            self.assertEqual(scanner.gate(meta,[],9*scanner.DAY),"Reviews published")
            page = page.replace("107","0").replace("2026-10-05","2026-12-25")
            self.assertFalse(scanner.check(("Artificial",close,[]))["rt_checked"])

    def test_rate_limit_fallback(self):
        error = scanner.HTTPError("events",429,"Too Many Requests",{},None)
        row = dict(title="Artificial Rotten Tomatoes score?",event_ticker="KXRT-ART",
                   ticker="KXRT-ART-90",status="active",strike_type="greater",
                   close_time="2035-01-11T15:00:00Z",yes_bid_dollars=".32",yes_ask_dollars=".33")
        with patch.object(scanner.k,"_get_json",side_effect=[error,dict(markets=[row])]):
            self.assertEqual(scanner.discover()["KXRT-ART"][0],"Artificial")
        with patch.object(scanner.k,"_get_json",return_value=dict(cursor="more")):
            with self.assertRaises(RuntimeError):
                scanner._market_page()

    def test_gates_persist(self):
        m = dict(rt_checked=True,reviews=0,festival=False,implied_mean=50)
        for day in (5,14):
            self.assertIsNone(scanner.gate(m,[],day*scanner.DAY))
        for changes in [dict(reviews=1),dict(festival=True),dict(implied_mean=58)]:
            self.assertTrue(scanner.gate(m,[dict(m,**changes)],7*scanner.DAY))

    def test_only_final_settlements(self):
        data = dict(status='closed',result='no',settled_at='2027-01-04T15:00:00Z')
        with patch.object(scanner.k,'fetch_market_status',return_value=data):
            self.assertIsNone(scanner.finalized('EX'))
            data['status']='finalized'
            self.assertEqual(scanner.finalized('EX')['result'],'no')

    def test_daily_scan_once_and_no_failed_refresh_writes(self):
        with TemporaryDirectory() as tmp, patch.object(scanner,'discover') as discover:
            db = Path(tmp)/'test.db'
            discover.side_effect = RuntimeError('offline')
            with self.assertRaises(RuntimeError):
                scanner.scan(db=db)
            self.assertFalse(db.exists())
            scanner.ledger.record_scan('ok',int(scanner.time.time()),[],db=db)
            self.assertEqual(scanner.scan(daily=True,db=db)['scans'],1)
            self.assertEqual(discover.call_count,1)
