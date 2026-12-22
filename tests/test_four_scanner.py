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
